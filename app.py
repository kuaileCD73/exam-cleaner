# -*- coding: utf-8 -*-
"""
试卷重练 · 本地 Web 程序
- 上传试卷照片 -> 后台调用 src/run_pipeline.py（矫正/切页/DIS 擦除/可选 OCR 保护/A4 PDF）
- 浏览器内对每页做涂白 / 恢复 / 撤销，导出编辑后的 PDF
仅监听 127.0.0.1，数据不出本机。
"""
import io
import re
import sys
import json
import time
import uuid
import base64
import binascii
import shutil
import threading
import subprocess
from pathlib import Path

from flask import (
    Flask, request, jsonify, render_template, send_file, abort
)
import img2pdf

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import sysenv  # noqa: E402
import hwinfo  # noqa: E402

sysenv.apply()

# 版本号唯一来源：项目根 VERSION 文件（每一版只改这一处）
def _read_version() -> str:
    try:
        v = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
        return v or "0.0"
    except Exception:
        return "0.0"

APP_VERSION = _read_version()

# 硬件画像：第一次启动扫描并落盘到 profile.json，之后直接读
HW = hwinfo.load()

PY = sys.executable
RUN_PIPELINE = ROOT / "src" / "run_pipeline.py"
QUICK_DETECT = ROOT / "src" / "quick_detect.py"
JOBS_ROOT = ROOT / "web_jobs"
JOBS_ROOT.mkdir(exist_ok=True)
DETECT_ROOT = JOBS_ROOT / "detect"      # 预览阶段的临时目录，不进任务表
DETECT_TTL = 3600


# ---- 导出落点：由程序自己写到固定目录，不依赖浏览器的下载设置 ----
# 浏览器的下载位置写在它自己的 profile 里，程序既改不动也管不住；
# 所以在服务端直接存一份到 config.json 指定的目录，前端只负责提示路径。
CONFIG_FILE = ROOT / "config.json"
_DL_CACHE = {}
_DEFAULT_DL = r"D:\试卷重练下载"


def _load_config() -> dict:
    try:
        import json
        data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def download_dir() -> Path:
    """导出 PDF 的保存目录：config.json 的 download_dir，默认 D:\\试卷重练下载。

    目录建不出来（盘符没了 / 无权限）时依次回落到 安装目录\下载 → 安装目录，
    保证导出不会因为路径问题失败。
    """
    if "p" in _DL_CACHE:
        return _DL_CACHE["p"]
    cand = str(_load_config().get("download_dir") or "").strip() or _DEFAULT_DL
    tried = [Path(cand), ROOT / "下载", ROOT]
    for t in tried:
        try:
            t.mkdir(parents=True, exist_ok=True)
            _DL_CACHE["p"] = t
            if t != Path(cand):
                print("[提示] 下载目录 %s 不可用，改用 %s" % (cand, t))
            return t
        except Exception:  # noqa: BLE001
            continue
    _DL_CACHE["p"] = ROOT
    return ROOT


def _unique_path(target: Path) -> Path:
    """同名文件不覆盖，追加 (1)(2)…"""
    if not target.exists():
        return target
    for i in range(1, 1000):
        p = target.with_name("%s(%d)%s" % (target.stem, i, target.suffix))
        if not p.exists():
            return p
    return target.with_name("%s_%d%s" % (target.stem, int(time.time()), target.suffix))


def save_export(data: bytes, filename: str) -> Path:
    p = _unique_path(download_dir() / filename)
    p.write_bytes(data)
    return p


def _cleanup_disk_on_start():
    """启动时清空 web_jobs。

    这里放的是每次处理的中间图和日志：程序一关，任务表（内存里的 JOBS）
    就没了，这些目录再也不会被读到，留着纯占磁盘。
    实测一台机器跑了几十次后 web_jobs 涨到 1.5 GB。
    启动瞬间不可能有任务在跑（启动器会先确认端口上没有旧服务），所以整清。
    """
    freed = 0
    try:
        for d in JOBS_ROOT.iterdir():
            if not d.is_dir():
                continue
            try:
                freed += sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
                shutil.rmtree(d, ignore_errors=True)
            except Exception:  # noqa: BLE001
                pass
    except Exception:  # noqa: BLE001
        pass
    if freed > 50 * 1024 * 1024:
        print("[清理] 释放历史任务目录 %.0f MB" % (freed / 1048576.0))


_cleanup_disk_on_start()

# ---- 任务生命周期（本地工具没人会手动清 web_jobs，泄漏必须由程序自己兜住）----
MAX_JOBS = 20              # 同时保留的任务上限，超出按完成时间淘汰最旧的
JOB_TTL = 6 * 3600         # 完成超过 6 小时的任务连同目录一起删
PROC_TIMEOUT = 1800        # 单张 30 分钟，正常几秒到几分钟
MAX_UPLOAD = 64 * 1024 * 1024
MAX_EXPORT_PAGES = 50
MAX_PAGE_BYTES = 12 * 1024 * 1024
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
JOB_ID_RE = re.compile(r"^[0-9a-f]{32}$")   # uuid4().hex

app = Flask(
    __name__,
    template_folder=str(ROOT / "web" / "templates"),
    static_folder=str(ROOT / "web" / "static"),
)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD


@app.errorhandler(413)
def _too_large(_e):
    return jsonify({
        "ok": False,
        "error": "文件超过 %d MB，请先压缩或裁剪再上传" % (MAX_UPLOAD // (1024 * 1024)),
    }), 413

JOBS = {}
LOCK = threading.Lock()
RUNNING = []          # 正在跑处理子进程（关窗口时要一并结束，否则会留下孤儿进程）


def kill_running(tries=2):
    """结束正在进行的处理子进程。启动器在退出前调用。"""
    killed = 0
    for _ in range(max(1, tries)):
        with LOCK:
            procs = [p for p in RUNNING if p.poll() is None]
        if not procs:
            break
        for p in procs:
            try:
                p.kill()
                killed += 1
            except Exception:  # noqa: BLE001
                pass
        time.sleep(0.2)
    return killed


def _sweep_jobs():
    """淘汰过期/超量的任务，并删除它们的磁盘目录。

    在产生新任务时顺手做，比常驻清理线程简单：
    这个项目已经因为线程退出问题用过 os._exit，线程越少越好。
    """
    now = time.time()
    stale = []
    with LOCK:
        done = [(jid, job.get("finished_at") or job.get("created_at") or now)
                for jid, job in JOBS.items()
                if job.get("status") in ("done", "error")]
        for jid, fin in done:
            if now - fin > JOB_TTL:
                stale.append(jid)
        remain = [(jid, fin) for jid, fin in done if jid not in stale]
        over = len(JOBS) - MAX_JOBS
        if over > 0 and remain:
            remain.sort(key=lambda x: x[1])
            stale += [jid for jid, _ in remain[:over]]
        for jid in stale:
            JOBS.pop(jid, None)
    for jid in stale:
        try:
            shutil.rmtree(JOBS_ROOT / jid, ignore_errors=True)
        except Exception:  # noqa: BLE001
            pass
    return len(stale)


def _num(form, key, default, lo, hi):
    """取一个有界数值参数。越界直接报错，不做静默纠正。

    静默纠正会把调用方的 bug 藏起来：thr=nan 会让擦除整页失效，
    但程序一路正常跑完、正常出 PDF，用户以为「处理过了」。
    """
    raw = form.get(key)
    if raw is None or raw == "":
        return default, None
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return None, "%s 不是合法数字" % key
    if v != v or v in (float("inf"), float("-inf")):
        return None, "%s 不是有限数值" % key
    if not (lo <= v <= hi):
        return None, "%s 需在 %s~%s 之间" % (key, lo, hi)
    return v, None


def _sweep_detect():
    """清掉过期的预览目录。

    预览图只在「选完照片 -> 点开始处理」这一小段时间内有用，
    但用户可能选完就不处理了，所以按时间清，不按任务表清（预览不进 JOBS）。
    """
    now = time.time()
    try:
        for d in DETECT_ROOT.iterdir():
            if not d.is_dir():
                continue
            try:
                if now - d.stat().st_mtime > DETECT_TTL:
                    shutil.rmtree(d, ignore_errors=True)
            except Exception:  # noqa: BLE001
                pass
    except FileNotFoundError:
        pass


def _parse_corners(raw):
    """解析手动四点。空字符串表示没传（走自动检测），返回 (None, None)。

    这里不信任前端：坐标会被原样拼进命令行，
    出现 nan / inf / 个数不对必须当场拦下，否则子进程里的 SystemExit
    会变成一句用户看不懂的日志。
    """
    raw = (raw or "").strip()
    if not raw:
        return None, None
    parts = [p for p in raw.replace("，", ",").split(",") if p.strip()]
    if len(parts) != 8:
        return None, "手动框需要 8 个数字（4 个角的 x,y），当前 %d 个" % len(parts)
    try:
        vals = [float(p) for p in parts]
    except ValueError:
        return None, "手动框里有非数字"
    for v in vals:
        if v != v or v in (float("inf"), float("-inf")):
            return None, "手动框里有非法数值"
        if v < -1 or v > 20000:
            return None, "手动框坐标超出合理范围"
    return ",".join("%.2f" % v for v in vals), None

# 窗口存活信号：页面每 3 秒 ping 一次，关闭窗口时 sendBeacon 通知。
# 启动器（launcher.py）靠这两个量判断「窗口是不是已经关了」，从而干净退出，
# 不会留下后台进程或黑窗口。
LAST_PING = [time.time()]
BYE = [False]

PROG_RE = re.compile(r"^\[进度\]\s*(\d{1,3})\s*(.*)$")


# ---------------------------------------------------------------- 产物扫描
def scan_outputs(outdir: Path):
    """从 run_pipeline 的输出目录里找出每页的 矫正原图 与 擦除结果。"""
    pages = []
    pdf = None

    pdfs = sorted(outdir.glob("*.pdf"),
                  key=lambda p: p.stat().st_mtime, reverse=True)
    if pdfs:
        pdf = pdfs[0]

    work_root = outdir / "_work"
    if not work_root.exists():
        return pages, pdf

    for wd in sorted(p for p in work_root.glob("*") if p.is_dir()):
        clean_dir = wd / "clean"
        if not clean_dir.exists():
            continue
        # 规范页名只有 clean_page（单页）/ clean_left / clean_right（双页）。
        # 目录里的 *_post、debug_*、rawpage_*、colorpage_* 等都是中间产物，
        # 收进来会让两页对开卷在界面上显示成 4 页。
        ALLOWED = {"clean_page", "clean_left", "clean_right"}
        for orig in sorted(clean_dir.glob("clean_*.png")):
            stem = orig.stem
            if stem not in ALLOWED:
                continue
            result = None

            # 1) 颜色擦除后的最终版（当前主流程的真正产物）
            for name in (f"{stem}_cink_post.png", f"{stem}_cink.png"):
                cand = wd / "cink" / name
                if cand.exists():
                    result = cand
                    break

            # 2) OCR 保护版（老流程，取排序最后的阈值档）
            if result is None:
                ocr_dir = wd / "ocr" / stem
                if ocr_dir.exists():
                    hits = sorted(ocr_dir.glob("erase_white_*.png"))
                    if hits:
                        result = hits[-1]

            # 3) 纯 DIS 白底版
            if result is None:
                cand = wd / "erase" / f"{stem}_erase_white.png"
                if cand.exists():
                    result = cand

            if result is None:
                result = orig

            pages.append({
                "name": stem.replace("clean_", ""),
                "orig": str(orig),
                "result": str(result),
            })

    return pages, pdf


# ---------------------------------------------------------------- 后台任务
def worker(job_id: str, input_path: Path, params: dict):
    job = JOBS[job_id]
    outdir = JOBS_ROOT / job_id / "out"
    outdir.mkdir(parents=True, exist_ok=True)

    cmd = [
        PY, "-u", str(RUN_PIPELINE), str(input_path),
        "--outdir", str(outdir),
        "--thr", str(params["thr"]),
    ]
    if params.get("ocr"):
        cmd += ["--ocr-protect", "--thr-ocr", str(params["thr_ocr"])]
    if params.get("tile"):
        cmd += ["--tile", str(params["tile"])]
    if params.get("split"):
        cmd += ["--split", str(params["split"])]
    if params.get("straight"):
        cmd += ["--straight", str(params["straight"])]
    if params.get("side_notes"):
        cmd += ["--side-notes"]
    else:
        cmd += ["--no-side-notes"]
    if params.get("heuristic"):
        cmd += ["--heuristic"]
    # 界面预览里画过的东西。三者都缺省时不加任何参数，走的还是原来的自动路径。
    if params.get("corners"):
        cmd += ["--corners", str(params["corners"])]
    if params.get("split_x") is not None and params.get("split") == "both":
        cmd += ["--split-x", str(params["split_x"])]
    if params.get("angle", -1) >= 0:
        cmd += ["--angle", str(params["angle"])]
    # 淡笔擦除是标准的组成部分，恒开，不再单列开关
    # （旧代码的 --no-faint 分支靠 faint=False 触发，而三档 faint 都是 True，永不执行）

    with LOCK:
        job["cmd"] = " ".join(cmd)
        job["status"] = "running"
        job["stage"] = "启动中"

    try:
        # 子进程直接把输出写进日志文件，不用管道。
        # 走管道时上层要逐行读、每行抢一次锁，实测整条流水线被拖慢 4~5 倍
        # （同一张图：直跑 42 秒，走管道 196 秒）。落地成文件后两边解耦。
        logpath = JOBS_ROOT / job_id / "run.log"
        with open(logpath, "w", encoding="utf-8", errors="replace") as lf:
            proc = subprocess.Popen(
                cmd,
                stdout=lf,
                stderr=subprocess.STDOUT,
                cwd=str(ROOT),
                env=sysenv.child_env(),
                creationflags=sysenv.low_priority(),
            )
            with LOCK:
                RUNNING.append(proc)
            pos = 0
            started = time.time()
            timed_out = False
            while True:
                alive = proc.poll() is None
                # 按字节偏移读：文本模式的 seek/tell 用的是不透明 cookie，
                # 日志全是中文，落在多字节字符中间会读出半截字符
                try:
                    with open(logpath, "rb") as rf:
                        rf.seek(pos)
                        raw = rf.read()
                        pos = rf.tell()
                    chunk = raw.decode("utf-8", errors="replace")
                except Exception:
                    chunk = ""
                if chunk:
                    with LOCK:
                        job["log"] = (job["log"] + chunk)[-14000:]
                        for line in chunk.splitlines():
                            m = PROG_RE.match(line.strip())
                            if m:
                                job["progress"] = int(m.group(1))
                                if m.group(2):
                                    job["stage"] = m.group(2)
                if not alive:
                    break
                if time.time() - started > PROC_TIMEOUT:
                    timed_out = True
                    try:
                        proc.kill()
                    except Exception:  # noqa: BLE001
                        pass
                    break
                time.sleep(0.25)
        proc.wait()

        if timed_out:
            with LOCK:
                job["status"] = "error"
                job["error"] = "处理超时（超过 %d 秒），已中止。" % PROC_TIMEOUT
                job["finished_at"] = time.time()
            return

        if proc.returncode != 0:
            with LOCK:
                job["status"] = "error"
                job["error"] = f"处理进程退出码 {proc.returncode}，请查看日志。"
                job["finished_at"] = time.time()
            return

        pages, pdf = scan_outputs(outdir)
        if not pages:
            with LOCK:
                job["status"] = "error"
                job["error"] = "处理结束但未找到页面图片，请查看日志。"
                job["finished_at"] = time.time()
            return

        with LOCK:
            job["pages"] = pages
            job["pdf"] = str(pdf) if pdf else None
            job["status"] = "done"
            job["finished_at"] = time.time()
    except Exception as e:  # noqa: BLE001
        with LOCK:
            job["status"] = "error"
            job["error"] = repr(e)
            job["finished_at"] = time.time()
    finally:
        with LOCK:
            try:
                RUNNING.remove(proc)
            except (NameError, ValueError):
                pass


# ---------------------------------------------------------------- 硬件画像
@app.get("/api/hwinfo")
def api_hwinfo():
    return jsonify({
        "ok": True,
        "summary": hwinfo.summary(HW),
        "backend": HW.get("backend"),
        "accelerator": HW.get("accelerator"),
        "reason": HW.get("reason"),
        "detail": HW,
    })


@app.post("/api/hwinfo/rescan")
def api_hwinfo_rescan():
    global HW
    HW = hwinfo.load(force=True)
    return api_hwinfo()


# ---------------------------------------------------------------- 窗口存活
@app.post("/api/ping")
def api_ping():
    LAST_PING[0] = time.time()
    return jsonify({"ok": True})


@app.post("/api/bye")
def api_bye():
    """窗口关闭时由 sendBeacon 调用，通知启动器退出。"""
    BYE[0] = True
    LAST_PING[0] = time.time()
    return ("", 204)


# ---------------------------------------------------------------- 路由
@app.get("/")
def index():
    return render_template("index.html", version=APP_VERSION)


@app.get("/api/version")
def api_version():
    # app 字段用于启动器确认 8765 上跑的是本程序、而不是碰巧占了同一端口的别的服务
    return jsonify({"app": "试卷重练", "version": APP_VERSION})


@app.post("/api/detect")
def api_detect():
    """上传后立刻返回预览图 + 检测到的页边四点 + 中缝建议。

    只做几何判断（方向归一 / 纸边检测 / 中缝），不加载手写擦除模型，
    实测单页 1.4 秒、宽图（要判方向）5~7 秒。
    结果里的坐标都是预览图坐标，前端提交时除以 scale 还原成原图像素。
    """
    _sweep_detect()

    f = request.files.get("file")
    if f is None or not f.filename:
        return jsonify({"ok": False, "error": "未收到图片"}), 400
    suffix = Path(f.filename).suffix.lower()
    if suffix not in ALLOWED_EXT:
        return jsonify({"ok": False, "error": "不支持的文件类型：%s" % (suffix or "无扩展名")}), 400

    did = uuid.uuid4().hex
    d = DETECT_ROOT / did
    try:
        d.mkdir(parents=True, exist_ok=True)
        inp = d / ("input" + suffix)
        f.save(inp)
    except Exception as e:  # noqa: BLE001
        shutil.rmtree(d, ignore_errors=True)
        return jsonify({"ok": False, "error": "保存图片失败：%s" % e}), 500

    # 手动方向：用户在预览里点过旋转就带上 0/90/180/270，quick_detect 照它转正、
    # 不再自动判方向；不传则 -1 走自动。
    angle = -1
    raw_ang = request.form.get("angle")
    if raw_ang not in (None, ""):
        try:
            angle = int(float(raw_ang))
        except (TypeError, ValueError):
            shutil.rmtree(d, ignore_errors=True)
            return jsonify({"ok": False, "error": "angle 不是合法数字"}), 400
        if angle not in (-1, 0, 90, 180, 270):
            shutil.rmtree(d, ignore_errors=True)
            return jsonify({"ok": False, "error": "angle 只能是 0/90/180/270"}), 400

    out_json = d / "detect.json"
    preview = d / "preview.jpg"
    cmd = [PY, str(QUICK_DETECT), str(inp),
           "--out-json", str(out_json), "--preview", str(preview),
           "--angle", str(angle)]
    try:
        subprocess.run(cmd, cwd=str(ROOT), timeout=120,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       env=sysenv.child_env(), creationflags=sysenv.low_priority())
    except subprocess.TimeoutExpired:
        shutil.rmtree(d, ignore_errors=True)
        return jsonify({"ok": False, "error": "页面检测超时，请换一张照片"}), 504

    try:
        data = json.loads(out_json.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        shutil.rmtree(d, ignore_errors=True)
        return jsonify({"ok": False, "error": "页面检测失败，可直接点开始处理"}), 500

    if not data.get("ok"):
        shutil.rmtree(d, ignore_errors=True)
        return jsonify({"ok": False,
                        "error": data.get("error") or "页面检测失败"}), 500

    data["id"] = did
    data["preview_url"] = "/api/detect/%s/preview.jpg" % did
    return jsonify(data)


@app.get("/api/detect/<det_id>/preview.jpg")
def api_detect_preview(det_id):
    if not JOB_ID_RE.match(det_id or ""):
        abort(404)
    p = DETECT_ROOT / det_id / "preview.jpg"
    if not p.exists():
        abort(404)
    return send_file(p, mimetype="image/jpeg")


@app.post("/api/process")
def api_process():
    _sweep_jobs()

    f = request.files.get("file")
    if f is None or not f.filename:
        return jsonify({"ok": False, "error": "未上传文件"}), 400

    suffix = Path(f.filename).suffix.lower()
    if suffix not in ALLOWED_EXT:
        return jsonify({
            "ok": False,
            "error": "不支持的文件类型：%s（支持 JPG / PNG / BMP / WEBP / TIF）"
                     % (suffix or "无扩展名"),
        }), 400

    # 数值参数：越界直接 400，不静默纠正
    thr, err = _num(request.form, "thr", 0.30, 0.05, 0.99)
    if err:
        return jsonify({"ok": False, "error": err}), 400
    thr_ocr, err = _num(request.form, "thr_ocr", 0.45, 0.05, 0.99)
    if err:
        return jsonify({"ok": False, "error": err}), 400
    tile_f, err = _num(request.form, "tile", 768, 0, 4096)
    if err:
        return jsonify({"ok": False, "error": err}), 400
    tile = int(tile_f)

    ocr = request.form.get("ocr") in ("1", "true", "on", "yes")
    split = request.form.get("split", "auto")
    if split not in ("auto", "both", "none"):
        split = "auto"

    # 界面预览里画过的四点 / 中缝线 / 方向。没传就完全走自动检测的老路径，
    # 这样「选了图直接点开始处理」的行为和以前一模一样。
    corners, err = _parse_corners(request.form.get("corners"))
    if err:
        return jsonify({"ok": False, "error": err}), 400

    split_x = None
    if split == "both":
        split_x, err = _num(request.form, "split_x", 0.5, 0.05, 0.95)
        if err:
            return jsonify({"ok": False, "error": err}), 400

    angle = -1
    raw_ang = request.form.get("angle")
    if raw_ang not in (None, ""):
        try:
            angle = int(float(raw_ang))
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "angle 不是合法数字"}), 400
        if angle not in (-1, 0, 90, 180, 270):
            return jsonify({"ok": False, "error": "angle 只能是 0/90/180/270"}), 400

    # 擦除强度决定的是「机制」，不只是阈值：
    #   保守 = 只擦高置信手写，图形线保护最宽松，不碰页边笔记
    #   标准 = 加擦页边手写笔记（正文列之外的 OCR 框）
    #   强力 = 加兜底通道（模型漏检的孤立深色墨块），图形线保护收紧
    power = request.form.get("power", "normal")
    if power not in ("mild", "normal", "strong"):
        power = "normal"
    presets = {
        "mild":   {"thr": 0.90, "thr_ocr": 0.95, "straight": "loose",
                   "side_notes": False, "heuristic": False},
        "normal": {"thr": 0.80, "thr_ocr": 0.88, "straight": "loose",
                   "side_notes": True, "heuristic": False},
        "strong": {"thr": 0.55, "thr_ocr": 0.70, "straight": "loose",
                   "side_notes": True, "heuristic": True},
    }
    if request.form.get("power") in presets:
        p = presets[power]
        # 档位自带阈值，避免界面滑块和档位对不上
        thr, thr_ocr = p["thr"], p["thr_ocr"]
    else:
        p = presets["normal"]
        p = dict(p, thr=thr, thr_ocr=thr_ocr)
        power = "custom"

    job_id = uuid.uuid4().hex
    job_dir = JOBS_ROOT / job_id / "input"
    job_dir.mkdir(parents=True, exist_ok=True)

    # 保留原始扩展名，避免中文/特殊字符文件名问题
    input_path = job_dir / f"input{suffix}"
    f.save(input_path)

    JOBS[job_id] = {
        "status": "queued",
        "log": "",
        "error": None,
        "pages": [],
        "pdf": None,
        "cmd": "",
        "input_name": f.filename,
        "progress": 0,
        "stage": "排队中",
        "created_at": time.time(),
        "finished_at": None,
    }

    t = threading.Thread(
        target=worker,
        args=(job_id, input_path, {
            "thr": thr, "thr_ocr": thr_ocr, "ocr": ocr, "tile": tile,
            "split": split, "power": power,
            "straight": p["straight"],
            "side_notes": p["side_notes"],
            "heuristic": p["heuristic"],
            "corners": corners, "split_x": split_x, "angle": angle,
        }),
        daemon=True,
    )
    t.start()

    return jsonify({"ok": True, "job_id": job_id})


@app.get("/api/status/<job_id>")
def api_status(job_id):
    job = JOBS.get(job_id)
    if job is None:
        return jsonify({"ok": False, "error": "任务不存在或已过期"}), 404

    with LOCK:
        data = {
            "ok": True,
            "status": job["status"],
            "log": job["log"],
            "error": job["error"],
            "input_name": job["input_name"],
            "progress": job.get("progress", 0),
            "stage": job.get("stage", ""),
            "pdf_url": f"/api/pdf/{job_id}" if job["pdf"] else None,
            "pages": [
                {
                    "name": p["name"],
                    "result_url": f"/api/file/{job_id}/result/{i}",
                    "orig_url": f"/api/file/{job_id}/orig/{i}",
                }
                for i, p in enumerate(job["pages"])
            ],
        }
    return jsonify(data)


def _get_page(job_id, idx):
    job = JOBS.get(job_id)
    if job is None:
        abort(404)
    # worker 线程会在处理结束时重建 pages 列表，这里读长度必须和取下标在同一把锁里
    with LOCK:
        pages = job["pages"]
        if idx < 0 or idx >= len(pages):
            abort(404)
        page = pages[idx]
    return page


@app.get("/api/file/<job_id>/<kind>/<int:idx>")
def api_file(job_id, kind, idx):
    page = _get_page(job_id, idx)
    path = page["result"] if kind == "result" else page["orig"]
    if not path or not Path(path).exists():
        abort(404)
    return send_file(path)


@app.get("/api/pdf/<job_id>")
def api_pdf(job_id):
    job = JOBS.get(job_id)
    if job is None or not job.get("pdf"):
        abort(404)
    pdf_path = Path(job["pdf"])
    if not pdf_path.exists():
        abort(404)
    return send_file(
        pdf_path,
        as_attachment=True,
        download_name=f"{Path(job['input_name']).stem}_重练.pdf",
    )


@app.post("/api/export")
def api_export():
    """接收前端编辑后的每页 PNG(dataURL)，合成 A4 PDF 返回。"""
    payload = request.get_json(silent=True) or {}
    job_id = payload.get("job_id")
    images = payload.get("images") or []

    # job_id 会被拼进落盘路径，必须在拼之前校验：
    #   None  → 旧代码会 TypeError 变 500
    #   "../x" → 旧代码能写到 web_jobs 外面去
    if not isinstance(job_id, str) or not JOB_ID_RE.match(job_id):
        return jsonify({"ok": False, "error": "任务编号无效，请重新处理试卷"}), 400
    if not isinstance(images, list) or not images:
        return jsonify({"ok": False, "error": "没有可导出的页面"}), 400
    if len(images) > MAX_EXPORT_PAGES:
        return jsonify({
            "ok": False,
            "error": "一次最多导出 %d 页，当前 %d 页" % (MAX_EXPORT_PAGES, len(images)),
        }), 400

    job = JOBS.get(job_id)
    if job is None:
        # 多张照片串行处理时，前端最后只剩一个 job_id，但页面可能来自多个任务；
        # 本地工具，直接按名字合成即可，不强绑任务。
        job = {"input_name": payload.get("name") or "试卷重练"}

    png_paths = []
    try:
        export_dir = JOBS_ROOT / job_id / "export"
        export_dir.mkdir(parents=True, exist_ok=True)
        for i, data_url in enumerate(images):
            if not isinstance(data_url, str):
                return jsonify({"ok": False, "error": "第 %d 页数据格式错误" % (i + 1)}), 400
            if "," in data_url:
                data_url = data_url.split(",", 1)[1]
            try:
                raw = base64.b64decode(data_url, validate=False)
            except (binascii.Error, ValueError):
                return jsonify({"ok": False, "error": "第 %d 页数据无法解码" % (i + 1)}), 400
            if not raw:
                return jsonify({"ok": False, "error": "第 %d 页是空白" % (i + 1)}), 400
            if len(raw) > MAX_PAGE_BYTES:
                return jsonify({
                    "ok": False,
                    "error": "第 %d 页超过 %d MB" % (i + 1, MAX_PAGE_BYTES // (1024 * 1024)),
                }), 400
            p = export_dir / f"page_{i}.png"
            p.write_bytes(raw)
            png_paths.append(str(p))

        a4 = (img2pdf.mm_to_pt(210), img2pdf.mm_to_pt(297))
        layout = img2pdf.get_layout_fun(a4)
        pdf_bytes = img2pdf.convert(png_paths, layout_fun=layout)

        stem = Path(job["input_name"]).stem
        return send_file(
            io.BytesIO(pdf_bytes),
            mimetype="application/pdf",
            as_attachment=True,
            download_name=f"{stem}_重练_手动编辑.pdf",
        )
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": repr(e)}), 500


if __name__ == "__main__":
    import webbrowser
    print("=" * 56)
    print("  试卷重练 · 本地程序已启动")
    print("  浏览器打开: http://127.0.0.1:8765")
    print("  关闭本窗口即停止服务")
    print("=" * 56)
    opener = threading.Timer(1.2, lambda: webbrowser.open("http://127.0.0.1:8765"))
    opener.daemon = True   # 非 daemon 的 Timer 会拖住退出
    opener.start()
    app.run(host="127.0.0.1", port=8765, threaded=True, debug=False)
