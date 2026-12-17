# -*- coding: utf-8 -*-
"""
试卷重练一键流水线（本地、离线、无商业 API）。

对每张原始照片执行：
  1) exam_cleaner：四角定位/透视矫正 -> 中缝切页 -> 白平衡/去阴影/CLAHE/白场
  2) handwriting_remove：DIS 手写分割 -> 白底填充（擦除黑笔/红笔/铅笔等）
  3) img2pdf：按 A4 纵向合成 PDF

用法：
  python src/run_pipeline.py 照片1.jpg 照片2.jpg --outdir 交付_重练
  python src/run_pipeline.py 某文件夹 --outdir 交付_重练
  python src/run_pipeline.py 照片.jpg --thr 0.30 --tile 768 --no-red

调参说明：
  --thr 越低擦得越狠，但越容易误伤印刷（单位字/横线/学号填涂）；
        0.30 为当前均衡值，残留多可降到 0.26，印刷损伤多可升到 0.36。
  --tile 分块边长，CPU 建议 768；显存充足可设 1024 或 0(整图)。
  自动结果若有残留/误擦，用 manual_erase.py 人工修：
        python src/manual_erase.py 输出页.png --orig 矫正页.png
"""
import argparse
import gc
import glob
import os
import runpy
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

import sysenv

sysenv.apply()

try:
    import torch
except Exception:  # noqa: BLE001
    torch = None

# 进度要一行一行落盘（app 轮询 run.log 读 [进度]），块缓冲会让进度条长时间不动
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
SRC = ROOT / "src"

# 默认在同一进程内依次执行各阶段脚本：省掉每个 python 解释器启动、
# 以及 cv2/torch/rapidocr 的重复 import，实测一层可省 8~10 秒。
# 需要退回「每步一个子进程」时设 EXAM_SUBPROC=1。
INPROC = os.environ.get("EXAM_SUBPROC", "") != "1"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_inputs(paths):
    files = []
    for p in paths:
        q = Path(p)
        if q.is_dir():
            files += [f for f in sorted(q.iterdir()) if f.suffix.lower() in IMG_EXTS]
        elif q.is_file() and q.suffix.lower() in IMG_EXTS:
            files.append(q)
    return files


def run(cmd):
    cmd = [str(c) for c in cmd]
    # 本工程自己的阶段脚本 → 直接在本进程里跑，省解释器启动与重复 import
    if INPROC and len(cmd) >= 2 and cmd[0] == str(PY) and cmd[1].endswith(".py"):
        print("\n$ " + " ".join(cmd[1:]), flush=True)
        script = cmd[1]
        old_argv = sys.argv
        sys.argv = [script] + cmd[2:]
        try:
            runpy.run_path(script, run_name="__main__")
        except SystemExit as e:
            if e.code not in (0, None):
                raise RuntimeError(f"步骤失败(exit {e.code}): {script}")
        finally:
            sys.argv = old_argv
        return

    print("\n$ " + " ".join(str(c) for c in cmd), flush=True)
    # 让子进程直接继承本进程的 stdout，不经过管道。
    # 走 PIPE 逐行转发时，多一层读写拷贝 + 编码往返，实测把 42 秒的流程拖到 196 秒；
    # 继承句柄后子进程的 [进度] 行直接落到上层（app 读日志文件），既快又不会再
    # 出现「中文解成 U+FFFD、回写抛异常」的问题。
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        env=sysenv.child_env(),
        creationflags=sysenv.low_priority(),
    )
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"步骤失败(exit {proc.returncode}): {cmd[0]}")


def progress(pct, msg):
    """给前端进度条用的结构化输出，行格式固定：[进度] <百分比> <说明>"""
    print(f"[进度] {int(round(max(0, min(100, pct))))} {msg}", flush=True)


def ink_ratio(path):
    """页面墨水占比（暗像素比例），用于判断是否擦过头。"""
    try:
        g = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8),
                         cv2.IMREAD_GRAYSCALE)
    except Exception:
        return 0.0
    if g is None or not g.size:
        return 0.0
    return float((g < 140).mean())



def a4_pdf(png_paths, pdf_path):
    import img2pdf
    a4 = (img2pdf.mm_to_pt(210), img2pdf.mm_to_pt(297))
    layout = img2pdf.get_layout_fun(a4)
    with open(pdf_path, "wb") as f:
        f.write(img2pdf.convert([str(p) for p in png_paths], layout_fun=layout))


def process_one(photo: Path, outdir: Path, args, pct_base=0.0, pct_span=100.0):
    def pg(local, msg):
        progress(pct_base + pct_span * local / 100.0, msg)

    stem = photo.stem
    work = outdir / "_work" / stem
    clean_dir = work / "clean"
    erase_dir = work / "erase"
    clean_dir.mkdir(parents=True, exist_ok=True)
    erase_dir.mkdir(parents=True, exist_ok=True)

    # 1) 矫正 / 切页 / 增强
    pg(3, "读取照片")
    cmd = [
        PY, SRC / "exam_cleaner.py", photo,
        "--out", clean_dir,
        "--split", args.split,
        "--white-point", args.white_point,
        "--clahe", args.clahe,
        "--orient", getattr(args, "orient", "auto"),
    ]
    if args.split_x is not None:
        cmd += ["--split-x", args.split_x]
    if args.corners:
        cmd += ["--corners", args.corners]
    if getattr(args, "angle", -1) is not None and getattr(args, "angle", -1) >= 0:
        cmd += ["--angle", str(args.angle)]
    if args.no_red:
        cmd += ["--no-red"]
    if getattr(args, "edge_trim", False):
        cmd += ["--edge-trim"]
    run(cmd)
    pg(22, "矫正与切页完成")

    clean_pages = sorted(Path(p) for p in glob.glob(str(clean_dir / "clean_*.png")))
    if not clean_pages:
        # 兼容不同命名：取目录内所有 png（排除 debug）
        clean_pages = sorted(
            p for p in clean_dir.glob("*.png") if not p.name.startswith("debug")
        )
    if not clean_pages:
        raise RuntimeError(f"未找到矫正后的页面图：{clean_dir}")

    # 2) 按笔色分派：蓝笔卷走颜色擦除（DIS 分不清蓝笔与黑印刷，会误擦印刷）
    pg(28, "识别笔画颜色")
    erase_pages = []
    blue_pages = {}
    blank_pages = set()
    for page in clean_pages:
        tag = page.stem.replace("clean_", "")
        bpath = clean_dir / f"bluemask_{tag}.png"
        ratio = 0.0
        if bpath.exists():
            bm = cv2.imdecode(np.fromfile(str(bpath), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if bm is not None and bm.size:
                ratio = float((bm > 0).sum()) / bm.size
        # 安全阀：真实蓝笔作答在整页上很少超过 4%，超过说明掩码把黑印刷的
        # JPEG 彩边当成了蓝笔（IMG_9284 就是 5.75%）。这种情况绝不能跳过 DIS，
        # 否则整页题干会被当手写擦掉。
        if ratio > args.blue_max:
            print(f"[分派] {page.name} 蓝笔覆盖 {ratio*100:.2f}% 超出常理"
                  f"（>{args.blue_max*100:.0f}%），判为掩码失真 → 改走 DIS")
            ratio = 0.0
        blue_pages[page] = ratio
        if ratio >= args.blue_route:
            print(f"[分派] {page.name} 蓝笔覆盖 {ratio*100:.2f}% → 颜色擦除（跳过 DIS）")
            erase_pages.append(page)
            continue

        cmd = [
            PY, SRC / "handwriting_remove.py", page,
            "--outdir", erase_dir,
            "--thr", args.thr,
            "--tile", args.tile,
            "--overlap", args.overlap,
            "--dilate", args.dilate,
            "--close", args.close,
            "--mode", "white",
        ]
        run(cmd)
        # 手写密度极低的页 = 基本没作答的空白卷。DIS 在小字号、细笔画的卷子上
        # 会把个别印刷字误判成手写，擦掉几个笔画就是肉眼可见的「缺字」。
        # 既然几乎没有手写，就整页原样交给后面的去污，一点不擦最安全。
        prob_p = erase_dir / f"{page.stem}_prob.png"
        if prob_p.exists():
            pm = cv2.imdecode(np.fromfile(str(prob_p), dtype=np.uint8),
                              cv2.IMREAD_GRAYSCALE)
            dens = float((pm > 128).mean()) if pm is not None and pm.size else 0.0
            if dens < args.blank_max:
                print(f"[分派] {page.name} 手写密度 {dens*100:.2f}% 极低"
                      f"（<{args.blank_max*100:.2f}%）→ 判为空白卷，不做擦除")
                blank_pages.add(page)
                erase_pages.append(page)
                continue
        cand = erase_dir / f"{page.stem}_erase_white.png"
        if not cand.exists():
            hits = sorted(erase_dir.glob(f"{page.stem}*white*.png"))
            if hits:
                cand = hits[0]
        if cand.exists():
            erase_pages.append(cand)
        else:
            print(f"[警告] 未找到擦除结果，使用矫正原图：{page.name}")
            erase_pages.append(page)

    pg(38, "手写痕迹擦除完成")

    # 2.5) 可选：RapidOCR 印刷保护（只对走过 DIS 的页面）
    if args.ocr_protect:
        pg(42, "OCR 印刷保护")
        ocr_dir = work / "ocr"
        ocr_dir.mkdir(parents=True, exist_ok=True)
        ocr_pages = []
        for page, cur in zip(clean_pages, erase_pages):
            if page in blank_pages:
                ocr_pages.append(cur)
                continue
            if blue_pages.get(page, 0.0) >= args.blue_route:
                ocr_pages.append(cur)
                continue
            prob = erase_dir / f"{page.stem}_prob.png"
            page_ocr_dir = ocr_dir / page.stem
            page_ocr_dir.mkdir(parents=True, exist_ok=True)
            if not prob.exists():
                print(f"[警告] 缺少概率图，OCR 保护跳过：{page.name}")
                ocr_pages.append(
                    erase_dir / f"{page.stem}_erase_white.png"
                    if (erase_dir / f"{page.stem}_erase_white.png").exists() else page)
                continue
            cmd = [
                PY, SRC / "ocr_protect.py",
                "--image", page,
                "--prob", prob,
                "--outdir", page_ocr_dir,
                "--thr", args.thr,
                "--thr-ocr", args.thr_ocr,
            ]
            # 顺手把这一遍 OCR 的框存下来，供后面的 text_boxes 复用，
            # 同一页只识别一次（全页 OCR 约 3.6 秒）
            boxes_json = work / "ocrboxes" / f"boxes_{page.stem}.json"
            boxes_json.parent.mkdir(parents=True, exist_ok=True)
            cmd += ["--boxes-json", boxes_json]
            # 擦得越狠，直线保护也越收紧：强力度下只保真正连贯的印刷实线，
            # 学生的辅助斜线（断续、偏浅）不再被一路保护下来。
            if args.straight:
                cmd += ["--straight", args.straight]
            if args.side_notes:
                cmd += ["--side-notes"]
            if args.heuristic:
                cmd += ["--heuristic"]
            run(cmd)
            hits = sorted(page_ocr_dir.glob("erase_white_*.png"))
            if hits:
                ocr_pages.append(hits[-1])
            else:
                print(f"[警告] OCR 保护未产出，回退 DIS 白底：{page.name}")
                ocr_pages.append(erase_dir / f"{page.stem}_erase_white.png")
        erase_pages = ocr_pages

    # 2.6) 颜色先验擦除：蓝笔精确擦、黑印刷强保护
    if not args.no_color:
        pg(58, "颜色擦除与印刷保护")
        cink_dir = work / "cink"
        cink_dir.mkdir(parents=True, exist_ok=True)
        cink_pages = []
        for page, orig in zip(erase_pages, clean_pages):
            if orig in blank_pages:
                cink_pages.append(page)
                continue
            tag = orig.stem.replace("clean_", "")
            color = clean_dir / f"colorpage_{tag}.png"
            blue = clean_dir / f"bluemask_{tag}.png"
            if not (color.exists() and blue.exists()):
                print(f"[颜色] 缺少彩色页/蓝掩码，跳过：{orig.name}")
                cink_pages.append(page)
                continue
            # 用原始页 tag 命名：不同页的 OCR 输出文件名相同（都是 erase_white_tXX_oXX），
            # 直接用 page.stem 会让多页互相覆盖
            out = cink_dir / f"{orig.stem}_cink.png"
            cmd = [PY, SRC / "color_ink.py", "--base", page,
                   "--color", color, "--blue", blue, "--out", out,
                   "--min-area", "6"]
            # OCR 阶段的线保护（表格线 + 图形框线）要一路传到这一层：
            # 颜色擦除是独立按 DIS 概率重算 mask 的，看不到那边的 hard 保护，
            # 几何题的三角边会被整块擦掉。
            straight_mask = page.parent / "straightmask.png"
            if straight_mask.exists():
                cmd += ["--straight", straight_mask]
            raw = clean_dir / f"rawpage_{tag}.png"
            if raw.exists():
                cmd += ["--raw", raw]
            # 说明：bluemask2（白平衡版）实测会把沾了色偏的印刷一起擦掉，
            # 默认不启用；需要时加 --wb-extra 打开。
            if getattr(args, "wb_extra", False):
                blue2 = clean_dir / f"bluemask2_{tag}.png"
                if blue2.exists():
                    cmd += ["--blue2", blue2]
            prob = erase_dir / f"{orig.stem}_prob.png"
            blue_route = blue_pages.get(orig, 0.0) >= args.blue_route
            if prob.exists() and not args.no_prob_extra and not blue_route:
                cmd += ["--prob", prob, "--thr", "0.55"]
            elif blue_route:
                cmd += ["--no-prob"]
            # OCR 文字框：印刷字所在区域的硬保护。擦除时的残核扩张、周边清扫
            # 一旦吃到紧邻手写的题干，就会出现整行缺字。
            if not args.no_ocr_box:
                tm = work / "textmask" / f"tm_{tag}.png"
                tm.parent.mkdir(parents=True, exist_ok=True)
                tb = [PY, SRC / "text_boxes.py", "--image", orig, "--out", tm,
                      "--dilate", "0", "--min-score", str(args.box_score),
                      "--blue", blue, "--max-blue", str(args.box_blue)]
                bj = work / "ocrboxes" / f"boxes_{orig.stem}.json"
                if bj.exists():
                    tb += ["--from-json", bj]
                run(tb)
                if tm.exists():
                    cmd += ["--text", tm, "--text-halo-dark", "30"]
                    cmd += ["--residual-near", "7", "--residual-iter", "6",
                            "--residual-gray", "210"]
                    cmd += ["--halo-dark-max", "55", "--halo-iter", "3"]
                    cmd += ["--speck-gray", "222", "--speck-max", "600"]
                    cmd += ["--zone-thr", "0.04", "--zone-gray", "236",
                            "--zone-dark-max", "45", "--zone-near", "12",
                            "--zone-gray-out", "240"]
            run(cmd)
            if out.exists():
                # 安全阀：擦完墨水掉了 88% 以上，几乎必然是连印刷一起清了。
                # 与其交一张白纸，不如退回未擦除的页面并明确告知。
                b0, b1 = ink_ratio(page), ink_ratio(out)
                if b0 > 0.02 and b1 < b0 * 0.12:
                    print(f"[安全阀] {orig.name}: 墨水 {b0*100:.1f}% → "
                          f"{b1*100:.1f}%，判定过度擦除，改用未擦除的页面", flush=True)
                    out = page
            cink_pages.append(out if out.exists() else page)
        erase_pages = cink_pages
        pg(86, "颜色擦除完成")

    # 2.7) 后处理：去大面积灰污渍 + 可选裁边
    if not args.no_stain:
        pg(89, "去污与净化")
        post = []
        for page in erase_pages:
            out = page.with_name(page.stem + "_post.png")
            cmd = [PY, SRC / "trim_and_clean.py", page, "--out", out,
                   "--no-border"]
            if not getattr(args, "faint", True):
                cmd += ["--no-faint"]
            run(cmd)
            post.append(out if out.exists() else page)
        erase_pages = post

    # 3) A4 PDF
    pg(95, "合成 A4 PDF")
    pdf_path = outdir / f"{stem}_重练.pdf"
    a4_pdf(erase_pages, pdf_path)
    print(f"[完成] {pdf_path}  ({len(erase_pages)} 页)")
    pg(100, "完成")
    return pdf_path, erase_pages, clean_pages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="原始照片或包含照片的文件夹")
    ap.add_argument("--outdir", default=str(ROOT / "交付_重练"))
    ap.add_argument("--split", choices=["auto", "both", "left", "right", "none"], default="auto")
    ap.add_argument("--split-x", type=float, default=None)
    ap.add_argument("--corners", default=None, help="手动四角 x1,y1,x2,y2,x3,y3,x4,y4")
    ap.add_argument("--angle", type=int, default=-1, choices=[-1, 0, 90, 180, 270],
                    help="强制方向（界面预览已定），-1 自动判定")
    ap.add_argument("--no-red", action="store_true", help="不做红笔颜色擦除")
    ap.add_argument("--white-point", type=int, default=212)
    ap.add_argument("--clahe", type=float, default=1.5)
    ap.add_argument("--thr", type=float, default=0.30)
    ap.add_argument("--ocr-protect", action="store_true",
                    help="启用 RapidOCR 印刷保护：OCR 文本框/表格线内提高擦除阈值")
    ap.add_argument("--thr-ocr", type=float, default=0.45,
                    help="OCR 保护区内的手写判定阈值，越高越保印刷、残留越多")
    ap.add_argument("--tile", type=int, default=768)
    ap.add_argument("--straight", choices=["loose", "normal", "strict", "none"],
                    default="loose",
                    help="几何图形框线保护力度；loose 保得最多，strict 只保连贯实线")
    ap.add_argument("--side-notes", action="store_true", default=True,
                    help="擦掉正文列之外的页边手写笔记")
    ap.add_argument("--no-side-notes", dest="side_notes", action="store_false")
    ap.add_argument("--heuristic", action="store_true", default=False,
                    help="模型之外的兜底通道（强力档）：保护区外的孤立深色墨团")
    ap.add_argument("--faint", action="store_true", default=True,
                    help="浅灰脏底推白（框线阴影、透写）；保守档会关掉")
    ap.add_argument("--no-faint", dest="faint", action="store_false")
    ap.add_argument("--overlap", type=int, default=128)
    ap.add_argument("--dilate", type=int, default=2)
    ap.add_argument("--close", type=int, default=3)
    ap.add_argument("--no-stain", action="store_true",
                    help="跳过后处理（去大面积灰污渍）")
    ap.add_argument("--no-color", action="store_true",
                    help="跳过颜色先验擦除（蓝笔颜色掩码 + 黑印刷保护）")
    ap.add_argument("--no-prob-extra", action="store_true",
                    help="颜色擦除时不叠加 DIS 概率补充，只用颜色")
    ap.add_argument("--blue-route", type=float, default=0.030,
                    help="蓝笔覆盖率超过该比例时走纯颜色擦除、跳过 DIS，默认 0.030")
    ap.add_argument("--blue-max", type=float, default=0.04,
                    help="蓝笔覆盖率超过该比例视为掩码失真，强制回退 DIS，默认 0.04")
    ap.add_argument("--blank-max", type=float, default=0.001,
                    help="DIS 手写密度低于该比例判为空白卷、整页不擦除，默认 0.001")
    ap.add_argument("--edge-trim", action="store_true",
                    help="矫正后额外剥掉四边暗边（去纸边灰条）")
    ap.add_argument("--wb-extra", action="store_true",
                    help="额外启用白平衡版蓝掩码补充擦除（会更净，但可能擦伤沾色偏的印刷）")
    ap.add_argument("--no-ocr-box", action="store_true",
                    help="关闭 OCR 文字框保护（关闭后手写区更干净，但题干可能缺字）")
    ap.add_argument("--box-score", type=float, default=0.80,
                    help="文字框的 OCR 置信度门槛，默认 0.80；越低框越多、印刷越安全")
    ap.add_argument("--box-blue", type=float, default=0.25,
                    help="框内蓝笔覆盖超过该值判为手写框、不再保护，默认 0.25。"
                         "调低（0.15）手写区更净但会丢个别印刷行，调高（0.40）反之")
    ap.add_argument("--orient", choices=["auto", "off"], default="auto",
                    help="方向归一：自动把横拍/倒置的照片转正（默认开）。"
                         "关掉会让横向照片被当成对开双页劈成两半")
    args = ap.parse_args()

    photos = collect_inputs(args.inputs)
    if not photos:
        print("没有找到图片。")
        return 2
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    results = []
    failed = []
    total = len(photos)
    for i, photo in enumerate(photos):
        base = 100.0 * i / total
        span = 100.0 / total
        try:
            results.append(process_one(photo, outdir, args, base, span))
        except Exception as e:
            failed.append((photo, e))
            print(f"[失败] {photo}: {e}")
        finally:
            # 每张结束后回收：torch/opencv 的大数组平时挂在异常栈或局部变量上，
            # 多张连跑时会把 py 进程堆吃到几 GB，切到下一张前先清一次
            gc.collect()
            if torch is not None:
                try:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:  # noqa: BLE001
                    pass

    if failed:
        print("\n===== 有 %d / %d 张失败 =====" % (len(failed), total))
        for photo, e in failed:
            print("  %s: %s" % (photo, e))
    if results:
        print("\n===== 完成 %d 张 =====" % len(results))
        for pdf, pages, cleans in results:
            print(pdf)
            print("  擦除页:", [p.name for p in pages])
            print("  矫正页(供手动恢复):", [p.name for p in cleans])

    # 退出码必须反映结果：旧代码无论成败都返回 0，
    # Web 端看到 0 就判 done，用户会以为"处理完了"，其实一张都没出
    if failed and not results:
        return 1
    if failed:
        return 3      # 部分成功
    if not results:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

