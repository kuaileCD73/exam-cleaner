# -*- coding: utf-8 -*-
"""
手写笔迹分割与擦除（DIS / ISNetDIS）

流程：
  矫正增强后的试卷图 -> ISNetDIS 手写概率图 -> 阈值/形态学 -> mask
  -> 输出：概率图、mask、红色叠加图、白底填充版、inpaint 修复版

注意：
  - 模型在“印刷字=背景、手写=前景”的合成/扫描数据上训练，
    对手机拍照、褪色红笔、低分辨率样本可能漏检或误伤，需先看 overlay。
  - 被笔迹完全覆盖的印刷笔画无法靠 inpaint 还原，只能靠原图/其他页补。

用法：
  python src/handwriting_remove.py output_v3/clean_left.png output_v3/clean_right.png \
      --outdir output_v4_model --thr 0.4 --dilate 3
"""
import argparse
import importlib.util
import os
import sys
import time

import sysenv

sysenv.apply()

import cv2
import numpy as np

try:  # 走 ONNX 后端时并不需要 torch；没有 torch 也要能跑
    import torch
    import torch.nn.functional as F
except Exception:  # noqa: BLE001
    torch = None
    F = None

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ISNET = os.path.join(
    ROOT, "models", "HandwritingEraser", "dis_full", "DIS-main",
    "IS-Net", "models", "isnet.py"
)
DEFAULT_WEIGHTS = os.path.join(
    ROOT, "models", "HandwritingEraser", "isnet5.pth"
)
DEFAULT_ONNX = os.path.join(
    ROOT, "models", "HandwritingEraser", "isnet5.onnx"
)
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


# ---------- 中文路径读写 ----------
def imread_unicode(path):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path, img):
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(path)
    return ok


# ---------- 模型 ----------
def load_isnet_class(isnet_path):
    spec = importlib.util.spec_from_file_location("dis_isnet", isnet_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.ISNetDIS


def pick_device(spec="auto"):
    """auto = 有 DirectML 独显就用，否则 CPU。

    DirectML 这条路走 Windows 原生 DirectX 12，不需要用户装 CUDA/cuDNN；
    实测 RTX 4060 上 IS-Net 单页 8.2 秒 → 2.4 秒（3.4x）。
    核显（Intel UHD / Iris）带宽太小，跑这个模型通常比 CPU 还慢，auto 下不用。
    """
    spec = (spec or "auto").strip().lower()
    if torch is None:
        return None
    if spec in ("cpu", "none"):
        return torch.device("cpu")
    try:
        import torch_directml as dml
        if dml.device_count() > 0:
            name = dml.device_name(0)
            low = name.lower()
            if any(k in low for k in ("intel", "uhd", "iris", "hd graphics")):
                print(f"[device] 跳过核显 {name}，改用 CPU")
                return torch.device("cpu")
            print(f"[device] DirectML → {name}")
            return dml.device()
    except Exception:
        pass
    return torch.device("cpu")


class DisRunner:
    """DIS 推理统一入口：内部可能是 onnxruntime(DML / CPU)，也可能是 torch。

    prob() 收 float32 (1,3,S,S)，返回 (S,S) 的 float32 概率图。
    """

    def __init__(self, kind, obj, device=None, tag=""):
        self.kind = kind
        self.obj = obj
        self.device = device
        self.tag = tag
        self._failed = False

    def __repr__(self):
        return f"<DisRunner {self.kind}:{self.tag}>"

    def prob(self, arr):
        if self.kind == "onnx":
            try:
                out = self.obj.run(None, {"input": arr})[0]
            except Exception as e:  # noqa: BLE001
                # DML 在少数机器上能建 session 但首次推理失败（显存/驱动），
                # 这里静默降级到 CPU，别让整页作业炸掉
                if self._failed:
                    raise
                print(f"[dis] {self.tag} 推理失败，降级 CPU: {e}", flush=True)
                self._failed = True
                self.obj = _open_onnx_session(
                    os.environ.get("_DIS_ONNX_PATH", ""), ["CPUExecutionProvider"])
                self.tag = "CPUExecutionProvider"
                out = self.obj.run(None, {"input": arr})[0]
            return np.asarray(out, dtype=np.float32)[0, 0]

        t = torch.from_numpy(arr)
        if self.device is not None:
            t = t.to(self.device)
        with torch.no_grad():
            out = self.obj(t)
        pred = out[0][0] if isinstance(out, (list, tuple)) else out
        arr_out = pred.detach().cpu().numpy().astype(np.float32)
        while arr_out.ndim > 2:  # (1,1,H,W) / (1,H,W) → (H,W)
            arr_out = arr_out[0]
        return arr_out


def _open_onnx_session(onnx_path, providers):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3
    return ort.InferenceSession(onnx_path, so, providers=list(providers))


def load_onnx_runner(onnx_path):
    """按 DML → CPU 顺序建 session；都失败返回 None。"""
    os.environ["_DIS_ONNX_PATH"] = onnx_path
    try:
        import onnxruntime as ort
    except Exception as e:  # noqa: BLE001
        print(f"[dis] onnxruntime 不可用（{e}），回退 torch", flush=True)
        return None
    have = ort.get_available_providers()
    order = []
    if "DmlExecutionProvider" in have:
        order.append("DmlExecutionProvider")
    order.append("CPUExecutionProvider")
    for p in order:
        try:
            sess = _open_onnx_session(onnx_path, [p])
            print(f"[dis] ONNX 后端就绪: {p}", flush=True)
            return DisRunner("onnx", sess, None, p)
        except Exception as e:  # noqa: BLE001
            print(f"[dis] {p} 初始化失败: {e}", flush=True)
    return None


def load_model(weights_path, isnet_path, device=None):
    # 同进程内复用：多张照片连跑时，每页都要重建一次 IS-Net 并读 40MB 权重，
    # 白白多花 1~3 秒/页。缓存挂在 builtins 上——run_pipeline 用 runpy 逐阶段执行，
    # 每次都是新的模块命名空间，模块级变量活不过一次调用。
    import builtins
    prefer = (os.environ.get("EXAM_DIS", "auto") or "auto").strip().lower()
    onnx_path = os.environ.get("EXAM_DIS_ONNX") or DEFAULT_ONNX
    key = ("dis", prefer, os.path.abspath(onnx_path),
           os.path.abspath(weights_path), os.path.abspath(isnet_path),
           str(device) if device is not None else "cpu")
    cache = getattr(builtins, "_EXAM_MODEL_CACHE", None)
    if cache is None:
        cache = {}
        setattr(builtins, "_EXAM_MODEL_CACHE", cache)
    if key in cache:
        print(f"[model] 复用本进程已加载的 DIS 模型（{cache[key]}）", flush=True)
        return cache[key]

    if prefer in ("auto", "onnx") and os.path.exists(onnx_path):
        runner = load_onnx_runner(onnx_path)
        if runner is not None:
            cache[key] = runner
            return runner
        if prefer == "onnx":
            raise SystemExit(f"[error] ONNX 后端不可用，且 EXAM_DIS=onnx 要求必须用它")

    if torch is None:
        raise SystemExit("[error] 既没有可用的 ONNX 权重，也没有 torch")

    ISNetDIS = load_isnet_class(isnet_path)
    net = ISNetDIS()
    state = torch.load(weights_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
        state = state["model"]
    # 去掉 DataParallel 的 module. 前缀
    state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    missing, unexpected = net.load_state_dict(state, strict=False)
    print(f"[model] missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        print("[model] missing 示例:", missing[:5])
    if unexpected:
        print("[model] unexpected 示例:", unexpected[:5])
    net.eval()
    if device is not None:
        net = net.to(device)
    runner = DisRunner("torch", net, device, "torch")
    cache[key] = runner
    print(f"[dis] torch 后端就绪 (device={device})", flush=True)
    return runner


def preprocess(bgr, size=1024):
    h, w = bgr.shape[:2]
    scale = size / max(h, w)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((size, size, 3), 255, np.uint8)
    canvas[:nh, :nw] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    arr = rgb.astype(np.float32) / 255.0
    arr = (arr - 0.5) / 1.0  # mean=0.5 std=1.0
    arr = np.ascontiguousarray(arr.transpose(2, 0, 1)[None])
    return arr, (h, w), (nw, nh)


def infer_prob(runner, bgr, size=1024):
    arr, (h, w), (nw, nh) = preprocess(bgr, size)
    prob = runner.prob(arr)
    if prob.shape[:2] != (size, size):
        prob = cv2.resize(prob, (size, size), interpolation=cv2.INTER_LINEAR)
    prob = prob[:nh, :nw]
    prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(prob, 0.0, 1.0)


def _tile_starts(length, tile, step):
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, step))
    last = length - tile
    if starts[-1] != last:
        starts.append(last)
    return starts


def infer_prob_tiled(runner, bgr, tile=768, overlap=128, size=1024):
    """分块推理：每块放大到 size，重叠区平均融合，保留细笔画。"""
    H, W = bgr.shape[:2]
    if tile <= 0 or (H <= tile and W <= tile):
        return infer_prob(runner, bgr, size)
    step = max(64, tile - overlap)
    ys = _tile_starts(H, tile, step)
    xs = _tile_starts(W, tile, step)
    acc = np.zeros((H, W), np.float32)
    cnt = np.zeros((H, W), np.float32)
    for y in ys:
        for x in xs:
            y2, x2 = min(H, y + tile), min(W, x + tile)
            crop = bgr[y:y2, x:x2]
            p = infer_prob(runner, crop, size)
            acc[y:y2, x:x2] += p
            cnt[y:y2, x:x2] += 1.0
    return np.clip(acc / np.maximum(cnt, 1.0), 0.0, 1.0)


# ---------- 后处理与擦除 ----------
def build_mask(prob, thr=0.4, dilate=3, close=3):
    m = (prob >= thr).astype(np.uint8) * 255
    if close > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=1)
    if dilate > 0:
        kd = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1)
        )
        m = cv2.dilate(m, kd, iterations=1)
    return m


def erase_white(img, mask):
    out = img.copy()
    out[mask > 0] = (255, 255, 255)
    return out


def erase_inpaint(img, mask, radius=3):
    return cv2.inpaint(img, mask, radius, cv2.INPAINT_TELEA)


def make_overlay(img, mask, alpha=0.45):
    ov = img.copy()
    red = np.zeros_like(img)
    red[:, :, 2] = 255  # BGR 红
    sel = mask > 0
    ov[sel] = (ov[sel] * (1 - alpha) + red[sel] * alpha).astype(np.uint8)
    return ov


def process_one(net, path, outdir, args):
    img = imread_unicode(path)
    if img is None:
        print(f"[skip] 无法读取: {path}")
        return
    h, w = img.shape[:2]
    t0 = time.time()
    if args.tile > 0:
        prob = infer_prob_tiled(net, img, args.tile, args.overlap, args.size)
    else:
        prob = infer_prob(net, img, args.size)
    dt = time.time() - t0

    mask = build_mask(prob, args.thr, args.dilate, args.close)
    hit = float((mask > 0).mean()) * 100.0
    print(f"[{os.path.basename(path)}] {w}x{h} 耗时{dt:.1f}s "
          f"mask覆盖 {hit:.2f}%  prob>0.5占比 {float((prob>0.5).mean())*100:.2f}%")

    stem = os.path.splitext(os.path.basename(path))[0]
    imwrite_unicode(os.path.join(outdir, f"{stem}_prob.png"),
                    (prob * 255).astype(np.uint8))
    imwrite_unicode(os.path.join(outdir, f"{stem}_mask.png"), mask)
    imwrite_unicode(os.path.join(outdir, f"{stem}_overlay.png"),
                    make_overlay(img, mask))
    if args.mode in ("white", "both"):
        imwrite_unicode(os.path.join(outdir, f"{stem}_erase_white.png"),
                        erase_white(img, mask))
    if args.mode in ("inpaint", "both"):
        imwrite_unicode(os.path.join(outdir, f"{stem}_erase_inpaint.png"),
                        erase_inpaint(img, mask, args.inpaint_radius))


def collect_images(inputs):
    files = []
    for p in inputs:
        if os.path.isdir(p):
            for name in sorted(os.listdir(p)):
                if os.path.splitext(name)[1].lower() in IMG_EXTS:
                    files.append(os.path.join(p, name))
        elif os.path.isfile(p):
            files.append(p)
        else:
            print(f"[warn] 不存在: {p}")
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="图片文件或目录")
    ap.add_argument("--outdir", default=os.path.join(ROOT, "output_v4_model"))
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--isnet", default=DEFAULT_ISNET)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--tile", type=int, default=0, help="分块边长，0=整图；建议768")
    ap.add_argument("--overlap", type=int, default=128, help="分块重叠像素")
    ap.add_argument("--thr", type=float, default=0.4, help="手写概率阈值，越低越容易判为手写")
    ap.add_argument("--dilate", type=int, default=3, help="mask 膨胀像素，覆盖笔画边缘")
    ap.add_argument("--close", type=int, default=3, help="闭运算核大小，0关闭")
    ap.add_argument("--inpaint-radius", type=int, default=3)
    ap.add_argument("--mode", choices=["white", "inpaint", "both"], default="both")
    ap.add_argument("--threads", type=int, default=0, help="0=自动")
    ap.add_argument("--device", default="auto",
                    choices=["auto", "cpu", "dml"], help="推理设备：auto 有独显走 DirectML")
    args = ap.parse_args()

    if torch is not None:
        if args.threads > 0:
            torch.set_num_threads(args.threads)
        else:
            torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))

    os.makedirs(args.outdir, exist_ok=True)
    has_onnx = os.path.exists(os.environ.get("EXAM_DIS_ONNX") or DEFAULT_ONNX)
    if not has_onnx and not os.path.exists(args.weights):
        print(f"[error] 权重不存在: {args.weights}（也没有 {DEFAULT_ONNX}）")
        sys.exit(2)

    net = load_model(args.weights, args.isnet, pick_device(args.device))
    files = collect_images(args.inputs)
    if not files:
        print("[error] 没有可处理的图片")
        sys.exit(1)
    for f in files:
        process_one(net, f, args.outdir, args)
    print("完成，输出目录:", args.outdir)


if __name__ == "__main__":
    main()
