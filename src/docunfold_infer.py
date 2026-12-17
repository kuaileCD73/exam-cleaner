# -*- coding: utf-8 -*-
"""
DocUnfold 手写污染去除（本地 CPU/GPU 推理，单图或分块）。

官方 infer.py 面向成对数据集且把图缩到 256，这里改为：
  - 直接读取任意分辨率图片（RGB 0-1，无 mean/std 归一化）
  - 整图 pad 到 8 的倍数，或 tile 分块 + 汉宁窗重叠融合
  - 输出最终 stage（forward 返回 list，取 [0]）

用法：
  python src/docunfold_infer.py 输入.png --weights models/DocUnfold/weights/HW5K_DocUnfold.pth \
      --out output_v10/right_doc.png --tile 512 --overlap 64
  # 三个权重分别对应：通用手写 / mark(批改标记) / seal(印章)
"""
import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
DU_DIR = ROOT / "models" / "DocUnfold" / "DocUnfold-main"
sys.path.insert(0, str(DU_DIR))

import importlib  # noqa: E402
import math  # noqa: E402
# 源码 ConvProjection 用到 math 但未 import；默认 linear 分支不触发，这里兜底
_du_mod = importlib.import_module("models.DocUnfold")
_du_mod.math = math

from models.DocUnfold import DocUnfold  # noqa: E402

DEFAULT_W = ROOT / "models" / "DocUnfold" / "weights" / "HW5K_DocUnfold.pth"


def imread_u(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_u(path, img):
    ext = Path(path).suffix or ".png"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(str(path))
    return ok


def load_model(weights, device):
    model = DocUnfold()
    ckpt = torch.load(str(weights), map_location="cpu", weights_only=False)
    sd = ckpt.get("state_dict", ckpt)
    new_sd = {}
    for k, v in sd.items():
        if k.startswith("module."):
            k = k[7:]
        new_sd[k] = v
    missing, unexpected = model.load_state_dict(new_sd, strict=False)
    print(f"[load] missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        print("  missing:", missing[:5])
    if unexpected:
        print("  unexpected:", unexpected[:5])
    model.to(device).eval()
    return model


def pad_to_multiple(img, mod=8):
    h, w = img.shape[:2]
    ph = (mod - h % mod) % mod
    pw = (mod - w % mod) % mod
    if ph or pw:
        img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT)
    return img, h, w


def to_tensor(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)


def from_tensor(t):
    rgb = t[0].detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    return cv2.cvtColor((rgb * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)


@torch.no_grad()
def infer_full(model, bgr, device, seed=0):
    padded, h, w = pad_to_multiple(bgr, 8)
    x = to_tensor(padded).to(device)
    torch.manual_seed(seed)  # ShuffleBlock 推理仍含随机排列，固定以可复现
    out = model(x)
    if isinstance(out, (list, tuple)):
        out = out[0]
    res = from_tensor(out)
    return res[:h, :w]


def hann_window(tile):
    # 2D 汉宁窗，边缘权重低，用于重叠融合
    win1d = np.hanning(tile).astype(np.float32)
    return np.outer(win1d, win1d)


@torch.no_grad()
def infer_tiles(model, bgr, device, tile=512, overlap=64, seed=0):
    h, w = bgr.shape[:2]
    padded, h0, w0 = pad_to_multiple(bgr, 8)
    H, W = padded.shape[:2]
    stride = tile - overlap
    acc = np.zeros((H, W, 3), np.float32)
    wsum = np.zeros((H, W, 1), np.float32)
    win = hann_window(tile)

    ys = list(range(0, H - tile + 1, stride))
    if not ys or ys[-1] + tile < H:
        ys.append(max(0, H - tile))
    xs = list(range(0, W - tile + 1, stride))
    if not xs or xs[-1] + tile < W:
        xs.append(max(0, W - tile))

    total = len(ys) * len(xs)
    n = 0
    for y in ys:
        for x in xs:
            n += 1
            crop = padded[y:y + tile, x:x + tile]
            # 若边缘不足 tile（pad 后一般够），再 pad
            if crop.shape[0] != tile or crop.shape[1] != tile:
                crop = cv2.copyMakeBorder(
                    crop, 0, tile - crop.shape[0], 0, tile - crop.shape[1],
                    cv2.BORDER_REFLECT)
            x_t = to_tensor(crop).to(device)
            torch.manual_seed(seed + n)
            out = model(x_t)
            if isinstance(out, (list, tuple)):
                out = out[0]
            res = from_tensor(out).astype(np.float32)
            acc[y:y + tile, x:x + tile] += res * win[..., None]
            wsum[y:y + tile, x:x + tile] += win[..., None]
            print(f"  tile {n}/{total} ({x},{y})")

    merged = acc / np.maximum(wsum, 1e-6)
    merged = np.clip(merged, 0, 255).astype(np.uint8)
    return merged[:h, :w]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--weights", default=str(DEFAULT_W))
    ap.add_argument("--outdir", default=str(ROOT / "output_v10_docunfold"))
    ap.add_argument("--tile", type=int, default=512, help="0=整图；CPU 建议 512")
    ap.add_argument("--overlap", type=int, default=64)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()

    device = torch.device(args.device)
    model = load_model(args.weights, device)
    os.makedirs(args.outdir, exist_ok=True)

    for path in args.inputs:
        bgr = imread_u(path)
        if bgr is None:
            print("读取失败:", path)
            continue
        t0 = time.time()
        if args.tile and args.tile > 0:
            res = infer_tiles(model, bgr, device, args.tile, args.overlap)
        else:
            res = infer_full(model, bgr, device)
        tag = Path(path).stem
        suffix = args.suffix or ("_docunfold" if args.tile == 0 else f"_docunfold_t{args.tile}")
        outp = Path(args.outdir) / f"{tag}{suffix}.png"
        imwrite_u(outp, res)
        print(f"[done] {outp}  {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
