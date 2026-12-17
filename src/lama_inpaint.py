# -*- coding: utf-8 -*-
"""
LaMa 修复后端（TorchScript big-lama.pt）。
对 DIS 给出的手写 mask 区域做纹理/结构填充，比 OpenCV Telea 更自然，
尤其适合空白答题区、规则横线的延续；但无法还原被笔迹完全覆盖的文字字形。

用法（配合已有概率图）：
  python src/lama_inpaint.py --image output_v3/clean_left.png \
      --prob output_v5_tile/clean_left_prob.png --thr 0.30 --dilate 2 \
      --out output_v6_lama/left_lama.png
"""
import argparse
import os

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_LAMA = os.path.join(ROOT, "models", "lama", "big-lama.pt")


def imread_unicode(path):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path, img):
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(path)
    return ok


def build_mask(prob, thr=0.30, dilate=2, close=3):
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


def load_lama(path):
    model = torch.jit.load(path, map_location="cpu")
    model.eval()
    return model


@torch.no_grad()
def lama_inpaint(model, bgr, mask, pad_mod=8):
    """bgr: uint8 HxWx3；mask: uint8 HxW（非0=待修复）。返回 uint8 BGR。"""
    h, w = bgr.shape[:2]
    ph = (pad_mod - h % pad_mod) % pad_mod
    pw = (pad_mod - w % pad_mod) % pad_mod
    if ph or pw:
        img = cv2.copyMakeBorder(bgr, 0, ph, 0, pw, cv2.BORDER_REFLECT)
        msk = cv2.copyMakeBorder(mask, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
    else:
        img, msk = bgr, mask

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
    m = torch.from_numpy((msk > 0).astype(np.float32)).unsqueeze(0).unsqueeze(0)

    out = model(x, m)
    if isinstance(out, (tuple, list)):
        out = out[0]
    res = out[0].permute(1, 2, 0).cpu().numpy()
    res = np.clip(res * 255.0, 0, 255).astype(np.uint8)
    res = cv2.cvtColor(res, cv2.COLOR_RGB2BGR)
    res = res[:h, :w]

    # 只在 mask 区域采用修复结果，其余保持原图
    sel = mask > 0
    merged = bgr.copy()
    merged[sel] = res[sel]
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--prob", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lama", default=DEFAULT_LAMA)
    ap.add_argument("--thr", type=float, default=0.30)
    ap.add_argument("--dilate", type=int, default=2)
    ap.add_argument("--close", type=int, default=3)
    args = ap.parse_args()

    img = imread_unicode(args.image)
    prob = imread_unicode(args.prob)[:, :, 0].astype(np.float32) / 255.0
    if img is None or prob is None:
        raise SystemExit("读取图像或概率图失败")
    mask = build_mask(prob, args.thr, args.dilate, args.close)
    print(f"mask 覆盖 {float((mask>0).mean())*100:.2f}%")

    model = load_lama(args.lama)
    out = lama_inpaint(model, img, mask)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    imwrite_unicode(args.out, out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
