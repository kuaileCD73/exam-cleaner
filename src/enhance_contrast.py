# -*- coding: utf-8 -*-
"""
局部背景归一化 + CLAHE，增强淡铅笔/褪色笔迹与纸张的对比，
供手写分割模型二次推理。背景被拉到接近白，笔迹相对变暗。
用法：python src/enhance_contrast.py --image in.png --out out.png [--sigma 31] [--clip 2.0]
"""
import argparse
import os

import cv2
import numpy as np


def imread_unicode(path):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path, img):
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(path)
    return ok


def enhance(bgr, sigma=31, clip=2.0):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # 大尺度局部背景（高斯），归一化去除阴影/灰底
    bg = cv2.GaussianBlur(l, (0, 0), sigmaX=sigma, sigmaY=sigma)
    norm = np.clip(l.astype(np.float32) * 255.0 / (bg.astype(np.float32) + 1.0), 0, 255)
    norm = norm.astype(np.uint8)

    # CLAHE 强化局部笔画对比
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    l2 = clahe.apply(norm)

    out_lab = cv2.merge([l2, a, b])
    return cv2.cvtColor(out_lab, cv2.COLOR_LAB2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sigma", type=float, default=31)
    ap.add_argument("--clip", type=float, default=2.0)
    args = ap.parse_args()

    img = imread_unicode(args.image)
    if img is None:
        raise SystemExit("读取失败")
    out = enhance(img, args.sigma, args.clip)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    imwrite_unicode(args.out, out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
