# -*- coding: utf-8 -*-
"""
淡灰手写残影清理（不依赖新模型）。
思路：clean 图背景已接近白；深黑印刷核心与长表格线受保护，
只把“中灰、非直线”的淡铅笔/褪色笔迹平滑压白。

用法：
  python src/faint_clean.py --image output_v3/clean_right.png \
      --out output_v7_faint/right_cons.png --lo 150 --hi 226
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


def table_line_mask(gray, h_len=130, v_len=130, dilate=4):
    h, w = gray.shape
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(h_len, w // 6), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(v_len, h // 6)))
    bw = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)[1]
    hlines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, hk)
    vlines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, vk)
    lines = cv2.bitwise_or(hlines, vlines)
    if dilate > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1))
        lines = cv2.dilate(lines, k)
    return lines


def faint_clean(bgr, lo=150, hi=226, dark=122, line_dilate=4,
                dark_dilate=1, smooth=True):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # 表格线保护
    lines = table_line_mask(gray, dilate=line_dilate)

    # 深黑印刷/笔迹核心保护（轻微膨胀保住抗锯齿主体）
    dark_core = (gray < dark).astype(np.uint8) * 255
    if dark_dilate > 0:
        kd = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * dark_dilate + 1, 2 * dark_dilate + 1))
        dark_core = cv2.dilate(dark_core, kd)

    protect = cv2.bitwise_or(lines, dark_core)

    # 待压白的中灰淡痕
    mid = ((gray >= lo) & (gray < hi) & (protect == 0)).astype(np.float32)

    if smooth:
        # 平滑过渡：lo 处基本保留，hi 处全白，避免硬切边
        t = np.clip((gray.astype(np.float32) - lo) / max(1, hi - lo), 0, 1)
        # 只在 mid 区域应用
        t = t * mid
        factor = 1.0 - t  # 保留比例：lo->1, hi->0
        out = bgr.astype(np.float32) * factor[..., None] + 255.0 * (1 - factor[..., None])
        out = np.clip(out, 0, 255).astype(np.uint8)
    else:
        out = bgr.copy()
        out[mid > 0] = 255
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lo", type=int, default=150)
    ap.add_argument("--hi", type=int, default=226)
    ap.add_argument("--dark", type=int, default=122)
    ap.add_argument("--line-dilate", type=int, default=4)
    ap.add_argument("--dark-dilate", type=int, default=1)
    ap.add_argument("--hard", action="store_true")
    args = ap.parse_args()

    img = imread_unicode(args.image)
    if img is None:
        raise SystemExit("读取失败")
    out = faint_clean(img, args.lo, args.hi, args.dark,
                      args.line_dilate, args.dark_dilate,
                      smooth=not args.hard)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    imwrite_unicode(args.out, out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
