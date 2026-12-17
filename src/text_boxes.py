# -*- coding: utf-8 -*-
"""用 RapidOCR 检出印刷文本行，导出「文字框保护掩码」供 color_ink 使用。

用途：颜色擦除时的「残核回收」和「周边清扫」会沿暗像素向外扩张，
容易吃到紧邻手写的印刷字（表现为题干缺字）。把 OCR 行框作为禁入区，
扩张就不会进入文本行；蓝掩码本身仍然照常擦除，所以行内手写不受影响。

用法：
  python text_boxes.py --image clean_page.png --out textmask.png --dilate 2
"""
import argparse
import json
from pathlib import Path

import sysenv

sysenv.apply()

import cv2
import numpy as np


def imread_u(p, flags=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), flags)


def get_ocr(det_side):
    """按 det_side 复用 RapidOCR 引擎。

    一次初始化要加载三个 onnx 会话（检测/方向/识别），约 2~4 秒。
    run_pipeline 用 runpy 逐阶段跑，模块级变量不会跨调用保留，
    所以缓存挂在 builtins 上。
    """
    import builtins
    cache = getattr(builtins, "_EXAM_OCR_CACHE", None)
    if cache is None:
        cache = {}
        setattr(builtins, "_EXAM_OCR_CACHE", cache)
    key = int(det_side)
    if key in cache:
        print("[OCR] 复用本进程已初始化的识别引擎", flush=True)
        return cache[key]
    from rapidocr_onnxruntime import RapidOCR
    engine = RapidOCR(det_limit_side_len=key, det_limit_type="max")
    cache[key] = engine
    return engine


def imwrite_u(p, im):
    ok, buf = cv2.imencode(Path(p).suffix or ".png", im)
    if ok:
        buf.tofile(str(p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dilate", type=int, default=2, help="框外扩像素，默认 2")
    ap.add_argument("--det-side", type=int, default=1600)
    ap.add_argument("--from-json", default=None,
                    help="复用别的步骤已经跑过的 OCR 结果（框+置信度），跳过本步识别")
    ap.add_argument("--min-score", type=float, default=0.0)
    ap.add_argument("--shrink-y", type=float, default=0.0,
                    help="框上下各内收的比例（0~0.2），用于放过行内手写，默认 0")
    ap.add_argument("--blue", default=None,
                    help="蓝笔掩码；与蓝笔重叠比例高的框是手写框，必须剔除，否则会把"
                         "手写区整片保护起来，淡笔痕迹永远擦不掉")
    ap.add_argument("--max-blue", type=float, default=0.12,
                    help="框内蓝笔覆盖率超过此值即判为手写框并丢弃，默认 0.12")
    args = ap.parse_args()

    img = imread_u(args.image)
    if img is None:
        raise SystemExit("读取图像失败: " + args.image)
    h, w = img.shape[:2]

    if args.from_json:
        # 复用 ocr_protect 已经跑过的那一遍全页 OCR（同图、同 det_side=1600），
        # 省掉一次约 3.6 秒的识别；后续过滤逻辑完全不变。
        with open(args.from_json, "r", encoding="utf-8") as f:
            d = json.load(f)
        result = [[np.array(b, dtype=np.float32), "", float(s)]
                  for b, s in zip(d.get("boxes", []), d.get("scores", []))]
        print(f"[文字框] 复用已有 OCR 结果 {len(result)} 框，跳过识别", flush=True)
    else:
        engine = get_ocr(args.det_side)
        result, _ = engine(img)

    mask = np.zeros((h, w), np.uint8)
    blue = None
    if args.blue:
        blue = imread_u(args.blue, cv2.IMREAD_GRAYSCALE)
        if blue is not None and blue.shape[:2] != (h, w):
            blue = cv2.resize(blue, (w, h), interpolation=cv2.INTER_NEAREST)
    n = 0
    n_hand = 0
    if result:
        for item in result:
            box, score = np.array(item[0], dtype=np.float32), float(item[2])
            if score < args.min_score:
                continue
            if args.shrink_y > 0:
                ys = box[:, 1]
                cy = (ys.min() + ys.max()) / 2.0
                half = (ys.max() - ys.min()) / 2.0 * (1.0 - args.shrink_y)
                box[:, 1] = np.clip(np.where(ys < cy, cy - half, cy + half), 0, h - 1)
            bi = box.astype(np.int32)
            if blue is not None:
                # 只在框的外接矩形内统计蓝笔覆盖率：旧写法每个框都 new 一张
                # 全页 h*w 的 uint8（A4 扫描约 2000x2800 = 5.6MB），一页几十个框
                # 就是几百 MB 的反复分配
                x0 = int(max(0, bi[:, 0].min()))
                y0 = int(max(0, bi[:, 1].min()))
                x1 = int(min(w - 1, bi[:, 0].max())) + 1
                y1 = int(min(h - 1, bi[:, 1].max())) + 1
                if x1 > x0 and y1 > y0:
                    one = np.zeros((y1 - y0, x1 - x0), np.uint8)
                    cv2.fillPoly(one, [bi - np.array([[x0, y0]], np.int32)], 1)
                    area = int(one.sum())
                    if area:
                        bsub = (blue[y0:y1, x0:x1] > 0).astype(np.uint8)
                        cover = cv2.countNonZero(cv2.bitwise_and(one, bsub)) / area
                        if cover > args.max_blue:
                            n_hand += 1
                            continue  # 手写框，不保护
            cv2.fillPoly(mask, [bi], 255)
            n += 1

    if args.dilate > 0 and n:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                      (args.dilate * 2 + 1, args.dilate * 2 + 1))
        mask = cv2.dilate(mask, k)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    imwrite_u(args.out, mask)
    print(f"[文字框] {n} 个，剔除手写框 {n_hand} 个，覆盖 "
          f"{100.0 * (mask > 0).mean():.2f}% → {args.out}")


if __name__ == "__main__":
    main()
