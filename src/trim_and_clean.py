# -*- coding: utf-8 -*-
"""
成品后处理：裁掉桌面/灰边 + 清除大面积纸面污渍
用法: python trim_and_clean.py 输入.png --out 输出.png [--pad 18] [--stain]
"""
import argparse
from pathlib import Path

import sysenv

sysenv.apply()

import cv2
import numpy as np


def imread_u(path):
    buf = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def imwrite_u(path, img):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(p.suffix if p.suffix else ".png", img)
    if ok:
        buf.tofile(str(p))


def trim_paper(img, pad=18, min_area_ratio=0.25):
    """用亮度分割找纸面主体并裁切，去掉桌边/阴影。"""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 纸面亮，桌面/背景暗；Otsu 分出亮区
    _, bright = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    cnts, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return img, {"trimmed": False, "reason": "无轮廓"}

    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < min_area_ratio * w * h:
        return img, {"trimmed": False, "reason": "纸面过小"}

    x, y, ww, hh = cv2.boundingRect(c)
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(w, x + ww + pad), min(h, y + hh + pad)
    out = img[y0:y1, x0:x1].copy()
    return out, {"trimmed": True, "box": [int(x0), int(y0), int(x1), int(y1)],
                 "size": [int(x1 - x0), int(y1 - y0)]}


def clean_stains(img, min_gray=150, max_gray=252, open_k=31,
                 min_area_ratio=0.0025):
    """清大面积浅灰污渍：大核开运算只留下成片灰块（细笔画会被滤掉）。"""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    m = ((gray >= min_gray) & (gray <= max_gray)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k + 10,) * 2))

    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    region = np.zeros((h, w), np.uint8)
    kept = 0
    for c in cnts:
        if cv2.contourArea(c) < min_area_ratio * w * h:
            continue
        kept += 1
        cv2.drawContours(region, [c], -1, 255, -1)

    if kept == 0:
        return img, {"stains_removed": 0, "area_ratio": 0.0}

    # 区域内整块提亮到白；深色笔画（<140）保留
    region = cv2.dilate(region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    fill = (region > 0) & (gray >= 140)
    out = img.copy()
    out[fill] = (255, 255, 255)

    return out, {"stains_removed": kept,
                 "area_ratio": round(float(fill.mean() * 100), 3)}


def whiten_border(img, ratio=0.018, dark_keep=140):
    """把页面四周的纸边灰带提亮到白，深色笔画保留。"""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    band = np.zeros((h, w), np.uint8)
    n = max(4, int(w * ratio))
    m = max(4, int(h * ratio))
    band[:m, :] = 255
    band[h - m:, :] = 255
    band[:, :n] = 255
    band[:, w - n:] = 255
    fill = (band > 0) & (gray >= dark_keep)
    out = img.copy()
    out[fill] = (255, 255, 255)
    return out, {"border_whitened": round(float(fill.mean() * 100), 3)}


def peel_edge_line(img, near=0.14, min_len=0.10, max_tilt=0.18, isolate=14):
    """擦掉贴边的整页边线（拍照时带进来的纸边、装订暗边）。

    判据：一条接近与图边平行、够长、紧贴边缘、且两侧是空白的细线。
    页面里的框线/表格线两侧都有内容，不会被误判；这条线如果留着，
    成品页边上会挂一根黑杠，看起来像没处理干净。
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bw = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)[1]
    # 页边线常被纸面反光打断成几段，先做纵向闭运算把断点连起来再找
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (3, 41)))
    out = img.copy()
    wiped = 0
    try:
        lines = cv2.HoughLinesP(bw, 1, np.pi / 360, threshold=60,
                                minLineLength=int(min_len * h), maxLineGap=12)
    except cv2.error:
        lines = None
    if lines is None or not len(lines):
        return out, {"edge_lines": 0, "size": [w, h]}

    mask = np.zeros((h, w), np.uint8)
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        dx, dy = abs(int(x2) - int(x1)), abs(int(y2) - int(y1))
        # 近竖直：x∈页边带；近水平：y∈页边带
        if dy >= dx:
            if dx > max_tilt * dy or dy < min_len * h:
                continue
            xm = (x1 + x2) // 2
            if not (xm < near * w or xm > (1 - near) * w):
                continue
        else:
            if dy > max_tilt * dx or dx < min_len * w:
                continue
            ym = (y1 + y2) // 2
            if not (ym < near * h or ym > (1 - near) * h):
                continue
        # 隔离性：沿线两侧各 isolate 像素内，除这条线外几乎没有墨迹
        n = int(max(dx, dy)) + 1
        xs = np.clip(np.linspace(x1, x2, n).round().astype(int), 0, w - 1)
        ys = np.clip(np.linspace(y1, y2, n).round().astype(int), 0, h - 1)
        if dy >= dx:
            lo = np.clip(xs - isolate, 0, w - 1)
            hi = np.clip(xs + isolate, 0, w - 1)
            band = np.array([bw[ys, lo], bw[ys, hi]])
        else:
            lo = np.clip(ys - isolate, 0, h - 1)
            hi = np.clip(ys + isolate, 0, h - 1)
            band = np.array([bw[lo, xs], bw[hi, xs]])
        if band.mean() / 255.0 > 0.12:
            continue
        cv2.line(mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, 9)
        wiped += 1

    if wiped:
        # 只擦线本身及极近邻域，避免连带把附近的字削掉
        near_m = cv2.dilate(mask, cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (7, 7)))
        sel = (near_m > 0) & (gray < 235)
        # 沿线连通的白化：把该掩码内的墨迹整条涂白
        out[sel] = (255, 255, 255)
        out = cv2.inpaint(out, cv2.dilate(mask, np.ones((3, 3), np.uint8)),
                          3, cv2.INPAINT_TELEA)
    return out, {"edge_lines": wiped, "size": [w, h]}


def whiten_edge_bands(img, band=0.09, cover=0.35, lo=195, hi=252):
    """擦掉贴着左右页边的浅灰竖带：装订影、纸边卷曲、扫进来的邻页边缘。

    这类东西灰度在 200 上下，比手写浅得多，用暗度判据抓不到；但它们的形态很
    固定——紧贴页边、纵向贯穿大半页、而且很窄。只对落在页边带里的这类列生效，
    页面里的表格竖线两侧有内容、也不会整列都落在这个灰度区间。
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bandmask = ((gray >= lo) & (gray <= hi)).astype(np.uint8)
    out = img.copy()
    n = max(6, int(w * band))
    hit = 0
    for x in list(range(0, n)) + list(range(w - n, w)):
        col = bandmask[:, x]
        if col.mean() >= cover:
            sel = col > 0
            out[sel, x] = (255, 255, 255)
            hit += 1
    return out, {"edge_band_cols": hit}


def whiten_faint(img, lo=200, hi=250, near_dark=3, min_area=150, max_gray_keep=150,
                 thin_ratio=8.0, min_fill=0.10):
    """把页面上的浅灰脏底（框线阴影、透写、纸痕）推到纯白。

    只动「比纸略暗、又远不如图文深」的那一档灰度，并且避开深笔画周边，
    免得把字的灰边削掉、笔画变细。目标是让成品看起来像一张干净的空白卷。

    几何题的图形线常常印得很淡（灰度落在这一档里），但它们细长、连续，
    和成片的脏底形态完全不同，所以细长且填充率低的连通域一律跳过不擦。
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    band = ((gray >= lo) & (gray <= hi)).astype(np.uint8)
    dark = (gray < max_gray_keep).astype(np.uint8)
    if near_dark > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                      (2 * near_dark + 1,) * 2)
        dark = cv2.dilate(dark, k)
    band[dark > 0] = 0
    band = cv2.morphologyEx(band, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    band = cv2.morphologyEx(band, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    num, lab, stats, _ = cv2.connectedComponentsWithStats(band, 8)
    out = img.copy()
    cnt = 0
    min_long = 0.015 * max(w, h)
    for i in range(1, num):
        a = stats[i, cv2.CC_STAT_AREA]
        if a < min_area:
            continue
        bw_ = stats[i, cv2.CC_STAT_WIDTH]
        bh_ = stats[i, cv2.CC_STAT_HEIGHT]
        long_side, short_side = max(bw_, bh_), max(1, min(bw_, bh_))
        if long_side > min_long and long_side > short_side * thin_ratio:
            continue
        if a / float(bw_ * bh_) < min_fill:
            continue
        # 只擦该连通域里「确实是浅灰」的像素，深笔画不动
        sel = (lab == i) & (gray >= lo) & (gray <= hi)
        out[sel] = (255, 255, 255)
        cnt += 1
    return out, {"faint_cleaned": cnt}


def whiten_specks(img, gray_min=236, max_area=400, near_dark=2, max_thick=7):
    """清掉纸面上孤立的极淡散点与断线（复印噪点、纸纹残渣）。

    和 whiten_faint 的分工：那个按「浅灰连通域」整块推白，会误伤浅印图形，
    所以留了细长豁免；这里只吃「面积小、厚度薄、四周没有深笔画」的孤立点，
    是纸面级的最后一道工序，动不到任何成形的笔画或线框。
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    band = ((gray >= gray_min) & (gray < 253)).astype(np.uint8)
    if not band.any():
        return img, {"specks": 0}
    dark = (gray < 200).astype(np.uint8)
    if near_dark > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                      (2 * near_dark + 1,) * 2)
        dark = cv2.dilate(dark, k)
    band[dark > 0] = 0
    num, lab, stats, _ = cv2.connectedComponentsWithStats(band, 8)
    out = img.copy()
    # 先用一张「该清哪些连通域」的布尔表，最后一次性染色。
    # 早期写法是逐块 out[lab == i] = 255，每块都要扫一遍全图：
    # 十万块 × 四百万像素，一页能跑十几分钟，等于卡死。
    keep = np.zeros(num, dtype=bool)
    for i in range(1, num):
        a = stats[i, cv2.CC_STAT_AREA]
        if a > max_area:
            continue
        bw_ = stats[i, cv2.CC_STAT_WIDTH]
        bh_ = stats[i, cv2.CC_STAT_HEIGHT]
        if min(bw_, bh_) > max_thick:
            continue
        keep[i] = True
    cnt = int(keep.sum())
    if cnt:
        out[keep[lab] & (gray >= gray_min)] = (255, 255, 255)
    return out, {"specks": cnt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pad", type=int, default=18)
    ap.add_argument("--stain", action="store_true", default=True)
    ap.add_argument("--no-stain", dest="stain", action="store_false")
    ap.add_argument("--border", action="store_true", default=False,
                    help="四周纸边描白；会伤到靠近页边的浅色 logo，默认关闭")
    ap.add_argument("--no-border", dest="border", action="store_false")
    ap.add_argument("--edge-line", dest="edge_line", action="store_true", default=True,
                    help="撕掉贴边的整页边线（默认开）")
    ap.add_argument("--no-edge-line", dest="edge_line", action="store_false")
    ap.add_argument("--stain-min-gray", type=int, default=150)
    ap.add_argument("--stain-min-area", type=float, default=0.0025)
    ap.add_argument("--faint", action="store_true", default=True,
                    help="浅灰脏底推白（框线阴影、透写），让成品像空白卷")
    ap.add_argument("--no-faint", dest="faint", action="store_false")
    ap.add_argument("--specks", action="store_true", default=True,
                    help="清纸面孤立极淡散点/断线（最后一道）")
    ap.add_argument("--no-specks", dest="specks", action="store_false")
    args = ap.parse_args()

    img = imread_u(args.image)
    img, info0 = peel_edge_line(img) if args.edge_line else (img, {})
    if args.edge_line:
        print("边线剥离:", info0)
    img, info1 = trim_paper(img, pad=args.pad)
    print("裁边:", info1)
    if args.stain:
        img, info2 = clean_stains(img, min_gray=args.stain_min_gray,
                                 min_area_ratio=args.stain_min_area)
        print("去污渍:", info2)
    if args.faint:
        img, info2b = whiten_faint(img)
        print("浅灰净化:", info2b)
        img, info2c = whiten_edge_bands(img)
        print("页边净化:", info2c)
    if args.specks:
        img, info2d = whiten_specks(img)
        print("散点净化:", info2d)
    if args.border:
        img, info3 = whiten_border(img)
        print("边缘描白:", info3)
    imwrite_u(args.out, img)
    print("输出:", Path(args.out).resolve())


if __name__ == "__main__":
    main()
