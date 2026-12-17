# -*- coding: utf-8 -*-
"""
表格线质量检测 / 残余倾斜校正
用答题框的横竖线作为几何基准，量化评估矫正效果：
  - 水平线中位倾角（应接近 0°）
  - 垂直线中位倾角（应接近 90°）
  - 直线度（点到拟合线的 RMS 残差，越小越直）

用法:
  python line_check.py 图1.png 图2.png --outdir line_qa
  python line_check.py 图.png --refine 6.0        # 按线做二次校正并输出
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


# ---------------------------------------------------------------- IO
def imread_u(path):
    p = Path(path)
    buf = np.fromfile(str(p), dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def imwrite_u(path, img):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(p.suffix, img)
    if ok:
        buf.tofile(str(p))


# ---------------------------------------------------------------- 线检测
def detect_lines(img, min_len_ratio=0.12):
    """返回横线/竖线列表，每条含端点、角度、长度、直线度RMS。"""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 两种二值化取并集：Otsu 抓清晰线，自适应抓浅线/阴影下的线
    _, b_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    b_adapt = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 12
    )
    binary = cv2.bitwise_or(b_otsu, b_adapt)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))

    min_h = max(40, int(w * min_len_ratio))
    min_v = max(40, int(h * min_len_ratio * 0.6))

    kernels = {
        "h": cv2.getStructuringElement(cv2.MORPH_RECT, (min_h, 1)),
        "v": cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_v)),
    }

    out = {"h": [], "v": []}
    for kind, k in kernels.items():
        mask = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in cnts:
            x, y, ww, hh = cv2.boundingRect(c)
            if kind == "h":
                if ww < min_h or hh > max(10, ww * 0.10):
                    continue
            else:
                if hh < min_v or ww > max(10, hh * 0.10):
                    continue

            pts = c.reshape(-1, 2).astype(np.float32)
            if len(pts) < 10:
                continue
            vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
            ang = math.degrees(math.atan2(vy, vx))
            # 归一到 (-90, 90]
            while ang <= -90:
                ang += 180
            while ang > 90:
                ang -= 180

            # 点到线距离 RMS
            nx, ny = -vy, vx
            d = np.abs((pts[:, 0] - x0) * nx + (pts[:, 1] - y0) * ny)
            rms = float(np.sqrt(np.mean(d ** 2)))

            length = float(ww if kind == "h" else hh)
            out[kind].append({
                "bbox": [int(x), int(y), int(ww), int(hh)],
                "angle": round(ang, 2),
                "length": round(length, 1),
                "rms": round(rms, 2),
            })
    return out, binary


def wrap180(x):
    """把角度差归一到 (-90, 90]。"""
    x = (x + 90.0) % 180.0 - 90.0
    return 90.0 if x == -90.0 else x


def stats(lines, target_angle):
    """按长度加权统计角度偏差中位数、离散度和直线度。"""
    if not lines:
        return None
    devs = np.array([wrap180(l["angle"] - target_angle) for l in lines])
    ws = np.array([l["length"] for l in lines])
    rms = np.array([l["rms"] for l in lines])

    order = np.argsort(devs)
    devs_s, ws_s = devs[order], ws[order]
    cum = np.cumsum(ws_s)
    med = float(devs_s[np.searchsorted(cum, cum[-1] / 2)])

    return {
        "count": len(lines),
        "angle_median": round(wrap180(target_angle + med), 2),
        "angle_dev_median": round(med, 2),
        "angle_std": round(float(np.std(devs)), 2),
        "rms_mean": round(float(np.average(rms, weights=ws)), 2),
        "length_total": int(ws.sum()),
    }


# ---------------------------------------------------------------- 二次校正
def refine_by_lines(img, max_deg=6.0):
    """用横竖线的中位倾角做旋转 + 剪切校正，返回(新图, 参数)。"""
    h, w = img.shape[:2]
    lines, _ = detect_lines(img)
    sh = stats(lines["h"], 0.0)
    sv = stats(lines["v"], 90.0)
    if sh is None or sh["count"] < 2:
        return img, {"applied": False, "reason": "横线不足"}

    rot = sh["angle_median"]  # 需要反向旋转的角度
    if abs(rot) > max_deg:
        return img, {"applied": False, "reason": f"角度异常 {rot}"}

    # 剪切：垂直线偏离 90° 的量（rotate 后残留的梯形/剪切）
    shear_deg = 0.0
    if sv is not None and sv["count"] >= 2:
        shear_deg = sv["angle_median"] - 90.0
        if abs(shear_deg) > max_deg:
            shear_deg = 0.0

    M = cv2.getRotationMatrix2D((w / 2, h / 2), rot, 1.0)
    # 叠加剪切：x' += y * tan(shear)
    S = np.array([[1, math.tan(math.radians(shear_deg)), 0],
                  [0, 1, 0]], dtype=np.float64)
    M3 = np.vstack([M, [0, 0, 1]])
    S3 = np.vstack([S, [0, 0, 1]])
    Mf = (M3 @ S3)[:2]

    out = cv2.warpAffine(img, Mf, (w, h), flags=cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    return out, {"applied": True, "rotate_deg": round(rot, 3),
                 "shear_deg": round(shear_deg, 3)}


# ---------------------------------------------------------------- 可视化
def draw_overlay(img, lines, path):
    dbg = img.copy()
    for l in lines["h"]:
        x, y, ww, hh = l["bbox"]
        cv2.rectangle(dbg, (x, y), (x + ww, y + hh), (0, 0, 255), 2)
    for l in lines["v"]:
        x, y, ww, hh = l["bbox"]
        cv2.rectangle(dbg, (x, y), (x + ww, y + hh), (255, 0, 0), 2)
    imwrite_u(path, dbg)


def refine_by_frame(img):
    """用最外层答题框的横竖线交点定四角，把它拉成标准矩形（用线条代替定位块）。"""
    h, w = img.shape[:2]
    lines, _ = detect_lines(img)
    hs = [l for l in lines["h"] if l["length"] > w * 0.45]
    vs = [l for l in lines["v"] if l["length"] > h * 0.25]
    if len(hs) < 2 or len(vs) < 2:
        return img, {"applied": False, "reason": f"线不足 h={len(hs)} v={len(vs)}"}

    hs.sort(key=lambda l: l["bbox"][1])
    vs.sort(key=lambda l: l["bbox"][0])
    top, bot = hs[0], hs[-1]
    left, right = vs[0], vs[-1]

    def cy(l):
        return l["bbox"][1] + l["bbox"][3] / 2

    def cx(l):
        return l["bbox"][0] + l["bbox"][2] / 2

    src = np.array([
        [cx(left), cy(top)],
        [cx(right), cy(top)],
        [cx(right), cy(bot)],
        [cx(left), cy(bot)],
    ], dtype=np.float32)

    W = int(round((top["length"] + bot["length"]) / 2))
    H = int(round((left["length"] + right["length"]) / 2))
    if W < w * 0.3 or H < h * 0.3:
        return img, {"applied": False, "reason": "框过小"}

    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)

    pad = 24
    out = cv2.warpPerspective(img, M, (W + pad * 2, H + pad * 2), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    return out, {"applied": True, "src": src.astype(int).tolist(), "size": [W, H]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--outdir", default="line_qa")
    ap.add_argument("--refine", type=float, default=None,
                    help="对每张图做按线二次校正，参数为最大角度阈值")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    report = {}
    print(f"{'图像':30s} {'横数':>4s} {'横角°':>7s} {'横散布':>7s} {'直度':>6s} "
          f"{'竖数':>4s} {'竖角°':>7s} {'竖散布':>7s} {'直度':>6s}")
    print("-" * 96)

    for p in args.images:
        img = imread_u(p)
        if img is None:
            print("读取失败:", p)
            continue
        # 文件名带上父目录，避免不同目录同名图互相覆盖
        name = f"{Path(p).parent.name}__{Path(p).stem}"
        lines, _ = detect_lines(img)
        sh = stats(lines["h"], 0.0)
        sv = stats(lines["v"], 90.0)
        draw_overlay(img, lines, outdir / f"{name}_lines.png")

        def fmt(s):
            return ("-" * 7) if s is None else f"{s['angle_median']:7.2f}"

        def fmtr(s):
            return ("-" * 6) if s is None else f"{s['rms_mean']:6.2f}"

        def fmts(s):
            return ("-" * 7) if s is None else f"{s['angle_std']:7.2f}"

        print(f"{name:30s} {len(lines['h']):4d} {fmt(sh)} {fmts(sh)} {fmtr(sh)} "
              f"{len(lines['v']):4d} {fmt(sv)} {fmts(sv)} {fmtr(sv)}")

        report[name] = {"h": sh, "v": sv}

        if args.refine:
            fixed, params = refine_by_lines(img, args.refine)
            if params.get("applied"):
                imwrite_u(outdir / f"{name}_refined.png", fixed)
                l2, _ = detect_lines(fixed)
                sh2 = stats(l2["h"], 0.0)
                sv2 = stats(l2["v"], 90.0)
                print(f"{'  └ 旋转校正':30s} {len(l2['h']):4d} {fmt(sh2)} {fmts(sh2)} {fmtr(sh2)} "
                      f"{len(l2['v']):4d} {fmt(sv2)} {fmts(sv2)} {fmtr(sv2)}   "
                      f"(rot={params['rotate_deg']}°, shear={params['shear_deg']}°)")
                report[name]["refined"] = {"h": sh2, "v": sv2, "params": params}
            else:
                print(f"  └ 未校正: {params.get('reason')}")

            framed, fp = refine_by_frame(img)
            if fp.get("applied"):
                imwrite_u(outdir / f"{name}_framed.png", framed)
                l3, _ = detect_lines(framed)
                sh3 = stats(l3["h"], 0.0)
                sv3 = stats(l3["v"], 90.0)
                print(f"{'  └ 答题框校正':30s} {len(l3['h']):4d} {fmt(sh3)} {fmts(sh3)} {fmtr(sh3)} "
                      f"{len(l3['v']):4d} {fmt(sv3)} {fmts(sv3)} {fmtr(sv3)}   "
                      f"(框={fp['size'][0]}x{fp['size'][1]})")
                report[name]["framed"] = {"h": sh3, "v": sv3, "params": fp}
            else:
                print(f"  └ 框校正跳过: {fp.get('reason')}")

    (outdir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n报告:", (outdir / "report.json").resolve())


if __name__ == "__main__":
    main()
