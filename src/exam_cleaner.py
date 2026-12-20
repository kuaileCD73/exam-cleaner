# -*- coding: utf-8 -*-
"""
试卷拍批还原 - 阶段1
流程: 页面检测/透视矫正 -> 双页中缝切分 -> 白平衡/去阴影/CLAHE增强
      -> HSV红笔检测 -> inpaint擦除 -> A4画布 -> PNG/PDF导出

用法:
  python exam_cleaner.py 输入.jpg --out output
  python exam_cleaner.py 输入.jpg --split auto      # auto(默认)/left/right/none
  python exam_cleaner.py 输入.jpg --split-x 0.52    # 手动指定中缝比例
  python exam_cleaner.py 输入.jpg --no-red          # 不擦红笔
  python exam_cleaner.py 输入.jpg --corners 60,120,1660,100,1650,1230,40,1240
"""
import argparse
import math
import subprocess
import sys
from pathlib import Path

import sysenv

sysenv.apply()

import cv2
import numpy as np
import img2pdf


# ---------- 中文路径读写 ----------
def imread_u(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"无法读取图片: {path}")
    return img


def imwrite_u(path, img):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix if path.suffix else ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise RuntimeError(f"编码失败: {path}")
    buf.tofile(str(path))


# ---------- 透视矫正 ----------
def order_points(pts):
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # 左上
    rect[2] = pts[np.argmax(s)]  # 右下
    d = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(d)]  # 右上
    rect[3] = pts[np.argmax(d)]  # 左下
    return rect


def _outside_stroke(img, pts, shrink=25):
    """四边形内外的「笔画密度」，用来判断这个框是不是把页面切小了。

    手机拍摊开的书页，纸铺满画面，页面里的深色图标（勾选框、题号底块、页码圈）
    连成的四边形面积能到 70% 以上、离画幅角也近，前两道闸门拦不住。但真正的
    定位块只出现在「四周是空白」的扫描件上，框外几乎不含笔画；框偏小的话，
    框外一定还压着成片的正文。所以直接量框外的笔画密度。
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [pts.astype(np.int32)], 255)
    mask = cv2.erode(mask, np.ones((shrink, shrink), np.uint8))
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17)))
    ink = (bh > 28) & (gray < 210)
    inside = float(ink[mask > 0].mean()) if (mask > 0).any() else 0.0
    outside = float(ink[mask == 0].mean())
    return outside, inside


def detect_markers(img, debug_path=None):
    """优先检测试卷四角的黑色定位方块，返回排序后的角点。"""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY_INV)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    opened = cv2.morphologyEx(th, cv2.MORPH_OPEN, k)
    cnts, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    cands = []
    for c in cnts:
        x, y, ww, hh = cv2.boundingRect(c)
        if 10 <= ww <= 70 and 10 <= hh <= 70 and 0.55 <= ww / max(hh, 1) <= 1.8:
            # 只排除「连成一整片的涂黑」：单块面积过大才可疑；
            # 小尺寸实心块反而是标准定位块，不能因为内部全黑就丢掉
            if ww * hh > 2500:
                continue
            cx, cy = x + ww / 2, y + hh / 2
            if (cx < 0.20 * w or cx > 0.80 * w) and (cy < 0.20 * h or cy > 0.80 * h):
                cands.append((cx, cy))

    # 至少要 4 个明显不同的候选点，否则宁可走轮廓检测
    diag = math.hypot(w, h)
    uniq = []
    for cx, cy in cands:
        if all(math.hypot(cx - ux, cy - uy) > 0.08 * diag for ux, uy in uniq):
            uniq.append((cx, cy))
    if len(uniq) < 4:
        return None, None
    cands = uniq

    corners = {}
    for name, (qx, qy) in {"tl": (0, 0), "tr": (w, 0), "br": (w, h), "bl": (0, h)}.items():
        best, bd = None, 1e18
        for cx, cy in cands:
            d = (cx - qx) ** 2 + (cy - qy) ** 2
            if d < bd:
                bd, best = d, (cx, cy)
        if best:
            corners[name] = best

    if len(corners) == 4 and len(set(corners.values())) == 4:
        pts = np.array([corners["tl"], corners["tr"], corners["br"], corners["bl"]],
                       dtype=np.float32)
        # 四边形合理性：面积占比够大，且不是退化四边形
        area = abs(cv2.contourArea(pts))
        if area < 0.25 * w * h:
            return None, None
        # 面积占比是这条通路的关键闸门：定位块是给「纸几乎拍满画面」的扫描场景用的，
        # 四个黑块应该就是纸的四个角。纸只占 2/3 画面时，找到的"四个块"几乎必然
        # 是页面里的深色图标——题号底色、勾选框、页码圆圈，它们的连线会把页面
        # 四边各切掉一截，这也是「左右内容缺一条」的来源。宁可放弃这条通路。
        frac = area / float(w * h)
        if frac < 0.70:
            print(f"  [矫正] 角标记疑似误检(面积占比 {frac*100:.0f}% < 70%)，改走纸面分割")
            return None, None
        # 角点到画幅四角的距离也不能太远，超过 16% 对角线说明角不在画面边上
        quad = [(0, 0), (w, 0), (w, h), (0, h)]
        if max(math.hypot(p[0] - q[0], p[1] - q[1]) for p, q in zip(pts, quad)) > 0.16 * diag:
            print("  [矫正] 角标记离画面边过远，改走纸面分割")
            return None, None
        # 第三道闸门：框外不该再有成片正文。真实的定位块在扫描件上，框外是白边；
        # 框偏小时框外一定还压着正文，warp 之后那块内容就永久没了（右下角缺一块）。
        out_ink, in_ink = _outside_stroke(img, pts)
        if out_ink > 0.006 and out_ink > 0.22 * in_ink:
            print(f"  [矫正] 角标记框外仍有正文(外{out_ink*100:.2f}% / 内{in_ink*100:.2f}%)，"
                  f"判定框偏小，改走纸面分割")
            return None, None
        if debug_path:
            dbg = img.copy()
            for i, (x, y) in enumerate(pts.astype(int)):
                cv2.circle(dbg, (x, y), 15, (0, 255, 0), 4)
                cv2.putText(dbg, str(i), (x + 20, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
            imwrite_u(debug_path, dbg)
        return order_points(pts), "四角定位块"
    return None, None


def detect_page(img, debug_path=None):
    h, w = img.shape[:2]

    # 1) 四角黑色定位块（印刷定位卷最准）
    pts, method = detect_markers(img, debug_path)
    if pts is not None:
        print(f"  [矫正] 检测方式: {method}, 角点: {pts.astype(int).tolist()}")
        return pts, method

    # 2) 纸面亮度分割（对桌面背景、无明显纸边的拍照最稳）
    pts = detect_by_paper(img, debug_path)
    if pts is not None:
        pts = order_points(pts)
        print(f"  [矫正] 检测方式: 纸面分割, 角点: {pts.astype(int).tolist()}")
        return pts, "纸面分割"

    # 3) Canny 轮廓
    pts = detect_by_contour(img, debug_path, fallback=False)
    if pts is not None:
        print(f"  [矫正] 检测方式: 轮廓四边形, 角点: {pts.astype(int).tolist()}")
        return pts, "轮廓四边形"

    # 4) 放弃定位：整图原样，交给增强
    pts = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    print(f"  [矫正] 检测方式: 整图回退（未识别出纸面）")
    return pts, "整图回退"


def detect_by_paper(img, debug_path=None):
    """按亮度把纸面从桌面里分出来，取最大亮区的四边形。失败返回 None。"""
    h, w = img.shape[:2]
    scale = 1000.0 / max(h, w)
    small = cv2.resize(img, (int(w * scale), int(h * scale)))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    thr, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (31, 31)))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))

    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    area_ratio = cv2.contourArea(c) / float(bw.shape[0] * bw.shape[1])
    if area_ratio < 0.25 or area_ratio > 0.99:
        return None

    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.02 * peri, True)
    if len(approx) == 4:
        quad = approx.reshape(4, 2).astype(np.float32)
    else:
        quad = cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32)

    # 四边形内外亮度差校验：纸面要明显比周围亮
    mask = np.zeros(gray.shape, np.uint8)
    cv2.fillPoly(mask, [quad.astype(np.int32)], 255)
    inner = cv2.mean(gray, mask=mask)[0]
    outer = cv2.mean(gray, mask=cv2.bitwise_not(mask))[0]
    if inner < 150 or (inner - outer) < 20:
        return None

    # 内容覆盖校验：光照从左到右或从上到下渐变时，Otsu 会只切出亮的那一半纸面，
    # 暗的一侧（常带题号）被判成桌面，透视矫正直接把整列裁掉。
    # 这里要求四边形包住墨迹的「有效包围盒」——注意是有效包围盒而不是全部墨迹：
    # 桌面上零散的暗斑也算墨迹，用它判断会把正常的纸面框全盘否掉，
    # 结果连透视矫正都做不了，整页歪着出来。
    ink = ink_map(gray)
    bb = ink_bbox(ink)
    if bb is not None:
        bx0, by0, bx1, by1 = bb
        sh, sw = gray.shape[:2]
        tol = 0.012 * max(sh, sw)
        qx0, qy0 = float(quad[:, 0].min()), float(quad[:, 1].min())
        qx1, qy1 = float(quad[:, 0].max()), float(quad[:, 1].max())
        # 方向：四边形比内容包围盒「更靠里」= 裁掉了内容
        missed = (max(0.0, qx0 - bx0) + max(0.0, qy0 - by0)
                  + max(0.0, bx1 - qx1) + max(0.0, by1 - qy1))
        if missed > tol:
            ctr = quad.mean(axis=0)
            grown = None
            for f in (1.02, 1.05, 1.10, 1.15, 1.22, 1.32, 1.45):
                q2 = ctr + (quad - ctr) * f
                q2[:, 0] = np.clip(q2[:, 0], 0, sw - 1)
                q2[:, 1] = np.clip(q2[:, 1], 0, sh - 1)
                if (q2[:, 0].min() <= bx0 + tol and q2[:, 1].min() <= by0 + tol
                        and q2[:, 0].max() >= bx1 - tol
                        and q2[:, 1].max() >= by1 - tol):
                    grown = q2
                    break
            if grown is None:
                print(f"  [矫正] 纸面框漏掉内容(缺 {missed:.0f}px)，"
                      f"亮度分割不可信，改用其他检测方式")
                return None
            quad = grown
            print(f"  [矫正] 纸面框内缩(漏内容 {missed:.0f}px)，已外扩保住整页")

    # 宽高比合理性（纸是长条矩形，排除把整片桌面框进来）
    xs, ys = quad[:, 0], quad[:, 1]
    bw_, bh_ = xs.max() - xs.min(), ys.max() - ys.min()
    if bw_ < 20 or bh_ < 20:
        return None
    ar = max(bw_, bh_) / max(1.0, min(bw_, bh_))
    if ar > 2.2:
        return None

    pts = quad / scale

    # 若四角几乎等于图像四角（纸面就是整幅），视为「无可矫正」：
    # 走 warp 只会引入插值倾斜，交给整图回退即可
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    d = np.linalg.norm(order_points(pts) - corners, axis=1).mean()
    if d < 0.02 * min(h, w):
        print(f"  [矫正] 纸面即整幅（角点偏差 {d:.0f}px），按整图处理")
        return None

    if debug_path:
        dbg = img.copy()
        cv2.polylines(dbg, [pts.astype(int)], True, (0, 0, 255), 4)
        imwrite_u(debug_path, dbg)

    print(f"  [矫正] 纸面: 面积{area_ratio*100:.0f}% 内{inner:.0f}/外{outer:.0f} 比例{ar:.2f}")
    return pts


def detect_by_contour(img, debug_path=None, fallback=True):
    """只做轮廓检测（用于 UVDoc 已矫正的图：定位块可能变形，不能再按方块找）。"""
    h, w = img.shape[:2]
    scale = 1000.0 / w
    small = cv2.resize(img, (1000, int(h * scale)))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(gray, 30, 100)
    edged = cv2.dilate(edged, np.ones((5, 5), np.uint8), iterations=2)

    cnts, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:5]

    page = None
    for c in cnts:
        area_ratio = cv2.contourArea(c) / (1000 * small.shape[0])
        if area_ratio < 0.45:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            page = approx.reshape(4, 2).astype(np.float32) / scale
            break

    if page is None:
        if not fallback:
            return None
        # 回退: 整图四角
        page = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        method = "整图回退"
    else:
        method = "轮廓四边形"

    pts = order_points(page)

    if debug_path:
        dbg = img.copy()
        cv2.polylines(dbg, [pts.astype(int)], True, (0, 0, 255), 4)
        for i, (x, y) in enumerate(pts.astype(int)):
            cv2.circle(dbg, (x, y), 12, (0, 255, 0), -1)
            cv2.putText(dbg, str(i), (x + 15, y - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        imwrite_u(debug_path, dbg)

    print(f"  [矫正] 检测方式: {method}, 角点: {pts.astype(int).tolist()}")
    return pts


def run_uvdoc(img, in_path, out_dir, unwarp_python=None):
    """调用独立环境里的 UVDoc 做几何去弯折，返回矫正后的图像。"""
    root = Path(__file__).resolve().parent.parent
    py = Path(unwarp_python) if unwarp_python else root / ".venv_paddle" / "Scripts" / "python.exe"
    script = root / "src" / "uvdoc_unwarp.py"
    if not py.exists():
        raise SystemExit(
            f"未找到 UVDoc 环境: {py}\n"
            "请先创建 .venv_paddle 并安装: paddlepaddle + paddleocr"
        )

    out_img = out_dir / "debug_00_uvdoc.png"
    cmd = [str(py), str(script), str(in_path), "--out", str(out_img)]
    print(f"  [UVDoc] 几何矫正中: {py.name} ...")
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    if proc.returncode != 0 or not out_img.exists():
        print(proc.stdout[-800:] if proc.stdout else "")
        print(proc.stderr[-800:] if proc.stderr else "")
        raise SystemExit("UVDoc 矫正失败，详见上方日志。")

    unwarped = imread_u(out_img)
    print(f"  [UVDoc] 完成 {unwarped.shape[1]}x{unwarped.shape[0]}")
    return unwarped


def ink_map(gray, sigma=None, th=25):
    """局部对比度墨迹图：比周边纸底暗 th 以上的像素。

    裁边类操作都以它为硬约束——纸上内容一律不许被裁掉。
    """
    g = gray.astype(np.float32)
    if sigma is None:
        sigma = max(9.0, min(gray.shape) / 40.0)
    bg = cv2.GaussianBlur(g, (0, 0), sigmaX=sigma, sigmaY=sigma)
    m = ((bg - g) > th).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def ink_bbox(ink, th=0.004):
    """墨迹的有效包围盒（按行列投影取，忽略桌面纹理这类零散噪点）。

    直接用「全部墨迹像素」判断会被桌面上几粒暗斑骗到，这里要求某一列/行
    至少有 th 比例的墨迹才算「有内容」，只保留成片的内容区。
    """
    h, w = ink.shape
    col, row = ink.mean(axis=0), ink.mean(axis=1)
    xs, ys = np.where(col > th)[0], np.where(row > th)[0]
    if len(xs) == 0 or len(ys) == 0:
        return None
    return int(xs[0]), int(ys[0]), int(xs[-1]), int(ys[-1])


def ink_cover(quad, ink):
    """四边形框住的墨迹占全图墨迹的比例。"""
    h, w = ink.shape
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.asarray(quad, np.int32)], 255)
    tot = float(ink.sum())
    if tot <= 0:
        return 1.0
    return float((ink & (mask > 0)).sum()) / tot


def trim_to_paper(img, pad=10, min_shrink=0.005):
    """按亮度找纸面主体并裁掉桌面/阴影；整幅基本就是纸时不动。"""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, bright = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    cnts, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return img
    c = max(cnts, key=cv2.contourArea)
    x, y, ww, hh = cv2.boundingRect(c)
    if ww < 0.25 * w or hh < 0.25 * h:
        return img
    # 几乎占满整幅就不裁，避免误切
    if ww > (1 - min_shrink) * w and hh > (1 - min_shrink) * h:
        return img
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(w, x + ww + pad), min(h, y + hh + pad)
    # 内容保护：纸面轮廓只按亮度圈，光照不均时会把带字的一侧当成桌面。
    # 框外的墨迹一旦超过 2%，说明裁的是内容而不是桌面，直接放弃裁切。
    ink = ink_map(gray)
    tot = float(ink.sum())
    if tot > 0:
        keep = float(ink[y0:y1, x0:x1].sum())
        if (tot - keep) / tot > 0.02:
            print(f"  [裁边] 框外仍有 {(tot - keep) / tot * 100:.1f}% 内容，放弃裁切")
            return img
    print(f"  [裁边] {w}x{h} -> {x1-x0}x{y1-y0}")
    return img[y0:y1, x0:x1].copy()


def scan_paper_bounds(img, ratio_th=0.55, max_frac=0.18, run=3):
    """在矫正后的正视图上逐边扫描，找真正的纸边。
    桌面/手指所在的行列白色占比很低，纸内部即使有文字也仍以白为主。"""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    t = max(140, int(np.percentile(gray, 35)))
    white = (gray > t).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, k)

    colr = white.mean(axis=0)
    rowr = white.mean(axis=1)

    def first_from(vec, lo, hi, step):
        cnt = 0
        i = lo
        while (i < hi) if step > 0 else (i >= hi):
            if vec[i] >= ratio_th:
                cnt += 1
                if cnt >= run:
                    return i - step * (run - 1)
            else:
                cnt = 0
            i += step
        return None

    mx = int(min(h, w) * max_frac)
    l = first_from(colr, 0, mx, 1)
    r = first_from(colr, w - 1, w - 1 - mx, -1)
    t_ = first_from(rowr, 0, mx, 1)
    b_ = first_from(rowr, h - 1, h - 1 - mx, -1)

    l = 0 if l is None else l
    t_ = 0 if t_ is None else t_
    r = w - 1 if r is None else r
    b_ = h - 1 if b_ is None else b_

    # 内容保护：扫描只问「这列够白吗」，纸边一侧的阴影列、装订暗带白色占比低
    # 却仍然有字（题号、"2."、页脚），按白占比裁就会整列内容消失。
    # 只要裁切带里落进了内容区，这条边就不裁。
    ink = ink_map(gray)
    bb = ink_bbox(ink, th=max(0.002, 2.0 / max(1, h)))
    if bb is not None:
        bx0, by0, bx1, by1 = bb
        guarded = []
        if l > 0 and bx0 < l:
            guarded.append(f"左{bx0}")
            l = 0
        if r < w - 1 and bx1 > r:
            guarded.append(f"右{bx1}")
            r = w - 1
        if t_ > 0 and by0 < t_:
            guarded.append(f"上{by0}")
            t_ = 0
        if b_ < h - 1 and by1 > b_:
            guarded.append(f"下{by1}")
            b_ = h - 1
        if guarded:
            print(f"  [纸边] 裁切带内有内容({','.join(guarded)})，对应边改为不裁")

    x0, y0 = max(0, l), max(0, t_)
    x1, y1 = min(w, r + 1), min(h, b_ + 1)
    if (x1 - x0) < 0.4 * w or (y1 - y0) < 0.4 * h:
        print("  [纸边] 扫描结果异常，放弃")
        return img
    if (x0, y0, x1, y1) == (0, 0, w, h):
        return img
    print(f"  [纸边] {w}x{h} -> {x1-x0}x{y1-y0} (l{x0} t{y0} r{w-x1} b{h-y1})")
    return img[y0:y1, x0:x1].copy()


def edge_trim(img, max_frac=0.06, dark_th=200):
    """从四边向内剥掉连续的暗边（桌面/装订阴影残留）。"""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mx = int(min(h, w) * max_frac) or 1
    t, b, l, r = 0, h, 0, w

    while t < mx and gray[t, :].mean() < dark_th:
        t += 1
    while (h - b) < mx and gray[b - 1, :].mean() < dark_th:
        b -= 1
    while l < mx and gray[:, l].mean() < dark_th:
        l += 1
    while (w - r) < mx and gray[:, r - 1].mean() < dark_th:
        r -= 1

    if (t, b, l, r) == (0, h, 0, w):
        return img
    print(f"  [剥边] {w}x{h} -> {r-l}x{b-t}")
    return img[t:b, l:r].copy()


def shrink_quad(pts, ratio=0.004):
    """把四边形朝质心收缩一点，剥掉贴着纸边带进来的桌面/手指/杂物。"""
    c = pts.mean(axis=0)
    return (c + (pts - c) * (1.0 - ratio)).astype(np.float32)


def warp_perspective(img, pts):
    tl, tr, br, bl = pts
    wA = math.hypot(*(tr - tl))
    wB = math.hypot(*(br - bl))
    hA = math.hypot(*(tr - br))
    hB = math.hypot(*(tl - bl))
    W = int(max(wA, wB))
    H = int(max(hA, hB))
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(pts, dst)
    return cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))


# ---------- 文本行水平精校 ----------
def _line_angle_list(gray, min_frac=0.15, max_deg=12.0):
    """检测文本行，给出倾角 + 一个"像不像印刷正文"的平整度分。

    返回 [(x_center, y_center, angle_deg, w, h, straight), ...]，straight 越大
    说明上下边界越平（印刷正文），越小说明有毛刺（手写、公式、混排）。

    收紧过滤是为了让后续拟合只用正文行：页眉页脚的分隔线、页码横线、表格边框
    都会被当成"一条很直很长、角度还怪"的行，正是下部倾角被拉偏的来源。
    """
    H, W = gray.shape
    if W < 200 or H < 200:
        return []
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 41, 15)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((1, 2), np.uint8))
    ker = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, W // 60), 1))
    cl = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, ker)
    n, _lab, stats, _cent = cv2.connectedComponentsWithStats(cl, 8)
    out = []
    for i in range(1, n):
        x, y, w, h = (int(stats[i, 0]), int(stats[i, 1]),
                      int(stats[i, 2]), int(stats[i, 3]))
        if h < 10 or h > 52 or w < W * min_frac or w / float(h) < 4.0:
            continue
        # 横贯整页的细条基本是页眉页脚分隔线、装订线，不是正文
        if w > 0.80 * W and h < 17:
            continue
        band = bw[y:y + h, x:x + w]
        fill = band.mean() / 255.0
        if fill < 0.05 or fill > 0.50:   # 太空=图形线；太满=实心块/粗线
            continue

        # 边界平整度：印刷正文的上下沿几乎是一条直线，手写会明显起伏
        mask = band > 0
        has = mask.any(axis=0)
        if has.sum() < w * 0.6:
            continue
        tops = np.argmax(mask, axis=0).astype(np.float32)[has]
        bots = (h - 1 - np.argmax(mask[::-1], axis=0)).astype(np.float32)[has]
        if tops.size < 8:
            continue
        rough = 0.5 * (float(np.std(np.diff(tops))) + float(np.std(np.diff(bots))))
        straight = float(1.0 - min(1.0, rough / (h * 0.30 + 1e-6)))

        nb = 32
        xs, ys = [], []
        for k in range(nb):
            a, b = k * w // nb, (k + 1) * w // nb
            cnt = (band[:, a:b] > 0).sum(axis=1).astype(np.float64)
            if cnt.sum() < 4:
                continue
            idx = np.arange(h, dtype=np.float64)
            xs.append((a + b) / 2.0)
            ys.append((cnt * idx).sum() / cnt.sum())
        if len(xs) < 16:
            continue
        xs = np.array(xs)
        ys = np.array(ys)
        k1 = float(np.polyfit(xs, ys, 1)[0])
        ang = float(np.degrees(np.arctan(k1)))
        if abs(ang) > max_deg:
            continue
        out.append((x + w / 2.0, y + h / 2.0, ang, w, h, straight))
    return out


def _prefer_print_lines(recs, min_straight=0.42):
    """剔掉边界完全不成形的行（几乎肯定是图形/表格/涂改块）。

    实测教训：按"边界平整度"做分位数筛选反而更差——这张卷子上印刷行和
    手写行的 rough 分布几乎重叠（p10 0.53 / p50 0.63 / p90 0.68），按分位切
    会随机剔掉角度温和的行、留下更歪的。所以这里只做「下限剔除」，不做排序筛。
    """
    keep = [r for r in recs if r[5] >= min_straight]
    return keep if len(keep) >= 6 else recs


def _probe_gray(gray, pw=1600):
    """把页面缩到固定宽度再测角：判据阈值只有一套，2000+ px 的图会把行高顶出去。"""
    H, W = gray.shape[:2]
    if W > pw:
        return cv2.resize(gray, (pw, int(round(H * pw / float(W)))),
                          interpolation=cv2.INTER_AREA), pw
    return gray, W


def _median_angle(gray):
    """全页文本行倾角中位数；返回 (角度 or None, 行数)。"""
    g, _pw = _probe_gray(gray)
    recs = _line_angle_list(g)
    if len(recs) < 6:
        return None, len(recs)
    return float(np.median([r[2] for r in recs])), len(recs)


def _band_angles(gray):
    """把页面按纵向上/中/下切三条带，各取倾角中位。

    只看全页中位数会骗人：上半已正、下半还歪两度，中位数照样是 0。
    自检必须盯"最歪的那条带"，否则越修越歪也看不出来。
    """
    g, _pw = _probe_gray(gray)
    recs = _prefer_print_lines(_line_angle_list(g))
    if len(recs) < 6:
        return None
    hs = g.shape[0]
    vals = []
    for r in range(3):
        sel = [x for x in recs if (r / 3.0) <= x[1] / hs < ((r + 1) / 3.0)]
        if len(sel) >= 2:
            vals.append(float(np.median([s[2] for s in sel])))
    return vals if vals else None


def deskew_by_textlines(img, max_deg=6.0, min_lines=8, verbose=True):
    """用印刷正文行的走向把页面摆平。

    做法是「低阶参数化 + 逐行积分」，不是逐行曲线 dewarp：
      1) 只用筛出来的印刷正文行，给每行一个倾角；
      2) 把这些倾角拟合成 angle(u,v) = a0 + a1·u + a2·v + a3·u·v，u/v 是归一化
         坐标。四项刚好覆盖「整体旋转(a0) + 左右梯形(a1) + 上下蝶形(a2) + 交叉(a3)」，
         参数少，几十行样本解不飘；
      3) 沿 x 对 tan(angle) 积分得到每个高度上的纵向位移，逐行拉平。

    为什么不做 3~5 阶单行曲线拟合：实测这张卷子行矢高中位只有 4.8px/685px，
    且相邻行符号随机，那是字形本身的高低不齐，不是纸面弯曲。按曲线去纠会把
    字拉变形（原型实测弯曲度 0.78%→0.90%，反而更差）。所以只用到「行的方向」，
    不用「行的弯度」。
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    H, W = gray.shape[:2]
    probe, pw = _probe_gray(gray)
    ph = probe.shape[0]
    recs = _prefer_print_lines(_line_angle_list(probe))
    if len(recs) < min_lines:
        if verbose:
            print(f"  [扶正] 印刷正文行不足({len(recs)}<{min_lines})，跳过")
        return img, 0.0

    angs = np.array([r[2] for r in recs], dtype=np.float64)

    # 先剔离群行：少量被图形/表格带歪的行（角度能到 ±8°）会让交叉项 a3 爆炸，
    # 外推到页面四角能到 6° 以上。用 MAD 截尾，只用「跟大多数行一致」的行拟合。
    med = float(np.median(angs))
    mad = 1.4826 * float(np.median(np.abs(angs - med))) + 1e-6
    ok = np.abs(angs - med) <= max(2.5 * mad, 0.6)
    if int(ok.sum()) >= min_lines:
        recs = [r for r, k in zip(recs, ok) if k]
        angs = angs[ok]

    uu = np.array([r[0] for r in recs], dtype=np.float64) / pw * 2.0 - 1.0
    vv = np.array([r[1] for r in recs], dtype=np.float64) / ph * 2.0 - 1.0
    ww = np.array([r[3] for r in recs], dtype=np.float64)
    ww = ww / ww.max()

    before_bands = _band_angles(gray) or [float(np.median(angs))]
    before = float(np.median(angs))
    before_worst = max(abs(b) for b in before_bands)

    # 加权 + 轻岭正则的最小二乘：长行更可信，正则压住 u·v 项的外推
    Amat = np.stack([np.ones_like(uu), uu, vv, uu * vv], axis=1)
    Aw = Amat * ww[:, None]
    AtA = Aw.T @ Aw + (0.02 * len(recs)) * np.diag([0.0, 1.0, 1.0, 1.0])
    Aty = Aw.T @ (angs * ww)
    try:
        coef = np.linalg.solve(AtA, Aty)
    except np.linalg.LinAlgError:
        if verbose:
            print("  [扶正] 拟合矩阵奇异，跳过")
        return img, 0.0

    # 角度场：在 96x96 网格上算，再上采样；低阶模型不会产生波浪
    Hc, Wc = 96, 96
    gu = np.linspace(-1.0, 1.0, Wc)
    gv = np.linspace(-1.0, 1.0, Hc)
    GU, GV = np.meshgrid(gu, gv)
    ANG = coef[0] + coef[1] * GU + coef[2] * GV + coef[3] * GU * GV
    peak = float(np.abs(ANG).max())
    if peak > max_deg:
        if verbose:
            print(f"  [扶正] 倾角场异常(峰值 {peak:.2f}° a=[{coef[0]:+.2f},{coef[1]:+.2f},{coef[2]:+.2f},{coef[3]:+.2f}])，跳过")
        return img, 0.0

    TAN = np.tan(np.radians(ANG))
    Dg = np.cumsum(TAN, axis=1) * (W / float(Wc - 1))
    Dg = cv2.GaussianBlur(Dg, (3, 3), 0)   # 抹掉 96 格之间的格点，否则上采样成折线
    Dg = Dg - Dg[:, Wc // 2:Wc // 2 + 1]
    if np.abs(Dg).max() > 0.06 * H:
        if verbose:
            print(f"  [扶正] 需要位移 {np.abs(Dg).max():.0f}px 超过页高6%，跳过")
        return img, 0.0
    if np.abs(Dg).max() < 0.8:
        if verbose:
            print(f"  [扶正] 倾角 {before:+.2f}° 已足够正，未改动")
        return img, 0.0

    Dfull = cv2.resize(Dg.astype(np.float32), (W, H),
                       interpolation=cv2.INTER_CUBIC)
    pad = int(np.ceil(np.abs(Dfull).max())) + 4
    big = cv2.copyMakeBorder(img, pad, pad, 0, 0, cv2.BORDER_REPLICATE)
    X, Y = np.meshgrid(np.arange(W, dtype=np.float32),
                       np.arange(H, dtype=np.float32))
    map_y = (Y + pad) + Dfull      # D>0 表示该处内容偏低，要上移
    out = cv2.remap(big, X, map_y, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)

    # 自检：盯最歪的那条带，没变好就整体回退
    after_bands = _band_angles(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
                               if out.ndim == 3 else out)
    if after_bands:
        after_worst = max(abs(a) for a in after_bands)
        if after_worst > before_worst * 0.92 + 0.10:
            if verbose:
                print(f"  [扶正] 自检未通过(最歪 {before_worst:.2f}°→{after_worst:.2f}°)，回退")
            return img, 0.0
        if verbose:
            print(f"  [扶正] 行{len(recs)} 倾角场 "
                  f"a0={coef[0]:+.2f} a1={coef[1]:+.2f} a2={coef[2]:+.2f} a3={coef[3]:+.2f}"
                  f" | 最歪 {before_worst:.2f}°→{after_worst:.2f}°"
                  f" 位移±{np.abs(Dfull).max():.0f}px")
        return out, after_worst
    if verbose:
        print(f"  [扶正] 行{len(recs)} 位移±{np.abs(Dfull).max():.0f}px（自检无样本）")
    return out, before


# ---------- 中缝切分 ----------
def find_gutter(warped, x0_ratio=0.45, x1_ratio=0.55):
    """找对开卷的装订缝列。

    装订缝是一条上下贯穿整页的窄亮带，而某一页下半的空白只是局部低密度。
    整列平均灰度会被局部空白拉偏（缝被带到 0.56~0.60）。这里把页面分上中下
    三段，每段分别算列灰度并平滑，用「三段都偏亮」的最小值作为贯穿得分，避免
    单段空白决定整列。搜索区间收窄在正中一带，低对比折痕上找不到清晰脊时
    自然落在中点附近，不会被页边或大片空白甩到一侧。
    """
    h, w = warped.shape[:2]
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    x0, x1 = int(w * x0_ratio), int(w * x1_ratio)
    third = max(1, h // 3)
    bands = [gray[0:third], gray[third:2 * third], gray[2 * third:]]
    k = max(15, (w // 100) | 1)
    smooth = []
    for b in bands:
        col = b.mean(axis=0).reshape(1, -1)
        smooth.append(cv2.GaussianBlur(col, (k, 1), 0).ravel())
    score = np.min(np.vstack(smooth), axis=0)  # 贯穿亮度：三段都亮才高
    gx = x0 + int(np.argmax(score[x0:x1]))
    # 一页疏一页密时，疏页的空白列会把贯穿亮度抬高，缝点被拽向疏页一侧。
    # 对开卷左右两页宽基本相等，缝贴近几何中点；把检测点向中点折中，避免邻页窄条。
    mid = w // 2
    gx = int(round((gx + mid) / 2))
    return gx


def gutter_is_binding(warped, gx, band_ratio=0.012):
    """中缝校验：装订缝应该是一条比整页更干净的窄带。

    只看列投影最低点很容易劈错：单页局部特写的文字区和图形区之间也有一段空白，
    图形/表格内部也有低密度列。那些位置切开后两侧墨水一样多，而真正的装订缝
    是一条几乎不含墨水的窄带，所以这里用「缝带墨水密度 vs 全页墨水密度」来卡。
    """
    h, w = warped.shape[:2]
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    band = max(4, int(w * band_ratio))
    x0, x1 = max(0, gx - band), min(w, gx + band)
    if x1 - x0 < 4:
        return False
    ink_strip = float((gray[:, x0:x1] < 128).mean())
    ink_all = float((gray < 128).mean())
    # 整页墨量本来就很低（一页疏一页密的对开卷）时，分母太小，0.85 倍会把
    # 装订缝也误否掉；低密度页放宽到略高于全页，常规页仍保持严格。
    ratio = 1.05 if ink_all < 0.10 else 0.85
    return ink_strip <= max(0.012, ink_all * ratio)


def split_pages(warped, mode, split_x=None, debug_path=None):
    h, w = warped.shape[:2]
    if mode == "none":
        return [("page", warped)]

    if split_x is not None:
        gx = int(w * split_x)
    elif mode == "auto":
        gx = find_gutter(warped)
    else:
        gx = w // 2

    # 中缝位置必须夹在合理区间。gx 太靠边时左右两条切片会退化成几像素宽、
    # 甚至因负下标切到图像尾部，产出一张"废页"却不报错。
    min_side = max(16, int(w * 0.15))
    gx = int(max(min_side, min(w - min_side, gx)))
    if gx <= min_side or gx >= w - min_side:
        print(f"  [切页] 中缝位置异常(x={gx}, 宽={w})，本页不切，按整页输出")
        return [("page", warped)]

    if debug_path:
        dbg = warped.copy()
        cv2.line(dbg, (gx, 0), (gx, h), (0, 0, 255), 5)
        imwrite_u(debug_path, dbg)

    # 左页裁掉中缝阴影；右页向左多保留一些，避免切掉装订侧的题号/标题
    l_end = max(1, gx - 4)
    r_start = max(0, gx - 28)
    left = warped[:, :l_end]
    right = warped[:, r_start:]
    if right.shape[1] < min_side or left.shape[1] < min_side:
        print(f"  [切页] 切完宽度不足(left={left.shape[1]}, right={right.shape[1]})，按整页输出")
        return [("page", warped)]

    if mode == "left":
        return [("left", left)]
    if mode == "right":
        return [("right", right)]
    return [("left", left), ("right", right)]


# ---------- 增强 ----------
def white_balance(bgr):
    f = bgr.astype(np.float32)
    b, g, r = cv2.split(f)
    avg = (b.mean() + g.mean() + r.mean()) / 3.0
    b = np.clip(b * avg / max(b.mean(), 1), 0, 255)
    g = np.clip(g * avg / max(g.mean(), 1), 0, 255)
    r = np.clip(r * avg / max(r.mean(), 1), 0, 255)
    return cv2.merge([b, g, r]).astype(np.uint8)


def blur_background(gray, sigma, scale=0.25):
    """低频背景估计：降采样后再做大核高斯。

    sigma 会到 100 以上（A4 页面 min(shape)/15 ≈ 110），OpenCV 的分离卷积
    代价随 sigma 线性增长，实测 1.69 秒。缩到 1/4、sigma 同比例缩小后，
    计算量约 1/64，实测 0.02 秒，背景最大只差 2 个灰阶（>2 的像素为 0%）。
    背景本来就是要去掉的高频细节之外的东西，降采样丢的正是高频。
    """
    if scale >= 1.0 or sigma * scale < 1.0:
        return cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
    sm = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sm = cv2.GaussianBlur(sm, (0, 0), sigmaX=sigma * scale, sigmaY=sigma * scale)
    return cv2.resize(sm, (gray.shape[1], gray.shape[0]),
                      interpolation=cv2.INTER_LINEAR)


def enhance_gray(bgr, clahe_clip=1.8, white_point=228):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # 大核高斯估计背景(阴影/光照不均)，除法归一化
    sigma = max(15.0, min(gray.shape) / 15.0)
    bg = blur_background(gray, sigma)
    norm = cv2.divide(gray, bg, scale=255)
    # CLAHE 局部对比度
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
    out = clahe.apply(norm)
    # 白场拉伸：把接近白纸的亮部推到纯白，保留深色文字
    if white_point and 0 < white_point < 255:
        out = np.clip(out.astype(np.float32) * (255.0 / white_point), 0, 255).astype(np.uint8)
    return out


# ---------- 红笔检测与擦除 ----------
def red_handwriting_mask(bgr, s_min=40, v_min=60, dilate=1):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, (0, s_min, v_min), (12, 255, 255))
    m2 = cv2.inRange(hsv, (165, s_min, v_min), (179, 255, 255))
    mask = cv2.bitwise_or(m1, m2)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=1)
    if dilate > 0:
        mask = cv2.dilate(mask, k, iterations=dilate)
    return mask


def red_mask_lab(bgr, red_th=6.0, dark_th=8.0, dilate=2):
    """局部红度检测：红笔比周围背景更红(a通道)且更暗(L通道)。
    大核背景估计可排除大面积暖阴影/光照不均。"""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L, a, _ = cv2.split(lab)
    sigma = max(15.0, min(bgr.shape[:2]) / 12.0)
    bg_a = blur_background(a, sigma)
    bg_l = blur_background(L, sigma)
    redness = a.astype(np.float32) - bg_a.astype(np.float32)
    darkness = bg_l.astype(np.float32) - L.astype(np.float32)
    mask = (((redness > red_th) & (darkness > dark_th)).astype(np.uint8)) * 255

    # 只保留细长笔画：开运算去掉大面积色块
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open, iterations=1)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=1)
    if dilate > 0:
        mask = cv2.dilate(mask, k, iterations=dilate)
    return mask


def erase_mask(gray, mask, radius=3):
    if mask.sum() == 0:
        return gray
    return cv2.inpaint(gray, mask, radius, cv2.INPAINT_TELEA)


# ---------- A4 画布 ----------
def to_a4_canvas(gray, dpi=200):
    # A4 @200DPI
    a4w, a4h = 1654, 2339
    h, w = gray.shape[:2]
    scale = min(a4w / w, a4h / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(gray, (nw, nh), interpolation=interp)
    if gray.ndim == 3:
        canvas = np.full((a4h, a4w, gray.shape[2]), 255, np.uint8)
    else:
        canvas = np.full((a4h, a4w), 255, np.uint8)
    y = (a4h - nh) // 2
    x = (a4w - nw) // 2
    canvas[y:y + nh, x:x + nw] = resized
    return canvas


def enhance_color(bgr, clahe_clip=1.8, white_point=228):
    """与 enhance_gray 同参数的彩色版：按通道做背景除法 + LAB 提对比。
    用于保留蓝色手写的颜色信息（灰度化后蓝笔与黑印刷无法区分）。"""
    f = bgr.astype(np.float32)
    sigma = max(15.0, min(bgr.shape[:2]) / 15.0)
    chans = []
    for i in range(3):
        ch = np.ascontiguousarray(f[:, :, i])
        bg = blur_background(ch, sigma)
        chans.append(cv2.divide(ch, np.maximum(bg, 1.0), scale=255))
    out = cv2.merge(chans).clip(0, 255).astype(np.uint8)
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
    l, a, bb = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8)).apply(l)
    out = cv2.cvtColor(cv2.merge([l, a, bb]), cv2.COLOR_LAB2BGR)
    if white_point > 0:
        out = (out.astype(np.float32) * (255.0 / white_point)).clip(0, 255).astype(np.uint8)
    return out


def blue_ink_mask(bgr, sat_th=62, blue_th=8.0, dark_th=6.0, dilate=4):
    """蓝笔掩码：纸上只有手写是彩色的，且笔画一定比纸底更暗。
    判据 A：饱和度偏高 且 不是高光纸白；
    判据 B：局部更蓝 且 局部更暗（抓淡蓝/轻压力笔画）。
    两个判据都要求「比周围暗」，避免把泛黄/泛蓝的纸底整片选进来。

    2026-12 修：黑色印刷字在 JPEG 4:2:0 色度子采样下，笔画边缘会镶一圈蓝彩。
    原来的 (b-r)>14 直接把这些 1px 宽的彩边算成蓝笔，膨胀 4 次后整行印刷字
    都被盖住——IMG_9284 上假蓝占到 5.75%，分派误判成「蓝笔卷」跳过 DIS，
    结果题干被当手写擦掉、真手写反而留着。
    现在：色度差先 3x3 平滑（真蓝笔画连续，彩边只有 1px 会被抹平），
    并剔除「低饱和黑印刷核心」上的非强蓝像素。
    """
    f = bgr.astype(np.float32)
    b, g, r = cv2.split(f)
    sat = f.max(axis=2) - f.min(axis=2)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sigma = max(15.0, min(bgr.shape[:2]) / 14.0)
    bg_b = blur_background(b, sigma, scale=0.5)
    bg_gray = blur_background(gray, sigma, scale=0.5)
    blueness = b - bg_b
    darkness = bg_gray - gray
    br = cv2.blur(b - r, (3, 3))  # 平滑后的 b-r，压掉 JPEG 彩边

    mA = (sat > sat_th) & (gray < 218) & (darkness > 4)
    mB = (blueness > blue_th) & (darkness > dark_th)
    mC = (br > 18) & (darkness > 15)
    mask = mA | mB | mC
    # 黑印刷核心上只认强蓝，其余当压缩伪影剔掉
    black_core = ((f.max(axis=2) - f.min(axis=2)) < 45) & (gray < 170)
    mask &= ~(black_core & (br < 30))
    mask = mask.astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    # 去掉大面积连片色块（纸底偏色），只留笔画
    big = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    plate = cv2.morphologyEx(mask, cv2.MORPH_OPEN, big)
    mask = cv2.subtract(mask, plate)
    if dilate > 0:
        mask = cv2.dilate(mask, k, iterations=dilate)
    return mask


def print_protect_mask(bgr, sat_max=55, gray_max=175):
    """黑印刷保护：低饱和且偏暗的像素。蓝/红手写饱和度高，不会被保护。"""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mx = bgr.max(axis=2).astype(np.int16)
    mn = bgr.min(axis=2).astype(np.int16)
    m = ((mx - mn) < sat_max) & (gray < gray_max)
    return m.astype(np.uint8) * 255


def process_one(bgr, args, out_dir, tag):
    # 红笔检测在原始彩色图上做（白平衡/灰度化会改变饱和度）
    enhanced = enhance_gray(bgr, args.clahe, args.white_point)

    mask = None
    if not args.no_red:
        if args.red_method == "lab":
            mask = red_mask_lab(bgr, args.red_th, args.dark_th, args.red_dilate)
        else:
            mask = red_handwriting_mask(bgr, args.red_s, args.red_v, args.red_dilate)
        overlay = bgr.copy()
        overlay[mask > 0] = (0, 0, 255)
        blended = cv2.addWeighted(bgr, 0.55, overlay, 0.45, 0)
        imwrite_u(out_dir / f"debug_redmask_{tag}.png", blended)
        print(f"  [红笔] {tag}: 红色像素 {int((mask>0).sum())}")

    cleaned = erase_mask(enhanced, mask, args.inpaint_radius) if mask is not None else enhanced

    # 轻度锐化，补偿拍照模糊
    if args.sharpen:
        blur = cv2.GaussianBlur(cleaned, (0, 0), 1.0)
        cleaned = cv2.addWeighted(cleaned, 1.4, blur, -0.4, 0)

    imwrite_u(out_dir / f"enhanced_{tag}.png", enhanced)
    final = to_a4_canvas(cleaned)
    imwrite_u(out_dir / f"clean_{tag}.png", final)

    # 彩色版 + 蓝笔掩码（同画布，供 color_ink 做颜色擦除）
    try:
        color = to_a4_canvas(enhance_color(bgr, args.clahe, args.white_point))
        raw = to_a4_canvas(bgr)
        # 两套掩码：
        #  raw 版：原始色差，印刷不会带色偏，但浅蓝笔画可能漏检；
        #  color 版：白平衡后浅蓝凸显，但中性黑的印刷会沾上通道色偏，必须靠印刷保护兜住。
        blue = to_a4_canvas(blue_ink_mask(raw))
        blue2 = to_a4_canvas(blue_ink_mask(color))
        imwrite_u(out_dir / f"colorpage_{tag}.png", color)
        imwrite_u(out_dir / f"rawpage_{tag}.png", raw)
        imwrite_u(out_dir / f"bluemask_{tag}.png", blue)
        imwrite_u(out_dir / f"bluemask2_{tag}.png", blue2)
        print(f"  [颜色] 蓝笔像素 raw={int((blue>0).sum())} wb={int((blue2>0).sum())}")
    except Exception as e:
        print(f"  [颜色] 跳过: {e}")

    return final


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="输入图片路径")
    ap.add_argument("--out", default="output", help="输出目录")
    ap.add_argument("--split", choices=["auto", "both", "left", "right", "none"], default="auto", help="auto=自动判; both=强制对开双页; none=整页单页")
    ap.add_argument("--split-x", type=float, default=None, help="手动中缝比例 0-1")
    ap.add_argument("--corners", default=None, help="手动四角 x1,y1,x2,y2,x3,y3,x4,y4")
    ap.add_argument("--no-red", action="store_true", help="不擦除红笔")
    ap.add_argument("--clahe", type=float, default=1.5)
    ap.add_argument("--white-point", type=int, default=212, help="白场阈值，0表示不拉伸")
    ap.add_argument("--red-method", choices=["lab", "hsv"], default="lab")
    ap.add_argument("--red-th", type=float, default=6.0, help="Lab局部红度阈值")
    ap.add_argument("--dark-th", type=float, default=8.0, help="Lab局部暗度阈值")
    ap.add_argument("--red-s", type=int, default=35)
    ap.add_argument("--red-v", type=int, default=50)
    ap.add_argument("--red-dilate", type=int, default=2)
    ap.add_argument("--inpaint-radius", type=int, default=5)
    ap.add_argument("--no-sharpen", dest="sharpen", action="store_false")
    ap.add_argument("--no-trim", action="store_true",
                    help="不自动裁掉桌面/页面外背景")
    ap.add_argument("--edge-trim", action="store_true",
                    help="额外剥掉四边暗边；会改变缩放并影响 OCR 位置，默认关闭")
    ap.add_argument("--shrink", type=float, default=0.008,
                    help="四角朝质心收缩比例，剥掉纸边外的桌面/手指，默认 0.008")
    ap.add_argument("--no-scan-trim", action="store_true",
                    help="不做逐边纸边扫描（默认开启，用于剥掉桌面残留）")
    ap.add_argument("--scan-th", type=float, default=0.55,
                    help="逐边扫描的白色占比阈值，默认 0.55")
    ap.add_argument("--unwarp", action="store_true",
                    help="先用 PaddleOCR UVDoc 做几何去弯折，再走轮廓检测（照片缺定位块/纸面弯曲时用）")
    ap.add_argument("--unwarp-python", default=None,
                    help="UVDoc 所在环境的 python 路径，默认 <项目>/.venv_paddle/Scripts/python.exe")
    ap.add_argument("--orient", choices=["auto", "off"], default="auto",
                    help="方向归一：自动判定照片需要旋转多少度把文字转正（默认 auto）。"
                         "横拍、倒置的照片必须开启，否则宽高比判据会把单页劈成两页")
    ap.add_argument("--angle", type=int, default=-1, choices=[-1, 0, 90, 180, 270],
                    help="强制方向（度，顺时针）。界面预览已经定过方向时用它，"
                         "避免这里再判一次导致与用户画的四点错位。-1 表示自动判定")
    ap.add_argument("--no-text-deskew", dest="text_deskew", action="store_false",
                    help="关闭透视后的文本行水平精校（默认开启，用于修掉残余 1~3° 倾斜）")
    ap.set_defaults(sharpen=True, text_deskew=True)
    args = ap.parse_args()

    in_path = Path(args.input)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    img = imread_u(in_path)
    print(f"[输入] {in_path.name} {img.shape[1]}x{img.shape[0]}")

    # 方向归一：横拍一张竖版卷子时，纸在画面里是「宽 > 高」，后面的宽高比判据
    # 会把它当成对开双页劈成两半。必须先按文字方向转正，再做几何判定。
    # 界面预览阶段会把方向定下来（--angle），这里必须照它执行、不再自己判一遍：
    # 用户在预览上画的四点/中缝是在那个方向上取的，重判一次坐标就整体错位了。
    _forced = getattr(args, "angle", -1)
    if _forced is not None and _forced >= 0:
        if _forced:
            import orient as orient_mod_f
            img = orient_mod_f.rotate_by(img, _forced)
            imwrite_u(out_dir / "debug_00_oriented.png", img)
            print(f"  [方向] 按预览指定顺时针旋转 {_forced}° → "
                  f"{img.shape[1]}x{img.shape[0]}")
        else:
            print("  [方向] 预览已确认为正立，不再自动判定")
    elif getattr(args, "orient", "auto") == "auto":
        try:
            import orient as orient_mod
            ang, _oinfo = orient_mod.detect(img)
            if ang:
                img = orient_mod.rotate_by(img, ang)
                imwrite_u(out_dir / "debug_00_oriented.png", img)
                print(f"  [方向] 已顺时针旋转 {ang}° → {img.shape[1]}x{img.shape[0]}")
        except Exception as e:  # noqa: BLE001
            print(f"  [方向] 判定失败，按原样处理: {e}")

    if args.unwarp and not args.corners:
        img = run_uvdoc(img, in_path, out_dir, args.unwarp_python)
        pts = detect_by_contour(img, out_dir / "debug_01_corners.png")
        warped = warp_perspective(img, pts)
    elif args.corners:
        try:
            vals = [float(v) for v in args.corners.replace("，", ",").split(",")]
        except ValueError:
            raise SystemExit("--corners 需为数字，格式 x1,y1,x2,y2,x3,y3,x4,y4")
        if len(vals) != 8:
            raise SystemExit("--corners 需要正好 8 个数字，当前 %d 个" % len(vals))
        pts = np.array(vals, dtype=np.float32).reshape(4, 2)
        ih, iw = img.shape[:2]
        if pts[:, 0].max() <= iw and pts[:, 1].max() <= ih and pts.min() >= 0:
            pass  # 图像坐标，直接用
        elif pts[:, 0].max() <= 1.0 and pts[:, 1].max() <= 1.0 and pts.min() >= 0:
            # 允许传 0~1 的比例，界面取点更方便
            pts = np.stack([pts[:, 0] * iw, pts[:, 1] * ih], axis=1)
        else:
            raise SystemExit(
                "--corners 超出图像范围(图 %dx%d)，请检查坐标" % (iw, ih))
        if abs(cv2.contourArea(pts)) < 0.05 * iw * ih:
            raise SystemExit("--corners 四点围出的面积过小，可能顺序或数值有误")
        pts = order_points(pts)
        print(f"  [矫正] 手动角点: {pts.astype(int).tolist()}")
        warped = warp_perspective(img, pts)
    else:
        pts, detect_method = detect_page(img, out_dir / "debug_01_corners.png")
        pts = shrink_quad(pts, getattr(args, "shrink", 0.004))
        warped = warp_perspective(img, pts)

    imwrite_u(out_dir / "debug_02_warped.png", warped)
    print(f"  [矫正] 输出尺寸 {warped.shape[1]}x{warped.shape[0]}")
    print("[进度] 16 透视矫正完成", flush=True)

    # 透视矫正只保证「四个角对」，角点稍偏就会留下 1~3° 的残余倾斜，
    # 还会带出左右倾角不一致的梯形差。用文本行方向做一次精校，成本很低。
    # 一轮常常只能压到 0.8°，再迭代一轮基本就落到 0.3° 以内；每轮都有自检，
    # 没变好会自己回退，所以多跑一轮没有把页面弄歪的风险。
    if getattr(args, "text_deskew", True):
        for _round in range(2):
            warped, _ang = deskew_by_textlines(warped)
            if _ang <= 0.0 or abs(_ang) < 0.35:
                break
        imwrite_u(out_dir / "debug_02b_deskew.png", warped)

    if not getattr(args, "no_trim", False):
        warped = trim_to_paper(warped)
    if not getattr(args, "no_scan_trim", False):
        warped = scan_paper_bounds(warped, getattr(args, "scan_th", 0.55))
    if getattr(args, "edge_trim", False):
        warped = edge_trim(warped)

    # 判单页 / 对开双页：不能只看「宽 > 高」。
    # 一张 A4 单页横拍、或一张横版卷子，宽高比也在 1.2~1.5，只看比例就会劈错。
    # 四个条件同时满足才切：比例够宽、中缝基本居中、切开两页都像单页、缝带确实干净。
    # 都是硬门槛：宁可判成单页让人手动选「对开」，也不要把一张卷子从中间劈成两半。
    split_mode = args.split
    if split_mode == "auto":
        h_, w_ = warped.shape[:2]
        wh = w_ / float(max(1, h_))
        gx = find_gutter(warped)
        gxf = gx / float(max(1, w_))
        ok, why = False, ""
        if wh < 1.30:
            why = f"宽高比 {wh:.2f} < 1.30，不像对开双页"
        elif not (0.42 <= gxf <= 0.58):
            why = f"中缝位置 {gxf:.2f} 不在正中"
        else:
            lw, rw = wh * gxf, wh * (1.0 - gxf)
            if not (0.58 <= lw <= 0.88 and 0.58 <= rw <= 0.88):
                why = f"切开两页比例 {lw:.2f}/{rw:.2f} 不像单页"
            elif not gutter_is_binding(warped, gx):
                why = "中缝位置有内容，不像装订缝"
            else:
                ok = True
        if ok:
            print(f"  [切分] 宽高比 {wh:.2f} 中缝 {gxf:.2f} "
                  f"两页 {wh*gxf:.2f}/{wh*(1-gxf):.2f} → 判定对开双页")
        else:
            print(f"  [切分] 判定单页，跳过左右切分（{why}）")
            split_mode = "none"

    pages = split_pages(warped, split_mode, args.split_x,
                         out_dir / "debug_03_gutter.png")
    print(f"  [切分] 得到 {len(pages)} 页: {[t for t,_ in pages]}")
    print("[进度] 20 切页完成", flush=True)

    # 兜底：切开后若一侧几乎没有墨水，说明中缝找错了（内容全在一侧），
    # 与其输出一张白纸，不如整页当单页
    if len(pages) == 2:
        inks = []
        for _tag, _pg in pages:
            _g = cv2.cvtColor(_pg, cv2.COLOR_BGR2GRAY)
            inks.append(float((_g < 160).mean()))
        if min(inks) < 0.006 and max(inks) > 0.015:
            print(f"  [切分] 检测到空白页（墨水 {inks[0]*100:.1f}% / "
                  f"{inks[1]*100:.1f}%），中缝判定不可信，退回整页")
            pages = [("page", warped)]

    canvas_list = []
    for tag, page in pages:
        imwrite_u(out_dir / f"debug_page_{tag}.png", page)
        canvas = process_one(page, args, out_dir, tag)
        canvas_list.append((tag, canvas))

    # PDF: A4 纵向
    pdf_path = out_dir / f"{in_path.stem}_clean.pdf"
    png_paths = []
    for tag, canvas in canvas_list:
        p = out_dir / f"clean_{tag}.png"
        png_paths.append(str(p))

    a4 = (img2pdf.mm_to_pt(210), img2pdf.mm_to_pt(297))
    layout = img2pdf.get_layout_fun(a4)
    with open(pdf_path, "wb") as f:
        f.write(img2pdf.convert(png_paths, layout_fun=layout))

    print(f"[完成] PNG: {out_dir}")
    print(f"[完成] PDF: {pdf_path}")


if __name__ == "__main__":
    main()
