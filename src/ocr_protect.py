# -*- coding: utf-8 -*-
"""
RapidOCR 印刷保护 + DIS 手写概率分区阈值擦除。

思路：
  1) RapidOCR 检测印刷文本行/字框，形态学检测表格长直线，合并为“印刷保护区”。
  2) DIS 概率图在保护区内使用更高阈值 thr_ocr（更保守，避免误伤印刷边缘），
     保护区外使用 thr（正常擦除）。
  3) 白底填充输出；同时保存 OCR 框可视化、保护 mask、最终 mask 与识别文本。

注意：OCR 行框内若同时有手写答案（等号后、括号内），会因保守阈值而残留，
这些位置用 manual_erase.py 手动涂白；误擦的印刷用 r 键从原图恢复。

用法：
  python src/ocr_protect.py --image output_v3/clean_right.png \
      --prob output_v5_tile/clean_right_prob.png \
      --outdir output_v11_ocr --thr 0.30 --thr-ocr 0.55
  # 一次生成多档保护区阈值对比：
  python src/ocr_protect.py ... --thr-ocr 0.45,0.60
"""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def imread_u(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_u(path, img):
    ok, buf = cv2.imencode(Path(path).suffix or ".png", img)
    if ok:
        buf.tofile(str(path))
    return ok


def get_engine(det_side=1600):
    """按 det_side 复用 RapidOCR 引擎（进程内，builtins 缓存）。

    run_pipeline 走 runpy 逐阶段执行，模块级变量不跨阶段保留。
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


def detect_ocr(image, det_side=1600):
    """返回 boxes(list[N,4,2])、texts、scores。det_side 控制检测输入长边。"""
    engine = get_engine(det_side)
    result, _ = engine(image)
    boxes, texts, scores = [], [], []
    if result:
        for item in result:
            box, text, score = item[0], item[1], item[2]
            boxes.append(np.array(box, dtype=np.int32))
            texts.append(text)
            scores.append(float(score))
    return boxes, texts, scores


def line_mask(gray, h_len=120, v_len=120, dilate=4):
    h, w = gray.shape
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(h_len, w // 6), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(v_len, h // 6)))
    bw = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)[1]
    hl = cv2.morphologyEx(bw, cv2.MORPH_OPEN, hk)
    vl = cv2.morphologyEx(bw, cv2.MORPH_OPEN, vk)
    lines = cv2.bitwise_or(hl, vl)
    if dilate > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1))
        lines = cv2.dilate(lines, k)
    return lines


def straight_mask(gray, min_len_ratio=0.07, dilate=4, max_gap=3,
                  continuity=0.55, level="normal"):
    """任意方向的直线段保护。

    表格线之外，几何题的图形框线（正方形、三角形）往往是短横线和斜线，
    line_mask 只认「跨页宽的长横线/长竖线」，保护不到这些，结果就是
    图形框在擦手写时被一起抹掉。这里用 HoughLinesP 抓够长且连续的直线段。

    level="strict" 时只看真正连贯的线（手绘虚线、连笔斜线不保护），
    level="none" 直接不保护（强力度档）。
    """
    h, w = gray.shape
    if level == "none":
        return np.zeros((h, w), np.uint8)
    if level == "strict":
        min_len_ratio, max_gap, continuity = 0.09, 2, 0.72
    elif level == "loose":
        min_len_ratio, max_gap, continuity = 0.035, 10, 0.45
        dilate = max(dilate, 6)
    bw = cv2.threshold(gray, 225, 255, cv2.THRESH_BINARY_INV)[1]
    min_len = max(40, int(min(w, h) * min_len_ratio))
    m = np.zeros((h, w), np.uint8)
    try:
        lines = cv2.HoughLinesP(
            bw, 1, np.pi / 360, threshold=max(30, min_len // 3),
            minLineLength=min_len, maxLineGap=max_gap,
        )
    except cv2.error:
        lines = None
    if lines is not None and len(lines):
        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
            # 沿线段取点算墨迹密度：印刷线是实线，手绘线常断续、偏浅，
            # 密度不够就不算印刷线，否则学生的辅助斜线会被一路保护下来。
            n = int(max(abs(x2 - x1), abs(y2 - y1))) + 1
            xs = np.clip(np.linspace(x1, x2, n).round().astype(int), 0, w - 1)
            ys = np.clip(np.linspace(y1, y2, n).round().astype(int), 0, h - 1)
            band = []
            for dx in (-1, 0, 1):
                bx = np.clip(xs + dx, 0, w - 1)
                band.append(gray[ys, bx])
            dark = np.min(np.stack(band), axis=0) < 215
            if dark.mean() < continuity:
                continue
            cv2.line(m, (int(x1), int(y1)), (int(x2), int(y2)), 255, 3)
    if dilate > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1))
        m = cv2.dilate(m, k)
    return m


def _has_neighbor(gray, x1, y1, x2, y2, reach=14, win=4, dark=180):
    """看线段两端顺着走向再往外 reach 像素的方窗里有没有别的墨。"""
    h, w = gray.shape
    dx, dy = x2 - x1, y2 - y1
    ln = max(float(np.hypot(dx, dy)), 1e-6)
    ux, uy = dx / ln, dy / ln
    for px, py, sx, sy in ((x1, y1, -1, -1), (x2, y2, 1, 1)):
        qx = int(px + ux * reach * sx)
        qy = int(py + uy * reach * sy)
        x0, x1c = max(0, qx - win), min(w, qx + win + 1)
        y0, y1c = max(0, qy - win), min(h, qy + win + 1)
        if x1c > x0 and y1c > y0 and (gray[y0:y1c, x0:x1c] < dark).any():
            return True
    return False


def short_line_mask(gray, boxes, min_len=22, max_len=100, continuity=0.88,
                    thick_min=1.2, thick_max=7.0, dilate=1, pad=4, angle_tol=4.0):
    """短而直、细、连续的墨段 → 印刷的运算符/标点（= ÷ × + - ( ) 分数线、题号横）。

    为什么需要它：`straight_mask` 的下限是 max(40, min(w,h)*0.07)，1654 宽的页
    就是 115px；而「538+22=」里的等号只有 30px 出头、除号的横、括号的竖段更短，
    一个都进不了保护名单，于是 ISNet 把它们当手写擦掉（实测被擦深笔画里这类符号
    占大头）。这里专门补这一档：长度 22~100px、沿线连续度 ≥0.88、法向墨厚
    1.2~7px，且**只作用在 OCR 文字框内**——框外全是学生手写的地盘，不碰。

    实测结论（默认关闭，留着备用）：
      · 不加几何约束时，框内深墨保留率 54.05% → 60.50%，但成品页上手写的
        竖笔被一根根保下来（竖式计算区、答案栏），像一排脏点；
      · 加「只认水平/垂直/±45°」角度约束，收益掉到 +2.4pp；再加「线段两端
        必须紧邻别的墨迹」，掉到 +1.6pp——说明最初那 5~6 个点里的主力是
        学生的竖笔，不是印刷符号；
      · 反过来只认水平短段（1×18 形态学开运算），能救回 +5.6pp，但学生画
        的等号横线、竖式横线被整片保住，比竖笔更难看。
    根因：印刷的「=」「分数线」与学生手画的横竖线在几何上完全同构，仅凭
    形状分不开。真要解决得靠「有没有这行印刷」的旁证（空白卷比对、更强的
    分割模型），不是几何规则能补的。故保留实现，产品默认不启用。
    代价：学生划的短斜线也在 22~100px、线厚 <7px 范围内，会少量被误保。
    """
    h, w = gray.shape
    if not boxes:
        return np.zeros((h, w), np.uint8), 0
    roi = np.zeros((h, w), np.uint8)
    for b in boxes:
        cv2.fillPoly(roi, [np.asarray(b, dtype=np.int32)], 255)
    if pad > 0:
        roi = cv2.dilate(roi, cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1)))
    bw = cv2.threshold(gray, 225, 255, cv2.THRESH_BINARY_INV)[1]
    bw[roi == 0] = 0                      # Hough 只在文字区跑，也顺带提速
    m = np.zeros((h, w), np.uint8)
    try:
        lines = cv2.HoughLinesP(bw, 1, np.pi / 360, threshold=18,
                                minLineLength=min_len, maxLineGap=1)
    except cv2.error:
        lines = None
    if lines is None:
        return m, 0
    kept = 0
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        length = float(np.hypot(x2 - x1, y2 - y1))
        if length < min_len or length > max_len:
            continue
        # 只认近水平的短段：等号、分数线、减号、除号的横。
        # 竖线一概不保——学生最常写的就是竖笔（数字的竖、竖式计算的竖），
        # 任何"保竖线"的规则都会把它们一根根留下来，页面上变成一排脏点。
        ang = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180.0
        if min(abs(ang), abs(ang - 180.0)) > angle_tol:
            continue
        n = int(length) + 1
        xs = np.clip(np.linspace(x1, x2, n).round().astype(int), 0, w - 1)
        ys = np.clip(np.linspace(y1, y2, n).round().astype(int), 0, h - 1)
        if (gray[ys, xs] < 210).mean() < continuity:
            continue
        # 沿法向数墨厚：太厚是手写粗线，太薄是纸纹/灰尘
        nx, ny = (y2 - y1), -(x2 - x1)
        nl = max(float(np.hypot(nx, ny)), 1e-6)
        nx, ny = nx / nl, ny / nl
        hits = []
        for t in np.linspace(-5, 5, 11):
            px = np.clip((xs + nx * t).round().astype(int), 0, w - 1)
            py = np.clip((ys + ny * t).round().astype(int), 0, h - 1)
            hits.append(gray[py, px] < 200)
        thick = np.array(hits).sum(axis=0).mean() * 10.0 / 11.0
        if thick < thick_min or thick > thick_max:
            continue
        # 邻接性：印刷的「=」「(」紧挨着数字，线段两端顺着走向再探 14px
        # 一定有别的墨；学生答案的竖笔是悬空写在空白处的，两端都没有东西。
        # 这一条比角度更管用——学生用尺子画的竖线角度也是严格的垂直。
        if not _has_neighbor(gray, x1, y1, x2, y2):
            continue
        cv2.line(m, (int(x1), int(y1)), (int(x2), int(y2)), 255, 1)
        kept += 1
    if kept and dilate > 0:
        m = cv2.dilate(m, cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1)))
    return m, kept


def build_protect(image, boxes, ocr_dilate=4, line_dilate=4, straight="normal",
                  skip=None, hard_out=False, short_line=False, short_tol=4.0):
    """返回保护区。hard_out=True 时返回 (soft, hard)。

    soft = OCR 文字框，只是把阈值抬高（画在字上的手写仍然可以擦掉）；
    hard = 表格线与图形直线，绝对不擦——模型对几何图形线的响应常常很高，
    只靠抬阈值就会把三角形的边擦断，成品的图直接缺胳膊少腿。
    """
    h, w = image.shape[:2]
    prot = np.zeros((h, w), np.uint8)
    for i, b in enumerate(boxes):
        if skip and i in skip:
            continue
        cv2.fillPoly(prot, [b], 255)
    if ocr_dilate > 0:
        k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * ocr_dilate + 1, 2 * ocr_dilate + 1))
        prot = cv2.dilate(prot, k)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ocr_region = prot.copy()   # 纯文字框区（并入表格线之前），用来圈住短段保护
    lines = line_mask(gray, dilate=line_dilate)
    # 硬保护只给「真正连贯」的线：strict 档能把学生手绘的辅助斜线（断续、
    # 偏浅）筛掉，只留下印刷的图形边和表格线。
    hard = cv2.bitwise_or(lines, straight_mask(gray, dilate=line_dilate,
                                               level="strict"))
    if short_line:
        # 短符号（= ÷ ( ) -）补进硬保护：strict 直线的最低长度是 115px，
        # 这些 20~60px 的标点根本没有保护，被 DIS 判成手写擦掉。
        sm, n_short = short_line_mask(gray, boxes, angle_tol=short_tol)
        if n_short:
            # 只在文字框内生效：框外是学生手写的地盘，短横短斜线多半是学生划的
            sm[ocr_region == 0] = 0
            if sm.any():
                hard = cv2.bitwise_or(hard, sm)
    soft = lines.copy()
    if straight is True:
        straight = "normal"
    if straight and straight != "off":
        soft = cv2.bitwise_or(soft, straight_mask(gray, dilate=line_dilate,
                                                  level=straight))
    prot = cv2.bitwise_or(prot, soft)
    if skip:
        # 页边批注区里不许有任何保护：那里写的是学生笔记，而且是竖排连笔，
        # 很容易被直线检测当成「线」保护起来，结果擦不干净。
        hole = np.zeros((h, w), np.uint8)
        for i in skip:
            cv2.fillPoly(hole, [np.asarray(boxes[i], dtype=np.int32)], 255)
        hole = cv2.dilate(hole, cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (25, 25)))
        hard[hole > 0] = 0
        soft[hole > 0] = 0
    if hard_out:
        # 第三个返回值 soft = 表格线 + 图形框线，供下游颜色擦除阶段复用：
        # 那一阶段是独立按 DIS 概率重算 mask 的，看不见这里的保护，
        # 几何题的三角边会被整块擦掉，必须把线保护一路传下去。
        return prot, hard, soft
    return prot


def side_notes(boxes, page_w, gap=8, wide_ratio=0.25, narrow=0.20, row_overlap=1.0):
    """找出落在正文列之外、且不跟正文同一行的小 OCR 框：页边批注/手写笔记。

    手写常常比印刷更好认，OCR 会把「等腰三角」这种页边笔记当成正文识别出来，
    于是它进了保护区，任何擦除都不敢碰。这里用正文主列（由跨行宽框的左右
    边界界定）把它挑出来，既不保护，还主动擦掉。

    行内判断是必要的保险：题干里的「一、」「①」这类标号本身就在正文列左侧，
    但它们和右边正文同一行，不能当批注擦掉。
    """
    def yband(b):
        ys = [p[1] for p in b]
        return min(ys), max(ys)

    wide = []
    for b in boxes:
        xs = [p[0] for p in b]
        if (max(xs) - min(xs)) > wide_ratio * page_w:
            wide.append((min(xs), max(xs)))
    if len(wide) < 2:
        return set()
    L = min(a for a, _ in wide)
    R = max(b for _, b in wide)

    out = set()
    for i, b in enumerate(boxes):
        xs, (y0, y1) = [p[0] for p in b], yband(b)
        x0, x1 = min(xs), max(xs)
        if (x1 - x0) > narrow * page_w:
            continue
        if not (x1 < L - gap or x0 > R + gap):
            continue
        same_row = False
        ci = (y0 + y1) / 2.0
        hi = max(1, y1 - y0)
        for j, ob in enumerate(boxes):
            if j == i:
                continue
            oy0, oy1 = yband(ob)
            co = (oy0 + oy1) / 2.0
            ho = max(1, oy1 - oy0)
            if abs(ci - co) > row_overlap * max(hi, ho):
                continue
            ox = [p[0] for p in ob]
            if min(ox) >= L - gap and max(ox) <= R + gap:
                same_row = True
                break
        if not same_row:
            out.add(i)
    return out


def heuristic_handwriting(img, protect, page_band=0.035, min_area=0.00035,
                          max_area_ratio=0.012, max_h=0.09, max_w=0.14,
                          gray_max=205, mean_gray_max=178, dilate=2):
    """模型之外的兜底通道：保护区外、够深、不大不细的独立墨块。

    手写分割模型对手写体不敏感时会整片漏检（尤其是汉字块），但手写有一个
    稳定的结构特征：它不落在印刷文字行里，是一块块孤立的深色墨团，而且
    尺寸不会超过半个字行。这里按连通域逐个筛，只在「强力」档启用。
    风险：OCR 漏检的题号、图注、页码可能被当成手写擦掉，所以页边一圈
    （页码、页眉线常驻位置）直接排除。
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dark = (gray < gray_max).astype(np.uint8)
    dark[protect > 0] = 0
    b = max(6, int(min(h, w) * page_band))
    dark[:b, :] = 0
    dark[h - b:, :] = 0
    dark[:, :b] = 0
    dark[:, w - b:] = 0

    num, lab, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    out = np.zeros((h, w), np.uint8)
    lo = min_area if min_area >= 12 else min_area * w * h
    kept = 0
    for i in range(1, num):
        x, y, ww, hh, a = stats[i]
        if a < lo or a > max_area_ratio * w * h:
            continue
        if hh > max_h * h or ww > max_w * w:
            continue
        m = lab == i
        if gray[m].mean() > mean_gray_max:
            continue
        out[m] = 255
        kept += 1
    if kept and dilate > 0:
        out = cv2.dilate(out, cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1)))
    return out, kept


def make_final_mask(prob, protect, thr_out, thr_in, close=3, dilate=2, hard=None):
    eff = np.where(protect > 0, thr_in, thr_out).astype(np.float32)
    m = (prob >= eff).astype(np.uint8) * 255
    if close > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    if dilate > 0:
        kd = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1))
        m = cv2.dilate(m, kd)
    # 强保护（图形线、表格线）放在最后排除，否则膨胀又会把线啃掉一圈
    if hard is not None and hard.any():
        m[hard > 0] = 0
    return m


def overlay_ocr(image, boxes, scores):
    vis = image.copy()
    for b, s in zip(boxes, scores):
        cv2.polylines(vis, [b], True, (0, 180, 0), 2)
    return vis


def row_band(boxes, img_w, img_h, pad_x=1.5, pad_y=0.5):
    """按 OCR 行框生成的「正文行带」：贴着文字行的一圈墨迹都算正文。

    手写笔画常和印刷笔画粘连成一块（例如「一、」的横被学生打了勾），
    整块的宽高比不再细长，只看形状就会误判成孤立污点擦掉。
    这里按行框向外扩一圈，落在行带里的墨块一律不动。
    """
    band = np.zeros((img_h, img_w), np.uint8)
    for b in boxes:
        b = np.asarray(b, dtype=np.int32)
        x0, y0 = b[:, 0].min(), b[:, 1].min()
        x1, y1 = b[:, 0].max(), b[:, 1].max()
        bh = max(6, y1 - y0)
        px, py = int(bh * pad_x), int(bh * pad_y)
        cv2.rectangle(band, (max(0, x0 - px), max(0, y0 - py)),
                      (min(img_w - 1, x1 + px), min(img_h - 1, y1 + py)), 255, -1)
    return band


def orphan_mask(image, protect, dark_th=170, min_area=40, max_area_ratio=0.0015,
                thin_ratio=4.0, keep_band=None):
    """保护区外的孤立小墨块（残留手写碎点、圈、括号），面积在区间内的擦掉。

    细长横/竖线（「一、」的顿号前那一横、破折号、下划线、分数线）外形和污点
    很像，但它们几乎都是印刷元素，一律跳过不擦。
    """
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dark = (gray < dark_th).astype(np.uint8)
    dark[protect > 0] = 0
    num, lab, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    out = np.zeros((h, w), np.uint8)
    max_area = max_area_ratio * w * h
    kept = 0
    for i in range(1, num):
        a = stats[i, cv2.CC_STAT_AREA]
        ww = stats[i, cv2.CC_STAT_WIDTH]
        hh = stats[i, cv2.CC_STAT_HEIGHT]
        if ww > hh * thin_ratio or hh > ww * thin_ratio:
            continue
        if keep_band is not None:
            cy = min(h - 1, stats[i, cv2.CC_STAT_TOP] + hh // 2)
            cx = min(w - 1, stats[i, cv2.CC_STAT_LEFT] + ww // 2)
            if keep_band[cy, cx] > 0:
                continue
        if min_area <= a <= max_area:
            out[lab == i] = 255
            kept += 1
    if kept:
        out = cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    return out, kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--prob", required=True)
    ap.add_argument("--outdir", default=str(ROOT / "output_v11_ocr"))
    ap.add_argument("--thr", type=float, default=0.30, help="保护区外阈值")
    ap.add_argument("--thr-ocr", default="0.55", help="保护区内阈值，可逗号分隔多档")
    ap.add_argument("--ocr-dilate", type=int, default=4)
    ap.add_argument("--line-dilate", type=int, default=4)
    ap.add_argument("--close", type=int, default=3)
    ap.add_argument("--dilate", type=int, default=2)
    ap.add_argument("--det-side", type=int, default=1600)
    ap.add_argument("--clean-orphans", dest="orphans", action="store_true", default=False,
                    help="擦除保护区外的孤立小墨块；默认关闭，OCR 漏检时会误伤印刷")
    ap.add_argument("--straight", choices=["loose", "normal", "strict", "none"],
                    default="normal",
                    help="任意方向直线保护强度；loose 保住更多图形线，none 关闭")
    ap.add_argument("--no-straight", dest="straight", action="store_const", const="none",
                    help="关掉任意方向直线保护（几何题图形框线靠它保住）")
    ap.add_argument("--short-line", dest="short_line", action="store_true",
                    default=False,
                    help="短直线硬保护（文字框内的等号/分数线）。默认关闭："
                         "实测会把学生手写的横竖线一起保住，详见 short_line_mask 注释")
    ap.add_argument("--short-tol", type=float, default=4.0,
                    help="短段允许的角度偏差（度），配合 --short-line 使用")
    ap.add_argument("--no-orphans", dest="orphans", action="store_false")
    ap.add_argument("--side-notes", action="store_true",
                    help="把落在正文列之外的 OCR 框当作页边手写，不保护并擦掉")
    ap.add_argument("--heuristic", action="store_true",
                    help="模型之外的手写兜底通道（强力档用）：保护区外的孤立深色墨团")
    ap.add_argument("--heur-mean-gray", type=float, default=178,
                    help="兜底通道的墨块平均灰度上限，越小越保守")
    ap.add_argument("--orphan-max-area", type=float, default=0.0015,
                    help="孤立墨块面积上限（占全图比例）")
    ap.add_argument("--boxes-json", default=None,
                    help="把本次 OCR 的框与置信度存成 json，供 text_boxes 复用，"
                         "避免同一页重复识别一遍")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    img = imread_u(args.image)
    prob_img = imread_u(args.prob)
    if img is None or prob_img is None:
        raise SystemExit("读取图像或概率图失败")
    prob = prob_img[:, :, 0].astype(np.float32) / 255.0
    if prob.shape[:2] != img.shape[:2]:
        prob = cv2.resize(prob, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)

    boxes, texts, scores = detect_ocr(img, args.det_side)
    print(f"OCR 文本框: {len(boxes)}")
    with open(outdir / "ocr_text.txt", "w", encoding="utf-8") as f:
        for t, s, b in zip(texts, scores, boxes):
            f.write(f"[{s:.2f}] {t}\n")

    if args.boxes_json:
        import json
        p = Path(args.boxes_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump({
                "image": str(args.image),
                "size": [img.shape[1], img.shape[0]],
                "boxes": [[[int(x), int(y)] for x, y in b] for b in boxes],
                "scores": [round(float(s), 4) for s in scores],
                "texts": texts,
            }, f, ensure_ascii=False)
        print(f"OCR 结果已存 {p}")

    notes = side_notes(boxes, img.shape[1]) if (args.side_notes or args.heuristic) else set()
    if notes:
        print(f"页边批注（不保护并擦除）: {len(notes)} 处")
    prot, hard, soft = build_protect(img, boxes, args.ocr_dilate, args.line_dilate,
                                    args.straight, skip=notes, hard_out=True,
                                    short_line=args.short_line,
                                    short_tol=args.short_tol)
    imwrite_u(outdir / "ocr_overlay.png", overlay_ocr(img, boxes, scores))
    imwrite_u(outdir / "protect_mask.png", prot)
    # 下游颜色擦除用 soft（表格线 + loose 直线）：几何图的内部短斜线
    # （三角形里 100~200px 的连线）够不到 strict 的长度门槛，用 strict 会漏保，
    # 图被擦成只剩外框。文字行里那些"看起来像直线"的手写横线由下游按
    # 「是否落在文字框内」二次筛掉。
    imwrite_u(outdir / "straightmask.png", soft)
    imwrite_u(outdir / "straightmask_strict.png", hard)

    orph = np.zeros(img.shape[:2], np.uint8)
    if args.orphans:
        orph, n_orph = orphan_mask(img, prot, max_area_ratio=args.orphan_max_area,
                                   keep_band=row_band(boxes, img.shape[1], img.shape[0]))
        print(f"孤立痕迹清理: {n_orph} 块")
        imwrite_u(outdir / "orphan_mask.png", orph)

    # 页边批注：不进保护区，而且直接进擦除 mask（模型对这类手写常常判 0，
    # 光靠「不保护」它也不会被擦）
    note_mask = np.zeros(img.shape[:2], np.uint8)
    if notes:
        for i in notes:
            cv2.fillPoly(note_mask, [boxes[i]], 255)
        note_mask = cv2.dilate(note_mask, cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (9, 9)))
        imwrite_u(outdir / "side_notes_mask.png", note_mask)

    heur = np.zeros(img.shape[:2], np.uint8)
    if args.heuristic:
        heur, n_heur = heuristic_handwriting(
            img, prot, mean_gray_max=args.heur_mean_gray)
        print(f"兜底通道墨块: {n_heur} 块")
        imwrite_u(outdir / "heuristic_mask.png", heur)

    thrs_in = [float(x) for x in str(args.thr_ocr).split(",") if x]
    for tin in thrs_in:
        m = make_final_mask(prob, prot, args.thr, tin, args.close, args.dilate,
                            hard=hard)
        if orph.any():
            m = cv2.bitwise_or(m, orph)
        if note_mask.any():
            m = cv2.bitwise_or(m, note_mask)
        if heur.any():
            m = cv2.bitwise_or(m, heur)
        m[hard > 0] = 0
        erased = img.copy()
        erased[m > 0] = 255
        tag = f"t{args.thr:.2f}_o{tin:.2f}"
        imwrite_u(outdir / f"final_mask_{tag}.png", m)
        imwrite_u(outdir / f"erase_white_{tag}.png", erased)
        cover = 100 * (m > 0).mean()
        print(f"thr_out={args.thr} thr_in={tin}: mask覆盖 {cover:.2f}%")

    print("输出目录:", outdir)


if __name__ == "__main__":
    main()
