"""颜色先验擦除：用彩色页面上的蓝笔掩码精确擦除，同时用黑印刷掩码保护印刷体。

背景：灰度化之后蓝色手写和黑色印刷的像素值几乎一样，DIS 分不开，
会把细密印刷当手写擦掉。彩色图上「蓝通道显著高于红通道」是极强的先验。

用法：
  python color_ink.py --base erase_white.png --color colorpage_page.png \
      --blue bluemask_page.png --prob clean_page_prob.png --out out.png
"""
import argparse
from pathlib import Path

import sysenv

sysenv.apply()

import cv2
import numpy as np


def imread_u(p, flags=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), flags)


def imwrite_u(p, im):
    ok, buf = cv2.imencode(Path(p).suffix or ".png", im)
    if ok:
        buf.tofile(str(p))


def print_protect_mask(bgr, sat_max=42, gray_max=170, neutral=8):
    """黑印刷保护：近中性的暗像素。
    在增强后的彩色页上取 gray<132，能覆盖大部分印刷笔画；
    蓝笔手写饱和度高、B-R 差大，不会被误保护。"""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    f = bgr.astype(np.int16)
    b, g, r = cv2.split(f)
    sat = f.max(axis=2) - f.min(axis=2)
    m = (sat < sat_max) & (np.abs(b - r) < neutral) & (gray < gray_max)
    return (m.astype(np.uint8)) * 255


def drop_small(mask, min_area=10):
    """去掉孤立小噪点，保留笔画。"""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[lab == i] = 255
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="当前擦除结果图（灰度或彩色）")
    ap.add_argument("--color", required=True, help="彩色页面图（A4 画布）")
    ap.add_argument("--blue", required=True, help="蓝笔掩码（A4 画布，同尺寸）")
    ap.add_argument("--blue2", default=None,
                    help="第二套蓝笔掩码（白平衡图算的），只补充印刷保护之外的部分")
    ap.add_argument("--prob", default=None, help="DIS 概率图（可选，用于补充灰笔）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, default=0.55, help="DIS 补充擦除阈值")
    ap.add_argument("--no-prob", action="store_true", help="完全不用 DIS，只靠颜色")
    ap.add_argument("--raw", default=None,
                    help="未增强的原始彩色页；印刷保护与纸底亮度都从它算，避免增强把蓝笔变灰")
    ap.add_argument("--min-area", type=int, default=10)
    ap.add_argument("--halo-dark", type=float, default=3.5,
                    help="周边清扫阈值：比纸底暗多少就算残留过渡带，默认 3.5")
    ap.add_argument("--halo-extend", type=int, default=7,
                    help="周边清扫的邻域外扩像素数，默认 7")
    ap.add_argument("--halo-iter", type=int, default=3,
                    help="周边清扫迭代轮数，默认 3；密集手写区靠迭代逐层吃干净")
    ap.add_argument("--speck-max", type=int, default=600,
                    help="文字框外孤立墨点的面积上限（像素），默认 600；0 关闭")
    ap.add_argument("--speck-gray", type=int, default=205,
                    help="孤立墨点的亮度判据，低于该灰度视为墨点，默认 205")
    ap.add_argument("--speck-near-x", type=int, default=45,
                    help="判断同伴的横向邻域（印刷字间距约 30px），默认 45")
    ap.add_argument("--speck-near-y", type=int, default=12,
                    help="判断同伴的纵向邻域，默认 12")
    ap.add_argument("--speck-group", type=float, default=2.0,
                    help="邻域暗像素超过本块面积的这个倍数就视为成组文字，保留，默认 2.0")
    ap.add_argument("--zone-thr", type=float, default=0.02,
                    help="手写密集区判据：滑窗内蓝掩码占比超过此值即为手写区，默认 0.02；0 关闭")
    ap.add_argument("--zone-block", type=int, default=40,
                    help="手写密集区的滑窗边长，默认 40")
    ap.add_argument("--zone-dark", type=float, default=1.5,
                    help="手写区内比纸底暗多少就清，默认 1.5（很淡的笔痕也算）")
    ap.add_argument("--zone-gray", type=int, default=244,
                    help="手写区内的绝对灰度阈值：低于它就清。极淡笔痕（200~240）"
                         "压不动纸底亮度，只能靠绝对值抓，默认 244")
    ap.add_argument("--zone-dark-max", type=float, default=40.0,
                    help="手写区净化的暗度上限：比纸底暗超过这个值的不动，"
                         "保住题干印刷字主体（darkness 80+），默认 40")
    ap.add_argument("--zone-near", type=int, default=25,
                    help="手写区净化只作用在离手写笔画多少像素内，默认 25；0 不限")
    ap.add_argument("--zone-gray-out", type=int, default=245,
                    help="文字框外手写区的绝对灰度阈值，默认 245（墨核也要清）")
    ap.add_argument("--faint-blue", type=int, default=6,
                    help="淡蓝补充判据：B-R 超过此值即认作淡淡的手写笔迹，默认 6；0 关闭")
    ap.add_argument("--faint-gray", type=int, default=242,
                    help="淡蓝补充的灰度上限，默认 242")
    ap.add_argument("--faint-near", type=int, default=18,
                    help="淡蓝补充只在离已确认手写多少像素内生效，默认 18")
    ap.add_argument("--halo-dark-max", type=float, default=55.0,
                    help="周边清扫的亮度上限：比纸底暗超过这个值的不动，"
                         "用来保住邻近的印刷字主体（灰过渡带一般 4~55），默认 55")
    ap.add_argument("--protect-dilate", type=int, default=0,
                    help="印刷保护掩码外扩（默认 0，外扩会吞掉手写笔画边缘）")
    ap.add_argument("--no-residual", action="store_true",
                    help="关闭残核回收（深墨笔迹核心即使近中性也被保护，会留黑点）")
    ap.add_argument("--residual-near", type=int, default=3,
                    help="残核回收的步长：从蓝掩码出发每轮外扩多少像素，默认 3")
    ap.add_argument("--residual-iter", type=int, default=2,
                    help="残核回收迭代轮数，默认 2；越大越能吃掉笔迹黑核，也越可能碰到被压的印刷")
    ap.add_argument("--residual-dark", type=float, default=10.0,
                    help="残核判定：比纸底暗多少才算墨核，默认 10")
    ap.add_argument("--residual-gray", type=int, default=205,
                    help="残核判定的灰度上限，默认 205（再浅的交给周边清扫/区净化）")
    ap.add_argument("--text", default=None,
                    help="OCR 文字框掩码；框内的印刷字禁止被残核扩张/周边清扫吃掉")
    ap.add_argument("--strong-thr", type=float, default=0.88,
                    help="推翻灰度保护所需的 DIS 置信度，默认 0.88；"
                         "黑笔手写只能靠这一条与黑印刷分开")
    ap.add_argument("--box-thr", type=float, default=0.55,
                    help="OCR 文字框内单独使用的 DIS 阈值，默认与框外一致 0.55。"
                         "实测印刷字在 DIS 上只有 0.0~0.2，手写 0.7~1.0，"
                         "区分度足够，不必单独抬高；需要更保印刷时再调高")
    ap.add_argument("--box-dense-thr", type=float, default=0.30,
                    help="文字框内的「手写覆盖区」判据：邻域平均 DIS 概率超过此值，"
                         "说明整行被手写盖住，行内按低阈值一并采纳，避免擦成断笔残渣。"
                         "默认 0.30；设 0 关闭这条")
    ap.add_argument("--box-dense-p", type=float, default=0.25,
                    help="覆盖区内单像素的放宽阈值，默认 0.25（印刷字实测 ≤0.2）")
    ap.add_argument("--box-block", type=int, default=31,
                    help="覆盖区密度的邻域边长，默认 31 像素")
    ap.add_argument("--straight", default=None,
                    help="图形框线/表格线掩码（OCR 阶段产出）；这些线绝不擦除。"
                         "DIS 对几何题的三角边响应很高，不硬保护就会被整块擦掉")
    ap.add_argument("--line-gray", type=int, default=222,
                    help="线保护只认这个灰度以下的真实墨迹，默认 222")
    ap.add_argument("--text-halo-dark", type=float, default=28.0,
                    help="文字框内允许清扫的亮度上限：只清比纸底暗 3.5~28 的浅灰带，"
                         "印刷字主体（darkness 80+）不受影响，默认 28")
    args = ap.parse_args()

    base = imread_u(args.base)
    color = imread_u(args.color)
    blue = imread_u(args.blue, cv2.IMREAD_GRAYSCALE)

    # 上一阶段没产出（例如图片损坏或路径中文异常）时 imread 返回 None，
    # 直接 .shape 会抛 AttributeError，报错信息只剩 "'NoneType' object has no attribute 'shape'"
    for label, arr, src in (("底图", base, args.base),
                            ("彩色图", color, args.color),
                            ("蓝笔掩码", blue, args.blue)):
        if arr is None:
            raise SystemExit("读取%s失败: %s" % (label, src))

    h, w = base.shape[:2]
    if color.shape[:2] != (h, w):
        color = cv2.resize(color, (w, h), interpolation=cv2.INTER_AREA)
    if blue.shape[:2] != (h, w):
        blue = cv2.resize(blue, (w, h), interpolation=cv2.INTER_NEAREST)

    protect_src = color
    if args.raw:
        raw = imread_u(args.raw)
        if raw is not None and raw.shape[:2] == (h, w):
            protect_src = raw

    # OCR 文字框：印刷字所在区域，残核扩张与周边清扫不许进入（蓝掩码本身仍照常擦）
    textbox = None
    if args.text:
        tb = imread_u(args.text, cv2.IMREAD_GRAYSCALE)
        if tb is not None:
            if tb.shape[:2] != (h, w):
                tb = cv2.resize(tb, (w, h), interpolation=cv2.INTER_NEAREST)
            textbox = tb > 0
            print(f"[颜色] 文字框保护 {100.0 * textbox.mean():.2f}%")
            print("[进度] 64 文字框识别完成", flush=True)
    protect = print_protect_mask(protect_src)
    protect_dilate = getattr(args, "protect_dilate", 0)
    if protect_dilate > 0:
        protect = cv2.dilate(protect, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
                             iterations=protect_dilate)

    # 图形框线/表格线：从 OCR 阶段接过来的直线保护。
    # 这一层与 protect 分开存，因为 finish 阶段要把「残核回收」从 protect 里
    # 挖掉（深墨手写核心也落在 protect 里），但图形线不能被同一条规则挖掉，
    # 否则几何题的边又会被擦断。
    straight = None
    if getattr(args, "straight", None):
        st = imread_u(args.straight, cv2.IMREAD_GRAYSCALE)
        if st is not None:
            if st.shape[:2] != (h, w):
                st = cv2.resize(st, (w, h), interpolation=cv2.INTER_NEAREST)
            # 掩码本身是「线段 + 6px 圆盘膨胀」，宽达 13px，整片当保护会把
            # 贴着图形边写的手写一起救下来。这里只取掩码范围内真正的墨迹像素
            # （线本身只有 3~4px 宽），再外扩 1px 盖住抗锯齿边。
            gcol = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
            line_ink = ((st > 0) & (gcol < args.line_gray)).astype(np.uint8)
            # 文字行里的"直线"是手写横线/分数线/下划线，不是印刷图形边：
            # 学生把 "BD=DE"、"∠2=∠3=90°" 的横划写得很直，Hough 会当成印刷线
            # 保护起来，手写就永远擦不掉。按连通域看它与文字框的重叠比例，
            # 主要落在文字框里的线一律不算图形线。
            if textbox is not None and line_ink.any():
                n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(
                    line_ink, connectivity=8)
                drop = 0
                for i in range(1, n_lab):
                    if stats[i, cv2.CC_STAT_AREA] < 12:
                        continue
                    m_i = lab == i
                    if float((m_i & textbox).sum()) / float(stats[i, cv2.CC_STAT_AREA]) > 0.30:
                        line_ink[m_i] = 0
                        drop += 1
                if drop:
                    print(f"[颜色] 剔除文字行内的伪直线 {drop} 段")
            if int(line_ink.sum()) > 0:
                line_ink = cv2.dilate(line_ink, np.ones((3, 3), np.uint8), iterations=1)
            straight = line_ink > 0
            print(f"[颜色] 图形线保护 {100.0 * straight.mean():.2f}%")

    gray_f = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sigma = max(15.0, min(h, w) / 14.0)
    bg = cv2.GaussianBlur(gray_f, (0, 0), sigmaX=sigma, sigmaY=sigma)
    darkness = bg - gray_f

    hand = blue.copy()

    # 第二套掩码（白平衡后算的）：只取「印刷保护之外」的部分作为补充，
    # 它能补上原始色差漏掉的浅蓝笔画，又不会因为印刷沾色偏而误擦印刷
    if getattr(args, "blue2", None):
        b2 = imread_u(args.blue2, cv2.IMREAD_GRAYSCALE)
        if b2 is not None:
            if b2.shape[:2] != (h, w):
                b2 = cv2.resize(b2, (w, h), interpolation=cv2.INTER_NEAREST)
            b2n = cv2.bitwise_and(b2, cv2.bitwise_not(protect))
            print(f"[颜色] WB 补充掩码 {int((b2n>0).sum())} 像素（已剔除印刷）")
            hand = cv2.bitwise_or(hand, b2n)
    n_blue = int((blue > 0).sum())
    print(f"[颜色] 蓝笔掩码像素 {n_blue} ({n_blue * 100.0 / (h * w):.2f}%)")
    print("[进度] 68 蓝笔掩码完成", flush=True)

    # 淡蓝补充：写得很轻的笔迹饱和度低，进不了主蓝掩码，增强灰度化后与浅印刷
    # 难分，但它仍保留一点蓝偏（B-R）。只在「紧贴已确认手写的邻域」里采纳，
    # 所以不会把整片偏色纸底或中性黑印刷卷进来。
    if args.faint_blue > 0:
        src = protect_src.astype(np.int16)
        fb, fg, fr = cv2.split(src)
        fgray = cv2.cvtColor(protect_src, cv2.COLOR_BGR2GRAY)
        fsat = src.max(axis=2) - src.min(axis=2)
        near = cv2.dilate((blue > 0).astype(np.uint8),
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                    (args.faint_near * 2 + 1,) * 2)) > 0
        faint = ((fb - fr) > args.faint_blue) & (fsat > 18) & \
                (fgray < args.faint_gray) & near & (~(hand > 0))
        add = (faint.astype(np.uint8)) * 255
        n_f = int((add > 0).sum())
        if n_f:
            print(f"[颜色] 淡蓝补充 {n_f} 像素")
            hand = cv2.bitwise_or(hand, add)

    if args.prob and not args.no_prob:
        prob = imread_u(args.prob, cv2.IMREAD_GRAYSCALE)
        if prob.shape[:2] != (h, w):
            prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
        pv = prob.astype(np.float32) / 255.0
        # 黑笔写的手写和黑印刷在灰度上完全同色（都是 gray<170 的近中性暗像素），
        # print_protect_mask 会把手写一起保护下来，导致黑笔卷子几乎擦不掉。
        # 灰度分不开就只能靠模型的判断：本页实测印刷字在 DIS 上只有 0.0~0.2，
        # 手写 0.7~1.0，所以 0.88 以上足以推翻上面那层灰度保护。
        strong = pv > args.strong_thr
        n_un = int((strong & (protect > 0)).sum())
        if n_un:
            protect = cv2.bitwise_and(protect, cv2.bitwise_not(
                (strong.astype(np.uint8)) * 255))
            print(f"[颜色] 高置信笔画推翻灰度保护 {n_un} 像素")
        take = pv > args.thr
        # OCR 文字框里的字要更谨慎：文本框同时框住了印刷字和学生写在行内/行间的
        # 手写，一律不擦会让手写整片留下，按原阈值擦又会带走浅色细字。
        # 折中：框内只擦模型非常确信的（0.78 以上），框外照原阈值。
        if textbox is not None:
            take = np.where(textbox, pv > max(args.thr, args.box_thr), take)
            # 「擦一半留一半」：学生把解答直接写在印刷答案行上时，一行里手写和
            # 印刷混在一起，模型对印刷每字给 0.0~0.2、对手写给 0.6~1.0。按单像素
            # 0.88 判，手写只有部分笔画过线，剩下的形成断笔残渣 —— 看上去像没擦。
            # 这里改成看邻域：一片区域的平均概率高（说明整行是手写覆盖区）时，
            # 该区域内只要概率明显高于印刷（0.25 以上）就一并采纳。
            if args.box_dense_thr > 0:
                dens_p = cv2.blur(pv, (args.box_block, args.box_block))
                hot = (dens_p > args.box_dense_thr) & textbox
                if hot.any():
                    take = take | (hot & (pv > args.box_dense_p))
        extra = (take.astype(np.uint8)) * 255
        extra = drop_small(extra, args.min_area * 3)
        # DIS 的补充只在「非印刷」区域生效，避免再擦掉印刷
        extra = cv2.bitwise_and(extra, cv2.bitwise_not(protect))
        print(f"[颜色] DIS 补充像素 {int((extra > 0).sum())}")
        hand = cv2.bitwise_or(hand, extra)

    # 残核回收：墨水深蓝的笔画核心「饱和度不够高（进不了蓝掩码）、色偏又太大
    # （进不了近中性的印刷保护）」，原先两头都不管，在纸面上留下一片灰色碎笔迹。
    # 做法是从已确认的蓝掩码出发，沿「明显暗于纸底」的像素逐轮外扩，把同一笔
    # 的深核吃进来；因为只沿暗像素传播，不会蔓延到纸面。
    if not args.no_residual:
        nd = (gray_f < args.residual_gray) & (darkness > args.residual_dark)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                      (args.residual_near * 2 + 1, args.residual_near * 2 + 1))
        seed = (hand > 0)
        for _ in range(max(1, args.residual_iter)):
            grown = cv2.dilate(seed.astype(np.uint8), k) > 0
            add = nd & grown & (~seed)
            if textbox is not None:
                add = add & (~textbox)
            if not add.any():
                break
            seed = seed | add
        core = (seed & (~(hand > 0))).astype(np.uint8) * 255
        n_core = int((core > 0).sum())
        if n_core:
            protect = cv2.bitwise_and(protect, cv2.bitwise_not(core))
            hand = cv2.bitwise_or(hand, core)
            print(f"[颜色] 残核回收 {n_core} 像素")

    hand = cv2.bitwise_and(hand, cv2.bitwise_not(protect))

    # 笔画周边清扫：手写笔画周围 5px 内，凡比纸底暗的浅灰残留一并清掉。
    # 只清「已有手写判定」的邻域，所以不会碰到远处的印刷。
    # 迭代若干轮：手写密集处（算式区）中心的浅灰离蓝迹较远，单轮够不到，
    # 让清扫边缘成为下一轮的新种子，逐层向内吃干净。
    k_halo = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    total_add = 0
    for it in range(max(1, args.halo_iter)):
        region = cv2.dilate(hand, k_halo, iterations=getattr(args, "halo_extend", 7))
        # 邻域很小（仅笔画外 7px），不再受印刷保护限制：
        # 笔画边缘的半透明灰线本身就落在保护掩码里，不放开就永远擦不掉这圈轮廓。
        # 但必须设亮度上限：不加限制时，紧邻手写的印刷字（darkness 80~160）也会被
        # 当成残留清掉，页面上的题干就会一块块缺字。
        resid = (region > 0) & (hand == 0) & (darkness > args.halo_dark) \
            & (darkness < args.halo_dark_max)
        if textbox is not None:
            # 框内：只清极浅的灰带（笔画边缘的半透明拖尾），印刷字主体留给下面
            resid = np.where(textbox, resid & (darkness < args.text_halo_dark), resid)
        add = (resid.astype(np.uint8)) * 255
        n_add = int((add > 0).sum())
        if not n_add:
            break
        total_add += n_add
        hand = cv2.bitwise_or(hand, add)
    if total_add:
        print(f"[颜色] 周边清扫 补 {total_add} 像素")
        print("[进度] 78 周边清扫完成", flush=True)

    hand = drop_small(hand, args.min_area)

    # 孤立墨点净化：文字框之外、不与手写连通的小块暗斑（淡笔痕、纸张污点、
    # 擦除后残留的碎屑）一律清掉。有 OCR 文字框兜着，框内的印刷字与标点不受影响。
    if args.speck_max > 0:
        tb = textbox if textbox is not None else np.zeros((h, w), bool)
        g = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        cand = (g < args.speck_gray) & (~tb) & (hand == 0)
        cand = cand.astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
        # 积分图：判断某个小块周围有没有「同伴」。
        # 印刷字总是成行成组出现，孤立污点四周是空纸。OCR 偶尔漏掉个别字
        # （"一、""7、"），没有这一步就会被当成污点整块抹掉。
        integ = cv2.integral(cand)
        spk = np.zeros_like(cand)
        cnt = 0
        pad_x, pad_y = args.speck_near_x, args.speck_near_y
        for i in range(1, n):
            a = stats[i, cv2.CC_STAT_AREA]
            if a > args.speck_max:
                continue
            x, y = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
            ww, hh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
            x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
            x2, y2 = min(w, x + ww + pad_x), min(h, y + hh + pad_y)
            box = int(integ[y2, x2] - integ[y1, x2] - integ[y2, x1] + integ[y1, x1])
            if box > a * args.speck_group:
                continue  # 周围还有别的字 → 当印刷保留
            # 细长横/竖线（"一"、破折号、下划线）外形和污点接近，但是印刷元素
            if ww > hh * 4 or hh > ww * 4:
                continue
            spk[lab == i] = 1
            cnt += 1
        if cnt:
            spk = cv2.dilate(spk, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            spk = spk.astype(np.uint8) * 255
            print(f"[颜色] 孤立墨点净化 {cnt} 块，补 {int((spk>0).sum())} 像素")
            hand = cv2.bitwise_or(hand, spk)

    # 手写密集区整体净化：蓝笔写得密的区块（算式区）里，淡到灰度接近纸白的
    # 笔痕用任何单像素判据都抓不到，但它们所在的整片区域已经被判定为手写区，
    # 区内比纸底稍暗的像素一并清掉。OCR 文字框仍然豁免，印刷字不受牵连。
    if args.zone_thr > 0:
        # 密度原来只按蓝笔算，黑笔手写（中性笔、铅笔）根本不产生 zone，
        # 于是擦完之后留下一片片灰碎笔迹。改成「已判定手写（含黑笔）」的密度。
        dens = cv2.blur(((hand > 0) | (blue > 0)).astype(np.float32),
                        (args.zone_block, args.zone_block))
        zone = (dens > args.zone_thr).astype(np.uint8) * 255
        k_zone = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (args.zone_block * 2 + 1, args.zone_block * 2 + 1))
        zone = cv2.dilate(zone, k_zone) > 0
        # 手写区净化不受文字框限制：孩子常在题干行内写算式，OCR 行框把印刷和
        # 手写框在一起，若整框保护，手写区的淡笔痕永远清不掉。
        # 改用「暗度上限」区分：印刷字主体 darkness 80+，淡笔痕 <40。
        base_extra = zone & (hand == 0)
        # 只在手写笔画附近生效：淡淡的印刷行（右下部受光弱、灰度浅）与淡笔迹
        # 在数值上几乎重合，拉开距离限制后就不会整行被抹掉。
        if args.zone_near > 0:
            near_hand = cv2.dilate(
                (hand > 0).astype(np.uint8),
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                          (args.zone_near * 2 + 1,) * 2)) > 0
            base_extra = base_extra & near_hand
        faint = (darkness > args.zone_dark) | (gray_f < args.zone_gray)
        if textbox is not None:
            # 文字框内：只清浅灰带，印刷字主体（darkness 80+）留住
            extra_in = base_extra & textbox & faint & (darkness < args.zone_dark_max)
            # 文字框外的手写区：这里是纯手写，暗度和印刷一样深（墨核），
            # 只能整片清，否则永远留一片灰色碎笔迹
            extra_out = base_extra & (~textbox) & \
                ((darkness > args.zone_dark) | (gray_f < args.zone_gray_out))
            extra = extra_in | extra_out
        else:
            extra = base_extra & faint & (darkness < args.zone_dark_max)
        add = (extra.astype(np.uint8)) * 255
        n_z = int((add > 0).sum())
        if n_z:
            print(f"[颜色] 手写区整体净化 补 {n_z} 像素")
            print("[进度] 84 手写区净化完成", flush=True)
            hand = cv2.bitwise_or(hand, add)

    # 图形线最终否决权：前面所有判据（DIS 补充、残核回收、周边清扫、
    # 手写区净化、孤立墨点）都可能落到几何图的边上，这里统一剔除一次。
    # 放在最后一步，任何后加的 mask 都逃不掉这道闸。
    if straight is not None:
        n_bak = int((hand > 0).sum())
        hand[straight] = 0
        n_back = n_bak - int((hand > 0).sum())
        if n_back:
            print(f"[颜色] 图形线救回 {n_back} 像素")

    # 印刷图形线保护：几何图的边是浅灰细线（抗锯齿后灰度约 165~232），没有
    # 深黑笔芯；手写笔画一定有暗核。凡是「中灰、且 3×3 邻域内没有暗核」的像素
    # 一律按印刷处理 —— 这条专门捡直线检测漏掉的斜边、弧线和辅助线。
    core = (gray_f < 145).astype(np.uint8)
    core_near = cv2.dilate(core, np.ones((3, 3), np.uint8)) > 0
    mid = (gray_f >= 158) & (gray_f <= 240) & (~core_near)
    n_mid = int((hand[mid] > 0).sum())
    if n_mid:
        hand[mid] = 0
        print(f"[颜色] 中灰细线保护 {n_mid} 像素")

    ratio = (hand > 0).sum() * 100.0 / (h * w)
    print(f"[颜色] 最终擦除 {ratio:.2f}%  (保护印刷 {int((protect>0).sum())} 像素)")

    out = base.copy()
    # 填充值取「邻域内的纸白」和「大尺度纸底估计」里的较大者：
    # 手写密集区（算式区）笔画间隙只有几像素，小窗口取最大值仍会落在笔迹上，
    # 填出来就是一片灰；大尺度纸底（bg）平滑掉了笔迹，正好补上这个漏洞。
    base_gray = out if out.ndim == 2 else cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    bright = cv2.dilate(base_gray, cv2.getStructuringElement(cv2.MORPH_RECT, (31, 31)))
    fill_val = np.maximum(bright.astype(np.float32), bg)
    fill_val = cv2.GaussianBlur(fill_val, (0, 0), sigmaX=5, sigmaY=5)
    fill_val = np.clip(fill_val, 0, 255).astype(np.uint8)
    if out.ndim == 3:
        out[hand > 0] = np.repeat(fill_val[hand > 0][:, None], 3, axis=1)
    else:
        out[hand > 0] = fill_val[hand > 0]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    imwrite_u(args.out, out)
    print(f"[颜色] 输出 {args.out}")


if __name__ == "__main__":
    main()
