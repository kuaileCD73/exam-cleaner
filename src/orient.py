# -*- coding: utf-8 -*-
"""方向归一：判定照片里的试卷该转多少度才是「文字正立」。

为什么需要：
  横着拍一张竖版卷子，纸在画面里是「宽 > 高」的。自动切页按宽高比判定
  「这是对开双页」，于是把一张卷子劈成左右两半，内容被压扁、缺字，
  甚至切出半张空白纸。必须先判方向、转正，再判是否双页。

判据（实测总结出来的，别轻易改）：
  1) 不信 EXIF。手机照片的 Orientation 常常和像素实际方向不一致
     （样本 4032x3024 像素已正立，EXIF 却标 6），照它转会直接转错 90°。
  2) 用 OCR 检测框的「宽高比」判排版方向，而不是像素投影。
     文字行框天然是长条：横排时框宽 >> 高，整篇文字被旋转 90° 时反过来。
     像素投影会被满纸手写填空搞乱（实测横竖判反）。
  3) 候选方向各跑一次 OCR，用「置信度 × 字符数^0.5 × 中文占比加成」打分。
     只看字符数会把乱码方向选出来，必须让置信度占主导。

用法：
  python orient.py 照片.jpg
  python orient.py 照片.jpg --json --save 转正.jpg
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

OCR_SIDE = 1000


def imread_u(p, flags=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), flags)


def rotate_by(img, angle):
    """顺时针旋转 angle 度（只支持 0/90/180/270）。"""
    angle %= 360
    if angle == 0:
        return img
    if angle == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError("angle must be 0/90/180/270")


_ENGINE = None


def get_engine():
    """取 RapidOCR 引擎，本进程内复用（挂在 builtins 上）。

    run_pipeline 用 runpy 逐阶段执行，模块级全局不会跨调用存活，
    只靠 _ENGINE 时每次都要重新初始化三个 onnx 会话。
    """
    global _ENGINE
    if _ENGINE is not None:
        return _ENGINE
    import builtins
    cache = getattr(builtins, "_EXAM_OCR_CACHE", None)
    if cache is None:
        cache = {}
        setattr(builtins, "_EXAM_OCR_CACHE", cache)
    key = int(OCR_SIDE)
    if key in cache:
        _ENGINE = cache[key]
        print("[OCR] 复用本进程已初始化的识别引擎", flush=True)
        return _ENGINE
    from rapidocr_onnxruntime import RapidOCR
    _ENGINE = RapidOCR(det_limit_side_len=key, det_limit_type="max")
    cache[key] = _ENGINE
    return _ENGINE


def _prep(img, long_side=OCR_SIDE):
    h, w = img.shape[:2]
    s = min(1.0, long_side / float(max(h, w)))
    if s < 1.0:
        return cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))),
                          interpolation=cv2.INTER_AREA), 1.0 / s
    return img, 1.0


def cn_ratio(text):
    if not text:
        return 0.0
    cn = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return cn / float(len(text))


# 正常试卷上会出现的字符：汉字、数字、字母、常用标点与数学符号。
# 图被转错方向时，识别结果会大量落在这些字符之外。
_PUNCT = set("，。、；：？！（）()《》“”‘’—…·-+×÷=<>/\\%.,:;'\"!?[]【】")


def valid_ratio(text):
    if not text:
        return 0.0
    ok = 0
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff":
            ok += 1
        elif ch.isdigit() or ch.isalpha() or ch in _PUNCT or ch.isspace():
            ok += 1
    return ok / float(len(text))


def ocr_probe(img):
    """跑一次 OCR，返回 (打分, 字符数, 平均置信度, 中文占比, 框宽高比中位数)。

    关键：必须 use_cls=False。
    方向分类器会把每一行文字先转正再识别，于是不管整页转了多少度都能「读得通」，
    0/180、90/270 的打分被抹平（实测 90°:9.68 vs 270°:9.64，判反），
    关掉之后错方向的识别结果会明显退化（90°:5.74 vs 270°:9.61）。
    """
    im, _ = _prep(img)
    try:
        res, _ = get_engine()(im, use_cls=False)
    except TypeError:
        res, _ = get_engine()(im)
    except Exception:
        return 0.0, 0, 0.0, 0.0, 0.0
    if not res:
        return 0.0, 0, 0.0, 0.0, 0.0

    chars, confs, ratios, texts = 0, [], [], []
    for it in res:
        box = np.array(it[0], dtype=np.float32)
        txt = it[1] if len(it) > 1 and it[1] else ""
        conf = float(it[2]) if len(it) > 2 else 0.0
        bw = float(np.linalg.norm(box[1] - box[0]))
        bh = float(np.linalg.norm(box[2] - box[1]))
        if bw > 2 and bh > 2:
            ratios.append(bw / bh)
        if not txt:
            continue
        chars += len(txt)
        confs.append(conf)
        texts.append(txt)

    if not chars:
        return 0.0, 0, 0.0, 0.0, float(np.median(ratios)) if ratios else 0.0

    mc = sum(confs) / len(confs)
    cnr = cn_ratio("".join(texts))
    vr = valid_ratio("".join(texts))
    med = float(np.median(ratios)) if ratios else 0.0
    # 置信度主导，字符数只做轻微加权，中文占比与「识别结果像不像正常试卷文字」各占一部分
    score = mc * (chars ** 0.5) * (0.6 + 0.4 * cnr) * (0.5 + 0.5 * vr)
    return score, chars, mc, cnr, med


def detect(img, verbose=True):
    """返回 (顺时针角度, 诊断信息)。"""
    # 第一枪：原图直接识别，同时拿到排版方向
    s0, c0, conf0, cn0, med = ocr_probe(img)

    if med <= 0 or (0.72 <= med <= 1.38):
        # 框形状不能给出明确结论（或不规则），四个方向全试
        cands = [0, 90, 180, 270]
        axis = "未知"
    elif med < 0.72:
        cands = [90, 270]   # 文本行是竖长条 → 整篇被转了 90°
        axis = "竖排"
    else:
        cands = [0, 180]    # 文本行是横长条 → 只需区分正 / 倒
        axis = "横排"

    scores = {0: (s0, c0, conf0, cn0)}
    for a in cands:
        if a == 0:
            continue
        scores[a] = ocr_probe(rotate_by(img, a))[:4]

    best = max(cands, key=lambda k: scores[k][0])

    # 0 与 180 分不出高下时，保持不动：倒置的概率远低于正立
    if set(cands) == {0, 180} and best == 180:
        s180 = scores[180][0]
        if s180 < scores[0][0] * 1.10:
            best = 0

    info = {
        "angle": best,
        "axis": axis,
        "box_ratio": round(med, 3),
        "cands": cands,
        "probe": {str(k): {"score": round(v[0], 2), "chars": v[1],
                           "conf": round(v[2], 3), "cn": round(v[3], 3)}
                  for k, v in scores.items()},
    }
    if verbose:
        detail = " ".join(f"{k}°:{v[1]}字/{v[2]:.2f}/{v[3]:.2f}" for k, v in scores.items())
        print(f"  [方向] 框宽高比{med:.2f}({axis}) | {detail} → 旋转 {best}°")
    return best, info


def total_angle(path, verbose=True):
    img = imread_u(path)
    if img is None:
        return 0, {"error": "读取失败"}
    a, info = detect(img, verbose=verbose)
    info["total_angle"] = a
    return a, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--save", default=None, help="把转正后的图存到该路径")
    args = ap.parse_args()

    ang, info = total_angle(args.image, verbose=not args.json)
    if args.save:
        out = rotate_by(imread_u(args.image), ang)
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        cv2.imencode(".jpg", out)[1].tofile(args.save)
        if not args.json:
            print(f"  [方向] 已存转正图 {args.save} {out.shape[1]}x{out.shape[0]}")
    if args.json:
        print(json.dumps(info, ensure_ascii=False))
    else:
        print(f"  应顺时针旋转 {ang}°")
    return 0


if __name__ == "__main__":
    sys.exit(main())
