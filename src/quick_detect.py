# -*- coding: utf-8 -*-
"""上传后的快速预览：只做几何判断，不擦除。

给前端三样东西：
  preview   转正后的整图预览（长边 1600），用户拿它当底图
  corners   页边四点（预览坐标），用户看出来不对就拖
  line      中缝建议线（预览坐标），只在判为对开双页时给

坐标一律用「预览图坐标」，前端提交时除以 scale 还原成原图像素，
正好等于 exam_cleaner 的 --corners / --split-x 需要的基准：
  --corners 收原图像素（也收 0~1 比例），内部 order_points 会自己排好四点顺序
  --split-x 收 0~1 比例，基准是透视矫正后的宽度

为什么这里不做 UVDoc：它要几秒且要另一套环境，预览阶段只求快。
它影响的只是纸面弯曲，不影响「纸边在哪」，用户拖四点就能覆盖。
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exam_cleaner as ec          # noqa: E402
import orient as orient_mod        # noqa: E402

PREVIEW_SIDE = 1600
SHRINK = 0.008      # 与 exam_cleaner 自动分支一致，剥掉贴边的桌面/手指


def imread_u(p):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_u(p, img, quality=88):
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if ok:
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        buf.tofile(str(p))
    return ok


def judge_double(page, gx):
    """复现 exam_cleaner auto 分支的四道门槛。

    两边判据必须一致，否则会出现「预览说这是双页画了线、真正处理时又不切」，
    用户看到的结果和预览对不上。
    """
    h, w = page.shape[:2]
    wh = w / float(max(1, h))
    gxf = gx / float(max(1, w))
    if wh < 1.30:
        return False, "宽高比 %.2f，不像对开双页" % wh, wh, gxf
    if not (0.42 <= gxf <= 0.58):
        return False, "中缝位置 %.2f 不在正中" % gxf, wh, gxf
    lw, rw = wh * gxf, wh * (1.0 - gxf)
    if not (0.58 <= lw <= 0.88 and 0.58 <= rw <= 0.88):
        return False, "切开两页比例 %.2f/%.2f 不像单页" % (lw, rw), wh, gxf
    if not ec.gutter_is_binding(page, gx):
        return False, "中缝位置有内容，不像装订缝", wh, gxf
    return True, "证据充分", wh, gxf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--preview", required=True)
    ap.add_argument("--no-orient", action="store_true")
    ap.add_argument("--angle", type=int, default=-1, choices=[-1, 0, 90, 180, 270],
                    help="强制顺时针旋转角度；-1 表示交给自动判定")
    args = ap.parse_args()

    t0 = time.time()
    info = {"ok": False, "error": None, "angle": 0, "ms": 0}

    img = imread_u(args.image)
    if img is None:
        info["error"] = "图片读取失败"
        Path(args.out_json).write_text(json.dumps(info, ensure_ascii=False),
                                       encoding="utf-8")
        return 2

    # 1) 纸边四点。先在原图上检测，顺便用它决定「要不要判方向」。
    try:
        pts, method = ec.detect_page(img)
    except Exception as e:  # noqa: BLE001
        info["error"] = "页边检测失败: %s" % e
        Path(args.out_json).write_text(json.dumps(info, ensure_ascii=False),
                                       encoding="utf-8")
        return 3
    info["detect"] = str(method)

    # 2) 方向归一。
    #    --angle >= 0 是用户在预览里手动转过：照它顺时针转正，不再跑自动 OCR 判方向，
    #    否则后端重判一次会和用户在预览上画的四点/中线错位。
    #    --angle = -1 走自动：orient 要对 2~4 个候选方向各跑一次 OCR，是预览里最贵的一步，
    #    所以先看纸本身在画面里是竖是横：竖的（宽高比 < 1.15）走不到双页判据上，
    #    直接按 0 度出预览，单页从 5.5 秒降到 1 秒内。
    forced = getattr(args, "angle", -1)
    angle = 0
    if forced is not None and forced >= 0:
        angle = forced
        if forced:
            img = orient_mod.rotate_by(img, forced)
            pts, method = ec.detect_page(img)
            info["detect"] = str(method)
            print("[方向] 按预览指定顺时针旋转 %d° → %dx%d"
                  % (forced, img.shape[1], img.shape[0]))
    elif not args.no_orient:
        bx = pts[:, 0].max() - pts[:, 0].min()
        by = pts[:, 1].max() - pts[:, 1].min()
        wh0 = bx / float(max(1.0, by))
        info["wh0"] = round(float(wh0), 3)
        if wh0 >= 1.15:
            try:
                # 先打一枪：原图就能读得很顺、文字行是横条，说明已经是正立的，
                # 不必再把 90/180/270 挨个试一遍（每个方向一次 OCR，约 1.2 秒）。
                # 倒置的图 OCR 置信度会明显掉下来，所以这里用高门槛卡住。
                s0, c0, conf0, _cn0, med = orient_mod.ocr_probe(img)
                if conf0 >= 0.85 and c0 >= 100 and med >= 0.9:
                    print("[方向] 原图已正立（conf %.2f / %d 字 / 框比 %.2f），不试其他方向"
                          % (conf0, c0, med))
                    angle = 0
                else:
                    angle, _oi = orient_mod.detect(img)
                if angle:
                    img = orient_mod.rotate_by(img, angle)
                    pts, method = ec.detect_page(img)
                    info["detect"] = str(method)
            except Exception as e:  # noqa: BLE001
                print("[方向] 判定失败，按原样处理: %s" % e)
        else:
            print("[方向] 纸面在画面里是竖的（宽高比 %.2f），跳过 OCR 判方向" % wh0)
    info["angle"] = int(angle)

    oh, ow = img.shape[:2]
    pts = ec.shrink_quad(np.array(pts, dtype=np.float32), SHRINK)

    # 3) 先切到正视，再判中缝。判定与最终处理走同一条几何链（trim + 逐边扫描），
    #    否则宽高比会差一点点，边界样本上两边结论就会不一致。
    is_double, why, wh, gxf = False, "未判定", 0.0, 0.5
    try:
        warped = ec.warp_perspective(img, pts)
        page = ec.trim_to_paper(warped)
        page = ec.scan_paper_bounds(page)
        gx = ec.find_gutter(page)
        is_double, why, wh, gxf = judge_double(page, gx)
    except Exception as e:  # noqa: BLE001
        print("[切分] 判定失败，按单页处理: %s" % e)

    info.update({
        "ok": True,
        "is_double": bool(is_double),
        "why": why,
        "wh": round(float(wh), 3),
        "split_x": round(float(gxf), 4) if is_double else None,
        "ow": int(ow),
        "oh": int(oh),
    })

    # 4) 预览图 + 预览坐标
    scale = min(1.0, PREVIEW_SIDE / float(max(ow, oh)))
    if scale < 1.0:
        pv = cv2.resize(img, (max(1, int(ow * scale)), max(1, int(oh * scale))),
                        interpolation=cv2.INTER_AREA)
    else:
        pv = img
    imwrite_u(args.preview, pv)

    info["scale"] = round(float(scale), 6)
    info["pw"], info["ph"] = int(pv.shape[1]), int(pv.shape[0])
    info["corners"] = [[round(float(x * scale), 2), round(float(y * scale), 2)]
                       for x, y in pts]

    if is_double:
        tl, tr, br, bl = [np.array(p, dtype=np.float32) for p in pts]
        u = float(gxf)
        a = tl + (tr - tl) * u
        b = bl + (br - bl) * u
        info["line"] = [[round(float(a[0] * scale), 2), round(float(a[1] * scale), 2)],
                        [round(float(b[0] * scale), 2), round(float(b[1] * scale), 2)]]
    else:
        info["line"] = None

    info["ms"] = int((time.time() - t0) * 1000)
    Path(args.out_json).write_text(json.dumps(info, ensure_ascii=False),
                                   encoding="utf-8")
    print("[预览] %.1fs 双页=%s %s" % (info["ms"] / 1000.0, is_double, why))
    return 0


if __name__ == "__main__":
    sys.exit(main())
