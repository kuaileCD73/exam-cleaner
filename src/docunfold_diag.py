# -*- coding: utf-8 -*-
"""快速诊断 DocUnfold：在指定区域用不同尺寸推理，保存输入/输出对照并打印统计。"""
import argparse
import importlib
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "models" / "DocUnfold" / "DocUnfold-main"))
m = importlib.import_module("models.DocUnfold")
m.math = math
from models.DocUnfold import DocUnfold  # noqa: E402


def imread(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def imwrite(p, img):
    ok, b = cv2.imencode(Path(p).suffix or ".png", img)
    if ok:
        b.tofile(p)


def infer(model, bgr, device, seed=0):
    h, w = bgr.shape[:2]
    ph = (8 - h % 8) % 8
    pw = (8 - w % 8) % 8
    if ph or pw:
        bgr = cv2.copyMakeBorder(bgr, 0, ph, 0, pw, cv2.BORDER_REFLECT)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    torch.manual_seed(seed)
    with torch.no_grad():
        y = model(x)
        if isinstance(y, (list, tuple)):
            y = y[0]
    out = y[0].cpu().numpy().transpose(1, 2, 0)
    out = np.clip(out * 255, 0, 255).astype(np.uint8)
    out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    return out[:h, :w]


def stats(name, img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    print(f"{name}: mean={g.mean():.1f} dark(<120)={100*(g<120).mean():.2f}% "
          f"mid(120-220)={100*((g>=120)&(g<220)).mean():.2f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--outdir", default=str(ROOT / "output_v10_diag"))
    ap.add_argument("--box", default="100,760,1356,1016", help="x1,y1,x2,y2")
    ap.add_argument("--sizes", default="256,512")
    args = ap.parse_args()

    device = torch.device("cpu")
    net = DocUnfold()
    ck = torch.load(args.weights, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck)
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    miss, unexp = net.load_state_dict(sd, strict=False)
    print("missing", len(miss), "unexpected", len(unexp))
    net.eval().to(device)

    img = imread(args.image)
    x1, y1, x2, y2 = map(int, args.box.split(","))
    crop = img[y1:y2, x1:x2]
    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    imwrite(Path(args.outdir) / "crop_input.png", crop)
    stats("input ", crop)

    for s in args.sizes.split(","):
        s = int(s)
        # 居中裁 s×s（若区域不够则缩放/填充）
        h, w = crop.shape[:2]
        if h >= s and w >= s:
            cy, cx = h // 2, w // 2
            c = crop[cy - s // 2:cy + s // 2, cx - s // 2:cx + s // 2]
        else:
            c = cv2.resize(crop, (s, s))
        out = infer(net, c, device)
        stats(f"out{s}", out)
        # 左右拼接
        combo = np.hstack([c, out])
        imwrite(Path(args.outdir) / f"cmp_{s}.png", combo)
        print("saved", f"cmp_{s}.png")


if __name__ == "__main__":
    main()
