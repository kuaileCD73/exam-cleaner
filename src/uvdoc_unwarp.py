# -*- coding: utf-8 -*-
"""
UVDoc 前置矫正（在 .venv_paddle 环境运行）
把照片做几何去弯折/去透视，输出中间图，供 exam_cleaner 继续处理。

用法:
  .venv_paddle\\Scripts\\python.exe src\\uvdoc_unwarp.py 输入.jpg --out 中间图.png
"""
import argparse
import shutil
from pathlib import Path

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--out", required=True, help="输出图片路径")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    from paddleocr import TextImageUnwarping

    model = TextImageUnwarping(model_name="UVDoc", device=args.device)
    results = model.predict(input=args.input)
    if not results:
        raise SystemExit("UVDoc 无输出")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    # 优先直接取结果图像数组
    res = results[0]
    arr = None
    for key in ("doc_preprocessor_res", "unwarp"):
        try:
            cand = res[key]
        except Exception:
            continue
        if isinstance(cand, dict):
            arr = cand.get("output_img")
        elif hasattr(cand, "output_img"):
            arr = cand.output_img
        if arr is not None:
            break

    if arr is None:
        # 退回：让 PaddleX 落盘后再读取
        tmp_dir = out.parent / "_uvdoc_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        res.save_to_img(str(tmp_dir))
        cands = sorted(tmp_dir.glob("*_res.*"))
        if not cands:
            raise SystemExit("UVDoc 未产出图像")
        arr = cv2.imread(str(cands[0]))
        if arr is None:
            shutil.copyfile(cands[0], out)
            print(f"[UVDoc] 已写出 {out}")
            return 0

    cv2.imwrite(str(out), arr)
    print(f"[UVDoc] 已写出 {out}  {arr.shape[1]}x{arr.shape[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
