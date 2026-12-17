# -*- coding: utf-8 -*-
"""
UVDoc 文本图像矫正测试（PaddleOCR 3.x）
用法: python uvdoc_test.py <图片> --outdir <目录>
输出: uvdoc_out.png / uvdoc_view.png（并打印尺寸）
"""
import sys
import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--outdir", default="output_uvdoc")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    from paddleocr import TextImageUnwarping  # 延迟导入，失败时给出清晰信息

    model = TextImageUnwarping(model_name="UVDoc", device=args.device)
    results = model.predict(input=args.image)

    if not results:
        print("无输出")
        return 1

    res = results[0]
    # 不同版本返回结构略有差异，逐条尝试
    saved = []
    try:
        res.save_to_img(str(outdir / "uvdoc_out"))
        saved.append("save_to_img")
    except Exception as e:  # noqa: BLE001
        print("save_to_img 失败:", e)

    try:
        res.save_to_json(str(outdir / "uvdoc_out"))
        saved.append("save_to_json")
    except Exception as e:  # noqa: BLE001
        print("save_to_json 失败:", e)

    # 直接取图像数组兜底
    try:
        import cv2
        arr = None
        for key in ("doc_preprocessor_res", "unwarp", "output_img", "doctr_img"):
            try:
                cand = res[key]
            except Exception:
                continue
            if cand is None:
                continue
            img = cand.get("output_img") if isinstance(cand, dict) else getattr(cand, "output_img", None)
            if img is not None:
                arr = img
                break
        if arr is not None:
            cv2.imwrite(str(outdir / "uvdoc_arr.png"), arr)
            print("写出 uvdoc_arr.png", arr.shape)
    except Exception as e:  # noqa: BLE001
        print("取数组失败:", e)

    print("完成的保存方式:", saved)
    print("输出目录:", outdir.resolve())
    for p in sorted(outdir.glob("*")):
        print("  -", p.name, p.stat().st_size, "bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
