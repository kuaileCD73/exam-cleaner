# -*- coding: utf-8 -*-
"""
手动涂抹擦除 / 恢复工具（试卷重练兜底）。

典型用法（先跑自动擦除，再人工修残留与误伤）：
  python manual_erase.py output_v5_scan/right_t0.30_white.png \
      --orig output_v3/clean_right.png

  python manual_erase.py 图片1.jpg 图片2.jpg
  python manual_erase.py 某文件夹            # 处理文件夹内所有 jpg/png

三种笔刷模式（松开鼠标后应用）：
  w  涂白：把涂抹区直接填成白色（答题空白区最干净，默认）
  i  修复：用周围纹理 inpaint（适合横线/表格边缘的连续区域）
  r  恢复：从 --orig 原始图把涂抹区还原（自动擦错印刷字/横线时用）

其他按键：
  [ / ]  减小/增大笔刷
  u      撤销上一步
  s      保存（同目录 *_erased.png）
  n / p  下一张 / 上一张（翻页前自动保存）
  q      退出（未保存修改会丢失）
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

MODE_COLOR = {
    "white": (0, 0, 255),    # 红
    "inpaint": (255, 0, 0),  # 蓝
    "restore": (0, 180, 0),  # 绿
}
MODE_NAME = {"white": "涂白", "inpaint": "修复", "restore": "恢复原图"}


def imread_u(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_u(path, img):
    ok, buf = cv2.imencode(Path(path).suffix or ".png", img)
    if ok:
        buf.tofile(str(path))


def collect_images(args):
    files = []
    for a in args:
        p = Path(a)
        if p.is_dir():
            files += [f for f in sorted(p.iterdir()) if f.suffix.lower() in IMG_EXTS]
        elif p.is_file() and p.suffix.lower() in IMG_EXTS:
            files.append(p)
    return files


class Eraser:
    def __init__(self, path, orig_path=None):
        self.path = Path(path)
        self.base = imread_u(self.path)
        if self.base is None:
            raise RuntimeError(f"无法读取 {self.path}")
        self.img = self.base.copy()

        # 恢复模式使用的原始（未自动擦除）图；尺寸需一致
        self.orig = None
        if orig_path:
            self.orig = imread_u(orig_path)
            if self.orig is None:
                print(f"[警告] 无法读取原图 {orig_path}，恢复模式不可用")
            elif self.orig.shape != self.img.shape:
                print(f"[警告] 原图尺寸 {self.orig.shape} 与当前图 {self.img.shape} 不一致，"
                      f"恢复模式不可用")
                self.orig = None

        self.mask = np.zeros(self.base.shape[:2], np.uint8)
        self.history = []
        self.radius = 22
        self.drawing = False
        self.last = None
        self.dirty = False
        self.mode = "white"

    def display(self):
        overlay = self.img.copy()
        color = MODE_COLOR[self.mode]
        overlay[self.mask > 0] = color
        show = cv2.addWeighted(self.img, 0.6, overlay, 0.4, 0)
        label = f"mode={MODE_NAME[self.mode]}  brush={self.radius}  (w涂白/i修复/r恢复/u撤销/s保存)"
        cv2.putText(show, label, (12, 34), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(show, label, (12, 34), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 255, 255), 1, cv2.LINE_AA)
        return show

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.last = (x, y)
            cv2.circle(self.mask, (x, y), self.radius, 255, -1)
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            cv2.line(self.mask, self.last, (x, y), 255, thickness=self.radius * 2)
            self.last = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            self.last = None
            if self.mask.sum() > 0:
                self.apply()

    def apply(self):
        self.history.append(self.img.copy())
        if len(self.history) > 20:
            self.history.pop(0)

        m = self.mask > 0
        if self.mode == "white":
            self.img[m] = 255
        elif self.mode == "inpaint":
            self.img = cv2.inpaint(self.img, self.mask, 4, cv2.INPAINT_TELEA)
        elif self.mode == "restore":
            if self.orig is not None:
                self.img[m] = self.orig[m]
            else:
                # 无原图时退化为恢复到本次打开时的状态（仅对撤销栈外无效，这里给提示）
                print("恢复模式需要 --orig 指定原始图")
                self.history.pop()
        self.mask[:] = 0
        self.dirty = True

    def undo(self):
        if self.history:
            self.img = self.history.pop()
            self.mask[:] = 0
            self.dirty = True

    def save(self):
        out = self.path.with_name(self.path.stem + "_erased.png")
        imwrite_u(out, self.img)
        self.dirty = False
        print(f"已保存: {out}")
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="图片文件或目录")
    ap.add_argument("--orig", default=None,
                    help="恢复模式使用的原始 clean 图（单张时生效；批量时按同名规则查找）")
    args = ap.parse_args()

    files = collect_images(args.inputs)
    if not files:
        print("没有找到图片。用法: python manual_erase.py 图片或文件夹 ...")
        return

    idx = 0
    # 批量时若给了 --orig 目录，可按 stem 匹配；这里仅单张精确传入
    orig_for = args.orig if len(files) == 1 else None
    eraser = Eraser(files[idx], orig_for)
    win = "manual_erase"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, eraser.on_mouse)

    while True:
        cv2.imshow(win, eraser.display())
        key = cv2.waitKey(20) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("s"):
            eraser.save()
        elif key == ord("u"):
            eraser.undo()
        elif key == ord("w"):
            eraser.mode = "white"
            print("模式：涂白")
        elif key == ord("i"):
            eraser.mode = "inpaint"
            print("模式：修复")
        elif key == ord("r"):
            if eraser.orig is None:
                print("恢复模式不可用：请用 --orig 指定原始 clean 图")
            else:
                eraser.mode = "restore"
                print("模式：恢复原图")
        elif key == ord("["):
            eraser.radius = max(4, eraser.radius - 4)
            print("笔刷:", eraser.radius)
        elif key == ord("]"):
            eraser.radius = min(160, eraser.radius + 4)
            print("笔刷:", eraser.radius)
        elif key in (ord("n"), ord("p")):
            if eraser.dirty:
                eraser.save()
            idx = (idx + 1) % len(files) if key == ord("n") else (idx - 1) % len(files)
            eraser = Eraser(files[idx], orig_for)
            cv2.setMouseCallback(win, eraser.on_mouse)
            print(f"[{idx + 1}/{len(files)}] {files[idx].name}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
