# -*- coding: utf-8 -*-
"""统一处理 Windows 控制台编码与 CPU 线程数。

两个坑：

1) 编码。Windows 下子进程的 stdout 默认按系统 locale（简中为 GBK）编码。
   父进程若按 UTF-8 读回来，中文会解成 U+FFFD 替换字符；再写回自己的 GBK
   stdout 时就会抛 UnicodeEncodeError。界面上的表现是「处理失败、进度停在 0%」，
   而源图本身完全正常。v1.5 把子进程输出改成逐行转发后才暴露出来。
   解法：所有进程统一 UTF-8，写不出来的字符降级替换而不是抛异常。

2) 线程。OpenCV / torch 默认按逻辑核数开线程，12 核 20 线程的机器会被
   一个批处理任务直接打满到 100%，桌面同时发卡。
   默认取「逻辑核数的一半、上限 8」，可用环境变量 EXAM_THREADS 覆盖，
   设为 0 表示不限制（跑满）。
"""
import os
import sys


def fix_stdio():
    """把 stdout/stderr 切成 UTF-8，并允许替换非法字符。

    pythonw 启动时 sys.stdout 常常是 None，直接 print 会抛 AttributeError，
    这里补一个 devnull 兜底，保证日志类 print 不会打断主流程。
    """
    for name in ("stdout", "stderr"):
        s = getattr(sys, name, None)
        if s is None:
            try:
                setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))
            except Exception:
                pass
            continue
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def threads():
    v = os.environ.get("EXAM_THREADS", "")
    v = v.strip()
    if v.isdigit():
        return int(v)
    n = os.cpu_count() or 4
    # 上限 8 → 16：实测 DIS 单次前向 4/8/12/16/20 线程 = 1.146/0.939/0.825/0.765/0.787 s，
    # 16 附近最好，超线程再多收益转负。OCR 对线程数不敏感（4/8/16 都是 1.6s）。
    return max(2, min(16, n))


def apply():
    """在本进程里生效，并把设置写回环境变量供子进程继承。"""
    fix_stdio()
    t = threads()
    os.environ["EXAM_THREADS"] = str(t)
    if t > 0:
        os.environ.setdefault("OMP_NUM_THREADS", str(t))
        os.environ.setdefault("MKL_NUM_THREADS", str(t))
        try:
            import cv2
            cv2.setNumThreads(t)
        except Exception:
            pass
    return t


def child_env():
    """给 subprocess 用的环境：强制 UTF-8，线程数随风。"""
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["EXAM_THREADS"] = str(threads())
    return env


def low_priority():
    """可选的「低于正常」优先级。

    默认不开：实测把一个 CPU 密集的多进程流水线降到 BELOW_NORMAL 后，
    同一张图从 42 秒拖到 196 秒（快五倍）。想省资源就压线程数，
    不要再动优先级。设 EXAM_PRIORITY=low 才启用。
    """
    if os.name != "nt":
        return 0
    if os.environ.get("EXAM_PRIORITY", "normal").strip().lower() not in (
        "low", "below", "below_normal", "idle",
    ):
        return 0
    try:
        import subprocess
        return subprocess.BELOW_NORMAL_PRIORITY_CLASS
    except Exception:
        return 0
