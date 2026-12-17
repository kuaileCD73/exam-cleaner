# -*- coding: utf-8 -*-
"""试卷重练 · 桌面客户端启动器

目标：双击桌面图标 → 直接出现一个独立窗口，没有任何黑色控制台窗口；
     关掉窗口 → 后台服务立刻结束，不留进程。

做法：
  1) 由 runtime\\pythonw.exe 运行本文件（pythonw 没有控制台，所以没有黑窗）
  2) 若 8765 端口没有服务，先在本进程内起 Flask（后台线程）
  3) 端口就绪后，用 Edge 的应用窗口模式（--app）打开，得到无地址栏、
     无标签页的独立窗口
  4) 退出判定有两条，缺一不可：
     - 页面在关闭时用 sendBeacon 打 /api/bye（最快、最准）
     - 页面每 3 秒 ping 一次；连续 25 秒没有 ping 就认为窗口没了
       （兜住 Edge 崩了、进程被杀、断网等情况）
     两者任一命中就杀掉 Edge 子进程并退出本进程。
     不能只用 proc.wait()：Edge 有独立 user-data-dir 时，关窗口后浏览器
     进程常继续驻留，于是"窗口关了、后台还在"，用户看到的就是关闭不掉。
"""
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

# 全链路统一 UTF-8：Windows 下 pythonw 子进程默认按 GBK 输出，
# 上层按 UTF-8 解码会把中文变成 U+FFFD，回写时抛异常导致「处理失败、进度 0%」。
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("PYTHONUTF8", "1")

ROOT = Path(__file__).resolve().parent
PORT = 8765
URL = "http://127.0.0.1:%d" % PORT
PROFILE = ROOT / "webview_profile"
LOGFILE = ROOT / "启动日志.txt"

PING_TIMEOUT = 25.0    # 秒：超过这么久没有任何心跳，判定窗口已关闭
GRACE = 45.0           # 秒：启动初期的宽限，等页面加载完成


def log(msg):
    try:
        with open(LOGFILE, "a", encoding="utf-8") as f:
            f.write("[%s] %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg))
    except Exception:
        pass


def port_open(timeout=0.3):
    try:
        with socket.create_connection(("127.0.0.1", PORT), timeout=timeout):
            return True
    except OSError:
        return False


def server_info(timeout=2.0):
    """读 8765 上服务的 /api/version。

    只判端口通不通不够：同一台机器上别的程序（或别的实例）也可能占着 8765，
    启动器会把窗口指过去，用户看到的是"改了没效果"或别人的页面。
    返回 dict；连不上或不是本程序都返回 None。
    """
    import json
    import urllib.request
    try:
        with urllib.request.urlopen(URL + "/api/version", timeout=timeout) as r:
            info = json.loads(r.read().decode("utf-8", "replace"))
    except Exception:
        return None
    if not isinstance(info, dict) or info.get("app") != "试卷重练":
        return None
    return info


def local_version():
    try:
        return (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    except Exception:
        return ""


def find_powershell():
    """绝对路径找 PowerShell。

    精简过 PATH 的环境（或从 pythonw 启动时）直接写 "powershell" 会静默失败，
    src/hwinfo.py 已经踩过一次这个坑，启动器这里同理。
    """
    root = os.environ.get("SystemRoot") or r"C:\Windows"
    for p in (
        os.path.join(root, "System32", "WindowsPowerShell", "v1.0", "powershell.exe"),
        os.path.join(root, "Sysnative", "WindowsPowerShell", "v1.0", "powershell.exe"),
        os.path.join(root, "System32", "powershell.exe"),
    ):
        if os.path.exists(p):
            return p
    return "powershell"


def find_edge():
    cands = []
    try:
        import winreg
        sub = r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\msedge.exe"
        for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
            try:
                with winreg.OpenKey(hive, sub) as k:
                    p = winreg.QueryValue(k, None)
                    if p:
                        cands.append(p)
            except OSError:
                pass
    except Exception:
        pass
    cands += [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for c in cands:
        if c and os.path.exists(c):
            return c
    return None


def kill_profile_edge():
    """结束占用本程序 profile 的 Edge 进程（不影响用户日常使用的 Edge）。"""
    if os.name != "nt":
        return
    ps = (
        "Get-CimInstance Win32_Process -Filter \"Name='msedge.exe'\" | "
        "Where-Object { $_.CommandLine -like '*webview_profile*' } | "
        "ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"
    )
    try:
        subprocess.run(
            [find_powershell(), "-NoProfile", "-NonInteractive", "-Command", ps],
            capture_output=True, timeout=15,
            creationflags=0x08000000,  # CREATE_NO_WINDOW：不闪黑窗
        )
    except Exception:
        pass


def fatal(msg):
    log(msg)
    try:
        import tkinter as tk
        from tkinter import messagebox
        r = tk.Tk()
        r.withdraw()
        messagebox.showerror("试卷重练 · 启动失败", msg[:1200])
        r.destroy()
    except Exception:
        pass


def prune_profile():
    """清掉 Edge 在本程序 profile 里留下的纯缓存目录。

    webview_profile 是给窗口用的独立浏览器数据目录，Edge 会往里堆
    Cache / Code Cache / GPUCache 等，实测跑几十次后到 555 MB，且永不自动回收。
    这里只删缓存类目录，不动 Cookies / Preferences / Local Storage（删了也只是恢复默认，
    但没必要，谁也不知道以后会不会用到）。
    """
    if not PROFILE.exists():
        return 0
    names = ("Cache", "Code Cache", "GPUCache", "DawnCache",
             "DawnGraphiteCache", "DawnWebGPUCache", "ShaderCache",
             "GrShaderCache", "component_crx_cache", "extensions_crx_cache",
             "GraphiteDawnCache", "GrShaderCache-journal",
             "Service Worker\\CacheStorage", "Service Worker\\ScriptCache")
    freed = 0
    for n in names:
        p = PROFILE / n
        if not p.exists():
            continue
        try:
            for f in p.rglob("*"):
                if f.is_file():
                    try:
                        freed += f.stat().st_size
                    except OSError:
                        pass
            shutil.rmtree(p, ignore_errors=True)
        except Exception:  # noqa: BLE001
            pass
    if freed > 20 * 1024 * 1024:
        log("清理窗口缓存 %.0f MB" % (freed / 1048576.0))
    return freed


def main():
    os.chdir(str(ROOT))

    try:
        import app as srv
    except Exception:
        fatal("程序文件不完整，无法加载服务模块：\n" + traceback.format_exc())
        return 2

    own_server = not port_open()
    if not own_server:
        info = server_info()
        if info is None:
            fatal("端口 %d 已被其他程序占用，本程序无法启动。\n"
                  "请关闭占用该端口的程序后重试。" % PORT)
            return 5
        mine = local_version()
        if info.get("version") and mine and info["version"] != mine:
            fatal("已有一个旧版本在运行（%s，本程序为 %s）。\n"
                  "请先在任务栏关掉它的窗口，再重新打开本程序。" %
                  (info["version"], mine))
            return 6

    if own_server:
        def serve():
            try:
                srv.app.run(host="127.0.0.1", port=PORT, threaded=True,
                            use_reloader=False, debug=False)
            except Exception:
                log("服务启动失败:\n" + traceback.format_exc())

        threading.Thread(target=serve, daemon=True).start()
        deadline = time.time() + 40
        while time.time() < deadline and not port_open():
            time.sleep(0.25)
        if not port_open():
            fatal("本地服务未能在 40 秒内启动，请查看「启动日志.txt」。")
            return 3

    edge = find_edge()
    proc = None
    if edge is None:
        # 没有 Edge 也能用：退回默认浏览器，退出判定仍靠页面心跳，
        # 不做 while True 空转（那样关掉窗口后进程永不结束，必须去任务管理器杀）
        import webbrowser
        webbrowser.open(URL)
        log("未找到 Edge，已用默认浏览器打开；关闭页面后本程序会自动退出。")
    else:
        PROFILE.mkdir(parents=True, exist_ok=True)
        prune_profile()
        args = [
            edge,
            "--app=%s" % URL,
            "--user-data-dir=%s" % str(PROFILE),
            "--window-size=1420,980",
            "--no-first-run",
            "--no-default-browser-check",
            "--no-service-autorun",
            "--disable-background-mode",
            "--disable-features=Translate,msEdgeSplitScreen,msEdgeSidebarV2",
            "--disable-extensions",
            "--disable-sync",
            "--disable-component-update",
        ]
        log("启动应用窗口: %s" % edge)
        try:
            proc = subprocess.Popen(args)
        except Exception:
            fatal("无法启动应用窗口:\n" + traceback.format_exc())
            return 4

    started = time.time()
    got_ping = False

    if own_server:
        # 只靠心跳判退出。不能用 proc.poll()/proc.wait()：
        # Edge 复用同一个 user-data-dir 时，新起的进程会把窗口交给已有浏览器进程
        # 然后立刻自己退出，用进程状态判断会误杀服务（表现为窗口刚开就没了）。
        while True:
            time.sleep(1.5)

            if srv.BYE[0]:
                log("收到窗口关闭通知（/api/bye）。")
                break

            idle = time.time() - srv.LAST_PING[0]
            if idle < PING_TIMEOUT:
                got_ping = True
                continue

            # 从未收到过心跳时多等一阵，避免开机慢 / 首屏慢被误杀
            if not got_ping and (time.time() - started) < GRACE:
                continue

            log("超过 %.0f 秒没有心跳，判定窗口已关闭。" % PING_TIMEOUT)
            break
    elif proc is not None:
        # 复用已有服务（第二次打开窗口）：本进程只跟着这个 Edge 进程走
        try:
            proc.wait()
        except Exception:
            pass
        log("窗口进程已退出（复用已有服务，不关服务）。")
        return 0
    else:
        log("外部浏览器模式，无法跟踪窗口，直接退出。")
        return 0

    # 收尾：连同 Edge 子进程一起结束，保证不留后台
    try:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=6)
            except Exception:
                proc.kill()
    except Exception:
        pass

    # 关窗口后 Edge 常会留驻后台（占着 profile、任务管理器里能看到），清一遍
    kill_profile_edge()

    if own_server:
        log("退出服务进程。")
        # 关窗口时可能还有处理子进程在跑，先结束它，否则会留成孤儿进程
        try:
            n = srv.kill_running()
            if n:
                log("已结束 %d 个处理进程。" % n)
        except Exception:
            pass
        # 用 os._exit 直接结束，避免 Flask 线程阻塞退出流程
        os._exit(0)
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
