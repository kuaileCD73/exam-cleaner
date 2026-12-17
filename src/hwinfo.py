# -*- coding: utf-8 -*-
"""开机一次，把硬件摸清楚并记住。

为什么要缓存：扫描显卡要走 WMI 和驱动查询，冷启动要一两秒；而硬件不会变，
所以第一次跑完写进 profile.json，之后直接读，只在「机器换了 / 驱动升级 /
profile 损坏」时才重扫。

判据（按可靠性排序）：
  1) nvidia-smi —— 显存数字最准，且能区分是不是独立 N 卡
  2) WMI Win32_VideoController —— 通用兜底，但 AdapterRAM 在 4GB 处会截断，
     所以只用来认名字和厂商，不拿它当显存依据
  3) 核显识别：Intel UHD / Iris / AMD Radeon(TM) Graphics 这类集显型号

要不要上 GPU 的结论也在这里下，主流程只认 profile["backend"]。
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

PROFILE_VERSION = 5

INTEGRATED_HINTS = (
    "intel", "uhd", "iris", "hd graphics", "radeon(tm) graphics",
    "vega", "apu", "microsoft basic",
)


def _powershell():
    """用绝对路径找 PowerShell。

    精简过 PATH 的系统（或从 pythonw 启动时）可能查不到 powershell，
    直接写 "powershell" 会静默失败，最后界面显示「未知 CPU」。
    """
    root = Path(os.environ.get("SystemRoot") or r"C:\Windows")
    for p in (
        root / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe",
        root / "Sysnative" / "WindowsPowerShell" / "v1.0" / "powershell.exe",
    ):
        if p.exists():
            return str(p)
    return "powershell"


def _run(cmd, timeout=8):
    try:
        p = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout,
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return p.stdout or ""
    except Exception:
        return ""


def scan_nvidia():
    """返回 [{name, vram_mb}]，读不到就空列表。"""
    out = _run([
        "nvidia-smi",
        "--query-gpu=name,memory.total",
        "--format=csv,noheader,nounits",
    ])
    gpus = []
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 2:
            try:
                vram = int(float(parts[1]))
            except ValueError:
                vram = 0
            gpus.append({"name": parts[0], "vram_mb": vram})
    return gpus


def scan_wmi_gpus():
    """通用兜底：所有显示适配器，含核显。"""
    ps = (
        "Get-CimInstance Win32_VideoController | "
        "Select-Object Name,AdapterRAM,DriverVersion | ConvertTo-Json -Compress"
    )
    out = _run([_powershell(), "-NoProfile", "-NonInteractive", "-Command", ps], 20)
    if not out.strip():
        return []
    try:
        data = json.loads(out)
    except Exception:
        return []
    if isinstance(data, dict):
        data = [data]
    gpus = []
    for g in data:
        name = (g.get("Name") or "").strip()
        if not name:
            continue
        gpus.append({
            "name": name,
            "vram_mb": int((g.get("AdapterRAM") or 0) / 1024 / 1024),
            "driver": g.get("DriverVersion") or "",
        })
    return gpus


def _cpu_name_reg():
    """注册表兜底：PowerShell 不可用时也能拿到 CPU 型号。"""
    try:
        import winreg
        k = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        )
        try:
            v, _ = winreg.QueryValueEx(k, "ProcessorNameString")
        finally:
            k.Close()
        return str(v or "").strip()
    except Exception:
        return ""


def scan_cpu():
    ps = (
        "$c=Get-CimInstance Win32_Processor | Select-Object -First 1;"
        "$s=Get-CimInstance Win32_ComputerSystem;"
        "[pscustomobject]@{name=$c.Name;cores=$c.NumberOfCores;"
        "logical=$c.NumberOfLogicalProcessors;ram=[math]::Round($s.TotalPhysicalMemory/1GB,0)}"
        "| ConvertTo-Json -Compress"
    )
    out = _run([_powershell(), "-NoProfile", "-NonInteractive", "-Command", ps], 20)
    info = {"name": "", "cores": 0, "logical": 0, "ram_gb": 0}
    try:
        d = json.loads(out)
        info = {
            "name": (d.get("name") or "").strip(),
            "cores": int(d.get("cores") or 0),
            "logical": int(d.get("logical") or 0),
            "ram_gb": int(d.get("ram") or 0),
        }
    except Exception:
        pass
    if not info["name"]:
        info["name"] = _cpu_name_reg()
    if not info["logical"]:
        info["logical"] = os.cpu_count() or 0
    return info


def is_integrated(name):
    low = name.lower()
    return any(h in low for h in INTEGRATED_HINTS)


def probe_backend(gpus):
    """决定用哪条推理后端。

    返回 (backend, accelerator, reason)：
      backend     cpu | directml
      accelerator 可以拿去显示的显卡名（没有就 None）
    """
    discrete = [g for g in gpus if not is_integrated(g["name"])]
    if not discrete:
        return "cpu", None, "没检测到独立显卡"

    best = max(discrete, key=lambda g: g.get("vram_mb") or 0)
    vram = best.get("vram_mb") or 0
    if vram and vram < 2048:
        return "cpu", best["name"], f"显存只有 {vram} MB，跑分割模型不划算"

    try:
        # v1.23 起手写擦除走 ONNX Runtime，GPU 加速由 DirectML provider 提供，
        # 不再依赖 torch_directml（那是 torch 2.15 不兼容的老路）。
        import onnxruntime as ort
        if "DmlExecutionProvider" not in ort.get_available_providers():
            return "cpu", best["name"], f"本机 DirectML 不可用，走 CPU 推理"
        return "directml", best["name"], f"DirectML 可用，显存 {vram} MB"
    except Exception:  # noqa: BLE001
        return "cpu", best["name"], f"未装 GPU 推理组件，走 CPU 推理"


def scan():
    nv = scan_nvidia()
    wmi = scan_wmi_gpus()
    gpus = []
    seen = set()
    for g in nv:
        gpus.append({
            "name": g["name"], "vram_mb": g["vram_mb"],
            "kind": "discrete", "source": "nvidia-smi",
        })
        seen.add(g["name"].lower())
    for g in wmi:
        if g["name"].lower() in seen:
            continue
        gpus.append({
            "name": g["name"], "vram_mb": g["vram_mb"],
            "kind": "integrated" if is_integrated(g["name"]) else "discrete",
            "source": "wmi",
        })

    backend, accel, reason = probe_backend(gpus)
    return {
        "version": PROFILE_VERSION,
        "cpu": scan_cpu(),
        "gpus": gpus,
        "backend": backend,
        "accelerator": accel,
        "reason": reason,
    }


def profile_path():
    if getattr(sys, "frozen", False):
        base = Path(sys.executable).parent
    else:
        base = Path(__file__).resolve().parent.parent
    return base / "profile.json"


def load(force=False):
    """读缓存；没有、版本不符、或 force=True 就重新扫描并落盘。"""
    p = profile_path()
    if not force:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if d.get("version") == PROFILE_VERSION:
                return d
        except Exception:
            pass
    d = scan()
    try:
        p.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass
    return d


def summary(d):
    """给界面用的一行中文摘要。"""
    cpu = (d.get("cpu") or {}).get("name") or "未知 CPU"
    cpu = re.sub(r"\s+", " ", cpu).replace("(R)", "").replace("(TM)", "").strip()
    cores = (d.get("cpu") or {}).get("logical") or 0
    ram = (d.get("cpu") or {}).get("ram_gb") or 0
    left = f"{cpu} / {cores} 线程"
    if ram:
        left += f" / {ram} GB 内存"

    if d.get("backend") == "directml" and d.get("accelerator"):
        right = f"{d['accelerator']} → GPU 加速"
    elif d.get("accelerator"):
        reason = (d.get("reason") or "").strip()
        right = f"{d['accelerator']} → CPU 推理" + (f"，{reason}" if reason else "")
    else:
        right = "无独显 → CPU 推理"
    return left + " ｜ " + right


if __name__ == "__main__":
    force = "--force" in sys.argv
    info = load(force=force)
    print(json.dumps(info, ensure_ascii=False, indent=2))
    print("\n" + summary(info))

