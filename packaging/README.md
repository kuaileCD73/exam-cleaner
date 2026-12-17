# 打包脚本

这里是从开发机直接搬过来的 `build.ps1` 与 `Setup.cs`（安装器的 C# 源码），
用于产出 `试卷重练_安装_v*.exe`。

## 用之前要改一处

`build.ps1` 开头这几行的路径推导是按开发机的目录结构写的：

```powershell
$Build = $PSScriptRoot
$Dist  = Split-Path $Build -Parent
$Root  = Split-Path $Dist -Parent
$AppDir = Join-Path $Dist "试卷重练"
```

开发机上脚本在 `dist/_build/` 里，所以在它看来 `dist` 是上一级、仓库根是上两级。
搬进本仓库的 `packaging/` 之后要改成：

```powershell
$Build = $PSScriptRoot
$Root  = Split-Path $Build -Parent
$Dist  = Join-Path $Root "dist"
$AppDir = Join-Path $Dist "试卷重练"
```

并确保 `dist/` 目录存在。

## 依赖

- PowerShell 7+
- 7-Zip：默认找 `C:\Program Files\7-Zip\7z.exe`
- .NET Framework 的 `csc.exe`：`C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe`
- 一个已准备好的 `runtime/`（便携版 Python 3.11 + 依赖），脚本会把它压进安装包

## 执行

```powershell
# 先把跑着的程序关掉，否则 runtime\python.exe 被占用，解压会失败
Get-Process pythonw -ErrorAction SilentlyContinue | Stop-Process -Force

.\build.ps1 -Version 1.29
```

产物落在 `dist\试卷重练_安装_v1.29.exe`。

## 已知问题

安装器在检测到旧版本正在运行时只弹提示、不中止流程（`Setup.cs` 里 `IsRunning`），
所以升级时务必先手动退出程序，否则会报「文件正由另一进程使用」。
