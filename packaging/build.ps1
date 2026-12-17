param(
    [string]$Version = ""
)

# 一站式打包：读 VERSION -> 同步源码 -> 编译安装器 -> 压缩 payload -> 拼接 exe
# 用法：.\build.ps1            （版本取自项目根 VERSION 文件）
#       .\build.ps1 -Version 1.11

$ErrorActionPreference = "Stop"
$Build = $PSScriptRoot
$Dist  = Split-Path $Build -Parent
$Root  = Split-Path $Dist -Parent
$AppDir = Join-Path $Dist "试卷重练"

if (-not $Version) {
    $Version = (Get-Content -LiteralPath (Join-Path $Root "VERSION") -Raw).Trim()
}
if ($Version -notmatch '^\d+(\.\d+)+$') { throw "版本号格式不对：$Version" }
"==> 版本 $Version"

# 1) 版本号写回 VERSION 与 Setup.cs（保证两处一致）
Set-Content -LiteralPath (Join-Path $Root "VERSION") -Value "$Version" -Encoding utf8 -NoNewline
$setupCs = Join-Path $Build "Setup.cs"
(Get-Content -LiteralPath $setupCs -Raw) `
    -replace 'private const string Version = "[^"]*";', "private const string Version = `"$Version`";" `
    | Set-Content -LiteralPath $setupCs -Encoding utf8
"    Setup.cs 版本已同步"

# 2) 同步运行文件到打包目录
Copy-Item -LiteralPath (Join-Path $Root "app.py") -Destination (Join-Path $AppDir "app.py") -Force
Copy-Item -LiteralPath (Join-Path $Root "VERSION") -Destination (Join-Path $AppDir "VERSION") -Force
Copy-Item -LiteralPath (Join-Path $Root "web\templates\index.html") -Destination (Join-Path $AppDir "web\templates\index.html") -Force
Get-ChildItem -LiteralPath (Join-Path $Root "src") -Filter *.py | ForEach-Object {
    Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $AppDir "src\$($_.Name)") -Force
}
Set-Content -LiteralPath (Join-Path $AppDir "版本.txt") -Value "v$Version" -Encoding utf8 -NoNewline
"    源码已同步"

# 3) 编译安装器
$csc = "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
Push-Location $Build
try {
    & $csc /nologo /target:winexe /optimize+ /out:Setup.exe `
        /r:System.dll /r:System.Windows.Forms.dll /r:System.Drawing.dll `
        /r:System.IO.Compression.dll /r:System.IO.Compression.FileSystem.dll Setup.cs | Out-Null
} finally { Pop-Location }
if (-not (Test-Path (Join-Path $Build "Setup.exe"))) { throw "Setup.exe 编译失败" }
"    Setup.exe 已编译"

# 4) 打包 payload（必须在 dist\试卷重练 内用 "*"，否则会多一层 dist\ 目录）
$tag = "v" + ($Version -replace '\.', '')
$zip = Join-Path $Build "payload_$tag.zip"
if (Test-Path -LiteralPath $zip) { Remove-Item -LiteralPath $zip }
$7z = "C:\Program Files\7-Zip\7z.exe"
Push-Location $AppDir
try {
    & $7z a -tzip -mx=5 -mmt=8 `
        -xr!webview_profile -xr!web_jobs -xr!__pycache__ -xr!dist `
        $zip "*" | Out-Null
} finally { Pop-Location }
"    payload: {0:N1} MB" -f ((Get-Item -LiteralPath $zip).Length / 1MB)

# 5) 拼接 Setup.exe + payload + 8 字节长度（Int64 LE）
$setupBytes = [IO.File]::ReadAllBytes((Join-Path $Build "Setup.exe"))
$payBytes   = [IO.File]::ReadAllBytes($zip)
$outExe = Join-Path $Build "试卷重练_安装_v$Version.exe"
$fs = [IO.File]::Create($outExe)
try {
    $fs.Write($setupBytes, 0, $setupBytes.Length)
    $fs.Write($payBytes, 0, $payBytes.Length)
    $fs.Write([BitConverter]::GetBytes([Int64]$payBytes.Length), 0, 8)
} finally { $fs.Close() }

"==> 完成：$outExe ({0:N2} MB)" -f ((Get-Item -LiteralPath $outExe).Length / 1MB)
"    安装前请确认已关闭正在运行的「试卷重练」（结束 pythonw 进程），否则 DLL 被占用会解压失败。"
