@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 一键处理试卷

if "%~1"=="" (
  echo 用法：把这个 bat 文件拖到试卷照片或所在文件夹上，
  echo 或者把照片/文件夹拖到本 bat 图标上即可批量处理。
  echo.
  echo 也可以命令行： 一键处理试卷.bat 照片1.jpg 照片2.jpg
  pause
  exit /b 0
)

set "OUT=%~dp0输出_%DATE:~0,4%%DATE:~5,2%%DATE:~8,2%"
"runtime\python.exe" src\run_pipeline.py %* --outdir "%OUT%" --thr 0.35 --ocr-protect --thr-ocr 0.55 --edge-trim
echo.
echo 输出目录: %OUT%
pause
