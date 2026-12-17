@echo off
cd /d "%~dp0"
title Exam Cleaner Local Server
echo ==================================================
echo   Exam Cleaner is starting...
echo   Browser will open http://127.0.0.1:8765
echo   Close this window to stop the program.
echo ==================================================
".venv\Scripts\python.exe" app.py
pause
