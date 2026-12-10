@echo off
title CBIR Motif Batik Nitik - Web Server
cd /d "%~dp0"
echo Menjalankan server web CBIR Batik Nitik di http://127.0.0.1:8000 ...
echo Tekan Ctrl+C untuk menghentikan server.
echo.
start "" "http://127.0.0.1:8000"
"D:\laragon\bin\python\python-3.10\python.exe" run.py
pause
