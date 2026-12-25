@echo off
title KavraAI - Saf Python Ogrenme Platformu
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Sanal ortam bulunamadi, olusturuluyor...
    py -m venv .venv
    .venv\Scripts\pip.exe install -r requirements.txt
)

echo.
echo KavraAI (Saf Python / Streamlit) baslatiliyor: http://127.0.0.1:8000
echo Durdurmak icin Ctrl+C tuslarina basin.
echo.
.venv\Scripts\streamlit.exe run streamlit_app.py --server.address 127.0.0.1 --server.port 8000
