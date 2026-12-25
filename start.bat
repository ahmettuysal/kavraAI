@echo off
setlocal
title KavraAI - Baslatici
cd /d "%~dp0"

echo ==================================================
echo   KavraAI Baslatiliyor (Terminal Gerekmez)
echo ==================================================
echo.

if exist ".venv\Scripts\python.exe" goto venv_ready

REM 1) Python bul (py, python veya python3)
set "PY_CMD="
where py >nul 2>&1
if not errorlevel 1 (
    py -3 --version >nul 2>&1
    if not errorlevel 1 set "PY_CMD=py -3"
)
if defined PY_CMD goto found_py

where python >nul 2>&1
if not errorlevel 1 (
    python --version >nul 2>&1
    if not errorlevel 1 set "PY_CMD=python"
)
if defined PY_CMD goto found_py

where python3 >nul 2>&1
if not errorlevel 1 (
    python3 --version >nul 2>&1
    if not errorlevel 1 set "PY_CMD=python3"
)
if defined PY_CMD goto found_py

echo [HATA] Bilgisayarinizda Python bulunamadi.
echo Lutfen https://www.python.org/downloads/ adresinden Python 3.11+ indirin.
echo Kurulum sirasinda "Add Python to PATH" kutusunu isaretlemeyi unutmayin.
echo.
pause
exit /b 1

:found_py
echo [1/3] Ilk kurulum: sanal ortam olusturuluyor...
%PY_CMD% -m venv .venv
if errorlevel 1 (
    echo [HATA] Sanal ortam olusturulamadi.
    pause
    exit /b 1
)

:venv_ready
if exist ".venv\Scripts\streamlit.exe" goto deps_ready
echo [2/3] Gerekli kutuphaneler yukleniyor (yalnizca ilk acilista birkac dakika surer)...
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 (
    echo [HATA] Kutuphaneler yuklenemedi. Internet baglantinizi kontrol edip tekrar deneyin.
    pause
    exit /b 1
)

:deps_ready
if not exist ".env" if exist ".env.example" (
    copy /Y ".env.example" ".env" >nul
    echo [Bilgi] .env dosyasi olusturuldu.
    echo         Isterseniz ucretsiz Gemini API anahtarinizi .env dosyasina ekleyebilirsiniz.
    echo         Anahtar eklemeden de demo/cevrimdisi modda hemen kullanabilirsiniz.
    echo.
)

echo [3/3] KavraAI aciliyor: http://127.0.0.1:8000
echo Tarayiciniz birkac saniye icinde otomatik olarak acilacaktir.
echo Kapatmak icin bu pencereyi kapatin veya Ctrl+C tuslarina basin.
echo.

".venv\Scripts\streamlit.exe" run streamlit_app.py --server.address 127.0.0.1 --server.port 8000
if errorlevel 1 (
    echo.
    echo [HATA] KavraAI baslatilamadi. 8000 portu baska bir program tarafindan kullaniliyor olabilir.
    pause
    exit /b 1
)
