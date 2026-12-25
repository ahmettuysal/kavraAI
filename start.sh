#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

echo "=================================================="
echo "  KavraAI Baslatiliyor (Terminal Gerekmez)"
echo "=================================================="
echo

if command -v python3 >/dev/null 2>&1; then
    PY_CMD="python3"
elif command -v python >/dev/null 2>&1; then
    PY_CMD="python"
else
    echo "[HATA] Python 3 bulunamadi. Lutfen https://www.python.org/downloads/ adresinden Python 3.11+ kurun."
    exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
    echo "[1/3] Ilk kurulum: sanal ortam olusturuluyor..."
    "$PY_CMD" -m venv .venv
fi

if [ ! -x ".venv/bin/streamlit" ]; then
    echo "[2/3] Gerekli kutuphaneler yukleniyor (yalnizca ilk acilista birkac dakika surer)..."
    ".venv/bin/python" -m pip install --disable-pip-version-check -r requirements.txt
fi

if [ ! -f ".env" ] && [ -f ".env.example" ]; then
    cp ".env.example" ".env"
    echo "[Bilgi] .env dosyasi olusturuldu. Isterseniz Gemini API anahtarinizi .env dosyasina ekleyebilirsiniz."
    echo
fi

echo "[3/3] KavraAI aciliyor: http://127.0.0.1:8000"
exec ".venv/bin/streamlit" run streamlit_app.py --server.address 127.0.0.1 --server.port 8000
