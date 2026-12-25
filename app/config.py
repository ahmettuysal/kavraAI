import os
from pathlib import Path
from typing import Any, Dict, List
from dotenv import dotenv_values, load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
MEDIA_DIR = DATA_DIR / "media"
MEDIA_DIR.mkdir(parents=True, exist_ok=True)
ENV_FILE = BASE_DIR / ".env"

load_dotenv(ENV_FILE)

DB_PATH = Path(os.getenv("KAVRA_DB_PATH", str(DATA_DIR / "kavra.db")))
DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
DEFAULT_FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-3.5-flash"]
DEFAULT_OVERLOAD_COOLDOWN_SEC = 300
MAX_UPLOAD_MB = 25
MAX_VISUAL_PAGES = 20
CHUNK_TRIGGER_CHARS = 18000
CHUNK_SIZE_CHARS = 12000
CHUNK_OVERLAP_CHARS = 600

DEPRECATED_MODELS = {"gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash", "gemini-1.5-flash"}


def _parse_fallback_list(raw: str) -> List[str]:
    if not raw.strip():
        return list(DEFAULT_FALLBACK_MODELS)
    items = [m.strip() for m in raw.split(",") if m.strip() and m.strip() not in DEPRECATED_MODELS]
    return items or list(DEFAULT_FALLBACK_MODELS)


def _read_streamlit_secrets() -> Dict[str, str]:
    """Streamlit Community Cloud (st.secrets) üzerinden ortam ayarlarını güvenle okur."""
    try:
        import streamlit as st

        if not hasattr(st, "secrets"):
            return {}
        return {str(k): str(v) for k, v in st.secrets.items() if isinstance(v, (str, int, float, bool))}
    except Exception:
        return {}


def get_backend_ai_config() -> Dict[str, Any]:
    """Backend .env dosyasından, ortam değişkenlerinden veya st.secrets üzerinden güncel Gemini ayarlarını okur."""
    file_vals = dotenv_values(ENV_FILE) if ENV_FILE.exists() else {}
    secret_vals = _read_streamlit_secrets()
    api_key = (
        file_vals.get("GEMINI_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or secret_vals.get("GEMINI_API_KEY")
        or ""
    ).strip()
    model = (
        file_vals.get("GEMINI_MODEL")
        or os.getenv("GEMINI_MODEL")
        or secret_vals.get("GEMINI_MODEL")
        or DEFAULT_GEMINI_MODEL
    ).strip()
    if not model or model in DEPRECATED_MODELS:
        model = DEFAULT_GEMINI_MODEL

    raw_fallbacks = (
        file_vals.get("GEMINI_FALLBACK_MODELS")
        or os.getenv("GEMINI_FALLBACK_MODELS")
        or secret_vals.get("GEMINI_FALLBACK_MODELS")
        or ""
    )
    fallback_models = _parse_fallback_list(raw_fallbacks)

    raw_cooldown = (
        file_vals.get("GEMINI_OVERLOAD_COOLDOWN_SEC")
        or os.getenv("GEMINI_OVERLOAD_COOLDOWN_SEC")
        or secret_vals.get("GEMINI_OVERLOAD_COOLDOWN_SEC")
        or str(DEFAULT_OVERLOAD_COOLDOWN_SEC)
    )
    try:
        cooldown_sec = max(10, int(raw_cooldown))
    except ValueError:
        cooldown_sec = DEFAULT_OVERLOAD_COOLDOWN_SEC

    return {
        "api_key": api_key,
        "has_api_key": bool(api_key),
        "model": model,
        "fallback_models": fallback_models,
        "cooldown_sec": cooldown_sec,
    }
