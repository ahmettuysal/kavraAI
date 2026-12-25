"""Streamlit 1.68 yerel (native) yüksek kontrastlı Aydınlık / Karanlık tema yönetimi.

CSS yaması yerine doğrudan Streamlit'in kendi tema motorunu (.streamlit/config.toml)
günceller; böylece radyo düğmeleri, dosya yükleyici, sekmeler, açılır kutular ve
uyarılar dahil tüm bileşenler hem Aydınlık hem Karanlık temada yüksek kontrastlı ve
%100 okunabilir olur.
"""

from pathlib import Path
from typing import Literal

from streamlit import config as st_config

from app.config import BASE_DIR

ThemeMode = Literal["light", "dark"]
CONFIG_TOML_PATH = BASE_DIR / ".streamlit" / "config.toml"

_COMMON_CONFIG = """[server]
address = "127.0.0.1"
port = 8000

[browser]
gatherUsageStats = false

[theme]
base = "{base}"
showWidgetBorder = true
showSidebarBorder = true
baseRadius = "8px"
buttonRadius = "8px"
font = "'Inter':https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap"
baseFontSize = 15
baseFontWeight = 400
headingFontWeights = [700, 700, 600, 600, 600, 600]
paddingTop = "1.25rem"
paddingBottom = "2.5rem"
primaryColor = "{primary}"
backgroundColor = "{bg}"
secondaryBackgroundColor = "{secondary_bg}"
textColor = "{text}"
linkColor = "{link}"
borderColor = "{border}"
codeBackgroundColor = "{code_bg}"
codeTextColor = "{code_text}"

[theme.sidebar]
paddingTop = "1rem"
paddingBottom = "1.5rem"
primaryColor = "{primary}"
backgroundColor = "{sidebar_bg}"
secondaryBackgroundColor = "{sidebar_secondary}"
textColor = "{text}"
linkColor = "{link}"
borderColor = "{border}"
codeBackgroundColor = "{sidebar_secondary}"
codeTextColor = "{text}"
"""

THEME_TOKENS = {
    "light": {
        "base": "light",
        "primary": "#4F46E5",
        "bg": "#FFFFFF",
        "secondary_bg": "#F8FAFC",
        "text": "#0F172A",
        "link": "#4338CA",
        "border": "#E2E8F0",
        "code_bg": "#F1F5F9",
        "code_text": "#0F172A",
        "sidebar_bg": "#F8FAFC",
        "sidebar_secondary": "#EDF2F7",
    },
    "dark": {
        "base": "dark",
        "primary": "#818CF8",
        "bg": "#0F172A",
        "secondary_bg": "#1E293B",
        "text": "#F1F5F9",
        "link": "#A5B4FC",
        "border": "#334155",
        "code_bg": "#1E293B",
        "code_text": "#F1F5F9",
        "sidebar_bg": "#0B1120",
        "sidebar_secondary": "#1E293B",
    },
}


def get_active_theme() -> ThemeMode:
    """Aktif temayı .streamlit/config.toml üzerinden okur."""
    if CONFIG_TOML_PATH.exists():
        content = CONFIG_TOML_PATH.read_text(encoding="utf-8", errors="ignore")
        for line in content.splitlines():
            stripped = line.strip()
            if stripped.startswith("base") and "=" in stripped:
                val = stripped.split("=", 1)[1].strip().strip('"').strip("'").lower()
                if val == "dark":
                    return "dark"
                if val == "light":
                    return "light"
    return "light"


def set_native_theme(mode: ThemeMode) -> ThemeMode:
    """Streamlit'in yerel tema yapılandırmasını yazar ve anında yeniden ayrıştırır."""
    clean_mode: ThemeMode = "dark" if mode == "dark" else "light"
    tokens = THEME_TOKENS[clean_mode]
    CONFIG_TOML_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_TOML_PATH.write_text(_COMMON_CONFIG.format(**tokens), encoding="utf-8")
    try:
        st_config.get_config_options(force_reparse=True)
    except Exception:
        pass
    return clean_mode


def apply_theme(dark_mode: bool) -> None:
    """Eski çağrılarla uyumlu yardımcı: yalnızca aktif config farklıysa günceller."""
    desired: ThemeMode = "dark" if dark_mode else "light"
    if get_active_theme() != desired:
        set_native_theme(desired)
