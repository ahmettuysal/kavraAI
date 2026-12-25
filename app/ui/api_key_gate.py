"""İsteğe bağlı (engelleyici olmayan) ziyaretçi Gemini API anahtarı ayar bileşeni."""

import streamlit as st

from app.ai_service import AIServiceError, test_gemini_connection
from app.config import get_backend_ai_config


def render_sidebar_api_key_control() -> None:
    """Sol menüde siteyi engellemeden isteğe bağlı Gemini API anahtarı ekleme/değiştirme alanı."""
    cfg = get_backend_ai_config()
    model = cfg["model"]
    current_key = str(st.session_state.get("user_gemini_api_key") or "").strip()

    pop_label = "API anahtarı bağlı" if current_key else "API anahtarı ekle (opsiyonel)"
    pop_icon = ":material/check_circle:" if current_key else ":material/key:"
    with st.popover(pop_label, icon=pop_icon, width="stretch"):
        st.caption(
            "Anahtar girmeden demo modda kullanabilir veya kendi Gemini API anahtarınla tam yapay zeka modunu açabilirsin."
        )
        with st.form("sidebar_api_key_form"):
            entered = st.text_input(
                "Google Gemini API anahtarı",
                type="password",
                placeholder="AIza...",
                key="sidebar_api_key_input",
            )
            submitted = st.form_submit_button(
                "Doğrula ve etkinleştir",
                type="primary",
                width="stretch",
            )
        if submitted:
            cleaned = (entered or "").strip()
            if len(cleaned) < 10:
                st.warning("Lütfen geçerli bir Gemini API anahtarı girin.")
            else:
                with st.spinner("API anahtarı doğrulanıyor..."):
                    try:
                        test_gemini_connection(api_key=cleaned, model=model)
                    except AIServiceError as exc:
                        st.error(str(exc))
                    else:
                        st.session_state["user_gemini_api_key"] = cleaned
                        st.toast("Gemini API anahtarı etkinleştirildi!", icon=":material/check_circle:")
                        st.rerun()

        if current_key and st.button(
            "Anahtarı kaldır",
            icon=":material/logout:",
            key="clear_session_api_key_btn",
            width="stretch",
        ):
            st.session_state.pop("user_gemini_api_key", None)
            st.rerun()

        st.link_button(
            "Ücretsiz API anahtarı al",
            url="https://aistudio.google.com/apikey",
            icon=":material/open_in_new:",
            width="stretch",
        )
