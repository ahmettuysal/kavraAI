"""Ziyaretçinin kendi Gemini API anahtarını eklemesi için üst bant ve sol menü bileşenleri."""

import streamlit as st

from app.ai_service import AIServiceError, test_gemini_connection
from app.config import get_backend_ai_config


def _validate_and_store_key(raw_key: str) -> None:
    cleaned = (raw_key or "").strip()
    if len(cleaned) < 10:
        st.warning("Lütfen geçerli bir Google Gemini API anahtarı girin.")
        return
    model = get_backend_ai_config()["model"]
    with st.spinner("API anahtarı doğrulanıyor..."):
        try:
            test_gemini_connection(api_key=cleaned, model=model)
        except AIServiceError as exc:
            st.error(str(exc))
            return
    st.session_state["user_gemini_api_key"] = cleaned
    st.toast("Gemini API anahtarı etkinleştirildi!", icon=":material/check_circle:")
    st.rerun()


def render_api_key_banner() -> None:
    """Anahtar girilmemişse sayfanın en üstünde açık, anlaşılır API anahtarı kurulum bandı gösterir."""
    if str(st.session_state.get("user_gemini_api_key") or "").strip():
        return

    with st.container(border=True):
        st.markdown("#### :material/key: Başlamak için Gemini API anahtarını ekle")
        st.write(
            "PDF'lerini analiz edebilmem ve sorularına yapay zeka ile yanıt verebilmem için "
            "ücretsiz Google Gemini API anahtarını aşağıya yapıştır. "
            "*(Anahtarın yalnızca bu tarayıcı oturumunda tutulur; sunucuya kaydedilmez.)*"
        )
        with st.form("banner_api_key_form", border=False):
            c_in, c_btn, c_link = st.columns([2.6, 1.2, 1.3], vertical_alignment="bottom")
            with c_in:
                entered = st.text_input(
                    "Google Gemini API anahtarı",
                    type="password",
                    placeholder="AIza...",
                    key="banner_api_key_input",
                )
            with c_btn:
                submitted = st.form_submit_button(
                    "Doğrula ve başla",
                    icon=":material/check_circle:",
                    type="primary",
                    width="stretch",
                )
            with c_link:
                st.link_button(
                    "Ücretsiz anahtar al",
                    url="https://aistudio.google.com/apikey",
                    icon=":material/open_in_new:",
                    width="stretch",
                )
        if submitted:
            _validate_and_store_key(entered)


def render_sidebar_api_key_control() -> None:
    """Sol menüde Gemini API anahtarını ekleme/değiştirme alanı (hot-reload uyumluluğu korunur)."""
    current_key = str(st.session_state.get("user_gemini_api_key") or "").strip()

    pop_label = "API anahtarı aktif" if current_key else "API anahtarı ekle"
    pop_icon = ":material/check_circle:" if current_key else ":material/key:"
    with st.popover(pop_label, icon=pop_icon, width="stretch"):
        st.caption(
            "Sorularına gerçek yapay zeka yanıtı almak için ücretsiz Gemini API anahtarını ekle. "
            "Anahtar yalnızca bu tarayıcı oturumunda tutulur."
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
            _validate_and_store_key(entered)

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
