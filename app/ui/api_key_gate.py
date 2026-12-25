"""Ziyaretçilerin kendi Gemini API anahtarıyla giriş yaptığı sade ve güvenli karşılama ekranı."""

import streamlit as st

from app.ai_service import AIServiceError, test_gemini_connection
from app.config import get_backend_ai_config
from app.ui.theme import get_active_theme, set_native_theme


def render_api_key_gate() -> None:
    """API anahtarı olmadan site açıldığında gösterilen giriş ekranı.

    Girilen anahtar yalnızca kullanıcının kendi tarayıcı oturumunda
    (st.session_state["user_gemini_api_key"]) tutulur; veritabanına,
    sunucu dosyalarına veya diğer ziyaretçilere aktarılmaz.
    """
    cfg = get_backend_ai_config()
    model = cfg["model"]

    st.space("large")
    _, center, _ = st.columns([1.0, 1.7, 1.0])
    with center:
        with st.container(border=True):
            st.markdown("## :material/menu_book: KavraAI")
            st.caption(
                "PDF ile sohbet, baştan sona konu anlatımı, kolaydan zora çözümlü sorular ve makale özeti."
            )
            st.divider()
            st.markdown("#### Başlamak için Gemini API anahtarını gir")
            st.write(
                "Siteyi kullanmak için kendi ücretsiz Google Gemini API anahtarını aşağıdaki alana yapıştır."
            )

            with st.form("api_key_gate_form"):
                api_key_input = st.text_input(
                    "Google Gemini API anahtarı",
                    type="password",
                    placeholder="AIza...",
                    key="api_key_gate_input",
                    help="Anahtarını Google AI Studio'dan ücretsiz alabilirsin.",
                )
                submitted = st.form_submit_button(
                    "Anahtarı doğrula ve başla",
                    icon=":material/login:",
                    type="primary",
                    width="stretch",
                )

            if submitted:
                cleaned = (api_key_input or "").strip()
                if len(cleaned) < 10:
                    st.warning("Lütfen geçerli bir Google Gemini API anahtarı girin.")
                else:
                    with st.spinner("API anahtarı doğrulanıyor..."):
                        try:
                            test_gemini_connection(api_key=cleaned, model=model)
                        except AIServiceError as exc:
                            st.error(str(exc))
                        else:
                            st.session_state["user_gemini_api_key"] = cleaned
                            st.session_state["current_doc_id"] = None
                            st.session_state["active_topic_id"] = None
                            st.session_state["chat_followups"] = []
                            st.rerun()

            st.link_button(
                "Ücretsiz Gemini API anahtarı al (Google AI Studio)",
                url="https://aistudio.google.com/apikey",
                icon=":material/open_in_new:",
                width="stretch",
            )
            st.caption(
                "Gizlilik: Girdiğin API anahtarı yalnızca bu tarayıcı oturumunda saklanır; "
                "sunucuya veya veritabanına kaydedilmez. İstediğin zaman sol menüden değiştirebilirsin."
            )

        with st.container(horizontal_alignment="center"):
            is_dark = get_active_theme() == "dark"
            lbl = "Aydınlık tema" if is_dark else "Karanlık tema"
            ic = ":material/light_mode:" if is_dark else ":material/dark_mode:"
            if st.button(lbl, icon=ic, type="tertiary", key="gate_toggle_theme"):
                new_dark = not is_dark
                set_native_theme("dark" if new_dark else "light")
                st.session_state["dark_mode"] = new_dark
                st.rerun()
