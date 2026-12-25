"""KavraAI — ChatPDF benzeri %100 Python doküman sohbeti, konu anlatımı ve makale özeti uygulaması."""

from uuid import uuid4

import streamlit as st

import app.services as services_mod
from app.config import DATA_DIR, DB_PATH, ENV_FILE, get_backend_ai_config
from app.database import Database
from app.services import KavraService
from app.ui.api_key_gate import render_api_key_banner, render_sidebar_api_key_control
from app.ui.chatpdf_view import render_chatpdf_workspace
from app.ui.theme import get_active_theme, set_native_theme
from app.ui.upload_view import open_upload_dialog, render_home_view

st.set_page_config(
    page_title="KavraAI — PDF ile sohbet ve konu anlatımı",
    page_icon=":material/menu_book:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _init_session_state() -> None:
    defaults = {
        "dark_mode": get_active_theme() == "dark",
        "current_doc_id": None,
        "active_topic_id": None,
        "inline_quiz": None,
        "inline_quiz_result": None,
        "general_quiz": None,
        "general_quiz_result": None,
        "chat_topic_id": None,
        "chat_followups": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _get_active_service(use_isolated_session: bool) -> KavraService:
    """Bulut / genel web kullanımında her ziyaretçiye özel izole SQLite ve medya alanı verir."""
    base_svc = services_mod.service
    if use_isolated_session and base_svc.db.db_path == DB_PATH:
        cached = st.session_state.get("_session_service")
        if cached is not None:
            return cached
        sess_id = st.session_state.setdefault("_visitor_session_id", uuid4().hex[:16])
        sess_root = DATA_DIR / "sessions" / f"sess_{sess_id}"
        sess_db = Database(db_path=sess_root / "kavra.db", media_dir=sess_root / "media")
        visitor_svc = KavraService(database=sess_db, media_dir=sess_root / "media")
        st.session_state["_session_service"] = visitor_svc
        return visitor_svc
    return base_svc


def _render_sidebar(active_service: KavraService, *, show_api_key_control: bool, has_api_key: bool) -> None:
    with st.sidebar:
        st.markdown("### :material/menu_book: KavraAI")
        st.caption("PDF ile sohbet ve ders çalışma")

        if st.button(
            "Yeni PDF / Doküman",
            icon=":material/add:",
            type="primary",
            disabled=not has_api_key,
            help="Doküman eklemek için önce yukarıdan Gemini API anahtarını ekle" if not has_api_key else None,
            width="stretch",
            key="sidebar_new_doc",
        ):
            open_upload_dialog(active_service)

        if st.session_state.get("current_doc_id") is not None:
            if st.button(
                "Ana sayfa",
                icon=":material/home:",
                width="stretch",
                key="sidebar_home_btn",
            ):
                st.session_state["current_doc_id"] = None
                st.session_state["inline_quiz"] = None
                st.session_state["inline_quiz_result"] = None
                st.session_state["general_quiz"] = None
                st.session_state["general_quiz_result"] = None
                st.rerun()

        st.divider()
        docs = active_service.list_documents()
        st.caption(f"Sohbetlerim ({len(docs)})")

        if not docs:
            st.caption("Henüz doküman yok.")
        else:
            with st.container(gap=None):
                for d in docs:
                    is_article = d.get("doc_kind") == "article"
                    doc_icon = ":material/article:" if is_article else ":material/description:"
                    is_active = st.session_state.get("current_doc_id") == d["id"]
                    subtitle = (
                        "Makale Özeti"
                        if is_article
                        else f"{d['mastered_count']}/{d['topic_count']} konu"
                    )
                    c1, c2 = st.columns([4.6, 1.0], vertical_alignment="center")
                    with c1:
                        label = f"{d['title'][:26]}{'…' if len(d['title']) > 26 else ''}"
                        if st.button(
                            label,
                            icon=doc_icon,
                            key=f"doc_open_{d['id']}",
                            type="primary" if is_active else "tertiary",
                            help=f"{d['title']} ({subtitle})",
                            width="stretch",
                        ):
                            st.session_state["current_doc_id"] = d["id"]
                            st.session_state["active_topic_id"] = None
                            st.session_state["inline_quiz"] = None
                            st.session_state["inline_quiz_result"] = None
                            st.session_state["general_quiz"] = None
                            st.session_state["general_quiz_result"] = None
                            st.session_state["chat_topic_id"] = None
                            st.session_state["chat_followups"] = []
                            st.session_state["_pending_left_mode"] = "PDF"
                            st.rerun()
                    with c2:
                        if st.button(
                            "",
                            icon=":material/delete:",
                            key=f"doc_del_{d['id']}",
                            help="Dokümanı sil",
                            type="tertiary",
                        ):
                            active_service.delete_document(d["id"])
                            if st.session_state.get("current_doc_id") == d["id"]:
                                st.session_state["current_doc_id"] = None
                            st.rerun()

        st.divider()
        if show_api_key_control:
            render_sidebar_api_key_control()

        dark_label = "Aydınlık tema" if st.session_state["dark_mode"] else "Karanlık tema"
        dark_icon = ":material/light_mode:" if st.session_state["dark_mode"] else ":material/dark_mode:"
        if st.button(dark_label, icon=dark_icon, key="toggle_dark_mode", width="stretch"):
            new_dark = not st.session_state["dark_mode"]
            set_native_theme("dark" if new_dark else "light")
            st.session_state["dark_mode"] = new_dark
            st.rerun()


def main() -> None:
    _init_session_state()
    st.session_state["dark_mode"] = get_active_theme() == "dark"

    backend_cfg = get_backend_ai_config()
    session_key = str(st.session_state.get("user_gemini_api_key") or "").strip()
    is_session_byok = bool(session_key) and not backend_cfg["has_api_key"]

    # Engelleyici giriş ekranı yok: site linke tıklandığı anda doğrudan açılır.
    # Yerel .env yoksa (Streamlit Community Cloud vb.) her ziyaretçiye ayrı veritabanı/medya ver.
    use_isolated_session = is_session_byok or (not ENV_FILE.exists())
    active_service = _get_active_service(use_isolated_session=use_isolated_session)
    needs_api_key = not backend_cfg["has_api_key"]
    has_active_key = bool(backend_cfg["has_api_key"] or session_key)
    _render_sidebar(active_service, show_api_key_control=needs_api_key, has_api_key=has_active_key)

    if needs_api_key and not session_key:
        render_api_key_banner()

    doc_id = st.session_state.get("current_doc_id")
    if not doc_id:
        render_home_view(active_service)
        return

    doc = active_service.get_document(doc_id)
    if not doc:
        st.session_state["current_doc_id"] = None
        render_home_view(active_service)
        return

    render_chatpdf_workspace(active_service, doc)


if __name__ == "__main__":
    main()
