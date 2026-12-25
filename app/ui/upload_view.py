"""Sade ana sayfa ve 'Yeni Doküman / Makale' modal yükleme penceresi (saf Python)."""

import streamlit as st

from app.ai_service import AIServiceError
from app.services import KavraService


@st.dialog("Yeni Doküman / Makale Yükle", width="medium", icon="📄")
def open_upload_dialog(service: KavraService) -> None:
    """Sol menüdeki 'Yeni Doküman / Makale' düğmesinden açılan yükleme penceresi."""
    if not service.db.get_ai_config()["has_api_key"]:
        st.warning("Doküman veya makale eklemek için önce yukarıdan Google Gemini API anahtarını ekleyip doğrula.")
        return

    kind_label = st.radio(
        "İçerik Türü",
        options=[
            "📚 Ders Notu (Konu konu anlatım, örnekler, pekiştirme, mini test, AI sohbet)",
            "📰 Uzun Makale (Yalnızca hızlı ve sade özet)",
        ],
        horizontal=False,
        key="dlg_upload_kind_radio",
    )
    doc_kind = "article" if kind_label.startswith("📰") else "lecture_notes"
    is_article = doc_kind == "article"

    tab_file, tab_text = st.tabs(["📄 PDF / Dosya Yükle", "✍️ Metin Yapıştır"])

    with tab_file:
        file_title = st.text_input(
            "Başlık (isteğe bağlı)",
            placeholder="Boş bırakırsan dosya adından oluşturulur",
            key="dlg_upload_file_title",
        )
        uploaded = st.file_uploader(
            "PDF, DOCX, TXT veya MD dosyası seç (Maks. 25 MB)",
            type=["pdf", "docx", "txt", "md"],
            key="dlg_upload_file_widget",
        )
        btn_label = "📰 Makaleyi Sadeleştir ve Özetle" if is_article else "✨ Ders Notunu Analiz Et ve Başla"
        if st.button(
            btn_label,
            type="primary",
            disabled=(uploaded is None),
            width="stretch",
            key="dlg_btn_submit_file",
        ):
            status_label = (
                "Makale sadeleştiriliyor ve özetleniyor..."
                if is_article
                else "Ders notu konu konu analiz ediliyor..."
            )
            with st.status(status_label, expanded=True) as status_box:
                try:
                    def _on_progress(msg: str) -> None:
                        status_box.update(label=msg, state="running")
                        status_box.write(f"• {msg}")

                    doc = service.ingest_uploaded_file(
                        filename=uploaded.name,
                        content=uploaded.getvalue(),
                        title=file_title,
                        doc_kind=doc_kind,
                        progress_callback=_on_progress,
                    )
                    status_box.update(label="Hazır!", state="complete", expanded=False)
                    _open_new_doc(doc)
                except (ValueError, AIServiceError) as exc:
                    status_box.update(label="İşlem tamamlanamadı", state="error")
                    st.error(str(exc))

    with tab_text:
        text_title = st.text_input(
            "Konu / Makale Başlığı",
            placeholder="Örn: İşletim Sistemleri — 2. Hafta",
            key="dlg_upload_text_title",
        )
        pasted_text = st.text_area(
            "Makale veya Ders Notu Metni",
            height=200,
            placeholder="Ders notunu veya uzun makaleyi buraya yapıştır (en az 60 karakter)...",
            key="dlg_upload_text_area",
        )
        btn_label_txt = "📰 Makaleyi Özetle" if is_article else "✨ Metni Özetle ve Başla"
        if st.button(btn_label_txt, type="primary", width="stretch", key="dlg_btn_submit_text"):
            if len(pasted_text.strip()) < 60:
                st.warning("Lütfen en az 60 karakterlik bir metin girin.")
            else:
                status_label = "Makale özetleniyor..." if is_article else "Ders notu konu konu analiz ediliyor..."
                with st.status(status_label, expanded=True) as status_box:
                    try:
                        def _on_txt_progress(msg: str) -> None:
                            status_box.update(label=msg, state="running")
                            status_box.write(f"• {msg}")

                        doc = service.ingest_pasted_text(
                            text=pasted_text,
                            title=text_title,
                            doc_kind=doc_kind,
                            progress_callback=_on_txt_progress,
                        )
                        status_box.update(label="Hazır!", state="complete", expanded=False)
                        _open_new_doc(doc)
                    except (ValueError, AIServiceError) as exc:
                        status_box.update(label="İşlem tamamlanamadı", state="error")
                        st.error(str(exc))

    st.caption(
        "🔒 Yüklenen metin analiz için Google Gemini API'ye gönderilir; sonuçlar yalnızca yerel veritabanında saklanır. "
        "Yalnızca taranmış görsel içeren (OCR gerektiren) PDF'lerden metin çıkarılamaz."
    )


def render_home_view(service: KavraService) -> None:
    """Ana sayfa: gömülü yükleme kutusu olmadan sade karşılama, kütüphane özeti ve hazır örnekler."""
    has_api_key = bool(service.db.get_ai_config()["has_api_key"])
    st.title("Ders notlarını konu konu öğren, uzun makaleleri hızla özetle.")
    st.caption(
        "Sol menüdeki **＋ Yeni Doküman / Makale** düğmesinden PDF, DOCX, TXT/MD yükleyebilir veya metin yapıştırabilirsin."
    )

    docs = service.list_documents()
    if docs:
        st.subheader("📚 Son Dokümanların")
        recent = docs[:3]
        d_cols = st.columns(len(recent))
        for col, d in zip(d_cols, recent):
            is_article = d.get("doc_kind") == "article"
            badge = "📰 Makale Özeti" if is_article else f"📚 Ders Notu • {d['mastered_count']}/{d['topic_count']} konu"
            with col:
                with st.container(border=True):
                    st.caption(badge)
                    st.markdown(f"**{d['title']}**")
                    st.caption(f"{d.get('word_count', 0):,} kelime")
                    if st.button("📖 Aç", key=f"home_open_{d['id']}", width="stretch"):
                        st.session_state["current_doc_id"] = d["id"]
                        st.session_state["active_topic_id"] = None
                        st.session_state["inline_quiz"] = None
                        st.session_state["inline_quiz_result"] = None
                        st.session_state["general_quiz"] = None
                        st.session_state["general_quiz_result"] = None
                        st.session_state["chat_followups"] = []
                        st.session_state["_pending_left_mode"] = "PDF"
                        st.rerun()
    else:
        st.info(
            "Başlamak için sol menüdeki **＋ Yeni Doküman / Makale** düğmesine tıkla veya aşağıdan hazır bir örnek seç."
        )

    st.subheader("⚡ Hızlı Örnekler")
    samples = service.get_samples()
    cols = st.columns(len(samples) if samples else 1)
    for col, sample in zip(cols, samples):
        with col:
            with st.container(border=True):
                st.caption(sample["category"])
                st.markdown(f"**{sample['title']}**")
                st.write(sample["description"])
                cta = "📰 Özeti İncele" if sample["doc_kind"] == "article" else "⚡ Bu Ders Notuyla Başla"
                if st.button(
                    cta,
                    key=f"sample_{sample['id']}",
                    disabled=not has_api_key,
                    help="Önce yukarıdan Gemini API anahtarını ekleyip doğrula" if not has_api_key else None,
                    width="stretch",
                ):
                    with st.spinner("Hazır örnek yükleniyor..."):
                        try:
                            doc = service.load_sample(sample["id"])
                            _open_new_doc(doc)
                        except (ValueError, AIServiceError) as exc:
                            st.error(str(exc))

    st.divider()
    st.caption(
        "🔒 **Gizlilik ve Sınırlar:** Yüklediğiniz dokümanlar yapay zeka analizi için harici Google Gemini API'ye "
        "gönderilir; sonuçlar ve öğrenme geçmişiniz yalnızca bilgisayarınızdaki yerel SQLite veritabanında saklanır. "
        "Yalnızca taranmış görsel içeren (OCR gerektiren) PDF'lerden metin çıkarılamaz."
    )


# Geriye dönük uyumluluk takma adı
render_upload_view = render_home_view


def _open_new_doc(doc: dict) -> None:
    st.session_state["current_doc_id"] = doc["id"]
    st.session_state["active_topic_id"] = doc.get("current_topic_id")
    st.session_state["inline_quiz"] = None
    st.session_state["inline_quiz_result"] = None
    st.session_state["general_quiz"] = None
    st.session_state["general_quiz_result"] = None
    st.session_state["chat_followups"] = []
    st.session_state["_pending_left_mode"] = "PDF"
    st.rerun()
