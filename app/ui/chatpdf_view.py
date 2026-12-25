"""ChatPDF benzeri bölünmüş ekran:
- Ders notları: sol panelde aşağı kaydırılabilir PDF / Konular / İlerleme, sağda kalıcı AI Sohbet.
- Makaleler: sol panelde aşağı kaydırılabilir PDF, sağda AI olmadan yalnızca Özet (yöntemler + en iyi sonuç).
"""

import io
import re
from pathlib import Path
from typing import Dict, List, Tuple

import streamlit as st
from PIL import Image

from app.ai_service import AIServiceError
from app.services import KavraService
from app.ui.article_view import render_article_view
from app.ui.progress_view import render_progress_view
from app.ui.study_view import render_study_view
from app.ui.visual_questions_view import parse_page_numbers

try:
    import pypdfium2 as pdfium
except ImportError:  # pragma: no cover
    pdfium = None

_DEFAULT_SCROLL_BATCH = 40
_LOAD_MORE_STEP = 20


@st.cache_data(show_spinner=False, max_entries=120)
def _render_pdf_page_jpeg(pdf_path_str: str, page_number: int, mtime: float) -> bytes:
    """Orijinal PDF sayfasını hızlı dikey kaydırma için önbellekli JPEG baytlarına çevirir."""
    if pdfium is None:
        return b""
    pdf_doc = pdfium.PdfDocument(pdf_path_str)
    try:
        idx = max(0, min(len(pdf_doc) - 1, page_number - 1))
        page = pdf_doc[idx]
        try:
            bitmap = page.render(scale=1.25)
            pil_img: Image.Image = bitmap.to_pil()
            if pil_img.mode != "RGB":
                pil_img = pil_img.convert("RGB")
            buf = io.BytesIO()
            pil_img.save(buf, format="JPEG", quality=80, optimize=True)
            return buf.getvalue()
        finally:
            page.close()
    finally:
        pdf_doc.close()


@st.cache_data(show_spinner=False, max_entries=64)
def _get_pdf_page_count(pdf_path_str: str, mtime: float) -> int:
    if pdfium is None:
        return 0
    pdf_doc = pdfium.PdfDocument(pdf_path_str)
    try:
        return len(pdf_doc)
    finally:
        pdf_doc.close()


def _detect_total_pages(doc: dict, pdf_path: Path | None) -> int:
    pages = max(1, int(doc.get("page_count") or 1))
    if pdf_path is not None and pdfium is not None:
        try:
            pages = max(pages, _get_pdf_page_count(str(pdf_path), pdf_path.stat().st_mtime))
        except Exception:
            pass
    for v in doc.get("page_visuals") or []:
        if v.get("page_number"):
            pages = max(pages, int(v["page_number"]))
    return pages


def _extract_citation_pages(citation: str, total_pages: int) -> List[int]:
    pages = sorted(p for p in parse_page_numbers(citation) if 1 <= p <= total_pages)
    if pages:
        return pages[:2]
    m = re.search(r"\b(\d+)\b", citation or "")
    if m and "sayfa" in (citation or "").lower():
        val = int(m.group(1))
        if 1 <= val <= total_pages:
            return [val]
    return []


def _build_suggested_questions(doc: dict) -> List[str]:
    topics = doc.get("topics") or []
    suggestions: List[str] = []
    if topics:
        suggestions.append(f"'{topics[0]['title']}' konusunu baştan sona sade anlatır mısın?")
    suggestions.append("Dokümandaki örnek soruyu hiçbir adımı atlamadan çözer misin?")
    if len(topics) >= 2:
        suggestions.append(f"'{topics[-1]['title']}' için kolaydan zora soru ve çözüm ver")
    else:
        suggestions.append("Bu doküman için kolaydan zora soru ve çözüm hazırlar mısın?")
    return suggestions[:3]


def _ask_current_page(page_num: int) -> None:
    st.session_state["_prefill_chat_prompt"] = (
        f"Sayfa {page_num} içeriğini ve varsa örneği adım adım açıklar ve çözer misin?"
    )


def _jump_to_pdf_page(doc_id: int, page_num: int, total_pages: int) -> None:
    clamped = max(1, min(total_pages, int(page_num)))
    st.session_state[f"pdf_page_{doc_id}"] = clamped
    st.session_state[f"pdf_page_input_{doc_id}"] = clamped
    st.session_state[f"left_mode_{doc_id}"] = "PDF"
    st.session_state["_pending_left_mode"] = "PDF"


def _reset_pdf_to_top(doc_id: int) -> None:
    st.session_state[f"pdf_page_{doc_id}"] = 1
    st.session_state[f"pdf_page_input_{doc_id}"] = 1


def _render_pdf_pane(
    service: KavraService,
    doc: dict,
    total_pages: int,
    pdf_path: Path | None,
    *,
    allow_ask_button: bool = True,
    viewer_height: int = 660,
) -> None:
    doc_id = doc["id"]
    page_key = f"pdf_page_{doc_id}"
    input_key = f"pdf_page_input_{doc_id}"
    limit_key = f"pdf_limit_{doc_id}"

    if page_key not in st.session_state:
        st.session_state[page_key] = 1
    start_page = max(1, min(total_pages, int(st.session_state[page_key])))
    st.session_state[page_key] = start_page
    if input_key not in st.session_state:
        st.session_state[input_key] = start_page
    if limit_key not in st.session_state:
        st.session_state[limit_key] = _DEFAULT_SCROLL_BATCH

    def _sync_input() -> None:
        new_p = max(1, min(total_pages, int(st.session_state[input_key])))
        st.session_state[page_key] = new_p

    # Üst kontrol çubuğu: hızlı sayfa atlama + baştan göster + (ders notunda) sayfayı sor
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption("Sayfa atla:")
        st.number_input(
            "Sayfa numarası",
            min_value=1,
            max_value=total_pages,
            step=1,
            label_visibility="collapsed",
            key=input_key,
            on_change=_sync_input,
            width=78,
        )
        st.caption(f"/ {total_pages} sayfa (aşağı kaydır)")
        if start_page > 1:
            st.button(
                "Baştan göster",
                icon=":material/vertical_align_top:",
                type="tertiary",
                key=f"pdf_top_{doc_id}",
                on_click=_reset_pdf_to_top,
                args=(doc_id,),
            )
        st.space("stretch")
        if allow_ask_button:
            st.button(
                "Bu sayfayı sor",
                icon=":material/chat:",
                type="tertiary",
                key=f"pdf_ask_page_{doc_id}",
                on_click=_ask_current_page,
                args=(start_page,),
            )

    vis_by_page: Dict[int, dict] = {
        int(v["page_number"]): v
        for v in (doc.get("page_visuals") or [])
        if v.get("page_number")
    }
    pdf_mtime = pdf_path.stat().st_mtime if pdf_path is not None else 0.0
    end_page = min(total_pages, start_page + int(st.session_state[limit_key]) - 1)

    # Tüm sayfaları dikey olarak art arda gösteren kaydırılabilir PDF görünümü
    with st.container(height=viewer_height, border=True):
        if pdf_path is None and doc.get("source_type") == "pdf":
            st.caption(
                "İpucu: Orijinal PDF sayfalarını kesintisiz kaydırmak için bu dosyayı yeniden yükleyebilirsin."
            )

        for pno in range(start_page, end_page + 1):
            st.caption(f"Sayfa {pno} / {total_pages}")
            rendered = False
            if pdf_path is not None and pdfium is not None:
                try:
                    jpg_bytes = _render_pdf_page_jpeg(str(pdf_path), pno, pdf_mtime)
                    if jpg_bytes:
                        st.image(
                            jpg_bytes,
                            alt=f"{doc['title']} dokümanı, sayfa {pno}",
                            width="stretch",
                        )
                        rendered = True
                except Exception:
                    rendered = False

            if not rendered:
                vis = vis_by_page.get(pno)
                if vis and Path(vis.get("path") or "").exists():
                    st.image(
                        str(vis["path"]),
                        alt=f"{doc['title']} sayfa {pno} görseli",
                        width="stretch",
                    )
                    desc = str(vis.get("description") or "").strip()
                    if desc:
                        st.caption(desc)
                else:
                    page_txt = service.get_document_page_text(doc_id, pno)
                    if page_txt:
                        st.markdown(page_txt)
                    else:
                        st.caption(f"Sayfa {pno} için metin veya görsel bulunamadı.")

            if pno < end_page:
                st.divider()

        if end_page < total_pages:
            remaining = total_pages - end_page
            if st.button(
                f"Daha fazla sayfa yükle (+{min(_LOAD_MORE_STEP, remaining)} sayfa)",
                icon=":material/expand_more:",
                key=f"pdf_more_{doc_id}",
                width="stretch",
            ):
                st.session_state[limit_key] = int(st.session_state[limit_key]) + _LOAD_MORE_STEP
                st.rerun()


def _render_chat_pane(service: KavraService, doc: dict, total_pages: int) -> None:
    doc_id = doc["id"]
    topics = doc.get("topics") or []
    topic_options = [None] + [t["id"] for t in topics]
    topic_labels = {None: "Tüm doküman"}
    for t in topics:
        topic_labels[t["id"]] = f"{t['order_index']}. {t['title']}"

    default_topic = st.session_state.get("chat_topic_id")
    if default_topic not in topic_options:
        default_topic = None

    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown("#### :material/forum: Sohbet")
        st.space("stretch")
        if topics:
            with st.popover("Odak", icon=":material/filter_list:"):
                selected_topic_id = st.selectbox(
                    "Konu bağlamı",
                    options=topic_options,
                    index=topic_options.index(default_topic),
                    format_func=lambda tid: topic_labels.get(tid, "Tüm doküman"),
                    key=f"chat_topic_sel_{doc_id}",
                )
                st.session_state["chat_topic_id"] = selected_topic_id
        else:
            selected_topic_id = None
        if st.button(
            "",
            icon=":material/delete_sweep:",
            key=f"clear_chat_{doc_id}",
            help="Sohbet geçmişini temizle",
            type="tertiary",
        ):
            service.clear_chat(doc_id)
            st.session_state["chat_followups"] = []
            st.rerun()

    pending_prompt = st.session_state.pop("_prefill_chat_prompt", None)
    messages = service.list_chat_messages(doc_id)
    suggestions = _build_suggested_questions(doc)

    with st.container(height=580, border=True):
        with st.chat_message("assistant", avatar=":material/auto_awesome:"):
            summary_intro = doc.get("overview_simple") or (
                f"**{doc['title']}** yüklendi. Aşağıdaki sorulardan birine tıklayabilir veya kendi sorunu yazabilirsin."
            )
            st.markdown(f"**{doc['title']}** hazır!\n\n{summary_intro}")
            if not messages:
                st.caption("Başlamak için bir soru seç:")
                for idx, s_q in enumerate(suggestions):
                    if st.button(
                        s_q,
                        key=f"chatpdf_sug_{doc_id}_{idx}",
                        icon=":material/arrow_forward:",
                        width="stretch",
                    ):
                        pending_prompt = s_q

        for msg in messages:
            role = "user" if msg["role"] == "user" else "assistant"
            avatar = ":material/person:" if role == "user" else ":material/auto_awesome:"
            with st.chat_message(role, avatar=avatar):
                if msg.get("topic_title"):
                    st.caption(f"Konu: {msg['topic_title']}")
                if role == "assistant" and msg.get("in_document") is False:
                    st.warning("Bu soru yüklenen dokümanda doğrudan yer almıyor.")

                img_paths = [Path(p) for p in (msg.get("image_paths") or []) if Path(p).exists()]
                if img_paths:
                    img_cols = st.columns(min(2, len(img_paths)))
                    for i, img_p in enumerate(img_paths):
                        with img_cols[i % len(img_cols)]:
                            st.image(
                                str(img_p),
                                alt=f"Kullanıcının eklediği ekran görüntüsü {i + 1}",
                                width="stretch",
                            )

                st.markdown(msg["content"])

                citations = msg.get("citations") or []
                if role == "assistant" and citations:
                    with st.container(horizontal=True):
                        for c_idx, cit in enumerate(citations):
                            pages = _extract_citation_pages(cit, total_pages)
                            if pages:
                                target_p = pages[0]
                                st.button(
                                    f"Sayfa {target_p}" if len(pages) == 1 else cit,
                                    icon=":material/auto_stories:",
                                    type="tertiary",
                                    key=f"cit_{msg['id']}_{c_idx}",
                                    help=f"Sol panelde Sayfa {target_p} görünümüne git",
                                    on_click=_jump_to_pdf_page,
                                    args=(doc_id, target_p, total_pages),
                                )
                            else:
                                st.caption(cit)

        followups = st.session_state.get("chat_followups") or []
        if messages and followups:
            st.caption("Önerilen takip soruları:")
            with st.container(horizontal=True):
                for idx, fq in enumerate(followups[:3]):
                    if st.button(
                        fq,
                        key=f"followup_{doc_id}_{idx}",
                        type="tertiary",
                        icon=":material/subdirectory_arrow_right:",
                    ):
                        pending_prompt = fq

    has_api_key = bool(service.db.get_ai_config()["has_api_key"])
    submission = st.chat_input(
        (
            "Doküman hakkında soru sor veya SS yapıştır (Ctrl+V)..."
            if has_api_key
            else "Soru sormak için önce yukarıdan Gemini API anahtarını ekle..."
        ),
        accept_file="multiple",
        file_type=["png", "jpg", "jpeg", "webp"],
        disabled=not has_api_key,
        key=f"chat_input_{doc_id}",
    )

    submitted_text = ""
    submitted_images: List[Tuple[bytes, str]] = []
    if submission is not None:
        if isinstance(submission, str):
            submitted_text = submission.strip()
        else:
            submitted_text = (submission.text or "").strip()
            for up_file in (submission.files or [])[:4]:
                mime = getattr(up_file, "type", None) or "image/png"
                submitted_images.append((up_file.getvalue(), mime))

    final_question = pending_prompt or submitted_text
    if final_question or submitted_images:
        spinner_msg = (
            "Ekran görüntüsü inceleniyor ve adım adım çözülüyor..."
            if submitted_images
            else "Yanıt hazırlanıyor..."
        )
        with st.spinner(spinner_msg):
            try:
                res = service.send_chat_message(
                    doc_id,
                    message=final_question,
                    topic_id=selected_topic_id,
                    user_images=submitted_images or None,
                )
                st.session_state["chat_followups"] = res.get("follow_ups") or []
                st.rerun()
            except (ValueError, AIServiceError) as exc:
                st.error(str(exc))


def render_chatpdf_workspace(service: KavraService, doc: dict) -> None:
    """Bölünmüş ekran çalışma alanı."""
    doc_id = doc["id"]
    is_article = doc.get("doc_kind") == "article"
    pdf_path = service.get_source_pdf_path(doc_id)
    total_pages = _detect_total_pages(doc, pdf_path)
    stats = doc.get("stats") or {}

    md_export = service.export_document_markdown(doc_id)
    safe_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in doc["title"])[:50] or "dokuman"

    # MAKALE MODU: Sol panelde aşağı kaydırılabilir PDF, sağ panelde AI OLMADAN yalnızca Özet + Yöntemler & En İyi Sonuç
    if is_article:
        left_col, right_col = st.columns([1.0, 1.08], gap="medium")
        with left_col:
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown(f"#### {doc['title']}")
                st.space("stretch")
                st.download_button(
                    "",
                    icon=":material/download:",
                    data=md_export.encode("utf-8"),
                    file_name=f"{safe_name}.md",
                    mime="text/markdown",
                    key=f"dl_md_{doc_id}",
                    help="Özeti Markdown (.md) olarak indir",
                    type="tertiary",
                )
            st.caption(f"Makale  ·  {total_pages} sayfa  ·  {doc.get('word_count', 0):,} kelime")
            _render_pdf_pane(
                service,
                doc,
                total_pages,
                pdf_path,
                allow_ask_button=False,
                viewer_height=680,
            )

        with right_col:
            with st.container(height=740, border=False):
                render_article_view(doc, service=service, show_download=False)
        return

    # DERS NOTU MODU: Sol panelde PDF / Konular / İlerleme, sağda kalıcı AI Sohbet
    mode_options = ["PDF", "Konular", "İlerleme"]
    mode_key = f"left_mode_{doc_id}"
    pending_mode = st.session_state.pop("_pending_left_mode", None)
    if pending_mode in mode_options:
        st.session_state[mode_key] = pending_mode

    legacy_tab = st.session_state.pop("_pending_ws_tab", None)
    if legacy_tab:
        if "İlerleme" in legacy_tab:
            st.session_state[mode_key] = "İlerleme"
        elif "Konu" in legacy_tab:
            st.session_state[mode_key] = "Konular"

    if mode_key not in st.session_state or st.session_state[mode_key] not in mode_options:
        st.session_state[mode_key] = mode_options[0]

    left_col, right_col = st.columns([1.08, 1.0], gap="medium")

    with left_col:
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"#### {doc['title']}")
            st.space("stretch")
            selected_mode = st.segmented_control(
                "Sol panel görünümü",
                options=mode_options,
                label_visibility="collapsed",
                key=mode_key,
            )
            if selected_mode is None:
                selected_mode = mode_options[0]
            st.download_button(
                "",
                icon=":material/download:",
                data=md_export.encode("utf-8"),
                file_name=f"{safe_name}.md",
                mime="text/markdown",
                key=f"dl_md_{doc_id}",
                help="Markdown (.md) olarak indir",
                type="tertiary",
            )
            if st.button(
                "",
                icon=":material/restart_alt:",
                key=f"reset_doc_{doc_id}",
                help="Konu ilerlemesini sıfırla",
                type="tertiary",
            ):
                service.reset_document(doc_id)
                st.session_state["active_topic_id"] = None
                st.session_state["inline_quiz"] = None
                st.session_state["inline_quiz_result"] = None
                st.session_state["general_quiz"] = None
                st.session_state["general_quiz_result"] = None
                st.toast("İlerleme sıfırlandı!", icon=":material/restart_alt:")
                st.rerun()

        needs_cnt = stats.get("needs_focus_count", 0)
        meta_bits = [
            f"{total_pages} sayfa",
            f"{doc.get('word_count', 0):,} kelime",
            f"{stats.get('mastered_count', 0)}/{stats.get('topic_count', 0)} konu pekiştirildi",
        ]
        if needs_cnt:
            meta_bits.append(f"{needs_cnt} eksik konu")
        st.caption("  ·  ".join(meta_bits))

        if selected_mode == "PDF":
            _render_pdf_pane(service, doc, total_pages, pdf_path, allow_ask_button=True, viewer_height=660)
        elif selected_mode == "Konular":
            with st.container(height=690, border=False):
                render_study_view(service, doc)
        else:
            with st.container(height=690, border=False):
                render_progress_view(service, doc)

    with right_col:
        _render_chat_pane(service, doc, total_pages)
