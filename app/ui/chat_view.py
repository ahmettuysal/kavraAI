"""Doküman ve konu bazlı AI Sohbet (Soru Sor + Adım Adım Çözüm + Doğrudan SS Atma) görünümü."""

from pathlib import Path
from typing import List, Tuple

import streamlit as st

from app.ai_service import AIServiceError
from app.services import KavraService


def render_chat_view(service: KavraService, doc: dict) -> None:
    topics = doc.get("topics") or []
    topic_options = [None] + [t["id"] for t in topics]
    topic_labels = {None: "📚 Tüm Doküman"}
    for t in topics:
        topic_labels[t["id"]] = f"{t['order_index']}. {t['title']}"

    default_topic = st.session_state.get("chat_topic_id")
    if default_topic not in topic_options:
        default_topic = st.session_state.get("active_topic_id")
        if default_topic not in topic_options:
            default_topic = None

    h1, h2, h3 = st.columns([2, 1.5, 0.8])
    with h1:
        st.subheader("💬 AI Ders Koçu")
        st.caption(
            "Anlamadığın kavramı sor, kaynaktaki soruyu adım adım çözdür veya doğrudan ekran görüntüsü (SS) yapıştır / ekle."
        )
    with h2:
        selected_topic_id = st.selectbox(
            "Konu Bağlamı",
            options=topic_options,
            index=topic_options.index(default_topic),
            format_func=lambda tid: topic_labels.get(tid, "📚 Tüm Doküman"),
            key=f"chat_topic_sel_{doc['id']}",
        )
        st.session_state["chat_topic_id"] = selected_topic_id
    with h3:
        st.write("")
        st.write("")
        if st.button("🗑 Temizle", key=f"clear_chat_{doc['id']}", width="stretch"):
            service.clear_chat(doc["id"])
            st.session_state["chat_followups"] = []
            st.rerun()

    # Dokümandaki görsel sayfalar hakkında bilgi / önizleme
    page_visuals = doc.get("page_visuals") or []
    if page_visuals:
        with st.expander(f"🖼️ Dokümandan okunan {len(page_visuals)} görsel sayfa (AI sohbet bunları otomatik görür)"):
            v_cols = st.columns(min(4, len(page_visuals)))
            for idx, v in enumerate(page_visuals[:8]):
                p = Path(v.get("path", ""))
                if p.exists():
                    with v_cols[idx % len(v_cols)]:
                        st.image(str(p), caption=f"Sayfa {v.get('page_number', idx + 1)}", width="stretch")

    # Hızlı başlangıç soruları
    starter_prompts = [
        ("🧮 Örneği adım adım çöz", "Kaynaktaki ilgili örneği/soruyu hiçbir adımı atlamadan en baştan sonuna kadar adım adım çözer misin?"),
        ("🌱 Çok sade anlat", "Bu konuyu hiç bilmeyen birine anlatır gibi çok sade özetler misin?"),
        ("⚠️ Karıştırılan noktalar", "Bu konuda öğrencilerin en çok karıştırdığı noktalar neler?"),
        ("💡 Örnek ver (Kolay→Zor)", "Bu konu için günlük hayattan Kolay, Orta ve Zor seviyede kısa örnekler verir misin?"),
    ]
    s_cols = st.columns(len(starter_prompts))
    pending_prompt = st.session_state.pop("_prefill_chat_prompt", None)
    for idx, (label, prompt_text) in enumerate(starter_prompts):
        with s_cols[idx]:
            if st.button(label, key=f"starter_{doc['id']}_{idx}", width="stretch"):
                pending_prompt = prompt_text

    # İsteğe bağlı özel tema / seviye örnek isteği (ana ders notu sayfasını sade tutmak için burada)
    with st.expander("💡 Özel Alan / Seviyeden Örnek İste (İstersen)", expanded=False):
        ec1, ec2, ec3 = st.columns([1.8, 1, 0.9])
        with ec1:
            ex_theme = st.text_input(
                "Hangi alandan örnek istersin?",
                placeholder="Örn: futbol, kahve dükkanı, oyun, günlük hayat",
                key=f"chat_ex_theme_{doc['id']}",
            )
        with ec2:
            ex_level = st.selectbox(
                "Seviye",
                options=["Kolay → Orta → Zor", "Kolay", "Orta", "Zor"],
                key=f"chat_ex_level_{doc['id']}",
            )
        with ec3:
            st.write("")
            st.write("")
            if st.button("✨ Örnek İste", key=f"chat_ex_btn_{doc['id']}", width="stretch"):
                chosen_theme = ex_theme.strip() or "günlük hayat"
                pending_prompt = (
                    f"Seçili konu için '{chosen_theme}' alanından {ex_level} seviyesinde "
                    "kısa, betimlemeli ve akılda kalıcı örnek(ler) verir misin?"
                )

    # Sohbet geçmişini göster (eklenen SS'ler dahil)
    messages = service.list_chat_messages(doc["id"])
    if not messages:
        st.info(
            "Merhaba! Aşağıdaki mesaj kutusuna sorunu yazabilir, **Ctrl+V** ile doğrudan ekran görüntüsü (SS) "
            "yapıştırabilir veya kutudaki **📎** simgesinden görsel ekleyerek adım adım çözüm isteyebilirsin."
        )
    else:
        for msg in messages:
            role = "user" if msg["role"] == "user" else "assistant"
            with st.chat_message(role):
                if msg.get("topic_title"):
                    st.caption(f"Konu: {msg['topic_title']}")
                if role == "assistant" and msg.get("in_document") is False:
                    st.warning("⚠️ Bu soru yüklenen dokümanda doğrudan yer almıyor.")
                img_paths = [Path(p) for p in (msg.get("image_paths") or []) if Path(p).exists()]
                if img_paths:
                    img_cols = st.columns(min(2, len(img_paths)))
                    for i, img_p in enumerate(img_paths):
                        with img_cols[i % len(img_cols)]:
                            st.image(str(img_p), width=360)
                st.markdown(msg["content"])
                if role == "assistant" and msg.get("citations"):
                    st.caption("📍 Kaynaklar: " + " • ".join(msg["citations"]))

    # Devam soruları
    followups = st.session_state.get("chat_followups") or []
    if followups:
        st.caption("Önerilen devam soruları:")
        f_cols = st.columns(len(followups))
        for idx, fq in enumerate(followups):
            with f_cols[idx]:
                if st.button(f"💬 {fq}", key=f"followup_{doc['id']}_{idx}", width="stretch"):
                    pending_prompt = fq

    # Doğrudan SS yapıştırma (Ctrl+V), sürükle-bırak ve 📎 ekleme destekli yerel sohbet kutusu
    submission = st.chat_input(
        "Sorunu yaz veya SS yapıştır (Ctrl+V) / 📎 ile görsel ekle...",
        accept_file="multiple",
        file_type=["png", "jpg", "jpeg", "webp"],
        key=f"chat_input_{doc['id']}",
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
            else "KavraAI yanıtlıyor..."
        )
        with st.spinner(spinner_msg):
            try:
                res = service.send_chat_message(
                    doc["id"],
                    message=final_question,
                    topic_id=selected_topic_id,
                    user_images=submitted_images or None,
                )
                st.session_state["chat_followups"] = res.get("follow_ups") or []
                st.rerun()
            except (ValueError, AIServiceError) as exc:
                st.error(str(exc))
