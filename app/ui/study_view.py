"""Tek sayfada tüm konuların açık anlatımı, anahtar kavramları ve Kolay→Orta→Zor çözümlü soruları."""

from typing import Any, Dict, List, Optional

import streamlit as st

from app.ai_service import AIServiceError
from app.services import KavraService
from app.ui.visual_questions_view import (
    LEVEL_ORDER,
    match_unshown_page_visuals_to_topic,
    match_visual_questions_to_topic,
    render_pdf_slide_visuals,
    render_question_card,
)

STATUS_LABELS = {
    "not_started": "Başlanmadı",
    "weak": "Eksik",
    "developing": "Gelişiyor",
    "mastered": "Pekiştirildi",
    "skipped": "Atlandı",
}

LEVEL_DOTS = {"Kolay": "🟢", "Orta": "🟡", "Zor": "🔴"}
_FALLBACK_LEVELS = ("Kolay", "Orta", "Zor")


def _sort_by_level(items: List[Dict[str, Any]], key_name: str = "level") -> List[Dict[str, Any]]:
    cleaned = []
    for idx, item in enumerate(items or []):
        lvl = str(item.get(key_name, "")).strip().capitalize()
        if lvl not in LEVEL_ORDER:
            lvl = _FALLBACK_LEVELS[min(idx, 2)]
        cleaned.append({**item, key_name: lvl})
    cleaned.sort(key=lambda obj: LEVEL_ORDER.get(obj[key_name], 1))
    return cleaned


def _render_reexplanation(reexp: Dict[str, Any]) -> None:
    st.markdown("##### Daha Basit Anlatım")
    st.write(reexp.get("explanation", ""))

    col1, col2 = st.columns(2)
    with col1:
        if reexp.get("fresh_analogy"):
            st.info(f"**Yeni Benzetme:** {reexp['fresh_analogy']}")
    with col2:
        mistakes = reexp.get("common_mistakes") or []
        if mistakes:
            st.warning("**Sık Yapılan Hatalar:**\n" + "\n".join(f"- {m}" for m in mistakes))

    if reexp.get("memory_tip"):
        st.caption(f"**Akılda Tutma Kuralı:** {reexp['memory_tip']}")

    for idx, mc in enumerate(reexp.get("micro_checks") or []):
        st.markdown(f"**Hızlı Kontrol {idx + 1}:** {mc.get('question', '')}")
        with st.expander("Cevabı göster", expanded=False):
            st.write(mc.get("answer", ""))


def _render_missing_topics_strip(service: KavraService, doc: dict, topics: List[Dict[str, Any]]) -> None:
    """Eksik / gelişmekte olan konular varsa sade ve açık olarak üstte gösterir."""
    missing_topics = sorted(
        [t for t in topics if t.get("status") in ("weak", "developing")],
        key=lambda item: item.get("mastery_score", 0.0),
    )
    if not missing_topics:
        return

    with st.container(border=True):
        h1, h2 = st.columns([3.0, 1.3])
        with h1:
            st.markdown(f"**⚠️ Eksik Konularınız ({len(missing_topics)}) — Bunların üzerinde duralım**")
        with h2:
            if st.button(
                "Eksik Konular Testi",
                type="primary",
                key=f"banner_adapt_quiz_{doc['id']}",
                width="stretch",
            ):
                with st.spinner("Eksik konularına özel mini test hazırlanıyor..."):
                    try:
                        quiz = service.create_quiz(doc["id"], mode="adaptive_focus", question_count=4)
                        st.session_state["general_quiz"] = quiz
                        st.session_state["general_quiz_result"] = None
                        st.session_state["_pending_ws_tab"] = "📊 İlerleme & Eksik Konular"
                        st.rerun()
                    except (ValueError, AIServiceError) as exc:
                        st.error(str(exc))

        for mt in missing_topics:
            dot = "🔴" if mt["status"] == "weak" else "🟡"
            c1, c2 = st.columns([3.4, 1.1])
            with c1:
                st.markdown(
                    f"{dot} **{mt['order_index']}. {mt['title']}** — "
                    f"%{round(mt['mastery_score'])} ({mt['correct_count']}/{mt['attempts']} doğru)"
                )
            with c2:
                if st.button("Sade Anlat", key=f"miss_reexp_{mt['id']}", width="stretch"):
                    with st.spinner("Mikro ders hazırlanıyor..."):
                        try:
                            service.reexplain_topic(mt["id"], force=False)
                            st.rerun()
                        except (ValueError, AIServiceError) as exc:
                            st.error(str(exc))


def _render_topic_questions(doc: dict, topic: Dict[str, Any]) -> None:
    """Her konunun Kolay→Orta→Zor sorularını ve çözümlerini doğrudan görünür biçimde gösterir."""
    rqs = _sort_by_level(topic.get("reinforcement_questions") or [], key_name="level")
    if not rqs:
        return

    st.markdown("##### Konu Soruları (Kolay → Orta → Zor)")
    for idx, rq in enumerate(rqs):
        dot = LEVEL_DOTS.get(rq["level"], "•")
        st.markdown(f"{dot} **[{rq['level']}]** {rq.get('question', '')}")
        if rq.get("hint"):
            st.caption(f"İpucu: {rq['hint']}")
        if rq.get("answer"):
            st.markdown(f"**Çözüm:** {rq['answer']}")
        if idx < len(rqs) - 1:
            st.write("")


def _render_single_topic_section(
    service: KavraService,
    doc: dict,
    topic: Dict[str, Any],
    all_topics: List[Dict[str, Any]],
) -> None:
    is_mastered = topic["status"] == "mastered"
    ref_part = f" · {topic['source_ref']}" if topic.get("source_ref") else ""
    status_part = (
        f" · {STATUS_LABELS.get(topic['status'], topic['status'])} (%{round(topic['mastery_score'])})"
        if topic["attempts"] > 0
        else ""
    )

    st.markdown(f"### {topic['order_index']}. {topic['title']}")
    st.caption(f"{topic['difficulty']}{ref_part}{status_part}")

    if topic["attempts"] > 0 and not is_mastered:
        st.warning(
            f"Bu konu eksik kaldı (%{round(topic['mastery_score'])}). "
            "Anlatımı ve soruları inceleyip mini testi tekrar çözebilirsin."
        )

    # Önce varsa örnek sorunun görseli (ve açık açıklaması), ardından konu anlatımı
    topic_src_vqs, _ = match_visual_questions_to_topic(doc, topic, all_topics)
    shown_pages = {
        int(q["page_number"])
        for q in topic_src_vqs
        if q.get("page_number") is not None
    }
    topic_slides = match_unshown_page_visuals_to_topic(doc, topic, shown_pages)
    if topic_slides:
        render_pdf_slide_visuals(doc, topic_slides, key_prefix=f"study_slide_{topic['id']}")

    # Baştan sona konu anlatımı (örnek soru görselinden sonra başlar)
    summary_text = topic.get("simple_summary") or ""
    st.markdown(summary_text)

    # Benzetme (doğrudan açık)
    if topic.get("analogy"):
        st.info(f"**Benzetme:** {topic['analogy']}")

    # Anahtar Kavramlar (tıklamadan doğrudan açık!)
    concepts = topic.get("key_concepts") or []
    if concepts:
        st.markdown("##### Anahtar Kavramlar")
        c_cols = st.columns(min(2, len(concepts)))
        for idx, concept in enumerate(concepts):
            with c_cols[idx % len(c_cols)]:
                st.markdown(f"- **{concept.get('term', '')}:** {concept.get('simple_definition', '')}")

    # Kısa Örnekler (doğrudan açık, kompakt tek satır)
    sorted_examples = _sort_by_level(topic.get("examples") or [], key_name="level")
    if sorted_examples:
        st.markdown("##### Kısa Örnekler (Kolay → Orta → Zor)")
        for ex in sorted_examples:
            dot = LEVEL_DOTS.get(ex["level"], "•")
            short_line = ex.get("scenario") or (ex.get("step_by_step") or [""])[0]
            st.markdown(f"- {dot} **[{ex['level']}] {ex.get('title', 'Örnek')}:** {short_line}")

    if topic_src_vqs:
        st.markdown("##### PDF Görselli Sorular")
        for idx, vq in enumerate(topic_src_vqs):
            render_question_card(doc, vq, idx, key_prefix=f"study_src_{topic['id']}")

    # Konuyla ilgili Kolay → Orta → Zor sorular ve çözümleri (doğrudan görünür)
    _render_topic_questions(doc, topic)

    # Daha Basit Anlat varsa doğrudan açık göster
    if topic.get("simplified_reexplanation"):
        _render_reexplanation(topic["simplified_reexplanation"])

    # Sade konu eylem çubuğu (4 küçük düğme, konu geçişi yok!)
    b1, b2, b3, b4 = st.columns(4)
    with b1:
        if st.button("Anlatımı Genişlet", key=f"btn_expand_{topic['id']}", width="stretch"):
            with st.spinner("Konu baştan sona detaylandırılıyor..."):
                try:
                    service.expand_topic_lesson(topic["id"])
                    st.toast("Konu anlatımı güncellendi!", icon="📖")
                    st.rerun()
                except (ValueError, AIServiceError) as exc:
                    st.error(str(exc))
    with b2:
        reexp_lbl = "Tekrar Sade Anlat" if topic.get("simplified_reexplanation") else "Daha Basit Anlat"
        if st.button(reexp_lbl, key=f"btn_reexp_{topic['id']}", width="stretch"):
            with st.spinner("Daha basit anlatım hazırlanıyor..."):
                try:
                    service.reexplain_topic(topic["id"], force=bool(topic.get("simplified_reexplanation")))
                    st.rerun()
                except (ValueError, AIServiceError) as exc:
                    st.error(str(exc))
    with b3:
        quiz_lbl = "Tekrar Test Et" if is_mastered else "Konu Mini Testi"
        if st.button(quiz_lbl, key=f"btn_quiz_{topic['id']}", width="stretch"):
            with st.spinner("Mini test hazırlanıyor..."):
                try:
                    quiz = service.create_quiz(
                        doc["id"],
                        mode="topic_single",
                        question_count=3,
                        topic_id=topic["id"],
                    )
                    st.session_state["active_topic_id"] = topic["id"]
                    st.session_state["inline_quiz"] = quiz
                    st.session_state["inline_quiz_result"] = None
                    st.rerun()
                except (ValueError, AIServiceError) as exc:
                    st.error(str(exc))
    with b4:
        if st.button("AI'ya Sor", key=f"btn_ask_ai_{topic['id']}", width="stretch"):
            st.session_state["chat_topic_id"] = topic["id"]
            st.session_state["_prefill_chat_prompt"] = (
                f"'{topic['title']}' konusu hakkında bana ek örnek ve detaylı açıklama verir misin?"
            )
            st.session_state["_pending_ws_tab"] = "💬 AI Sohbet"
            st.rerun()


def render_study_view(service: KavraService, doc: dict) -> None:
    for warn in doc.get("parser_warnings") or []:
        st.warning(warn)

    topics = doc.get("topics") or []
    if not topics:
        st.info("Bu dokümanda konu bulunamadı.")
        return

    # Satır içi konu mini testi açıksa onu göster
    inline_quiz = st.session_state.get("inline_quiz")
    inline_result = st.session_state.get("inline_quiz_result")
    if inline_quiz is not None or inline_result is not None:
        target_tid = st.session_state.get("active_topic_id")
        if inline_quiz and inline_quiz.get("target_topic_ids"):
            target_tid = inline_quiz["target_topic_ids"][0]
        active_topic = next((t for t in topics if t["id"] == target_tid), topics[0])
        if inline_quiz is not None:
            _render_inline_quiz_runner(service, doc, active_topic)
        else:
            _render_inline_quiz_result(service, doc, active_topic)
        return

    # 1. Eksik konular (varsa en üstte sade ve açık)
    _render_missing_topics_strip(service, doc, topics)

    # 2. Genel Bakış & Temel Çıkarımlar (tıklamadan doğrudan açık!)
    if doc.get("overview_simple"):
        st.markdown("#### Genel Bakış")
        st.write(doc["overview_simple"])
    if doc.get("big_picture_analogy"):
        st.info(f"**Büyük Resim:** {doc['big_picture_analogy']}")

    roadmap = doc.get("study_roadmap") or []
    takeaways = doc.get("key_takeaways") or []
    if roadmap or takeaways:
        c_left, c_right = st.columns(2)
        with c_left:
            if roadmap:
                st.markdown("**Çalışma Sırası**")
                for step in roadmap:
                    st.markdown(f"- {step}")
        with c_right:
            if takeaways:
                st.markdown("**Temel Çıkarımlar**")
                for item in takeaways:
                    st.markdown(f"- {item}")

    # 3. Bütün Konular Tek Sayfada Sırayla (konu geçişi yok!)
    for topic in topics:
        st.divider()
        _render_single_topic_section(service, doc, topic, topics)

    # 4. Tüm Dokümanın Kolay → Orta → Zor Görselli Pratik Soruları (aynı sayfada!)
    st.divider()
    all_vq = doc.get("visual_questions") or []
    generated_vqs = sorted(
        [q for q in all_vq if q.get("is_generated")],
        key=lambda item: LEVEL_ORDER.get(str(item.get("difficulty", "Orta")).strip().capitalize(), 1),
    )

    vh1, vh2 = st.columns([3.0, 1.3])
    with vh1:
        st.markdown("### Pratik Sorular (Kolay → Orta → Zor)")
        st.caption("Konularla ilgili görselli pratik sorular. Çözümleri istediğin zaman açabilirsin.")
    with vh2:
        gen_btn_lbl = "Soruları Yenile" if all_vq else "Soruları Hazırla"
        if st.button(gen_btn_lbl, type="primary", key=f"btn_gen_vq_all_{doc['id']}", width="stretch"):
            with st.spinner("PDF'teki konulara göre Kolay→Orta→Zor görselli ve detaylı çözümlü sorular hazırlanıyor..."):
                try:
                    generated = service.generate_visual_questions(doc["id"], force=True)
                    if generated:
                        st.toast(f"{len(generated)} görselli soru hazırlandı!", icon="✅")
                    else:
                        st.info("Bu dokümanda görselli soru üretilebilecek örnek tespit edilmedi.")
                    st.rerun()
                except (ValueError, AIServiceError) as exc:
                    st.error(str(exc))

    if generated_vqs:
        lvl_filter = st.radio(
            "Zorluk Filtresi",
            options=["Tümü", "Kolay", "Orta", "Zor"],
            horizontal=True,
            label_visibility="collapsed",
            key=f"all_vq_filter_{doc['id']}",
        )
        visible_gen = (
            generated_vqs
            if lvl_filter == "Tümü"
            else [q for q in generated_vqs if str(q.get("difficulty", "")).strip().capitalize() == lvl_filter]
        )
        if not visible_gen:
            st.caption("Bu seviyede pratik soru yok.")
        else:
            for idx, vq in enumerate(visible_gen):
                render_question_card(doc, vq, idx, key_prefix=f"all_gen_{doc['id']}")
    elif not all_vq:
        st.caption("Yukarıdaki **Soruları Hazırla** düğmesiyle kolaydan zora görselli pratik soruları üretebilirsin.")


def _render_inline_quiz_runner(
    service: KavraService,
    doc: dict,
    topic: dict,
) -> None:
    quiz = st.session_state["inline_quiz"]
    questions = quiz.get("questions") or []

    c1, c2 = st.columns([3.2, 1])
    with c1:
        st.subheader(f"Mini Test: {topic['title']}")
        st.caption("Hedef: %80+ ile bu konuyu pekiştirmek.")
    with c2:
        if st.button("← Geri Dön", key="cancel_inline_quiz", width="stretch"):
            st.session_state["inline_quiz"] = None
            st.rerun()

    with st.form(key=f"inline_quiz_form_{quiz['id']}"):
        answers: Dict[str, Optional[int]] = {}
        for idx, q in enumerate(questions):
            meta = [b for b in [q.get("bloom_level"), q.get("source_ref")] if b]
            st.caption(f"Soru {idx + 1}/{len(questions)}" + (f" · {' · '.join(meta)}" if meta else ""))
            st.markdown(f"**{q['question']}**")
            options = q["options"]
            choice = st.radio(
                f"Soru {idx + 1}",
                options=list(range(len(options))),
                format_func=lambda i, opts=options: f"{['A', 'B', 'C', 'D'][i]}) {opts[i]}",
                index=None,
                label_visibility="collapsed",
                key=f"iq_{quiz['id']}_{q['id']}",
            )
            answers[str(q["id"])] = choice
            st.divider()

        submitted = st.form_submit_button("Testi Tamamla", type="primary")
        if submitted:
            missing = [k for k, v in answers.items() if v is None]
            if missing:
                st.warning(f"Lütfen tüm soruları yanıtla ({len(missing)} boş soru var).")
            else:
                with st.spinner("Cevapların değerlendiriliyor..."):
                    result = service.submit_quiz(
                        quiz["id"],
                        {k: int(v) for k, v in answers.items() if v is not None},
                    )
                    st.session_state["inline_quiz"] = None
                    st.session_state["inline_quiz_result"] = result
                    st.rerun()


def _render_inline_quiz_result(
    service: KavraService,
    doc: dict,
    topic: dict,
) -> None:
    res = st.session_state["inline_quiz_result"]
    pct = round(res["score_percent"])
    all_topics = res.get("all_topics", [])
    updated_topic = next((t for t in all_topics if t["id"] == topic["id"]), topic)
    missed_results = [qr for qr in (res.get("question_results") or []) if not qr["is_correct"]]
    all_weak = sorted(
        [t for t in all_topics if t.get("status") in ("weak", "developing")],
        key=lambda item: item.get("mastery_score", 0.0),
    )

    st.subheader(f"Test Sonucu: %{pct} ({res['correct_questions']}/{res['total_questions']} Doğru)")
    st.write(res.get("ai_feedback", ""))

    if updated_topic["status"] == "mastered":
        st.success(f"'{updated_topic['title']}' konusu pekiştirildi (%{round(updated_topic['mastery_score'])}).")
        if st.button("← Konu Anlatımına Dön", type="primary", key="res_back_mastered"):
            st.session_state["inline_quiz_result"] = None
            st.rerun()
    else:
        st.error(
            f"**Eksik Konularınız Tespit Edildi:** **{updated_topic['title']}** — "
            f"Hakimiyet %{round(updated_topic['mastery_score'])}. Önce bu konuların üzerinde duralım."
        )
        if missed_results:
            st.markdown("##### Eksik Kalan Noktalar")
            for mr in missed_results:
                src = f" ({mr['source_ref']})" if mr.get("source_ref") else ""
                st.markdown(f"- **{mr.get('topic_title', topic['title'])}{src}:** {mr.get('explanation', mr['question'])}")
        if all_weak:
            st.markdown("##### Üzerinde Durmanız Gereken Eksik Konular")
            for wt in all_weak:
                dot = "🔴" if wt["status"] == "weak" else "🟡"
                st.markdown(f"- {dot} **{wt['order_index']}. {wt['title']}** — %{round(wt['mastery_score'])}")

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            if st.button("Daha Basit Anlat", type="primary", key="res_reexp", width="stretch"):
                with st.spinner("Mikro ders hazırlanıyor..."):
                    service.reexplain_topic(topic["id"], force=False)
                    st.session_state["inline_quiz_result"] = None
                    st.rerun()
        with c2:
            if st.button("Tekrar Test Et", key="res_retry", width="stretch"):
                with st.spinner("Yeni sorular hazırlanıyor..."):
                    quiz = service.create_quiz(
                        doc["id"], mode="topic_single", question_count=3, topic_id=topic["id"]
                    )
                    st.session_state["inline_quiz"] = quiz
                    st.session_state["inline_quiz_result"] = None
                    st.rerun()
        with c3:
            if st.button("AI'ya Sor", key="res_chat", width="stretch"):
                st.session_state["chat_topic_id"] = topic["id"]
                st.session_state["inline_quiz_result"] = None
                st.session_state["_pending_ws_tab"] = "💬 AI Sohbet"
                st.rerun()
        with c4:
            if st.button("← Geri Dön", key="res_back_weak", width="stretch"):
                st.session_state["inline_quiz_result"] = None
                st.rerun()

    st.divider()
    st.markdown("##### Soru İncelemesi")
    letters = ["A", "B", "C", "D"]
    for idx, qr in enumerate(res.get("question_results") or []):
        badge = "✅ Doğru" if qr["is_correct"] else "❌ Yanlış"
        meta_bits = [b for b in [qr.get("bloom_level"), qr.get("source_ref")] if b]
        meta_str = f" · {' · '.join(meta_bits)}" if meta_bits else ""
        with st.expander(f"{badge} · Soru {idx + 1}{meta_str}: {qr['question']}", expanded=not qr["is_correct"]):
            sel = qr["selected_index"]
            cor = qr["correct_index"]
            opts = qr["options"]
            st.caption(f"Senin cevabın: {letters[sel]}) {opts[sel]}")
            if not qr["is_correct"]:
                st.markdown(f"**Doğru cevap:** {letters[cor]}) {opts[cor]}")
            st.write(qr.get("explanation", ""))
