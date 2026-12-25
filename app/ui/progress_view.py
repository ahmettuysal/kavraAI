"""İlerleme takibi, genel tekrar testi ve eksik konulara odaklı adaptif sınav görünümü (saf Python)."""

from typing import Dict, Optional

import streamlit as st

from app.ai_service import AIServiceError
from app.services import KavraService

STATUS_LABELS = {
    "not_started": "Başlanmadı",
    "weak": "Eksik",
    "developing": "Gelişiyor",
    "mastered": "Testle Pekiştirildi ✓",
    "skipped": "Atlandı (Biliyorum) ⏭",
}


def render_progress_view(service: KavraService, doc: dict) -> None:
    stats = doc.get("stats") or {}

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Pekiştirilen", f"{stats.get('mastered_count', 0)}/{stats.get('topic_count', 0)}")
    m2.metric("Atlanan", stats.get("skipped_count", 0))
    m3.metric("Eksik Konu", stats.get("weak_count", 0))
    m4.metric("Gelişiyor", stats.get("developing_count", 0))
    m5.metric("Tamamlanan Test", stats.get("completed_quizzes", 0))

    with st.expander("📐 Konu Hakimiyeti Nasıl Hesaplanır?"):
        st.markdown(
            "- **İlk test:** Doğrudan o testteki doğru yanıt yüzdesi alınır.\n"
            "- **Tekrar testleri:** `%35 önceki hakimiyet + %65 son test başarısı` uygulanır. "
            "Son testte **%80 ve üzeri** başarı elde edersen güncel performansın doğrudan yansıtılır.\n"
            "- **Durum eşikleri:** `<%60` → **Eksik**, `%60–%79` → **Gelişiyor**, `%80+` → **Testle Pekiştirildi ✓**.\n"
            "- **Atlandı (`⏭`):** Konuyu önceden bildiğini belirterek geçtiğin konular `Pekiştirildi` sayısına eklenmez; ayrı takip edilir."
        )

    # Aktif genel/adaptif test varsa göster
    if st.session_state.get("general_quiz") is not None:
        _render_general_quiz_runner(service, doc)
        return

    if st.session_state.get("general_quiz_result") is not None:
        _render_general_quiz_result(service, doc)
        return

    # Öne çıkan Eksik Konularım Bölümü
    weak_list = sorted(
        [t for t in (doc.get("topics") or []) if t.get("status") in ("weak", "developing")],
        key=lambda item: item.get("mastery_score", 0.0),
    )
    if weak_list:
        with st.container(border=True):
            st.markdown(f"#### ⚠️ Eksik Konularım ({len(weak_list)}) — Bunların Üzerinde Duralım!")
            st.caption("Testlerde en düşük hakimiyet gösterdiğiniz konular öncelik sırasıyla aşağıdadır.")
            for wt in weak_list:
                wc1, wc2, wc3 = st.columns([2.6, 1.1, 1.2])
                badge = "🔴 Eksik" if wt["status"] == "weak" else "🟡 Gelişiyor"
                with wc1:
                    st.markdown(
                        f"**{badge} • {wt['order_index']}. {wt['title']}** — "
                        f"Hakimiyet: **%{round(wt['mastery_score'])}** ({wt['correct_count']}/{wt['attempts']} doğru)"
                    )
                with wc2:
                    if st.button("📖 Konuyu Aç", key=f"prog_miss_go_{wt['id']}", width="stretch"):
                        st.session_state["active_topic_id"] = wt["id"]
                        st.session_state["_pending_ws_tab"] = "📚 Konu Anlatımı & Sorular"
                        st.rerun()
                with wc3:
                    if st.button("🧠 Sade Anlat", key=f"prog_miss_re_{wt['id']}", width="stretch"):
                        with st.spinner("Mikro ders hazırlanıyor..."):
                            try:
                                service.reexplain_topic(wt["id"], force=False)
                                st.session_state["active_topic_id"] = wt["id"]
                                st.session_state["_pending_ws_tab"] = "📚 Konu Anlatımı & Sorular"
                                st.rerun()
                            except (ValueError, AIServiceError) as exc:
                                st.error(str(exc))

    # Genel & Eksik Konu Testi Başlatıcı
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("#### 📝 Genel Tekrar Testi")
            st.caption("Dokümandaki tüm konulardan dengeli genel kontrol testi.")
            gen_count = st.selectbox("Soru Sayısı", [4, 5, 7], index=1, key="gen_quiz_count")
            if st.button("Genel Testi Başlat", type="primary", key="btn_start_gen_quiz", width="stretch"):
                with st.spinner("Genel mini test hazırlanıyor..."):
                    try:
                        quiz = service.create_quiz(doc["id"], mode="general", question_count=gen_count)
                        st.session_state["general_quiz"] = quiz
                        st.session_state["general_quiz_result"] = None
                        st.rerun()
                    except (ValueError, AIServiceError) as exc:
                        st.error(str(exc))

    with c2:
        with st.container(border=True):
            st.markdown("#### 🎯 Eksik Konulara Odaklı Adaptif Test")
            needs = stats.get("needs_focus_count", 0)
            st.caption(
                f"Şu an odaklanman gereken {needs} konu var."
                if needs > 0
                else "Zayıf veya en az çalışılan konularına yoğunlaşır."
            )
            adapt_count = st.selectbox("Soru Sayısı", [3, 4, 6], index=1, key="adapt_quiz_count")
            if st.button("Odak Testini Başlat", type="primary", key="btn_start_adapt_quiz", width="stretch"):
                with st.spinner("Eksik konularına özel test hazırlanıyor..."):
                    try:
                        quiz = service.create_quiz(doc["id"], mode="adaptive_focus", question_count=adapt_count)
                        st.session_state["general_quiz"] = quiz
                        st.session_state["general_quiz_result"] = None
                        st.rerun()
                    except (ValueError, AIServiceError) as exc:
                        st.error(str(exc))

    # Konu Bazlı Hakimiyet Tablosu
    with st.container(border=True):
        st.markdown("#### 🗺️ Konu Bazlı Hakimiyet Durumu")
        for t in doc.get("topics") or []:
            row_c1, row_c2, row_c3 = st.columns([2, 1.5, 0.8])
            with row_c1:
                st.markdown(
                    f"**{t['order_index']}. {t['title']}**  `{STATUS_LABELS.get(t['status'], t['status'])}`"
                )
                st.caption(
                    f"{t['correct_count']}/{t['attempts']} doğru"
                    if t["attempts"] > 0
                    else "Henüz test edilmedi"
                )
            with row_c2:
                pct = min(100, max(0, int(round(t["mastery_score"]))))
                st.progress(pct / 100.0, text=f"Hakimiyet %{pct}")
            with row_c3:
                if st.button("📖 Git", key=f"radar_go_{t['id']}", width="stretch"):
                    st.session_state["active_topic_id"] = t["id"]
                    st.session_state["_pending_ws_tab"] = "📚 Konu Anlatımı & Sorular"
                    st.rerun()

    # Test Geçmişi
    completed = [q for q in (doc.get("quizzes") or []) if q["status"] == "completed"]
    with st.container(border=True):
        st.markdown("#### 🕒 Mini Test Geçmişi")
        if not completed:
            st.caption("Henüz tamamlanmış mini test yok.")
        else:
            mode_names = {
                "general": "Genel Test",
                "adaptive_focus": "Adaptif Odak Testi",
                "topic_single": "Konu Pekiştirme Testi",
            }
            for q in completed:
                st.markdown(
                    f"- **{mode_names.get(q['mode'], q['mode'])}** — "
                    f"**%{round(q['score_percent'] or 0)}** ({q['correct_questions']}/{q['total_questions']} doğru)"
                )


def _render_general_quiz_runner(service: KavraService, doc: dict) -> None:
    quiz = st.session_state["general_quiz"]
    questions = quiz.get("questions") or []
    title = "🎯 Adaptif Odak Testi" if quiz["mode"] == "adaptive_focus" else "📝 Genel Tekrar Testi"

    with st.container(border=True):
        c1, c2 = st.columns([3, 1])
        with c1:
            st.subheader(title)
        with c2:
            if st.button("← Vazgeç", key="cancel_gen_quiz", width="stretch"):
                st.session_state["general_quiz"] = None
                st.rerun()

        with st.form(key=f"gen_quiz_form_{quiz['id']}"):
            answers: Dict[str, Optional[int]] = {}
            for idx, q in enumerate(questions):
                bloom_tag = f"  •  Bloom: {q['bloom_level']}" if q.get("bloom_level") else ""
                ref_tag = f"  •  📍 {q['source_ref']}" if q.get("source_ref") else ""
                st.caption(f"Konu: {q.get('topic_title', '')}{bloom_tag}{ref_tag}")
                st.markdown(f"**Soru {idx + 1} / {len(questions)}:** {q['question']}")
                options = q["options"]
                choice = st.radio(
                    f"Genel Soru {idx + 1}",
                    options=list(range(len(options))),
                    format_func=lambda i, opts=options: f"{['A', 'B', 'C', 'D'][i]}) {opts[i]}",
                    index=None,
                    label_visibility="collapsed",
                    key=f"gq_{quiz['id']}_{q['id']}",
                )
                answers[str(q["id"])] = choice
                st.divider()

            submitted = st.form_submit_button("✅ Testi Bitir ve Analiz Et", type="primary")
            if submitted:
                missing = [k for k, v in answers.items() if v is None]
                if missing:
                    st.warning(f"Lütfen tüm soruları yanıtla ({len(missing)} boş soru var).")
                else:
                    with st.spinner("Cevapların analiz ediliyor..."):
                        result = service.submit_quiz(
                            quiz["id"],
                            {k: int(v) for k, v in answers.items() if v is not None},
                        )
                        st.session_state["general_quiz"] = None
                        st.session_state["general_quiz_result"] = result
                        st.rerun()


def _render_general_quiz_result(service: KavraService, doc: dict) -> None:
    res = st.session_state["general_quiz_result"]
    pct = round(res["score_percent"])

    with st.container(border=True):
        c1, c2 = st.columns([3, 1])
        with c1:
            st.subheader(f"Sonuç: %{pct} ({res['correct_questions']}/{res['total_questions']} Doğru)")
            st.write(res.get("ai_feedback", ""))
        with c2:
            if st.button("← İlerlemeye Dön", key="close_gen_res", width="stretch"):
                st.session_state["general_quiz_result"] = None
                st.rerun()

        weak_topics = res.get("weak_topics") or []
        if weak_topics:
            st.warning("**🎯 Odaklanman Gereken Konular:**")
            for wt in weak_topics:
                wc1, wc2 = st.columns([3, 1])
                with wc1:
                    st.markdown(f"- **{wt['title']}** (Hakimiyet: %{round(wt['mastery_score'])})")
                with wc2:
                    if st.button("📖 Konuya Git", key=f"jump_wt_{wt['id']}", width="stretch"):
                        st.session_state["active_topic_id"] = wt["id"]
                        st.session_state["general_quiz_result"] = None
                        st.session_state["_pending_ws_tab"] = "📚 Konu Anlatımı & Sorular"
                        st.rerun()
            if st.button("🎯 Eksik Konulara Özel Yeni Mini Test Başlat", type="primary", key="retry_adapt_from_res"):
                with st.spinner("Odak testi hazırlanıyor..."):
                    quiz = service.create_quiz(doc["id"], mode="adaptive_focus", question_count=4)
                    st.session_state["general_quiz"] = quiz
                    st.session_state["general_quiz_result"] = None
                    st.rerun()
        else:
            st.success("🎉 Tebrikler! Bu testteki tüm konularda yüksek hakimiyet gösterdin.")

        st.divider()
        letters = ["A", "B", "C", "D"]
        for idx, qr in enumerate(res.get("question_results") or []):
            badge = "✅ Doğru" if qr["is_correct"] else "❌ Yanlış"
            with st.container(border=True):
                st.markdown(f"**{badge} • Soru {idx + 1}** ({qr.get('topic_title', '')})")
                st.write(qr["question"])
                sel = qr["selected_index"]
                cor = qr["correct_index"]
                opts = qr["options"]
                st.caption(f"Cevabın: {letters[sel]}) {opts[sel]}")
                if not qr["is_correct"]:
                    st.markdown(f"**Doğru cevap:** {letters[cor]}) {opts[cor]}")
                st.info(f"💡 {qr.get('explanation', '')}")
