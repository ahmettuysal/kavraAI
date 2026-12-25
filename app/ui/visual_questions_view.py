"""PDF görselli/çözümlü sorular ve konu içi kompakt görsel bileşen/eşleştirme yardımcıları."""

import re
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import streamlit as st

LEVEL_ORDER = {"Kolay": 0, "Orta": 1, "Zor": 2}
LEVEL_LABELS = {"Kolay": "Kolay", "Orta": "Orta", "Zor": "Zor"}
LEVEL_DOTS = {"Kolay": "🟢", "Orta": "🟡", "Zor": "🔴"}

_STOPWORDS = {
    "ve", "veya", "ile", "bir", "bu", "için", "gibi", "daha", "çok", "sayfa",
    "bölüm", "konu", "örnek", "soru", "çözüm", "görsel", "şekil", "pdf",
}

_VISUAL_CONTENT_TERMS = (
    "örnek", "ornek", "diyagram", "şekil", "sekil", "şema", "sema", "ağaç", "tree",
    "grafik", "tablo", "akış", "akis", "dizi", "partition", "bölümleme", "pivot",
    "ağ", "nöron", "forward", "backward", "soru", "çözüm", "hesap", "adım", "matris",
)


def parse_page_numbers(ref: str) -> Set[int]:
    """'Sayfa 1-3', 'Sayfa 1–3', 'Sayfa 5, 7' gibi ifadelerden sayfa numaralarını çıkarır."""
    text = (ref or "").lower()
    pages: Set[int] = set()
    for m in re.finditer(r"(\d+)\s*[-–]\s*(\d+)", text):
        a, b = int(m.group(1)), int(m.group(2))
        if 1 <= a <= 500 and 1 <= b <= 500 and abs(b - a) <= 100:
            pages.update(range(min(a, b), max(a, b) + 1))
    for m in re.finditer(r"(?:sayfa|page|s\.)\s*([0-9,\s–-]+)", text):
        for num in re.findall(r"\d+", m.group(1)):
            val = int(num)
            if 1 <= val <= 500:
                pages.add(val)
    return pages


def is_meaningful_slide_visual(visual: Dict[str, Any]) -> bool:
    """Boş/şablon metin slaytlarını eleyip yalnızca gerçek diyagram/örnek içeren sayfaları geçirir."""
    desc = str(visual.get("description") or "").strip().lower()
    if not desc or len(desc) < 25:
        return False
    return any(term in desc for term in _VISUAL_CONTENT_TERMS)


def _token_set(text: str) -> Set[str]:
    return {
        w.lower()
        for w in re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü0-9]{3,}", text or "")
        if w.lower() not in _STOPWORDS
    }


def _assign_question_to_topic_id(
    q: Dict[str, Any],
    all_topics: List[Dict[str, Any]],
) -> int:
    if not all_topics:
        return -1

    q_topic = str(q.get("topic_title") or "").strip().lower()
    if q_topic:
        for t in all_topics:
            tt = str(t.get("title") or "").strip().lower()
            if tt == q_topic or (len(q_topic) >= 5 and (q_topic in tt or tt in q_topic)):
                return t["id"]

    q_pages: Set[int] = set()
    pno = q.get("page_number")
    if pno is not None:
        try:
            q_pages.add(int(pno))
        except (TypeError, ValueError):
            pass
    q_pages |= parse_page_numbers(str(q.get("source_ref") or ""))
    if q_pages:
        best_overlap = 0
        best_tid = -1
        for t in all_topics:
            t_pages = parse_page_numbers(str(t.get("source_ref") or ""))
            overlap = len(q_pages & t_pages)
            if overlap > best_overlap:
                best_overlap = overlap
                best_tid = t["id"]
        if best_tid != -1:
            return best_tid

    q_tokens = _token_set(f"{q.get('title', '')} {q.get('problem_statement', '')} {q.get('source_ref', '')}")
    if q_tokens:
        best_hits = 0
        best_tid = -1
        for t in all_topics:
            concept_blob = " ".join(c.get("term", "") for c in (t.get("key_concepts") or []))
            t_tokens = _token_set(f"{t.get('title', '')} {concept_blob}")
            hits = len(q_tokens & t_tokens)
            if hits > best_hits:
                best_hits = hits
                best_tid = t["id"]
        if best_hits >= 2 and best_tid != -1:
            return best_tid

    return all_topics[-1]["id"]


def match_visual_questions_to_topic(
    doc: dict,
    topic: Dict[str, Any],
    all_topics: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Aktif konuya ait (PDF kaynak görselli sorular, üretilen Kolay→Orta→Zor pratik sorular) çiftini döndürür."""
    visual_questions: List[Dict[str, Any]] = doc.get("visual_questions") or []
    if not visual_questions or not all_topics:
        return [], []

    tid = topic["id"]
    sources: List[Dict[str, Any]] = []
    generated: List[Dict[str, Any]] = []
    for q in visual_questions:
        assigned = _assign_question_to_topic_id(q, all_topics)
        if assigned == tid:
            if q.get("is_generated"):
                generated.append(q)
            else:
                sources.append(q)

    generated.sort(key=lambda item: LEVEL_ORDER.get(str(item.get("difficulty", "Orta")).strip().capitalize(), 1))
    return sources, generated


_EXAMPLE_QUESTION_TERMS = (
    "örnek:", "örneği", "örnek verilmiştir", "soru", "sorular", "example",
    "sıralayınız", "hesaplayınız", "bulunuz", "çözünüz",
)
_CONTINUATION_OR_ANSWER_TERMS = (
    "devamı", "devam etmektedir", "son aşaması", "cevaplarını içermektedir",
    "çözüm sayfası", "yanıtları",
)


def filter_example_question_visuals(visuals: List[Dict[str, Any]], max_items: int = 1) -> List[Dict[str, Any]]:
    """Tüm PDF görselleri yerine yalnızca örnek sorunun ana görselini seçer (devam/cevap slaytlarını eler)."""
    if not visuals:
        return []
    scored = []
    for v in visuals:
        desc = str(v.get("description") or "").strip().lower()
        pno = int(v.get("page_number") or 0)
        score = 0
        if any(tok in desc for tok in _EXAMPLE_QUESTION_TERMS):
            score += 5
        if any(tok in desc for tok in ("partition", "bölümleme", "diyagram", "şema", "ağaç", "dizi", "grafik", "tablo")):
            score += 2
        if any(tok in desc for tok in _CONTINUATION_OR_ANSWER_TERMS):
            score -= 10
        scored.append((score, -pno, v))

    # Devam/cevap olmayan adayları önceliklendir
    non_cont = [item for item in scored if item[0] >= 0]
    chosen_pool = non_cont if non_cont else scored
    chosen_pool.sort(key=lambda item: (item[0], item[1]), reverse=True)
    selected = [item[2] for item in chosen_pool[:max_items]]
    selected.sort(key=lambda item: int(item.get("page_number") or 0))
    return selected


def match_unshown_page_visuals_to_topic(
    doc: dict,
    topic: Dict[str, Any],
    shown_pages: Set[int],
) -> List[Dict[str, Any]]:
    """Konunun sayfa aralığındaki tüm slaytlar yerine yalnızca örnek sorunun ana görselini döndürür."""
    page_visuals = doc.get("page_visuals") or []
    if not page_visuals:
        return []
    t_pages = parse_page_numbers(str(topic.get("source_ref") or ""))
    if not t_pages:
        return []

    matched: List[Dict[str, Any]] = []
    for v in page_visuals:
        pno = v.get("page_number")
        path_str = str(v.get("path") or "")
        if not pno or int(pno) in shown_pages or not path_str:
            continue
        if int(pno) in t_pages and Path(path_str).exists() and is_meaningful_slide_visual(v):
            matched.append(v)
    return filter_example_question_visuals(matched, max_items=1)


def render_pdf_slide_visuals(
    doc: dict,
    visuals: List[Dict[str, Any]],
    key_prefix: str = "slide",
) -> None:
    """Örnek sorunun görselini ve hemen altında/yanında açıklamasını doğrudan açık gösterir."""
    if not visuals:
        return

    for idx, v in enumerate(visuals):
        pno = v.get("page_number")
        desc = str(v.get("description") or "").strip()
        with st.container(border=True):
            img_col, text_col = st.columns([1.05, 1.95], gap="medium")
            with img_col:
                st.caption(f"Örnek Soru Görseli (Sayfa {pno})")
                st.image(
                    str(v["path"]),
                    alt=f"{doc.get('title', 'Doküman')} sayfa {pno} örnek soru görseli",
                    width="stretch",
                )
            with text_col:
                st.markdown(f"**Sayfa {pno} Açıklaması**")
                if desc:
                    st.markdown(desc)
                if st.button("AI ile Çöz", key=f"{key_prefix}_ai_{doc['id']}_{pno}_{idx}"):
                    st.session_state["_prefill_chat_prompt"] = (
                        f"PDF Sayfa {pno} üzerindeki görseli, şekli veya soruyu hiçbir adımı atlamadan baştan sona adım adım çözer ve açıklar mısın?"
                    )
                    st.session_state["_pending_ws_tab"] = "💬 AI Sohbet"
                    st.rerun()


def render_question_card(doc: dict, q: Dict[str, Any], idx: int, key_prefix: str = "vq") -> None:
    """Soru kartını kompakt (küçük görsel solda, detaylı adım adım çözüm sağda) ve sade biçimde çizer."""
    lvl = str(q.get("difficulty", "Orta")).strip().capitalize()
    dot = LEVEL_DOTS.get(lvl, "•")
    is_gen = bool(q.get("is_generated", False))
    kind_label = "Pratik Soru" if is_gen else "PDF Örneği"
    ref_part = f"  ·  {q['source_ref']}" if q.get("source_ref") else ""
    steps = q.get("solution_steps") or []
    given = q.get("given_data") or []
    img_path = Path(q.get("image_path") or "")
    has_img = img_path.exists()

    with st.container(border=True):
        if has_img:
            img_col, body_col = st.columns([1.0, 2.0], gap="medium")
            with img_col:
                st.image(
                    str(img_path),
                    alt=str(q.get("title") or f"Görselli soru {idx + 1}"),
                    width="stretch",
                )
        else:
            body_col = st.container()

        with body_col:
            st.caption(f"{dot} **{lvl}**  ·  {kind_label}{ref_part}")
            st.markdown(f"**{q.get('title', f'Soru {idx + 1}')}**")

            if q.get("problem_statement"):
                st.write(q["problem_statement"])

            if given:
                st.caption("Verilenler: " + "  ·  ".join(str(g) for g in given))

            if q.get("formula_hint"):
                st.caption(f"İpucu / Formül: {q['formula_hint']}")

            st.markdown(f"**Çözüm ({len(steps)} adım):**" if steps else "**Çözüm:**")
            if steps:
                for step_i, step_txt in enumerate(steps, start=1):
                    clean_step = re.sub(r"^\s*Adım\s*\d+\s*[:\-\.]?\s*", "", str(step_txt), flags=re.I).strip()
                    st.markdown(f"**{step_i}.** {clean_step}")
            else:
                st.caption("Adım adım çözüm detayı bulunamadı.")
            if q.get("final_answer"):
                st.success(f"**Sonuç:** {q['final_answer']}")
            if st.button(
                "AI ile Çöz",
                key=f"{key_prefix}_ai_{doc['id']}_{q.get('id', idx)}_{idx}",
            ):
                st.session_state["_prefill_chat_prompt"] = (
                    f"Şu görselli soruyu hiçbir adımı atlamadan baştan sona detaylı çözüp açıklar mısın?\n"
                    f"Başlık: {q.get('title', '')}\n"
                    f"Soru: {q.get('problem_statement', '')}\n"
                    f"Verilenler: {', '.join(given)}"
                )
                st.session_state["_pending_ws_tab"] = "💬 AI Sohbet"
                st.rerun()
