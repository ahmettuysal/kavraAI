"""Ders notları ve makale özetlerini temiz Markdown (.md) olarak dışa aktarma yardımcıları."""

from typing import Any, Dict


def export_lecture_notes_markdown(doc: Dict[str, Any]) -> str:
    lines = [
        f"# {doc.get('title', 'Ders Notu')}",
        "",
        f"- **Tür:** Ders Notu",
        f"- **Kelime Sayısı:** {doc.get('word_count', 0)}",
        f"- **Konu Sayısı:** {len(doc.get('topics') or [])}",
        "",
        "## Genel Bakış",
        doc.get("overview_simple", ""),
        "",
    ]

    if doc.get("big_picture_analogy"):
        lines.extend(["## Büyük Resim Benzetmesi", doc["big_picture_analogy"], ""])

    if doc.get("study_roadmap"):
        lines.append("## Çalışma Yol Haritası")
        for step in doc["study_roadmap"]:
            lines.append(f"- {step}")
        lines.append("")

    if doc.get("key_takeaways"):
        lines.append("## Temel Çıkarımlar")
        for item in doc["key_takeaways"]:
            lines.append(f"- {item}")
        lines.append("")

    for t in doc.get("topics") or []:
        ref = f" *(Kaynak: {t['source_ref']})*" if t.get("source_ref") else ""
        lines.extend([
            f"---",
            f"## {t['order_index']}. {t['title']}{ref}",
            f"- **Zorluk:** {t.get('difficulty', 'Temel')} | **Durum:** {t.get('status', 'not_started')} | **Hakimiyet:** %{round(t.get('mastery_score', 0))}",
            "",
            t.get("simple_summary", ""),
            "",
        ])
        if t.get("analogy"):
            lines.extend([f"> **Benzetme:** {t['analogy']}", ""])

        concepts = t.get("key_concepts") or []
        if concepts:
            lines.append("### Anahtar Kavramlar")
            for c in concepts:
                lines.append(f"- **{c.get('term', '')}:** {c.get('simple_definition', '')}")
            lines.append("")

        examples = t.get("examples") or []
        if examples:
            lines.append("### Örnekler (Kolay → Orta → Zor)")
            for ex in examples:
                lines.append(f"#### [{ex.get('level', 'Orta')}] {ex.get('title', 'Örnek')}")
                if ex.get("scenario"):
                    lines.append(ex["scenario"])
                for idx, st_txt in enumerate(ex.get("step_by_step") or [], start=1):
                    lines.append(f"{idx}. {st_txt}")
                if ex.get("takeaway"):
                    lines.append(f"- **Ana Ders:** {ex['takeaway']}")
                lines.append("")

        rqs = t.get("reinforcement_questions") or []
        if rqs:
            lines.append("### Pekiştirme Soruları")
            for idx, rq in enumerate(rqs, start=1):
                lines.append(f"{idx}. **Soru:** {rq.get('question', '')}")
                if rq.get("hint"):
                    lines.append(f"   - *İpucu:* {rq['hint']}")
                lines.append(f"   - **Cevap:** {rq.get('answer', '')}")
            lines.append("")

    return "\n".join(lines).strip() + "\n"


def export_article_markdown(doc: Dict[str, Any]) -> str:
    s = doc.get("article_summary") or {}
    lines = [
        f"# {doc.get('title', 'Makale Özeti')}",
        "",
        f"- **Tür:** Makale Özeti",
        f"- **Orijinal Kelime Sayısı:** {doc.get('word_count', 0)}",
        f"- **Tahmini Okuma Süresi:** ~{s.get('reading_time_orig_min', 1)} dk makale → ~{s.get('reading_time_summary_min', 1)} dk özet",
        "",
        "## Kısaca Özü (TL;DR)",
        s.get("tldr") or doc.get("overview_simple", ""),
        "",
    ]

    key_points = s.get("key_points") or []
    if key_points:
        lines.append("## Öne Çıkan Ana Noktalar")
        for pt in key_points:
            lines.append(f"- {pt}")
        lines.append("")

    best_method = s.get("best_method") or {}
    if best_method and best_method.get("name"):
        lines.append("## En İyi Sonuç Veren Yöntem")
        ref = f" *({best_method['source_ref']})*" if best_method.get("source_ref") else ""
        lines.append(f"- **Yöntem:** {best_method['name']}{ref}")
        if best_method.get("metric_or_evidence"):
            lines.append(f"- **Kanıt / Skor:** {best_method['metric_or_evidence']}")
        if best_method.get("reason"):
            lines.append(f"- **Neden En İyi:** {best_method['reason']}")
        lines.append("")

    methods_used = s.get("methods_used") or []
    if methods_used:
        lines.append("## Kullanılan Yöntemler")
        for m in methods_used:
            ref = f" *({m['source_ref']})*" if m.get("source_ref") else ""
            res_part = f" — **Sonuç:** {m['result']}" if m.get("result") else ""
            lines.append(f"- **{m.get('name', 'Yöntem')}:** {m.get('description', '')}{res_part}{ref}")
        lines.append("")

    sections = s.get("sections") or []
    if sections:
        lines.append("## Bölüm Bölüm Özet")
        for sec in sections:
            ref = f" *({sec['source_ref']})*" if sec.get("source_ref") else ""
            lines.append(f"### {sec.get('heading', 'Bölüm')}{ref}")
            lines.append(sec.get("summary", ""))
            lines.append("")

    glossary = s.get("glossary") or []
    if glossary:
        lines.append("## Önemli Kavramlar")
        for g in glossary:
            lines.append(f"- **{g.get('term', '')}:** {g.get('definition', '')}")
        lines.append("")

    if s.get("conclusion"):
        lines.extend(["## Sonuç", s["conclusion"], ""])

    return "\n".join(lines).strip() + "\n"
