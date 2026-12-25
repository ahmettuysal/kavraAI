"""Uzun makaleler için yalnızca sade özet görünümü (kullanılan yöntemler ve en iyi sonuç dahil)."""

from typing import Optional

import streamlit as st

from app.ai_service import AIServiceError
from app.export_utils import export_article_markdown
from app.services import KavraService


def render_article_view(
    doc: dict,
    service: Optional[KavraService] = None,
    *,
    show_download: bool = True,
) -> None:
    summary = doc.get("article_summary") or {
        "tldr": doc.get("overview_simple", ""),
        "key_points": doc.get("key_takeaways", []),
        "methods_used": [],
        "best_method": None,
        "sections": [],
        "glossary": [],
        "conclusion": "",
    }

    orig_min = summary.get("reading_time_orig_min") or max(1, round((doc.get("word_count") or 200) / 200))
    sum_min = summary.get("reading_time_summary_min") or 1

    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown("#### :material/summarize: Makale Özeti")
        st.space("stretch")
        if show_download:
            md_content = export_article_markdown(doc)
            safe_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in doc["title"])[:50] or "makale_ozeti"
            st.download_button(
                "Özeti İndir (.md)",
                icon=":material/download:",
                data=md_content.encode("utf-8"),
                file_name=f"{safe_name}.md",
                mime="text/markdown",
                key=f"dl_article_md_{doc['id']}",
            )
    st.caption(f"~{orig_min} dk makale → ~{sum_min} dk özet  ·  {doc.get('word_count', 0):,} kelime")

    for warn in doc.get("parser_warnings") or []:
        st.warning(warn)

    # 1. Kısaca Özü (TL;DR)
    with st.container(border=True):
        st.markdown("##### Kısaca Özü")
        st.markdown(summary.get("tldr") or doc.get("overview_simple", ""))

    # 2. Kullanılan Yöntemler ve En İyi Sonuç (hemen TL;DR altında öne çıkar)
    methods_used = summary.get("methods_used") or []
    best_method = summary.get("best_method") or None
    if methods_used or best_method:
        with st.container(border=True):
            st.markdown("##### :material/science: Kullanılan Yöntemler ve En İyi Sonuç")
            if best_method and best_method.get("name"):
                ref_tag = f"  ({best_method['source_ref']})" if best_method.get("source_ref") else ""
                body_parts = [f"**{best_method['name']}**{ref_tag}"]
                if best_method.get("reason"):
                    body_parts.append(best_method["reason"])
                if best_method.get("metric_or_evidence"):
                    body_parts.append(f"**Ölçüt / Kanıt:** {best_method['metric_or_evidence']}")
                st.success("\n\n".join(body_parts), title="En iyi sonuç veren yöntem", icon=":material/workspace_premium:")

            if methods_used:
                st.markdown("**Kullanılan Yöntemler:**")
                for idx, m in enumerate(methods_used):
                    if idx > 0:
                        st.divider()
                    ref_tag = f"  `{m['source_ref']}`" if m.get("source_ref") else ""
                    st.markdown(f"**{idx + 1}. {m.get('name', 'Yöntem')}**{ref_tag}")
                    if m.get("description"):
                        st.markdown(m["description"])
                    if m.get("result"):
                        st.caption(f"Sonuç / Bulgu: {m['result']}")
    elif service is not None:
        with st.container(border=True):
            mc1, mc2 = st.columns([3, 1.4], vertical_alignment="center")
            with mc1:
                st.markdown("##### :material/science: Kullanılan Yöntemler ve En İyi Sonuç")
                st.caption("Bu makale için yöntem karşılaştırması henüz çıkarılmamış.")
            with mc2:
                if st.button("Yöntemleri Analiz Et", type="primary", key=f"btn_art_methods_{doc['id']}", width="stretch"):
                    with st.spinner("Kullanılan yöntemler ve en iyi sonuç çıkarılıyor..."):
                        try:
                            service.refresh_article_methods(doc["id"])
                            st.rerun()
                        except (ValueError, AIServiceError) as exc:
                            st.error(str(exc))

    # 3. Öne Çıkan Ana Noktalar
    key_points = summary.get("key_points") or []
    if key_points:
        with st.container(border=True):
            st.markdown("##### Öne Çıkan Ana Noktalar")
            for point in key_points:
                st.markdown(f"- {point}")

    # 4. Bölüm Bölüm Özet
    sections = summary.get("sections") or []
    if sections:
        with st.container(border=True):
            st.markdown("##### Bölüm Bölüm Özet")
            for idx, sec in enumerate(sections):
                if idx > 0:
                    st.divider()
                ref_tag = f"  `{sec['source_ref']}`" if sec.get("source_ref") else ""
                st.markdown(f"**{sec.get('heading', f'Bölüm {idx + 1}')}**{ref_tag}")
                st.markdown(sec.get("summary", ""))

    # 5. Önemli Kavramlar
    glossary = summary.get("glossary") or []
    if glossary:
        with st.container(border=True):
            st.markdown("##### Önemli Kavramlar")
            cols = st.columns(2)
            for idx, item in enumerate(glossary):
                with cols[idx % 2]:
                    st.markdown(f"**{item.get('term', '')}:** {item.get('definition', '')}")

    # 6. Sonuç
    conclusion = summary.get("conclusion") or ""
    if conclusion:
        st.success(conclusion, title="Sonuç", icon=":material/check_circle:")

    with st.expander("Özeti düz metin olarak kopyala", expanded=False):
        plain_lines = [
            doc["title"],
            "",
            "KISACA ÖZÜ:",
            summary.get("tldr", ""),
            "",
            "ÖNE ÇIKAN ANA NOKTALAR:",
            *[f"- {p}" for p in key_points],
        ]
        if best_method and best_method.get("name"):
            plain_lines.extend(["", f"EN İYİ SONUÇ VEREN YÖNTEM: {best_method['name']}"])
            if best_method.get("reason"):
                plain_lines.append(best_method["reason"])
            if best_method.get("metric_or_evidence"):
                plain_lines.append(f"Kanıt: {best_method['metric_or_evidence']}")
        if methods_used:
            plain_lines.append("")
            plain_lines.append("KULLANILAN YÖNTEMLER:")
            for m in methods_used:
                r_txt = f" (Sonuç: {m['result']})" if m.get("result") else ""
                plain_lines.append(f"- {m.get('name', 'Yöntem')}: {m.get('description', '')}{r_txt}")
        if sections:
            plain_lines.append("")
            plain_lines.append("BÖLÜM BÖLÜM ÖZET:")
            for sec in sections:
                plain_lines.append(f"\n{sec.get('heading', '')}\n{sec.get('summary', '')}")
        if conclusion:
            plain_lines.extend(["", "SONUÇ:", conclusion])
        st.code("\n".join(plain_lines), language=None)
