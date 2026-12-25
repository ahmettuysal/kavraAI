"""KavraAI Saf Python Uygulama Servis Katmanı.

Doküman işleme, makale özetleme, adaptif mini test, seviyeli örnek üretimi
ve AI sohbet iş mantığını tek merkezde toplar.
"""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from uuid import uuid4

from app.ai_service import (
    AIServiceError,
    analyze_document,
    answer_document_question,
    build_quiz_feedback,
    expand_topic_lesson,
    extract_and_generate_visual_questions,
    generate_mini_quiz,
    generate_missing_level_examples,
    generate_more_examples,
    reexplain_weak_topic,
    summarize_article,
    transcribe_document_visuals,
)
from app.config import MAX_UPLOAD_MB, MEDIA_DIR
from app.database import Database, db as default_db
from app.document_parser import PageVisual, extract_from_bytes, extract_from_text
from app.export_utils import export_article_markdown, export_lecture_notes_markdown
from app.sample_docs import SAMPLE_DOCUMENTS, list_sample_summaries
from app.visual_generator import render_visual_question_image


class KavraService:
    def __init__(self, database: Optional[Database] = None, media_dir: Optional[Path] = None):
        self.db = database or default_db
        self.media_dir = Path(media_dir) if media_dir else getattr(self.db, "media_dir", MEDIA_DIR)
        self.media_dir.mkdir(parents=True, exist_ok=True)

    # ---------- Kütüphane ve Örnekler ----------
    def list_documents(self) -> List[Dict[str, Any]]:
        return self.db.list_documents()

    def get_document(self, doc_id: int) -> Optional[Dict[str, Any]]:
        return self.db.get_document(doc_id)

    def get_samples(self) -> List[Dict[str, str]]:
        return list_sample_summaries()

    def delete_document(self, doc_id: int) -> bool:
        return self.db.delete_document(doc_id)

    def reset_document(self, doc_id: int) -> Optional[Dict[str, Any]]:
        if not self.db.reset_document_progress(doc_id):
            return None
        return self.db.get_document(doc_id)

    def mark_topic_skipped(self, topic_id: int, skipped: bool = True) -> Optional[Dict[str, Any]]:
        return self.db.mark_topic_skipped(topic_id, skipped=skipped)

    def export_document_markdown(self, doc_id: int) -> str:
        doc = self.db.get_document(doc_id)
        if not doc:
            raise ValueError("Doküman bulunamadı.")
        if doc.get("doc_kind") == "article":
            return export_article_markdown(doc)
        return export_lecture_notes_markdown(doc)

    # ---------- Doküman / Makale Ekleme ----------
    def _merge_visual_descriptions(self, raw_text: str, descriptions: Dict[int, str]) -> str:
        if not descriptions:
            return raw_text
        merged = raw_text
        appended: List[str] = []
        for pno in sorted(descriptions.keys()):
            desc = descriptions[pno].strip()
            if not desc:
                continue
            tag = f"[Sayfa {pno}]"
            visual_block = f"[Sayfa {pno} — Görsel İçerik]\n{desc}"
            if tag in merged:
                merged = merged.replace(tag, f"{tag}\n{visual_block}", 1)
            else:
                appended.append(visual_block)
        if appended:
            merged = f"{merged}\n\n" + "\n\n".join(appended)
        return merged

    def _persist_visual_files(
        self,
        doc_id: int,
        visuals: List[PageVisual],
        descriptions: Dict[int, str],
    ) -> List[Dict[str, Any]]:
        if not visuals:
            return []
        doc_dir = self.media_dir / f"doc_{doc_id}"
        doc_dir.mkdir(parents=True, exist_ok=True)
        meta: List[Dict[str, Any]] = []
        for v in visuals:
            file_path = doc_dir / f"page_{v.page_number}.jpg"
            file_path.write_bytes(v.image_bytes)
            meta.append(
                {
                    "page_number": v.page_number,
                    "path": str(file_path),
                    "reason": v.reason,
                    "description": descriptions.get(v.page_number, ""),
                }
            )
        self.db.save_document_visuals(doc_id, meta)
        return meta

    def _process_and_store(
        self,
        *,
        doc_kind: str,
        title: str,
        source_type: str,
        filename: str,
        raw_text: str,
        word_count: int,
        page_count: int,
        sample_id: Optional[str] = None,
        parser_warnings: Optional[List[str]] = None,
        visuals: Optional[List[PageVisual]] = None,
        raw_pdf_bytes: Optional[bytes] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        clean_kind = "article" if doc_kind == "article" else "lecture_notes"
        ai_cfg = self.db.get_ai_config()

        def _notify(msg: str) -> None:
            if progress_callback:
                try:
                    progress_callback(msg)
                except Exception:
                    pass

        visual_descriptions: Dict[int, str] = {}
        enriched_text = raw_text
        if visuals and ai_cfg["api_key"]:
            _notify(f"Görseller ve şemalar okunuyor ({len(visuals)} sayfa)...")
            visual_descriptions = transcribe_document_visuals(
                doc_title=title,
                visuals=[
                    {
                        "page_number": v.page_number,
                        "image_bytes": v.image_bytes,
                        "mime_type": v.mime_type,
                    }
                    for v in visuals
                ],
                api_key=ai_cfg["api_key"],
                model=ai_cfg["model"],
                fallback_models=ai_cfg.get("fallback_models"),
                cooldown_sec=ai_cfg.get("cooldown_sec", 300),
            )
            enriched_text = self._merge_visual_descriptions(raw_text, visual_descriptions)
            word_count = max(word_count, len(enriched_text.split()))

        if clean_kind == "article":
            _notify("Makale özeti ve yöntem karşılaştırması hazırlanıyor...")
            article_sum, ai_mode = summarize_article(
                text=enriched_text,
                title=title,
                api_key=ai_cfg["api_key"],
                model=ai_cfg["model"],
                sample_id=sample_id,
                fallback_models=ai_cfg.get("fallback_models"),
                cooldown_sec=ai_cfg.get("cooldown_sec", 300),
            )
            doc_id = self.db.create_document(
                title=title,
                doc_kind="article",
                source_type=source_type,
                filename=filename,
                raw_text=enriched_text,
                word_count=word_count,
                page_count=page_count,
                ai_mode=ai_mode,
                overview_simple=article_sum.get("tldr", ""),
                key_takeaways=article_sum.get("key_points", []),
                article_summary=article_sum,
                topics=[],
                parser_warnings=parser_warnings or [],
            )
            if visuals:
                self._persist_visual_files(doc_id, visuals, visual_descriptions)
            if raw_pdf_bytes:
                pdf_dir = self.media_dir / f"doc_{doc_id}"
                pdf_dir.mkdir(parents=True, exist_ok=True)
                (pdf_dir / "source.pdf").write_bytes(raw_pdf_bytes)
            return self.db.get_document(doc_id)

        # Konu analizi ile görselli soru üretimini paralel çalıştır (toplam süreyi belirgin kısaltır)
        pre_visual_questions_res: Optional[Dict[str, Any]] = None
        if ai_cfg["api_key"]:
            pre_page_visuals = [
                {
                    "page_number": v.page_number,
                    "description": visual_descriptions.get(v.page_number, ""),
                    "image_bytes": v.image_bytes,
                }
                for v in (visuals or [])
            ]

            def _run_analysis():
                return analyze_document(
                    text=enriched_text,
                    title=title,
                    api_key=ai_cfg["api_key"],
                    model=ai_cfg["model"],
                    sample_id=sample_id,
                    fallback_models=ai_cfg.get("fallback_models"),
                    cooldown_sec=ai_cfg.get("cooldown_sec", 300),
                    progress_callback=_notify,
                )

            def _run_visual_qs():
                try:
                    return extract_and_generate_visual_questions(
                        doc_title=title,
                        raw_text=enriched_text,
                        page_visuals=pre_page_visuals,
                        topics=[],
                        api_key=ai_cfg["api_key"],
                        model=ai_cfg["model"],
                        fallback_models=ai_cfg.get("fallback_models"),
                        cooldown_sec=ai_cfg.get("cooldown_sec", 300),
                    )
                except Exception:
                    return None

            # Görselli soru üretimini arka planda başlat, konu analizini ana thread'de çalıştır (canlı UI ilerleme güvenli!)
            with ThreadPoolExecutor(max_workers=1) as pool:
                fut_vqs = pool.submit(_run_visual_qs)
                analysis, ai_mode = _run_analysis()
                pre_visual_questions_res = fut_vqs.result()
        else:
            analysis, ai_mode = analyze_document(
                text=enriched_text,
                title=title,
                api_key=ai_cfg["api_key"],
                model=ai_cfg["model"],
                sample_id=sample_id,
                fallback_models=ai_cfg.get("fallback_models"),
                cooldown_sec=ai_cfg.get("cooldown_sec", 300),
            )

        _notify("Çalışma alanı ve diyagramlar kaydediliyor...")
        doc_id = self.db.create_document(
            title=title,
            doc_kind="lecture_notes",
            source_type=source_type,
            filename=filename,
            raw_text=enriched_text,
            word_count=word_count,
            page_count=page_count,
            ai_mode=ai_mode,
            overview_simple=analysis["overview_simple"],
            big_picture_analogy=analysis["big_picture_analogy"],
            study_roadmap=analysis["study_roadmap"],
            key_takeaways=analysis["key_takeaways"],
            topics=analysis["topics"],
            parser_warnings=parser_warnings or [],
        )
        saved_visual_meta: List[Dict[str, Any]] = []
        if visuals:
            saved_visual_meta = self._persist_visual_files(doc_id, visuals, visual_descriptions)
        if raw_pdf_bytes:
            pdf_dir = self.media_dir / f"doc_{doc_id}"
            pdf_dir.mkdir(parents=True, exist_ok=True)
            (pdf_dir / "source.pdf").write_bytes(raw_pdf_bytes)

        # Yalnızca gerçekten çok kısa kalmış konu varsa (70 kelimeden az) genişlet
        short_topics: List[Dict[str, Any]] = []
        if ai_cfg["api_key"] and len(enriched_text) > 1500:
            stored_doc = self.db.get_document(doc_id)
            short_topics = [
                t for t in (stored_doc.get("topics") or [])
                if len((t.get("simple_summary") or "").split()) < 70
            ][:1]

        if short_topics:
            try:
                self.expand_topic_lesson(short_topics[0]["id"], ai_cfg=ai_cfg)
            except Exception:
                pass

        if pre_visual_questions_res is not None:
            self._persist_visual_questions(doc_id, pre_visual_questions_res, saved_visual_meta)
        else:
            try:
                self.generate_visual_questions(doc_id, force=True, ai_cfg=ai_cfg)
            except Exception:
                pass
        return self.db.get_document(doc_id)

    def _persist_visual_questions(
        self,
        doc_id: int,
        res: Dict[str, Any],
        page_visuals: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        questions = (res or {}).get("questions") or []
        if not questions:
            self.db.save_document_visual_questions(doc_id, [])
            return []

        vis_by_page = {int(v["page_number"]): v.get("path", "") for v in page_visuals if v.get("page_number")}
        vq_dir = self.media_dir / f"doc_{doc_id}" / "visual_questions"
        vq_dir.mkdir(parents=True, exist_ok=True)

        enriched: List[Dict[str, Any]] = []
        for idx, q in enumerate(questions, start=1):
            img_path = ""
            pno = q.get("page_number")
            if not q.get("is_generated") and pno and pno in vis_by_page and Path(vis_by_page[pno]).exists():
                img_path = vis_by_page[pno]
            else:
                out_file = vq_dir / f"vq_{idx}.png"
                try:
                    img_path = render_visual_question_image(q, out_file)
                except Exception:
                    img_path = ""
            enriched.append({**q, "id": f"vq_{idx}", "image_path": img_path})

        self.db.save_document_visual_questions(doc_id, enriched)
        return enriched

    def expand_topic_lesson(
        self,
        topic_id: int,
        ai_cfg: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Bir konunun anlatımını PDF sayfaları ve görselleriyle baştan sona detaylandırır (quiz ilerlemesini korur)."""
        topic = self.db.get_topic(topic_id)
        if not topic:
            raise ValueError("Konu bulunamadı.")
        doc = self.db.get_document(topic["document_id"])
        if not doc:
            raise ValueError("Doküman bulunamadı.")
        raw_text = self.db.get_document_raw_text(topic["document_id"]) or ""
        cfg = ai_cfg if ai_cfg is not None else self.db.get_ai_config()

        expanded = expand_topic_lesson(
            doc=doc,
            topic=topic,
            raw_text=raw_text,
            api_key=cfg["api_key"],
            model=cfg["model"],
            fallback_models=cfg.get("fallback_models"),
            cooldown_sec=cfg.get("cooldown_sec", 300),
        )
        return self.db.update_topic_lesson(
            topic_id,
            simple_summary=expanded["simple_summary"],
            analogy=expanded.get("analogy"),
        )

    def generate_visual_questions(
        self,
        doc_id: int,
        force: bool = False,
        ai_cfg: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Doküman için PDF kaynak görselli sorularını ve Kolay→Orta→Zor pratik soruları üretip kaydeder."""
        doc = self.db.get_document(doc_id)
        if not doc or doc.get("doc_kind") == "article":
            return []
        existing = doc.get("visual_questions") or []
        if existing and not force:
            return existing

        raw_text = self.db.get_document_raw_text(doc_id) or ""
        page_visuals = doc.get("page_visuals") or []
        cfg = ai_cfg if ai_cfg is not None else self.db.get_ai_config()

        res = extract_and_generate_visual_questions(
            doc_title=doc["title"],
            raw_text=raw_text,
            page_visuals=page_visuals,
            topics=doc.get("topics") or [],
            api_key=cfg["api_key"],
            model=cfg["model"],
            fallback_models=cfg.get("fallback_models"),
            cooldown_sec=cfg.get("cooldown_sec", 300),
        )
        return self._persist_visual_questions(doc_id, res, page_visuals)

    def refresh_article_methods(self, doc_id: int) -> Optional[Dict[str, Any]]:
        """Mevcut bir makale özetini kullanılan yöntemler ve en iyi sonuç bilgisiyle yeniler."""
        doc = self.db.get_document(doc_id)
        if not doc or doc.get("doc_kind") != "article":
            return None
        raw_text = self.db.get_document_raw_text(doc_id) or ""
        ai_cfg = self.db.get_ai_config()
        new_sum, _ = summarize_article(
            text=raw_text,
            title=doc["title"],
            api_key=ai_cfg["api_key"],
            model=ai_cfg["model"],
            fallback_models=ai_cfg.get("fallback_models"),
            cooldown_sec=ai_cfg.get("cooldown_sec", 300),
        )
        self.db.save_article_summary(doc_id, new_sum)
        return self.db.get_document(doc_id)

    def ingest_uploaded_file(
        self,
        *,
        filename: str,
        content: bytes,
        title: str = "",
        doc_kind: str = "lecture_notes",
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        size_mb = len(content) / (1024 * 1024)
        if size_mb > MAX_UPLOAD_MB:
            raise ValueError(
                f"Dosya boyutu çok büyük ({size_mb:.1f} MB). En fazla {MAX_UPLOAD_MB} MB yüklenebilir."
            )
        if progress_callback:
            progress_callback("Dosya metni ve görsel sayfaları ayrıştırılıyor...")
        extracted = extract_from_bytes(filename, content)
        doc_title = title.strip() or extracted.suggested_title
        return self._process_and_store(
            doc_kind=doc_kind,
            title=doc_title,
            source_type=extracted.source_type,
            filename=filename,
            raw_text=extracted.text,
            word_count=extracted.word_count,
            page_count=extracted.page_count,
            parser_warnings=extracted.warnings,
            visuals=extracted.visuals,
            raw_pdf_bytes=content if extracted.source_type == "pdf" else None,
            progress_callback=progress_callback,
        )

    def get_source_pdf_path(self, doc_id: int) -> Optional[Path]:
        """Orijinal PDF dosyası diskte saklanmışsa yolunu döndürür."""
        pdf_path = self.media_dir / f"doc_{doc_id}" / "source.pdf"
        return pdf_path if pdf_path.exists() else None

    def get_document_raw_text(self, doc_id: int) -> str:
        return self.db.get_document_raw_text(doc_id) or ""

    def get_document_page_text(self, doc_id: int, page_number: int) -> str:
        """[Sayfa N] etiketine karşılık gelen ham sayfa metnini döndürür."""
        import re

        raw = self.db.get_document_raw_text(doc_id) or ""
        if not raw:
            return ""
        match = re.search(rf"\[Sayfa\s+{int(page_number)}\](.*?)(?=\[Sayfa\s+\d+\]|\Z)", raw, flags=re.S)
        if match:
            return match.group(1).strip()
        return raw if page_number == 1 and "[Sayfa " not in raw else ""

    def ingest_pasted_text(
        self,
        *,
        text: str,
        title: str = "",
        doc_kind: str = "lecture_notes",
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        extracted = extract_from_text(text, title)
        return self._process_and_store(
            doc_kind=doc_kind,
            title=extracted.suggested_title,
            source_type="paste",
            filename="metin.txt",
            raw_text=extracted.text,
            word_count=extracted.word_count,
            page_count=extracted.page_count,
            progress_callback=progress_callback,
        )

    def load_sample(self, sample_id: str) -> Dict[str, Any]:
        if sample_id not in SAMPLE_DOCUMENTS:
            raise ValueError("Örnek doküman bulunamadı.")
        sample = SAMPLE_DOCUMENTS[sample_id]
        words = len(sample["raw_text"].split())
        return self._process_and_store(
            doc_kind=sample.get("doc_kind", "lecture_notes"),
            title=sample["title"],
            source_type="sample",
            filename=sample_id,
            raw_text=sample["raw_text"],
            word_count=words,
            page_count=max(1, round(words / 250)),
            sample_id=sample_id,
        )

    # ---------- Konu Destek Araçları (Daha Basit Anlat & Seviyeli Örnekler) ----------
    def reexplain_topic(self, topic_id: int, force: bool = False) -> Dict[str, Any]:
        topic = self.db.get_topic(topic_id)
        if not topic:
            raise ValueError("Konu bulunamadı.")
        if topic["simplified_reexplanation"] and not force:
            return {"topic": topic, "reexplanation": topic["simplified_reexplanation"], "cached": True}

        doc = self.db.get_document(topic["document_id"])
        raw_text = self.db.get_document_raw_text(topic["document_id"]) or ""
        ai_cfg = self.db.get_ai_config()

        reexp = reexplain_weak_topic(
            doc_title=doc["title"] if doc else "Ders Notu",
            topic=topic,
            raw_text=raw_text,
            api_key=ai_cfg["api_key"],
            model=ai_cfg["model"],
            fallback_models=ai_cfg.get("fallback_models"),
            cooldown_sec=ai_cfg.get("cooldown_sec", 300),
        )
        self.db.save_topic_reexplanation(topic_id, reexp)
        return {"topic": self.db.get_topic(topic_id), "reexplanation": reexp, "cached": False}

    def ensure_topic_example_levels(self, topic_id: int) -> Optional[Dict[str, Any]]:
        """Bir konuda Kolay/Orta/Zor seviyelerinden eksik olan varsa tamamlar ve kaydeder."""
        topic = self.db.get_topic(topic_id)
        if not topic:
            return None
        present = {
            str(e.get("level", "")).strip().capitalize()
            for e in (topic.get("examples") or [])
            if isinstance(e, dict)
        }
        missing = [lvl for lvl in ("Kolay", "Orta", "Zor") if lvl not in present]
        if not missing:
            return topic

        doc = self.db.get_document(topic["document_id"])
        raw_text = self.db.get_document_raw_text(topic["document_id"]) or ""
        ai_cfg = self.db.get_ai_config()

        added = generate_missing_level_examples(
            doc_title=doc["title"] if doc else "Ders Notu",
            topic=topic,
            missing_levels=missing,
            raw_text=raw_text,
            api_key=ai_cfg["api_key"],
            model=ai_cfg["model"],
            fallback_models=ai_cfg.get("fallback_models"),
            cooldown_sec=ai_cfg.get("cooldown_sec", 300),
        )
        if not added:
            return topic
        return self.db.append_topic_examples(topic_id, added) or topic

    def add_topic_examples(
        self,
        topic_id: int,
        *,
        context_theme: str = "günlük hayat",
        level: str = "Tümü",
    ) -> Dict[str, Any]:
        topic = self.db.get_topic(topic_id)
        if not topic:
            raise ValueError("Konu bulunamadı.")
        doc = self.db.get_document(topic["document_id"])
        raw_text = self.db.get_document_raw_text(topic["document_id"]) or ""
        ai_cfg = self.db.get_ai_config()

        new_examples = generate_more_examples(
            doc_title=doc["title"] if doc else "Ders Notu",
            topic=topic,
            context_theme=context_theme,
            level=level,
            raw_text=raw_text,
            api_key=ai_cfg["api_key"],
            model=ai_cfg["model"],
            fallback_models=ai_cfg.get("fallback_models"),
            cooldown_sec=ai_cfg.get("cooldown_sec", 300),
        )
        updated_topic = self.db.append_topic_examples(topic_id, new_examples)
        return {"topic": updated_topic, "new_examples": new_examples}

    # ---------- Mini Test & Adaptif Öğrenme ----------
    def create_quiz(
        self,
        doc_id: int,
        *,
        mode: str = "general",
        question_count: int = 5,
        topic_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        doc = self.db.get_document(doc_id)
        if not doc:
            raise ValueError("Doküman bulunamadı.")
        if doc.get("doc_kind") == "article":
            raise ValueError("Uzun makale modu yalnızca özetleme içindir; mini testler ders notları için geçerlidir.")

        topics = doc["topics"]
        if not topics:
            raise ValueError("Bu dokümanda test oluşturulacak konu bulunamadı.")

        if mode == "topic_single":
            if not topic_id:
                raise ValueError("Tek konu testi için konu seçimi gereklidir.")
            target_topics = [t for t in topics if t["id"] == topic_id]
            if not target_topics:
                raise ValueError("Seçilen konu bu dokümanda bulunamadı.")
        elif mode == "adaptive_focus":
            weak = [t for t in topics if t["status"] == "weak"]
            developing = [t for t in topics if t["status"] == "developing"]
            not_started = [t for t in topics if t["status"] == "not_started"]
            if weak:
                target_topics = weak + developing[:1]
            elif developing:
                target_topics = developing
            elif not_started:
                target_topics = not_started[:3]
            else:
                target_topics = sorted(topics, key=lambda x: x["mastery_score"])[:2]
        else:
            target_topics = topics

        ai_cfg = self.db.get_ai_config()
        prev_questions = self.db.get_previous_quiz_questions(doc_id)
        questions = generate_mini_quiz(
            doc_title=doc["title"],
            topics=target_topics,
            mode=mode,
            question_count=question_count,
            api_key=ai_cfg["api_key"],
            model=ai_cfg["model"],
            source_type=doc["source_type"],
            filename=doc["filename"] or "",
            previous_questions=prev_questions,
            fallback_models=ai_cfg.get("fallback_models"),
            cooldown_sec=ai_cfg.get("cooldown_sec", 300),
        )
        return self.db.create_quiz_session(
            document_id=doc_id,
            mode=mode,
            target_topic_ids=[t["id"] for t in target_topics],
            questions=questions,
        )

    def submit_quiz(self, quiz_id: int, answers: Dict[str, int]) -> Dict[str, Any]:
        quiz = self.db.get_quiz_session(quiz_id)
        if not quiz:
            raise ValueError("Mini test oturumu bulunamadı.")
        questions = quiz["questions"]
        if not questions:
            raise ValueError("Test soruları bulunamadı.")

        total = len(questions)
        correct_total = 0
        topic_scores: Dict[int, Dict[str, int]] = defaultdict(lambda: {"correct": 0, "total": 0})
        question_results = []

        for q in questions:
            qid = str(q["id"])
            selected = answers.get(qid)
            correct_idx = int(q["correct_index"])
            is_correct = selected is not None and int(selected) == correct_idx
            if is_correct:
                correct_total += 1

            tid = int(q["topic_id"])
            topic_scores[tid]["total"] += 1
            if is_correct:
                topic_scores[tid]["correct"] += 1

            question_results.append(
                {
                    "id": qid,
                    "topic_id": tid,
                    "topic_title": q.get("topic_title", ""),
                    "question": q["question"],
                    "options": q["options"],
                    "selected_index": selected,
                    "correct_index": correct_idx,
                    "is_correct": is_correct,
                    "explanation": q.get("explanation", ""),
                    "bloom_level": q.get("bloom_level", "Kavrama"),
                    "source_ref": q.get("source_ref", ""),
                }
            )

        updated_topics = []
        weak_topics = []
        strong_topics = []

        for tid, counts in topic_scores.items():
            updated = self.db.update_topic_mastery(tid, counts["correct"], counts["total"])
            if updated:
                session_acc = round((counts["correct"] / counts["total"]) * 100, 1)
                entry = {
                    **updated,
                    "session_correct": counts["correct"],
                    "session_total": counts["total"],
                    "session_accuracy": session_acc,
                }
                updated_topics.append(entry)
                if updated["status"] in ("weak", "developing") or session_acc < 75.0:
                    weak_topics.append(entry)
                else:
                    strong_topics.append(entry)

        score_percent = round((correct_total / total) * 100.0, 1)
        feedback = build_quiz_feedback(
            score_percent=score_percent,
            weak_topics=weak_topics,
            strong_topics=strong_topics,
        )
        completed = self.db.complete_quiz_session(
            quiz_id=quiz_id,
            answers={str(k): int(v) for k, v in answers.items()},
            score_percent=score_percent,
            correct_questions=correct_total,
            weak_topic_ids=[t["id"] for t in weak_topics],
            ai_feedback=feedback,
        )
        doc = self.db.get_document(quiz["document_id"])
        return {
            "quiz": completed,
            "score_percent": score_percent,
            "correct_questions": correct_total,
            "total_questions": total,
            "question_results": question_results,
            "topic_breakdown": updated_topics,
            "weak_topics": weak_topics,
            "strong_topics": strong_topics,
            "ai_feedback": feedback,
            "document_stats": doc["stats"] if doc else {},
            "current_topic_id": doc["current_topic_id"] if doc else None,
            "all_mastered": doc["all_mastered"] if doc else False,
            "all_topics": doc["topics"] if doc else [],
        }

    # ---------- AI Sohbet ----------
    def list_chat_messages(self, doc_id: int) -> List[Dict[str, Any]]:
        return self.db.list_chat_messages(doc_id)

    def _persist_chat_images(
        self,
        doc_id: int,
        images: List[Tuple[bytes, str]],
    ) -> List[str]:
        if not images:
            return []
        chat_dir = self.media_dir / f"doc_{doc_id}" / "chat"
        chat_dir.mkdir(parents=True, exist_ok=True)
        saved_paths: List[str] = []
        ext_map = {
            "image/jpeg": ".jpg",
            "image/jpg": ".jpg",
            "image/webp": ".webp",
            "image/png": ".png",
        }
        for img_bytes, mime in images[:4]:
            ext = ext_map.get((mime or "").lower(), ".png")
            out_path = chat_dir / f"ss_{uuid4().hex[:10]}{ext}"
            out_path.write_bytes(img_bytes)
            saved_paths.append(str(out_path))
        return saved_paths

    def send_chat_message(
        self,
        doc_id: int,
        *,
        message: str = "",
        topic_id: Optional[int] = None,
        user_image: Optional[Tuple[bytes, str]] = None,
        user_images: Optional[List[Tuple[bytes, str]]] = None,
    ) -> Dict[str, Any]:
        doc = self.db.get_document(doc_id)
        if not doc:
            raise ValueError("Doküman bulunamadı.")

        all_images: List[Tuple[bytes, str]] = list(user_images or [])
        if user_image is not None:
            all_images.append(user_image)
        all_images = all_images[:4]

        question = (message or "").strip()
        if not question and all_images:
            question = "Bu ekran görüntüsündeki soruyu/şemayı inceleyip en baştan sonuna kadar adım adım çözer ve açıklar mısın?"
        if len(question) < 2:
            raise ValueError("Lütfen bir soru yazın veya ekran görüntüsü ekleyin.")

        selected_topic = None
        if topic_id is not None:
            selected_topic = next((t for t in doc["topics"] if t["id"] == topic_id), None)

        history = self.db.list_chat_messages(doc_id, limit=20)
        raw_text = self.db.get_document_raw_text(doc_id) or ""
        ai_cfg = self.db.get_ai_config()

        saved_img_paths = self._persist_chat_images(doc_id, all_images)

        ai_res = answer_document_question(
            doc=doc,
            raw_text=raw_text,
            question=question,
            history=history,
            topic=selected_topic,
            api_key=ai_cfg["api_key"],
            model=ai_cfg["model"],
            fallback_models=ai_cfg.get("fallback_models"),
            cooldown_sec=ai_cfg.get("cooldown_sec", 300),
            user_images=all_images or None,
        )
        user_msg = self.db.add_chat_message(
            document_id=doc_id,
            role="user",
            content=question,
            topic_id=selected_topic["id"] if selected_topic else None,
            image_paths=saved_img_paths,
        )
        assistant_msg = self.db.add_chat_message(
            document_id=doc_id,
            role="assistant",
            content=ai_res["answer"],
            topic_id=selected_topic["id"] if selected_topic else None,
            citations=ai_res.get("citations") or [],
            in_document=bool(ai_res.get("in_document", True)),
        )
        return {
            "user_message": user_msg,
            "assistant_message": assistant_msg,
            "citations": ai_res.get("citations") or [],
            "in_document": bool(ai_res.get("in_document", True)),
            "follow_ups": ai_res.get("follow_ups", []),
        }

    def clear_chat(self, doc_id: int) -> None:
        self.db.clear_chat_messages(doc_id)


service = KavraService()
