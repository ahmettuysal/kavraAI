import json
import shutil
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import DB_PATH, MEDIA_DIR, get_backend_ai_config


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def calculate_mastery(
    prev_attempts: int,
    prev_mastery: float,
    session_correct: int,
    session_total: int,
) -> tuple[float, str]:
    """Şeffaf konu hakimiyet hesaplama fonksiyonu.

    - İlk testte: doğrudan bu testteki doğru oranı (%) alınır.
    - Sonraki testlerde: %35 önceki hakimiyet + %65 son test başarısı uygulanır.
      Son testte %80 ve üzeri başarı sağlanırsa güncel başarı doğrudan yansıtılır.
    - Eşikler: <%60 -> weak (Eksik), %60-%79 -> developing (Gelişiyor), %80+ -> mastered (Pekiştirildi).
    """
    session_accuracy = (session_correct / session_total) * 100.0
    if prev_attempts == 0:
        new_mastery = round(session_accuracy, 1)
    elif session_accuracy >= 80.0:
        weighted = round(prev_mastery * 0.25 + session_accuracy * 0.75, 1)
        new_mastery = round(max(weighted, session_accuracy), 1)
    else:
        new_mastery = round(prev_mastery * 0.35 + session_accuracy * 0.65, 1)

    if new_mastery < 60.0:
        status = "weak"
    elif new_mastery < 80.0:
        status = "developing"
    else:
        status = "mastered"
    return new_mastery, status


class Database:
    def __init__(self, db_path: Optional[Path] = None, media_dir: Optional[Path] = None):
        self.db_path = Path(db_path) if db_path else DB_PATH
        self.media_dir = Path(media_dir) if media_dir else MEDIA_DIR
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.media_dir.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    doc_kind TEXT NOT NULL DEFAULT 'lecture_notes',
                    source_type TEXT NOT NULL,
                    filename TEXT,
                    raw_text TEXT NOT NULL,
                    word_count INTEGER NOT NULL DEFAULT 0,
                    page_count INTEGER NOT NULL DEFAULT 1,
                    ai_mode TEXT NOT NULL DEFAULT 'demo',
                    overview_simple TEXT NOT NULL,
                    big_picture_analogy TEXT NOT NULL DEFAULT '',
                    study_roadmap TEXT NOT NULL DEFAULT '[]',
                    key_takeaways TEXT NOT NULL DEFAULT '[]',
                    article_summary TEXT,
                    parser_warnings TEXT NOT NULL DEFAULT '[]',
                    page_visuals TEXT NOT NULL DEFAULT '[]',
                    visual_questions TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS topics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    order_index INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    difficulty TEXT NOT NULL DEFAULT 'Temel',
                    source_ref TEXT NOT NULL DEFAULT '',
                    simple_summary TEXT NOT NULL,
                    analogy TEXT NOT NULL DEFAULT '',
                    examples TEXT NOT NULL DEFAULT '[]',
                    key_concepts TEXT NOT NULL DEFAULT '[]',
                    reinforcement_questions TEXT NOT NULL DEFAULT '[]',
                    simplified_reexplanation TEXT,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    correct_count INTEGER NOT NULL DEFAULT 0,
                    mastery_score REAL NOT NULL DEFAULT 0.0,
                    status TEXT NOT NULL DEFAULT 'not_started',
                    last_practiced_at TEXT
                );

                CREATE TABLE IF NOT EXISTS quiz_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    mode TEXT NOT NULL,
                    target_topic_ids TEXT NOT NULL DEFAULT '[]',
                    questions_json TEXT NOT NULL,
                    answers_json TEXT,
                    score_percent REAL,
                    total_questions INTEGER NOT NULL,
                    correct_questions INTEGER NOT NULL DEFAULT 0,
                    weak_topic_ids TEXT NOT NULL DEFAULT '[]',
                    ai_feedback TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'in_progress',
                    created_at TEXT NOT NULL,
                    completed_at TEXT
                );

                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    topic_id INTEGER REFERENCES topics(id) ON DELETE SET NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    citations TEXT NOT NULL DEFAULT '[]',
                    in_document INTEGER NOT NULL DEFAULT 1,
                    image_paths TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );
                """
            )
            # Mevcut veritabanları için güvenli kolon göçü (migration)
            existing_topic_cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(topics)").fetchall()
            }
            if "examples" not in existing_topic_cols:
                conn.execute("ALTER TABLE topics ADD COLUMN examples TEXT NOT NULL DEFAULT '[]'")
            if "source_ref" not in existing_topic_cols:
                conn.execute("ALTER TABLE topics ADD COLUMN source_ref TEXT NOT NULL DEFAULT ''")

            existing_doc_cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(documents)").fetchall()
            }
            if "doc_kind" not in existing_doc_cols:
                conn.execute("ALTER TABLE documents ADD COLUMN doc_kind TEXT NOT NULL DEFAULT 'lecture_notes'")
            if "article_summary" not in existing_doc_cols:
                conn.execute("ALTER TABLE documents ADD COLUMN article_summary TEXT")
            if "parser_warnings" not in existing_doc_cols:
                conn.execute("ALTER TABLE documents ADD COLUMN parser_warnings TEXT NOT NULL DEFAULT '[]'")
            if "page_visuals" not in existing_doc_cols:
                conn.execute("ALTER TABLE documents ADD COLUMN page_visuals TEXT NOT NULL DEFAULT '[]'")
            if "visual_questions" not in existing_doc_cols:
                conn.execute("ALTER TABLE documents ADD COLUMN visual_questions TEXT NOT NULL DEFAULT '[]'")

            existing_chat_cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(chat_messages)").fetchall()
            }
            if "citations" not in existing_chat_cols:
                conn.execute("ALTER TABLE chat_messages ADD COLUMN citations TEXT NOT NULL DEFAULT '[]'")
            if "in_document" not in existing_chat_cols:
                conn.execute("ALTER TABLE chat_messages ADD COLUMN in_document INTEGER NOT NULL DEFAULT 1")
            if "image_paths" not in existing_chat_cols:
                conn.execute("ALTER TABLE chat_messages ADD COLUMN image_paths TEXT NOT NULL DEFAULT '[]'")

    # ---------- Settings ----------
    def get_setting(self, key: str, default: str = "") -> str:
        with self.connect() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
            return row["value"] if row else default

    def set_setting(self, key: str, value: str) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO settings (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, value),
            )

    def get_ai_config(self) -> Dict[str, Any]:
        cfg = get_backend_ai_config()
        try:
            import streamlit as st

            session_key = str(st.session_state.get("user_gemini_api_key") or "").strip()
            if session_key:
                return {**cfg, "api_key": session_key, "has_api_key": True}
        except Exception:
            pass
        return cfg

    # ---------- Documents ----------
    def create_document(
        self,
        *,
        title: str,
        doc_kind: str = "lecture_notes",
        source_type: str,
        filename: str,
        raw_text: str,
        word_count: int,
        page_count: int,
        ai_mode: str,
        overview_simple: str,
        big_picture_analogy: str = "",
        study_roadmap: Optional[List[str]] = None,
        key_takeaways: Optional[List[str]] = None,
        topics: Optional[List[Dict[str, Any]]] = None,
        article_summary: Optional[Dict[str, Any]] = None,
        parser_warnings: Optional[List[str]] = None,
        page_visuals: Optional[List[Dict[str, Any]]] = None,
        visual_questions: Optional[List[Dict[str, Any]]] = None,
    ) -> int:
        now = utc_now_iso()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO documents (
                    title, doc_kind, source_type, filename, raw_text, word_count, page_count,
                    ai_mode, overview_simple, big_picture_analogy, study_roadmap,
                    key_takeaways, article_summary, parser_warnings, page_visuals, visual_questions, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    title,
                    doc_kind,
                    source_type,
                    filename,
                    raw_text,
                    word_count,
                    page_count,
                    ai_mode,
                    overview_simple,
                    big_picture_analogy,
                    json.dumps(study_roadmap or [], ensure_ascii=False),
                    json.dumps(key_takeaways or [], ensure_ascii=False),
                    json.dumps(article_summary, ensure_ascii=False) if article_summary is not None else None,
                    json.dumps(parser_warnings or [], ensure_ascii=False),
                    json.dumps(page_visuals or [], ensure_ascii=False),
                    json.dumps(visual_questions or [], ensure_ascii=False),
                    now,
                ),
            )
            doc_id = cur.lastrowid

            for idx, topic in enumerate(topics or []):
                conn.execute(
                    """
                    INSERT INTO topics (
                        document_id, order_index, title, difficulty, source_ref, simple_summary,
                        analogy, examples, key_concepts, reinforcement_questions
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc_id,
                        idx + 1,
                        topic.get("title", f"Konu {idx + 1}"),
                        topic.get("difficulty", "Temel"),
                        topic.get("source_ref", ""),
                        topic.get("simple_summary", ""),
                        topic.get("analogy", ""),
                        json.dumps(topic.get("examples", []), ensure_ascii=False),
                        json.dumps(topic.get("key_concepts", []), ensure_ascii=False),
                        json.dumps(topic.get("reinforcement_questions", []), ensure_ascii=False),
                    ),
                )
            return int(doc_id)

    def _sort_examples(self, examples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        level_order = {"Kolay": 0, "Orta": 1, "Zor": 2}
        fallback_levels = ["Kolay", "Orta", "Zor"]
        normalized = []
        for idx, ex in enumerate(examples):
            if not isinstance(ex, dict):
                continue
            lvl = str(ex.get("level", "")).strip().capitalize()
            if lvl not in level_order:
                lvl = fallback_levels[min(idx, 2)]
            normalized.append({**ex, "level": lvl})
        normalized.sort(key=lambda item: level_order.get(item["level"], 1))
        return normalized

    def _serialize_topic(self, row: sqlite3.Row) -> Dict[str, Any]:
        raw_examples = json.loads(row["examples"] or "[]")
        return {
            "id": row["id"],
            "document_id": row["document_id"],
            "order_index": row["order_index"],
            "title": row["title"],
            "difficulty": row["difficulty"],
            "source_ref": row["source_ref"] if "source_ref" in row.keys() else "",
            "simple_summary": row["simple_summary"],
            "analogy": row["analogy"],
            "examples": self._sort_examples(raw_examples),
            "key_concepts": json.loads(row["key_concepts"] or "[]"),
            "reinforcement_questions": json.loads(row["reinforcement_questions"] or "[]"),
            "simplified_reexplanation": (
                json.loads(row["simplified_reexplanation"]) if row["simplified_reexplanation"] else None
            ),
            "attempts": row["attempts"],
            "correct_count": row["correct_count"],
            "mastery_score": round(float(row["mastery_score"]), 1),
            "status": row["status"],
            "last_practiced_at": row["last_practiced_at"],
        }

    def _serialize_quiz(self, row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "document_id": row["document_id"],
            "mode": row["mode"],
            "target_topic_ids": json.loads(row["target_topic_ids"] or "[]"),
            "questions": json.loads(row["questions_json"] or "[]"),
            "answers": json.loads(row["answers_json"]) if row["answers_json"] else None,
            "score_percent": round(float(row["score_percent"]), 1) if row["score_percent"] is not None else None,
            "total_questions": row["total_questions"],
            "correct_questions": row["correct_questions"],
            "weak_topic_ids": json.loads(row["weak_topic_ids"] or "[]"),
            "ai_feedback": row["ai_feedback"],
            "status": row["status"],
            "created_at": row["created_at"],
            "completed_at": row["completed_at"],
        }

    def list_documents(self) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            docs = conn.execute(
                """
                SELECT d.id, d.title, d.doc_kind, d.source_type, d.filename, d.word_count, d.page_count,
                       d.ai_mode, d.created_at,
                       COUNT(t.id) AS topic_count,
                       COALESCE(AVG(CASE WHEN t.attempts > 0 THEN t.mastery_score ELSE 0 END), 0) AS avg_mastery,
                       SUM(CASE WHEN t.status = 'weak' THEN 1 ELSE 0 END) AS weak_count,
                       SUM(CASE WHEN t.status = 'mastered' THEN 1 ELSE 0 END) AS mastered_count
                FROM documents d
                LEFT JOIN topics t ON t.document_id = d.id
                GROUP BY d.id
                ORDER BY d.id DESC
                """
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "title": r["title"],
                    "doc_kind": r["doc_kind"] or "lecture_notes",
                    "source_type": r["source_type"],
                    "filename": r["filename"],
                    "word_count": r["word_count"],
                    "page_count": r["page_count"],
                    "ai_mode": r["ai_mode"],
                    "created_at": r["created_at"],
                    "topic_count": r["topic_count"],
                    "avg_mastery": round(float(r["avg_mastery"] or 0), 1),
                    "weak_count": int(r["weak_count"] or 0),
                    "mastered_count": int(r["mastered_count"] or 0),
                }
                for r in docs
            ]

    def get_document(self, doc_id: int) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            doc = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
            if not doc:
                return None

            topic_rows = conn.execute(
                "SELECT * FROM topics WHERE document_id = ? ORDER BY order_index ASC",
                (doc_id,),
            ).fetchall()
            topics = [self._serialize_topic(r) for r in topic_rows]

            # Tüm konular istenildiğinde geçilebilir; ilk pekiştirilmemiş ve atlanmamış konu önerilen aktif konudur
            current_topic_id = topics[0]["id"] if topics else None
            found_current = False
            for t in topics:
                t["unlocked"] = True
                if t["status"] not in ("mastered", "skipped") and not found_current:
                    current_topic_id = t["id"]
                    found_current = True
            if topics and not found_current:
                current_topic_id = topics[-1]["id"]

            quiz_rows = conn.execute(
                "SELECT * FROM quiz_sessions WHERE document_id = ? ORDER BY id DESC LIMIT 15",
                (doc_id,),
            ).fetchall()
            quizzes = [self._serialize_quiz(r) for r in quiz_rows]

            tested_topics = [t for t in topics if t["attempts"] > 0]
            mastery_avg = (
                round(sum(t["mastery_score"] for t in tested_topics) / len(tested_topics), 1)
                if tested_topics
                else 0.0
            )
            weak_topics = [t for t in topics if t["status"] in ("weak", "developing")]
            mastered_topics = [t for t in topics if t["status"] == "mastered"]
            skipped_topics = [t for t in topics if t["status"] == "skipped"]

            return {
                "id": doc["id"],
                "title": doc["title"],
                "doc_kind": doc["doc_kind"] or "lecture_notes",
                "source_type": doc["source_type"],
                "filename": doc["filename"],
                "raw_text_preview": doc["raw_text"][:1200],
                "word_count": doc["word_count"],
                "page_count": doc["page_count"],
                "ai_mode": doc["ai_mode"],
                "overview_simple": doc["overview_simple"],
                "big_picture_analogy": doc["big_picture_analogy"],
                "study_roadmap": json.loads(doc["study_roadmap"] or "[]"),
                "key_takeaways": json.loads(doc["key_takeaways"] or "[]"),
                "article_summary": json.loads(doc["article_summary"]) if doc["article_summary"] else None,
                "parser_warnings": json.loads(doc["parser_warnings"] or "[]") if "parser_warnings" in doc.keys() else [],
                "page_visuals": json.loads(doc["page_visuals"] or "[]") if "page_visuals" in doc.keys() else [],
                "visual_questions": json.loads(doc["visual_questions"] or "[]") if "visual_questions" in doc.keys() else [],
                "created_at": doc["created_at"],
                "current_topic_id": current_topic_id,
                "all_mastered": bool(topics) and len(mastered_topics) == len(topics),
                "topics": topics,
                "quizzes": quizzes,
                "stats": {
                    "topic_count": len(topics),
                    "avg_mastery": mastery_avg,
                    "weak_count": sum(1 for t in topics if t["status"] == "weak"),
                    "developing_count": sum(1 for t in topics if t["status"] == "developing"),
                    "mastered_count": len(mastered_topics),
                    "skipped_count": len(skipped_topics),
                    "not_started_count": sum(1 for t in topics if t["status"] == "not_started"),
                    "needs_focus_count": len(weak_topics),
                    "completed_quizzes": sum(1 for q in quizzes if q["status"] == "completed"),
                },
            }

    def get_document_raw_text(self, doc_id: int) -> Optional[str]:
        with self.connect() as conn:
            row = conn.execute("SELECT raw_text FROM documents WHERE id = ?", (doc_id,)).fetchone()
            return row["raw_text"] if row else None

    def save_document_visuals(self, doc_id: int, page_visuals: List[Dict[str, Any]]) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE documents SET page_visuals = ? WHERE id = ?",
                (json.dumps(page_visuals or [], ensure_ascii=False), doc_id),
            )

    def save_document_visual_questions(self, doc_id: int, visual_questions: List[Dict[str, Any]]) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE documents SET visual_questions = ? WHERE id = ?",
                (json.dumps(visual_questions or [], ensure_ascii=False), doc_id),
            )

    def save_article_summary(self, doc_id: int, article_summary: Dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE documents SET article_summary = ? WHERE id = ?",
                (json.dumps(article_summary, ensure_ascii=False), doc_id),
            )

    def delete_document(self, doc_id: int) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            deleted = cur.rowcount > 0
        if deleted:
            shutil.rmtree(self.media_dir / f"doc_{doc_id}", ignore_errors=True)
        return deleted

    def reset_document_progress(self, doc_id: int) -> bool:
        with self.connect() as conn:
            doc = conn.execute("SELECT id FROM documents WHERE id = ?", (doc_id,)).fetchone()
            if not doc:
                return False
            conn.execute(
                """
                UPDATE topics
                SET attempts = 0, correct_count = 0, mastery_score = 0.0,
                    status = 'not_started', last_practiced_at = NULL,
                    simplified_reexplanation = NULL
                WHERE document_id = ?
                """,
                (doc_id,),
            )
            conn.execute("DELETE FROM quiz_sessions WHERE document_id = ?", (doc_id,))
            return True

    # ---------- Topics ----------
    def get_topic(self, topic_id: int) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM topics WHERE id = ?", (topic_id,)).fetchone()
            return self._serialize_topic(row) if row else None

    def save_topic_reexplanation(self, topic_id: int, reexplanation: Dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE topics SET simplified_reexplanation = ? WHERE id = ?",
                (json.dumps(reexplanation, ensure_ascii=False), topic_id),
            )

    def update_topic_lesson(
        self,
        topic_id: int,
        simple_summary: str,
        analogy: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Konu anlatımını quiz ilerlemesini ve hakimiyet puanını koruyarak günceller."""
        with self.connect() as conn:
            if analogy is not None and analogy.strip():
                conn.execute(
                    "UPDATE topics SET simple_summary = ?, analogy = ? WHERE id = ?",
                    (simple_summary.strip(), analogy.strip(), topic_id),
                )
            else:
                conn.execute(
                    "UPDATE topics SET simple_summary = ? WHERE id = ?",
                    (simple_summary.strip(), topic_id),
                )
            row = conn.execute("SELECT * FROM topics WHERE id = ?", (topic_id,)).fetchone()
            return self._serialize_topic(row) if row else None

    def append_topic_examples(self, topic_id: int, new_examples: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT examples FROM topics WHERE id = ?", (topic_id,)).fetchone()
            if not row:
                return None
            existing = json.loads(row["examples"] or "[]")
            combined = self._sort_examples(existing + new_examples)
            conn.execute(
                "UPDATE topics SET examples = ? WHERE id = ?",
                (json.dumps(combined, ensure_ascii=False), topic_id),
            )
            updated = conn.execute("SELECT * FROM topics WHERE id = ?", (topic_id,)).fetchone()
            return self._serialize_topic(updated) if updated else None

    def mark_topic_skipped(self, topic_id: int, skipped: bool = True) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM topics WHERE id = ?", (topic_id,)).fetchone()
            if not row:
                return None
            if skipped:
                new_status = "skipped"
            else:
                if int(row["attempts"]) == 0:
                    new_status = "not_started"
                else:
                    m = float(row["mastery_score"])
                    new_status = "weak" if m < 60.0 else ("developing" if m < 80.0 else "mastered")
            conn.execute("UPDATE topics SET status = ? WHERE id = ?", (new_status, topic_id))
            updated = conn.execute("SELECT * FROM topics WHERE id = ?", (topic_id,)).fetchone()
            return self._serialize_topic(updated)

    def update_topic_mastery(self, topic_id: int, session_correct: int, session_total: int) -> Dict[str, Any]:
        if session_total <= 0:
            topic = self.get_topic(topic_id)
            return topic or {}

        now = utc_now_iso()
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM topics WHERE id = ?", (topic_id,)).fetchone()
            if not row:
                return {}

            prev_attempts = int(row["attempts"])
            prev_correct = int(row["correct_count"])
            prev_mastery = float(row["mastery_score"])

            new_attempts = prev_attempts + session_total
            new_correct = prev_correct + session_correct
            new_mastery, new_status = calculate_mastery(
                prev_attempts, prev_mastery, session_correct, session_total
            )

            conn.execute(
                """
                UPDATE topics
                SET attempts = ?, correct_count = ?, mastery_score = ?,
                    status = ?, last_practiced_at = ?
                WHERE id = ?
                """,
                (new_attempts, new_correct, new_mastery, new_status, now, topic_id),
            )
            updated = conn.execute("SELECT * FROM topics WHERE id = ?", (topic_id,)).fetchone()
            return self._serialize_topic(updated)

    def get_previous_quiz_questions(self, doc_id: int, limit: int = 30) -> List[str]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT questions_json FROM quiz_sessions WHERE document_id = ? ORDER BY id DESC LIMIT 10",
                (doc_id,),
            ).fetchall()
            seen: List[str] = []
            for r in rows:
                for q in json.loads(r["questions_json"] or "[]"):
                    txt = str(q.get("question", "")).strip()
                    if txt and txt not in seen:
                        seen.append(txt)
            return seen[:limit]

    # ---------- Quizzes ----------
    def create_quiz_session(
        self,
        *,
        document_id: int,
        mode: str,
        target_topic_ids: List[int],
        questions: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        now = utc_now_iso()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO quiz_sessions (
                    document_id, mode, target_topic_ids, questions_json,
                    total_questions, status, created_at
                )
                VALUES (?, ?, ?, ?, ?, 'in_progress', ?)
                """,
                (
                    document_id,
                    mode,
                    json.dumps(target_topic_ids),
                    json.dumps(questions, ensure_ascii=False),
                    len(questions),
                    now,
                ),
            )
            quiz_id = cur.lastrowid
            row = conn.execute("SELECT * FROM quiz_sessions WHERE id = ?", (quiz_id,)).fetchone()
            return self._serialize_quiz(row)

    def get_quiz_session(self, quiz_id: int) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM quiz_sessions WHERE id = ?", (quiz_id,)).fetchone()
            return self._serialize_quiz(row) if row else None

    def complete_quiz_session(
        self,
        *,
        quiz_id: int,
        answers: Dict[str, int],
        score_percent: float,
        correct_questions: int,
        weak_topic_ids: List[int],
        ai_feedback: str,
    ) -> Dict[str, Any]:
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE quiz_sessions
                SET answers_json = ?, score_percent = ?, correct_questions = ?,
                    weak_topic_ids = ?, ai_feedback = ?, status = 'completed',
                    completed_at = ?
                WHERE id = ?
                """,
                (
                    json.dumps(answers),
                    round(score_percent, 1),
                    correct_questions,
                    json.dumps(weak_topic_ids),
                    ai_feedback,
                    now,
                    quiz_id,
                ),
            )
            row = conn.execute("SELECT * FROM quiz_sessions WHERE id = ?", (quiz_id,)).fetchone()
            return self._serialize_quiz(row)

    # ---------- Chat Messages ----------
    def list_chat_messages(self, doc_id: int, limit: int = 50) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT m.id, m.document_id, m.topic_id, m.role, m.content,
                       m.citations, m.in_document, m.image_paths, m.created_at,
                       t.title AS topic_title
                FROM chat_messages m
                LEFT JOIN topics t ON t.id = m.topic_id
                WHERE m.document_id = ?
                ORDER BY m.id ASC
                LIMIT ?
                """,
                (doc_id, limit),
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "document_id": r["document_id"],
                    "topic_id": r["topic_id"],
                    "topic_title": r["topic_title"],
                    "role": r["role"],
                    "content": r["content"],
                    "citations": json.loads(r["citations"] or "[]"),
                    "in_document": bool(r["in_document"]),
                    "image_paths": json.loads(r["image_paths"] or "[]") if "image_paths" in r.keys() else [],
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    def add_chat_message(
        self,
        *,
        document_id: int,
        role: str,
        content: str,
        topic_id: Optional[int] = None,
        citations: Optional[List[str]] = None,
        in_document: bool = True,
        image_paths: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        now = utc_now_iso()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO chat_messages (
                    document_id, topic_id, role, content, citations, in_document, image_paths, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    topic_id,
                    role,
                    content,
                    json.dumps(citations or [], ensure_ascii=False),
                    1 if in_document else 0,
                    json.dumps(image_paths or [], ensure_ascii=False),
                    now,
                ),
            )
            msg_id = cur.lastrowid
            row = conn.execute(
                """
                SELECT m.id, m.document_id, m.topic_id, m.role, m.content,
                       m.citations, m.in_document, m.image_paths, m.created_at,
                       t.title AS topic_title
                FROM chat_messages m
                LEFT JOIN topics t ON t.id = m.topic_id
                WHERE m.id = ?
                """,
                (msg_id,),
            ).fetchone()
            return {
                "id": row["id"],
                "document_id": row["document_id"],
                "topic_id": row["topic_id"],
                "topic_title": row["topic_title"],
                "role": row["role"],
                "content": row["content"],
                "citations": json.loads(row["citations"] or "[]"),
                "in_document": bool(row["in_document"]),
                "image_paths": json.loads(row["image_paths"] or "[]") if "image_paths" in row.keys() else [],
                "created_at": row["created_at"],
            }

    def clear_chat_messages(self, doc_id: int) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM chat_messages WHERE document_id = ?", (doc_id,))
        shutil.rmtree(self.media_dir / f"doc_{doc_id}" / "chat", ignore_errors=True)

    # ---------- Global Dashboard Stats ----------
    def get_dashboard_stats(self) -> Dict[str, Any]:
        with self.connect() as conn:
            doc_count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            topic_stats = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_topics,
                    SUM(CASE WHEN status = 'mastered' THEN 1 ELSE 0 END) AS mastered_topics,
                    SUM(CASE WHEN status = 'weak' THEN 1 ELSE 0 END) AS weak_topics,
                    COALESCE(AVG(CASE WHEN attempts > 0 THEN mastery_score END), 0) AS avg_mastery
                FROM topics
                """
            ).fetchone()
            quiz_count = conn.execute(
                "SELECT COUNT(*) FROM quiz_sessions WHERE status = 'completed'"
            ).fetchone()[0]

            return {
                "document_count": int(doc_count or 0),
                "total_topics": int(topic_stats["total_topics"] or 0),
                "mastered_topics": int(topic_stats["mastered_topics"] or 0),
                "weak_topics": int(topic_stats["weak_topics"] or 0),
                "avg_mastery": round(float(topic_stats["avg_mastery"] or 0), 1),
                "completed_quizzes": int(quiz_count or 0),
            }


db = Database()
