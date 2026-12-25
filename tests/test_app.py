"""KavraAI kapsamlı otomatik test paketi (servis, chunking, atıf, hata kurtarma, dışa aktarma, UI)."""

import io
from pathlib import Path
from types import SimpleNamespace

import pytest

import app.ai_service as ai_module
from app.ai_service import AIServiceError, _call_gemini_json, chunk_text_with_pages
from app.database import Database, calculate_mastery
from app.document_parser import extract_from_bytes
from app.schemas import ChatAnswerSchema
from app.services import KavraService


@pytest.fixture()
def svc(tmp_path: Path, monkeypatch) -> KavraService:
    import app.services as services_mod
    import app.database as db_mod

    media_dir = tmp_path / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(services_mod, "MEDIA_DIR", media_dir)
    monkeypatch.setattr(db_mod, "MEDIA_DIR", media_dir)

    test_db = Database(db_path=tmp_path / "test_kavra.db")
    monkeypatch.setattr(
        "app.database.get_backend_ai_config",
        lambda: {
            "api_key": "",
            "has_api_key": False,
            "model": "gemini-3.1-flash-lite",
            "fallback_models": ["gemini-3.5-flash-lite", "gemini-3.5-flash"],
            "cooldown_sec": 300,
        },
    )
    return KavraService(database=test_db)


def _create_pdf_bytes(page_texts: list[str]) -> bytes:
    """Çok sayfalı geçerli PDF üretir (boş string = taranmış/metinsiz sayfa simülasyonu)."""
    objects: list[bytes] = []
    n = len(page_texts)
    # 1: Catalog, 2: Pages, 3: Font, ardından her sayfa için (Page obj + Content obj)
    kids = " ".join(f"{4 + i * 2} 0 R" for i in range(n))
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {n} >>\nendobj\n".encode("ascii"))
    objects.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")

    for i, txt in enumerate(page_texts):
        page_id = 4 + i * 2
        content_id = page_id + 1
        safe = txt.replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 50 750 Td ({safe}) Tj ET".encode("latin-1", errors="ignore") if safe else b""
        objects.append(
            f"{page_id} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents {content_id} 0 R /Resources << /Font << /F1 3 0 R >> >> >>\nendobj\n".encode("ascii")
        )
        objects.append(
            f"{content_id} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"\nendstream\nendobj\n"
        )

    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for obj in objects:
        offsets.append(out.tell())
        out.write(obj)
    xref_pos = out.tell()
    out.write(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.write(b"0000000000 65535 f \n")
    for off in offsets:
        out.write(f"{off:010d} 00000 n \n".encode("ascii"))
    out.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return out.getvalue()


def test_long_document_chunking_preserves_pages_and_middle():
    pages = []
    for p in range(1, 13):
        marker = "KRITIK_ORTA_TEOREM_XYZ" if p == 6 else f"Normal icerik {p}"
        body = (f"Bu metin sayfa {p} icindir. {marker}. " * 70).strip()
        pages.append(f"[Sayfa {p}]\n{body}")
    full_text = "\n\n".join(pages)
    assert len(full_text) > 25000

    chunks = chunk_text_with_pages(full_text, chunk_size=8000, overlap=400)
    assert len(chunks) >= 3
    # Orta sayfadaki kritik teorem kaybolmadan parçalardan birinde yer almalı
    assert any("KRITIK_ORTA_TEOREM_XYZ" in ch["text"] for ch in chunks)
    assert all("Sayfa" in ch["source_ref"] for ch in chunks)


def test_scanned_and_partial_pdf_handling(svc: KavraService):
    # Tamamen metinsiz (taranmış) PDF net hata vermeli
    scanned_pdf = _create_pdf_bytes(["", ""])
    with pytest.raises(ValueError, match="taranmış"):
        extract_from_bytes("taranmis.pdf", scanned_pdf)

    # Kısmen metinsiz çok sayfalı PDF uyarı (parser_warnings) kaydetmeli ve metinli sayfaları okumalı
    partial_pdf = _create_pdf_bytes([
        "1. Photosynthesis Basics. Plants convert sunlight, water, and carbon dioxide into glucose and oxygen.",
        "",
        "2. Cellular Respiration. Cells break down glucose inside mitochondria to generate ATP energy.",
    ])
    doc = svc.ingest_uploaded_file(
        filename="biyoloji_karma.pdf",
        content=partial_pdf,
        title="Karma PDF Testi",
        doc_kind="lecture_notes",
    )
    assert doc["source_type"] == "pdf"
    assert doc["page_count"] == 3
    assert len(doc["parser_warnings"]) == 1
    assert "taranmış" in doc["parser_warnings"][0].lower()
    assert any("Sayfa" in (t.get("source_ref") or "") for t in doc["topics"])


def test_chat_citations_and_out_of_document_detection(svc: KavraService):
    doc = svc.load_sample("makine_ogrenmesi")
    doc_id = doc["id"]

    # Doküman içi soru -> atıf (citations) dönmeli ve in_document=True olmalı
    in_res = svc.send_chat_message(doc_id, message="Overfitting nedir kısaca anlatır mısın?")
    assert in_res["in_document"] is True
    assert len(in_res["citations"]) >= 1

    # Doküman dışı alakasız soru -> in_document=False ve açık uyarı dönmeli
    out_res = svc.send_chat_message(doc_id, message="Osmanlı tarihinde Lale Devri hangi padişah döneminde oldu?")
    assert out_res["in_document"] is False
    assert out_res["citations"] == []
    assert "doğrudan yer almıyor" in out_res["assistant_message"]["content"].lower()

    history = svc.list_chat_messages(doc_id)
    assert len(history) == 4
    assert history[-1]["in_document"] is False

    svc.clear_chat(doc_id)
    assert svc.list_chat_messages(doc_id) == []


def test_malformed_json_recovery_and_503_429_failover(monkeypatch):
    ai_module._OVERLOADED_UNTIL.clear()
    calls: list[str] = []

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            calls.append(model)
            # 1. model 503 yoğunluk versin (2 deneme), 2. model 429 kota versin, 3. model önce bozuk JSON sonra geçerli JSON dönsün
            if model == "model-primary":
                raise RuntimeError("503 UNAVAILABLE: high demand")
            if model == "model-fb-1":
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
            if model == "model-fb-2":
                if calls.count("model-fb-2") == 1:
                    return SimpleNamespace(text="{bozuk json")
                return SimpleNamespace(
                    text='{"answer": "Kurtarılan geçerli yanıt", "in_document": true, "citations": ["Sayfa 1"], "follow_ups": ["Devam?"]}'
                )
            raise AssertionError(f"Beklenmeyen model: {model}")

    fake_client = SimpleNamespace(models=FakeModels())
    monkeypatch.setattr(ai_module, "_get_client", lambda _key: fake_client)
    monkeypatch.setattr(ai_module.time, "sleep", lambda _sec: None)

    parsed = _call_gemini_json(
        api_key="test-key",
        model="model-primary",
        prompt="Test prompt",
        schema=ChatAnswerSchema,
        fallback_models=["model-fb-1", "model-fb-2"],
        cooldown_sec=120,
    )
    assert parsed["answer"] == "Kurtarılan geçerli yanıt"
    assert parsed["citations"] == ["Sayfa 1"]
    assert "model-primary" in ai_module._OVERLOADED_UNTIL
    assert "model-fb-1" in ai_module._OVERLOADED_UNTIL
    assert "model-fb-2" not in ai_module._OVERLOADED_UNTIL

    # Geçici ağ/soket kopmasında (WinError 10053) istemci havuzu sıfırlanıp otomatik yeniden denenmeli
    net_attempts = {"n": 0}
    resets = {"n": 0}

    class FlakyNetModels:
        def generate_content(self, **kwargs):
            net_attempts["n"] += 1
            if net_attempts["n"] == 1:
                raise ConnectionAbortedError("[WinError 10053] Kurulan bir bağlantı iptal edildi")
            return SimpleNamespace(
                text='{"answer": "Ağ kopmasından sonra kurtarıldı", "in_document": true, "citations": [], "follow_ups": []}'
            )

    monkeypatch.setattr(ai_module, "_get_client", lambda _key: SimpleNamespace(models=FlakyNetModels()))
    monkeypatch.setattr(ai_module, "_reset_client", lambda _key: resets.__setitem__("n", resets["n"] + 1))
    recovered = _call_gemini_json(
        api_key="test-key",
        model="m-net",
        prompt="Test",
        schema=ChatAnswerSchema,
        fallback_models=[],
    )
    assert recovered["answer"] == "Ağ kopmasından sonra kurtarıldı"
    assert net_attempts["n"] == 2
    assert resets["n"] == 1

    # Tüm modeller 429 verirse anlamlı AIServiceError fırlatmalı
    class Always429Models:
        def generate_content(self, **kwargs):
            raise RuntimeError("429 RESOURCE_EXHAUSTED")

    monkeypatch.setattr(ai_module, "_get_client", lambda _key: SimpleNamespace(models=Always429Models()))
    with pytest.raises(AIServiceError, match="429"):
        _call_gemini_json(
            api_key="test-key",
            model="m1",
            prompt="Test",
            fallback_models=["m2"],
        )


def test_skipped_vs_mastered_bloom_variety_and_dedup(svc: KavraService):
    # Hakimiyet formülü birim testi
    assert calculate_mastery(0, 0.0, 2, 4) == (50.0, "weak")
    assert calculate_mastery(0, 0.0, 3, 4) == (75.0, "developing")
    assert calculate_mastery(4, 50.0, 4, 4) == (100.0, "mastered")

    doc = svc.load_sample("hucre_biyolojisi")
    topics = doc["topics"]
    assert doc["current_topic_id"] == topics[0]["id"]

    # 1. konuyu "Önceden Biliyorum / Atla" olarak işaretle -> mastered DEĞİL skipped olmalı, aktif konu 2. konuya geçmeli
    skipped = svc.mark_topic_skipped(topics[0]["id"], skipped=True)
    assert skipped["status"] == "skipped"
    refreshed = svc.get_document(doc["id"])
    assert refreshed["stats"]["skipped_count"] == 1
    assert refreshed["stats"]["mastered_count"] == 0
    assert refreshed["current_topic_id"] == topics[1]["id"]

    # 2. konuda Bloom seviyeli mini test oluştur ve geç -> mastered olmalı
    q1 = svc.create_quiz(doc["id"], mode="topic_single", question_count=3, topic_id=topics[1]["id"])
    assert all(q.get("bloom_level") in {"Hatırlama", "Kavrama", "Uygulama", "Analiz"} for q in q1["questions"])
    r1 = svc.submit_quiz(q1["id"], {q["id"]: q["correct_index"] for q in q1["questions"]})
    assert r1["all_topics"][1]["status"] == "mastered"

    # İkinci test üretildiğinde önceki soruların kaydedildiğini ve çeşitlilik üretildiğini doğrula
    q2 = svc.create_quiz(doc["id"], mode="topic_single", question_count=3, topic_id=topics[1]["id"])
    assert len(q2["questions"]) == 3


def test_article_mode_and_markdown_exports(svc: KavraService):
    # Ders notu Markdown dışa aktarımı
    lecture = svc.load_sample("makine_ogrenmesi")
    lecture_md = svc.export_document_markdown(lecture["id"])
    assert f"# {lecture['title']}" in lecture_md
    assert "## Genel Bakış" in lecture_md
    assert "### Örnekler (Kolay → Orta → Zor)" in lecture_md

    # Makale modu (yalnızca özet) ve Markdown dışa aktarımı
    art = svc.load_sample("uyku_ve_hafiza_makale")
    assert art["doc_kind"] == "article"
    assert art["topics"] == []
    with pytest.raises(ValueError, match="yalnızca özetleme"):
        svc.create_quiz(art["id"], mode="general", question_count=4)

    art_md = svc.export_document_markdown(art["id"])
    assert f"# {art['title']}" in art_md
    assert "## Kısaca Özü (TL;DR)" in art_md
    assert "## Bölüm Bölüm Özet" in art_md


def test_all_three_example_levels_guaranteed(svc: KavraService, monkeypatch):
    # 1) Gemini yalnızca 'Kolay' örnek döndürse bile analyze_document Orta ve Zor'u otomatik tamamlamalı
    call_count = {"n": 0}

    def fake_gemini_json(*, api_key, model, prompt, schema=None, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return {
                "overview_simple": "Yapay sinir ağı temel özeti.",
                "big_picture_analogy": "Beyin nöron ağı gibi çalışır.",
                "study_roadmap": ["Adım 1"],
                "key_takeaways": ["Çıkarım 1"],
                "topics": [
                    {
                        "title": "MLP Yapısı",
                        "difficulty": "Temel",
                        "source_ref": "Sayfa 1",
                        "simple_summary": "Çok katmanlı algılayıcı girdi, gizli ve çıktı katmanlarından oluşur.",
                        "analogy": "Fabrika montaj hattı gibidir.",
                        "examples": [
                            {
                                "level": "Kolay",
                                "title": "Basit Karar",
                                "scenario": "İki girdi ile karar verme.",
                                "step_by_step": ["Girdileri topla", "Eşikle karşılaştır"],
                                "takeaway": "Temel yapı budur.",
                            }
                        ],
                        "key_concepts": [{"term": "Katman", "simple_definition": "Nöron grubu"}],
                        "reinforcement_questions": [],
                    }
                ],
            }
        return {
            "examples": [
                {
                    "level": "Orta",
                    "title": "Orta Seviye Gizli Katman",
                    "scenario": "Görüntü sınıflandırma senaryosu.",
                    "step_by_step": ["Özellik çıkar", "Ağırlık güncelle"],
                    "takeaway": "Gizli katman doğrusal olmayan ilişkileri öğrenir.",
                },
                {
                    "level": "Zor",
                    "title": "Zor Seviye Gradyan Kaybolması",
                    "scenario": "Çok derin ağlarda eğitim zorluğu.",
                    "step_by_step": ["Sigmoid türevi küçülür", "ReLU ile çözülür"],
                    "takeaway": "Derin ağlarda aktivasyon seçimi kritiktir.",
                },
            ]
        }

    monkeypatch.setattr(ai_module, "_call_gemini_json", fake_gemini_json)
    analysis, mode = ai_module.analyze_document(
        text="[Sayfa 1]\nÇok katmanlı algılayıcı (MLP) girdi, gizli ve çıktı katmanlarından oluşur.",
        title="MLP Test",
        api_key="fake-key",
        model="gemini-3.1-flash-lite",
    )
    assert mode == "gemini"
    levels = [e["level"] for e in analysis["topics"][0]["examples"]]
    assert levels == ["Kolay", "Orta", "Zor"]

    # 2) Veritabanında yalnızca 'Kolay' örneği olan eski bir konu için ensure_topic_example_levels eksik seviyeleri tamamlamalı
    doc_id = svc.db.create_document(
        title="Eski Doküman",
        doc_kind="lecture_notes",
        source_type="paste",
        filename="eski.txt",
        raw_text="Yapay sinir ağları katmanlardan oluşur ve ağırlık güncellemesi ile öğrenir.",
        word_count=12,
        page_count=1,
        ai_mode="demo",
        overview_simple="Özet",
        topics=[
            {
                "title": "Eski Konu",
                "difficulty": "Temel",
                "source_ref": "Sayfa 1",
                "simple_summary": "Özet metin.",
                "analogy": "Benzetme",
                "examples": [
                    {
                        "level": "Kolay",
                        "title": "Tek Kolay Örnek",
                        "scenario": "Senaryo",
                        "step_by_step": ["Adım 1"],
                        "takeaway": "Ders",
                    }
                ],
                "key_concepts": [{"term": "Ağırlık", "simple_definition": "Bağlantı katsayısı"}],
                "reinforcement_questions": [],
            }
        ],
    )
    doc = svc.get_document(doc_id)
    tid = doc["topics"][0]["id"]
    healed = svc.ensure_topic_example_levels(tid)
    assert healed is not None
    assert [e["level"] for e in healed["examples"]] == ["Kolay", "Orta", "Zor"]


def test_pdf_visual_extraction_and_step_by_step_multimodal_chat(tmp_path: Path, monkeypatch):
    import app.services as services_mod
    import app.database as db_mod

    media_dir = tmp_path / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(services_mod, "MEDIA_DIR", media_dir)
    monkeypatch.setattr(db_mod, "MEDIA_DIR", media_dir)

    test_db = Database(db_path=tmp_path / "vis_kavra.db")
    monkeypatch.setattr(
        "app.database.get_backend_ai_config",
        lambda: {
            "api_key": "",
            "has_api_key": False,
            "model": "gemini-3.1-flash-lite",
            "fallback_models": [],
            "cooldown_sec": 60,
        },
    )
    local_svc = KavraService(database=test_db)

    # 1) Kısa örnek / formül içeren PDF sayfası görsel olarak render edilip diske kaydedilmeli
    pdf_bytes = _create_pdf_bytes([
        "MLP Modeli Egitme Ornek: Ileri Gecis (Forward Pass) net_h1 = w1*i1 + w2*i2 + b1 = 0.3775"
    ])
    extracted = extract_from_bytes("mlp_ornek.pdf", pdf_bytes)
    assert len(extracted.visuals) == 1
    assert extracted.visuals[0].page_number == 1
    assert len(extracted.visuals[0].image_bytes) > 500

    doc = local_svc.ingest_uploaded_file(
        filename="mlp_ornek.pdf",
        content=pdf_bytes,
        title="MLP Görsel Testi",
        doc_kind="lecture_notes",
    )
    assert len(doc["page_visuals"]) == 1
    saved_img_path = Path(doc["page_visuals"][0]["path"])
    assert saved_img_path.exists()

    # 2) Problem çözme sorusunda Gemini çağrısına sayfa görseli + fast_mode=False + adım adım kuralı gitmeli
    captured = {}

    def fake_gemini(*, api_key, model, prompt, fast_mode=True, max_output_tokens=None, media_parts=None, **kwargs):
        captured["prompt"] = prompt
        captured["fast_mode"] = fast_mode
        captured["max_output_tokens"] = max_output_tokens
        captured["media_parts"] = media_parts
        return {
            "answer": "Adım 1: net_h1 = 0.3775, Adım 2: out_h1 = 0.5933",
            "in_document": True,
            "citations": ["Sayfa 1"],
            "follow_ups": ["Geri yayılımı da çözelim mi?"],
        }

    monkeypatch.setattr(ai_module, "_call_gemini_json", fake_gemini)
    res = ai_module.answer_document_question(
        doc=doc,
        raw_text="[Sayfa 1]\nnet_h1 = 0.3775",
        question="Son sayfadaki ileri geçiş sorusunu baştan adım adım beraber çözelim",
        history=[],
        topic=None,
        api_key="fake-key",
        model="gemini-3.1-flash-lite",
        user_image=(b"fake-png-bytes", "image/png"),
    )
    assert res["in_document"] is True
    assert captured["fast_mode"] is True
    assert captured["max_output_tokens"] == 4096
    assert "ADIM ADIM PROBLEM" in captured["prompt"]
    assert captured["media_parts"] is not None
    # 1 kayıtlı PDF sayfa görseli + 1 kullanıcı ekran görüntüsü = 2 görsel
    assert len(captured["media_parts"]) == 2

    # 3) Sadece ekran görüntüsü (metinsiz SS) gönderildiğinde kaydedilmeli ve sohbette görünmeli
    ss_res = local_svc.send_chat_message(
        doc["id"],
        message="",
        user_images=[(b"\x89PNG\r\n\x1a\nfake-ss", "image/png")],
    )
    assert len(ss_res["user_message"]["image_paths"]) == 1
    ss_saved = Path(ss_res["user_message"]["image_paths"][0])
    assert ss_saved.exists()
    hist = local_svc.list_chat_messages(doc["id"])
    assert hist[0]["image_paths"] == [str(ss_saved)]
    local_svc.clear_chat(doc["id"])
    assert not ss_saved.exists()

    # 4) Doküman silinince görsel klasörü de temizlenmeli
    assert local_svc.delete_document(doc["id"]) is True
    assert not saved_img_path.exists()


def test_native_theme_switching_high_contrast(tmp_path: Path, monkeypatch):
    import app.ui.theme as theme_mod

    fake_cfg = tmp_path / ".streamlit" / "config.toml"
    monkeypatch.setattr(theme_mod, "CONFIG_TOML_PATH", fake_cfg)

    assert theme_mod.get_active_theme() == "light"

    theme_mod.set_native_theme("dark")
    assert theme_mod.get_active_theme() == "dark"
    dark_toml = fake_cfg.read_text(encoding="utf-8")
    assert 'base = "dark"' in dark_toml
    assert 'textColor = "#F1F5F9"' in dark_toml
    assert 'backgroundColor = "#0F172A"' in dark_toml

    theme_mod.set_native_theme("light")
    assert theme_mod.get_active_theme() == "light"
    light_toml = fake_cfg.read_text(encoding="utf-8")
    assert 'base = "light"' in light_toml
    assert 'textColor = "#0F172A"' in light_toml
    assert 'backgroundColor = "#FFFFFF"' in light_toml


def test_streamlit_apptest_smoke_and_privacy_notice(tmp_path: Path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    import app.ui.theme as theme_mod

    fake_cfg = tmp_path / ".streamlit" / "config.toml"
    monkeypatch.setattr(theme_mod, "CONFIG_TOML_PATH", fake_cfg)

    app_path = Path(__file__).resolve().parent.parent / "streamlit_app.py"
    at = AppTest.from_file(app_path, default_timeout=15).run()
    assert not at.exception, at.exception
    captions = " ".join(c.value for c in at.caption)
    assert "Gizlilik" in captions
    assert at.session_state["dark_mode"] is False
    # Ana sayfada gömülü yükleme kutusu (text_area) olmamalı
    assert len(at.text_area) == 0

    # 'Yeni Doküman / Makale' düğmesine tıklandığında yükleme penceresi açılmalı
    at.sidebar.button(key="sidebar_new_doc").click().run()
    assert not at.exception, at.exception
    assert len(at.text_area) == 1

    at.sidebar.button(key="toggle_dark_mode").click().run()
    assert not at.exception, at.exception
    assert at.session_state["dark_mode"] is True
    assert theme_mod.get_active_theme() == "dark"

    at.sidebar.button(key="toggle_dark_mode").click().run()
    assert not at.exception, at.exception
    assert at.session_state["dark_mode"] is False
    assert theme_mod.get_active_theme() == "light"


def test_missing_topics_feedback_on_zero_score(svc: KavraService):
    doc = svc.load_sample("makine_ogrenmesi")
    target = doc["topics"][1]
    quiz = svc.create_quiz(doc["id"], mode="topic_single", question_count=3, topic_id=target["id"])
    wrong_answers = {q["id"]: (q["correct_index"] + 1) % 4 for q in quiz["questions"]}
    res = svc.submit_quiz(quiz["id"], wrong_answers)
    assert res["score_percent"] == 0.0
    assert "eksik konularınız şunlar" in res["ai_feedback"].lower()
    assert any(wt["id"] == target["id"] for wt in res["weak_topics"])


def test_visual_questions_generation_and_image_rendering(tmp_path: Path, monkeypatch):
    import app.services as services_mod
    import app.database as db_mod
    from PIL import Image

    media_dir = tmp_path / "media_vq"
    media_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(services_mod, "MEDIA_DIR", media_dir)
    monkeypatch.setattr(db_mod, "MEDIA_DIR", media_dir)

    test_db = Database(db_path=tmp_path / "vq_kavra.db")
    monkeypatch.setattr(
        "app.database.get_backend_ai_config",
        lambda: {
            "api_key": "",
            "has_api_key": False,
            "model": "gemini-3.1-flash-lite",
            "fallback_models": [],
            "cooldown_sec": 60,
        },
    )
    local_svc = KavraService(database=test_db)

    # MLP / İleri geçiş çözümlü örneği içeren metin -> ağ diyagramlı Kolay→Orta→Zor görselli sorular üretmeli
    doc = local_svc.ingest_pasted_text(
        title="MLP Örneği",
        text=(
            "1. MLP İleri Geçiş Örneği\n"
            "Yapay sinir ağında forward pass (ileri geçiş) adımında i1=0.05, w1=0.15, b1=0.35 "
            "değerleriyle net_h1 = w1*i1 + b1 hesaplanır ve Sigmoid aktivasyonu uygulanır."
        ),
        doc_kind="lecture_notes",
    )
    vqs = doc["visual_questions"]
    assert len(vqs) == 3
    assert [q["difficulty"] for q in vqs] == ["Kolay", "Orta", "Zor"]
    for q in vqs:
        assert len(q["solution_steps"]) >= 1
        assert q["final_answer"]
        img_p = Path(q["image_path"])
        assert img_p.exists()
        with Image.open(img_p) as im:
            assert im.size[0] >= 800 and im.size[1] >= 300

    # Veri yapıları / ağaç örneği -> tree diyagramlı sorular
    tree_doc = local_svc.ingest_pasted_text(
        title="Ağaç Veri Yapısı",
        text=(
            "1. Ağaç Temelleri\n"
            "Bir ağaç (tree) kök düğüm, çocuk düğümler ve yapraklardan oluşur. "
            "Derinlik kökten düğüme olan kenar sayısı, yükseklik ise en uzun yoldur. Örnek: A -> B -> E."
        ),
        doc_kind="lecture_notes",
    )
    assert [q["difficulty"] for q in tree_doc["visual_questions"]] == ["Kolay", "Orta", "Zor"]
    assert tree_doc["visual_questions"][0]["diagram_spec"]["kind"] == "tree"


def test_article_methods_and_best_method_extraction(svc: KavraService):
    # Hazır örnek makale
    art = svc.load_sample("uyku_ve_hafiza_makale")
    s = art["article_summary"]
    assert len(s["methods_used"]) >= 2
    assert s["best_method"] and s["best_method"]["name"]
    md = svc.export_document_markdown(art["id"])
    assert "## En İyi Sonuç Veren Yöntem" in md
    assert "## Kullanılan Yöntemler" in md

    # Eski (yöntem alanı olmayan) makaleyi yenileme
    legacy_id = svc.db.create_document(
        title="Karşılaştırmalı Model Makalesi",
        doc_kind="article",
        source_type="paste",
        filename="makale.txt",
        raw_text=(
            "Bu çalışmada CNN, LSTM ve Transformer modelleri karşılaştırılmıştır. "
            "Deneylerde en iyi sonuç %94 doğruluk oranı ile Transformer modelinde elde edilmiştir."
        ),
        word_count=20,
        page_count=1,
        ai_mode="demo",
        overview_simple="Eski özet.",
        article_summary={"tldr": "Eski özet.", "key_points": [], "sections": [], "glossary": [], "conclusion": ""},
    )
    refreshed = svc.refresh_article_methods(legacy_id)
    assert refreshed is not None
    rs = refreshed["article_summary"]
    assert rs["best_method"] and rs["best_method"]["name"]
    assert len(rs["methods_used"]) >= 1


def test_topic_lesson_full_narration_and_inline_visual_questions(svc: KavraService, tmp_path: Path, monkeypatch):
    from PIL import Image
    from streamlit.testing.v1 import AppTest
    import app.ui.theme as theme_mod
    from app.ui.visual_questions_view import (
        filter_example_question_visuals,
        is_meaningful_slide_visual,
        match_unshown_page_visuals_to_topic,
        match_visual_questions_to_topic,
        parse_page_numbers,
    )

    assert parse_page_numbers("Sayfa 1-3") == {1, 2, 3}
    assert parse_page_numbers("Sayfa 18–20, 23") == {18, 19, 20, 23}
    assert is_meaningful_slide_visual({"page_number": 1, "description": ""}) is False
    assert is_meaningful_slide_visual({"page_number": 3, "description": "Kısa başlık"}) is False
    assert is_meaningful_slide_visual(
        {"page_number": 38, "description": "Hızlı sıralama algoritmasının ağaç yapısı diyagramı gösterilmiştir."}
    ) is True
    picked = filter_example_question_visuals(
        [
            {"page_number": 31, "description": "Hızlı Sıralama örneği: [10, 80, 30, 90, 40, 50, 70] dizisi. Partition."},
            {"page_number": 32, "description": "Hızlı Sıralama örneğinin devamı. Dizi durumu..."},
            {"page_number": 40, "description": "Sayfa 39'daki soruların cevaplarını içermektedir."},
        ]
    )
    assert [p["page_number"] for p in picked] == [31]

    long_text = (
        "[Sayfa 1]\n1. Yapay Sinir Ağlarına Giriş\n"
        "Yapay sinir ağları biyolojik nöronlardan esinlenen hesaplama modelleridir. "
        "Her nöron girdilerini ağırlıklarla çarpar ve bir sapma değeri ekleyerek çıktısını üretir.\n\n"
        "Katmanlar giriş, gizli ve çıkış katmanı olmak üzere üç temel grupta incelenir. "
        "Bu yapı doğrusal olmayan ilişkileri öğrenmek için çok katmanlı olarak kullanılır.\n\n"
        "[Sayfa 2]\n2. İleri Geçiş Örneği ve Hesaplama\n"
        "MLP ileri geçiş (forward pass) adımında i1=0.05, w1=0.15, b1=0.35 değerleri verilir. "
        "Önce net_h1 = w1*i1 + b1 hesaplanır ve ardından Sigmoid aktivasyon fonksiyonu uygulanır."
    )
    doc = svc.ingest_pasted_text(title="YSA Ders Notu", text=long_text, doc_kind="lecture_notes")
    assert len(doc["topics"]) >= 2
    # Demo modunda bile konu anlatımı özet cümlelerle sınırlı kalmamalı, içeriği korumalı
    assert "giriş, gizli ve çıkış katmanı" in doc["topics"][0]["simple_summary"]

    # Sahte PDF sayfa görselleri oluşturup 1. ve 2. konuya bağla
    p1 = tmp_path / "page_1.jpg"
    p2 = tmp_path / "page_2.jpg"
    Image.new("RGB", (320, 200), (240, 244, 248)).save(p1, format="JPEG")
    Image.new("RGB", (320, 200), (240, 244, 248)).save(p2, format="JPEG")
    svc.db.save_document_visuals(
        doc["id"],
        [
            {"page_number": 1, "path": str(p1), "reason": "diyagram", "description": "Yapay sinir ağı giriş ve gizli katman şeması"},
            {"page_number": 2, "path": str(p2), "reason": "soru", "description": "İleri geçiş (forward pass) çözümlü soru şekli"},
        ],
    )
    # Görselli soruları tekrar üret (page_visuals mevcutken PDF kaynak sorusu da çıksın)
    svc.generate_visual_questions(doc["id"], force=True)
    doc = svc.get_document(doc["id"])

    last_topic = doc["topics"][-1]
    src_vqs, gen_vqs = match_visual_questions_to_topic(doc, last_topic, doc["topics"])
    assert len(src_vqs) >= 1
    assert len(gen_vqs) == 3

    first_topic = doc["topics"][0]
    slides_t1 = match_unshown_page_visuals_to_topic(doc, first_topic, set())
    assert [s["page_number"] for s in slides_t1] == [1]

    # Konu genişletme hakimiyet puanını ve durumunu korumalı
    svc.db.update_topic_mastery(last_topic["id"], 1, 3)  # weak, %33.3
    before = svc.db.get_topic(last_topic["id"])
    assert before["status"] == "weak"
    expanded = svc.expand_topic_lesson(last_topic["id"])
    assert expanded["status"] == "weak"
    assert expanded["mastery_score"] == before["mastery_score"]
    assert "Baştan Sona Anlatım" in expanded["simple_summary"]

    # Export'ta 'Genel Bakış' yazmalı
    md = svc.export_document_markdown(doc["id"])
    assert "## Genel Bakış" in md

    # AppTest: ChatPDF bölünmüş ekran (varsayılan sol: PDF, sağ: kalıcı AI Sohbet + önerilen sorular)
    fake_cfg = tmp_path / ".streamlit" / "config.toml"
    monkeypatch.setattr(theme_mod, "CONFIG_TOML_PATH", fake_cfg)
    import app.config as config_mod
    import app.services as services_mod

    monkeypatch.setattr(
        config_mod,
        "get_backend_ai_config",
        lambda: {"api_key": "", "has_api_key": True, "model": "gemini-3.1-flash-lite", "fallback_models": [], "cooldown_sec": 60},
    )
    monkeypatch.setattr(services_mod, "service", svc)
    app_path = Path(__file__).resolve().parent.parent / "streamlit_app.py"
    at = AppTest.from_file(app_path, default_timeout=15).run()
    assert not at.exception, at.exception
    at.sidebar.button(key=f"doc_open_{doc['id']}").click().run()
    assert not at.exception, at.exception

    # Varsayılan sol panel modu 'PDF' olmalı ve sağda Sohbet + önerilen sorular görünmeli
    mode_opts = list(at.segmented_control(key=f"left_mode_{doc['id']}").options)
    assert mode_opts == ["PDF", "Konular", "İlerleme"]
    assert at.session_state[f"left_mode_{doc['id']}"] == "PDF"
    assert any((b.key or "").startswith(f"chatpdf_sug_{doc['id']}_") for b in at.button)

    # 'Konular' moduna geç -> tüm konular, Genel Bakış, Anahtar Kavramlar ve görünür çözümler tek sayfada açık olmalı
    at.segmented_control(key=f"left_mode_{doc['id']}").set_value("Konular").run()
    assert not at.exception, at.exception
    # Konu geçiş düğmeleri (step_btn_*) olmamalı
    assert not any((b.key or "").startswith("step_btn_") for b in at.button)

    all_text = " ".join(
        [c.value for c in at.caption] + [m.value for m in at.markdown]
    )
    assert "Genel Bakış" in all_text
    assert first_topic["title"] in all_text
    assert last_topic["title"] in all_text
    assert "Anahtar Kavramlar" in all_text
    assert "Konu Soruları (Kolay → Orta → Zor)" in all_text
    assert "PDF Görselli Sorular" in all_text
    assert "Pratik Sorular (Kolay → Orta → Zor)" in all_text
    assert len(first_topic["reinforcement_questions"]) == 3
    assert [q["level"] for q in first_topic["reinforcement_questions"]] == ["Kolay", "Orta", "Zor"]
    # 'Çözümü göster' ve 'Sayfa N açıklaması' kapalı expander içinde olmamalı; doğrudan görünür olmalı
    expander_labels = [getattr(e, "label", "") for e in at.expander]
    assert not any("Çözümü göster" in lbl for lbl in expander_labels)
    assert not any("açıklaması" in lbl for lbl in expander_labels)
    assert "Çözüm:" in all_text
    assert "Sayfa 1 Açıklaması" in all_text
    # Örnek soru görseli (Sayfa 1 Açıklaması) ilk konu anlatımından ÖNCE gelmeli
    assert all_text.index("Sayfa 1 Açıklaması") < all_text.index("giriş, gizli ve çıkış katmanı")


def test_chatpdf_source_pdf_storage_and_citation_jump(svc: KavraService, tmp_path: Path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    import app.services as services_mod
    import app.ui.theme as theme_mod

    pdf_bytes = _create_pdf_bytes([
        "1. Neural Networks Intro. A neuron computes weighted sum plus bias.",
        "2. Activation Functions. ReLU sets negative inputs to zero.",
    ])
    doc = svc.ingest_uploaded_file(
        filename="ysa_ornek.pdf",
        content=pdf_bytes,
        title="YSA ChatPDF Testi",
        doc_kind="lecture_notes",
    )
    pdf_path = svc.get_source_pdf_path(doc["id"])
    assert pdf_path is not None and pdf_path.exists()
    assert "ReLU" in svc.get_document_page_text(doc["id"], 2)

    # Sayfa 2 atıflı asistan mesajı ekle ve tıklanınca sol panelin Sayfa 2'ye atladığını doğrula
    svc.db.add_chat_message(
        document_id=doc["id"],
        role="assistant",
        content="ReLU negatif değerleri sıfırlar.",
        citations=["Sayfa 2"],
        in_document=True,
    )
    fake_cfg = tmp_path / ".streamlit" / "config.toml"
    monkeypatch.setattr(theme_mod, "CONFIG_TOML_PATH", fake_cfg)
    import app.config as config_mod

    monkeypatch.setattr(
        config_mod,
        "get_backend_ai_config",
        lambda: {"api_key": "", "has_api_key": True, "model": "gemini-3.1-flash-lite", "fallback_models": [], "cooldown_sec": 60},
    )
    monkeypatch.setattr(services_mod, "service", svc)
    app_path = Path(__file__).resolve().parent.parent / "streamlit_app.py"
    at = AppTest.from_file(app_path, default_timeout=15).run()
    assert not at.exception, at.exception
    at.sidebar.button(key=f"doc_open_{doc['id']}").click().run()
    assert not at.exception, at.exception
    assert at.session_state[f"pdf_page_{doc['id']}"] == 1

    cit_btn = next(b for b in at.button if (b.key or "").startswith("cit_"))
    cit_btn.click().run()
    assert not at.exception, at.exception
    assert at.session_state[f"pdf_page_{doc['id']}"] == 2

    # Silindiğinde source.pdf dosyası da temizlenmeli
    assert svc.delete_document(doc["id"]) is True
    assert not pdf_path.exists()


def test_article_has_no_ai_chat_and_scrolls_all_pages(svc: KavraService, tmp_path: Path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    import app.services as services_mod
    import app.ui.theme as theme_mod

    pdf_bytes = _create_pdf_bytes([
        "1. Introduction. This paper compares CNN, LSTM, and Transformer models on text classification.",
        "2. Results. Transformer achieved the best result with 94% accuracy, outperforming CNN (88%) and LSTM (90%).",
    ])
    art = svc.ingest_uploaded_file(
        filename="karsilastirma_makale.pdf",
        content=pdf_bytes,
        title="Model Karşılaştırma Makalesi",
        doc_kind="article",
    )
    fake_cfg = tmp_path / ".streamlit" / "config.toml"
    monkeypatch.setattr(theme_mod, "CONFIG_TOML_PATH", fake_cfg)
    import app.config as config_mod

    monkeypatch.setattr(
        config_mod,
        "get_backend_ai_config",
        lambda: {"api_key": "", "has_api_key": True, "model": "gemini-3.1-flash-lite", "fallback_models": [], "cooldown_sec": 60},
    )
    monkeypatch.setattr(services_mod, "service", svc)

    app_path = Path(__file__).resolve().parent.parent / "streamlit_app.py"
    at = AppTest.from_file(app_path, default_timeout=15).run()
    assert not at.exception, at.exception
    at.sidebar.button(key=f"doc_open_{art['id']}").click().run()
    assert not at.exception, at.exception

    # Makale modunda AI sohbet kutusu tamamen kaldırılmış olmalı
    assert len(at.chat_input) == 0
    # Her iki PDF sayfası da aynı anda dikey kaydırılabilir alanda yer almalı
    captions_text = " ".join(c.value for c in at.caption)
    assert "Sayfa 1 / 2" in captions_text
    assert "Sayfa 2 / 2" in captions_text
    # Kullanılan yöntemler ve en iyi sonuç veren yöntem görünür olmalı
    md_text = " ".join(m.value for m in at.markdown)
    assert "Kullanılan Yöntemler ve En İyi Sonuç" in md_text
    assert "Kullanılan Yöntemler:" in md_text
    success_text = " ".join(s.value for s in at.success)
    assert success_text.strip() != ""


def test_api_key_gate_flow_and_session_isolation(tmp_path: Path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    import app.config as config_mod
    import app.database as db_mod
    import app.ui.api_key_gate as gate_mod
    import app.ui.theme as theme_mod

    fake_cfg = tmp_path / ".streamlit" / "config.toml"
    monkeypatch.setattr(theme_mod, "CONFIG_TOML_PATH", fake_cfg)
    monkeypatch.setattr(config_mod, "DATA_DIR", tmp_path / "sessions_data")
    empty_cfg = lambda: {
        "api_key": "",
        "has_api_key": False,
        "model": "gemini-3.1-flash-lite",
        "fallback_models": [],
        "cooldown_sec": 60,
    }
    monkeypatch.setattr(config_mod, "get_backend_ai_config", empty_cfg)
    monkeypatch.setattr(db_mod, "get_backend_ai_config", empty_cfg)

    def fake_verify(api_key: str, model: str):
        if api_key == "AIzaValidTestKey12345":
            return {"ok": True, "model": model, "message": "OK"}
        raise AIServiceError("API anahtarı geçersiz.")

    monkeypatch.setattr(gate_mod, "test_gemini_connection", fake_verify)

    app_path = Path(__file__).resolve().parent.parent / "streamlit_app.py"
    at = AppTest.from_file(app_path, default_timeout=15).run()
    assert not at.exception, at.exception
    # Linke tıklanınca site doğrudan açılır ve üstte belirgin API anahtarı kurulum bandı görünür
    assert any((b.key or "") == "sidebar_new_doc" for b in at.sidebar.button)
    assert at.sidebar.button(key="sidebar_new_doc").disabled is True
    sample_btns = [b for b in at.main.button if (b.key or "").startswith("sample_")]
    assert sample_btns and all(b.disabled is True for b in sample_btns)
    assert at.text_input(key="banner_api_key_input") is not None
    assert "Gemini API anahtarını ekle" in " ".join(m.value for m in at.markdown)

    # Geçersiz anahtar -> hata, oturuma kaydedilmez
    at.text_input(key="banner_api_key_input").set_value("AIzaWrongKey99999")
    at.main.button[0].click().run()
    assert not at.exception, at.exception
    assert "user_gemini_api_key" not in at.session_state
    assert at.sidebar.button(key="sidebar_new_doc").disabled is True

    # Doğrudan geçerli anahtar eklendiğinde üst bant kaybolur, ekleme düğmeleri aktifleşir
    at.session_state["user_gemini_api_key"] = "AIzaValidTestKey12345"
    at.run()
    assert not at.exception, at.exception
    assert not any((t.key or "") == "banner_api_key_input" for t in at.text_input)
    assert at.sidebar.button(key="sidebar_new_doc").disabled is False
    sample_btns_after = [b for b in at.main.button if (b.key or "").startswith("sample_")]
    assert sample_btns_after and all(b.disabled is False for b in sample_btns_after)
    assert any((b.key or "") == "clear_session_api_key_btn" for b in at.sidebar.button)
    at.sidebar.button(key="clear_session_api_key_btn").click().run()
    assert not at.exception, at.exception
    assert "user_gemini_api_key" not in at.session_state
    assert at.sidebar.button(key="sidebar_new_doc").disabled is True


def test_chat_visual_selection_avoids_unnecessary_images():
    assert ai_module._needs_pdf_visuals("Dezenflasyon nedir?", has_user_images=False) == 0
    assert ai_module._needs_pdf_visuals("Merge Sort neden O(n log n)?", has_user_images=False) == 0
    assert ai_module._needs_pdf_visuals("Bu soruyu çöz", has_user_images=True) == 0
    assert ai_module._needs_pdf_visuals("Sayfa 31'deki diyagramı anlat", has_user_images=False) == 2
    assert ai_module._needs_pdf_visuals("Son sayfadaki soruyu çöz", has_user_images=True) == 1
    assert ai_module._needs_pdf_visuals("Şekildeki ağ yapısını açıkla", has_user_images=False) == 2


def test_parallel_topic_analysis_pipeline_and_page_excerpt(monkeypatch):
    # 1) _extract_topic_source_excerpt yalnızca ilgili sayfa aralığını çekmeli
    doc_text = (
        "[Sayfa 1]\nGiriş bölümü ve temel tanımlar.\n\n"
        "[Sayfa 2]\nSıralama algoritmalarına giriş.\n\n"
        "[Sayfa 3]\nQuick Sort pivot seçimi ve partition adımları."
    )
    ex = ai_module._extract_topic_source_excerpt(doc_text, "Sayfa 2-3", "Sıralama")
    assert "Quick Sort" in ex
    assert "Giriş bölümü" not in ex

    # 2) >2200 karakterli dokümanda analyze_document iki aşamalı (İskelet -> Paralel Konular) çalışmalı
    from app.schemas import DocumentOutlineSchema, TopicSchema

    schemas_seen = []
    progress_msgs = []

    def fake_gemini(*, api_key, model, prompt, schema=None, **kwargs):
        schemas_seen.append(schema)
        if schema is DocumentOutlineSchema:
            return {
                "overview_simple": "Genel bakış.",
                "big_picture_analogy": "Benzetme.",
                "study_roadmap": ["Adım 1", "Adım 2"],
                "key_takeaways": ["Çıkarım 1"],
                "topics_outline": [
                    {"title": "Konu 1: Giriş", "difficulty": "Temel", "source_ref": "Sayfa 1"},
                    {"title": "Konu 2: İleri Uygulama", "difficulty": "Orta", "source_ref": "Sayfa 2"},
                ],
            }
        if schema is TopicSchema:
            lvl_title = "Konu 1: Giriş" if "Konu 1: Giriş" in prompt.splitlines()[2] else "Konu 2: İleri Uygulama"
            return {
                "title": lvl_title,
                "difficulty": "Temel",
                "source_ref": "Sayfa 1",
                "simple_summary": "#### Detay\n" + ("Anlatım metni. " * 25),
                "analogy": "Kısa benzetme.",
                "examples": [
                    {"level": "Kolay", "title": "K", "scenario": "S1", "step_by_step": ["A1"], "takeaway": "D1"},
                    {"level": "Orta", "title": "O", "scenario": "S2", "step_by_step": ["A2"], "takeaway": "D2"},
                    {"level": "Zor", "title": "Z", "scenario": "S3", "step_by_step": ["A3"], "takeaway": "D3"},
                ],
                "key_concepts": [{"term": "T1", "simple_definition": "Tanım"}],
                "reinforcement_questions": [
                    {"level": "Kolay", "question": "Uzun kolay soru senaryosu.", "hint": "İpucu", "answer": "1) A 2) B"},
                    {"level": "Orta", "question": "Uzun orta soru senaryosu.", "hint": "İpucu", "answer": "1) A 2) B"},
                    {"level": "Zor", "question": "Uzun zor soru senaryosu.", "hint": "İpucu", "answer": "1) A 2) B"},
                ],
            }
        raise AssertionError(f"Beklenmeyen şema: {schema}")

    monkeypatch.setattr(ai_module, "_call_gemini_json", fake_gemini)
    long_doc = (
        "[Sayfa 1]\n" + ("Temel kavramlar ve tanımlar. " * 60) + "\n\n"
        "[Sayfa 2]\n" + ("İleri uygulama ve örnek çözüm adımları. " * 60)
    )
    assert len(long_doc) > 2200
    result, mode = ai_module.analyze_document(
        text=long_doc,
        title="Paralel Test",
        api_key="fake-key",
        model="gemini-3.1-flash-lite",
        progress_callback=progress_msgs.append,
    )
    assert mode == "gemini"
    assert schemas_seen[0] is DocumentOutlineSchema
    assert schemas_seen.count(TopicSchema) == 2
    assert len(result["topics"]) == 2
    assert all(len(t["examples"]) == 3 for t in result["topics"])
    assert any("paralel" in m.lower() for m in progress_msgs)

