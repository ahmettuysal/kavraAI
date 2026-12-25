"""Google Gemini API entegrasyonu + Çevrimdışı Akıllı Demo/Analiz Motoru."""

import io
import json
import math
import random
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel, ValidationError

from app.config import (
    CHUNK_OVERLAP_CHARS,
    CHUNK_SIZE_CHARS,
    CHUNK_TRIGGER_CHARS,
    DEFAULT_FALLBACK_MODELS,
    DEFAULT_OVERLOAD_COOLDOWN_SEC,
)
from app.sample_docs import SAMPLE_DOCUMENTS
from app.schemas import (
    ArticleSummarySchema,
    ChatAnswerSchema,
    DocumentAnalysisSchema,
    DocumentOutlineSchema,
    MoreExamplesSchema,
    QuizResponseSchema,
    ReexplanationSchema,
    TopicLessonSchema,
    TopicSchema,
    VisualQuestionsResponseSchema,
    VisualTranscriptionBatchSchema,
)

TURKISH_STOPWORDS = {
    "ve", "veya", "ile", "bir", "bu", "şu", "o", "de", "da", "ki", "mi", "mı", "mu", "mü",
    "için", "gibi", "daha", "çok", "en", "her", "ise", "olarak", "olan", "olur", "olup",
    "ancak", "fakat", "ama", "çünkü", "hem", "ya", "ne", "nasıl", "neden", "hangi", "kadar",
    "sonra", "önce", "üzerinde", "içinde", "arasında", "tarafından", "göre", "karşı", "diğer",
    "bazı", "tüm", "bütün", "aynı", "sadece", "yalnızca", "bile", "hatta", "böylece", "dolayı",
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has",
    "into", "about", "which", "their", "they", "them", "been", "being", "also", "more", "than",
    "sayfa", "bölüm", "örneğin", "örnek", "durumda", "şekilde", "kendi", "kullanılır", "denir",
}


class AIServiceError(Exception):
    """Gemini API çağrılarında kullanıcıya gösterilecek kontrollü hata."""


def _extract_page_range(text: str) -> str:
    pages = [int(m) for m in re.findall(r"\[Sayfa\s+(\d+)\]", text)]
    if not pages:
        return ""
    lo, hi = min(pages), max(pages)
    return f"Sayfa {lo}" if lo == hi else f"Sayfa {lo}–{hi}"


def chunk_text_with_pages(
    text: str,
    chunk_size: int = CHUNK_SIZE_CHARS,
    overlap: int = CHUNK_OVERLAP_CHARS,
) -> List[Dict[str, str]]:
    """Uzun metni sayfa etiketlerini koruyarak örtüşmeli parçalara böler (orta bölüm kaybını önler)."""
    cleaned = text.strip()
    if len(cleaned) <= chunk_size:
        return [{"text": cleaned, "source_ref": _extract_page_range(cleaned) or "Bölüm 1"}]

    chunks: List[Dict[str, str]] = []
    start = 0
    current_page_header = ""
    n = len(cleaned)
    while start < n:
        end = min(n, start + chunk_size)
        if end < n:
            split_pos = cleaned.rfind("\n\n", start + chunk_size // 2, end)
            if split_pos != -1:
                end = split_pos
        piece = cleaned[start:end].strip()
        if piece:
            if current_page_header and "[Sayfa " not in piece[:80]:
                piece = f"{current_page_header}\n{piece}"
            page_tags = re.findall(r"\[Sayfa\s+\d+\]", piece)
            if page_tags:
                current_page_header = page_tags[-1]
            ref = _extract_page_range(piece) or f"Bölüm {len(chunks) + 1}"
            chunks.append({"text": piece, "source_ref": ref})
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def _prepare_text_via_map_reduce(
    *,
    text: str,
    title: str,
    api_key: str,
    model: str,
    fallback_models: Optional[List[str]] = None,
    cooldown_sec: int = DEFAULT_OVERLOAD_COOLDOWN_SEC,
) -> str:
    """Kısa ve orta uzunluktaki dokümanları bilgi kaybı olmadan doğrudan döndürür; çok uzun metinleri detaylı harita aşamasıyla hazırlar."""
    direct_limit = max(CHUNK_TRIGGER_CHARS, 48000)
    if len(text) <= direct_limit:
        return text

    chunks = chunk_text_with_pages(text)

    def _summarize_chunk(item: Tuple[int, Dict[str, str]]) -> Tuple[int, str]:
        idx, ch = item
        map_prompt = f"""
'{title}' dokümanının {idx}/{len(chunks)} numaralı parçasını ({ch['source_ref']}) bilgi ve alt başlık kaybı olmadan yapılandır.
TÜM alt başlıkları, tanımları, kuralları, formülleri (LaTeX), sayısal/çözümlü örnekleri, görsel açıklamalarını ve sayfa referanslarını eksiksiz koru.

Parça Metni:
\"\"\"
{ch['text']}
\"\"\"

Sadece şu JSON formatında döndür:
{{"digest": "Alt başlıkları, formülleri ve çözümlü örnekleri koruyan kapsamlı Türkçe ders notu aktarımı (en fazla 650 kelime)"}}
"""
        try:
            res = _call_gemini_json(
                api_key=api_key,
                model=model,
                prompt=map_prompt,
                temperature=0.2,
                fast_mode=True,
                max_output_tokens=1400,
                fallback_models=fallback_models,
                cooldown_sec=cooldown_sec,
            )
            digest = str(res.get("digest", "")).strip() or ch["text"][:3200]
        except AIServiceError:
            digest = ch["text"][:3200]
        return idx, f"[{ch['source_ref']} — Parça {idx}/{len(chunks)}]\n{digest}"

    items = list(enumerate(chunks, start=1))
    if len(items) == 1:
        digests = [_summarize_chunk(items[0])[1]]
    else:
        with ThreadPoolExecutor(max_workers=min(6, len(items))) as pool:
            results = list(pool.map(_summarize_chunk, items))
        results.sort(key=lambda pair: pair[0])
        digests = [txt for _, txt in results]

    return "\n\n".join(digests)


def _extract_mentioned_pages(text: str, max_page: int = 0) -> List[int]:
    """Kullanıcı sorusundaki 'sayfa 23', '23. sayfa', 'son sayfa', 'ilk sayfa' referanslarını çıkarır."""
    low = (text or "").lower()
    pages: List[int] = []
    for m in re.finditer(r"(?:sayfa|page|s\.)\s*(\d+)(?:\s*[-–]\s*(\d+))?", low):
        p1 = int(m.group(1))
        p2 = int(m.group(2)) if m.group(2) else p1
        for p in range(min(p1, p2), max(p1, p2) + 1):
            pages.append(p)
    for m in re.finditer(r"(\d+)\.\s*sayfa", low):
        pages.append(int(m.group(1)))

    if max_page > 0:
        if any(tok in low for tok in ("son sayfa", "en son", "sondaki", "sonuncu sayfa")):
            pages.extend(range(max(1, max_page - 2), max_page + 1))
        if any(tok in low for tok in ("ilk sayfa", "en başta", "birinci sayfa")):
            pages.extend(range(1, min(max_page, 3) + 1))

    # Belirli bir sayfa anıldığında, o örneğin başlangıç verilerinin olabileceği önceki 2 sayfayı da dahil et
    expanded: List[int] = []
    for p in pages:
        for neighbor in (p - 2, p - 1, p, p + 1):
            if neighbor >= 1 and (max_page <= 0 or neighbor <= max_page):
                if neighbor not in expanded:
                    expanded.append(neighbor)
    return expanded


def _select_relevant_excerpt(raw_text: str, query_text: str, max_chars: int = 16000) -> str:
    """Soru veya konuya en ilgili metin parçalarını (sayfa numaraları ve 'son sayfa' dahil) seçer."""
    if len(raw_text) <= max_chars:
        return raw_text

    all_pages = [int(m) for m in re.findall(r"\[Sayfa\s+(\d+)\]", raw_text)]
    max_page = max(all_pages) if all_pages else 0
    mentioned_pages = set(_extract_mentioned_pages(query_text, max_page=max_page))

    chunks = chunk_text_with_pages(raw_text, chunk_size=4500, overlap=300)
    q_tokens = {
        w.lower()
        for w in re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü]{3,}", query_text)
        if w.lower() not in TURKISH_STOPWORDS
    }
    scored = []
    for idx, ch in enumerate(chunks):
        low = ch["text"].lower()
        hits = sum(1 for tok in q_tokens if tok in low)
        ch_pages = {int(m) for m in re.findall(r"\[Sayfa\s+(\d+)\]", ch["text"])}
        page_bonus = len(ch_pages & mentioned_pages) * 15
        scored.append((hits + page_bonus, idx, ch))
    top = sorted(scored, key=lambda x: (x[0], -x[1]), reverse=True)[:4]
    top.sort(key=lambda x: x[1])
    return "\n\n".join(item[2]["text"] for item in top)[:max_chars]


def _parse_json_response(raw: str) -> Any:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Metin etrafında fazladan açıklama varsa ilk geçerli JSON nesnesini kurtarmayı dene
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


_CLIENT_CACHE: Dict[str, genai.Client] = {}
_CLIENT_LOCK = threading.Lock()
_OVERLOADED_UNTIL: Dict[str, float] = {}


def _get_client(api_key: str) -> genai.Client:
    with _CLIENT_LOCK:
        client = _CLIENT_CACHE.get(api_key)
        if client is None:
            try:
                client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=60_000))
            except Exception:
                client = genai.Client(api_key=api_key)
            _CLIENT_CACHE[api_key] = client
        return client


def _reset_client(api_key: str) -> None:
    with _CLIENT_LOCK:
        _CLIENT_CACHE.pop(api_key, None)


def _is_transient_overload(msg: str) -> bool:
    upper = msg.upper()
    return any(tok in upper for tok in ("503", "UNAVAILABLE", "HIGH DEMAND", "OVERLOADED", "500", "INTERNAL"))


def _is_transient_network_error(exc: Exception) -> bool:
    cls_name = type(exc).__name__.lower()
    msg_low = str(exc).lower()
    net_classes = (
        "readerror", "remoteprotocolerror", "connecterror", "timeout",
        "connectionreseterror", "connectionabortederror", "brokenpipeerror", "sslerror",
    )
    if any(nc in cls_name for nc in net_classes):
        return True
    net_tokens = (
        "10053", "10054", "10060", "readerror", "remoteprotocolerror",
        "connection aborted", "connection reset", "broken pipe",
        "timed out", "timeout", "eof occurred", "ssl", "bağlantı", "iptal edildi",
    )
    return any(tok in msg_low for tok in net_tokens)


def _prepare_media_part(img_bytes: bytes, mime: str) -> Tuple[bytes, str]:
    """Büyük PNG ekran görüntülerini okunaklı ve hızlı JPEG'e sıkıştırır (WinError 10053/timeout önler)."""
    clean_mime = (mime or "image/png").lower()
    if not clean_mime.startswith("image/"):
        return img_bytes, clean_mime
    if len(img_bytes) <= 120_000 and clean_mime in ("image/jpeg", "image/jpg"):
        return img_bytes, "image/jpeg"
    try:
        with Image.open(io.BytesIO(img_bytes)) as im:
            if im.mode in ("RGBA", "LA", "P"):
                rgba = im.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[-1])
                rgb = bg
            elif im.mode != "RGB":
                rgb = im.convert("RGB")
            else:
                rgb = im
            w, h = rgb.size
            max_dim = 1024
            if max(w, h) > max_dim:
                ratio = max_dim / float(max(w, h))
                rgb = rgb.resize((max(1, int(w * ratio)), max(1, int(h * ratio))), Image.LANCZOS)
            out = io.BytesIO()
            rgb.save(out, format="JPEG", quality=75, optimize=True)
            return out.getvalue(), "image/jpeg"
    except Exception:
        return img_bytes, clean_mime


def _build_model_order(primary_model: str, fallback_models: Optional[List[str]] = None) -> List[str]:
    now = time.time()
    chain = fallback_models if fallback_models is not None else DEFAULT_FALLBACK_MODELS
    candidates = list(dict.fromkeys([primary_model] + list(chain)))
    healthy = [m for m in candidates if _OVERLOADED_UNTIL.get(m, 0) <= now]
    cooling = [m for m in candidates if _OVERLOADED_UNTIL.get(m, 0) > now]
    return healthy + cooling


def _call_gemini_json(
    api_key: str,
    model: str,
    prompt: str,
    temperature: float = 0.35,
    fast_mode: bool = True,
    max_output_tokens: Optional[int] = None,
    schema: Optional[Type[BaseModel]] = None,
    fallback_models: Optional[List[str]] = None,
    cooldown_sec: int = DEFAULT_OVERLOAD_COOLDOWN_SEC,
    media_parts: Optional[List[Tuple[bytes, str]]] = None,
) -> Any:
    last_exc: Optional[Exception] = None
    models_to_try = _build_model_order(model, fallback_models)
    prepared_media: Optional[List[Tuple[bytes, str]]] = (
        [_prepare_media_part(b, m) for b, m in media_parts] if media_parts else None
    )

    for current_model in models_to_try:
        active_prompt = prompt
        for attempt in range(3):
            client = _get_client(api_key)
            try:
                cfg_kwargs: Dict[str, Any] = {
                    "response_mime_type": "application/json",
                    "temperature": temperature,
                }
                if max_output_tokens:
                    cfg_kwargs["max_output_tokens"] = max_output_tokens
                if fast_mode and hasattr(types, "ThinkingConfig") and hasattr(types, "ThinkingLevel"):
                    cfg_kwargs["thinking_config"] = types.ThinkingConfig(
                        thinking_level=types.ThinkingLevel.MINIMAL
                    )

                if prepared_media:
                    contents: Any = [active_prompt] + [
                        types.Part.from_bytes(data=img_bytes, mime_type=mime)
                        for img_bytes, mime in prepared_media
                    ]
                else:
                    contents = active_prompt

                try:
                    response = client.models.generate_content(
                        model=current_model,
                        contents=contents,
                        config=types.GenerateContentConfig(**cfg_kwargs),
                    )
                except Exception as inner_exc:
                    if "thinking_config" in cfg_kwargs and "INVALID_ARGUMENT" in str(inner_exc):
                        cfg_kwargs.pop("thinking_config", None)
                        response = client.models.generate_content(
                            model=current_model,
                            contents=contents,
                            config=types.GenerateContentConfig(**cfg_kwargs),
                        )
                    else:
                        raise

                text = response.text or ""
                if not text.strip():
                    raise AIServiceError("Gemini API boş yanıt döndürdü. Lütfen tekrar deneyin.")

                parsed = _parse_json_response(text)
                if schema is not None:
                    validated = schema.model_validate(parsed)
                    parsed = validated.model_dump()

                _OVERLOADED_UNTIL.pop(current_model, None)
                return parsed
            except (json.JSONDecodeError, ValidationError) as exc:
                last_exc = exc
                if attempt == 0:
                    active_prompt = (
                        prompt
                        + "\n\nÖNEMLİ DÜZELTME: Önceki çıktı geçersiz JSON/şema içeriyordu. "
                        "SADECE geçerli ve eksiksiz tek bir JSON nesnesi döndür; LaTeX ters eğik çizgilerini JSON içinde çift (\\\\) yaz."
                    )
                    continue
                raise AIServiceError(f"Yapay zeka yanıtı beklenen yapıya uymadı: {exc}") from exc
            except AIServiceError:
                raise
            except Exception as exc:
                last_exc = exc
                msg = str(exc)
                if "API_KEY_INVALID" in msg or "401" in msg or "403" in msg:
                    raise AIServiceError(
                        "Sunucudaki Gemini API anahtarı geçersiz veya yetkisiz görünüyor. Lütfen backend .env dosyasındaki GEMINI_API_KEY değerini kontrol edin."
                    ) from exc
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    _OVERLOADED_UNTIL[current_model] = time.time() + max(60, cooldown_sec // 2)
                    break
                if "404" in msg or "NOT_FOUND" in msg:
                    _OVERLOADED_UNTIL[current_model] = time.time() + 3600
                    break
                if _is_transient_network_error(exc):
                    _reset_client(api_key)
                    if attempt < 2:
                        time.sleep(0.4 * (attempt + 1))
                        continue
                    break
                if _is_transient_overload(msg):
                    if attempt == 0:
                        time.sleep(0.6)
                        continue
                    _OVERLOADED_UNTIL[current_model] = time.time() + cooldown_sec
                    break
                raise AIServiceError(f"Gemini API bağlantı hatası: {msg}") from exc

    msg = str(last_exc) if last_exc else ""
    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
        raise AIServiceError(
            "Gemini API hız/kota sınırına ulaşıldı (429). Yedek modeller de kota dolu görünüyor; lütfen biraz bekleyip tekrar deneyin."
        ) from last_exc
    if _is_transient_overload(msg):
        raise AIServiceError(
            "Google Gemini sunucuları şu an aşırı yoğun (503). Lütfen 15-30 saniye sonra tekrar deneyin."
        ) from last_exc
    if last_exc and _is_transient_network_error(last_exc):
        raise AIServiceError(
            "Gemini sunucusuna ağ bağlantısı kesildi (geçici bağlantı kopması). Lütfen birkaç saniye sonra tekrar deneyin."
        ) from last_exc
    raise AIServiceError(f"Gemini API bağlantı hatası: {msg}") from last_exc


def test_gemini_connection(api_key: str, model: str) -> Dict[str, Any]:
    data = _call_gemini_json(
        api_key=api_key,
        model=model,
        prompt='Sadece şu JSON nesnesini döndür: {"ok": true, "message": "Bağlantı başarılı"}',
        temperature=0.0,
    )
    return {"ok": True, "model": model, "message": data.get("message", "Gemini API bağlantısı başarılı!")}


def list_available_gemini_models(api_key: str) -> List[str]:
    try:
        client = genai.Client(api_key=api_key)
        models: List[str] = []
        for m in client.models.list():
            name = getattr(m, "name", "") or ""
            short_name = name.replace("models/", "")
            actions = getattr(m, "supported_actions", None) or []
            if "gemini" in short_name.lower() and (not actions or "generateContent" in actions):
                models.append(short_name)
        # Önerilen modelleri başa al
        preferred = ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.5-pro"]
        ordered = [p for p in preferred if p in models] + [m for m in models if m not in preferred]
        return ordered[:25]
    except Exception as exc:
        raise AIServiceError(f"Modeller listelenemedi: {exc}") from exc


# ==============================================================================
# 1) DOKÜMAN ANALİZİ VE SIFIRDAN ANLAŞILIR ÖZETLEME
# ==============================================================================

def _extract_topic_source_excerpt(text: str, source_ref: str, title: str, max_chars: int = 13000) -> str:
    """Konunun sayfa aralığına (ör. Sayfa 5-9) karşılık gelen ham metni doğrudan ayıklar."""
    if not text:
        return ""
    low = (source_ref or "").lower()
    pages = set()
    for m in re.finditer(r"(?:sayfa|page|s\.)\s*(\d+)(?:\s*[-–]\s*(\d+))?", low):
        p1 = int(m.group(1))
        p2 = int(m.group(2)) if m.group(2) else p1
        if 1 <= p1 <= 500 and 1 <= p2 <= 500 and abs(p2 - p1) <= 100:
            pages.update(range(min(p1, p2), max(p1, p2) + 1))
    for m in re.finditer(r"(\d+)\.\s*sayfa", low):
        pages.add(int(m.group(1)))
    if pages:
        segments = re.split(r"(?=\[Sayfa\s+\d+\])", text)
        matched: List[str] = []
        for seg in segments:
            m = re.match(r"\[Sayfa\s+(\d+)\]", seg)
            if m and int(m.group(1)) in pages:
                matched.append(seg.strip())
        if matched:
            joined = "\n\n".join(matched)
            return joined[:max_chars]
    return _select_relevant_excerpt(text, f"{title} {source_ref}", max_chars=max_chars)


def _generate_single_topic_detail(
    *,
    doc_title: str,
    outline_item: Dict[str, Any],
    all_titles: List[str],
    full_prepared_text: str,
    api_key: str,
    model: str,
    fallback_models: Optional[List[str]] = None,
    cooldown_sec: int = DEFAULT_OVERLOAD_COOLDOWN_SEC,
) -> Dict[str, Any]:
    t_title = str(outline_item.get("title", "Konu")).strip() or "Konu"
    t_diff = str(outline_item.get("difficulty", "Temel")).strip() or "Temel"
    t_ref = str(outline_item.get("source_ref", "")).strip()
    excerpt = _extract_topic_source_excerpt(full_prepared_text, t_ref, t_title, max_chars=13000)
    other_titles = [ot for ot in all_titles if ot != t_title][:8]
    prompt = f"""
Sen uzman bir eğitim koçusun. '{doc_title}' ders notunun **SADECE** şu tek konusunu baştan sona, eksiksiz ve sade bir Türkçe ile anlat:
- Konu Başlığı: {t_title}
- Zorluk: {t_diff}
- Kaynak Aralığı: {t_ref or 'İlgili bölüm'}
- Dokümandaki diğer başlıklar (kapsam dışı, tekrarlama): {', '.join(other_titles) if other_titles else 'Yok'}

İlgili Doküman Metni (sayfa etiketleriyle):
\"\"\"
{excerpt}
\"\"\"

Kurallar:
1. `simple_summary` (zengin Markdown, hedef: 260–480 kelime): Alt başlıklar (`#### ...`), açıklamalı maddeler, formüller (LaTeX `$...$` / `$$...$$` ve sembol açıklamaları), varsa çözümlü/görselli örnek adımları ve 1–2 kısa betimlemeli örnek (`> *Kısa Betimlemeli Örnek:* ...`) ekle. KISA GEÇME, hiçbir ana kuralı atlama.
2. `analogy`: 1–2 cümlelik günlük hayat benzetmesi.
3. `examples`: TAM 3 kısa örnek ekle: 1 `"Kolay"`, 1 `"Orta"`, 1 `"Zor"` (her biri 1 cümle senaryo + 1 kısa adım + 1 cümle ders).
4. `key_concepts`: 3–5 anahtar kavram (`term`, `simple_definition`).
5. `reinforcement_questions`: TAM 3 soru, KESİNLİKLE `"Kolay"`, `"Orta"`, `"Zor"` sırasında. Her soru en az 2–3 tam cümlelik somut senaryo veya sayısal vaka içersin (tek cümlelik tanım sorusu yasak). Her birinde `hint` ve 4–6 adımlı ayrıntılı `answer` yaz.

Sadece geçerli JSON döndür:
{{
  "title": "{t_title}",
  "difficulty": "{t_diff}",
  "source_ref": "{t_ref}",
  "simple_summary": "...",
  "analogy": "...",
  "examples": [
    {{"level": "Kolay", "title": "...", "scenario": "...", "step_by_step": ["..."], "takeaway": "..."}},
    {{"level": "Orta", "title": "...", "scenario": "...", "step_by_step": ["..."], "takeaway": "..."}},
    {{"level": "Zor", "title": "...", "scenario": "...", "step_by_step": ["..."], "takeaway": "..."}}
  ],
  "key_concepts": [{{"term": "...", "simple_definition": "..."}}],
  "reinforcement_questions": [
    {{"level": "Kolay", "question": "...", "hint": "...", "answer": "1) ... 2) ... 3) ... 4) ..."}},
    {{"level": "Orta", "question": "...", "hint": "...", "answer": "1) ... 2) ... 3) ... 4) ..."}},
    {{"level": "Zor", "question": "...", "hint": "...", "answer": "1) ... 2) ... 3) ... 4) ..."}}
  ]
}}
"""
    try:
        res = _call_gemini_json(
            api_key=api_key,
            model=model,
            prompt=prompt,
            temperature=0.3,
            fast_mode=True,
            max_output_tokens=2200,
            schema=TopicSchema,
            fallback_models=fallback_models,
            cooldown_sec=cooldown_sec,
        )
        res["title"] = str(res.get("title") or t_title).strip()
        res["difficulty"] = str(res.get("difficulty") or t_diff).strip()
        res["source_ref"] = str(res.get("source_ref") or t_ref).strip()
        return res
    except AIServiceError:
        return {
            "title": t_title,
            "difficulty": t_diff,
            "source_ref": t_ref,
            "simple_summary": f"#### {t_title}\n" + excerpt[:1800],
            "analogy": "",
            "examples": _build_contextual_fallback_examples(t_title, excerpt[:400], []),
            "key_concepts": [],
            "reinforcement_questions": [],
        }


def _analyze_document_parallel(
    *,
    prepared: str,
    title: str,
    api_key: str,
    model: str,
    fallback_models: Optional[List[str]] = None,
    cooldown_sec: int = DEFAULT_OVERLOAD_COOLDOWN_SEC,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> Optional[Dict[str, Any]]:
    """Önce hızlı konu iskeleti çıkarır, ardından tüm konuları paralel ThreadPool ile üretir (~3–4x daha hızlı)."""
    if progress_callback:
        progress_callback("Konu başlıkları ve genel yapı çıkarılıyor...")

    # İskelet çağrısı için tüm sayfa başlıklarının kompakt temsilini ver
    outline_input = prepared if len(prepared) <= 28000 else _select_relevant_excerpt(prepared, f"{title} giriş özet bölüm sonuç örnek", max_chars=28000)
    outline_prompt = f"""
'{title}' ders notunu inceleyerek hızlı bir konu iskeleti çıkar.

Doküman İçeriği (sayfa etiketleriyle):
\"\"\"
{outline_input}
\"\"\"

Görev:
1. 3 ile 6 arasında mantıklı ana konu (`topics_outline`) belirle; her birinde `title`, `difficulty` (`Temel | Orta | İleri`) ve `source_ref` (`Sayfa X-Y` biçiminde net sayfa aralığı!) yaz.
2. Tüm doküman için kısa ve berrak `overview_simple` (3–4 cümle), `big_picture_analogy` (1–2 cümle), `study_roadmap` (3–5 kısa adım), `key_takeaways` (3–5 çıkarım) yaz.

Sadece geçerli JSON döndür:
{{
  "overview_simple": "...",
  "big_picture_analogy": "...",
  "study_roadmap": ["Adım 1", "Adım 2"],
  "key_takeaways": ["Çıkarım 1", "Çıkarım 2"],
  "topics_outline": [
    {{"title": "Konu Başlığı", "difficulty": "Temel", "source_ref": "Sayfa 1-4"}}
  ]
}}
"""
    try:
        outline = _call_gemini_json(
            api_key=api_key,
            model=model,
            prompt=outline_prompt,
            temperature=0.2,
            fast_mode=True,
            max_output_tokens=1200,
            schema=DocumentOutlineSchema,
            fallback_models=fallback_models,
            cooldown_sec=cooldown_sec,
        )
    except AIServiceError:
        return None

    outline_items = [t for t in (outline.get("topics_outline") or []) if isinstance(t, dict) and str(t.get("title", "")).strip()][:6]
    if not outline_items:
        return None

    if progress_callback:
        progress_callback(f"{len(outline_items)} konu paralel olarak hazırlanıyor...")

    all_titles = [str(it["title"]).strip() for it in outline_items]

    def _run_topic(item: Dict[str, Any]) -> Dict[str, Any]:
        return _generate_single_topic_detail(
            doc_title=title,
            outline_item=item,
            all_titles=all_titles,
            full_prepared_text=prepared,
            api_key=api_key,
            model=model,
            fallback_models=fallback_models,
            cooldown_sec=cooldown_sec,
        )

    if len(outline_items) == 1:
        topic_results = [_run_topic(outline_items[0])]
    else:
        with ThreadPoolExecutor(max_workers=min(6, len(outline_items))) as pool:
            topic_results = list(pool.map(_run_topic, outline_items))

    return {
        "overview_simple": outline.get("overview_simple", ""),
        "big_picture_analogy": outline.get("big_picture_analogy", ""),
        "study_roadmap": outline.get("study_roadmap") or [],
        "key_takeaways": outline.get("key_takeaways") or [],
        "topics": topic_results,
    }


def analyze_document(
    *,
    text: str,
    title: str,
    api_key: str,
    model: str,
    sample_id: Optional[str] = None,
    fallback_models: Optional[List[str]] = None,
    cooldown_sec: int = DEFAULT_OVERLOAD_COOLDOWN_SEC,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> Tuple[Dict[str, Any], str]:
    """Dokümanı analiz eder. (analiz_dict, ai_mode) döndürür."""
    if sample_id and sample_id in SAMPLE_DOCUMENTS and not api_key:
        return SAMPLE_DOCUMENTS[sample_id]["analysis"], "demo"

    if api_key:
        prepared = _prepare_text_via_map_reduce(
            text=text,
            title=title,
            api_key=api_key,
            model=model,
            fallback_models=fallback_models,
            cooldown_sec=cooldown_sec,
        )
        # Orta ve uzun ders notlarında hızlı iki aşamalı paralel analiz (İskelet -> Paralel Konular)
        if len(prepared) > 2200:
            parallel_raw = _analyze_document_parallel(
                prepared=prepared,
                title=title,
                api_key=api_key,
                model=model,
                fallback_models=fallback_models,
                cooldown_sec=cooldown_sec,
                progress_callback=progress_callback,
            )
            if parallel_raw and parallel_raw.get("topics"):
                normalized = _normalize_analysis_payload(parallel_raw, title)
                missing_tasks = [
                    (topic_item, _find_missing_example_levels(topic_item.get("examples") or []))
                    for topic_item in normalized["topics"]
                ]
                missing_tasks = [(t_item, miss) for t_item, miss in missing_tasks if miss]
                if missing_tasks:
                    def _fill_missing(task: Tuple[Dict[str, Any], List[str]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
                        t_item, miss = task
                        added = generate_missing_level_examples(
                            doc_title=title,
                            topic=t_item,
                            missing_levels=miss,
                            raw_text=prepared,
                            api_key=api_key,
                            model=model,
                            fallback_models=fallback_models,
                            cooldown_sec=cooldown_sec,
                        )
                        return t_item, added

                    with ThreadPoolExecutor(max_workers=min(4, len(missing_tasks))) as pool:
                        for t_item, added in pool.map(_fill_missing, missing_tasks):
                            t_item["examples"] = _normalize_examples((t_item.get("examples") or []) + added)
                return normalized, "gemini"

        if progress_callback:
            progress_callback("Konu anlatımları oluşturuluyor...")
        prompt = f"""
Sen alanında uzman, karmaşık akademik ders notlarını konuyu HİÇ bilmeyen bir kişinin bile
kolayca anlayabileceği, akıcı, doğru ve öğretici bir Türkçe ile yapılandıran bir eğitim koçusun.

Doküman Başlığı: {title}

Doküman İçeriği (sayfa etiketleriyle):
\"\"\"
{prepared}
\"\"\"

Görev:
1. Metni baştan sona analiz et. **KISA ÖZET YAZMA!** Ana amaç, **PDF'teki ders notlarının her bir konusunu baştan sona, derste hocanın tahtada anlatması gibi eksiksiz ve anlaşılır biçimde öğretmektir.** Matematiksel formüller varsa LaTeX ($...$ ve blok formüllerde $$...$$) ile yaz ve her sembolün ne anlama geldiğini açıkla.
2. Yalnızca dokümandaki bilgilere sadık kal; her konu için hangi sayfa veya bölüme dayandığını `source_ref` alanına net yaz (ör. "Sayfa 1-5" veya "Sayfa 18-23").
3. PDF'teki konu başlıklarını ve akışı koruyarak 3 ile 6 arasında mantıklı ana konuya (topics) böl.
4. Her konu için:
   - **Baştan sona kapsamlı konu anlatımı (`simple_summary`, zengin Markdown destekli, hedef: 300-600+ kelime, PDF içeriğine göre gerektiği kadar uzun):**
     - Alt başlıklar (`#### ...`), açıklamalı maddeler, karşılaştırmalı tablolar (varsa), adım adım mantık/türetim akışı kullan.
     - PDF'te geçen **tüm alt başlıkları, tanımları, özellikleri, kuralları, formülleri ve çalışma mekanizmalarını** tek tek anlat; hiçbir kritik başlığı 1 cümleyle geçiştirme.
     - **Metnin arasına 1–3 adet kısa, betimlemeli örnek** (ör. `> *Kısa Betimlemeli Örnek:* ...`) doğal biçimde serpiştir.
     - Bu konuya ait sayfalarda **çözümlü veya görselli bir örnek/soru** varsa, çözüm mantığını ve önemli ara adımlarını konu anlatımının içine de açıkça entegre et.
   - Kısa günlük hayattan benzetme (`analogy`, 1-2 cümle)
   - **Kısa ve öz `examples`:** Her konu için TAM 3 adet **çok kısa** (en fazla 1 cümle senaryo + 1 kısa madde) örnek ekle: 1 `"Kolay"`, 1 `"Orta"`, 1 `"Zor"`. Ayrıntılı uzun ekstra örnekleri kullanıcı isterse AI sohbetten isteyecek.
   - 3-6 anahtar kavram (`key_concepts`)
   - **Konuyla doğrudan ilgili 3 pekiştirme sorusu (`reinforcement_questions`):** KESİNLİKLE en kolaydan en zora sırala (`"Kolay"`, `"Orta"`, `"Zor"`).
     - **SORULAR ÇOK KISA OLMASIN!** `"Gradyan nedir?"` veya `"Dezenflasyon nedir?"` gibi tek cümlelik kısa sorular YASAKTIR.
     - Her soru **2–4 tam cümleden (en az ~140 karakter)** oluşan somut bir senaryo, gerçek hayat vakası veya sayısal hesaplama problemi içersin.
     - Her birinde düşündürücü `hint` ve **hiçbir ara adımı atlamayan 4–7 maddeli detaylı çözüm (`answer`)** yaz.
5. Çıktıyı KESİNLİKLE aşağıdaki JSON şemasında ve Türkçe döndür:

{{
  "overview_simple": "Tüm dokümanın neyi kapsadığını ve nasıl ilerlediğini anlatan 3-5 cümlelik berrak genel bakış",
  "big_picture_analogy": "Tüm dokümanın ana fikrini anlatan kısa günlük hayat benzetmesi",
  "study_roadmap": ["Adım 1...", "Adım 2...", "Adım 3...", "Adım 4..."],
  "key_takeaways": ["Önemli çıkarım 1", "Önemli çıkarım 2", "Önemli çıkarım 3", "Önemli çıkarım 4"],
  "topics": [
    {{
      "title": "Anlaşılır Konu Başlığı",
      "difficulty": "Temel | Orta | İleri",
      "source_ref": "Sayfa 1-2 veya Bölüm 1",
      "simple_summary": "#### Alt Başlık 1\nKonunun baştan sona detaylı, öğretici, maddeli ve formüllü Türkçe anlatımı...\n\n> *Kısa Betimlemeli Örnek:* ...\n\n#### Alt Başlık 2\nDevam eden kapsamlı anlatım, kurallar, görsel/çözümlü örnek açıklamaları...",
      "analogy": "1-2 cümlelik somut benzetme",
      "examples": [
        {{
          "level": "Kolay",
          "title": "Kısa Kolay Örnek",
          "scenario": "Tek cümlelik özet senaryo",
          "step_by_step": ["Kısa adım"],
          "takeaway": "Tek cümlelik ders"
        }},
        {{
          "level": "Orta",
          "title": "Kısa Orta Örnek",
          "scenario": "Tek cümlelik uygulamalı senaryo",
          "step_by_step": ["Kısa adım"],
          "takeaway": "Tek cümlelik ders"
        }},
        {{
          "level": "Zor",
          "title": "Kısa Zor Örnek",
          "scenario": "Tek cümlelik ileri/uç durum senaryosu",
          "step_by_step": ["Kısa adım"],
          "takeaway": "Tek cümlelik ders"
        }}
      ],
      "key_concepts": [
        {{"term": "Kavram", "simple_definition": "Sade tanım"}}
      ],
      "reinforcement_questions": [
        {{
          "level": "Kolay",
          "question": "Somut bir günlük hayat veya mini veri senaryosu vererek temel kavramın nasıl çalıştığını soran 2-3 cümlelik soru",
          "hint": "Düşündürücü ipucu",
          "answer": "1) Verilenleri/durumu belirleme... 2) Kavramı uygulama... 3) Sonuç yorumu..."
        }},
        {{
          "level": "Orta",
          "question": "Somut değerler veya iki durumun karşılaştırılmasını içeren 2-4 cümlelik uygulama sorusu",
          "hint": "Düşündürücü ipucu",
          "answer": "1) ... 2) ... 3) ... 4) ..."
        }},
        {{
          "level": "Zor",
          "question": "Gerçekçi vaka analizi, çok adımlı sayısal hesap veya uç durum muhakemesi gerektiren 3-4 cümlelik kapsamlı soru",
          "hint": "Düşündürücü ipucu",
          "answer": "1) ... 2) ... 3) ... 4) ... 5) ..."
        }}
      ]
    }}
  ]
}}
"""
        result = _call_gemini_json(
            api_key=api_key,
            model=model,
            prompt=prompt,
            temperature=0.3,
            fast_mode=True,
            max_output_tokens=8192,
            schema=DocumentAnalysisSchema,
            fallback_models=fallback_models,
            cooldown_sec=cooldown_sec,
        )
        normalized = _normalize_analysis_payload(result, title)
        missing_tasks = [
            (topic_item, _find_missing_example_levels(topic_item.get("examples") or []))
            for topic_item in normalized["topics"]
        ]
        missing_tasks = [(t_item, miss) for t_item, miss in missing_tasks if miss]
        if missing_tasks:
            def _fill_missing(task: Tuple[Dict[str, Any], List[str]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
                t_item, miss = task
                added = generate_missing_level_examples(
                    doc_title=title,
                    topic=t_item,
                    missing_levels=miss,
                    raw_text=prepared,
                    api_key=api_key,
                    model=model,
                    fallback_models=fallback_models,
                    cooldown_sec=cooldown_sec,
                )
                return t_item, added

            with ThreadPoolExecutor(max_workers=min(4, len(missing_tasks))) as pool:
                for t_item, added in pool.map(_fill_missing, missing_tasks):
                    t_item["examples"] = _normalize_examples((t_item.get("examples") or []) + added)
        return normalized, "gemini"

    return _demo_analyze_document(text, title), "demo"


EXAMPLE_LEVEL_ORDER = {"Kolay": 0, "Orta": 1, "Zor": 2}
REQUIRED_EXAMPLE_LEVELS = ("Kolay", "Orta", "Zor")


def _coerce_example_level(raw: Any, fallback: str) -> str:
    val = str(raw or "").strip().lower()
    if val in ("kolay", "temel", "basit", "easy", "başlangıç"):
        return "Kolay"
    if val in ("orta", "medium", "intermediate", "uygulama"):
        return "Orta"
    if val in ("zor", "ileri", "hard", "advanced", "karmaşık"):
        return "Zor"
    return fallback


def _find_missing_example_levels(examples: List[Dict[str, Any]]) -> List[str]:
    present = {
        _coerce_example_level(e.get("level"), "")
        for e in (examples or [])
        if isinstance(e, dict)
    }
    return [lvl for lvl in REQUIRED_EXAMPLE_LEVELS if lvl not in present]


def _normalize_examples(raw_examples: Any, default_level: Optional[str] = None) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    fallback_levels = ["Kolay", "Orta", "Zor"]
    for idx, ex in enumerate((raw_examples or [])[:12]):
        if not isinstance(ex, dict):
            continue
        title = str(ex.get("title", "")).strip()
        scenario = str(ex.get("scenario", "")).strip()
        steps = [str(s).strip() for s in (ex.get("step_by_step") or []) if str(s).strip()][:4]
        takeaway = str(ex.get("takeaway", "")).strip()
        fb = default_level if default_level in EXAMPLE_LEVEL_ORDER else fallback_levels[min(idx, 2)]
        lvl = _coerce_example_level(ex.get("level"), fb)
        if title or scenario or steps:
            normalized.append(
                {
                    "level": lvl,
                    "title": title or "Somut Örnek",
                    "scenario": scenario,
                    "step_by_step": steps,
                    "takeaway": takeaway,
                }
            )
    normalized.sort(key=lambda item: EXAMPLE_LEVEL_ORDER.get(item["level"], 1))
    return normalized


def _normalize_analysis_payload(data: Dict[str, Any], title: str) -> Dict[str, Any]:
    topics = []
    raw_topics = data.get("topics") or []
    for idx, t in enumerate(raw_topics):
        diff = str(t.get("difficulty", "Temel")).strip()
        if diff not in ("Temel", "Orta", "İleri"):
            diff = "Orta" if idx > 0 else "Temel"
        concepts = []
        for c in (t.get("key_concepts") or [])[:6]:
            if isinstance(c, dict) and c.get("term"):
                concepts.append(
                    {
                        "term": str(c.get("term", "")).strip(),
                        "simple_definition": str(c.get("simple_definition", "")).strip(),
                    }
                )
        r_questions = []
        rq_fallback_levels = ["Kolay", "Orta", "Zor"]
        for q_idx, q in enumerate((t.get("reinforcement_questions") or [])[:4]):
            if isinstance(q, dict) and q.get("question"):
                lvl = _coerce_example_level(q.get("level"), rq_fallback_levels[min(q_idx, 2)])
                r_questions.append(
                    {
                        "level": lvl,
                        "question": str(q.get("question", "")).strip(),
                        "hint": str(q.get("hint", "Metindeki ana fikri düşün.")).strip(),
                        "answer": str(q.get("answer", "")).strip(),
                    }
                )
        r_questions.sort(key=lambda item: EXAMPLE_LEVEL_ORDER.get(item["level"], 1))
        topics.append(
            {
                "title": str(t.get("title", f"Konu {idx + 1}")).strip(),
                "difficulty": diff,
                "source_ref": str(t.get("source_ref", f"Bölüm {idx + 1}")).strip() or f"Bölüm {idx + 1}",
                "simple_summary": str(t.get("simple_summary", "")).strip(),
                "analogy": str(t.get("analogy", "")).strip(),
                "examples": _normalize_examples(t.get("examples")),
                "key_concepts": concepts,
                "reinforcement_questions": r_questions,
            }
        )

    if not topics:
        topics = [
            {
                "title": f"{title} — Temel Anlatım",
                "difficulty": "Temel",
                "simple_summary": str(data.get("overview_simple", "Doküman konu anlatımı oluşturuldu.")),
                "analogy": str(data.get("big_picture_analogy", "")),
                "examples": [],
                "key_concepts": [],
                "reinforcement_questions": [],
            }
        ]

    return {
        "overview_simple": str(data.get("overview_simple", "")).strip(),
        "big_picture_analogy": str(data.get("big_picture_analogy", "")).strip(),
        "study_roadmap": [str(x).strip() for x in (data.get("study_roadmap") or []) if str(x).strip()][:6],
        "key_takeaways": [str(x).strip() for x in (data.get("key_takeaways") or []) if str(x).strip()][:6],
        "topics": topics,
    }


def expand_topic_lesson(
    *,
    doc: Dict[str, Any],
    topic: Dict[str, Any],
    raw_text: str,
    api_key: str,
    model: str,
    fallback_models: Optional[List[str]] = None,
    cooldown_sec: int = DEFAULT_OVERLOAD_COOLDOWN_SEC,
) -> Dict[str, str]:
    """Bir konu başlığını kısa özet olmaktan çıkarıp PDF sayfaları ve görselleriyle baştan sona detaylı anlatır."""
    query_ctx = f"{topic['title']} {topic.get('source_ref', '')}"
    excerpt = _select_relevant_excerpt(raw_text, query_ctx, max_chars=24000)

    if api_key and model:
        loaded_visuals = _select_relevant_visuals(doc, query_ctx, topic, max_images=4)
        media_parts = [(b, m) for b, m, _ in loaded_visuals]
        pages_note = (
            ", ".join(f"Sayfa {pno}" for _, _, pno in loaded_visuals) if loaded_visuals else "Yok"
        )
        prompt = f"""
Sen üniversite düzeyinde ders veren, ama konuyu HİÇ bilmeyen bir öğrenciye bile sıfırdan, sabırla ve eksiksiz öğreten bir eğitmensin.

Doküman: {doc.get('title', 'Ders Notu')}
Konu Başlığı: {topic['title']}
İlgili Kaynak/Sayfalar: {topic.get('source_ref', '')}
Ekli Görsel Sayfalar: {pages_note}

PDF'ten İlgili İçerik:
\"\"\"
{excerpt}
\"\"\"

Görev:
- **ÖZET YAZMA!** Bu konuyu **baştan sona**, hiçbir alt başlığı, tanımı, özelliği, formülü veya çözümlü/görselli örneği atlamadan kapsamlı bir ders anlatımı (`simple_summary`) olarak yaz (zengin Markdown + LaTeX `$...$` / `$$...$$`).
- Şu yapıyı izle:
  1. `#### Konunun Amacı ve Temel Mantığı` — Bu başlık neden var, ne problemi çözer?
  2. Alt başlıklar halinde PDF'teki TÜM alt konular, tanımlar, kurallar, algoritmalar/adımlar ve karşılaştırmalar.
  3. Formül varsa önce denklemi yaz, sonra her sembolün anlamını madde madde açıkla.
  4. Metnin uygun yerlerine 2–3 adet kısa, betimlemeli örnek serpiştir (`> *Kısa Betimlemeli Örnek:* ...`).
  5. İlgili sayfalarda şekil, tablo veya çözümlü soru/örnek varsa verilen değerleri, kullanılan kuralı ve adım adım çözümünü anlatımın içinde açıkça açıkla.
  6. `#### Sık Karıştırılan Noktalar ve Kısa Toparlama` — Öğrencinin dikkat etmesi gereken 2-3 püf nokta.
- Yalnızca PDF ve ekli görsellerdeki bilgilere sadık kal; uydurma bilgi veya sayı ekleme.

Çıktıyı KESİNLİKLE şu JSON formatında ve Türkçe döndür:
{{
  "simple_summary": "Zengin, baştan sona kapsamlı Türkçe ders anlatımı (Markdown + LaTeX)",
  "analogy": "Konuyu pekiştiren 1-2 cümlelik net günlük hayat benzetmesi"
}}
"""
        res = _call_gemini_json(
            api_key=api_key,
            model=model,
            prompt=prompt,
            temperature=0.25,
            fast_mode=True,
            max_output_tokens=4096,
            schema=TopicLessonSchema,
            fallback_models=fallback_models,
            cooldown_sec=cooldown_sec,
            media_parts=media_parts or None,
        )
        text_out = str(res.get("simple_summary", "")).strip()
        if text_out:
            return {
                "simple_summary": text_out,
                "analogy": str(res.get("analogy", "")).strip() or topic.get("analogy", ""),
            }

    return _demo_expand_topic_lesson(topic, excerpt)


def _demo_expand_topic_lesson(topic: Dict[str, Any], excerpt: str) -> Dict[str, str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", excerpt or "") if len(p.strip()) >= 35]
    body_blocks = [f"#### {topic['title']} — Baştan Sona Anlatım"]
    if topic.get("simple_summary"):
        body_blocks.append(topic["simple_summary"].strip())
    added = 0
    for p in paragraphs:
        clean_p = re.sub(r"\[Sayfa\s+\d+\]\s*", "", p).strip()
        if not clean_p or clean_p[:60] in (topic.get("simple_summary") or ""):
            continue
        body_blocks.append(clean_p)
        added += 1
        if added >= 6:
            break
    concepts = topic.get("key_concepts") or []
    if concepts:
        body_blocks.append(
            "#### Kavramları Birleştirme\n"
            + "\n".join(f"- **{c.get('term', '')}:** {c.get('simple_definition', '')}" for c in concepts)
        )
    return {
        "simple_summary": "\n\n".join(body_blocks),
        "analogy": topic.get("analogy", ""),
    }


# ==============================================================================
# 2) ADAPTİF MİNİ TEST ÜRETİCİ
# ==============================================================================

def generate_mini_quiz(
    *,
    doc_title: str,
    topics: List[Dict[str, Any]],
    mode: str,
    question_count: int,
    api_key: str,
    model: str,
    source_type: str = "",
    filename: str = "",
    previous_questions: Optional[List[str]] = None,
    fallback_models: Optional[List[str]] = None,
    cooldown_sec: int = DEFAULT_OVERLOAD_COOLDOWN_SEC,
) -> List[Dict[str, Any]]:
    """
    mode:
      - 'general': tüm konulardan dengeli mini test
      - 'adaptive_focus': eksik / gelişmekte olan konulara odaklanan adaptif mini test
      - 'topic_single': tek bir konuya odaklı pekiştirme testi
    """
    if not topics:
        raise ValueError("Test oluşturmak için en az bir konu gereklidir.")

    question_count = max(2, min(10, int(question_count)))
    prev_qs = [q.strip() for q in (previous_questions or []) if q and q.strip()]

    # Örnek dokümanlar için demo modunda zengin soru bankasını kullan
    if not api_key and source_type == "sample" and filename in SAMPLE_DOCUMENTS:
        return _demo_sample_quiz(SAMPLE_DOCUMENTS[filename], topics, mode, question_count, prev_qs)

    if api_key:
        topics_context = []
        for t in topics:
            topics_context.append(
                {
                    "topic_id": t["id"],
                    "title": t["title"],
                    "source_ref": t.get("source_ref", ""),
                    "mastery_score": t["mastery_score"],
                    "status": t["status"],
                    "simple_summary": t["simple_summary"],
                    "key_concepts": t["key_concepts"],
                }
            )

        focus_note = (
            "Bu bir ADAPTİF ODAK TESTİDİR. Öğrenci bu konularda daha önce zorlandı veya eksiği var. "
            "Soruları ezberden uzak, kavramayı ve uygulamayı ölçen, yaygın kavram yanılgılarını açığa çıkaran ve "
            "açıklaması (explanation) öğretici olacak şekilde hazırla."
            if mode in ("adaptive_focus", "topic_single")
            else "Bu bir GENEL MİNİ TESTTİR. Verilen konulara dengeli dağılan, Bloom taksonomisi düzeylerine (Hatırlama, Kavrama, Uygulama, Analiz) yayılmış sorular hazırla."
        )

        avoid_block = (
            f"\nDAHA ÖNCE SORULAN SORULAR (Bunları kesinlikle tekrarlama, farklı açıdan sor):\n{json.dumps(prev_qs[:15], ensure_ascii=False)}\n"
            if prev_qs
            else ""
        )

        prompt = f"""
Sen adaptif bir öğrenme sisteminin ölçme-değerlendirme uzmanısın.

Doküman: {doc_title}
Test Modu: {mode}
Talimat: {focus_note}
İstenen Soru Sayısı: {question_count}

Hedef Konular (JSON):
{json.dumps(topics_context, ensure_ascii=False)}
{avoid_block}
Kurallar:
- Her soru mutlaka yukarıdaki listeden geçerli bir `topic_id` ve `topic_title` içermeli.
- Soruları Bloom taksonomisine göre çeşitlendir (`bloom_level`: "Hatırlama" | "Kavrama" | "Uygulama" | "Analiz"); özellikle "Kavrama" ve "Uygulama" ağırlıklı ol.
- Her sorunun tam 4 şıkkı (`options`) olmalı ve yalnızca 1 doğru cevabı (`correct_index`: 0, 1, 2 veya 3) olmalı.
- Doğru cevabın index'i tüm sorularda aynı olmamalı (0, 1, 2, 3 arasında dengeli dağıt).
- `explanation` alanı doğru cevabın neden doğru olduğunu 1-2 sade cümleyle açıklamalı; `source_ref` alanına ilgili sayfa/bölüm bilgisini yaz.
- Çıktı KESİNLİKLE şu JSON formatında olmalı:

{{
  "questions": [
    {{
      "topic_id": 1,
      "topic_title": "Konu Başlığı",
      "question": "Soru metni?",
      "options": ["Şık A", "Şık B", "Şık C", "Şık D"],
      "correct_index": 2,
      "explanation": "Neden doğru olduğuna dair net, öğretici açıklama.",
      "difficulty": "Temel | Orta | İleri",
      "bloom_level": "Hatırlama | Kavrama | Uygulama | Analiz",
      "source_ref": "Sayfa 1 veya Bölüm 1"
    }}
  ]
}}
"""
        data = _call_gemini_json(
            api_key=api_key,
            model=model,
            prompt=prompt,
            temperature=0.45,
            schema=QuizResponseSchema,
            fallback_models=fallback_models,
            cooldown_sec=cooldown_sec,
        )
        valid_map = {t["id"]: t for t in topics}
        fallback_topic = topics[0]
        cleaned_questions = []
        valid_blooms = {"Hatırlama", "Kavrama", "Uygulama", "Analiz"}
        for idx, q in enumerate(data.get("questions") or []):
            options = [str(o).strip() for o in (q.get("options") or []) if str(o).strip()]
            if len(options) < 4:
                continue
            options = options[:4]
            try:
                tid = int(q.get("topic_id"))
            except (TypeError, ValueError):
                tid = fallback_topic["id"]
            if tid not in valid_map:
                tid = topics[idx % len(topics)]["id"]

            try:
                c_idx = int(q.get("correct_index", 0))
            except (TypeError, ValueError):
                c_idx = 0
            c_idx = max(0, min(3, c_idx))

            bloom = str(q.get("bloom_level", "Kavrama")).strip().capitalize()
            if bloom not in valid_blooms:
                bloom = "Kavrama"

            src_ref = str(q.get("source_ref", "")).strip() or valid_map[tid].get("source_ref", "")
            cleaned_questions.append(
                {
                    "id": f"q_{idx + 1}",
                    "topic_id": tid,
                    "topic_title": valid_map[tid]["title"],
                    "question": str(q.get("question", "")).strip(),
                    "options": options,
                    "correct_index": c_idx,
                    "explanation": str(q.get("explanation", "")).strip(),
                    "difficulty": str(q.get("difficulty", "Orta")).strip(),
                    "bloom_level": bloom,
                    "source_ref": src_ref,
                }
            )
        if cleaned_questions:
            return cleaned_questions[:question_count]

    return _demo_generate_quiz(topics, question_count, prev_qs)


# ==============================================================================
# 3) EKSİK KONU İÇİN "DAHA BASİT ANLAT" (FEYNMAN MİKRO DERSİ)
# ==============================================================================

def reexplain_weak_topic(
    *,
    doc_title: str,
    topic: Dict[str, Any],
    raw_text: str,
    api_key: str,
    model: str,
    fallback_models: Optional[List[str]] = None,
    cooldown_sec: int = DEFAULT_OVERLOAD_COOLDOWN_SEC,
) -> Dict[str, Any]:
    if api_key:
        excerpt = _select_relevant_excerpt(raw_text, f"{topic['title']} {topic['simple_summary']}", max_chars=12000)
        prompt = f"""
Bir öğrenci '{doc_title}' dokümanındaki '{topic['title']}' konusunda mini testte zorlandı (Hakimiyet: %{topic['mastery_score']}).
Bu konuyu Feynman Tekniği ile, konuyu HİÇ bilmeyen birine anlatır gibi eskisinden DAHA BASİT, adım adım ve yeni bir benzetmeyle tekrar anlat.
Formüller varsa LaTeX ($...$) kullan.

Mevcut Özet: {topic['simple_summary']}
Mevcut Benzetme (bunu tekrarlama, YENİ bir benzetme bul): {topic['analogy']}
Anahtar Kavramlar: {json.dumps(topic['key_concepts'], ensure_ascii=False)}

Dokümandan İlgili Bağlam:
\"\"\"
{excerpt}
\"\"\"

Çıktıyı KESİNLİKLE şu JSON formatında ve Türkçe döndür:
{{
  "explanation": "Adım adım, çok sade, sıcak dilli yeni anlatım (4-6 cümle)",
  "fresh_analogy": "Öncekinden farklı, çok akılda kalıcı yeni günlük hayat benzetmesi",
  "common_mistakes": [
    "Öğrencilerin bu konuda sık düştüğü hata 1 ve doğrusu",
    "Öğrencilerin bu konuda sık düştüğü hata 2 ve doğrusu"
  ],
  "memory_tip": "Tek cümlelik akılda tutma formülü / ipucu",
  "micro_checks": [
    {{"question": "Çok kısa hızlı kontrol sorusu 1", "answer": "Kısa net cevap 1"}},
    {{"question": "Çok kısa hızlı kontrol sorusu 2", "answer": "Kısa net cevap 2"}}
  ]
}}
"""
        res = _call_gemini_json(
            api_key=api_key,
            model=model,
            prompt=prompt,
            temperature=0.45,
            schema=ReexplanationSchema,
            fallback_models=fallback_models,
            cooldown_sec=cooldown_sec,
        )
        return {
            "explanation": str(res.get("explanation", "")).strip(),
            "fresh_analogy": str(res.get("fresh_analogy", "")).strip(),
            "common_mistakes": [str(x).strip() for x in (res.get("common_mistakes") or []) if str(x).strip()][:4],
            "memory_tip": str(res.get("memory_tip", "")).strip(),
            "micro_checks": [
                {"question": str(m.get("question", "")).strip(), "answer": str(m.get("answer", "")).strip()}
                for m in (res.get("micro_checks") or [])
                if isinstance(m, dict) and m.get("question")
            ][:3],
        }

    return _demo_reexplain_topic(topic)


# ==============================================================================
# 4) KONUYA ÖZEL YENİ SOMUT ÖRNEKLER ÜRETME
# ==============================================================================

def generate_missing_level_examples(
    *,
    doc_title: str,
    topic: Dict[str, Any],
    missing_levels: List[str],
    raw_text: str,
    api_key: str,
    model: str,
    fallback_models: Optional[List[str]] = None,
    cooldown_sec: int = DEFAULT_OVERLOAD_COOLDOWN_SEC,
) -> List[Dict[str, Any]]:
    """Bir konuda eksik olan Kolay / Orta / Zor seviye örneklerini tek çağrıda tamamlar."""
    ordered_missing = [lvl for lvl in REQUIRED_EXAMPLE_LEVELS if lvl in (missing_levels or [])]
    if not ordered_missing:
        return []

    collected: Dict[str, Dict[str, Any]] = {}
    if api_key:
        try:
            excerpt = _select_relevant_excerpt(
                raw_text, f"{topic['title']} {topic.get('simple_summary', '')}", max_chars=7000
            )
            existing_titles = [
                e.get("title", "") for e in (topic.get("examples") or []) if isinstance(e, dict)
            ]
            template_items = ",\n    ".join(
                json.dumps(
                    {
                        "level": lvl,
                        "title": f"{lvl} seviye somut örnek başlığı",
                        "scenario": f"{lvl} seviye senaryo (1-2 cümle)",
                        "step_by_step": ["Adım 1: ...", "Adım 2: ..."],
                        "takeaway": "Tek cümlelik ana ders",
                    },
                    ensure_ascii=False,
                )
                for lvl in ordered_missing
            )
            prompt = f"""
Sen bir eğitim koçusun. '{doc_title}' ders notundaki '{topic['title']}' konusu için
eksik kalan şu zorluk seviyelerinin HER BİRİNDEN tam 1 adet somut, adım adım Türkçe örnek üret: {', '.join(ordered_missing)}.

Konu Özeti: {topic.get('simple_summary', '')}
Anahtar Kavramlar: {json.dumps(topic.get('key_concepts', []), ensure_ascii=False)}
Mevcut Örnek Başlıkları (tekrarlama): {json.dumps(existing_titles, ensure_ascii=False)}

İlgili Doküman Bağlamı:
\"\"\"
{excerpt}
\"\"\"

Çıktıyı KESİNLİKLE şu JSON formatında döndür (her istenen seviye için 1 eleman):
{{
  "examples": [
    {template_items}
  ]
}}
"""
            res = _call_gemini_json(
                api_key=api_key,
                model=model,
                prompt=prompt,
                temperature=0.45,
                fast_mode=True,
                max_output_tokens=1500,
                schema=MoreExamplesSchema,
                fallback_models=fallback_models,
                cooldown_sec=cooldown_sec,
            )
            parsed_list = _normalize_examples(res.get("examples"))
            for item in parsed_list:
                lvl = item["level"]
                if lvl in ordered_missing and lvl not in collected:
                    collected[lvl] = item
        except AIServiceError:
            pass

    # Hâlâ eksik seviye kaldıysa çevrimdışı yapısal üretimle kesin tamamla
    still_missing = [lvl for lvl in ordered_missing if lvl not in collected]
    if still_missing:
        fallback_all = _demo_generate_examples(topic, "günlük hayat", "Tümü")
        for fb_item in fallback_all:
            lvl = fb_item["level"]
            if lvl in still_missing and lvl not in collected:
                collected[lvl] = fb_item

    return [collected[lvl] for lvl in ordered_missing if lvl in collected]


def generate_more_examples(
    *,
    doc_title: str,
    topic: Dict[str, Any],
    context_theme: str,
    level: str,
    raw_text: str,
    api_key: str,
    model: str,
    fallback_models: Optional[List[str]] = None,
    cooldown_sec: int = DEFAULT_OVERLOAD_COOLDOWN_SEC,
) -> List[Dict[str, Any]]:
    theme = (context_theme or "günlük hayat").strip()
    target_level = (level or "Tümü").strip().capitalize()
    if target_level not in ("Kolay", "Orta", "Zor"):
        target_level = "Tümü"
    existing_titles = [e.get("title", "") for e in (topic.get("examples") or []) if isinstance(e, dict)]

    if api_key:
        excerpt = _select_relevant_excerpt(raw_text, f"{topic['title']} {topic['simple_summary']}", max_chars=9000)
        level_instruction = (
            "1 adet 'Kolay' (çok sade başlangıç), 1 adet 'Orta' (gerçek uygulama) ve 1 adet 'Zor' (ileri düzey/uç durum) olmak üzere toplam 3 örnek üret."
            if target_level == "Tümü"
            else f"Tamamı '{target_level}' seviyesinde 2 adet somut, akılda kalıcı örnek üret."
        )
        prompt = f"""
Sen karmaşık konuları akılda kalıcı, somut ve adım adım örneklerle anlatan bir eğitim koçusun.

Doküman: {doc_title}
Konu Başlığı: {topic['title']}
Konu Özeti: {topic['simple_summary']}
Anahtar Kavramlar: {json.dumps(topic.get('key_concepts', []), ensure_ascii=False)}
İstenen Örnek Teması / Alanı: {theme}
İstenen Zorluk Seviyesi: {target_level}
Daha Önce Verilen Örnek Başlıkları (bunları tekrarlama, YEPYENİ örnekler ver): {json.dumps(existing_titles, ensure_ascii=False)}

İlgili Doküman Bağlamı:
\"\"\"
{excerpt}
\"\"\"

Görev:
- '{topic['title']}' konusu için '{theme}' alanından {level_instruction}
- Her örnekte `level` ("Kolay" | "Orta" | "Zor"), gerçekçi bir `scenario`, 2-3 maddelik `step_by_step` ve tek cümlelik `takeaway` olsun.
- Çıktıyı KESİNLİKLE şu JSON formatında ve Türkçe döndür:

{{
  "examples": [
    {{
      "level": "Kolay | Orta | Zor",
      "title": "Akılda kalıcı örnek başlığı",
      "scenario": "Somut senaryo (1-2 cümle)",
      "step_by_step": [
        "1. adım açıklaması",
        "2. adım açıklaması",
        "3. adım açıklaması"
      ],
      "takeaway": "Bu örnekten akılda kalacak tek cümlelik sonuç"
    }}
  ]
}}
"""
        res = _call_gemini_json(
            api_key=api_key,
            model=model,
            prompt=prompt,
            temperature=0.55,
            schema=MoreExamplesSchema,
            fallback_models=fallback_models,
            cooldown_sec=cooldown_sec,
        )
        examples = _normalize_examples(
            res.get("examples"),
            default_level=None if target_level == "Tümü" else target_level,
        )
        if examples:
            return examples

    return _demo_generate_examples(topic, theme, target_level)


def _demo_generate_examples(topic: Dict[str, Any], theme: str, target_level: str = "Tümü") -> List[Dict[str, Any]]:
    concepts = topic.get("key_concepts") or []
    c1 = concepts[0]["term"] if len(concepts) > 0 else topic["title"]
    c1_def = concepts[0]["simple_definition"] if len(concepts) > 0 else topic["simple_summary"][:140]
    c2 = concepts[1]["term"] if len(concepts) > 1 else "temel kural"
    clean_theme = theme.strip() or "Günlük Hayat"
    summary_short = topic["simple_summary"][:170].rstrip(".")

    all_three = [
        {
            "level": "Kolay",
            "title": f"{clean_theme.capitalize()} — Temel Seviye '{c1}' Örneği",
            "scenario": f"'{clean_theme}' alanında konuyu ilk kez gören biri için en yalın örneğe bakalım.",
            "step_by_step": [
                f"Önce '{c1}' kavramını tanı: {c1_def[:120]}.",
                f"Basit kural: {summary_short}.",
            ],
            "takeaway": f"'{c1}' mantığını tek bir günlük durumla eşleştirdiğinde temel yapı hemen oturur.",
        },
        {
            "level": "Orta",
            "title": f"{clean_theme.capitalize()} — Uygulamalı '{topic['title']}' Senaryosu",
            "scenario": f"'{clean_theme}' içinde '{c1}' ile '{c2}' kavramlarını birlikte kullanman gereken gerçek bir karar anı düşün.",
            "step_by_step": [
                f"Durumu analiz et ve '{c1}' unsurunun sisteme etkisini ölç.",
                f"'{c2}' ile etkileşimini değerlendirerek en tutarlı adımı seç.",
                "Sonucu kontrol et ve gerekirse yaklaşımını güncelle.",
            ],
            "takeaway": f"Orta seviyede önemli olan, tek bir kavramı değil kavramlar arası ilişkiyi yönetmektir.",
        },
        {
            "level": "Zor",
            "title": f"{clean_theme.capitalize()} — Zorlayıcı Uç Durum ve Hata Analizi",
            "scenario": f"'{clean_theme}' bağlamında alışılmışın dışında veya kısıtlı bir senaryoda '{topic['title']}' nasıl test edilir?",
            "step_by_step": [
                f"Yanlış yaklaşım: '{c1}' varsayımını sorgulamadan uygulamak gizli hatalara yol açar.",
                f"İleri çözüm: Sınır koşullarını kontrol edip '{c2}' dengesini gözeterek karar vermek gerekir.",
            ],
            "takeaway": "Konuyu derinlemesine bilmek, standart dışı ve zorlayıcı durumlarda da doğru stratejiyi seçebilmektir.",
        },
    ]

    if target_level in EXAMPLE_LEVEL_ORDER:
        filtered = [ex for ex in all_three if ex["level"] == target_level]
        extra = {
            "level": target_level,
            "title": f"{clean_theme.capitalize()} — Ek {target_level} Seviye Karşılaştırma",
            "scenario": f"Aynı '{clean_theme}' senaryosunda doğru ve yanlış adımı '{target_level.lower()}' düzeyde karşılaştıralım.",
            "step_by_step": [
                f"Doğru adımda '{c1}' temel alınarak tutarlı sonuç elde edilir.",
                f"Hatalı adımda '{c2}' göz ardı edildiği için süreç aksar.",
            ],
            "takeaway": f"'{target_level}' seviyedeki karşılaştırmalar ince farkları kalıcı olarak kavramanı sağlar.",
        }
        return filtered + [extra]
    return all_three


# ==============================================================================
# 0) GÖRSEL / ŞEMA / FORMÜL TRANSKRİPSİYONU (MULTIMODAL GEMINI VISION)
# ==============================================================================

def transcribe_document_visuals(
    *,
    doc_title: str,
    visuals: List[Dict[str, Any]],
    api_key: str,
    model: str,
    fallback_models: Optional[List[str]] = None,
    cooldown_sec: int = DEFAULT_OVERLOAD_COOLDOWN_SEC,
) -> Dict[int, str]:
    """PDF/DOCX görsel sayfalarındaki şema, diyagram, tablo, formül ve sayısal parametreleri metne döker."""
    if not api_key or not visuals:
        return {}

    descriptions: Dict[int, str] = {}
    batch_size = 4
    batches = [visuals[start : start + batch_size] for start in range(0, len(visuals), batch_size)]

    def _run_batch(batch: List[Dict[str, Any]]) -> Dict[int, str]:
        page_nums = [int(v["page_number"]) for v in batch]
        media_parts = [(v["image_bytes"], v.get("mime_type", "image/jpeg")) for v in batch]
        prompt = f"""
'{doc_title}' dokümanına ait aşağıdaki {len(batch)} adet sayfa görselini (sırasıyla Sayfa {', '.join(str(p) for p in page_nums)}) dikkatlice incele.

Görev:
- Her sayfadaki diyagram, yapay sinir ağı şekli, tablo, grafik, ok bağlantısı, formül ve sayısal değerleri (örneğin ağırlıklar w1=..., w2=..., bias b1=..., girdi i1=..., beklenen çıktı vb.) EKSİKSİZ biçimde Türkçe olarak metne aktar.
- Hiçbir sayısal değeri atlama veya tahmin etme; yalnızca görselde açıkça gördüğün değerleri yaz.
- Yalnızca düz metin içeren ve ek görsel/şema barındırmayan sayfalar için en fazla 1 kısa cümle yaz.

Çıktıyı KESİNLİKLE şu JSON formatında döndür:
{{
  "pages": [
    {{"page_number": {page_nums[0]}, "description": "Görseldeki tüm şema, formül, ok bağlantıları ve sayısal değerlerin eksiksiz açıklaması"}}
  ]
}}
"""
        batch_out: Dict[int, str] = {}
        try:
            res = _call_gemini_json(
                api_key=api_key,
                model=model,
                prompt=prompt,
                temperature=0.1,
                fast_mode=True,
                max_output_tokens=1400,
                schema=VisualTranscriptionBatchSchema,
                fallback_models=fallback_models,
                cooldown_sec=cooldown_sec,
                media_parts=media_parts,
            )
            for item in res.get("pages") or []:
                pno = int(item.get("page_number", 0))
                desc = str(item.get("description", "")).strip()
                if pno in page_nums and desc:
                    batch_out[pno] = desc
        except AIServiceError:
            pass
        return batch_out

    if len(batches) == 1:
        descriptions.update(_run_batch(batches[0]))
    else:
        with ThreadPoolExecutor(max_workers=min(4, len(batches))) as pool:
            for batch_res in pool.map(_run_batch, batches):
                descriptions.update(batch_res)

    return descriptions


# ==============================================================================
# 5) DOKÜMAN VE KONU BAZLI AI SOHBET ASİSTANI
# ==============================================================================

def _is_problem_solving_request(question: str) -> bool:
    low = (question or "").lower()
    triggers = (
        "çöz", "coz", "hesapla", "adım adım", "adim adim", "örneği", "ornegi",
        "soruyu", "soru var", "beraber", "işlem", "islem", "sonuç kaç", "sonuc kac",
        "nasıl bulunur", "nasil bulunur", "ileri geçiş", "ileri gecis", "forward pass",
        "geri yayılım", "geri yayilim", "backward pass", "formül", "formul",
        "türev", "turev", "integral", "matris", "değerini bul", "degerini bul",
        "baştan", "bastan", "son sayfa", "sayfa ",
    )
    return any(tok in low for tok in triggers)


def _select_relevant_visuals(
    doc: Dict[str, Any],
    question: str,
    topic: Optional[Dict[str, Any]],
    max_images: int = 4,
) -> List[Tuple[bytes, str, int]]:
    """Soru ve aktif konuya en uygun kaydedilmiş sayfa görsellerini diskten yükler."""
    visuals_meta = doc.get("page_visuals") or []
    if not visuals_meta:
        return []

    max_page = max((int(v.get("page_number", 0)) for v in visuals_meta), default=doc.get("page_count") or 0)
    ctx_text = f"{question} {(topic.get('source_ref', '') if topic else '')} {(topic.get('title', '') if topic else '')}"
    mentioned_pages = set(_extract_mentioned_pages(ctx_text, max_page=max_page))

    q_tokens = {
        w.lower()
        for w in re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü0-9]{2,}", question)
        if w.lower() not in TURKISH_STOPWORDS
    }

    scored = []
    for v in visuals_meta:
        pno = int(v.get("page_number", 0))
        path_str = v.get("path", "")
        if not path_str:
            continue
        p = Path(path_str)
        if not p.exists():
            continue
        desc_low = str(v.get("description", "")).lower()
        score = 0
        if pno in mentioned_pages:
            score += 30
        score += sum(2 for tok in q_tokens if tok in desc_low)
        scored.append((score, pno, p))

    if not scored:
        return []

    # Eğer özel sayfa/eşleşme bulunamadıysa ve soru görsel/örnek içeriyorsa son görselleri de değerlendir
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    chosen = scored[:max_images]
    chosen.sort(key=lambda item: item[1])

    loaded: List[Tuple[bytes, str, int]] = []
    for _, pno, p in chosen:
        try:
            loaded.append((p.read_bytes(), "image/jpeg", pno))
        except OSError:
            continue
    return loaded


def _needs_pdf_visuals(question: str, has_user_images: bool) -> int:
    """Soruya göre gönderilecek maksimum PDF sayfa görseli sayısını döndürür (gereksiz Vision yükünü önler)."""
    low = (question or "").lower()
    explicit_page = bool(
        re.search(r"(?:sayfa|page|s\.)\s*\d+|\d+\.\s*sayfa|son sayfa|ilk sayfa|en son", low)
    )
    if has_user_images:
        return 1 if explicit_page else 0
    if explicit_page:
        return 2
    visual_terms = ("görsel", "gorsel", "şekil", "sekil", "diyagram", "şema", "sema", "tablo", "grafik", "çizim", "cizim")
    if any(tok in low for tok in visual_terms):
        return 2
    return 0


def answer_document_question(
    *,
    doc: Dict[str, Any],
    raw_text: str,
    question: str,
    history: List[Dict[str, Any]],
    topic: Optional[Dict[str, Any]],
    api_key: str,
    model: str,
    fallback_models: Optional[List[str]] = None,
    cooldown_sec: int = DEFAULT_OVERLOAD_COOLDOWN_SEC,
    user_image: Optional[Tuple[bytes, str]] = None,
    user_images: Optional[List[Tuple[bytes, str]]] = None,
) -> Dict[str, Any]:
    attached_user_images: List[Tuple[bytes, str]] = list(user_images or [])
    if user_image is not None:
        attached_user_images.append(user_image)
    attached_user_images = attached_user_images[:4]

    if api_key:
        query_ctx = f"{question} {topic['title'] if topic else ''} {topic.get('source_ref', '') if topic else ''}"
        is_problem_solve = _is_problem_solving_request(question) or bool(attached_user_images)
        excerpt = _select_relevant_excerpt(
            raw_text,
            query_ctx,
            max_chars=16000 if is_problem_solve else 11000,
        )
        topics_brief = [
            {
                "id": t["id"],
                "title": t["title"],
                "source_ref": t.get("source_ref", ""),
                "summary": t["simple_summary"][:200],
            }
            for t in (doc.get("topics") or [])
        ]
        recent_history = [
            {"role": m["role"], "content": m["content"][:550]}
            for m in history[-6:]
        ]
        focused_topic_block = (
            f"Öğrencinin özellikle odaklandığı konu:\nBaşlık: {topic['title']}\nKaynak: {topic.get('source_ref', '')}\nÖzet: {topic['simple_summary']}\nBenzetme: {topic['analogy']}\n"
            if topic
            else "Öğrenci tüm doküman kapsamında genel bir soru soruyor."
        )

        # Gereksiz Vision gecikmesini önle: yalnızca sayfa/görsel sorulduğunda ilgili PDF görselini ekle
        max_pdf_imgs = _needs_pdf_visuals(question, has_user_images=bool(attached_user_images))
        loaded_visuals = (
            _select_relevant_visuals(doc, question, topic, max_images=max_pdf_imgs)
            if max_pdf_imgs > 0
            else []
        )
        media_parts: List[Tuple[bytes, str]] = [(b, m) for b, m, _ in loaded_visuals]
        visual_notes: List[str] = []
        if loaded_visuals:
            pages_str = ", ".join(f"Sayfa {pno}" for _, _, pno in loaded_visuals)
            visual_notes.append(f"Bu mesajla birlikte dokümanın şu görsel sayfaları da eklidir: {pages_str}.")
        if attached_user_images:
            media_parts.extend(attached_user_images)
            visual_notes.append(
                f"Öğrenci bu mesajla birlikte {len(attached_user_images)} adet ekran görüntüsü (SS) gönderdi. "
                "Ekran görüntüsündeki TÜM yazıları, sayıları, ağırlıkları, bias değerlerini, okları, formülleri ve tabloları dikkatlice oku ve doğrudan çözümde kullan! "
                "Öğrenci görseli doğrudan sohbete eklediği için `in_document` değerini `true` yap ve görseldeki soruyu eksiksiz çöz."
            )
        visual_context_block = "\n".join(visual_notes) if visual_notes else "Bu çağrıda ekli sayfa görseli bulunmuyor."
        solving_rules = (
            """
KRİTİK — ADIM ADIM PROBLEM / ÖRNEK ÇÖZÜM MODU AKTİF:
- KESİNLİKLE kısa bir özet verip geçiştirme! Konudan sapan genel benzetmelerle (ör. yemek tarifi/mutfak benzetmesi) cevabı geçiştirme.
- Soruyu veya kaynaktaki örneği EN BAŞTAN SONUNA KADAR, hiçbir ara adımı veya bileşeni atlamadan TAM çöz:
  1. **Verilen Değerler:** Metinde ve ekli görsellerde bulunan TÜM girdileri, ağırlıkları (w1, w2...), sapmaları (bias), hedef çıktıları ve parametreleri tek tek listele.
  2. **Kullanılacak Formüller:** İlgili formülleri açıkça LaTeX ($...$ veya $$...$$) ile yaz.
  3. **Adım Adım Tam Hesaplama:** Her katmanı, her nöronu ve her değişkeni (ör. sadece h1'i değil; h1, h2, o1, o2 gibi tüm adımları!) sayıları tek tek yerine koyarak, ara çarpım/toplam ve aktivasyon sonuçlarıyla birlikte eksiksiz hesapla.
  4. **Nihai Sonuç:** Bulunan tüm sonuçları net bir özetle göster.
- Eğer hesaplama için gerekli bazı sayısal değerler (ör. bazı ağırlıklar veya şekil üzerindeki sayılar) hem metinde hem de mevcut görsellerde GERÇEKTEN yoksa:
  - Asla sayı uydurma ve konuyu geçiştirme!
  - Mevcut verilerle hesaplanabilen tüm adımları tam ve ayrıntılı olarak çöz.
  - Eksik kalan spesifik değerleri (ör. "w3, w4, w7, w8 değerleri metinde yer almıyor") açıkça belirt ve öğrenciye ilgili sayfanın ekran görüntüsünü sohbet kutusundan ekleyebileceğini veya PDF'yi yeniden yükleyebileceğini hatırlat.
"""
            if is_problem_solve
            else "- Teknik terim geçerse parantez içinde sade anlamını ver; öğrenci kavramsal açıklama istiyorsa kısa bir günlük hayat örneği ekle."
        )

        prompt = f"""
Sen sabırlı, titiz ve öğrencinin sorusunu gerçekten çözen bir Türkçe yapay zeka ders koçusun.

Doküman Başlığı: {doc['title']}
Doküman Genel Özeti: {doc['overview_simple']}
{focused_topic_block}

Görsel Bağlam:
{visual_context_block}

Dokümandaki Konular:
{json.dumps(topics_brief, ensure_ascii=False)}

Dokümandan İlgili İçerik (sayfa etiketleri ve varsa görsel transkripsiyonlarıyla):
\"\"\"
{excerpt}
\"\"\"

Önceki Sohbet Geçmişi:
{json.dumps(recent_history, ensure_ascii=False)}

Öğrencinin Yeni Sorusu:
\"\"\"
{question}
\"\"\"

Kurallar:
- Doğrudan, net, anlaşılır ve öğretici Türkçe ile yanıtla; matematiksel formüllerde LaTeX ($...$ ve blok formüllerde $$...$$) kullan.
{solving_rules}
- KAYNAK DOĞRULAMA: Soru dokümanda (veya ekli görsellerde) geçen bilgilere dayanıyorsa `in_document: true` yap ve dayandığın sayfa/bölüm adlarını `citations` listesine yaz (ör. ["Sayfa 22", "Sayfa 23"]).
- Eğer sorulan konu yüklenen dokümanda ve ekli görsellerde GEÇMİYORSA `in_document: false` yap, yanıtın ilk cümlesinde bunu açıkça belirt ("Bu konu yüklediğiniz dokümanda doğrudan yer almıyor.") ve uydurma atıf ekleme (`citations: []`).
- Ayrıca öğrencinin konuyu derinleştirmesi için 2-3 kısa takip sorusu (`follow_ups`) öner.

Çıktıyı KESİNLİKLE şu JSON formatında döndür:
{{
  "answer": "Öğrenciye verilen tam, adım adım ve anlaşılır yanıt (Markdown + LaTeX)",
  "in_document": true,
  "citations": ["Sayfa 1", "Konu Başlığı"],
  "follow_ups": ["Takip sorusu 1?", "Takip sorusu 2?", "Takip sorusu 3?"]
}}
"""
        res = _call_gemini_json(
            api_key=api_key,
            model=model,
            prompt=prompt,
            temperature=0.2 if is_problem_solve else 0.4,
            fast_mode=True,
            max_output_tokens=4096 if is_problem_solve else 1200,
            schema=ChatAnswerSchema,
            fallback_models=fallback_models,
            cooldown_sec=cooldown_sec,
            media_parts=media_parts or None,
        )
        answer = str(res.get("answer", "")).strip()
        in_doc = bool(res.get("in_document", True))
        citations = [str(c).strip() for c in (res.get("citations") or []) if str(c).strip()][:5]
        follow_ups = [str(f).strip() for f in (res.get("follow_ups") or []) if str(f).strip()][:3]
        if answer:
            return {
                "answer": answer,
                "in_document": in_doc,
                "citations": citations if in_doc else [],
                "follow_ups": follow_ups,
            }

    return _demo_answer_question(doc=doc, raw_text=raw_text, question=question, topic=topic)


def _demo_answer_question(
    *,
    doc: Dict[str, Any],
    raw_text: str,
    question: str,
    topic: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    q_words = {
        w.lower()
        for w in re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü]{3,}", question)
        if w.lower() not in TURKISH_STOPWORDS
    }
    topics = doc.get("topics") or []
    raw_low = raw_text.lower()

    # Dokümanla anlamlı kelime örtüşmesi var mı kontrol et (genel/sohbet istekleri hariç)
    generic_study_words = {
        "özet", "ozet", "örnek", "ornek", "anlat", "basit", "sade", "konu", "sınav", "sinav",
        "karıştırılan", "karistirilan", "kural", "neden", "nedir", "nasıl", "nasil", "fark",
    }
    domain_q_words = {w for w in q_words if w not in generic_study_words}
    doc_hits = sum(1 for w in domain_q_words if w in raw_low)

    if domain_q_words and doc_hits == 0 and topic is None:
        return {
            "answer": (
                "Bu soru yüklediğiniz dokümanda doğrudan yer almıyor. "
                "Doküman kapsamındaki konularla ilgili bir soru sorabilir veya soldan ilgili konuyu seçerek "
                "detaylı açıklama isteyebilirsin."
            ),
            "in_document": False,
            "citations": [],
            "follow_ups": [
                f"'{doc['title']}' dokümanının ana kavramlarını özetler misin?",
                "Bu dokümanda en çok karıştırılan noktalar neler?",
            ],
        }

    chosen_topic = topic
    if not chosen_topic and topics:
        best_score = -1
        for t in topics:
            blob = f"{t['title']} {t['simple_summary']} {t.get('analogy', '')}".lower()
            score = sum(1 for w in q_words if w in blob)
            if score > best_score:
                best_score = score
                chosen_topic = t

    citations: List[str] = []
    page_ref = _extract_page_range(raw_text)
    if chosen_topic:
        if chosen_topic.get("source_ref"):
            citations.append(chosen_topic["source_ref"])
        elif page_ref:
            citations.append(page_ref)
        citations.append(chosen_topic["title"])

        concepts = chosen_topic.get("key_concepts") or []
        concept_line = (
            "\n\n**Önemli Kavramlar:**\n"
            + "\n".join(f"- **{c['term']}:** {c['simple_definition']}" for c in concepts[:3])
            if concepts
            else ""
        )
        analogy_line = f"\n\n**Basit Benzetme:** {chosen_topic['analogy']}" if chosen_topic.get("analogy") else ""
        answer = (
            f"Sorun özellikle **{chosen_topic['title']}** konusuyla bağlantılı. En sade haliyle şöyle düşünebilirsin:\n\n"
            f"{chosen_topic['simple_summary']}"
            f"{analogy_line}"
            f"{concept_line}"
        )
        follow_ups = [
            f"'{chosen_topic['title']}' için günlük hayattan başka bir örnek verir misin?",
            f"'{chosen_topic['title']}' konusunda sınavda en çok ne karıştırılır?",
            "Bu konuyu tek cümlede nasıl özetlersin?",
        ]
    else:
        if page_ref:
            citations.append(page_ref)
        answer = (
            f"**{doc['title']}** dokümanına göre temel özet şu şekildedir:\n\n"
            f"{doc.get('overview_simple', '')}"
        )
        follow_ups = [
            "Bu dokümanın en önemli 3 kavramı hangileri?",
            "En baştan çok basit bir örnekle anlatır mısın?",
        ]

    return {
        "answer": answer,
        "in_document": True,
        "citations": list(dict.fromkeys(citations)),
        "follow_ups": follow_ups,
    }


def build_quiz_feedback(
    *,
    score_percent: float,
    weak_topics: List[Dict[str, Any]],
    strong_topics: List[Dict[str, Any]],
) -> str:
    if score_percent >= 85 and not weak_topics:
        return (
            "Harika iş! Bu mini testte konuları çok iyi kavradığını gösterdin. "
            "İstersen diğer konuları pekiştirebilir veya görselli pratik soruları çözebilirsin."
        )
    if weak_topics:
        names = ", ".join(t["title"] for t in weak_topics[:4])
        if score_percent == 0:
            return (
                f"Bu testte tüm sorular eksik kaldı (%{round(score_percent)}). Endişelenme — eksik konularınız şunlar: "
                f"{names}. Önce bu konuların üzerinde duralım! Aşağıdan 'Daha Basit Anlat' ile kısa tekrara geçip "
                "eksik kalan noktaları kapatabilir ve ardından tekrar mini test çözebilirsin."
            )
        return (
            f"Test tamamlandı (%{round(score_percent)}). Eksik konularınız şunlar: {names}. "
            "Önce bu konuların üzerinde duralım! Aşağıdan doğrudan ilgili konuya dönebilir, "
            "'Daha Basit Anlat' ile tekrar edip eksik konulara özel mini test başlatabilirsin."
        )
    if strong_topics:
        return (
            f"Güzel ilerleme (%{round(score_percent)})! Konuların çoğu sağlamlaşıyor; "
            "kısa bir tekrar testiyle %80+ tam hakimiyet seviyesine ulaşabilirsin."
        )
    return "Mini test tamamlandı. Konu bazlı sonuçlarına göre eksik alanlara odaklanarak devam edebilirsin."


# ==============================================================================
# ÇEVRİMDIŞI AKILLI DEMO / HEURİSTİK ANALİZ MOTORU
# ==============================================================================

def _split_sentences(text: str) -> List[str]:
    clean = re.sub(r"\[Sayfa\s+\d+\]\s*", "", text)
    clean = re.sub(r"\s+", " ", clean).strip()
    parts = re.split(r"(?<=[.!?])\s+", clean)
    return [p.strip() for p in parts if len(p.strip()) >= 25]


def _extract_keywords(text: str, limit: int = 6) -> List[str]:
    words = re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü]{4,}", text)
    filtered = [w for w in words if w.lower() not in TURKISH_STOPWORDS]
    counts = Counter(w.lower() for w in filtered)
    # Orijinal yazımı koru (ilk geçtiği şekliyle)
    original_form: Dict[str, str] = {}
    for w in filtered:
        lw = w.lower()
        if lw not in original_form:
            original_form[lw] = w
    top = [original_form[lw] for lw, _ in counts.most_common(limit * 2)]
    return top[:limit]


def _split_into_sections(text: str, title: str) -> List[Tuple[str, str]]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    heading_pattern = re.compile(
        r"^(?:#{1,3}\s+.+|(?:\d+[\.\)]\s+)[A-ZÇĞİÖŞÜa-zçğıöşü].{2,75}|(?:Bölüm|Ünite|Konu|Chapter)\s+\d+.*)$"
    )
    sections: List[Tuple[str, List[str]]] = []
    cur_title = ""
    cur_body: List[str] = []
    pending_page_tags: List[str] = []

    for ln in lines:
        if ln.startswith("[Sayfa ") and ln.endswith("]"):
            pending_page_tags.append(ln)
            continue
        if heading_pattern.match(ln) and len(ln) <= 90:
            if cur_body:
                sections.append((cur_title or f"{title} — Giriş", cur_body))
            cur_title = re.sub(r"^#{1,3}\s*", "", ln).strip()
            cur_body = list(pending_page_tags)
            pending_page_tags = []
        else:
            if pending_page_tags:
                cur_body.extend(pending_page_tags)
                pending_page_tags = []
            cur_body.append(ln)

    if pending_page_tags:
        cur_body.extend(pending_page_tags)
    if cur_body:
        sections.append((cur_title or f"{title} — Ana Bölüm", cur_body))

    # Başlık bulunamadıysa paragrafları 3-5 mantıklı konuya böl
    merged = [
        (t, "\n".join(b))
        for t, b in sections
        if len(re.sub(r"\[Sayfa\s+\d+\]", "", " ".join(b)).strip()) >= 60
    ]
    if len(merged) < 2:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if len(p.strip()) >= 40]
        if len(paragraphs) < 2:
            sentences = _split_sentences(text)
            if not sentences:
                return [(title, text)]
            n_groups = min(4, max(2, math.ceil(len(sentences) / 4)))
            chunk_sz = max(1, math.ceil(len(sentences) / n_groups))
            merged = []
            for i in range(0, len(sentences), chunk_sz):
                chunk_text = " ".join(sentences[i : i + chunk_sz])
                kws = _extract_keywords(chunk_text, limit=2)
                sec_title = f"Bölüm {len(merged) + 1}: {' ve '.join(kws).title()}" if kws else f"Bölüm {len(merged) + 1}"
                merged.append((sec_title, chunk_text))
        else:
            n_groups = min(5, max(2, min(len(paragraphs), 4)))
            chunk_sz = max(1, math.ceil(len(paragraphs) / n_groups))
            merged = []
            for i in range(0, len(paragraphs), chunk_sz):
                chunk_text = "\n\n".join(paragraphs[i : i + chunk_sz])
                kws = _extract_keywords(chunk_text, limit=2)
                sec_title = f"Bölüm {len(merged) + 1}: {' ve '.join(kws).title()}" if kws else f"Bölüm {len(merged) + 1}"
                merged.append((sec_title, chunk_text))

    return merged[:6]


def _score_sentences(text: str, top_n: int = 3) -> List[str]:
    sentences = _split_sentences(text)
    if len(sentences) <= top_n:
        return sentences
    kws = set(k.lower() for k in _extract_keywords(text, limit=12))
    scored = []
    for idx, sent in enumerate(sentences):
        tokens = re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü]{4,}", sent.lower())
        kw_hits = sum(1 for tok in tokens if tok in kws)
        pos_bonus = 1.5 if idx == 0 else (0.5 if idx == len(sentences) - 1 else 0.0)
        length_penalty = 1.0 if 45 <= len(sent) <= 240 else 0.6
        score = (kw_hits + pos_bonus) * length_penalty
        scored.append((idx, score, sent))
    best = sorted(scored, key=lambda x: x[1], reverse=True)[:top_n]
    best.sort(key=lambda x: x[0])
    return [s for _, _, s in best]


def _demo_analyze_document(text: str, title: str) -> Dict[str, Any]:
    sections = _split_into_sections(text, title)
    top_overall_sents = _score_sentences(text, top_n=3)
    overview_simple = (
        f"'{title}' dokümanı temel olarak şu ana fikre odaklanır: "
        + " ".join(top_overall_sents[:2])
    )

    overall_kws = _extract_keywords(text, limit=5)
    kw_label = ", ".join(overall_kws[:3]) if overall_kws else title
    big_picture_analogy = (
        f"Bu konuyu bir yapboz gibi düşünebilirsin: {kw_label} kavramları yapbozun köşe parçalarıdır. "
        "Önce her bir bölümün ana mantığını tek tek kavrayıp ardından mini testlerle parçaları birleştirdiğinde büyük resim netleşir."
    )

    topics: List[Dict[str, Any]] = []
    difficulties = ["Temel", "Temel", "Orta", "Orta", "İleri", "İleri"]

    for idx, (sec_title, sec_body) in enumerate(sections):
        sents = _score_sentences(sec_body, top_n=4)
        all_sents = _split_sentences(sec_body)
        # Kısa özet yerine bölümdeki tüm anlamlı paragrafları koruyarak baştan sona anlatım kur
        raw_paragraphs = [
            re.sub(r"\[Sayfa\s+\d+\]\s*", "", p).strip()
            for p in re.split(r"\n\s*\n", sec_body)
            if len(p.strip()) >= 25
        ]
        summary_body = "\n\n".join(raw_paragraphs[:8]) if raw_paragraphs else (
            " ".join(all_sents[:10]) if all_sents else sec_body[:1500]
        )
        summary = summary_body
        sec_kws = _extract_keywords(sec_body, limit=4)

        key_concepts = []
        for kw in sec_kws[:3]:
            matching = next((s for s in all_sents if kw.lower() in s.lower()), summary_body[:160])
            key_concepts.append(
                {
                    "term": kw.capitalize(),
                    "simple_definition": f"Metindeki bağlamı: {matching[:180]}",
                }
            )

        primary_kw = sec_kws[0] if sec_kws else sec_title
        analogy = (
            f"'{sec_title}' başlığını günlük hayatta bir rehber haritası gibi düşün: "
            f"'{primary_kw}' kavramını anlamak, bu bölümdeki diğer tüm detayların neden var olduğunu çözmeni sağlar."
        )

        demo_examples = [
            {
                "level": "Kolay",
                "title": f"Temel: '{primary_kw}'",
                "scenario": f"{sents[0] if sents else summary[:110]}",
                "step_by_step": [f"Temel odak: '{primary_kw}' görevi."],
                "takeaway": f"Başlangıç noktası: '{primary_kw}'.",
            },
            {
                "level": "Orta",
                "title": f"Uygulama: '{primary_kw.capitalize()}'",
                "scenario": f"{sents[1] if len(sents) > 1 else 'Kavramların birlikte kullanıldığı adım.'}",
                "step_by_step": ["Adımları sırayla uygula ve sonucu kontrol et."],
                "takeaway": "Kavramlar arası bağ kurmak pratiği netleştirir.",
            },
            {
                "level": "Zor",
                "title": f"Kritik Nokta: '{sec_title[:30]}'",
                "scenario": f"{sents[-1] if sents else summary[:110]}",
                "step_by_step": ["Sınır koşulları ve hata risklerini kontrol et."],
                "takeaway": "İleri hakimiyet istisnaları öngörmektir.",
            },
        ]

        # Betimlemeli kısa örneği doğrudan ders notunun içine serpiştir
        inline_example_line = (
            f"\n\n> *Kısa Betimlemeli Örnek:* '{primary_kw}' kavramını gözünde canlandır: "
            f"{(sents[0] if sents else summary)[:150].rstrip('.')}."
        )
        rich_summary = summary + inline_example_line

        kw_list_str = ", ".join(sec_kws[:3]) if sec_kws else sec_title
        detail_s1 = sents[0] if sents else summary_body[:220]
        detail_s2 = next((s for s in all_sents if sec_kws and sec_kws[0].lower() in s.lower()), sents[-1] if sents else detail_s1)
        detail_s3 = sents[-1] if len(sents) > 1 else detail_s1
        reinforcement_questions = [
            {
                "level": "Kolay",
                "question": f"'{sec_title}' konusunun temel amacını ve ana fikrini kendi cümlelerinle açıkla.",
                "hint": f"Özellikle şu kavramlara odaklan: {kw_list_str}.",
                "answer": f"1) Temel odak: {detail_s1}\n2) Bu bölümde {kw_list_str} kavramları temel yapı taşları olarak birlikte çalışır.",
            },
            {
                "level": "Orta",
                "question": f"Bu bölümde '{primary_kw}' kavramı süreçte nasıl bir rol oynar ve diğer adımlarla nasıl bağlantılıdır?",
                "hint": "Kavramın metinde hangi işlem veya sonuçla ilişkili olduğuna bak.",
                "answer": f"1) Kavramın rolü: {detail_s2}\n2) Bağlantı: '{primary_kw}' doğru anlaşıldığında '{sec_title}' başlığındaki sonraki adımların neden uygulandığı netleşir.",
            },
            {
                "level": "Zor",
                "question": f"'{sec_title}' konusunda bir adımda hata yapılırsa veya uç durum oluşursa sonucu nasıl değerlendirirsin?",
                "hint": "Başlangıç varsayımlarını ve sınır koşullarını kontrol et.",
                "answer": f"1) Kritik kontrol noktası: {detail_s3}\n2) Hata analizi: Önce temel girdiler ve kurallar gözden geçirilir; ardından '{primary_kw}' adımının beklenen çıktıyı üretip üretmediği adım adım doğrulanır.",
            },
        ]

        src_ref = _extract_page_range(sec_body) or f"Bölüm {idx + 1}"
        topics.append(
            {
                "title": sec_title[:85],
                "difficulty": difficulties[min(idx, len(difficulties) - 1)],
                "source_ref": src_ref,
                "simple_summary": rich_summary,
                "analogy": analogy,
                "examples": demo_examples,
                "key_concepts": key_concepts,
                "reinforcement_questions": reinforcement_questions,
            }
        )

    takeaways = [f"{t['title']}: {t['simple_summary'][:140].rstrip('.')}." for t in topics[:5]]
    roadmap = [
        f"1. Adım: '{topics[0]['title']}' bölümündeki temel kavramları okuyup kendi cümlelerinle tekrar et.",
        "2. Adım: Her konunun altındaki pekiştirme sorularını cevabı açmadan önce zihninde yanıtla.",
        "3. Adım: Genel Mini Testi çözerek hangi konularda eksiğin olduğunu hemen tespit et.",
        "4. Adım: Zayıf çıkan konularda 'Daha Basit Anlat' aracını aç ve eksik konulara özel testle hakimiyetini %80 üzerine çıkar.",
    ]

    return {
        "overview_simple": overview_simple,
        "big_picture_analogy": big_picture_analogy,
        "study_roadmap": roadmap,
        "key_takeaways": takeaways,
        "topics": topics,
    }


def _demo_sample_quiz(
    sample: Dict[str, Any],
    topics: List[Dict[str, Any]],
    mode: str,
    question_count: int,
    previous_questions: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    by_order = {t["order_index"] - 1: t for t in topics}
    bank = sample.get("quiz_bank", [])
    matching = [q for q in bank if q["topic_index"] in by_order]
    if not matching:
        return _demo_generate_quiz(topics, question_count, previous_questions)

    prev_set = {p.strip().lower() for p in (previous_questions or [])}
    fresh = [q for q in matching if q["question"].strip().lower() not in prev_set]
    reused = [q for q in matching if q["question"].strip().lower() in prev_set]
    random.shuffle(fresh)
    random.shuffle(reused)
    pool = fresh + reused
    selected = pool[:question_count]

    bloom_cycle = ["Kavrama", "Uygulama", "Analiz", "Hatırlama"]
    result = []
    for idx, q in enumerate(selected):
        t = by_order[q["topic_index"]]
        result.append(
            {
                "id": f"q_{idx + 1}",
                "topic_id": t["id"],
                "topic_title": t["title"],
                "question": q["question"],
                "options": q["options"],
                "correct_index": q["correct_index"],
                "explanation": q["explanation"],
                "difficulty": q.get("difficulty", "Orta"),
                "bloom_level": q.get("bloom_level", bloom_cycle[idx % len(bloom_cycle)]),
                "source_ref": t.get("source_ref") or f"Bölüm {t['order_index']}",
            }
        )

    if len(result) < question_count:
        extra = _demo_generate_quiz(topics, question_count - len(result), previous_questions)
        for offset, eq in enumerate(extra):
            eq["id"] = f"q_{len(result) + offset + 1}"
            result.append(eq)

    return result[:question_count]


def _demo_generate_quiz(
    topics: List[Dict[str, Any]],
    question_count: int,
    previous_questions: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    questions: List[Dict[str, Any]] = []
    prev_set = {p.strip().lower() for p in (previous_questions or [])}
    all_concepts = [
        (t["id"], t["title"], c["term"], c["simple_definition"])
        for t in topics
        for c in (t.get("key_concepts") or [])
        if c.get("term")
    ]
    bloom_cycle = ["Kavrama", "Uygulama", "Analiz", "Hatırlama"]

    for i in range(question_count):
        topic = topics[i % len(topics)]
        concepts = topic.get("key_concepts") or []
        summary_sents = _split_sentences(topic.get("simple_summary", ""))
        correct_stmt = (summary_sents[0] if summary_sents else topic["simple_summary"])[:155].strip()
        src_ref = topic.get("source_ref") or f"Bölüm {topic['order_index']}"
        bloom = bloom_cycle[i % len(bloom_cycle)]

        if concepts and i % 2 == 0:
            chosen = concepts[i % len(concepts)]
            correct_opt = chosen["term"]
            distractors = [
                c_term for tid, _, c_term, _ in all_concepts if c_term.lower() != correct_opt.lower()
            ]
            fallback_pool = [
                "Rastgele Gürültü",
                "Bağımsız İstisna",
                "Yüzeysel Varsayım",
                "Geçici Kısıtlama",
            ]
            distractors = list(dict.fromkeys(distractors + fallback_pool))[:3]
            options = distractors + [correct_opt]
            random.shuffle(options)
            correct_index = options.index(correct_opt)
            q_text = f"'{topic['title']}' konusunda şu açıklamaya en iyi karşılık gelen kavram hangisidir?\n\"{chosen['simple_definition'][:160]}\""
            if q_text.strip().lower() in prev_set:
                q_text = f"Aşağıdaki kavramlardan hangisi '{topic['title']}' başlığındaki şu tanıma karşılık gelir?\n\"{chosen['simple_definition'][:160]}\""
            questions.append(
                {
                    "id": f"q_{i + 1}",
                    "topic_id": topic["id"],
                    "topic_title": topic["title"],
                    "question": q_text,
                    "options": options,
                    "correct_index": correct_index,
                    "explanation": f"Doğru kavram '{correct_opt}' olmalıdır. {chosen['simple_definition']}",
                    "difficulty": topic.get("difficulty", "Orta"),
                    "bloom_level": bloom,
                    "source_ref": src_ref,
                }
            )
        else:
            distractors = []
            for other in topics:
                if other["id"] != topic["id"]:
                    osents = _split_sentences(other.get("simple_summary", ""))
                    if osents:
                        distractors.append(osents[0][:155].strip())
            generic_wrong = [
                "Bu konu yalnızca teorik varsayımlara dayanır ve pratikte hiçbir uygulanabilirliği yoktur.",
                "İlgili süreç tamamen rastgele ilerler ve herhangi bir temel kural veya ilişki barındırmaz.",
                "Metne göre bu kavram diğer tüm konularla çeliştiği için göz ardı edilmelidir.",
            ]
            while len(distractors) < 3:
                distractors.append(generic_wrong[len(distractors) % len(generic_wrong)])

            options = distractors[:3] + [correct_stmt]
            random.shuffle(options)
            correct_index = options.index(correct_stmt)
            q_text = f"'{topic['title']}' konusu için aşağıdaki ifadelerden hangisi dokümana göre DOĞRUDUR?"
            if q_text.strip().lower() in prev_set:
                q_text = f"Dokümandaki '{topic['title']}' bölümüne göre aşağıdaki değerlendirmelerden hangisi geçerlidir?"
            questions.append(
                {
                    "id": f"q_{i + 1}",
                    "topic_id": topic["id"],
                    "topic_title": topic["title"],
                    "question": q_text,
                    "options": options,
                    "correct_index": correct_index,
                    "explanation": f"'{topic['title']}' başlığında vurgulanan temel bilgi şudur: {correct_stmt}",
                    "difficulty": topic.get("difficulty", "Orta"),
                    "bloom_level": bloom,
                    "source_ref": src_ref,
                }
            )

    return questions


def _demo_reexplain_topic(topic: Dict[str, Any]) -> Dict[str, Any]:
    concepts = topic.get("key_concepts") or []
    concept_names = ", ".join(c["term"] for c in concepts[:3]) if concepts else topic["title"]
    explanation = (
        f"'{topic['title']}' konusunu karmaşık terimlerden arındırarak adım adım tekrar kuralım:\n"
        f"1) Önce büyük resme bak: {topic['simple_summary']}\n"
        f"2) Odaklanman gereken çekirdek kavramlar: {concept_names}.\n"
        f"3) Kendine 'Bu bilgi günlük hayatta ne işe yarar?' diye sorarak bir cümleyle özetle; "
        f"ezberlemek yerine neden-sonuç bağını kurduğunda test soruları çok daha kolay gelir."
    )
    fresh_analogy = (
        f"Bunu yeni bir yemek tarifi öğrenmeye benzet: Malzemeleri ({concept_names}) tek tek tanımadan "
        "tarifi ezberlersen ilk değişiklikte şaşırırsın; ama her malzemenin ne kattığını bilirsen yeni sorularda da doğru sonuca ulaşırsın."
    )
    common_mistakes = [
        f"'{topic['title']}' konusundaki kavramları birbirine benzer isimlerinden dolayı karıştırmak.",
        "Sadece tanımı ezberleyip somut örnek veya senaryo içinde nasıl kullanıldığını gözden kaçırmak.",
    ]
    memory_tip = f"Kısa Kural: '{topic['title']}' denince aklına hemen [{concept_names}] ve bunların temel görevi gelsin!"
    micro_checks = [
        {
            "question": f"'{topic['title']}' konusunun en temel amacını tek cümlede söyleyebilir misin?",
            "answer": topic["simple_summary"][:190],
        },
        {
            "question": (
                f"'{concepts[0]['term']}' kavramı ne anlama gelir?"
                if concepts
                else f"'{topic['title']}' neden diğer konularla bağlantılıdır?"
            ),
            "answer": (
                concepts[0]["simple_definition"]
                if concepts
                else "Dokümanın bütününü anlamak için temel bir yapı taşıdır."
            ),
        },
    ]
    return {
        "explanation": explanation,
        "fresh_analogy": fresh_analogy,
        "common_mistakes": common_mistakes,
        "memory_tip": memory_tip,
        "micro_checks": micro_checks,
    }


# ==============================================================================
# 5B) GÖRSELLİ SORULAR & ÇÖZÜMLÜ ÖRNEKLERDEN KOLAY→ORTA→ZOR ÜRETİM
# ==============================================================================

def _has_solved_example_signals(raw_text: str, page_visuals: Optional[List[Dict[str, Any]]] = None) -> bool:
    blob = (raw_text or "").lower()
    if page_visuals:
        blob += " " + " ".join(str(v.get("description", "")).lower() for v in page_visuals)
    patterns = (
        r"\börnek\b", r"\bornek\b", r"\bsoru\b", r"\bçözüm\b", r"\bcozum\b",
        r"\bexample\b", r"forward pass", r"backward pass", r"ileri geçiş", r"geri yayılım",
        r"hesapla", r"ağaç", r"\btree\b", r"düğüm", r"derinlik", r"yükseklik",
        r"=", r"\*", r"w1", r"b1", r"sigmoid", r"relu",
    )
    hits = sum(1 for pat in patterns if re.search(pat, blob))
    return hits >= 2 or bool(page_visuals)


def _select_example_visual_pages(
    page_visuals: Optional[List[Dict[str, Any]]],
    raw_text: str,
    max_images: int = 6,
) -> List[Tuple[bytes, str, int]]:
    if not page_visuals:
        return []
    described = [v for v in page_visuals if str(v.get("description") or "").strip()]
    pool = described if described else page_visuals
    example_terms = (
        "örnek", "ornek", "soru", "çözüm", "cozum", "forward", "backward",
        "ileri", "geri", "hesap", "ağırlık", "bias", "w1", "b1", "ağaç", "tree",
        "şekil", "sekil", "diyagram", "formül", "partition", "pivot", "dizi", "=",
    )
    scored = []
    for v in pool:
        pno = int(v.get("page_number", 0))
        mem_bytes = v.get("image_bytes")
        path_str = str(v.get("path", ""))
        p = Path(path_str) if path_str else None
        if not mem_bytes and (p is None or not p.exists()):
            continue
        desc = str(v.get("description", "")).lower()
        page_match = re.search(rf"\[Sayfa\s+{pno}\](.*?)(?=\[Sayfa\s+\d+\]|\Z)", raw_text or "", re.S)
        ptxt = (page_match.group(1) if page_match else "").lower()
        blob = f"{desc} {ptxt}"
        score = sum(2 for tok in example_terms if tok in blob)
        if pno >= max(1, len(page_visuals) - 3):
            score += 1
        scored.append((score, pno, p, mem_bytes))

    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    chosen = scored[:max_images]
    chosen.sort(key=lambda x: x[1])

    loaded: List[Tuple[bytes, str, int]] = []
    for _, pno, p, mem_bytes in chosen:
        if mem_bytes:
            loaded.append((mem_bytes, "image/jpeg", pno))
            continue
        try:
            loaded.append((p.read_bytes(), "image/jpeg", pno))
        except OSError:
            continue
    return loaded


def extract_and_generate_visual_questions(
    *,
    doc_title: str,
    raw_text: str,
    page_visuals: Optional[List[Dict[str, Any]]] = None,
    topics: Optional[List[Dict[str, Any]]] = None,
    api_key: str = "",
    model: str = "",
    fallback_models: Optional[List[str]] = None,
    cooldown_sec: int = DEFAULT_OVERLOAD_COOLDOWN_SEC,
) -> Dict[str, Any]:
    """PDF'teki görselli/çözümlü soruları çıkarır ve varsa en kolaydan en zora görsel pratik sorular üretir."""
    has_signals = _has_solved_example_signals(raw_text, page_visuals)
    if not has_signals:
        return {"has_solved_examples": False, "summary_note": "", "questions": []}

    topics_meta = [
        {"title": t.get("title", ""), "source_ref": t.get("source_ref", "")}
        for t in (topics or [])
        if isinstance(t, dict) and t.get("title")
    ]

    if api_key and model:
        loaded_visuals = _select_example_visual_pages(page_visuals, raw_text, max_images=2)
        media_parts = [(b, m) for b, m, _ in loaded_visuals]
        pages_hint = ", ".join(f"Sayfa {pno}" for _, _, pno in loaded_visuals) if loaded_visuals else "Yok"
        excerpt = _select_relevant_excerpt(
            raw_text,
            "örnek soru çözüm hesaplama formül şekil diyagram ağaç ileri geçiş geri yayılım",
            max_chars=14000,
        )
        prompt = f"""
Sen uzman bir eğitim koçu ve soru yazarısın. '{doc_title}' ders notu PDF'ini incele.

Dokümandaki Konu Başlıkları (her soruyu ilgili başlıkla eşleştirmek için):
{json.dumps(topics_meta, ensure_ascii=False)}

Ekli PDF Sayfa Görselleri: {pages_hint}

Doküman İçeriği:
\"\"\"
{excerpt}
\"\"\"

Görev:
1. Önce PDF'te **çözümlü örnek veya görselli/diyagramlı soru** olup olmadığını belirle (`has_solved_examples`).
2. Varsa:
   - PDF'teki **mevcut görselli/çözümlü örneklerden** en fazla 4 tanesini `is_generated: false` olarak çıkar (ilgili sayfa numarasını `page_number` alanına, hangi konuya ait olduğunu `topic_title` alanına yukarıdaki listeden birebir yaz; `solution_steps` içinde tam adım adım çözüm ve `final_answer` ver!).
   - Ardından aynı kavramı pekiştirmek için **TAM 3 adet yepyeni görsel pratik soru** (`is_generated: true`) üret; kesinlikle **en kolaydan en zora** sırala: 1 `"Kolay"`, 1 `"Orta"`, 1 `"Zor"` ve `topic_title` alanına en ilgili konu başlığını yaz.
   - **SORULARI ÇOK KISA YAZMA:** Her `problem_statement` somut değerler veya vaka bağlamı içeren **en az 2–3 tam cümle** olsun.
   - **ÇÖZÜMLERİ ASLA KISA GEÇME!** Her soru için (hem PDF kaynak hem üretilen sorular) `solution_steps` alanında **en az 5–7 ayrıntılı, öğretici adım** yaz:
     - Her karşılaştırmayı, indis değişimini (`i`, `j`), yer değiştirmeyi (swap), ara çarpım/toplamı ve formüle sayı yerleştirmeyi tek tek göster.
     - Yalnızca "şu olur" deme; **NEDEN** öyle olduğunu (ör. neden $O(n \\log n)$ veya neden $O(n^2)$ çıktığını, her adımda dizinin/ağacın/nöronun güncel durumunu) öğrencinin ilk okuyuşta anlayacağı biçimde açıkla.
     - Sayısal örneklerde aritmetiği mutlaka kendi içinde doğrula; hiçbir ara adımı atlama!
   - Üretilen her görsel soru için mümkünse sade, **kısa etiketli** (düğüm `label` en fazla 12-14 karakter!) bir `diagram_spec` üret:
     - Yapay sinir ağı / MLP / graf ise: `"kind": "network"` (`layer`: 0=giriş, 1=gizli, 2=çıkış; `nodes` ve `edges` içinde ağırlık etiketleri `label: "w1=0.2"`)
     - Ağaç / veri yapıları ise: `"kind": "tree"` (`layer`: 0=kök, 1=çocuk, 2=torun...)
     - Süreç / akış ise: `"kind": "flowchart"`
     - Diğer konular için: `"kind": "card"` (`nodes: []`, `edges: []`)
3. PDF'te hiç çözümlü örnek veya görselli soru yoksa `has_solved_examples: false` ve `questions: []` döndür.

Çıktıyı KESİNLİKLE şu JSON formatında ve Türkçe döndür:
{{
  "has_solved_examples": true,
  "summary_note": "PDF'te tespit edilen çözümlü/görselli örneklerin kısa özeti",
  "questions": [
    {{
      "title": "Kısa ve net soru başlığı",
      "difficulty": "Kolay | Orta | Zor",
      "source_ref": "Sayfa 21-23",
      "topic_title": "İlgili konu başlığı (yukarıdaki listeden)",
      "page_number": 23,
      "is_generated": false,
      "problem_statement": "Sorunun açık ifadesi",
      "given_data": ["i1 = 0.05", "w1 = 0.15"],
      "formula_hint": "net = w1*i1 + b1",
      "solution_steps": ["Adım 1: ...", "Adım 2: ..."],
      "final_answer": "Net nihai sonuç",
      "diagram_spec": {{
        "kind": "network | tree | flowchart | card",
        "nodes": [{{"id": "i1", "label": "i1", "layer": 0, "value": "0.05"}}],
        "edges": [{{"source": "i1", "target": "h1", "label": "w1=0.15"}}]
      }}
    }}
  ]
}}
"""
        try:
            res = _call_gemini_json(
                api_key=api_key,
                model=model,
                prompt=prompt,
                temperature=0.25,
                fast_mode=True,
                max_output_tokens=4096,
                schema=VisualQuestionsResponseSchema,
                fallback_models=fallback_models,
                cooldown_sec=cooldown_sec,
                media_parts=media_parts or None,
            )
            return _normalize_visual_questions_payload(res)
        except AIServiceError:
            pass

    return _demo_generate_visual_questions(doc_title, raw_text, page_visuals, topics=topics)


def _normalize_visual_questions_payload(data: Dict[str, Any]) -> Dict[str, Any]:
    raw_qs = data.get("questions") or []
    cleaned: List[Dict[str, Any]] = []
    fallback_levels = ["Kolay", "Orta", "Zor"]
    for idx, q in enumerate(raw_qs[:9]):
        if not isinstance(q, dict):
            continue
        title = str(q.get("title", "")).strip()
        prob = str(q.get("problem_statement", "")).strip()
        if not title and not prob:
            continue
        lvl = _coerce_example_level(q.get("difficulty"), fallback_levels[min(idx, 2)])
        pno = q.get("page_number")
        try:
            pno_int = int(pno) if pno is not None else None
        except (TypeError, ValueError):
            pno_int = None
        spec = q.get("diagram_spec") if isinstance(q.get("diagram_spec"), dict) else {"kind": "card", "nodes": [], "edges": []}
        kind = str(spec.get("kind", "card") or "card").strip().lower()
        if kind not in ("network", "tree", "flowchart", "card"):
            kind = "card"
        cleaned.append(
            {
                "title": title or f"Görselli Soru {idx + 1}",
                "difficulty": lvl,
                "source_ref": str(q.get("source_ref", "")).strip(),
                "topic_title": str(q.get("topic_title", "")).strip(),
                "page_number": pno_int,
                "is_generated": bool(q.get("is_generated", False)),
                "problem_statement": prob,
                "given_data": [str(g).strip() for g in (q.get("given_data") or []) if str(g).strip()][:8],
                "formula_hint": str(q.get("formula_hint", "")).strip(),
                "solution_steps": [str(s).strip() for s in (q.get("solution_steps") or []) if str(s).strip()][:20],
                "final_answer": str(q.get("final_answer", "")).strip(),
                "diagram_spec": {
                    "kind": kind,
                    "nodes": list(spec.get("nodes") or [])[:12],
                    "edges": list(spec.get("edges") or [])[:18],
                },
            }
        )
    # Üretilen soruları kolay→orta→zor sırala
    sources = [q for q in cleaned if not q["is_generated"]]
    generated = [q for q in cleaned if q["is_generated"]]
    generated.sort(key=lambda item: EXAMPLE_LEVEL_ORDER.get(item["difficulty"], 1))
    return {
        "has_solved_examples": bool(data.get("has_solved_examples", bool(cleaned))) and bool(cleaned),
        "summary_note": str(data.get("summary_note", "")).strip(),
        "questions": sources + generated,
    }


def _demo_generate_visual_questions(
    doc_title: str,
    raw_text: str,
    page_visuals: Optional[List[Dict[str, Any]]] = None,
    topics: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    low = (raw_text or "").lower()
    is_nn = any(k in low for k in ("mlp", "nöron", "forward pass", "ileri geçiş", "sigmoid", "w1"))
    is_tree = any(k in low for k in ("ağaç", "tree", "kök", "yaprak", "derinlik", "yükseklik"))

    first_vis_page = int(page_visuals[-1]["page_number"]) if page_visuals else None
    questions: List[Dict[str, Any]] = []

    if is_nn:
        if first_vis_page:
            questions.append(
                {
                    "title": "PDF Kaynaktaki İleri Geçiş (Forward Pass) Örneği",
                    "difficulty": "Orta",
                    "source_ref": f"Sayfa {first_vis_page}",
                    "page_number": first_vis_page,
                    "is_generated": False,
                    "problem_statement": "Kaynaktaki görsel ağ yapısında verilen ağırlık ve bias değerleriyle gizli ve çıkış katmanı değerlerini hesaplayın.",
                    "given_data": ["Girdi değerleri dokümandaki diyagramdan okunur", "Aktivasyon: Sigmoid"],
                    "formula_hint": "net = Σ(w·x) + b, out = 1 / (1 + e^(-net))",
                    "solution_steps": [
                        "Adım 1: Her nöron için girdi × ağırlık + bias toplamı (net) hesaplanır.",
                        "Adım 2: Çıkan net değer Sigmoid aktivasyon fonksiyonuna verilir.",
                    ],
                    "final_answer": "Nihai çıktı değerleri PDF çözüm sayfasındaki out_o1 ve out_o2 değerleridir.",
                    "diagram_spec": {"kind": "card", "nodes": [], "edges": []},
                }
            )
        questions.extend([
            {
                "title": "Tek Nöron İleri Geçiş Hesabı",
                "difficulty": "Kolay",
                "source_ref": doc_title,
                "page_number": None,
                "is_generated": True,
                "problem_statement": "Tek girişli ve tek bias'lı basit bir nöronda net girişi ve sigmoid çıktısını bulun.",
                "given_data": ["i1 = 1.0", "w1 = 0.5", "b1 = -0.5"],
                "formula_hint": "net = w1·i1 + b1,  out = 1 / (1 + e^(-net))",
                "solution_steps": [
                    "Adım 1 (Girdiyi ve parametreleri belirle): Tek giriş i1 = 1.0, bağlantı ağırlığı w1 = 0.5 ve sapma (bias) b1 = -0.5 olarak verilmiştir.",
                    "Adım 2 (Ağırlıklı toplamı hesapla): net = (w1 × i1) + b1 formülünü kullanırız. Sayıları yerine koyduğumuzda w1 × i1 = 0.5 × 1.0 = 0.5 elde edilir.",
                    "Adım 3 (Bias değerini ekle): net = 0.5 + (-0.5) = 0.0 bulunur. Bias nöronun aktivasyon eşiğinin kaydırılmasını sağlar.",
                    "Adım 4 (Sigmoid aktivasyonunu uygula): σ(net) = 1 / (1 + e^(-net)) formülünde net = 0.0 için e^0 = 1 olduğundan σ(0) = 1 / (1 + 1) = 0.50 bulunur.",
                    "Adım 5 (Sonucu yorumla): net değeri tam 0 olduğunda Sigmoid her zaman simetri noktası olan 0.50 olasılık çıktısını üretir.",
                ],
                "final_answer": "net = 0.0,  out = 0.50",
                "diagram_spec": {
                    "kind": "network",
                    "nodes": [
                        {"id": "i1", "label": "i1", "layer": 0, "value": "1.0"},
                        {"id": "h1", "label": "h1", "layer": 1, "value": "b=-0.5"},
                        {"id": "out", "label": "out", "layer": 2, "value": "σ(net)"},
                    ],
                    "edges": [
                        {"source": "i1", "target": "h1", "label": "w1=0.5"},
                        {"source": "h1", "target": "out", "label": "Sigmoid"},
                    ],
                },
            },
            {
                "title": "İki Girişli Nöronda Ağırlıklı Toplam ve ReLU",
                "difficulty": "Orta",
                "source_ref": doc_title,
                "page_number": None,
                "is_generated": True,
                "problem_statement": "İki girişli bir gizli nöronun net değerini ve ReLU aktivasyon çıktısını hesaplayın.",
                "given_data": ["i1 = 0.4", "i2 = 0.6", "w1 = 0.5", "w2 = 0.2", "b1 = -0.1"],
                "formula_hint": "net = w1·i1 + w2·i2 + b1,  ReLU(x) = max(0, x)",
                "solution_steps": [
                    "Adım 1: w1·i1 = 0.5 × 0.4 = 0.20",
                    "Adım 2: w2·i2 = 0.2 × 0.6 = 0.12",
                    "Adım 3: net = 0.20 + 0.12 - 0.10 = 0.22",
                    "Adım 4: ReLU(0.22) = max(0, 0.22) = 0.22",
                ],
                "final_answer": "net = 0.22,  ReLU çıktısı = 0.22",
                "diagram_spec": {
                    "kind": "network",
                    "nodes": [
                        {"id": "i1", "label": "i1", "layer": 0, "value": "0.4"},
                        {"id": "i2", "label": "i2", "layer": 0, "value": "0.6"},
                        {"id": "h1", "label": "h1", "layer": 1, "value": "b=-0.1"},
                        {"id": "o1", "label": "out", "layer": 2, "value": "ReLU"},
                    ],
                    "edges": [
                        {"source": "i1", "target": "h1", "label": "w1=0.5"},
                        {"source": "i2", "target": "h1", "label": "w2=0.2"},
                        {"source": "h1", "target": "o1", "label": "max(0,x)"},
                    ],
                },
            },
            {
                "title": "İki Katmanlı Mini Ağda Uçtan Uca İleri Geçiş",
                "difficulty": "Zor",
                "source_ref": doc_title,
                "page_number": None,
                "is_generated": True,
                "problem_statement": "İki girişli, iki gizli nöronlu (ReLU) ağın çıkış nöronu o1 değerini adım adım hesaplayın.",
                "given_data": ["i1=1, i2=0", "w1=0.5, w2=0.3, w3=-0.2, w4=0.1, b1=0.1", "w5=0.4, w6=0.6, b2=0.2"],
                "formula_hint": "h = ReLU(W·i + b1),  o1 = w5·h1 + w6·h2 + b2",
                "solution_steps": [
                    "Adım 1: net_h1 = (0.5×1) + (0.3×0) + 0.1 = 0.6 → h1 = ReLU(0.6) = 0.6",
                    "Adım 2: net_h2 = (-0.2×1) + (0.1×0) + 0.1 = -0.1 → h2 = ReLU(-0.1) = 0.0",
                    "Adım 3: o1 = (0.4×0.6) + (0.6×0.0) + 0.2 = 0.24 + 0 + 0.2 = 0.44",
                ],
                "final_answer": "h1 = 0.60, h2 = 0.00,  o1 = 0.44",
                "diagram_spec": {
                    "kind": "network",
                    "nodes": [
                        {"id": "i1", "label": "i1", "layer": 0, "value": "1"},
                        {"id": "i2", "label": "i2", "layer": 0, "value": "0"},
                        {"id": "h1", "label": "h1", "layer": 1, "value": "ReLU"},
                        {"id": "h2", "label": "h2", "layer": 1, "value": "ReLU"},
                        {"id": "o1", "label": "o1", "layer": 2, "value": "b2=0.2"},
                    ],
                    "edges": [
                        {"source": "i1", "target": "h1", "label": "0.5"},
                        {"source": "i2", "target": "h1", "label": "0.3"},
                        {"source": "i1", "target": "h2", "label": "-0.2"},
                        {"source": "i2", "target": "h2", "label": "0.1"},
                        {"source": "h1", "target": "o1", "label": "0.4"},
                        {"source": "h2", "target": "o1", "label": "0.6"},
                    ],
                },
            },
        ])
    elif is_tree:
        questions.extend([
            {
                "title": "Ağaçta Kök ve Yaprak Düğümleri Bulma",
                "difficulty": "Kolay",
                "source_ref": doc_title,
                "page_number": None,
                "is_generated": True,
                "problem_statement": "Şekildeki ağaçta kök düğümü ve tüm yaprak düğümleri listeleyin.",
                "given_data": ["A köktür", "B ve C, A'nın çocuklarıdır"],
                "formula_hint": "Yaprak düğüm = hiç çocuğu olmayan düğüm",
                "solution_steps": [
                    "Adım 1: Ebeveyni olmayan en üst düğüm A köktür.",
                    "Adım 2: Çocuğu olmayan düğümler B ve C yapraktır.",
                ],
                "final_answer": "Kök: A  |  Yapraklar: B, C",
                "diagram_spec": {
                    "kind": "tree",
                    "nodes": [
                        {"id": "A", "label": "A", "layer": 0},
                        {"id": "B", "label": "B", "layer": 1},
                        {"id": "C", "label": "C", "layer": 1},
                    ],
                    "edges": [{"source": "A", "target": "B"}, {"source": "A", "target": "C"}],
                },
            },
            {
                "title": "Düğüm Derinliği ve Ağaç Yüksekliği",
                "difficulty": "Orta",
                "source_ref": doc_title,
                "page_number": None,
                "is_generated": True,
                "problem_statement": "E düğümünün derinliğini ve ağacın toplam yüksekliğini hesaplayın (kenar sayısı bazlı).",
                "given_data": ["Kök derinliği = 0", "Yükseklik = en uzun yol"],
                "formula_hint": "derinlik(kök) = 0",
                "solution_steps": [
                    "Adım 1: A → B → E yolu 2 kenardır, bu yüzden derinlik(E) = 2.",
                    "Adım 2: En derin yaprak E olduğu için ağaç yüksekliği = 2.",
                ],
                "final_answer": "derinlik(E) = 2  |  Yükseklik = 2",
                "diagram_spec": {
                    "kind": "tree",
                    "nodes": [
                        {"id": "A", "label": "A", "layer": 0},
                        {"id": "B", "label": "B", "layer": 1},
                        {"id": "C", "label": "C", "layer": 1},
                        {"id": "E", "label": "E", "layer": 2},
                    ],
                    "edges": [
                        {"source": "A", "target": "B"},
                        {"source": "A", "target": "C"},
                        {"source": "B", "target": "E"},
                    ],
                },
            },
            {
                "title": "İkili Ağaçta Yükseklik ve Alt Ağaç Analizi",
                "difficulty": "Zor",
                "source_ref": doc_title,
                "page_number": None,
                "is_generated": True,
                "problem_statement": "Verilen ağaçta B ve C düğümlerinin yükseklik farkını ve toplam düğüm sayısını bulun.",
                "given_data": ["B alt ağacında D, E, F var", "C yaprak düğümdür"],
                "formula_hint": "yükseklik(düğüm) = o düğümden en uzak yaprağa kenar sayısı",
                "solution_steps": [
                    "Adım 1: C yaprak olduğu için yükseklik(C) = 0.",
                    "Adım 2: B → D → F yolu 2 kenardır, yani yükseklik(B) = 2.",
                    "Adım 3: Fark = |2 - 0| = 2; toplam düğüm sayısı = 6 (A, B, C, D, E, F).",
                ],
                "final_answer": "Yükseklik farkı = 2  |  Toplam düğüm = 6",
                "diagram_spec": {
                    "kind": "tree",
                    "nodes": [
                        {"id": "A", "label": "A", "layer": 0},
                        {"id": "B", "label": "B", "layer": 1},
                        {"id": "C", "label": "C", "layer": 1},
                        {"id": "D", "label": "D", "layer": 2},
                        {"id": "E", "label": "E", "layer": 2},
                        {"id": "F", "label": "F", "layer": 3},
                    ],
                    "edges": [
                        {"source": "A", "target": "B"},
                        {"source": "A", "target": "C"},
                        {"source": "B", "target": "D"},
                        {"source": "B", "target": "E"},
                        {"source": "D", "target": "F"},
                    ],
                },
            },
        ])
    else:
        sents = _split_sentences(raw_text)
        base_line = (sents[0] if sents else doc_title)[:120]
        if first_vis_page:
            questions.append(
                {
                    "title": f"PDF Kaynaktaki Görsel Örnek (Sayfa {first_vis_page})",
                    "difficulty": "Orta",
                    "source_ref": f"Sayfa {first_vis_page}",
                    "page_number": first_vis_page,
                    "is_generated": False,
                    "problem_statement": "Bu sayfadaki görsel ve anlatımı inceleyerek temel kuralı adım adım açıklayın.",
                    "given_data": [f"Kaynak: Sayfa {first_vis_page}"],
                    "formula_hint": "",
                    "solution_steps": [
                        f"Adım 1: Ana bilgiyi belirle: {base_line}",
                        "Adım 2: Görseldeki adımlar arasındaki sebep-sonuç ilişkisini kur.",
                    ],
                    "final_answer": base_line,
                    "diagram_spec": {"kind": "card", "nodes": [], "edges": []},
                }
            )
        questions.extend([
            {
                "title": f"Temel Kavram Kontrolü: {doc_title[:32]}",
                "difficulty": "Kolay",
                "source_ref": doc_title,
                "page_number": None,
                "is_generated": True,
                "problem_statement": f"Aşağıdaki akışa göre '{doc_title}' konusunun ilk adımını belirleyin.",
                "given_data": ["Girdi → İşlem → Çıktı"],
                "formula_hint": "",
                "solution_steps": [f"Adım 1: {base_line}"],
                "final_answer": "Temel tanım ve girdi belirleme adımıdır.",
                "diagram_spec": {
                    "kind": "flowchart",
                    "nodes": [
                        {"id": "s1", "label": "Girdi / Tanım", "layer": 0},
                        {"id": "s2", "label": "Uygulama", "layer": 1},
                        {"id": "s3", "label": "Sonuç", "layer": 2},
                    ],
                    "edges": [],
                },
            },
            {
                "title": "Ara Adım ve İlişki Analizi",
                "difficulty": "Orta",
                "source_ref": doc_title,
                "page_number": None,
                "is_generated": True,
                "problem_statement": "Süreçte bir ara adım atlanırsa sonuca etkisi ne olur?",
                "given_data": ["Sıralı çözüm akışı"],
                "formula_hint": "",
                "solution_steps": ["Adım 1: Her adım bir sonrakinin girdisidir.", "Adım 2: Ara adım eksikse sonuç hatalı olur."],
                "final_answer": "Bir sonraki adım eksik veriyle çalışacağı için sonuç bozulur.",
                "diagram_spec": {
                    "kind": "flowchart",
                    "nodes": [
                        {"id": "s1", "label": "Veri", "layer": 0},
                        {"id": "s2", "label": "Ara Hesap", "layer": 1},
                        {"id": "s3", "label": "Doğrulama", "layer": 2},
                    ],
                    "edges": [],
                },
            },
            {
                "title": "Kapsamlı Hata ve Uç Durum Değerlendirmesi",
                "difficulty": "Zor",
                "source_ref": doc_title,
                "page_number": None,
                "is_generated": True,
                "problem_statement": "Çözüm sonunda beklenenden farklı bir değer çıktığında nasıl hata ayıklarsınız?",
                "given_data": ["Uçtan uca kontrol listesi"],
                "formula_hint": "",
                "solution_steps": [
                    "Adım 1: Başlangıç değerlerini ve birimleri kontrol et.",
                    "Adım 2: Ara çıktıları geriye doğru takip ederek sapma noktasını bul.",
                ],
                "final_answer": "Önce girdiler, sonra ara adımlar ve son olarak hedef koşul doğrulanır.",
                "diagram_spec": {
                    "kind": "card",
                    "nodes": [],
                    "edges": [],
                },
            },
        ])

    default_topic_title = (topics[-1]["title"] if topics else "")
    return {
        "has_solved_examples": bool(questions),
        "summary_note": "PDF içeriğine dayalı kolay→orta→zor görselli pratik sorular oluşturuldu.",
        "questions": [
            {**q, "topic_title": q.get("topic_title") or default_topic_title}
            for q in questions
        ],
    }


# ==============================================================================
# 6) UZUN MAKALELER İÇİN YALNIZCA ÖZETLEME MOTORU (DERS MODÜLLERİNDEN BAĞIMSIZ)
# ==============================================================================

def summarize_article(
    *,
    text: str,
    title: str,
    api_key: str,
    model: str,
    sample_id: Optional[str] = None,
    fallback_models: Optional[List[str]] = None,
    cooldown_sec: int = DEFAULT_OVERLOAD_COOLDOWN_SEC,
) -> Tuple[Dict[str, Any], str]:
    """Uzun makaleler için test/pekiştirme olmadan saf, berrak özet üretir."""
    if sample_id and sample_id in SAMPLE_DOCUMENTS and not api_key:
        sample = SAMPLE_DOCUMENTS[sample_id]
        if sample.get("article_summary"):
            return _attach_reading_times(sample["article_summary"], text), "demo"

    if api_key:
        prepared = _prepare_text_via_map_reduce(
            text=text,
            title=title,
            api_key=api_key,
            model=model,
            fallback_models=fallback_models,
            cooldown_sec=cooldown_sec,
        )
        prompt = f"""
Sen uzun akademik makaleleri ve yazıları konuyu HİÇ bilmeyen bir okuyucunun bile hızla kavrayabileceği
sade, akıcı ve sadık bir Türkçe ile özetleyen bir editörsün.
Soru, test veya ödev üretme; yalnızca temiz, kaynaklı ve öz bir makale özeti çıkar. Formül varsa LaTeX ($...$) kullan.

Makale Başlığı: {title}

Makale İçeriği (sayfa etiketleriyle):
\"\"\"
{prepared}
\"\"\"

Çıktıyı KESİNLİKLE şu JSON formatında ve Türkçe döndür:
{{
  "tldr": "Makalenin tamamını 3-4 berrak cümlede anlatan yönetici özeti",
  "key_points": ["Ana bulgu 1", "Ana bulgu 2", "Ana bulgu 3", "Ana bulgu 4"],
  "methods_used": [
    {{
      "name": "Kullanılan yöntem / algoritma / model / deneysel yaklaşım adı",
      "description": "Ne işe yaradığı ve nasıl uygulandığı (1-2 sade cümle)",
      "result": "Makalede bildirilen sonuç veya metrik (yoksa boş bırak; ASLA sayı uydurma)",
      "source_ref": "Sayfa veya Bölüm"
    }}
  ],
  "best_method": {{
    "name": "En iyi sonucu veren yöntem (makalede nicel karşılaştırma yoksa 'Karşılaştırmalı en iyi yöntem belirtilmemiş' yaz)",
    "reason": "Neden en iyi sonuç verdiği (1-2 cümle)",
    "metric_or_evidence": "Makaledeki gerçek skor/metrik/kanıt (ASLA uydurma)",
    "source_ref": "Sayfa veya Bölüm"
  }},
  "sections": [
    {{"heading": "Bölüm Başlığı", "summary": "2-3 cümlelik sade özet", "source_ref": "Sayfa 1-2 veya Bölüm 1"}}
  ],
  "glossary": [
    {{"term": "Önemli terim", "definition": "Tek cümlelik sade tanım"}}
  ],
  "conclusion": "1-2 cümlelik genel sonuç"
}}
"""
        res = _call_gemini_json(
            api_key=api_key,
            model=model,
            prompt=prompt,
            temperature=0.25,
            fast_mode=True,
            max_output_tokens=2400,
            schema=ArticleSummarySchema,
            fallback_models=fallback_models,
            cooldown_sec=cooldown_sec,
        )
        normalized = _normalize_article_summary(res, title, text)
        return normalized, "gemini"

    return _demo_summarize_article(text, title), "demo"


def _attach_reading_times(summary_data: Dict[str, Any], orig_text: str) -> Dict[str, Any]:
    orig_words = max(1, len(orig_text.split()))
    summary_text_parts = [
        summary_data.get("tldr", ""),
        summary_data.get("conclusion", ""),
        " ".join(summary_data.get("key_points") or []),
        " ".join(s.get("summary", "") for s in (summary_data.get("sections") or []) if isinstance(s, dict)),
    ]
    summary_words = max(1, len(" ".join(summary_text_parts).split()))
    orig_min = max(1, round(orig_words / 200))
    summary_min = max(1, round(summary_words / 200))
    return {
        **summary_data,
        "reading_time_orig_min": orig_min,
        "reading_time_summary_min": summary_min,
        "summary_word_count": summary_words,
    }


def _normalize_article_summary(data: Dict[str, Any], title: str, orig_text: str) -> Dict[str, Any]:
    sections = []
    for idx, s in enumerate((data.get("sections") or [])[:8]):
        if isinstance(s, dict) and (s.get("heading") or s.get("summary")):
            sections.append(
                {
                    "heading": str(s.get("heading", "Bölüm")).strip(),
                    "summary": str(s.get("summary", "")).strip(),
                    "source_ref": str(s.get("source_ref", f"Bölüm {idx + 1}")).strip(),
                }
            )
    glossary = []
    for g in (data.get("glossary") or [])[:8]:
        if isinstance(g, dict) and g.get("term"):
            glossary.append(
                {
                    "term": str(g.get("term", "")).strip(),
                    "definition": str(g.get("definition", "")).strip(),
                }
            )
    methods_used = []
    for m in (data.get("methods_used") or [])[:10]:
        if isinstance(m, dict) and str(m.get("name", "")).strip():
            methods_used.append(
                {
                    "name": str(m.get("name", "")).strip(),
                    "description": str(m.get("description", "")).strip(),
                    "result": str(m.get("result", "")).strip(),
                    "source_ref": str(m.get("source_ref", "")).strip(),
                }
            )
    raw_best = data.get("best_method")
    best_method = None
    if isinstance(raw_best, dict) and str(raw_best.get("name", "")).strip():
        best_method = {
            "name": str(raw_best.get("name", "")).strip(),
            "reason": str(raw_best.get("reason", "")).strip(),
            "metric_or_evidence": str(raw_best.get("metric_or_evidence", "")).strip(),
            "source_ref": str(raw_best.get("source_ref", "")).strip(),
        }
    payload = {
        "tldr": str(data.get("tldr", "")).strip() or f"'{title}' makalesinin özeti oluşturuldu.",
        "key_points": [str(k).strip() for k in (data.get("key_points") or []) if str(k).strip()][:7],
        "methods_used": methods_used,
        "best_method": best_method,
        "sections": sections,
        "glossary": glossary,
        "conclusion": str(data.get("conclusion", "")).strip(),
    }
    return _attach_reading_times(payload, orig_text)


def _demo_summarize_article(text: str, title: str) -> Dict[str, Any]:
    raw_sections = _split_into_sections(text, title)
    top_sents = _score_sentences(text, top_n=4)
    tldr = " ".join(top_sents[:3]) if top_sents else text[:360]

    sections = []
    key_points = []
    for idx, (sec_title, sec_body) in enumerate(raw_sections):
        sents = _score_sentences(sec_body, top_n=2)
        sec_sum = " ".join(sents) if sents else sec_body[:260]
        src_ref = _extract_page_range(sec_body) or f"Bölüm {idx + 1}"
        sections.append({"heading": sec_title[:85], "summary": sec_sum, "source_ref": src_ref})
        if sents:
            key_points.append(sents[0])

    all_sents = _split_sentences(text)
    kws = _extract_keywords(text, limit=5)
    glossary = []
    for kw in kws[:4]:
        match = next((s for s in all_sents if kw.lower() in s.lower()), "")
        if match:
            glossary.append({"term": kw.capitalize(), "definition": match[:170]})

    # Sezgisel yöntem ve en iyi sonuç tespiti
    method_keywords = (
        "yöntem", "model", "algoritma", "regresyon", "sınıflandırma", "ağ",
        "cnn", "lstm", "transformer", "bert", "svm", "random forest", "xgboost",
        "knn", "karar ağacı", "deney", "analiz", "yaklaşım", "metot", "method",
    )
    best_keywords = (
        "en iyi", "en yüksek", "üstün", "başarılı", "best", "highest",
        "outperform", "accuracy", "doğruluk", "f1", "skor", "%",
    )
    methods_used = []
    for s in all_sents:
        sl = s.lower()
        if any(mk in sl for mk in method_keywords):
            methods_used.append(
                {
                    "name": f"Yöntem Notu {len(methods_used) + 1}",
                    "description": s[:180],
                    "result": "",
                    "source_ref": "",
                }
            )
            if len(methods_used) >= 4:
                break

    best_sent = next((s for s in all_sents if any(bk in s.lower() for bk in best_keywords)), "")
    best_method = (
        {
            "name": "Metinde Öne Çıkan En İyi Sonuç / Yöntem",
            "reason": best_sent[:220],
            "metric_or_evidence": best_sent[:140],
            "source_ref": "",
        }
        if best_sent
        else {
            "name": "Karşılaştırmalı en iyi yöntem belirtilmemiş",
            "reason": "Metinde yöntemler arası nicel karşılaştırma veya açık bir kazanan yöntem tespit edilemedi.",
            "metric_or_evidence": "",
            "source_ref": "",
        }
    )

    conclusion = all_sents[-1] if all_sents else tldr
    payload = {
        "tldr": tldr,
        "key_points": key_points[:6] or [tldr],
        "methods_used": methods_used,
        "best_method": best_method,
        "sections": sections,
        "glossary": glossary,
        "conclusion": conclusion,
    }
    return _attach_reading_times(payload, text)
