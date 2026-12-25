"""PDF, DOCX, TXT ve MD dokümanlarından metin ve sayfa görsellerini çıkaran ayrıştırıcı."""

import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from docx import Document as DocxDocument
from PIL import Image
from pypdf import PdfReader

from app.config import MAX_VISUAL_PAGES

try:
    import pypdfium2 as pdfium
except ImportError:  # pragma: no cover
    pdfium = None


@dataclass
class PageVisual:
    page_number: int
    image_bytes: bytes
    mime_type: str = "image/jpeg"
    reason: str = "page_visual"


@dataclass
class ExtractedDocument:
    text: str
    page_count: int
    word_count: int
    source_type: str
    suggested_title: str
    warnings: List[str] = field(default_factory=list)
    visuals: List[PageVisual] = field(default_factory=list)


def clean_extracted_text(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _pil_to_jpeg_bytes(img: Image.Image, max_dim: int = 1024, quality: int = 75) -> bytes:
    if img.mode in ("RGBA", "LA", "P"):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        rgb = bg
    elif img.mode != "RGB":
        rgb = img.convert("RGB")
    else:
        rgb = img

    w, h = rgb.size
    if max(w, h) > max_dim:
        ratio = max_dim / float(max(w, h))
        rgb = rgb.resize((max(1, int(w * ratio)), max(1, int(h * ratio))), Image.LANCZOS)

    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def _get_page_large_image_hashes(page, min_w: int = 180, min_h: int = 120) -> List[int]:
    """Sayfadaki küçük ikon/logo dışındaki gerçek görsellerin boyut/imza özetlerini döndürür."""
    hashes: List[int] = []
    try:
        imgs = list(page.images)
    except Exception:
        return hashes
    for im in imgs:
        raw = getattr(im, "data", None) or b""
        if len(raw) < 4000:
            continue
        try:
            with Image.open(io.BytesIO(raw)) as pil_im:
                w, h = pil_im.size
            if w >= min_w and h >= min_h:
                # Boyut + ilk/son baytlardan hızlı imza (tekrarlanan slayt şablonlarını elemek için)
                hashes.append(hash((w, h, len(raw), raw[:64], raw[-64:])))
        except Exception:
            continue
    return hashes


def _page_has_rich_vector_diagram(page) -> bool:
    """Basit slayt kenarlığı/başlık çizgisi yerine anlamlı vektör şema/diyagram olup olmadığını denetler."""
    try:
        contents = page.get_contents()
        if contents is None:
            return False
        raw_stream = contents.get_data() or b""
        if len(raw_stream) < 1200:
            return False
        # PowerPoint/Beamer şablon çubukları genelde 2-6 çizim operatörü içerir; gerçek diyagram çok daha fazlasını içerir
        draw_ops = re.findall(rb"\s(?:re|c|l|m)\s", raw_stream)
        return len(draw_ops) >= 18
    except Exception:
        return False


def _extract_pdf_visuals(content: bytes, reader: PdfReader, page_texts: List[str]) -> List[PageVisual]:
    """Yalnızca gerçek görsel, şema, tablo veya diyagram içeren PDF sayfalarını JPEG olarak render eder."""
    total_pages = len(reader.pages)
    img_hash_counts: dict[int, int] = {}
    page_img_hashes: List[List[int]] = []

    for page in reader.pages:
        hs = _get_page_large_image_hashes(page)
        page_img_hashes.append(hs)
        for h in set(hs):
            img_hash_counts[h] = img_hash_counts.get(h, 0) + 1

    # Sayfaların %40+ kadarında birebir aynı tekrar eden görseller şablon/logo/arka plan sayılır
    repeat_threshold = max(3, int(total_pages * 0.4)) if total_pages >= 4 else 999
    template_hashes = {h for h, cnt in img_hash_counts.items() if cnt >= repeat_threshold}

    candidate_pages: List[tuple[int, str]] = []
    for idx, page in enumerate(reader.pages):
        page_num = idx + 1
        txt = page_texts[idx]
        unique_large_imgs = [h for h in page_img_hashes[idx] if h not in template_hashes]
        has_rich_vector = _page_has_rich_vector_diagram(page)
        has_visual_keyword = bool(
            re.search(r"(şekil|sekil|grafik|tablo|diyagram|akış|ağaç|tree|forward|backward|partition)", txt, re.I)
        )
        if unique_large_imgs:
            candidate_pages.append((page_num, "embedded_diagram_or_image"))
        elif has_rich_vector:
            candidate_pages.append((page_num, "vector_diagram"))
        elif 15 <= len(txt) < 140 and has_visual_keyword:
            candidate_pages.append((page_num, "diagram_or_formula_slide"))
        elif len(txt) < 15:
            # Taranmış veya yalnızca çizim içeren metinsiz sayfa
            try:
                if len(page.images) > 0:
                    candidate_pages.append((page_num, "scanned_or_visual_page"))
            except Exception:
                pass

    if not candidate_pages:
        return []

    # Maksimum sayfa sınırını aşarsa ilk ve son sayfaları (örnekler genelde sonda olur) dengeli koru
    if len(candidate_pages) > MAX_VISUAL_PAGES:
        half = MAX_VISUAL_PAGES // 2
        candidate_pages = candidate_pages[:half] + candidate_pages[-(MAX_VISUAL_PAGES - half) :]

    visuals: List[PageVisual] = []

    if pdfium is not None:
        pdf_doc: Optional["pdfium.PdfDocument"] = None
        try:
            pdf_doc = pdfium.PdfDocument(content)
            for page_num, reason in candidate_pages:
                if page_num - 1 >= len(pdf_doc):
                    continue
                page_obj = pdf_doc[page_num - 1]
                try:
                    bitmap = page_obj.render(scale=1.25)
                    pil_img = bitmap.to_pil()
                    jpg_bytes = _pil_to_jpeg_bytes(pil_img, max_dim=1024, quality=75)
                    visuals.append(
                        PageVisual(
                            page_number=page_num,
                            image_bytes=jpg_bytes,
                            mime_type="image/jpeg",
                            reason=reason,
                        )
                    )
                finally:
                    page_obj.close()
        except Exception:
            visuals = []
        finally:
            if pdf_doc is not None:
                try:
                    pdf_doc.close()
                except Exception:
                    pass

    # Fallback: pypdfium2 yoksa veya hata verdiyse pypdf gömülü görsellerini çıkar
    if not visuals:
        for page_num, reason in candidate_pages:
            page = reader.pages[page_num - 1]
            try:
                imgs = list(page.images)
            except Exception:
                imgs = []
            if not imgs:
                continue
            # En büyük görseli al (küçük logo/ikonları atla)
            best = max(imgs, key=lambda im: len(im.data or b""))
            if len(best.data or b"") < 1500:
                continue
            try:
                with Image.open(io.BytesIO(best.data)) as pil_img:
                    jpg_bytes = _pil_to_jpeg_bytes(pil_img, max_dim=1024, quality=75)
                visuals.append(
                    PageVisual(
                        page_number=page_num,
                        image_bytes=jpg_bytes,
                        mime_type="image/jpeg",
                        reason=reason,
                    )
                )
            except Exception:
                continue

    return visuals


def _extract_docx_visuals(doc: DocxDocument) -> List[PageVisual]:
    """Word (.docx) belgesi içindeki gömülü görselleri çıkarır."""
    visuals: List[PageVisual] = []
    seen_blobs = set()
    img_idx = 0
    for rel in doc.part.rels.values():
        if "image" not in (rel.reltype or "").lower():
            continue
        try:
            blob = rel.target_part.blob
        except Exception:
            continue
        if not blob or len(blob) < 2048 or len(blob) in seen_blobs:
            continue
        seen_blobs.add(len(blob))
        try:
            with Image.open(io.BytesIO(blob)) as pil_img:
                if min(pil_img.size) < 80:
                    continue
                jpg_bytes = _pil_to_jpeg_bytes(pil_img, max_dim=1024, quality=75)
            img_idx += 1
            visuals.append(
                PageVisual(
                    page_number=img_idx,
                    image_bytes=jpg_bytes,
                    mime_type="image/jpeg",
                    reason="docx_embedded_image",
                )
            )
            if len(visuals) >= MAX_VISUAL_PAGES:
                break
        except Exception:
            continue
    return visuals


def extract_from_bytes(filename: str, content: bytes) -> ExtractedDocument:
    ext = Path(filename).suffix.lower()
    stem = Path(filename).stem.replace("_", " ").replace("-", " ").strip() or "Yeni Doküman"

    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(content))
        total_pages = max(1, len(reader.pages))
        raw_page_texts: List[str] = []
        pages_text = []
        empty_pages = 0
        for idx, page in enumerate(reader.pages):
            page_txt = (page.extract_text() or "").strip()
            raw_page_texts.append(page_txt)
            if len(page_txt) >= 15:
                pages_text.append(f"[Sayfa {idx + 1}]\n{page_txt}")
            else:
                empty_pages += 1

        visuals = _extract_pdf_visuals(content, reader, raw_page_texts)
        cleaned = clean_extracted_text("\n\n".join(pages_text))

        if not cleaned and not visuals:
            raise ValueError(
                "PDF dosyasından metin çıkarılamadı. Dosya yalnızca taranmış görsellerden (OCR gerektiren) "
                "oluşuyor olabilir. Lütfen metin seçilebilen bir PDF yükleyin veya metni yapıştırın."
            )

        warnings: List[str] = []
        if not cleaned and visuals:
            cleaned = "\n\n".join(f"[Sayfa {v.page_number}]\n(Görsel tabanlı sayfa)" for v in visuals)
            warnings.append(
                f"Bu PDF metin katmanı içermiyor; {len(visuals)} sayfa görsel olarak okundu."
            )
        elif empty_pages > 0 and total_pages > 1:
            covered_empty = sum(
                1 for v in visuals if v.page_number - 1 < len(raw_page_texts) and len(raw_page_texts[v.page_number - 1]) < 15
            )
            uncovered = max(0, empty_pages - covered_empty)
            if uncovered > 0:
                warnings.append(
                    f"Bu PDF'teki {total_pages} sayfanın {uncovered} tanesinde metin bulunamadı "
                    "(taranmış görsel veya boş sayfa olabilir); metin ve görsel içeren sayfalar analiz edildi."
                )

        words = len(cleaned.split())
        return ExtractedDocument(
            text=cleaned,
            page_count=total_pages,
            word_count=words,
            source_type="pdf",
            suggested_title=stem,
            warnings=warnings,
            visuals=visuals,
        )

    if ext == ".docx":
        doc = DocxDocument(io.BytesIO(content))
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_txt = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_txt:
                    paragraphs.append(row_txt)
        cleaned = clean_extracted_text("\n\n".join(paragraphs))
        visuals = _extract_docx_visuals(doc)
        if not cleaned and not visuals:
            raise ValueError("Word (.docx) dosyasında okunabilir metin bulunamadı.")
        if not cleaned and visuals:
            cleaned = "\n\n".join(f"[Görsel {v.page_number}]\n(Gömülü görsel)" for v in visuals)
        words = len(cleaned.split())
        approx_pages = max(1, round(words / 350))
        return ExtractedDocument(
            text=cleaned,
            page_count=approx_pages,
            word_count=words,
            source_type="docx",
            suggested_title=stem,
            visuals=visuals,
        )

    if ext in (".txt", ".md", ".markdown"):
        try:
            decoded = content.decode("utf-8")
        except UnicodeDecodeError:
            decoded = content.decode("latin-1", errors="replace")
        cleaned = clean_extracted_text(decoded)
        if not cleaned:
            raise ValueError("Metin dosyası boş görünüyor.")
        words = len(cleaned.split())
        approx_pages = max(1, round(words / 350))
        return ExtractedDocument(
            text=cleaned,
            page_count=approx_pages,
            word_count=words,
            source_type="txt",
            suggested_title=stem,
        )

    raise ValueError(
        f"Desteklenmeyen dosya formatı: '{ext}'. Lütfen PDF, DOCX, TXT veya MD dosyası yükleyin."
    )


def extract_from_text(text: str, title: str = "") -> ExtractedDocument:
    cleaned = clean_extracted_text(text)
    if len(cleaned) < 60:
        raise ValueError("Lütfen özetlenebilmesi için en az 60 karakterlik bir metin veya ders notu girin.")
    words = len(cleaned.split())
    approx_pages = max(1, round(words / 350))
    if not title.strip():
        first_line = cleaned.splitlines()[0].strip("# ").strip()
        suggested_title = first_line[:80] if first_line else "Yapıştırılan Makale"
    else:
        suggested_title = title.strip()
    return ExtractedDocument(
        text=cleaned,
        page_count=approx_pages,
        word_count=words,
        source_type="paste",
        suggested_title=suggested_title,
    )
