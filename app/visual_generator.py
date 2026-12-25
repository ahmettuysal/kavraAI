"""Saf Python (Pillow) ile Kolay→Orta→Zor görselli soru ve diyagram görselleri üretir.

Harici grafik veya web kütüphanesi gerektirmez; ağ (MLP/graf), ağaç (tree),
akış şeması (flowchart) ve genel problem kartı (card) türlerini Türkçe karakter
desteğiyle yüksek kontrastlı PNG görsellerine dönüştürür.
"""

import math
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

LEVEL_PALETTE = {
    "Kolay": {
        "accent": (22, 163, 74),
        "accent_soft": (220, 252, 231),
        "badge_text": (20, 83, 45),
        "label": "KOLAY SEVİYE",
    },
    "Orta": {
        "accent": (217, 119, 6),
        "accent_soft": (254, 243, 199),
        "badge_text": (120, 53, 15),
        "label": "ORTA SEVİYE",
    },
    "Zor": {
        "accent": (220, 38, 38),
        "accent_soft": (254, 226, 226),
        "badge_text": (127, 29, 29),
        "label": "ZOR SEVİYE",
    },
}

_FONT_CANDIDATES_REGULAR = [
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\calibri.ttf",
    r"C:\Windows\Fonts\DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
_FONT_CANDIDATES_BOLD = [
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\calibrib.ttf",
    r"C:\Windows\Fonts\DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = _FONT_CANDIDATES_BOLD if bold else _FONT_CANDIDATES_REGULAR
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _text_metrics(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> Tuple[int, int, int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1], bbox[0], bbox[1]


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> Tuple[int, int]:
    w, h, _, _ = _text_metrics(draw, text, font)
    return w, h


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    text: str,
    font: ImageFont.ImageFont,
    fill: Tuple[int, int, int],
) -> None:
    tw, th, bx, by = _text_metrics(draw, text, font)
    draw.text((cx - tw / 2.0 - bx, cy - th / 2.0 - by), text, fill=fill, font=font)


def _point_to_segment_dist(
    px: float,
    py: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> float:
    dx, dy = x2 - x1, y2 - y1
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq < 1e-6:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / seg_len_sq))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _boxes_overlap(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
    margin: float = 6.0,
) -> bool:
    return not (
        a[2] + margin < b[0]
        or b[2] + margin < a[0]
        or a[3] + margin < b[1]
        or b[3] + margin < a[1]
    )


def _draw_label_pill(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    label: str,
    font: ImageFont.ImageFont,
) -> Tuple[float, float, float, float]:
    tw, th = _text_size(draw, label, font)
    pad_x, pad_y = 7, 4
    rect = (cx - tw / 2 - pad_x, cy - th / 2 - pad_y, cx + tw / 2 + pad_x, cy + th / 2 + pad_y)
    draw.rounded_rectangle(
        list(rect),
        radius=6,
        fill=(255, 255, 255),
        outline=(148, 163, 184),
        width=1,
    )
    _draw_centered_text(draw, cx, cy, label, font, (15, 23, 42))
    return rect


def _draw_arrow_line(
    draw: ImageDraw.ImageDraw,
    start: Tuple[float, float],
    end: Tuple[float, float],
    color: Tuple[int, int, int],
    width: int = 3,
    label: str = "",
    font: Optional[ImageFont.ImageFont] = None,
    shrink_end: float = 34.0,
    shrink_start: float = 34.0,
    draw_label: bool = True,
) -> Optional[Tuple[float, float, float, float]]:
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    dist = math.hypot(dx, dy)
    if dist < 1:
        return None
    ux, uy = dx / dist, dy / dist
    sx, sy = start[0] + ux * shrink_start, start[1] + uy * shrink_start
    ex, ey = end[0] - ux * shrink_end, end[1] - uy * shrink_end

    draw.line([(sx, sy), (ex, ey)], fill=color, width=width)

    # Ok başı
    ah = 10
    px, py = -uy, ux
    p1 = (ex - ux * ah + px * (ah * 0.55), ey - uy * ah + py * (ah * 0.55))
    p2 = (ex - ux * ah - px * (ah * 0.55), ey - uy * ah - py * (ah * 0.55))
    draw.polygon([(ex, ey), p1, p2], fill=color)

    if draw_label and label and font is not None:
        _draw_label_pill(draw, (sx + ex) / 2.0, (sy + ey) / 2.0, label, font)
    return (sx, sy, ex, ey)


def _draw_header(
    draw: ImageDraw.ImageDraw,
    w: int,
    question: Dict[str, Any],
    palette: Dict[str, Any],
) -> int:
    font_badge = _load_font(16, bold=True)
    font_title = _load_font(24, bold=True)
    font_meta = _load_font(16, bold=False)

    # Üst vurgu şeridi
    draw.rectangle([0, 0, w, 8], fill=palette["accent"])

    # Seviye rozeti
    badge_text = palette["label"]
    bw, bh = _text_size(draw, badge_text, font_badge)
    pill_x0, pill_y0 = 32, 24
    pill_x1, pill_y1 = pill_x0 + bw + 28, pill_y0 + bh + 16
    draw.rounded_rectangle([pill_x0, pill_y0, pill_x1, pill_y1], radius=15, fill=palette["accent_soft"])
    _draw_centered_text(draw, (pill_x0 + pill_x1) / 2.0, (pill_y0 + pill_y1) / 2.0, badge_text, font_badge, palette["badge_text"])

    # Kaynak / tür etiketi
    tag_parts = []
    if question.get("is_generated"):
        tag_parts.append("Pratik Soru")
    else:
        tag_parts.append("PDF Kaynak Örneği")
    if question.get("source_ref"):
        tag_parts.append(str(question["source_ref"]))
    tag_txt = "  •  ".join(tag_parts)
    tw, th = _text_size(draw, tag_txt, font_meta)
    draw.text((w - tw - 32, 34), tag_txt, fill=(71, 85, 105), font=font_meta)

    # Başlık
    title = str(question.get("title", "Görselli Soru")).strip()
    wrapped_title = textwrap.wrap(title, width=56)[:2]
    y = 78
    for line in wrapped_title:
        draw.text((32, y), line, fill=(15, 23, 42), font=font_title)
        y += 32

    draw.line([(32, y + 8), (w - 32, y + 8)], fill=(226, 232, 240), width=2)
    return y + 24


def _draw_network_diagram(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    spec: Dict[str, Any],
    palette: Dict[str, Any],
) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle([x0, y0, x1, y1], radius=14, fill=(248, 250, 252), outline=(203, 213, 225), width=2)

    nodes = spec.get("nodes") or []
    edges = spec.get("edges") or []
    if not nodes:
        return

    font_node = _load_font(16, bold=True)
    font_sub = _load_font(13, bold=False)
    font_edge = _load_font(13, bold=True)

    # Düğümleri katmanlara göre grupla
    layers: Dict[int, List[Dict[str, Any]]] = {}
    for n in nodes:
        if not isinstance(n, dict) or not n.get("id"):
            continue
        lvl = int(n.get("layer", 0) or 0)
        layers.setdefault(lvl, []).append(n)

    if not layers:
        return

    sorted_lvls = sorted(layers.keys())
    n_cols = len(sorted_lvls)
    inner_x0, inner_x1 = x0 + 95, x1 - 95
    inner_y0, inner_y1 = y0 + 54, y1 - 46

    positions: Dict[str, Tuple[float, float]] = {}
    for col_i, lvl in enumerate(sorted_lvls):
        col_nodes = layers[lvl]
        px = (inner_x0 + inner_x1) / 2.0 if n_cols == 1 else inner_x0 + (inner_x1 - inner_x0) * (col_i / (n_cols - 1))
        m = len(col_nodes)
        for row_i, node in enumerate(col_nodes):
            py = (inner_y0 + inner_y1) / 2.0 if m == 1 else inner_y0 + (inner_y1 - inner_y0) * (row_i / (m - 1))
            positions[str(node["id"])] = (px, py)

    # Önce tüm kenar çizgilerini çiz, etiketleri kesişimden kaçınarak en üste yerleştir
    edge_segments: List[Tuple[float, float, float, float, str]] = []
    for e in edges:
        if not isinstance(e, dict):
            continue
        src = str(e.get("source", ""))
        dst = str(e.get("target", ""))
        if src not in positions or dst not in positions:
            continue
        seg = _draw_arrow_line(
            draw,
            positions[src],
            positions[dst],
            color=(100, 116, 139),
            width=2,
            label="",
            font=font_edge,
            shrink_end=38,
            shrink_start=38,
            draw_label=False,
        )
        if seg is not None:
            edge_segments.append((seg[0], seg[1], seg[2], seg[3], str(e.get("label", "")).strip()))

    placed_pills: List[Tuple[float, float, float, float]] = []
    candidate_ts = (0.5, 0.28, 0.72, 0.36, 0.64, 0.22, 0.78)
    for idx, (sx, sy, ex, ey, lbl) in enumerate(edge_segments):
        if not lbl:
            continue
        tw, th = _text_size(draw, lbl, font_edge)
        hw, hh = tw / 2.0 + 7.0, th / 2.0 + 4.0
        best_cx, best_cy = (sx + ex) / 2.0, (sy + ey) / 2.0
        best_score = -1.0

        for t in candidate_ts:
            cx = sx + (ex - sx) * t
            cy = sy + (ey - sy) * t
            rect = (cx - hw, cy - hh, cx + hw, cy + hh)
            if any(_boxes_overlap(rect, p) for p in placed_pills):
                continue
            min_dist = min(
                (
                    _point_to_segment_dist(cx, cy, osx, osy, oex, oey)
                    for j, (osx, osy, oex, oey, _) in enumerate(edge_segments)
                    if j != idx
                ),
                default=999.0,
            )
            if min_dist >= 20.0:
                best_cx, best_cy = cx, cy
                best_score = min_dist
                break
            if min_dist > best_score:
                best_cx, best_cy = cx, cy
                best_score = min_dist

        placed_pills.append(_draw_label_pill(draw, best_cx, best_cy, lbl, font_edge))

    # Ardından düğümleri çiz
    radius = 36
    for col_i, lvl in enumerate(sorted_lvls):
        is_first = col_i == 0
        is_last = col_i == n_cols - 1
        fill = (219, 234, 254) if is_first else (palette["accent_soft"] if is_last else (255, 255, 255))
        outline = (37, 99, 235) if is_first else (palette["accent"] if is_last else (71, 85, 105))
        for node in layers[lvl]:
            nid = str(node["id"])
            cx, cy = positions[nid]
            draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=fill, outline=outline, width=3)
            label = str(node.get("label") or nid)[:10]
            sub = str(node.get("value") or "").strip()[:12]
            if sub:
                _draw_centered_text(draw, cx, cy - 9, label, font_node, (15, 23, 42))
                _draw_centered_text(draw, cx, cy + 12, sub, font_sub, (51, 65, 85))
            else:
                _draw_centered_text(draw, cx, cy, label, font_node, (15, 23, 42))


def _draw_tree_diagram(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    spec: Dict[str, Any],
    palette: Dict[str, Any],
) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle([x0, y0, x1, y1], radius=14, fill=(248, 250, 252), outline=(203, 213, 225), width=2)

    nodes = spec.get("nodes") or []
    edges = spec.get("edges") or []
    if not nodes:
        return

    font_node = _load_font(17, bold=True)
    font_edge = _load_font(13, bold=True)

    # Gerçek ebeveyn-çocuk alt ağaç düzeni (varsa kenarlardan hesapla)
    valid_nodes = {str(n["id"]): n for n in nodes if isinstance(n, dict) and n.get("id")}
    children: Dict[str, List[str]] = {nid: [] for nid in valid_nodes}
    has_parent = set()
    for e in edges:
        if not isinstance(e, dict):
            continue
        src = str(e.get("source", ""))
        dst = str(e.get("target", ""))
        if src in valid_nodes and dst in valid_nodes and dst not in has_parent:
            children[src].append(dst)
            has_parent.add(dst)

    roots = [nid for nid in valid_nodes if nid not in has_parent]
    # Önce düğüm boyutlarını hesapla (uzun etiketler yuvarlak dışına taşmasın!)
    node_dims: Dict[str, Tuple[bool, float, float, str]] = {}
    for nid, node in valid_nodes.items():
        label = str(node.get("label") or nid).strip()[:24]
        tw, th = _text_size(draw, label, font_node)
        if len(label) <= 4 and tw <= 38:
            node_dims[nid] = (True, 28.0, 28.0, label)
        else:
            hw = max(44.0, tw / 2.0 + 18.0)
            hh = max(25.0, th / 2.0 + 12.0)
            node_dims[nid] = (False, hw, hh, label)

    max_hw = max((d[1] for d in node_dims.values()), default=28.0)
    inner_x0 = x0 + max(56.0, max_hw + 20.0)
    inner_x1 = x1 - max(56.0, max_hw + 20.0)
    inner_y0, inner_y1 = y0 + 48, y1 - 48
    positions: Dict[str, Tuple[float, float]] = {}

    if roots and len(has_parent) > 0:
        # Her düğümün yaprak sayısını hesaplayıp alt ağaçları dengeli yerleştir
        depths: Dict[str, int] = {}

        def _set_depth(nid: str, d: int) -> None:
            depths[nid] = d
            for ch in children[nid]:
                _set_depth(ch, d + 1)

        for r in roots:
            _set_depth(r, 0)
        max_d = max(depths.values()) if depths else 0

        leaf_order: List[str] = []
        raw_x: Dict[str, float] = {}

        def _layout(nid: str) -> float:
            chs = children[nid]
            if not chs:
                x = float(len(leaf_order))
                leaf_order.append(nid)
                raw_x[nid] = x
                return x
            xs = [_layout(ch) for ch in chs]
            raw_x[nid] = sum(xs) / len(xs)
            return raw_x[nid]

        for r in roots:
            _layout(r)

        min_x, max_x = min(raw_x.values()), max(raw_x.values())
        span_x = max(1.0, max_x - min_x)
        for nid, rx in raw_x.items():
            px = (inner_x0 + inner_x1) / 2.0 if max_x == min_x else inner_x0 + (inner_x1 - inner_x0) * ((rx - min_x) / span_x)
            py = (inner_y0 + inner_y1) / 2.0 if max_d == 0 else inner_y0 + (inner_y1 - inner_y0) * (depths[nid] / max_d)
            positions[nid] = (px, py)
        root_ids = set(roots)
    else:
        layers: Dict[int, List[Dict[str, Any]]] = {}
        for n in valid_nodes.values():
            lvl = int(n.get("layer", 0) or 0)
            layers.setdefault(lvl, []).append(n)
        sorted_lvls = sorted(layers.keys())
        n_rows = len(sorted_lvls)
        for row_i, lvl in enumerate(sorted_lvls):
            row_nodes = layers[lvl]
            py = (inner_y0 + inner_y1) / 2.0 if n_rows == 1 else inner_y0 + (inner_y1 - inner_y0) * (row_i / (n_rows - 1))
            m = len(row_nodes)
            for col_i, node in enumerate(row_nodes):
                px = (inner_x0 + inner_x1) / 2.0 if m == 1 else inner_x0 + (inner_x1 - inner_x0) * ((col_i + 0.5) / m)
                positions[str(node["id"])] = (px, py)
        root_ids = {str(n["id"]) for n in layers[sorted_lvls[0]]}

    for e in edges:
        if not isinstance(e, dict):
            continue
        src = str(e.get("source", ""))
        dst = str(e.get("target", ""))
        if src not in positions or dst not in positions:
            continue
        _, src_hw, src_hh, _ = node_dims[src]
        _, dst_hw, dst_hh, _ = node_dims[dst]
        sx_pos, sy_pos = positions[src]
        dx_pos, dy_pos = positions[dst]
        angle = math.atan2(dy_pos - sy_pos, dx_pos - sx_pos)
        s_shrink = math.hypot(src_hw * math.cos(angle), src_hh * math.sin(angle)) + 2
        d_shrink = math.hypot(dst_hw * math.cos(angle), dst_hh * math.sin(angle)) + 2
        _draw_arrow_line(
            draw,
            positions[src],
            positions[dst],
            color=(100, 116, 139),
            width=2,
            label=str(e.get("label", "")).strip(),
            font=font_edge,
            shrink_end=d_shrink,
            shrink_start=s_shrink,
        )

    for nid in valid_nodes:
        if nid not in positions:
            continue
        cx, cy = positions[nid]
        is_root = nid in root_ids
        is_circle, hw, hh, label = node_dims[nid]
        fill = palette["accent_soft"] if is_root else (255, 255, 255)
        outline = palette["accent"] if is_root else (51, 65, 85)
        if is_circle:
            draw.ellipse([cx - hw, cy - hh, cx + hw, cy + hh], fill=fill, outline=outline, width=3)
        else:
            draw.rounded_rectangle([cx - hw, cy - hh, cx + hw, cy + hh], radius=14, fill=fill, outline=outline, width=3)
        _draw_centered_text(draw, cx, cy, label, font_node, (15, 23, 42))


def _draw_flowchart_diagram(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    spec: Dict[str, Any],
    palette: Dict[str, Any],
) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle([x0, y0, x1, y1], radius=14, fill=(248, 250, 252), outline=(203, 213, 225), width=2)

    nodes = [n for n in (spec.get("nodes") or []) if isinstance(n, dict) and n.get("id")][:6]
    if not nodes:
        return

    font_node = _load_font(15, bold=True)
    font_sub = _load_font(13, bold=False)

    n = len(nodes)
    gap = 26
    total_w = (x1 - x0) - 56
    box_w = max(90, (total_w - gap * (n - 1)) / n)
    box_h = 92
    cy = (y0 + y1) / 2.0

    for i, node in enumerate(nodes):
        bx0 = x0 + 28 + i * (box_w + gap)
        by0 = cy - box_h / 2.0
        bx1 = bx0 + box_w
        by1 = by0 + box_h
        is_last = i == n - 1
        fill = palette["accent_soft"] if is_last else (255, 255, 255)
        outline = palette["accent"] if is_last else (71, 85, 105)
        draw.rounded_rectangle([bx0, by0, bx1, by1], radius=10, fill=fill, outline=outline, width=2)

        lbl = str(node.get("label") or node.get("id"))
        lines = textwrap.wrap(lbl, width=max(10, int(box_w / 9)))[:2]
        ty = by0 + 16
        for ln in lines:
            tw, _ = _text_size(draw, ln, font_node)
            draw.text((bx0 + (box_w - tw) / 2, ty), ln, fill=(15, 23, 42), font=font_node)
            ty += 22
        sub = str(node.get("value") or "").strip()[:18]
        if sub:
            sw, _ = _text_size(draw, sub, font_sub)
            draw.text((bx0 + (box_w - sw) / 2, by1 - 26), sub, fill=(51, 65, 85), font=font_sub)

        if i < n - 1:
            _draw_arrow_line(
                draw,
                (bx1 + 2, cy),
                (bx1 + gap - 2, cy),
                color=palette["accent"],
                width=3,
                shrink_start=0,
                shrink_end=0,
            )


def render_visual_question_image(question: Dict[str, Any], output_path: Path) -> str:
    """Soruyu yüksek kontrastlı, temiz bir PNG diyagram/kart görseline dönüştürür."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lvl = str(question.get("difficulty", "Kolay")).strip().capitalize()
    palette = LEVEL_PALETTE.get(lvl, LEVEL_PALETTE["Orta"])

    spec = question.get("diagram_spec") or {}
    diagram_kind = str(spec.get("kind", "card") or "card").strip().lower()
    has_nodes = bool(spec.get("nodes"))

    w = 960
    diagram_h = 265 if (has_nodes and diagram_kind in ("network", "tree", "flowchart")) else 0

    # Metin satırlarını hesapla
    problem_txt = str(question.get("problem_statement", "")).strip()
    problem_lines = textwrap.wrap(problem_txt, width=78)[:5]
    given_list = [str(g).strip() for g in (question.get("given_data") or []) if str(g).strip()][:6]
    formula_hint = str(question.get("formula_hint", "")).strip()

    est_h = 150 + (len(problem_lines) * 28) + (diagram_h + 24 if diagram_h else 0)
    if given_list:
        est_h += 58 + ((len(given_list) + 1) // 2) * 30
    if formula_hint:
        est_h += 68
    h = max(360, est_h + 36)

    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    y = _draw_header(draw, w, question, palette)

    font_section = _load_font(16, bold=True)
    font_body = _load_font(19, bold=False)
    font_chip = _load_font(15, bold=False)

    # Problem ifadesi
    for ln in problem_lines:
        draw.text((32, y), ln, fill=(15, 23, 42), font=font_body)
        y += 28
    y += 14

    # Diyagram alanı
    if diagram_h:
        d_box = (32, y, w - 32, y + diagram_h)
        if diagram_kind == "network":
            _draw_network_diagram(draw, d_box, spec, palette)
        elif diagram_kind == "tree":
            _draw_tree_diagram(draw, d_box, spec, palette)
        else:
            _draw_flowchart_diagram(draw, d_box, spec, palette)
        y += diagram_h + 22

    # Verilen değerler kutusu
    if given_list:
        rows_cnt = (len(given_list) + 1) // 2
        box_h = 46 + rows_cnt * 30
        draw.rounded_rectangle(
            [32, y, w - 32, y + box_h],
            radius=12,
            fill=(248, 250, 252),
            outline=(203, 213, 225),
            width=2,
        )
        draw.text((48, y + 12), "Verilen Değerler:", fill=(51, 65, 85), font=font_section)
        col_w = (w - 96) / 2.0
        for idx, item in enumerate(given_list):
            col = idx % 2
            row = idx // 2
            cx = 48 + col * col_w
            cy = y + 40 + row * 30
            short_item = item[:52] + ("…" if len(item) > 52 else "")
            draw.text((cx, cy), f"• {short_item}", fill=(15, 23, 42), font=font_chip)
        y += box_h + 16

    # Formül ipucu kutusu (varsa)
    if formula_hint:
        clean_formula = formula_hint.replace("$", "").strip()[:95]
        draw.rounded_rectangle(
            [32, y, w - 32, y + 54],
            radius=10,
            fill=palette["accent_soft"],
            outline=palette["accent"],
            width=1,
        )
        draw.text((48, y + 16), f"İpucu / Formül:  {clean_formula}", fill=palette["badge_text"], font=font_chip)

    # Dış çerçeve
    draw.rectangle([0, 0, w - 1, h - 1], outline=(226, 232, 240), width=2)
    img.save(output_path, format="PNG", optimize=True)
    return str(output_path)
