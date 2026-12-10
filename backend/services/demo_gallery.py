"""
Generates a visually authentic procedural Batik Nitik sample gallery when the full
Batik Nitik 960 dataset has not yet been placed in data/batik_nitik_960/.

Each motif is drawn with traditional Yogyakarta cecek (micro square dots) and
geometric symmetry in soga brown, indigo, and ivory tones across 12 classic classes.
"""
from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np


DEMO_MOTIFS = [
    ("1 Sekar Kemuning", "star_floral", (36, 26, 22), (168, 108, 52), (238, 224, 198)),
    ("6 Arumdalu", "diamond_grid", (24, 30, 44), (176, 118, 58), (242, 230, 206)),
    ("7 Sekar Srigadhing", "cross_petal", (34, 24, 20), (156, 94, 44), (235, 220, 192)),
    ("10 Sekar Ketongkeng", "octagon_cecek", (28, 28, 38), (182, 124, 62), (240, 228, 204)),
    ("11 Brendhi", "woven_lattice", (38, 26, 22), (164, 102, 48), (236, 222, 196)),
    ("12 Cakar Ayam", "diagonal_claw", (22, 28, 40), (172, 112, 54), (239, 225, 200)),
    ("13 Sekar Menur", "rosette_four", (32, 24, 22), (186, 128, 66), (244, 232, 210)),
    ("24 Truntum Kurung", "truntum_box", (26, 26, 36), (170, 110, 50), (238, 226, 202)),
    ("32 Kawung Nitik", "kawung_oval", (36, 28, 22), (162, 100, 46), (240, 224, 196)),
    ("41 Sekar Cengkeh", "clove_star", (28, 24, 34), (178, 116, 56), (237, 223, 198)),
    ("52 Sekar Keben", "keben_rhombus", (34, 26, 24), (158, 96, 48), (242, 228, 204)),
    ("60 Sekar Gambir", "gambir_medallion", (24, 32, 42), (184, 122, 60), (240, 228, 204)),
]


def _draw_cecek(img: np.ndarray, cx: int, cy: int, r: int, color: tuple[int, int, int]) -> None:
    """Draw a tiny square/diamond nitik dot (cecek) characteristic of canting nitik."""
    cv2.rectangle(img, (cx - r, cy - r), (cx + r, cy + r), color, -1)


def _render_motif_tile(
    style: str,
    bg: tuple[int, int, int],
    soga: tuple[int, int, int],
    ivory: tuple[int, int, int],
    size: int = 256,
    variant_seed: int = 0,
) -> np.ndarray:
    """Render a 256x256 RGB Batik Nitik fabric tile with woven grain and cecek motifs."""
    rng = np.random.default_rng(variant_seed)
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:, :] = bg

    # Subtle fabric weave texture
    noise = rng.normal(0, 4.5, (size, size, 1))
    weave_y = (np.sin(np.arange(size) * 1.4)[:, None, None] * 3.0)
    weave_x = (np.sin(np.arange(size) * 1.4)[None, :, None] * 2.5)
    img = np.clip(img.astype(np.float32) + noise + weave_y + weave_x, 0, 255).astype(np.uint8)

    cell = 64
    shift_x = int(rng.integers(-6, 7))
    shift_y = int(rng.integers(-6, 7))

    for gy in range(-1, size // cell + 2):
        for gx in range(-1, size // cell + 2):
            cx = gx * cell + cell // 2 + shift_x
            cy = gy * cell + cell // 2 + shift_y

            if style == "star_floral":
                for d in range(8, 26, 6):
                    for ang in np.linspace(0, 2 * np.pi, 8, endpoint=False):
                        px = int(cx + d * np.cos(ang))
                        py = int(cy + d * np.sin(ang))
                        _draw_cecek(img, px, py, 2, ivory if d % 12 == 8 else soga)
                _draw_cecek(img, cx, cy, 4, ivory)

            elif style == "diamond_grid":
                for step in range(-24, 25, 6):
                    _draw_cecek(img, cx + step, cy + (24 - abs(step)), 2, soga)
                    _draw_cecek(img, cx + step, cy - (24 - abs(step)), 2, soga)
                for step in range(-12, 13, 6):
                    _draw_cecek(img, cx + step, cy + (12 - abs(step)), 2, ivory)
                    _draw_cecek(img, cx + step, cy - (12 - abs(step)), 2, ivory)
                _draw_cecek(img, cx, cy, 3, ivory)

            elif style == "cross_petal":
                for d in range(6, 28, 5):
                    _draw_cecek(img, cx + d, cy, 2, ivory)
                    _draw_cecek(img, cx - d, cy, 2, ivory)
                    _draw_cecek(img, cx, cy + d, 2, ivory)
                    _draw_cecek(img, cx, cy - d, 2, ivory)
                for dx, dy in [(-12, -12), (12, -12), (-12, 12), (12, 12)]:
                    _draw_cecek(img, cx + dx, cy + dy, 3, soga)
                    _draw_cecek(img, cx + dx * 2, cy + dy * 2, 2, soga)

            elif style == "octagon_cecek":
                for ang in np.linspace(0, 2 * np.pi, 16, endpoint=False):
                    _draw_cecek(img, int(cx + 22 * np.cos(ang)), int(cy + 22 * np.sin(ang)), 2, soga)
                    _draw_cecek(img, int(cx + 12 * np.cos(ang)), int(cy + 12 * np.sin(ang)), 2, ivory)
                cv2.rectangle(img, (cx - 4, cy - 4), (cx + 4, cy + 4), soga, -1)

            elif style == "woven_lattice":
                for t in range(-28, 29, 7):
                    _draw_cecek(img, cx + t, cy + t // 2, 2, soga)
                    _draw_cecek(img, cx + t, cy - t // 2, 2, ivory)
                _draw_cecek(img, cx, cy - 20, 3, ivory)
                _draw_cecek(img, cx, cy + 20, 3, ivory)

            elif style == "diagonal_claw":
                for k in range(-24, 25, 6):
                    _draw_cecek(img, cx + k, cy + k, 2, ivory)
                    _draw_cecek(img, cx + k, cy - k, 2, soga)
                for dx in (-18, 18):
                    _draw_cecek(img, cx + dx, cy, 3, soga)
                    _draw_cecek(img, cx, cy + dx, 3, ivory)

            elif style == "rosette_four":
                for dx, dy in [(-14, 0), (14, 0), (0, -14), (0, 14)]:
                    for a in np.linspace(0, 2 * np.pi, 6, endpoint=False):
                        _draw_cecek(img, int(cx + dx + 6 * np.cos(a)), int(cy + dy + 6 * np.sin(a)), 2, ivory)
                _draw_cecek(img, cx, cy, 4, soga)

            elif style == "truntum_box":
                for s in range(-24, 25, 6):
                    _draw_cecek(img, cx + s, cy - 24, 2, soga)
                    _draw_cecek(img, cx + s, cy + 24, 2, soga)
                    _draw_cecek(img, cx - 24, cy + s, 2, soga)
                    _draw_cecek(img, cx + 24, cy + s, 2, soga)
                for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
                    _draw_cecek(img, int(cx + 11 * np.cos(a)), int(cy + 11 * np.sin(a)), 2, ivory)
                _draw_cecek(img, cx, cy, 3, ivory)

            elif style == "kawung_oval":
                for dx, dy in [(-13, -13), (13, -13), (-13, 13), (13, 13)]:
                    cv2.ellipse(img, (cx + dx, cy + dy), (11, 7), 45 if dx * dy > 0 else -45, 0, 360, soga, 2)
                    _draw_cecek(img, cx + dx, cy + dy, 2, ivory)
                _draw_cecek(img, cx, cy, 3, ivory)

            elif style == "clove_star":
                for a in np.linspace(0, 2 * np.pi, 12, endpoint=False):
                    r_len = 22 if int(round(a * 6 / np.pi)) % 2 == 0 else 12
                    _draw_cecek(img, int(cx + r_len * np.cos(a)), int(cy + r_len * np.sin(a)), 2, ivory)
                    _draw_cecek(img, int(cx + (r_len - 6) * np.cos(a)), int(cy + (r_len - 6) * np.sin(a)), 2, soga)
                _draw_cecek(img, cx, cy, 4, soga)

            elif style == "keben_rhombus":
                pts = np.array([[cx, cy - 24], [cx + 20, cy], [cx, cy + 24], [cx - 20, cy]], np.int32)
                cv2.polylines(img, [pts], True, soga, 2)
                for dy in (-12, 0, 12):
                    for dx in (-8, 0, 8):
                        if abs(dx) + abs(dy) <= 14:
                            _draw_cecek(img, cx + dx, cy + dy, 2, ivory)

            elif style == "gambir_medallion":
                cv2.circle(img, (cx, cy), 22, soga, 2)
                for a in np.linspace(0, 2 * np.pi, 10, endpoint=False):
                    _draw_cecek(img, int(cx + 16 * np.cos(a)), int(cy + 16 * np.sin(a)), 2, ivory)
                for a in np.linspace(0, 2 * np.pi, 5, endpoint=False):
                    _draw_cecek(img, int(cx + 7 * np.cos(a)), int(cy + 7 * np.sin(a)), 2, soga)

    # Slight brightness variation per sample
    gain = float(rng.uniform(0.92, 1.08))
    img = np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    return img


def ensure_demo_gallery(target_dir: Path) -> list[Path]:
    """Generate demo Batik Nitik images (12 classes x 6 samples = 72 images) if missing."""
    target_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(target_dir.glob("*.jpg"))
    if len(existing) >= len(DEMO_MOTIFS) * 6:
        return existing

    created: list[Path] = []
    for idx, (class_name, style, bg, soga, ivory) in enumerate(DEMO_MOTIFS):
        base_tile = _render_motif_tile(style, bg, soga, ivory, variant_seed=100 + idx * 10)
        alt_tile = _render_motif_tile(style, bg, soga, ivory, variant_seed=500 + idx * 10)

        samples = [
            (f"{class_name} 1.jpg", base_tile),
            (f"{class_name} 1_rotate_90.jpg", np.rot90(base_tile, 1)),
            (f"{class_name} 1_rotate_180.jpg", np.rot90(base_tile, 2)),
            (f"{class_name} 1_rotate_270.jpg", np.rot90(base_tile, 3)),
            (f"{class_name} 2.jpg", alt_tile),
            (f"{class_name} 2_rotate_90.jpg", np.rot90(alt_tile, 1)),
        ]
        for fname, rgb in samples:
            out_path = target_dir / fname
            cv2.imwrite(str(out_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            created.append(out_path)
    return sorted(created)
