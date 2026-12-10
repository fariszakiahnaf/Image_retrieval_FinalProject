"""
CBIR Retrieval Engine for Motif Batik Nitik.

Supports two operating modes automatically:
1. Production Mode (TensorFlow + Trained .weights.h5 / .npz):
   Uses the exact CNN / MobileNetV2-CBAM / ResNet50-CBAM Fusion extractors from the
   Jupyter notebook and L2-normalized Cosine Similarity against the gallery index.
2. Demo Fallback Mode (OpenCV Multi-Scale Texture + Color Descriptor):
   When TensorFlow or trained weights are not yet placed locally, computes a fast,
   rotation-robust visual descriptor (LAB color + Gabor texture + Sobel/radial spectrum)
   so the entire web application works interactively out of the box.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..config import (
    DATA_DIR,
    DEMO_GALLERY_DIR,
    IMG_SIZE,
    INDEX_DIR,
    MODELS_DIR,
    MODELS_META,
    SCENARIOS_META,
)
from ..models.architectures import TF_AVAILABLE, load_embedding_extractor
from .demo_gallery import ensure_demo_gallery
from .preprocessing import (
    apply_query_transform,
    decode_image_bytes,
    l2_normalize,
    load_rgb_file,
    preprocess_rgb,
    rgb_to_data_url,
)

VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def parse_base_name(path: Path) -> str:
    """'1 Sekar Kemuning 1_rotate_180.jpg' -> '1 Sekar Kemuning 1'."""
    stem = path.stem
    return re.sub(r"[\s_\-]*rot(?:ate|asi)?[\s_\-]*\d+$", "", stem, flags=re.I).strip()


def parse_label_from_name(path: Path) -> str:
    """'1 Sekar Kemuning 1_rotate_180.jpg' -> '1 Sekar Kemuning'."""
    return re.sub(r"[\s_\-\.]*\(?\d+\)?$", "", parse_base_name(path)).strip()


def discover_gallery_images() -> tuple[list[dict[str, Any]], bool]:
    """
    Scan DATA_DIR for real Batik Nitik 960 images.
    Falls back to procedural DEMO_GALLERY_DIR if DATA_DIR is empty.
    Returns (items, is_real_dataset).
    """
    real_paths: list[Path] = []
    if DATA_DIR.exists():
        real_paths = sorted(
            p for p in DATA_DIR.rglob("*") if p.is_file() and p.suffix.lower() in VALID_EXTS
        )

    if real_paths:
        parent_dirs = {p.parent for p in real_paths}
        use_folder = len(parent_dirs) >= 10 and all(p.parent != DATA_DIR for p in real_paths)
        items = []
        for idx, p in enumerate(real_paths):
            label = p.parent.name if use_folder else parse_label_from_name(p)
            rel = p.relative_to(DATA_DIR).as_posix()
            items.append(
                {
                    "id": idx,
                    "filename": p.name,
                    "rel_path": rel,
                    "abs_path": str(p),
                    "class_name": label,
                    "url": f"/gallery-images/real/{rel}",
                }
            )
        return items, True

    demo_paths = ensure_demo_gallery(DEMO_GALLERY_DIR)
    items = []
    for idx, p in enumerate(demo_paths):
        label = parse_label_from_name(p)
        rel = p.relative_to(DEMO_GALLERY_DIR).as_posix()
        items.append(
            {
                "id": idx,
                "filename": p.name,
                "rel_path": rel,
                "abs_path": str(p),
                "class_name": label,
                "url": f"/gallery-images/demo/{rel}",
            }
        )
    return items, False


def _opencv_visual_embedding(rgb_224: np.ndarray, mkey: str = "M3") -> np.ndarray:
    """
    Fast, genuine OpenCV visual feature extractor used as fallback when TF weights are absent.
    Combines:
      - LAB color histograms (captures Yogyakarta soga/indigo/ivory palette)
      - Multi-scale, multi-orientation Gabor texture energies (captures cecek nitik microstructure)
      - Rotation-invariant radial FFT power spectrum (captures geometric symmetry)
    Outputs a deterministic L2-normalized vector matching the selected model's dimension.
    """
    lab = cv2.cvtColor(rgb_224, cv2.COLOR_RGB2LAB)
    color_feats = []
    for ch_idx, bins in [(0, 24), (1, 20), (2, 20)]:
        h = cv2.calcHist([lab], [ch_idx], None, [bins], [0, 256]).flatten()
        h = h / (h.sum() + 1e-8)
        color_feats.append(h)

    gray = cv2.cvtColor(rgb_224, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gray_small = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)

    # Fast multi-orientation Gabor filter bank (pooled across orientations for rotation invariance)
    gabor_feats = []
    for lam in (4.0, 9.0):
        ori_means, ori_stds = [], []
        for theta in (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
            kern = cv2.getGaborKernel((9, 9), sigma=lam * 0.45, theta=theta, lambd=lam, gamma=0.5, psi=0)
            resp = cv2.filter2D(gray_small, cv2.CV_32F, kern)
            ori_means.append(float(np.mean(np.abs(resp))))
            ori_stds.append(float(np.std(resp)))
        gabor_feats.extend([
            float(np.mean(ori_means)),
            float(np.std(ori_means)),
            float(np.max(ori_means)),
            float(np.min(ori_means)),
            float(np.mean(ori_stds)),
            float(np.max(ori_stds)),
        ])

    # Radial FFT spectrum (inherently rotation-invariant)
    fft = np.fft.fftshift(np.abs(np.fft.fft2(gray_small - gray_small.mean())))
    log_fft = np.log1p(fft)
    cy, cx = 32, 32
    yy, xx = np.ogrid[:64, :64]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2).astype(np.int32)
    radial = np.zeros(16, dtype=np.float32)
    for r in range(16):
        mask = (rr >= r * 2) & (rr < (r + 1) * 2)
        if mask.any():
            radial[r] = float(log_fft[mask].mean())
    radial = radial / (np.linalg.norm(radial) + 1e-8)

    # Sobel gradient magnitude histogram
    gx = cv2.Sobel(gray_small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_small, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    mag_hist, _ = np.histogram(mag, bins=16, range=(0.0, 2.0))
    mag_hist = mag_hist.astype(np.float32) / (mag_hist.sum() + 1e-8)

    # Weight texture & structure strongly (Nitik motifs share similar palettes)
    raw = np.concatenate([
        np.concatenate(color_feats) * 0.7,
        np.array(gabor_feats, dtype=np.float32) * 1.6,
        radial * 1.8,
        mag_hist * 1.2,
    ]).astype(np.float32)

    target_dim = MODELS_META[mkey]["embedding_dim"]
    if len(raw) < target_dim:
        rng = np.random.default_rng(seed=42 + target_dim)
        proj = rng.standard_normal((len(raw), target_dim)).astype(np.float32) / np.sqrt(len(raw))
        vec = raw @ proj
    else:
        vec = raw[:target_dim]

    return l2_normalize(vec)


@dataclass
class LoadedModelEntry:
    mkey: str
    skey: str
    mode: str  # "tensorflow" | "demo"
    weights_path: str | None
    extractor: Any | None
    gallery_features: np.ndarray  # shape (N_gallery, D), L2-normalized


class CBIRRetrievalEngine:
    """Manages gallery metadata, model extractors, feature indices, and Cosine Similarity search."""

    def __init__(self) -> None:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        self.gallery: list[dict[str, Any]] = []
        self.is_real_dataset: bool = False
        self.class_names: list[str] = []
        self._cache: dict[tuple[str, str], LoadedModelEntry] = {}
        self.reload_gallery()

    def reload_gallery(self) -> None:
        self.gallery, self.is_real_dataset = discover_gallery_images()
        self.class_names = sorted({item["class_name"] for item in self.gallery})
        self._cache.clear()

    def _find_weights_file(self, skey: str, mkey: str) -> Path | None:
        """Look for Colab-exported weights like bobot_random_s42_S2_M3.weights.h5."""
        if not MODELS_DIR.exists():
            return None
        patterns = [
            f"*_{skey}_{mkey}.weights.h5",
            f"*{skey}_{mkey}*.h5",
            f"*{mkey}_{skey}*.h5",
            f"*{mkey}*.weights.h5",
        ]
        for pat in patterns:
            matches = sorted(MODELS_DIR.glob(pat))
            if matches:
                return matches[0]
        return None

    def available_weights(self) -> list[str]:
        if not MODELS_DIR.exists():
            return []
        return sorted(p.name for p in MODELS_DIR.glob("*.h5"))

    def get_status(self) -> dict[str, Any]:
        weights = self.available_weights()
        can_use_tf = TF_AVAILABLE and len(weights) > 0
        return {
            "tensorflow_installed": TF_AVAILABLE,
            "engine_mode": "tensorflow" if can_use_tf else "demo",
            "dataset_mode": "real" if self.is_real_dataset else "demo",
            "gallery_count": len(self.gallery),
            "class_count": len(self.class_names),
            "weights_found": weights,
            "data_dir": str(DATA_DIR),
            "models_dir": str(MODELS_DIR),
        }

    def _get_or_build_entry(self, skey: str, mkey: str) -> LoadedModelEntry:
        key = (skey, mkey)
        if key in self._cache:
            return self._cache[key]

        use_clahe = SCENARIOS_META[skey]["use_clahe"]
        weights_file = self._find_weights_file(skey, mkey)

        if TF_AVAILABLE and weights_file is not None:
            extractor = load_embedding_extractor(mkey, str(weights_file))
            index_file = INDEX_DIR / f"index_{skey}_{mkey}_{'real' if self.is_real_dataset else 'demo'}.npz"

            if index_file.exists():
                z = np.load(index_file)
                feats = z["Fg"].astype(np.float32)
                if feats.shape[0] == len(self.gallery):
                    entry = LoadedModelEntry(
                        mkey=mkey,
                        skey=skey,
                        mode="tensorflow",
                        weights_path=str(weights_file),
                        extractor=extractor,
                        gallery_features=feats,
                    )
                    self._cache[key] = entry
                    return entry

            # Extract gallery embeddings on the fly and cache to disk
            imgs = np.stack(
                [preprocess_rgb(load_rgb_file(it["abs_path"]), use_clahe=use_clahe) for it in self.gallery]
            )
            imgs_f = imgs.astype(np.float32) / 255.0
            raw_feats = extractor.predict(imgs_f, batch_size=32, verbose=0)
            feats = l2_normalize(raw_feats)
            np.savez_compressed(index_file, Fg=feats)
            entry = LoadedModelEntry(
                mkey=mkey,
                skey=skey,
                mode="tensorflow",
                weights_path=str(weights_file),
                extractor=extractor,
                gallery_features=feats,
            )
            self._cache[key] = entry
            return entry

        # Fallback Demo Mode: OpenCV Multi-Scale Descriptor
        feats = np.stack(
            [
                _opencv_visual_embedding(
                    preprocess_rgb(load_rgb_file(it["abs_path"]), use_clahe=use_clahe),
                    mkey=mkey,
                )
                for it in self.gallery
            ]
        )
        entry = LoadedModelEntry(
            mkey=mkey,
            skey=skey,
            mode="demo",
            weights_path=None,
            extractor=None,
            gallery_features=feats,
        )
        self._cache[key] = entry
        return entry

    def _extract_single(self, entry: LoadedModelEntry, rgb_224: np.ndarray) -> np.ndarray:
        if entry.mode == "tensorflow" and entry.extractor is not None:
            x = (rgb_224.astype(np.float32) / 255.0)[None, ...]
            raw = entry.extractor(x, training=False).numpy()[0]
            return l2_normalize(raw)
        return _opencv_visual_embedding(rgb_224, mkey=entry.mkey)

    def search_from_rgb(
        self,
        rgb: np.ndarray,
        mkey: str = "M3",
        skey: str = "S2",
        top_k: int = 10,
        transform: str = "asli",
        query_class: str | None = None,
        exclude_gallery_id: int | None = None,
    ) -> dict[str, Any]:
        if mkey not in MODELS_META:
            raise ValueError(f"Model tidak valid: {mkey}")
        if skey not in SCENARIOS_META:
            raise ValueError(f"Skenario tidak valid: {skey}")

        entry = self._get_or_build_entry(skey, mkey)
        use_clahe = SCENARIOS_META[skey]["use_clahe"]

        # Preview before/after CLAHE
        rgb_resized_orig = preprocess_rgb(rgb, use_clahe=False, img_size=IMG_SIZE)
        rgb_resized_clahe = preprocess_rgb(rgb, use_clahe=True, img_size=IMG_SIZE)

        query_input = rgb_resized_clahe if use_clahe else rgb_resized_orig
        query_transformed = apply_query_transform(query_input, transform)

        t0 = time.perf_counter()
        fq = self._extract_single(entry, query_transformed)
        scores = entry.gallery_features @ fq  # Cosine Similarity on L2-normalized vectors
        order = np.argsort(-scores)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        results = []
        for gi in order:
            gi_int = int(gi)
            if exclude_gallery_id is not None and self.gallery[gi_int]["id"] == exclude_gallery_id:
                continue
            item = self.gallery[gi_int]
            sim = float(np.clip(scores[gi_int], -1.0, 1.0))
            is_match = (item["class_name"] == query_class) if query_class else None
            results.append(
                {
                    "rank": len(results) + 1,
                    "id": item["id"],
                    "filename": item["filename"],
                    "class_name": item["class_name"],
                    "image_url": item["url"],
                    "similarity": round(sim, 4),
                    "similarity_pct": round(max(0.0, sim) * 100.0, 2),
                    "is_match": is_match,
                }
            )
            if len(results) >= top_k:
                break

        predicted_class = results[0]["class_name"] if results else None
        precision_at_k = None
        if query_class and results:
            matches = sum(1 for r in results if r["is_match"])
            precision_at_k = round(matches / len(results) * 100.0, 2)

        return {
            "engine_mode": entry.mode,
            "dataset_mode": "real" if self.is_real_dataset else "demo",
            "model": MODELS_META[mkey],
            "scenario": SCENARIOS_META[skey],
            "transform": transform,
            "top_k": len(results),
            "query_time_ms": round(elapsed_ms, 2),
            "predicted_class": predicted_class,
            "query_class": query_class,
            "precision_at_k": precision_at_k,
            "previews": {
                "original": rgb_to_data_url(rgb_resized_orig),
                "clahe": rgb_to_data_url(rgb_resized_clahe),
                "processed": rgb_to_data_url(query_transformed),
            },
            "results": results,
        }

    def search_from_bytes(
        self,
        image_bytes: bytes,
        mkey: str = "M3",
        skey: str = "S2",
        top_k: int = 10,
        transform: str = "asli",
    ) -> dict[str, Any]:
        rgb = decode_image_bytes(image_bytes)
        return self.search_from_rgb(rgb, mkey=mkey, skey=skey, top_k=top_k, transform=transform)

    def search_from_gallery_id(
        self,
        gallery_id: int,
        mkey: str = "M3",
        skey: str = "S2",
        top_k: int = 10,
        transform: str = "asli",
    ) -> dict[str, Any]:
        item = next((it for it in self.gallery if it["id"] == gallery_id), None)
        if item is None:
            raise ValueError(f"Citra galeri ID {gallery_id} tidak ditemukan.")
        rgb = load_rgb_file(item["abs_path"])
        return self.search_from_rgb(
            rgb,
            mkey=mkey,
            skey=skey,
            top_k=top_k,
            transform=transform,
            query_class=item["class_name"],
            exclude_gallery_id=gallery_id,
        )
