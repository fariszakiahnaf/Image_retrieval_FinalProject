"""Image preprocessing, CLAHE enhancement, and geometric query transformations."""
from __future__ import annotations

import base64
import cv2
import numpy as np

from ..config import IMG_SIZE


def decode_image_bytes(image_bytes: bytes) -> np.ndarray:
    """Decode raw uploaded image bytes to an RGB uint8 numpy array."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("File gambar tidak valid atau format tidak didukung.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_rgb_file(path: str) -> np.ndarray:
    """Load an image file from disk as RGB uint8."""
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Gagal membaca gambar: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def apply_clahe_rgb(rgb: np.ndarray, clip_limit: float = 2.0, tile_size: int = 8) -> np.ndarray:
    """Apply CLAHE on the L-channel of LAB color space (Subbab 3.3)."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    l_enh = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge([l_enh, a_ch, b_ch]), cv2.COLOR_LAB2RGB)


def preprocess_rgb(rgb: np.ndarray, use_clahe: bool = False, img_size: int = IMG_SIZE) -> np.ndarray:
    """Optionally apply CLAHE and bicubic-resize to (img_size, img_size, 3)."""
    im = apply_clahe_rgb(rgb) if use_clahe else rgb
    return cv2.resize(im, (img_size, img_size), interpolation=cv2.INTER_CUBIC)


def apply_query_transform(rgb_224: np.ndarray, kind: str) -> np.ndarray:
    """
    Apply geometric robustness transformations matching Langkah 10 (Tabel 5):
    asli | rot90 | rot180 | skala0.85 | skala1.25
    """
    if kind == "asli" or not kind:
        return rgb_224
    if kind == "rot90":
        return np.ascontiguousarray(np.rot90(rgb_224, 1))
    if kind == "rot180":
        return np.ascontiguousarray(np.rot90(rgb_224, 2))
    if kind.startswith("skala"):
        scale = float(kind.replace("skala", ""))
        h, w = rgb_224.shape[:2]
        n = int(round(h * scale))
        resized = cv2.resize(rgb_224, (n, n), interpolation=cv2.INTER_CUBIC)
        if scale >= 1.0:
            offset = (n - h) // 2
            return resized[offset : offset + h, offset : offset + w]
        pad = h - n
        return cv2.copyMakeBorder(
            resized,
            pad // 2,
            pad - pad // 2,
            pad // 2,
            pad - pad // 2,
            cv2.BORDER_REFLECT,
        )
    raise ValueError(f"Transformasi tidak dikenal: {kind}")


def rgb_to_data_url(rgb: np.ndarray, quality: int = 88) -> str:
    """Encode an RGB uint8 numpy image as a JPEG data URL for browser preview."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Gagal mengenkode gambar preview.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """L2-normalize 1D or 2D feature vector(s) for Cosine Similarity."""
    if vec.ndim == 1:
        norm = np.linalg.norm(vec) + 1e-12
        return (vec / norm).astype(np.float32)
    norms = np.linalg.norm(vec, axis=1, keepdims=True) + 1e-12
    return (vec / norms).astype(np.float32)
