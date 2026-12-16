"""
Pra-hitung skor kemiripan CBIR SUNGGUHAN dengan bobot hasil training Colab.

Untuk setiap konfigurasi (Skenario x Model) dan setiap transformasi kueri
(asli, rot90, rot180, skala0.85, skala1.25):
  - embedding galeri  = citra asli (CLAHE untuk S3), dinormalisasi L2
  - embedding kueri   = citra galeri yang ditransformasi, dinormalisasi L2
  - skor              = cosine similarity, disimpan Top-30 per kueri (tanpa dirinya sendiri)

Hasil: index_store/precomputed_cbir.json (dibaca streamlit_app.py, tanpa TensorFlow di server).

Cara pakai (dari folder root repo, butuh tensorflow):
    python -m backend.scripts.precompute_scores --weights "D:/path/ke/folder/bobot"
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

import argparse

_ap = argparse.ArgumentParser(description="Pra-hitung skor CBIR dari bobot Colab.")
_ap.add_argument("--weights", required=True, help="Folder berisi bobot_random_s42_*.weights.h5")
_ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "index_store" / "precomputed_cbir.json"))
_args = _ap.parse_args()
APP = Path(__file__).resolve().parents[2]
WEIGHTS = Path(_args.weights)
OUT = Path(_args.out)
sys.path.insert(0, str(APP))

from backend.config import DATA_DIR, MODELS_META, SCENARIOS_META, TRANSFORMS_META  # noqa: E402
from backend.models.architectures import load_embedding_extractor  # noqa: E402
from backend.services.preprocessing import apply_query_transform, load_rgb_file, preprocess_rgb  # noqa: E402
from backend.services.retrieval_engine import discover_gallery_images  # noqa: E402

TOPK = 30
items, is_real = discover_gallery_images()
assert is_real, "data/batik_nitik_960 kosong"
files = [it["filename"] for it in items]
labels = np.array([it["class_name"] for it in items])
print(f"Galeri: {len(items)} citra, {len(set(labels))} kelas")


def weight_file(skey, mkey):
    for pat in (f"bobot_random_s42_{skey}_{mkey}_v2.weights.h5", f"bobot_random_s42_{skey}_{mkey}.weights.h5"):
        p = WEIGHTS / pat
        if p.exists():
            return p
    return None


def embed(ext, imgs):
    x = np.stack(imgs).astype(np.float32) / 255.0
    f = ext.predict(x, batch_size=32, verbose=0)
    return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-12)


def map_score(sims, ytrue):
    order = np.argsort(-sims, axis=1)
    rel = (labels[order] == ytrue[:, None]).astype(np.float32)
    prec = np.cumsum(rel, 1) / np.arange(1, rel.shape[1] + 1)
    return float(((prec * rel).sum(1) / np.maximum(rel.sum(1), 1)).mean() * 100)


out = {"files": files, "topk": TOPK, "configs": {}}
for skey in SCENARIOS_META:
    clahe = SCENARIOS_META[skey]["use_clahe"]
    base = [preprocess_rgb(load_rgb_file(it["abs_path"]), use_clahe=clahe) for it in items]
    for mkey in MODELS_META:
        wf = weight_file(skey, mkey)
        if wf is None:
            print(f"[LEWAT] {skey}-{mkey}: bobot tidak ada")
            continue
        import tensorflow as tf  # noqa: F401
        from tensorflow import keras
        keras.backend.clear_session()
        ext = load_embedding_extractor(mkey, str(wf))
        G = embed(ext, base)
        # waktu inferensi 1 kueri (rata-rata 20x, CPU)
        x1 = (base[0].astype(np.float32) / 255.0)[None]
        ext(x1, training=False)
        t0 = time.perf_counter()
        for _ in range(20):
            q = ext(x1, training=False).numpy()
            q = q / np.linalg.norm(q)
            np.argsort(-(G @ q[0]))
        q_ms = (time.perf_counter() - t0) / 20 * 1000
        cfg = {"weights": wf.name, "query_ms": round(q_ms, 2), "transforms": {}}
        for t in TRANSFORMS_META:
            Q = G if t == "asli" else embed(ext, [apply_query_transform(b, t) for b in base])
            S = Q @ G.T
            np.fill_diagonal(S, -np.inf)  # kueri tidak dibandingkan dengan dirinya sendiri
            order = np.argsort(-S, axis=1)[:, :TOPK]
            sc = np.take_along_axis(S, order, 1)
            S_eval = S[:, :]
            mp = map_score(np.where(np.isinf(S_eval), -9, S_eval), labels)
            cfg["transforms"][t] = {
                "idx": order.astype(int).tolist(),
                "sim": np.round(sc, 4).tolist(),
                "map": round(mp, 2),
            }
            print(f"[OK] {skey}-{mkey} {t:10s} mAP(galeri)={mp:6.2f}")
        cfg["map_asli"] = cfg["transforms"]["asli"]["map"]
        out["configs"][f"{skey}_{mkey}"] = cfg
        del ext

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
print("Tersimpan:", OUT, f"{OUT.stat().st_size/1e6:.2f} MB")
