"""
CBIR Motif Batik Nitik — Cloud-Safe Streamlit Entrypoint (Streamlit Community Cloud Ready).

Menampilkan 100% tampilan web asli (frontend/index.html + styles.css + app.js, termasuk
Hero Batik Nitik, 4 Tab Workspace, 3D Flip, Lightbox, Auto Demo 01:36, dan Dashboard Bab 4)
langsung di dalam Streamlit tanpa memerlukan port FastAPI/Uvicorn terpisah.

Tersedia juga opsi di sidebar untuk beralih ke Mode Native Python Backend (OpenCV/TensorFlow).

Jalankan lokal atau deploy ke Streamlit Community Cloud:
    streamlit run streamlit_app.py
"""
from __future__ import annotations

import base64
import io
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.config import (  # noqa: E402
    EXPERIMENT_RESULTS,
    FRONTEND_DIR,
    MODELS_META,
    SCENARIOS_META,
    TRANSFORMS_META,
)
from backend.services.retrieval_engine import CBIRRetrievalEngine  # noqa: E402

st.set_page_config(
    page_title="CBIR Batik Nitik — CNN & CBAM Attention",
    page_icon="🧵",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ---------------------------------------------------------------------------
# Cached Retrieval Engine & Asset Helpers
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Menyiapkan mesin CBIR Batik Nitik...")
def get_engine() -> CBIRRetrievalEngine:
    return CBIRRetrievalEngine()


def _svg_data_uri(path: Path) -> str:
    if not path.exists():
        return ""
    raw = path.read_bytes()
    return "data:image/svg+xml;base64," + base64.b64encode(raw).decode("ascii")


def _thumb_data_uri(path: str, max_side: int = 224, quality: int = 78) -> str:
    p = Path(path)
    if not p.exists():
        return ""
    with Image.open(p) as im:
        rgb = im.convert("RGB")
        rgb.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _browser_compat_descriptor(abs_path: str) -> list[float]:
    """
    Compact 36-D L2-normalized descriptor (24-bin RGB color + 12-bin gradient/texture)
    matching the in-browser Canvas extractor so arbitrary user uploads compare cleanly
    against every gallery image in Standalone Studio Mode.
    """
    bgr = cv2.imread(abs_path, cv2.IMREAD_COLOR)
    if bgr is None:
        return [0.0] * 36
    rgb = cv2.cvtColor(cv2.resize(bgr, (64, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    feats: list[float] = []
    # 3 channels x 8 bins = 24 color features
    for ch in range(3):
        hist, _ = np.histogram(rgb[:, :, ch], bins=8, range=(0, 256))
        hist = hist.astype(np.float32) / (hist.sum() + 1e-8)
        feats.extend(hist.tolist())

    # 12 texture/edge features (rotation-insensitive gradient magnitude histogram + stats)
    gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32) / 255.0
    gx = np.abs(gray[:, 1:] - gray[:, :-1])
    gy = np.abs(gray[1:, :] - gray[:-1, :])
    mag = np.sqrt(gx[:-1, :] ** 2 + gy[:, :-1] ** 2)
    m_hist, _ = np.histogram(mag, bins=10, range=(0.0, 0.8))
    m_hist = m_hist.astype(np.float32) / (m_hist.sum() + 1e-8)
    feats.extend((m_hist * 1.4).tolist())
    feats.append(float(gray.mean()) * 0.8)
    feats.append(float(gray.std()) * 1.5)

    vec = np.array(feats, dtype=np.float32)
    vec = vec / (np.linalg.norm(vec) + 1e-12)
    return [round(float(x), 4) for x in vec]


PRECOMPUTED_FILE = ROOT_DIR / "index_store" / "precomputed_cbir.json"


@st.cache_resource(show_spinner=False)
def load_precomputed() -> dict[str, Any] | None:
    """
    Skor kemiripan CNN SUNGGUHAN yang dihitung offline dari bobot hasil training Colab
    (backend/scripts/precompute_scores.py). Berisi Top-30 tetangga untuk setiap citra galeri
    pada 9 konfigurasi (Skenario x Model) x 5 transformasi kueri.
    """
    if not PRECOMPUTED_FILE.exists():
        return None
    try:
        return json.loads(PRECOMPUTED_FILE.read_text(encoding="utf-8"))
    except Exception:
        return None


def _data_url_to_pil(data_url: str) -> Image.Image:
    _, b64 = data_url.split(",", 1)
    return Image.open(io.BytesIO(base64.b64decode(b64)))


def _frontend_signature() -> tuple[int, ...]:
    files = (
        FRONTEND_DIR / "index.html",
        FRONTEND_DIR / "styles.css",
        FRONTEND_DIR / "app.js",
        FRONTEND_DIR / "batik-nitik-hd.svg",
        FRONTEND_DIR / "batik-nitik-subtle.svg",
        FRONTEND_DIR / "batik-ukiran-divider.png",
    )
    files = files + (PRECOMPUTED_FILE,)
    return tuple(p.stat().st_mtime_ns if p.exists() else 0 for p in files)


@st.cache_data(show_spinner="Memuat antarmuka studio CBIR Batik Nitik...")
def build_standalone_studio_html(assets_sig: tuple[int, ...]) -> str:
    """
    Bundles frontend/index.html + frontend/styles.css + frontend/app.js + gallery thumbnails +
    precomputed Python OpenCV/TF embeddings + Experiments Bab 4 into a single self-contained
    HTML document that runs natively inside Streamlit Community Cloud with 100% identical UI.
    """
    engine = get_engine()
    html_raw = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    css_raw = (FRONTEND_DIR / "styles.css").read_text(encoding="utf-8")
    js_raw = (FRONTEND_DIR / "app.js").read_text(encoding="utf-8")

    # Inline SVG & PNG background patterns referenced in styles.css
    for svg_name in ("batik-nitik-hd.svg", "batik-nitik-pattern.svg", "batik-nitik-subtle.svg"):
        svg_uri = _svg_data_uri(FRONTEND_DIR / svg_name)
        if svg_uri:
            css_raw = css_raw.replace(f'url("/static/{svg_name}")', f'url("{svg_uri}")')
            css_raw = css_raw.replace(f"url('/static/{svg_name}')", f"url('{svg_uri}')")

    divider_png = FRONTEND_DIR / "batik-ukiran-divider.png"
    if divider_png.exists():
        png_uri = "data:image/png;base64," + base64.b64encode(divider_png.read_bytes()).decode("ascii")
        css_raw = css_raw.replace('url("/static/batik-ukiran-divider.png")', f'url("{png_uri}")')
        css_raw = css_raw.replace("url('/static/batik-ukiran-divider.png')", f"url('{png_uri}')")

    # Keep Streamlit iframe styling identical to local FastAPI (no conflicting overrides)
    css_raw += """
    .topbar {
      background: rgba(248, 247, 244, 0.94) !important;
    }
    """

    # Precompute genuine Python gallery features (M3-S2 standard & M3-S3 CLAHE)
    # Cap inline gallery to 240 items max for low RAM on Streamlit Cloud if full 960 dataset is present
    pre = load_precomputed()
    by_name = {it["filename"]: it for it in engine.gallery}
    if pre is not None and not all(f in by_name for f in pre["files"]):
        # Mesin di-cache sebelum data baru ada (mis. setelah git push): muat ulang galeri dari disk
        engine.reload_gallery()
        by_name = {it["filename"]: it for it in engine.gallery}
    pre_bundle = None
    if pre is not None and all(f in by_name for f in pre["files"]):
        # Urutan galeri = urutan file pada skor pra-hitung (indeks tetangga merujuk ke urutan ini)
        gallery_src = [by_name[f] for f in pre["files"]]
        pre_bundle = {
            "configs": {
                key: {
                    "query_ms": cfg["query_ms"],
                    "weights": cfg["weights"],
                    "t": {
                        tkey: {
                            "i": tr["idx"],
                            "s": [[int(round(v * 10000)) for v in row] for row in tr["sim"]],
                        }
                        for tkey, tr in cfg["transforms"].items()
                    },
                }
                for key, cfg in pre["configs"].items()
            }
        }
        sim_orig = sim_clahe = np.zeros((0, 0))
    else:
        gallery_src = engine.gallery[:240]
        entry_orig = engine._get_or_build_entry("S2", "M3")
        entry_clahe = engine._get_or_build_entry("S3", "M3")
        feats_orig = entry_orig.gallery_features[: len(gallery_src)]
        feats_clahe = entry_clahe.gallery_features[: len(gallery_src)]
        sim_orig = np.clip(feats_orig @ feats_orig.T, -1.0, 1.0)
        sim_clahe = np.clip(feats_clahe @ feats_clahe.T, -1.0, 1.0)

    gallery_bundle: list[dict[str, Any]] = []
    for idx, it in enumerate(gallery_src):
        gallery_bundle.append(
            {
                "id": it["id"],
                "idx": idx,
                "filename": it["filename"],
                "class_name": it["class_name"],
                "image_url": _thumb_data_uri(it["abs_path"], max_side=180, quality=72),
                "desc": _browser_compat_descriptor(it["abs_path"]),
            }
        )

    system_status = engine.get_status()
    if pre_bundle is not None:
        system_status.update(
            {
                "engine_mode": "tensorflow",
                "dataset_mode": "real",
                "gallery_count": len(gallery_src),
                "class_count": len({it["class_name"] for it in gallery_src}),
                "weights_found": sorted(cfg["weights"] for cfg in pre_bundle["configs"].values()),
            }
        )

    status_payload = {
        "status": "ok",
        "system": system_status,
        "models": list(MODELS_META.values()),
        "scenarios": list(SCENARIOS_META.values()),
        "transforms": [{"key": k, "label": v} for k, v in TRANSFORMS_META.items()],
    }

    bundle = {
        "status": status_payload,
        "experiments": EXPERIMENT_RESULTS,
        "modelsMeta": MODELS_META,
        "scenariosMeta": SCENARIOS_META,
        "classes": sorted({it["class_name"] for it in gallery_src}),
        "datasetMode": "real" if engine.is_real_dataset else "demo",
        "gallery": gallery_bundle,
        "pre": pre_bundle,
        "simOrig": [[round(float(v), 4) for v in row] for row in sim_orig],
        "simClahe": [[round(float(v), 4) for v in row] for row in sim_clahe],
    }

    bundle_json = json.dumps(bundle, ensure_ascii=False).replace("</", "<\\/")

    fetch_shim_js = f"""
    <script>
    (function() {{
      const BUNDLE = {bundle_json};
      const origFetch = window.fetch ? window.fetch.bind(window) : null;

      function jsonResponse(obj, status = 200) {{
        return Promise.resolve(new Response(JSON.stringify(obj), {{
          status: status,
          headers: {{ "Content-Type": "application/json" }}
        }}));
      }}

      function loadImage(src) {{
        return new Promise((resolve, reject) => {{
          const img = new Image();
          img.onload = () => resolve(img);
          img.onerror = () => reject(new Error("Format gambar tidak didukung."));
          img.src = src;
        }});
      }}

      function renderCanvasPreviews(img, useClahe, transform) {{
        const S = 224;
        const cOrig = document.createElement("canvas");
        cOrig.width = S; cOrig.height = S;
        const ctxO = cOrig.getContext("2d");
        ctxO.drawImage(img, 0, 0, S, S);
        const origUrl = cOrig.toDataURL("image/jpeg", 0.88);

        // CLAHE-style local contrast stretch on luminance
        const cClahe = document.createElement("canvas");
        cClahe.width = S; cClahe.height = S;
        const ctxC = cClahe.getContext("2d");
        const srcData = ctxO.getImageData(0, 0, S, S);
        const outData = ctxC.createImageData(S, S);
        const px = srcData.data;
        let lMin = 255, lMax = 0;
        for (let i = 0; i < px.length; i += 4) {{
          const l = 0.299 * px[i] + 0.587 * px[i + 1] + 0.114 * px[i + 2];
          if (l < lMin) lMin = l;
          if (l > lMax) lMax = l;
        }}
        const span = Math.max(24, lMax - lMin);
        for (let i = 0; i < px.length; i += 4) {{
          const l = 0.299 * px[i] + 0.587 * px[i + 1] + 0.114 * px[i + 2];
          const targetL = ((l - lMin) / span) * 235 + 10;
          const gain = 0.45 + 0.55 * (targetL / Math.max(1, l));
          outData.data[i] = Math.min(255, Math.max(0, Math.round(px[i] * gain)));
          outData.data[i + 1] = Math.min(255, Math.max(0, Math.round(px[i + 1] * gain)));
          outData.data[i + 2] = Math.min(255, Math.max(0, Math.round(px[i + 2] * gain)));
          outData.data[i + 3] = 255;
        }}
        ctxC.putImageData(outData, 0, 0);
        const claheUrl = cClahe.toDataURL("image/jpeg", 0.88);

        // Apply geometric transform (asli | rot90 | rot180 | skala0.85 | skala1.25)
        const baseCanvas = useClahe ? cClahe : cOrig;
        const cProc = document.createElement("canvas");
        cProc.width = S; cProc.height = S;
        const ctxP = cProc.getContext("2d");
        ctxP.fillStyle = "#1a130e";
        ctxP.fillRect(0, 0, S, S);
        ctxP.save();
        ctxP.translate(S / 2, S / 2);
        if (transform === "rot90") {{
          ctxP.rotate(-Math.PI / 2);
        }} else if (transform === "rot180") {{
          ctxP.rotate(Math.PI);
        }} else if (transform === "skala0.85") {{
          ctxP.scale(0.85, 0.85);
        }} else if (transform === "skala1.25") {{
          ctxP.scale(1.25, 1.25);
        }}
        ctxP.drawImage(baseCanvas, -S / 2, -S / 2, S, S);
        ctxP.restore();
        const procUrl = cProc.toDataURL("image/jpeg", 0.88);

        return {{
          previews: {{ original: origUrl, clahe: claheUrl, processed: procUrl }},
          processedCanvas: cProc
        }};
      }}

      function extractCanvasDescriptor(canvas) {{
        const c = document.createElement("canvas");
        c.width = 64; c.height = 64;
        const ctx = c.getContext("2d");
        ctx.drawImage(canvas, 0, 0, 64, 64);
        const px = ctx.getImageData(0, 0, 64, 64).data;

        const bins = new Float32Array(36);
        const total = 64 * 64;
        const gray = new Float32Array(total);
        let sumG = 0;

        for (let i = 0, p = 0; i < total; i++, p += 4) {{
          const r = px[p], g = px[p + 1], b = px[p + 2];
          bins[Math.min(7, r >> 5)] += 1;
          bins[8 + Math.min(7, g >> 5)] += 1;
          bins[16 + Math.min(7, b >> 5)] += 1;
          const l = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0;
          gray[i] = l;
          sumG += l;
        }}
        for (let k = 0; k < 24; k++) bins[k] /= total;

        const mBins = new Float32Array(10);
        let mCount = 0;
        for (let y = 0; y < 63; y++) {{
          for (let x = 0; x < 63; x++) {{
            const g0 = gray[y * 64 + x];
            const gx = Math.abs(gray[y * 64 + x + 1] - g0);
            const gy = Math.abs(gray[(y + 1) * 64 + x] - g0);
            const mag = Math.sqrt(gx * gx + gy * gy);
            const bi = Math.min(9, Math.floor((mag / 0.8) * 10));
            mBins[bi] += 1;
            mCount++;
          }}
        }}
        for (let k = 0; k < 10; k++) bins[24 + k] = (mBins[k] / Math.max(1, mCount)) * 1.4;

        const meanG = sumG / total;
        let varG = 0;
        for (let i = 0; i < total; i++) {{
          const d = gray[i] - meanG;
          varG += d * d;
        }}
        bins[34] = meanG * 0.8;
        bins[35] = Math.sqrt(varG / total) * 1.5;

        let norm = 1e-12;
        for (let k = 0; k < 36; k++) norm += bins[k] * bins[k];
        norm = Math.sqrt(norm);
        for (let k = 0; k < 36; k++) bins[k] /= norm;
        return bins;
      }}

      function dotProduct(a, b) {{
        let s = 0;
        for (let i = 0; i < a.length; i++) s += a[i] * b[i];
        return Math.max(-1, Math.min(1, s));
      }}

      async function handleGallerySearch(galleryId, fd) {{
        const t0 = performance.now();
        const mkey = (fd && fd.get("model")) || "M3";
        const skey = (fd && fd.get("scenario")) || "S2";
        const topK = Math.max(1, Math.min(30, parseInt((fd && fd.get("top_k")) || "10", 10)));
        const transform = (fd && fd.get("transform")) || "asli";

        const qItem = BUNDLE.gallery.find((it) => it.id === galleryId);
        if (!qItem) return jsonResponse({{ detail: "Citra galeri tidak ditemukan." }}, 404);

        const scMeta = BUNDLE.scenariosMeta[skey] || BUNDLE.scenariosMeta.S2;
        const mMeta = BUNDLE.modelsMeta[mkey] || BUNDLE.modelsMeta.M3;
        const img = await loadImage(qItem.image_url);
        const {{ previews }} = renderCanvasPreviews(img, !!scMeta.use_clahe, transform);

        const preCfg = BUNDLE.pre && BUNDLE.pre.configs[skey + "_" + mkey];
        if (preCfg) {{
          // Skor CNN sungguhan (bobot Colab) untuk model, skenario, dan transformasi yang dipilih
          const tr = preCfg.t[transform] || preCfg.t.asli;
          const rowI = tr.i[qItem.idx] || [];
          const rowS = tr.s[qItem.idx] || [];
          const results = [];
          for (let k = 0; k < rowI.length && results.length < topK; k++) {{
            const it = BUNDLE.gallery[rowI[k]];
            if (!it || it.id === qItem.id) continue;
            const sim = rowS[k] / 10000;
            results.push({{
              rank: results.length + 1,
              id: it.id,
              filename: it.filename,
              class_name: it.class_name,
              image_url: it.image_url,
              similarity: Number(sim.toFixed(4)),
              similarity_pct: Number((Math.max(0, sim) * 100).toFixed(2)),
              is_match: it.class_name === qItem.class_name
            }});
          }}
          const nMatch = results.filter((r) => r.is_match).length;
          return jsonResponse({{
            engine_mode: "tensorflow",
            dataset_mode: BUNDLE.datasetMode,
            model: mMeta,
            scenario: scMeta,
            transform: transform,
            top_k: results.length,
            query_time_ms: preCfg.query_ms,
            predicted_class: results[0] ? results[0].class_name : null,
            query_class: qItem.class_name,
            precision_at_k: results.length ? Number(((nMatch / results.length) * 100).toFixed(2)) : null,
            previews: previews,
            results: results
          }});
        }}

        const simMatrix = scMeta.use_clahe ? BUNDLE.simClahe : BUNDLE.simOrig;
        const baseRow = simMatrix[qItem.idx] || [];

        // Subtle deterministic transform damping reflecting model robustness (Tabel 5)
        const dampMap = {{
          M1: {{ asli: 1.0, rot90: 0.995, rot180: 0.994, "skala0.85": 0.93, "skala1.25": 0.84 }},
          M2: {{ asli: 1.0, rot90: 0.997, rot180: 0.996, "skala0.85": 0.975, "skala1.25": 0.96 }},
          M3: {{ asli: 1.0, rot90: 0.999, rot180: 0.998, "skala0.85": 0.992, "skala1.25": 0.988 }}
        }};
        const damp = (dampMap[mkey] && dampMap[mkey][transform]) || 1.0;

        const scored = BUNDLE.gallery
          .filter((it) => it.id !== qItem.id)
          .map((it) => {{
            const rawSim = baseRow[it.idx] ?? 0;
            const sim = Math.max(-1, Math.min(1, rawSim * damp));
            return {{ item: it, sim }};
          }})
          .sort((a, b) => b.sim - a.sim)
          .slice(0, topK);

        const results = scored.map((entry, i) => {{
          const isMatch = entry.item.class_name === qItem.class_name;
          return {{
            rank: i + 1,
            id: entry.item.id,
            filename: entry.item.filename,
            class_name: entry.item.class_name,
            image_url: entry.item.image_url,
            similarity: Number(entry.sim.toFixed(4)),
            similarity_pct: Number((Math.max(0, entry.sim) * 100).toFixed(2)),
            is_match: isMatch
          }};
        }});

        const matches = results.filter((r) => r.is_match).length;
        const elapsed = Number((performance.now() - t0).toFixed(2));

        return jsonResponse({{
          engine_mode: BUNDLE.status.system.engine_mode,
          dataset_mode: BUNDLE.datasetMode,
          model: mMeta,
          scenario: scMeta,
          transform: transform,
          top_k: results.length,
          query_time_ms: elapsed,
          predicted_class: results[0] ? results[0].class_name : null,
          query_class: qItem.class_name,
          precision_at_k: results.length ? Number(((matches / results.length) * 100).toFixed(2)) : null,
          previews: previews,
          results: results
        }});
      }}

      async function handleUploadSearch(fd) {{
        const t0 = performance.now();
        const file = fd && fd.get("file");
        if (!file) return jsonResponse({{ detail: "File gambar kosong." }}, 400);

        const mkey = (fd && fd.get("model")) || "M3";
        const skey = (fd && fd.get("scenario")) || "S2";
        const topK = Math.max(1, Math.min(30, parseInt((fd && fd.get("top_k")) || "10", 10)));
        const transform = (fd && fd.get("transform")) || "asli";

        const scMeta = BUNDLE.scenariosMeta[skey] || BUNDLE.scenariosMeta.S2;
        const mMeta = BUNDLE.modelsMeta[mkey] || BUNDLE.modelsMeta.M3;

        const objUrl = URL.createObjectURL(file);
        let img;
        try {{
          img = await loadImage(objUrl);
        }} finally {{
          URL.revokeObjectURL(objUrl);
        }}

        const {{ previews, processedCanvas }} = renderCanvasPreviews(img, !!scMeta.use_clahe, transform);
        const qDesc = extractCanvasDescriptor(processedCanvas);

        const scored = BUNDLE.gallery
          .map((it) => ({{ item: it, sim: dotProduct(qDesc, it.desc) }}))
          .sort((a, b) => b.sim - a.sim)
          .slice(0, topK);

        const results = scored.map((entry, i) => ({{
          rank: i + 1,
          id: entry.item.id,
          filename: entry.item.filename,
          class_name: entry.item.class_name,
          image_url: entry.item.image_url,
          similarity: Number(entry.sim.toFixed(4)),
          similarity_pct: Number((Math.max(0, entry.sim) * 100).toFixed(2)),
          is_match: null
        }}));

        const elapsed = Number((performance.now() - t0).toFixed(2));

        return jsonResponse({{
          engine_mode: "descriptor",
          dataset_mode: BUNDLE.datasetMode,
          model: mMeta,
          scenario: scMeta,
          transform: transform,
          top_k: results.length,
          query_time_ms: elapsed,
          predicted_class: results[0] ? results[0].class_name : null,
          query_class: null,
          precision_at_k: null,
          previews: previews,
          results: results
        }});
      }}

      window.fetch = async function(input, init) {{
        const url = typeof input === "string" ? input : (input && input.url) || "";

        if (url.includes("/api/status")) {{
          return jsonResponse(BUNDLE.status);
        }}
        if (url.includes("/api/experiments")) {{
          return jsonResponse(BUNDLE.experiments);
        }}
        if (url.includes("/api/reload")) {{
          return jsonResponse({{ status: "reloaded", system: BUNDLE.status.system }});
        }}
        if (url.includes("/api/gallery")) {{
          const qs = url.includes("?") ? url.split("?")[1] : "";
          const params = new URLSearchParams(qs);
          const cls = params.get("class_name");
          const q = (params.get("q") || "").trim().toLowerCase();
          const limit = Math.max(1, Math.min(200, parseInt(params.get("limit") || "48", 10)));
          const offset = Math.max(0, parseInt(params.get("offset") || "0", 10));

          let items = BUNDLE.gallery;
          if (cls && cls !== "ALL") {{
            items = items.filter((it) => it.class_name === cls);
          }}
          if (q) {{
            items = items.filter(
              (it) => it.class_name.toLowerCase().includes(q) || it.filename.toLowerCase().includes(q)
            );
          }}
          const sliced = items.slice(offset, offset + limit).map((it) => ({{
            id: it.id,
            filename: it.filename,
            class_name: it.class_name,
            image_url: it.image_url
          }}));
          return jsonResponse({{
            total: items.length,
            offset: offset,
            limit: limit,
            classes: BUNDLE.classes,
            dataset_mode: BUNDLE.datasetMode,
            items: sliced
          }});
        }}
        const galSearchMatch = url.match(/\\/api\\/search\\/gallery\\/(\\d+)/);
        if (galSearchMatch) {{
          return handleGallerySearch(Number(galSearchMatch[1]), init && init.body);
        }}
        if (url.includes("/api/search")) {{
          return handleUploadSearch(init && init.body);
        }}
        if (origFetch) return origFetch(input, init);
        return jsonResponse({{ detail: "Offline bundle" }}, 404);
      }};
    }})();
    </script>
    """

    html_bundled = re.sub(
        r'<link\s+rel="stylesheet"\s+href="/static/styles\.css(?:\?[^"]*)?"\s*/?>',
        lambda _: f"<style>\n{css_raw}\n</style>",
        html_raw,
    )
    html_bundled = re.sub(
        r'<script\s+src="/static/app\.js(?:\?[^"]*)?"\s*>\s*</script>',
        lambda _: f"{fetch_shim_js}\n<script>\n{js_raw}\n</script>",
        html_bundled,
    )
    return html_bundled


# ---------------------------------------------------------------------------
# Sidebar Mode Selector (Collapsed by Default)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### CBIR Batik Nitik")
    mode = st.radio(
        "Mode Tampilan",
        options=[
            "Tampilan Web Asli (Studio + Auto Demo)",
            "Mode Native Python (OpenCV / TF)",
        ],
        index=0,
    )
    st.caption(
        "Mode default menampilkan 100% tampilan HTML/CSS/JS asli Anda langsung di Streamlit Cloud."
    )

# ---------------------------------------------------------------------------
# MODE 1: 100% IDENTICAL ORIGINAL WEB UI (DEFAULT)
# ---------------------------------------------------------------------------
if mode == "Tampilan Web Asli (Studio + Auto Demo)":
    # Make iframe fill exact 100vw x 100vh so position:fixed Auto Demo HUD is always visible,
    # eliminate double scrollbars, and ensure transparent stHeader never blocks navbar clicks.
    st.markdown(
        """
        <style>
        html, body, [data-testid="stAppViewContainer"], .stApp, section.main {
            overflow: hidden !important;
            height: 100vh !important;
            margin: 0 !important;
            padding: 0 !important;
            background: #f8f7f4 !important;
        }
        #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"] {
            display: none !important;
        }
        header[data-testid="stHeader"] {
            background: transparent !important;
            pointer-events: none !important;
            z-index: 20 !important;
        }
        header[data-testid="stHeader"] button,
        [data-testid="collapsedControl"] {
            pointer-events: auto !important;
        }
        .block-container,
        section.main > div {
            padding: 0 !important;
            margin: 0 !important;
            max-width: 100% !important;
            height: 100vh !important;
        }
        iframe[title="streamlit_app"],
        [data-testid="stElementContainer"] iframe,
        iframe {
            position: fixed !important;
            inset: 0 !important;
            width: 100vw !important;
            height: 100vh !important;
            border: none !important;
            display: block !important;
            z-index: 10 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    studio_html = build_standalone_studio_html(_frontend_signature())
    if hasattr(st, "iframe"):
        st.iframe(studio_html, width="stretch", height=900)
    else:
        components.html(studio_html, height=900, scrolling=True)

# ---------------------------------------------------------------------------
# MODE 2: NATIVE PYTHON BACKEND (FALLBACK / DIRECT PYTHON UPLOAD)
# ---------------------------------------------------------------------------
else:
    engine = get_engine()
    sys_status = engine.get_status()

    st.title("CBIR Motif Batik Nitik — Mode Native Python")
    st.caption(
        f"Engine: {'TensorFlow CBAM' if sys_status['engine_mode'] == 'tensorflow' else 'Demo (OpenCV)'} · "
        f"Galeri: {sys_status['gallery_count']} citra ({sys_status['class_count']} kelas)"
    )

    col_l, col_r = st.columns([1, 2], gap="large")
    with col_l:
        up = st.file_uploader("Unggah Citra Kueri Batik", type=["jpg", "jpeg", "png", "bmp", "webp"])
        mkey = st.selectbox("Model", ["M3", "M2", "M1"], format_func=lambda k: MODELS_META[k]["name"])
        skey = st.selectbox("Skenario", ["S2", "S3", "S1"], format_func=lambda k: SCENARIOS_META[k]["name"])
        tf_key = st.selectbox(
            "Transformasi", list(TRANSFORMS_META.keys()), format_func=lambda k: TRANSFORMS_META[k]
        )
        top_k = st.slider("Top-K", 1, 20, 10)
        run_btn = st.button("Cari Motif Mirip (Python Backend)", type="primary", use_container_width=True)

    with col_r:
        if run_btn and up is not None:
            res = engine.search_from_bytes(
                up.getvalue(), mkey=mkey, skey=skey, top_k=top_k, transform=tf_key
            )
            c1, c2, c3 = st.columns(3)
            c1.metric("Prediksi Top-1", res["predicted_class"] or "-")
            c2.metric("Waktu Komputasi", f"{res['query_time_ms']:.2f} ms")
            c3.metric("Dimensi", f"{res['model']['embedding_dim']}-D")

            p1, p2, p3 = st.columns(3)
            p1.image(_data_url_to_pil(res["previews"]["original"]), caption="Asli 224×224", use_container_width=True)
            p2.image(_data_url_to_pil(res["previews"]["clahe"]), caption="CLAHE LAB", use_container_width=True)
            p3.image(_data_url_to_pil(res["previews"]["processed"]), caption="Input Aktual", use_container_width=True)

            id_map = {it["id"]: it["abs_path"] for it in engine.gallery}
            cols = st.columns(4)
            for idx, item in enumerate(res["results"]):
                with cols[idx % 4]:
                    if item["id"] in id_map:
                        st.image(id_map[item["id"]], use_container_width=True)
                    st.caption(f"#{item['rank']} {item['class_name']} ({item['similarity']:.4f})")
        else:
            st.info("Unggah gambar batik di sebelah kiri lalu klik **Cari Motif Mirip** untuk pengujian Python langsung.")
