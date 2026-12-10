"""FastAPI backend server for CBIR Motif Batik Nitik (CNN + CBAM)."""
from __future__ import annotations

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import (
    DATA_DIR,
    DEMO_GALLERY_DIR,
    EXPERIMENT_RESULTS,
    FRONTEND_DIR,
    MODELS_META,
    SCENARIOS_META,
    TRANSFORMS_META,
)
from .services.retrieval_engine import CBIRRetrievalEngine

app = FastAPI(
    title="CBIR Motif Batik Nitik — CNN & CBAM",
    description=(
        "Aplikasi Web Temu Kembali Citra Berbasis Konten (Content-Based Image Retrieval) "
        "Motif Batik Nitik menggunakan CNN, MobileNetV2-CBAM, dan ResNet50-CBAM Multi-Scale Fusion."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = CBIRRetrievalEngine()

# Ensure gallery directories exist before mounting
DATA_DIR.mkdir(parents=True, exist_ok=True)
DEMO_GALLERY_DIR.mkdir(parents=True, exist_ok=True)
FRONTEND_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/gallery-images/real", StaticFiles(directory=str(DATA_DIR)), name="real_gallery")
app.mount("/gallery-images/demo", StaticFiles(directory=str(DEMO_GALLERY_DIR)), name="demo_gallery")


@app.get("/api/status")
def api_status():
    return {
        "status": "ok",
        "system": engine.get_status(),
        "models": list(MODELS_META.values()),
        "scenarios": list(SCENARIOS_META.values()),
        "transforms": [{"key": k, "label": v} for k, v in TRANSFORMS_META.items()],
    }


@app.get("/api/experiments")
def api_experiments():
    return EXPERIMENT_RESULTS


@app.get("/api/gallery")
def api_gallery(
    class_name: str | None = Query(default=None),
    q: str | None = Query(default=None),
    limit: int = Query(default=48, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
):
    items = engine.gallery
    if class_name and class_name != "ALL":
        items = [it for it in items if it["class_name"] == class_name]
    if q:
        q_low = q.strip().lower()
        items = [
            it
            for it in items
            if q_low in it["class_name"].lower() or q_low in it["filename"].lower()
        ]

    total = len(items)
    sliced = [
        {
            "id": it["id"],
            "filename": it["filename"],
            "class_name": it["class_name"],
            "image_url": it["url"],
        }
        for it in items[offset : offset + limit]
    ]
    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "classes": engine.class_names,
        "dataset_mode": "real" if engine.is_real_dataset else "demo",
        "items": sliced,
    }


@app.post("/api/search")
async def api_search(
    file: UploadFile = File(...),
    model: str = Form("M3"),
    scenario: str = Form("S2"),
    top_k: int = Form(10),
    transform: str = Form("asli"),
):
    if top_k < 1 or top_k > 30:
        raise HTTPException(status_code=400, detail="top_k harus antara 1 dan 30.")
    try:
        raw_bytes = await file.read()
        if not raw_bytes:
            raise ValueError("File gambar kosong.")
        return engine.search_from_bytes(
            raw_bytes,
            mkey=model,
            skey=scenario,
            top_k=top_k,
            transform=transform,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal memproses kueri: {exc}") from exc


@app.post("/api/search/gallery/{gallery_id}")
def api_search_gallery(
    gallery_id: int,
    model: str = Form("M3"),
    scenario: str = Form("S2"),
    top_k: int = Form(10),
    transform: str = Form("asli"),
):
    if top_k < 1 or top_k > 30:
        raise HTTPException(status_code=400, detail="top_k harus antara 1 dan 30.")
    try:
        return engine.search_from_gallery_id(
            gallery_id=gallery_id,
            mkey=model,
            skey=scenario,
            top_k=top_k,
            transform=transform,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal memproses kueri: {exc}") from exc


@app.post("/api/reload")
def api_reload():
    engine.reload_gallery()
    return {"status": "reloaded", "system": engine.get_status()}


# Serve frontend assets & SPA index
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="frontend_static")


@app.get("/")
def serve_index():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html belum tersedia.")
    return FileResponse(str(index_path))
