"""Configuration and constants for the Batik Nitik CBIR Web Application."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "batik_nitik_960"
DEMO_GALLERY_DIR = BASE_DIR / "data" / "demo_gallery"
MODELS_DIR = BASE_DIR / "models_store"
INDEX_DIR = BASE_DIR / "index_store"
FRONTEND_DIR = BASE_DIR / "frontend"

IMG_SIZE = 224
N_CLASSES = 60

MODELS_META = {
    "M1": {
        "key": "M1",
        "name": "Model 1 (Custom CNN + GAP)",
        "short_name": "Custom CNN + GAP",
        "embedding_dim": 256,
        "params": "471,068",
        "avg_query_ms": 16.5,
        "description": (
            "4 blok konvolusi kustom (32-64-128-256) + BatchNorm (momentum 0.5) "
            "+ ReLU + MaxPool + Global Average Pooling + Dense 256-D."
        ),
    },
    "M2": {
        "key": "M2",
        "name": "Model 2 (MobileNetV2 + CBAM)",
        "short_name": "MobileNetV2 + CBAM",
        "embedding_dim": 512,
        "params": "3,152,943",
        "avg_query_ms": 173.2,
        "description": (
            "Transfer Learning MobileNetV2 (7x7x1280) diperkaya modul atensi "
            "CBAM (Channel & Spatial Attention) + GAP + Dense 512-D."
        ),
    },
    "M3": {
        "key": "M3",
        "name": "Model 3 (ResNet50-CBAM Fusion)",
        "short_name": "ResNet50-CBAM Fusion",
        "embedding_dim": 1024,
        "params": "27,458,882",
        "avg_query_ms": 316.6,
        "description": (
            "Hybrid Multi-Scale Feature Fusion dari Stage 3 (conv4_block6, 14x14x1024) "
            "dan Stage 4 (conv5_block3, 7x7x2048) ResNet50 dengan CBAM + Dense Bottleneck 1024-D."
        ),
    },
}

SCENARIOS_META = {
    "S1": {
        "key": "S1",
        "name": "Skenario 1 (Original)",
        "use_clahe": False,
        "augmented": False,
        "description": "Dataset asli tanpa augmentasi dan tanpa praproses CLAHE.",
    },
    "S2": {
        "key": "S2",
        "name": "Skenario 2 (Augmentasi)",
        "use_clahe": False,
        "augmented": True,
        "description": "Augmentasi geometris (flip, rotasi ±45° & 90°/180°, zoom 0.85x-1.25x) dan Gaussian noise.",
    },
    "S3": {
        "key": "S3",
        "name": "Skenario 3 (CLAHE + Aug)",
        "use_clahe": True,
        "augmented": True,
        "description": "Praproses CLAHE pada kanal L ruang warna LAB (clipLimit=2.0, tile=8x8) + augmentasi.",
    },
}

TRANSFORMS_META = {
    "asli": "Kueri Asli (0° / 1,00×)",
    "rot90": "Rotasi 90°",
    "rot180": "Rotasi 180°",
    "skala0.85": "Skala 0,85× (Zoom Out)",
    "skala1.25": "Skala 1,25× (Zoom In)",
}

# Exact experimental results from Laporan_Final_Project.docx (Bab 4)
EXPERIMENT_RESULTS = {
    "table4": [
        {"scenario": "Skenario 1 (Original)", "skey": "S1", "model": "Model 1 (Custom CNN + GAP)", "mkey": "M1", "dim": "256-D", "p1": 100.00, "p5": 100.00, "p10": 100.00, "r10": 78.53, "f1_10": 87.94, "map": 100.00, "query_ms": 16.47},
        {"scenario": "Skenario 1 (Original)", "skey": "S1", "model": "Model 2 (MobileNetV2 + CBAM)", "mkey": "M2", "dim": "512-D", "p1": 100.00, "p5": 100.00, "p10": 99.95, "r10": 78.49, "f1_10": 87.90, "map": 99.97, "query_ms": 173.16},
        {"scenario": "Skenario 1 (Original)", "skey": "S1", "model": "Model 3 (ResNet50-CBAM Fusion)", "mkey": "M3", "dim": "1024-D", "p1": 100.00, "p5": 99.69, "p10": 99.69, "r10": 78.29, "f1_10": 87.67, "map": 99.68, "query_ms": 322.77},
        {"scenario": "Skenario 2 (Augmentasi)", "skey": "S2", "model": "Model 1 (Custom CNN + GAP)", "mkey": "M1", "dim": "256-D", "p1": 98.96, "p5": 90.83, "p10": 76.04, "r10": 59.65, "f1_10": 66.84, "map": 73.88, "query_ms": 16.50},
        {"scenario": "Skenario 2 (Augmentasi)", "skey": "S2", "model": "Model 2 (MobileNetV2 + CBAM)", "mkey": "M2", "dim": "512-D", "p1": 100.00, "p5": 100.00, "p10": 100.00, "r10": 78.53, "f1_10": 87.94, "map": 99.95, "query_ms": 167.39},
        {"scenario": "Skenario 2 (Augmentasi)", "skey": "S2", "model": "Model 3 (ResNet50-CBAM Fusion)", "mkey": "M3", "dim": "1024-D", "p1": 100.00, "p5": 100.00, "p10": 100.00, "r10": 78.53, "f1_10": 87.94, "map": 100.00, "query_ms": 316.59},
        {"scenario": "Skenario 3 (CLAHE + Aug)", "skey": "S3", "model": "Model 1 (Custom CNN + GAP)", "mkey": "M1", "dim": "256-D", "p1": 100.00, "p5": 100.00, "p10": 97.45, "r10": 76.52, "f1_10": 85.70, "map": 97.04, "query_ms": 16.71},
        {"scenario": "Skenario 3 (CLAHE + Aug)", "skey": "S3", "model": "Model 2 (MobileNetV2 + CBAM)", "mkey": "M2", "dim": "512-D", "p1": 100.00, "p5": 100.00, "p10": 99.84, "r10": 78.40, "f1_10": 87.81, "map": 99.84, "query_ms": 183.22},
        {"scenario": "Skenario 3 (CLAHE + Aug)", "skey": "S3", "model": "Model 3 (ResNet50-CBAM Fusion)", "mkey": "M3", "dim": "1024-D", "p1": 100.00, "p5": 100.00, "p10": 100.00, "r10": 78.53, "f1_10": 87.94, "map": 99.98, "query_ms": 310.27},
    ],
    "table5": [
        {"condition": "Kueri asli", "m1_p1": 100.00, "m1_p10": 100.00, "m1_map": 100.00, "m1_delta": 0.00, "m3_p1": 100.00, "m3_p10": 100.00, "m3_map": 100.00, "m3_delta": 0.00},
        {"condition": "Rotasi 90°", "m1_p1": 100.00, "m1_p10": 100.00, "m1_map": 100.00, "m1_delta": 0.00, "m3_p1": 100.00, "m3_p10": 100.00, "m3_map": 99.98, "m3_delta": -0.01},
        {"condition": "Rotasi 180°", "m1_p1": 100.00, "m1_p10": 100.00, "m1_map": 100.00, "m1_delta": 0.00, "m3_p1": 100.00, "m3_p10": 99.95, "m3_map": 99.93, "m3_delta": -0.07},
        {"condition": "Skala 0,85×", "m1_p1": 88.54, "m1_p10": 85.83, "m1_map": 87.19, "m1_delta": -12.81, "m3_p1": 100.00, "m3_p10": 98.91, "m3_map": 98.90, "m3_delta": -1.09},
        {"condition": "Skala 1,25×", "m1_p1": 60.42, "m1_p10": 53.70, "m1_map": 58.46, "m1_delta": -41.54, "m3_p1": 99.48, "m3_p10": 98.28, "m3_map": 98.39, "m3_delta": -1.61},
    ],
    "table6": [
        {"method": "MTCH Descriptor [16]", "metric": "Euclidean / City Block", "reported": "Precision 55,8% & Recall 28,1% (r=1–12)", "p1": None, "p10": None, "map": None},
        {"method": "CNN Feature Retrieval [21]", "metric": "Euclidean / Cityblock / Bray Curtis / Canberra", "reported": "Precision 99,00%", "p1": None, "p10": None, "map": None},
        {"method": "Convolutional Autoencoder [22]", "metric": "Latent Distance", "reported": "Precision 98,00%", "p1": None, "p10": None, "map": None},
        {"method": "ESRGAN + CNN Retrieval [23]", "metric": "Super-Resolution + CNN", "reported": "Peningkatan Precision & AP +1% s.d. +5%", "p1": None, "p10": None, "map": None},
        {"method": "Proposed Model (M1-S1 & M3-S2)", "metric": "L2-Cosine Similarity", "reported": "P@1=100%, P@10=100%, mAP=100%", "p1": 100.00, "p10": 100.00, "map": 100.00},
    ],
    "table7": [
        {"config": "Model 1 – Skenario 1", "protocol": "Acak 80/20 per citra", "split": "768 / 192", "p1": 100.00, "p5": 100.00, "p10": 100.00, "r10": 78.53, "f1_10": 87.94, "map": 100.00},
        {"config": "Model 1 – Skenario 1", "protocol": "Per grup rotasi (0% leakage)", "split": "720 / 240", "p1": 100.00, "p5": 100.00, "p10": 100.00, "r10": 83.33, "f1_10": 90.91, "map": 100.00},
        {"config": "Model 3 – Skenario 2", "protocol": "Acak 80/20 per citra", "split": "768 / 192", "p1": 100.00, "p5": 100.00, "p10": 100.00, "r10": 78.53, "f1_10": 87.94, "map": 100.00},
        {"config": "Model 3 – Skenario 2", "protocol": "Per grup rotasi (0% leakage)", "split": "720 / 240", "p1": 100.00, "p5": 100.00, "p10": 100.00, "r10": 83.33, "f1_10": 90.91, "map": 99.97},
    ],
}
