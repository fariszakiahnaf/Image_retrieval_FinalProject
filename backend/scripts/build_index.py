"""
Offline Feature Indexing CLI for Batik Nitik 960.

Precomputes L2-normalized gallery embeddings (.npz) from trained Colab weights
so the web server starts and responds instantly on the first query.

Usage:
    python -m backend.scripts.build_index --model M3 --scenario S2
    python -m backend.scripts.build_index --all
"""
from __future__ import annotations

import argparse
import time

from ..config import MODELS_META, SCENARIOS_META
from ..services.retrieval_engine import CBIRRetrievalEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute CBIR gallery feature indices.")
    parser.add_argument("--model", choices=list(MODELS_META.keys()), default="M3")
    parser.add_argument("--scenario", choices=list(SCENARIOS_META.keys()), default="S2")
    parser.add_argument("--all", action="store_true", help="Build indices for all model x scenario pairs.")
    args = parser.parse_args()

    engine = CBIRRetrievalEngine()
    status = engine.get_status()
    print(f"Dataset mode : {status['dataset_mode']} ({status['gallery_count']} citra, {status['class_count']} kelas)")
    print(f"TensorFlow   : {status['tensorflow_installed']}")
    print(f"Weights found: {status['weights_found']}")

    pairs = (
        [(s, m) for s in SCENARIOS_META for m in MODELS_META]
        if args.all
        else [(args.scenario, args.model)]
    )

    for skey, mkey in pairs:
        t0 = time.perf_counter()
        entry = engine._get_or_build_entry(skey, mkey)
        dt = time.perf_counter() - t0
        print(
            f"[OK] {skey}-{mkey} | mode={entry.mode} | shape={entry.gallery_features.shape} | {dt:.2f}s"
        )


if __name__ == "__main__":
    main()
