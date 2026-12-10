"""Entry point to launch the Batik Nitik CBIR web application."""
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
os.chdir(ROOT_DIR)
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import uvicorn  # noqa: E402


if __name__ == "__main__":
    print("\n========================================================")
    print("  Web CBIR Motif Batik Nitik siap dibuka di browser:")
    print("  -> http://127.0.0.1:8000")
    print("========================================================\n")
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
