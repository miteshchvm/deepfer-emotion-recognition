"""Launch the DeepFER local web demo.

Usage
-----
    python scripts/serve_demo.py                 # http://127.0.0.1:7861/
    python scripts/serve_demo.py --port 7862
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deepfer import config as C  # noqa: E402
from deepfer.serve import main  # noqa: E402

if __name__ == "__main__":
    C.set_torch_home()
    main()
