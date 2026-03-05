from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

# ── Ensure we run under Python 3.14 (where dependencies are installed) ────────
_REQUIRED_PYTHON = (3, 14)
_PYTHON314_PATH = r"C:\Users\anton\AppData\Local\Programs\Python\Python314\python.exe"

if sys.version_info[:2] < _REQUIRED_PYTHON and os.path.isfile(_PYTHON314_PATH):
    print(f"[run_bot] Switching from Python {sys.version.split()[0]} → 3.14 ...")
    raise SystemExit(subprocess.call([_PYTHON314_PATH, *sys.argv]))

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tgbot.bot import main


if __name__ == "__main__":
    main()
