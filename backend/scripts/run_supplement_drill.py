"""运行补测封签协调演练并写出按组回读 JSON。

用法（在 backend/ 或仓库根目录均可）：

    /opt/solo2611/python/bin/python backend/scripts/run_supplement_drill.py
    python3 supplement_drill.py
"""
from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from src.domain.supplement_scenario import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
