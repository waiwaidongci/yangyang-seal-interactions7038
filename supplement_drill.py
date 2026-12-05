#!/usr/bin/env python3
"""仓库根目录便捷入口：运行补测封签双模型选片协调演练。

    python3 supplement_drill.py

产物：
    supplement_readback.json  按组回读（等待片 + 两种模型预测）与分支覆盖
    supplement_trace.json     订单/试片/事件流水完整快照
"""
from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from src.domain.supplement_scenario import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
