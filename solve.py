#!/usr/bin/env python3
"""任务入口：补测封签协调演练的求解与按组回读。

直接运行：

    python3 /workspace/solve.py

会执行确定性时间线，打印按组回读（每组等待的试片与线性/交叉两种模型的预测剥离力），
并刷新 /workspace/supplement_readback.json 与 /workspace/supplement_trace.json。

核心实现：backend/src/domain/supplement.py（状态机）
         backend/src/domain/supplement_scenario.py（确定性场景与回读）
规则测试：backend/tests/test_supplement.py（17 项）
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
