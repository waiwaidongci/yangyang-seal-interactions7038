"""保证无论从哪个目录启动 pytest，都能导入 backend 下的 ``src`` 包。"""
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
