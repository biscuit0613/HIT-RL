"""pytest 根配置：把 lab4 目录本身加入 sys.path，使 test/ 能导入顶层模块。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
