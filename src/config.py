"""集中路径配置。

所有路径都可以通过环境变量覆盖，便于在不同机器上复现：

- ``USSP_DATA_DIR``：原始硬度 CSV 所在目录，默认 ``data/raw``
- ``USSP_OUT_DIR``：派生结果与图表输出目录，默认 ``outputs``

原始数据的公开副本不随仓库分发，见 ``data/README.md``。
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = Path(os.environ.get("USSP_DATA_DIR", ROOT / "data" / "raw"))
OUT_DIR = Path(os.environ.get("USSP_OUT_DIR", ROOT / "outputs"))


def ensure_out() -> Path:
    """创建并返回输出目录。"""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUT_DIR
