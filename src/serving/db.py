"""db.py — Kết nối DB nguồn sự thật (metadata + lịch sử sinh viên).

MVP có thể dùng SQLite; đổi sang PostgreSQL khi cần. Đây là nơi UI ghi/đọc
lịch sử học của sinh viên (bền vững, khác với graph .pt dùng để train).
"""

from __future__ import annotations

import os

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///data/app.db")


def get_connection():
    """TODO: trả về connection theo DATABASE_URL."""
    raise NotImplementedError
