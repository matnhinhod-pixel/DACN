"""base.py — Interface CHUNG cho mọi model.

Mọi model (Popularity, Course-order, LightGCN, R-GCN...) kế thừa lớp này và
cài hai method: fit() và score(). Nhờ đó evaluate.py gọi được tất cả theo
cùng một cách → đảm bảo so sánh công bằng.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence


class BaseRecommender(ABC):
    """Lớp cơ sở. Mọi model xếp hạng kế thừa và cài fit + score."""

    name: str = "base"

    @abstractmethod
    def fit(self, train_graph, train_edges) -> None:
        """Học từ dữ liệu train (có thể rỗng với baseline Popularity)."""
        ...

    @abstractmethod
    def score(self, student_id, candidate_items: Sequence) -> list[float]:
        """Trả về điểm cho từng item trong candidate_items (cùng thứ tự).

        evaluate.py sẽ sort giảm dần theo điểm này để lấy ranked list.
        """
        ...
