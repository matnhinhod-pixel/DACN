"""popularity.py — Baseline sàn: gợi ý video phổ biến nhất.

Không cá nhân hóa. Nếu model phức tạp không vượt được cái này thì có vấn đề.
Viết đầy đủ (chạy được) để làm ví dụ mẫu cho interface BaseRecommender.
"""

from __future__ import annotations

from collections import Counter
from typing import Sequence

from .base import BaseRecommender


class PopularityRecommender(BaseRecommender):
    name = "popularity"

    def __init__(self):
        self._pop: Counter = Counter()

    def fit(self, train_graph, train_edges) -> None:
        # Đếm số lần mỗi video được xem trong train.
        # train_edges: iterable các (student, video, timestamp)
        self._pop = Counter(video for (_s, video, *_rest) in train_edges)

    def score(self, student_id, candidate_items: Sequence) -> list[float]:
        # Điểm = độ phổ biến, bỏ qua student_id (không cá nhân hóa).
        return [float(self._pop.get(item, 0)) for item in candidate_items]
