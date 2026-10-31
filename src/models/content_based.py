"""content_based.py — Baseline nội dung: gợi ý video có concept giống lịch sử.

Ý tưởng: biểu diễn sinh viên bằng tập concept đã học/làm sai, xếp hạng video
theo độ trùng concept. Không dùng collaborative signal.
"""

from __future__ import annotations

from typing import Sequence

from .base import BaseRecommender


class ContentBasedRecommender(BaseRecommender):
    name = "content_based"

    def fit(self, train_graph, train_edges) -> None:
        """TODO: xây vector concept cho mỗi video (từ video--covers-->concept)
        và cho mỗi sinh viên (tổng hợp concept của video/question đã tương tác)."""
        raise NotImplementedError

    def score(self, student_id, candidate_items: Sequence) -> list[float]:
        """TODO: điểm = cosine(student_concept_vec, video_concept_vec)."""
        raise NotImplementedError
