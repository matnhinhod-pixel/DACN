"""course_order.py — Baseline tuần tự: gợi ý video kế tiếp theo thứ tự giáo trình.

QUAN TRỌNG: đây là baseline MẠNH. Trong MOOC, video tiếp theo thường gần như
xác định theo thứ tự khóa học. Rất có thể baseline này khó đánh bại — nếu
R-GCN không vượt được nó thì phải thành thật báo cáo (đó cũng là một phát hiện).

Không có baseline này, hội đồng sẽ hỏi ngay: "sao không so với thứ tự khóa học?"
"""

from __future__ import annotations

from typing import Sequence

from .base import BaseRecommender


class CourseOrderRecommender(BaseRecommender):
    name = "course_order"

    def __init__(self):
        self._order = {}        # video_id -> vị trí trong khóa
        self._last_watched = {} # student_id -> video xem gần nhất

    def fit(self, train_graph, train_edges) -> None:
        """TODO:
        - Lấy thứ tự video trong mỗi khóa (từ course.json / graph)
        - Với mỗi sinh viên, ghi lại video xem gần nhất (theo timestamp)
        """
        raise NotImplementedError

    def score(self, student_id, candidate_items: Sequence) -> list[float]:
        """TODO:
        - Tìm video kế tiếp ngay sau video gần nhất của sinh viên
        - Cho điểm cao cho video đứng ngay sau, giảm dần theo khoảng cách vị trí
        """
        raise NotImplementedError
