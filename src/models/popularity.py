"""popularity.py — Baseline sàn: gợi ý video phổ biến nhất.

Không cá nhân hóa. Nếu model phức tạp không vượt được cái này thì có vấn đề.
Viết đầy đủ để làm ví dụ mẫu cho interface BaseRecommender.

Độ phổ biến = số user đã xem video trong graph LỊCH SỬ của giai đoạn đang chấm
(prepare): val → lượt xem train · test → lượt xem train + val. Cùng lịch sử như mọi
model khác → so sánh công bằng.
"""

from __future__ import annotations

from typing import Sequence

import torch

from src.graph.schema import VIDEO, WATCHED

from .base import BaseRecommender


class PopularityRecommender(BaseRecommender):
    name = "popularity"

    def __init__(self):
        self._pop: torch.Tensor | None = None

    def _count(self, graph) -> None:
        self.num_items = graph[VIDEO].num_nodes
        dst = graph[WATCHED].edge_index[1]
        self._pop = torch.bincount(dst, minlength=self.num_items).float()

    def fit(self, train_graph, train_edges=None) -> None:
        # Không có tham số học; đếm tạm trên train-graph để model dùng được ngay.
        self._count(train_graph)

    def prepare(self, history_graph) -> None:
        self._count(history_graph)

    def score(self, student_id, candidate_items: Sequence) -> list[float]:
        # Điểm = độ phổ biến, bỏ qua student_id (không cá nhân hóa).
        return [float(self._pop[int(i)]) for i in candidate_items]

    def score_batch(self, user_idx: torch.Tensor) -> torch.Tensor:
        return self._pop.unsqueeze(0).expand(len(user_idx), -1).clone()
