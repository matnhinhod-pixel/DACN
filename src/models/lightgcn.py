"""lightgcn.py — Baseline graph trên đồ thị HAI PHÍA student-video.

LightGCN chỉ dùng cạnh student-video (bỏ concept, course...). So R-GCN với
LightGCN để thấy lợi ích của thông tin dị thể (RQ1).

Lưu ý: LightGCN gốc là transductive (embedding theo ID). Ghi rõ hạn chế này
khi so với R-GCN cấu hình inductive.
"""

from __future__ import annotations

from typing import Sequence

from .base import BaseRecommender


class LightGCNRecommender(BaseRecommender):
    name = "lightgcn"

    def __init__(self, hidden_dim=64, num_layers=2):
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

    def fit(self, train_graph, train_edges) -> None:
        """TODO: dựng đồ thị hai phía student-video, train LightGCN (BPR loss).
        Có thể dùng torch_geometric.nn.models.LightGCN."""
        raise NotImplementedError

    def score(self, student_id, candidate_items: Sequence) -> list[float]:
        """TODO: dot-product giữa embedding student và embedding video."""
        raise NotImplementedError
