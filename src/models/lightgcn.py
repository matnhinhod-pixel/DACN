"""lightgcn.py — Baseline graph trên đồ thị HAI PHÍA student–video (He et al., SIGIR 2020).

    E⁽⁰⁾       : embedding theo ID cho MỌI student và video (transductive — khác R-GCN aggregate)
    E⁽ᵏ⁺¹⁾     : Â · E⁽ᵏ⁾,  Â = D^-½ A D^-½ trên cạnh watched (vô hướng) — KHÔNG trọng số, KHÔNG phi tuyến
    E          : trung bình E⁽⁰⁾ … E⁽ᴷ⁾
    điểm       : <e_student, e_video>

Chỉ dùng cạnh student–video (bỏ concept, course). Train bằng CHUNG trainer với R-GCN (BPR, cùng
negative sampling, early stopping theo val, deterministic) → so sánh chỉ khác ở mô hình.

Lưu ý khi so sánh (ghi trong báo cáo):
    - Transductive: student/video mới không có embedding học được. Video chưa ai xem trong train
      chỉ có E⁽⁰⁾ ngẫu nhiên (không gradient) → gần như không thể được gợi ý (item cold-start).
    - Khi chấm, lan truyền trên graph LỊCH SỬ của giai đoạn (test = train + val), giống R-GCN.
    - Đối chứng sạch cho RQ1 là R-GCN `relations: [watched]` (giữ student aggregate); LightGCN là
      baseline CF chuẩn của tài liệu.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from src.graph.schema import STUDENT, VIDEO, WATCHED

from .base import BaseRecommender


def normalized_bipartite(edge_index: torch.Tensor, n_users: int, n_items: int):
    """Cạnh vô hướng trên chỉ số chung (user 0..U-1, video U..U+I-1) + trọng số 1/√(d_u·d_v)."""
    u, v = edge_index[0], edge_index[1] + n_users
    src, dst = torch.cat([u, v]), torch.cat([v, u])
    deg = torch.bincount(src, minlength=n_users + n_items).float()
    w = (deg[src] * deg[dst]).rsqrt()
    return src, dst, w


class LightGCNEncoder(nn.Module):
    def __init__(self, n_users: int, n_items: int, hidden_dim: int = 64, num_layers: int = 2):
        super().__init__()
        self.n_users, self.n_items, self.num_layers = n_users, n_items, num_layers
        self.emb = nn.Parameter(torch.empty(n_users + n_items, hidden_dim))
        nn.init.normal_(self.emb, std=0.1)

    def forward(self, src, dst, w) -> dict:
        x, out = self.emb, self.emb
        for _ in range(self.num_layers):
            x = torch.zeros_like(x).index_add_(0, dst, x[src] * w.unsqueeze(1))
            out = out + x
        out = out / (self.num_layers + 1)
        return {STUDENT: out[:self.n_users], VIDEO: out[self.n_users:]}


class LightGCNRecommender(BaseRecommender):
    name = "lightgcn"
    uses_validation = True  # run.py truyền val cho early stopping

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        self.hidden_dim = int(self.config.get("hidden_dim", 64))
        self.num_layers = int(self.config.get("num_layers", 2))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.encoder: LightGCNEncoder | None = None
        self._emb: dict | None = None
        self._cache: tuple | None = None  # (graph id, src, dst, w) — tránh tính lại mỗi lô
        self.history: list[dict] = []

    def build(self, train_graph) -> None:
        self.num_items = train_graph[VIDEO].num_nodes
        self.encoder = LightGCNEncoder(train_graph[STUDENT].num_nodes, self.num_items,
                                       self.hidden_dim, self.num_layers).to(self.device)

    def encode(self, graph) -> dict:
        if self._cache is None or self._cache[0] is not graph:
            src, dst, w = normalized_bipartite(graph[WATCHED].edge_index,
                                               graph[STUDENT].num_nodes, graph[VIDEO].num_nodes)
            self._cache = (graph, src.to(self.device), dst.to(self.device), w.to(self.device))
        return self.encoder(*self._cache[1:])

    def fit(self, train_graph, train_edges, val=None, train_config: dict | None = None) -> None:
        from src.train.trainer import Trainer
        if self.encoder is None:
            self.build(train_graph)
        Trainer(self, train_config or {}).train(train_graph, train_edges, val)

    @torch.no_grad()
    def prepare(self, history_graph) -> None:
        self.encoder.eval()
        self._emb = {k: v.detach() for k, v in self.encode(history_graph).items()}
        self.num_items = history_graph[VIDEO].num_nodes

    @torch.no_grad()
    def score_batch(self, user_idx: torch.Tensor) -> torch.Tensor:
        u = self._emb[STUDENT][torch.as_tensor(user_idx, device=self.device).long()]
        return (u @ self._emb[VIDEO].T).cpu()

    def score(self, student_id, candidate_items: Sequence) -> list[float]:
        s = self.score_batch(torch.tensor([int(student_id)]))[0]
        return [float(s[int(i)]) for i in candidate_items]
