"""content_based.py — Baseline nội dung: gợi ý video có concept giống lịch sử.

Không dùng collaborative signal (không học từ hành vi người khác) → cho biết riêng phần
"nội dung" giúp được bao nhiêu (đối chiếu RQ1: concept có ích không).

    video v   : vector TF-IDF trên concept (cạnh covers, đã lọc degree ≤ max_concept_degree),
                idf(c) = log(N_video / df(c)) → concept hiếm nặng hơn; chuẩn hóa L2.
    student u : tổng vector các video ĐÃ XEM trong graph LỊCH SỬ của giai đoạn, chuẩn hóa L2.
    điểm      : cosine(u, v)  (= tích vô hướng hai vector đơn vị).
    phá hòa   : EPS × độ phổ biến chuẩn hóa — EPS rất nhỏ, chỉ xếp các video CÙNG điểm
                (vd video không có concept → cosine 0). Giống cách Course-order phá hòa.

Không leakage: IDF và vector video chỉ từ covers (nội dung tĩnh); lịch sử xem lấy từ graph
lịch sử (đã cắt trước mốc ở split.py). Không có tham số học → fit() chỉ dựng vector video.
Dùng torch sparse: ma trận dày video × concept (~4K × 25K) tốn ~400 MB, sparse chỉ ~1 MB.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch

from src.graph.schema import CONCEPT, VIDEO, VIDEO_COVERS_CONCEPT, WATCHED

from .base import BaseRecommender

EPS = 1e-6  # nhỏ hơn mọi cosine khác 0 thực tế → độ phổ biến chỉ phá hòa


class ContentBasedRecommender(BaseRecommender):
    name = "content_based"

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        self._V: torch.Tensor | None = None       # sparse [N_video, N_concept], hàng đơn vị
        self._seen_ptr = self._seen_col = None    # CSR lịch sử user → video
        self._pop: torch.Tensor | None = None

    # ---- vector video (tĩnh) ----
    def _build_video_vectors(self, g) -> None:
        n_v, n_c = g[VIDEO].num_nodes, g[CONCEPT].num_nodes
        v, c = g[VIDEO_COVERS_CONCEPT].edge_index
        df = torch.bincount(c, minlength=n_c).float()
        w = torch.log(n_v / df[c])                               # tf = 1 (cạnh nhị phân)
        norm = torch.zeros(n_v).index_add_(0, v, w * w).sqrt()
        w = w / norm[v]
        self._V = torch.sparse_coo_tensor(torch.stack([v, c]), w, (n_v, n_c),
                                          check_invariants=True).coalesce()
        self.num_items = n_v
        self.n_no_concept = int((norm == 0).sum())
        self.idf_max = float(math.log(n_v))

    def fit(self, train_graph, train_edges=None) -> None:
        self._build_video_vectors(train_graph)
        self.prepare(train_graph)

    def prepare(self, history_graph) -> None:
        if self._V is None:
            self._build_video_vectors(history_graph)
        u, v = history_graph[WATCHED].edge_index
        n_u = history_graph["student"].num_nodes
        order = torch.argsort(u, stable=True)
        self._seen_col = v[order]
        self._seen_ptr = torch.zeros(n_u + 1, dtype=torch.long)
        self._seen_ptr[1:] = torch.cumsum(torch.bincount(u, minlength=n_u), 0)
        pop = torch.bincount(v, minlength=self.num_items).float()
        self._pop = pop / (pop.max() + 1)

    # ---- chấm ----
    def score_batch(self, user_idx: torch.Tensor) -> torch.Tensor:
        users = torch.as_tensor(user_idx).long()
        starts, ends = self._seen_ptr[users], self._seen_ptr[users + 1]
        lens = ends - starts
        rows = torch.repeat_interleave(torch.arange(len(users)), lens)
        offs = torch.arange(int(lens.sum())) - torch.repeat_interleave(torch.cumsum(lens, 0) - lens, lens)
        cols = self._seen_col[torch.repeat_interleave(starts, lens) + offs]
        A = torch.sparse_coo_tensor(torch.stack([rows, cols]), torch.ones(len(rows)),
                                    (len(users), self.num_items), check_invariants=True)
        P = torch.sparse.mm(A, self._V).to_dense()               # [B, N_concept] hồ sơ concept
        P = P / P.norm(dim=1, keepdim=True).clamp_min(1e-12)     # user không lịch sử → 0
        scores = torch.sparse.mm(self._V, P.T).T                 # [B, N_video] cosine
        return scores + EPS * self._pop.unsqueeze(0)

    def score(self, student_id, candidate_items: Sequence) -> list[float]:
        s = self.score_batch(torch.tensor([int(student_id)]))[0]
        return [float(s[int(i)]) for i in candidate_items]
