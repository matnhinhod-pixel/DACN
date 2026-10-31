"""rgcn.py — MÔ HÌNH CHÍNH: R-GCN trên heterogeneous graph.

Kiến trúc hai phần (xem docs/architecture.md):
    Encoder (R-GCN, message passing theo từng relation) -> node embeddings
    Scorer  (dot-product / MLP trên cặp student-video)  -> điểm gợi ý

Điểm thiết kế đã chốt:
    - student_repr = 'aggregate': biểu diễn sinh viên bằng tổng hợp từ lịch sử,
      KHÔNG dùng ID embedding thuần → inductive, phục vụ được sinh viên mới.
    - num_bases: dùng basis decomposition nếu nhiều relation → chống overfit.

Đối chứng RQ2: so với GCN coi graph là ĐỒNG NHẤT (homogeneous).
Cách làm: train cùng graph này nhưng gộp mọi relation thành một → xem
src/models/ (có thể thêm homogeneous_gcn.py) hoặc một cờ trong config.
"""

from __future__ import annotations

from typing import Sequence

from .base import BaseRecommender

# import torch
# import torch.nn as nn
# from torch_geometric.nn import RGCNConv, FastRGCNConv


class RGCNEncoder:  # (nn.Module khi cài thật)
    """Mạng R-GCN sinh embedding cho mọi loại node.

    TODO:
        - 2 lớp RGCNConv (hoặc HeteroConv) theo edge types trong schema
        - hidden_dim, dropout từ config
        - trả về dict {node_type: embedding tensor}
    """

    def __init__(self, metadata, hidden_dim=64, num_layers=2, num_bases=None, dropout=0.3):
        raise NotImplementedError


class RGCNRecommender(BaseRecommender):
    name = "rgcn"

    def __init__(self, config: dict):
        self.config = config
        self.encoder = None
        self._emb = None  # cache embedding sau khi fit

    def fit(self, train_graph, train_edges) -> None:
        """TODO:
        - Khởi tạo RGCNEncoder theo metadata của train_graph
        - Vòng train: forward encoder -> scorer, loss BPR/BCE + negative sampling
        - CHỈ dùng message-passing edges để lan truyền; supervision edges làm nhãn
        - early stopping theo val Recall@K
        - lưu checkpoint + embeddings vào artifacts/<run_name>/
        """
        raise NotImplementedError

    def score(self, student_id, candidate_items: Sequence) -> list[float]:
        """TODO: dùng embedding đã học, tính điểm cho từng candidate video."""
        raise NotImplementedError
