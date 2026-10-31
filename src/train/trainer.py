"""trainer.py — Vòng train chung: early stopping, checkpoint, log.

Lưu đủ để TÁI LẬP: seed, config, checkpoint, metrics. Đây là bằng chứng khi
hội đồng hỏi "sao em biết cái này tốt hơn".
"""

from __future__ import annotations


class Trainer:
    def __init__(self, model, config, logger=None):
        self.model = model
        self.config = config
        self.logger = logger

    def train(self, train_graph, train_edges, val_edges):
        """TODO:
        - set seed từ config
        - vòng epoch: forward -> loss (BPR/BCE) -> backward -> step
        - mỗi epoch: đánh giá trên val, early stop theo Recall@K
        - lưu checkpoint tốt nhất + ghi experiment_log.md
        """
        raise NotImplementedError
