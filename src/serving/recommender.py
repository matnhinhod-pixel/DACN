"""recommender.py — Nạp checkpoint + embeddings, trả Top-K cho một sinh viên.

Dùng id_maps.json để map student_id gốc -> index -> embedding -> điểm.
"""

from __future__ import annotations


class ServingRecommender:
    def __init__(self, artifacts_dir: str, id_maps_path: str):
        # TODO: load embeddings.pt, model.pt, id_maps.json
        self.artifacts_dir = artifacts_dir

    def top_k(self, student_id: str, k: int = 5):
        """TODO:
        - map student_id -> index (xử lý sinh viên mới nếu student_repr=aggregate)
        - build candidate pool, chấm điểm, lấy top-k
        - kèm giải thích (explain.find_explanation_path) cho mỗi gợi ý
        """
        raise NotImplementedError
