"""metrics.py — Recall@K, NDCG@K, HitRate@K cho ranking.

Đây là KHUNG ĐÁNH GIÁ viết TRƯỚC khi có model (nguyên tắc Pha 0):
mọi model đổ kết quả vào cùng một khuôn → so sánh công bằng.

Quy ước đầu vào:
    ranked: list/array id item đã xếp hạng GIẢM DẦN theo điểm (tốt nhất trước).
    ground_truth: set các item đúng (positive) cho sinh viên đó.

Các hàm là thuần numpy, chạy ngay, không phụ thuộc torch — dễ test.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence


def recall_at_k(ranked: Sequence, ground_truth: Iterable, k: int) -> float:
    """Tỷ lệ item đúng lọt vào top-K."""
    gt = set(ground_truth)
    if not gt:
        return 0.0
    topk = list(ranked)[:k]
    hits = sum(1 for item in topk if item in gt)
    return hits / len(gt)


def hit_rate_at_k(ranked: Sequence, ground_truth: Iterable, k: int) -> float:
    """1.0 nếu có ÍT NHẤT một item đúng trong top-K, ngược lại 0.0."""
    gt = set(ground_truth)
    topk = list(ranked)[:k]
    return 1.0 if any(item in gt for item in topk) else 0.0


def ndcg_at_k(ranked: Sequence, ground_truth: Iterable, k: int) -> float:
    """Normalized Discounted Cumulative Gain@K (nhị phân relevance)."""
    gt = set(ground_truth)
    if not gt:
        return 0.0
    topk = list(ranked)[:k]
    dcg = 0.0
    for i, item in enumerate(topk):
        if item in gt:
            dcg += 1.0 / math.log2(i + 2)  # vị trí i (0-indexed) → log2(i+2)
    # IDCG: trường hợp lý tưởng, tất cả positive xếp đầu
    ideal_hits = min(len(gt), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_all(ranked: Sequence, ground_truth: Iterable, k_values: Sequence[int]) -> dict:
    """Tính mọi metric cho mọi K, trả về dict phẳng {metric@k: value}."""
    out = {}
    for k in k_values:
        out[f"recall@{k}"] = recall_at_k(ranked, ground_truth, k)
        out[f"hitrate@{k}"] = hit_rate_at_k(ranked, ground_truth, k)
        out[f"ndcg@{k}"] = ndcg_at_k(ranked, ground_truth, k)
    return out


def aggregate_over_users(per_user_metrics: list[dict]) -> dict:
    """Trung bình metric trên toàn bộ sinh viên (macro-average)."""
    if not per_user_metrics:
        return {}
    keys = per_user_metrics[0].keys()
    return {k: sum(m[k] for m in per_user_metrics) / len(per_user_metrics) for k in keys}
