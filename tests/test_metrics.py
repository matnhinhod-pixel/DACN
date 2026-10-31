"""test_metrics.py — Kiểm metric trên ví dụ nhỏ tính được bằng tay.

Chạy được NGAY (không cần dataset). Mục đích: khóa chặt hành vi metric trước
khi có model, để không ai sửa metric cho "đẹp số" về sau.
"""

import math

from src.eval.metrics import recall_at_k, hit_rate_at_k, ndcg_at_k


def test_recall_basic():
    ranked = ["a", "b", "c", "d"]
    gt = {"b", "d"}
    # top-2 = [a, b] -> trúng 1 trong 2 positive -> 0.5
    assert recall_at_k(ranked, gt, 2) == 0.5
    # top-4 trúng cả 2 -> 1.0
    assert recall_at_k(ranked, gt, 4) == 1.0


def test_recall_empty_gt():
    assert recall_at_k(["a", "b"], set(), 2) == 0.0


def test_hit_rate():
    ranked = ["a", "b", "c"]
    assert hit_rate_at_k(ranked, {"c"}, 3) == 1.0
    assert hit_rate_at_k(ranked, {"c"}, 2) == 0.0  # c nằm ngoài top-2
    assert hit_rate_at_k(ranked, {"z"}, 3) == 0.0


def test_ndcg_perfect_vs_worse():
    # positive ở vị trí đầu -> NDCG = 1.0
    assert math.isclose(ndcg_at_k(["a", "b", "c"], {"a"}, 3), 1.0)
    # positive ở vị trí 2 (index 1) -> DCG = 1/log2(3), IDCG = 1/log2(2)=1
    expected = (1.0 / math.log2(3)) / 1.0
    assert math.isclose(ndcg_at_k(["x", "a", "c"], {"a"}, 3), expected)


def test_ndcg_ordering_matters():
    # cùng tập trúng nhưng xếp sớm hơn -> NDCG cao hơn
    early = ndcg_at_k(["a", "x", "y"], {"a"}, 3)
    late = ndcg_at_k(["x", "y", "a"], {"a"}, 3)
    assert early > late
