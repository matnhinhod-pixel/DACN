"""evaluate.py — Full ranking trên candidate pool, dùng chung cho MỌI model.

Đây là nơi đảm bảo so sánh CÔNG BẰNG: mọi model (baseline lẫn R-GCN) đi qua
đúng hàm này, cùng candidate pool, cùng ground truth, cùng metric.

KHÔNG dùng sampled metrics (vd 1 positive + 99 negative) — Krichene & Rendle
(2020) chỉ ra chúng có thể đảo thứ hạng giữa các model. Dùng full ranking.
"""

from __future__ import annotations

from .metrics import evaluate_all, aggregate_over_users


def evaluate_model(model, test_edges, graph, k_values, candidate_scope):
    """Chạy đánh giá đầy đủ cho một model.

    Luồng (bạn tự viết):
        for mỗi sinh viên trong test:
            pool = build_candidate_pool(student, ..., scope=candidate_scope)
            scores = model.score(student, pool)        # <-- interface chung
            ranked = sort(pool theo scores giảm dần)
            gt = ground_truth(student) trong test_edges
            m = evaluate_all(ranked, gt, k_values)
        return aggregate_over_users([...])

    Mọi model có .score(student, items) → cùng một vòng lặp này.
    """
    raise NotImplementedError("Viết vòng đánh giá — xem docstring")
