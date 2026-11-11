"""evaluate.py — Full ranking trên candidate pool, dùng chung cho MỌI model.

Đây là nơi đảm bảo so sánh CÔNG BẰNG: mọi model (baseline lẫn R-GCN) đi qua
đúng hàm này, cùng candidate pool, cùng ground truth, cùng metric.

KHÔNG dùng sampled metrics (vd 1 positive + 99 negative) — Krichene & Rendle
(2020) chỉ ra chúng có thể đảo thứ hạng giữa các model. Dùng full ranking.

Luồng (theo lô user):
    model.prepare(history_graph)                       # lịch sử của giai đoạn đang chấm
    scores = model.score_batch(users)                  # [B, N]  (model không biết pool)
    mask   = pools.pool_mask(users, scope)             # pool & ~đã xem
    ranked = sort(scores, giảm dần) chỉ trong mask    # hòa điểm → index nhỏ trước (tái lập)
    metric = metrics.evaluate_all(ranked, gt, K)       # công thức DUY NHẤT, đã có test

Quy ước:
    - Chỉ chấm user trong `eval_users` (warm users từ split.pt).
    - Recall dùng MẪU SỐ = toàn bộ ground truth của user, kể cả video NGOÀI pool → pool hẹp
      lộ rõ trần Recall (không "ăn gian" bằng cách bỏ positive ngoài pool).
    - Video ĐÃ XEM trong lịch sử không bao giờ được xếp hạng.

Đầu ra: per_user (DataFrame, một dòng / user / pool) + summary (mean, bootstrap CI 95%).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.graph.sampling import CandidatePools
from src.graph.schema import STUDENT, VIDEO, WATCHED

from .metrics import evaluate_all


def _ground_truth(targets: torch.Tensor, users: torch.Tensor) -> dict[int, set[int]]:
    keep = torch.isin(targets[0], users)
    gt: dict[int, set[int]] = {int(u): set() for u in users}
    for u, v in zip(targets[0, keep].tolist(), targets[1, keep].tolist()):
        gt[u].add(v)
    return gt


def bootstrap_ci(values: np.ndarray, n_samples: int = 1000, seed: int = 42,
                 alpha: float = 0.05) -> tuple[float, float]:
    """Khoảng tin cậy (1-alpha) của trung bình bằng bootstrap theo user."""
    if len(values) == 0 or n_samples <= 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_samples, len(values)))
    means = values[idx].mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def evaluate_model(model, history_graph, targets: torch.Tensor, eval_users: torch.Tensor,
                   k_values=(5, 10, 20), scopes=("global",), batch_size: int = 256,
                   bootstrap_samples: int = 1000, seed: int = 42):
    """Chấm một model trên MỘT giai đoạn (val hoặc test).

    Args:
        model: BaseRecommender đã fit().
        history_graph: graph lịch sử của giai đoạn (split.pt → graphs["val"/"test"]).
        targets: [2, E] cặp (student, video) cần dự đoán (split.pt → targets["val"/"test"]).
        eval_users: user được chấm (split.pt → warm["val"/"test"]).
    Returns:
        (per_user: DataFrame, summary: dict {scope: {metric: mean, metric_ci: [lo, hi]}, ...})
    """
    k_values = sorted(int(k) for k in k_values)
    k_max = k_values[-1]
    model.prepare(history_graph)
    pools = CandidatePools(history_graph)
    n_items = history_graph[VIDEO].num_nodes
    eval_users = torch.as_tensor(eval_users).long().sort().values
    gt = _ground_truth(targets, eval_users)

    # Đặc trưng user/video để phân tích sau (RQ3, cold-start) — chỉ từ LỊCH SỬ
    w = history_graph[WATCHED].edge_index
    n_hist = torch.bincount(w[0], minlength=history_graph[STUDENT].num_nodes)
    item_seen_any = torch.zeros(n_items, dtype=torch.bool)
    item_seen_any[w[1]] = True  # video đã có ai xem trong lịch sử; False = item cold-start
    has_enroll = torch.zeros(history_graph[STUDENT].num_nodes, dtype=torch.bool)
    has_enroll[pools.users_with_enrollment()] = True

    rows, topk_items = [], {s: [] for s in scopes}
    for start in range(0, len(eval_users), batch_size):
        users = eval_users[start:start + batch_size]
        scores = model.score_batch(users).float()
        assert scores.shape == (len(users), n_items), f"score_batch sai kích thước {tuple(scores.shape)}"
        assert torch.isfinite(scores).all(), "score_batch có NaN/inf"
        for scope in scopes:
            mask = pools.pool_mask(users, scope)
            s = scores.masked_fill(~mask, float("-inf"))
            # sort ỔN ĐỊNH: hòa điểm → video index nhỏ trước (kết quả tái lập được)
            order = torch.sort(s, dim=1, descending=True, stable=True).indices[:, :k_max]
            valid = torch.gather(mask, 1, order)  # pool nhỏ hơn K → bỏ phần ngoài pool
            for i, u in enumerate(users.tolist()):
                ranked = order[i][valid[i]].tolist()
                g = gt[u]
                m = evaluate_all(ranked, g, k_values)
                m.update({
                    "user": u, "scope": scope, "n_history": int(n_hist[u]), "n_gt": len(g),
                    "n_gt_cold_item": sum(1 for v in g if not item_seen_any[v]),
                    "n_gt_in_pool": int(mask[i, list(g)].sum()) if g else 0,
                    "pool_size": int(mask[i].sum()), "has_enrollment": bool(has_enroll[u]),
                })
                rows.append(m)
                topk_items[scope].extend(ranked[:10])

    per_user = pd.DataFrame(rows)
    metric_cols = [c for c in per_user.columns if "@" in c]
    summary = {}
    for scope in scopes:
        d = per_user[per_user["scope"] == scope]
        out = {"n_users": int(len(d)),
               "n_users_empty_pool": int((d["pool_size"] == 0).sum()),
               "recall_ceiling": float(d["n_gt_in_pool"].sum() / max(d["n_gt"].sum(), 1)),
               "item_coverage@10": len(set(topk_items[scope])) / n_items}
        for c in metric_cols:
            vals = d[c].to_numpy(dtype=float)
            out[c] = float(vals.mean())
            out[c + "_ci95"] = bootstrap_ci(vals, bootstrap_samples, seed)
        summary[scope] = out
    return per_user, summary
