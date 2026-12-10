"""test_evaluate.py — Khung đánh giá chung phải ĐÚNG trước khi tin bất kỳ con số nào.

Graph giả: 3 user, 6 video, 2 khóa. Kết quả tính tay được.
    khóa 0 chứa video 0,1,2 · khóa 1 chứa video 3,4,5
    user 0: đã xem video 0, đăng ký khóa 0 · user 1: đã xem 3, đăng ký khóa 1
    user 2: đã xem 1, KHÔNG đăng ký khóa nào
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
from torch_geometric.data import HeteroData  # noqa: E402

from src.eval.evaluate import bootstrap_ci, evaluate_model  # noqa: E402
from src.eval.metrics import evaluate_all  # noqa: E402
from src.graph.sampling import CandidatePools, sample_negatives  # noqa: E402
from src.models.base import BaseRecommender  # noqa: E402


def toy_graph():
    g = HeteroData()
    g["student"].num_nodes, g["video"].num_nodes, g["course"].num_nodes = 3, 6, 2
    g["student", "watched", "video"].edge_index = torch.tensor([[0, 1, 2], [0, 3, 1]])
    g["student", "watched", "video"].edge_time = torch.tensor([1, 2, 3])
    g["student", "enrolled_in", "course"].edge_index = torch.tensor([[0, 1], [0, 1]])
    g["student", "enrolled_in", "course"].edge_time = torch.tensor([0, 0])
    g["course", "contains", "video"].edge_index = torch.tensor([[0, 0, 0, 1, 1, 1], [0, 1, 2, 3, 4, 5]])
    return g


class FixedScores(BaseRecommender):
    """Điểm cố định = -index video (video 0 tốt nhất) cho mọi user."""
    name = "fixed"

    def fit(self, train_graph, train_edges):
        pass

    def score(self, student_id, candidate_items):
        return [-float(v) for v in candidate_items]


def test_seen_videos_never_ranked():
    g = toy_graph()
    # user 0 xem lại video 0 (đã xem) KHÔNG được tính; GT = video 1
    per_user, _ = evaluate_model(FixedScores(), g, torch.tensor([[0], [1]]), torch.tensor([0]),
                                 k_values=[1], scopes=["global"], bootstrap_samples=0)
    # video 0 điểm cao nhất nhưng đã xem → top-1 phải là video 1 → hit
    assert per_user.iloc[0]["hitrate@1"] == 1.0


def test_metrics_match_reference_implementation():
    """Kết quả evaluate_model == gọi trực tiếp metrics.evaluate_all trên ranked tính tay."""
    g = toy_graph()
    targets = torch.tensor([[0, 0, 1], [2, 4, 5]])  # user0: {2,4} · user1: {5}
    per_user, summary = evaluate_model(FixedScores(), g, targets, torch.tensor([0, 1]),
                                       k_values=[1, 3], scopes=["global"], bootstrap_samples=0)
    ref0 = evaluate_all([1, 2, 3, 4, 5], {2, 4}, [1, 3])  # user 0 đã xem 0
    ref1 = evaluate_all([0, 1, 2, 4, 5], {5}, [1, 3])     # user 1 đã xem 3
    got = per_user.set_index("user")
    for k in ref0:
        assert got.loc[0, k] == pytest.approx(ref0[k])
        assert got.loc[1, k] == pytest.approx(ref1[k])
        assert summary["global"][k] == pytest.approx((ref0[k] + ref1[k]) / 2)


def test_enrolled_pool_excludes_other_courses_and_keeps_recall_denominator():
    g = toy_graph()
    targets = torch.tensor([[0, 0], [2, 4]])  # video 4 thuộc khóa 1 — user 0 không đăng ký
    per_user, summary = evaluate_model(FixedScores(), g, targets, torch.tensor([0]),
                                       k_values=[3], scopes=["enrolled_courses"], bootstrap_samples=0)
    row = per_user.iloc[0]
    assert row["pool_size"] == 2          # video 1, 2 (khóa 0, trừ video 0 đã xem)
    assert row["recall@3"] == 0.5         # trúng 2, KHÔNG trúng 4 → mẫu số vẫn là 2
    assert summary["enrolled_courses"]["recall_ceiling"] == 0.5


def test_empty_pool_user_scores_zero_not_crash():
    g = toy_graph()
    per_user, summary = evaluate_model(FixedScores(), g, torch.tensor([[2], [0]]), torch.tensor([2]),
                                       k_values=[5], scopes=["enrolled_courses"], bootstrap_samples=0)
    assert per_user.iloc[0]["pool_size"] == 0 and per_user.iloc[0]["recall@5"] == 0.0
    assert summary["enrolled_courses"]["n_users_empty_pool"] == 1


def test_batching_does_not_change_results():
    g = toy_graph()
    targets = torch.tensor([[0, 1, 2], [2, 5, 4]])
    users = torch.tensor([0, 1, 2])
    a, _ = evaluate_model(FixedScores(), g, targets, users, scopes=["global"], batch_size=1,
                          bootstrap_samples=0)
    b, _ = evaluate_model(FixedScores(), g, targets, users, scopes=["global"], batch_size=256,
                          bootstrap_samples=0)
    assert a.equals(b)


def test_pool_masks():
    p = CandidatePools(toy_graph())
    u = torch.tensor([0, 1, 2])
    assert p.seen_mask(u).sum(1).tolist() == [1, 1, 1]
    assert p.pool_mask(u, "enrolled_courses").sum(1).tolist() == [2, 2, 0]
    assert p.pool_mask(u, "global").sum(1).tolist() == [5, 5, 5]


def test_negatives_never_seen_and_reproducible():
    seen = torch.tensor([[0, 0, 1], [0, 1, 3]])
    g1 = torch.Generator().manual_seed(42)
    g2 = torch.Generator().manual_seed(42)
    n1 = sample_negatives(torch.tensor([0, 0, 1]), seen, 6, num_neg=5, generator=g1)
    n2 = sample_negatives(torch.tensor([0, 0, 1]), seen, 6, num_neg=5, generator=g2)
    assert torch.equal(n1, n2)
    assert not set(n1[:2].flatten().tolist()) & {0, 1}
    assert 3 not in n1[2].tolist()


def test_course_order_ranks_next_video_first():
    from src.models.course_order import CourseOrderRecommender
    g = toy_graph()
    g["course", "contains", "video"].edge_attr = torch.tensor([1, 2, 3, 1, 2, 3])
    m = CourseOrderRecommender()
    m.prepare(g)
    s = m.score_batch(torch.tensor([0, 1]))
    # user 0 xem video 0 (rank 1, khóa 0) → video 1 (kế tiếp) > video 2 > mọi video khóa khác
    assert s[0].argmax().item() in (0, 1) and s[0, 1] > s[0, 2] > s[0, 3:].max()
    # user 1 xem video 3 (rank 1, khóa 1) → video 4 điểm cao nhất ngoài chính nó
    assert s[1, 4] > s[1, 5] > s[1, :3].max()


def test_course_order_last_video_is_latest_and_deterministic():
    """Hồi quy (2026-11-11): `last[src] = dst` với chỉ số trùng cho kết quả ngẫu nhiên."""
    from src.models.course_order import CourseOrderRecommender
    g = toy_graph()
    w = g["student", "watched", "video"]
    # user 0 xem video 2 (t=9) SAU video 0 (t=1), cạnh muộn nằm TRƯỚC trong mảng
    w.edge_index = torch.tensor([[0, 0, 1, 2], [2, 0, 3, 1]])
    w.edge_time = torch.tensor([9, 1, 2, 3])
    g["course", "contains", "video"].edge_attr = torch.tensor([1, 2, 3, 1, 2, 3])
    for _ in range(20):
        m = CourseOrderRecommender()
        m.prepare(g)
        assert m._user_last_rank[0].item() == 3.0  # video 2 = rank 3 trong khóa 0


def test_popularity_counts_history_graph():
    from src.models.popularity import PopularityRecommender
    g = toy_graph()
    m = PopularityRecommender()
    m.prepare(g)
    s = m.score_batch(torch.tensor([0, 2]))
    assert s.shape == (2, 6) and torch.equal(s[0], s[1])
    assert s[0].tolist() == [1, 1, 0, 1, 0, 0]


def test_bootstrap_ci_contains_mean():
    import numpy as np
    v = np.array([0.0, 1.0] * 50)
    lo, hi = bootstrap_ci(v, 500, seed=0)
    assert lo <= 0.5 <= hi


def content_graph():
    """toy_graph + concept: video 0,2 chung concept hiếm (0); video 4 chỉ concept phổ biến (1);
    video 5 không có concept. User 0 xem video 0 · user 1 xem video 3 · user 2 xem video 1."""
    g = toy_graph()
    g["concept"].num_nodes = 3
    g["video", "covers", "concept"].edge_index = torch.tensor(
        [[0, 2, 0, 1, 2, 3, 4, 1], [0, 0, 1, 1, 1, 1, 1, 2]])
    return g


def test_content_based_ranks_shared_concept_first_and_is_cosine():
    from src.models.content_based import ContentBasedRecommender

    m = ContentBasedRecommender()
    m.fit(content_graph())
    s = m.score_batch(torch.tensor([0, 1, 2]))
    assert s.shape == (3, 6)
    # user 0 xem video 0 (concept 0,1) → video 2 (cũng 0,1) giống hệt → cosine ≈ 1, đứng đầu
    others = [1, 3, 4, 5]
    assert torch.isclose(s[0, 2], torch.tensor(1.0), atol=1e-4) and (s[0, 2] > s[0, others]).all()
    # video 5 không concept → chỉ còn phần phá hòa (≤ EPS)
    assert s[:, 5].abs().max() <= 1e-6
    assert m.n_no_concept == 1
    # mọi điểm nằm trong [0, 1 + EPS] (cosine của vector không âm)
    assert (s >= 0).all() and (s <= 1 + 1e-5).all()


def test_content_based_uses_history_graph_and_seen_excluded():
    """prepare(graph lịch sử khác) → hồ sơ đổi theo; qua evaluate_model video đã xem không được xếp."""
    from src.models.content_based import ContentBasedRecommender

    g = content_graph()
    m = ContentBasedRecommender()
    m.fit(g)
    before = m.score_batch(torch.tensor([1]))
    h = content_graph()
    # user 1: video 3 (concept {1}) → video 2 (concept {0,1}) — hồ sơ concept thật sự khác
    h["student", "watched", "video"].edge_index = torch.tensor([[0, 1, 2], [0, 2, 1]])
    m.prepare(h)
    assert not torch.allclose(before, m.score_batch(torch.tensor([1])))
    targets = torch.tensor([[0, 1], [2, 3]])
    per_user, _ = evaluate_model(m, h, targets, torch.tensor([0, 1]), k_values=[1, 5],
                                 scopes=["global"], bootstrap_samples=0)
    assert len(per_user) == 2


def test_fuse_topk_lambda_extremes_and_lexicographic():
    """Trộn điểm (methodology.md "Trộn điểm"): λ=0 → đúng thứ tự Course-order; None → R-GCN riêng;
    '0+' → video trong khóa neo (s_CO > EPS) theo Course-order trước, phần còn lại theo R-GCN; ngoài pool bị loại."""
    from src.eval.analysis import fuse_topk

    # video 0..5; 0 đã xem (ngoài pool); 1, 2 trong khóa neo (1/1, 1/2); 3..5 chỉ phá hòa phổ biến
    s_co = torch.tensor([[0.0, 1.0, 0.5, 3e-4, 2e-4, 1e-4]])
    s_rg = torch.tensor([[9.0, 0.0, 5.0, 1.0, 2.0, 8.0]])
    mask = torch.tensor([[False, True, True, True, True, True]])
    assert fuse_topk(s_co, s_rg, mask, 0, k=5) == [[1, 2, 3, 4, 5]]
    assert fuse_topk(s_co, s_rg, mask, None, k=5) == [[5, 2, 4, 3, 1]]
    assert fuse_topk(s_co, s_rg, mask, "0+", k=5) == [[1, 2, 5, 4, 3]]
    assert fuse_topk(s_co, s_rg, mask, 100.0, k=5) == [[5, 2, 4, 3, 1]]  # λ lớn → gần R-GCN
