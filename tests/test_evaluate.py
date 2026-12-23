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


def ltr_toy():
    """toy_graph + thứ tự chương; user 2 xem video 1 (rank 2) → video 0 nằm PHÍA SAU."""
    from src.models.course_order import CourseOrderRecommender
    g = toy_graph()
    g["course", "contains", "video"].edge_attr = torch.tensor([1, 2, 3, 1, 2, 3])
    co = CourseOrderRecommender()
    co.prepare(g)
    users = torch.tensor([0, 1, 2])
    mask = CandidatePools(g).pool_mask(users, "global")
    s_rg = torch.tensor([[0., 0, 1, 2, 3, 9],    # R-GCN user 0 thích video 5 > 4 > 3
                         [5., 4, 3, 0, 1, 2],
                         [7., 0, 1, 2, 3, 4]])
    return g, co, users, mask, co.score_batch(users), s_rg


def test_ltr_candidates_union_in_course_order_and_no_seen():
    from src.eval.analysis import ltr_candidates
    g, co, users, mask, s_co, s_rg = ltr_toy()
    cand = ltr_candidates(s_co, s_rg, mask, n=2)
    # user 0: Course-order top-2 = [1, 2] · R-GCN top-2 = [5, 4] → hợp, xếp theo thứ tự Course-order
    assert cand[0][:2].tolist() == [1, 2] and set(cand[0].tolist()) == {1, 2, 4, 5}
    for i, u in enumerate(users.tolist()):  # không bao giờ có video đã xem
        assert not set(cand[i].tolist()) & {0: {0}, 1: {3}, 2: {1}}[u]
    co_rank = {v: r for r, v in enumerate(torch.sort(s_co[0].masked_fill(~mask[0], -1e9), descending=True,
                                                     stable=True).indices.tolist())}
    assert [co_rank[v] for v in cand[0].tolist()] == sorted(co_rank[v] for v in cand[0].tolist())


def test_ltr_features_position_course_popularity_and_rgcn():
    import numpy as np

    from src.eval.analysis import LTR_FEATURES, ltr_candidates, ltr_features
    g, co, users, mask, s_co, s_rg = ltr_toy()
    cand = ltr_candidates(s_co, s_rg, mask, n=6)
    X = ltr_features(co, g, users, s_co, s_rg, mask, cand)
    col = {n: j for j, n in enumerate(LTR_FEATURES)}
    assert all(x.shape == (len(c), len(LTR_FEATURES)) for x, c in zip(X, cand))

    def f(i, v, name):
        return X[i][cand[i].tolist().index(v), col[name]]

    # user 0: neo = video 0 (khóa 0, rank 1); video 1 kế tiếp, video 2 cách 2, video 3 khác khóa
    assert (f(0, 1, "same_course"), f(0, 1, "delta"), f(0, 1, "d_next")) == (1, 1, 1)
    assert (f(0, 2, "delta"), f(0, 2, "d_2_5"), f(0, 2, "d_next")) == (2, 1, 0)
    assert (f(0, 3, "same_course"), f(0, 3, "delta"), f(0, 3, "d_behind")) == (0, 0, 0)
    assert f(0, 1, "co_score") == pytest.approx(float(s_co[0, 1]))
    # user 2: neo = video 1 (rank 2) → video 0 phía sau; không đăng ký nhưng ĐÃ XEM khóa 0
    assert (f(2, 0, "delta"), f(2, 0, "d_behind")) == (-1, 1)
    assert (f(2, 0, "in_enrolled"), f(2, 0, "in_watched_course"), f(2, 3, "in_watched_course")) == (0, 1, 0)
    assert (f(0, 2, "in_enrolled"), f(0, 4, "in_enrolled")) == (1, 0)
    # độ phổ biến từ graph lịch sử: video 0 có 1 lượt xem, video 2 chưa ai xem
    assert (f(2, 0, "log_pop"), f(0, 2, "log_pop")) == (pytest.approx(np.log(2)), 0)
    # R-GCN: video điểm cao nhất của user 0 (video 5) có log hạng = 0, z cao nhất
    assert f(0, 5, "rgcn_logrank") == 0 and f(0, 5, "rgcn_z") == max(f(0, v, "rgcn_z") for v in cand[0].tolist())


def test_ltr_features_ignore_scores_outside_history():
    """Đặc trưng chỉ phụ thuộc graph lịch sử + điểm trong pool: đổi điểm R-GCN của video ĐÃ XEM không đổi gì."""
    from src.eval.analysis import ltr_candidates, ltr_features
    g, co, users, mask, s_co, s_rg = ltr_toy()
    cand = ltr_candidates(s_co, s_rg, mask, n=6)
    X1 = ltr_features(co, g, users, s_co, s_rg, mask, cand)
    s2 = s_rg.clone()
    s2[0, 0] = 1e6  # video 0 user 0 đã xem → ngoài pool
    X2 = ltr_features(co, g, users, s_co, s2, mask, cand)
    assert all((a == b).all() for a, b in zip(X1, X2))


def test_ltr_topk_ties_follow_course_order():
    import numpy as np

    from src.eval.analysis import ltr_topk
    cand = [torch.tensor([7, 3, 9, 1])]  # đã xếp theo Course-order
    assert ltr_topk([np.array([0.5, 0.5, 0.9, 0.5])], cand, k=3) == [[9, 7, 3]]


def test_skipped_candidates_only_before_anchor_in_anchor_course_and_unseen():
    from src.eval.analysis import skipped_candidates
    g, co, users, *_ = ltr_toy()
    cand = skipped_candidates(co, g, users)
    # user 0: neo video 0 (rank 1) → không có bài trước · user 1: neo video 3 (rank 1 khóa 1) → rỗng
    # user 2: neo video 1 (rank 2 khóa 0) → chỉ video 0, cách neo 1
    assert [c[0].tolist() for c in cand] == [[], [], [0]]
    assert cand[2][1].tolist() == [1]
    # thêm lượt xem video 0 cho user 2 (TRƯỚC video 1) → video 0 bị loại vì đã xem
    w = g["student", "watched", "video"]
    w.edge_index = torch.cat([w.edge_index, torch.tensor([[2], [0]])], dim=1)
    w.edge_time = torch.cat([w.edge_time, w.edge_time.min().view(1) - 1])
    co.prepare(g)
    assert skipped_candidates(co, g, users)[2][0].tolist() == []


def test_skipped_order_ties_gap_then_index_and_random_expectation():
    import numpy as np

    from src.eval.analysis import skipped_order, skipped_random
    vids, gap = np.array([7, 3, 5, 9]), np.array([2, 2, 1, 4])
    assert skipped_order(np.zeros(4), gap, vids).tolist() == [5, 3, 7, 9]          # hòa điểm → gap → index
    assert skipped_order(-gap, gap, vids).tolist() == [5, 3, 7, 9]                  # luật gần neo nhất
    assert skipped_order(np.array([0., 0, 0, 1]), gap, vids).tolist()[0] == 9       # điểm cao nhất lên đầu
    assert skipped_random(4, 1) == (0.75, 0.75)
    assert skipped_random(2, 1) == (1.0, 1.0)
    assert skipped_random(5, 2) == (1 - 1 / 10, 0.6)
