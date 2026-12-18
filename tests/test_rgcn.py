"""test_rgcn.py — R-GCN phải đúng về HÌNH DẠNG và THIẾT KẾ trước khi tin số liệu.

Graph giả: 4 student, 6 video, 3 concept, 2 khóa (+ cạnh ngược như split.py tạo).
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
from torch_geometric.data import HeteroData  # noqa: E402
from torch_geometric.transforms import ToUndirected  # noqa: E402

from src.models.rgcn import RGCNRecommender  # noqa: E402

CFG = {"hidden_dim": 16, "num_layers": 2, "dropout": 0.0, "num_bases": None}


def toy_graph(watched=None, coverage=None):
    g = HeteroData()
    g["student"].num_nodes, g["video"].num_nodes = 4, 6
    g["concept"].num_nodes, g["course"].num_nodes = 3, 2
    w = watched if watched is not None else torch.tensor([[0, 0, 1, 1, 2], [0, 1, 0, 1, 3]])
    g["student", "watched", "video"].edge_index = w
    g["student", "watched", "video"].edge_time = torch.arange(w.size(1))
    if coverage is not None:  # RQ4 — split.py gắn TRƯỚC ToUndirected nên chiều ngược có bản sao
        g["student", "watched", "video"].coverage = coverage
    # video 5: KHÔNG ai xem, chỉ có concept 2 + khóa 1 → item cold-start
    g["video", "covers", "concept"].edge_index = torch.tensor([[0, 1, 3, 5], [0, 0, 1, 2]])
    g["student", "enrolled_in", "course"].edge_index = torch.tensor([[0, 1, 2], [0, 0, 1]])
    g["student", "enrolled_in", "course"].edge_time = torch.zeros(3, dtype=torch.long)
    g["course", "contains", "video"].edge_index = torch.tensor([[0, 0, 0, 1, 1, 1], [0, 1, 2, 3, 4, 5]])
    g["course", "contains", "video"].edge_attr = torch.tensor([1, 2, 3, 1, 2, 3])
    return ToUndirected()(g)


@pytest.fixture
def model():
    torch.manual_seed(0)
    m = RGCNRecommender(CFG)
    m.build(toy_graph())
    m.prepare(toy_graph())
    return m


def test_shapes_and_finite(model):
    s = model.score_batch(torch.tensor([0, 1, 2, 3]))
    assert s.shape == (4, 6) and torch.isfinite(s).all()
    assert len(model.edge_types) == 8  # 4 quan hệ + 4 chiều ngược


def test_aggregate_same_history_same_embedding(model):
    """Thiết kế 'aggregate': user 0 và 1 cùng lịch sử (video 0,1 + khóa 0) → embedding Y HỆT."""
    e = model._emb["student"]
    assert torch.allclose(e[0], e[1], atol=1e-6)
    assert not torch.allclose(e[0], e[2], atol=1e-4)  # user 2 lịch sử khác


def test_cold_start_video_has_informative_embedding(model):
    """Video 5 không ai xem vẫn có embedding (từ concept/khóa) → khác video 4 (không concept)."""
    v = model._emb["video"]
    assert v[5].abs().sum() > 0 and not torch.allclose(v[5], v[4], atol=1e-4)


def test_init_new_videos_course_mean_fallback_random_and_nothing_else_changes(model):
    """Video mới: hàng đầu vào = TB video cũ cùng khóa; cả khóa đều mới → TB mọi video cũ; tham số khác giữ nguyên."""
    from src.models.rgcn import init_new_videos
    g = toy_graph()
    before = {k: v.detach().clone() for k, v in model.encoder.state_dict().items()}
    e0 = before["emb.video"]
    assert init_new_videos(model, g, torch.tensor([5])) == 0
    e = model.encoder.emb["video"].detach()
    assert torch.allclose(e[5], (e0[3] + e0[4]) / 2, atol=1e-6)  # khóa 1 chứa 3, 4, 5
    assert torch.equal(e[:5], e0[:5])
    for k, v in model.encoder.state_dict().items():
        if k != "emb.video":
            assert torch.equal(v, before[k]), k
    assert init_new_videos(model, g, torch.tensor([3, 4, 5])) == 3  # cả khóa 1 mới → fallback
    e = model.encoder.emb["video"].detach()
    assert torch.allclose(e[3], e0[:3].mean(0), atol=1e-6) and torch.allclose(e[4], e[5])
    init_new_videos(model, g, torch.tensor([5]), how="random", seed=7)
    r1 = model.encoder.emb["video"].detach()[5].clone()
    init_new_videos(model, g, torch.tensor([5]), how="random", seed=7)
    assert torch.equal(r1, model.encoder.emb["video"].detach()[5])  # tất định theo seed
    model.prepare(g)
    assert torch.isfinite(model.score_batch(torch.tensor([0, 1, 2, 3]))).all()


def test_homogeneous_uses_single_relation():
    m = RGCNRecommender({**CFG, "homogeneous": True})
    m.build(toy_graph())
    assert m.name == "gcn_homogeneous"
    assert m.encoder.convs[0].num_relations == 1


def test_bpr_training_reduces_loss():
    """Loss BPR phải giảm trên graph giả — nếu không, có lỗi ở trainer/encoder."""
    torch.manual_seed(0)
    m = RGCNRecommender(CFG)
    g = toy_graph()
    sup = torch.tensor([[0, 1, 2, 2], [2, 2, 4, 5]])  # nhãn: KHÔNG trùng watched trong g
    m.fit(g, sup, val=None, train_config={"epochs": 60, "lr": 0.05, "batch_size": 4, "seed": 0})
    losses = [h["loss"] for h in m.history]
    assert losses[-1] < 0.5 * losses[0], f"loss không giảm: {losses[0]:.3f} → {losses[-1]:.3f}"


def test_early_stopping_restores_best_on_val():
    torch.manual_seed(0)
    m = RGCNRecommender(CFG)
    g = toy_graph()
    sup = torch.tensor([[0, 1, 2], [2, 2, 4]])
    val = (g, torch.tensor([[0, 2], [3, 5]]), torch.tensor([0, 2]))
    s = m.fit(g, sup, val=val, train_config={"epochs": 15, "lr": 0.05, "batch_size": 4,
                                             "early_stop_patience": 3, "seed": 0})
    assert m.train_summary["best_epoch"] is not None
    assert len(m.history) <= 15 and s is None  # fit không trả về; tóm tắt nằm ở train_summary


def test_prepare_uses_history_without_changing_parameters(model):
    before = [p.clone() for p in model.encoder.parameters()]
    # lịch sử mới: user 3 xem video 3 → user 3 phải đổi embedding, tham số giữ nguyên
    e_old = model._emb["student"][3].clone()
    model.prepare(toy_graph(torch.tensor([[0, 0, 1, 1, 2, 3], [0, 1, 0, 1, 3, 3]])))
    assert not torch.allclose(model._emb["student"][3], e_old)
    assert all(torch.equal(a, b) for a, b in zip(before, model.encoder.parameters()))


def test_course_hard_negatives_same_course_and_unseen():
    """Hard negative (ratio 1): cùng khóa với positive, KHÔNG trùng video user đã xem."""
    from src.graph.sampling import CourseNegativeSampler

    g = toy_graph()
    seen = g["student", "watched", "video"].edge_index
    sampler = CourseNegativeSampler(g, hard_ratio=1.0)
    gen = torch.Generator().manual_seed(0)
    # user 0 xem video 0,1 (khóa 0 = {0,1,2}) → hard negative của positive video 1 phải là video 2.
    # Mỗi lần thử trúng xác suất 1/3 → sau 10 lần, ~2% rơi về ngẫu nhiên (video khóa khác, chưa xem).
    users, items = torch.tensor([0] * 50), torch.tensor([1] * 50)
    neg = sampler(users, items, seen, num_neg=2, generator=gen)
    assert neg.shape == (50, 2) and set(neg.flatten().tolist()) <= {2, 3, 4, 5}
    assert (neg == 2).float().mean() > 0.9 and sampler.last_hard_fraction > 0.9
    # user 2 xem video 3 (khóa 1 = {3,4,5}) → negative ∈ {4,5}, cả hai đều xuất hiện
    neg = sampler(torch.tensor([2] * 200), torch.tensor([3] * 200), seen, 1, gen)
    assert set(neg.flatten().tolist()) == {4, 5}


def test_hard_negative_falls_back_when_course_exhausted():
    """User đã xem HẾT khóa → không có hard negative → rơi về ngẫu nhiên (vẫn chưa xem)."""
    from src.graph.sampling import CourseNegativeSampler

    seen = torch.tensor([[0, 0, 0], [0, 1, 2]])  # user 0 xem trọn khóa 0
    g = toy_graph(watched=seen)
    sampler = CourseNegativeSampler(g, hard_ratio=1.0)
    neg = sampler(torch.tensor([0] * 30), torch.tensor([0] * 30), seen, 1,
                  torch.Generator().manual_seed(0))
    assert set(neg.flatten().tolist()) <= {3, 4, 5}
    assert sampler.last_hard_fraction == 0.0


def test_hard_neg_ratio_zero_matches_random_sampler():
    """ratio 0 → y hệt sample_negatives (mốc W04 tái lập được)."""
    from src.graph.sampling import CourseNegativeSampler, sample_negatives

    g = toy_graph()
    seen = g["student", "watched", "video"].edge_index
    u, v = torch.tensor([0, 1, 2]), torch.tensor([0, 1, 3])
    a = CourseNegativeSampler(g, 0.0)(u, v, seen, 3, torch.Generator().manual_seed(7))
    b = sample_negatives(u, seen, 6, 3, torch.Generator().manual_seed(7))
    assert torch.equal(a, b)


def test_course_sequence_edges_follow_rank_within_course():
    """next_in_course: nối theo chapter_rank TRONG khóa, không nối qua ranh giới hai khóa."""
    from src.models.rgcn import course_sequence_edges

    e = course_sequence_edges(toy_graph())
    assert set(zip(*e.tolist())) == {(0, 1), (1, 2), (3, 4), (4, 5)}  # không có (2, 3)
    # thứ tự cạnh lộn xộn + video 1 thuộc cả hai khóa → vẫn đúng theo rank
    g = toy_graph()
    c = g["course", "contains", "video"]
    c.edge_index = torch.tensor([[1, 0, 0, 1, 0], [3, 2, 0, 1, 1]])
    c.edge_attr = torch.tensor([1, 3, 1, 2, 2])  # khóa 0: 0→1→2 · khóa 1: 3→1
    assert set(zip(*course_sequence_edges(g).tolist())) == {(0, 1), (1, 2), (3, 1)}


def test_next_in_course_adds_two_relations_and_off_is_unchanged():
    """Cờ bật → 10 quan hệ, embedding đổi; cờ tắt → y hệt mô hình cũ (mốc tái lập)."""
    torch.manual_seed(0)
    base = RGCNRecommender(CFG)
    base.build(toy_graph())
    torch.manual_seed(0)
    off = RGCNRecommender({**CFG, "next_in_course": False})
    off.build(toy_graph())
    torch.manual_seed(0)
    on = RGCNRecommender({**CFG, "next_in_course": True})
    on.build(toy_graph())
    assert len(on.edge_types) == 10 and len(off.edge_types) == 8
    g, users = toy_graph(), torch.arange(4)
    for m in (base, off, on):
        m.prepare(g)
    assert torch.equal(base.score_batch(users), off.score_batch(users))
    # video 2 và 4 cùng không ai xem; bật cạnh thứ tự → video 2 nhận tin từ video 1 (user 0 đã xem)
    assert not torch.allclose(on._emb["video"][2], off._emb["video"][2], atol=1e-5)


def test_recent_k_mask_keeps_latest_per_student():
    """recent_k_mask: K cạnh MUỘN NHẤT mỗi student, hòa thời gian → video lớn hơn; bất biến thứ tự."""
    from src.models.rgcn import recent_k_mask

    s = torch.tensor([0, 0, 0, 1, 1, 0, 2])
    t = torch.tensor([1, 5, 3, 2, 2, 5, 9])
    v = torch.tensor([10, 11, 12, 13, 14, 15, 16])
    keep = recent_k_mask(s, t, v, 2)
    # user 0: t=5 (video 11, 15) → giữ cả hai · user 1: hòa t=2 → chỉ K=2 nên giữ cả 13, 14 · user 2: 16
    assert keep.tolist() == [False, True, False, True, True, True, True]
    assert recent_k_mask(s, t, v, 1).tolist() == [False, False, False, False, True, True, True]
    perm = torch.randperm(len(s), generator=torch.Generator().manual_seed(0))
    assert torch.equal(recent_k_mask(s[perm], t[perm], v[perm], 2), keep[perm])


def test_recent_k_ignores_old_history():
    """K=2: user 1 = user 0 + một video CŨ HƠN → embedding Y HỆT; tắt recent_k → khác nhau."""
    # (user, video) theo thứ tự thời gian (edge_time = vị trí): video 4 của user 1 là cũ nhất
    w = torch.tensor([[1, 0, 0, 1, 1, 2], [4, 0, 1, 0, 1, 3]])
    g = toy_graph(watched=w)
    embs = {}
    for k in (2, None):
        torch.manual_seed(0)
        m = RGCNRecommender({**CFG, "recent_k": k})
        m.build(g)
        m.prepare(g)
        embs[k] = m._emb["student"]
    assert torch.allclose(embs[2][0], embs[2][1], atol=1e-6)
    assert not torch.allclose(embs[None][0], embs[None][1], atol=1e-4)


def test_relations_filter_keeps_only_named_and_reverse():
    """RQ1: relations=[watched] → chỉ watched + rev_watched; video cold-start (5) mất tín hiệu nội dung."""
    torch.manual_seed(0)
    m = RGCNRecommender({**CFG, "relations": ["watched"]})
    g = toy_graph()
    m.build(g)
    assert {et[1] for et in m.edge_types} == {"watched", "rev_watched"} and len(m.edge_types) == 2
    m.prepare(g)
    assert m.score_batch(torch.arange(4)).shape == (4, 6)
    full = RGCNRecommender(CFG)
    full.build(g)
    full.prepare(g)
    assert len(full.edge_types) == 8
    with pytest.raises(AssertionError):
        RGCNRecommender({**CFG, "relations": ["khong_co"]}).build(g)


# Cạnh mặc định: (0,0) (0,1) (1,0) (1,1) (2,3). User 0 xem KỸ, user 1 xem LƯỚT cùng 2 video; 0.5 đúng ngưỡng → full.
COV = torch.tensor([0.9, 0.5, 0.2, 0.1, 0.7])


def test_split_watched_partitions_by_threshold_and_keeps_original():
    """RQ4: watched → full (c ≥ ngưỡng) + partial, cả chiều ngược; graph gốc không bị sửa."""
    from src.models.rgcn import split_watched

    g = toy_graph(coverage=COV)
    g2 = split_watched(g, 0.5)
    full = g2["student", "watched_full", "video"].edge_index
    part = g2["student", "watched_partial", "video"].edge_index
    assert set(zip(*full.tolist())) == {(0, 0), (0, 1), (2, 3)}
    assert set(zip(*part.tolist())) == {(1, 0), (1, 1)}
    assert torch.equal(g2["video", "rev_watched_full", "student"].edge_index, full.flip(0))
    assert torch.equal(g2["video", "rev_watched_partial", "student"].edge_index, part.flip(0))
    assert ("student", "watched", "video") not in g2.edge_types
    assert ("student", "watched", "video") in g.edge_types and g["student", "watched", "video"].num_edges == 5
    with pytest.raises(ValueError, match="coverage"):
        split_watched(toy_graph(), 0.5)


def test_watch_split_adds_relations_and_separates_full_from_partial():
    """Bật cờ → 10 quan hệ; user 0 (kỹ) ≠ user 1 (lướt) dù cùng video. Tắt → y hệt mốc (embedding trùng)."""
    g, users = toy_graph(coverage=COV), torch.arange(4)
    ms = {}
    for ws in (None, 0.5):
        torch.manual_seed(0)
        ms[ws] = RGCNRecommender({**CFG, "watch_split": ws})
        ms[ws].build(g)
        ms[ws].prepare(g)
    assert len(ms[0.5].edge_types) == 10 and len(ms[None].edge_types) == 8
    e_on, e_off = ms[0.5]._emb["student"], ms[None]._emb["student"]
    assert torch.allclose(e_off[0], e_off[1], atol=1e-6)
    assert not torch.allclose(e_on[0], e_on[1], atol=1e-4)
    torch.manual_seed(0)
    base = RGCNRecommender(CFG)
    base.build(g)
    base.prepare(g)
    assert torch.equal(base.score_batch(users), ms[None].score_batch(users))
    with pytest.raises(ValueError):
        RGCNRecommender({**CFG, "watch_split": 0.5, "recent_k": 5})


def test_lightgcn_propagation_matches_pyg_reference():
    """Lan truyền tự viết = torch_geometric.nn.models.LightGCN (cùng trọng số, cùng graph)."""
    from torch_geometric.nn.models import LightGCN

    from src.models.lightgcn import LightGCNRecommender

    torch.manual_seed(0)
    g = toy_graph()
    m = LightGCNRecommender({"hidden_dim": 8, "num_layers": 2})
    m.build(g)
    m.prepare(g)
    ref = LightGCN(num_nodes=4 + 6, embedding_dim=8, num_layers=2)
    ref.embedding.weight.data.copy_(m.encoder.emb.data)
    w = g["student", "watched", "video"].edge_index
    ei = torch.cat([torch.stack([w[0], w[1] + 4]), torch.stack([w[1] + 4, w[0]])], 1)
    out = ref.get_embedding(ei)
    assert torch.allclose(out[:4], m._emb["student"], atol=1e-6)
    assert torch.allclose(out[4:], m._emb["video"], atol=1e-6)
    s = m.score_batch(torch.arange(4))
    assert s.shape == (4, 6) and torch.isfinite(s).all()


def test_lightgcn_trains_with_shared_trainer():
    """Dùng chung Trainer: loss giảm, đánh giá val mỗi epoch, giữ trọng số epoch tốt nhất."""
    from src.models.lightgcn import LightGCNRecommender

    torch.manual_seed(0)
    g = toy_graph()
    m = LightGCNRecommender({"hidden_dim": 8, "num_layers": 2})
    m.build(g)
    sup = torch.tensor([[0, 1, 2], [2, 2, 4]])
    m.fit(g, sup, val=(g, torch.tensor([[3], [5]]), torch.tensor([3])),
          train_config={"epochs": 30, "lr": 0.05, "batch_size": 8, "early_stop_patience": 100,
                        "weight_decay": 0.0, "seed": 0})
    losses = [h["loss"] for h in m.history]
    assert losses[-1] < losses[0] and "val_recall@10" in m.history[0]
    assert m.train_summary["best_epoch"] is not None


def test_rewire_keeps_degrees_no_duplicates_and_is_deterministic():
    """Đồ thị xáo trộn (methodology "Đồ thị xáo trộn"): giữ bậc hai đầu, không cạnh trùng, xác định theo seed."""
    from src.models.rgcn import rewire_degree_preserving

    g = torch.Generator().manual_seed(0)
    ei = torch.unique(torch.stack([torch.randint(0, 30, (400,), generator=g),
                                   torch.randint(0, 40, (400,), generator=g)]), dim=1)
    a, _ = rewire_degree_preserving(ei, 7)
    b, _ = rewire_degree_preserving(ei[:, torch.randperm(ei.size(1), generator=g)], 7)  # thứ tự lưu khác
    assert torch.equal(a, b)
    assert torch.unique(a, dim=1).size(1) == a.size(1) == ei.size(1)
    for side in (0, 1):
        assert torch.equal(torch.bincount(a[side], minlength=40), torch.bincount(ei[side], minlength=40))
    same = len(set(map(tuple, a.T.tolist())) & set(map(tuple, ei.T.tolist())))
    assert same < ei.size(1) // 2  # thật sự đã nối lại
    assert not torch.equal(a, rewire_degree_preserving(ei, 8)[0])


def test_shuffle_static_only_touches_covers_contains_and_keeps_original():
    from src.models.rgcn import shuffle_static

    g = toy_graph()
    before = {et: g[et].edge_index.clone() for et in g.edge_types}
    g2 = shuffle_static(g, 3)
    assert all(torch.equal(before[et], g[et].edge_index) for et in g.edge_types)  # bản gốc không đổi
    for et in g.edge_types:
        if et[1] in ("watched", "rev_watched", "enrolled_in", "rev_enrolled_in"):
            assert torch.equal(g2[et].edge_index, g[et].edge_index)
    for et in [("video", "covers", "concept"), ("course", "contains", "video")]:
        rev = (et[2], "rev_" + et[1], et[0])
        if rev in g2.edge_types:
            assert torch.equal(g2[rev].edge_index, g2[et].edge_index.flip(0))
