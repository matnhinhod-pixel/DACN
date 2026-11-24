"""test_explain.py — Giải thích phải CÓ THẬT trong graph lịch sử (correctness) trước khi đo fidelity.

Graph giả (+ cạnh ngược như split.py):
    watched : s0→v0, s0→v1 · s1→v0, s1→v2 · s2→v3
    covers  : v0–c0, v2–c0, v1–c1, v4–c1, v5–c2
    contains: k0 = {v0, v1, v2} · k1 = {v3, v4, v5}
    enrolled: s0→k1 · s2→k1
"""

from pathlib import Path as FsPath

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
from torch_geometric.data import HeteroData  # noqa: E402
from torch_geometric.transforms import ToUndirected  # noqa: E402

from src.eval.explain import (Path, PathFinder, path_edges_both_directions, remove_edges,  # noqa: E402
                              sample_paths, verify_path)
from src.graph.schema import COURSE_CONTAINS_VIDEO, ENROLLED_IN, VIDEO_COVERS_CONCEPT, WATCHED  # noqa: E402

REV_WATCHED = ("video", "rev_watched", "student")


def toy_graph(watched=None):
    g = HeteroData()
    g["student"].num_nodes, g["video"].num_nodes = 3, 6
    g["concept"].num_nodes, g["course"].num_nodes = 3, 2
    w = watched if watched is not None else torch.tensor([[0, 0, 1, 1, 2], [0, 1, 0, 2, 3]])
    g[WATCHED].edge_index = w
    g[WATCHED].edge_time = torch.arange(w.size(1))
    g[VIDEO_COVERS_CONCEPT].edge_index = torch.tensor([[0, 2, 1, 4, 5], [0, 0, 1, 1, 2]])
    g[ENROLLED_IN].edge_index = torch.tensor([[0, 2], [1, 1]])
    g[ENROLLED_IN].edge_time = torch.zeros(2, dtype=torch.long)
    g[COURSE_CONTAINS_VIDEO].edge_index = torch.tensor([[0, 0, 0, 1, 1, 1], [0, 1, 2, 3, 4, 5]])
    g[COURSE_CONTAINS_VIDEO].edge_attr = torch.tensor([1, 2, 3, 1, 2, 3])
    return ToUndirected()(g)


def edges_of(paths):
    return {p.edges for p in paths}


def test_find_paths_exact_on_toy_graph():
    f = PathFinder(toy_graph())
    p = f.find_paths(0, 2)  # s0 → v2
    assert edges_of(p["P1_concept"]) == {((WATCHED, 0, 0), (VIDEO_COVERS_CONCEPT, 0, 0), (VIDEO_COVERS_CONCEPT, 2, 0))}
    assert edges_of(p["P2_same_course"]) == {
        ((WATCHED, 0, 0), (COURSE_CONTAINS_VIDEO, 0, 0), (COURSE_CONTAINS_VIDEO, 0, 2)),
        ((WATCHED, 0, 1), (COURSE_CONTAINS_VIDEO, 0, 1), (COURSE_CONTAINS_VIDEO, 0, 2))}
    assert p["P3_enrolled"] == []  # s0 chỉ đăng ký k1, v2 thuộc k0
    assert edges_of(p["P4_collaborative"]) == {((WATCHED, 0, 0), (WATCHED, 1, 0), (WATCHED, 1, 2))}

    q = f.find_paths(0, 4)  # s0 → v4: concept c1 qua v1 · khóa đăng ký k1 · không ai xem v4
    assert len(q["P1_concept"]) == 1 and q["P2_same_course"] == [] and q["P4_collaborative"] == []
    assert edges_of(q["P3_enrolled"]) == {((ENROLLED_IN, 0, 1), (COURSE_CONTAINS_VIDEO, 1, 4))}


def test_every_found_path_is_correct():
    g = toy_graph()
    f = PathFinder(g)
    for s in range(3):
        for v in range(6):
            for paths in f.find_paths(s, v).values():
                for p in paths:
                    assert p.student == s and p.video == v and verify_path(g, p)


def test_collaborative_path_never_uses_the_student_itself():
    f = PathFinder(toy_graph())
    for paths in f.find_paths(1, 1).values():   # s1 → v1: s0 xem cả v0 và v1
        for p in paths:
            if p.kind == "P4_collaborative":
                assert p.edges[1][1] != 1


def test_verify_rejects_fake_disconnected_wrong_end_and_one_direction():
    g = toy_graph()
    real = PathFinder(g).find_paths(0, 2)["P1_concept"][0]
    assert verify_path(g, real)
    fake = Path("P1_concept", 0, 2, ((WATCHED, 0, 3), (VIDEO_COVERS_CONCEPT, 3, 0), (VIDEO_COVERS_CONCEPT, 2, 0)))
    assert not verify_path(g, fake)                       # s0 chưa xem v3
    broken = Path("P1_concept", 0, 2, ((WATCHED, 0, 0), (VIDEO_COVERS_CONCEPT, 1, 1), (VIDEO_COVERS_CONCEPT, 2, 0)))
    assert not verify_path(g, broken)                     # cạnh có thật nhưng KHÔNG nối liền
    assert not verify_path(g, Path(real.kind, 0, 5, real.edges))  # sai điểm cuối
    g1 = toy_graph()
    ei = g1[REV_WATCHED].edge_index
    g1[REV_WATCHED].edge_index = ei[:, ~((ei[0] == 0) & (ei[1] == 0))]  # bỏ CHỈ chiều ngược v0→s0
    assert not verify_path(g1, real)


def test_paths_follow_history_graph():
    """Graph lịch sử không có s1→v0 → mất đường cộng tác qua s1; đường khác không đổi."""
    g = toy_graph(watched=torch.tensor([[0, 0, 1, 2], [0, 1, 2, 3]]))
    p = PathFinder(g).find_paths(0, 2)
    assert p["P4_collaborative"] == [] and len(p["P2_same_course"]) == 2


def test_sample_paths_random_bounded_and_reproducible():
    f = PathFinder(toy_graph())
    p = f.find_paths(0, 2)
    a, b = sample_paths(p, 1, seed=7), sample_paths(p, 1, seed=7)
    assert a == b
    for k in p:
        assert len(a[k]) == min(1, len(p[k])) and set(a[k]) <= set(p[k])


def test_remove_edges_both_directions_and_original_untouched():
    g = toy_graph()
    path = PathFinder(g).find_paths(0, 2)["P4_collaborative"][0]
    n0 = g[WATCHED].edge_index.size(1)
    h = remove_edges(g, path_edges_both_directions(path))
    assert h[WATCHED].edge_index.size(1) == n0 - 3 and h[REV_WATCHED].edge_index.size(1) == n0 - 3
    assert h[WATCHED].edge_time.size(0) == n0 - 3            # thuộc tính cạnh cắt cùng
    assert g[WATCHED].edge_index.size(1) == n0                # graph gốc không đổi
    assert not verify_path(h, path)


SPLIT = FsPath(__file__).resolve().parents[1] / "data/processed/splits/split.pt"


@pytest.mark.skipif(not SPLIT.exists(), reason="chưa có data/processed/splits/split.pt")
def test_real_history_graph_paths_are_correct():
    """Dữ liệu thật: 30 cặp (user, video GT) test ngẫu nhiên — mọi đường tìm được đều có thật."""
    sp = torch.load(SPLIT, weights_only=False)
    g = sp["graphs"]["test"]
    f = PathFinder(g)
    t = sp["targets"]["test"]
    idx = torch.randperm(t.size(1), generator=torch.Generator().manual_seed(0))[:30]
    n_paths = 0
    for i in idx.tolist():
        s, v = int(t[0, i]), int(t[1, i])
        for paths in sample_paths(f.find_paths(s, v), 3, seed=0).values():
            for p in paths:
                assert verify_path(g, p)
                n_paths += 1
    assert n_paths > 0


# ---------------------------------------------------------------- fidelity (deletion test)
def toy_model(g):
    from src.models.rgcn import RGCNRecommender

    torch.manual_seed(0)
    m = RGCNRecommender({"hidden_dim": 8, "num_layers": 2, "dropout": 0.0})
    m.build(g)
    m.encoder.eval()
    return m


def full_score(m, g, s, v):
    with torch.no_grad():
        e = m.encode(g)
    return float((e["student"][s] * e["video"][v]).sum())


def test_subgraph_score_equals_full_graph_before_and_after_deletion():
    """2 lớp R-GCN → đồ thị con 2 bước quanh {s, v} cho điểm TRÙNG toàn graph; xóa typed = remove_edges."""
    from src.eval.explain import Fidelity

    g = toy_graph()
    m = toy_model(g)
    fid = Fidelity(m, g)
    f = PathFinder(g)
    for s, v in [(0, 2), (0, 4), (1, 1), (2, 5)]:
        assert abs(fid.score(s, v) - full_score(m, g, s, v)) < 1e-5
        for paths in f.find_paths(s, v).values():
            for p in paths:
                drop = path_edges_both_directions(p)
                keep = fid.keep_mask(fid.keys_of(drop))
                assert int((~keep).sum()) == 2 * len(p.edges)     # mỗi cạnh xóa đúng 2 chiều
                assert abs(fid.score(s, v, keep) - full_score(m, remove_edges(g, drop), s, v)) < 1e-5


def test_rank_matches_evaluation_ranking():
    from src.eval.analysis import ranks_and_topk
    from src.eval.explain import Fidelity

    g = toy_graph()
    m = toy_model(g)
    fid = Fidelity(m, g)
    rank, _ = ranks_and_topk(m, g, torch.arange(3))
    for s in range(3):
        for v in range(6):
            if rank[s, v] < 10**9:  # video chưa xem
                assert fid.rank(s, v) == int(rank[s, v])


def test_controls_same_relations_local_disjoint_and_reproducible():
    import random

    from src.eval.explain import Fidelity

    # thêm s2→v0, s2→v1 để vùng tính toán có đủ cạnh watched cho đối chứng của đường cộng tác (3 cạnh)
    g = toy_graph(watched=torch.tensor([[0, 0, 1, 1, 2, 2, 2], [0, 1, 0, 2, 3, 0, 1]]))
    fid = Fidelity(toy_model(g), g)
    p = PathFinder(g).find_paths(0, 2)["P4_collaborative"][0]
    own = set(fid.keys_of(path_edges_both_directions(p)).tolist())
    region = set(fid.region_edges(0, 2).tolist())
    region_keys = {int(fid.key[i]) for i in region}
    want = sorted([fid.rel[et] for et, _, _ in p.edges] + [fid.rel[rev_type(et)] for et, _, _ in p.edges])
    ctrl = fid.controls(p, 5, random.Random(1))
    assert ctrl and [c.tolist() for c in ctrl] == [c.tolist() for c in fid.controls(p, 5, random.Random(1))]
    for keys in ctrl:
        ks = keys.tolist()
        assert not (set(ks) & own)                                  # không đụng cạnh của đường
        forward = ks[0::2]
        assert set(forward) <= region_keys                          # cục bộ: trong vùng 2 bước
        rels = sorted(int(k) // (fid.N * fid.N) for k in ks)
        assert rels == want                                         # cùng loại quan hệ (cả hai chiều)
        fid.keep_mask(keys)                                         # mọi cạnh (kể cả chiều ngược) có thật


def rev_type(et):
    from src.eval.explain import rev_type as r
    return r(et)


def test_region_is_exactly_the_computation_graph():
    """Mọi cạnh NGOÀI vùng đối chứng không đổi điểm khi xóa; mọi cạnh của đường nằm TRONG vùng."""
    from src.eval.explain import Fidelity

    g = toy_graph()
    fid = Fidelity(toy_model(g), g)
    s, v = 0, 2
    region = set(fid.region_edges(s, v).tolist())
    base = fid.score(s, v)
    for i in range(fid.ei.size(1)):
        if i not in region:
            keep = torch.ones(fid.ei.size(1), dtype=torch.bool)
            keep[i] = False
            assert abs(fid.score(s, v, keep) - base) < 1e-6
    for paths in PathFinder(g).find_paths(s, v).values():
        for p in paths:
            ks = set(fid.keys_of(path_edges_both_directions(p)).tolist())
            fwd = {int(fid.key[i]) for i in region}
            assert any(k in fwd for k in ks)


def test_matched_controls_replace_anchor_edges_with_same_endpoint():
    """Đối chứng chặt: cạnh chạm student → cạnh cùng loại khác của CHÍNH student; chạm video → của CHÍNH video."""
    import random

    from src.eval.explain import Fidelity

    g = toy_graph(watched=torch.tensor([[0, 0, 0, 1, 1, 2, 2, 2], [0, 1, 4, 0, 2, 3, 0, 2]]))
    fid = Fidelity(toy_model(g), g)
    p = PathFinder(g).find_paths(0, 2)["P4_collaborative"][0]   # (s0,v′) · (s′,v′) · (s′,v2)
    S, V = fid.gid("student", 0), fid.gid("video", 2)
    ctrl = fid.controls(p, 4, random.Random(0), matched=True)
    assert ctrl
    for keys in ctrl:
        fwd = keys.tolist()[0::2]                 # [cạnh thay cạnh 1, cạnh 2, cạnh 3] (chiều xuôi)
        src = lambda k: (k // fid.N) % fid.N      # noqa: E731
        dst = lambda k: k % fid.N                 # noqa: E731
        assert src(fwd[0]) == S                   # cạnh 1 vẫn xuất phát từ CHÍNH student
        assert dst(fwd[2]) == V                   # cạnh 3 vẫn đi vào CHÍNH video
        fid.keep_mask(keys)


def test_untrained_like_same_architecture_different_weights():
    """Sanity check (Adebayo 2018): cùng kiến trúc + quan hệ, trọng số khởi tạo lại (không copy model gốc)."""
    from src.eval.explain import untrained_like

    g = toy_graph()
    m = toy_model(g)
    with torch.no_grad():
        for p in m.encoder.parameters():
            p.add_(1.0)                       # "model đã train" giả: lệch hẳn khỏi khởi tạo
    u = untrained_like(m, g, seed=0)
    assert u.edge_types == m.edge_types and u is not m
    sa, sb = m.encoder.state_dict(), u.encoder.state_dict()
    assert sa.keys() == sb.keys() and all(sa[k].shape == sb[k].shape for k in sa)
    assert any(not torch.allclose(sa[k], sb[k]) for k in sa)
    assert not u.encoder.training


def test_best_path_is_max_delta_and_description_names_the_path():
    """Task 4: đường tốt nhất = Δscore lớn nhất của gợi ý; câu giải thích nêu đúng node trung gian."""
    import pandas as pd

    from src.eval.explain import best_paths, describe

    g = toy_graph()
    p = PathFinder(g).find_paths(0, 2)
    paths = p["P1_concept"] + p["P2_same_course"]
    df = pd.DataFrame({"user": 0, "video": 2, "kind": [x.kind for x in paths], "delta": [0.1, 0.9, 0.5],
                       "ctrl_deltas": [[0.0] * 10] * 3, "strict_deltas": [[0.0] * 10, [], [1.0] * 10],
                       "n_strict": [10, 0, 10], "rank_after": [1, 3, 2], "rank_before": 1})
    df["path"] = paths
    b = best_paths(df, 0.9)
    assert len(b) == 1 and b.delta.iloc[0] == 0.9 and b.kind.iloc[0] == "P2_same_course"
    assert bool(b.faithful.iloc[0]) and not bool(b.has_strict.iloc[0])
    names = {"video": [f"V{i}" for i in range(6)], "concept": ["C0", "C1", "C2"], "course": ["K0", "K1"]}
    assert describe(paths[0], names) == "Gợi ý «V2» vì bạn đã xem «V0» — cùng concept «C0»."
    assert "«K0»" in describe(paths[1], names) and "«V0»" in describe(paths[1], names)


def fake_fid(n_rec, deltas, seed_offset=0):
    """Kết quả fidelity giả: mỗi gợi ý 2 đường, đối chứng = 10 số 0..0,9 (phân vị 90% = 0,81)."""
    import pandas as pd
    rows = [{"user": r, "video": 100 + r, "kind": k, "delta": deltas[(2 * r + j + seed_offset) % len(deltas)],
             "ctrl_deltas": [i / 10 for i in range(10)], "strict_deltas": [i / 10 for i in range(10)],
             "n_ctrl": 10, "n_strict": 10}
            for r in range(n_rec) for j, k in enumerate(["P1_concept", "P3_enrolled"])]
    return pd.DataFrame(rows)


def test_seed_table_zero_when_identical_positive_when_trained_wins():
    """Task 5: đã train ≡ chưa train → chênh 0, không seed nào CI > 0; đã train luôn thắng → chênh 1."""
    from src.eval.explain import seed_table

    same = fake_fid(40, [0.0, 1.0])
    t = seed_table({42: (same, same.copy()), 1: (same, same.copy())}, 0.9, 42)
    assert (t.loc[:1, "CHÍNH chênh"] == 0).all() and (t.loc[:1, "tốt nhất chênh"] == 0).all()
    assert t["CHÍNH CI thấp"].iloc[-1] == "0/2 seed CI > 0"
    win, lose = fake_fid(40, [1.0]), fake_fid(40, [0.0])
    t = seed_table({42: (win, lose), 1: (win, lose), 2: (win, lose)}, 0.9, 42)
    assert (t.loc[:2, "CHÍNH chênh"] == 1).all() and (t.loc[:2, "CHẶT chênh"] == 1).all()
    assert t["CHÍNH CI thấp"].iloc[-1] == "3/3 seed CI > 0" and t["số đường"].iloc[-1] == "240 (tổng)"


def test_sample_users_smaller_sample_is_subset():
    """Task 5: 50 user (seed khác) là TẬP CON của 100 user (seed 42) → so sánh cùng user được."""
    from src.eval.explain import sample_users

    sp = {"warm": {"test": torch.arange(0, 3000, 3)}}
    small = set(sample_users(sp, {"phase": "test", "seed": 42, "n_users": 50}).tolist())
    big = sample_users(sp, {"phase": "test", "seed": 42, "n_users": 100})
    assert len(small) == 50 and small <= set(big.tolist()) and bool((big[1:] > big[:-1]).all())
