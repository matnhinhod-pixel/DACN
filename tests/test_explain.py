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
