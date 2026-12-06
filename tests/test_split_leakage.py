"""test_split_leakage.py — CHỐT CHẶN chống rò rỉ thời gian. BẮT BUỘC PASS ở W03.

Hai test đầu là bất biến tự chứa (chạy ngay, không cần dữ liệu thật): chúng
định nghĩa RÕ "leakage là gì" bằng code. Hai test cuối gắn với split thật —
bỏ skip khi split.py đã cài xong.

Đây là câu trả lời cho câu hỏi hiểm của hội đồng: "làm sao chắc không leakage?"
"""

from pathlib import Path

import pytest


def _max_time(edges):
    return max(t for (*_rest, t) in edges)


def _min_time(edges):
    return min(t for (*_rest, t) in edges)


def test_temporal_order_invariant():
    """Bất biến: mọi cạnh train phải SỚM HƠN mọi cạnh test."""
    train = [("u1", "v1", 10), ("u2", "v2", 20)]
    test = [("u3", "v3", 30), ("u1", "v4", 40)]
    assert _max_time(train) <= _min_time(test), "LEAKAGE: train có cạnh muộn hơn test"


def test_message_supervision_disjoint_invariant():
    """Bất biến: cạnh message-passing và cạnh supervision KHÔNG được giao nhau."""
    message = {("u1", "v1"), ("u2", "v2")}
    supervision = {("u3", "v3")}
    assert message.isdisjoint(supervision), "LEAKAGE: nhãn train lọt vào message-passing"


# ---------------------------------------------------------------------------
# Hàm split trên dữ liệu GIẢ (luôn chạy, không cần data/)
# ---------------------------------------------------------------------------
torch = pytest.importorskip("torch")
from src.graph.split import split_message_supervision, temporal_split, watch_coverage  # noqa: E402
import numpy as np  # noqa: E402


def test_temporal_split_function_on_toy_data():
    """Có nhiều cạnh trùng đúng mốc: cạnh bằng mốc phải thuộc phần SAU, không ở hai phía."""
    t = torch.tensor([1, 2, 3, 3, 3, 4, 5, 6, 7, 7, 8, 9, 10, 10, 10, 11, 12, 13, 14, 15])
    sp = temporal_split(t, 0.7, 0.15)
    assert t[sp["train"]].max() < t[sp["val"]].min()
    assert t[sp["val"]].max() < t[sp["test"]].min()
    assert len(sp["train"]) + len(sp["val"]) + len(sp["test"]) == len(t)


def test_message_supervision_function_disjoint_and_reproducible():
    idx = torch.arange(1000)
    m1, s1 = split_message_supervision(idx, 0.3, seed=42)
    m2, s2 = split_message_supervision(idx, 0.3, seed=42)
    assert set(m1.tolist()).isdisjoint(s1.tolist())
    assert len(m1) + len(s1) == 1000 and len(s1) == 300
    assert torch.equal(s1, s2), "Cùng seed phải ra cùng kết quả (tái lập)"


def _seg(rows):
    a = np.array(rows, dtype=float)  # (u, v, start, end, ts)
    return {"u": a[:, 0].astype(np.int64), "v": a[:, 1].astype(np.int64), "start": a[:, 2], "end": a[:, 3],
            "ts": a[:, 4].astype(np.int64)}


def test_watch_coverage_union_and_duration_on_toy():
    """Hợp khoảng không đếm trùng; D = max end khi < min_viewers; đoạn hỏng bị bỏ; kẹp ≤ 1."""
    rows = [(0, 0, 0, 30, 1), (0, 0, 20, 50, 2), (0, 0, 70, 80, 3), (0, 0, 60, 60, 4),  # u0: hợp 60s
            (1, 0, 0, 100, 5),                                                           # u1: D(v0) = 100
            (1, 1, 0, 10, 6)]
    ei = torch.tensor([[0, 1, 1, 0], [0, 0, 1, 1]])  # (u0, v1) không có đoạn → 0
    c, info = watch_coverage(_seg(rows), ei, cutoff=100, num_videos=2, min_viewers=5)
    assert torch.allclose(c, torch.tensor([0.6, 1.0, 1.0, 0.0]))
    assert info["no_segment"] == 1


def test_watch_coverage_ignores_segments_after_cutoff():
    """RQ4 chống leakage: thêm đoạn xem SAU mốc (của chính user hay người khác) không đổi coverage."""
    rng = np.random.default_rng(0)
    n = 400
    rows = np.c_[rng.integers(0, 20, n), rng.integers(0, 6, n), rng.uniform(0, 300, n), np.zeros(n),
                 rng.integers(0, 1000, n)]
    rows[:, 3] = rows[:, 2] + rng.uniform(1, 200, n)
    ei = torch.tensor([[u for u in range(20) for _ in range(6)], list(range(6)) * 20])
    before, _ = watch_coverage(_seg(rows), ei, cutoff=1000, num_videos=6)
    future = rows.copy()
    future[:, 2], future[:, 3], future[:, 4] = 0, 5000, 1000 + rng.integers(0, 500, n)  # xem trọn, sau mốc
    after, _ = watch_coverage(_seg(np.r_[rows, future]), ei, cutoff=1000, num_videos=6)
    assert torch.equal(before, after), "LEAKAGE: đoạn xem sau mốc làm đổi coverage"


# ---------------------------------------------------------------------------
# Split THẬT (data/processed/splits/split.pt — gitignored; skip nếu chưa chạy split.py)
# ---------------------------------------------------------------------------
SPLIT = Path(__file__).resolve().parents[1] / "data/processed/splits/split.pt"
GRAPH = Path(__file__).resolve().parents[1] / "data/processed/hetero_graph.pt"
needs_split = pytest.mark.skipif(not SPLIT.exists(), reason="Chưa chạy src/graph/split.py")
W, E = ("student", "watched", "video"), ("student", "enrolled_in", "course")


@pytest.fixture(scope="module")
def real():
    return (torch.load(SPLIT, weights_only=False), torch.load(GRAPH, weights_only=False))


def _pairs(ei):
    return set(zip(ei[0].tolist(), ei[1].tolist()))


@needs_split
def test_real_split_temporal_order(real):
    """Với split thật: max(train.t) < min(val.t) và max(val.t) < min(test.t)."""
    sp, full = real
    t, i = full[W].edge_time, sp["idx"]
    assert t[i["train"]].max() < sp["t_train"] <= t[i["val"]].min()
    assert t[i["val"]].max() < sp["t_val"] <= t[i["test"]].min()
    n = len(i["train"]) + len(i["val"]) + len(i["test"])
    assert n == full[W].num_edges, "Có cạnh bị mất hoặc đếm hai lần"


@needs_split
def test_real_split_no_shared_supervision_in_message(real):
    """Với split thật: tập supervision train giao message train = rỗng (cả trong train-graph)."""
    sp, _ = real
    i = sp["idx"]
    assert set(i["train_msg"].tolist()).isdisjoint(i["train_sup"].tolist())
    assert _pairs(sp["targets"]["train_sup"]).isdisjoint(_pairs(sp["graphs"]["train"][W].edge_index))


@needs_split
@pytest.mark.parametrize("phase", ["val", "test"])
def test_real_split_target_not_in_history_graph(real, phase):
    """Cặp cần dự đoán KHÔNG có trong graph lịch sử — kể cả qua cạnh ngược rev_watched."""
    sp, _ = real
    g, tgt = sp["graphs"][phase], _pairs(sp["targets"][phase])
    assert tgt.isdisjoint(_pairs(g[W].edge_index))
    back = {(u, v) for v, u in _pairs(g["video", "rev_watched", "student"].edge_index)}
    assert tgt.isdisjoint(back), "LEAKAGE: target lọt qua cạnh ngược"


@needs_split
@pytest.mark.parametrize("phase,cut", [("train", "t_train"), ("val", "t_train"), ("test", "t_val")])
def test_real_split_history_before_cutoff(real, phase, cut):
    """Mọi watched và enrolled_in trong graph lịch sử phải TRƯỚC mốc của giai đoạn đó."""
    sp, _ = real
    g = sp["graphs"][phase]
    assert int(g[W].edge_time.max()) < sp[cut]
    assert int(g[E].edge_time.max()) < sp[cut], "LEAKAGE: đăng ký tương lai lọt vào graph"


@needs_split
def test_real_split_warm_users_have_history(real):
    """Warm user test = có ≥1 watched trong graph lịch sử test (train + val)."""
    sp, _ = real
    hist = set(sp["graphs"]["test"][W].edge_index[0].tolist())
    assert set(sp["warm"]["test"].tolist()) <= hist


SEGMENTS = Path(__file__).resolve().parents[1] / "data/interim/watch_segments.parquet"


@needs_split
@pytest.mark.skipif(not SEGMENTS.exists(), reason="Chưa chạy filter_cs.py (watch_segments)")
@pytest.mark.parametrize("phase,cut", [("train", "t_train"), ("val", "t_train"), ("test", "t_val")])
def test_real_split_coverage_uses_only_segments_before_cutoff(real, phase, cut):
    """RQ4: coverage trong split.pt = tính lại CHỈ từ đoạn có ts < mốc; cạnh ngược mang cùng giá trị."""
    import yaml

    from src.graph.split import load_segments
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load(open(root / "configs/split.yaml", encoding="utf-8"))
    sp, full = real
    g = sp["graphs"][phase]
    seg = load_segments(SEGMENTS, root / cfg["processed_dir"])
    early = {k: v[seg["ts"] < sp[cut]] for k, v in seg.items()}
    c, _ = watch_coverage(early, g[W].edge_index, sp[cut], full["video"].num_nodes,
                          cfg["coverage"]["quantile"], cfg["coverage"]["min_viewers"])
    assert torch.equal(g[W].coverage, c)
    assert torch.equal(g["video", "rev_watched", "student"].coverage, g[W].coverage)
