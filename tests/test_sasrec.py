"""test_sasrec.py — SASRec phải đúng về THỨ TỰ CHUỖI, NHÂN QUẢ và CHỐNG LEAKAGE trước khi tin số liệu.

Thiết kế: docs/methodology.md "SASRec — mô hình biết thứ tự xem" (chốt 2026-12-18).
"""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
from torch_geometric.data import HeteroData  # noqa: E402

from src.models.sasrec import SASRecEncoder, SASRecRecommender, build_sequences  # noqa: E402

SPLIT = Path(__file__).resolve().parents[1] / "data/processed/splits/split.pt"
CFG = {"hidden_dim": 16, "num_layers": 2, "num_heads": 1, "max_len": 4, "dropout": 0.0}


def graph(edges, times, n_u=3, n_v=6):
    g = HeteroData()
    g["student"].num_nodes, g["video"].num_nodes = n_u, n_v
    g["student", "watched", "video"].edge_index = torch.tensor(edges).T.reshape(2, -1)
    g["student", "watched", "video"].edge_time = torch.tensor(times)
    g["course"].num_nodes = 1                                    # evaluate_model dựng pool phụ theo khóa
    g["student", "enrolled_in", "course"].edge_index = torch.empty(2, 0, dtype=torch.long)
    g["course", "contains", "video"].edge_index = torch.empty(2, 0, dtype=torch.long)
    return g


def test_sequences_sorted_by_time_truncated_and_padded():
    # user 0 xem 5 → 1 → 3 (thứ tự cạnh trong graph bị xáo); hòa thời điểm → index video nhỏ trước
    g = graph([(0, 3), (0, 5), (1, 2), (0, 1), (1, 0)], [30, 10, 7, 20, 7])
    seq, lens = build_sequences(g, max_len=4)
    assert seq[0].tolist() == [6, 2, 4, 0] and lens[0] == 3      # chỉ số video + 1, đệm 0 bên phải
    assert seq[1].tolist() == [1, 3, 0, 0] and lens[1] == 2
    assert seq[2].tolist() == [0, 0, 0, 0] and lens[2] == 0      # không có lịch sử
    seq2, lens2 = build_sequences(g, max_len=2)                  # giữ video CUỐI
    assert seq2[0].tolist() == [2, 4] and lens2[0] == 2


def test_encoder_is_causal():
    torch.manual_seed(0)
    enc = SASRecEncoder(n_items=6, hidden_dim=16, max_len=4, dropout=0.0).eval()
    a = enc(torch.tensor([[1, 2, 3, 4]]))
    b = enc(torch.tensor([[1, 2, 5, 6]]))                         # đổi vị trí 2, 3
    assert torch.allclose(a[0, :2], b[0, :2], atol=1e-6)         # vị trí 0, 1 không thấy tương lai
    assert not torch.allclose(a[0, 2], b[0, 2])


def fitted(seed=0):
    torch.manual_seed(seed)
    m = SASRecRecommender(CFG)
    m.build(graph([(0, 0)], [0]))
    m.encoder.eval()
    return m


def test_scores_use_only_given_history():
    """Thêm cạnh 'tương lai' của sinh viên KHÁC → điểm sinh viên 0 không đổi; của chính 0 → đổi (h tại video cuối)."""
    m = fitted()
    base = graph([(0, 1), (0, 2), (1, 3)], [1, 2, 3])
    m.prepare(base)
    s0 = m.score_batch(torch.tensor([0])).clone()
    m.prepare(graph([(0, 1), (0, 2), (1, 3), (1, 4)], [1, 2, 3, 99]))
    assert torch.equal(m.score_batch(torch.tensor([0])), s0)
    m.prepare(graph([(0, 1), (0, 2), (1, 3), (0, 4)], [1, 2, 3, 99]))
    assert not torch.equal(m.score_batch(torch.tensor([0])), s0)
    m.prepare(graph([(1, 3)], [3]))                               # không lịch sử → điểm 0
    assert torch.count_nonzero(m.score_batch(torch.tensor([0]))) == 0


def test_fit_rejects_val_history_with_non_train_edges():
    train = graph([(0, 1), (1, 2)], [1, 2])                      # cạnh message
    sup = torch.tensor([[0], [3]])                               # cạnh nhãn
    ok_hist = graph([(0, 1), (1, 2), (0, 3)], [1, 2, 3])
    targets, warm = torch.tensor([[0], [4]]), torch.tensor([0])
    m = SASRecRecommender(CFG)
    m.fit(train, sup, val=(ok_hist, targets, warm), train_config={"epochs": 2, "early_stop_patience": 5})
    assert m.train_summary["epochs_run"] == 2 and m.train_summary["n_train_sequences"] == 1
    bad_hist = graph([(0, 1), (1, 2), (0, 3), (0, 4)], [1, 2, 3, 4])  # (0,4) không thuộc train → lọt nhãn val
    with pytest.raises(AssertionError):
        SASRecRecommender(CFG).fit(train, sup, val=(bad_hist, targets, warm), train_config={"epochs": 1})


@pytest.mark.skipif(not SPLIT.exists(), reason="cần data/processed/splits/split.pt")
def test_real_sequences_come_only_from_phase_history():
    """Chuỗi của giai đoạn ⊆ cạnh graph lịch sử của giai đoạn đó, và mọi cạnh đó có thời điểm < mốc giai đoạn."""
    sp = torch.load(SPLIT, weights_only=False)
    cut = {"val": sp["t_train"], "test": sp["t_val"]}
    for phase in ("val", "test"):
        g = sp["graphs"][phase]
        w = g["student", "watched", "video"]
        assert int(w.edge_time.max()) < int(cut[phase])
        seq, lens = build_sequences(g, max_len=50)
        n_v = g["video"].num_nodes
        hist = set((w.edge_index[0] * n_v + w.edge_index[1]).tolist())
        u, p = torch.nonzero(seq > 0, as_tuple=True)
        assert set((u * n_v + seq[u, p] - 1).tolist()) <= hist
