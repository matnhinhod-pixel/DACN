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


def toy_graph(watched=None):
    g = HeteroData()
    g["student"].num_nodes, g["video"].num_nodes = 4, 6
    g["concept"].num_nodes, g["course"].num_nodes = 3, 2
    w = watched if watched is not None else torch.tensor([[0, 0, 1, 1, 2], [0, 1, 0, 1, 3]])
    g["student", "watched", "video"].edge_index = w
    g["student", "watched", "video"].edge_time = torch.arange(w.size(1))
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
