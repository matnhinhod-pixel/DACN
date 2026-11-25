"""test_api.py — Smoke test cho FastAPI + serving. /health phải chạy ngay.

Test serving cần data/ + artifacts/<serving.model_run>/model.pt → skip nếu thiếu (như test split thật).
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.serving.api import app

ROOT = Path(__file__).resolve().parents[1]
client = TestClient(app)
needs_model = pytest.mark.skipif(
    not (ROOT / "data/processed/splits/split.pt").exists() or not (ROOT / "artifacts/rgcn_wd0_s42/model.pt").exists(),
    reason="chưa có split.pt hoặc model.pt")


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


@pytest.fixture(scope="module")
def rec():
    from src.serving.recommender import ServingRecommender
    return ServingRecommender(ROOT)


@needs_model
def test_serving_topk_matches_evaluation_ranking(rec):
    """Serving xếp hạng GIỐNG HỆT khung đánh giá (ranks_and_topk = quy tắc evaluate.py) trên cùng graph lịch sử."""
    from src.eval.analysis import ranks_and_topk

    users = torch_users(rec, 20)
    _, top = ranks_and_topk(rec.model, rec.graph, users)
    for u, row in zip(users.tolist(), top.tolist()):
        got = [r["video_idx"] for r in rec.top_k(rec.student_ids[u], 10)["recommendations"]]
        assert got == row


@needs_model
def test_serving_never_recommends_watched_and_paths_are_real(rec):
    from src.eval.explain import PATH_TYPES

    w = rec.graph["student", "watched", "video"].edge_index
    for u in torch_users(rec, 10).tolist():
        out = rec.top_k(rec.student_ids[u], 5)
        assert len(out["recommendations"]) == 5 and out["has_history"]
        seen = set(w[1][w[0] == u].tolist())
        for r in out["recommendations"]:
            assert r["video_idx"] not in seen
            assert all(e["kind"] in PATH_TYPES and "chưa đo" in e["fidelity"] for e in r["explanations"])
            assert r["explained"] == bool(r["explanations"])


@needs_model
def test_serving_rejects_unknown_student_and_bad_k(rec):
    from src.serving.recommender import UnknownStudent

    with pytest.raises(UnknownStudent):
        rec.top_k("U_khong_ton_tai")
    for k in (0, int(rec.cfg["max_k"]) + 1):
        with pytest.raises(ValueError):
            rec.top_k(rec.student_ids[0], k)


def torch_users(rec, n):
    """n student CÓ lịch sử trong graph phục vụ (lấy đều, xác định)."""
    import torch
    has = (rec.n_history > 0).nonzero().flatten()
    return has[torch.linspace(0, len(has) - 1, n).long()]


@pytest.fixture(scope="module")
def db(rec):
    from src.serving.db import ServingDB
    return ServingDB(rec.cutoff, ROOT)


@needs_model
def test_db_history_cut_at_same_time_as_serving_graph(rec, db):
    """CHỐNG LEAKAGE: lịch sử trong DB = ĐÚNG cạnh watched của graph phục vụ (mọi student), không dòng nào ≥ mốc."""
    import torch

    assert db.con.execute("SELECT count(*) FROM history WHERE ts >= ?", [rec.cutoff]).fetchone()[0] == 0
    per = dict(db.con.execute("SELECT user_id, count(*) FROM history GROUP BY 1").fetchall())
    from_db = torch.tensor([per.get(s, 0) for s in rec.student_ids])
    assert torch.equal(from_db, rec.n_history)
    e = rec.graph["student", "enrolled_in", "course"].edge_index
    n_enr = db.con.execute("SELECT count(*) FROM enrolled").fetchone()[0]
    assert n_enr == e.size(1)


@needs_model
def test_db_profile_queries_match_graph_for_one_student(rec, db):
    u = int(torch_users(rec, 1)[0])
    sid = rec.student_ids[u]
    w = rec.graph["student", "watched", "video"].edge_index
    h = db.history(sid)
    assert {r["video_idx"] for r in h} == set(w[1][w[0] == u].tolist())
    assert [r["ts"] for r in h] == sorted((r["ts"] for r in h), reverse=True)
    assert len(db.history(sid, limit=2)) == min(2, len(h)) and db.n_history(sid) == len(h)
    assert all(r["n_videos"] >= 1 for r in db.concepts_seen(sid))
    assert all(r["enroll_ts"] < rec.cutoff for r in db.enrolled_courses(sid))
