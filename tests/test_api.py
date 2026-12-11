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
    """DÙNG CHUNG đối tượng API đã cache → test kiểm đúng thứ API phục vụ, không nạp model 2 lần."""
    from src.serving.api import get_recommender
    return get_recommender()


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
def test_explanation_nodes_match_path_and_history(rec):
    """via_nodes (cho đồ thị trên web) = đúng node của đường; video trung gian nằm trong lịch sử của chính sinh viên."""
    w = rec.graph["student", "watched", "video"].edge_index
    for u in torch_users(rec, 5).tolist():
        seen = set(w[1][w[0] == u].tolist())
        for r in rec.top_k(rec.student_ids[u], 5)["recommendations"]:
            for e in r["explanations"]:
                assert {n["type"]: n["idx"] for n in e["via_nodes"]} == e["via"]
                for n in e["via_nodes"]:
                    assert n["name"] and n["name_zh"]
                if "video" in e["via"]:
                    assert e["via"]["video"] in seen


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


# ---------- endpoint (W07 việc 3) ----------
@needs_model
def test_recommend_endpoint_k_items_with_explanations_same_as_recommender(rec):
    sid = rec.student_ids[int(torch_users(rec, 3)[1])]
    r = client.get("/recommend", params={"student_id": sid, "k": 7})
    assert r.status_code == 200
    body = r.json()
    assert len(body["recommendations"]) == 7 and body["has_history"] and "warning" not in body
    assert all("explanations" in x and "explained" in x for x in body["recommendations"])
    assert [x["video_idx"] for x in body["recommendations"]] == \
        [x["video_idx"] for x in rec.top_k(sid, 7)["recommendations"]]
    assert len(client.get("/recommend", params={"student_id": sid}).json()["recommendations"]) == \
        int(rec.cfg["default_k"])


@needs_model
def test_recommend_errors_and_cold_student_warning(rec):
    assert client.get("/recommend", params={"student_id": "U_khong_ton_tai"}).status_code == 404
    sid = rec.student_ids[0]
    for k in (0, int(rec.cfg["max_k"]) + 1):
        assert client.get("/recommend", params={"student_id": sid, "k": k}).status_code == 422
    cold = (rec.n_history == 0).nonzero().flatten()
    body = client.get("/recommend", params={"student_id": rec.student_ids[int(cold[0])]}).json()
    assert body["has_history"] is False and "warning" in body


@needs_model
def test_cold_fallback_popularity_only_without_history_and_enrollment(rec):
    """Kết quả A: không xem + không đăng ký → Popularity; có đăng ký hoặc có lịch sử → vẫn R-GCN."""
    import torch
    nothing = ((rec.n_history == 0) & (rec.n_enrolled == 0)).nonzero().flatten()
    enroll_only = ((rec.n_history == 0) & (rec.n_enrolled > 0)).nonzero().flatten()
    warm = (rec.n_history > 0).nonzero().flatten()
    assert len(nothing) and len(enroll_only) and len(warm)

    body = client.get("/recommend", params={"student_id": rec.student_ids[int(nothing[0])], "k": 10}).json()
    assert body["strategy"] == "popularity" and body["model"] == "popularity" and "PHỔ BIẾN" in body["warning"]
    s = int(nothing[0])
    mask = rec.pools.pool_mask(torch.tensor([s]), rec.cfg["pool"])[0]
    pop = rec.popularity.score_batch(torch.tensor([s]))[0].float().masked_fill(~mask, float("-inf"))
    expect = torch.sort(pop, descending=True, stable=True).indices[:10].tolist()
    assert [r["video_idx"] for r in body["recommendations"]] == expect

    for u in (int(enroll_only[0]), int(warm[0])):
        body = client.get("/recommend", params={"student_id": rec.student_ids[u]}).json()
        assert body["strategy"] == "rgcn" and body["model"] == rec.cfg["model_run"]


@needs_model
def test_learning_path_follows_design(rec):
    """GĐ3: mọi bước thuộc khóa, chưa xem, nằm trong (vị trí, đích], theo thứ tự chương; rút gọn = top-L theo điểm;
    vị trí = rank video xem GẦN NHẤT trong khóa (tính lại độc lập); đường giải thích có thật."""
    import torch  # explanations() đã assert verify_path cho từng đường

    w = rec.graph["student", "watched", "video"]
    n_checked = 0
    for u in torch_users(rec, 8).tolist():
        sid = rec.student_ids[u]
        for c in rec.courses(sid)[:2]:
            ci = rec.course_of(c["course_id"])
            vids, ranks = rec.course_seq[ci]
            rank_of = dict(zip(vids, ranks))
            m = w.edge_index[0] == u
            hist = [(t, v) for v, t in zip(w.edge_index[1][m].tolist(), w.edge_time[m].tolist()) if v in rank_of]
            pos = rank_of[max(hist)[1]] if hist else 0
            p = rec.learning_path(sid, c["course_id"], length=5)
            assert p["position"] == pos == c["position"]
            seen = {v for _, v in hist}
            rem = [v for v, r in zip(vids, ranks) if pos < r <= p["target_rank"] and v not in seen]
            assert p["n_remaining"] == len(rem)
            got = [s["video_idx"] for s in p["steps"]]
            assert len(got) == min(5, len(rem)) and set(got) <= set(rem)
            assert [s["rank_in_course"] for s in p["steps"]] == sorted(rank_of[v] for v in got)
            if len(rem) > 5:  # rút gọn đúng top-L theo điểm
                sc = {v: s["score"] for v, s in zip(got, p["steps"])}
                full = rec.model.score_batch(torch.tensor([u]))[0]
                assert min(sc.values()) >= max(float(full[v]) for v in rem if v not in sc) - 1e-6
            n_checked += len(got)
    assert n_checked > 0


@needs_model
def test_path_endpoints_and_errors(rec):
    sid = rec.student_ids[int(torch_users(rec, 3)[0])]
    cs = client.get("/courses", params={"student_id": sid}).json()["courses"]
    assert len(cs) == len(rec.course_ids) and cs[0]["enrolled"] >= cs[-1]["enrolled"]
    cid = cs[0]["course_id"]
    body = client.get("/path", params={"student_id": sid, "course_id": cid}).json()
    assert body["length"] == int(rec.cfg["path_length"]) and "chưa Validated" in body["status"]
    assert len(body["outline"]) == body["n_videos"]
    # video đích ngay sau vị trí → lộ trình chỉ trong (pos, đích]
    t = min(body["position"] + 2, max(o["rank"] for o in body["outline"]))
    near = client.get("/path", params={"student_id": sid, "course_id": cid, "target_rank": t}).json()
    assert all(body["position"] < s["rank_in_course"] <= t for s in near["steps"])
    assert client.get("/path", params={"student_id": sid, "course_id": "C_khong_co"}).status_code == 404
    assert client.get("/path", params={"student_id": "U_khong_ton_tai", "course_id": cid}).status_code == 404
    assert client.get("/path", params={"student_id": sid, "course_id": cid, "target_rank": 10_000}).status_code == 422
    assert client.get("/path", params={"student_id": sid, "course_id": cid,
                                       "length": int(rec.cfg["max_path_length"]) + 1}).status_code == 422


# ---------- sát thực tế (2026-12-06): hai danh sách, cập nhật tức thì, một lý do chính ----------
def course_order_prefix(rec, graph, u, k):
    """Độc lập với recommender: Course-order mới, cùng quy tắc evaluate.py, chỉ giữ phần thứ tự khóa (> EPS)."""
    import torch

    from src.graph.sampling import CandidatePools
    from src.models.course_order import EPS, CourseOrderRecommender
    co = CourseOrderRecommender()
    co.prepare(graph)
    mask = CandidatePools(graph).pool_mask(torch.tensor([u]), rec.cfg["pool"])[0]
    sc = co.score_batch(torch.tensor([u]))[0].float().masked_fill(~mask, float("-inf"))
    return [v for v in torch.sort(sc, descending=True, stable=True).indices[:k].tolist() if sc[v] > EPS]


@needs_model
def test_next_up_is_course_order_prefix_after_last_video(rec):
    """"Học tiếp" = tiền tố đúng của Course-order (evaluate.py); mọi video nằm SAU video xem gần nhất, gần trước."""
    w = rec.graph["student", "watched", "video"]
    for u in torch_users(rec, 15).tolist():
        sid = rec.student_ids[u]
        n = rec.next_up(sid, 10)
        got = [x["video_idx"] for x in n["items"]]
        assert got == course_order_prefix(rec, rec.graph, u, 10)
        m = w.edge_index[0] == u
        last_v = max(zip(w.edge_time[m].tolist(), w.edge_index[1][m].tolist()))[1]  # hòa → index lớn (Course-order)
        assert n["last_video"]["video_idx"] == last_v
        assert n["position"] == rec.rank_of[rec.course_of(n["course_id"])][last_v]
        gaps = [x["gap"] for x in n["items"]]
        assert all(g > 0 for g in gaps) and gaps == sorted(gaps)
        assert all(x["rank_in_course"] - n["position"] == x["gap"] for x in n["items"])


@needs_model
def test_recommend_exclude_next_and_context(rec):
    """"Có thể bạn bỏ lỡ" = thứ tự R-GCN (evaluate) bỏ các video của "Học tiếp"; nhãn vị trí đúng với lịch sử."""
    from src.eval.analysis import ranks_and_topk
    from src.serving.recommender import PRIMARY_ORDER, SCOPE

    users = torch_users(rec, 10)
    _, top = ranks_and_topk(rec.model, rec.graph, users)
    for u, row in zip(users.tolist(), top.tolist()):
        sid = rec.student_ids[u]
        nxt = {x["video_idx"] for x in rec.next_up(sid, 5)["items"]}
        out = rec.top_k(sid, 5, exclude_next=True)
        assert [r["video_idx"] for r in out["recommendations"]] == [v for v in row if v not in nxt][:5]
        assert out["n_excluded"] == len(nxt)
        for r in out["recommendations"]:
            c = r["context"]
            if c["kind"] == "new":
                assert all(rec.position(u, ci) == 0 for ci in rec.video_courses.get(r["video_idx"], []))
            else:
                ci = rec.course_of(c["course_id"])
                assert c["position"] == rec.position(u, ci) > 0
                assert (c["rank_in_course"] < c["position"]) == (c["kind"] == "skipped")
            kinds = [e["kind"] for e in r["explanations"]]
            assert kinds == sorted(kinds, key=PRIMARY_ORDER.index)  # lý do chính theo thứ tự đã chốt
            if kinds:
                assert [e["primary"] for e in r["explanations"]] == [True] + [False] * (len(kinds) - 1)
            assert all(e["scope"] == SCOPE[e["kind"]] for e in r["explanations"])
    sid = rec.student_ids[int(users[0])]
    body = client.get("/recommend", params={"student_id": sid, "exclude_next": True}).json()
    assert body["exclude_next"] is True
    assert client.get("/next", params={"student_id": sid}).json()["items"]
    assert client.get("/next", params={"student_id": sid, "k": int(rec.cfg["max_k"]) + 1}).status_code == 422
    assert client.get("/next", params={"student_id": "U_khong_ton_tai"}).status_code == 404


@needs_model
def test_session_watch_recomputes_exactly_without_retraining_and_is_isolated(rec):
    """Đã xem → khung nhìn riêng = graph + cạnh mới, embedding tính lại bằng model ĐÃ train (đối chiếu với graph dựng
    độc lập); video vừa xem biến mất khỏi gợi ý, thành video gần nhất; sinh viên khác + graph gốc không đổi."""
    import copy

    import torch

    from src.graph.sampling import CandidatePools
    u, u2 = (int(x) for x in torch_users(rec, 2))
    sid, sid2 = rec.student_ids[u], rec.student_ids[u2]
    before, before2 = rec.top_k(sid, 10), rec.top_k(sid2, 10)
    n_edges = rec.graph["student", "watched", "video"].edge_index.size(1)
    v = rec.next_up(sid)["items"][0]["video_idx"]
    try:
        r = client.post("/session/watch", params={"student_id": sid, "video_id": rec.video_ids[v]})
        assert r.status_code == 200 and r.json()["n"] == 1 and r.json()["recompute_ms"] > 0
        # graph dựng ĐỘC LẬP (clone sâu + nối cạnh), model đã train nạp lại embedding
        g = rec.graph.clone()
        for et, (a, b) in ((("student", "watched", "video"), (u, v)), (("video", "rev_watched", "student"), (v, u))):
            st = g[et]
            st.edge_index = torch.cat([st.edge_index, torch.tensor([[a], [b]])], 1)
            st.edge_time = torch.cat([st.edge_time, torch.tensor([rec.cutoff])])
            st.coverage = torch.cat([st.coverage, torch.tensor([1.0])])
        m = copy.copy(rec.model)
        m.prepare(g)
        mask = CandidatePools(g).pool_mask(torch.tensor([u]), rec.cfg["pool"])
        sc = m.score_batch(torch.tensor([u])).float().masked_fill(~mask, float("-inf"))
        want = torch.sort(sc, dim=1, descending=True, stable=True).indices[0, :10].tolist()
        after = rec.top_k(sid, 10)
        assert [x["video_idx"] for x in after["recommendations"]] == want and after["session_watches"] == 1
        assert v not in want
        n = rec.next_up(sid)
        assert n["last_video"]["video_idx"] == v and v not in {x["video_idx"] for x in n["items"]}
        assert [x["video_idx"] for x in n["items"]] == course_order_prefix(rec, g, u, int(rec.cfg["default_k"]))
        assert rec.top_k(sid2, 10)["recommendations"] == before2["recommendations"]
        assert rec.graph["student", "watched", "video"].edge_index.size(1) == n_edges
        # lỗi: xem lại video đã có · video không tồn tại
        assert client.post("/session/watch", params={"student_id": sid, "video_id": rec.video_ids[v]}).status_code == 422
        assert client.post("/session/watch", params={"student_id": sid, "video_id": "V_khong_co"}).status_code == 404
        assert client.get("/session", params={"student_id": sid}).json()["n"] == 1
    finally:
        assert client.delete("/session", params={"student_id": sid}).json()["n"] == 0
    assert rec.top_k(sid, 10)["recommendations"] == before["recommendations"]


@needs_model
def test_profile_endpoint_history_before_cutoff(rec):
    u = int(torch_users(rec, 3)[2])
    sid = rec.student_ids[u]
    body = client.get("/profile", params={"student_id": sid, "limit": 200}).json()
    assert body["n_history"] == int(rec.n_history[u]) == len(body["history"])
    assert all(h["ts"] < rec.cutoff for h in body["history"])
    assert "concept yếu" not in str(body).lower() and isinstance(body["concepts_seen"], list)
    assert client.get("/profile", params={"student_id": "U_khong_ton_tai"}).status_code == 404


@needs_model
def test_students_endpoint_only_students_with_history(rec):
    body = client.get("/students", params={"limit": 15}).json()
    assert len(body["students"]) == 15 and body["n_with_history"] == int((rec.n_history > 0).sum())
    assert all(s["n_history"] > 0 for s in body["students"])


@needs_model
def test_concepts_seen_merges_trailing_punctuation_variants(rec, db):
    """Gộp khi hiển thị: biến thể chỉ khác dấu câu/khoảng trắng cuối → MỘT dòng; mọi id gốc còn trong variants."""
    import unicodedata

    def key(name):  # cùng định nghĩa với SQL: bỏ khoảng trắng + dấu câu Unicode (\\p{P}) ở CUỐI
        k = name.lower().strip()
        while k and (k[-1].isspace() or unicodedata.category(k[-1]).startswith("P")):
            k = k[:-1]
        return k or name

    for u in torch_users(rec, 30).tolist():
        rows = db.concepts_seen(rec.student_ids[u], 50)
        keys = [key(r["concept_name"]) for r in rows]
        assert len(keys) == len(set(keys))
        assert all(len(r["variants"]) >= 1 and r["n_videos"] >= 1 for r in rows)


# ---------- bản dịch hiển thị (W07 ưu tiên 2) ----------
def test_translator_keeps_numbering_and_falls_back_to_original():
    from src.serving.translate import Translator, needed_segments

    tr = Translator({"比例的显著性检验": "Kiểm định ý nghĩa cho tỉ lệ", "空": "  "})
    assert tr("7.4 比例的显著性检验 / Video") == ("7.4 Kiểm định ý nghĩa cho tỉ lệ / Video", True)
    assert tr("Programming In C") == ("Programming In C", True)          # không có chữ Hán → giữ
    assert tr("1.2 未翻译 / 比例的显著性检验") == ("1.2 未翻译 / Kiểm định ý nghĩa cho tỉ lệ", False)  # thiếu → gốc
    assert tr("空") == ("空", False) and tr(None) == (None, True)          # bản dịch trống = chưa dịch
    assert needed_segments("7.4 比例的显著性检验 / Video / 3-1 绪论") == ["比例的显著性检验", "绪论"]


def test_translation_table_complete_and_unique():
    from src.serving.translate import read_rows
    rows = read_rows()
    assert rows and all(r["vi"].strip() and r["source"] for r in rows)
    assert len(rows) == len({r["zh"] for r in rows})


@needs_model
def test_demo_students_fully_translated_and_ranking_unchanged(rec):
    """Mọi tên hiển thị của sinh viên demo đã dịch (lệch → chạy `translate.py export` rồi dịch phần mới);
    bản dịch CHỈ đổi hiển thị: thứ hạng = khung đánh giá, tên gốc giữ ở *_zh."""
    import re

    import torch

    from src.eval.analysis import ranks_and_topk
    from src.serving.api import admin_compare, test_truth
    cjk = re.compile(r"[㐀-鿿]")
    sids = [s["student_id"] for s in client.get("/students", params={"limit": int(rec.cfg["demo_students"])}
                                                ).json()["students"]]
    for sid in sids:
        body = client.get("/recommend", params={"student_id": sid}).json()
        prof = client.get("/profile", params={"student_id": sid}).json()
        shown = [x["title"] for x in body["recommendations"]]
        shown += [e["text"] for x in body["recommendations"] for e in x["explanations"]]
        shown += [h["title"] for h in prof["history"]] + [c["concept_name"] for c in prof["concepts_seen"]]
        shown += [c["name"] for c in prof["enrolled_courses"]]
        # 2026-12-06: thẻ "Có thể bạn bỏ lỡ", "Học tiếp", bước lộ trình của khóa mặc định
        miss = client.get("/recommend", params={"student_id": sid, "exclude_next": True}).json()["recommendations"]
        nxt = client.get("/next", params={"student_id": sid}).json()
        steps = rec.learning_path(sid, rec.courses(sid)[0]["course_id"])["steps"]
        for x in miss + steps:
            shown += [x["title"]] + [e["text"] for e in x["explanations"]]
        shown += [x["title"] for x in nxt["items"]] + ([nxt["last_video"]["title"]] if nxt.get("last_video") else [])
        if rec.index_of(sid) in test_truth()[0]:  # 2026-12-09: Quản trị · So với thực tế
            c = admin_compare(sid)
            shown += [x["title"] for x in [i for m in c["methods"] for i in m["items"]] + c["truth"] + c["recent"]]
        assert not [t for t in shown if t and cjk.search(t)], sid
        assert all(x["translated"] and x["title_zh"] == rec.names_zh["video"][x["video_idx"]]
                   for x in body["recommendations"])
        u = rec.index_of(sid)
        _, top = ranks_and_topk(rec.model, rec.graph, torch.tensor([u]))
        assert [x["video_idx"] for x in body["recommendations"]] == top[0, :len(body["recommendations"])].tolist()


# ---------- frontend (W07, 2026-11-26) ----------
def test_frontend_served_at_root_without_shadowing_api():
    """'/' = trang demo; mount ở CUỐI nên route API KHÔNG bị nuốt (/health vẫn JSON). Không cần data/."""
    r = client.get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert "Gợi ý video học tiếp" in r.text and "vendor/bootstrap.min.css" in r.text
    css = client.get("/vendor/bootstrap.min.css")
    assert css.status_code == 200 and css.headers["content-type"].startswith("text/css")
    h = client.get("/health")
    assert h.headers["content-type"].startswith("application/json") and h.json() == {"status": "ok"}
    assert client.get("/khong-ton-tai").status_code == 404


@pytest.mark.parametrize("page", ["index.html", "admin.html"])
def test_frontend_never_injects_api_text_as_html(page):
    """Dữ liệu API chèn bằng textContent → tên video/concept lạ không thành HTML/script."""
    html = (ROOT / "frontend" / page).read_text(encoding="utf-8")
    js = html.split("<script>", 1)[1].split("</script>", 1)[0]  # chỉ CODE (chú thích HTML được nhắc tên API)
    assert "textContent" in js
    assert "innerHTML" not in js and "insertAdjacentHTML" not in js and "document.write" not in js


@needs_model
def test_admin_summary_is_recomputed_from_artifacts():
    """Trang Quản trị: số = CHÍNH hàm báo cáo (report.summary_table) trên artifacts; đường demo đều có thật."""
    import json as _json

    from src.eval import report as R
    from src.serving.api import admin_summary

    d = admin_summary()
    seeds = d["seeds"]
    ref = next(x for x in d["l1"] if x["model"] == R.REFERENCE and x["phase"] == "test")
    v = [_json.loads((p / "metrics.json").read_text())["results"]["test"]["global"]["recall@10"]
         for p in R.run_dirs(R.RUNS[R.REFERENCE], seeds)]
    assert abs(ref["recall@10"] - sum(v) / len(v)) < 1e-12
    assert len(d["tests"]) == len(R.COMPARISONS)
    assert {x["config"] for x in d["ablation"]} >= {R.ABL_REF, *R.LOO}
    e = d["explain"]
    assert e["demo_paths_checked"] > 0 and e["demo_paths_wrong"] == 0
    assert len(e["seeds"]) == len(seeds) and 0 < e["n_recs_with_path"] <= e["n_recs"]
    assert client.get("/admin.html").status_code == 200


@needs_model
def test_admin_data_and_students_match_split():
    """Dữ liệu: kiểm tra leakage trên split.pt đều 0 vi phạm, số node = id_maps. Tra cứu: đúng tập warm user test."""
    import json as _json

    import torch

    from src.serving.api import admin_data, admin_students

    d = admin_data()
    ids = _json.loads((ROOT / "data/processed/id_maps.json").read_text(encoding="utf-8"))
    assert d["nodes"] == {k: len(v) for k, v in ids.items()}
    assert len(d["checks"]) >= 5 and all(c["violations"] == 0 for c in d["checks"])
    sp = torch.load(ROOT / "data/processed/splits/split.pt", weights_only=False)
    rows = admin_students()["rows"]
    assert {r["student_id"] for r in rows} == {ids["student"][i] for i in sp["warm"]["test"].tolist()}
    assert all(0 <= r["r10_rgcn"] <= 1 and 0 <= r["r10_co"] <= 1 for r in rows)


@needs_model
def test_admin_compare_same_as_evaluation_and_ignores_session(rec):
    """So với thực tế: top-10 mỗi phương pháp = thứ hạng khung đánh giá; R@10 = per_user_test.parquet đã lưu;
    đáp án = cạnh test của split; dùng khung nhìn GỐC (phiên demo không làm đổi)."""
    import torch

    from src.eval.analysis import ranks_and_topk
    from src.serving.api import admin_compare, test_truth

    sp = torch.load(ROOT / "data/processed/splits/split.pt", weights_only=False)
    gt, _ = test_truth()
    t = sp["targets"]["test"]
    warm = sp["warm"]["test"].tolist()
    assert set(gt) == set(warm)
    for u in warm[::25]:
        sid = rec.student_ids[u]
        c = admin_compare(sid)
        want_gt = sorted(set(t[1][t[0] == u].tolist()))
        assert [x["video_idx"] for x in c["truth"]] == want_gt
        for m in c["methods"]:
            hits = [x["video_idx"] for x in m["items"] if x["hit"]]
            assert set(hits) <= set(want_gt) and abs(m["recall"] - len(hits) / len(want_gt)) < 1e-12
            assert abs(m["recall"] - m["recall_saved"]) < 1e-9, (sid, m["name"])
            for x in c["truth"]:  # hạng của đáp án nhất quán với top-10
                r = x["ranks"][m["name"]]
                assert (r is not None and r <= c["k"]) == (x["video_idx"] in hits)
        rg = next(m for m in c["methods"] if m["name"] == "R-GCN")
        _, top = ranks_and_topk(rec.model, rec.graph, torch.tensor([u]))
        assert [x["video_idx"] for x in rg["items"]] == top[0].tolist()
    # phiên demo của sinh viên này không ảnh hưởng
    sid = rec.student_ids[warm[0]]
    before = admin_compare(sid)
    v = next(x for x in rec.next_up(sid)["items"])
    try:
        rec.add_watch(sid, v["video_id"])
        assert admin_compare(sid) == before
    finally:
        rec.reset_session(sid)
    cold = rec.student_ids[int((rec.n_history == 0).nonzero()[0])]
    assert client.get("/admin/compare", params={"student_id": cold}).status_code == 404
    assert client.get("/admin/compare", params={"student_id": "khong-co"}).status_code == 404


@needs_model
def test_admin_extensions_same_as_reports():
    """Mở rộng đã thử: RQ4 = report.seed_criterion · cổng 0 = analysis.gate0_compute (khớp methodology.md)."""
    from src.eval import report as R
    from src.serving.api import admin_extensions

    X = admin_extensions()
    seeds = X["seeds"]
    crit = R.seed_criterion(R.WS, R.RUNS["R-GCN"], seeds)
    assert X["rq4"]["verdict"] == crit["kết luận (≥4/5 seed, val + test)"] == "không thấy khác biệt ổn định"
    for ph in ("val", "test"):
        rows = X["rq4"][ph]
        assert [r["seed"] for r in rows] == seeds
        assert f"{sum(r['diff'] for r in rows) / len(rows):+.4f}" == crit[f"{ph}: chênh TB"]
    G = X["gate0"]
    assert G["c1"] and not G["c2"] and len(G["per_seed"]) == len(seeds)
    assert (f"{G['r100_co']:.4f}", f"{G['r10_co']:.4f}", f"{G['rerank_mean']:.4f}", f"{G['oracle']:.4f}") == \
        ("0.6436", "0.2156", "0.1760", "0.6326")  # docs/methodology.md "Kết quả cổng 0"
    assert all(s["ci_high"] < 0 for s in G["per_seed"])
    # Đồ thị xáo trộn = report.py --shuffle (methodology.md "Kết quả đồ thị xáo trộn")
    S = X["shuffle"]
    crit = R.seed_criterion(R.RUNS["R-GCN"], R.SHUF, seeds)
    assert S["verdict"] == crit["kết luận (≥4/5 seed, val + test)"] == "không thấy khác biệt ổn định"
    for ph in ("val", "test"):
        assert [r["seed"] for r in S[ph]] == seeds
        assert f"{sum(r['diff'] for r in S[ph]) / len(seeds):+.4f}" == crit[f"{ph}: chênh TB"]
    assert [sum(r["ci_low"] > 0 for r in S[ph]) for ph in ("val", "test")] == [5, 3]
    assert f"{sum(r['b'] for r in S['test']) / len(seeds):.4f}" == "0.0497"
    assert f"{sum(r['b'] for r in S['sv']['test']) / len(seeds):.4f}" == "0.0388"
    # Trộn điểm = analysis.py --fusion (methodology.md "Kết quả trộn điểm")
    Fu = X["fusion"]
    assert Fu["best"] == "0.03" and Fu["verdict"] == "không thấy khác biệt ổn định"
    assert (f"{Fu['co']['test']:.4f}", f"{Fu['test_best'][0]:.4f}") == ("0.1992", "0.2012")
    assert [list(Fu["counts"][ph]) for ph in ("val", "test")] == [[0, 0], [0, 0]]
    d = next(g for g in Fu["groups"] if g["A_vi_tri"].startswith("d."))
    assert (f"{d['R-GCN']:.3f}", f"{d['trộn λ*=0.03']:.3f}") == ("0.105", "0.008")


@needs_model
def test_admin_students_history_popularity_groups_match_w09(rec):
    """Tra cứu · nhóm theo độ phổ biến lịch sử: R@10 R-GCN theo tứ phân vị = analysis.popularity_table (W09 mục F)."""
    import numpy as np
    import pandas as pd
    import torch

    from src.eval.analysis import popularity_table
    from src.eval.report import RUNS
    from src.serving.api import admin_students

    d = admin_students()
    rows = pd.DataFrame(d["rows"])
    sp = torch.load(ROOT / "data/processed/splits/split.pt", weights_only=False)
    users = sp["warm"]["test"].long().sort().values
    ref = popularity_table(sp, users, d["seeds"], {"R-GCN": RUNS["R-GCN"]})
    x = rows["hist_pop"]
    e = np.quantile(x, [0.25, 0.5, 0.75])  # nội suy tuyến tính như pandas.qcut và admin.html quartileGroups
    g = np.select([x <= e[0], x <= e[1], x <= e[2]], [0, 1, 2], 3)
    got = rows.assign(g=g).groupby("g")
    assert got.size().tolist() == ref["số user"].tolist()
    assert np.allclose(got["r10_rgcn"].mean().to_numpy(), ref["R-GCN"].to_numpy(), atol=1e-12)


# ---------- E2E (W07, 2026-11-26): split.pt → model → API (uvicorn thật) → UI (Chromium headless) ----------
# KHÔNG chạy lại ETL/train (nhiều phút; đã có test leakage/split/rgcn riêng). Skip nếu thiếu Chromium/model.
import shutil  # noqa: E402

CHROMIUM = next((shutil.which(b) for b in ("chromium", "chromium-browser", "google-chrome") if shutil.which(b)), None)
needs_browser = pytest.mark.skipif(CHROMIUM is None, reason="không có Chromium/Chrome")


@pytest.fixture(scope="module")
def live_server():
    """uvicorn THẬT trên cổng trống; làm nóng (nạp model) trước khi trình duyệt vào."""
    import socket
    import subprocess
    import sys
    import time
    import urllib.request

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "src.serving.api:app", "--host", "127.0.0.1",
                             "--port", str(port)], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(base + "/health", timeout=1)
                break
            except OSError:
                time.sleep(0.5)
        urllib.request.urlopen(base + "/students?limit=1", timeout=60)  # nạp model một lần
        yield base
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def render_dom(url: str) -> str:
    """DOM SAU khi JavaScript chạy xong (fetch API + vẽ)."""
    import subprocess
    out = subprocess.run([CHROMIUM, "--headless=new", "--no-sandbox", "--disable-gpu", "--virtual-time-budget=20000",
                          "--dump-dom", url], capture_output=True, text=True, timeout=90)
    return out.stdout


def cards(dom: str) -> list[tuple[str, str]]:
    import re
    return re.findall(r'data-video-id="([^"]+)" data-explained="(true|false)"', dom)


@needs_model
@needs_browser
def test_e2e_ui_shows_same_top5_as_evaluation(rec, live_server):
    import re

    import torch

    from src.eval.analysis import ranks_and_topk
    sid = "U_11810580"
    dom = render_dom(f"{live_server}/?student={sid}")
    assert f'data-loaded="{sid}"' in dom, "trang chưa vẽ xong / lỗi JS"
    assert 'id="error" class="alert alert-danger d-none"' in dom  # không có lỗi hiển thị
    # thẻ "Học tiếp" = Course-order · thẻ "Có thể bạn bỏ lỡ" = thứ tự evaluate của R-GCN bỏ video "Học tiếp"
    nxt = [x["video_id"] for x in rec.next_up(sid)["items"]]
    assert re.findall(r'data-next-id="([^"]+)"', dom) == nxt and nxt
    _, top = ranks_and_topk(rec.model, rec.graph, torch.tensor([rec.index_of(sid)]))
    want = [v for v in (rec.video_ids[v] for v in top[0].tolist()) if v not in nxt][:5]
    got = cards(dom)
    assert [v for v, _ in got] == want and all(e == "true" for _, e in got)
    assert "Xem thêm" in dom and "ctx-skipped" in dom
    rec_part = dom.split('id="recs"', 1)[1].split("</section>", 1)[0]
    assert not re.search(r"[㐀-鿿]", rec_part), "tắt tên gốc mà vẫn còn chữ Hán trong gợi ý"
    assert re.search(r"[㐀-鿿]", render_dom(f"{live_server}/?student={sid}&zh=1").split('id="recs"', 1)[1])


@needs_model
@needs_browser
def test_e2e_ui_unexplained_and_cold_student(rec, live_server):
    dom = render_dom(f"{live_server}/?student=U_100203")  # ca kém đã biết: gợi ý không có đường
    want = [("true" if r["explained"] else "false") for r in rec.top_k("U_100203", exclude_next=True)["recommendations"]]
    assert [e for _, e in cards(dom)] == want and "false" in want and "Không có đường ≤ 3 bước" in dom
    cold = rec.student_ids[int((rec.n_history == 0).nonzero()[0])]
    dom = render_dom(f"{live_server}/?student={cold}")
    assert f'data-loaded="{cold}"' in dom and "chưa có lịch sử" in dom
    assert 'id="warning" class="alert alert-warning d-none"' not in dom  # cảnh báo HIỆN


@needs_model
@needs_browser
def test_e2e_ui_learning_path_same_as_api(rec, live_server):
    """GĐ3: thẻ lộ trình hiện đúng các bước của /path cho khóa mặc định (khóa đầu danh sách /courses)."""
    import re
    sid = "U_11810580"
    dom = render_dom(f"{live_server}/?student={sid}")
    cid = rec.courses(sid)[0]["course_id"]
    assert f'data-path-loaded="{sid}|{cid}"' in dom, "thẻ lộ trình chưa vẽ xong / lỗi JS"
    part = dom.split('id="pathSteps"', 1)[1].split("</section>", 1)[0]
    want = [s["video_id"] for s in rec.learning_path(sid, cid)["steps"]]
    assert re.findall(r'data-video-id="([^"]+)"', part) == want and want


@needs_model
@needs_browser
def test_e2e_ui_session_watch_updates_cards(rec, live_server):
    """Phiên demo trên server THẬT: POST một lượt xem → trang hiện lượt xem đó, "Học tiếp" + "bỏ lỡ" = đúng API sau
    khi tính lại; DELETE → về như cũ."""
    import json as _json
    import re
    import urllib.request

    sid = "U_11810580"

    def call(method, path):
        req = urllib.request.Request(f"{live_server}{path}", method=method)
        return _json.loads(urllib.request.urlopen(req, timeout=60).read())

    v = call("GET", f"/next?student_id={sid}")["items"][0]
    try:
        assert call("POST", f"/session/watch?student_id={sid}&video_id={v['video_id']}")["n"] == 1
        dom = render_dom(f"{live_server}/?student={sid}")
        assert f'data-loaded="{sid}"' in dom and 'data-session="1"' in dom
        part = dom.split('id="sessionList"', 1)[1].split("</ol>", 1)[0]
        assert v["title"] in part
        nxt = [x["video_id"] for x in call("GET", f"/next?student_id={sid}")["items"]]
        assert re.findall(r'data-next-id="([^"]+)"', dom) == nxt and v["video_id"] not in nxt
        miss = [x["video_id"] for x in call("GET", f"/recommend?student_id={sid}&exclude_next=true")["recommendations"]]
        assert [x for x, _ in cards(dom)] == miss
    finally:
        assert call("DELETE", f"/session?student_id={sid}")["n"] == 0
    assert 'data-session="0"' in render_dom(f"{live_server}/?student={sid}")


@needs_model
@needs_browser
def test_e2e_admin_compare_and_extensions(rec, live_server):
    """Trang Quản trị: ?compare=<sid> vẽ 3 cột top-10, số dòng ✓ = số trúng của API; mục "Mở rộng đã thử" vẽ xong."""
    import json as _json
    import urllib.request

    from src.serving.api import test_truth

    sid = next(s for s in ("U_11810580", *rec.student_ids) if rec.index_of(s) in test_truth()[0])
    urllib.request.urlopen(f"{live_server}/admin/extensions", timeout=300)  # làm nóng (nạp 5 model)
    c = _json.loads(urllib.request.urlopen(f"{live_server}/admin/compare?student_id={sid}", timeout=60).read())
    dom = render_dom(f"{live_server}/admin.html?compare={sid}")
    assert 'data-loaded="admin"' in dom and 'data-ext="loaded"' in dom
    part = dom.split('id="cmpBody"', 1)[1].split('id="stuCount"', 1)[0]
    assert part.count('<li class="hit"') == sum(x["hit"] for m in c["methods"] for x in m["items"])
    assert part.count("<li") == sum(len(m["items"]) for m in c["methods"]) and "✓ khớp" in part
    assert 'id="g0Verdict">không đạt' in dom and 'id="rq4Verdict">không đạt' in dom
    assert 'id="shVerdict">không đạt' in dom and 'id="fuVerdict">không đạt' in dom and "CI &gt; 0 ở 5/5 seed (val), 3/5" in dom
