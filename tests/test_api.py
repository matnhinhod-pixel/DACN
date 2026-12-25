"""test_api.py — Smoke test cho FastAPI + serving. /health phải chạy ngay.

Test serving cần data/ + artifacts/<serving.model_run>/model.pt → skip nếu thiếu (như test split thật).
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.serving.api import app

ROOT = Path(__file__).resolve().parents[1]
DEMO_PW = "a"  # mật khẩu demo chung (README, đổi 2026-12-23); configs/auth.yaml chỉ chứa mã băm
SID_LOGIN = "15"  # tài khoản sinh viên demo 15 → U_11810580 (tên đăng nhập 1–20 theo số video, configs/auth.yaml)
client = TestClient(app)  # các test cũ chạy với quyền QUẢN TRỊ (xem mọi sinh viên + /admin/*)
assert client.post("/login", json={"username": "admin", "password": DEMO_PW}).status_code == 200
needs_model = pytest.mark.skipif(
    not (ROOT / "data/processed/splits/split.pt").exists() or not (ROOT / "artifacts/rgcn_wd0_s42/model.pt").exists(),
    reason="chưa có split.pt hoặc model.pt")


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


# ---------- đăng nhập + phân quyền (2026-12-12, chỉ phục vụ demo) ----------
def login_as(username: str, password: str = DEMO_PW) -> TestClient:
    c = TestClient(app)
    assert c.post("/login", json={"username": username, "password": password}).status_code == 200
    return c


def test_auth_config_stores_only_salted_hashes():
    """Không có mật khẩu gốc trong file; mỗi tài khoản một salt (cùng mật khẩu → mã băm KHÁC nhau)."""
    from src.serving import auth
    text = (ROOT / "configs/auth.yaml").read_text(encoding="utf-8")
    assert "password:" not in text  # chỉ có password_hash, không có trường mật khẩu gốc
    acc = auth.load_config()["accounts"]
    hashes = [a["password_hash"] for a in acc.values()]
    assert all(h.startswith("scrypt$") for h in hashes) and len(set(hashes)) == len(hashes)
    assert {a["role"] for a in acc.values()} == {"admin", "student"}
    assert auth.verify_password(DEMO_PW, acc["admin"]["password_hash"])
    assert not auth.verify_password("demo124", acc["admin"]["password_hash"])
    assert not auth.verify_password(DEMO_PW, "hỏng")


def test_auth_token_tamper_and_expiry_rejected():
    """Cookie ký HMAC: đọc được nhưng sửa một chữ (vd role student → admin) là chữ ký sai; hết hạn → bị từ chối."""
    import base64
    import json as _json

    from src.serving import auth
    tok = auth.make_token({"user": "U_11810580", "role": "student", "login": SID_LOGIN})
    assert auth.read_token(tok) == {"user": "U_11810580", "role": "student"}
    body, sig = tok.split(".")
    d = _json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
    forged = base64.urlsafe_b64encode(_json.dumps({**d, "r": "admin"}).encode()).rstrip(b"=").decode()
    assert auth.read_token(f"{forged}.{sig}") is None
    assert auth.read_token(tok[:-2] + ("AA" if tok[-2:] != "AA" else "BB")) is None
    assert auth.read_token(tok, now=d["exp"] + 1) is None
    for bad in (None, "", "abc", "a.b.c"):
        assert auth.read_token(bad) is None
    assert auth.normalize("/vendor/../admin.html") is None and auth.normalize("//admin.html") == "/admin.html"


def test_login_wrong_password_and_logout():
    anon = TestClient(app)
    r1 = anon.post("/login", json={"username": "admin", "password": "sai"})
    r2 = anon.post("/login", json={"username": "khong_co", "password": DEMO_PW})
    assert r1.status_code == r2.status_code == 401 and r1.json() == r2.json()  # không lộ tên nào tồn tại
    assert "session" not in anon.cookies
    c = login_as("admin")
    assert c.get("/me").json() == {"user": "admin", "role": "admin"}
    c.post("/logout")
    assert c.get("/me").status_code == 401


def test_anonymous_blocked_except_public():
    anon = TestClient(app)
    for p in ("/health", "/login.html", "/vendor/bootstrap.min.css"):
        assert anon.get(p).status_code == 200, p
    for p in ("/", "/index.html", "/admin.html"):
        r = anon.get(p, follow_redirects=False)
        assert r.status_code == 303 and r.headers["location"] == f"/login.html?next={p}"
    for p in ("/me", "/students", "/recommend?student_id=U_11810580", "/admin/summary", "/docs", "/README.md"):
        assert anon.get(p).status_code == 401, p
    assert anon.post("/session/watch", params={"student_id": "U_11810580", "video_id": "V_x"}).status_code == 401


@needs_model
def test_student_sees_only_own_data_and_no_admin():
    sid, other = "U_11810580", "U_100203"
    s = login_as(SID_LOGIN)
    for p in ("/recommend", "/next", "/profile", "/courses", "/session"):
        assert s.get(p, params={"student_id": sid}).status_code == 200, p
        assert s.get(p, params={"student_id": other}).status_code == 403, p
    # tham số lặp: FastAPI dùng giá trị CUỐI → phải kiểm mọi giá trị
    assert s.get(f"/next?student_id={sid}&student_id={other}").status_code == 403
    assert s.post("/session/watch", params={"student_id": other, "video_id": "V_x"}).status_code == 403
    assert s.delete("/session", params={"student_id": other}).status_code == 403
    assert [x["student_id"] for x in s.get("/students", params={"limit": 20}).json()["students"]] == [sid]
    for p in ("/admin/summary", "/admin/data", "/admin/students", "/docs", "/openapi.json"):
        assert s.get(p).status_code == 403, p
    r = s.get("/admin.html", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/"
    assert s.get("/").status_code == 200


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
    """Kết quả A: không xem + không đăng ký → Popularity; có đăng ký mà chưa xem → Popularity TRONG khóa đã đăng ký
    (2026-12-24, pool khóa đăng ký: Popularity 0,074 > R-GCN 0,059); có lịch sử → R-GCN."""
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

    u = int(enroll_only[0])
    body = client.get("/recommend", params={"student_id": rec.student_ids[u], "k": 10}).json()
    assert body["strategy"] == "popularity_enrolled" and body["pool"] == "enrolled_courses" and "warning" in body
    mask = rec.pools.pool_mask(torch.tensor([u]), "enrolled_courses")[0]
    pop = rec.popularity.score_batch(torch.tensor([u]))[0].float().masked_fill(~mask, float("-inf"))
    expect = torch.sort(pop, descending=True, stable=True).indices[:min(10, int(mask.sum()))].tolist()
    assert [r["video_idx"] for r in body["recommendations"]] == expect

    body = client.get("/recommend", params={"student_id": rec.student_ids[int(warm[0])]}).json()
    assert body["strategy"] == "rgcn" and body["model"] == rec.cfg["model_run"]


# ---------- quản lý tài khoản + sinh viên mới (2026-12-24) ----------
@pytest.fixture
def new_file(tmp_path, monkeypatch):
    """data/accounts.json THẬT không bị đụng: mọi test ghi vào thư mục tạm (bỏ đi sau test → mọi thay đổi mất)."""
    from src.serving import auth
    monkeypatch.setattr(auth, "ACCOUNTS_FILE", tmp_path / "accounts.json")
    return auth.ACCOUNTS_FILE


def test_new_student_account_lock_and_validation(new_file):
    """Tạo → đăng nhập được, chỉ lưu mã băm; khóa → không đăng nhập, cookie cũ bị từ chối; mở khóa → lại được.
    Tên trùng (kể cả tài khoản config) / sai định dạng / thiếu khóa → ValueError. Tài khoản config không khóa được."""
    import json as _json

    from src.serving import auth
    acc = auth.add_new_student("sv_moi", "mk1", ["C_1"])
    assert acc["student_id"] == "NEW_001" and "password_hash" not in acc and acc["locked"] is False
    raw = new_file.read_text(encoding="utf-8")
    assert "mk1" not in raw and _json.loads(raw)["students"]["sv_moi"]["password_hash"].startswith("scrypt$")
    user = auth.authenticate("sv_moi", "mk1")
    assert user == {"user": "NEW_001", "role": "student", "login": "sv_moi"}
    tok = auth.make_token(user)
    assert auth.read_token(tok) == {"user": "NEW_001", "role": "student"}
    assert auth.add_new_student("sv2", "x", ["C_2", "C_2"])["course_ids"] == ["C_2"]  # bỏ trùng; mã kế tiếp
    assert auth.load_new()["sv2"]["student_id"] == "NEW_002"

    assert auth.set_locked("sv_moi", True)["locked"] is True
    assert auth.authenticate("sv_moi", "mk1") is None and auth.read_token(tok) is None
    auth.set_locked("sv_moi", False)
    assert auth.authenticate("sv_moi", "mk1") is not None and auth.read_token(tok) is not None

    for login, courses in (("sv_moi", ["C_1"]), ("admin", ["C_1"]), (SID_LOGIN, ["C_1"]), ("có dấu", ["C_1"]),
                           ("", ["C_1"]), ("sv3", [])):
        with pytest.raises(ValueError):
            auth.add_new_student(login, "x", courses)
    with pytest.raises(ValueError):
        auth.set_locked("admin", True)  # quản trị không khóa được (không tự khóa mình khỏi hệ thống)
    with pytest.raises(KeyError):
        auth.set_locked("khong_co", True)


def test_account_lock_and_password_reset_any_account(new_file):
    """Tài khoản config (sinh viên demo + quản trị): khóa / đặt lại mật khẩu ghi vào "overrides" của data/accounts.json,
    configs/auth.yaml KHÔNG đổi. Đặt lại mật khẩu → mật khẩu cũ sai, cookie cũ hết hiệu lực."""
    import json as _json

    from src.serving import auth
    yaml_before = (auth.ROOT / "configs/auth.yaml").read_bytes()
    old = auth.authenticate(SID_LOGIN, DEMO_PW)
    tok = auth.make_token(old)
    assert auth.read_token(tok) is not None

    assert auth.set_locked(SID_LOGIN, True)["locked"] is True
    assert auth.authenticate(SID_LOGIN, DEMO_PW) is None and auth.read_token(tok) is None
    auth.set_locked(SID_LOGIN, False)
    assert auth.read_token(tok) is not None

    acc = auth.reset_password(SID_LOGIN, "mk_moi")
    assert "password_hash" not in acc and acc["source"] == "config"
    assert auth.authenticate(SID_LOGIN, DEMO_PW) is None and auth.read_token(tok) is None
    new = auth.authenticate(SID_LOGIN, "mk_moi")
    assert new == {**old} and auth.read_token(auth.make_token(new)) is not None
    st = _json.loads(new_file.read_text(encoding="utf-8"))
    assert st["students"] == {} and set(st["overrides"][SID_LOGIN]) == {"locked", "password_hash"}
    assert "mk_moi" not in new_file.read_text(encoding="utf-8")

    adm = auth.make_token(auth.authenticate("admin", DEMO_PW))
    auth.reset_password("admin", "qt_moi")  # quản trị đặt lại được (kể cả của mình) → phải đăng nhập lại
    assert auth.read_token(adm) is None and auth.authenticate("admin", "qt_moi")["role"] == "admin"
    for bad in ((SID_LOGIN, ""), ("khong_co", "x")):
        with pytest.raises((ValueError, KeyError)):
            auth.reset_password(*bad)
    assert (auth.ROOT / "configs/auth.yaml").read_bytes() == yaml_before


@needs_model
def test_new_student_recommendations_and_isolation(rec, new_file):
    """Quản trị thêm → sinh viên đăng nhập thấy: Popularity trong khóa đăng ký + "Học tiếp" = bài mở đầu từng khóa;
    sinh viên khác + graph gốc KHÔNG đổi; "Đã xem" → có lịch sử → R-GCN + Course-order; khóa → 401."""
    import torch
    other = rec.student_ids[int((rec.n_history > 0).nonzero()[0])]
    before = client.get("/recommend", params={"student_id": other}).json()["recommendations"]
    n_nodes, n_enr = rec.graph["student"].num_nodes, rec.graph[("student", "enrolled_in", "course")].edge_index.shape[1]

    courses = client.get("/admin/accounts").json()["courses"]
    assert len(courses) == len(rec.course_ids)
    cids = [courses[0]["course_id"], courses[1]["course_id"]]
    assert client.post("/admin/new_students", json={"username": "sv_moi", "password": "mk", "course_ids": []}).status_code == 422
    assert client.post("/admin/new_students",
                       json={"username": "sv_moi", "password": "mk", "course_ids": ["C_khong_co"]}).status_code == 404
    assert not new_file.exists()  # khóa sai → không ghi file
    r = client.post("/admin/new_students", json={"username": "sv_moi", "password": "mk", "course_ids": cids})
    assert r.status_code == 200
    sid = r.json()["student_id"]
    assert client.post("/admin/new_students", json={"username": "sv_moi", "password": "mk", "course_ids": cids}).status_code == 422
    s = rec.index_of(sid)
    assert s >= len(rec.student_ids)
    try:
        me = login_as("sv_moi", "mk")
        assert me.get("/me").json() == {"user": sid, "role": "student"}
        for path in ("/admin/accounts", "/admin/roster"):
            assert me.get(path).status_code == 403
        assert me.post(f"/admin/accounts/{SID_LOGIN}/lock", json={"locked": True}).status_code == 403
        assert me.post("/admin/accounts/admin/password", json={"password": "x"}).status_code == 403
        assert me.get("/recommend", params={"student_id": other}).status_code == 403

        body = me.get("/recommend", params={"student_id": sid, "exclude_next": True}).json()
        assert body["strategy"] == "popularity_enrolled" and body["new_student"] is True and body["n_enrolled"] == 2
        in_courses = {v for c in cids for v in rec.course_seq[rec.course_of(c)][0]}
        assert body["recommendations"] and all(x["video_idx"] in in_courses for x in body["recommendations"])
        assert all(x["reasons"][0]["kind"] == "popular" for x in body["recommendations"])

        nxt = me.get("/next", params={"student_id": sid}).json()
        assert nxt["method"] == "course_start" and nxt["n_courses"] == 2
        firsts = [rec.course_seq[rec.course_of(c)][0][0] for c in cids]
        assert [x["video_idx"] for x in nxt["items"][:2]] == firsts
        assert not {x["video_idx"] for x in nxt["items"]} & {x["video_idx"] for x in body["recommendations"]}

        prof = me.get("/profile", params={"student_id": sid}).json()
        assert prof["n_history"] == 0 and [c["course_id"] for c in prof["enrolled_courses"]] == cids
        assert me.get("/students").json()["students"] == [{"student_id": sid, "n_history": 0}]
        assert me.get("/path", params={"student_id": sid, "course_id": cids[0]}).status_code == 200

        # graph gốc + sinh viên khác không đổi
        assert rec.graph["student"].num_nodes == n_nodes
        assert rec.graph[("student", "enrolled_in", "course")].edge_index.shape[1] == n_enr
        assert client.get("/recommend", params={"student_id": other}).json()["recommendations"] == before

        # "Đã xem" bài mở đầu → có lịch sử → R-GCN + Course-order (không train lại)
        assert me.post("/session/watch", params={"student_id": sid, "video_id": nxt["items"][0]["video_id"]}).status_code == 200
        body = me.get("/recommend", params={"student_id": sid}).json()
        assert body["strategy"] == "rgcn" and body["n_history"] == 1
        nxt2 = me.get("/next", params={"student_id": sid}).json()
        assert nxt2["method"] == "course_order" and nxt2["position"] == 1
        # embedding của sinh viên mới đến từ message passing (vector chung + khóa) → khác sinh viên không có gì
        V = rec._view(s)
        assert not torch.equal(V.model.score_batch(torch.tensor([s]))[0], rec.base.model.score_batch(
            torch.tensor([int(((rec.n_history == 0) & (rec.n_enrolled == 0)).nonzero()[0])]))[0])

        rows = client.get("/admin/accounts").json()["accounts"]
        assert [(x["login"], x["n_session"], x["locked"]) for x in rows if x["source"] == "new"] == [("sv_moi", 1, False)]
        assert rows[0]["login"] == "admin" and "password_hash" not in str(rows)
        assert client.post("/admin/accounts/sv_moi/lock", json={"locked": True}).json()["locked"] is True
        assert me.get("/me").status_code == 401
        assert TestClient(app).post("/login", json={"username": "sv_moi", "password": "mk"}).status_code == 401
        assert client.post("/admin/accounts/khong_co/lock", json={"locked": True}).status_code == 404
        assert client.post("/admin/accounts/admin/lock", json={"locked": True}).status_code == 422
        assert client.post("/admin/accounts/sv_moi/password", json={"password": ""}).status_code == 422
        assert client.get("/recommend", params={"student_id": sid}).status_code == 200  # quản trị vẫn xem được
    finally:
        rec.reset_session(sid)


@needs_model
def test_admin_roster_all_students(rec, new_file):
    """Quản trị › Sinh viên: MỌI sinh viên của dữ liệu (+ sinh viên mới); số video / khóa = graph phục vụ (trước mốc);
    cách gợi ý = recommender.strategy; tài khoản demo gắn đúng mã; chỉ mã + số liệu (không trường cá nhân)."""
    from src.serving import auth
    out = client.get("/admin/roster").json()
    rows = {x["student_id"]: x for x in out["students"]}
    assert out["n_total"] == len(rows) == len(rec.student_ids) + len(rec.new_idx)
    assert set(next(iter(rows.values()))) == {"student_id", "n_history", "n_enrolled", "last_watch", "n_session",
                                              "strategy", "new", "login", "locked"}
    for i in list(range(0, len(rec.student_ids), 97)):
        x = rows[rec.student_ids[i]]
        assert (x["n_history"], x["n_enrolled"]) == (int(rec.n_history[i]), int(rec.n_enrolled[i]))
        assert x["strategy"] == rec.strategy(i) and x["new"] is False
        assert (x["last_watch"] is None) == (x["n_history"] == 0)
        if x["last_watch"]:
            assert x["last_watch"] < out["as_of"]  # không có lượt xem sau mốc
    assert {s: rows[s]["strategy"] for s in rows if s.startswith("NEW_")} == \
        {s: "popularity_enrolled" for s in rec.new_idx if not rec.session.get(rec.new_idx[s])}
    demo = {a["student_id"]: login for login, a in auth.accounts().items() if a.get("student_id")}
    assert {s: x["login"] for s, x in rows.items() if x["login"]} == demo
    assert rows[auth.accounts()[SID_LOGIN]["student_id"]]["login"] == SID_LOGIN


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
def test_student_reasons_are_true_facts_without_jargon(rec):
    """Lý do bằng lời (2026-12-18): mọi con số tính lại bằng vòng lặp thẳng trên graph lịch sử phải khớp; không có
    thuật ngữ nghiên cứu; lộ trình không lặp câu vị trí; mức xem của video neo "Học tiếp" = coverage của cạnh."""
    import re

    from src.graph.schema import WATCHED

    w = rec.graph[WATCHED]
    hist: dict[int, dict[int, int]] = {}
    for u, v, t in zip(w.edge_index[0].tolist(), w.edge_index[1].tolist(), w.edge_time.tolist()):
        hist.setdefault(u, {})[v] = min(t, hist.get(u, {}).get(v, t))
    jargon = ("P1", "P2", "P3", "P4", "concept", "đường", "node", "R-GCN", "điểm", "cộng tác")
    for u in torch_users(rec, 10).tolist():
        sid = rec.student_ids[u]
        mine = hist.get(u, {})
        for r in rec.top_k(sid, 5, exclude_next=True)["recommendations"]:
            v = r["video_idx"]
            kinds = [x["kind"] for x in r["reasons"]]
            assert kinds == sorted(kinds, key=["position", "peers", "topic"].index)
            for x in r["reasons"]:
                frame = re.sub(r"«[^»]*»", "«»", x["text"])  # chỉ xét câu mẫu, không xét tên bài/khóa/chủ đề
                assert not any(j in frame for j in jargon), x["text"]
                if x["kind"] == "position":
                    c, ci = r["context"], rec.course_of(x["course_id"])
                    vids = rec.course_seq[ci][0]
                    assert c["n_watched"] == sum(a in mine for a in vids) and v in vids
                    assert c["enrolled"] == (ci in rec.enrolled_of(u))
                    if c["kind"] != "new":  # khóa chưa học: câu không nêu số bài
                        assert f"{c['rank_in_course']}/{c['n_videos']}" in x["text"]
                        assert f"đã xem {c['n_watched']}/{c['n_videos']}" in x["text"]
                elif x["kind"] == "peers":
                    peers = [s2 for s2, d in hist.items() if s2 != u and v in d
                             and any(a in mine and a != v and t < d[v] for a, t in d.items())]
                    assert x["n"] == len(peers) > 0 and x["example_video_idx"] in mine
                    assert x["text"].startswith(f"{len(peers)} bạn khác")
                else:  # topic = đường P1 đang hiển thị (đã qua verify_path)
                    assert x["video_idx"] in mine
                    p1 = [e for e in r["explanations"] if e["kind"] == "P1_concept"][0]["via"]
                    assert (x["concept_idx"], x["video_idx"]) == (p1["concept"], p1["video"])
            if "peers" not in kinds:  # không có câu "bạn học" ⇔ đếm thẳng ra 0
                assert not [s2 for s2, d in hist.items() if s2 != u and v in d
                            and any(a in mine and a != v and t < d[v] for a, t in d.items())]
        n = rec.next_up(sid, 5)
        if n["items"]:
            lv = n["last_video"]["video_idx"]
            m = (w.edge_index[0] == u) & (w.edge_index[1] == lv)
            assert n["last_video_coverage"] == pytest.approx(float(w.coverage[m].max()))
    sid = rec.student_ids[int(torch_users(rec, 1)[0])]
    c = rec.courses(sid)[0]["course_id"]
    for st in rec.learning_path(sid, c)["steps"]:
        assert all(x["kind"] != "position" for x in st["reasons"])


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
    # 2026-12-14: số mục viết liền → chèn dấu cách; bản dịch nối tiếp token gốc (80x86, 5G) hoặc sau "-" → không chèn
    tr = Translator({"互联网": "Internet", "G的核心技术": "G: công nghệ cốt lõi", "历史": "Lịch sử"})
    assert tr("1-2互联网")[0] == "1-2 Internet" and tr("3.5  4G的核心技术")[0] == "3.5  4G: công nghệ cốt lõi"
    assert tr("1.1-历史")[0] == "1.1-Lịch sử"


@needs_model
def test_all_video_titles_translated(rec):
    """2026-12-14: dịch hết tên video (không chỉ sinh viên demo) → lộ trình khóa bất kỳ, phiên "Đã xem" không lộ tiếng Trung."""
    from src.serving.translate import Translator
    tr = Translator.load()
    assert not [n for n in rec.names_zh["video"] if not tr(n)[1]]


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
def test_admin_followups_same_as_artifacts():
    """Thử thêm sau RQ3: xếp lại có học = analysis.py --ltr · bài đã bỏ qua = analysis.py --skipped (khớp artifacts)."""
    from src.serving.api import _followups_compute

    W = _followups_compute()  # tính thật, không qua file đệm artifacts/admin_followups.json
    n = len(W["seeds"])
    L = W["ltr"]  # artifacts/analysis_ltr.md "So sánh" + TC1/TC2 + hệ số
    assert (f"{L['co']['val']:.4f}", f"{L['co']['test']:.4f}") == ("0.2156", "0.1992")
    assert [f"{L[k][0]:.4f}" for k in ("val_ltr", "test_ltr", "val_no4", "test_no4", "test_rgcn")] == \
        ["0.2102", "0.1984", "0.2151", "0.1997", "0.0698"]
    assert f"{L['coef']['rgcn_z'][0]:.4f}" == "0.2649"
    for tc in ("tc1", "tc2"):
        assert [list(L[tc][ph]) for ph in ("val", "test")] == [[0, 0], [0, 0]]
        assert L[f"verdict_{tc}"] == "KHÔNG ĐẠT — không thấy khác biệt ổn định"
    assert [s["seed"] for s in L["per_seed"]] == W["seeds"]
    assert [g["A_vi_tri"][:2] for g in L["groups"]] == ["a.", "b.", "c.", "d.", "e.", "TẤ"]  # 5 nhóm + TẤT CẢ
    S = W["skipped"]  # artifacts/analysis_skipped.md
    assert [S["cover"][ph]["has_label"] for ph in ("val", "test")] == [91, 91]
    assert [f"{S['methods'][ph][m]:.4f}" for ph in ("val", "test")
            for m in ("Gần neo nhất (lùi)", "Popularity", "Ngẫu nhiên (kỳ vọng)")] == \
        ["0.2747", "0.1538", "0.2719", "0.1868", "0.1209", "0.1713"]
    assert [f"{S['rgcn'][ph][0]:.4f}" for ph in ("val", "test")] == ["0.2462", "0.1802"]
    assert [list(S["main"][ph]) for ph in ("val", "test")] == [[0, 0], [0, 0]] and len(S["per_seed"]) == n
    assert S["verdict"] == "không thấy khác biệt ổn định → khuyến nghị dùng luật gần neo nhất"


def test_admin_followups_file_cache(tmp_path, monkeypatch):
    """File đệm followups: lần đầu tính + ghi file; khởi động lại (xóa lru_cache) → đọc file, KHÔNG tính;
    một đầu vào đổi → tính lại; file hỏng → tính lại."""
    import os

    import numpy as np

    from src.serving import api

    inp = tmp_path / "metrics.json"
    inp.write_text("{}")
    monkeypatch.setattr(api, "FOLLOWUPS_CACHE", tmp_path / "artifacts" / "admin_followups.json")
    (tmp_path / "artifacts").mkdir()
    monkeypatch.setattr(api, "_followups_inputs", lambda: [inp])
    calls = []
    monkeypatch.setattr(api, "_followups_compute",
                        lambda: calls.append(1) or {"seeds": [42], "x": np.float64(0.5), "t": (1, 2)})

    def fresh():
        api.admin_followups.cache_clear()
        return api.admin_followups()

    try:
        first = fresh()
        assert len(calls) == 1 and api.FOLLOWUPS_CACHE.exists()
        assert not api.FOLLOWUPS_CACHE.with_suffix(".tmp").exists()
        assert first == {"seeds": [42], "x": 0.5, "t": [1, 2]}  # dạng JSON, giống hệt khi đọc file
        assert fresh() == first and len(calls) == 1             # khởi động lại → đọc file
        st = inp.stat()
        os.utime(inp, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))  # đầu vào đổi (vd train lại)
        assert fresh() == first and len(calls) == 2
        api.FOLLOWUPS_CACHE.write_text("{hỏng", encoding="utf-8")
        assert fresh() == first and len(calls) == 3
        assert fresh() == first and len(calls) == 3
    finally:
        api.admin_followups.cache_clear()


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


LIVE: dict = {}  # cookie phiên QUẢN TRỊ của live_server (gọi API thẳng) + trình duyệt dùng chung


def live_call(url: str, method: str = "GET", timeout: float = 60):
    """Gọi API của live_server với phiên quản trị (từ 2026-12-12 mọi API cần đăng nhập)."""
    import json as _json
    import urllib.request
    req = urllib.request.Request(url, method=method, headers={"Cookie": LIVE["cookie"]})
    return _json.loads(urllib.request.urlopen(req, timeout=timeout).read())


@pytest.fixture(scope="module")
def live_server():
    """uvicorn THẬT trên cổng trống; đăng nhập quản trị; làm nóng (nạp model) trước khi trình duyệt vào."""
    import json as _json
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
        req = urllib.request.Request(base + "/login", method="POST", headers={"Content-Type": "application/json"},
                                     data=_json.dumps({"username": "admin", "password": DEMO_PW}).encode())
        LIVE["cookie"] = urllib.request.urlopen(req, timeout=10).headers["Set-Cookie"].split(";", 1)[0]
        live_call(base + "/students?limit=1")  # nạp model một lần
        yield base
    finally:
        if "browser" in LIVE:
            LIVE.pop("browser").close()
        proc.terminate()
        proc.wait(timeout=10)


class Chrome:
    """Chromium headless điều khiển qua DevTools Protocol (websockets — đã có sẵn cùng uvicorn, không cài thêm).
    Thay `--dump-dom` (2026-12-12): cần GIỮ cookie đăng nhập giữa các trang. `goto` chờ trang tải xong rồi chờ MẠNG
    RẢNH (không còn request nào trong `idle` giây) → DOM lấy ra là sau khi JavaScript gọi API + vẽ xong."""

    def __init__(self):
        import re
        import subprocess

        from websockets.sync.client import connect
        self.proc = subprocess.Popen([CHROMIUM, "--headless=new", "--no-sandbox", "--disable-gpu",
                                      "--remote-debugging-port=0", "about:blank"],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        for line in self.proc.stderr:
            m = re.search(r"DevTools listening on (ws://\S+)", line)
            if m:
                break
        else:
            raise RuntimeError("Chromium không mở cổng DevTools")
        self.ws = connect(m.group(1), max_size=None, open_timeout=30).__enter__()  # đóng trong close()
        self.n, self.events, self.pending, self.replies = 0, [], set(), {}
        tid = self.cmd("Target.createTarget", url="about:blank")["targetId"]
        self.sid = self.cmd("Target.attachToTarget", targetId=tid, flatten=True)["sessionId"]
        self.cmd("Page.enable", page=True)
        self.cmd("Network.enable", page=True)

    def _pump(self, timeout: float):
        """Nhận MỘT tin nhắn (TimeoutError nếu không có): trả lời lệnh → replies; sự kiện → events + request đang chờ."""
        import json as _json
        r = _json.loads(self.ws.recv(timeout=timeout))
        if "id" in r:
            self.replies[r["id"]] = r
            return
        m, p = r.get("method"), r.get("params", {})
        self.events.append(m)
        if m == "Network.requestWillBeSent":
            self.pending.add(p["requestId"])
        elif m in ("Network.loadingFinished", "Network.loadingFailed"):
            self.pending.discard(p["requestId"])

    def cmd(self, method: str, page: bool = False, timeout: float = 120, **params):
        import json as _json
        self.n += 1
        n = self.n
        msg = {"id": n, "method": method, "params": params} | ({"sessionId": self.sid} if page else {})
        self.ws.send(_json.dumps(msg))
        while n not in self.replies:
            self._pump(timeout)
        r = self.replies.pop(n)
        if "error" in r:
            raise RuntimeError(f"{method}: {r['error']}")
        return r["result"]

    def wait_event(self, name: str, timeout: float = 120):
        while name not in self.events:
            self._pump(timeout)

    def settle(self, idle: float = 0.8, timeout: float = 120):
        """Chờ tới khi không còn request mạng nào trong `idle` giây liên tiếp."""
        import time
        end, quiet = time.monotonic() + timeout, None
        while time.monotonic() < end:
            try:
                self._pump(0.1)
            except TimeoutError:
                pass
            if self.pending:
                quiet = None
            elif quiet is None:
                quiet = time.monotonic()
            elif time.monotonic() - quiet >= idle:
                return
        raise TimeoutError(f"mạng chưa rảnh sau {timeout} s: {len(self.pending)} request")

    def goto(self, url: str):
        self.events.clear()
        self.pending.clear()
        self.cmd("Page.navigate", page=True, url=url)
        self.wait_event("Page.loadEventFired")
        self.settle()

    def js(self, expr: str):
        return self.cmd("Runtime.evaluate", page=True, expression=expr, awaitPromise=True,
                        returnByValue=True)["result"].get("value")

    def dom(self) -> str:
        return self.js("document.documentElement.outerHTML")

    def login_form(self, base: str, username: str, password: str, start: str = "/"):
        """Đăng nhập qua FORM THẬT: vào `start` → bị chuyển tới /login.html → điền + bấm → chờ rời trang đăng nhập."""
        import json as _json
        import time
        self.goto(base + start)
        assert self.js("location.pathname") == "/login.html"
        self.js(f"document.getElementById('username').value = {_json.dumps(username)};"
                f"document.getElementById('password').value = {_json.dumps(password)};"
                "document.getElementById('form').requestSubmit()")
        self.events.clear()
        for _ in range(100):
            self.settle(idle=0.3)
            if self.js("location.pathname") != "/login.html":
                self.wait_event("Page.loadEventFired")
                self.settle()
                return self.js("location.pathname")
            if self.js("!document.getElementById('error').classList.contains('d-none')"):
                return "/login.html"
            time.sleep(0.1)
        raise TimeoutError("form đăng nhập không phản hồi")

    def close(self):
        self.ws.close()
        self.proc.terminate()
        self.proc.wait(timeout=10)


def render_dom(url: str) -> str:
    """DOM SAU khi JavaScript chạy xong (fetch API + vẽ), trong trình duyệt ĐÃ đăng nhập quản trị (qua form)."""
    if "browser" not in LIVE:
        base = url.split("/", 3)[:3]
        LIVE["browser"] = b = Chrome()
        assert b.login_form("/".join(base), "admin", DEMO_PW) == "/"
    b = LIVE["browser"]
    b.goto(url)
    return b.dom()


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
    import re

    sid = "U_11810580"

    def call(method, path):
        return live_call(f"{live_server}{path}", method)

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

    from src.serving.api import test_truth

    sid = next(s for s in ("U_11810580", *rec.student_ids) if rec.index_of(s) in test_truth()[0])
    live_call(f"{live_server}/admin/extensions", timeout=300)  # làm nóng (nạp 5 model)
    live_call(f"{live_server}/admin/followups", timeout=600)   # làm nóng (xếp lại có học ~3 phút)
    c = live_call(f"{live_server}/admin/compare?student_id={sid}")
    dom = render_dom(f"{live_server}/admin.html?compare={sid}")
    assert 'data-loaded="admin"' in dom and 'data-ext="loaded"' in dom and 'data-fw="loaded"' in dom
    assert 'id="ltrVerdict">không đạt' in dom and 'id="skVerdict">không đạt' in dom
    rq3 = dom.split('id="rq3Note"', 1)[1].split("</div>", 1)[0]
    assert "đang tính" not in rq3 and "→ đạt 0/3." in rq3
    part = dom.split('id="cmpBody"', 1)[1].split('id="stuCount"', 1)[0]
    assert part.count('<li class="hit"') == sum(x["hit"] for m in c["methods"] for x in m["items"])
    assert part.count("<li") == sum(len(m["items"]) for m in c["methods"]) and "✓ khớp" in part
    assert 'id="g0Verdict">không đạt' in dom and 'id="rq4Verdict">không đạt' in dom
    assert 'id="shVerdict">không đạt' in dom and 'id="fuVerdict">không đạt' in dom and "CI &gt; 0 ở 5/5 seed (val), 3/5" in dom
    # Quản trị › Tài khoản + Sinh viên (2026-12-24): vẽ xong, số trang = API, trang đầu 25 dòng
    n = live_call(f"{live_server}/admin/roster")["n_total"]
    assert 'data-acc="loaded"' in dom and 'data-roster="loaded"' in dom and '<tr data-login="admin">' in dom
    assert f"Trang 1 / {-(-n // 25)}" in dom
    roster = dom.split('id="rsTable"', 1)[1].split("</table>", 1)[0]
    assert roster.count("<tr>") == 1 + 25 and roster.count(">Xem</a>") == 25


@needs_model
@needs_browser
def test_e2e_login_form_roles_and_logout(live_server):
    """Đăng nhập qua form thật (trình duyệt RIÊNG, không dùng phiên quản trị): sai mật khẩu → báo lỗi; sinh viên → chỉ
    thấy chính mình, không có mục Quản trị, gọi API người khác bị 403 dù tự gõ fetch; đăng xuất → về trang đăng nhập."""
    sid = "U_11810580"
    b = Chrome()
    try:
        assert b.login_form(live_server, SID_LOGIN, "sai-mat-khau") == "/login.html"
        assert "sai tên đăng nhập hoặc mật khẩu" in b.js("document.getElementById('error').textContent")
        assert b.login_form(live_server, SID_LOGIN, DEMO_PW, start="/admin.html") == "/"  # sinh viên xin trang quản trị → về "/"
        b.goto(f"{live_server}/?student=U_100203")  # tự sửa URL sang người khác → vẫn là chính mình
        dom = b.dom()
        assert f'data-loaded="{sid}"' in dom and 'data-role="student"' in dom
        assert b.js("[...document.getElementById('student').options].map(o => o.value)") == [sid]
        assert b.js("document.getElementById('student').disabled") is True
        assert b.js("[...document.querySelectorAll('.admin-only')].every(e => e.offsetParent === null)") is True
        # sinh viên thấy câu lý do bằng lời; đồ thị + chi tiết đường P1–P4 chỉ dành cho quản trị
        assert b.js("document.getElementById('graphCard').offsetParent === null") is True
        assert b.js("[...document.querySelectorAll('#recs .reasons li')].some(e => e.offsetParent !== null)") is True
        assert b.js("[...document.querySelectorAll('#recs .research')].every(e => e.offsetParent === null)") is True
        assert b.js("fetch('/next?student_id=U_100203').then(r => r.status)") == 403
        assert b.js("fetch('/admin/summary').then(r => r.status)") == 403
        b.events.clear()
        b.js("document.getElementById('logoutBtn').click()")
        b.wait_event("Page.loadEventFired", timeout=30)
        assert b.js("location.pathname") == "/login.html"
        assert b.js("fetch('/me').then(r => r.status)") == 401
    finally:
        b.close()
