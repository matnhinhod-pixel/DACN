"""api.py — FastAPI phục vụ gợi ý. Nạp model TĨNH (đã train), inference CPU.

Serving KHÔNG train. Nạp model.pt từ artifacts/ + graph lịch sử của `serving.phase`, trả Top-K + đường giải thích.
Nhờ vậy API nhẹ (RAM ~0,6 GB, ~15 ms/request), chạy tốt trên laptop 8 GB không GPU.

W07 việc 3 (2026-11-25):
- Nạp LƯỜI (lần đầu cần, ~4,5 s) → /health chạy được cả khi chưa có data/ (CI, máy khác).
- /recommend: top-K + đường giải thích (correctness đã kiểm; fidelity CHƯA đo — ghi rõ trong mỗi đường).
- /profile: lịch sử TRƯỚC mốc của graph phục vụ + khóa đăng ký + concept đã học (KHÔNG có "concept yếu":
  dữ liệu không có đúng/sai).
- /students: vài student_id CÓ lịch sử để UI chọn (614/4.845 student không có lịch sử trong graph test).
- "/" (2026-11-26): trang demo frontend/index.html (mount ở CUỐI file, sau mọi route API).
- Sát thực tế (2026-12-06): /next ("Học tiếp" = Course-order) · /recommend?exclude_next=true ("Có thể bạn bỏ lỡ")
  · /session (GET / POST watch / DELETE): lượt xem giả định trong phiên → gợi ý tính lại ngay, không train lại.
- Đăng nhập + phân quyền (2026-12-12, chỉ phục vụ demo): middleware `require_login` + /login /logout /me (src/serving/auth.py).
- Quản lý tài khoản + sinh viên (2026-12-24): GET /admin/accounts · POST /admin/new_students · POST
  /admin/accounts/{login}/lock · POST /admin/accounts/{login}/password · GET /admin/roster (toàn bộ sinh viên).
"""

from __future__ import annotations

import json
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.serving import auth

app = FastAPI(title="HGNN Learning Recommender")
FRONTEND = Path(__file__).resolve().parents[2] / "frontend"


# ---- Đăng nhập + phân quyền (2026-12-12, chỉ phục vụ demo — xem src/serving/auth.py) ----
# Một middleware kiểm MỌI request (API lẫn file tĩnh) trước khi tới route: mặc định cấm, mở theo auth.decide.
@app.middleware("http")
async def require_login(request: Request, call_next):
    path = auth.normalize(request.url.path)
    if path is None:
        return JSONResponse({"detail": "đường dẫn không hợp lệ"}, 400)
    user = auth.read_token(request.cookies.get(auth.COOKIE))
    verdict = auth.decide(user, path, request.query_params.getlist("student_id"))
    if verdict == "login":
        if path in auth.PAGES:
            return RedirectResponse(f"/login.html?next={path}", 303)
        return JSONResponse({"detail": "chưa đăng nhập"}, 401)
    if verdict == "forbidden":
        if path in auth.PAGES:
            return RedirectResponse("/", 303)
        return JSONResponse({"detail": "không đủ quyền"}, 403)
    request.state.user = user
    return await call_next(request)


class Login(BaseModel):
    username: str
    password: str


@app.post("/login")
def login(body: Login, response: Response):
    user = auth.authenticate(body.username.strip(), body.password)
    if user is None:
        raise HTTPException(401, "sai tên đăng nhập hoặc mật khẩu")
    response.set_cookie(auth.COOKIE, auth.make_token(user), httponly=True, samesite="lax", path="/",
                        max_age=int(3600 * float(auth.load_config()["session_hours"])))
    return user


@app.post("/logout")
def logout(response: Response):
    response.delete_cookie(auth.COOKIE, path="/")
    return {"ok": True}


@app.get("/me")
def me(request: Request):
    return request.state.user


@lru_cache(maxsize=1)
def get_recommender():
    from src.serving.recommender import ServingRecommender
    r = ServingRecommender()
    for acc in auth.load_new().values():  # sinh viên mới đã lưu (data/accounts.json) — kể cả tài khoản đã khóa
        r.register_new(acc["student_id"], acc["course_ids"])
    return r


@lru_cache(maxsize=1)
def get_db():
    from src.serving.db import ServingDB
    return ServingDB(get_recommender().cutoff, get_recommender().root)


@lru_cache(maxsize=1)
def get_tz() -> ZoneInfo:
    import yaml
    r = get_recommender()
    cfg = yaml.safe_load(open(r.root / "configs/data.yaml", encoding="utf-8"))
    return ZoneInfo(cfg.get("display_timezone", cfg["timezone"]))  # chỉ hiển thị; ETL dùng "timezone"


def local_time(ts: int) -> str:
    return datetime.fromtimestamp(int(ts), get_tz()).isoformat(timespec="minutes")


def translated(rows: list[dict], field: str) -> list[dict]:
    """Thêm `<field>_zh` = tên gốc; `<field>` = bản dịch (thiếu → giữ gốc). Chỉ hiển thị."""
    tr = get_recommender().tr
    for r in rows:
        r[field + "_zh"] = r[field]
        r[field] = tr(r[field])[0]
    return rows


def check_student(student_id: str) -> int:
    from src.serving.recommender import UnknownStudent
    try:
        return get_recommender().index_of(student_id)
    except UnknownStudent:
        raise HTTPException(404, f"không có sinh viên '{student_id}' trong dữ liệu") from None


@app.get("/health")
def health():
    return {"status": "ok"}


def check_course(r, course_id: str | None) -> None:
    if course_id is not None and course_id not in r.course_idx:
        raise HTTPException(404, f"không có khóa '{course_id}' trong dữ liệu")


@app.get("/recommend")
def recommend(student_id: str, k: int | None = Query(None, ge=1), exclude_next: bool = False,
              course_id: str | None = None):
    """Top-K video + đường giải thích cho một sinh viên. exclude_next=true: bỏ video đã có trong /next (thẻ
    "Có thể bạn bỏ lỡ"); mặc định false = đúng top-K của khung đánh giá."""
    check_student(student_id)
    r = get_recommender()
    if k is not None and k > int(r.cfg["max_k"]):
        raise HTTPException(422, f"k phải trong [1, {r.cfg['max_k']}]")
    check_course(r, course_id)
    out = r.top_k(student_id, k, exclude_next, course_id)
    out["as_of"] = local_time(r.cutoff)
    if out["strategy"] == "popularity":
        out["warning"] = ("Sinh viên chưa có lịch sử và chưa đăng ký khóa nào trước mốc → hiển thị video PHỔ BIẾN "
                          "nhất (Popularity), KHÔNG cá nhân hóa. Với nhóm này R-GCN chỉ trả một danh sách chung "
                          "và kém Popularity (docs/methodology.md, Kết quả A).")
    elif out["strategy"] == "popularity_enrolled":
        out["warning"] = ("Bạn chưa xem video nào → gợi ý các bài được xem nhiều nhất trong khóa bạn đã đăng ký, "
                          "chưa cá nhân hóa. Bấm \"✓ Đã xem\" ở một video để gợi ý dựa trên việc học của bạn.")
    return out


@app.get("/next")
def next_up(student_id: str, k: int | None = Query(None, ge=1), course_id: str | None = None):
    """"Học tiếp" = Course-order (baseline mạnh nhất đã đo, test R@10 0,199): video kế tiếp sau video xem gần nhất
    trong khóa. Lý do = chính quy tắc (đúng theo cách xây dựng)."""
    check_student(student_id)
    r = get_recommender()
    if k is not None and k > int(r.cfg["max_k"]):
        raise HTTPException(422, f"k phải trong [1, {r.cfg['max_k']}]")
    check_course(r, course_id)
    out = r.next_up(student_id, k, course_id)
    out["as_of"] = local_time(r.cutoff)
    return out


# ---- Phiên demo (2026-12-06): đánh dấu "Đã xem" → gợi ý tính lại ngay, KHÔNG train lại, chỉ trong bộ nhớ ----
@app.get("/session")
def session(student_id: str):
    check_student(student_id)
    return get_recommender().session_info(student_id)


@app.post("/session/watch")
def session_watch(student_id: str, video_id: str):
    from src.serving.recommender import UnknownVideo
    check_student(student_id)
    try:
        return get_recommender().add_watch(student_id, video_id)
    except UnknownVideo:
        raise HTTPException(404, f"không có video '{video_id}' trong dữ liệu") from None
    except ValueError as e:
        raise HTTPException(422, str(e)) from None


@app.delete("/session")
def session_reset(student_id: str):
    check_student(student_id)
    return get_recommender().reset_session(student_id)


@app.get("/profile")
def profile(student_id: str, limit: int = Query(20, ge=1, le=200)):
    """Lịch sử học (trước mốc) + khóa đăng ký + concept đã học, cho UI hiển thị."""
    from src.serving.translate import SOURCE
    check_student(student_id)
    db, r = get_db(), get_recommender()
    hist = translated(translated(db.history(student_id, limit), "title"), "course_name")
    for h in hist:
        h["time"] = local_time(h["ts"])
    s = r.index_of(student_id)
    if r.is_new(s):  # sinh viên mới: không có trong DuckDB — khóa do quản trị gán, đăng ký ở mốc
        courses = [{"course_id": r.course_ids[c], "name": r.names_zh["course"][c], "enroll_ts": r.cutoff - 1}
                   for c in r.new_courses[s]]
    else:
        courses = db.enrolled_courses(student_id)
    courses = translated(courses, "name")
    for c in courses:
        c["time"] = local_time(c["enroll_ts"])
    n = db.n_history(student_id)
    return {"student_id": student_id, "as_of": local_time(r.cutoff), "has_history": n > 0, "n_history": n,
            "history": hist, "enrolled_courses": courses,
            "concepts_seen": translated(db.concepts_seen(student_id), "concept_name"),
            "translation": f"tên hiển thị: {SOURCE} — trường *_zh là tên gốc",
            "note": "concepts_seen = concept của video đã xem (không đo mức hiểu: dữ liệu không có đúng/sai)."}


@app.get("/courses")
def courses(student_id: str):
    """122 khóa để chọn MỤC TIÊU (GĐ3): đã đăng ký trước, rồi khóa có nhiều video đã xem."""
    check_student(student_id)
    return {"student_id": student_id, "courses": get_recommender().courses(student_id)}


@app.get("/path")
def learning_path(student_id: str, course_id: str, target_rank: int | None = Query(None, ge=1),
                  length: int | None = Query(None, ge=1)):
    """Lộ trình theo mục tiêu (GĐ3): video chưa xem của khóa từ vị trí hiện tại đến video đích, rút gọn theo điểm
    model rồi xếp theo thứ tự chương. Implemented, CHƯA Validated."""
    from src.serving.recommender import UnknownCourse
    check_student(student_id)
    r = get_recommender()
    try:
        out = r.learning_path(student_id, course_id, target_rank, length)
    except UnknownCourse:
        raise HTTPException(404, f"không có khóa '{course_id}' trong dữ liệu") from None
    except ValueError as e:
        raise HTTPException(422, str(e)) from None
    out["as_of"] = local_time(r.cutoff)
    if out["strategy"] == "popularity":
        out["warning"] = ("Sinh viên chưa có lịch sử và chưa đăng ký khóa nào → lộ trình rút gọn theo độ PHỔ BIẾN, "
                          "không cá nhân hóa.")
    return out


@app.get("/students")
def students_route(request: Request, limit: int = Query(20, ge=1, le=200)):
    """Như `students`, nhưng sinh viên đăng nhập chỉ thấy CHÍNH MÌNH (quản trị thấy cả mẫu demo)."""
    out = students(limit)
    me = request.state.user
    if me["role"] == "student":
        r = get_recommender()
        out["students"] = [{"student_id": me["user"], "n_history": r.n_history_of(r.index_of(me["user"]))}]
    return out


# ---- Quản lý tài khoản + sinh viên (2026-12-24): thêm sinh viên mới, KHÓA chứ không xóa, đặt lại mật khẩu ----
class NewStudent(BaseModel):
    username: str
    password: str
    course_ids: list[str]


class Lock(BaseModel):
    locked: bool


class Password(BaseModel):
    password: str


def _account_row(acc: dict) -> dict:
    """Bản ghi tài khoản (không mã băm) + tên khóa (sinh viên mới) + số lượt "Đã xem" trong phiên."""
    r = get_recommender()
    acc = dict(acc)
    if acc.get("course_ids"):
        acc["courses"] = [{"course_id": c, "name": r.names["course"][r.course_of(c)]} for c in acc["course_ids"]]
    sid = acc.get("student_id")
    acc["n_session"] = len(r.session.get(r.index_of(sid), [])) if sid and acc["role"] == "student" else 0
    return acc


def _course_list() -> list[dict]:
    r = get_recommender()
    return sorted(({"course_id": r.course_ids[c], "name": r.names["course"][c], "n_videos": len(vids)}
                   for c, (vids, _) in r.course_seq.items()), key=lambda x: x["name"])


@app.get("/admin/accounts")
def admin_accounts():
    """Mọi tài khoản (configs/auth.yaml + sinh viên mới) + 122 khóa để chọn khi thêm sinh viên mới."""
    f = auth.ACCOUNTS_FILE
    rows = [_account_row(auth.public_account(login)) for login in auth.accounts()]
    rows.sort(key=lambda a: (a["role"] != "admin", a["source"] != "config",
                             int(a["login"]) if a["login"].isdigit() else 0, a["login"]))
    return {"accounts": rows, "courses": _course_list(),
            "file": str(f.relative_to(auth.ROOT)) if f.is_relative_to(auth.ROOT) else str(f)}


@app.post("/admin/new_students")
def admin_add_new_student(body: NewStudent):
    from src.serving.recommender import UnknownCourse
    r = get_recommender()
    try:
        for c in body.course_ids:
            r.course_of(c)  # kiểm khóa TRƯỚC khi ghi file
        acc = auth.add_new_student(body.username, body.password, body.course_ids)
    except UnknownCourse as e:
        raise HTTPException(404, f"không có khóa '{e.args[0]}' trong dữ liệu") from None
    except ValueError as e:
        raise HTTPException(422, str(e)) from None
    r.register_new(acc["student_id"], acc["course_ids"])
    return _account_row(acc)


@app.post("/admin/accounts/{login}/lock")
def admin_lock_account(login: str, body: Lock):
    try:
        return _account_row(auth.set_locked(login, body.locked))
    except KeyError:
        raise HTTPException(404, f"không có tài khoản '{login}'") from None
    except ValueError as e:
        raise HTTPException(422, str(e)) from None


@app.post("/admin/accounts/{login}/password")
def admin_reset_password(login: str, body: Password):
    try:
        return _account_row(auth.reset_password(login, body.password))
    except KeyError:
        raise HTTPException(404, f"không có tài khoản '{login}'") from None
    except ValueError as e:
        raise HTTPException(422, str(e)) from None


@lru_cache(maxsize=1)
def _roster_base() -> list[dict]:
    """Sinh viên của DỮ LIỆU trên graph phục vụ (trước mốc — không lộ "tương lai"): số video đã xem, số khóa đăng ký,
    lần xem gần nhất. Chỉ mã + số liệu học tập, KHÔNG dùng trường cá nhân của user.json."""
    import torch

    from src.graph.schema import WATCHED
    r = get_recommender()
    n = r.n_base
    w = r.graph[WATCHED]
    last = torch.full((n,), -1, dtype=torch.long).scatter_reduce(
        0, w.edge_index[0], w.edge_time.long(), reduce="amax", include_self=True)
    return [{"student_id": r.student_ids[i], "n_history": int(r.n_history[i]), "n_enrolled": int(r.n_enrolled[i]),
             "last_ts": int(last[i])} for i in range(n)]


@app.get("/admin/roster")
def admin_roster():
    """Toàn bộ sinh viên (dữ liệu + sinh viên mới) cho mục Quản trị › Sinh viên. Cách gợi ý = recommender.strategy
    (có tính lượt "Đã xem" trong phiên). Lọc / tìm / phân trang ở trình duyệt."""
    r = get_recommender()
    login_of = {a["student_id"]: (login, bool(a.get("locked"))) for login, a in auth.accounts().items()
                if a.get("student_id")}
    rows = [dict(x) for x in _roster_base()]
    rows += [{"student_id": sid, "n_history": 0, "n_enrolled": len(r.new_courses[s]), "last_ts": -1}
             for sid, s in r.new_idx.items()]
    for x in rows:
        s = r.index_of(x["student_id"])
        if r.session.get(s):  # có lượt xem trong phiên → đọc từ khung nhìn riêng (dựng ~0,5 s nếu chưa có)
            x["n_history"] = r.n_history_of(s)
        x["n_session"] = len(r.session.get(s, []))
        x["strategy"] = "rgcn" if x["n_history"] > 0 else ("popularity_enrolled" if x["n_enrolled"] > 0 else "popularity")
        x["last_watch"] = local_time(x.pop("last_ts")) if x["last_ts"] >= 0 else None
        x["new"] = r.is_new(s)
        x["login"], x["locked"] = login_of.get(x["student_id"], (None, False))
    return {"students": rows, "n_total": len(rows), "as_of": local_time(r.cutoff)}


def students(limit: int = 20):
    """`limit` student_id CÓ lịch sử, lấy ĐỀU theo chỉ số (xác định). KHÔNG xếp theo độ dài lịch sử: user lịch sử
    rất dài là nhóm R-GCN yếu nhất (W05) → demo sẽ thiên lệch; cũng không chọn user có gợi ý 'đẹp'."""
    import torch
    r = get_recommender()
    n = r.n_history
    has = torch.nonzero(n > 0).flatten()
    pick = has[torch.linspace(0, len(has) - 1, min(limit, len(has))).long()].tolist()
    return {"n_with_history": len(has), "n_total": len(r.student_ids), "sampling": "đều theo chỉ số",
            "students": [{"student_id": r.student_ids[i], "n_history": int(n[i])} for i in pick]}


# ---- Trang Quản trị (2026-11-29): bằng chứng nghiên cứu cho frontend/admin.html ----
# KHÔNG gõ tay con số nào: gọi lại ĐÚNG các hàm đã sinh báo cáo (report.py / explain.py) trên artifacts đã có.
# Không train, không đổi kết quả. Tính một lần (~5 s) rồi giữ trong bộ nhớ. Thiếu artifacts (clone mới) → 503.
def _num(x):
    import math
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


@lru_cache(maxsize=1)
def admin_summary() -> dict:
    import json

    import numpy as np
    import pandas as pd
    import torch
    import yaml

    from src.eval import explain as E
    from src.eval import report as R

    root = R.ROOT
    cfg = yaml.safe_load(open(root / "configs/model_rgcn.yaml", encoding="utf-8"))
    seeds = list(cfg["seeds_for_report"])

    # 1. Bảng L1 (pool global, mean ± std qua seed) — report.summary_table
    s = R.summary_table(seeds).query("scope == 'global'")
    l1 = [{"model": row.model, "phase": row.phase, "n_runs": int(row.n_runs),
           **{m: _num(row[m]) for m in R.METRICS},
           **{m + "_std": _num(row[m + "_std"]) for m in R.METRICS}}
          for _, row in s.iterrows()]

    # 2. Kiểm định cuối, Holm trên 10 so sánh — report.final_tests
    ft = R.final_tests(seeds)
    tests = [{"family": r["họ"], "model": r["R-GCN − model"],
              "val_delta": _num(r["val Δ"]), "val_ci": r["val CI95"], "val_wins": r["val seed R-GCN hơn"],
              "test_delta": _num(r["test Δ"]), "test_ci": r["test CI95"], "test_wins": r["test seed R-GCN hơn"],
              "val_p_holm": r["val p Holm"], "test_p_holm": r["test p Holm"], "verdict": r["kết luận (Holm, val + test)"]}
             for _, r in ft.iterrows()]

    # 3. Ablation: R@10 mean ± std qua seed cho mỗi cấu hình (report.ABLATION)
    ablation = []
    for name, pat in R.ablation_available(seeds).items():
        res = [json.loads((d / "metrics.json").read_text())["results"] for d in R.run_dirs(pat, seeds)]
        row = {"config": name}
        for phase in ("test", "val"):
            v = np.array([x[phase]["global"]["recall@10"] for x in res])
            row[f"{phase}_r10"], row[f"{phase}_r10_std"] = float(v.mean()), float(v.std(ddof=1))
        ablation.append(row)

    # 4. Explainability — explain.compare_with_sanity (seed gốc) + explain.seed_table (5 seed, cùng mẫu user)
    ex = cfg["explain"]
    q, eseed = float(ex["faithful_quantile"]), int(ex["seed"])
    art = root / "artifacts"
    a, b = (pd.read_parquet(art / f"explain_fidelity{u}.parquet") for u in ("", "_untrained"))
    sanity = E.compare_with_sanity(a, b, q, eseed)
    sanity_rows = [{"control": r["đối chứng"], "kind": r["loại đường"], "n_paths": int(r["số đường"]),
                    "trained": _num(r["% faithful ĐÃ train"]), "untrained": _num(r["% faithful CHƯA train"]),
                    "diff": _num(r["chênh"]), "ci_low": _num(r["CI95 thấp"]), "ci_high": _num(r["CI95 cao"])}
                   for _, r in sanity.iterrows()]
    sp = torch.load(root / cfg["splits_dir"] / "split.pt", weights_only=False)
    keep = set(E.sample_users(sp, ex | {"n_users": 50}).tolist())
    pairs = {}
    for sd in seeds:
        tag = "" if f"rgcn_wd0_s{sd}" == ex["model_run"] else f"_s{sd}"
        fa, fb = (pd.read_parquet(art / f"explain_fidelity{tag}{u}.parquet") for u in ("", "_untrained"))
        pairs[sd] = (fa[fa.user.isin(keep)].reset_index(drop=True), fb[fb.user.isin(keep)].reset_index(drop=True))
    st = E.seed_table(pairs, q, eseed)
    st = st[st.seed != "mean ± std"]
    seed_rows = [{"seed": int(r["seed"]), "n_paths": int(r["số đường"]),
                  **{f"{k}_{f}": _num(r[f"{c} {g}"]) for c, k in (("CHÍNH", "main"), ("CHẶT", "strict"), ("tốt nhất", "best"))
                     for g, f in (("chênh", "diff"), ("CI thấp", "ci_low"), ("CI cao", "ci_high"))}}
                 for _, r in st.iterrows()]
    n_recs = int(ex["n_users"]) * int(ex["top_k"])
    with_path = int(a[["user", "video"]].drop_duplicates().shape[0])

    # 5. Correctness KIỂM LẠI NGAY: đúng các đường demo HIỂN THỊ (cùng cách chọn với recommender.explanations) cho
    #    top-5 của sinh viên demo — verify_path độc lập trên graph phục vụ.
    rec = get_recommender()
    n_checked = n_bad = 0
    for st_row in students(int(rec.cfg["demo_students"]))["students"]:
        s_idx = rec.index_of(st_row["student_id"])
        for v in rec.ranked(s_idx, int(rec.cfg["default_k"]), view=rec.base)[0]:  # gốc: bỏ qua phiên demo
            for p in (p for ps in rec.shown_paths(s_idx, v, rec.base)[1].values() for p in ps):
                n_checked += 1
                n_bad += not E.verify_path(rec.graph, p)

    return {
        "seeds": seeds, "model_run": cfg["serving"]["model_run"],
        "l1": l1, "tests": tests, "alpha": R.ALPHA, "ablation": ablation, "ablation_ref": R.ABL_REF,
        "explain": {"n_recs": n_recs, "n_recs_with_path": with_path, "n_paths_tested": int(len(a)),
                    "faithful_quantile": q, "n_controls": int(ex["n_random_controls"]),
                    "sanity": sanity_rows, "seeds": seed_rows, "seed_users": len(keep),
                    "demo_paths_checked": n_checked, "demo_paths_wrong": n_bad},
        "sources": ["artifacts/*/metrics.json", "artifacts/*/per_user_*.parquet", "artifacts/explain_fidelity*.parquet"],
    }


def _pairs(ei, n_dst: int):
    """Cạnh (u, v) → một số nguyên u·n_dst + v, để so tập cạnh bằng torch.isin."""
    return ei[0].long() * n_dst + ei[1].long()


@lru_cache(maxsize=1)
def admin_data() -> dict:
    """Trang Quản trị · Dữ liệu: đồ thị đầy đủ + cách chia + kiểm lại chống leakage NGAY trên split.pt."""
    import json

    import numpy as np
    import torch
    import yaml

    from src.graph.schema import WATCHED

    root = get_recommender().root
    gcfg = yaml.safe_load(open(root / "configs/graph.yaml", encoding="utf-8"))
    scfg = yaml.safe_load(open(root / "configs/split.yaml", encoding="utf-8"))
    proc = root / gcfg["processed_dir"]
    stats = json.loads((proc / "hetero_graph_stats.json").read_text(encoding="utf-8"))
    sstats = json.loads((proc / "splits" / "split_stats.json").read_text(encoding="utf-8"))
    g = torch.load(proc / "hetero_graph.pt", weights_only=False)

    nodes = {nt: int(g[nt].num_nodes) for nt in g.node_types}
    degree = []
    for et in g.edge_types:
        ei = g[et].edge_index
        for side, nt in ((0, et[0]), (1, et[2])):
            d = np.bincount(ei[side].numpy(), minlength=nodes[nt])
            degree.append({"relation": et[1], "node": nt, "edges": int(ei.size(1)), "median": float(np.median(d)),
                           "mean": float(d.mean()), "p90": float(np.percentile(d, 90)), "max": int(d.max()),
                           "zero": float((d == 0).mean())})
    density = g[WATCHED].num_edges / (nodes["student"] * nodes["video"])

    # Kiểm lại chống leakage (cùng điều kiện với tests/test_split_leakage.py), đếm số VI PHẠM
    sp = torch.load(proc / "splits" / "split.pt", weights_only=False)
    nv = nodes["video"]
    cut = {"train": sp["t_train"], "val": sp["t_train"], "test": sp["t_val"]}
    checks = []
    bad = sum(int((sp["graphs"][ph][et].edge_time >= cut[ph]).sum())
              for ph in cut for et in sp["graphs"][ph].edge_types if "edge_time" in sp["graphs"][ph][et])
    checks.append({"name": "Mọi cạnh có thời gian trong đồ thị lịch sử nằm TRƯỚC mốc của giai đoạn "
                           "(train, val: mốc train · test: mốc val)", "violations": bad})
    msg = _pairs(sp["graphs"]["train"][WATCHED].edge_index, nv)
    checks.append({"name": "Cạnh làm nhãn khi train KHÔNG nằm trong đồ thị truyền tin của train",
                   "violations": int(torch.isin(_pairs(sp["targets"]["train_sup"], nv), msg).sum())})
    checks.append({"name": "Cạnh đáp án val / test KHÔNG nằm trong đồ thị lịch sử model dùng để chấm",
                   "violations": sum(int(torch.isin(_pairs(sp["targets"][ph], nv),
                                                    _pairs(sp["graphs"][ph][WATCHED].edge_index, nv)).sum())
                                     for ph in ("val", "test"))})
    rev = ("video", "rev_watched", "student")
    checks.append({"name": "Cạnh ngược thêm SAU khi chia: mỗi đồ thị có đúng bản ngược của cạnh xuôi, không hơn",
                   "violations": sum(abs(sp["graphs"][ph][WATCHED].num_edges - sp["graphs"][ph][rev].num_edges)
                                     for ph in cut)})
    hist = torch.bincount(sp["graphs"]["test"][WATCHED].edge_index[0], minlength=nodes["student"])
    checks.append({"name": "Sinh viên được chấm (warm) đều có lịch sử trước mốc",
                   "violations": int((hist[sp["warm"]["test"]] == 0).sum())})

    return {"nodes": nodes, "edges": {k.split("__")[1]: v for k, v in stats["edges"].items()},
            "density": density, "degree": degree,
            "concept_filter": {"max_degree": stats["max_concept_degree"], "covers_kept": stats["edges"]["video__covers__concept"],
                               "covers_dropped": stats["covers_dropped_by_degree"], "concepts_isolated": stats["concepts_isolated"]},
            "split": {"t_min": local_time(int(g[WATCHED].edge_time.min())), "t_max": local_time(int(g[WATCHED].edge_time.max())),
                      "t_train": local_time(sp["t_train"]), "t_val": local_time(sp["t_val"]),
                      "ratios": {k: scfg[f"{k}_ratio"] for k in ("train", "val", "test")},
                      "message_share": 1 - scfg["disjoint_train_ratio"], **sstats},
            "checks": checks}


@lru_cache(maxsize=1)
def admin_students() -> dict:
    """Trang Quản trị · Tra cứu: R@10 từng sinh viên test (R-GCN TB 5 seed, Course-order) — report.per_user."""
    import pandas as pd
    import torch
    import yaml

    from src.graph.schema import WATCHED

    from src.eval import report as R

    root = get_recommender().root
    seeds = list(yaml.safe_load(open(root / "configs/model_rgcn.yaml", encoding="utf-8"))["seeds_for_report"])
    a, b = R.per_user("R-GCN", seeds), R.per_user("Course-order", seeds)
    assert a.index.equals(b.index), "khác tập user"
    ids = get_recommender().student_ids
    demo = {s["student_id"] for s in students(int(get_recommender().cfg["demo_students"]))["students"]}
    # độ phổ biến lịch sử = TB số người xem các video trong lịch sử (graph phục vụ = lịch sử test) — như
    # analysis.popularity_table (W09 mục F)
    w = get_recommender().graph[WATCHED].edge_index
    n_watch = torch.bincount(w[1], minlength=len(get_recommender().video_ids)).float()
    hist_pop = pd.Series(n_watch[w[1]].numpy()).groupby(w[0].numpy()).mean()
    rows = [{"student_id": ids[u], "n_history": int(r.n_history), "n_gt": int(r.n_gt), "n_gt_new": int(r.n_gt_cold_item),
             "enrolled": bool(r.has_enrollment), "r10_rgcn": float(r["recall@10"]), "r10_co": float(b.at[u, "recall@10"]),
             "hist_pop": _num(hist_pop.get(u)), "demo": ids[u] in demo}
            for u, r in a.iterrows()]
    return {"seeds": seeds, "phase": "test", "pool": "global", "rows": rows}


# ---- So với thực tế (2026-12-09): top-10 của 3 phương pháp cạnh nhau + video sinh viên THẬT SỰ xem sau mốc ----
# Chỉ HIỂN THỊ kết quả đánh giá (tập test, sau khi đã chốt model) — không dùng để chọn gì. Khung nhìn GỐC (bỏ phiên demo).
COMPARE = [("Popularity", "popularity", "popularity"), ("Course-order", "course_order", "course_order"),
           ("R-GCN", "rgcn", None)]  # (tên, strategy của recommender.ranked, thư mục artifacts; None = serving.model_run)


@lru_cache(maxsize=1)
def test_truth() -> tuple[dict[int, list[int]], dict]:
    """(đáp án test của warm user, R@10 đã lưu theo user của từng phương pháp — để đối chiếu)."""
    import pandas as pd
    import torch
    rec = get_recommender()
    sp = torch.load(rec.root / "data/processed/splits/split.pt", weights_only=False)
    warm = set(sp["warm"]["test"].tolist())
    t = sp["targets"]["test"]
    gt: dict[int, set[int]] = {}
    for u, v in zip(t[0].tolist(), t[1].tolist()):
        if u in warm:
            gt.setdefault(u, set()).add(v)
    saved = {}
    for name, _, run in COMPARE:
        d = pd.read_parquet(rec.root / "artifacts" / (run or rec.cfg["model_run"]) / "per_user_test.parquet")
        saved[name] = d[d.scope == "global"].set_index("user")
    return {u: sorted(v) for u, v in gt.items()}, saved


def admin_compare(student_id: str, k: int = 10) -> dict:
    from src.graph.schema import WATCHED

    rec = get_recommender()
    s = check_student(student_id)
    gt, saved = test_truth()
    if s not in gt:
        raise HTTPException(404, f"{student_id} không thuộc tập sinh viên được chấm trên test")
    truth = set(gt[s])
    n_all = len(rec.video_ids)
    methods = []
    rank_of: dict[str, dict[int, int]] = {}
    for name, strategy, _ in COMPARE:
        order, _ = rec.ranked(s, n_all, strategy=strategy, view=rec.base)
        rank_of[name] = {v: i + 1 for i, v in enumerate(order)}
        top = order[:k]
        hits = sum(v in truth for v in top)
        methods.append({"name": name, "recall": hits / len(truth),
                        "recall_saved": _num(saved[name].at[s, "recall@10"]) if s in saved[name].index else None,
                        "items": [{**rec._video(v), "hit": v in truth} for v in top]})
    w = rec.graph[WATCHED]
    m = w.edge_index[0] == s
    vids, ts = w.edge_index[1][m].tolist(), w.edge_time[m].tolist()
    last = [rec._video(v) for v, _ in sorted(zip(vids, ts), key=lambda x: (x[1], x[0]), reverse=True)[:5]]
    truth_rows = [{**rec._video(v), "ranks": {n: rank_of[n].get(v) for n in rank_of}} for v in gt[s]]
    return {"student_id": student_id, "k": k, "model_run": rec.cfg["model_run"], "n_history": len(vids), "n_videos": n_all,
            "recent": last, "truth": truth_rows, "methods": methods}


@app.get("/admin/compare")
def admin_compare_route(student_id: str):
    """So với thực tế: top-10 Popularity / Course-order / R-GCN (seed phục vụ) + đáp án test của MỘT sinh viên."""
    return admin_compare(student_id)


@lru_cache(maxsize=1)
def admin_extensions() -> dict:
    """Mở rộng đã thử (kết quả ÂM): RQ4, cổng 0, đồ thị xáo trộn, trộn điểm — số từ CHÍNH hàm của report.py / analysis.py."""
    import yaml

    from src.eval import analysis as A
    from src.eval import report as R

    root = get_recommender().root
    cfg = yaml.safe_load(open(root / "configs/model_rgcn.yaml", encoding="utf-8"))
    seeds = list(cfg["seeds_for_report"])
    rq4 = {ph: R.seed_diffs(R.WS, R.RUNS["R-GCN"], seeds, ph) for ph in ("val", "test")}
    crit = R.seed_criterion(R.WS, R.RUNS["R-GCN"], seeds)
    verdict = "kết luận (≥4/5 seed, val + test)"
    # Đồ thị xáo trộn (2026-12-10): thật − xáo = TIÊU CHÍ; xáo − chỉ S–V = mô tả (cùng hàm report.py --shuffle)
    sv = R.RUNS["R-GCN chỉ student–video (RQ1)"]
    shuffle = {ph: R.seed_diffs(R.RUNS["R-GCN"], R.SHUF, seeds, ph) for ph in ("val", "test")}
    shuffle_sv = {ph: R.seed_diffs(R.SHUF, sv, seeds, ph) for ph in ("val", "test")}
    # Trộn điểm (2026-12-10): cùng hàm analysis.py --fusion; breakdown DataFrame → bản ghi JSON
    F = A.fusion_compute(cfg, seeds)
    fusion = {"best": str(F["best"]), "co": F["co"], "rgcn": F["rgcn"], "test_best": F["test_best"],
              "val_curve": [{"lam": str(lam), "r10": F["val_mean"][lam]} for lam in F["lambdas"]],
              "per_seed": F["per_seed"], "counts": F["counts"], "verdict": F["verdict"],
              "groups": json.loads(F["breakdown"].to_json(orient="records", force_ascii=False))}
    return {"seeds": seeds, "min_seeds": R.MIN_SEEDS, "rq4": {"threshold": R.WS_THRESHOLD, **rq4,
                                                              "verdict": crit[verdict]},
            "gate0": A.gate0_compute(cfg, seeds),
            "shuffle": {**shuffle, "sv": shuffle_sv,
                        "verdict": R.seed_criterion(R.RUNS["R-GCN"], R.SHUF, seeds)[verdict]},
            "fusion": fusion}


@app.get("/admin/extensions")
def admin_extensions_route():
    """Mở rộng đã thử: RQ4 + cổng 0 + đồ thị xáo trộn + trộn điểm. Tính lại từ artifacts, ~1 phút lần đầu."""
    try:
        return admin_extensions()
    except FileNotFoundError as e:
        raise HTTPException(503, f"thiếu artifacts: {e}") from None


FOLLOWUPS_CACHE = Path(__file__).resolve().parents[2] / "artifacts" / "admin_followups.json"  # gitignored


def _followups_inputs() -> list[Path]:
    """Mọi thứ kết quả followups phụ thuộc: split, Course-order, R-GCN 5 seed, config + code phân tích."""
    import yaml

    from src.eval.report import RUNS, run_dirs

    root = FOLLOWUPS_CACHE.parents[1]
    cfg = yaml.safe_load(open(root / "configs/model_rgcn.yaml", encoding="utf-8"))
    files = [root / cfg["splits_dir"] / "split.pt", root / "artifacts/course_order/metrics.json",
             root / "configs/model_rgcn.yaml", root / "src/eval/analysis.py"]
    for d in run_dirs(RUNS["R-GCN"], list(cfg["seeds_for_report"])):
        files += [d / "metrics.json", d / "model.pt"]
    return files


def _fingerprint(files: list[Path]) -> dict:
    root = FOLLOWUPS_CACHE.parents[1]
    return {str(f.relative_to(root)): [f.stat().st_mtime_ns, f.stat().st_size] for f in files}


@lru_cache(maxsize=1)
def admin_followups() -> dict:
    """Kết quả followups, lưu đệm ở artifacts/admin_followups.json (2026-12-24): đầu vào không đổi (mtime + cỡ file)
    → đọc file, mở trang ngay; khác / thiếu → tính lại (~3–4 phút) rồi ghi đè (file tạm + os.replace)."""
    import os

    from fastapi.encoders import jsonable_encoder

    fp = _fingerprint(_followups_inputs())
    try:
        saved = json.loads(FOLLOWUPS_CACHE.read_text(encoding="utf-8"))
        if saved.get("inputs") == fp:
            return saved["data"]
    except (FileNotFoundError, json.JSONDecodeError, AttributeError):
        pass
    data = jsonable_encoder(_followups_compute())  # cùng dạng JSON dù tính mới hay đọc file
    tmp = FOLLOWUPS_CACHE.with_suffix(".tmp")
    tmp.write_text(json.dumps({"inputs": fp, "data": data}, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, FOLLOWUPS_CACHE)
    return data


def _followups_compute() -> dict:
    """Thử thêm sau RQ3 (2026-12-11, kết quả ÂM): xếp lại có học (LTR) + bài đã bỏ qua — CHÍNH hàm của
    analysis.py --ltr / --skipped (LTR ~3 phút: CV chọn C trên val + chấm test MỘT lần như artifact)."""
    import numpy as np
    import yaml

    from src.eval import analysis as A

    root = get_recommender().root
    cfg = yaml.safe_load(open(root / "configs/model_rgcn.yaml", encoding="utf-8"))
    seeds = list(cfg["seeds_for_report"])

    def ms(rows, key):
        v = [r[key] for r in rows]
        return [float(np.mean(v)), float(np.std(v, ddof=1))]

    L = A.ltr_compute(cfg, seeds, test=True)
    P = L["per_seed"]
    ltr = {"n_users": L["n_users"], "co": L["co"], "alpha_tc1": A.LTR_ALPHA_TC1, "n_cand": A.LTR_N,
           "n_features": len(A.LTR_FEATURES), "f4": A.LTR_F4,
           **{k: ms(P, k) for k in ("val_rgcn", "test_rgcn", "val_ltr", "test_ltr", "val_no4", "test_no4",
                                    "val_ceiling", "test_ceiling")},
           "per_seed": [{"seed": r["seed"], "C": r["C đầy đủ"],
                         **{f"{ph}_{tc}": list(r[f"{ph}_{tc}"]) for ph in ("val", "test") for tc in ("tc1", "tc2")}}
                        for r in P],
           "coef": {f: ms([r["coef"] for r in P], f) for f in A.LTR_FEATURES},
           "tc1": L["tc1"], "tc2": L["tc2"],
           "verdict_tc1": A.ltr_verdict(L["tc1"]), "verdict_tc2": A.ltr_verdict(L["tc2"]),
           "groups": json.loads(L["breakdown"].to_json(orient="records", force_ascii=False))}

    S = A.skipped_compute(cfg, seeds)
    Q = S["per_seed"]
    skipped = {"k": A.SKIP_K, "cover": S["cover"],
               "methods": {ph: {name: float(h.mean()) for name, (h, _) in m.items()} for ph, m in S["methods"].items()},
               "rgcn": {ph: ms(Q, f"{ph}_hit") for ph in ("val", "test")},
               "per_seed": [{"seed": r["seed"], **{f"{ph}_main": list(r[f"{ph}_main"]) for ph in ("val", "test")}}
                            for r in Q],
               "main": S["main"], "pop": S["pop"], "verdict": S["verdict"]}
    return {"seeds": seeds, "ltr": ltr, "skipped": skipped}


@app.get("/admin/followups")
def admin_followups_route():
    """Thử thêm sau RQ3: xếp lại có học + bài đã bỏ qua. Đọc artifacts/admin_followups.json; chưa có / đầu vào
    đổi → tính lại từ artifacts (~3–4 phút)."""
    try:
        return admin_followups()
    except FileNotFoundError as e:
        raise HTTPException(503, f"thiếu artifacts: {e}") from None


@app.get("/admin/data")
def admin_data_route():
    """Số liệu đồ thị + cách chia + kiểm lại chống leakage (trang Quản trị · Dữ liệu)."""
    try:
        return admin_data()
    except FileNotFoundError as e:
        raise HTTPException(503, f"thiếu dữ liệu đã xử lý: {e}") from None


@app.get("/admin/students")
def admin_students_route():
    """R@10 từng sinh viên test (trang Quản trị · Tra cứu sinh viên). Phân tích SAU khi đã chốt model."""
    try:
        return admin_students()
    except FileNotFoundError as e:
        raise HTTPException(503, f"thiếu artifacts: {e}") from None


@app.get("/admin/summary")
def admin():
    """Số liệu cho trang Quản trị (Model & RQ, Explainability) — tính lại từ artifacts, không gõ tay."""
    try:
        return admin_summary()
    except FileNotFoundError as e:
        raise HTTPException(503, f"thiếu artifacts để tính bằng chứng: {e}") from None


# ---- Frontend demo (W07, 2026-11-26) — PHẢI ở CUỐI file ----
# Route API ở trên được khớp TRƯỚC; mọi đường dẫn khác ("/", "/vendor/...") rơi vào thư mục frontend/.
# Cùng origin với API → không cần CORS. Không có frontend/ (máy khác, CI) → API vẫn chạy bình thường.
if FRONTEND.exists():
    app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
