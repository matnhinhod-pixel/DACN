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
"""

from __future__ import annotations

from datetime import datetime
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="HGNN Learning Recommender")
FRONTEND = Path(__file__).resolve().parents[2] / "frontend"


@lru_cache(maxsize=1)
def get_recommender():
    from src.serving.recommender import ServingRecommender
    return ServingRecommender()


@lru_cache(maxsize=1)
def get_db():
    from src.serving.db import ServingDB
    return ServingDB(get_recommender().cutoff, get_recommender().root)


@lru_cache(maxsize=1)
def get_tz() -> ZoneInfo:
    import yaml
    r = get_recommender()
    return ZoneInfo(yaml.safe_load(open(r.root / "configs/data.yaml", encoding="utf-8"))["timezone"])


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


@app.get("/recommend")
def recommend(student_id: str, k: int | None = Query(None, ge=1)):
    """Top-K video + đường giải thích cho một sinh viên."""
    check_student(student_id)
    r = get_recommender()
    if k is not None and k > int(r.cfg["max_k"]):
        raise HTTPException(422, f"k phải trong [1, {r.cfg['max_k']}]")
    out = r.top_k(student_id, k)
    out["as_of"] = local_time(r.cutoff)
    if not out["has_history"]:
        out["warning"] = ("Sinh viên chưa có lịch sử trước mốc → gợi ý gần như KHÔNG cá nhân hóa "
                          "(chỉ dựa trên vector chung của model).")
    return out


@app.get("/profile")
def profile(student_id: str, limit: int = Query(20, ge=1, le=200)):
    """Lịch sử học (trước mốc) + khóa đăng ký + concept đã học, cho UI hiển thị."""
    from src.serving.translate import SOURCE
    check_student(student_id)
    db, r = get_db(), get_recommender()
    hist = translated(translated(db.history(student_id, limit), "title"), "course_name")
    for h in hist:
        h["time"] = local_time(h["ts"])
    courses = translated(db.enrolled_courses(student_id), "name")
    for c in courses:
        c["time"] = local_time(c["enroll_ts"])
    n = db.n_history(student_id)
    return {"student_id": student_id, "as_of": local_time(r.cutoff), "has_history": n > 0, "n_history": n,
            "history": hist, "enrolled_courses": courses,
            "concepts_seen": translated(db.concepts_seen(student_id), "concept_name"),
            "translation": f"tên hiển thị: {SOURCE} — trường *_zh là tên gốc",
            "note": "concepts_seen = concept của video đã xem (không đo mức hiểu: dữ liệu không có đúng/sai)."}


@app.get("/students")
def students(limit: int = Query(20, ge=1, le=200)):
    """`limit` student_id CÓ lịch sử, lấy ĐỀU theo chỉ số (xác định). KHÔNG xếp theo độ dài lịch sử: user lịch sử
    rất dài là nhóm R-GCN yếu nhất (W05) → demo sẽ thiên lệch; cũng không chọn user có gợi ý 'đẹp'."""
    import torch
    r = get_recommender()
    n = r.n_history
    has = torch.nonzero(n > 0).flatten()
    pick = has[torch.linspace(0, len(has) - 1, min(limit, len(has))).long()].tolist()
    return {"n_with_history": len(has), "n_total": len(r.student_ids), "sampling": "đều theo chỉ số",
            "students": [{"student_id": r.student_ids[i], "n_history": int(n[i])} for i in pick]}


# ---- Frontend demo (W07, 2026-11-26) — PHẢI ở CUỐI file ----
# Route API ở trên được khớp TRƯỚC; mọi đường dẫn khác ("/", "/vendor/...") rơi vào thư mục frontend/.
# Cùng origin với API → không cần CORS. Không có frontend/ (máy khác, CI) → API vẫn chạy bình thường.
if FRONTEND.exists():
    app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
