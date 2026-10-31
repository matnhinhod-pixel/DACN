"""api.py — FastAPI phục vụ gợi ý. Nạp model TĨNH (đã train), inference CPU.

Serving KHÔNG train. Chỉ nạp embeddings.pt + model.pt từ artifacts/, trả Top-K.
Nhờ vậy API nhẹ, chạy tốt trên laptop 8 GB không GPU.
"""

from __future__ import annotations

from fastapi import FastAPI

app = FastAPI(title="HGNN Learning Recommender")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/recommend")
def recommend(student_id: str, k: int = 5):
    """TODO: gọi recommender.top_k(student_id, k), trả list video + giải thích."""
    raise NotImplementedError


@app.get("/profile")
def profile(student_id: str):
    """TODO: trả lịch sử học + concept yếu của sinh viên (cho UI hiển thị)."""
    raise NotImplementedError
