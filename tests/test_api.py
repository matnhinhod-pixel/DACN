"""test_api.py — Smoke test cho FastAPI. /health phải chạy ngay."""

from fastapi.testclient import TestClient

from src.serving.api import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


# TODO W07: test /recommend trả đúng số lượng K và có trường giải thích
