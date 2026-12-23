"""auth.py — đăng nhập + phân quyền cho DEMO (2026-12-12). Chỉ thư viện chuẩn, không thêm phụ thuộc.

Trạng thái: Implemented + Tested, CHỈ phục vụ demo — KHÔNG phải hệ thống bảo mật thực tế (không chống dò mật khẩu,
không HTTPS, không đổi mật khẩu, không đăng ký: tài khoản cố định trong configs/auth.yaml).

- Mật khẩu: chỉ lưu mã băm scrypt + salt ngẫu nhiên riêng từng tài khoản (`hash_password`). scrypt cố ý CHẬM và tốn
  RAM → dò mật khẩu từ mã băm bị lộ đắt hơn nhiều so với sha256. So sánh bằng hmac.compare_digest (thời gian hằng).
- Phiên: cookie `session` = base64url(JSON {u, r, exp}) + "." + HMAC-SHA256(khóa bí mật). Người dùng ĐỌC được nội dung
  (không mã hóa) nhưng KHÔNG sửa được (đổi một byte → chữ ký sai). Khóa: biến môi trường HGNN_SECRET, không có →
  sinh ngẫu nhiên mỗi lần khởi động (khởi động lại = đăng nhập lại).
- Phân quyền (`decide`): mặc định CẤM, chỉ mở theo danh sách. Kiểm ở server cho MỌI request — ẩn nút trên giao diện
  không phải là bảo vệ.

Lệnh: python -m src.serving.auth hash   → nhập mật khẩu (không hiện), in chuỗi password_hash cho configs/auth.yaml.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COOKIE = "session"
SECRET = os.environ.get("HGNN_SECRET", "").encode() or secrets.token_bytes(32)
SCRYPT = {"n": 2**14, "r": 8, "p": 1}  # ~16 MB RAM, ~50 ms mỗi lần kiểm

# ---- quy tắc phân quyền (mặc định CẤM) ----
PUBLIC = {"/health", "/login", "/logout", "/login.html"}
PUBLIC_PREFIX = ("/vendor/",)
PAGES = {"/", "/index.html", "/admin.html"}  # chưa đăng nhập / không đủ quyền → chuyển trang thay vì trả 401/403
STUDENT_ALLOWED = {"/", "/index.html", "/me", "/recommend", "/next", "/session", "/session/watch", "/profile",
                   "/courses", "/path", "/students"}


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode(), salt=salt, dklen=32, **SCRYPT)
    return f"scrypt${SCRYPT['n']}${SCRYPT['r']}${SCRYPT['p']}${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, n, r, p, salt, dk = stored.split("$")
        if algo != "scrypt":
            return False
        got = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=int(n), r=int(r), p=int(p),
                             dklen=len(bytes.fromhex(dk)))
        return hmac.compare_digest(got.hex(), dk)
    except (ValueError, TypeError):
        return False


_DUMMY = hash_password("không-phải-mật-khẩu-nào")  # tài khoản không tồn tại vẫn tốn một lần scrypt (thời gian như nhau)


@lru_cache(maxsize=1)
def load_config(path: str = "configs/auth.yaml") -> dict:
    import yaml
    cfg = yaml.safe_load(open(ROOT / path, encoding="utf-8"))
    cfg["accounts"] = {str(k): v for k, v in cfg["accounts"].items()}  # tên "1".."20" (YAML có thể đọc thành số)
    for name, a in cfg["accounts"].items():
        if a["role"] not in ("admin", "student"):
            raise ValueError(f"vai trò không hợp lệ cho '{name}': {a['role']}")
    return cfg


def _user(login: str, role: str) -> dict:
    """Phiên mang `user` = MÃ SINH VIÊN được xem (student_id trong config, 2026-12-23: tên đăng nhập 1–20 khác mã) —
    phân quyền (`decide`) + API so với mã này. Tài khoản không có student_id (admin) → user = tên đăng nhập."""
    acc = load_config()["accounts"][login]
    return {"user": acc.get("student_id", login), "role": role}


def authenticate(username: str, password: str) -> dict | None:
    """{user, role, login} nếu đúng, None nếu sai tên HOẶC sai mật khẩu (không nói là sai cái nào)."""
    acc = load_config()["accounts"].get(username)
    ok = verify_password(password, acc["password_hash"] if acc else _DUMMY)
    return {**_user(username, acc["role"]), "login": username} if acc and ok else None


def make_token(user: dict, now: float | None = None) -> str:
    """Cookie lưu TÊN ĐĂNG NHẬP (`login`, mặc định = user) — đọc lại thì tra config ra mã sinh viên."""
    exp = int((now or time.time()) + 3600 * float(load_config()["session_hours"]))
    body = _b64(json.dumps({"u": user.get("login", user["user"]), "r": user["role"], "exp": exp},
                           separators=(",", ":")).encode())
    return body + "." + _b64(hmac.new(SECRET, body.encode(), hashlib.sha256).digest())


def read_token(token: str | None, now: float | None = None) -> dict | None:
    """{user, role} nếu chữ ký đúng và chưa hết hạn, ngược lại None."""
    if not token or token.count(".") != 1:
        return None
    body, sig = token.split(".")
    want = _b64(hmac.new(SECRET, body.encode(), hashlib.sha256).digest())
    if not hmac.compare_digest(sig, want):
        return None
    try:
        d = json.loads(_unb64(body))
    except ValueError:
        return None
    if d.get("exp", 0) <= (now or time.time()) or d.get("u") not in load_config()["accounts"]:
        return None
    return _user(d["u"], d["r"])


def decide(user: dict | None, path: str, student_ids: list[str]) -> str:
    """'ok' | 'login' (chưa đăng nhập) | 'forbidden'. `path` đã chuẩn hóa; `student_ids` = MỌI giá trị student_id
    trong query (?student_id=a&student_id=b → kiểm cả hai, vì FastAPI lấy giá trị cuối)."""
    if path in PUBLIC or path.startswith(PUBLIC_PREFIX):
        return "ok"
    if user is None:
        return "login"
    if user["role"] == "admin":
        return "ok"
    if path in STUDENT_ALLOWED and all(s == user["user"] for s in student_ids):
        return "ok"
    return "forbidden"


def normalize(path: str) -> str | None:
    """Gộp '//' thừa; có đoạn '..' → None (từ chối: StaticFiles sẽ đi ngược thư mục, vượt qua quy tắc tiền tố)."""
    parts = [p for p in path.split("/") if p]
    if any(p in ("..", ".") for p in parts):
        return None
    return "/" + "/".join(parts)


if __name__ == "__main__":
    import getpass
    import sys
    if sys.argv[1:] != ["hash"]:
        sys.exit("dùng: python -m src.serving.auth hash")
    print(hash_password(getpass.getpass("Mật khẩu: ")))
