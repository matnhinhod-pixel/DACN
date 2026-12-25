"""auth.py — đăng nhập + phân quyền cho DEMO (2026-12-12). Chỉ thư viện chuẩn, không thêm phụ thuộc.

Trạng thái: Implemented + Tested, CHỈ phục vụ demo — KHÔNG phải hệ thống bảo mật thực tế (không chống dò mật khẩu,
không HTTPS, sinh viên không tự đổi mật khẩu, không tự đăng ký: tài khoản mặc định trong configs/auth.yaml,
quản trị thêm / khóa / đặt lại mật khẩu qua data/accounts.json).

- Mật khẩu: chỉ lưu mã băm scrypt + salt ngẫu nhiên riêng từng tài khoản (`hash_password`). scrypt cố ý CHẬM và tốn
  RAM → dò mật khẩu từ mã băm bị lộ đắt hơn nhiều so với sha256. So sánh bằng hmac.compare_digest (thời gian hằng).
- Phiên: cookie `session` = base64url(JSON {u, r, exp}) + "." + HMAC-SHA256(khóa bí mật). Người dùng ĐỌC được nội dung
  (không mã hóa) nhưng KHÔNG sửa được (đổi một byte → chữ ký sai). Khóa: biến môi trường HGNN_SECRET, không có →
  sinh ngẫu nhiên mỗi lần khởi động (khởi động lại = đăng nhập lại).
- Phân quyền (`decide`): mặc định CẤM, chỉ mở theo danh sách. Kiểm ở server cho MỌI request — ẩn nút trên giao diện
  không phải là bảo vệ.

- Quản lý tài khoản (2026-12-24): quản trị thêm sinh viên mới (tài khoản + khóa đăng ký), khóa / mở khóa MỌI tài khoản
  sinh viên, đặt lại mật khẩu → ghi `data/accounts.json` (gitignored, chỉ mã băm; thay đổi trên tài khoản của
  configs/auth.yaml nằm ở "overrides", file yaml không bị sửa). Mã sinh viên mới NEW_001, NEW_002… (không trùng U_…).
  Không xóa, chỉ KHÓA. Tài khoản khóa / vừa đặt lại mật khẩu: phiên đang mở bị từ chối ngay ở request kế tiếp.

Lệnh: python -m src.serving.auth hash   → nhập mật khẩu (không hiện), in chuỗi password_hash cho configs/auth.yaml.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time
from datetime import datetime, timezone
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


#   ---- tài khoản do quản trị quản lý (data/accounts.json, 2026-12-24) ----
# {"students": {tên: bản ghi đầy đủ của sinh viên mới}, "overrides": {tên: {password_hash?, locked?}}} — overrides là
# thay đổi trên tài khoản của configs/auth.yaml (file đó được commit nên KHÔNG ghi vào; nó giữ vai trò mặc định).
ACCOUNTS_FILE = ROOT / "data" / "accounts.json"  # test đổi sang thư mục tạm
LOGIN_RE = re.compile(r"[A-Za-z0-9_.-]{1,32}")
_store_lock = threading.Lock()
_store_cache: dict = {"key": None, "data": None}


def load_store() -> dict:
    """Đọc lại khi file đổi (so mtime + kích thước); không có file → rỗng."""
    path = ACCOUNTS_FILE
    try:
        st = path.stat()
    except FileNotFoundError:
        return {"students": {}, "overrides": {}}
    key = (str(path), st.st_mtime_ns, st.st_size)
    if _store_cache["key"] != key:
        d = json.loads(path.read_text(encoding="utf-8"))
        _store_cache["data"] = {"students": d.get("students", {}), "overrides": d.get("overrides", {})}
        _store_cache["key"] = key
    return _store_cache["data"]


def _save_store(store: dict) -> None:
    """Ghi nguyên tử: file tạm rồi os.replace → không bao giờ để lại file ghi dở."""
    ACCOUNTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = ACCOUNTS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, ACCOUNTS_FILE)


def load_new() -> dict:
    """Sinh viên mới: {tên: {role, student_id, password_hash, course_ids, created, locked}}."""
    return load_store()["students"]


def accounts() -> dict:
    """Mọi tài khoản: configs/auth.yaml (đã áp overrides) + sinh viên mới. Mỗi bản ghi có `source` = config | new."""
    st = load_store()
    out = {k: {**v, "source": "new"} for k, v in st["students"].items()}
    for k, v in load_config()["accounts"].items():  # tên trùng → config thắng (lúc tạo đã chặn trùng)
        out[k] = {**v, **st["overrides"].get(k, {}), "source": "config"}
    return out


def add_new_student(login: str, password: str, course_ids: list[str]) -> dict:
    """Tạo tài khoản sinh viên mới; trả bản ghi (không có mã băm). ValueError nếu tên sai/trùng, thiếu khóa."""
    login = login.strip()
    if not LOGIN_RE.fullmatch(login):
        raise ValueError("tên đăng nhập 1–32 ký tự: chữ không dấu, số, '_', '.', '-'")
    if not password:
        raise ValueError("mật khẩu không được rỗng")
    course_ids = list(dict.fromkeys(course_ids))  # bỏ trùng, giữ thứ tự
    if not course_ids:
        raise ValueError("phải chọn ít nhất 1 khóa đăng ký")
    with _store_lock:
        st = load_store()
        if login in accounts():
            raise ValueError(f"tên đăng nhập '{login}' đã tồn tại")
        sid = f"NEW_{len(st['students']) + 1:03d}"  # không xóa tài khoản → số thứ tự không bị dùng lại
        rec = {"role": "student", "student_id": sid, "password_hash": hash_password(password),
               "course_ids": course_ids, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "locked": False}
        _save_store({**st, "students": {**st["students"], login: rec}})
    return public_account(login)


def _update(login: str, change: dict) -> None:
    """Ghi thay đổi cho MỘT tài khoản: sinh viên mới → sửa bản ghi; tài khoản config → overrides. KeyError nếu không có."""
    with _store_lock:
        st = load_store()
        if login in st["students"] and login not in load_config()["accounts"]:
            st = {**st, "students": {**st["students"], login: {**st["students"][login], **change}}}
        elif login in load_config()["accounts"]:
            st = {**st, "overrides": {**st["overrides"], login: {**st["overrides"].get(login, {}), **change}}}
        else:
            raise KeyError(login)
        _save_store(st)


def set_locked(login: str, locked: bool) -> dict:
    """Khóa / mở khóa một tài khoản SINH VIÊN (config hoặc mới). KeyError nếu không có; ValueError nếu là quản trị
    (không cho khóa quản trị → không thể tự khóa mình khỏi hệ thống)."""
    acc = accounts().get(login)
    if acc is None:
        raise KeyError(login)
    if acc["role"] != "student":
        raise ValueError("không khóa tài khoản quản trị")
    _update(login, {"locked": bool(locked)})
    return public_account(login)


def reset_password(login: str, password: str) -> dict:
    """Đặt mật khẩu mới cho một tài khoản (mọi vai trò). Phiên đang mở của tài khoản đó hết hiệu lực (cookie mang
    dấu của mã băm cũ, xem make_token). KeyError nếu không có; ValueError nếu mật khẩu rỗng."""
    if login not in accounts():
        raise KeyError(login)
    if not password:
        raise ValueError("mật khẩu không được rỗng")
    _update(login, {"password_hash": hash_password(password)})
    return public_account(login)


def public_account(login: str) -> dict:
    """Bản ghi hiển thị cho quản trị — KHÔNG có mã băm."""
    acc = accounts()[login]
    return {"login": login, "locked": bool(acc.get("locked", False)), "student_id": acc.get("student_id"),
            **{k: v for k, v in acc.items() if k not in ("password_hash", "locked", "student_id")}}


def _pw_tag(acc: dict) -> str:
    """Dấu ngắn của mã băm mật khẩu hiện tại → đổi mật khẩu thì cookie cũ không còn khớp."""
    return hashlib.sha256(acc["password_hash"].encode()).hexdigest()[:12]


def _user(login: str, role: str) -> dict:
    """Phiên mang `user` = MÃ SINH VIÊN được xem (student_id trong config, 2026-12-23: tên đăng nhập 1–20 khác mã) —
    phân quyền (`decide`) + API so với mã này. Tài khoản không có student_id (admin) → user = tên đăng nhập."""
    acc = accounts()[login]
    return {"user": acc.get("student_id", login), "role": role}


def authenticate(username: str, password: str) -> dict | None:
    """{user, role, login} nếu đúng, None nếu sai tên HOẶC sai mật khẩu HOẶC tài khoản bị khóa (không nói là cái nào)."""
    acc = accounts().get(username)
    ok = verify_password(password, acc["password_hash"] if acc else _DUMMY)
    if not (acc and ok) or acc.get("locked"):
        return None
    return {**_user(username, acc["role"]), "login": username}


def make_token(user: dict, now: float | None = None) -> str:
    """Cookie lưu TÊN ĐĂNG NHẬP (`login`, mặc định = user) — đọc lại thì tra config ra mã sinh viên."""
    exp = int((now or time.time()) + 3600 * float(load_config()["session_hours"]))
    login = user.get("login", user["user"])
    acc = accounts().get(login)
    body = _b64(json.dumps({"u": login, "r": user["role"], "exp": exp, "h": _pw_tag(acc) if acc else ""},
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
    acc = accounts().get(d.get("u"))
    if d.get("exp", 0) <= (now or time.time()) or acc is None or acc.get("locked"):
        return None
    if not hmac.compare_digest(str(d.get("h", "")), _pw_tag(acc)):  # mật khẩu đã đặt lại sau khi đăng nhập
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
