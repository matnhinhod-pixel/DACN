"""translate.py — Bản dịch tên hiển thị (video / khóa / concept) tiếng Trung → tiếng Việt cho demo (W07).

Chốt 2026-11-25 (sinh viên chọn cách a): AI dịch sẵn các tên DÙNG TRONG DEMO, lưu
`src/serving/translations_vi.csv` (commit — sản phẩm làm tay, không sinh lại tự động), nhãn "dịch máy (Claude)".
CHỈ ảnh hưởng HIỂN THỊ: graph, model, thứ hạng, kết quả đo KHÔNG đổi (test kiểm).

Quy tắc: tách tên theo " / " (video = "chương / bài") → mỗi đoạn: giữ tiền tố đánh số ("7.4 ", "1-2 "), dịch phần
chữ nếu có chữ Hán VÀ có trong bảng; thiếu bản dịch → giữ gốc (`translated=False`).

    python src/serving/translate.py export   # thêm đoạn CHƯA có (vi trống) cho sinh viên demo + mọi tên khóa
    python src/serving/translate.py check    # báo số đoạn còn trống / tổng
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CSV_PATH = ROOT / "src/serving/translations_vi.csv"
FIELDS = ["zh", "vi", "kind", "source"]
SOURCE = "dịch máy (Claude)"
SEP = " / "
CJK = re.compile(r"[㐀-鿿豈-﫿]")


def split_prefix(seg: str) -> tuple[str, str]:
    """'7.4 比例的检验' → ('7.4 ', '比例的检验'). Chỉ tách chữ số / dấu đánh mục ở đầu."""
    m = re.match(r"^[\s\d.\-–_、:：]*", seg)
    return seg[:m.end()], seg[m.end():]


class Translator:
    def __init__(self, table: dict[str, str] | None = None):
        self.table = {k: v for k, v in (table or {}).items() if v and v.strip()}
        self.noisy = {k for k, v in self.table.items() if v.startswith("[mảnh]")}  # concept nhiễu

    @classmethod
    def load(cls, path: Path = CSV_PATH) -> "Translator":
        if not path.exists():
            return cls()
        with open(path, encoding="utf-8", newline="") as f:
            return cls({r["zh"]: r["vi"] for r in csv.DictReader(f)})

    def segment(self, seg: str) -> tuple[str, bool]:
        pre, body = split_prefix(seg)
        if not CJK.search(body):
            return seg, True  # không có chữ Hán → không cần dịch
        # "[mảnh]" = đánh dấu concept nhiễu trong bảng dịch (giữ trong CSV), không hiển thị
        vi = self.table.get(body.strip(), "").removeprefix("[mảnh]").lstrip()
        if not vi:
            return seg, False
        # Tiếng Trung viết liền "1-2互联网…" → tiếng Việt cần dấu cách "1-2 Lịch sử…". KHÔNG chèn khi bản dịch
        # nối tiếp token gốc ("80" + "x86…" = 80x86, "5" + "G: …" = 5G) hoặc tiền tố kết thúc bằng dấu nối.
        sep = " " if pre and not pre[-1].isspace() and pre[-1] not in "-–_" and vi[0] != body.strip()[0] else ""
        return pre + sep + vi, True

    def __call__(self, text: str | None) -> tuple[str | None, bool]:
        """(tên hiển thị, đã dịch HẾT các đoạn có chữ Hán?)."""
        if text is None:
            return None, True
        parts = [self.segment(s) for s in text.split(SEP)]
        return SEP.join(p for p, _ in parts), all(ok for _, ok in parts)


def needed_segments(text: str | None) -> list[str]:
    """Các đoạn (đã bỏ tiền tố số) còn chữ Hán — khóa tra cứu trong bảng."""
    if not text:
        return []
    return [b.strip() for b in (split_prefix(s)[1] for s in text.split(SEP)) if CJK.search(b)]


def read_rows(path: Path = CSV_PATH) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(rows: list[dict], path: Path = CSV_PATH) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def demo_strings(n_students: int) -> list[tuple[str, str]]:
    """(kind, tên GỐC) xuất hiện trong /recommend + /profile của sinh viên demo (cùng mẫu /students) + mọi khóa."""
    from src.serving.api import admin_compare, get_db, get_recommender, students, test_truth

    r, db = get_recommender(), get_db()
    out = [("course", n) for n in r.names_zh["course"]]
    gt = test_truth()[0]
    for s in students(limit=n_students)["students"]:
        sid = s["student_id"]
        if r.index_of(sid) in gt:  # trang Quản trị · So với thực tế (chỉ sinh viên demo thuộc tập test)
            c = admin_compare(sid)
            out += [("video", x["title_zh"]) for x in [i for m in c["methods"] for i in m["items"]] + c["truth"] + c["recent"]]
        # top-K gốc + "Có thể bạn bỏ lỡ" + bước lộ trình của khóa mặc định (khóa đầu /courses) — kèm đường giải thích
        items = r.top_k(sid)["recommendations"] + r.top_k(sid, exclude_next=True)["recommendations"]
        items += r.learning_path(sid, r.courses(sid)[0]["course_id"])["steps"]
        for rec in items:
            out.append(("video", r.names_zh["video"][rec["video_idx"]]))
            for e in rec["explanations"]:
                out += [(kind, r.names_zh[kind][idx]) for kind, idx in e["via"].items() if kind in r.names_zh]
        nxt = r.next_up(sid)
        out += [("video", r.names_zh["video"][x["video_idx"]]) for x in nxt["items"]]
        if nxt.get("last_video"):
            out.append(("video", r.names_zh["video"][nxt["last_video"]["video_idx"]]))
        for h in db.history(sid, 20):
            out += [("video", r.names_zh["video"][h["video_idx"]]), ("course", h["course_name"])]
        out += [("course", c["name"]) for c in db.enrolled_courses(sid)]
        out += [("concept", c["concept_name"]) for c in db.concepts_seen(sid)]
    return out


def export(n_students: int) -> None:
    rows = read_rows()
    have = {r["zh"] for r in rows}
    added = 0
    for kind, text in demo_strings(n_students):
        for seg in needed_segments(text):
            if seg not in have:
                rows.append({"zh": seg, "vi": "", "kind": kind, "source": SOURCE})
                have.add(seg)
                added += 1
    write_rows(rows)
    print(f"thêm {added} đoạn mới · tổng {len(rows)} · trống {sum(not r['vi'].strip() for r in rows)} → {CSV_PATH}")


def check() -> int:
    rows = read_rows()
    empty = [r["zh"] for r in rows if not r["vi"].strip()]
    dup = len(rows) - len({r["zh"] for r in rows})
    print(f"{len(rows)} đoạn · trống {len(empty)} · trùng khóa {dup}")
    return 1 if empty or dup else 0


if __name__ == "__main__":
    import argparse

    import yaml

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "check"])
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / "configs/model_rgcn.yaml", encoding="utf-8"))["serving"]
    if args.cmd == "export":
        export(int(cfg["demo_students"]))
    else:
        sys.exit(check())
