"""db.py — Nguồn metadata + lịch sử cho serving: DuckDB in-memory, CHỈ ĐỌC, view trên Parquet của ETL.

Thiết kế (W07 việc 2, 2026-11-25):
- Không SQLite/Postgres: demo chỉ ĐỌC (UI ghi lịch sử = feedback loop/online learning → NGOÀI PHẠM VI,
  docs/methodology.md). Postgres đứng cuối thứ tự cắt (DAILY_CHECKLIST).
- CHỐNG LEAKAGE: `interactions.parquet` chứa CẢ giai đoạn test (đáp án mà model phải đoán). Mọi view có thời gian
  bị cắt theo CÙNG mốc với graph phục vụ (split.pt: test → t_val, val → t_train) — giống `split.history_graph`:
  watched ts < mốc · enrolled enroll_ts < mốc. Bảng gốc không được lộ ra ngoài (chỉ có view đã cắt).
- `covers` lọc concept_degree ≤ graph.yaml:max_concept_degree như build_graph → concept trong profile = concept
  model thấy.
"""

from __future__ import annotations

from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[2]


class ServingDB:
    def __init__(self, cutoff: int, root: Path | str = ROOT, max_concept_degree: int | None = None):
        import yaml

        self.root, self.cutoff = Path(root), int(cutoff)
        if max_concept_degree is None:
            gcfg = yaml.safe_load(open(self.root / "configs/graph.yaml", encoding="utf-8"))
            max_concept_degree = int(gcfg["max_concept_degree"])
        it, nd, ed = (self.root / "data/interim" / p for p in ("", "nodes", "edges"))
        q = lambda p: str(p).replace("'", "''")  # noqa: E731  (đường dẫn trong SQL)
        self.con = duckdb.connect(":memory:")
        c = self.cutoff
        self.con.execute(f"""
            CREATE VIEW video   AS SELECT idx, ccid, title, title_path, course_name FROM '{q(nd / "video.parquet")}';
            CREATE VIEW course  AS SELECT idx, course_id, name, n_videos FROM '{q(nd / "course.parquet")}';
            CREATE VIEW history AS SELECT user_id, ccid, ts FROM '{q(it / "interactions.parquet")}' WHERE ts < {c};
            CREATE VIEW enrolled AS SELECT user_id, course_id, enroll_ts FROM '{q(ed / "enrolled.parquet")}'
                                    WHERE enroll_ts < {c};
            CREATE VIEW covers  AS SELECT ccid, concept, concept_name FROM '{q(ed / "covers.parquet")}'
                                    WHERE concept_degree <= {int(max_concept_degree)};
        """)

    def rows(self, sql: str, params: list | None = None) -> list[dict]:
        cur = self.con.execute(sql, params or [])
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    # ---------- truy vấn cho /profile ----------
    def history(self, user_id: str, limit: int | None = None) -> list[dict]:
        """Video đã xem TRƯỚC mốc, mới nhất trước (hòa → ccid để xác định)."""
        lim = f"LIMIT {int(limit)}" if limit else ""
        return self.rows(f"""
            SELECT h.ccid AS video_id, v.idx AS video_idx, v.title, v.course_name, h.ts
            FROM history h JOIN video v USING (ccid) WHERE h.user_id = ? ORDER BY h.ts DESC, h.ccid {lim}""",
                         [user_id])

    def n_history(self, user_id: str) -> int:
        return self.con.execute("SELECT count(*) FROM history WHERE user_id = ?", [user_id]).fetchone()[0]

    def enrolled_courses(self, user_id: str) -> list[dict]:
        return self.rows("""
            SELECT e.course_id, c.name, e.enroll_ts FROM enrolled e JOIN course c USING (course_id)
            WHERE e.user_id = ? ORDER BY e.enroll_ts, e.course_id""", [user_id])

    def concepts_seen(self, user_id: str, top: int = 10) -> list[dict]:
        r"""Concept phủ bởi các video đã xem, theo số video. KHÔNG phải 'concept yếu': không có dữ liệu đúng/sai.

        GỘP KHI HIỂN THỊ các biến thể chỉ khác hoa/thường + dấu câu/khoảng trắng CUỐI ('itemset' / 'itemset.' /
        'itemset ' / '函数调用，'; dấu câu = Unicode \p{P}, gồm cả dấu toàn khoảng tiếng Trung) — nhiễu concept
        từ W02: 25.315 concept → bớt 237 khi hiển thị. Graph/model KHÔNG đổi.
        Tên chuẩn hóa rỗng (vd '$ ') → giữ tên gốc. Hiển thị biến thể ngắn nhất; `variants` = mọi id gốc.
        """
        return self.rows(r"""
            WITH n AS (
                SELECT h.ccid, cv.concept, trim(cv.concept_name) AS name,
                       coalesce(nullif(regexp_replace(lower(trim(cv.concept_name)), '[\s\p{P}]+$', ''), ''),
                                cv.concept_name) AS key
                FROM history h JOIN covers cv USING (ccid) WHERE h.user_id = ?)
            SELECT (list(name ORDER BY length(name), name))[1] AS concept_name, count(DISTINCT ccid) AS n_videos,
                   list(DISTINCT concept ORDER BY concept) AS variants
            FROM n GROUP BY key ORDER BY n_videos DESC, key LIMIT ?""", [user_id, int(top)])
