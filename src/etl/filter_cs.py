"""filter_cs.py — Lọc Computer Science subset từ user-video.json -> interactions.parquet.

Đầu ra (data/interim/):
    cs_videos.parquet       ccid | by_label | by_concept      (tập video CS, ~4.8K)
    interactions.parquet    user_id | ccid | ts               (cạnh watched, lần đầu xem)
    filter_cs_stats.json    số dòng sau mỗi bước (điền data_dictionary.md)

Luồng (giải thích: docs/methodology.md, quyết định: data/data_dictionary.md):
    [1] Tập ccid CS = (video thuộc khóa có nhãn CS) ∪ (video có concept đuôi CS)
    [2] STREAM user-video.json, bung seq[] -> (user, video_id, ts sớm nhất của segment)
    [3] Nối video_id -> ccid, chỉ giữ ccid CS (lọc sớm để bảng trung gian nhỏ)
    [4] Lần đầu xem = min(ts) theo (user, ccid) — tính trên TOÀN BỘ thời gian
    [5] Rồi mới cắt cửa sổ [start, end) theo múi giờ người học; giữ user >= N ccid
    [6] Ghi Parquet, sắp theo ts

Bộ nhớ: DuckDB đọc JSON Lines theo luồng, memory_limit + temp_directory (spill ra đĩa).

Chạy:
    python -I src/etl/filter_cs.py --config configs/data.yaml
    python -I src/etl/filter_cs.py --user-video data/raw/user-video.sample.json   # file mẫu
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import yaml


def window_epochs(cfg: dict) -> tuple[int, int]:
    """Đổi ranh giới cửa sổ (ngày lịch, theo múi giờ người học) sang Unix giây."""
    tz = ZoneInfo(cfg["timezone"])
    start = datetime.fromisoformat(cfg["time_window"]["start"]).replace(tzinfo=tz)
    end = datetime.fromisoformat(cfg["time_window"]["end"]).replace(tzinfo=tz)
    return int(start.timestamp()), int(end.timestamp())


def connect(cfg: dict) -> duckdb.DuckDBPyConnection:
    db = cfg["duckdb"]
    Path(db["temp_dir"]).mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{db['memory_limit']}'")
    con.execute(f"SET threads={int(db['threads'])}")
    con.execute(f"SET temp_directory='{db['temp_dir']}'")
    con.execute("SET preserve_insertion_order=false")
    return con


def as_list(v) -> list[str]:
    """Config cho phép một chuỗi hoặc danh sách (mở rộng nhiều ngành)."""
    return [v] if isinstance(v, str) else list(v)


def suffix_sql(col: str, suffixes: list[str]) -> str:
    """Điều kiện SQL: col kết thúc bằng MỘT trong các đuôi (giá trị đã escape dấu ')."""
    return "(" + " OR ".join(f"suffix({col}, '{s.replace(chr(39), chr(39) * 2)}')"
                             for s in suffixes) + ")"


def count(con, table: str, expr: str = "*") -> int:
    return con.execute(f"SELECT count({expr}) FROM {table}").fetchone()[0]


def build_cs_videos(con, cfg: dict) -> dict:
    """[1] Tập ccid CS = hợp hai cách lọc."""
    f = cfg["raw_files"]

    # Bảng ánh xạ video_id (V_xxx) -> ccid. Hai cột, tách bằng tab.
    con.execute(f"""
        CREATE TEMP TABLE vmap AS
        SELECT video_id, ccid FROM read_csv('{f['video_ccid']}', delim='\t', header=false,
            columns={{'video_id': 'VARCHAR', 'ccid': 'VARCHAR'}}, quote='', escape='')
    """)

    # (1) Theo nhãn khóa: course.json field chứa nhãn CS -> resource V_xxx -> ccid
    con.execute(f"""
        CREATE TEMP TABLE cs_by_label AS
        WITH res AS (
            SELECT unnest(resource) AS r
            FROM read_json('{f['course']}', format='newline_delimited',
                columns={{'id': 'VARCHAR', 'field': 'VARCHAR[]',
                          'resource': 'STRUCT(resource_id VARCHAR, chapter VARCHAR)[]'}})
            WHERE list_has_any(field, $labels)
        )
        SELECT DISTINCT m.ccid
        FROM res JOIN vmap m ON m.video_id = res.r.resource_id
        WHERE res.r.resource_id LIKE 'V\\_%' ESCAPE '\\'
    """, {"labels": as_list(cfg["field_filter"])})

    # (2) Theo concept: concept ID kết thúc bằng đuôi ngành
    con.execute(f"""
        CREATE TEMP TABLE cs_by_concept AS
        SELECT DISTINCT ccid
        FROM read_csv('{f['concept_video']}', delim='\t', header=false,
            columns={{'concept': 'VARCHAR', 'ccid': 'VARCHAR'}}, quote='', escape='')
        WHERE {suffix_sql('concept', as_list(cfg['concept_field_suffix']))}
    """)

    con.execute("""
        CREATE TEMP TABLE cs_videos AS
        SELECT ccid,
               ccid IN (SELECT ccid FROM cs_by_label)   AS by_label,
               ccid IN (SELECT ccid FROM cs_by_concept) AS by_concept
        FROM (SELECT ccid FROM cs_by_label UNION SELECT ccid FROM cs_by_concept)
    """)
    # Chỉ giữ các video_id trỏ tới ccid CS -> JOIN ở bước [3] rất nhỏ
    con.execute("""
        CREATE TEMP TABLE cs_vmap AS
        SELECT m.video_id, m.ccid FROM vmap m JOIN cs_videos c USING (ccid)
    """)
    con.execute("DROP TABLE vmap")

    return {
        "ccid_cs_by_label": count(con, "cs_by_label"),
        "ccid_cs_by_concept": count(con, "cs_by_concept"),
        "ccid_cs_union": count(con, "cs_videos"),
        "video_id_mapped_to_cs": count(con, "cs_vmap"),
    }


def build_interactions(con, cfg: dict, user_video: str, ignore_errors: bool) -> dict:
    """[2]-[5] Stream log, nối ccid CS, lần đầu xem, cắt cửa sổ, lọc user."""
    db = cfg["duckdb"]
    start, end = window_epochs(cfg)
    min_n = int(cfg["min_interactions_per_user"])

    # [2]+[3]+[4]: bung seq, ts = segment sớm nhất của mỗi lần xem, nối ccid CS,
    # rồi min(ts) theo (user, ccid) trên TOÀN BỘ thời gian (xem lại không thành positive).
    con.execute(f"""
        CREATE TEMP TABLE first_view AS
        WITH s AS (
            SELECT user_id, unnest(seq) AS v
            FROM read_json('{user_video}', format='newline_delimited',
                columns={{'user_id': 'VARCHAR',
                          'seq': 'STRUCT(video_id VARCHAR,
                                         segment STRUCT(local_start_time BIGINT)[])[]'}},
                maximum_object_size={int(db['max_object_size'])},
                ignore_errors={'true' if ignore_errors else 'false'})
        ),
        e AS (
            SELECT user_id, v.video_id AS video_id,
                   list_min(list_transform(v.segment, x -> x.local_start_time)) AS ts
            FROM s
        )
        SELECT e.user_id, m.ccid, min(e.ts) AS ts
        FROM e JOIN cs_vmap m USING (video_id)
        WHERE e.ts IS NOT NULL
        GROUP BY e.user_id, m.ccid
    """)

    # [5a] Cắt cửa sổ [start, end) — SAU khi đã lấy lần đầu xem
    con.execute(f"""
        CREATE TEMP TABLE in_window AS
        SELECT * FROM first_view WHERE ts >= {start} AND ts < {end}
    """)
    # [5b] Giữ user có >= min_n ccid khác nhau trong cửa sổ
    con.execute(f"""
        CREATE TEMP TABLE interactions AS
        SELECT w.* FROM in_window w
        JOIN (SELECT user_id FROM in_window GROUP BY user_id HAVING count(*) >= {min_n}) u
        USING (user_id)
    """)

    return {
        "window_start_epoch": start,
        "window_end_epoch": end,
        "first_view_pairs_all_time": count(con, "first_view"),
        "users_cs_all_time": count(con, "first_view", "DISTINCT user_id"),
        "pairs_in_window": count(con, "in_window"),
        "users_in_window": count(con, "in_window", "DISTINCT user_id"),
        "interactions": count(con, "interactions"),
        "users": count(con, "interactions", "DISTINCT user_id"),
        "videos": count(con, "interactions", "DISTINCT ccid"),
    }


def sanity_checks(con, cfg: dict) -> None:
    """Dừng ngay nếu kết quả vi phạm định nghĩa (không cho số sai đi tiếp)."""
    start, end = window_epochs(cfg)
    min_n = int(cfg["min_interactions_per_user"])
    checks = {
        "trùng (user, ccid)":
            "SELECT count(*) - count(DISTINCT (user_id, ccid)) FROM interactions",
        "ts ngoài cửa sổ":
            f"SELECT count(*) FROM interactions WHERE ts < {start} OR ts >= {end}",
        "ccid ngoài tập CS":
            "SELECT count(*) FROM interactions WHERE ccid NOT IN (SELECT ccid FROM cs_videos)",
        f"user < {min_n} video":
            f"SELECT count(*) FROM (SELECT user_id FROM interactions GROUP BY 1 HAVING count(*) < {min_n})",
        "giá trị NULL":
            "SELECT count(*) FROM interactions WHERE user_id IS NULL OR ccid IS NULL OR ts IS NULL",
    }
    for name, sql in checks.items():
        bad = con.execute(sql).fetchone()[0]
        assert bad == 0, f"Sanity check FAIL — {name}: {bad}"
        print(f"  [ok] {name}: 0")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--user-video", default=None,
                        help="ghi đè đường dẫn user-video (vd file .sample.json)")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    user_video = args.user_video or cfg["raw_files"]["user_video"]
    # File mẫu cắt 100 MB đầu -> dòng cuối hỏng. File đầy đủ thì KHÔNG bỏ qua lỗi.
    is_sample = "sample" in Path(user_video).name
    out_dir = Path(cfg["interim_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    con = connect(cfg)
    stats = {"user_video": user_video, "is_sample": is_sample,
             "timezone": cfg["timezone"], "time_window": cfg["time_window"]}

    print("[1] Tập video CS ...")
    stats.update(build_cs_videos(con, cfg))
    print("[2-5] Stream log, nối ccid, lần đầu xem, cửa sổ, lọc user ...")
    stats.update(build_interactions(con, cfg, user_video, ignore_errors=is_sample))
    print("Sanity checks:")
    sanity_checks(con, cfg)

    print("[6] Ghi Parquet ...")
    con.execute(f"COPY cs_videos TO '{out_dir / 'cs_videos.parquet'}' (FORMAT parquet)")
    con.execute(f"""COPY (SELECT * FROM interactions ORDER BY ts, user_id, ccid)
                    TO '{out_dir / 'interactions.parquet'}' (FORMAT parquet)""")
    stats["seconds"] = round(time.time() - t0, 1)
    (out_dir / "filter_cs_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    for k, v in stats.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
