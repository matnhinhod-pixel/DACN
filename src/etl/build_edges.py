"""build_edges.py — Tạo bảng cạnh phụ của graph Vòng 1 (ID GỐC, chưa đổi sang index).

Cạnh đích `watched` đã có sẵn: data/interim/interactions.parquet (filter_cs.py).
File này tạo 3 cạnh còn lại, chỉ trong phạm vi node của interactions (user + video thu 2020):

    data/interim/edges/covers.parquet    ccid | concept | concept_name | concept_degree
    data/interim/edges/contains.parquet  course_id | ccid | chapter | chapter_rank
    data/interim/edges/enrolled.parquet  user_id | course_id | enroll_ts
    data/interim/edges/build_edges_stats.json

Nguyên tắc (docs/methodology.md "Chống leakage"):
    - covers/contains = nội dung TĨNH, không thời gian → giữ cho mọi video trong phạm vi.
    - covers giữ ĐỦ cạnh + concept_degree; lọc max_concept_degree làm ở build_graph.py
      (ablation chỉ cần đổi YAML, không chạy lại ETL).
    - enrolled GIỮ MỌI enroll_ts (kể cả sau mốc train); split.py mới cắt enroll_ts < mốc train
      → logic chống leakage nằm ở MỘT chỗ.
    - ID gốc → index đổi ở build_graph.py (dùng id_maps.json của build_nodes.py).
    - prerequisite (concept → concept) thuộc Vòng 2, chưa làm ở đây.

Chạy:  python -I src/etl/build_edges.py
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import yaml


def as_list(v) -> list[str]:
    return [v] if isinstance(v, str) else list(v)


def suffix_sql(col: str, suffixes: list[str]) -> str:
    return "(" + " OR ".join(f"suffix({col}, '{s.replace(chr(39), chr(39) * 2)}')"
                             for s in suffixes) + ")"


def connect(dcfg: dict) -> duckdb.DuckDBPyConnection:
    db = dcfg["duckdb"]
    Path(db["temp_dir"]).mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{db['memory_limit']}'")
    con.execute(f"SET threads={int(db['threads'])}")
    con.execute(f"SET temp_directory='{db['temp_dir']}'")
    con.execute("SET preserve_insertion_order=false")
    con.execute("SET TimeZone='UTC'")  # epoch() của TIMESTAMP không bị đổi theo máy
    return con


def tz_offset_seconds(tz_name: str) -> int:
    """Độ lệch múi giờ (giây). Asia/Shanghai không có giờ mùa hè từ 1991 → hằng số +8h."""
    tz = ZoneInfo(tz_name)
    offs = {tz.utcoffset(datetime(2020, m, 1)) for m in (1, 7)}
    assert len(offs) == 1, f"{tz_name} có giờ mùa hè — cần đổi múi giờ theo từng ngày"
    return int(offs.pop().total_seconds())


def count(con, table: str, expr: str = "*") -> int:
    return con.execute(f"SELECT count({expr}) FROM {table}").fetchone()[0]


def load_scope(con, interim: Path) -> None:
    """Node trong phạm vi = user + video xuất hiện trong interactions.parquet."""
    con.execute(f"CREATE TEMP TABLE it AS SELECT * FROM read_parquet('{interim / 'interactions.parquet'}')")
    con.execute("CREATE TEMP TABLE scope_v AS SELECT DISTINCT ccid FROM it")
    con.execute("CREATE TEMP TABLE scope_u AS SELECT DISTINCT user_id FROM it")


def build_covers(con, dcfg: dict) -> None:
    """video (ccid) → concept, chỉ concept thuộc ngành trong config, kèm degree."""
    f = dcfg["raw_files"]
    sfx = as_list(dcfg["concept_field_suffix"])
    # Tên concept = phần giữa "K_" và đuôi ngành (dùng để nối cs.json ở Vòng 2 + hiển thị)
    name_re = "^K_(.*)(" + "|".join(s.replace("_", "\\_") for s in sfx) + ")$"
    con.execute(f"""
        CREATE TEMP TABLE covers AS
        WITH cv AS (
            SELECT DISTINCT concept, ccid
            FROM read_csv('{f['concept_video']}', delim='\t', header=false,
                columns={{'concept': 'VARCHAR', 'ccid': 'VARCHAR'}}, quote='', escape='')
            WHERE {suffix_sql('concept', sfx)}
              AND ccid IN (SELECT ccid FROM scope_v)
        )
        SELECT ccid, concept,
               regexp_extract(concept, '{name_re}', 1) AS concept_name,
               count(*) OVER (PARTITION BY concept)    AS concept_degree
        FROM cv
    """)


def build_contains(con, dcfg: dict) -> None:
    """course → video (ccid), kèm thứ tự chương để làm baseline Course-order."""
    f = dcfg["raw_files"]
    con.execute(f"""
        CREATE TEMP TABLE contains AS
        WITH vm AS (
            SELECT video_id, ccid FROM read_csv('{f['video_ccid']}', delim='\t', header=false,
                columns={{'video_id': 'VARCHAR', 'ccid': 'VARCHAR'}}, quote='', escape='')
            WHERE ccid IN (SELECT ccid FROM scope_v)
        ),
        res AS (
            SELECT id AS course_id, unnest(resource) AS r
            FROM read_json('{f['course']}', format='newline_delimited',
                columns={{'id': 'VARCHAR',
                          'resource': 'STRUCT(resource_id VARCHAR, chapter VARCHAR)[]'}})
        ),
        j AS (
            -- chapter "1.2.1" → [1,2,1] để sắp theo số (không theo chữ: "10" < "2")
            SELECT res.course_id, vm.ccid, res.r.chapter AS chapter,
                   list_transform(string_split(res.r.chapter, '.'), x -> TRY_CAST(x AS INTEGER)) AS key
            FROM res JOIN vm ON vm.video_id = res.r.resource_id
        ),
        first_pos AS (
            -- một ccid lặp trong cùng khóa → giữ vị trí chương ĐẦU TIÊN
            SELECT course_id, ccid, arg_min(chapter, key) AS chapter, min(key) AS key
            FROM j GROUP BY course_id, ccid
        )
        SELECT course_id, ccid, chapter,
               row_number() OVER (PARTITION BY course_id ORDER BY key, ccid) AS chapter_rank
        FROM first_pos
    """)


def build_enrolled(con, dcfg: dict) -> None:
    """student → course, enroll_ts = Unix giây (enroll_time gốc là giờ địa phương)."""
    f = dcfg["raw_files"]
    off = tz_offset_seconds(dcfg["timezone"])
    con.execute(f"""
        CREATE TEMP TABLE enrolled AS
        WITH u AS (
            SELECT id AS user_id, course_order, enroll_time
            FROM read_json('{f['user']}', format='newline_delimited',
                maximum_object_size={int(dcfg['duckdb']['max_object_size'])},
                columns={{'id': 'VARCHAR', 'course_order': 'BIGINT[]', 'enroll_time': 'TIMESTAMP[]'}})
            WHERE id IN (SELECT user_id FROM scope_u)
        ),
        e AS (
            SELECT user_id, 'C_' || unnest(course_order)::VARCHAR AS course_id,
                   unnest(enroll_time) AS et
            FROM u
        )
        -- giờ địa phương → UTC: trừ độ lệch múi giờ. Đăng ký lặp → giữ lần SỚM NHẤT.
        SELECT user_id, course_id, min(epoch(et)::BIGINT - {off}) AS enroll_ts
        FROM e
        WHERE course_id IN (SELECT DISTINCT course_id FROM contains) AND et IS NOT NULL
        GROUP BY user_id, course_id
    """)


def sanity_checks(con) -> None:
    checks = {
        "covers trùng (ccid, concept)":
            "SELECT count(*) - count(DISTINCT (ccid, concept)) FROM covers",
        "contains trùng (course, ccid)":
            "SELECT count(*) - count(DISTINCT (course_id, ccid)) FROM contains",
        "enrolled trùng (user, course)":
            "SELECT count(*) - count(DISTINCT (user_id, course_id)) FROM enrolled",
        "covers: ccid ngoài phạm vi":
            "SELECT count(*) FROM covers WHERE ccid NOT IN (SELECT ccid FROM scope_v)",
        "contains: ccid ngoài phạm vi":
            "SELECT count(*) FROM contains WHERE ccid NOT IN (SELECT ccid FROM scope_v)",
        "video trong phạm vi KHÔNG thuộc khóa nào":
            "SELECT count(*) FROM scope_v WHERE ccid NOT IN (SELECT ccid FROM contains)",
        "enrolled: user ngoài phạm vi":
            "SELECT count(*) FROM enrolled WHERE user_id NOT IN (SELECT user_id FROM scope_u)",
        "enrolled: course không có trong contains":
            "SELECT count(*) FROM enrolled WHERE course_id NOT IN (SELECT course_id FROM contains)",
        "chapter không đọc được thành số":
            "SELECT count(*) FROM contains WHERE chapter IS NULL",
        "tên concept rỗng":
            "SELECT count(*) FROM covers WHERE concept_name IS NULL OR concept_name = ''",
        "giá trị NULL":
            """SELECT (SELECT count(*) FROM covers WHERE ccid IS NULL OR concept IS NULL)
                    + (SELECT count(*) FROM contains WHERE course_id IS NULL OR ccid IS NULL)
                    + (SELECT count(*) FROM enrolled WHERE user_id IS NULL OR enroll_ts IS NULL)""",
    }
    for name, sql in checks.items():
        bad = con.execute(sql).fetchone()[0]
        assert bad == 0, f"Sanity check FAIL — {name}: {bad}"
        print(f"  [ok] {name}: 0")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/graph.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml")
    args = parser.parse_args()
    gcfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    dcfg = yaml.safe_load(open(args.data_config, encoding="utf-8"))

    interim = Path(gcfg["interim_dir"])
    out = interim / "edges"
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    con = connect(dcfg)
    load_scope(con, interim)
    print("[covers] video → concept ...")
    build_covers(con, dcfg)
    print("[contains] course → video ...")
    build_contains(con, dcfg)
    print("[enrolled] student → course ...")
    build_enrolled(con, dcfg)
    print("Sanity checks:")
    sanity_checks(con)

    for t, fn in [("covers", "covers.parquet"), ("contains", "contains.parquet"),
                  ("enrolled", "enrolled.parquet")]:
        con.execute(f"COPY {t} TO '{out / fn}' (FORMAT parquet)")

    q = lambda sql: con.execute(sql).fetchone()  # noqa: E731
    stats = {
        "scope_users": count(con, "scope_u"),
        "scope_videos": count(con, "scope_v"),
        "covers_edges": count(con, "covers"),
        "concepts": count(con, "covers", "DISTINCT concept"),
        "videos_with_concept": count(con, "covers", "DISTINCT ccid"),
        "concept_degree_p50_p90_p99_max": list(q(
            "SELECT quantile_disc(d,0.5), quantile_disc(d,0.9), quantile_disc(d,0.99), max(d) "
            "FROM (SELECT any_value(concept_degree) d FROM covers GROUP BY concept)")),
        "contains_edges": count(con, "contains"),
        "courses": count(con, "contains", "DISTINCT course_id"),
        "courses_per_video_avg": round(q(
            "SELECT avg(n) FROM (SELECT count(*) n FROM contains GROUP BY ccid)")[0], 2),
        "enrolled_edges": count(con, "enrolled"),
        "users_with_enroll": count(con, "enrolled", "DISTINCT user_id"),
        "enroll_ts_range_utc": [datetime.fromtimestamp(x, timezone.utc).isoformat() for x in
                                q("SELECT min(enroll_ts), max(enroll_ts) FROM enrolled")],
        "seconds": round(time.time() - t0, 1),
    }
    (out / "build_edges_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in stats.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
