"""build_nodes.py — Tạo bảng node + id_maps.json từ Parquet đã lọc.

id_maps.json là MẮT XÍCH quan trọng: ánh xạ ID gốc (vd "U_94015", ccid, "C_584313")
<-> index số liên tục (0..N-1) mà graph dùng. Thiếu nó thì embedding train xong
không gắn lại được với video/sinh viên thật khi serving.

Đầu vào:  data/interim/interactions.parquet + data/interim/edges/*.parquet (build_edges.py)
Đầu ra:
    data/processed/id_maps.json          {node_type: [id_0, id_1, ...]}  (index = vị trí)
    data/interim/nodes/student.parquet   idx | user_id
    data/interim/nodes/video.parquet     idx | ccid | title | title_path | course_name | n_courses
    data/interim/nodes/concept.parquet   idx | concept | concept_name | concept_degree
    data/interim/nodes/course.parquet    idx | course_id | name | n_videos
    data/interim/nodes/build_nodes_stats.json

Nguyên tắc:
    - Index = thứ tự sắp theo ID gốc → chạy lại luôn ra cùng index (tái lập được).
    - Concept giữ ĐỦ (kể cả concept bị lọc degree ở build_graph) → id_maps ổn định qua ablation;
      concept bị lọc chỉ mất cạnh, thành node cô lập.
    - Chỉ thông tin TĨNH (tên, tiêu đề) để hiển thị/dịch cho demo. KHÔNG đưa đặc trưng tính từ
      lượt xem (số lượt xem, độ phổ biến...) vì sẽ dùng cả giai đoạn test → leakage.

Chạy:  python -I src/etl/build_nodes.py
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import duckdb
import yaml

# Tiêu đề chung chung ở cấp cuối của resource.titles → lấy cấp trên thay thế
GENERIC_TITLES = ["Video", "video", "视频", "讲课视频", "授课视频", "讲授视频", "授课视屏",
                  "课件视频", "教学视频"]  # "视屏" = lỗi chính tả có thật trong dữ liệu


def connect(dcfg: dict) -> duckdb.DuckDBPyConnection:
    db = dcfg["duckdb"]
    Path(db["temp_dir"]).mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{db['memory_limit']}'")
    con.execute(f"SET threads={int(db['threads'])}")
    con.execute(f"SET temp_directory='{db['temp_dir']}'")
    return con


def count(con, table: str, expr: str = "*") -> int:
    return con.execute(f"SELECT count({expr}) FROM {table}").fetchone()[0]


def build(con, interim: Path, dcfg: dict) -> None:
    f = dcfg["raw_files"]
    e = interim / "edges"
    con.execute(f"CREATE TEMP TABLE it AS SELECT * FROM read_parquet('{interim / 'interactions.parquet'}')")
    con.execute(f"CREATE TEMP TABLE covers AS SELECT * FROM read_parquet('{e / 'covers.parquet'}')")
    con.execute(f"CREATE TEMP TABLE contains AS SELECT * FROM read_parquet('{e / 'contains.parquet'}')")
    con.execute(f"CREATE TEMP TABLE enrolled AS SELECT * FROM read_parquet('{e / 'enrolled.parquet'}')")

    # student: mọi user có lượt xem trong phạm vi
    con.execute("""
        CREATE TEMP TABLE n_student AS
        SELECT (row_number() OVER (ORDER BY user_id) - 1)::INTEGER AS idx, user_id
        FROM (SELECT DISTINCT user_id FROM it)
    """)

    # course: tên khóa từ course.json
    con.execute(f"""
        CREATE TEMP TABLE n_course AS
        WITH c AS (SELECT course_id, count(*) AS n_videos FROM contains GROUP BY 1),
        meta AS (
            SELECT id AS course_id, name FROM read_json('{f['course']}', format='newline_delimited',
                columns={{'id': 'VARCHAR', 'name': 'VARCHAR'}})
        )
        SELECT (row_number() OVER (ORDER BY c.course_id) - 1)::INTEGER AS idx,
               c.course_id, meta.name, c.n_videos
        FROM c LEFT JOIN meta USING (course_id)
    """)

    # video: tiêu đề lấy từ resource.titles của khóa có course_id nhỏ nhất (xác định, tái lập)
    generic = "[" + ", ".join(f"'{g}'" for g in GENERIC_TITLES) + "]"
    con.execute(f"""
        CREATE TEMP TABLE n_video AS
        WITH vm AS (
            SELECT video_id, ccid FROM read_csv('{f['video_ccid']}', delim='\t', header=false,
                columns={{'video_id': 'VARCHAR', 'ccid': 'VARCHAR'}}, quote='', escape='')
            WHERE ccid IN (SELECT DISTINCT ccid FROM it)
        ),
        res AS (
            SELECT id AS course_id, unnest(resource) AS r
            FROM read_json('{f['course']}', format='newline_delimited',
                columns={{'id': 'VARCHAR',
                          'resource': 'STRUCT(titles VARCHAR[], resource_id VARCHAR, chapter VARCHAR)[]'}})
        ),
        t AS (
            SELECT vm.ccid, res.course_id, res.r.chapter AS chapter, res.r.titles AS titles
            FROM res JOIN vm ON vm.video_id = res.r.resource_id
            WHERE res.course_id IN (SELECT course_id FROM n_course)
        ),
        pick AS (
            SELECT ccid,
                   arg_min(titles, (course_id, chapter))    AS titles,
                   arg_min(course_id, (course_id, chapter)) AS course_id,
                   count(DISTINCT course_id)                AS n_courses
            FROM t GROUP BY ccid
        )
        SELECT (row_number() OVER (ORDER BY v.ccid) - 1)::INTEGER AS idx, v.ccid,
               coalesce(list_filter(p.titles, x -> NOT list_contains({generic}, trim(x)))[-1],
                        p.titles[-1]) AS title,
               array_to_string(p.titles, ' / ') AS title_path,
               c.name AS course_name, p.n_courses
        FROM (SELECT DISTINCT ccid FROM it) v
        LEFT JOIN pick p USING (ccid)
        LEFT JOIN n_course c ON c.course_id = p.course_id
    """)

    # concept: ĐỦ mọi concept có cạnh covers (chưa lọc degree)
    con.execute("""
        CREATE TEMP TABLE n_concept AS
        SELECT (row_number() OVER (ORDER BY concept) - 1)::INTEGER AS idx, concept,
               any_value(concept_name) AS concept_name, any_value(concept_degree) AS concept_degree
        FROM covers GROUP BY concept
    """)


def sanity_checks(con) -> None:
    checks = {}
    for t, key in [("n_student", "user_id"), ("n_video", "ccid"),
                   ("n_concept", "concept"), ("n_course", "course_id")]:
        checks[f"{t}: ID trùng"] = f"SELECT count(*) - count(DISTINCT {key}) FROM {t}"
        checks[f"{t}: idx không liên tục 0..N-1"] = (
            f"SELECT (SELECT count(*) FROM {t}) - (SELECT max(idx) + 1 FROM {t}) "
            f"+ (SELECT count(*) - count(DISTINCT idx) FROM {t})")
    checks.update({
        "watched: user không có node":
            "SELECT count(*) FROM it WHERE user_id NOT IN (SELECT user_id FROM n_student)",
        "watched: video không có node":
            "SELECT count(*) FROM it WHERE ccid NOT IN (SELECT ccid FROM n_video)",
        "covers: video/concept không có node":
            "SELECT count(*) FROM covers WHERE ccid NOT IN (SELECT ccid FROM n_video) "
            "OR concept NOT IN (SELECT concept FROM n_concept)",
        "contains: course/video không có node":
            "SELECT count(*) FROM contains WHERE ccid NOT IN (SELECT ccid FROM n_video) "
            "OR course_id NOT IN (SELECT course_id FROM n_course)",
        "enrolled: user/course không có node":
            "SELECT count(*) FROM enrolled WHERE user_id NOT IN (SELECT user_id FROM n_student) "
            "OR course_id NOT IN (SELECT course_id FROM n_course)",
        "video thiếu tiêu đề":
            "SELECT count(*) FROM n_video WHERE title IS NULL OR trim(title) = ''",
        "course thiếu tên":
            "SELECT count(*) FROM n_course WHERE name IS NULL OR trim(name) = ''",
    })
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

    interim, processed = Path(gcfg["interim_dir"]), Path(gcfg["processed_dir"])
    out = interim / "nodes"
    out.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    con = connect(dcfg)
    print("Dựng node student / video / concept / course ...")
    build(con, interim, dcfg)
    print("Sanity checks:")
    sanity_checks(con)

    # node type theo schema.py → bảng + cột ID gốc
    tables = {"student": ("n_student", "user_id"), "video": ("n_video", "ccid"),
              "concept": ("n_concept", "concept"), "course": ("n_course", "course_id")}
    id_maps = {}
    for nt, (t, key) in tables.items():
        con.execute(f"COPY (SELECT * FROM {t} ORDER BY idx) TO '{out / f'{nt}.parquet'}' (FORMAT parquet)")
        id_maps[nt] = [r[0] for r in con.execute(f"SELECT {key} FROM {t} ORDER BY idx").fetchall()]
    (processed / "id_maps.json").write_text(json.dumps(id_maps, ensure_ascii=False), encoding="utf-8")

    stats = {f"{nt}_nodes": len(ids) for nt, ids in id_maps.items()}
    stats.update({
        "videos_multi_course": con.execute("SELECT count(*) FROM n_video WHERE n_courses > 1").fetchone()[0],
        "seconds": round(time.time() - t0, 1),
    })
    (out / "build_nodes_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in stats.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
