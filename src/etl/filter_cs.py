"""filter_cs.py — Lọc Computer Science subset từ dữ liệu thô -> Parquet.

NGUYÊN TẮC 8 GB RAM: KHÔNG bao giờ nạp cả file thô vào RAM.
Dùng DuckDB đọc trực tiếp JSON/CSV với WHERE/JOIN (out-of-core), hoặc Polars
scan_* + collect(streaming=True). Ghi kết quả ra Parquet.

Luồng:
    1. Đọc course-field.json -> lấy danh sách course_id thuộc field CS
    2. Lọc course.json theo danh sách đó -> video_ids, question_ids của CS
    3. STREAM user-video.json (3 GB): giữ dòng có video thuộc CS -> Parquet
    4. STREAM user-problem.json (21 GB): tương tự, giữ question thuộc CS
    5. Lọc user tối thiểu min_interactions_per_user

Chạy đo RAM:  /usr/bin/time -v python -I src/etl/filter_cs.py --config configs/data.yaml
"""

from __future__ import annotations

import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()

    # TODO (bạn tự viết, dùng duckdb):
    #   import duckdb, yaml
    #   cfg = yaml.safe_load(open(args.config))
    #   con = duckdb.connect()
    #   1) cs_courses = con.execute("SELECT ... FROM read_json_auto(course_field) WHERE field LIKE ...").df()
    #   2) JOIN để lấy video/question thuộc CS
    #   3) con.execute("COPY (SELECT ... FROM read_json_auto(user_video) WHERE video IN cs_videos) TO 'interactions.parquet'")
    #   NHỚ: xử lý user-problem 21G theo lô (read_json_auto xử lý được, nhưng kiểm tra RAM)
    raise NotImplementedError("Viết ETL lọc CS subset — xem docstring")


if __name__ == "__main__":
    main()
