"""build_graph.py — Ráp bảng node/edge thành PyG HeteroData ĐẦY ĐỦ (chưa split), lưu .pt.

Đầu vào:  data/processed/id_maps.json + data/interim/nodes/*.parquet + data/interim/edges/*.parquet
          + data/interim/interactions.parquet
Đầu ra:   data/processed/hetero_graph.pt   (+ hetero_graph_stats.json)

Graph này là "kho cạnh" cho split.py, KHÔNG đưa thẳng vào model:
    - Chỉ cạnh XUÔI. Cạnh ngược (add_reverse_edges) thêm SAU split, chỉ trên graph
      message-passing. Thêm trước split → bản ngược của cạnh test lọt vào graph = leakage.
    - Cạnh có thời gian giữ `edge_time` (Unix giây): watched (lần đầu xem), enrolled_in
      (enroll_ts). split.py cắt theo mốc thời gian dựa trên thuộc tính này.
    - covers lọc theo `max_concept_degree` (graph.yaml); node concept vẫn giữ đủ (id ổn định).
    - contains giữ `edge_attr` = chapter_rank (thứ tự video trong khóa) cho Course-order.
    - Không có đặc trưng node (x): model dùng embedding học được. `node_id` = index gốc.

Chạy:  python -I src/etl/build_graph.py
Nạp:   torch.load(path, weights_only=False)   # HeteroData không phải tensor thuần
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import torch
import yaml
from torch_geometric.data import HeteroData

# Tên node/quan hệ lấy từ MỘT nguồn: src/graph/schema.py (thêm gốc repo vào path để chạy được
# cả khi `python -I src/etl/build_graph.py`)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.graph.schema import (  # noqa: E402
    CONCEPT, COURSE, STUDENT, VIDEO, WATCHED,
    COURSE_CONTAINS_VIDEO as CONTAINS,
    ENROLLED_IN as ENROLLED,
    VIDEO_COVERS_CONCEPT as COVERS,
)

NODE_KEY = {STUDENT: "user_id", VIDEO: "ccid", CONCEPT: "concept", COURSE: "course_id"}


def edge_sql(src_t: str, src_col: str, dst_t: str, dst_col: str, table: str,
             extra: str = "", where: str = "") -> str:
    """SQL đổi ID gốc → index qua bảng node; cột đầu ra: src, dst, (extra)."""
    return f"""
        SELECT s.idx AS src, d.idx AS dst {(', ' + extra) if extra else ''}
        FROM {table} e
        JOIN n_{src_t} s ON s.{NODE_KEY[src_t]} = e.{src_col}
        JOIN n_{dst_t} d ON d.{NODE_KEY[dst_t]} = e.{dst_col}
        {('WHERE ' + where) if where else ''}
        ORDER BY src, dst
    """


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/graph.yaml")
    # W09 ablation lọc concept: dựng graph biến thể vào thư mục KHÁC, KHÔNG ghi đè graph chính.
    # Không truyền → giữ nguyên hành vi cũ (graph.yaml, data/processed/).
    parser.add_argument("--max-concept-degree", default=None,
                        help="ghi đè graph.yaml: số nguyên, hoặc 'none' = không lọc")
    parser.add_argument("--out-dir", default=None, help="nơi ghi hetero_graph.pt (mặc định processed_dir)")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    interim, processed = Path(cfg["interim_dir"]), Path(cfg["processed_dir"])
    max_deg = cfg.get("max_concept_degree")
    if args.max_concept_degree is not None:
        max_deg = None if args.max_concept_degree.lower() == "none" else int(args.max_concept_degree)
    out_dir = Path(args.out_dir) if args.out_dir else processed
    out_dir.mkdir(parents=True, exist_ok=True)
    assert out_dir.resolve() != processed.resolve() or args.max_concept_degree is None, \
        "biến thể ablation KHÔNG được ghi đè graph chính — dùng --out-dir khác"

    id_maps = json.loads((processed / "id_maps.json").read_text(encoding="utf-8"))
    con = duckdb.connect()
    for nt in NODE_KEY:
        con.execute(f"CREATE TEMP TABLE n_{nt} AS SELECT * FROM read_parquet('{interim / 'nodes' / (nt + '.parquet')}')")
        n_tbl = con.execute(f"SELECT count(*) FROM n_{nt}").fetchone()[0]
        assert n_tbl == len(id_maps[nt]), f"{nt}: bảng node ({n_tbl}) lệch id_maps ({len(id_maps[nt])})"
    con.execute(f"CREATE TEMP TABLE watched AS SELECT * FROM read_parquet('{interim / 'interactions.parquet'}')")
    for t in ("covers", "contains", "enrolled"):
        con.execute(f"CREATE TEMP TABLE {t} AS SELECT * FROM read_parquet('{interim / 'edges' / (t + '.parquet')}')")

    data = HeteroData()
    for nt, ids in id_maps.items():
        data[nt].num_nodes = len(ids)
        data[nt].node_id = torch.arange(len(ids))

    def put(et, sql, time_col=None, attr_col=None):
        df = con.execute(sql).df()
        data[et].edge_index = torch.from_numpy(
            np.stack([df["src"].to_numpy(), df["dst"].to_numpy()]).astype(np.int64))
        if time_col:
            data[et].edge_time = torch.tensor(df[time_col].to_numpy(), dtype=torch.long)
        if attr_col:
            data[et].edge_attr = torch.tensor(df[attr_col].to_numpy(), dtype=torch.long)
        return len(df)

    raw = {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
           for t in ("watched", "covers", "contains", "enrolled")}
    n = {}
    n["watched"] = put(WATCHED, edge_sql(STUDENT, "user_id", VIDEO, "ccid", "watched", "e.ts"), "ts")
    deg_filter = f"e.concept_degree <= {int(max_deg)}" if max_deg is not None else ""
    n["covers"] = put(COVERS, edge_sql(VIDEO, "ccid", CONCEPT, "concept", "covers", where=deg_filter))
    n["enrolled"] = put(ENROLLED, edge_sql(STUDENT, "user_id", COURSE, "course_id", "enrolled",
                                           "e.enroll_ts"), "enroll_ts")
    n["contains"] = put(CONTAINS, edge_sql(COURSE, "course_id", VIDEO, "ccid", "contains",
                                           "e.chapter_rank"), attr_col="chapter_rank")

    # ---- Sanity checks ----
    for t in ("watched", "enrolled", "contains"):
        assert n[t] == raw[t], f"{t}: mất cạnh khi đổi ID → index ({raw[t]} → {n[t]})"
    if max_deg is None:
        assert n["covers"] == raw["covers"], "covers: mất cạnh dù không lọc"
    data.validate(raise_on_error=True)  # index trong [0, num_nodes), kiểu dữ liệu đúng
    for et in data.edge_types:
        ei = data[et].edge_index
        assert torch.unique(ei, dim=1).size(1) == ei.size(1), f"{et}: có cạnh trùng"
    print("  [ok] không mất cạnh · validate() · không cạnh trùng")

    out = out_dir / "hetero_graph.pt"  # id_maps vẫn đọc từ processed (id ổn định qua ablation)
    torch.save(data, out)

    covered = torch.unique(data[COVERS].edge_index[1]).numel()
    stats = {
        "nodes": {nt: data[nt].num_nodes for nt in data.node_types},
        "edges": {"__".join(et): data[et].num_edges for et in data.edge_types},
        "max_concept_degree": max_deg,
        "covers_dropped_by_degree": raw["covers"] - n["covers"],
        "concepts_with_edges": covered,
        "concepts_isolated": data[CONCEPT].num_nodes - covered,
        "reverse_edges": "chưa thêm — thêm sau split (chống leakage)",
        "file_mb": round(out.stat().st_size / 2**20, 2),
    }
    (out_dir / "hetero_graph_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(data)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
