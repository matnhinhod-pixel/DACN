"""build_edges.py — Tạo bảng edge theo từng quan hệ, dùng index từ id_maps.

Mỗi edge type (xem schema.py) -> một bảng (src_idx, dst_idx, [timestamp]).
Cạnh watched/attempted GIỮ timestamp (cần cho temporal split).
"""

from __future__ import annotations

import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/graph.yaml")
    args = parser.parse_args()
    # TODO:
    #   - với mỗi edge type trong schema.active_schema():
    #       map ID gốc -> index qua id_maps
    #       ghi (src_idx, dst_idx, timestamp?) ra data/interim/edges/<relation>.parquet
    #   - prerequisite: TÁCH nhãn thủ công vs máy, chỉ giữ thủ công (hoặc lọc ngưỡng)
    raise NotImplementedError


if __name__ == "__main__":
    main()
