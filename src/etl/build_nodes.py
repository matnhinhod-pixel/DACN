"""build_nodes.py — Tạo bảng node + id_maps từ Parquet đã lọc.

id_maps.json là MẮT XÍCH quan trọng: ánh xạ ID gốc (vd "V_479945", "U_94015")
<-> index số liên tục (0..N) mà graph dùng. Thiếu nó thì embedding train xong
không gắn lại được với video/sinh viên thật khi serving.
"""

from __future__ import annotations

import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/graph.yaml")
    args = parser.parse_args()
    # TODO:
    #   - đọc interactions.parquet + concept/course Parquet
    #   - thu thập ID duy nhất cho mỗi node type
    #   - gán index 0..N cho mỗi type, lưu id_maps.json
    #   - ghi bảng node ra data/interim/nodes/
    raise NotImplementedError


if __name__ == "__main__":
    main()
