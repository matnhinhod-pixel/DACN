"""build_graph.py — Ráp bảng node/edge thành PyG HeteroData, lưu .pt.

Sau khi lọc, graph CS subset rất nhỏ (vài nghìn node, vài chục nghìn edge) nên
nạp vào RAM thoải mái. Giới hạn 8 GB nằm ở khâu ETL file thô, không phải ở đây.
"""

from __future__ import annotations

import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/graph.yaml")
    args = parser.parse_args()
    # TODO:
    #   from torch_geometric.data import HeteroData
    #   data = HeteroData()
    #   for node_type: data[nt].num_nodes = ... ; data[nt].x = features (hoặc None)
    #   for edge_type: data[src, rel, dst].edge_index = tensor [2, E]
    #   if add_reverse_edges: dùng T.ToUndirected() hoặc thêm cạnh ngược thủ công
    #   torch.save(data, 'data/processed/hetero_graph.pt')
    raise NotImplementedError


if __name__ == "__main__":
    main()
