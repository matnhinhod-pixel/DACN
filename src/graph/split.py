"""split.py — Temporal split chống leakage.

NGUYÊN TẮC (giải thích đầy đủ: docs/methodology.md "Chống leakage"):
1. Chia theo THỜI GIAN, không ngẫu nhiên. train = sớm nhất, test = muộn nhất.
2. Dùng một mốc thời gian toàn cục (percentile của timestamp), KHÔNG chia
   per-user theo thứ tự (per-user leave-last-out dễ gây lệch với long-tail).
3. Tách message-passing edges vs supervision edges trong TRAIN:
   cạnh làm nhãn train không được dùng để lan truyền thông tin.
4. Mỗi giai đoạn có graph LỊCH SỬ riêng, chỉ chứa thứ đã biết TRƯỚC thời điểm dự đoán:
       train-graph : watched = train-message        · enrolled_in: enroll_ts < t_train
       val-graph   : watched = toàn bộ train        · enrolled_in: enroll_ts < t_train
       test-graph  : watched = train + val          · enrolled_in: enroll_ts < t_val
   covers/contains = nội dung tĩnh → đầy đủ ở mọi graph.
   (test dùng train+val làm lịch sử: dữ liệu trước t_val đã là quá khứ khi dự đoán sau t_val;
    model KHÔNG train lại trên val, cạnh val chỉ làm ngữ cảnh. Chốt 2026-11-10.)
5. Cạnh ngược thêm SAU khi cắt, trên từng graph lịch sử.

Đầu vào:  data/processed/hetero_graph.pt (build_graph.py — cạnh xuôi, chưa split)
Đầu ra:   data/processed/splits/split.pt  (+ split_stats.json)
    {
      "t_train", "t_val": int (Unix giây),
      "graphs":  {"train", "val", "test"}  HeteroData lịch sử (đã thêm cạnh ngược),
      "targets": {"train_sup", "val", "test"}  edge_index [2, E] (student, video) cần dự đoán,
      "warm":    {"val", "test"}  index student có ≥1 watched trong graph lịch sử tương ứng,
      "idx":     {"train", "train_msg", "train_sup", "val", "test"}  vị trí trong watched gốc,
    }

Chạy test_split_leakage.py SAU khi chạy split, phải PASS.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.graph.schema import ENROLLED_IN, STUDENT, WATCHED  # noqa: E402


def temporal_split(edge_time: torch.Tensor, train_ratio: float, val_ratio: float) -> dict:
    """Chia cạnh theo mốc thời gian TOÀN CỤC.

    Args:
        edge_time: [E] Unix giây của từng cạnh watched.
        train_ratio, val_ratio: tỷ lệ; test = 1 - train - val.
    Returns:
        {"train", "val", "test"}: tensor vị trí cạnh; {"t_train", "t_val"}: mốc (int).
        train: t < t_train · val: t_train <= t < t_val · test: t >= t_val
        (cạnh đúng bằng mốc thuộc phần SAU → không cạnh nào ở hai phía một mốc).
    """
    assert 0 < train_ratio and 0 < val_ratio and train_ratio + val_ratio < 1
    t = edge_time.numpy()
    t_train = int(np.quantile(t, train_ratio, method="lower"))
    t_val = int(np.quantile(t, train_ratio + val_ratio, method="lower"))
    assert t_train < t_val, "Hai mốc trùng nhau — dữ liệu quá ít hoặc tỷ lệ quá sát"

    train = torch.nonzero(edge_time < t_train).flatten()
    val = torch.nonzero((edge_time >= t_train) & (edge_time < t_val)).flatten()
    test = torch.nonzero(edge_time >= t_val).flatten()

    # Chống leakage: mọi cạnh train sớm hơn mọi cạnh val, val sớm hơn test
    assert edge_time[train].max() < edge_time[val].min() <= edge_time[val].max() < edge_time[test].min()
    assert len(train) + len(val) + len(test) == len(edge_time)
    return {"train": train, "val": val, "test": test, "t_train": t_train, "t_val": t_val}


def split_message_supervision(train_idx: torch.Tensor, disjoint_train_ratio: float,
                              seed: int = 42) -> tuple[torch.Tensor, torch.Tensor]:
    """Tách cạnh train NGẪU NHIÊN (seed cố định) thành message-passing và supervision.

    supervision = cạnh dùng làm NHÃN khi train (positive để tính loss).
    message = cạnh dùng để GNN lan truyền thông tin. Hai tập RỜI NHAU.
    Returns: (message_idx, supervision_idx) — đã sắp tăng dần.
    """
    assert 0 < disjoint_train_ratio < 1
    g = torch.Generator().manual_seed(seed)
    perm = train_idx[torch.randperm(len(train_idx), generator=g)]
    n_sup = int(round(disjoint_train_ratio * len(train_idx)))
    sup, msg = perm[:n_sup].sort().values, perm[n_sup:].sort().values

    assert len(np.intersect1d(msg.numpy(), sup.numpy())) == 0, "LEAKAGE: message ∩ supervision ≠ ∅"
    assert len(msg) + len(sup) == len(train_idx)
    return msg, sup


def history_graph(full, watched_idx: torch.Tensor, enroll_cut: int, add_reverse: bool):
    """Graph lịch sử: watched chỉ gồm watched_idx, enrolled_in chỉ enroll_ts < enroll_cut."""
    g = copy.copy(full)  # copy nông; mọi tensor bị thay đều được gán mới bên dưới
    for et in full.edge_types:
        g[et].edge_index = full[et].edge_index.clone()
    w = full[WATCHED]
    g[WATCHED].edge_index = w.edge_index[:, watched_idx]
    g[WATCHED].edge_time = w.edge_time[watched_idx]
    keep = full[ENROLLED_IN].edge_time < enroll_cut
    g[ENROLLED_IN].edge_index = full[ENROLLED_IN].edge_index[:, keep]
    g[ENROLLED_IN].edge_time = full[ENROLLED_IN].edge_time[keep]
    if add_reverse:
        from torch_geometric.transforms import ToUndirected
        g = ToUndirected()(g)  # thêm (dst, rev_rel, src) cho mọi quan hệ — SAU khi đã cắt
    return g


def pairs(ei: torch.Tensor) -> set:
    return set(zip(ei[0].tolist(), ei[1].tolist()))


def check_no_leakage(full, sp: dict) -> None:
    """Các bất biến chống leakage trên split thật. Sai → dừng."""
    w = full[WATCHED]
    t = w.edge_time
    for name, graph_key, target_key, cut in [("val", "val", "val", sp["t_train"]),
                                             ("test", "test", "test", sp["t_val"])]:
        g = sp["graphs"][graph_key]
        # (a) watched trong graph lịch sử đều trước mốc
        assert int(g[WATCHED].edge_time.max()) < cut, f"{name}: graph có watched sau mốc"
        # (b) enrolled_in trong graph lịch sử đều trước mốc
        assert int(g[ENROLLED_IN].edge_time.max()) < cut, f"{name}: graph có enrolled_in sau mốc"
        # (c) cặp cần dự đoán KHÔNG có trong graph (cả chiều xuôi lẫn ngược)
        tgt = pairs(sp["targets"][target_key])
        assert tgt.isdisjoint(pairs(g[WATCHED].edge_index)), f"{name}: target nằm trong graph"
        rev = ("video", "rev_watched", "student")
        if rev in g.edge_types:
            back = {(v, u) for u, v in pairs(g[rev].edge_index)}
            assert tgt.isdisjoint(back), f"{name}: target lọt qua cạnh ngược"
    # (d) train-graph không chứa nhãn train
    gtr = sp["graphs"]["train"]
    assert pairs(sp["targets"]["train_sup"]).isdisjoint(pairs(gtr[WATCHED].edge_index)), \
        "train: nhãn supervision nằm trong graph message-passing"
    assert int(gtr[ENROLLED_IN].edge_time.max()) < sp["t_train"], "train: enrolled_in sau t_train"
    # (e) thứ tự thời gian
    i = sp["idx"]
    assert t[i["train"]].max() < t[i["val"]].min() and t[i["val"]].max() < t[i["test"]].min()
    print("  [ok] thứ tự thời gian · message∩supervision=∅ · target không nằm trong graph lịch sử "
          "(xuôi + ngược) · enrolled_in trước mốc")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/split.yaml")
    parser.add_argument("--graph-config", default="configs/graph.yaml")
    # W09 ablation: đọc graph biến thể / ghi split vào thư mục KHÁC (không truyền → như cũ)
    parser.add_argument("--processed-dir", default=None, help="ghi đè split.yaml: nơi có hetero_graph.pt")
    parser.add_argument("--splits-dir", default=None, help="ghi đè split.yaml: nơi ghi split.pt")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    gcfg = yaml.safe_load(open(args.graph_config, encoding="utf-8"))
    assert abs(cfg["train_ratio"] + cfg["val_ratio"] + cfg["test_ratio"] - 1) < 1e-9

    processed = Path(args.processed_dir or cfg["processed_dir"])
    out = Path(args.splits_dir or cfg["splits_dir"])
    assert (args.splits_dir is None) or out.resolve() != Path(cfg["splits_dir"]).resolve(), \
        "split biến thể KHÔNG được ghi đè split chính"
    out.mkdir(parents=True, exist_ok=True)
    full = torch.load(processed / "hetero_graph.pt", weights_only=False)
    w = full[WATCHED]

    ts = temporal_split(w.edge_time, cfg["train_ratio"], cfg["val_ratio"])
    msg, sup = split_message_supervision(ts["train"], cfg["disjoint_train_ratio"], cfg["seed"])
    rev = bool(gcfg.get("add_reverse_edges", True))
    train_val = torch.cat([ts["train"], ts["val"]]).sort().values

    graphs = {
        "train": history_graph(full, msg, ts["t_train"], rev),
        "val": history_graph(full, ts["train"], ts["t_train"], rev),
        "test": history_graph(full, train_val, ts["t_val"], rev),
    }
    targets = {"train_sup": w.edge_index[:, sup], "val": w.edge_index[:, ts["val"]],
               "test": w.edge_index[:, ts["test"]]}
    hist_users = {"val": torch.unique(w.edge_index[0, ts["train"]]),
                  "test": torch.unique(w.edge_index[0, train_val])}
    warm = {k: torch.from_numpy(np.intersect1d(torch.unique(targets[k][0]).numpy(),
                                               hist_users[k].numpy())) for k in ("val", "test")}
    sp = {"t_train": ts["t_train"], "t_val": ts["t_val"], "graphs": graphs, "targets": targets,
          "warm": warm, "idx": {"train": ts["train"], "train_msg": msg, "train_sup": sup,
                                "val": ts["val"], "test": ts["test"]}}

    print("Kiểm tra chống leakage:")
    check_no_leakage(full, sp)
    torch.save(sp, out / "split.pt")

    def n_users(ei):
        return int(torch.unique(ei[0]).numel())

    def warm_edges(k):
        return int(torch.isin(targets[k][0], warm[k]).sum())

    users_train = torch.unique(w.edge_index[0, ts["train"]])
    users_msg = torch.unique(w.edge_index[0, msg])
    stats = {
        "t_train_utc": ts["t_train"], "t_val_utc": ts["t_val"],
        "edges": {"train": len(ts["train"]), "train_msg": len(msg), "train_sup": len(sup),
                  "val": len(ts["val"]), "test": len(ts["test"])},
        "users": {"train": int(users_train.numel()), "val": n_users(targets["val"]),
                  "test": n_users(targets["test"])},
        "warm_users": {"val": int(warm["val"].numel()), "test": int(warm["test"].numel())},
        "cold_users_excluded": {k: n_users(targets[k]) - int(warm[k].numel()) for k in ("val", "test")},
        "target_edges_of_warm_users": {"val": warm_edges("val"), "test": warm_edges("test")},
        "train_users_without_message_edge": int((~torch.isin(users_train, users_msg)).sum()),
        "enrolled_in_edges": {k: graphs[k][ENROLLED_IN].num_edges for k in graphs},
        "graph_edge_types": [list(et) for et in graphs["test"].edge_types],
        "num_students": full[STUDENT].num_nodes,
        "seed": cfg["seed"],
    }
    (out / "split_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
