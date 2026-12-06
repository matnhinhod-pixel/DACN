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
6. RQ4: watched có thuộc tính `coverage` (mức phủ video) tính RIÊNG mỗi graph, chỉ từ đoạn xem trước mốc
   của graph đó (train/val → t_train, test → t_val). id_maps luôn đọc ở processed_dir chính (id ổn định).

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


def history_graph(full, watched_idx: torch.Tensor, enroll_cut: int, add_reverse: bool,
                  coverage: torch.Tensor | None = None):
    """Graph lịch sử: watched chỉ gồm watched_idx, enrolled_in chỉ enroll_ts < enroll_cut.
    coverage (RQ4): mức phủ từng cạnh watched đã tính với CÙNG mốc → thuộc tính cạnh (cạnh ngược nhận bản sao)."""
    g = copy.copy(full)  # copy nông; mọi tensor bị thay đều được gán mới bên dưới
    for et in full.edge_types:
        g[et].edge_index = full[et].edge_index.clone()
    w = full[WATCHED]
    g[WATCHED].edge_index = w.edge_index[:, watched_idx]
    g[WATCHED].edge_time = w.edge_time[watched_idx]
    if coverage is not None:
        assert len(coverage) == len(watched_idx)
        g[WATCHED].coverage = coverage
    keep = full[ENROLLED_IN].edge_time < enroll_cut
    g[ENROLLED_IN].edge_index = full[ENROLLED_IN].edge_index[:, keep]
    g[ENROLLED_IN].edge_time = full[ENROLLED_IN].edge_time[keep]
    if add_reverse:
        from torch_geometric.transforms import ToUndirected
        g = ToUndirected()(g)  # thêm (dst, rev_rel, src) cho mọi quan hệ — SAU khi đã cắt
    return g


def watch_coverage(seg: dict, edge_index: torch.Tensor, cutoff: int, num_videos: int,
                   quantile: float = 0.9, min_viewers: int = 5) -> tuple[torch.Tensor, dict]:
    """RQ4: mức phủ c(u, v) ∈ [0, 1] cho từng cạnh watched, CHỈ dùng đoạn xem có ts < cutoff.

    seg: {"u", "v", "start", "end", "ts"} mảng numpy cùng độ dài (index student / video của graph).
    Độ dài D(v) = phân vị `quantile` của end_point lớn nhất mỗi người xem v (≥ min_viewers người), ít hơn → max.
    c = độ dài HỢP các khoảng [start, end] của u trên v / D(v), kẹp [0, 1]. Cạnh không có đoạn hợp lệ → 0.
    """
    import pandas as pd

    keep = (seg["ts"] < cutoff) & (seg["end"] > seg["start"])
    df = pd.DataFrame({k: seg[k][keep] for k in ("u", "v", "start", "end")})
    df["start"] = df["start"].clip(lower=0)
    df = df.sort_values(["u", "v", "start", "end"], kind="stable").reset_index(drop=True)
    # hợp khoảng: phần mới của mỗi đoạn = end − max(start, end lớn nhất của các đoạn TRƯỚC trong cùng cặp)
    prev_end = df.groupby(["u", "v"], sort=False)["end"].cummax().groupby([df["u"], df["v"]], sort=False).shift(1)
    df["new"] = (df["end"] - np.maximum(df["start"], prev_end.fillna(-np.inf))).clip(lower=0)
    per_pair = df.groupby(["u", "v"], sort=False).agg(union=("new", "sum"), maxend=("end", "max")).reset_index()

    by_v = per_pair.groupby("v")["maxend"]
    n_view = by_v.size()
    dur = np.where(n_view >= min_viewers, by_v.quantile(quantile), by_v.max())
    D = np.zeros(num_videos)
    D[n_view.index.to_numpy()] = dur
    per_pair["c"] = np.clip(per_pair["union"] / np.maximum(D[per_pair["v"].to_numpy()], 1e-9), 0, 1)

    key = per_pair["u"].to_numpy().astype(np.int64) * num_videos + per_pair["v"].to_numpy()
    lookup = pd.Series(per_pair["c"].to_numpy(), index=key)
    ek = edge_index[0].numpy().astype(np.int64) * num_videos + edge_index[1].numpy()
    c = lookup.reindex(ek).fillna(0.0).to_numpy()
    fallback = (n_view < min_viewers).reindex(edge_index[1].numpy()).fillna(True).to_numpy()
    info = {"edges": int(len(c)), "no_segment": int((~np.isin(ek, key)).sum()),
            "duration_fallback": int(fallback.sum()), "full_ge_0.5": int((c >= 0.5).sum())}
    return torch.tensor(c, dtype=torch.float32), info


def load_segments(path: Path, processed: Path) -> dict | None:
    """watch_segments.parquet (ID gốc) → mảng index theo id_maps.json. Thiếu file → None."""
    if not path.exists():
        return None
    import pandas as pd
    ids = json.loads((processed / "id_maps.json").read_text(encoding="utf-8"))
    s_idx = {s: i for i, s in enumerate(ids["student"])}
    v_idx = {v: i for i, v in enumerate(ids["video"])}
    df = pd.read_parquet(path)
    u, v = df["user_id"].map(s_idx), df["ccid"].map(v_idx)
    assert u.notna().all() and v.notna().all(), "watch_segments có ID ngoài id_maps.json"
    return {"u": u.to_numpy(np.int64), "v": v.to_numpy(np.int64), "start": df["start_point"].to_numpy(float),
            "end": df["end_point"].to_numpy(float), "ts": df["ts"].to_numpy(np.int64)}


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

    seg = load_segments(Path(cfg["watch_segments"]), Path(cfg["processed_dir"])) if cfg.get("watch_segments") else None
    cov_cfg = cfg.get("coverage", {})
    cov_info = {}

    def cov(name, idx, cut):
        if seg is None:
            return None
        c, cov_info[name] = watch_coverage(seg, w.edge_index[:, idx], cut, full["video"].num_nodes,
                                           float(cov_cfg.get("quantile", 0.9)), int(cov_cfg.get("min_viewers", 5)))
        return c

    graphs = {
        "train": history_graph(full, msg, ts["t_train"], rev, cov("train", msg, ts["t_train"])),
        "val": history_graph(full, ts["train"], ts["t_train"], rev, cov("val", ts["train"], ts["t_train"])),
        "test": history_graph(full, train_val, ts["t_val"], rev, cov("test", train_val, ts["t_val"])),
    }
    if seg is None:
        print("  [!] không có watch_segments → graph không có coverage (RQ4 không chạy được)")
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
        "coverage": cov_info,
        "seed": cfg["seed"],
    }
    (out / "split_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
