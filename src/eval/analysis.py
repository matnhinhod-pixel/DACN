"""analysis.py — Phân tích W05 #10 (RQ1–RQ3) từ model ĐÃ TRAIN (không train lại).

    python src/eval/analysis.py          # → artifacts/analysis_W05.md

Nạp artifacts/<run>/model.pt (5 seed) → prepare(graph lịch sử TEST) → top-10 từng user, CÙNG cách xếp
hạng với evaluate.py (pool global, loại video đã xem, sort ổn định). Kiểm khớp: Recall@10 tính lại phải
trùng metrics.json — lệch → dừng.

Mức phân tích là CẠNH ground truth (u, v): "trúng" = v nằm trong top-10 của u. (Khác Recall@10 trung
bình theo user — user nhiều GT nặng hơn; ghi rõ khi trích.)

    A. Vị trí của GT so với video user xem GẦN NHẤT, theo thứ tự trong khóa (chapter_rank):
       kế tiếp (+1) · gần phía trước (+2..+5) · xa phía trước (>+5) · phía sau/trùng (≤0) · khác khóa.
       → RQ3: Course-order thắng ở loại GT nào; bài toán "thuận" cho Course-order đến đâu.
    B. Trạng thái video GT khi TRAIN: có người xem trong train · chỉ xuất hiện ở val · chưa ai xem
       (cold-item). → vì sao LightGCN ≈ R-GCN trên val nhưng thua trên test.
    C. Thứ hạng của video GT cold-item trong từng model (median, % top-10/top-100).
    D. Paired bootstrap trên VAL + số seed thắng (RQ1, RQ2, LightGCN) — độ vững của kết luận test.
    E. User theo số cạnh MỚI (sau mốc train) trong lịch sử test → R-GCN (inductive) vs LightGCN (ID).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from src.eval.report import BOOT, BOOT_SEED, RUNS, md_table, per_user, run_dirs  # noqa: E402
from src.graph.sampling import CandidatePools  # noqa: E402
from src.graph.schema import COURSE_CONTAINS_VIDEO, STUDENT, VIDEO, WATCHED  # noqa: E402
from src.models.course_order import CourseOrderRecommender  # noqa: E402
from src.models.lightgcn import LightGCNRecommender  # noqa: E402
from src.models.rgcn import RGCNRecommender  # noqa: E402

K = 10


def load_gnn(run_dir: Path, train_graph):
    meta = json.loads((run_dir / "metrics.json").read_text())
    cls = LightGCNRecommender if meta["model"] == "lightgcn" else RGCNRecommender
    m = cls(meta["model_config"])
    m.build(train_graph)
    m.encoder.load_state_dict(torch.load(run_dir / "model.pt", weights_only=True))
    return m, meta


def ranks_and_topk(model, g, users):
    """Thứ hạng (1 = đầu) của MỌI video cho từng user + top-K, cùng quy tắc với evaluate.py."""
    model.prepare(g)
    mask = CandidatePools(g).pool_mask(users, "global")
    s = model.score_batch(users).float().masked_fill(~mask, float("-inf"))
    order = torch.sort(s, dim=1, descending=True, stable=True).indices
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(1, order.size(1) + 1).expand_as(order).contiguous())
    rank[~mask] = 10**9  # ngoài pool / đã xem → không bao giờ được xếp
    return rank, order[:, :K]


def gt_features(sp) -> pd.DataFrame:
    """Mỗi cạnh GT test của warm user + đặc trưng A (vị trí trong khóa) và B (trạng thái khi train)."""
    g, gtr = sp["graphs"]["test"], sp["graphs"]["val"]  # graphs["val"] = lịch sử = TOÀN BỘ train
    users = sp["warm"]["test"].long().sort().values
    t = sp["targets"]["test"]
    keep = torch.isin(t[0], users)
    gt = pd.DataFrame({"user": t[0][keep].numpy(), "video": t[1][keep].numpy()}).drop_duplicates()

    # video xem gần nhất trong lịch sử test (thời gian lớn nhất; hòa → video index lớn hơn — như Course-order)
    w = g[WATCHED]
    h = pd.DataFrame({"user": w.edge_index[0].numpy(), "video": w.edge_index[1].numpy(),
                      "t": w.edge_time.numpy()}).sort_values(["user", "t", "video"])
    last = h.groupby("user").tail(1).set_index("user")["video"]
    gt["last"] = gt["user"].map(last)

    c = g[COURSE_CONTAINS_VIDEO]
    cv = pd.DataFrame({"course": c.edge_index[0].numpy(), "video": c.edge_index[1].numpy(),
                       "rank": c.edge_attr.numpy()})
    pair = gt.merge(cv, on="video").merge(cv.rename(columns={"video": "last", "rank": "rank_last"}),
                                          on=["last", "course"])
    pair["d"] = pair["rank"] - pair["rank_last"]
    # nhiều khóa chung → ưu tiên khoảng cách dương nhỏ nhất (đúng thứ Course-order nhìn)
    pair["key"] = np.where(pair["d"] > 0, pair["d"], 10**6 - pair["d"])
    best = pair.sort_values("key").groupby(["user", "video"]).head(1).set_index(["user", "video"])["d"]
    gt["d"] = gt.set_index(["user", "video"]).index.map(best.to_dict().get)

    def bucket(d):
        if d is None or pd.isna(d):
            return "e. khác khóa với video gần nhất"
        d = int(d)
        return ("a. kế tiếp (+1)" if d == 1 else "b. gần phía trước (+2..+5)" if 2 <= d <= 5
                else "c. xa phía trước (>+5)" if d > 5 else "d. phía sau / trùng (≤0)")
    gt["A_vi_tri"] = gt["d"].map(bucket)

    seen_train = torch.zeros(g[VIDEO].num_nodes, dtype=torch.bool)
    seen_train[gtr[WATCHED].edge_index[1]] = True
    seen_train[sp["targets"]["train_sup"][1]] = True  # nhãn train cũng là "đã có người xem khi train"
    seen_hist = torch.zeros(g[VIDEO].num_nodes, dtype=torch.bool)
    seen_hist[w.edge_index[1]] = True
    gt["B_trang_thai"] = np.where(seen_train[gt["video"]].numpy(), "1. có người xem trong train",
                                  np.where(seen_hist[gt["video"]].numpy(), "2. chỉ xuất hiện ở val",
                                           "3. chưa ai xem (cold-item)"))
    return gt, users


def hits_for(model_name: str, sp, gt, users, seeds) -> tuple[np.ndarray, np.ndarray]:
    """Trúng top-10 và thứ hạng của từng cạnh GT, TB qua seed (model xác định: 1 lần)."""
    g, gtrain = sp["graphs"]["test"], sp["graphs"]["train"]
    u_pos = {int(u): i for i, u in enumerate(users.tolist())}
    ui = gt["user"].map(u_pos).to_numpy()
    vi = gt["video"].to_numpy()
    hit_runs, rank_runs = [], []
    if model_name == "Course-order":
        m = CourseOrderRecommender()
        m.fit(gtrain)
        runs = [(m, None)]
    else:
        runs = [load_gnn(d, gtrain) for d in run_dirs(RUNS[model_name], seeds)]
    for m, meta in runs:
        rank, top = ranks_and_topk(m, g, users)
        r = rank[ui, vi].numpy()
        hit_runs.append(r <= K)
        rank_runs.append(r)
        # kiểm khớp với evaluate.py: Recall@10 trung bình theo user
        rec = pd.Series(r <= K).groupby(ui).mean().mean()
        if meta is not None:
            ref = meta["results"]["test"]["global"]["recall@10"]
            assert abs(rec - ref) < 1e-9, f"{model_name}: R@10 tính lại {rec:.6f} ≠ metrics.json {ref:.6f}"
    return np.mean(hit_runs, axis=0), np.median(rank_runs, axis=0)


def breakdown(gt, hits: dict, col: str) -> pd.DataFrame:
    rows = []
    for k, idx in gt.groupby(col).groups.items():
        row = {col: k, "số cạnh GT": len(idx), "tỉ lệ": len(idx) / len(gt)}
        for m, h in hits.items():
            row[m] = h[np.asarray(idx)].mean()
        rows.append(row)
    rows.append({col: "TẤT CẢ", "số cạnh GT": len(gt), "tỉ lệ": 1.0, **{m: h.mean() for m, h in hits.items()}})
    return pd.DataFrame(rows)


def cold_rank_table(gt, ranks: dict) -> pd.DataFrame:
    cold = (gt["B_trang_thai"] == "3. chưa ai xem (cold-item)").to_numpy()
    rows = []
    for m, r in ranks.items():
        rc = r[cold]
        rows.append({"model": m, "số cạnh GT cold": int(cold.sum()), "median thứ hạng": float(np.median(rc)),
                     "% top-10": float((rc <= 10).mean()), "% top-100": float((rc <= 100).mean()),
                     "median thứ hạng GT KHÔNG cold": float(np.median(r[~cold]))})
    return pd.DataFrame(rows)


def val_robustness(seeds) -> pd.DataFrame:
    rng = np.random.default_rng(BOOT_SEED)
    rows = []
    for other in ["LightGCN", "R-GCN chỉ student–video (RQ1)", "GCN homogeneous (RQ2)"]:
        for phase in ("val", "test"):
            a, b = per_user("R-GCN", seeds, phase), per_user(other, seeds, phase)
            d = (a["recall@10"] - b["recall@10"]).to_numpy()
            bs = d[rng.integers(0, len(d), size=(BOOT, len(d)))].mean(axis=1)
            ra = [json.loads((x / "metrics.json").read_text())["results"][phase]["global"]["recall@10"]
                  for x in run_dirs(RUNS["R-GCN"], seeds)]
            rb = [json.loads((x / "metrics.json").read_text())["results"][phase]["global"]["recall@10"]
                  for x in run_dirs(RUNS[other], seeds)]
            rows.append({"R-GCN so với": other, "phase": phase, "chênh R@10": d.mean(),
                         "CI95 thấp": np.percentile(bs, 2.5), "CI95 cao": np.percentile(bs, 97.5),
                         "seed R-GCN thắng": f"{sum(x > y for x, y in zip(ra, rb))}/{len(seeds)}"})
    return pd.DataFrame(rows)


def new_history_table(sp, seeds) -> pd.DataFrame:
    """E. User theo số cạnh MỚI trong lịch sử test (cạnh val = xem SAU mốc train, model chưa thấy khi train).

    R-GCN: student = hàm của lịch sử (inductive) → cạnh mới đổi ngay biểu diễn. LightGCN: student = ID học
    từ train → cạnh mới chỉ vào qua lan truyền. Val không có lịch sử mới (lịch sử val = train) → hai model
    ngang nhau trên val là hợp lý nếu khác biệt chỉ nằm ở đây.
    """
    n_new = torch.bincount(sp["targets"]["val"][0], minlength=sp["graphs"]["test"][STUDENT].num_nodes).numpy()
    users = {m: per_user(m, seeds) for m in ["R-GCN", "LightGCN", "Course-order"]}
    base = users["R-GCN"]
    grp = pd.cut(n_new[base.index.to_numpy()], [-1, 0, 3, 10**6], labels=["0", "1–3", ">3"])
    rows = []
    for g in ["0", "1–3", ">3"]:
        mask = np.asarray(grp == g)
        rows.append({"số cạnh mới (val) trong lịch sử test": g, "số user": int(mask.sum()),
                     **{m: u["recall@10"].to_numpy()[mask].mean() for m, u in users.items()}})
    return pd.DataFrame(rows)


def main():
    cfg = yaml.safe_load(open(ROOT / "configs/model_rgcn.yaml", encoding="utf-8"))
    seeds = [int(s) for s in cfg["seeds_for_report"]]
    torch.set_num_threads(1)
    sp = torch.load(ROOT / cfg["splits_dir"] / "split.pt", weights_only=False)
    gt, users = gt_features(sp)
    assert sp["graphs"]["test"][STUDENT].num_nodes > int(users.max())

    hits, ranks = {}, {}
    for m in ["Course-order", "R-GCN", "LightGCN", "R-GCN chỉ student–video (RQ1)"]:
        hits[m], ranks[m] = hits_for(m, sp, gt, users, seeds)
        print(f"  [ok] {m}: R@10 tính lại khớp metrics.json", flush=True)

    out = ["# Phân tích W05 #10 — tự sinh bởi `src/eval/analysis.py`\n",
           f"Test · pool global · {len(users)} warm user · {len(gt)} cạnh GT. GNN: TB qua seed {seeds}. "
           f"Ô = tỉ lệ cạnh GT lọt top-{K} (mức CẠNH, không phải Recall TB theo user). "
           "Recall@10 tính lại đã kiểm khớp metrics.json.\n",
           "\n## A. Vị trí GT so với video xem gần nhất (theo chapter_rank trong khóa chung)\n",
           md_table(breakdown(gt, hits, "A_vi_tri")),
           "\n\n## B. Trạng thái video GT khi train\n",
           md_table(breakdown(gt, hits, "B_trang_thai")),
           "\n\n## C. Thứ hạng của video GT (median qua seed; 4.098 video)\n",
           md_table(cold_rank_table(gt, ranks)),
           "\n\n## D. Độ vững: paired bootstrap theo user (R@10) trên VAL và TEST + số seed thắng\n",
           md_table(val_robustness(seeds)),
           "\n\n## E. Recall@10 (TB theo user) theo số cạnh MỚI (xem sau mốc train) trong lịch sử test\n",
           md_table(new_history_table(sp, seeds))]
    md = "\n".join(out) + "\n"
    (ROOT / "artifacts" / "analysis_W05.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
