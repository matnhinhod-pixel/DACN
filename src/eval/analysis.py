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

from src.eval.report import BOOT, BOOT_SEED, RUNS, fmt, md_table, per_user, run_dirs  # noqa: E402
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


def hits_for(model_name: str, sp, gt, users, seeds, pattern: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Trúng top-10 và thứ hạng của từng cạnh GT, TB qua seed (model xác định: 1 lần).

    pattern: mẫu thư mục artifacts (mặc định RUNS[model_name]) — W09 ablation. `sp` phải là split model được train
    trên (biến thể 'không lọc concept' có graph riêng; GT/user trùng split chính — đã kiểm).
    """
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
        runs = [load_gnn(d, gtrain) for d in run_dirs(pattern or RUNS[model_name], seeds)]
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


# ---------------- W09 — phân tích lỗi + cold-start theo ablation (mô tả; KHÔNG đổi kết luận chính) ----------------
ABL_SPLIT = {"không lọc concept (degree)": "data/processed/ablation_nofilter/splits"}


def reachability(sp, gt, covers_graph=None) -> pd.DataFrame:
    """Mỗi cạnh GT (u, v): v có NỐI được tới lịch sử của u qua quan hệ nào (graph lịch sử test, ≤ 2 bước qua khóa/concept)?

    via_course_watched : v cùng khóa với một video u đã xem          (watched → contains)
    via_enrolled       : v thuộc khóa u đã đăng ký trước mốc         (enrolled_in → contains)
    via_concept        : v chung concept với một video u đã xem      (watched → covers)
    """
    g = sp["graphs"]["test"]
    w = g[WATCHED].edge_index
    c = g[COURSE_CONTAINS_VIDEO].edge_index
    e = g[("student", "enrolled_in", "course")].edge_index
    cov = (covers_graph or g)[("video", "covers", "concept")].edge_index
    hist = pd.DataFrame({"user": w[0].numpy(), "hv": w[1].numpy()})
    cv = pd.DataFrame({"course": c[0].numpy(), "video": c[1].numpy()})
    vc = pd.DataFrame({"video": cov[0].numpy(), "concept": cov[1].numpy()})
    key = ["user", "video"]
    # khóa của video đã xem / concept của video đã xem / khóa đã đăng ký — theo user
    uc_w = hist.merge(cv.rename(columns={"video": "hv"}), on="hv")[["user", "course"]].drop_duplicates()
    uk_w = hist.merge(vc.rename(columns={"video": "hv"}), on="hv")[["user", "concept"]].drop_duplicates()
    uc_e = pd.DataFrame({"user": e[0].numpy(), "course": e[1].numpy()}).drop_duplicates()
    gv = gt[key].drop_duplicates()

    def flag(user_x: pd.DataFrame, x_video: pd.DataFrame, col: str) -> pd.Series:
        m = gv.merge(x_video, on="video").merge(user_x, on=["user", col])[key].drop_duplicates()
        m["ok"] = True
        return gt.merge(m, on=key, how="left")["ok"].notna().to_numpy()  # ok chỉ True hoặc NaN

    out = gt[key].copy()
    out["via_course_watched"] = flag(uc_w, cv, "course")
    out["via_enrolled"] = flag(uc_e, cv, "course")
    out["via_concept"] = flag(uk_w, vc, "concept")
    return out


def reach_table(gt, reach, hits: dict) -> pd.DataFrame:
    """% cạnh GT nối được qua từng đường, tách cold / không cold; + R@10-mức-cạnh của model khi nối được / không."""
    cold = (gt["B_trang_thai"] == "3. chưa ai xem (cold-item)").to_numpy()
    rows = []
    for name, col in [("cùng khóa với video đã xem (contains)", "via_course_watched"),
                      ("thuộc khóa đã đăng ký (enrolled_in + contains)", "via_enrolled"),
                      ("chung concept với video đã xem (covers)", "via_concept")]:
        r = reach[col].to_numpy()
        row = {"đường nối GT ↔ lịch sử": name, "% GT cold nối được": r[cold].mean(),
               "% GT không cold nối được": r[~cold].mean()}
        for m, h in hits.items():
            row[f"{m}: trúng khi nối / không (cold)"] = (f"{h[cold & r].mean():.3f} / {h[cold & ~r].mean():.3f}"
                                                        if (cold & ~r).any() and (cold & r).any() else "—")
        rows.append(row)
    any_ = reach[["via_course_watched", "via_enrolled", "via_concept"]].any(axis=1).to_numpy()
    rows.append({"đường nối GT ↔ lịch sử": "KHÔNG nối được qua đường nào", "% GT cold nối được": (~any_)[cold].mean(),
                 "% GT không cold nối được": (~any_)[~cold].mean()})
    return pd.DataFrame(rows).fillna("")


def complement_table(gt, h_a: np.ndarray, h_b: np.ndarray, a: str, b: str) -> pd.DataFrame:
    """Bảng 2×2 mức cạnh GT: model trúng top-10 ở ĐA SỐ seed (≥ 0,5) — hai model có bổ sung nhau không?"""
    ha, hb = h_a >= 0.5, h_b >= 0.5
    n = len(gt)
    rows = [{"": f"{a} trúng", f"{b} trúng": int((ha & hb).sum()), f"{b} trượt": int((ha & ~hb).sum())},
            {"": f"{a} trượt", f"{b} trúng": int((~ha & hb).sum()), f"{b} trượt": int((~ha & ~hb).sum())}]
    df = pd.DataFrame(rows)
    df.attrs["note"] = (f"{n} cạnh GT · {a} {ha.mean():.3f} · {b} {hb.mean():.3f} · HỢP (trúng ở ít nhất 1) "
                        f"{(ha | hb).mean():.3f} → trần lý thuyết nếu kết hợp hoàn hảo (mức cạnh, không phải R@10 theo user)")
    return df


def popularity_table(sp, users, seeds, configs: dict) -> pd.DataFrame:
    """R@10 (TB theo user, TB qua seed) theo ĐỘ PHỔ BIẾN lịch sử: TB số người xem các video trong lịch sử (tứ phân vị).
    Giả thuyết từ ca U_100203 (ngoài tập đánh giá): lịch sử toàn video hiếm người xem → ít tín hiệu cộng tác."""
    from src.eval.report import user_r10
    g = sp["graphs"]["test"]
    w = g[WATCHED].edge_index
    n_watch = torch.bincount(w[1], minlength=g[VIDEO].num_nodes).float()
    pop = pd.Series(n_watch[w[1]].numpy()).groupby(w[0].numpy()).mean()
    pop = pop.reindex(users.numpy())
    q = pd.qcut(pop, 4, labels=["Q1 (hiếm nhất)", "Q2", "Q3", "Q4 (phổ biến nhất)"])
    rows = []
    for lab in q.cat.categories:
        idx = q.index[q == lab]
        row = {"độ phổ biến lịch sử": lab, "số user": len(idx),
               "TB người xem/video": f"{pop[idx].min():.0f}–{pop[idx].max():.0f}"}
        for name, pat in configs.items():
            vals = pd.concat([user_r10(pat, s, "test")["recall@10"] for s in seeds], axis=1).mean(axis=1)
            row[name] = vals.reindex(idx).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def ablation_main(cfg, seeds):
    from src.eval.report import ablation_available
    sp = torch.load(ROOT / cfg["splits_dir"] / "split.pt", weights_only=False)
    gt, users = gt_features(sp)
    runs = ablation_available(seeds)
    sps = {n: torch.load(ROOT / p / "split.pt", weights_only=False) for n, p in ABL_SPLIT.items() if n in runs}
    for n, s2 in sps.items():  # chấm trên graph riêng → GT/user phải TRÙNG split chính
        assert torch.equal(s2["targets"]["test"], sp["targets"]["test"]) and torch.equal(s2["warm"]["test"], sp["warm"]["test"]), n

    hits, ranks = {}, {}
    hits["Course-order"], ranks["Course-order"] = hits_for("Course-order", sp, gt, users, seeds)
    for name, pat in runs.items():
        hits[name], ranks[name] = hits_for(name, sps.get(name, sp), gt, users, seeds, pattern=pat)
        print(f"  [ok] {name}: R@10 tính lại khớp metrics.json", flush=True)
    reach = reachability(sp, gt)
    nf = "không lọc concept (degree)"
    reach_nf = reachability(sp, gt, sps[nf]["graphs"]["test"]) if nf in sps else None
    comp = complement_table(gt, hits["R-GCN đầy đủ"], hits["Course-order"], "R-GCN", "Course-order")

    out = ["# Phân tích lỗi + cold-start theo ablation (W09) — tự sinh bởi `src/eval/analysis.py --ablation`\n",
           f"Test · pool global · {len(users)} warm user · {len(gt)} cạnh GT. GNN: TB qua seed {seeds} (R@10 tính lại đã "
           f"kiểm khớp metrics.json). Ô = tỉ lệ cạnh GT lọt top-{K} (mức CẠNH). Phần này MÔ TẢ — kết luận chính theo "
           "tiêu chí đã chốt nằm ở artifacts/report_W09_ablation.md.\n",
           "\n## A. Vị trí GT so với video xem gần nhất\n", md_table(breakdown(gt, hits, "A_vi_tri")),
           "\n\n## B. Trạng thái video GT khi train (cold-start item)\n", md_table(breakdown(gt, hits, "B_trang_thai")),
           "\n\n## C. Thứ hạng video GT (median qua seed; 4.098 video)\n", md_table(cold_rank_table(gt, ranks)),
           "\n\n## D. Cơ chế: GT nối được tới lịch sử qua quan hệ nào? (graph lịch sử test, lọc concept)\n",
           md_table(reach_table(gt, reach, {"R-GCN đầy đủ": hits["R-GCN đầy đủ"], "bỏ covers": hits["bỏ covers"],
                                            "bỏ contains": hits["bỏ contains"]}))]
    if reach_nf is not None:
        cold = (gt["B_trang_thai"] == "3. chưa ai xem (cold-item)").to_numpy()
        out.append(f"\n\nKhông lọc concept: GT cold nối được qua concept {reach_nf['via_concept'].to_numpy()[cold].mean():.3f} "
                   f"(lọc: {reach['via_concept'].to_numpy()[cold].mean():.3f}); không cold "
                   f"{reach_nf['via_concept'].to_numpy()[~cold].mean():.3f} (lọc: {reach['via_concept'].to_numpy()[~cold].mean():.3f}).")
    out += ["\n\n## E. R-GCN vs Course-order: bổ sung nhau? (2×2 mức cạnh GT, trúng ở đa số seed)\n",
            md_table(comp), "\n\n" + comp.attrs["note"],
            "\n\n## F. R@10 theo độ phổ biến lịch sử (giả thuyết từ ca U_100203)\n",
            md_table(popularity_table(sp, users, seeds, dict(runs)))]
    md = "\n".join(out) + "\n"
    (ROOT / "artifacts" / "analysis_W09.md").write_text(md, encoding="utf-8")
    print(md)


GATE_N = 100  # GĐ4 cổng 0: số ứng viên tầng 1 (cố định, không dò)


def gate0_compute(cfg, seeds) -> dict:
    """GĐ4 cổng 0 (methodology.md, chốt 2026-12-06): Course-order top-100 → R-GCN xếp lại. CHỈ val, không train lại.
    Trả số (dùng chung cho gate0_main và trang Quản trị); kiểm R@10 tính lại khớp metrics.json."""
    from src.eval.metrics import recall_at_k
    from src.models.course_order import EPS

    sp = torch.load(ROOT / cfg["splits_dir"] / "split.pt", weights_only=False)
    g, gtrain = sp["graphs"]["val"], sp["graphs"]["train"]
    users = sp["warm"]["val"].long().sort().values
    t = sp["targets"]["val"]
    keep = torch.isin(t[0], users)
    gt = {u: set() for u in users.tolist()}
    for u, v in zip(t[0, keep].tolist(), t[1, keep].tolist()):
        gt[u].add(v)
    mask = CandidatePools(g).pool_mask(users, "global")

    def ranked_lists(scores: torch.Tensor, k: int) -> list[list[int]]:
        """Top-k trong pool, sort ổn định (hòa → index nhỏ) — đúng evaluate.py."""
        s = scores.float().masked_fill(~mask, float("-inf"))
        order = torch.sort(s, dim=1, descending=True, stable=True).indices[:, :k]
        valid = torch.gather(mask, 1, order)
        return [o[ok].tolist() for o, ok in zip(order, valid)]

    def mean_recall(lists, k):
        return np.array([recall_at_k(r, gt[u], k) for u, r in zip(users.tolist(), lists)])

    co = CourseOrderRecommender()
    co.fit(gtrain)
    co.prepare(g)
    s_co = co.score_batch(users)
    co_lists = ranked_lists(s_co, GATE_N)
    r100_co, r10_co = mean_recall(co_lists, GATE_N), mean_recall(co_lists, K)
    ref = json.loads((ROOT / "artifacts/course_order/metrics.json").read_text())["results"]["val"]["global"]["recall@10"]
    assert abs(r10_co.mean() - ref) < 1e-9, f"Course-order R@10 val {r10_co.mean():.6f} ≠ metrics.json {ref:.6f}"
    print("  [ok] Course-order khớp metrics.json (val)", flush=True)

    cand = [torch.tensor(sorted(c), dtype=torch.long) for c in co_lists]  # sort theo index → hòa điểm: index nhỏ trước
    n_course = np.array([int((s_co[i, c] > EPS).sum()) for i, c in enumerate(cand)])
    oracle = np.array([min(len(gt[u] & set(c.tolist())), K) / len(gt[u]) for u, c in zip(users.tolist(), cand)])

    rer, r100_rg, crit = [], [], []
    for d in run_dirs(RUNS["R-GCN"], seeds):
        m, meta = load_gnn(d, gtrain)
        m.prepare(g)
        with torch.no_grad():
            s = m.score_batch(users).float()
        full = ranked_lists(s, GATE_N)
        r10_full = mean_recall(full, K)
        ref = meta["results"]["val"]["global"]["recall@10"]
        assert abs(r10_full.mean() - ref) < 1e-9, f"{d.name}: R@10 val {r10_full.mean():.6f} ≠ metrics.json {ref:.6f}"
        r100_rg.append(mean_recall(full, GATE_N).mean())
        lists = [c[torch.sort(s[i, c], descending=True, stable=True).indices].tolist() for i, c in enumerate(cand)]
        r = mean_recall(lists, K)
        rer.append(r.mean())
        diff = r - r10_co
        bs = diff[np.random.default_rng(BOOT_SEED + int(meta.get("seed", 0))).integers(
            0, len(diff), size=(BOOT, len(diff)))].mean(axis=1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        crit.append({"run": d.name, "seed": int(meta.get("seed", 0)), "full_r10": float(r10_full.mean()),
                     "rerank_r10": float(r.mean()), "diff": float(diff.mean()), "ci_low": float(lo), "ci_high": float(hi)})
        print(f"  [ok] {d.name}: khớp metrics.json (val)", flush=True)

    return {"n_users": len(users), "n_cand": GATE_N, "seeds": list(seeds), "r100_co": float(r100_co.mean()),
            "r10_co": float(r10_co.mean()), "rerank_mean": float(np.mean(rer)), "rerank_std": float(np.std(rer, ddof=1)),
            "oracle": float(oracle.mean()), "r100_rgcn": float(np.mean(r100_rg)),
            "n_course_mean": float(n_course.mean()), "n_course_median": float(np.median(n_course)),
            "c1": bool(r100_co.mean() >= 0.5), "c2": bool(np.mean(rer) >= r10_co.mean()), "per_seed": crit}


def gate0_main(cfg, seeds):
    """In bảng markdown cổng 0 (số từ gate0_compute)."""
    G = gate0_compute(cfg, seeds)
    c1, c2 = G["c1"], G["c2"]
    passed = c1 and c2
    summary = pd.DataFrame([
        {"đại lượng": "(1) Recall@100 Course-order (trần tầng 2)", "giá trị": f"{G['r100_co']:.4f}",
         "điều kiện": f"≥ 0,5 → {'ĐẠT' if c1 else 'KHÔNG'}"},
        {"đại lượng": "(2) R@10 Course-order", "giá trị": f"{G['r10_co']:.4f}", "điều kiện": ""},
        {"đại lượng": "(3) R@10 xếp lại bằng R-GCN (TB 5 seed)", "giá trị": fmt(G["rerank_mean"], G["rerank_std"]),
         "điều kiện": f"≥ (2) → {'ĐẠT' if c2 else 'KHÔNG'}"},
        {"đại lượng": "mô tả: trần R@10 trong C_u (oracle)", "giá trị": f"{G['oracle']:.4f}", "điều kiện": ""},
        {"đại lượng": "mô tả: R-GCN full ranking Recall@100 (TB 5 seed)", "giá trị": f"{G['r100_rgcn']:.4f}",
         "điều kiện": ""},
        {"đại lượng": "mô tả: ứng viên từ thứ tự khóa / user (TB · trung vị)",
         "giá trị": f"{G['n_course_mean']:.1f} · {G['n_course_median']:.0f}", "điều kiện": "phần còn lại = phá hòa phổ biến"},
    ])
    crit = pd.DataFrame([{"run": c["run"], "R-GCN full R@10": f"{c['full_r10']:.4f}", "xếp lại R@10": f"{c['rerank_r10']:.4f}",
                          "chênh vs Course-order": f"{c['diff']:+.4f}", "CI95": f"[{c['ci_low']:+.4f}; {c['ci_high']:+.4f}]"}
                         for c in G["per_seed"]])
    md = "\n".join([
        "# GĐ4 cổng 0 — hệ hai tầng — tự sinh bởi `src/eval/analysis.py --gate0`\n",
        f"VAL · pool global · {G['n_users']} warm user · tầng 1 = top-{GATE_N} Course-order · tầng 2 = điểm R-GCN đã train "
        f"(seed {seeds}), không train lại. Thiết kế + tiêu chí chốt trước: docs/methodology.md \"GĐ4 cổng 0\".\n",
        md_table(summary), "\n\n## Theo seed (paired bootstrap theo user, chỉ mô tả)\n", md_table(crit),
        f"\n\n**Kết luận theo tiêu chí chốt trước: {'ĐẠT → đi tiếp 4.2' if passed else 'KHÔNG ĐẠT → dừng, sang GĐ5'}.**\n"])
    print(md)
    return md


FUSION_LAMBDAS = ["0+", 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]  # chốt trước (methodology.md "Trộn điểm")


def fuse_topk(s_co: torch.Tensor, s_rg: torch.Tensor, mask: torch.Tensor, lam, k: int = K) -> list[list[int]]:
    """Top-k theo điểm trộn s_CO + lam·z(s_RGCN) trong pool, sort ổn định (hòa → index nhỏ) như evaluate.py.

    z = chuẩn hóa điểm R-GCN theo từng user trên pool. lam = 0 → đúng Course-order; lam = None → R-GCN riêng;
    lam = '0+' → thứ tự từ điển: video trong khóa neo (s_CO > EPS) theo Course-order trước, còn lại theo R-GCN.
    """
    from src.models.course_order import EPS

    neg = float("-inf")
    if lam is None:
        s = s_rg.float().masked_fill(~mask, neg)
        order = torch.sort(s, dim=1, descending=True, stable=True).indices
    else:
        m = mask.float()
        n = m.sum(1, keepdim=True).clamp(min=1)
        rg = s_rg.double()
        mu = (rg * m).sum(1, keepdim=True) / n
        sd = ((((rg - mu) * m) ** 2).sum(1, keepdim=True) / n).sqrt().clamp(min=1e-12)
        z = ((rg - mu) / sd) * m
        if lam == "0+":
            key1 = torch.where(s_co > EPS, s_co.double(), torch.zeros_like(z)).masked_fill(~mask, neg)
            o1 = torch.sort(z.masked_fill(~mask, neg), dim=1, descending=True, stable=True).indices
            o2 = torch.sort(torch.gather(key1, 1, o1), dim=1, descending=True, stable=True).indices
            order = torch.gather(o1, 1, o2)
        else:
            s = (s_co.double() + float(lam) * z).masked_fill(~mask, neg)
            order = torch.sort(s, dim=1, descending=True, stable=True).indices
    order = order[:, :k]
    valid = torch.gather(mask, 1, order)
    return [o[ok].tolist() for o, ok in zip(order, valid)]


def fusion_compute(cfg, seeds) -> dict:
    """Trộn điểm Course-order + λ·R-GCN (methodology.md, chốt 2026-12-10). Model đã train, KHÔNG train lại.
    λ* chọn trên val; test chỉ báo cho λ* (+ hai mốc Course-order / R-GCN riêng)."""
    from src.eval.metrics import recall_at_k

    sp = torch.load(ROOT / cfg["splits_dir"] / "split.pt", weights_only=False)
    gtrain = sp["graphs"]["train"]
    ref_co = json.loads((ROOT / "artifacts/course_order/metrics.json").read_text())["results"]
    models = [load_gnn(d, gtrain) for d in run_dirs(RUNS["R-GCN"], seeds)]
    co = CourseOrderRecommender()
    co.fit(gtrain)

    rec, tops, co_rec, rg_rec, users_of = {}, {}, {}, {}, {}
    for phase in ("val", "test"):
        g = sp["graphs"][phase]
        users = sp["warm"][phase].long().sort().values
        users_of[phase] = users
        t = sp["targets"][phase]
        keep = torch.isin(t[0], users)
        gt = {u: set() for u in users.tolist()}
        for u, v in zip(t[0, keep].tolist(), t[1, keep].tolist()):
            gt[u].add(v)
        mask = CandidatePools(g).pool_mask(users, "global")

        def recalls(lists):
            return np.array([recall_at_k(r, gt[u], K) for u, r in zip(users.tolist(), lists)])

        co.prepare(g)
        s_co = co.score_batch(users)
        dummy = torch.zeros_like(s_co)
        co_rec[phase] = recalls(fuse_topk(s_co, dummy, mask, 0))
        assert abs(co_rec[phase].mean() - ref_co[phase]["global"]["recall@10"]) < 1e-9, f"λ=0 ≠ Course-order ({phase})"
        tops[phase, "co"] = fuse_topk(s_co, dummy, mask, 0)
        rg_rec[phase] = []
        for i, (m, meta) in enumerate(models):
            m.prepare(g)
            with torch.no_grad():
                s_rg = m.score_batch(users).float()
            r = recalls(fuse_topk(s_co, s_rg, mask, None))
            assert abs(r.mean() - meta["results"][phase]["global"]["recall@10"]) < 1e-9, f"{meta.get('seed')}: R-GCN ≠ metrics.json"
            rg_rec[phase].append(r)
            tops[phase, "rg", i] = fuse_topk(s_co, s_rg, mask, None)
            for lam in FUSION_LAMBDAS:
                lists = fuse_topk(s_co, s_rg, mask, lam)
                rec[phase, lam, i] = recalls(lists)
                tops[phase, lam, i] = lists
        print(f"  [ok] {phase}: λ=0 = Course-order, R-GCN riêng khớp metrics.json", flush=True)

    val_mean = {lam: float(np.mean([rec["val", lam, i].mean() for i in range(len(models))])) for lam in FUSION_LAMBDAS}
    best = FUSION_LAMBDAS[0]
    for lam in FUSION_LAMBDAS[1:]:  # hòa → giữ λ nhỏ hơn
        if val_mean[lam] > val_mean[best]:
            best = lam

    per_seed, counts = [], {}
    for phase in ("val", "test"):
        pos = neg = 0
        for i, (_, meta) in enumerate(models):
            diff = rec[phase, best, i] - co_rec[phase]
            bs = diff[np.random.default_rng(BOOT_SEED + int(meta.get("seed", 0))).integers(
                0, len(diff), size=(BOOT, len(diff)))].mean(axis=1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            pos += lo > 0
            neg += hi < 0
            per_seed.append({"phase": phase, "seed": int(meta.get("seed", 0)), "fusion": float(rec[phase, best, i].mean()),
                             "diff": float(diff.mean()), "ci_low": float(lo), "ci_high": float(hi)})
        counts[phase] = (int(pos), int(neg))
    n = len(models)
    verdict = ("ĐẠT — R-GCN bổ sung cho Course-order" if all(p >= 4 for p, _ in counts.values())
               else "KÉM hơn Course-order" if all(q >= 4 for _, q in counts.values())
               else "không thấy khác biệt ổn định")

    # Mô tả: tỉ lệ cạnh GT test trúng top-10 theo nhóm vị trí (bảng A W05)
    gtdf, _ = gt_features(sp)
    pos_of = {int(u): j for j, u in enumerate(users_of["test"].tolist())}
    ui = gtdf["user"].map(pos_of).to_numpy()
    vi = gtdf["video"].to_numpy()

    def edge_hits(lists):
        sets = [set(x) for x in lists]
        return np.array([v in sets[u] for u, v in zip(ui, vi)], dtype=float)

    hits = {"Course-order": edge_hits(tops["test", "co"]),
            "R-GCN": np.mean([edge_hits(tops["test", "rg", i]) for i in range(n)], axis=0),
            f"trộn λ*={best}": np.mean([edge_hits(tops["test", best, i]) for i in range(n)], axis=0)}
    return {"seeds": list(seeds), "n_users": {p: len(u) for p, u in users_of.items()}, "lambdas": FUSION_LAMBDAS,
            "val_mean": val_mean,
            "val_std": {lam: float(np.std([rec["val", lam, i].mean() for i in range(n)], ddof=1)) for lam in FUSION_LAMBDAS},
            "best": best, "co": {p: float(v.mean()) for p, v in co_rec.items()},
            "rgcn": {p: (float(np.mean([r.mean() for r in v])), float(np.std([r.mean() for r in v], ddof=1)))
                     for p, v in rg_rec.items()},
            "test_best": (float(np.mean([rec["test", best, i].mean() for i in range(n)])),
                          float(np.std([rec["test", best, i].mean() for i in range(n)], ddof=1))),
            "per_seed": per_seed, "counts": counts, "verdict": verdict,
            "breakdown": breakdown(gtdf, hits, "A_vi_tri")}


def fusion_main(cfg, seeds):
    F = fusion_compute(cfg, seeds)
    grid = pd.DataFrame([{"λ": str(lam), "val R@10 (TB ± std 5 seed)": fmt(F["val_mean"][lam], F["val_std"][lam]),
                          "chọn": "← λ*" if lam == F["best"] else ""} for lam in F["lambdas"]])
    ref = pd.DataFrame([
        {"phương pháp": "Course-order", "val R@10": f"{F['co']['val']:.4f}", "test R@10": f"{F['co']['test']:.4f}"},
        {"phương pháp": "R-GCN riêng", "val R@10": fmt(*F["rgcn"]["val"]), "test R@10": fmt(*F["rgcn"]["test"])},
        {"phương pháp": f"trộn λ*={F['best']}", "val R@10": fmt(F["val_mean"][F["best"]], F["val_std"][F["best"]]),
         "test R@10": fmt(*F["test_best"])}])
    crit = pd.DataFrame([{"giai đoạn": c["phase"], "seed": c["seed"], "trộn R@10": f"{c['fusion']:.4f}",
                          "chênh vs Course-order": f"{c['diff']:+.4f}",
                          "CI95": f"[{c['ci_low']:+.4f}; {c['ci_high']:+.4f}]"} for c in F["per_seed"]])
    n = len(F["seeds"])
    md = "\n".join([
        "# Trộn điểm Course-order + λ·R-GCN — tự sinh bởi `src/eval/analysis.py --fusion`\n",
        f"Pool global · warm user val {F['n_users']['val']} / test {F['n_users']['test']} · R-GCN đã train (seed {F['seeds']}), "
        "không train lại. Thiết kế + tiêu chí chốt trước: docs/methodology.md \"Trộn điểm Course-order + R-GCN\". "
        "λ = 0 đã kiểm trùng Course-order; R-GCN riêng khớp metrics.json (val + test).\n",
        "\n## Chọn λ trên VAL (test không dùng để chọn)\n", md_table(grid),
        "\n\n## So sánh (λ* cố định từ val)\n", md_table(ref),
        "\n\n## Tiêu chí: trộn(λ*) − Course-order, paired bootstrap theo user\n", md_table(crit),
        "\n\n" + " · ".join(f"{p}: CI>0 {a}/{n} seed, CI<0 {b}/{n}" for p, (a, b) in F["counts"].items()),
        f"\n\n**Kết luận theo tiêu chí chốt trước: {F['verdict']}.**\n",
        "\n## Mô tả: tỉ lệ cạnh GT test trúng top-10 theo vị trí (bảng A W05; mức CẠNH, R-GCN/trộn TB 5 seed)\n",
        md_table(F["breakdown"])])
    (ROOT / "artifacts" / "analysis_fusion.md").write_text(md + "\n", encoding="utf-8")
    print(md)
    return md


COLD_GNN = {"R-GCN": "rgcn_wd0_s{seed}", "R-GCN bỏ enrolled_in": "rgcn_noenroll_wd0_s{seed}",
            "LightGCN": "lightgcn_wd0_s{seed}"}
COLD_FIXED = {"Popularity": "popularity", "Course-order": "course_order", "Content-based": "content_based"}


def cold_users(sp, phase: str) -> torch.Tensor:
    """User có đáp án ở giai đoạn nhưng KHÔNG có lượt xem nào trong graph lịch sử (bị loại khỏi bảng chính)."""
    u = torch.unique(sp["targets"][phase][0])
    return u[~torch.isin(u, sp["warm"][phase])]


def cold_main(cfg, seeds):
    """Kiểm tra bổ sung A (methodology.md, chốt 2026-12-03): chấm model ĐÃ train trên user cold. Không train lại."""
    from src.eval.evaluate import evaluate_model
    from src.train.run import load_model

    sp = torch.load(ROOT / cfg["splits_dir"] / "split.pt", weights_only=False)
    gtrain = sp["graphs"]["train"]
    # kiểm nạp model đúng: R-GCN seed đầu trên warm test phải khớp metrics.json
    m, meta = load_gnn(run_dirs(COLD_GNN["R-GCN"], seeds[:1])[0], gtrain)
    _, s = evaluate_model(m, sp["graphs"]["test"], sp["targets"]["test"], sp["warm"]["test"], k_values=[10],
                          bootstrap_samples=10)
    assert abs(s["global"]["recall@10"] - meta["results"]["test"]["global"]["recall@10"]) < 1e-9
    print("  [ok] nạp model khớp metrics.json", flush=True)

    res = {}  # (model, phase) -> list[DataFrame per_user] (1 phần tử nếu model xác định)
    models = [(n, [load_model(p, cfg)]) for n, p in COLD_FIXED.items()]
    for n, m_ in models:
        m_[0].fit(gtrain)
    models += [(n, [load_gnn(d, gtrain)[0] for d in run_dirs(p, seeds)]) for n, p in COLD_GNN.items()]
    distinct = {}
    for name, ms in models:
        for phase in ("val", "test"):
            users = cold_users(sp, phase)
            frames = []
            for m_ in ms:
                pu, _ = evaluate_model(m_, sp["graphs"][phase], sp["targets"][phase], users, k_values=[10],
                                       scopes=["global", "enrolled_courses"], bootstrap_samples=10)
                frames.append(pu.set_index(["scope", "user"]))
            res[name, phase] = frames
            if name == "R-GCN" and phase == "test":  # user không có gì: mọi người nhận CÙNG danh sách?
                none = users[torch.from_numpy(~frames[0].loc["global", "has_enrollment"].reindex(users.tolist()).to_numpy(dtype=bool))]
                ms[0].prepare(sp["graphs"][phase])
                top = torch.topk(ms[0].score_batch(none), 10).indices
                distinct["R-GCN"] = len({tuple(t) for t in top.tolist()})
        print(f"  [ok] {name}", flush=True)

    groups = {"có đăng ký": True, "không có gì": False, "tất cả": None}
    rows = []
    for name, _ in models:
        row = {"model": name}
        for phase in ("test", "val"):
            for g, flag in groups.items():
                v = []
                for f in res[name, phase]:
                    d = f.loc["global"]
                    d = d if flag is None else d[d["has_enrollment"] == flag]
                    v.append(d["recall@10"].mean())
                row[f"{phase} · {g}"] = fmt(np.mean(v), np.std(v, ddof=1) if len(v) > 1 else None)
        f = [x.loc["enrolled_courses"] for x in res[name, "test"]]
        row["test · có đăng ký · pool khóa đăng ký"] = fmt(np.mean([d[d["has_enrollment"]]["recall@10"].mean() for d in f]))
        rows.append(row)
    table = pd.DataFrame(rows)

    crit = []
    for a, b in [("R-GCN", "Popularity"), ("R-GCN", "R-GCN bỏ enrolled_in"), ("R-GCN", "Course-order")]:
        row = {"so sánh (nhóm có đăng ký, R@10)": f"{a} − {b}"}
        ok = []
        for phase in ("val", "test"):
            pos = neg = 0
            diffs = []
            for i, s in enumerate(seeds):
                fa = res[a, phase][i].loc["global"]
                fb = res[b, phase][min(i, len(res[b, phase]) - 1)].loc["global"]
                fa = fa[fa["has_enrollment"]]
                d = (fa["recall@10"] - fb["recall@10"].reindex(fa.index)).to_numpy()
                bs = d[np.random.default_rng(BOOT_SEED + s).integers(0, len(d), size=(BOOT, len(d)))].mean(axis=1)
                lo, hi = np.percentile(bs, [2.5, 97.5])
                pos += lo > 0
                neg += hi < 0
                diffs.append(d.mean())
            row[f"{phase}: chênh TB"] = f"{np.mean(diffs):+.4f}"
            row[f"{phase}: seed CI>0 / CI<0"] = f"{pos}/{len(seeds)} · {neg}/{len(seeds)}"
            ok.append((pos, neg))
        row["kết luận (≥4/5 seed, val + test)"] = (
            f"{a} HƠN" if all(p >= 4 for p, _ in ok) else f"{a} KÉM" if all(n >= 4 for _, n in ok)
            else "không thấy khác biệt ổn định")
        crit.append(row)

    n = {p: (len(cold_users(sp, p)), int(res["Popularity", p][0].loc["global"]["has_enrollment"].sum()),
             int(torch.isin(sp["targets"][p][0], cold_users(sp, p)).sum())) for p in ("val", "test")}
    out = ["# Sinh viên mới (cold user) — tự sinh bởi `src/eval/analysis.py --cold`\n",
           "Thiết kế + tiêu chí chốt trước: docs/methodology.md \"Kiểm tra bổ sung (2026-12-03)\" A. Model ĐÃ train, không "
           f"train lại. GNN: TB ± std qua seed {seeds}. Pool global, R@10 TB theo user.\n",
           "\n".join(f"- {p}: {a} user cold ({e} có đăng ký trước mốc) · {c} cạnh đáp án" for p, (a, e, c) in n.items()),
           f"\n- R-GCN, nhóm không có gì (test, seed {seeds[0]}): {distinct['R-GCN']} danh sách top-10 KHÁC NHAU.\n",
           "\n## Recall@10 theo nhóm\n", md_table(table),
           "\n\n## Tiêu chí (paired bootstrap theo user, nhóm có đăng ký)\n", md_table(pd.DataFrame(crit))]
    md = "\n".join(out) + "\n"
    print(md)
    return md


def main():
    cfg = yaml.safe_load(open(ROOT / "configs/model_rgcn.yaml", encoding="utf-8"))
    seeds = [int(s) for s in cfg["seeds_for_report"]]
    if "--cold" in sys.argv:
        torch.set_num_threads(1)
        return cold_main(cfg, seeds)
    if "--gate0" in sys.argv:
        torch.set_num_threads(1)
        return gate0_main(cfg, seeds)
    if "--fusion" in sys.argv:
        torch.set_num_threads(1)
        return fusion_main(cfg, seeds)
    if "--ablation" in sys.argv:
        torch.set_num_threads(1)
        return ablation_main(cfg, seeds)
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
