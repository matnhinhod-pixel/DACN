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


def pool_z(s: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Chuẩn hóa z điểm theo từng user trên pool (độ lệch chuẩn tổng thể); ngoài pool = 0. Dùng chung trộn điểm + LTR."""
    m = mask.float()
    n = m.sum(1, keepdim=True).clamp(min=1)
    x = s.double()
    mu = (x * m).sum(1, keepdim=True) / n
    sd = ((((x - mu) * m) ** 2).sum(1, keepdim=True) / n).sqrt().clamp(min=1e-12)
    return ((x - mu) / sd) * m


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
        z = pool_z(s_rg, mask)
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


# Tầng 2 biết vị trí — xếp lại có học (methodology.md, thiết kế CHỐT 2026-12-11 trước khi có số)
LTR_N = 100                      # top-N mỗi nguồn ứng viên (cố định)
LTR_CS = [0.01, 0.1, 1.0, 10.0]  # tham số duy nhất được dò (trên val, out-of-fold)
LTR_FOLDS = 5
LTR_ALPHA_TC1 = 0.05 / 3         # Bonferroni cho lần thử thứ 3 cùng họ → CI 98,3%
LTR_F1 = ["same_course", "delta", "d_next", "d_2_5", "d_6_20", "d_gt20", "d_behind", "co_score"]
LTR_F2 = ["in_enrolled", "in_watched_course"]
LTR_F3 = ["log_pop"]
LTR_F4 = ["rgcn_z", "rgcn_logrank"]  # đặc trưng đồ thị — biến của TC2
LTR_FEATURES = LTR_F1 + LTR_F2 + LTR_F3 + LTR_F4


def stable_order(s: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Thứ tự video theo điểm giảm dần trong pool, sort ổn định (hòa → index nhỏ) — đúng evaluate.py."""
    return torch.sort(s.float().masked_fill(~mask, float("-inf")), dim=1, descending=True, stable=True).indices


def ltr_candidates(s_co: torch.Tensor, s_rg: torch.Tensor, mask: torch.Tensor, n: int = LTR_N) -> list[torch.Tensor]:
    """C_u = top-n Course-order ∪ top-n R-GCN (chỉ video trong pool), XẾP THEO THỨ TỰ Course-order
    → khi xác suất hòa, sort ổn định trả đúng thứ tự Course-order (như thiết kế)."""
    o_co, o_rg = stable_order(s_co, mask), stable_order(s_rg, mask)
    pos = torch.empty_like(o_co)
    pos.scatter_(1, o_co, torch.arange(o_co.shape[1]).expand_as(o_co).contiguous())
    out = []
    for i in range(len(mask)):
        c = torch.unique(torch.cat([o_co[i, :n], o_rg[i, :n]]))
        c = c[mask[i, c]]
        out.append(c[torch.argsort(pos[i, c])])
    return out


def ltr_features(co, g, users: torch.Tensor, s_co: torch.Tensor, s_rg: torch.Tensor, mask: torch.Tensor,
                 cand: list[torch.Tensor]) -> list[np.ndarray]:
    """Đặc trưng [|C_u|, len(LTR_FEATURES)] cho từng user, CHỈ từ graph lịch sử g (co đã prepare(g)).

    Video neo = video xem gần nhất + khóa Course-order chọn (co._user_course, co._user_last_rank) — cùng định nghĩa."""
    from src.graph.schema import ENROLLED_IN

    n_v = g[VIDEO].num_nodes
    in_course = (co._rank > 0).float()                                   # [C, N]
    w = g[WATCHED].edge_index
    log_pop = torch.log1p(torch.bincount(w[1], minlength=n_v).double())  # [N]
    row = {int(u): i for i, u in enumerate(users.tolist())}
    seen = torch.zeros(len(users), n_v)
    keep = torch.isin(w[0], users)
    seen[[row[int(u)] for u in w[0, keep].tolist()], w[1, keep]] = 1.0
    in_watched = ((seen @ in_course.T > 0).float() @ in_course) > 0      # [B, N] video thuộc khóa đã xem
    enr = torch.zeros(len(users), in_course.shape[0])
    e = g[ENROLLED_IN].edge_index
    keep = torch.isin(e[0], users)
    enr[[row[int(u)] for u in e[0, keep].tolist()], e[1, keep]] = 1.0
    in_enrolled = (enr @ in_course) > 0                                  # [B, N]

    z = pool_z(s_rg, mask)
    o_rg = stable_order(s_rg, mask)
    rg_rank = torch.empty_like(o_rg)
    rg_rank.scatter_(1, o_rg, torch.arange(1, o_rg.shape[1] + 1).expand_as(o_rg).contiguous())

    out = []
    for i, u in enumerate(users.tolist()):
        c = cand[i]
        k = len(c)
        cu = int(co._user_course[u])
        if cu >= 0:
            r = co._rank[cu, c].double()
            same = r > 0
            delta = torch.where(same, r - float(co._user_last_rank[u]), torch.zeros_like(r))
        else:
            same = torch.zeros(k, dtype=torch.bool)
            delta = torch.zeros(k, dtype=torch.double)
        f = torch.stack([
            same.double(), delta,
            (same & (delta == 1)).double(), (same & (delta >= 2) & (delta <= 5)).double(),
            (same & (delta >= 6) & (delta <= 20)).double(), (same & (delta > 20)).double(),
            (same & (delta <= 0)).double(), s_co[i, c].double(),
            in_enrolled[i, c].double(), in_watched[i, c].double(),
            log_pop[c],
            z[i, c], torch.log(rg_rank[i, c].double()),
        ], dim=1)
        out.append(f.numpy())
    return out


def ltr_topk(probs: list[np.ndarray], cand: list[torch.Tensor], k: int = K) -> list[list[int]]:
    """Top-k trong C_u theo xác suất giảm dần; hòa → thứ tự trong C_u (= thứ tự Course-order)."""
    return [c[torch.from_numpy(np.argsort(-p, kind="stable")[:k])].tolist() for p, c in zip(probs, cand)]


def ltr_model(C: float):
    import warnings

    from scipy.optimize import OptimizeWarning
    from sklearn.linear_model import LogisticRegression

    # scikit-learn 1.6 + SciPy mới: cảnh báo vô hại "Unknown solver options: iprint" (lbfgs vẫn hội tụ, đã kiểm n_iter)
    warnings.filterwarnings("ignore", message="Unknown solver options: iprint", category=OptimizeWarning)
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))


def ltr_labels(cand: list[torch.Tensor], users: torch.Tensor, gt: dict) -> list[np.ndarray]:
    return [np.isin(c.numpy(), list(gt[u])).astype(int) for c, u in zip(cand, users.tolist())]


def ltr_recalls(lists, users, gt) -> np.ndarray:
    from src.eval.metrics import recall_at_k

    return np.array([recall_at_k(r, gt[u], K) for u, r in zip(users.tolist(), lists)])


def ltr_cv(X: list[np.ndarray], y: list[np.ndarray], cand, users, gt, cols: list[int], seed: int) -> dict:
    """Chọn C trên VAL: 5 phần chia theo SINH VIÊN (hoán vị theo seed), R@10 out-of-fold; hòa → C nhỏ hơn."""
    fold = np.random.default_rng(seed).permutation(len(users)) % LTR_FOLDS
    oof = {}
    for C in LTR_CS:
        probs = [None] * len(users)
        for f in range(LTR_FOLDS):
            tr = np.flatnonzero(fold != f)
            m = ltr_model(C).fit(np.vstack([X[i][:, cols] for i in tr]), np.concatenate([y[i] for i in tr]))
            for i in np.flatnonzero(fold == f):
                probs[i] = m.predict_proba(X[i][:, cols])[:, 1]
        oof[C] = ltr_recalls(ltr_topk(probs, cand), users, gt)
    best = LTR_CS[0]
    for C in LTR_CS[1:]:
        if oof[C].mean() > oof[best].mean():
            best = C
    return {"C": best, "cv": {C: float(r.mean()) for C, r in oof.items()}, "oof": oof[best]}


def ltr_seed_ci(diff: np.ndarray, seed: int, alpha: float) -> tuple[float, float]:
    bs = diff[np.random.default_rng(BOOT_SEED + seed).integers(0, len(diff), size=(BOOT, len(diff)))].mean(axis=1)
    lo, hi = np.percentile(bs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def ltr_compute(cfg, seeds, test: bool = False) -> dict:
    """Xếp lại có học (methodology.md "Tầng 2 biết vị trí", chốt 2026-12-11). Học + chọn C trên VAL (out-of-fold);
    test=True → fit toàn val với C đã chọn, chấm test MỘT lần. Không train lại GNN."""
    sp = torch.load(ROOT / cfg["splits_dir"] / "split.pt", weights_only=False)
    gtrain = sp["graphs"]["train"]
    ref_co = json.loads((ROOT / "artifacts/course_order/metrics.json").read_text())["results"]
    models = [load_gnn(d, gtrain) for d in run_dirs(RUNS["R-GCN"], seeds)]
    full_cols = list(range(len(LTR_FEATURES)))
    no4_cols = [LTR_FEATURES.index(f) for f in LTR_FEATURES if f not in LTR_F4]
    variants = {"đầy đủ": full_cols, "bỏ F4 (R-GCN)": no4_cols}

    def phase_data(phase):
        g = sp["graphs"][phase]
        users = sp["warm"][phase].long().sort().values
        t = sp["targets"][phase]
        keep = torch.isin(t[0], users)
        gt = {u: set() for u in users.tolist()}
        for u, v in zip(t[0, keep].tolist(), t[1, keep].tolist()):
            gt[u].add(v)
        mask = CandidatePools(g).pool_mask(users, "global")
        co = CourseOrderRecommender()
        co.fit(gtrain)
        co.prepare(g)
        s_co = co.score_batch(users)
        r_co = ltr_recalls(fuse_topk(s_co, torch.zeros_like(s_co), mask, 0), users, gt)
        assert abs(r_co.mean() - ref_co[phase]["global"]["recall@10"]) < 1e-9, f"Course-order ≠ metrics.json ({phase})"
        return g, users, gt, mask, co, s_co, r_co

    phases = ["val", "test"] if test else ["val"]
    D = {ph: phase_data(ph) for ph in phases}
    out = {"seeds": list(seeds), "test": test, "co": {ph: float(D[ph][6].mean()) for ph in phases},
           "n_users": {ph: len(D[ph][1]) for ph in phases}, "per_seed": []}
    for m, meta in models:
        seed = int(meta.get("seed", 0))
        row = {"seed": seed}
        feats = {}
        for ph in phases:
            g, users, gt, mask, co, s_co, r_co = D[ph]
            m.prepare(g)
            with torch.no_grad():
                s_rg = m.score_batch(users).float()
            r_rg = ltr_recalls(fuse_topk(s_co, s_rg, mask, None), users, gt)
            assert abs(r_rg.mean() - meta["results"][ph]["global"]["recall@10"]) < 1e-9, f"{seed}: R-GCN ≠ metrics.json"
            cand = ltr_candidates(s_co, s_rg, mask)
            X = ltr_features(co, g, users, s_co, s_rg, mask, cand)
            y = ltr_labels(cand, users, gt)
            ceil = np.array([min(len(gt[u] & set(c.tolist())), K) / len(gt[u]) for u, c in zip(users.tolist(), cand)])
            feats[ph] = (users, gt, cand, X, y, r_co)
            if ph == "test":
                row["test_top_rg"] = fuse_topk(s_co, s_rg, mask, None)
            row[f"{ph}_rgcn"] = float(r_rg.mean())
            row[f"{ph}_ceiling"] = float(ceil.mean())
            row[f"{ph}_ncand"] = float(np.mean([len(c) for c in cand]))
        users, gt, cand, X, y, r_co = feats["val"]
        rec = {}
        for name, cols in variants.items():
            cv = ltr_cv(X, y, cand, users, gt, cols, seed)
            row[f"C {name}"], row[f"cv {name}"] = cv["C"], cv["cv"]
            rec["val", name] = cv["oof"]
            if test:
                fitted = ltr_model(cv["C"]).fit(np.vstack([x[:, cols] for x in X]), np.concatenate(y))
                tu, tgt, tcand, tX, _, _ = feats["test"]
                probs = [fitted.predict_proba(x[:, cols])[:, 1] for x in tX]
                rec["test", name] = ltr_recalls(ltr_topk(probs, tcand), tu, tgt)
                row[f"test_top {name}"] = ltr_topk(probs, tcand)
                if name == "đầy đủ":
                    row["coef"] = dict(zip(LTR_FEATURES, fitted[-1].coef_[0].tolist()))
        for ph in phases:
            r_co = feats[ph][5]
            full, no4 = rec[ph, "đầy đủ"], rec[ph, "bỏ F4 (R-GCN)"]
            row[f"{ph}_ltr"], row[f"{ph}_no4"] = float(full.mean()), float(no4.mean())
            row[f"{ph}_tc1"] = (float((full - r_co).mean()), *ltr_seed_ci(full - r_co, seed, LTR_ALPHA_TC1))
            row[f"{ph}_tc2"] = (float((full - no4).mean()), *ltr_seed_ci(full - no4, seed, 0.05))
        out["per_seed"].append(row)
        print(f"  [ok] seed {seed}: khớp metrics.json; C đầy đủ={row['C đầy đủ']} · bỏ F4={row['C bỏ F4 (R-GCN)']}",
              flush=True)
    for tc in ("tc1", "tc2"):
        out[tc] = {ph: (sum(r[f"{ph}_{tc}"][1] > 0 for r in out["per_seed"]),
                        sum(r[f"{ph}_{tc}"][2] < 0 for r in out["per_seed"])) for ph in phases}
    if test:  # mô tả: tỉ lệ cạnh GT test trúng top-10 theo nhóm vị trí (bảng A W05), GNN/xếp lại TB 5 seed
        gtdf, _ = gt_features(sp)
        tu = D["test"][1]
        pos_of = {int(u): j for j, u in enumerate(tu.tolist())}
        ui, vi = gtdf["user"].map(pos_of).to_numpy(), gtdf["video"].to_numpy()

        def edge_hits(lists):
            sets = [set(x) for x in lists]
            return np.array([v in sets[u] for u, v in zip(ui, vi)], dtype=float)

        g, users, gt, mask, co, s_co, _ = D["test"]
        P = out["per_seed"]
        hits = {"Course-order": edge_hits(fuse_topk(s_co, torch.zeros_like(s_co), mask, 0)),
                "R-GCN": np.mean([edge_hits(r.pop("test_top_rg")) for r in P], axis=0)}
        for name in variants:
            hits[f"xếp lại {name}"] = np.mean([edge_hits(r.pop(f"test_top {name}")) for r in P], axis=0)
        out["breakdown"] = breakdown(gtdf, hits, "A_vi_tri")
    return out


def ltr_verdict(counts: dict) -> str:
    """Kết luận TC1/TC2 từ {giai đoạn: (số seed CI>0, số seed CI<0)} — luật ≥ 4/5 seed ở cả val và test."""
    return ("ĐẠT" if all(a >= 4 for a, _ in counts.values())
            else "KÉM (CI<0 ≥ 4/5 seed ở cả val và test)" if all(b >= 4 for _, b in counts.values())
            else "KHÔNG ĐẠT — không thấy khác biệt ổn định")


def ltr_main(cfg, seeds):
    """Ghi artifacts/analysis_ltr.md: chọn C trên val (out-of-fold) + chấm test MỘT lần theo thiết kế chốt."""
    L = ltr_compute(cfg, seeds, test=True)
    P, n = L["per_seed"], len(L["seeds"])

    def ms(key):
        v = [r[key] for r in P]
        return fmt(float(np.mean(v)), float(np.std(v, ddof=1)))

    def verdict(tc):
        return ltr_verdict(L[tc])

    comp = pd.DataFrame([
        {"phương pháp": "Course-order", "val R@10": f"{L['co']['val']:.4f}", "test R@10": f"{L['co']['test']:.4f}"},
        {"phương pháp": "R-GCN riêng", "val R@10": ms("val_rgcn"), "test R@10": ms("test_rgcn")},
        {"phương pháp": "xếp lại đầy đủ", "val R@10": ms("val_ltr") + " (out-of-fold)", "test R@10": ms("test_ltr")},
        {"phương pháp": "xếp lại bỏ F4 (R-GCN)", "val R@10": ms("val_no4") + " (out-of-fold)", "test R@10": ms("test_no4")},
        {"phương pháp": "trần: Recall trong tập ứng viên (mô tả)", "val R@10": ms("val_ceiling"), "test R@10": ms("test_ceiling")}])
    cs = pd.DataFrame([{"seed": r["seed"], "số ứng viên TB val/test": f"{r['val_ncand']:.0f} / {r['test_ncand']:.0f}",
                        "C đầy đủ": r["C đầy đủ"], "C bỏ F4": r["C bỏ F4 (R-GCN)"],
                        "CV đầy đủ (C: R@10)": " · ".join(f"{c}: {v:.4f}" for c, v in r["cv đầy đủ"].items()),
                        "CV bỏ F4 (C: R@10)": " · ".join(f"{c}: {v:.4f}" for c, v in r["cv bỏ F4 (R-GCN)"].items())}
                       for r in P])

    def crit(tc, ci):
        return pd.DataFrame([{"giai đoạn": ph, "seed": r["seed"], "chênh": f"{r[f'{ph}_{tc}'][0]:+.4f}",
                              ci: f"[{r[f'{ph}_{tc}'][1]:+.4f}; {r[f'{ph}_{tc}'][2]:+.4f}]"}
                             for ph in ("val", "test") for r in P])

    def counts(tc):
        return " · ".join(f"{p}: CI>0 {a}/{n} seed, CI<0 {b}/{n}" for p, (a, b) in L[tc].items())

    coef = pd.DataFrame([{"đặc trưng": f, "nhóm": next(g for g, fs in (("F1", LTR_F1), ("F2", LTR_F2), ("F3", LTR_F3),
                                                                      ("F4", LTR_F4)) if f in fs),
                          "hệ số (đã chuẩn hóa, TB ± std 5 seed)": fmt(float(np.mean([r["coef"][f] for r in P])),
                                                                      float(np.std([r["coef"][f] for r in P], ddof=1)))}
                         for f in LTR_FEATURES])
    md = "\n".join([
        "# Tầng 2 biết vị trí — xếp lại có học — tự sinh bởi `src/eval/analysis.py --ltr`\n",
        f"Pool global · warm user val {L['n_users']['val']} / test {L['n_users']['test']} · R-GCN đã train (seed {L['seeds']}), "
        "không train lại. Thiết kế + tiêu chí chốt trước: docs/methodology.md \"Tầng 2 biết vị trí\". Course-order và R-GCN "
        "riêng tính lại khớp metrics.json (val + test). C chọn trên VAL (5 phần theo sinh viên, out-of-fold); fit toàn val "
        "→ chấm test MỘT lần. Lần thử thứ 3 trong họ \"kết hợp Course-order với R-GCN\" (cổng 0, trộn điểm, xếp lại) → TC1 "
        "dùng CI 98,3%.\n",
        "\n## So sánh\n", md_table(comp),
        "\n\n## C được chọn theo seed (val, out-of-fold)\n", md_table(cs),
        "\n\n## TC1: xếp lại đầy đủ − Course-order (paired bootstrap theo user, CI 98,3%)\n", md_table(crit("tc1", "CI98,3")),
        "\n\n" + counts("tc1"), f"\n\n**TC1: {verdict('tc1')}.**\n",
        "\n## TC2: xếp lại đầy đủ − bỏ F4 (CI 95%)\n", md_table(crit("tc2", "CI95")),
        "\n\n" + counts("tc2"), f"\n\n**TC2: {verdict('tc2')}.**\n",
        "\n## Mô tả: hệ số logistic (fit toàn val, đặc trưng đã chuẩn hóa)\n", md_table(coef),
        "\n\n## Mô tả: tỉ lệ cạnh GT test trúng top-10 theo vị trí (bảng A W05; mức CẠNH, R-GCN/xếp lại TB 5 seed)\n",
        md_table(L["breakdown"])])
    (ROOT / "artifacts" / "analysis_ltr.md").write_text(md + "\n", encoding="utf-8")
    print(md)
    return md


# Bài đã bỏ qua (methodology.md, thiết kế CHỐT 2026-12-11 trước khi có số)
SKIP_K = 3


def skipped_candidates(co, g, users: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """S_u = video thuộc khóa neo của Course-order, chapter_rank < vị trí neo, chưa xem trong graph lịch sử g
    (co đã prepare(g)). Trả (video, khoảng cách tới neo) theo video index tăng dần; rỗng nếu không có khóa neo."""
    w = g[WATCHED].edge_index
    keep = torch.isin(w[0], users)
    seen: dict[int, list[int]] = {}
    for u, v in zip(w[0, keep].tolist(), w[1, keep].tolist()):
        seen.setdefault(u, []).append(v)
    empty = torch.empty(0, dtype=torch.long)
    out = []
    for u in users.tolist():
        c, r = co.anchor(u)
        if c < 0:
            out.append((empty, empty))
            continue
        rk = co._rank[c]
        v = torch.nonzero((rk > 0) & (rk < r)).flatten()
        v = v[~torch.isin(v, torch.tensor(seen.get(u, []), dtype=torch.long))]
        out.append((v, (r - rk[v]).long()))
    return out


def skipped_order(score: np.ndarray, gap: np.ndarray, vids: np.ndarray) -> np.ndarray:
    """Xếp S_u: điểm giảm dần → khoảng cách tới neo nhỏ hơn → video index nhỏ hơn (phá hòa chung, xác định)."""
    return vids[np.lexsort((vids, gap, -np.asarray(score, dtype=np.float64)))]


def skipped_random(n: int, n_lab: int, k: int = SKIP_K) -> tuple[float, float]:
    """Kỳ vọng giải tích của xếp ngẫu nhiên: (Hit@k, Recall@k) với n ứng viên, n_lab nhãn."""
    from math import comb

    return 1 - comb(n - n_lab, k) / comb(n, k) if n >= k else 1.0, min(k, n) / n


def skipped_compute(cfg, seeds) -> dict:
    """R-GCN vs luật trong tập bài đã bỏ qua S_u (val + test). Không train lại GNN."""
    from src.eval.metrics import hit_rate_at_k, recall_at_k

    sp = torch.load(ROOT / cfg["splits_dir"] / "split.pt", weights_only=False)
    gtrain = sp["graphs"]["train"]
    models = [load_gnn(d, gtrain) for d in run_dirs(RUNS["R-GCN"], seeds)]
    out = {"seeds": list(seeds), "cover": {}, "methods": {}, "per_seed": [], "big": {}}

    def scores(order, labs):
        return (np.array([hit_rate_at_k(o, lab, SKIP_K) for o, lab in zip(order, labs)]),
                np.array([recall_at_k(o, lab, SKIP_K) for o, lab in zip(order, labs)]))

    rg_hits = {}
    for ph in ("val", "test"):
        g = sp["graphs"][ph]
        users = sp["warm"][ph].long().sort().values
        t = sp["targets"][ph]
        gt: dict[int, set] = {u: set() for u in users.tolist()}
        keep = torch.isin(t[0], users)
        for u, v in zip(t[0, keep].tolist(), t[1, keep].tolist()):
            gt[u].add(v)
        co = CourseOrderRecommender()
        co.fit(gtrain)
        co.prepare(g)
        cand = skipped_candidates(co, g, users)
        ul = users.tolist()
        rows = [i for i, (v, _) in enumerate(cand) if len(v) and gt[ul[i]] & set(v.tolist())]
        labs = [gt[ul[i]] & set(cand[i][0].tolist()) for i in rows]
        V = [cand[i][0].numpy() for i in rows]
        G = [cand[i][1].numpy() for i in rows]
        big = np.array([len(v) > SKIP_K for v in V])
        out["cover"][ph] = {"warm": len(ul), "no_anchor": sum(int(co._user_course[u]) < 0 for u in ul),
                            "has_cand": sum(len(v) > 0 for v, _ in cand), "has_label": len(rows),
                            "big": int(big.sum()), "n_cand_median": float(np.median([len(v) for v in V])),
                            "n_label_median": float(np.median([len(lab) for lab in labs]))}
        pop = torch.bincount(g[WATCHED].edge_index[1], minlength=g[VIDEO].num_nodes).numpy()
        near = scores([skipped_order(-gp, gp, v) for v, gp in zip(V, G)], labs)
        popr = scores([skipped_order(pop[v], gp, v) for v, gp in zip(V, G)], labs)
        rnd = np.array([skipped_random(len(v), len(lab)) for v, lab in zip(V, labs)])
        out["methods"][ph] = {"Gần neo nhất (lùi)": near, "Popularity": popr, "Ngẫu nhiên (kỳ vọng)": (rnd[:, 0], rnd[:, 1])}
        out["big"][ph] = big

        mask = CandidatePools(g).pool_mask(users, "global")
        s_co = co.score_batch(users)
        for j, (m, meta) in enumerate(models):
            m.prepare(g)
            with torch.no_grad():
                s_rg = m.score_batch(users).float()
            r10 = ltr_recalls(fuse_topk(s_co, s_rg, mask, None), users, gt)
            assert abs(r10.mean() - meta["results"][ph]["global"]["recall@10"]) < 1e-9, "R-GCN ≠ metrics.json"
            sr = s_rg.numpy()
            rg_hits[ph, j] = scores([skipped_order(sr[i, v], gp, v) for i, v, gp in zip(rows, V, G)], labs)
        print(f"  [ok] {ph}: {len(rows)} sinh viên có nhãn; R-GCN khớp metrics.json", flush=True)

    for j, (_, meta) in enumerate(models):
        seed = int(meta.get("seed", 0))
        row = {"seed": seed}
        for ph in ("val", "test"):
            h, r = rg_hits[ph, j]
            near_h = out["methods"][ph]["Gần neo nhất (lùi)"][0]
            pop_h = out["methods"][ph]["Popularity"][0]
            row[f"{ph}_hit"], row[f"{ph}_rec"] = float(h.mean()), float(r.mean())
            row[f"{ph}_big"] = float(h[out["big"][ph]].mean())
            row[f"{ph}_main"] = (float((h - near_h).mean()), *ltr_seed_ci(h - near_h, seed, 0.05))
            row[f"{ph}_pop"] = (float((h - pop_h).mean()), *ltr_seed_ci(h - pop_h, seed, 0.05))
        out["per_seed"].append(row)
    for key in ("main", "pop"):
        out[key] = {ph: (sum(r[f"{ph}_{key}"][1] > 0 for r in out["per_seed"]),
                         sum(r[f"{ph}_{key}"][2] < 0 for r in out["per_seed"])) for ph in ("val", "test")}
    c = out["main"]
    out["verdict"] = ("ĐẠT — R-GCN đoán lượt quay lại tốt hơn luật gần neo nhất" if all(a >= 4 for a, _ in c.values())
                      else "luật gần neo nhất tốt hơn" if all(b >= 4 for _, b in c.values())
                      else "không thấy khác biệt ổn định → khuyến nghị dùng luật gần neo nhất")
    return out


def skipped_main(cfg, seeds):
    S = skipped_compute(cfg, seeds)
    P, n = S["per_seed"], len(S["seeds"])
    cov = pd.DataFrame([{"giai đoạn": ph, "warm user": c["warm"], "thiếu khóa neo": c["no_anchor"],
                         "có ứng viên": c["has_cand"], "có ≥ 1 nhãn": c["has_label"],
                         "tỉ lệ có nhãn / có ứng viên": f"{c['has_label'] / c['has_cand']:.3f}",
                         "số ứng viên median (nhóm có nhãn)": f"{c['n_cand_median']:.0f}",
                         "số nhãn median": f"{c['n_label_median']:.0f}", f"số SV có > {SKIP_K} ứng viên": c["big"]}
                        for ph, c in S["cover"].items()])

    def ms(key):
        v = [r[key] for r in P]
        return fmt(float(np.mean(v)), float(np.std(v, ddof=1)))

    res = []
    for name in S["methods"]["val"]:
        d = {"phương pháp": name}
        for ph in ("val", "test"):
            h, r = S["methods"][ph][name]
            d[f"{ph} Hit@3"], d[f"{ph} Recall@3"] = f"{h.mean():.4f}", f"{r.mean():.4f}"
            d[f"{ph} Hit@3 (> 3 ứng viên)"] = f"{h[S['big'][ph]].mean():.4f}"
        res.append(d)
    d = {"phương pháp": "R-GCN (TB ± std 5 seed)"}
    for ph in ("val", "test"):
        d[f"{ph} Hit@3"], d[f"{ph} Recall@3"], d[f"{ph} Hit@3 (> 3 ứng viên)"] = ms(f"{ph}_hit"), ms(f"{ph}_rec"), ms(f"{ph}_big")
    res.append(d)

    def crit(key):
        return pd.DataFrame([{"giai đoạn": ph, "seed": r["seed"], "chênh Hit@3": f"{r[f'{ph}_{key}'][0]:+.4f}",
                              "CI95": f"[{r[f'{ph}_{key}'][1]:+.4f}; {r[f'{ph}_{key}'][2]:+.4f}]"}
                             for ph in ("val", "test") for r in P])

    def counts(key):
        return " · ".join(f"{p}: CI>0 {a}/{n} seed, CI<0 {b}/{n}" for p, (a, b) in S[key].items())

    md = "\n".join([
        "# Bài đã bỏ qua — R-GCN vs luật — tự sinh bởi `src/eval/analysis.py --skipped`\n",
        f"Warm user như L1 · R-GCN đã train (seed {S['seeds']}), không train lại; R@10 toàn cục khớp metrics.json. "
        "S_u = video cùng khóa neo Course-order, trước vị trí neo, chưa xem; lọc S_u TRƯỚC rồi xếp hạng. Nhãn = S_u ∩ "
        "lượt xem sau mốc. Chấm trên sinh viên có ≥ 1 nhãn (cùng nhóm cho mọi phương pháp). Thiết kế + tiêu chí chốt "
        "trước: docs/methodology.md \"Bài đã bỏ qua\". **Phân tích bổ sung trên test L1 đã dùng** (test không còn mù). "
        "Chỉ đo \"sẽ quay lại\", không đo \"đáng quay lại\".\n",
        "\n## Độ phủ\n", md_table(cov),
        "\n\n## Kết quả (Hit@3 chính; Recall@3 và cột \"> 3 ứng viên\" chỉ mô tả)\n", md_table(pd.DataFrame(res)),
        "\n\n## Tiêu chí: R-GCN − Gần neo nhất (lùi), Hit@3, paired bootstrap theo sinh viên, CI 95%\n",
        md_table(crit("main")), "\n\n" + counts("main"), f"\n\n**Kết luận theo tiêu chí chốt trước: {S['verdict']}.**\n",
        "\n## Mô tả (không kết luận): R-GCN − Popularity, Hit@3, CI 95%\n", md_table(crit("pop")),
        "\n\n" + counts("pop")])
    (ROOT / "artifacts" / "analysis_skipped.md").write_text(md + "\n", encoding="utf-8")
    print(md)
    return md


# Ngoài 10 bài kế tiếp (methodology.md, thiết kế CHỐT 2026-12-18 trước khi có số)
BEYOND_MAIN = "Course-order tiếp tục"


def beyond_compute(cfg, seeds) -> dict:
    """Danh sách THỨ HAI: mỗi phương pháp xếp hạng pool trừ top-10 Course-order; chấm trên GT' = GT trừ top-10 đó.
    Model đã train, KHÔNG train lại. Trước khi loại: kiểm top-10 trên pool đầy đủ khớp metrics.json."""
    from src.eval.metrics import recall_at_k
    from src.eval.report import SAS
    from src.models.content_based import ContentBasedRecommender
    from src.models.popularity import PopularityRecommender
    from src.models.sasrec import SASRecRecommender

    sp = torch.load(ROOT / cfg["splits_dir"] / "split.pt", weights_only=False)
    gtrain = sp["graphs"]["train"]

    def ref(run):
        return json.loads((ROOT / "artifacts" / run / "metrics.json").read_text())

    co = CourseOrderRecommender()
    co.fit(gtrain)
    fixed = {"Popularity": (PopularityRecommender(), ref("popularity")),
             "Content-based": (ContentBasedRecommender(), ref("content_based"))}
    for m, _ in fixed.values():
        m.fit(gtrain)
    learned = {"R-GCN": [load_gnn(d, gtrain) for d in run_dirs(RUNS["R-GCN"], seeds)], "SASRec": []}
    for d in run_dirs(SAS, seeds):
        meta = ref(d.name)
        m = SASRecRecommender(meta["model_config"])
        m.build(gtrain)
        m.encoder.load_state_dict(torch.load(d / "model.pt", weights_only=True))
        learned["SASRec"].append((m, meta))

    rec, n_users, n_gt, edge_hits = {}, {}, {}, {}
    for phase in ("val", "test"):
        g = sp["graphs"][phase]
        users = sp["warm"][phase].long().sort().values
        t = sp["targets"][phase]
        keep = torch.isin(t[0], users)
        gt = {u: set() for u in users.tolist()}
        for u, v in zip(t[0, keep].tolist(), t[1, keep].tolist()):
            gt[u].add(v)
        mask = CandidatePools(g).pool_mask(users, "global")
        ul = users.tolist()

        def full_check(s, meta, name):
            top = stable_order(s, mask)[:, :K].tolist()
            r = np.mean([recall_at_k(x, gt[u], K) for u, x in zip(ul, top)])
            assert abs(r - meta["results"][phase]["global"]["recall@10"]) < 1e-9, f"{name} ({phase}) ≠ metrics.json"

        co.prepare(g)
        s_co = co.score_batch(users)
        full_check(s_co, ref("course_order"), "Course-order")
        n_top = stable_order(s_co, mask)[:, :K]
        assert bool(torch.gather(mask, 1, n_top).all()), "top-10 Course-order có video ngoài pool"
        mask2 = mask.clone()
        mask2.scatter_(1, n_top, False)
        gtp = {u: gt[u] - set(n_top[j].tolist()) for j, u in enumerate(ul)}
        rows = [j for j, u in enumerate(ul) if gtp[u]]
        n_users[phase] = (len(rows), len(ul))
        n_gt[phase] = (sum(len(gtp[ul[j]]) for j in rows), sum(len(x) for x in gt.values()))

        def second(s):
            top = stable_order(s, mask2)[:, :K].tolist()
            return np.array([recall_at_k(top[j], gtp[ul[j]], K) for j in rows]), top

        tops = {}
        rec[phase, BEYOND_MAIN], tops[BEYOND_MAIN] = second(s_co)
        for name, (m, meta) in fixed.items():
            m.prepare(g)
            s = m.score_batch(users)
            full_check(s, meta, name)
            rec[phase, name], tops[name] = second(s)
        for name, runs in learned.items():
            tops[name] = []
            for i, (m, meta) in enumerate(runs):
                m.prepare(g)
                with torch.no_grad():
                    s = m.score_batch(users).float()
                full_check(s, meta, f"{name} seed {meta.get('seed')}")
                rec[phase, name, i], top = second(s)
                tops[name].append(top)
        print(f"  [ok] {phase}: top-10 trên pool đầy đủ khớp metrics.json (mọi phương pháp, mọi seed)", flush=True)

        if phase == "test":  # mô tả mức cạnh theo nhóm vị trí, chỉ cạnh GT'
            gtdf, _ = gt_features(sp)
            pos_of = {u: j for j, u in enumerate(ul)}
            j_of = gtdf["user"].map(pos_of).to_numpy()
            drop = np.array([v in set(n_top[j].tolist()) for j, v in zip(j_of, gtdf["video"].to_numpy())])
            gtdf = gtdf[~drop].reset_index(drop=True)
            j_of, vi = gtdf["user"].map(pos_of).to_numpy(), gtdf["video"].to_numpy()

            def eh(top):
                sets = [set(x) for x in top]
                return np.array([v in sets[j] for j, v in zip(j_of, vi)], dtype=float)

            hits = {name: eh(tops[name]) for name in (BEYOND_MAIN, *fixed)}
            for name in learned:
                hits[name] = np.mean([eh(x) for x in tops[name]], axis=0)
            edge_hits = breakdown(gtdf, hits, "A_vi_tri")

    def crit(base):
        per, counts = [], {}
        for phase in ("val", "test"):
            pos = neg = 0
            for i, (_, meta) in enumerate(learned["R-GCN"]):
                s = int(meta.get("seed", 0))
                diff = rec[phase, "R-GCN", i] - rec[phase, base]
                bs = diff[np.random.default_rng(BOOT_SEED + s).integers(0, len(diff), size=(BOOT, len(diff)))].mean(1)
                lo, hi = np.percentile(bs, [2.5, 97.5])
                pos += lo > 0
                neg += hi < 0
                per.append({"so với": base, "giai đoạn": phase, "seed": s, "chênh": f"{diff.mean():+.4f}",
                            "CI95": f"[{lo:+.4f}; {hi:+.4f}]"})
            counts[phase] = (int(pos), int(neg))
        verdict = ("ĐẠT (R-GCN HƠN)" if all(p >= 4 for p, _ in counts.values())
                   else "KÉM" if all(q >= 4 for _, q in counts.values()) else "không thấy khác biệt ổn định")
        return per, counts, verdict

    tcs = {"TC1": crit(BEYOND_MAIN), "TC2": crit("Popularity")}
    summary = {}
    for phase in ("val", "test"):
        for name in (BEYOND_MAIN, *fixed):
            summary[phase, name] = (float(rec[phase, name].mean()), None)
        for name, runs in learned.items():
            v = [rec[phase, name, i].mean() for i in range(len(runs))]
            summary[phase, name] = (float(np.mean(v)), float(np.std(v, ddof=1)))
    return {"seeds": list(seeds), "n_users": n_users, "n_gt": n_gt, "summary": summary, "tcs": tcs,
            "methods": [BEYOND_MAIN, *fixed, *learned], "breakdown": edge_hits}


def beyond_main(cfg, seeds):
    B = beyond_compute(cfg, seeds)
    summ = pd.DataFrame([{"phương pháp": name,
                          **{f"{p} Recall'@10": fmt(*B["summary"][p, name]) for p in ("val", "test")}}
                         for name in B["methods"]])
    crit = pd.DataFrame([{"tiêu chí": f"{tc} R-GCN − {B['tcs'][tc][0][0]['so với']}",
                          **{f"{p}: CI>0 · CI<0": f"{a}/{len(B['seeds'])} · {b}/{len(B['seeds'])}"
                             for p, (a, b) in c.items()}, "kết luận": v}
                         for tc, (_, c, v) in B["tcs"].items()])
    per = pd.DataFrame([r for tc in B["tcs"].values() for r in tc[0]])
    nu, ng = B["n_users"], B["n_gt"]
    md = "\n".join([
        "# Ngoài 10 bài kế tiếp — tự sinh bởi `src/eval/analysis.py --beyond`\n",
        "Thiết kế + tiêu chí chốt trước: docs/methodology.md \"Ngoài 10 bài kế tiếp\". Danh sách THỨ HAI: mỗi phương pháp "
        "xếp hạng pool global trừ top-10 Course-order; Recall'@10 chấm trên GT' = GT trừ top-10 đó. Model đã train, không "
        f"train lại; top-10 trên pool đầy đủ đã kiểm khớp metrics.json. R-GCN/SASRec: TB ± std seed {B['seeds']}.\n",
        " · ".join(f"{p}: {nu[p][0]}/{nu[p][1]} user có GT', {ng[p][0]}/{ng[p][1]} cạnh GT nằm ngoài top-10 Course-order"
                   for p in ("val", "test")) + "\n",
        "## 1. Kết quả\n", md_table(summ), "\n", md_table(crit), "\n",
        "## 2. Từng seed (paired bootstrap theo user, CI 95%)\n", md_table(per), "\n",
        "## 3. Mô tả: tỉ lệ cạnh GT' test trúng danh sách thứ hai theo vị trí (mức cạnh)\n", md_table(B["breakdown"]), ""])
    (ROOT / "artifacts" / "analysis_beyond.md").write_text(md + "\n", encoding="utf-8")
    print(md)
    return md


# Video mới không cần train lại (methodology.md, thiết kế CHỐT 2026-12-18 trước khi có số)
NEW_MARGIN = 0.005  # lề non-inferiority của TC1
NEW_WAYS = ["đã học", "khởi tạo từ khóa", "khởi tạo ngẫu nhiên"]


def newvideo_compute(cfg, seeds) -> dict:
    from src.eval.metrics import recall_at_k
    from src.models.rgcn import init_new_videos

    sp = torch.load(ROOT / cfg["splits_dir"] / "split.pt", weights_only=False)
    gtrain = sp["graphs"]["train"]
    n_v = gtrain[VIDEO].num_nodes
    # C = video không có cạnh watched nào trong train (message ∪ supervision); graphs["val"] = đúng tập cạnh đó
    seen = torch.zeros(n_v, dtype=torch.bool)
    seen[gtrain[WATCHED].edge_index[1]] = True
    seen[sp["targets"]["train_sup"][1]] = True
    seen_v = torch.zeros(n_v, dtype=torch.bool)
    seen_v[sp["graphs"]["val"][WATCHED].edge_index[1]] = True
    assert torch.equal(seen, seen_v), "graphs['val'] ≠ train message ∪ supervision"
    C = (~seen).nonzero().flatten()

    phases = {}
    for phase in ("val", "test"):
        users = sp["warm"][phase].long().sort().values
        t = sp["targets"][phase]
        keep = torch.isin(t[0], users)
        gt = {u: set() for u in users.tolist()}
        for u, v in zip(t[0, keep].tolist(), t[1, keep].tolist()):
            gt[u].add(v)
        phases[phase] = (sp["graphs"][phase], users, gt)

    rec, cold_rank, fallback = {}, {}, None
    for i, d in enumerate(run_dirs(RUNS["R-GCN"], seeds)):
        m, meta = load_gnn(d, gtrain)
        s = int(meta.get("seed", 0))
        orig = m.encoder.emb[VIDEO].detach().clone()
        for way in NEW_WAYS:
            with torch.no_grad():
                m.encoder.emb[VIDEO].copy_(orig)
            if way == "khởi tạo từ khóa":
                fb = init_new_videos(m, gtrain, C, "course")
                assert fallback in (None, fb)
                fallback = fb
            elif way == "khởi tạo ngẫu nhiên":
                init_new_videos(m, gtrain, C, "random", seed=s)
            for phase, (g, users, gt) in phases.items():
                rank, top = ranks_and_topk(m, g, users)
                r = np.array([recall_at_k(x, gt[u], K) for u, x in zip(users.tolist(), top[:, :K].tolist())])
                if way == "đã học":
                    assert abs(r.mean() - meta["results"][phase]["global"]["recall@10"]) < 1e-9, f"seed {s} ≠ metrics.json"
                rec[phase, way, i] = r
                if phase == "test":  # hạng (1 = đầu) của cạnh GT test thuộc C
                    pos = {u: j for j, u in enumerate(users.tolist())}
                    is_c = set(C.tolist())
                    cold_rank[way, i] = np.array([int(rank[pos[u], v]) for u in gt for v in gt[u] if v in is_c])
        print(f"  [ok] seed {s}: 'đã học' khớp metrics.json (val + test)", flush=True)

    n = len(seeds)
    seed_of = [int(json.loads((d / "metrics.json").read_text()).get("seed", 0)) for d in run_dirs(RUNS["R-GCN"], seeds)]

    def boot(diff, s):
        bs = diff[np.random.default_rng(BOOT_SEED + s).integers(0, len(diff), size=(BOOT, len(diff)))].mean(1)
        return np.percentile(bs, [2.5, 97.5])

    per, counts = [], {"TC1": {}, "TC2": {}}
    for phase in ("val", "test"):
        ok1 = pos2 = neg2 = 0
        for i in range(n):
            d1 = rec[phase, "khởi tạo từ khóa", i] - rec[phase, "đã học", i]
            d2 = rec[phase, "khởi tạo từ khóa", i] - rec[phase, "khởi tạo ngẫu nhiên", i]
            lo1, hi1 = boot(d1, seed_of[i])
            lo2, hi2 = boot(d2, seed_of[i])
            ok1 += lo1 > -NEW_MARGIN
            pos2 += lo2 > 0
            neg2 += hi2 < 0
            per.append({"giai đoạn": phase, "seed": seed_of[i],
                        "TC1 khóa − đã học": f"{d1.mean():+.4f} [{lo1:+.4f}; {hi1:+.4f}]",
                        "TC2 khóa − ngẫu nhiên": f"{d2.mean():+.4f} [{lo2:+.4f}; {hi2:+.4f}]"})
        counts["TC1"][phase] = int(ok1)
        counts["TC2"][phase] = (int(pos2), int(neg2))
    v1 = "ĐẠT" if all(c >= 4 for c in counts["TC1"].values()) else "KHÔNG ĐẠT"
    v2 = ("ĐẠT (khởi tạo từ khóa HƠN)" if all(p >= 4 for p, _ in counts["TC2"].values())
          else "KÉM" if all(q >= 4 for _, q in counts["TC2"].values()) else "không thấy khác biệt ổn định")

    summary = {(p, w): (float(np.mean([rec[p, w, i].mean() for i in range(n)])),
                        float(np.std([rec[p, w, i].mean() for i in range(n)], ddof=1)))
               for p in ("val", "test") for w in NEW_WAYS}
    n_gt = sum(len(x) for x in phases["test"][2].values())
    cold = [{"cách": w, "số cạnh GT test thuộc C": len(cold_rank[w, 0]),
             "tỉ lệ lọt top-10 (TB seed)": f"{np.mean([(cold_rank[w, i] <= K).mean() for i in range(n)]):.4f}",
             "tỉ lệ lọt top-100": f"{np.mean([(cold_rank[w, i] <= 100).mean() for i in range(n)]):.4f}",
             "hạng trung vị (TB seed)": f"{np.mean([np.median(cold_rank[w, i]) for i in range(n)]):.0f}"}
            for w in NEW_WAYS]
    return {"seeds": seed_of, "n_C": len(C), "n_v": n_v, "fallback": fallback, "summary": summary, "per": per,
            "counts": counts, "verdicts": (v1, v2), "cold": cold, "n_gt_test": n_gt}


def newvideo_main(cfg, seeds):
    R = newvideo_compute(cfg, seeds)
    n = len(R["seeds"])
    summ = pd.DataFrame([{"cách": w, **{f"{p} R@10": fmt(*R["summary"][p, w]) for p in ("val", "test")}}
                         for w in NEW_WAYS])
    c1, c2 = R["counts"]["TC1"], R["counts"]["TC2"]
    crit = pd.DataFrame([
        {"tiêu chí": f"TC1 khóa − đã học: cận dưới CI > −{NEW_MARGIN}",
         "val": f"{c1['val']}/{n} seed", "test": f"{c1['test']}/{n} seed", "kết luận": R["verdicts"][0]},
        {"tiêu chí": "TC2 khóa − ngẫu nhiên: CI>0 · CI<0",
         "val": f"{c2['val'][0]}/{n} · {c2['val'][1]}/{n}", "test": f"{c2['test'][0]}/{n} · {c2['test'][1]}/{n}",
         "kết luận": R["verdicts"][1]}])
    md = "\n".join([
        "# Video mới không cần train lại — tự sinh bởi `src/eval/analysis.py --newvideo`\n",
        "Thiết kế + tiêu chí chốt trước: docs/methodology.md \"Video mới không cần train lại\". C = video không có lượt xem "
        f"nào trong train: **{R['n_C']}/{R['n_v']} video** ({R['fallback']} video dùng fallback TB toàn bộ). Thay hàng "
        "embedding đầu vào của C, giữ mọi tham số khác, KHÔNG train lại; 'đã học' kiểm khớp metrics.json. Pool global, warm "
        f"user, R-GCN seed {R['seeds']} (TB ± std), paired bootstrap {BOOT} lần theo user, CI 95%.\n",
        "## 1. Kết quả\n", md_table(summ), "\n", md_table(crit), "\n",
        "## 2. Từng seed (chênh TB [CI 95%])\n", md_table(pd.DataFrame(R["per"])), "\n",
        f"## 3. Mô tả: cạnh GT test thuộc C (trên tổng {R['n_gt_test']} cạnh GT test)\n",
        md_table(pd.DataFrame(R["cold"])), ""])
    (ROOT / "artifacts" / "analysis_newvideo.md").write_text(md + "\n", encoding="utf-8")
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
    if "--ltr" in sys.argv:
        torch.set_num_threads(1)
        return ltr_main(cfg, seeds)
    if "--skipped" in sys.argv:
        torch.set_num_threads(1)
        return skipped_main(cfg, seeds)
    if "--ablation" in sys.argv:
        torch.set_num_threads(1)
        return ablation_main(cfg, seeds)
    if "--beyond" in sys.argv:
        torch.set_num_threads(1)
        return beyond_main(cfg, seeds)
    if "--newvideo" in sys.argv:
        torch.set_num_threads(1)
        return newvideo_main(cfg, seeds)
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
