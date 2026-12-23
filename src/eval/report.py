"""report.py — Tổng hợp bảng L1 từ artifacts (KHÔNG chạy lại model).

    python src/eval/report.py                    # in bảng + ghi artifacts/report_L1.md
    python src/eval/report.py --ablation         # W09: ablation quan hệ → artifacts/report_W09_ablation.md
    python src/eval/report.py --final            # W09: kiểm định cuối (Holm) + kiểm thống nhất → report_final.md
    python src/eval/report.py --rq4              # RQ4: watch_split vs R-GCN (tiêu chí chốt trước) → report_RQ4.md
    python src/eval/report.py --sasrec           # SASRec vs Course-order / R-GCN (chốt 2026-12-18) → report_sasrec.md

Đọc artifacts/<run>/metrics.json (mean theo user, mỗi seed) và per_user_<phase>.parquet
(metric từng user) của các run đã chạy bằng src/train/run.py, rồi tính:
    1. Bảng chính: mean ± std QUA SEED (model GNN) cho test/val × pool global/enrolled_courses.
       Model xác định (popularity, course_order, content_based) chạy 1 lần → std = "—".
    2. Paired bootstrap theo user (test, pool global, Recall@10): model tham chiếu − model khác.
       Metric từng user được lấy TRUNG BÌNH QUA SEED trước → mỗi user một số → lấy mẫu lại user.
       Ghép cặp theo user (cùng tập warm user test) → chặt hơn so CI rời.
    3. Theo nhóm user (test, global, R@10): số video lịch sử · có GT là video chưa ai xem (cold-item)
       · có khóa đăng ký trước mốc. Dùng cho RQ3 và cold-start.

Danh sách run nằm trong RUNS bên dưới (đổi tên tag ở đây, không sửa logic).
Seeds lấy từ configs/model_rgcn.yaml → `seeds_for_report`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

# model hiển thị → mẫu tên thư mục artifacts ({seed} = seed; không có {seed} = model xác định)
RUNS = {
    "Popularity": "popularity",
    "Content-based": "content_based",
    "Course-order": "course_order",
    "LightGCN": "lightgcn_wd0_s{seed}",
    "GCN homogeneous (RQ2)": "gcn_homogeneous_wd0_s{seed}",
    "R-GCN chỉ student–video (RQ1)": "rgcn_sv_wd0_s{seed}",
    "R-GCN": "rgcn_wd0_s{seed}",
}
REFERENCE = "R-GCN"
METRICS = ["recall@5", "recall@10", "recall@20", "ndcg@10", "hitrate@10"]
BOOT, BOOT_SEED = 2000, 42


def run_dirs(pattern: str, seeds: list[int]) -> list[Path]:
    names = [pattern.format(seed=s) for s in seeds] if "{seed}" in pattern else [pattern]
    dirs = [ROOT / "artifacts" / n for n in names]
    missing = [d.name for d in dirs if not (d / "metrics.json").exists()]
    if missing:
        raise FileNotFoundError(f"Thiếu artifacts: {missing} — chạy run.py trước")
    return dirs


def summary_table(seeds: list[int]) -> pd.DataFrame:
    rows = []
    for model, pat in RUNS.items():
        res = [json.loads((d / "metrics.json").read_text())["results"] for d in run_dirs(pat, seeds)]
        for phase in ("test", "val"):
            for scope in res[0][phase]:
                row = {"model": model, "phase": phase, "scope": scope, "n_runs": len(res)}
                for m in METRICS:
                    v = np.array([r[phase][scope][m] for r in res])
                    row[m] = v.mean()
                    row[m + "_std"] = v.std(ddof=1) if len(v) > 1 else np.nan
                rows.append(row)
    return pd.DataFrame(rows)


def per_user(model: str, seeds: list[int], phase="test", scope="global") -> pd.DataFrame:
    """Metric từng user, TRUNG BÌNH qua seed; giữ cột mô tả user (n_history, cold-item, enroll)."""
    frames = [pd.read_parquet(d / f"per_user_{phase}.parquet").query("scope == @scope").set_index("user")
              for d in run_dirs(RUNS[model], seeds)]
    out = frames[0][["n_history", "n_gt", "n_gt_cold_item", "has_enrollment"]].copy()
    out["recall@10"] = pd.concat([f["recall@10"] for f in frames], axis=1).mean(axis=1)
    return out


def paired_bootstrap(seeds: list[int]) -> pd.DataFrame:
    ref = per_user(REFERENCE, seeds)
    rng = np.random.default_rng(BOOT_SEED)
    rows = []
    for model in RUNS:
        if model == REFERENCE:
            continue
        other = per_user(model, seeds)
        assert ref.index.equals(other.index), "khác tập user — không ghép cặp được"
        d = (ref["recall@10"] - other["recall@10"]).to_numpy()
        idx = rng.integers(0, len(d), size=(BOOT, len(d)))
        bs = d[idx].mean(axis=1)
        rows.append({"so với": model, "chênh R@10": d.mean(),
                     "CI95 thấp": np.percentile(bs, 2.5), "CI95 cao": np.percentile(bs, 97.5),
                     f"P({REFERENCE} ≤ model)": float((bs <= 0).mean()),
                     "user R-GCN hơn": int((d > 0).sum()), "user R-GCN kém": int((d < 0).sum())})
    return pd.DataFrame(rows)


GROUPS = {
    "lịch sử 1–5 video": lambda u: u.n_history <= 5,
    "lịch sử 6–10": lambda u: (u.n_history > 5) & (u.n_history <= 10),
    "lịch sử 11–20": lambda u: (u.n_history > 10) & (u.n_history <= 20),
    "lịch sử >20": lambda u: u.n_history > 20,
    "GT có video chưa ai xem": lambda u: u.n_gt_cold_item > 0,
    "GT toàn video đã có người xem": lambda u: u.n_gt_cold_item == 0,
    "có khóa đăng ký": lambda u: u.has_enrollment,
    "không có khóa đăng ký": lambda u: ~u.has_enrollment.astype(bool),
}


def group_table(seeds: list[int]) -> pd.DataFrame:
    groups = GROUPS
    users = {m: per_user(m, seeds) for m in RUNS}
    base = users[REFERENCE]
    rows = []
    for g, f in groups.items():
        mask = f(base).to_numpy()
        row = {"nhóm (test, global)": g, "số user": int(mask.sum())}
        for m, u in users.items():
            row[m] = u["recall@10"].to_numpy()[mask].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def md_table(df: pd.DataFrame) -> str:
    """DataFrame → bảng Markdown (tránh phụ thuộc `tabulate`)."""
    cell = lambda v: f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v)  # noqa: E731
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def fmt(v, s=None):
    if s is None or np.isnan(s):
        return f"{v:.4f}"
    return f"{v:.4f} ± {s:.4f}"


def to_markdown(seeds, summ, pair, grp) -> str:
    out = ["# Bảng L1 — tự sinh bởi `src/eval/report.py`\n",
           f"Seeds GNN: {seeds} (mean ± std qua seed). Model xác định chạy 1 lần. "
           f"Chỉ warm user. Recall mẫu số = toàn bộ ground truth.\n"]
    for phase, scope in [("test", "global"), ("test", "enrolled_courses"), ("val", "global")]:
        t = summ.query("phase == @phase and scope == @scope")
        out.append(f"\n## {phase} · pool {scope}\n")
        out.append("| Model | " + " | ".join(METRICS) + " |")
        out.append("|---|" + "---|" * len(METRICS))
        for _, r in t.iterrows():
            out.append(f"| {r.model} | " + " | ".join(fmt(r[m], r[m + '_std']) for m in METRICS) + " |")
    out.append(f"\n## Paired bootstrap ({BOOT} lần, theo user, test · global · R@10): {REFERENCE} − model\n")
    out.append(md_table(pair))
    out.append("\n\n## Theo nhóm user (test · global · R@10, TB qua seed)\n")
    out.append(md_table(grp))
    return "\n".join(out) + "\n"


# ---------------- W09 — ablation quan hệ (thiết kế + tiêu chí chốt trước: docs/methodology.md) ----------------
ABL_REF = "R-GCN đầy đủ"
ABLATION = {
    ABL_REF: "rgcn_wd0_s{seed}",
    "bỏ covers": "rgcn_nocovers_wd0_s{seed}",
    "bỏ enrolled_in": "rgcn_noenroll_wd0_s{seed}",
    "bỏ contains": "rgcn_nocontains_wd0_s{seed}",
    "chỉ S–V (bỏ cả ba)": "rgcn_sv_wd0_s{seed}",
    "không lọc concept (degree)": "rgcn_nofilter_wd0_s{seed}",
}
LOO = ["bỏ covers", "bỏ enrolled_in", "bỏ contains"]
MIN_SEEDS = 4  # tiêu chí chốt trước: CI > 0 ở ≥ 4/5 seed, trên CẢ val lẫn test


def user_r10(pattern: str, seed: int, phase: str) -> pd.DataFrame:
    d = run_dirs(pattern, [seed])[0]
    return pd.read_parquet(d / f"per_user_{phase}.parquet").query("scope == 'global'").set_index("user")


def ablation_available(seeds: list[int]) -> dict:
    """Cấu hình đã chạy ĐỦ mọi seed (thiếu → bỏ qua, ghi chú trong báo cáo)."""
    ok = {}
    for name, pat in ABLATION.items():
        try:
            run_dirs(pat, seeds)
            ok[name] = pat
        except FileNotFoundError:
            pass
    return ok


def ablation_summary(runs: dict, seeds: list[int]) -> pd.DataFrame:
    rows = []
    ref = None
    for name, pat in runs.items():
        res = [json.loads((d / "metrics.json").read_text())["results"] for d in run_dirs(pat, seeds)]
        row = {"cấu hình": name}
        for phase in ("test", "val"):
            for m in ("recall@10", "ndcg@10"):
                v = np.array([r[phase]["global"][m] for r in res])
                row[f"{phase} {m}"] = fmt(v.mean(), v.std(ddof=1))
                row[f"_{phase}_{m}"] = v.mean()
        if name == ABL_REF:
            ref = row
        rows.append(row)
    df = pd.DataFrame(rows)
    df["Δ test R@10 (so với đầy đủ)"] = [f"{r - ref['_test_recall@10']:+.4f}" for r in df["_test_recall@10"]]
    return df[[c for c in df.columns if not c.startswith("_")]], df


def ablation_criterion(runs: dict, seeds: list[int]) -> pd.DataFrame:
    """Mỗi seed, mỗi phase: d(user) = R@10 đầy đủ − biến thể; bootstrap theo user → CI95. Đếm seed CI > 0 / < 0."""
    rows = []
    for name, pat in runs.items():
        if name == ABL_REF:
            continue
        row = {"cấu hình": name}
        cnt = {}
        for phase in ("val", "test"):
            pos = neg = 0
            means = []
            for s in seeds:
                a = user_r10(ABLATION[ABL_REF], s, phase)["recall@10"]
                b = user_r10(pat, s, phase)["recall@10"]
                assert a.index.equals(b.index), "khác tập user — không ghép cặp được"
                d = (a - b).to_numpy()
                bs = d[np.random.default_rng(BOOT_SEED + s).integers(0, len(d), size=(BOOT, len(d)))].mean(axis=1)
                lo, hi = np.percentile(bs, [2.5, 97.5])
                pos += lo > 0
                neg += hi < 0
                means.append(d.mean())
            cnt[phase] = (pos, neg)
            row[f"{phase}: chênh TB"] = f"{np.mean(means):+.4f}"
            row[f"{phase}: seed CI>0 (đầy đủ hơn)"] = f"{pos}/{len(seeds)}"
            row[f"{phase}: seed CI<0 (biến thể hơn)"] = f"{neg}/{len(seeds)}"
        if all(cnt[p][0] >= MIN_SEEDS for p in cnt):
            verdict = "CÓ đóng góp riêng" if name in LOO else "đầy đủ HƠN có ý nghĩa"
        elif all(cnt[p][1] >= MIN_SEEDS for p in cnt):
            verdict = "biến thể HƠN có ý nghĩa"
        else:
            verdict = "không thấy khác biệt ổn định"
        row["kết luận (≥4/5 seed, val + test)"] = verdict
        rows.append(row)
    return pd.DataFrame(rows)


def ablation_groups(runs: dict, seeds: list[int]) -> pd.DataFrame:
    users = {}
    for name, pat in runs.items():
        frames = [user_r10(pat, s, "test") for s in seeds]
        u = frames[0][["n_history", "n_gt", "n_gt_cold_item", "has_enrollment"]].copy()
        u["recall@10"] = pd.concat([f["recall@10"] for f in frames], axis=1).mean(axis=1)
        users[name] = u
    base = users[ABL_REF]
    rows = []
    for g, f in GROUPS.items():
        mask = f(base).to_numpy()
        row = {"nhóm (test, global, R@10)": g, "số user": int(mask.sum())}
        for name, u in users.items():
            row[name] = u["recall@10"].to_numpy()[mask].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def ablation_report(seeds: list[int]) -> str:
    runs = ablation_available(seeds)
    missing = [n for n in ABLATION if n not in runs]
    shown, raw = ablation_summary(runs, seeds)
    crit = ablation_criterion(runs, seeds)
    grp = ablation_groups(runs, seeds)
    out = ["# W09 — Ablation quan hệ · tự sinh bởi `src/eval/report.py --ablation`\n",
           f"Seeds {seeds}; mean ± std qua seed; pool global; warm user. Tiêu chí chốt trước (docs/methodology.md): "
           f"chênh R@10 (đầy đủ − biến thể) có CI95 bootstrap theo user ({BOOT} lần) > 0 ở ≥ {MIN_SEEDS}/{len(seeds)} "
           "seed trên CẢ val lẫn test.\n"]
    if missing:
        out.append(f"\n> Chưa đủ run, bỏ qua: {', '.join(missing)}\n")
    out += ["\n## Bảng chính\n", md_table(shown), "\n\n## Áp tiêu chí (từng seed, ghép cặp theo user)\n",
            md_table(crit)]
    r = raw.set_index("cấu hình")["_test_recall@10"]
    if all(n in r for n in LOO + ["chỉ S–V (bỏ cả ba)"]):
        drops = {n: r[ABL_REF] - r[n] for n in LOO}
        total = r[ABL_REF] - r["chỉ S–V (bỏ cả ba)"]
        out.append("\n\n## Trùng lặp thông tin (test R@10, TB qua seed)\n")
        out.append("\n".join(f"- giảm khi {n}: {v:+.4f}" for n, v in drops.items()))
        out.append(f"\n- **tổng 3 lần bỏ-một: {sum(drops.values()):+.4f}** vs **bỏ cả ba (→ chỉ S–V): {total:+.4f}**")
        gap = sum(drops.values()) - total
        std_ref = float(raw.set_index("cấu hình").loc[ABL_REF, "test recall@10"].split("±")[1])
        out.append("\n- Đọc: tổng < bỏ cả ba ⇒ quan hệ mang thông tin TRÙNG nhau (gánh thay nhau khi bỏ một) · "
                   "tổng ≈ bỏ cả ba ⇒ đóng góp gần như độc lập · tổng > bỏ cả ba ⇒ BỔ TRỢ: giá trị của một quan hệ "
                   "phụ thuộc quan hệ khác (vd enrolled_in chỉ tới được video qua contains), nên bỏ một làm hỏng cả tổ hợp.")
        out.append(f"\n- Chênh (tổng − bỏ cả ba) = {gap:+.4f}; std test R@10 của model đầy đủ qua seed = {std_ref:.4f} "
                   + ("→ chênh NHỎ HƠN nhiễu giữa seed: không kết luận chắc về tương tác." if abs(gap) < std_ref
                      else "→ chênh lớn hơn nhiễu giữa seed."))
    out += ["\n\n## Theo nhóm user (test · global · R@10, TB qua seed) — mô tả, không đổi kết luận chính\n",
            md_table(grp)]
    return "\n".join(out) + "\n"


# ---------------- W09 việc 5 — báo cáo cuối: kiểm định có hiệu chỉnh Holm + kiểm thống nhất số liệu ----------------
# Họ so sánh CHÍNH (R-GCN đầy đủ − model khác, R@10 theo user). Hiệu chỉnh Holm trong cả họ, riêng từng phase.
COMPARISONS = [
    ("L1", "Popularity", RUNS["Popularity"]),
    ("L1", "Content-based", RUNS["Content-based"]),
    ("L1 · RQ3", "Course-order", RUNS["Course-order"]),
    ("L1", "LightGCN", RUNS["LightGCN"]),
    ("L1 · RQ2", "GCN homogeneous", RUNS["GCN homogeneous (RQ2)"]),
    ("L1 · RQ1", "chỉ S–V (bỏ cả ba quan hệ)", RUNS["R-GCN chỉ student–video (RQ1)"]),
    ("W09", "bỏ covers", ABLATION["bỏ covers"]),
    ("W09", "bỏ enrolled_in", ABLATION["bỏ enrolled_in"]),
    ("W09", "bỏ contains", ABLATION["bỏ contains"]),
    ("W09", "không lọc concept", ABLATION["không lọc concept (degree)"]),
]
ALPHA = 0.05


def user_mean(pattern: str, seeds: list[int], phase: str) -> pd.Series:
    """R@10 từng user, TB qua seed (model xác định: 1 run)."""
    ss = seeds if "{seed}" in pattern else seeds[:1]
    return pd.concat([user_r10(pattern, s, phase)["recall@10"] for s in ss], axis=1).mean(axis=1)


def seed_metric(pattern: str, seed: int, phase: str) -> float:
    d = run_dirs(pattern, [seed])[0]
    return json.loads((d / "metrics.json").read_text())["results"][phase]["global"]["recall@10"]


def holm(p: np.ndarray) -> np.ndarray:
    """p đã hiệu chỉnh Holm–Bonferroni (kiểm soát FWER)."""
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (m - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def final_tests(seeds: list[int]) -> pd.DataFrame:
    ref_pat = RUNS[REFERENCE]
    rows = []
    for fam, name, pat in COMPARISONS:
        row = {"họ": fam, "R-GCN − model": name}
        for phase in ("val", "test"):
            a, b = user_mean(ref_pat, seeds, phase), user_mean(pat, seeds, phase)
            assert a.index.equals(b.index), "khác tập user"
            d = (a - b).to_numpy()
            bs = d[np.random.default_rng(BOOT_SEED).integers(0, len(d), size=(BOOT, len(d)))].mean(axis=1)
            p2 = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
            row[f"{phase} Δ"] = d.mean()
            row[f"{phase} CI95"] = f"[{np.percentile(bs, 2.5):+.4f}; {np.percentile(bs, 97.5):+.4f}]"
            row[f"_{phase}_p"] = max(p2, 1 / BOOT)  # độ phân giải bootstrap: p < 1/BOOT ghi là 1/BOOT
            wins = sum(seed_metric(ref_pat, s, phase) > seed_metric(pat, s if "{seed}" in pat else seeds[0], phase)
                       for s in seeds)
            row[f"{phase} seed R-GCN hơn"] = f"{wins}/{len(seeds)}"
        rows.append(row)
    df = pd.DataFrame(rows)
    for phase in ("val", "test"):
        df[f"{phase} p Holm"] = holm(df[f"_{phase}_p"].to_numpy())
    sig = (df["val p Holm"] < ALPHA) & (df["test p Holm"] < ALPHA) & (np.sign(df["val Δ"]) == np.sign(df["test Δ"]))
    df["kết luận (Holm, val + test)"] = np.where(
        sig, np.where(df["test Δ"] > 0, "R-GCN HƠN", "R-GCN KÉM"), "không khác biệt vững")
    for phase in ("val", "test"):
        # p thô chạm độ phân giải bootstrap (1/BOOT) → p Holm chỉ là CẬN TRÊN → ghi "≤"
        floor = df[f"_{phase}_p"].to_numpy() <= 1 / BOOT + 1e-12
        df[f"{phase} p Holm"] = [("≤ " if f else "") + (f"{v:.4f}" if v < 1 else "1")
                                 for v, f in zip(df[f"{phase} p Holm"], floor)]
    return df[[c for c in df.columns if not c.startswith("_")]]


# Con số CHÍNH đã ghi trong docs (methodology.md / CLAUDE.md) — tính lại từ artifacts để bắt lỗi chép tay.
# (mô tả, giá trị đã ghi, số chữ số thập phân đã ghi, hàm tính lại)
def claims(seeds: list[int]) -> pd.DataFrame:
    summ = summary_table(seeds).query("scope == 'global'").set_index(["model", "phase"])
    abl = {n: np.array([seed_metric(p, s, "test") for s in seeds]) for n, p in ABLATION.items()}

    def l1(model, phase="test", stat="recall@10"):
        return lambda: summ.loc[(model, phase), stat]

    pair = paired_bootstrap(seeds).set_index("so với")
    items = [
        ("R-GCN test R@10 (mean)", 0.0698, 4, l1("R-GCN")),
        ("R-GCN test R@10 (std)", 0.0105, 4, l1("R-GCN", stat="recall@10_std")),
        ("LightGCN test R@10", 0.0557, 4, l1("LightGCN")),
        ("Content-based test R@10", 0.0466, 4, l1("Content-based")),
        ("Course-order test R@10", 0.1992, 4, l1("Course-order")),
        ("chỉ S–V test R@10", 0.0388, 4, l1("R-GCN chỉ student–video (RQ1)")),
        ("GCN homogeneous test R@10", 0.0324, 4, l1("GCN homogeneous (RQ2)")),
        ("Popularity test R@10", 0.0073, 4, l1("Popularity")),
        ("R-GCN val R@10", 0.1038, 4, l1("R-GCN", "val")),
        ("LightGCN val R@10", 0.1029, 4, l1("LightGCN", "val")),
        ("paired R-GCN − LightGCN", 0.014, 3, lambda: pair.loc["LightGCN", "chênh R@10"]),
        ("paired R-GCN − chỉ S–V (RQ1)", 0.031, 3, lambda: pair.loc["R-GCN chỉ student–video (RQ1)", "chênh R@10"]),
        ("paired R-GCN − homogeneous (RQ2)", 0.037, 3, lambda: pair.loc["GCN homogeneous (RQ2)", "chênh R@10"]),
        ("paired R-GCN − Course-order (RQ3)", -0.129, 3, lambda: pair.loc["Course-order", "chênh R@10"]),
        ("ablation bỏ covers test R@10", 0.0614, 4, lambda: abl["bỏ covers"].mean()),
        ("ablation bỏ enrolled_in test R@10", 0.0656, 4, lambda: abl["bỏ enrolled_in"].mean()),
        ("ablation bỏ contains test R@10", 0.0438, 4, lambda: abl["bỏ contains"].mean()),
        ("ablation không lọc concept test R@10", 0.0683, 4, lambda: abl["không lọc concept (degree)"].mean()),
    ]
    rows = []
    for desc, doc, nd, f in items:
        v = float(f())
        ok = abs(v - doc) <= 0.5 * 10 ** -nd + 1e-12
        rows.append({"con số trong docs": desc, "đã ghi": f"{doc:.{nd}f}", "tính lại": f"{v:.6f}", "khớp": "✓" if ok else "✗"})
    return pd.DataFrame(rows)


def final_report(seeds: list[int]) -> str:
    tests = final_tests(seeds)
    cl = claims(seeds)
    n_bad = int((cl["khớp"] == "✗").sum())
    out = ["# Báo cáo kiểm định cuối (W09 việc 5) — tự sinh bởi `src/eval/report.py --final`\n",
           f"Seeds {seeds}; test + val; pool global; 841 / 689 warm user. Δ = R@10 (R-GCN đầy đủ − model), metric từng "
           f"user TB qua seed, paired bootstrap theo user ({BOOT} lần). p hai phía từ bootstrap (độ phân giải "
           f"1/{BOOT}), **hiệu chỉnh Holm** trong họ {len(COMPARISONS)} so sánh, riêng từng phase. Kết luận 'vững' = "
           f"p Holm < {ALPHA} ở CẢ val lẫn test, cùng dấu. 'seed R-GCN hơn' = số seed có R@10 (metrics.json) cao hơn.\n",
           "\n## 1. So sánh chính có hiệu chỉnh so sánh bội\n", md_table(tests),
           f"\n\n## 2. Kiểm thống nhất số liệu docs ↔ artifacts ({len(cl) - n_bad}/{len(cl)} khớp)\n", md_table(cl),
           "\n\nNguồn chi tiết: artifacts/report_L1.md · report_W09_ablation.md · analysis_W05.md · analysis_W09.md · "
           "explain_W06*.md (explainability có kiểm định riêng: chênh đã train − chưa train, 5/5 seed CI > 0).\n"]
    return "\n".join(out)


def seed_diffs(pat_a: str, pat_b: str, seeds: list[int], phase: str, level: float = 0.95) -> list[dict]:
    """A − B (R@10) ghép cặp theo user, từng seed: chênh TB + CI `level` paired bootstrap (dùng chung cho bảng + trang
    Quản trị). level > 0,95 khi bù thử nhiều lần (Bonferroni, vd SASRec TC1 0,9875)."""
    out = []
    for s in seeds:
        a = user_r10(pat_a, s, phase)["recall@10"]
        b = user_r10(pat_b, s, phase)["recall@10"]
        assert a.index.equals(b.index), "khác tập user — không ghép cặp được"
        d = (a - b).to_numpy()
        bs = d[np.random.default_rng(BOOT_SEED + s).integers(0, len(d), size=(BOOT, len(d)))].mean(axis=1)
        lo, hi = np.percentile(bs, [50 * (1 - level), 100 - 50 * (1 - level)])
        out.append({"seed": s, "a": float(a.mean()), "b": float(b.mean()), "diff": float(d.mean()),
                    "ci_low": float(lo), "ci_high": float(hi)})
    return out


def seed_criterion(pat_a: str, pat_b: str, seeds: list[int], level: float = 0.95) -> dict:
    """A − B theo user, từng seed, paired bootstrap → đếm seed CI>0 / CI<0 trên val và test (tiêu chí W09)."""
    row, ok = {}, []
    for phase in ("val", "test"):
        rows = seed_diffs(pat_a, pat_b, seeds, phase, level)
        pos = sum(r["ci_low"] > 0 for r in rows)
        neg = sum(r["ci_high"] < 0 for r in rows)
        diffs = [r["diff"] for r in rows]
        row[f"{phase}: chênh TB"] = f"{np.mean(diffs):+.4f}"
        row[f"{phase}: seed CI>0 · CI<0"] = f"{pos}/{len(seeds)} · {neg}/{len(seeds)}"
        ok.append((pos, neg))
    row["kết luận (≥4/5 seed, val + test)"] = ("A HƠN" if all(p >= MIN_SEEDS for p, _ in ok) else
                                              "A KÉM" if all(n >= MIN_SEEDS for _, n in ok) else
                                              "không thấy khác biệt ổn định")
    return row


# Kiểm tra bổ sung B, C (docs/methodology.md, thiết kế chốt 2026-12-03)
B1 = "rgcn_b1_wd0_s{seed}"
LGC_BASE = "lightgcn_wd0_s{seed}"
LGC_TUNE_SEEDS = [42, 1, 2]


def extra_report(seeds: list[int]) -> str:
    out = ["# Kiểm tra bổ sung B (RQ2 cân tham số) + C (tune LightGCN) — `python src/eval/report.py --extra`\n"]
    try:
        runs = {"R-GCN": RUNS["R-GCN"], "R-GCN num_bases=1": B1, "GCN homogeneous": RUNS["GCN homogeneous (RQ2)"]}
        rows = []
        for name, pat in runs.items():
            res = [json.loads((d / "metrics.json").read_text())["results"] for d in run_dirs(pat, seeds)]
            row = {"model": name}
            for phase in ("test", "val"):
                v = np.array([r[phase]["global"]["recall@10"] for r in res])
                row[f"{phase} R@10"] = fmt(v.mean(), v.std(ddof=1))
            rows.append(row)
        crit = [{"so sánh (A − B)": a + " − " + b, **seed_criterion(runs[a], runs[b], seeds)}
                for a, b in [("R-GCN num_bases=1", "GCN homogeneous"), ("R-GCN", "R-GCN num_bases=1")]]
        out += ["## B. RQ2 cân số tham số tích chập (R-GCN 73.856 · num_bases=1 16.528 · homogeneous 16.512)\n",
                md_table(pd.DataFrame(rows)), "\n", md_table(pd.DataFrame(crit)), "\n"]
    except FileNotFoundError as e:
        out.append(f"B: chưa đủ run ({e})\n")

    rows = []
    for d in sorted(ROOT.glob("artifacts/lightgcn_*_wd0_s42")):
        tag = d.name.removeprefix("lightgcn_").removesuffix("_wd0_s42")
        pat = f"lightgcn_{tag}_wd0_s{{seed}}"
        try:
            dirs = run_dirs(pat, LGC_TUNE_SEEDS)
        except FileNotFoundError:
            continue
        base = [json.loads((b / "metrics.json").read_text()) for b in run_dirs(LGC_BASE, LGC_TUNE_SEEDS)]
        new = [json.loads((x / "metrics.json").read_text()) for x in dirs]
        bv = np.array([m["results"]["val"]["global"]["recall@10"] for m in base])
        nv = np.array([m["results"]["val"]["global"]["recall@10"] for m in new])
        rows.append({"biến thể": tag, "ghi đè": "; ".join(new[0]["overrides"]),
                     "val R@10 (3 seed)": fmt(nv.mean(), nv.std(ddof=1)), "mốc val": fmt(bv.mean(), bv.std(ddof=1)),
                     "thắng mốc": f"{int((nv > bv).sum())}/3",
                     "epoch dừng": ",".join(str(len(m.get("train_history", [])) or "?") for m in new)})
    out += ["## C. Tune LightGCN — CHỈ val, 3 seed; nhận nếu thắng mốc 3/3\n", md_table(pd.DataFrame(rows)) if rows
            else "(chưa có run)", "\n"]
    return "\n".join(out)


# RQ4 (docs/methodology.md "RQ4 — mức độ tương tác", thiết kế chốt 2026-12-06 TRƯỚC khi có số)
WS = "rgcn_ws50_wd0_s{seed}"
WS_THRESHOLD = 0.5
COV_BINS = [0, 0.1, 0.5, 0.9, 1.0001]
COV_LABELS = ["< 0,1", "0,1–0,5", "0,5–0,9", "≥ 0,9"]


def rq4_coverage(sp: dict) -> pd.DataFrame:
    """Phân bố coverage trên từng graph lịch sử (mỗi graph một mốc) — chỉ mô tả."""
    from src.graph.schema import WATCHED
    stats = json.loads((ROOT / "data/processed/splits/split_stats.json").read_text())["coverage"]
    rows = []
    for ph in ("train", "val", "test"):
        c = sp["graphs"][ph][WATCHED].coverage.numpy()
        share = pd.Series(pd.cut(c, COV_BINS, right=False, labels=COV_LABELS)).value_counts(normalize=True)
        rows.append({"graph": ph, "cạnh": len(c), "trung vị c": f"{np.median(c):.2f}",
                     **{lab: f"{share[lab]:.0%}" for lab in COV_LABELS},
                     "full (≥ 0,5)": f"{(c >= WS_THRESHOLD).mean():.0%}",
                     "độ dài dự phòng": f"{stats[ph]['duration_fallback'] / stats[ph]['edges']:.0%}",
                     "không có đoạn hợp lệ": stats[ph]["no_segment"]})
    return pd.DataFrame(rows)


def rq4_summary(seeds: list[int]) -> pd.DataFrame:
    rows = []
    for name, pat in [("R-GCN (mốc L1)", RUNS["R-GCN"]), ("R-GCN watch_split 0,5", WS)]:
        res = [json.loads((d / "metrics.json").read_text()) for d in run_dirs(pat, seeds)]
        row = {"model": name}
        for phase in ("val", "test"):
            for k in ("recall@10", "ndcg@10"):
                v = np.array([r["results"][phase]["global"][k] for r in res])
                row[f"{phase} {k}"] = fmt(v.mean(), v.std(ddof=1))
        row["epoch dừng"] = ",".join(str(len(r.get("train_history", [])) or "?") for r in res)
        rows.append(row)
    return pd.DataFrame(rows)


def rq4_groups(sp: dict, seeds: list[int]) -> pd.DataFrame:
    """Test: 3 nhóm sinh viên bằng nhau theo tỉ lệ cạnh watched_full trong lịch sử (graph test) — chỉ mô tả."""
    from src.graph.schema import WATCHED
    s = sp["graphs"]["test"][WATCHED]
    hist = pd.DataFrame({"user": s.edge_index[0].numpy(), "full": (s.coverage >= WS_THRESHOLD).numpy()})
    share = hist.groupby("user")["full"].mean()
    users = sp["warm"]["test"].numpy()
    a = pd.concat([user_r10(WS, x, "test")["recall@10"] for x in seeds], axis=1).mean(axis=1)
    b = pd.concat([user_r10(RUNS["R-GCN"], x, "test")["recall@10"] for x in seeds], axis=1).mean(axis=1)
    df = pd.DataFrame({"share": share.reindex(users)}, index=users)
    df["a"], df["b"] = a.reindex(users), b.reindex(users)
    has = df["share"].notna()
    # rank(method="first") → 3 nhóm số user bằng nhau kể cả khi nhiều user cùng tỉ lệ (vd 1,0)
    df["nhóm"] = "không có lịch sử xem"
    df.loc[has, "nhóm"] = pd.qcut(df.loc[has, "share"].rank(method="first"), 3,
                                  labels=["thấp", "giữa", "cao"]).astype(str)
    rows = []
    for g, d in df.groupby("nhóm", sort=False):
        rows.append({"nhóm (tỉ lệ watched_full)": g, "user": len(d),
                     "khoảng tỉ lệ": "—" if d["share"].isna().all() else
                     f"{d['share'].min():.2f}–{d['share'].max():.2f}",
                     "R-GCN R@10": f"{d['b'].mean():.4f}", "watch_split R@10": f"{d['a'].mean():.4f}",
                     "chênh": f"{(d['a'] - d['b']).mean():+.4f}"})
    order = {"thấp": 0, "giữa": 1, "cao": 2}
    return pd.DataFrame(rows).sort_values("nhóm (tỉ lệ watched_full)", key=lambda c: c.map(order).fillna(3))


def rq4_weights(sp: dict, seeds: list[int]) -> pd.DataFrame:
    """Chuẩn Frobenius của W_r đã học (mỗi lớp) cho các quan hệ watched_* — TB ± std qua seed. Chỉ mô tả:
    chuẩn lớn ≠ quan trọng hơn (embedding đầu vào cũng được học), chỉ để xem model có đối xử hai quan hệ khác nhau."""
    import torch

    from src.models.rgcn import RGCNRecommender
    m = RGCNRecommender({"watch_split": WS_THRESHOLD})
    m.build(sp["graphs"]["train"])
    names = [et[1] for et in m.edge_types]
    norms = []
    for d in run_dirs(WS, seeds):
        sd = torch.load(d / "model.pt", weights_only=True)
        n_layers = len([k for k in sd if k.endswith(".weight") and k.startswith("convs.")])
        norms.append({(layer, r): float(sd[f"convs.{layer}.weight"][names.index(r)].norm())
                      for layer in range(n_layers) for r in names if "watched" in r})
    rows = []
    for r in [x for x in names if "watched" in x]:
        row = {"quan hệ": r}
        for layer in range(len({k[0] for k in norms[0]})):
            v = np.array([n[(layer, r)] for n in norms])
            row[f"lớp {layer + 1} ‖W_r‖"] = fmt(v.mean(), v.std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def rq4_report(seeds: list[int]) -> str:
    import torch
    cfg = yaml.safe_load(open(ROOT / "configs/model_rgcn.yaml", encoding="utf-8"))
    sp = torch.load(ROOT / cfg["splits_dir"] / "split.pt", weights_only=False)
    out = ["# RQ4 — tách watched theo mức phủ (watched_full c ≥ 0,5 / watched_partial) — "
           "`python src/eval/report.py --rq4`\n",
           "Thiết kế + tiêu chí chốt 2026-12-06 TRƯỚC khi có số (docs/methodology.md \"RQ4\"). Chỉ đổi một biến "
           f"(`model.watch_split: {WS_THRESHOLD}`), cùng 5 seed {seeds} với mốc `rgcn_wd0_s*`. Pool global, warm user. "
           f"**Đạt ⇔ CI 95% (paired bootstrap {BOOT} lần theo user) của watch_split − R-GCN > 0 ở ≥ {MIN_SEEDS}/"
           f"{len(seeds)} seed trên CẢ val lẫn test.** Một so sánh, báo cáo riêng — không thuộc họ Holm L1.\n",
           "## 1. Kết quả\n", md_table(rq4_summary(seeds)), "\n",
           md_table(pd.DataFrame([{"so sánh (A − B)": "watch_split − R-GCN", **seed_criterion(WS, RUNS["R-GCN"], seeds)}])),
           "\n", "## 2. Phân bố mức phủ c (chỉ mô tả)\n", md_table(rq4_coverage(sp)), "\n",
           "## 3. Theo nhóm sinh viên — test, R@10 TB qua seed (chỉ mô tả, không kiểm định)\n",
           md_table(rq4_groups(sp, seeds)), "\n",
           "## 4. Trọng số học được của các quan hệ watched_* (chỉ mô tả)\n", md_table(rq4_weights(sp, seeds)), "\n"]
    return "\n".join(out)


SHUF = "rgcn_shuffle_wd0_s{seed}"  # đối chứng nội dung đồ thị (methodology.md "Đồ thị xáo trộn", chốt 2026-12-10)


def shuffle_report(seeds: list[int]) -> str:
    import torch

    from src.models.rgcn import STATIC_SHUFFLE, shuffle_static
    cfg = yaml.safe_load(open(ROOT / "configs/model_rgcn.yaml", encoding="utf-8"))
    sp = torch.load(ROOT / cfg["splits_dir"] / "split.pt", weights_only=False)
    g = sp["graphs"]["train"]
    for d in run_dirs(SHUF, seeds):  # đúng run đã bật cờ, seed xáo = seed train
        mc = json.loads((d / "metrics.json").read_text())
        assert int(mc["model_config"].get("shuffle_static")) == int(mc["seed"]), f"{d.name}: sai cờ shuffle_static"
    runs = [("R-GCN đồ thị thật (mốc L1)", RUNS["R-GCN"]), ("R-GCN đồ thị xáo trộn", SHUF),
            ("R-GCN chỉ student–video (RQ1)", RUNS["R-GCN chỉ student–video (RQ1)"])]
    rows = []
    for name, pat in runs:
        res = [json.loads((d / "metrics.json").read_text()) for d in run_dirs(pat, seeds)]
        row = {"model": name}
        for phase in ("val", "test"):
            for k in ("recall@10", "ndcg@10"):
                v = np.array([r["results"][phase]["global"][k] for r in res])
                row[f"{phase} {k}"] = fmt(v.mean(), v.std(ddof=1))
        rows.append(row)
    crit = pd.DataFrame([
        {"so sánh (A − B)": "thật − xáo trộn (TIÊU CHÍ)", **seed_criterion(RUNS["R-GCN"], SHUF, seeds)},
        {"so sánh (A − B)": "xáo trộn − chỉ S–V (mô tả)",
         **seed_criterion(SHUF, RUNS["R-GCN chỉ student–video (RQ1)"], seeds)}])
    same = []
    for s in seeds:
        g2 = shuffle_static(g, s)
        row = {"seed xáo": s}
        for et in STATIC_SHUFFLE:
            a = set(map(tuple, g[et].edge_index.T.tolist()))
            b = set(map(tuple, g2[et].edge_index.T.tolist()))
            row[f"{et[1]}: % cạnh trùng đồ thị thật"] = f"{len(a & b) / len(a):.4f}"
        same.append(row)
    out = ["# Đồ thị xáo trộn — đối chứng nội dung đồ thị — `python src/eval/report.py --shuffle`\n",
           "Thiết kế + tiêu chí chốt 2026-12-10 TRƯỚC khi có số (docs/methodology.md \"Đồ thị xáo trộn\"). Một biến: "
           "`model.shuffle_static: <seed>` — covers + contains (và rev_*) nối lại ngẫu nhiên GIỮ BẬC, không cạnh trùng; "
           f"watched, enrolled_in, cấu hình, split, hard negative giữ nguyên. 5 seed {seeds}, pool global, warm user. "
           f"**Đạt ⇔ CI 95% (paired bootstrap {BOOT} lần theo user) của thật − xáo trộn > 0 ở ≥ {MIN_SEEDS}/"
           f"{len(seeds)} seed trên CẢ val lẫn test.**\n",
           "## 1. Kết quả\n", md_table(pd.DataFrame(rows)), "\n", md_table(crit), "\n",
           "## 2. Mức xáo trộn (graph train; chỉ mô tả)\n", md_table(pd.DataFrame(same)), "\n"]
    return "\n".join(out)


SAS = "sasrec_s{seed}"  # methodology.md "SASRec — mô hình biết thứ tự xem" (chốt 2026-12-18)
SAS_TC1_LEVEL = 0.9875  # lần thử thứ 4 vượt Course-order → Bonferroni 0,05/4


def sasrec_report(seeds: list[int]) -> str:
    import torch

    from src.eval.analysis import breakdown, gt_features, load_gnn, ranks_and_topk
    from src.graph.schema import WATCHED
    from src.models.course_order import CourseOrderRecommender
    from src.models.sasrec import SASRecRecommender
    cfg = yaml.safe_load(open(ROOT / "configs/model_rgcn.yaml", encoding="utf-8"))
    sp = torch.load(ROOT / cfg["splits_dir"] / "split.pt", weights_only=False)
    dirs = run_dirs(SAS, seeds)
    dropouts = {json.loads((d / "metrics.json").read_text())["model_config"]["dropout"] for d in dirs}
    assert len(dropouts) == 1, f"các seed SASRec khác dropout: {dropouts}"

    runs = [("Course-order", RUNS["Course-order"]), ("R-GCN", RUNS["R-GCN"]), ("SASRec", SAS)]
    rows = []
    for name, pat in runs:
        res = [json.loads((d / "metrics.json").read_text()) for d in run_dirs(pat, seeds)]
        row = {"model": name}
        for phase in ("val", "test"):
            for k in ("recall@10", "ndcg@10"):
                v = np.array([r["results"][phase]["global"][k] for r in res])
                row[f"{phase} {k}"] = fmt(v.mean(), v.std(ddof=1) if len(v) > 1 else None)
        rows.append(row)
    tc1 = seed_criterion(SAS, RUNS["Course-order"], seeds, SAS_TC1_LEVEL)
    tc2 = seed_criterion(SAS, RUNS["R-GCN"], seeds)
    crit = pd.DataFrame([{"tiêu chí": f"TC1 SASRec − Course-order (CI {SAS_TC1_LEVEL:.2%})", **tc1},
                         {"tiêu chí": "TC2 SASRec − R-GCN (CI 95%)", **tc2}])
    per_seed = pd.DataFrame([{"so sánh": name, "giai đoạn": ph, "seed": r["seed"], "chênh": f"{r['diff']:+.4f}",
                              "CI": f"[{r['ci_low']:+.4f}; {r['ci_high']:+.4f}]"}
                             for name, pat, lv in (("TC1 − Course-order", RUNS["Course-order"], SAS_TC1_LEVEL),
                                                   ("TC2 − R-GCN", RUNS["R-GCN"], 0.95))
                             for ph in ("val", "test") for r in seed_diffs(SAS, pat, seeds, ph, lv)])

    # Mô tả 1: tỉ lệ cạnh GT test trúng top-10 theo vị trí (bảng A W05, mức cạnh); kiểm R@10 khớp metrics.json
    g, users = sp["graphs"]["test"], sp["warm"]["test"].long().sort().values
    gtdf, _ = gt_features(sp)
    pos_of = {int(u): j for j, u in enumerate(users.tolist())}
    ui, vi = gtdf["user"].map(pos_of).to_numpy(), gtdf["video"].to_numpy()
    gt_sets = gtdf.groupby("user")["video"].apply(set)

    def tops_of(model, meta=None):
        _, top = ranks_and_topk(model, g, users)
        lists = [set(x) for x in top[:, :10].tolist()]
        if meta is not None:  # model nạp lại phải ra ĐÚNG R@10 test đã báo cáo
            r10 = np.mean([len(lists[pos_of[u]] & gt) / len(gt) for u, gt in gt_sets.items()])
            assert abs(r10 - meta["results"]["test"]["global"]["recall@10"]) < 1e-6, "model nạp lại lệch metrics.json"
        return np.array([v in lists[u] for u, v in zip(ui, vi)], dtype=float)

    co = CourseOrderRecommender()
    co.fit(sp["graphs"]["train"])
    hits = {"Course-order": tops_of(co)}
    rg, sa = [], []
    for s in seeds:
        m, meta = load_gnn(ROOT / "artifacts" / RUNS["R-GCN"].format(seed=s), sp["graphs"]["train"])
        rg.append(tops_of(m, meta))
        d = ROOT / "artifacts" / SAS.format(seed=s)
        meta = json.loads((d / "metrics.json").read_text())
        m = SASRecRecommender(meta["model_config"])
        m.build(sp["graphs"]["train"])
        m.encoder.load_state_dict(torch.load(d / "model.pt", weights_only=True))
        sa.append(tops_of(m, meta))
    hits["R-GCN"], hits["SASRec"] = np.mean(rg, axis=0), np.mean(sa, axis=0)
    pos_tab = breakdown(gtdf, hits, "A_vi_tri")

    # Mô tả 2: R@10 test theo độ dài lịch sử (mức user, TB qua seed)
    n_hist = torch.bincount(g[WATCHED].edge_index[0], minlength=g["student"].num_nodes).numpy()
    grp_rows = []
    means = {name: user_mean(pat, seeds, "test") for name, pat in runs}
    bins = pd.cut(pd.Series(n_hist[means["SASRec"].index.to_numpy()], index=means["SASRec"].index),
                  [0, 5, 20, 10**9], labels=["≤ 5 video", "6–20 video", "> 20 video"])
    for b in bins.cat.categories:
        idx = bins.index[bins == b]
        grp_rows.append({"lịch sử": b, "số sinh viên": len(idx),
                         **{name: f"{means[name].loc[idx].mean():.4f}" for name, _ in runs}})

    verdict1 = "ĐẠT" if tc1["kết luận (≥4/5 seed, val + test)"] == "A HƠN" else "KHÔNG ĐẠT"
    out = ["# SASRec — mô hình biết thứ tự xem — `python src/eval/report.py --sasrec`\n",
           "Thiết kế + tiêu chí chốt 2026-12-18 TRƯỚC khi có số (docs/methodology.md \"SASRec\"). Lần thử thứ 4 nhằm vượt "
           f"Course-order → TC1 dùng CI {SAS_TC1_LEVEL:.2%}. Dropout chọn trên val (seed 42): **{dropouts.pop()}**. "
           f"5 seed {seeds}, pool global, warm user, paired bootstrap {BOOT} lần theo user. Đạt ⇔ CI > 0 ở ≥ "
           f"{MIN_SEEDS}/{len(seeds)} seed trên CẢ val lẫn test.\n",
           "## 1. Kết quả\n", md_table(pd.DataFrame(rows)), "\n", md_table(crit), "\n",
           f"**TC1 (hơn Course-order): {verdict1}** · **TC2 (so với R-GCN): {tc2['kết luận (≥4/5 seed, val + test)']}** "
           "(A = SASRec).\n",
           "## 2. Từng seed\n", md_table(per_seed), "\n",
           "## 3. Mô tả: cạnh GT test trúng top-10 theo vị trí (mức cạnh; R-GCN/SASRec TB 5 seed)\n",
           "Đã kiểm: model nạp lại cho đúng R@10 test trong metrics.json (mọi seed).\n", md_table(pos_tab), "\n",
           "## 4. Mô tả: R@10 test theo độ dài lịch sử (mức sinh viên, TB 5 seed)\n", md_table(pd.DataFrame(grp_rows)),
           "\n"]
    return "\n".join(out)


def main():
    cfg = yaml.safe_load(open(ROOT / "configs/model_rgcn.yaml", encoding="utf-8"))
    if "--rq4" in sys.argv:
        md = rq4_report([int(s) for s in cfg["seeds_for_report"]])
        (ROOT / "artifacts" / "report_RQ4.md").write_text(md, encoding="utf-8")
        print(md)
        return
    if "--sasrec" in sys.argv:
        md = sasrec_report([int(s) for s in cfg["seeds_for_report"]])
        (ROOT / "artifacts" / "report_sasrec.md").write_text(md, encoding="utf-8")
        print(md)
        return
    if "--shuffle" in sys.argv:
        md = shuffle_report([int(s) for s in cfg["seeds_for_report"]])
        (ROOT / "artifacts" / "report_shuffle.md").write_text(md, encoding="utf-8")
        print(md)
        return
    if "--extra" in sys.argv:
        print(extra_report([int(s) for s in cfg["seeds_for_report"]]))
        return
    if "--final" in sys.argv:
        seeds = [int(s) for s in cfg["seeds_for_report"]]
        md = final_report(seeds)
        (ROOT / "artifacts" / "report_final.md").write_text(md, encoding="utf-8")
        print(md)
        return
    if "--ablation" in sys.argv:
        seeds = [int(s) for s in cfg["seeds_for_report"]]
        md = ablation_report(seeds)
        (ROOT / "artifacts" / "report_W09_ablation.md").write_text(md, encoding="utf-8")
        print(md)
        return
    seeds = [int(s) for s in (sys.argv[1].split(",") if len(sys.argv) > 1 else cfg["seeds_for_report"])]
    summ, pair, grp = summary_table(seeds), paired_bootstrap(seeds), group_table(seeds)
    md = to_markdown(seeds, summ, pair, grp)
    (ROOT / "artifacts" / "report_L1.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
