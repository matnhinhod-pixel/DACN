"""report.py — Tổng hợp bảng L1 từ artifacts (KHÔNG chạy lại model).

    python src/eval/report.py                    # in bảng + ghi artifacts/report_L1.md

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


def group_table(seeds: list[int]) -> pd.DataFrame:
    groups = {
        "lịch sử 1–5 video": lambda u: u.n_history <= 5,
        "lịch sử 6–10": lambda u: (u.n_history > 5) & (u.n_history <= 10),
        "lịch sử 11–20": lambda u: (u.n_history > 10) & (u.n_history <= 20),
        "lịch sử >20": lambda u: u.n_history > 20,
        "GT có video chưa ai xem": lambda u: u.n_gt_cold_item > 0,
        "GT toàn video đã có người xem": lambda u: u.n_gt_cold_item == 0,
        "có khóa đăng ký": lambda u: u.has_enrollment,
        "không có khóa đăng ký": lambda u: ~u.has_enrollment.astype(bool),
    }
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


def main():
    cfg = yaml.safe_load(open(ROOT / "configs/model_rgcn.yaml", encoding="utf-8"))
    seeds = [int(s) for s in (sys.argv[1].split(",") if len(sys.argv) > 1 else cfg["seeds_for_report"])]
    summ, pair, grp = summary_table(seeds), paired_bootstrap(seeds), group_table(seeds)
    md = to_markdown(seeds, summ, pair, grp)
    (ROOT / "artifacts" / "report_L1.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
