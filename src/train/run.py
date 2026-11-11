"""run.py — Entrypoint train/đánh giá một model.

Dùng được cả local (baseline) lẫn Kaggle (GNN trên GPU).
    python src/train/run.py --model popularity --config configs/model_rgcn.yaml

Luồng:
    split.pt → model.fit(train-graph, nhãn train) → evaluate_model trên val và test
    (mỗi giai đoạn dùng graph lịch sử RIÊNG, chỉ warm user) → artifacts/<model>/
        metrics.json            mean + CI 95% cho mọi pool, kèm config/seed/git commit
        per_user_<phase>.parquet  metric từng user (bootstrap, RQ3, cold-start — không chạy lại model)
    + một dòng vào experiment_log.md (test · pool global · @5).
"""

from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import yaml  # noqa: E402

from src.eval.evaluate import evaluate_model  # noqa: E402

# Bảng tra model: thêm model mới chỉ cần đăng ký một dòng ở đây.
MODEL_REGISTRY = {
    "popularity": "src.models.popularity.PopularityRecommender",
    "content_based": "src.models.content_based.ContentBasedRecommender",
    "course_order": "src.models.course_order.CourseOrderRecommender",
    "lightgcn": "src.models.lightgcn.LightGCNRecommender",
    "rgcn": "src.models.rgcn.RGCNRecommender",
}


def load_model(name: str, cfg: dict):
    module, cls = MODEL_REGISTRY[name].rsplit(".", 1)
    klass = getattr(importlib.import_module(module), cls)
    try:
        return klass(cfg.get("model", {})) if name in ("lightgcn", "rgcn", "content_based") else klass()
    except TypeError:
        return klass()


def git_commit() -> str:
    try:
        h = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "HEAD"], cwd=ROOT) != 0
        return h + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def append_log(model: str, cfg_note: str, seed: int, s: dict, note: str) -> None:
    log = ROOT / "experiment_log.md"
    row = (f"| {date.today().isoformat()} | {model} | {cfg_note} | {seed} | "
           f"{s['recall@5']:.4f} | {s['ndcg@5']:.4f} | {s['hitrate@5']:.4f} | {note} |\n")
    lines = log.read_text(encoding="utf-8").splitlines(keepends=True)
    # chèn ngay sau dòng cuối của bảng (dòng bắt đầu bằng '|')
    last = max(i for i, ln in enumerate(lines) if ln.startswith("|"))
    lines.insert(last + 1, row)
    log.write_text("".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODEL_REGISTRY))
    parser.add_argument("--config", default="configs/model_rgcn.yaml")
    parser.add_argument("--no-log", action="store_true", help="không ghi experiment_log.md")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(ROOT / args.config, encoding="utf-8"))
    ev, seed = cfg["eval"], int(cfg.get("seed", 42))
    torch.manual_seed(seed)

    sp = torch.load(ROOT / cfg["splits_dir"] / "split.pt", weights_only=False)
    model = load_model(args.model, cfg)

    t0 = time.time()
    model.fit(sp["graphs"]["train"], sp["targets"]["train_sup"])
    t_fit = time.time() - t0

    out = ROOT / cfg["artifacts_dir"] / args.model
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for phase in ("val", "test"):
        per_user, summary = evaluate_model(
            model, sp["graphs"][phase], sp["targets"][phase], sp["warm"][phase],
            k_values=ev["k_values"], scopes=ev["candidate_scopes"],
            batch_size=int(ev.get("eval_batch_size", 256)),
            bootstrap_samples=int(ev.get("bootstrap_samples", 1000)), seed=seed)
        per_user.to_parquet(out / f"per_user_{phase}.parquet", index=False)
        results[phase] = summary

    meta = {"model": args.model, "config": args.config, "seed": seed, "git": git_commit(),
            "date": date.today().isoformat(), "fit_seconds": round(t_fit, 2),
            "total_seconds": round(time.time() - t0, 2),
            "n_warm_users": {p: int(len(sp["warm"][p])) for p in ("val", "test")},
            "eval": ev, "results": results}
    (out / "metrics.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n== {args.model} (seed {seed}, {meta['total_seconds']} giây) ==")
    for phase, summ in results.items():
        for scope, s in summ.items():
            ci = s["recall@10_ci95"]
            print(f"  {phase:4s} {scope:17s} n={s['n_users']:4d}  "
                  f"R@5={s['recall@5']:.4f} R@10={s['recall@10']:.4f} [{ci[0]:.4f}, {ci[1]:.4f}] "
                  f"R@20={s['recall@20']:.4f} N@10={s['ndcg@10']:.4f} H@10={s['hitrate@10']:.4f} "
                  f"trần={s['recall_ceiling']:.3f} cover@10={s['item_coverage@10']:.3f}")
    if not args.no_log:
        append_log(args.model, "test · pool global · warm", seed, results["test"]["global"],
                   "(tự động — điền nhận xét)")


if __name__ == "__main__":
    main()
