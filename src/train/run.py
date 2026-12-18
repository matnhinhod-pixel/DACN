"""run.py — Entrypoint train/đánh giá một model.

Dùng cho mọi model; toàn bộ kết quả của dự án chạy local trên CPU.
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
    "sasrec": "src.models.sasrec.SASRecRecommender",
}


def load_model(name: str, cfg: dict):
    module, cls = MODEL_REGISTRY[name].rsplit(".", 1)
    klass = getattr(importlib.import_module(module), cls)
    try:
        return klass(cfg.get("model", {})) if name in ("lightgcn", "rgcn", "content_based", "sasrec") else klass()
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
    parser.add_argument("--epochs", type=int, default=None, help="ghi đè train.epochs (smoke-test)")
    parser.add_argument("--seed", type=int, default=None, help="ghi đè seed (chạy nhiều seed)")
    parser.add_argument("--tag", default="", help="hậu tố thư mục artifacts, vd 'smoke', 's1'")
    parser.add_argument("--set", action="append", default=[], metavar="KHÓA=GIÁ_TRỊ",
                        help="ghi đè config, vd --set train.hard_neg_ratio=0.5 (lặp được)")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(ROOT / args.config, encoding="utf-8"))
    for kv in args.set:
        key, val = kv.split("=", 1)
        *path, leaf = key.split(".")
        node = cfg
        for p in path:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(val)  # "0.5" → 0.5, "true" → True
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.epochs is not None:
        cfg.setdefault("train", {})["epochs"] = args.epochs
    ev, seed = cfg["eval"], int(cfg.get("seed", 42))
    if cfg.get("train", {}).get("deterministic", False):
        # Nhiều luồng CPU / kernel GPU không xác định → cùng seed ra số khác (đã đo 2026-11-13)
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(seed)

    sp = torch.load(ROOT / cfg["splits_dir"] / "split.pt", weights_only=False)
    model = load_model(args.model, cfg)

    t0 = time.time()
    if getattr(model, "uses_validation", False):
        # early stopping cần val; TEST không bao giờ vào fit()
        val = (sp["graphs"]["val"], sp["targets"]["val"], sp["warm"]["val"])
        model.fit(sp["graphs"]["train"], sp["targets"]["train_sup"], val=val,
                  train_config={**cfg.get("train", {}), "seed": seed})
    else:
        model.fit(sp["graphs"]["train"], sp["targets"]["train_sup"])
    t_fit = time.time() - t0

    name = getattr(model, "name", args.model) + (f"_{args.tag}" if args.tag else "")
    out = ROOT / cfg["artifacts_dir"] / name
    out.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "encoder") and model.encoder is not None:
        torch.save(model.encoder.state_dict(), out / "model.pt")  # gitignored
    results = {}
    for phase in ("val", "test"):
        per_user, summary = evaluate_model(
            model, sp["graphs"][phase], sp["targets"][phase], sp["warm"][phase],
            k_values=ev["k_values"], scopes=ev["candidate_scopes"],
            batch_size=int(ev.get("eval_batch_size", 256)),
            bootstrap_samples=int(ev.get("bootstrap_samples", 1000)), seed=seed)
        per_user.to_parquet(out / f"per_user_{phase}.parquet", index=False)
        results[phase] = summary

    meta = {"model": args.model, "config": args.config, "overrides": args.set,
            "seed": seed, "git": git_commit(),
            "date": date.today().isoformat(), "fit_seconds": round(t_fit, 2),
            "total_seconds": round(time.time() - t0, 2),
            "n_warm_users": {p: int(len(sp["warm"][p])) for p in ("val", "test")},
            "eval": ev, "results": results,
            "model_config": cfg.get("model") if getattr(model, "uses_validation", False) else None,
            "train_config": cfg.get("train") if getattr(model, "uses_validation", False) else None,
            "train_summary": getattr(model, "train_summary", None),
            "train_history": getattr(model, "history", None) or None}
    (out / "metrics.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n== {name} (seed {seed}, {meta['total_seconds']} giây) ==")
    if meta["train_summary"]:
        print(f"  train: {meta['train_summary']}")
    for phase, summ in results.items():
        for scope, s in summ.items():
            ci = s["recall@10_ci95"]
            print(f"  {phase:4s} {scope:17s} n={s['n_users']:4d}  "
                  f"R@5={s['recall@5']:.4f} R@10={s['recall@10']:.4f} [{ci[0]:.4f}, {ci[1]:.4f}] "
                  f"R@20={s['recall@20']:.4f} N@10={s['ndcg@10']:.4f} H@10={s['hitrate@10']:.4f} "
                  f"trần={s['recall_ceiling']:.3f} cover@10={s['item_coverage@10']:.3f}")
    if not args.no_log:
        append_log(name, "test · pool global · warm", seed, results["test"]["global"],
                   "(tự động — điền nhận xét)")


if __name__ == "__main__":
    main()
