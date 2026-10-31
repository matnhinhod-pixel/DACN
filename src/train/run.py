"""run.py — Entrypoint train/đánh giá một model.

Dùng được cả local (debug trên subset nhỏ) lẫn Kaggle (chạy GPU thật).
    python src/train/run.py --model rgcn --config configs/model_rgcn.yaml
"""

from __future__ import annotations

import argparse

# Bảng tra model: thêm model mới chỉ cần đăng ký một dòng ở đây.
MODEL_REGISTRY = {
    "popularity": "src.models.popularity.PopularityRecommender",
    "content_based": "src.models.content_based.ContentBasedRecommender",
    "course_order": "src.models.course_order.CourseOrderRecommender",
    "lightgcn": "src.models.lightgcn.LightGCNRecommender",
    "rgcn": "src.models.rgcn.RGCNRecommender",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODEL_REGISTRY))
    parser.add_argument("--config", default="configs/model_rgcn.yaml")
    args = parser.parse_args()
    # TODO:
    #   - load config, load hetero_graph.pt, load splits
    #   - khởi tạo model theo MODEL_REGISTRY[args.model]
    #   - model.fit(...) ; evaluate_model(...) ; ghi metrics.json + experiment_log.md
    raise NotImplementedError


if __name__ == "__main__":
    main()
