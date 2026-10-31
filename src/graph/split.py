"""split.py — Temporal split chống leakage.

NGUYÊN TẮC (đọc kỹ trước khi viết logic):
1. Chia theo THỜI GIAN, không ngẫu nhiên. train = sớm nhất, test = muộn nhất.
2. Dùng một mốc thời gian toàn cục (percentile của timestamp), KHÔNG chia
   per-user theo thứ tự (per-user leave-last-out dễ gây lệch với long-tail).
3. Tách message-passing edges vs supervision edges trong TRAIN:
   cạnh làm nhãn train không được dùng để lan truyền thông tin.

Chạy test_split_leakage.py SAU khi cài xong, phải PASS.
"""

from __future__ import annotations

import argparse


def temporal_split(interactions, train_ratio, val_ratio, seed=42):
    """Chia interactions theo mốc thời gian.

    Args:
        interactions: bảng có cột (student, video, timestamp), đã sort theo time.
        train_ratio, val_ratio: tỷ lệ; test = 1 - train - val.
    Returns:
        dict {train, val, test} — mỗi phần là tập cạnh (student, video, t).

    TODO (bạn tự viết):
        - Tính t_train = quantile(timestamp, train_ratio)
        - Tính t_val   = quantile(timestamp, train_ratio + val_ratio)
        - train = t < t_train ; val = t_train <= t < t_val ; test = t >= t_val
        - ASSERT: max(train.t) <= min(val.t) <= min(test.t)  <-- chống leakage
    """
    raise NotImplementedError("Viết logic temporal split — xem docstring")


def split_message_supervision(train_edges, disjoint_train_ratio, seed=42):
    """Tách cạnh train thành message-passing và supervision.

    supervision = cạnh dùng làm NHÃN khi train (positive để tính loss).
    message = cạnh dùng để GNN lan truyền thông tin.
    Hai tập này PHẢI rời nhau, nếu không model nhìn thấy đáp án.

    TODO (bạn tự viết):
        - Lấy ngẫu nhiên disjoint_train_ratio cạnh làm supervision
        - Phần còn lại làm message-passing
        - ASSERT: giao của hai tập = rỗng
    """
    raise NotImplementedError("Viết logic tách message/supervision — xem docstring")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/split.yaml")
    args = parser.parse_args()
    # TODO: load config, đọc interactions.parquet, gọi 2 hàm trên, lưu ra splits/
    raise NotImplementedError


if __name__ == "__main__":
    main()
