"""test_split_leakage.py — CHỐT CHẶN chống rò rỉ thời gian. BẮT BUỘC PASS ở W03.

Hai test đầu là bất biến tự chứa (chạy ngay, không cần dữ liệu thật): chúng
định nghĩa RÕ "leakage là gì" bằng code. Hai test cuối gắn với split thật —
bỏ skip khi split.py đã cài xong.

Đây là câu trả lời cho câu hỏi hiểm của hội đồng: "làm sao chắc không leakage?"
"""

import pytest


def _max_time(edges):
    return max(t for (*_rest, t) in edges)


def _min_time(edges):
    return min(t for (*_rest, t) in edges)


def test_temporal_order_invariant():
    """Bất biến: mọi cạnh train phải SỚM HƠN mọi cạnh test."""
    train = [("u1", "v1", 10), ("u2", "v2", 20)]
    test = [("u3", "v3", 30), ("u1", "v4", 40)]
    assert _max_time(train) <= _min_time(test), "LEAKAGE: train có cạnh muộn hơn test"


def test_message_supervision_disjoint_invariant():
    """Bất biến: cạnh message-passing và cạnh supervision KHÔNG được giao nhau."""
    message = {("u1", "v1"), ("u2", "v2")}
    supervision = {("u3", "v3")}
    assert message.isdisjoint(supervision), "LEAKAGE: nhãn train lọt vào message-passing"


@pytest.mark.skip(reason="Bỏ skip khi split.py đã cài xong (W03)")
def test_real_split_temporal_order():
    """Với split thật: max(train.t) <= min(val.t) <= min(test.t)."""
    # from src.graph.split import temporal_split
    # splits = temporal_split(load_interactions(), 0.7, 0.15)
    # assert _max_time(splits["train"]) <= _min_time(splits["val"])
    # assert _max_time(splits["val"]) <= _min_time(splits["test"])
    raise NotImplementedError


@pytest.mark.skip(reason="Bỏ skip khi split.py đã cài xong (W03)")
def test_real_split_no_shared_supervision_in_message():
    """Với split thật: tập supervision train giao message train = rỗng."""
    raise NotImplementedError
