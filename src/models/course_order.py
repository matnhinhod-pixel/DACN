"""course_order.py — Baseline tuần tự: gợi ý video kế tiếp theo thứ tự giáo trình.

QUAN TRỌNG: đây là baseline MẠNH. Trong MOOC, video tiếp theo thường gần như
xác định theo thứ tự khóa học. Rất có thể baseline này khó đánh bại — nếu
R-GCN không vượt được nó thì phải thành thật báo cáo (đó cũng là một phát hiện).

Không có baseline này, hội đồng sẽ hỏi ngay: "sao không so với thứ tự khóa học?"

Cách cho điểm (từ graph LỊCH SỬ, prepare()):
    1. last = video user xem GẦN NHẤT (edge_time lớn nhất).
    2. Chọn MỘT khóa chứa `last` (mỗi video nằm TB 2,27 khóa), ưu tiên:
       khóa user đã đăng ký > khóa user đã xem nhiều video nhất > course index nhỏ nhất.
    3. Video ĐỨNG SAU `last` trong khóa đó: điểm = 1 / (chapter_rank - rank_last)
       → video kế tiếp = 1, cách 2 vị trí = 0,5, ...
    4. Phá hòa (mọi video khác): EPS × độ phổ biến chuẩn hóa (≤ EPS, nhỏ hơn mọi điểm ở bước 3)
       → baseline = "thứ tự khóa học, hết thì theo độ phổ biến". Ghi rõ trong báo cáo.
"""

from __future__ import annotations

from typing import Sequence

import torch

from src.graph.schema import COURSE, COURSE_CONTAINS_VIDEO, ENROLLED_IN, STUDENT, VIDEO, WATCHED

from .base import BaseRecommender

EPS = 1e-3  # trọng số phá hòa bằng độ phổ biến; điểm thứ tự nhỏ nhất = 1/N_video_trong_khóa > EPS


class CourseOrderRecommender(BaseRecommender):
    name = "course_order"

    def __init__(self):
        self._rank: torch.Tensor | None = None       # [C, N] chapter_rank (0 = không thuộc khóa)
        self._user_course: torch.Tensor | None = None  # [U] khóa được chọn (-1 = không có)
        self._user_last_rank: torch.Tensor | None = None  # [U] rank của video gần nhất
        self._pop: torch.Tensor | None = None

    def fit(self, train_graph, train_edges=None) -> None:
        # Không có tham số học — thứ tự khóa là tri thức tĩnh; lịch sử nạp ở prepare().
        self.prepare(train_graph)

    def prepare(self, history_graph) -> None:
        g = history_graph
        n_u, n_v, n_c = g[STUDENT].num_nodes, g[VIDEO].num_nodes, g[COURSE].num_nodes
        self.num_items = n_v

        # Thứ tự video trong từng khóa
        c = g[COURSE_CONTAINS_VIDEO]
        rank = torch.zeros(n_c, n_v)
        rank[c.edge_index[0], c.edge_index[1]] = c.edge_attr.float()
        self._rank = rank
        in_course = rank > 0  # [C, N]

        # Video xem gần nhất của từng user
        w = g[WATCHED]
        src, dst, t = w.edge_index[0], w.edge_index[1], w.edge_time
        # KHÔNG dùng `last[src] = dst` với chỉ số trùng: PyTorch không đảm bảo thứ tự ghi
        # → kết quả đổi giữa các lần chạy (đã gặp 2026-11-11). Tính tường minh:
        # thời điểm lớn nhất của user; hòa thời điểm → video index lớn nhất (xác định).
        t_max = torch.full((n_u,), torch.iinfo(torch.long).min, dtype=torch.long)
        t_max = t_max.scatter_reduce(0, src, t, reduce="amax")
        is_last = t == t_max[src]
        last = torch.full((n_u,), -1, dtype=torch.long)
        last = last.scatter_reduce(0, src[is_last], dst[is_last], reduce="amax")

        # Số video user đã xem trong từng khóa: [U, C]
        seen = torch.zeros(n_u, n_v)
        seen[src, dst] = 1.0
        seen_per_course = seen @ in_course.float().T
        enrolled = torch.zeros(n_u, n_c, dtype=torch.bool)
        e = g[ENROLLED_IN].edge_index
        enrolled[e[0], e[1]] = True

        has_last = last >= 0
        cand = torch.zeros(n_u, n_c, dtype=torch.bool)  # khóa chứa video gần nhất
        cand[has_last] = in_course[:, last[has_last]].T
        # Ưu tiên: đăng ký (×10^6) > số video đã xem (≤ 4098) > course index nhỏ (trừ phần nhỏ)
        prio = (cand.float() * (1 + enrolled.float() * 1e6 + seen_per_course)
                - torch.arange(n_c).float() * 1e-6)
        prio[~cand] = -1.0
        best = prio.argmax(1)
        best[~cand.any(1)] = -1
        self._user_course = best
        lr = torch.zeros(n_u)
        ok = best >= 0
        lr[ok] = rank[best[ok], last[ok]]
        self._user_last_rank = lr

        pop = torch.bincount(dst, minlength=n_v).float()
        self._pop = pop / (pop.max() + 1)  # < 1

    def score_batch(self, user_idx: torch.Tensor) -> torch.Tensor:
        user_idx = torch.as_tensor(user_idx).long()
        out = EPS * self._pop.unsqueeze(0).expand(len(user_idx), -1).clone()
        c = self._user_course[user_idx]
        ok = c >= 0
        if ok.any():
            r = self._rank[c[ok]]                       # [b, N]
            gap = r - self._user_last_rank[user_idx[ok]].unsqueeze(1)
            after = (r > 0) & (gap > 0)
            out[ok] += torch.where(after, 1.0 / gap.clamp(min=1), torch.zeros_like(gap))
        return out

    def anchor(self, user: int) -> tuple[int, int]:
        """(khóa được chọn, chapter_rank của video gần nhất) — điểm neo của gợi ý; (-1, 0) nếu không có.
        Dùng để GIẢI THÍCH danh sách "Học tiếp" ở demo; không đổi cách cho điểm."""
        c = int(self._user_course[user])
        return c, int(self._user_last_rank[user]) if c >= 0 else 0

    def score(self, student_id, candidate_items: Sequence) -> list[float]:
        s = self.score_batch(torch.tensor([int(student_id)]))[0]
        return [float(s[int(i)]) for i in candidate_items]
