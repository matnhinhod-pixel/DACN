"""sampling.py — Candidate pool (mask) và negative sampling.

Candidate pool = tập video được xếp hạng cho một user. Dạng MASK theo lô [B, N_video]
(True = được xếp hạng), dựng từ graph LỊCH SỬ của giai đoạn đang chấm → mọi thông tin
dùng để dựng pool (lượt xem, đăng ký) đều đã được split.py cắt trước mốc → không leakage.

Thêm pool mới = viết một hàm `_pool_<tên>(self, users)` và đăng ký vào POOL_REGISTRY,
rồi thêm tên vào `eval.candidate_scopes` trong YAML. Không phải sửa evaluate.py.

    global            : toàn bộ video (kết quả CHÍNH — không trần Recall, có item cold-start)
    enrolled_courses  : video thuộc khóa user đã đăng ký TRƯỚC mốc (kết quả PHỤ — trần ~84%)

Video ĐÃ XEM trong lịch sử luôn bị loại (`seen_mask`) — positive là LẦN ĐẦU xem.

negative sampling (cho BPR khi train GNN): video user CHƯA xem, lấy ngẫu nhiên đều từ pool
global, có seed. Negative lấy từ cùng pool với đánh giá chính (global).
"""

from __future__ import annotations

import torch

from src.graph.schema import COURSE, COURSE_CONTAINS_VIDEO, ENROLLED_IN, STUDENT, VIDEO, WATCHED


def _csr(src: torch.Tensor, dst: torch.Tensor, n_src: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Danh sách kề dạng CSR: hàng xóm của s = col[ptr[s]:ptr[s+1]]."""
    order = torch.argsort(src, stable=True)
    col = dst[order]
    ptr = torch.zeros(n_src + 1, dtype=torch.long)
    ptr[1:] = torch.cumsum(torch.bincount(src, minlength=n_src), 0)
    return ptr, col


def _rows_to_mask(ptr, col, rows: torch.Tensor, n_cols: int) -> torch.Tensor:
    """Mask [len(rows), n_cols]: True tại các hàng xóm của từng row."""
    mask = torch.zeros(len(rows), n_cols, dtype=torch.bool)
    starts, ends = ptr[rows], ptr[rows + 1]
    lens = ends - starts
    if lens.sum() == 0:
        return mask
    r = torch.repeat_interleave(torch.arange(len(rows)), lens)
    offs = torch.arange(int(lens.sum())) - torch.repeat_interleave(torch.cumsum(lens, 0) - lens, lens)
    mask[r, col[torch.repeat_interleave(starts, lens) + offs]] = True
    return mask


class CandidatePools:
    """Dựng mask pool + mask đã xem cho một graph lịch sử."""

    def __init__(self, history_graph):
        g = history_graph
        self.n_users = g[STUDENT].num_nodes
        self.n_items = g[VIDEO].num_nodes
        w = g[WATCHED].edge_index
        self._seen = _csr(w[0], w[1], self.n_users)
        e = g[ENROLLED_IN].edge_index
        self._enrolled = _csr(e[0], e[1], self.n_users)
        c = g[COURSE_CONTAINS_VIDEO].edge_index
        self._course_video = torch.zeros(g[COURSE].num_nodes, self.n_items)
        self._course_video[c[0], c[1]] = 1.0

    def seen_mask(self, users: torch.Tensor) -> torch.Tensor:
        """True = video user đã xem trong lịch sử → PHẢI loại khỏi xếp hạng."""
        return _rows_to_mask(*self._seen, users, self.n_items)

    def _pool_global(self, users: torch.Tensor) -> torch.Tensor:
        return torch.ones(len(users), self.n_items, dtype=torch.bool)

    def _pool_enrolled_courses(self, users: torch.Tensor) -> torch.Tensor:
        uc = _rows_to_mask(*self._enrolled, users, self._course_video.size(0)).float()
        return (uc @ self._course_video) > 0

    def pool_mask(self, users: torch.Tensor, scope: str) -> torch.Tensor:
        """True = được xếp hạng. Đã loại video đã xem."""
        if scope not in POOL_REGISTRY:
            raise KeyError(f"Pool '{scope}' chưa đăng ký. Có: {list(POOL_REGISTRY)}")
        return getattr(self, POOL_REGISTRY[scope])(users) & ~self.seen_mask(users)

    def users_with_enrollment(self) -> torch.Tensor:
        """User có ≥1 khóa đăng ký trong lịch sử (pool enrolled_courses khác rỗng)."""
        ptr = self._enrolled[0]
        return torch.nonzero(ptr[1:] > ptr[:-1]).flatten()


POOL_REGISTRY = {
    "global": "_pool_global",
    "enrolled_courses": "_pool_enrolled_courses",
}


def sample_negatives(pos_users: torch.Tensor, seen_pairs: torch.Tensor, num_items: int,
                     num_neg: int = 1, generator: torch.Generator | None = None,
                     max_rounds: int = 20) -> torch.Tensor:
    """Lấy num_neg video âm (user CHƯA xem) cho mỗi positive.

    Args:
        pos_users: [P] user của từng cạnh positive.
        seen_pairs: [2, S] mọi cặp (user, video) user đã xem — negative không được trùng.
        num_items: số video (pool global).
    Returns:
        [P, num_neg] index video âm.
    """
    key_seen = torch.unique(seen_pairs[0] * num_items + seen_pairs[1])
    users = pos_users.repeat_interleave(num_neg)
    neg = torch.randint(num_items, (len(users),), generator=generator)
    for _ in range(max_rounds):
        bad = torch.isin(users * num_items + neg, key_seen)
        if not bad.any():
            break
        neg[bad] = torch.randint(num_items, (int(bad.sum()),), generator=generator)
    assert not torch.isin(users * num_items + neg, key_seen).any(), "Negative trùng positive"
    return neg.view(-1, num_neg)
