"""base.py — Interface CHUNG cho mọi model.

Mọi model (Popularity, Course-order, LightGCN, R-GCN...) kế thừa lớp này và
cài fit() + score(). Nhờ đó evaluate.py gọi được tất cả theo cùng một cách
→ đảm bảo so sánh công bằng.

Vòng đời một lần đánh giá (src/eval/evaluate.py):
    model.fit(train_graph, train_edges)   # học MỘT lần trên train
    model.prepare(history_graph)          # nạp lịch sử của giai đoạn đang chấm (val / test)
    model.score_batch(user_idx)           # [B, N_video] điểm, càng cao càng nên gợi ý

Model KHÔNG biết candidate pool và KHÔNG tự loại video đã xem — evaluate.py làm
việc đó chung cho mọi model (cùng pool, cùng filtering).

Quy ước index: user/video là index trong graph (xem data/processed/id_maps.json).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import torch


class BaseRecommender(ABC):
    """Lớp cơ sở. Mọi model xếp hạng kế thừa và cài fit + score (hoặc score_batch)."""

    name: str = "base"
    num_items: int | None = None  # số video; đặt trong fit()/prepare()

    @abstractmethod
    def fit(self, train_graph, train_edges) -> None:
        """Học từ dữ liệu train.

        train_graph: HeteroData message-passing của train (split.pt → graphs["train"]).
        train_edges: cạnh nhãn (supervision) [2, E] (student, video) — model không cần thì bỏ qua.
        """
        ...

    def prepare(self, history_graph) -> None:
        """Nạp graph LỊCH SỬ của giai đoạn đang chấm (val: train · test: train+val).

        Mặc định không làm gì. Model dùng lịch sử (Popularity, Course-order, GNN) ghi đè.
        KHÔNG học lại tham số ở đây — chỉ cập nhật ngữ cảnh.
        """
        if self.num_items is None and "video" in history_graph.node_types:
            self.num_items = history_graph["video"].num_nodes

    @abstractmethod
    def score(self, student_id, candidate_items: Sequence) -> list[float]:
        """Trả về điểm cho từng item trong candidate_items (cùng thứ tự)."""
        ...

    def score_batch(self, user_idx: torch.Tensor) -> torch.Tensor:
        """Điểm cho MỌI video của một lô user → tensor [B, num_items].

        Mặc định gọi score() từng user (chậm nhưng đúng). Model nhanh nên ghi đè bằng
        phép toán vector. evaluate.py chỉ gọi hàm này.
        """
        assert self.num_items is not None, "Chưa biết num_items — gọi prepare() trước"
        items = list(range(self.num_items))
        rows = [torch.tensor(self.score(int(u), items), dtype=torch.float32) for u in user_idx]
        return torch.stack(rows) if rows else torch.empty(0, self.num_items)
