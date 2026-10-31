"""explain.py — Giải thích gợi ý ở HAI mức (W06).

Không tuyên bố giải thích "faithful" nếu chưa đo fidelity.

1) CORRECTNESS: đường giải thích có THẬT trong train graph không.
   vd: student --attempted--> question --tests--> concept <--covers-- video_gợi_ý
   → "gợi ý video này vì nó dạy concept bạn còn yếu (làm sai ở question X)".

2) FIDELITY (deletion test): xóa các cạnh trong đường giải thích rồi chấm lại.
   Điểm gợi ý tụt càng nhiều → giải thích càng faithful (đường đó thực sự
   là lý do model đưa ra gợi ý, không phải path đẹp ngẫu nhiên).
"""

from __future__ import annotations


def find_explanation_path(model, student, video, graph):
    """Tìm đường liên kết student -> ... -> video trong train graph.

    TODO:
        - duyệt graph tìm path ngắn qua concept (hoặc course)
        - trả về list cạnh + kiểm tra mọi cạnh CÓ THẬT trong train graph
    """
    raise NotImplementedError


def fidelity_score(model, student, video, path, graph):
    """Deletion test: so điểm trước/sau khi xóa các cạnh trong path.

    TODO:
        base = model.score(student, [video])
        graph' = graph bỏ các cạnh trong path
        new = model.re_score(student, video, graph')
        return base - new      # càng lớn càng faithful
    """
    raise NotImplementedError
