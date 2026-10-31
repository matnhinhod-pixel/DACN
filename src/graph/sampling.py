"""sampling.py — Negative sampling và neighbor sampling.

negative sampling: với mỗi cặp positive (student, video thật xem),
lấy video sinh viên CHƯA xem làm negative để tính loss (BPR/BCE).

Chú ý: negative phải lấy từ CÙNG candidate pool với lúc đánh giá, nếu không
train và eval lệch nhau.
"""

from __future__ import annotations


def sample_negatives(student_id, positives, candidate_pool, num_neg, seed=42):
    """Lấy num_neg video âm (chưa xem) cho một sinh viên.

    TODO:
        - negatives = random pick từ candidate_pool \\ positives(student)
        - đảm bảo không trùng positive
    """
    raise NotImplementedError


def build_candidate_pool(student_id, enrolled_courses, graph, scope="enrolled_courses"):
    """Xác định tập video được xếp hạng cho một sinh viên.

    scope = 'enrolled_courses': video thuộc khóa đã đăng ký + liên quan (pool hẹp)
    scope = 'global': toàn bộ video (khó hơn nhiều)
    Ghi rõ scope đã chọn trong báo cáo — nó ảnh hưởng lớn tới metric.
    """
    raise NotImplementedError
