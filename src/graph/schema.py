"""schema.py — Định nghĩa TẬP TRUNG node types và edge types của graph.

Mọi module khác (etl, models, eval) import từ đây thay vì hardcode tên.
Lý do: khi đổi schema (bật Vòng 2, thêm edge), chỉ sửa MỘT nơi.

Quy ước PyG HeteroData:
    - node type: một chuỗi, vd "student", "video"
    - edge type: tuple (src, relation, dst), vd ("student", "watched", "video")
"""

from __future__ import annotations

# ---- Node types Vòng 1 (MVP) — chốt W02: course lên Vòng 1, question xuống Vòng 2 ----
STUDENT = "student"
VIDEO = "video"
CONCEPT = "concept"
COURSE = "course"

# ---- Node type Vòng 2 ----
QUESTION = "question"

# ---- Edge types Vòng 1 ----
WATCHED = (STUDENT, "watched", VIDEO)
VIDEO_COVERS_CONCEPT = (VIDEO, "covers", CONCEPT)
ENROLLED_IN = (STUDENT, "enrolled_in", COURSE)  # chỉ cạnh có enroll_time < mốc train
COURSE_CONTAINS_VIDEO = (COURSE, "contains", VIDEO)

ROUND1_NODES = [STUDENT, VIDEO, CONCEPT, COURSE]
ROUND1_EDGES = [WATCHED, VIDEO_COVERS_CONCEPT, ENROLLED_IN, COURSE_CONTAINS_VIDEO]

# ---- Edge types Vòng 2 ----
ATTEMPTED = (STUDENT, "attempted", QUESTION)
QUESTION_TESTS_CONCEPT = (QUESTION, "tests", CONCEPT)
CONCEPT_PREREQUISITE = (CONCEPT, "prerequisite_of", CONCEPT)

ROUND2_NODES = [QUESTION]
ROUND2_EDGES = [ATTEMPTED, QUESTION_TESTS_CONCEPT, CONCEPT_PREREQUISITE]

# ---- Edge SUY RA (không lưu trong hetero_graph.pt; model tự dựng khi bật cờ) ----
# Từ COURSE_CONTAINS_VIDEO + chapter_rank: video → video kế tiếp trong cùng khóa (W05, 2026-11-13).
# Nội dung tĩnh, không chứa hành vi sinh viên → không leakage. Bật: model_rgcn.yaml `next_in_course`.
NEXT_IN_COURSE = (VIDEO, "next_in_course", VIDEO)
PREV_IN_COURSE = (VIDEO, "prev_in_course", VIDEO)

# ---- Edge đích (target) để train/đánh giá recommendation ----
# Đồ án gợi ý VIDEO học tiếp theo → cạnh đích là WATCHED.
TARGET_EDGE = WATCHED


def active_schema(round2_enabled: bool = False):
    """Trả về (nodes, edges) đang bật, tùy Vòng 2 có được kích hoạt không."""
    nodes = list(ROUND1_NODES)
    edges = list(ROUND1_EDGES)
    if round2_enabled:
        nodes += ROUND2_NODES
        edges += ROUND2_EDGES
    return nodes, edges
