"""schema.py — Định nghĩa TẬP TRUNG node types và edge types của graph.

Mọi module khác (etl, models, eval) import từ đây thay vì hardcode tên.
Lý do: khi đổi schema (bật Vòng 2, thêm edge), chỉ sửa MỘT nơi.

Quy ước PyG HeteroData:
    - node type: một chuỗi, vd "student", "video"
    - edge type: tuple (src, relation, dst), vd ("student", "watched", "video")
"""

from __future__ import annotations

# ---- Node types Vòng 1 (MVP) ----
STUDENT = "student"
VIDEO = "video"
QUESTION = "question"
CONCEPT = "concept"

# ---- Node type Vòng 2 ----
COURSE = "course"

# ---- Edge types Vòng 1 ----
WATCHED = (STUDENT, "watched", VIDEO)
ATTEMPTED = (STUDENT, "attempted", QUESTION)
VIDEO_COVERS_CONCEPT = (VIDEO, "covers", CONCEPT)
QUESTION_TESTS_CONCEPT = (QUESTION, "tests", CONCEPT)

ROUND1_NODES = [STUDENT, VIDEO, QUESTION, CONCEPT]
ROUND1_EDGES = [WATCHED, ATTEMPTED, VIDEO_COVERS_CONCEPT, QUESTION_TESTS_CONCEPT]

# ---- Edge types Vòng 2 ----
ENROLLED_IN = (STUDENT, "enrolled_in", COURSE)
COURSE_CONTAINS_VIDEO = (COURSE, "contains", VIDEO)
CONCEPT_PREREQUISITE = (CONCEPT, "prerequisite_of", CONCEPT)

ROUND2_NODES = [COURSE]
ROUND2_EDGES = [ENROLLED_IN, COURSE_CONTAINS_VIDEO, CONCEPT_PREREQUISITE]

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
