"""explain.py — Giải thích gợi ý ở HAI mức (W06). Thiết kế chốt: docs/methodology.md "Explainability".

Không tuyên bố giải thích "faithful" nếu chưa đo fidelity.

1) CORRECTNESS: đường giải thích có THẬT trong graph LỊCH SỬ của giai đoạn đang chấm (đúng graph model
   dùng để ra gợi ý; test = train + val). Bốn loại đường (độ dài ≤ 3):
       P1 concept     : student –watched→ v′ –covers→ c ←covers– v
       P2 cùng khóa   : student –watched→ v′ ←contains– k –contains→ v
       P3 đăng ký     : student –enrolled_in→ k –contains→ v
       P4 cộng tác    : student –watched→ v′ ←watched– s′ –watched→ v      (s′ ≠ student)
   `PathFinder` liệt kê; `verify_path` kiểm ĐỘC LẬP trên edge_index (không dùng lại bộ liệt kê —
   tự kiểm bằng chính nó thì đúng theo định nghĩa, vô nghĩa).

2) FIDELITY (deletion test, task 3): xóa các cạnh trong đường (cả hai chiều) rồi chấm lại.

Một cạnh = (edge_type XUÔI, src, dst), vd (WATCHED, s, v′). Cạnh ngược rev_* luôn đi kèm (split.py thêm
cạnh ngược cho mọi quan hệ) — verify_path đòi CẢ HAI chiều tồn tại.
"""

from __future__ import annotations

import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path as FsPath

ROOT = FsPath(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.graph.schema import COURSE_CONTAINS_VIDEO, ENROLLED_IN, VIDEO_COVERS_CONCEPT, WATCHED  # noqa: E402

PATH_TYPES = ("P1_concept", "P2_same_course", "P3_enrolled", "P4_collaborative")


@dataclass(frozen=True)
class Path:
    kind: str
    student: int
    video: int
    edges: tuple  # ((edge_type, src, dst), ...) theo quan hệ XUÔI

    @property
    def via(self) -> tuple:
        """Các node trung gian (để viết câu giải thích): v′, concept/khóa, s′…"""
        k = self.kind
        e = self.edges
        if k == "P1_concept":
            return (("video", e[0][2]), ("concept", e[1][2]))
        if k == "P2_same_course":
            return (("video", e[0][2]), ("course", e[1][1]))
        if k == "P3_enrolled":
            return (("course", e[0][2]),)
        return (("video", e[0][2]), ("student", e[1][1]))


def rev_type(et: tuple) -> tuple:
    return (et[2], "rev_" + et[1], et[0])


class PathFinder:
    """Danh sách kề dựng MỘT lần từ graph lịch sử → liệt kê đường student → video."""

    def __init__(self, graph):
        def adj(et, flip=False):
            d = defaultdict(set)
            a, b = graph[et].edge_index.tolist()
            for x, y in (zip(b, a) if flip else zip(a, b)):
                d[x].add(y)
            return d

        self.watched = adj(WATCHED)                         # student → video
        self.watchers = adj(WATCHED, flip=True)             # video → student
        self.concepts = adj(VIDEO_COVERS_CONCEPT)           # video → concept
        self.courses = adj(COURSE_CONTAINS_VIDEO, flip=True)  # video → khóa
        self.enrolled = adj(ENROLLED_IN)                    # student → khóa

    def find_paths(self, s: int, v: int, kinds=PATH_TYPES) -> dict[str, list[Path]]:
        out = {k: [] for k in kinds}
        hist = sorted(self.watched.get(s, ()))
        cv, kv, wv = self.concepts.get(v, set()), self.courses.get(v, set()), self.watchers.get(v, set())
        for vp in hist:
            if vp == v:
                continue
            if "P1_concept" in out:
                for c in sorted(self.concepts.get(vp, set()) & cv):
                    out["P1_concept"].append(Path("P1_concept", s, v, (
                        (WATCHED, s, vp), (VIDEO_COVERS_CONCEPT, vp, c), (VIDEO_COVERS_CONCEPT, v, c))))
            if "P2_same_course" in out:
                for k in sorted(self.courses.get(vp, set()) & kv):
                    out["P2_same_course"].append(Path("P2_same_course", s, v, (
                        (WATCHED, s, vp), (COURSE_CONTAINS_VIDEO, k, vp), (COURSE_CONTAINS_VIDEO, k, v))))
            if "P4_collaborative" in out:
                for sp in sorted((self.watchers.get(vp, set()) & wv) - {s}):
                    out["P4_collaborative"].append(Path("P4_collaborative", s, v, (
                        (WATCHED, s, vp), (WATCHED, sp, vp), (WATCHED, sp, v))))
        if "P3_enrolled" in out:
            for k in sorted(self.enrolled.get(s, set()) & kv):
                out["P3_enrolled"].append(Path("P3_enrolled", s, v, (
                    (ENROLLED_IN, s, k), (COURSE_CONTAINS_VIDEO, k, v))))
        return out


def sample_paths(paths: dict[str, list[Path]], per_type: int, seed: int) -> dict[str, list[Path]]:
    """Chọn NGẪU NHIÊN ≤ per_type đường mỗi loại (không chọn đường 'đẹp' trước — tránh thiên lệch)."""
    rng = random.Random(seed)
    return {k: (rng.sample(p, per_type) if len(p) > per_type else list(p)) for k, p in paths.items()}


def _has_edge(graph, et: tuple, a: int, b: int) -> bool:
    ei = graph[et].edge_index
    return bool(((ei[0] == a) & (ei[1] == b)).any())


def verify_path(graph, path: Path) -> bool:
    """CORRECTNESS, kiểm độc lập trên edge_index: mọi cạnh có thật CẢ HAI chiều, các cạnh nối liền,
    đường đi từ path.student tới path.video."""
    # 1) mỗi cạnh tồn tại xuôi + ngược
    for et, a, b in path.edges:
        if et not in graph.edge_types or not _has_edge(graph, et, a, b):
            return False
        r = rev_type(et)
        if r not in graph.edge_types or not _has_edge(graph, r, b, a):
            return False
    # 2) nối liền: đi theo cạnh vô hướng, mỗi bước phải chạm node hiện tại
    cur = ("student", path.student)
    for et, a, b in path.edges:
        src, dst = (et[0], a), (et[2], b)
        if cur == src:
            cur = dst
        elif cur == dst:
            cur = src
        else:
            return False
    return cur == ("video", path.video)


def path_edges_both_directions(path: Path) -> dict[tuple, list[tuple[int, int]]]:
    """{edge_type: [(src, dst), ...]} gồm cả chiều ngược — đầu vào cho deletion test (task 3)."""
    out = defaultdict(list)
    for et, a, b in path.edges:
        out[et].append((a, b))
        out[rev_type(et)].append((b, a))
    return dict(out)


def remove_edges(graph, edges: dict[tuple, list[tuple[int, int]]]):
    """Bản sao NÔNG của graph, bỏ các cạnh chỉ định (graph gốc không đổi)."""
    g = graph.clone()
    for et, pairs in edges.items():
        ei = g[et].edge_index
        n = int(max(ei.max().item() if ei.numel() else 0, max(max(p) for p in pairs))) + 1
        key = ei[0] * n + ei[1]
        drop = torch.tensor([a * n + b for a, b in pairs], dtype=key.dtype)
        keep = ~torch.isin(key, drop)
        n_e = ei.size(1)
        for attr in list(g[et].keys()):
            val = g[et][attr]
            if attr == "edge_index":
                g[et][attr] = val[:, keep]
            elif torch.is_tensor(val) and val.dim() == 1 and val.size(0) == n_e:  # edge_time, edge_attr
                g[et][attr] = val[keep]
    return g


def fidelity_score(model, student, video, path, graph):
    """Deletion test (W06 task 3) — chưa cài."""
    raise NotImplementedError


# ---------------------------------------------------------------------------------------------------
# CLI: python src/eval/explain.py  → correctness trên top-K gợi ý thật (tham số: model_rgcn.yaml → explain)
# ---------------------------------------------------------------------------------------------------
def load_explain_setup(root):
    """Nạp split, model được giải thích, chọn user mẫu + top-K gợi ý (cùng cách xếp hạng evaluate.py)."""
    import yaml

    from src.eval.analysis import load_gnn, ranks_and_topk

    cfg = yaml.safe_load(open(root / "configs/model_rgcn.yaml", encoding="utf-8"))
    ex = cfg["explain"]
    sp = torch.load(root / cfg["splits_dir"] / "split.pt", weights_only=False)
    g = sp["graphs"][ex["phase"]]
    model, _ = load_gnn(root / "artifacts" / ex["model_run"], sp["graphs"]["train"])
    warm = sp["warm"][ex["phase"]].long().sort().values
    gen = torch.Generator().manual_seed(int(ex["seed"]))
    users = warm[torch.randperm(len(warm), generator=gen)[:int(ex["n_users"])]].sort().values
    _, top = ranks_and_topk(model, g, users)
    recs = [(int(u), int(v)) for u, row in zip(users.tolist(), top[:, :int(ex["top_k"])].tolist()) for v in row]
    return cfg, ex, sp, g, model, recs


def main():
    torch.set_num_threads(1)
    cfg, ex, sp, g, model, recs = load_explain_setup(ROOT)
    finder = PathFinder(g)
    kinds = tuple(ex["path_types"])
    n_any, counts, has, n_checked, n_bad = 0, {k: [] for k in kinds}, {k: 0 for k in kinds}, 0, 0
    for i, (s, v) in enumerate(recs):
        paths = finder.find_paths(s, v, kinds)
        n_any += any(paths.values())
        for k in kinds:
            counts[k].append(len(paths[k]))
            has[k] += bool(paths[k])
        for ps in sample_paths(paths, int(ex["paths_per_type"]), seed=int(ex["seed"]) + i).values():
            for p in ps:
                n_checked += 1
                n_bad += not verify_path(g, p)
    n = len(recs)
    print(f"\n== Correctness: {ex['model_run']} · {ex['phase']} · {n} gợi ý ({n // int(ex['top_k'])} user × "
          f"top-{ex['top_k']}) ==")
    print(f"  gợi ý có ≥ 1 đường (bất kỳ loại): {n_any}/{n} = {n_any / n:.1%}")
    for k in kinds:
        c = torch.tensor(counts[k], dtype=torch.float)
        print(f"  {k:17s} có đường: {has[k]:4d}/{n} = {has[k] / n:6.1%} · số đường/gợi ý: "
              f"median {c.median():.0f}, max {c.max():.0f}")
    print(f"  đường được chọn thử (≤ {ex['paths_per_type']}/loại): {n_checked} · verify_path SAI: {n_bad}")
    assert n_bad == 0, "có đường giải thích KHÔNG có thật trong graph lịch sử"


if __name__ == "__main__":
    main()
