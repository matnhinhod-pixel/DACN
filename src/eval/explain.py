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

import json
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


class Fidelity:
    """Deletion test cho R-GCN trên MỘT graph lịch sử (W06 task 3).

    Làm việc trực tiếp trên cạnh "typed homogeneous" mà encoder nhận (model.typed_edges) → xóa cạnh =
    mask trên (edge_index, edge_type), KHÔNG dựng lại HeteroData (test chứng minh trùng remove_edges).

        delta_score(s, v, drop) : điểm <h_s, h_v> trước − sau khi xóa, tính trên ĐỒ THỊ CON 2 bước quanh
                                  {s, v} (2 lớp R-GCN → kết quả trùng chạy toàn graph; test chứng minh).
        rank_after(s, v, drop)  : thứ hạng của v (pool global, loại video đã xem trong graph GỐC — xóa cạnh là
                                  phản thực trên ĐẦU VÀO model, không đổi tập ứng viên) — chạy toàn graph.
        controls(path, n, rng)  : n lần xóa cùng số cạnh, CÙNG loại quan hệ, ngẫu nhiên trong vùng 2 bước của
                                  {s, v}, trừ cạnh của chính đường (mỗi cạnh xóa cả hai chiều).
    """

    def __init__(self, model, graph):
        from torch_geometric.utils import k_hop_subgraph

        from src.graph.sampling import CandidatePools

        self._khop = k_hop_subgraph
        self.model, self.graph = model, graph
        model.encoder.eval()
        ei, et, off = model.typed_edges(graph)
        self.ei, self.et, self.off = ei, et, off
        self.num_nodes = {nt: graph[nt].num_nodes for nt in model.node_types}
        self.N = sum(self.num_nodes.values())
        self.rel = {t: (0 if model.homogeneous else i) for i, t in enumerate(model.edge_types)}
        self.key = (et * self.N + ei[0]) * self.N + ei[1]
        with torch.no_grad():
            self.x0 = model.encoder.input_x(self.num_nodes)
        self.pools = CandidatePools(graph)
        self.homogeneous = model.homogeneous

    # ---- chỉ số chung ----
    def gid(self, ntype: str, i: int) -> int:
        return self.off[ntype] + int(i)

    def keys_of(self, edges: dict) -> torch.Tensor:
        """{edge_type: [(src, dst)]} (gồm cả chiều ngược) → khóa cạnh typed."""
        ks = []
        for et, pairs in edges.items():
            r = self.rel[et]
            for a, b in pairs:
                ks.append((r * self.N + self.gid(et[0], a)) * self.N + self.gid(et[2], b))
        return torch.tensor(ks, dtype=torch.long)

    def keep_mask(self, drop_keys: torch.Tensor) -> torch.Tensor:
        keep = ~torch.isin(self.key, drop_keys)
        assert int((~keep).sum()) == len(torch.unique(drop_keys)), "cạnh cần xóa không có trong graph"
        return keep

    # ---- chấm ----
    @torch.no_grad()
    def score(self, s: int, v: int, keep: torch.Tensor | None = None) -> float:
        """<h_s, h_v> trên đồ thị con 2 bước quanh {s, v} (sau khi bỏ cạnh ngoài keep)."""
        ei, et = (self.ei, self.et) if keep is None else (self.ei[:, keep], self.et[keep])
        tgt = torch.tensor([self.gid("student", s), self.gid("video", v)])
        subset, sub_ei, mapping, emask = self._khop(tgt, 2, ei, relabel_nodes=True, num_nodes=self.N)
        h = self.model.encoder.propagate(self.x0[subset], sub_ei, et[emask])
        return float((h[mapping[0]] * h[mapping[1]]).sum())

    @torch.no_grad()
    def rank(self, s: int, v: int, keep: torch.Tensor | None = None) -> int:
        """Thứ hạng (1 = đầu) của v trong pool global của s — chạy TOÀN graph, sort ổn định như evaluate.py."""
        ei, et = (self.ei, self.et) if keep is None else (self.ei[:, keep], self.et[keep])
        x = self.model.encoder.propagate(self.x0, ei, et)
        hv = x[self.off["video"]:self.off["video"] + self.num_nodes["video"]]
        sc = hv @ x[self.gid("student", s)]
        mask = self.pools.pool_mask(torch.tensor([s]), "global")[0]
        sc = sc.masked_fill(~mask, float("-inf"))
        order = torch.sort(sc, descending=True, stable=True).indices
        return int((order == v).nonzero()[0, 0]) + 1

    def region_edges(self, s: int, v: int) -> torch.Tensor:
        """Chỉ số cạnh thuộc ĐỒ THỊ TÍNH TOÁN của <h_s, h_v> với 2 lớp: cạnh có ĐÍCH ∈ {s, v} ∪ hàng xóm
        1 bước. (Cạnh chỉ nối các node ở bước 2 với nhau KHÔNG ảnh hưởng điểm → nếu lấy làm đối chứng thì
        đối chứng quá dễ, đường thắng giả — sửa 2026-11-15 sau smoke-test: median Δ đối chứng ≈ 0.)"""
        tgt = torch.tensor([self.gid("student", s), self.gid("video", v)])
        hop1 = self._khop(tgt, 1, self.ei, num_nodes=self.N)[0]
        return torch.isin(self.ei[1], hop1).nonzero().flatten()

    def controls(self, path: Path, n: int, rng: random.Random, region: torch.Tensor | None = None,
                 matched: bool = False) -> list:
        """n bộ cạnh ngẫu nhiên (cùng số cạnh, cùng loại quan hệ xuôi) → mỗi bộ: khóa xóa (cả 2 chiều).

        matched=False (đối chứng CHÍNH, chốt trước): mỗi cạnh ← cạnh cùng loại bất kỳ trong đồ thị tính toán.
        matched=True  (đối chứng CHẶT, thêm sau smoke-test 2026-11-15): cạnh của đường chạm student → cạnh cùng
            loại khác của CHÍNH student; chạm video → cạnh cùng loại khác của CHÍNH video; cạnh giữa → như trên.
            Tách "đường là lý do" khỏi "đường chỉ thắng vì chạm trực tiếp vào student/video".
        Không đủ cạnh ứng viên → trả về ít bộ hơn (có thể 0); KHÔNG xóa ít cạnh hơn đường (không công bằng).
        """
        region = self.region_edges(path.student, path.video) if region is None else region
        own = set(self.keys_of(path_edges_both_directions(path)).tolist())
        S, V = self.gid("student", path.student), self.gid("video", path.video)
        slots = []  # danh sách ứng viên cho TỪNG cạnh của đường
        for et, a, b in path.edges:
            r = self.rel[et]
            ga, gb = self.gid(et[0], a), self.gid(et[2], b)
            anchor = S if S in (ga, gb) else V if V in (ga, gb) else None
            if matched and anchor is not None:
                idx = ((self.et == r) & ((self.ei[0] == anchor) | (self.ei[1] == anchor))).nonzero().flatten()
            else:
                idx = region[self.et[region] == r]
            slots.append([i for i in idx.tolist() if int(self.key[i]) not in own])
        out = []
        for _ in range(n):
            ks, used = [], set()
            for (et, _, _), pool in zip(path.edges, slots):
                cand = [i for i in pool if i not in used]
                if not cand:
                    return out  # vùng quá nhỏ → ít đối chứng hơn (ghi nhận ở kết quả)
                i = rng.choice(cand)
                used.add(i)
                a, b = int(self.ei[0, i]), int(self.ei[1, i])
                rr = self.rel[rev_type(et)]
                ks += [int(self.key[i]), (rr * self.N + b) * self.N + a]
            out.append(torch.tensor(ks, dtype=torch.long))
        return out


def fidelity_of_path(fid: Fidelity, path: Path, n_controls: int, rng: random.Random,
                     base: float | None = None, with_rank: bool = True) -> dict:
    """Một dòng kết quả: Δscore của đường + Δscore của n đối chứng (+ thứ hạng sau khi xóa đường)."""
    s, v = path.student, path.video
    base = fid.score(s, v) if base is None else base
    keep = fid.keep_mask(fid.keys_of(path_edges_both_directions(path)))
    d_path = base - fid.score(s, v, keep)
    region = fid.region_edges(s, v)
    d_ctrl = [base - fid.score(s, v, fid.keep_mask(k)) for k in fid.controls(path, n_controls, rng, region)]
    d_strict = [base - fid.score(s, v, fid.keep_mask(k))
                for k in fid.controls(path, n_controls, rng, region, matched=True)]
    row = {"user": s, "video": v, "kind": path.kind, "n_edges": len(path.edges), "base_score": base,
           "delta": d_path, "ctrl_deltas": d_ctrl, "n_ctrl": len(d_ctrl),
           "strict_deltas": d_strict, "n_strict": len(d_strict)}
    if with_rank:
        row["rank_after"] = fid.rank(s, v, keep)
    return row


# ---------------------------------------------------------------------------------------------------
# CLI: python src/eval/explain.py  → correctness trên top-K gợi ý thật (tham số: model_rgcn.yaml → explain)
# ---------------------------------------------------------------------------------------------------
def untrained_like(model, train_graph, seed: int):
    """Sanity check (Adebayo et al. 2018): CÙNG kiến trúc/config, trọng số KHỞI TẠO NGẪU NHIÊN (không nạp)."""
    m = type(model)(model.config)
    torch.manual_seed(seed)
    m.build(train_graph)
    m.encoder.eval()
    return m


def sample_users(sp: dict, ex: dict) -> torch.Tensor:
    """n_users warm user ngẫu nhiên (seed explain.seed), đã sắp xếp. n nhỏ hơn → TẬP CON của mẫu n lớn
    (cùng hoán vị, lấy phần đầu) → so sánh được seed 42 (100 user) với seed khác (50 user)."""
    warm = sp["warm"][ex["phase"]].long().sort().values
    gen = torch.Generator().manual_seed(int(ex["seed"]))
    return warm[torch.randperm(len(warm), generator=gen)[:int(ex["n_users"])]].sort().values


def load_explain_setup(root, run: str | None = None, n_users: int | None = None):
    """Nạp split, model được giải thích, chọn user mẫu + top-K gợi ý (cùng cách xếp hạng evaluate.py).

    run / n_users: ghi đè `explain.model_run` / `explain.n_users` (task 5 — độ vững qua seed). Mẫu user và RNG
    chọn đường vẫn theo `explain.seed` → giữa các seed model chỉ MODEL đổi.
    """
    import yaml

    from src.eval.analysis import load_gnn, ranks_and_topk

    cfg = yaml.safe_load(open(root / "configs/model_rgcn.yaml", encoding="utf-8"))
    ex = cfg["explain"]
    if run:
        ex["model_run"] = run
    if n_users:
        ex["n_users"] = n_users
    sp = torch.load(root / cfg["splits_dir"] / "split.pt", weights_only=False)
    g = sp["graphs"][ex["phase"]]
    model, _ = load_gnn(root / "artifacts" / ex["model_run"], sp["graphs"]["train"])
    users = sample_users(sp, ex)
    _, top = ranks_and_topk(model, g, users)
    # (user, video, thứ hạng trước khi xóa = vị trí trong top-K, 1..K)
    recs = [(int(u), int(v), j + 1) for u, row in zip(users.tolist(), top[:, :int(ex["top_k"])].tolist())
            for j, v in enumerate(row)]
    return cfg, ex, sp, g, model, recs


def same_sig(df, sig: dict) -> bool:
    """Chữ ký cấu hình trong file kết quả khớp lần chạy hiện tại? Khóa mới thêm sau (vd 'untrained') mà
    file cũ thiếu → coi là giá trị mặc định False (file ghi trước khi có khóa đó)."""
    old = {**{k: False for k in sig}, **json.loads(df["sig"].iloc[0])}
    return old == sig


def binom_sf(k: int, n: int, p: float) -> float:
    """P(X ≥ k), X ~ Binomial(n, p) — kiểm % faithful có vượt mức ngẫu nhiên p không (không cần scipy).

    Tính trong KHÔNG GIAN LOG (lgamma + log-sum-exp): comb(n, i) với n ~ 4.000 vượt giới hạn float
    (lỗi OverflowError ở lần chạy đầy đủ 2026-11-21 — smoke-test ~100 đường không lộ).
    """
    from math import exp, lgamma, log
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    lp, lq = log(p), log(1 - p)
    terms = [lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) + i * lp + (n - i) * lq for i in range(k, n + 1)]
    m = max(terms)
    return float(min(1.0, exp(m) * sum(exp(t - m) for t in terms)))


def summarize_fidelity(df, q: float, top_k: int, seed: int, ctrl: str = "ctrl") -> "pd.DataFrame":  # noqa: F821
    """Bảng theo loại đường. ctrl='ctrl' (đối chứng chính) | 'strict' (khớp vị trí). Chỉ tính đường có đối chứng."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)
    col, ncol = ("ctrl_deltas", "n_ctrl") if ctrl == "ctrl" else ("strict_deltas", "n_strict")
    rows = []
    for kind, d0 in [*df.groupby("kind"), ("TẤT CẢ", df)]:
        d = d0[d0[ncol] > 0]
        if d.empty:
            rows.append({"loại đường": kind, "số đường": 0, "có đối chứng": f"0/{len(d0)}"})
            continue
        thr = d[col].map(lambda c: float(np.quantile(c, q)))
        faithful = (d.delta > thr).to_numpy()
        gap = (d.delta - d[col].map(np.mean)).to_numpy()
        bs = gap[rng.integers(0, len(gap), size=(2000, len(gap)))].mean(axis=1)
        row = {"loại đường": kind, "số đường": len(d), "có đối chứng": f"{len(d)}/{len(d0)}",
               "% faithful": faithful.mean(),
               f"p (> {1 - q:.0%} ngẫu nhiên)": binom_sf(int(faithful.sum()), len(d), 1 - q),
               "median Δscore đường": float(np.median(d.delta)),
               "median Δscore đối chứng": float(np.median(d[col].map(np.mean))),
               "TB (đường − đối chứng)": gap.mean(), "CI95 thấp": np.percentile(bs, 2.5),
               "CI95 cao": np.percentile(bs, 97.5)}
        if "rank_after" in d:
            row[f"% rơi khỏi top-{top_k}"] = float((d.rank_after > top_k).mean())
            row["median Δrank"] = float(np.median(d.rank_after - d.rank_before))
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------
# Task 4 — đường giải thích TỐT NHẤT mỗi gợi ý (theo Δscore ĐÃ ĐO) + câu giải thích
# ---------------------------------------------------------------------------------------------------
TEMPLATES = {
    "P1_concept": "Gợi ý «{v}» vì bạn đã xem «{vp}» — cùng concept «{c}».",
    "P2_same_course": "Gợi ý «{v}» vì nó cùng khóa «{k}» với «{vp}» bạn đã xem.",
    "P3_enrolled": "Gợi ý «{v}» vì nó thuộc khóa «{k}» bạn đã đăng ký.",
    "P4_collaborative": "Gợi ý «{v}» vì người học khác cũng xem «{vp}» như bạn đã xem video này.",
}


def load_names(root) -> dict:
    """Tên hiển thị theo index graph (tên gốc tiếng Trung — dịch để W07). Video: 2 tầng cuối của title_path."""
    import pandas as pd

    nd = root / "data/interim/nodes"
    v = pd.read_parquet(nd / "video.parquet").sort_values("idx")

    def short(tp, t):
        parts = [p.strip() for p in str(tp).split("/") if p.strip()]
        s = " / ".join(dict.fromkeys(parts[-2:])) if parts else str(t)
        return s if len(s) <= 60 else s[:57] + "…"

    return {"video": [short(a, b) for a, b in zip(v.title_path, v.title)],
            "concept": pd.read_parquet(nd / "concept.parquet").sort_values("idx").concept_name.tolist(),
            "course": pd.read_parquet(nd / "course.parquet").sort_values("idx").name.tolist()}


def describe(path: Path, names: dict) -> str:
    via = dict(path.via)
    return TEMPLATES[path.kind].format(
        v=names["video"][path.video], vp=names["video"][via["video"]] if "video" in via else "",
        c=names["concept"][via["concept"]] if "concept" in via else "",
        k=names["course"][via["course"]] if "course" in via else "")


def best_paths(df, q: float) -> "pd.DataFrame":  # noqa: F821
    """Mỗi gợi ý (user, video): đường có Δscore lớn nhất + nó có faithful (chính / chặt) không."""
    import numpy as np

    d = df.copy()
    d["faithful"] = d.delta > d.ctrl_deltas.map(lambda c: float(np.quantile(c, q)) if len(c) else np.inf)
    d["faithful_strict"] = d.delta > d.strict_deltas.map(lambda c: float(np.quantile(c, q)) if len(c) else np.inf)
    d["has_strict"] = d.n_strict > 0
    d["beat_main"] = [int((np.asarray(c) < x).sum()) for c, x in zip(d.ctrl_deltas, d.delta)]
    d["beat_strict"] = [int((np.asarray(c) < x).sum()) for c, x in zip(d.strict_deltas, d.delta)]
    return d.loc[d.groupby(["user", "video"]).delta.idxmax()].reset_index(drop=True)


def best_summary(best_a, best_b, n_recs: int) -> "pd.DataFrame":  # noqa: F821
    """Đường tốt nhất: model đã train vs chưa train (cùng cách chọn → trừ hiệu ứng chọn lọc)."""
    import numpy as np
    import pandas as pd

    rows = []
    for name, b in [("ĐÃ train", best_a), ("CHƯA train (sanity)", best_b)]:
        s = b[b.has_strict]
        row = {"model": name, "gợi ý có đường": f"{len(b)}/{n_recs}",
               "% faithful (chính)": b.faithful.mean(), "% faithful (chặt)": s.faithful_strict.mean(),
               **{f"loại = {k}": float((b.kind == k).mean()) for k in PATH_TYPES}}
        if "rank_after" in b:  # Δscore > 0 nhưng thứ hạng KHÔNG tụt: đường đẩy cả nhóm video xuống, không riêng v
            row["% Δscore>0 mà hạng không tụt"] = float(((b.delta > 0) & (b.rank_after <= b.rank_before)).mean())
        rows.append(row)
    # chênh ghép cặp theo gợi ý (cùng gợi ý, cùng cách chọn) + CI bootstrap
    m = best_a.merge(best_b, on=["user", "video"], suffixes=("_a", "_b"))
    rng = np.random.default_rng(42)
    for col, label in [("faithful", "chính"), ("faithful_strict", "chặt")]:
        mm = m if col == "faithful" else m[m.has_strict_a & m.has_strict_b]
        d = (mm[col + "_a"].astype(float) - mm[col + "_b"].astype(float)).to_numpy()
        bs = d[rng.integers(0, len(d), size=(2000, len(d)))].mean(axis=1)
        rows.append({"model": f"CHÊNH (train − chưa train), {label}", "gợi ý có đường": f"{len(d)} cặp",
                     f"% faithful ({label})": d.mean(),
                     "CI95": f"[{np.percentile(bs, 2.5):.3f}; {np.percentile(bs, 97.5):.3f}]"})
    return pd.DataFrame(rows).fillna("")


def write_best(ex: dict, recs: list, chosen: list, md_table, tag: str = "") -> None:
    """Ghép kết quả fidelity với đường đã chọn (dựng lại, xác định theo seed) → artifacts/explain_examples_W06{tag}.md."""
    import pandas as pd

    q = float(ex["faithful_quantile"])
    a = pd.read_parquet(ROOT / "artifacts" / f"explain_fidelity{tag}.parquet")
    b = pd.read_parquet(ROOT / "artifacts" / f"explain_fidelity{tag}_untrained.parquet")
    for d in (a, b):
        assert len(d) == len(chosen) and all(
            (r.user, r.video, r.kind) == (p.student, p.video, p.kind) for r, (_, p) in zip(d.itertuples(), chosen)), \
            "kết quả fidelity không khớp danh sách đường dựng lại — cấu hình explain đã đổi?"
    a["path"] = [p for _, p in chosen]
    best_a, best_b = best_paths(a, q), best_paths(b, q)
    names = load_names(ROOT)
    summ = best_summary(best_a, best_b, len(recs))

    # mọi gợi ý (kể cả gợi ý không có đường) theo thứ tự user → vị trí trong top-K
    bmap = {(r.user, r.video): r for r in best_a.itertuples()}
    lines = []
    for s, v, pos in recs:
        r = bmap.get((s, v))
        head = f"- **user {s} · #{pos}** — "
        if r is None:
            lines.append(head + f"«{names['video'][v]}»: không có đường ≤ 3 bước → gợi ý dựa trên tín hiệu xa hơn, "
                         "KHÔNG giải thích được bằng đường.")
            continue
        warn = "" if r.faithful and (r.faithful_strict or not r.has_strict) else " ⚠ độ tin cậy thấp"
        strict = f"{r.beat_strict}/{len(r.strict_deltas)} đối chứng chặt" if r.has_strict else "không có đối chứng chặt"
        lines.append(head + describe(r.path, names)
                     + f"  \n  *Bằng chứng:* xóa đường này làm điểm giảm {r.delta:.3f} — lớn hơn {r.beat_main}/"
                     f"{len(r.ctrl_deltas)} đối chứng chính, {strict}; thứ hạng #{pos} → #{r.rank_after}.{warn}")
    n_ex = 4 * int(ex["top_k"])
    md = ("# Giải thích gợi ý W06 — tự sinh bởi `src/eval/explain.py --best`\n\n"
          f"Model `{ex['model_run']}` · {ex['phase']} · {len(recs)} gợi ý. Mỗi gợi ý: đường có Δscore ĐO ĐƯỢC lớn nhất "
          f"trong ≤ {ex['paths_per_type']} đường ngẫu nhiên/loại. Chọn theo Δscore rồi kiểm faithful trên cùng dữ liệu "
          "→ thiên lệch chọn lọc → áp DÙNG cách chọn cho model CHƯA train làm mốc: chỉ phần CHÊNH là đáng tin.\n\n"
          "## Thống kê đường tốt nhất\n\n" + md_table(summ)
          + f"\n\n## Ví dụ ({n_ex} gợi ý đầu — 4 user × top-{ex['top_k']}; tên gốc tiếng Trung, dịch ở W07)\n\n"
          + "\n".join(lines[:n_ex]) + "\n")
    (ROOT / "artifacts" / f"explain_examples_W06{tag}.md").write_text(md, encoding="utf-8")
    best_a.drop(columns=["path"]).to_parquet(ROOT / "artifacts" / f"explain_best{tag}.parquet", index=False)
    print(md)


def compare_with_sanity(a, b, q: float, seed: int) -> "pd.DataFrame":  # noqa: F821
    """% faithful của model đã train (a) vs chưa train (b) trên CÙNG đường; bootstrap theo gợi ý."""
    import numpy as np
    import pandas as pd

    assert (a[["user", "video", "kind"]].to_numpy() == b[["user", "video", "kind"]].to_numpy()).all(), \
        "hai file không cùng đường — không ghép cặp được"
    rng = np.random.default_rng(seed)

    def faithful(d, col, ncol):
        thr = d[col].map(lambda c: float(np.quantile(c, q)) if len(c) else np.nan)
        return (d.delta > thr).astype(float).where(d[ncol] > 0)

    rows = []
    for col, ncol, name in [("ctrl_deltas", "n_ctrl", "CHÍNH"), ("strict_deltas", "n_strict", "CHẶT")]:
        fa, fb = faithful(a, col, ncol), faithful(b, col, ncol)
        m = fa.notna() & fb.notna()
        d = pd.DataFrame({"rec": a.user.astype(str) + "_" + a.video.astype(str), "kind": a.kind,
                          "fa": fa, "fb": fb})[m]
        d["diff"] = d.fa - d.fb
        for kind, gk in [*d.groupby("kind"), ("TẤT CẢ", d)]:
            per = gk.groupby("rec")["diff"].agg(["sum", "count"])
            S, C = per["sum"].to_numpy(), per["count"].to_numpy()
            idx = rng.integers(0, len(S), size=(2000, len(S)))
            bs = S[idx].sum(axis=1) / C[idx].sum(axis=1)
            rows.append({"đối chứng": name, "loại đường": kind, "số đường": len(gk),
                         "% faithful ĐÃ train": gk.fa.mean(), "% faithful CHƯA train": gk.fb.mean(),
                         "chênh": gk["diff"].mean(), "CI95 thấp": np.percentile(bs, 2.5),
                         "CI95 cao": np.percentile(bs, 97.5)})
    return pd.DataFrame(rows)


def seed_table(pairs: dict, q: float, seed: int) -> "pd.DataFrame":  # noqa: F821
    """Task 5 — độ vững qua seed. pairs: {seed model: (df đã train, df chưa train)} trên CÙNG đường.

    Mỗi seed: chênh % faithful (train − chưa train) đối chứng chính / chặt + CI (bootstrap theo gợi ý, như
    compare_with_sanity) + chênh của đường TỐT NHẤT (ghép cặp theo gợi ý). Dòng cuối: mean ± std qua seed và số
    seed có CI > 0 (kết luận "partial fidelity" chỉ giữ nếu dấu ổn định qua seed).
    """
    import numpy as np
    import pandas as pd

    rows = []
    for s, (a, b) in pairs.items():
        t = compare_with_sanity(a, b, q, seed).set_index(["đối chứng", "loại đường"])
        m = best_paths(a, q).merge(best_paths(b, q), on=["user", "video"], suffixes=("_a", "_b"))
        d = (m.faithful_a.astype(float) - m.faithful_b.astype(float)).to_numpy()
        bs = d[np.random.default_rng(seed).integers(0, len(d), size=(2000, len(d)))].mean(axis=1)
        row = {"seed": s, "số đường": int(t.loc[("CHÍNH", "TẤT CẢ"), "số đường"])}
        for c in ("CHÍNH", "CHẶT"):
            r = t.loc[(c, "TẤT CẢ")]
            row |= {f"{c} đã train": r["% faithful ĐÃ train"], f"{c} chưa train": r["% faithful CHƯA train"],
                    f"{c} chênh": r["chênh"], f"{c} CI thấp": r["CI95 thấp"], f"{c} CI cao": r["CI95 cao"]}
        row |= {"tốt nhất chênh": d.mean(), "tốt nhất CI thấp": np.percentile(bs, 2.5),
                "tốt nhất CI cao": np.percentile(bs, 97.5)}
        rows.append(row)
    df = pd.DataFrame(rows)
    num = df.drop(columns=["seed"])
    summ = {"seed": "mean ± std", **{c: f"{num[c].mean():.3f} ± {num[c].std(ddof=1):.3f}" for c in num.columns}}
    for c in ("CHÍNH", "CHẶT", "tốt nhất"):
        summ[f"{c} CI thấp"] = f"{int((df[f'{c} CI thấp'] > 0).sum())}/{len(df)} seed CI > 0"
        summ[f"{c} CI cao"] = ""
    summ["số đường"] = f"{int(num['số đường'].sum())} (tổng)"
    return pd.concat([df.astype(object), pd.DataFrame([summ])], ignore_index=True)


def main():
    import argparse
    import time

    import pandas as pd

    from src.eval.report import md_table

    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="chỉ chạy N gợi ý đầu (smoke-test)")
    ap.add_argument("--no-rank", action="store_true", help="bỏ Δrank (chạy toàn graph, chậm)")
    ap.add_argument("--skip-fidelity", action="store_true", help="chỉ correctness")
    ap.add_argument("--tag", default="", help="hậu tố file kết quả, vd '_untrained'")
    ap.add_argument("--untrained", action="store_true",
                    help="sanity check: GIỮ gợi ý/đường của model đã train, CHẤM bằng model chưa train")
    ap.add_argument("--save-every", type=int, default=250, help="lưu tạm sau mỗi N đường")
    ap.add_argument("--stop-after", type=int, default=None, help="(kiểm thử) dừng sau N đường như bị ngắt")
    ap.add_argument("--best", action="store_true",
                    help="task 4: đường tốt nhất mỗi gợi ý + câu giải thích (cần parquet đã train + chưa train)")
    ap.add_argument("--compare", action="store_true",
                    help="so % faithful model đã train vs CHƯA train trên CÙNG đường (cần cả hai parquet)")
    ap.add_argument("--run", default=None, help="ghi đè explain.model_run (vd rgcn_wd0_s1 — task 5)")
    ap.add_argument("--n-users", type=int, default=None, help="ghi đè explain.n_users")
    ap.add_argument("--seeds", action="store_true",
                    help="task 5: bảng độ vững qua seed từ explain_fidelity_s{seed}[_untrained].parquet "
                         "(seed 42 = file gốc, cắt về CÙNG --n-users user, mặc định 50)")
    args = ap.parse_args()
    if args.seeds:
        import yaml
        cfg = yaml.safe_load(open(ROOT / "configs/model_rgcn.yaml", encoding="utf-8"))
        ex = cfg["explain"] | {"n_users": args.n_users or 50}
        sp = torch.load(ROOT / cfg["splits_dir"] / "split.pt", weights_only=False)
        keep = set(sample_users(sp, ex).tolist())
        pairs = {}
        for s in cfg["seeds_for_report"]:
            tag = "" if f"rgcn_wd0_s{s}" == ex["model_run"] else f"_s{s}"
            a, b = (pd.read_parquet(ROOT / "artifacts" / f"explain_fidelity{tag}{u}.parquet") for u in ("", "_untrained"))
            a, b = a[a.user.isin(keep)].reset_index(drop=True), b[b.user.isin(keep)].reset_index(drop=True)
            assert a.user.nunique() >= 0.9 * len(keep), f"seed {s}: thiếu user mẫu — file chạy với n_users khác?"
            pairs[s] = (a, b)
        t = seed_table(pairs, float(ex["faithful_quantile"]), int(ex["seed"]))
        md = (f"# Độ vững explainability qua seed (W06 task 5) — tự sinh bởi `src/eval/explain.py --seeds`\n\n"
              f"R-GCN `rgcn_wd0_s{{seed}}` · {ex['phase']} · CÙNG {len(keep)} user × top-{ex['top_k']} (mẫu seed "
              f"{ex['seed']}; seed 42 cắt từ 100 user) · ≤ {ex['paths_per_type']} đường/loại/gợi ý · "
              f"{ex['n_random_controls']} đối chứng. Chênh = % faithful đã train − chưa train (sanity, khởi tạo bằng "
              "seed train của run), CI 95% bootstrap theo gợi ý. 'tốt nhất' = đường Δscore lớn nhất mỗi gợi ý.\n\n"
              + md_table(t) + "\n")
        (ROOT / "artifacts" / "explain_W06_seeds.md").write_text(md, encoding="utf-8")
        print(md)
        return
    # --compare / --best đọc cặp file theo tag GỐC: explain_fidelity{tag}.parquet + {tag}_untrained.parquet
    if args.compare:
        import yaml
        ex = yaml.safe_load(open(ROOT / "configs/model_rgcn.yaml", encoding="utf-8"))["explain"]
        a = pd.read_parquet(ROOT / "artifacts" / f"explain_fidelity{args.tag}.parquet")
        b = pd.read_parquet(ROOT / "artifacts" / f"explain_fidelity{args.tag}_untrained.parquet")
        t = compare_with_sanity(a, b, float(ex["faithful_quantile"]), int(ex["seed"]))
        md = ("# Sanity check W06 — model ĐÃ train vs CHƯA train (Adebayo et al. 2018), CÙNG đường/đối chứng\n\n"
              "% faithful = Δscore > phân vị 90% đối chứng. Chênh = train − chưa train, ghép cặp theo đường; CI 95% "
              "bootstrap theo GỢI Ý (các đường của một gợi ý không độc lập).\n\n" + md_table(t) + "\n")
        (ROOT / "artifacts" / f"explain_W06{args.tag}_sanity.md").write_text(md, encoding="utf-8")
        print(md)
        return
    torch.set_num_threads(1)
    cfg, ex, sp, g, model, recs = load_explain_setup(ROOT, args.run, args.n_users)
    recs = recs[:args.limit] if args.limit else recs
    finder = PathFinder(g)
    kinds = tuple(ex["path_types"])
    n_any, counts, has, n_checked, n_bad = 0, {k: [] for k in kinds}, {k: 0 for k in kinds}, 0, 0
    chosen = []
    for i, (s, v, _) in enumerate(recs):
        paths = finder.find_paths(s, v, kinds)
        n_any += any(paths.values())
        for k in kinds:
            counts[k].append(len(paths[k]))
            has[k] += bool(paths[k])
        for ps in sample_paths(paths, int(ex["paths_per_type"]), seed=int(ex["seed"]) + i).values():
            for p in ps:
                n_checked += 1
                n_bad += not verify_path(g, p)
                chosen.append((i, p))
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
    if args.skip_fidelity:
        return
    if args.best:
        write_best(ex, recs, chosen, md_table, args.tag)
        return

    # ---- FIDELITY (deletion test) — lưu dần + chạy tiếp được ----
    # Mỗi đường có RNG RIÊNG (seed chung, chỉ số đường) → chạy tiếp sau khi ngắt cho kết quả Y HỆT chạy một mạch.
    out_pq = ROOT / "artifacts" / f"explain_fidelity{args.tag}.parquet"
    part = ROOT / "artifacts" / f"explain_fidelity{args.tag}.partial.parquet"
    sig = {"model_run": ex["model_run"], "n_paths": len(chosen), "limit": args.limit, "no_rank": args.no_rank,
           "seed": int(ex["seed"]), "n_ctrl": int(ex["n_random_controls"]), "untrained": args.untrained}
    if args.untrained:
        # gợi ý + đường đã chọn ở trên (từ model ĐÃ train) giữ nguyên; chỉ đổi model dùng để chấm điểm
        # khởi tạo bằng seed TRAIN của chính run đó (= điểm xuất phát trước khi train; s42 → 42 như cũ)
        init_seed = int(json.loads((ROOT / "artifacts" / ex["model_run"] / "metrics.json").read_text())["seed"])
        model = untrained_like(model, sp["graphs"]["train"], init_seed)
        print("  [sanity] chấm bằng R-GCN CHƯA train (cùng kiến trúc, khởi tạo seed "
              f"{init_seed}) trên CÙNG gợi ý/đường", flush=True)
    rows, done_all = [], False
    if out_pq.exists():
        old = pd.read_parquet(out_pq)
        if len(old) == len(chosen) and same_sig(old, sig):
            rows, done_all = old.drop(columns=["sig"]).to_dict("records"), True
            print(f"  [đã có] {out_pq.name} đủ {len(rows)} đường, khớp cấu hình → chỉ tổng hợp lại", flush=True)
    if not done_all and part.exists():
        old = pd.read_parquet(part)
        if len(old) and same_sig(old, sig):
            rows = old.drop(columns=["sig"]).to_dict("records")
            print(f"  [chạy tiếp] đã có {len(rows)}/{len(chosen)} đường trong {part.name}", flush=True)
        else:
            print(f"  [bỏ] {part.name} không khớp cấu hình hiện tại → chạy lại từ đầu", flush=True)

    def save(rs, path):
        d = pd.DataFrame(rs)
        d["sig"] = json.dumps(sig, sort_keys=True)
        d.to_parquet(path, index=False)

    fid = None if done_all else Fidelity(model, g)
    base, t0, start = {}, time.time(), len(rows)
    for j in range(start, len(chosen)):
        i, p = chosen[j]
        s, v, pos = recs[i]
        if (s, v) not in base:
            base[(s, v)] = fid.score(s, v)
        rng = random.Random(int(ex["seed"]) * 1_000_003 + j)
        row = fidelity_of_path(fid, p, int(ex["n_random_controls"]), rng, base[(s, v)], with_rank=not args.no_rank)
        row["rank_before"] = pos
        rows.append(row)
        if args.stop_after and j + 1 >= args.stop_after:
            print(f"  [kiểm thử] dừng ở {j + 1} như bị ngắt", flush=True)
            return
        if (j + 1) % args.save_every == 0:
            save(rows, part)
            el, done = time.time() - t0, j + 1 - start
            print(f"  fidelity {j + 1}/{len(chosen)} · {el:.0f}s · còn ~{el / done * (len(chosen) - j - 1):.0f}s"
                  " · đã lưu", flush=True)
    if not done_all:
        save(rows, out_pq)
        part.unlink(missing_ok=True)
    df = pd.DataFrame(rows)
    q, k, sd = float(ex["faithful_quantile"]), int(ex["top_k"]), int(ex["seed"])
    summ, strict = summarize_fidelity(df, q, k, sd), summarize_fidelity(df, q, k, sd, ctrl="strict")
    md = (f"# Fidelity W06{args.tag} — tự sinh bởi `src/eval/explain.py`"
          + (" · SANITY: model CHƯA train" if args.untrained else "") + "\n\n"
          f"Model `{ex['model_run']}` · {ex['phase']} · {len(recs)} gợi ý · {len(df)} đường (≤ "
          f"{ex['paths_per_type']} ngẫu nhiên/loại/gợi ý) · {ex['n_random_controls']} đối chứng cục bộ/đường.\n"
          f"Faithful = Δscore > phân vị {ex['faithful_quantile']:.0%} Δscore đối chứng (ngẫu nhiên ⇒ "
          f"{1 - float(ex['faithful_quantile']):.0%}). Δscore = điểm trước − sau khi xóa (dương = đường giúp gợi ý).\n\n"
          "\n## Đối chứng CHÍNH (chốt trước): cạnh cùng loại ngẫu nhiên trong đồ thị tính toán\n\n"
          + md_table(summ)
          + "\n\n## Đối chứng CHẶT (khớp vị trí, thêm sau smoke-test): cạnh chạm student/video ← cạnh cùng loại "
            "khác của CHÍNH student/video đó\n\n" + md_table(strict) + "\n")
    (ROOT / "artifacts" / f"explain_W06{args.tag}.md").write_text(md, encoding="utf-8")
    print("\n" + md + f"\n({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
