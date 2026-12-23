"""rgcn.py — MÔ HÌNH CHÍNH: R-GCN trên heterogeneous graph.

Kiến trúc hai phần (xem docs/architecture.md):
    Encoder (R-GCN, message passing theo từng relation) -> node embeddings
    Scorer  (dot-product trên cặp student-video)          -> điểm gợi ý

R-GCN (Schlichtkrull et al., 2018), mỗi lớp:
    h_i' = W_0 · h_i  +  Σ_r  mean_{j ∈ N_r(i)}  W_r · h_j
    → mỗi quan hệ r (watched, covers, enrolled_in, contains + 4 chiều ngược) có W_r RIÊNG.
    num_bases (nếu đặt): W_r = Σ_b a_rb · V_b — chia sẻ tham số giữa các quan hệ, chống overfit.

Điểm thiết kế đã chốt (2026-11-13):
    - student_repr = 'aggregate': MỌI sinh viên bắt đầu từ CÙNG một vector học được; khác biệt
      chỉ đến từ lịch sử (video đã xem, khóa đã đăng ký) qua message passing → inductive,
      không học vẹt theo ID, dùng được cho sinh viên mới. Video/concept/course có embedding riêng.
    - Điểm = <h_student, h_video>. Video chưa ai xem vẫn có h_video nhờ covers/contains
      → gợi ý được item cold-start.
    - Train full-graph (graph nhỏ ~34K node). Loss BPR trên cạnh SUPERVISION; message passing
      CHỈ trên graph message-passing của train (split.py đã tách, không chứa nhãn).
    - Khi chấm (prepare): chạy encoder trên graph LỊCH SỬ của giai đoạn — KHÔNG cập nhật tham số.

Cạnh thứ tự khóa (`model.next_in_course: true`, W05): thêm 2 quan hệ video→video kế tiếp /
liền trước trong cùng khóa (suy ra từ contains + chapter_rank, `course_sequence_edges`) → 10 quan hệ.

Student từ K video gần nhất (`model.recent_k: K`, W05): cạnh video→student chỉ giữ K cạnh muộn
nhất mỗi student (`recent_k_mask`) → student nghiêng về hành vi GẦN ĐÂY (tín hiệu Course-order dùng).

Đối chứng RQ1 (`model.relations: [watched]`): chỉ giữ quan hệ được nêu tên (+ chiều ngược) →
graph chỉ student–video; concept/course không vào message passing. Cũng dùng cho ablation W09.

Đối chứng RQ2 (`model.homogeneous: true`): gộp mọi quan hệ thành MỘT (cùng W cho mọi cạnh),
giữ nguyên mọi thứ khác (embedding, số lớp, cách train) → khác biệt chỉ do "tách quan hệ hay không".

RQ4 (`model.watch_split: 0.5`, thiết kế chốt 2026-12-06 — docs/methodology.md): tách watched (+ chiều ngược)
thành watched_full (coverage ≥ ngưỡng) và watched_partial → 10 quan hệ. `coverage` do split.py tính RIÊNG cho
từng graph lịch sử, chỉ từ đoạn xem trước mốc của graph đó → không leakage. Ngưỡng CỐ ĐỊNH, không dò.
"""

from __future__ import annotations

import copy
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv

from src.graph.schema import (COURSE, COURSE_CONTAINS_VIDEO, NEXT_IN_COURSE, PREV_IN_COURSE, STUDENT,
                              VIDEO, VIDEO_COVERS_CONCEPT, WATCHED)

from .base import BaseRecommender

REV_WATCHED = (VIDEO, "rev_watched", STUDENT)  # tên do ToUndirected sinh ở split.py
# RQ4: quan hệ ẢO chỉ tồn tại trong model (graph trên đĩa vẫn là watched + coverage)
WATCHED_FULL = (STUDENT, "watched_full", VIDEO)
WATCHED_PARTIAL = (STUDENT, "watched_partial", VIDEO)
REV_WATCHED_FULL = (VIDEO, "rev_watched_full", STUDENT)
REV_WATCHED_PARTIAL = (VIDEO, "rev_watched_partial", STUDENT)
_WATCH_SPLIT = {WATCHED: (WATCHED_FULL, WATCHED_PARTIAL),
                REV_WATCHED: (REV_WATCHED_FULL, REV_WATCHED_PARTIAL)}


def split_watched(g, threshold: float):
    """Bản sao NÔNG của g: watched/rev_watched → *_full (coverage ≥ ngưỡng) + *_partial. g gốc không đổi.

    Cạnh không có đoạn xem hợp lệ trước mốc có coverage 0 → partial (đúng thiết kế chốt).
    """
    g2 = copy.copy(g)
    for et, (full, part) in _WATCH_SPLIT.items():
        if et not in g2.edge_types:
            continue
        s = g2[et]
        if "coverage" not in s:
            raise ValueError(f"model.watch_split cần thuộc tính coverage trên {et} — chạy lại "
                             "`make -f tasks.mk graph` (split.py) với watch_segments.parquet")
        m = s.coverage >= threshold
        g2[full].edge_index = s.edge_index[:, m]
        g2[part].edge_index = s.edge_index[:, ~m]
        del g2[et]
    return g2


def course_sequence_edges(g) -> torch.Tensor:
    """Cạnh video → video KẾ TIẾP trong cùng khóa, theo chapter_rank. Trả về [2, E] (đã bỏ trùng).

    Sắp cạnh contains theo (khóa, chapter_rank); hai cạnh liền nhau CÙNG khóa → (v_trước, v_sau).
    Video thuộc nhiều khóa có nhiều 'kế tiếp'. Chỉ đọc `contains` (tĩnh) → không leakage.
    """
    c = g[COURSE_CONTAINS_VIDEO]
    course, video, rank = c.edge_index[0], c.edge_index[1], c.edge_attr.long()
    order = torch.argsort(course * (int(rank.max()) + 1) + rank, stable=True)
    course, video = course[order], video[order]
    same = course[1:] == course[:-1]
    ei = torch.stack([video[:-1][same], video[1:][same]])
    ei = ei[:, ei[0] != ei[1]]
    return torch.unique(ei, dim=1)


STATIC_SHUFFLE = (VIDEO_COVERS_CONCEPT, COURSE_CONTAINS_VIDEO)  # quan hệ tri thức tĩnh (methodology "Đồ thị xáo trộn")


def rewire_degree_preserving(ei: torch.Tensor, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Nối lại ngẫu nhiên GIỮ NGUYÊN BẬC cả hai đầu, không cạnh trùng. Trả (edge_index mới, thứ tự chuẩn).

    Sắp cạnh theo (src, dst) cho xác định → hoán vị đầu đích (bậc nguồn + bậc đích giữ nguyên) → cạnh trùng
    được sửa TUẦN TỰ bằng hoán đổi đầu đích với một cạnh ngẫu nhiên khác (không tạo cạnh trùng mới).
    `thứ tự chuẩn` dùng để sắp lại thuộc tính cạnh (edge_attr) theo cùng thứ tự đầu nguồn.
    """
    import random
    from collections import Counter

    n_dst = int(ei[1].max()) + 1
    order = torch.argsort(ei[0] * n_dst + ei[1], stable=True)
    src = ei[0, order].tolist()
    gen = torch.Generator().manual_seed(int(seed))
    dst = ei[1, order][torch.randperm(len(src), generator=gen)].tolist()
    cnt = Counter(zip(src, dst))
    rng = random.Random(int(seed))
    seen: set = set()
    for i in range(len(src)):
        if (src[i], dst[i]) not in seen:
            seen.add((src[i], dst[i]))
            continue
        for _ in range(100 * len(src)):  # i là bản trùng: đổi đầu đích với j sao cho cả hai cạnh mới chưa tồn tại
            j = rng.randrange(len(src))
            a, b = (src[i], dst[j]), (src[j], dst[i])
            if j != i and a != b and cnt[a] == 0 and cnt[b] == 0:
                cnt[(src[i], dst[i])] -= 1
                cnt[(src[j], dst[j])] -= 1
                if (src[j], dst[j]) in seen and cnt[(src[j], dst[j])] == 0:
                    seen.discard((src[j], dst[j]))
                dst[i], dst[j] = dst[j], dst[i]
                cnt[a] += 1
                cnt[b] += 1
                seen.add(a)
                if j < i:
                    seen.add(b)
                break
        else:
            raise RuntimeError("rewire: không tìm được hoán đổi hợp lệ (graph quá dày/nhỏ)")
    out = torch.tensor([src, dst], dtype=torch.long)
    assert torch.unique(out, dim=1).size(1) == out.size(1), "rewire: còn cạnh trùng"
    return out, order


def shuffle_static(g, seed: int, cache: dict | None = None):
    """Bản sao NÔNG của g: covers + contains (và chiều ngược rev_*) nối lại giữ bậc theo `seed`. g gốc không đổi.

    covers/contains trùng 100% giữa graph train/val/test → cùng seed cho cùng đồ thị xáo (cache theo nội dung).
    """
    g2 = copy.copy(g)
    for et in STATIC_SHUFFLE:
        if et not in g2.edge_types:
            continue
        ei = g2[et].edge_index
        key = (et, int(seed), ei.size(1), hash(ei.numpy().tobytes()))
        if cache is not None and key in cache:
            new, order = cache[key]
        else:
            new, order = rewire_degree_preserving(ei, seed)
            if cache is not None:
                cache[key] = (new, order)
        g2[et].edge_index = new
        if "edge_attr" in g2[et]:
            g2[et].edge_attr = g2[et].edge_attr[order]
        rev = (et[2], "rev_" + et[1], et[0])
        if rev in g2.edge_types:
            g2[rev].edge_index = new.flip(0)
    return g2


def recent_k_mask(student: torch.Tensor, time: torch.Tensor, video: torch.Tensor, k: int) -> torch.Tensor:
    """True cho K cạnh MUỘN NHẤT của mỗi student (hòa thời gian → video index lớn hơn trước).

    Sắp theo (student tăng, time giảm, video giảm) bằng các argsort ổn định → vị trí trong
    nhóm student → giữ vị trí < k. Kết quả xác định, không phụ thuộc thứ tự cạnh đầu vào.
    """
    o = torch.argsort(video, descending=True, stable=True)
    o = o[torch.argsort(time[o], descending=True, stable=True)]
    o = o[torch.argsort(student[o], stable=True)]
    s = student[o]
    first = torch.ones_like(s, dtype=torch.bool)
    first[1:] = s[1:] != s[:-1]
    start = torch.cummax(torch.where(first, torch.arange(len(s)), 0), 0).values
    keep = torch.zeros(len(s), dtype=torch.bool)
    keep[o] = (torch.arange(len(s)) - start) < k
    return keep


def to_typed_homogeneous(g, node_types: list[str], edge_types: list[tuple], homogeneous: bool,
                         edge_masks: dict | None = None):
    """HeteroData → (edge_index, edge_type) trên chỉ số node CHUNG.

    Thứ tự node_types / edge_types CỐ ĐỊNH (lấy từ graph train lúc fit) → id quan hệ ổn định
    giữa train và các graph lịch sử val/test. Quan hệ không có trong g → bỏ qua.
    edge_masks: {edge_type: bool mask} — chỉ giữ một phần cạnh của quan hệ đó (vd recent_k).
    """
    offset, n = {}, 0
    for nt in node_types:
        offset[nt] = n
        n += g[nt].num_nodes
    eis, ets = [], []
    for r, et in enumerate(edge_types):
        if et not in g.edge_types:
            continue
        src_t, _, dst_t = et
        ei = g[et].edge_index
        if edge_masks and et in edge_masks:
            ei = ei[:, edge_masks[et]]
        eis.append(torch.stack([ei[0] + offset[src_t], ei[1] + offset[dst_t]]))
        ets.append(torch.full((ei.size(1),), 0 if homogeneous else r, dtype=torch.long))
    return torch.cat(eis, 1), torch.cat(ets), offset, n


@torch.no_grad()
def init_new_videos(model, graph, new: torch.Tensor, how: str = "course", seed: int = 0) -> int:
    """Gán lại hàng embedding ĐẦU VÀO của video mới (chưa ai xem khi train) — KHÔNG train lại, mọi tham số khác giữ nguyên.

    how='course': trung bình hàng của các video KHÔNG mới cùng khóa (qua contains; video nằm nhiều khóa → gộp mọi cặp
    (khóa, video cũ)); không khóa nào có video cũ → trung bình mọi video không mới (fallback).
    how='random': N(0; 0,1²) như lúc khởi tạo model (cách thêm node ngây thơ).
    Trả về số video dùng fallback. Gọi prepare() sau đó. (methodology.md "Video mới không cần train lại")
    """
    emb = model.encoder.emb[VIDEO]
    new = torch.as_tensor(new).long()
    if how == "random":
        gen = torch.Generator().manual_seed(seed)
        emb[new] = (torch.randn(len(new), emb.size(1), generator=gen) * 0.1).to(emb)
        return 0
    if how != "course":
        raise ValueError(f"how={how!r}")
    n, d = emb.shape
    is_new = torch.zeros(n, dtype=torch.bool)
    is_new[new] = True
    c, v = graph[COURSE_CONTAINS_VIDEO].edge_index
    old = ~is_new[v]
    n_c = graph[COURSE].num_nodes
    s_c = torch.zeros(n_c, d).index_add_(0, c[old], emb[v[old]].cpu())   # tổng hàng video cũ mỗi khóa
    k_c = torch.zeros(n_c).index_add_(0, c[old], torch.ones(int(old.sum())))
    m = is_new[v]
    s_v = torch.zeros(n, d).index_add_(0, v[m], s_c[c[m]])
    k_v = torch.zeros(n).index_add_(0, v[m], k_c[c[m]])
    target = torch.where(k_v[:, None] > 0, s_v / k_v.clamp(min=1)[:, None], emb[~is_new].mean(0).cpu())
    emb[new] = target[new].to(emb)
    return int((k_v[new] == 0).sum())


class RGCNEncoder(nn.Module):
    """Mạng R-GCN sinh embedding cho mọi loại node → dict {node_type: [N_type, hidden]}."""

    def __init__(self, num_nodes: dict, node_types: list[str], num_relations: int,
                 hidden_dim=64, num_layers=2, num_bases=None, dropout=0.3):
        super().__init__()
        self.node_types = node_types
        self.dropout = dropout
        # Embedding đầu vào: student dùng CHUNG một vector (aggregate), loại khác có bảng riêng
        self.emb = nn.ParameterDict()
        for nt in node_types:
            rows = 1 if nt == STUDENT else num_nodes[nt]
            self.emb[nt] = nn.Parameter(torch.empty(rows, hidden_dim))
            nn.init.normal_(self.emb[nt], std=0.1)
        self.convs = nn.ModuleList(
            RGCNConv(hidden_dim, hidden_dim, num_relations, num_bases=num_bases, aggr="mean")
            for _ in range(num_layers))

    def input_x(self, num_nodes: dict) -> torch.Tensor:
        """Đặc trưng đầu vào trên chỉ số node CHUNG (student: một vector chung, nhân bản)."""
        return torch.cat([self.emb[nt].expand(num_nodes[nt], -1) if nt == STUDENT else self.emb[nt]
                          for nt in self.node_types])

    def propagate(self, x: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:
        """Các lớp R-GCN trên (x, cạnh) bất kỳ — dùng chung cho graph đầy đủ và đồ thị con (explain.py)."""
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index, edge_type)
            if i < len(self.convs) - 1:
                x = F.dropout(F.relu(x), p=self.dropout, training=self.training)
        return x

    def forward(self, num_nodes: dict, edge_index: torch.Tensor, edge_type: torch.Tensor) -> dict:
        x = self.propagate(self.input_x(num_nodes), edge_index, edge_type)
        out, start = {}, 0
        for nt in self.node_types:
            out[nt] = x[start:start + num_nodes[nt]]
            start += num_nodes[nt]
        return out


class RGCNRecommender(BaseRecommender):
    name = "rgcn"
    uses_validation = True  # run.py truyền dữ liệu val cho early stopping

    def __init__(self, config: dict):
        self.config = config or {}
        self.homogeneous = bool(self.config.get("homogeneous", False))
        self.next_in_course = bool(self.config.get("next_in_course", False))
        rk = self.config.get("recent_k")
        self.recent_k = int(rk) if rk else None  # None/0 = dùng toàn bộ lịch sử (mốc)
        ws = self.config.get("watch_split")
        self.watch_split = float(ws) if ws is not None else None  # None = watched một quan hệ (mốc)
        if self.watch_split is not None and self.recent_k:
            raise ValueError("watch_split và recent_k chưa hỗ trợ dùng chung (đổi một biến mỗi run)")
        sh = self.config.get("shuffle_static")
        self.shuffle_static = int(sh) if sh is not None else None  # None = đồ thị thật (mốc)
        if self.shuffle_static is not None and self.next_in_course:
            raise ValueError("shuffle_static và next_in_course không dùng chung (đổi một biến mỗi run)")
        self._shuffle_cache: dict = {}
        if self.homogeneous:
            self.name = "gcn_homogeneous"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.encoder: RGCNEncoder | None = None
        self.node_types: list[str] = []
        self.edge_types: list[tuple] = []
        self._emb: dict | None = None  # cache embedding sau prepare()
        self.history: list[dict] = []  # log từng epoch (trainer ghi)

    # ---- dựng / chạy encoder ----
    def build(self, train_graph) -> None:
        self.node_types = list(train_graph.node_types)
        extra = [NEXT_IN_COURSE, PREV_IN_COURSE] if self.next_in_course else []
        types = list(train_graph.edge_types) + extra
        keep = self.config.get("relations")
        if keep:  # chỉ giữ quan hệ được nêu tên (+ chiều ngược rev_<tên>) — RQ1 / ablation
            types = [et for et in types if et[1].removeprefix("rev_") in set(keep)]
            assert types, f"model.relations={keep} không khớp quan hệ nào"
        if self.watch_split is not None:  # RQ4: thay watched/rev_watched bằng bản full + partial
            types = [t for et in types for t in _WATCH_SPLIT.get(et, (et,))]
        self.edge_types = sorted(types)  # cố định id quan hệ
        num_nodes = {nt: train_graph[nt].num_nodes for nt in self.node_types}
        m = self.config
        self.encoder = RGCNEncoder(
            num_nodes, self.node_types, 1 if self.homogeneous else len(self.edge_types),
            hidden_dim=int(m.get("hidden_dim", 64)), num_layers=int(m.get("num_layers", 2)),
            num_bases=m.get("num_bases"), dropout=float(m.get("dropout", 0.3))).to(self.device)
        self.num_items = num_nodes[VIDEO]

    def encode(self, graph) -> dict:
        ei, et, _ = self.typed_edges(graph)
        num_nodes = {nt: graph[nt].num_nodes for nt in self.node_types}
        return self.encoder(num_nodes, ei.to(self.device), et.to(self.device))

    def typed_edges(self, graph):
        """(edge_index, edge_type, offset) trên chỉ số node CHUNG — đúng đầu vào encoder nhận."""
        if self.shuffle_static is not None:  # đối chứng nội dung đồ thị: covers/contains nối lại giữ bậc
            graph = shuffle_static(graph, self.shuffle_static, self._shuffle_cache)
        if self.watch_split is not None:
            graph = split_watched(graph, self.watch_split)
        masks = None
        if self.recent_k:
            # student CHỈ nhận tin từ K video xem gần nhất (cạnh video→student); cạnh xuôi
            # student→video giữ đủ để video vẫn học từ mọi người xem. Graph lịch sử đã cắt
            # trước mốc → "gần nhất" luôn là quá khứ, không leakage.
            r = graph[REV_WATCHED]
            masks = {REV_WATCHED: recent_k_mask(r.edge_index[1], r.edge_time, r.edge_index[0],
                                                self.recent_k)}
        ei, et, off, _ = to_typed_homogeneous(graph, self.node_types, self.edge_types,
                                              self.homogeneous, masks)
        if self.next_in_course:
            seq = course_sequence_edges(graph) + off[VIDEO]
            r_next = 0 if self.homogeneous else self.edge_types.index(NEXT_IN_COURSE)
            r_prev = 0 if self.homogeneous else self.edge_types.index(PREV_IN_COURSE)
            ei = torch.cat([ei, seq, seq.flip(0)], 1)
            et = torch.cat([et, torch.full((seq.size(1),), r_next, dtype=torch.long),
                            torch.full((seq.size(1),), r_prev, dtype=torch.long)])
        return ei, et, off

    # ---- interface BaseRecommender ----
    def fit(self, train_graph, train_edges, val=None, train_config: dict | None = None) -> None:
        """Train bằng BPR trên cạnh supervision; early stopping theo val (xem trainer.py)."""
        from src.train.trainer import Trainer
        if self.encoder is None:
            self.build(train_graph)
        Trainer(self, train_config or {}).train(train_graph, train_edges, val)

    @torch.no_grad()
    def prepare(self, history_graph) -> None:
        self.encoder.eval()
        self._emb = {k: v.detach() for k, v in self.encode(history_graph).items()}
        self.num_items = history_graph[VIDEO].num_nodes

    @torch.no_grad()
    def score_batch(self, user_idx: torch.Tensor) -> torch.Tensor:
        u = self._emb[STUDENT][torch.as_tensor(user_idx, device=self.device).long()]
        return (u @ self._emb[VIDEO].T).cpu()

    def score(self, student_id, candidate_items: Sequence) -> list[float]:
        s = self.score_batch(torch.tensor([int(student_id)]))[0]
        return [float(s[int(i)]) for i in candidate_items]
