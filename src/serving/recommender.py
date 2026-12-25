"""recommender.py — Nạp model R-GCN TĨNH (đã train), trả Top-K + đường giải thích cho một sinh viên.

Thiết kế (W07 việc 1, 2026-11-25):
- Graph phục vụ = graph LỊCH SỬ của `serving.phase` (test: train + val) — đúng graph bảng L1 và W06 dùng.
  Cạnh test là "tương lai" → không nạp → demo không thể "gợi ý" thứ nó đã biết trước.
- Embedding tính MỘT LẦN khi khởi động (`model.prepare`); mỗi request chỉ là tích vô hướng + sort.
- Xếp hạng giống HỆT `evaluate.py`: pool `serving.pool` (loại video đã xem), sort ổn định, -inf ngoài pool.
- Student = aggregate (vector chung + message passing) → mọi student_id trong id_maps đều có điểm; student
  không có lịch sử → `has_history=False` (gợi ý gần như KHÔNG cá nhân hóa — API phải nói rõ).
- Dự phòng (2026-12-06, theo Kết quả A trong methodology.md): student KHÔNG có lượt xem lẫn khóa đăng ký nào
  → R-GCN chỉ trả một danh sách chung, kém Popularity ~3 lần → phục vụ bằng Popularity (`strategy="popularity"`).
  Có đăng ký mà chưa xem → Popularity TRONG khóa đã đăng ký (đổi 2026-12-24, xem "Sinh viên mới" bên dưới).
  Student có lịch sử: giữ nguyên = evaluate.
- Giải thích: ≤ `serving.paths_per_type` đường mỗi loại, chọn NGẪU NHIÊN xác định theo (student, video) — không
  chọn đường "đẹp" (như W06). Mọi đường qua `verify_path` (correctness). Fidelity CHƯA đo ở đây → gắn nhãn rõ.
- Lộ trình theo mục tiêu (GĐ3, 2026-12-06 — docs/methodology.md "GĐ3"): mục tiêu = khóa X (+ video đích N).
  Vị trí p = chapter_rank của video XEM GẦN NHẤT trong X (như Course-order). Phần còn lại = video chưa xem có
  p < rank ≤ N; dài hơn L → giữ L video điểm cao nhất (cùng điểm với top-K), rồi XẾP LẠI theo thứ tự chương.
  Trạng thái: Implemented, CHƯA Validated (không có đánh giá offline cho lộ trình).
- Sát thực tế (2026-12-06, docs/methodology.md "Hướng ứng dụng"):
  1. Hai danh sách: "Học tiếp" = Course-order (`next_up`, đúng baseline đã đo, bỏ phần phá hòa phổ biến) và
     "Có thể bạn bỏ lỡ" = R-GCN bỏ các video đã có ở "Học tiếp" (`top_k(..., exclude_next=True)`).
  2. Cập nhật tức thì: `add_watch` thêm lượt xem GIẢ ĐỊNH (chỉ trong bộ nhớ, sau mốc) cho MỘT sinh viên → dựng
     "khung nhìn" riêng (graph + embedding + pool + đường) bằng đúng `model.prepare` — KHÔNG train lại. Sinh viên khác
     và graph gốc không đổi.
  3. Một câu giải thích chính mỗi gợi ý (`primary`): ưu tiên đường giải thích VIDEO (P4 > P1) rồi mới đến đường
     giải thích KHÓA (P3 > P2) — thứ tự theo fidelity W06.
- Sinh viên mới (2026-12-24, Implemented + Tested, CHƯA Validated): quản trị thêm tài khoản + khóa đăng ký
  (`register_new`) → node student MỚI (chỉ số ≥ 4.845) + cạnh enrolled_in (thời điểm = mốc − 1) trong khung nhìn RIÊNG
  của sinh viên đó — KHÔNG train lại; graph gốc + sinh viên khác không đổi (top-K của họ vẫn = evaluate).
  Chưa xem gì + có đăng ký → `strategy="popularity_enrolled"`: video xem nhiều nhất trong các khóa đã đăng ký (theo Kết
  quả A, methodology.md: trong pool khóa đăng ký Popularity 0,074 > R-GCN 0,059). "Học tiếp" = bài mở đầu các khóa đã
  đăng ký (`method="course_start"`). Bấm "Đã xem" → có lịch sử → trở lại Course-order + R-GCN như mọi sinh viên.
"""

from __future__ import annotations

import copy
import json
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path as FsPath

ROOT = FsPath(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.eval.analysis import load_gnn  # noqa: E402
from src.eval.explain import PATH_TYPES, PathFinder, describe, load_names, sample_paths, verify_path  # noqa: E402
from src.graph.sampling import CandidatePools  # noqa: E402
from src.graph.schema import COURSE_CONTAINS_VIDEO, ENROLLED_IN, WATCHED  # noqa: E402
from src.models.course_order import EPS, CourseOrderRecommender  # noqa: E402
from src.models.popularity import PopularityRecommender  # noqa: E402
from src.models.rgcn import REV_WATCHED  # noqa: E402

REV_ENROLLED_IN = ("course", "rev_enrolled_in", "student")  # tên do ToUndirected sinh ở split.py
from src.serving.translate import SOURCE, Translator  # noqa: E402

# Câu giải thích CHÍNH: đường giải thích VIDEO trước (P4, P1), đường giải thích KHÓA sau (P3, P2) — W06: P2/P3 làm điểm
# giảm nhưng hạng thường không tụt ("vì sao KHÓA này"). Trong mỗi nhóm, loại có % faithful + phần chênh với model
# chưa train cao hơn đứng trước (P4 67,4% / +21,4 > P1 61,9% / +16,1; P3 70,9% > P2 56,9%).
PRIMARY_ORDER = ("P4_collaborative", "P1_concept", "P3_enrolled", "P2_same_course")
SCOPE = {"P1_concept": "video", "P4_collaborative": "video", "P2_same_course": "khóa", "P3_enrolled": "khóa"}


class UnknownStudent(KeyError):
    """student_id không có trong id_maps.json (ngoài tập 4.845 sinh viên của dữ liệu)."""


class UnknownCourse(KeyError):
    """course_id không có trong id_maps.json (ngoài 122 khóa CS)."""


class UnknownVideo(KeyError):
    """video_id không có trong id_maps.json."""


@dataclass
class View:
    """Mọi thứ phụ thuộc graph lịch sử. `base` = graph phục vụ; sinh viên có lượt xem trong phiên demo có View riêng."""
    graph: object
    model: object
    pools: CandidatePools
    finder: PathFinder
    course_order: CourseOrderRecommender
    n_history: torch.Tensor
    n_enrolled: torch.Tensor


def with_enrollments(graph, n_students: int, s: int, courses: list[int], t: int):
    """Bản sao NÔNG của graph có `n_students` node student (thêm node mới, chưa có cạnh) + cạnh enrolled_in (và
    rev_enrolled_in) s → courses, thời điểm t (< mốc: như cạnh đăng ký thật đã cắt ở split). Graph gốc không đổi."""
    g = copy.copy(graph)
    g["student"].num_nodes = n_students
    if "node_id" in graph["student"]:
        g["student"].node_id = torch.arange(n_students)
    n = len(courses)
    c = torch.tensor(courses, dtype=torch.long)
    u = torch.full((n,), s, dtype=torch.long)
    extra = {"edge_time": torch.full((n,), t, dtype=torch.long)}
    for et, pair in ((ENROLLED_IN, (u, c)), (REV_ENROLLED_IN, (c, u))):
        store = g[et]
        for key in list(store.keys()):
            if key == "edge_index":
                store[key] = torch.cat([store[key], torch.stack(pair).to(store[key].dtype)], 1)
            elif key in extra:
                store[key] = torch.cat([store[key], extra[key].to(store[key].dtype)])
            else:
                raise ValueError(f"không biết cách thêm thuộc tính cạnh '{key}' của {et}")
    return g


def with_watches(graph, s: int, videos: list[int], t0: int):
    """Bản sao NÔNG của graph + cạnh watched (và rev_watched) s → videos, thời điểm t0, t0+1, … (sau mọi lịch sử →
    là lượt xem GẦN NHẤT). coverage = 1 (xem hết; chỉ model watch_split dùng). Graph gốc không đổi."""
    g = copy.copy(graph)
    n = len(videos)
    v = torch.tensor(videos, dtype=torch.long)
    u = torch.full((n,), s, dtype=torch.long)
    extra = {"edge_time": torch.arange(t0, t0 + n, dtype=torch.long), "coverage": torch.ones(n)}
    for et, pair in ((WATCHED, (u, v)), (REV_WATCHED, (v, u))):
        store = g[et]
        for key in list(store.keys()):
            if key == "edge_index":
                add = torch.stack(pair)
                store[key] = torch.cat([store[key], add.to(store[key].dtype)], 1)
            elif key in extra:
                store[key] = torch.cat([store[key], extra[key].to(store[key].dtype)])
            else:
                raise ValueError(f"không biết cách thêm thuộc tính cạnh '{key}' của {et}")
    return g


class ServingRecommender:
    def __init__(self, root: FsPath | str = ROOT, config_path: str = "configs/model_rgcn.yaml"):
        import yaml

        self.root = FsPath(root)
        cfg = yaml.safe_load(open(self.root / config_path, encoding="utf-8"))
        self.cfg = cfg["serving"]
        torch.set_num_threads(1)  # xác định, như lúc đánh giá (deterministic CPU 1 luồng)

        sp = torch.load(self.root / cfg["splits_dir"] / "split.pt", weights_only=False)
        self.graph = sp["graphs"][self.cfg["phase"]]
        # mốc thời gian của graph phục vụ (split.history_graph): test → t_val, val → t_train. db.py cắt CÙNG mốc.
        self.cutoff = int(sp[{"test": "t_val", "val": "t_train"}[self.cfg["phase"]]])
        self.model, self.meta = load_gnn(self.root / "artifacts" / self.cfg["model_run"], sp["graphs"]["train"])
        self.base = self._build_view(self.graph, self.model)  # embedding một lần
        # tên cũ (trang Quản trị, test) = khung nhìn GỐC
        self.pools, self.finder, self.n_history = self.base.pools, self.base.finder, self.base.n_history

        ids = json.loads((self.root / cfg["processed_dir"] / "id_maps.json").read_text(encoding="utf-8"))
        self.student_ids, self.video_ids = ids["student"], ids["video"]
        self.student_idx = {s: i for i, s in enumerate(self.student_ids)}
        self.video_idx = {v: i for i, v in enumerate(self.video_ids)}
        self.course_ids = ids["course"]
        self.course_idx = {c: i for i, c in enumerate(self.course_ids)}
        # video của từng khóa theo chapter_rank (hòa → video index nhỏ trước; rank trong dữ liệu là 1..n, không hòa)
        ct = self.graph[COURSE_CONTAINS_VIDEO]
        cc, vv, rr = ct.edge_index[0], ct.edge_index[1], ct.edge_attr.long()
        o = torch.argsort(vv, stable=True)
        o = o[torch.argsort(rr[o], stable=True)]
        o = o[torch.argsort(cc[o], stable=True)]
        self.course_seq = {c: (vv[o][cc[o] == c].tolist(), rr[o][cc[o] == c].tolist()) for c in range(len(self.course_ids))}
        self.rank_of = {c: dict(zip(*seq)) for c, seq in self.course_seq.items()}
        self.video_courses: dict[int, list[int]] = {}
        for c, (vids, _) in self.course_seq.items():
            for v in vids:
                self.video_courses.setdefault(v, []).append(c)
        # số chương mục THẬT của video trong từng khóa ("9.3.1") — chỉ để hiển thị; thứ tự vẫn theo chapter_rank
        import duckdb
        rows = duckdb.execute("SELECT course_id, ccid, chapter FROM read_parquet(?)",
                              [str(self.root / "data/interim/edges/contains.parquet")]).fetchall()
        self.chapter = {(self.course_idx.get(c), self.video_idx.get(v)): ch for c, v, ch in rows}
        # tên GỐC (tiếng Trung) + tên HIỂN THỊ (đã dịch nếu có trong translations_vi.csv, thiếu → giữ gốc)
        self.names_zh = load_names(self.root)
        self.tr = Translator.load()
        self.names = {k: [self.tr(x)[0] for x in v] for k, v in self.names_zh.items()}
        self.n_enrolled = self.base.n_enrolled
        self.popularity = PopularityRecommender()
        self.popularity.prepare(self.graph)  # đếm trên CÙNG graph lịch sử phục vụ (như khung đánh giá)

        # phiên demo: lượt xem giả định theo sinh viên (chỉ trong bộ nhớ) + khung nhìn đã dựng (LRU)
        self.session: dict[int, list[int]] = {}
        self._views: OrderedDict[int, View] = OrderedDict()
        self._lock = threading.RLock()
        # sinh viên mới do quản trị thêm: mã → chỉ số (≥ số sinh viên của dữ liệu) + khóa đăng ký (course index)
        self.n_base = len(self.student_ids)
        self.new_idx: dict[str, int] = {}
        self.new_courses: dict[int, list[int]] = {}

    # ---------- khung nhìn (graph lịch sử + mọi thứ suy ra từ nó) ----------
    def _build_view(self, graph, model=None) -> View:
        if model is None:
            model = copy.copy(self.model)  # dùng CHUNG encoder đã train (chỉ đọc); embedding riêng
        model.prepare(graph)
        co = CourseOrderRecommender()
        co.prepare(graph)
        n = graph["student"].num_nodes
        n_hist = torch.bincount(graph[WATCHED].edge_index[0], minlength=n)
        n_enr = torch.bincount(graph[ENROLLED_IN].edge_index[0], minlength=n)
        return View(graph, model, CandidatePools(graph), PathFinder(graph), co, n_hist, n_enr)

    def _view(self, s: int) -> View:
        with self._lock:
            extra = self.session.get(s)
            if not extra and s not in self.new_courses:
                return self.base
            if s in self._views:
                self._views.move_to_end(s)
                return self._views[s]
            g = self.graph
            if s in self.new_courses:
                g = with_enrollments(g, self.n_base + len(self.new_idx), s, self.new_courses[s], self.cutoff - 1)
            view = self._build_view(with_watches(g, s, extra, self.cutoff) if extra else g)
            self._views[s] = view
            while len(self._views) > int(self.cfg.get("session_cache", 4)):
                self._views.popitem(last=False)  # bỏ khung nhìn cũ; lượt xem vẫn giữ → dựng lại khi cần
            return view

    # ---------- tra cứu ----------
    def index_of(self, student_id: str) -> int:
        try:
            return self.student_idx[student_id]
        except KeyError:
            pass
        try:
            return self.new_idx[student_id]
        except KeyError:
            raise UnknownStudent(student_id) from None

    def register_new(self, student_id: str, course_ids: list[str]) -> int:
        """Thêm sinh viên mới (đã tạo tài khoản ở auth.py) vào phục vụ; trả chỉ số node. Gọi lại cùng mã → giữ chỉ số,
        cập nhật khóa. Không train lại, không đổi graph gốc."""
        courses = [self.course_of(c) for c in course_ids]
        if not courses:
            raise ValueError("sinh viên mới phải có ít nhất 1 khóa đăng ký")
        if student_id in self.student_idx:
            raise ValueError(f"'{student_id}' trùng mã sinh viên của dữ liệu")
        with self._lock:
            s = self.new_idx.setdefault(student_id, self.n_base + len(self.new_idx))
            self.new_courses[s] = list(dict.fromkeys(courses))
            self._views.pop(s, None)
        return s

    def is_new(self, s: int) -> bool:
        return s >= self.n_base

    def n_history_of(self, s: int) -> int:
        """Số video đã xem (trước mốc + phiên demo) — dùng được cả cho sinh viên mới."""
        return int(self._view(s).n_history[s])

    def video_of(self, video_id: str) -> int:
        try:
            return self.video_idx[video_id]
        except KeyError:
            raise UnknownVideo(video_id) from None

    def _video(self, v: int) -> dict:
        return {"video_id": self.video_ids[v], "video_idx": v, "title": self.names["video"][v],
                "title_zh": self.names_zh["video"][v], "translated": self.tr(self.names_zh["video"][v])[1]}

    # ---------- xếp hạng ----------
    def strategy(self, s: int, view: View | None = None) -> str:
        """Chưa có lượt xem nào: 'popularity' (không đăng ký khóa nào) | 'popularity_enrolled' (có đăng ký — phổ biến
        TRONG các khóa đã đăng ký, theo Kết quả A). Có lượt xem → 'rgcn'."""
        V = view or self._view(s)
        if int(V.n_history[s]) > 0:
            return "rgcn"
        return "popularity_enrolled" if int(V.n_enrolled[s]) > 0 else "popularity"

    def ranked(self, s: int, k: int, strategy: str = "rgcn", view: View | None = None) -> tuple[list[int], list[float]]:
        """Top-k video index + điểm cho student index s (cùng quy tắc evaluate.py).
        strategy: 'rgcn' | 'popularity' | 'popularity_enrolled' (pool = khóa đã đăng ký) | 'course_order' (cái cuối
        chỉ cho trang Quản trị · So với thực tế)."""
        V = view or self._view(s)
        users = torch.tensor([s])
        pool = "enrolled_courses" if strategy == "popularity_enrolled" else self.cfg["pool"]
        mask = V.pools.pool_mask(users, pool)
        model = {"popularity": self.popularity, "popularity_enrolled": self.popularity,
                 "course_order": V.course_order}.get(strategy, V.model)
        score = model.score_batch(users).float().masked_fill(~mask, float("-inf"))
        order = torch.sort(score, dim=1, descending=True, stable=True).indices[0]
        n_ok = int(mask.sum())
        top = order[:min(k, n_ok)]
        return top.tolist(), score[0, top].tolist()

    # ---------- giải thích ----------
    def node_labels(self, via) -> list[dict]:
        """Node trung gian của một đường kèm tên (để frontend vẽ đồ thị). Student khác: mã ẩn danh của dữ liệu."""
        out = []
        for t, i in via:
            if t == "student":
                out.append({"type": t, "idx": int(i), "name": self.student_ids[i], "name_zh": self.student_ids[i]})
            else:
                out.append({"type": t, "idx": int(i), "name": self.names[t][i], "name_zh": self.names_zh[t][i]})
        return out

    def shown_paths(self, s: int, v: int, view: View | None = None) -> tuple[dict, dict]:
        """(mọi đường theo loại, đường ĐƯỢC HIỂN THỊ) — chọn ngẫu nhiên xác định theo (student, video).
        Một nguồn duy nhất cho /recommend và phần kiểm correctness của trang Quản trị."""
        V = view or self._view(s)
        paths = V.finder.find_paths(s, v, PATH_TYPES)
        return paths, sample_paths(paths, int(self.cfg["paths_per_type"]), seed=s * 1_000_003 + v)

    def explanations(self, s: int, v: int) -> list[dict]:
        """Đường hiển thị, xếp theo PRIMARY_ORDER; phần tử đầu `primary=True` = câu giải thích chính."""
        V = self._view(s)
        paths, chosen = self.shown_paths(s, v, V)
        out = []
        for kind in PRIMARY_ORDER:
            for p in chosen[kind]:
                assert verify_path(V.graph, p), "đường giải thích không có thật trong graph lịch sử"
                out.append({"kind": kind, "scope": SCOPE[kind], "primary": not out,
                            "text": describe(p, self.names), "text_zh": describe(p, self.names_zh),
                            "via": dict(p.via), "via_nodes": self.node_labels(p.via),
                            "n_paths_of_kind": len(paths[kind]),
                            "fidelity": "chưa đo (W06: partial fidelity — xem docs/methodology.md)"})
        return out

    def course_context(self, s: int, v: int, positions: dict[int, int], prefer: int = -1,
                       only: int | None = None) -> dict:
        """Vị trí của video v so với chỗ sinh viên đang học: 'skipped' (trước vị trí trong một khóa đang học),
        'ahead' (sau vị trí), 'new' (chỉ thuộc khóa chưa xem video nào). positions = {khóa: vị trí} của sinh viên;
        nhiều khóa chứa v → ưu tiên `prefer` (khóa của "Học tiếp"), rồi course index nhỏ. Kèm số video đã xem trong
        khóa (`n_watched`) và khóa có được đăng ký không (`enrolled`) — dùng cho câu lý do của sinh viên.
        'new': khóa đã đăng ký chứa v được chọn trước, rồi course index nhỏ."""
        seen = set(self._watched(s)[0].tolist())
        enrolled = self.enrolled_of(s)

        def info(c: int) -> dict:
            vids = self.course_seq[c][0]
            return {"course_id": self.course_ids[c], "course_name": self.names["course"][c],
                    "course_name_zh": self.names_zh["course"][c], "rank_in_course": self.rank_of[c][v],
                    "n_videos": len(vids), "n_watched": sum(x in seen for x in vids), "enrolled": c in enrolled,
                    "chapter": self.chapter.get((c, v))}

        in_courses = self.video_courses.get(v, []) if only is None else [only]  # only: khóa sinh viên đang chọn
        cs = sorted((c for c in in_courses if positions.get(c)), key=lambda c: (c != prefer, c))
        for kind, ok in (("skipped", lambda c: self.rank_of[c][v] < positions[c]), ("ahead", lambda c: True)):
            hit = next((c for c in cs if ok(c)), None)
            if hit is not None:
                return {"kind": kind, **info(hit), "position": positions[hit]}
        new = sorted(in_courses, key=lambda c: (c not in enrolled, c))
        return {"kind": "new", **info(new[0])} if new else {"kind": "new"}

    def enrolled_of(self, s: int) -> set[int]:
        """Khóa sinh viên đã đăng ký trước mốc (graph phục vụ + khóa của sinh viên mới; phiên demo không thêm đăng ký)."""
        e = self._view(s).graph[ENROLLED_IN].edge_index
        return set(e[1][e[0] == s].tolist())

    # ---------- lý do bằng lời cho SINH VIÊN (2026-12-18) ----------
    # Mọi con số đếm trên graph LỊCH SỬ của khung nhìn (trước mốc + lượt xem phiên demo) → không dùng tương lai.
    # Đây là DỮ KIỆN đúng về lịch sử (kiểm được); KHÔNG khẳng định model dựa vào đúng lý do đó (W06: partial fidelity).
    def peers_after(self, s: int, v: int, view: View | None = None) -> tuple[int, int | None]:
        """(số sinh viên KHÁC đã xem v SAU khi xem một video mà s cũng đã xem, video chung gặp nhiều nhất trong các
        trường hợp đó — hòa → index nhỏ). Không có → (0, None)."""
        V = view or self._view(s)
        w = V.graph[WATCHED]
        src, dst, t = w.edge_index[0], w.edge_index[1], w.edge_time.long()
        mine = torch.zeros(V.graph["video"].num_nodes, dtype=torch.bool)
        mine[dst[src == s]] = True
        on_v = (dst == v) & (src != s)
        if not on_v.any():
            return 0, None
        big = torch.iinfo(torch.long).max
        t_v = torch.full((V.graph["student"].num_nodes,), big, dtype=torch.long)
        t_v = t_v.scatter_reduce(0, src[on_v], t[on_v], reduce="amin")   # lần đầu s' xem v
        hit = mine[dst] & (src != s) & (t_v[src] < big) & (t < t_v[src]) & (dst != v)
        if not hit.any():
            return 0, None
        n = int(torch.unique(src[hit]).numel())
        example = int(torch.bincount(dst[hit], minlength=len(mine)).argmax())  # argmax: chỉ số NHỎ nhất khi hòa
        return n, example

    def reasons(self, s: int, v: int, context: dict | None, explanations: list[dict],
                view: View | None = None, popular: str | None = None) -> list[dict]:
        """Tối đa 3 câu ngắn, thứ tự cố định: (phổ biến) · vị trí trong khóa · bạn học · chủ đề. Không dùng thuật ngữ
        nghiên cứu. `popular` = strategy Popularity đang dùng (sinh viên chưa xem gì) → thêm câu "được xem nhiều"."""
        V = view or self._view(s)
        out = []
        if popular:
            n = int(self.popularity._pop[v])
            where = "trong các khóa bạn đã đăng ký" if popular == "popularity_enrolled" else "trong toàn bộ dữ liệu"
            out.append({"kind": "popular", "n": n,
                        "text": f"Một trong những bài được xem nhiều nhất {where} ({n} lượt xem của sinh viên khác)."})
        c = context or {}
        if c.get("course_id"):
            k, r, n, w = f"«{c['course_name']}»", c["rank_in_course"], c["n_videos"], c["n_watched"]
            enr = " (khóa bạn đã đăng ký)" if c["enrolled"] else ""
            if c["kind"] == "skipped":
                text = (f"Bạn đã bỏ qua bài này: đây là bài {r}/{n} của khóa {k}{enr}, bạn đang học tới bài "
                        f"{c['position']} (đã xem {w}/{n} bài).")
            elif c["kind"] == "ahead":
                text = (f"Bài {r}/{n} của khóa {k}{enr}, phía trước chỗ bạn đang học {r - c['position']} bài "
                        f"(đã xem {w}/{n} bài).")
            elif c["enrolled"]:
                text = f"Thuộc khóa {k}, khóa bạn đã đăng ký nhưng chưa xem bài nào."
            else:
                text = f"Thuộc khóa {k} bạn chưa học — mở rộng sang nội dung mới."
            out.append({"kind": "position", "text": text, "course_id": c["course_id"]})
        n_peers, ex = self.peers_after(s, v, V)
        if n_peers:
            out.append({"kind": "peers", "n": n_peers, "example_video_idx": ex, "video": self.names["video"][ex],
                        "text": f"{n_peers} bạn khác từng xem chung bài với bạn (ví dụ «{self.names['video'][ex]}») "
                                f"đã xem tiếp bài này."})
        topic = next((e for e in explanations if e["kind"] == "P1_concept"), None)
        if topic and self.names_zh["concept"][topic["via"]["concept"]].strip() not in self.tr.noisy:
            ci, vi = topic["via"]["concept"], topic["via"]["video"]
            out.append({"kind": "topic", "concept_idx": ci, "video_idx": vi,
                        "concept": self.names["concept"][ci], "video": self.names["video"][vi],
                        "text": f"Cùng chủ đề «{self.names['concept'][ci]}» với bài «{self.names['video'][vi]}» "
                                f"bạn đã xem."})
        return out

    def positions(self, s: int) -> dict[int, int]:
        seen = set(self._watched(s)[0].tolist())
        return {c: self.position(s, c) for c in {c for v in seen for c in self.video_courses.get(v, [])}}

    # ---------- API chính ----------
    def _check_k(self, k: int | None) -> int:
        k = int(self.cfg["default_k"] if k is None else k)  # KHÔNG dùng `k or default`: k=0 sẽ lặng lẽ thành 5
        if not 1 <= k <= int(self.cfg["max_k"]):
            raise ValueError(f"k phải trong [1, {self.cfg['max_k']}]")
        return k

    def top_k(self, student_id: str, k: int | None = None, exclude_next: bool = False,
              course_id: str | None = None) -> dict:
        """Top-K R-GCN (= evaluate). exclude_next=True: bỏ các video đã có trong "Học tiếp" (cùng k) — thẻ
        "Có thể bạn bỏ lỡ"; thứ tự còn lại giữ nguyên.
        course_id: chỉ giữ video của khóa đó (lọc danh sách đã xếp hạng, KHÔNG đổi điểm/thứ tự)."""
        k = self._check_k(k)
        s = self.index_of(student_id)
        V = self._view(s)
        strategy = self.strategy(s, V)
        excl = {x["video_idx"] for x in self.next_up(student_id, k, course_id)["items"]} if exclude_next else set()
        only = None if course_id is None else set(self.course_seq[self.course_of(course_id)][0])
        top, scores = self.ranked(s, k + len(excl) if only is None else len(self.video_ids), strategy, V)
        pairs = [(v, sc) for v, sc in zip(top, scores) if v not in excl and (only is None or v in only)][:k]
        pos = self.positions(s)
        prefer = V.course_order.anchor(s)[0] if course_id is None else self.course_of(course_id)
        recs = []
        for i, (v, sc) in enumerate(pairs, start=1):
            ex = self.explanations(s, v)
            ctx = self.course_context(s, v, pos, prefer, None if course_id is None else prefer)
            popular = strategy if strategy != "rgcn" else None
            recs.append({"rank": i, **self._video(v), "score": sc, "explanations": ex, "explained": bool(ex),
                         "context": ctx, "reasons": self.reasons(s, v, ctx, ex, V, popular)})
        n_hist = int(V.n_history[s])
        return {"student_id": student_id, "phase": self.cfg["phase"],
                "model": self.cfg["model_run"] if strategy == "rgcn" else "popularity", "strategy": strategy,
                "pool": "enrolled_courses" if strategy == "popularity_enrolled" else self.cfg["pool"], "k": k,
                "has_history": n_hist > 0, "n_history": n_hist, "new_student": self.is_new(s),
                "n_enrolled": int(V.n_enrolled[s]), "exclude_next": exclude_next, "n_excluded": len(excl),
                "session_watches": len(self.session.get(s, [])),
                "translation": SOURCE,
                "recommendations": recs}

    def next_up(self, student_id: str, k: int | None = None, course_id: str | None = None) -> dict:
        """"Học tiếp" = baseline Course-order (bảng L1) trên khung nhìn của sinh viên: video ĐỨNG SAU video xem gần nhất
        trong khóa được chọn, gần trước. CHỈ giữ phần thứ tự khóa (điểm > EPS) — phần phá hòa bằng độ phổ biến bị bỏ, nên
        danh sách = tiền tố đúng thứ tự evaluate.py và có thể ngắn hơn k (hết khóa / chưa xem gì).
        course_id: sinh viên TỰ chọn khóa → các video chưa xem sau vị trí trong khóa đó (chưa xem bài nào → từ đầu)."""
        k = self._check_k(k)
        s = self.index_of(student_id)
        V = self._view(s)
        users = torch.tensor([s])
        mask = V.pools.pool_mask(users, self.cfg["pool"])[0]
        score = V.course_order.score_batch(users)[0].float().masked_fill(~mask, float("-inf"))
        order = torch.sort(score, descending=True, stable=True).indices[:k].tolist()
        items_v = [v for v in order if score[v] > EPS]
        c, last_rank = V.course_order.anchor(s)
        if course_id is not None:
            c = self.course_of(course_id)
            last_rank = self.position(s, c)
            seen = set(self._watched(s)[0].tolist())
            items_v = [v for v, r in zip(*self.course_seq[c]) if r > last_rank and v not in seen][:k]
        out = {"student_id": student_id, "phase": self.cfg["phase"], "method": "course_order", "k": k,
               "session_watches": len(self.session.get(s, [])), "translation": SOURCE, "items": []}
        if course_id is not None and not last_rank:
            return self._course_start(s, k, out, [c])
        if c < 0 and int(V.n_history[s]) == 0 and int(V.n_enrolled[s]) > 0:
            return self._course_start(s, k, out)
        if c < 0:
            out["note"] = "Chưa có video nào đã xem thuộc một khóa → chưa có 'học tiếp'."
            return out
        vids, ranks = self.course_seq[c]
        last_v = vids[ranks.index(last_rank)]
        # mức xem (coverage) của video neo: phần video đã phát / độ dài, tính trước mốc (split.py); phiên demo = 1
        w = V.graph[WATCHED]
        m = (w.edge_index[0] == s) & (w.edge_index[1] == last_v)
        cov = float(w.coverage[m].max()) if "coverage" in w and m.any() else None
        out.update({"course_id": self.course_ids[c], "course_name": self.names["course"][c],
                    "course_name_zh": self.names_zh["course"][c], "n_videos": len(vids), "position": last_rank,
                    "last_video": {**self._video(last_v), "chapter": self.chapter.get((c, last_v))}, "last_video_coverage": cov})
        for i, v in enumerate(items_v, start=1):
            gap = self.rank_of[c][v] - last_rank
            out["items"].append({"rank": i, **self._video(v), "rank_in_course": self.rank_of[c][v], "gap": gap,
                                 "chapter": self.chapter.get((c, v))})
        if not out["items"]:
            out["note"] = "Đã xem hết các video phía sau trong khóa này."
        return out

    def _course_start(self, s: int, k: int, out: dict, only: list[int] | None = None) -> dict:
        """"Học tiếp" cho sinh viên CHƯA xem gì nhưng đã đăng ký: bài mở đầu của các khóa đã đăng ký — xen kẽ theo thứ
        tự chương (bài 1 mỗi khóa, rồi bài 2…). Khóa theo thứ tự quản trị chọn (sinh viên mới) / course index (dữ liệu).
        Luật theo giáo trình, KHÔNG phải baseline đã đo (Course-order cần video neo) → Implemented, chưa Validated."""
        courses = only or self.new_courses.get(s) or sorted(self.enrolled_of(s))
        seqs = [list(zip(*self.course_seq[c])) for c in courses]
        picked, seen = [], set()
        for depth in range(max((len(q) for q in seqs), default=0)):
            for c, q in zip(courses, seqs):
                if depth < len(q) and q[depth][0] not in seen and len(picked) < k:
                    seen.add(q[depth][0])
                    picked.append((c, *q[depth]))
        first = courses[0]
        out.update({"method": "course_start", "course_id": self.course_ids[first],
                    "course_name": self.names["course"][first], "course_name_zh": self.names_zh["course"][first],
                    "n_videos": len(self.course_seq[first][0]), "position": 0, "last_video": None,
                    "last_video_coverage": None, "n_courses": len(courses)})
        for i, (c, v, r) in enumerate(picked, start=1):
            out["items"].append({"rank": i, **self._video(v), "rank_in_course": r, "gap": None,
                                 "chapter": self.chapter.get((c, v)),
                                 "course_id": self.course_ids[c], "course_name": self.names["course"][c],
                                 "course_name_zh": self.names_zh["course"][c],
                                 "n_videos_course": len(self.course_seq[c][0])})
        if not out["items"]:
            out["note"] = "Các khóa đã đăng ký chưa có video trong đồ thị."
        return out

    # ---------- phiên demo: cập nhật tức thì (không train lại) ----------
    def session_info(self, student_id: str) -> dict:
        s = self.index_of(student_id)
        vids = self.session.get(s, [])
        return {"student_id": student_id, "n": len(vids), "max": int(self.cfg.get("max_session_watches", 20)),
                "watched": [self._video(v) for v in vids],
                "note": "Lượt xem GIẢ ĐỊNH trong phiên demo: chỉ trong bộ nhớ, mất khi tắt server, không ghi vào dữ "
                        "liệu, không ảnh hưởng sinh viên khác. Gợi ý tính lại bằng model đã train (không train lại)."}

    def add_watch(self, student_id: str, video_id: str) -> dict:
        s, v = self.index_of(student_id), self.video_of(video_id)
        with self._lock:
            extra = self.session.get(s, [])
            if len(extra) >= int(self.cfg.get("max_session_watches", 20)):
                raise ValueError(f"tối đa {self.cfg.get('max_session_watches', 20)} lượt xem mỗi phiên — đặt lại phiên")
            if v in set(self._watched(s)[0].tolist()):
                raise ValueError("video này đã có trong lịch sử của sinh viên")
            t = time.perf_counter()
            self.session[s] = extra + [v]
            self._views.pop(s, None)
            try:
                self._view(s)  # dựng ngay để đo thời gian tính lại
            except Exception:
                self.session[s] = extra
                raise
            ms = (time.perf_counter() - t) * 1000
        return {**self.session_info(student_id), "recompute_ms": round(ms, 1)}

    def reset_session(self, student_id: str) -> dict:
        s = self.index_of(student_id)
        with self._lock:
            self.session.pop(s, None)
            self._views.pop(s, None)
        return self.session_info(student_id)

    # ---------- GĐ3: lộ trình theo mục tiêu (khóa + video đích) ----------
    def course_of(self, course_id: str) -> int:
        try:
            return self.course_idx[course_id]
        except KeyError:
            raise UnknownCourse(course_id) from None

    def _watched(self, s: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(video, thời điểm) student s đã xem — graph phục vụ (trước mốc) + lượt xem trong phiên demo."""
        w = self._view(s).graph[WATCHED]
        m = w.edge_index[0] == s
        return w.edge_index[1][m], w.edge_time[m]

    def position(self, s: int, c: int) -> int:
        """chapter_rank của video s xem GẦN NHẤT trong khóa c (hòa thời điểm → video index lớn hơn, như
        Course-order); chưa xem video nào của c → 0."""
        hv, ht = self._watched(s)
        rank_of = self.rank_of[c]
        best = None
        for v, t in zip(hv.tolist(), ht.tolist()):
            if v in rank_of and (best is None or (t, v) > best[:2]):
                best = (t, v, rank_of[v])
        return best[2] if best else 0

    def courses(self, student_id: str) -> list[dict]:
        """122 khóa để chọn mục tiêu: khóa đã đăng ký trước, rồi khóa có nhiều video đã xem, rồi theo tên."""
        s = self.index_of(student_id)
        enrolled = self.enrolled_of(s)
        seen = set(self._watched(s)[0].tolist())
        out = []
        for c, (vids, _) in self.course_seq.items():
            n_seen = sum(v in seen for v in vids)
            out.append({"course_id": self.course_ids[c], "name": self.names["course"][c],
                        "name_zh": self.names_zh["course"][c], "n_videos": len(vids), "n_watched": n_seen,
                        "enrolled": c in enrolled, "position": self.position(s, c) if n_seen else 0})
        return sorted(out, key=lambda x: (not x["enrolled"], -x["n_watched"], x["name"]))

    def learning_path(self, student_id: str, course_id: str, target_rank: int | None = None,
                      length: int | None = None) -> dict:
        s, c = self.index_of(student_id), self.course_of(course_id)
        L = int(self.cfg.get("path_length", 10) if length is None else length)
        max_l = int(self.cfg.get("max_path_length", 20))
        if not 1 <= L <= max_l:
            raise ValueError(f"length phải trong [1, {max_l}]")
        vids, ranks = self.course_seq[c]
        if not vids:
            raise ValueError("khóa không có video trong đồ thị")
        n_max = max(ranks)
        target = n_max if target_rank is None else int(target_rank)
        if not min(ranks) <= target <= n_max:
            raise ValueError(f"target_rank phải trong [{min(ranks)}, {n_max}]")
        V = self._view(s)
        seen = set(self._watched(s)[0].tolist())
        pos = self.position(s, c)
        remaining = [(v, r) for v, r in zip(vids, ranks) if pos < r <= target and v not in seen]
        n_skipped = sum(1 for v, r in zip(vids, ranks) if r <= min(pos, target) and v not in seen)

        strategy = self.strategy(s, V)
        model = self.popularity if strategy.startswith("popularity") else V.model
        score = model.score_batch(torch.tensor([s]))[0].float()
        # hạng trong gợi ý CHUNG (cùng quy tắc top-K) — để thấy bước nào cũng nằm trong top-K
        order, _ = self.ranked(s, len(self.video_ids), strategy, V)
        global_rank = {v: i + 1 for i, v in enumerate(order)}
        chosen = remaining
        if len(remaining) > L:
            # sort ổn định trên danh sách đã theo thứ tự chương → hòa điểm: video sớm hơn trước
            idx = torch.sort(score[[v for v, _ in remaining]], descending=True, stable=True).indices[:L]
            chosen = sorted((remaining[i] for i in idx.tolist()), key=lambda x: x[1])
        steps = []
        for i, (v, r) in enumerate(chosen, start=1):
            ex = self.explanations(s, v)
            steps.append({"step": i, "rank_in_course": r, **self._video(v), "score": float(score[v]),
                          "global_rank": global_rank.get(v), "explanations": ex, "explained": bool(ex),
                          "reasons": self.reasons(s, v, None, ex, V)})  # vị trí đã hiện ở lộ trình → bỏ
        outline = [{"rank": r, "title": self.names["video"][v], "title_zh": self.names_zh["video"][v],
                    "watched": v in seen} for v, r in zip(vids, ranks)]
        return {"student_id": student_id, "course_id": course_id, "course_name": self.names["course"][c],
                "course_name_zh": self.names_zh["course"][c], "phase": self.cfg["phase"], "strategy": strategy,
                "model": self.cfg["model_run"] if strategy == "rgcn" else "popularity",
                "n_videos": len(vids), "position": pos, "target_rank": target, "length": L,
                "n_remaining": len(remaining), "n_skipped_before": n_skipped,
                "n_watched_in_course": sum(v in seen for v in vids),
                "session_watches": len(self.session.get(s, [])),
                "status": "Implemented, chưa Validated — lộ trình chưa được đánh giá offline hay với người dùng",
                "translation": SOURCE, "steps": steps, "outline": outline}
