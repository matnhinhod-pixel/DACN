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
  Có đăng ký mà chưa xem → vẫn R-GCN (nhỉnh hơn Popularity, chưa vững). Student có lịch sử: giữ nguyên = evaluate.
- Giải thích: ≤ `serving.paths_per_type` đường mỗi loại, chọn NGẪU NHIÊN xác định theo (student, video) — không
  chọn đường "đẹp" (như W06). Mọi đường qua `verify_path` (correctness). Fidelity CHƯA đo ở đây → gắn nhãn rõ.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path as FsPath

ROOT = FsPath(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.eval.analysis import load_gnn  # noqa: E402
from src.eval.explain import PATH_TYPES, PathFinder, describe, load_names, sample_paths, verify_path  # noqa: E402
from src.graph.sampling import CandidatePools  # noqa: E402
from src.graph.schema import ENROLLED_IN, WATCHED  # noqa: E402
from src.models.popularity import PopularityRecommender  # noqa: E402
from src.serving.translate import SOURCE, Translator  # noqa: E402


class UnknownStudent(KeyError):
    """student_id không có trong id_maps.json (ngoài tập 4.845 sinh viên của dữ liệu)."""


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
        self.model.prepare(self.graph)  # embedding một lần
        self.pools = CandidatePools(self.graph)

        ids = json.loads((self.root / cfg["processed_dir"] / "id_maps.json").read_text(encoding="utf-8"))
        self.student_ids, self.video_ids = ids["student"], ids["video"]
        self.student_idx = {s: i for i, s in enumerate(self.student_ids)}
        # tên GỐC (tiếng Trung) + tên HIỂN THỊ (đã dịch nếu có trong translations_vi.csv, thiếu → giữ gốc)
        self.names_zh = load_names(self.root)
        self.tr = Translator.load()
        self.names = {k: [self.tr(x)[0] for x in v] for k, v in self.names_zh.items()}
        self.finder = PathFinder(self.graph)
        self.n_history = torch.bincount(self.graph[WATCHED].edge_index[0], minlength=len(self.student_ids))
        self.n_enrolled = torch.bincount(self.graph[ENROLLED_IN].edge_index[0], minlength=len(self.student_ids))
        self.popularity = PopularityRecommender()
        self.popularity.prepare(self.graph)  # đếm trên CÙNG graph lịch sử phục vụ (như khung đánh giá)

    # ---------- tra cứu ----------
    def index_of(self, student_id: str) -> int:
        try:
            return self.student_idx[student_id]
        except KeyError:
            raise UnknownStudent(student_id) from None

    # ---------- xếp hạng ----------
    def strategy(self, s: int) -> str:
        """'popularity' nếu student không có lượt xem lẫn khóa đăng ký nào trước mốc, ngược lại 'rgcn'."""
        return "popularity" if int(self.n_history[s]) == 0 and int(self.n_enrolled[s]) == 0 else "rgcn"

    def ranked(self, s: int, k: int, strategy: str = "rgcn") -> tuple[list[int], list[float]]:
        """Top-k video index + điểm cho student index s (cùng quy tắc evaluate.py)."""
        users = torch.tensor([s])
        mask = self.pools.pool_mask(users, self.cfg["pool"])
        model = self.popularity if strategy == "popularity" else self.model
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

    def shown_paths(self, s: int, v: int) -> tuple[dict, dict]:
        """(mọi đường theo loại, đường ĐƯỢC HIỂN THỊ) — chọn ngẫu nhiên xác định theo (student, video).
        Một nguồn duy nhất cho /recommend và phần kiểm correctness của trang Quản trị."""
        paths = self.finder.find_paths(s, v, PATH_TYPES)
        return paths, sample_paths(paths, int(self.cfg["paths_per_type"]), seed=s * 1_000_003 + v)

    def explanations(self, s: int, v: int) -> list[dict]:
        paths, chosen = self.shown_paths(s, v)
        out = []
        for kind in PATH_TYPES:
            for p in chosen[kind]:
                assert verify_path(self.graph, p), "đường giải thích không có thật trong graph lịch sử"
                out.append({"kind": kind, "text": describe(p, self.names), "text_zh": describe(p, self.names_zh),
                            "via": dict(p.via), "via_nodes": self.node_labels(p.via),
                            "n_paths_of_kind": len(paths[kind]),
                            "fidelity": "chưa đo (W06: partial fidelity — xem docs/methodology.md)"})
        return out

    # ---------- API chính ----------
    def top_k(self, student_id: str, k: int | None = None) -> dict:
        k = int(self.cfg["default_k"] if k is None else k)  # KHÔNG dùng `k or default`: k=0 sẽ lặng lẽ thành 5
        if not 1 <= k <= int(self.cfg["max_k"]):
            raise ValueError(f"k phải trong [1, {self.cfg['max_k']}]")
        s = self.index_of(student_id)
        strategy = self.strategy(s)
        top, scores = self.ranked(s, k, strategy)
        recs = []
        for pos, (v, sc) in enumerate(zip(top, scores), start=1):
            ex = self.explanations(s, v)
            recs.append({"rank": pos, "video_id": self.video_ids[v], "video_idx": v,
                         "title": self.names["video"][v], "title_zh": self.names_zh["video"][v],
                         "translated": self.tr(self.names_zh["video"][v])[1], "score": sc, "explanations": ex,
                         "explained": bool(ex)})
        n_hist = int(self.n_history[s])
        return {"student_id": student_id, "phase": self.cfg["phase"],
                "model": self.cfg["model_run"] if strategy == "rgcn" else "popularity", "strategy": strategy,
                "pool": self.cfg["pool"], "k": k, "has_history": n_hist > 0, "n_history": n_hist,
                "n_enrolled": int(self.n_enrolled[s]),
                "translation": SOURCE,
                "recommendations": recs}
