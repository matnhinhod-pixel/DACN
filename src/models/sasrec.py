"""sasrec.py — SASRec: mô hình BIẾT THỨ TỰ XEM (Kang & McAuley 2018), đối chứng cho RQ3.

Thiết kế chốt TRƯỚC khi có số: docs/methodology.md "SASRec — mô hình biết thứ tự xem" (2026-12-18).

Ý tưởng: R-GCN thấy lịch sử như một TẬP video (không biết video nào xem gần nhất). SASRec đọc lịch sử như
một CHUỖI theo thời gian và dùng self-attention nhân quả để đoán video tiếp theo. Nếu "thiếu thứ tự" là lý do
R-GCN thua Course-order thì SASRec phải hơn R-GCN.

    chuỗi u = [v_1, …, v_n] (xếp theo edge_time, hòa → index video; giữ max_len video CUỐI)
    h_t = Transformer_nhân_quả(E[v_1..v_t] · √d + P[1..t])          # P = embedding vị trí học được
    điểm(u, v) = h_n · E[v]                                         # embedding vào/ra dùng chung

Train: cross-entropy trên MỌI video ở mọi vị trí (đoán v_{t+1} từ h_t) — 4.098 video nên softmax đầy đủ rẻ
(Klenitskiy & Vasilev 2023: CE cải thiện SASRec rõ so với BCE 1 âm của bài gốc). Early stopping theo val R@10
bằng CÙNG evaluate_model như mọi model.

Chống leakage: chuỗi lúc chấm CHỈ lấy từ graph lịch sử truyền vào prepare() (val: train · test: train + val).
Chuỗi train = graph lịch sử của val (= mọi lượt xem trước mốc val = cạnh message + nhãn train; fit() kiểm khớp
từng cạnh). Test không bao giờ vào fit().

Đệm bên PHẢI (chuỗi ngắn đặt ở đầu, đuôi là 0): với mặt nạ nhân quả, vị trí thật chỉ nhìn vị trí thật đứng
trước → không cần key_padding_mask (tránh NaN khi cả hàng bị che).
"""

from __future__ import annotations

import copy
import math
import time
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.graph.schema import STUDENT, VIDEO, WATCHED

from .base import BaseRecommender


def build_sequences(graph, max_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Chuỗi video đã xem của MỌI sinh viên trong graph → (seq [U, max_len] chỉ số video + 1, 0 = đệm; len [U]).
    Xếp theo (edge_time, video) để hòa thời điểm vẫn xác định; giữ max_len video cuối."""
    n_u = graph[STUDENT].num_nodes
    w = graph[WATCHED]
    src, dst, t = w.edge_index[0], w.edge_index[1], w.edge_time.long()
    # sắp ổn định theo (user, time, video): khóa ghép dạng số nguyên, không dùng sort nhiều lần
    order = torch.argsort(dst, stable=True)
    order = order[torch.argsort(t[order], stable=True)]
    order = order[torch.argsort(src[order], stable=True)]
    src, dst = src[order], dst[order]
    counts = torch.bincount(src, minlength=n_u)
    starts = torch.cumsum(counts, 0) - counts
    pos_in_user = torch.arange(len(src)) - starts[src]          # 0..n_u-1 trong chuỗi của user
    keep_from = (counts - max_len).clamp(min=0)                 # bỏ phần đầu nếu dài hơn max_len
    keep = pos_in_user >= keep_from[src]
    seq = torch.zeros(n_u, max_len, dtype=torch.long)
    seq[src[keep], (pos_in_user - keep_from[src])[keep]] = dst[keep] + 1
    return seq, counts.clamp(max=max_len)


class SASRecEncoder(nn.Module):
    def __init__(self, n_items: int, hidden_dim: int = 64, num_layers: int = 2, num_heads: int = 1,
                 max_len: int = 50, dropout: float = 0.2):
        super().__init__()
        self.item = nn.Embedding(n_items + 1, hidden_dim, padding_idx=0)
        self.pos = nn.Embedding(max_len, hidden_dim)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(hidden_dim, num_heads, dim_feedforward=hidden_dim, dropout=dropout,
                                           activation="relu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(hidden_dim)
        self.register_buffer("causal", torch.triu(torch.ones(max_len, max_len, dtype=torch.bool), 1), persistent=False)
        nn.init.normal_(self.item.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        with torch.no_grad():
            self.item.weight[0].zero_()

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """seq [B, L] → h [B, L, d]; h[:, t] chỉ phụ thuộc seq[:, :t+1]."""
        L = seq.size(1)
        x = self.item(seq) * math.sqrt(self.item.embedding_dim) + self.pos.weight[:L].unsqueeze(0)
        x = self.drop(x) * (seq > 0).unsqueeze(-1)
        h = self.blocks(x, mask=self.causal[:L, :L], is_causal=True)
        return self.norm(h)

    def item_weights(self) -> torch.Tensor:
        return self.item.weight[1:]                              # [N, d], bỏ hàng đệm


class SASRecRecommender(BaseRecommender):
    name = "sasrec"
    uses_validation = True  # run.py truyền val cho early stopping

    def __init__(self, config: dict | None = None):
        c = config or {}
        self.hidden_dim = int(c.get("hidden_dim", 64))
        self.num_layers = int(c.get("num_layers", 2))
        self.num_heads = int(c.get("num_heads", 1))
        self.max_len = int(c.get("max_len", 50))
        self.dropout = float(c.get("dropout", 0.2))
        self.device = torch.device("cpu")
        self.encoder: SASRecEncoder | None = None
        self.history, self.train_summary = [], None

    def build(self, graph) -> None:
        self.num_items = graph[VIDEO].num_nodes
        self.encoder = SASRecEncoder(self.num_items, self.hidden_dim, self.num_layers, self.num_heads,
                                     self.max_len, self.dropout)

    # ---- train ----
    def fit(self, train_graph, train_edges, val=None, train_config: dict | None = None) -> None:
        assert val is not None, "SASRec cần graph lịch sử val (= mọi lượt xem train) để dựng chuỗi + early stopping"
        g_seq = val[0]
        # Chuỗi train = cạnh message + nhãn train; kiểm KHỚP TỪNG CẠNH với graph lịch sử val (không lấy gì ngoài train)
        n_v = train_graph[VIDEO].num_nodes
        key = lambda ei: set((ei[0] * n_v + ei[1]).tolist())  # noqa: E731
        train_set = key(train_graph[WATCHED].edge_index) | key(train_edges.long())
        assert key(g_seq[WATCHED].edge_index) == train_set, "graph lịch sử val phải trùng cạnh train (message + nhãn)"
        if self.encoder is None:
            self.build(train_graph)

        c = train_config or {}
        seed = int(c.get("seed", 42))
        torch.manual_seed(seed)
        gen = torch.Generator().manual_seed(seed)
        enc = self.encoder
        opt = torch.optim.Adam(enc.parameters(), lr=float(c.get("lr", 0.001)),
                               weight_decay=float(c.get("weight_decay", 0.0)))
        epochs, bs = int(c.get("epochs", 100)), int(c.get("batch_size", 128))
        patience, metric = int(c.get("early_stop_patience", 10)), c.get("early_stop_metric", "recall@10")

        # chuỗi dài max_len + 1: đầu vào = [:-1], đích = [1:]
        seq, lens = build_sequences(g_seq, self.max_len + 1)
        users = torch.nonzero(lens >= 2).flatten()
        inp, tgt = seq[users, :-1], seq[users, 1:] - 1           # đích = chỉ số video; -1 = đệm (bỏ qua)

        best, best_state, bad = -1.0, None, 0
        for ep in range(1, epochs + 1):
            t0 = time.time()
            enc.train()
            perm = torch.randperm(len(users), generator=gen)
            tot, nb = 0.0, 0
            for s in range(0, len(perm), bs):
                b = perm[s:s + bs]
                h = enc(inp[b])                                  # [B, L, d]
                logits = h @ enc.item_weights().T                # [B, L, N]
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt[b].reshape(-1), ignore_index=-1)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot, nb = tot + loss.item(), nb + 1
            rec = {"epoch": ep, "loss": tot / nb, "seconds": round(time.time() - t0, 3)}

            from src.eval.evaluate import evaluate_model
            g_val, t_val, warm_val = val
            _, summ = evaluate_model(self, g_val, t_val, warm_val, k_values=[5, 10, 20], scopes=["global"],
                                     bootstrap_samples=0, seed=seed)
            score = summ["global"][metric]
            rec["val_" + metric] = score
            if score > best:
                best, bad, best_state, rec["best"] = score, 0, copy.deepcopy(enc.state_dict()), True
            else:
                bad += 1
            self.history.append(rec)
            print(f"  epoch {ep:3d}  loss {rec['loss']:.4f}  val {metric} {score:.4f}  {rec['seconds']:.2f}s"
                  + ("  *" if rec.get("best") else ""))
            if bad >= patience:
                print(f"  early stop: {patience} lần đánh giá không cải thiện")
                break

        enc.load_state_dict(best_state)
        self.train_summary = {
            "epochs_run": len(self.history), "best_val_" + metric: best,
            "best_epoch": max(h["epoch"] for h in self.history if h.get("best")),
            "sec_per_epoch": round(sum(h["seconds"] for h in self.history) / len(self.history), 3),
            "n_train_sequences": int(len(users)), "device": "cpu"}

    # ---- chấm ----
    @torch.no_grad()
    def prepare(self, history_graph) -> None:
        """Vector mỗi sinh viên = h tại video CUỐI trong chuỗi lịch sử của giai đoạn. Không có lịch sử → 0."""
        self.encoder.eval()
        self.num_items = history_graph[VIDEO].num_nodes
        seq, lens = build_sequences(history_graph, self.max_len)
        user = torch.zeros(len(seq), self.hidden_dim)
        has = torch.nonzero(lens > 0).flatten()
        for s in range(0, len(has), 512):
            b = has[s:s + 512]
            h = self.encoder(seq[b])
            user[b] = h[torch.arange(len(b)), lens[b] - 1]
        self._user = user
        self._items = self.encoder.item_weights().detach()

    @torch.no_grad()
    def score_batch(self, user_idx: torch.Tensor) -> torch.Tensor:
        return self._user[torch.as_tensor(user_idx).long()] @ self._items.T

    def score(self, student_id, candidate_items: Sequence) -> list[float]:
        s = self.score_batch(torch.tensor([int(student_id)]))[0]
        return [float(s[int(i)]) for i in candidate_items]
