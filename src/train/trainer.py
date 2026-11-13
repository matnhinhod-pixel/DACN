"""trainer.py — Vòng train chung: BPR, negative sampling, early stopping, log.

Lưu đủ để TÁI LẬP: seed, config, lịch sử từng epoch, checkpoint tốt nhất. Đây là bằng chứng
khi hội đồng hỏi "sao em biết cái này tốt hơn".

Một epoch (full-graph, graph nhỏ):
    xáo cạnh SUPERVISION (nhãn) → chia lô batch_size → mỗi lô:
        emb = encoder(train-graph MESSAGE-PASSING)       # không chứa nhãn (split.py đảm bảo)
        neg = video user CHƯA xem trong train (sampling.sample_negatives; hard_neg_ratio > 0 →
              trộn video cùng khóa với positive, sampling.CourseNegativeSampler)
        loss BPR = -log σ(<u, v+> - <u, v->)              (Rendle et al., 2009)
    → đánh giá val (CÙNG evaluate_model như lúc báo cáo, pool global, warm user val)
    → giữ trọng số có val metric tốt nhất; dừng nếu không cải thiện sau `early_stop_patience`.

Test KHÔNG đi qua đây — chỉ chấm một lần ở run.py sau khi train xong.
"""

from __future__ import annotations

import copy
import time

import torch
import torch.nn.functional as F

from src.eval.evaluate import evaluate_model
from src.graph.sampling import CourseNegativeSampler, sample_negatives
from src.graph.schema import STUDENT, VIDEO, WATCHED


class Trainer:
    def __init__(self, model, config, logger=None):
        self.model = model
        self.config = config or {}
        self.logger = logger or print

    def train(self, train_graph, train_edges, val=None):
        c, m = self.config, self.model
        seed = int(c.get("seed", 42))
        torch.manual_seed(seed)
        gen = torch.Generator().manual_seed(seed)
        enc = m.encoder
        opt = torch.optim.Adam(enc.parameters(), lr=float(c.get("lr", 0.005)),
                               weight_decay=float(c.get("weight_decay", 1e-4)))
        epochs = int(c.get("epochs", 50))
        bs = int(c.get("batch_size", 2048))
        n_neg = int(c.get("num_neg_samples", 1))
        patience = int(c.get("early_stop_patience", 10))
        eval_every = int(c.get("eval_every", 1))
        metric = c.get("early_stop_metric", "recall@10")
        assert c.get("loss", "bpr") == "bpr", "Hiện chỉ cài BPR"

        pos = train_edges.long()  # [2, P] (student, video) nhãn supervision
        # negative không được là video user đã xem ở BẤT KỲ đâu trong train (message + nhãn)
        seen = torch.cat([train_graph[WATCHED].edge_index, pos], 1)
        n_items = train_graph[VIDEO].num_nodes
        hard_ratio = float(c.get("hard_neg_ratio", 0.0))
        sampler = CourseNegativeSampler(train_graph, hard_ratio) if hard_ratio > 0 else None

        best, best_state, bad, hist = -1.0, None, 0, []
        if m.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for ep in range(1, epochs + 1):
            t0 = time.time()
            enc.train()
            perm = torch.randperm(pos.size(1), generator=gen)
            tot, nb = 0.0, 0
            for s in range(0, len(perm), bs):
                b = pos[:, perm[s:s + bs]]
                if sampler is None:
                    neg = sample_negatives(b[0], seen, n_items, n_neg, gen)  # [B, n_neg]
                else:
                    neg = sampler(b[0], b[1], seen, n_neg, gen)              # trộn cùng khóa
                emb = m.encode(train_graph)
                u = emb[STUDENT][b[0].to(m.device)]                       # [B, d]
                vp = emb[VIDEO][b[1].to(m.device)]                        # [B, d]
                vn = emb[VIDEO][neg.to(m.device)]                         # [B, n_neg, d]
                diff = (u * vp).sum(-1, keepdim=True) - torch.einsum("bd,bnd->bn", u, vn)
                loss = -F.logsigmoid(diff).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot, nb = tot + loss.item(), nb + 1
            rec = {"epoch": ep, "loss": tot / nb, "seconds": round(time.time() - t0, 3)}

            if val is not None and ep % eval_every == 0:
                g_val, t_val, warm_val = val
                _, summ = evaluate_model(m, g_val, t_val, warm_val, k_values=[5, 10, 20],
                                         scopes=["global"], bootstrap_samples=0, seed=seed)
                score = summ["global"][metric]
                rec["val_" + metric] = score
                if score > best:
                    best, bad = score, 0
                    best_state = copy.deepcopy(enc.state_dict())
                    rec["best"] = True
                else:
                    bad += 1
            hist.append(rec)
            self.logger(f"  epoch {ep:3d}  loss {rec['loss']:.4f}  "
                        + (f"val {metric} {rec.get('val_' + metric, float('nan')):.4f}  " if val else "")
                        + f"{rec['seconds']:.2f}s" + ("  *" if rec.get("best") else ""))
            if val is not None and bad >= patience:
                self.logger(f"  early stop: {patience} lần đánh giá không cải thiện")
                break

        if best_state is not None:
            enc.load_state_dict(best_state)
        m.history = hist
        m.train_summary = {
            "epochs_run": len(hist), "best_val_" + metric: best,
            "best_epoch": max((h["epoch"] for h in hist if h.get("best")), default=None),
            "sec_per_epoch": round(sum(h["seconds"] for h in hist) / len(hist), 3),
            "device": m.device.type,
            "peak_gpu_mb": (round(torch.cuda.max_memory_allocated() / 2**20, 1)
                            if m.device.type == "cuda" else None),
        }
        return m.train_summary
