# artifacts/

Output của các lần train và phân tích, tất cả sinh trên máy local (CPU).

Mỗi run một thư mục con `<model>_<tag>/`, vd `rgcn_wd0_s42/` (R-GCN, weight_decay 0, seed 42):
- `metrics.json` — số liệu val/test + seed, ghi đè config, git commit (**được commit**)
- `model.pt` — trọng số encoder, chỉ model có train bằng GNN (gitignored)
- `per_user_val.parquet`, `per_user_test.parquet` — metric từng sinh viên (gitignored, chạy lại `run.py` để có)

Bộ model của bảng L1 và serving là `rgcn_wd0_s*`, `lightgcn_wd0_s*`, `gcn_homogeneous_wd0_s*`,
`rgcn_sv_wd0_s*` (chỉ student–video), seed {42,1,2,3,4}, cùng `popularity/`, `course_order/`, `content_based/`. Các thư mục khác là
thử nghiệm tuning và ablation (nhật ký: `experiment_log.md`).

File `.md` ở thư mục này là báo cáo do code sinh ra (`report.py`, `analysis.py`, `explain.py`).
`explain_*.parquet` và `*.log` không commit.
