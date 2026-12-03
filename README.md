# HGNN Learning Recommendation System

Đồ án chuyên ngành: hệ gợi ý video học tiếp theo trên MOOC bằng Heterogeneous
Graph Neural Network (R-GCN), có giải thích kiểm chứng được.

> **Research prototype**, không phải sản phẩm thị trường. Giá trị nằm ở phương
> pháp và bằng chứng (R-GCN có vượt baseline không, trong điều kiện nào).

## Kết quả chính (test, pool toàn cục, 841 sinh viên)
| Model | Recall@10 |
|---|---|
| Course-order | 0,1992 |
| **R-GCN** (5 seed) | 0,0698 ± 0,0105 |
| LightGCN | 0,0557 |
| Content-based | 0,0466 |
| R-GCN chỉ student–video | 0,0388 |
| GCN đồng nhất | 0,0324 |
| Popularity | 0,0073 |

R-GCN hơn graph chỉ student–video (RQ1) và GCN đồng nhất (RQ2), nhưng **thua Course-order**
(RQ3). Giải thích bằng đường đi đạt **partial fidelity**. Chi tiết, kiểm định và giới hạn:
[docs/methodology.md](docs/methodology.md).

## Cài đặt (Ubuntu, CPU, Python 3.12)
Makefile của dự án tên là `tasks.mk`, nên lệnh nào cũng kèm `-f tasks.mk`.
```bash
make -f tasks.mk setup      # tạo .venv + torch CPU + dependencies
source .venv/bin/activate   # các lệnh dưới cần venv đang bật
make -f tasks.mk test       # leakage BẮT BUỘC pass
```
Clone mới chưa có `data/` và `model.pt` (không commit), nên test cần dữ liệu thật sẽ skip.

## Quy trình
| Lệnh (`make -f tasks.mk …`) | Việc |
|---|---|
| `etl` | Lọc CS subset từ file thô → Parquet (đo peak RAM) |
| `graph` | Build HeteroData + temporal split |
| `baseline` | Popularity, Course-order, Content-based qua khung đánh giá |
| `report`, `analysis` | Bảng L1 và phân tích RQ1–RQ3 từ artifacts đã train |
| `explain`, `explain-sanity`, `explain-compare`, `explain-best` | Giải thích + fidelity (mỗi lần fidelity ~1 giờ CPU) |
| `ablation`, `ablation-graph`, `ablation-nofilter` | Chạy ablation (5 seed) |
| `report-ablation`, `analysis-ablation`, `report-final` | Bảng ablation, phân tích lỗi, kiểm định Holm |
| `api` | FastAPI + giao diện web tại http://127.0.0.1:8000/ |

Train một model: `src/train/run.py`, ví dụ
```bash
python src/train/run.py --model rgcn --seed 1 --tag thu_s1 --no-log   # → artifacts/rgcn_thu_s1/
```
`tasks.mk` chưa có target riêng để train lại bộ model chính của bảng L1.

## Giao diện
- `/` — sinh viên: top-5 gợi ý, đồ thị giải thích, hồ sơ học tập.
- `/admin.html` — model & RQ, explainability, dữ liệu, tra cứu sinh viên.

Cần `data/` và các artifacts đã train trên máy. Chi tiết: [frontend/README.md](frontend/README.md).

## Phần cứng & môi trường
- Ubuntu, i5-11320H, **8 GB RAM**, không GPU CUDA.
- ETL streaming (DuckDB → Parquet). **Toàn bộ train chạy trên CPU của máy này**
  (R-GCN ~5 giây/epoch, ~1 GB RAM), không dùng GPU cloud.
- Tái lập: `train.deterministic: true` (CPU 1 luồng); version pin trong `requirements.txt`.

## Cấu trúc
```
configs/     tham số (YAML) — đổi thí nghiệm không sửa code
src/etl/     lọc dữ liệu, build graph (streaming, 8 GB-safe)
src/graph/   schema + temporal split (chống leakage) + sampling
src/models/  baseline + R-GCN (cùng interface base.py)
src/eval/    metrics, full ranking, explainability, báo cáo
src/train/   vòng train, entrypoint
src/serving/ FastAPI (nạp model tĩnh)
frontend/    HTML + JS thuần, thư viện lưu sẵn (chạy offline)
tests/       leakage, metrics, evaluate, R-GCN, explain, API + E2E
docs/        methodology.md, architecture.md
artifacts/   metrics.json + báo cáo (.md) của các run
```

## Nguyên tắc (xem DAILY_CHECKLIST)
1. Luôn có một thứ chạy end-to-end. 2. Đổi một biến mỗi run. 3. Mỗi ngày một
artifact. 4. Số đẹp bất thường → nghi leakage. 5. Chưa khóa lõi thì chưa mở rộng.

## Dữ liệu
MOOCCubeX (mooccube2), CS subset, học kỳ thu 2020. License GPL-3.0. Trích dẫn Yu et al., CIKM 2021.
Tải: https://github.com/THU-KEG/MOOCCubeX — chỉ tải file cần (xem `configs/data.yaml`).
