# Kiến trúc hệ thống

## Nguyên tắc
Modular monolith, KHÔNG microservices. Tách ba tầng; training và serving
không chạy chung tiến trình (serving chỉ nạp artifact tĩnh, không train).

## Ba tầng
Cả ba chạy trên một laptop CPU (8 GB RAM).

1. **Dữ liệu (offline)** — ETL file thô → Parquet → graph → temporal split. Streaming.
2. **Mô hình (offline)** — train bằng `src/train/run.py`, sinh `model.pt` + `metrics.json`.
3. **Phục vụ (online)** — FastAPI nạp model tĩnh, trả Top-K + đường giải thích; trang web gọi API.

## Luồng dữ liệu
```
File thô MOOCCubeX (data/raw)
   │  DuckDB lọc CS subset          (filter_cs, build_edges, build_nodes)
   ▼
Parquet (interactions, nodes, edges) + id_maps.json
   │  build_graph.py
   ▼
hetero_graph.pt  (chỉ cạnh xuôi, chưa split)
   │  split.py    (cắt theo thời gian, thêm cạnh ngược SAU khi cắt)
   ▼
splits/split.pt ──► run.py ──► artifacts/<run>/ model.pt · metrics.json · per_user_*.parquet
                                   │
                                   ▼
                       FastAPI (src/serving) ──► frontend/
```
`id_maps.json` ánh xạ ID gốc ↔ index graph — thiếu nó thì kết quả không gắn
lại được với sinh viên/video thật khi serving.

## Mô hình R-GCN
```
HeteroData → R-GCN 2 lớp, h=64 (trọng số riêng cho 8 quan hệ) → node embeddings
          → dot-product cặp student-video → điểm → Top-K
          → Loss BPR + negative sampling (20% negative cùng khóa)
```
Student bắt đầu từ cùng một vector và nhận thông tin qua message passing
(`student_repr = aggregate`, inductive). Cấu hình chốt: `configs/model_rgcn.yaml`.

## Tầng phục vụ
- `recommender.py` — khởi động: nạp `split.pt` + `model.pt`, tính embedding **một lần** trên graph
  lịch sử của `serving.phase`. Mỗi request chỉ chấm điểm và sắp xếp, cùng quy tắc với khung đánh giá.
- `db.py` — DuckDB in-memory, chỉ đọc Parquet; mọi view có thời gian cắt tại cùng mốc với graph phục vụ.
- `translate.py` + `translations_vi.csv` — tên tiếng Việt, chỉ để hiển thị.
- `api.py` — `/health`, `/recommend`, `/profile`, `/students`, `/admin/summary`, `/admin/data`,
  `/admin/students`; phục vụ `frontend/` tại `/` (cùng origin, không cần CORS).

## Lưu trữ
| Giai đoạn | Nơi | Định dạng | Vai trò |
|---|---|---|---|
| Nguồn thật | `data/raw/` | JSON / TXT | file tải từ MOOCCubeX, chỉ đọc |
| Trung gian ETL | `data/interim/` | Parquet | out-of-core, nén tốt; serving đọc metadata + lịch sử |
| Graph | `data/processed/` | PyG HeteroData `.pt`, `id_maps.json` | đầu vào train + serving |
| Kết quả | `artifacts/<run>/` | `model.pt`, `metrics.json`, Parquet | đánh giá, phân tích, serving |

Không dùng SQLite/Postgres: demo chỉ đọc, ghi lịch sử từ giao diện nằm ngoài phạm vi.
Không dùng graph DB (Neo4j): graph sau lọc đủ nhỏ để nằm trong RAM.
