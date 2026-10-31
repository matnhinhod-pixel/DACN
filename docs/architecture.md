# Kiến trúc hệ thống

## Nguyên tắc
Modular monolith, KHÔNG microservices. Tách ba tầng; training và serving
không chạy chung tiến trình (serving chỉ nạp artifact tĩnh).

## Ba tầng
1. **Dữ liệu (offline)** — ETL file thô → Parquet → graph. Chạy local, streaming.
2. **Mô hình (offline/cloud)** — train trên Kaggle (GPU), sinh checkpoint + embedding + metrics.
3. **Phục vụ (online)** — FastAPI nạp model tĩnh, trả Top-K; frontend gọi API.

## Luồng dữ liệu graph
```
PostgreSQL/SQLite (nguồn thật)
   │  export/sync
   ▼
DuckDB lọc CS subset ──► Parquet (nodes/edges) + id_maps.json
                           │  build_graph.py
                           ▼
                      HeteroData (.pt) ──► train trên Kaggle
                                             │
                                             ▼
                               embeddings.pt + model.pt
                                             │  tải về
                                             ▼
                               FastAPI serving (CPU, laptop)
```
`id_maps.json` ánh xạ ID gốc ↔ index graph — thiếu nó thì embedding không gắn
lại được với sinh viên/video thật khi serving.

## Mô hình R-GCN
```
HeteroData → RGCN Encoder (message passing theo relation) → node embeddings
          → Scorer (dot-product/MLP trên cặp student-video) → điểm → Top-K
          → Loss BPR/BCE + negative sampling
```
student_repr = aggregate (inductive) để phục vụ được sinh viên mới.

## Lưu trữ graph — ba nơi, ba vai trò
| Giai đoạn | Nơi | Định dạng | Vai trò |
|---|---|---|---|
| Nguồn thật | SQLite/Postgres | bảng quan hệ | UI ghi/đọc lịch sử |
| Trung gian ETL | ổ đĩa | Parquet | out-of-core, nén tốt |
| Train | file .pt | PyG HeteroData | object trong RAM (nhỏ) |
| Serving | artifacts/ | embeddings.pt + id_maps | precompute, tra cứu nhanh |

Không dùng graph DB (Neo4j): graph sau lọc quá nhỏ, không cần.
