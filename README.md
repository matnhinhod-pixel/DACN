# HGNN Learning Recommendation System

Đồ án chuyên ngành: hệ gợi ý video học tiếp theo trên MOOC bằng Heterogeneous
Graph Neural Network (R-GCN), có giải thích kiểm chứng được.

> **Research prototype**, không phải sản phẩm thị trường. Giá trị nằm ở phương
> pháp và bằng chứng (R-GCN có vượt baseline không, trong điều kiện nào).

## Cài đặt (Ubuntu, CPU)
```bash
make setup           # tạo .venv + cài torch CPU + dependencies
source .venv/bin/activate
make test            # test_split_leakage + test_metrics phải PASS
```

## Quy trình (khớp roadmap)
| Lệnh | Việc | Tuần |
|---|---|---|
| `make etl`      | Lọc CS subset → Parquet (đo peak RAM) | W02 |
| `make graph`    | Build HeteroData + temporal split | W03 |
| `make baseline` | Popularity + Course-order qua khung đánh giá | W04 |
| `make api`      | FastAPI demo | W07–08 |

## Phần cứng & môi trường
- Ubuntu, i5-11320H, **8 GB RAM**, không GPU CUDA.
- ETL streaming ở local (DuckDB → Parquet). Train GNN đẩy lên **Kaggle**.
- PIN version trong `requirements.txt` TRÙNG Kaggle để kết quả không lệch.

## Cấu trúc
```
configs/   tham số (YAML) — đổi thí nghiệm không sửa code
src/etl/   lọc dữ liệu, build graph (streaming, 8 GB-safe)
src/graph/ schema + temporal split (chống leakage) + sampling
src/models/ baseline + R-GCN (cùng interface base.py)
src/eval/  metrics + full ranking + explainability
src/train/ vòng train, entrypoint
src/serving/ FastAPI (nạp model tĩnh)
tests/     test leakage (BẮT BUỘC pass) + metrics + api
docs/      methodology.md, architecture.md
```

## Nguyên tắc (xem DAILY_CHECKLIST)
1. Luôn có một thứ chạy end-to-end. 2. Đổi một biến mỗi run. 3. Mỗi ngày một
artifact. 4. Số đẹp bất thường → nghi leakage. 5. Chưa khóa lõi thì chưa mở rộng.

## Dữ liệu
MOOCCubeX (mooccube2), CS subset. License GPL-3.0. Trích dẫn Yu et al., CIKM 2021.
Tải: https://github.com/THU-KEG/MOOCCubeX — chỉ tải file cần (xem configs/data.yaml).
