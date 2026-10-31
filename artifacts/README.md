# artifacts/

Output train tải từ Kaggle về. Mỗi run một thư mục con, vd `rgcn_v1/`:
- `model.pt` — checkpoint
- `embeddings.pt` — embedding precompute để serving nhanh
- `metrics.json` — số liệu đánh giá (giữ lại để đối chiếu)

File .pt bị .gitignore (nặng). Giữ metrics.json để so sánh giữa các run.
