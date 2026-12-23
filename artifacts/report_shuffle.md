# Đồ thị xáo trộn — đối chứng nội dung đồ thị — `python src/eval/report.py --shuffle`

Thiết kế + tiêu chí chốt 2026-12-10 TRƯỚC khi có số (docs/methodology.md "Đồ thị xáo trộn"). Một biến: `model.shuffle_static: <seed>` — covers + contains (và rev_*) nối lại ngẫu nhiên GIỮ BẬC, không cạnh trùng; watched, enrolled_in, cấu hình, split, hard negative giữ nguyên. 5 seed [42, 1, 2, 3, 4], pool global, warm user. **Đạt ⇔ CI 95% (paired bootstrap 2000 lần theo user) của thật − xáo trộn > 0 ở ≥ 4/5 seed trên CẢ val lẫn test.**

## 1. Kết quả

| model | val recall@10 | val ndcg@10 | test recall@10 | test ndcg@10 |
|---|---|---|---|---|
| R-GCN đồ thị thật (mốc L1) | 0.1038 ± 0.0037 | 0.0681 ± 0.0030 | 0.0698 ± 0.0105 | 0.0442 ± 0.0047 |
| R-GCN đồ thị xáo trộn | 0.0790 ± 0.0058 | 0.0515 ± 0.0049 | 0.0497 ± 0.0058 | 0.0326 ± 0.0037 |
| R-GCN chỉ student–video (RQ1) | 0.0594 ± 0.0087 | 0.0386 ± 0.0053 | 0.0388 ± 0.0088 | 0.0242 ± 0.0057 |


| so sánh (A − B) | val: chênh TB | val: seed CI>0 · CI<0 | test: chênh TB | test: seed CI>0 · CI<0 | kết luận (≥4/5 seed, val + test) |
|---|---|---|---|---|---|
| thật − xáo trộn (TIÊU CHÍ) | +0.0248 | 5/5 · 0/5 | +0.0201 | 3/5 · 0/5 | không thấy khác biệt ổn định |
| xáo trộn − chỉ S–V (mô tả) | +0.0196 | 2/5 · 0/5 | +0.0109 | 2/5 · 0/5 | không thấy khác biệt ổn định |


## 2. Mức xáo trộn (graph train; chỉ mô tả)

| seed xáo | covers: % cạnh trùng đồ thị thật | contains: % cạnh trùng đồ thị thật |
|---|---|---|
| 42 | 0.0067 | 0.0977 |
| 1 | 0.0072 | 0.1015 |
| 2 | 0.0068 | 0.0992 |
| 3 | 0.0067 | 0.1032 |
| 4 | 0.0070 | 0.0998 |

