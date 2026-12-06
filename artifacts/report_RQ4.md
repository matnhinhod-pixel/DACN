# RQ4 — tách watched theo mức phủ (watched_full c ≥ 0,5 / watched_partial) — `python src/eval/report.py --rq4`

Thiết kế + tiêu chí chốt 2026-12-06 TRƯỚC khi có số (docs/methodology.md "RQ4"). Chỉ đổi một biến (`model.watch_split: 0.5`), cùng 5 seed [42, 1, 2, 3, 4] với mốc `rgcn_wd0_s*`. Pool global, warm user. **Đạt ⇔ CI 95% (paired bootstrap 2000 lần theo user) của watch_split − R-GCN > 0 ở ≥ 4/5 seed trên CẢ val lẫn test.** Một so sánh, báo cáo riêng — không thuộc họ Holm L1.

## 1. Kết quả

| model | val recall@10 | val ndcg@10 | test recall@10 | test ndcg@10 | epoch dừng |
|---|---|---|---|---|---|
| R-GCN (mốc L1) | 0.1038 ± 0.0037 | 0.0681 ± 0.0030 | 0.0698 ± 0.0105 | 0.0442 ± 0.0047 | 27,43,38,28,29 |
| R-GCN watch_split 0,5 | 0.0973 ± 0.0082 | 0.0632 ± 0.0050 | 0.0638 ± 0.0062 | 0.0402 ± 0.0043 | 27,26,54,27,31 |


| so sánh (A − B) | val: chênh TB | val: seed CI>0 · CI<0 | test: chênh TB | test: seed CI>0 · CI<0 | kết luận (≥4/5 seed, val + test) |
|---|---|---|---|---|---|
| watch_split − R-GCN | -0.0065 | 0/5 · 1/5 | -0.0059 | 0/5 · 1/5 | không thấy khác biệt ổn định |


## 2. Phân bố mức phủ c (chỉ mô tả)

| graph | cạnh | trung vị c | < 0,1 | 0,1–0,5 | 0,5–0,9 | ≥ 0,9 | full (≥ 0,5) | độ dài dự phòng | không có đoạn hợp lệ |
|---|---|---|---|---|---|---|---|---|---|
| train | 30972 | 0.73 | 12% | 24% | 41% | 23% | 64% | 8% | 47 |
| val | 44246 | 0.73 | 12% | 24% | 41% | 23% | 64% | 8% | 68 |
| test | 53729 | 0.70 | 12% | 25% | 40% | 22% | 62% | 7% | 83 |


## 3. Theo nhóm sinh viên — test, R@10 TB qua seed (chỉ mô tả, không kiểm định)

| nhóm (tỉ lệ watched_full) | user | khoảng tỉ lệ | R-GCN R@10 | watch_split R@10 | chênh |
|---|---|---|---|---|---|
| thấp | 280 | 0.00–0.33 | 0.0949 | 0.0853 | -0.0096 |
| giữa | 280 | 0.33–0.60 | 0.0683 | 0.0652 | -0.0032 |
| cao | 281 | 0.60–1.00 | 0.0462 | 0.0412 | -0.0050 |


## 4. Trọng số học được của các quan hệ watched_* (chỉ mô tả)

| quan hệ | lớp 1 ‖W_r‖ | lớp 2 ‖W_r‖ |
|---|---|---|
| watched_full | 8.0956 ± 0.0690 | 9.2388 ± 0.4225 |
| watched_partial | 8.1676 ± 0.1005 | 8.5822 ± 0.2484 |
| rev_watched_full | 9.6877 ± 0.5106 | 9.3432 ± 0.4605 |
| rev_watched_partial | 9.0974 ± 0.3618 | 9.0013 ± 0.2161 |

