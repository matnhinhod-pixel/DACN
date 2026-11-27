# Phân tích lỗi + cold-start theo ablation (W09) — tự sinh bởi `src/eval/analysis.py --ablation`

Test · pool global · 841 warm user · 3951 cạnh GT. GNN: TB qua seed [42, 1, 2, 3, 4] (R@10 tính lại đã kiểm khớp metrics.json). Ô = tỉ lệ cạnh GT lọt top-10 (mức CẠNH). Phần này MÔ TẢ — kết luận chính theo tiêu chí đã chốt nằm ở artifacts/report_W09_ablation.md.


## A. Vị trí GT so với video xem gần nhất

| A_vi_tri | số cạnh GT | tỉ lệ | Course-order | R-GCN đầy đủ | bỏ covers | bỏ enrolled_in | bỏ contains | chỉ S–V (bỏ cả ba) | không lọc concept (degree) |
|---|---|---|---|---|---|---|---|---|---|
| a. kế tiếp (+1) | 89 | 0.0225 | 1.0000 | 0.2112 | 0.1820 | 0.1910 | 0.1146 | 0.1461 | 0.2022 |
| b. gần phía trước (+2..+5) | 257 | 0.0650 | 0.9533 | 0.1984 | 0.1673 | 0.1875 | 0.1198 | 0.1377 | 0.1938 |
| c. xa phía trước (>+5) | 2469 | 0.6249 | 0.0879 | 0.0351 | 0.0325 | 0.0330 | 0.0266 | 0.0147 | 0.0339 |
| d. phía sau / trùng (≤0) | 243 | 0.0615 | 0.0000 | 0.1053 | 0.1086 | 0.1185 | 0.0716 | 0.0658 | 0.1210 |
| e. khác khóa với video gần nhất | 893 | 0.2260 | 0.0000 | 0.0074 | 0.0056 | 0.0063 | 0.0072 | 0.0092 | 0.0078 |
| TẤT CẢ | 3951 | 1.0000 | 0.1395 | 0.0477 | 0.0432 | 0.0459 | 0.0330 | 0.0276 | 0.0475 |


## B. Trạng thái video GT khi train (cold-start item)

| B_trang_thai | số cạnh GT | tỉ lệ | Course-order | R-GCN đầy đủ | bỏ covers | bỏ enrolled_in | bỏ contains | chỉ S–V (bỏ cả ba) | không lọc concept (degree) |
|---|---|---|---|---|---|---|---|---|---|
| 1. có người xem trong train | 3759 | 0.9514 | 0.1322 | 0.0498 | 0.0453 | 0.0479 | 0.0347 | 0.0290 | 0.0497 |
| 2. chỉ xuất hiện ở val | 98 | 0.0248 | 0.2755 | 0.0000 | 0.0020 | 0.0000 | 0.0000 | 0.0000 | 0.0020 |
| 3. chưa ai xem (cold-item) | 94 | 0.0238 | 0.2872 | 0.0149 | 0.0043 | 0.0106 | 0.0000 | 0.0000 | 0.0085 |
| TẤT CẢ | 3951 | 1.0000 | 0.1395 | 0.0477 | 0.0432 | 0.0459 | 0.0330 | 0.0276 | 0.0475 |


## C. Thứ hạng video GT (median qua seed; 4.098 video)

| model | số cạnh GT cold | median thứ hạng | % top-10 | % top-100 | median thứ hạng GT KHÔNG cold |
|---|---|---|---|---|---|
| Course-order | 94 | 30.0000 | 0.2872 | 0.6383 | 75.0000 |
| R-GCN đầy đủ | 94 | 384.0000 | 0.0000 | 0.1064 | 164.0000 |
| bỏ covers | 94 | 256.0000 | 0.0000 | 0.1809 | 156.0000 |
| bỏ enrolled_in | 94 | 359.5000 | 0.0000 | 0.1170 | 172.0000 |
| bỏ contains | 94 | 1763.5000 | 0.0000 | 0.0000 | 264.0000 |
| chỉ S–V (bỏ cả ba) | 94 | 2878.0000 | 0.0000 | 0.0000 | 343.0000 |
| không lọc concept (degree) | 94 | 335.5000 | 0.0000 | 0.1702 | 156.0000 |


## D. Cơ chế: GT nối được tới lịch sử qua quan hệ nào? (graph lịch sử test, lọc concept)

| đường nối GT ↔ lịch sử | % GT cold nối được | % GT không cold nối được | R-GCN đầy đủ: trúng khi nối / không (cold) | bỏ covers: trúng khi nối / không (cold) | bỏ contains: trúng khi nối / không (cold) |
|---|---|---|---|---|---|
| cùng khóa với video đã xem (contains) | 0.8085 | 0.8452 | 0.018 / 0.000 | 0.005 / 0.000 | 0.000 / 0.000 |
| thuộc khóa đã đăng ký (enrolled_in + contains) | 0.7660 | 0.8299 | 0.019 / 0.000 | 0.003 / 0.009 | 0.000 / 0.000 |
| chung concept với video đã xem (covers) | 0.4468 | 0.5242 | 0.010 / 0.019 | 0.000 / 0.008 | 0.000 / 0.000 |
| KHÔNG nối được qua đường nào | 0.1277 | 0.0506 |  |  |  |


Không lọc concept: GT cold nối được qua concept 0.798 (lọc: 0.447); không cold 0.935 (lọc: 0.524).


## E. R-GCN vs Course-order: bổ sung nhau? (2×2 mức cạnh GT, trúng ở đa số seed)

|  | Course-order trúng | Course-order trượt |
|---|---|---|
| R-GCN trúng | 79 | 49 |
| R-GCN trượt | 472 | 3351 |


3951 cạnh GT · R-GCN 0.032 · Course-order 0.139 · HỢP (trúng ở ít nhất 1) 0.152 → trần lý thuyết nếu kết hợp hoàn hảo (mức cạnh, không phải R@10 theo user)


## F. R@10 theo độ phổ biến lịch sử (giả thuyết từ ca U_100203)

| độ phổ biến lịch sử | số user | TB người xem/video | R-GCN đầy đủ | bỏ covers | bỏ enrolled_in | bỏ contains | chỉ S–V (bỏ cả ba) | không lọc concept (degree) |
|---|---|---|---|---|---|---|---|---|
| Q1 (hiếm nhất) | 213 | 1–18 | 0.0799 | 0.0683 | 0.0745 | 0.0320 | 0.0096 | 0.0725 |
| Q2 | 209 | 18–44 | 0.0643 | 0.0537 | 0.0659 | 0.0471 | 0.0334 | 0.0639 |
| Q3 | 209 | 44–77 | 0.0577 | 0.0523 | 0.0540 | 0.0429 | 0.0474 | 0.0595 |
| Q4 (phổ biến nhất) | 210 | 78–200 | 0.0769 | 0.0709 | 0.0678 | 0.0535 | 0.0651 | 0.0774 |
