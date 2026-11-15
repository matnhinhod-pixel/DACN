# Phân tích W05 #10 — tự sinh bởi `src/eval/analysis.py`

Test · pool global · 841 warm user · 3951 cạnh GT. GNN: TB qua seed [42, 1, 2, 3, 4]. Ô = tỉ lệ cạnh GT lọt top-10 (mức CẠNH, không phải Recall TB theo user). Recall@10 tính lại đã kiểm khớp metrics.json.


## A. Vị trí GT so với video xem gần nhất (theo chapter_rank trong khóa chung)

| A_vi_tri | số cạnh GT | tỉ lệ | Course-order | R-GCN | LightGCN | R-GCN chỉ student–video (RQ1) |
|---|---|---|---|---|---|---|
| a. kế tiếp (+1) | 89 | 0.0225 | 1.0000 | 0.2112 | 0.1865 | 0.1461 |
| b. gần phía trước (+2..+5) | 257 | 0.0650 | 0.9533 | 0.1984 | 0.2016 | 0.1377 |
| c. xa phía trước (>+5) | 2469 | 0.6249 | 0.0879 | 0.0351 | 0.0196 | 0.0147 |
| d. phía sau / trùng (≤0) | 243 | 0.0615 | 0.0000 | 0.1053 | 0.1259 | 0.0658 |
| e. khác khóa với video gần nhất | 893 | 0.2260 | 0.0000 | 0.0074 | 0.0116 | 0.0092 |
| TẤT CẢ | 3951 | 1.0000 | 0.1395 | 0.0477 | 0.0399 | 0.0276 |


## B. Trạng thái video GT khi train

| B_trang_thai | số cạnh GT | tỉ lệ | Course-order | R-GCN | LightGCN | R-GCN chỉ student–video (RQ1) |
|---|---|---|---|---|---|---|
| 1. có người xem trong train | 3759 | 0.9514 | 0.1322 | 0.0498 | 0.0420 | 0.0290 |
| 2. chỉ xuất hiện ở val | 98 | 0.0248 | 0.2755 | 0.0000 | 0.0000 | 0.0000 |
| 3. chưa ai xem (cold-item) | 94 | 0.0238 | 0.2872 | 0.0149 | 0.0000 | 0.0000 |
| TẤT CẢ | 3951 | 1.0000 | 0.1395 | 0.0477 | 0.0399 | 0.0276 |


## C. Thứ hạng của video GT (median qua seed; 4.098 video)

| model | số cạnh GT cold | median thứ hạng | % top-10 | % top-100 | median thứ hạng GT KHÔNG cold |
|---|---|---|---|---|---|
| Course-order | 94 | 30.0000 | 0.2872 | 0.6383 | 75.0000 |
| R-GCN | 94 | 384.0000 | 0.0000 | 0.1064 | 164.0000 |
| LightGCN | 94 | 2245.5000 | 0.0000 | 0.0000 | 201.0000 |
| R-GCN chỉ student–video (RQ1) | 94 | 2878.0000 | 0.0000 | 0.0000 | 343.0000 |


## D. Độ vững: paired bootstrap theo user (R@10) trên VAL và TEST + số seed thắng

| R-GCN so với | phase | chênh R@10 | CI95 thấp | CI95 cao | seed R-GCN thắng |
|---|---|---|---|---|---|
| LightGCN | val | 0.0009 | -0.0095 | 0.0117 | 3/5 |
| LightGCN | test | 0.0141 | 0.0052 | 0.0225 | 5/5 |
| R-GCN chỉ student–video (RQ1) | val | 0.0444 | 0.0333 | 0.0547 | 5/5 |
| R-GCN chỉ student–video (RQ1) | test | 0.0310 | 0.0239 | 0.0386 | 5/5 |
| GCN homogeneous (RQ2) | val | 0.0508 | 0.0402 | 0.0620 | 5/5 |
| GCN homogeneous (RQ2) | test | 0.0374 | 0.0297 | 0.0459 | 5/5 |


## E. Recall@10 (TB theo user) theo số cạnh MỚI (xem sau mốc train) trong lịch sử test

| số cạnh mới (val) trong lịch sử test | số user | R-GCN | LightGCN | Course-order |
|---|---|---|---|---|
| 0 | 222 | 0.0452 | 0.0465 | 0.0943 |
| 1–3 | 280 | 0.0977 | 0.0868 | 0.2441 |
| >3 | 339 | 0.0629 | 0.0361 | 0.2308 |
