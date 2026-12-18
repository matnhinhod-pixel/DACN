# SASRec — mô hình biết thứ tự xem — `python src/eval/report.py --sasrec`

Thiết kế + tiêu chí chốt 2026-12-18 TRƯỚC khi có số (docs/methodology.md "SASRec"). Lần thử thứ 4 nhằm vượt Course-order → TC1 dùng CI 98.75%. Dropout chọn trên val (seed 42): **0.5**. 5 seed [42, 1, 2, 3, 4], pool global, warm user, paired bootstrap 2000 lần theo user. Đạt ⇔ CI > 0 ở ≥ 4/5 seed trên CẢ val lẫn test.

## 1. Kết quả

| model | val recall@10 | val ndcg@10 | test recall@10 | test ndcg@10 |
|---|---|---|---|---|
| Course-order | 0.2156 | 0.1535 | 0.1992 | 0.1444 |
| R-GCN | 0.1038 ± 0.0037 | 0.0681 ± 0.0030 | 0.0698 ± 0.0105 | 0.0442 ± 0.0047 |
| SASRec | 0.1794 ± 0.0041 | 0.1315 ± 0.0024 | 0.1617 ± 0.0033 | 0.1182 ± 0.0023 |


| tiêu chí | val: chênh TB | val: seed CI>0 · CI<0 | test: chênh TB | test: seed CI>0 · CI<0 | kết luận (≥4/5 seed, val + test) |
|---|---|---|---|---|---|
| TC1 SASRec − Course-order (CI 98.75%) | -0.0363 | 0/5 · 5/5 | -0.0375 | 0/5 · 5/5 | A KÉM |
| TC2 SASRec − R-GCN (CI 95%) | +0.0755 | 5/5 · 0/5 | +0.0919 | 5/5 · 0/5 | A HƠN |


**TC1 (hơn Course-order): KHÔNG ĐẠT** · **TC2 (so với R-GCN): A HƠN** (A = SASRec).

## 2. Từng seed

| so sánh | giai đoạn | seed | chênh | CI |
|---|---|---|---|---|
| TC1 − Course-order | val | 42 | -0.0394 | [-0.0646; -0.0151] |
| TC1 − Course-order | val | 1 | -0.0397 | [-0.0650; -0.0149] |
| TC1 − Course-order | val | 2 | -0.0386 | [-0.0629; -0.0137] |
| TC1 − Course-order | val | 3 | -0.0320 | [-0.0567; -0.0081] |
| TC1 − Course-order | val | 4 | -0.0316 | [-0.0539; -0.0090] |
| TC1 − Course-order | test | 42 | -0.0320 | [-0.0525; -0.0132] |
| TC1 − Course-order | test | 1 | -0.0369 | [-0.0566; -0.0167] |
| TC1 − Course-order | test | 2 | -0.0394 | [-0.0617; -0.0191] |
| TC1 − Course-order | test | 3 | -0.0393 | [-0.0606; -0.0174] |
| TC1 − Course-order | test | 4 | -0.0399 | [-0.0618; -0.0192] |
| TC2 − R-GCN | val | 42 | +0.0724 | [+0.0499; +0.0958] |
| TC2 − R-GCN | val | 1 | +0.0731 | [+0.0501; +0.0986] |
| TC2 − R-GCN | val | 2 | +0.0772 | [+0.0546; +0.0997] |
| TC2 − R-GCN | val | 3 | +0.0809 | [+0.0596; +0.1023] |
| TC2 − R-GCN | val | 4 | +0.0741 | [+0.0518; +0.0966] |
| TC2 − R-GCN | test | 42 | +0.0855 | [+0.0647; +0.1073] |
| TC2 − R-GCN | test | 1 | +0.1001 | [+0.0800; +0.1210] |
| TC2 − R-GCN | test | 2 | +0.0800 | [+0.0590; +0.1019] |
| TC2 − R-GCN | test | 3 | +0.0929 | [+0.0729; +0.1145] |
| TC2 − R-GCN | test | 4 | +0.1009 | [+0.0791; +0.1231] |


## 3. Mô tả: cạnh GT test trúng top-10 theo vị trí (mức cạnh; R-GCN/SASRec TB 5 seed)

Đã kiểm: model nạp lại cho đúng R@10 test trong metrics.json (mọi seed).

| A_vi_tri | số cạnh GT | tỉ lệ | Course-order | R-GCN | SASRec |
|---|---|---|---|---|---|
| a. kế tiếp (+1) | 89 | 0.0225 | 1.0000 | 0.2112 | 0.8607 |
| b. gần phía trước (+2..+5) | 257 | 0.0650 | 0.9533 | 0.1984 | 0.7790 |
| c. xa phía trước (>+5) | 2469 | 0.6249 | 0.0879 | 0.0351 | 0.0590 |
| d. phía sau / trùng (≤0) | 243 | 0.0615 | 0.0000 | 0.1053 | 0.0502 |
| e. khác khóa với video gần nhất | 893 | 0.2260 | 0.0000 | 0.0074 | 0.0016 |
| TẤT CẢ | 3951 | 1.0000 | 0.1395 | 0.0477 | 0.1104 |


## 4. Mô tả: R@10 test theo độ dài lịch sử (mức sinh viên, TB 5 seed)

| lịch sử | số sinh viên | Course-order | R-GCN | SASRec |
|---|---|---|---|---|
| ≤ 5 video | 409 | 0.2330 | 0.0972 | 0.1812 |
| 6–20 video | 328 | 0.1845 | 0.0525 | 0.1557 |
| > 20 video | 104 | 0.1125 | 0.0164 | 0.1039 |

