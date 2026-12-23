# Trộn điểm Course-order + λ·R-GCN — tự sinh bởi `src/eval/analysis.py --fusion`

Pool global · warm user val 689 / test 841 · R-GCN đã train (seed [42, 1, 2, 3, 4]), không train lại. Thiết kế + tiêu chí chốt trước: docs/methodology.md "Trộn điểm Course-order + R-GCN". λ = 0 đã kiểm trùng Course-order; R-GCN riêng khớp metrics.json (val + test).


## Chọn λ trên VAL (test không dùng để chọn)

| λ | val R@10 (TB ± std 5 seed) | chọn |
|---|---|---|
| 0+ | 0.2157 ± 0.0006 |  |
| 0.001 | 0.2157 ± 0.0006 |  |
| 0.003 | 0.2157 ± 0.0006 |  |
| 0.01 | 0.2157 ± 0.0007 |  |
| 0.03 | 0.2165 ± 0.0010 | ← λ* |
| 0.1 | 0.2072 ± 0.0043 |  |
| 0.3 | 0.1715 ± 0.0093 |  |
| 1.0 | 0.1326 ± 0.0050 |  |
| 3.0 | 0.1143 ± 0.0052 |  |


## So sánh (λ* cố định từ val)

| phương pháp | val R@10 | test R@10 |
|---|---|---|
| Course-order | 0.2156 | 0.1992 |
| R-GCN riêng | 0.1038 ± 0.0037 | 0.0698 ± 0.0105 |
| trộn λ*=0.03 | 0.2165 ± 0.0010 | 0.2012 ± 0.0004 |


## Tiêu chí: trộn(λ*) − Course-order, paired bootstrap theo user

| giai đoạn | seed | trộn R@10 | chênh vs Course-order | CI95 |
|---|---|---|---|---|
| val | 42 | 0.2168 | +0.0012 | [-0.0026; +0.0060] |
| val | 1 | 0.2153 | -0.0003 | [-0.0046; +0.0047] |
| val | 2 | 0.2179 | +0.0023 | [-0.0016; +0.0074] |
| val | 3 | 0.2161 | +0.0005 | [-0.0030; +0.0045] |
| val | 4 | 0.2163 | +0.0007 | [-0.0020; +0.0047] |
| test | 42 | 0.2008 | +0.0016 | [-0.0016; +0.0053] |
| test | 1 | 0.2009 | +0.0017 | [-0.0017; +0.0054] |
| test | 2 | 0.2018 | +0.0026 | [-0.0015; +0.0075] |
| test | 3 | 0.2011 | +0.0019 | [-0.0017; +0.0060] |
| test | 4 | 0.2013 | +0.0021 | [-0.0014; +0.0064] |


val: CI>0 0/5 seed, CI<0 0/5 · test: CI>0 0/5 seed, CI<0 0/5


**Kết luận theo tiêu chí chốt trước: không thấy khác biệt ổn định.**


## Mô tả: tỉ lệ cạnh GT test trúng top-10 theo vị trí (bảng A W05; mức CẠNH, R-GCN/trộn TB 5 seed)

| A_vi_tri | số cạnh GT | tỉ lệ | Course-order | R-GCN | trộn λ*=0.03 |
|---|---|---|---|---|---|
| a. kế tiếp (+1) | 89 | 0.0225 | 1.0000 | 0.2112 | 0.9978 |
| b. gần phía trước (+2..+5) | 257 | 0.0650 | 0.9533 | 0.1984 | 0.9525 |
| c. xa phía trước (>+5) | 2469 | 0.6249 | 0.0879 | 0.0351 | 0.0878 |
| d. phía sau / trùng (≤0) | 243 | 0.0615 | 0.0000 | 0.1053 | 0.0082 |
| e. khác khóa với video gần nhất | 893 | 0.2260 | 0.0000 | 0.0074 | 0.0007 |
| TẤT CẢ | 3951 | 1.0000 | 0.1395 | 0.0477 | 0.1400 |
