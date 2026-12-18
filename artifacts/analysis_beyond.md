# Ngoài 10 bài kế tiếp — tự sinh bởi `src/eval/analysis.py --beyond`

Thiết kế + tiêu chí chốt trước: docs/methodology.md "Ngoài 10 bài kế tiếp". Danh sách THỨ HAI: mỗi phương pháp xếp hạng pool global trừ top-10 Course-order; Recall'@10 chấm trên GT' = GT trừ top-10 đó. Model đã train, không train lại; top-10 trên pool đầy đủ đã kiểm khớp metrics.json. R-GCN/SASRec: TB ± std seed [42, 1, 2, 3, 4].

val: 591/689 user có GT', 3315/3879 cạnh GT nằm ngoài top-10 Course-order · test: 731/841 user có GT', 3400/3951 cạnh GT nằm ngoài top-10 Course-order

## 1. Kết quả

| phương pháp | val Recall'@10 | test Recall'@10 |
|---|---|---|
| Course-order tiếp tục | 0.2131 | 0.1664 |
| Popularity | 0.0138 | 0.0073 |
| Content-based | 0.0422 | 0.0343 |
| R-GCN | 0.0878 ± 0.0087 | 0.0621 ± 0.0079 |
| SASRec | 0.1534 ± 0.0069 | 0.0998 ± 0.0040 |


| tiêu chí | val: CI>0 · CI<0 | test: CI>0 · CI<0 | kết luận |
|---|---|---|---|
| TC1 R-GCN − Course-order tiếp tục | 0/5 · 5/5 | 0/5 · 5/5 | KÉM |
| TC2 R-GCN − Popularity | 5/5 · 0/5 | 5/5 · 0/5 | ĐẠT (R-GCN HƠN) |


## 2. Từng seed (paired bootstrap theo user, CI 95%)

| so với | giai đoạn | seed | chênh | CI95 |
|---|---|---|---|---|
| Course-order tiếp tục | val | 42 | -0.1299 | [-0.1628; -0.0967] |
| Course-order tiếp tục | val | 1 | -0.1330 | [-0.1663; -0.0989] |
| Course-order tiếp tục | val | 2 | -0.1307 | [-0.1631; -0.0968] |
| Course-order tiếp tục | val | 3 | -0.1212 | [-0.1523; -0.0884] |
| Course-order tiếp tục | val | 4 | -0.1119 | [-0.1436; -0.0802] |
| Course-order tiếp tục | test | 42 | -0.1014 | [-0.1285; -0.0755] |
| Course-order tiếp tục | test | 1 | -0.1146 | [-0.1395; -0.0897] |
| Course-order tiếp tục | test | 2 | -0.0930 | [-0.1190; -0.0691] |
| Course-order tiếp tục | test | 3 | -0.1065 | [-0.1318; -0.0812] |
| Course-order tiếp tục | test | 4 | -0.1062 | [-0.1319; -0.0817] |
| Popularity | val | 42 | +0.0694 | [+0.0517; +0.0881] |
| Popularity | val | 1 | +0.0663 | [+0.0467; +0.0853] |
| Popularity | val | 2 | +0.0686 | [+0.0494; +0.0875] |
| Popularity | val | 3 | +0.0781 | [+0.0581; +0.0980] |
| Popularity | val | 4 | +0.0874 | [+0.0672; +0.1097] |
| Popularity | test | 42 | +0.0577 | [+0.0431; +0.0725] |
| Popularity | test | 1 | +0.0445 | [+0.0315; +0.0569] |
| Popularity | test | 2 | +0.0661 | [+0.0492; +0.0822] |
| Popularity | test | 3 | +0.0525 | [+0.0392; +0.0659] |
| Popularity | test | 4 | +0.0529 | [+0.0398; +0.0673] |


## 3. Mô tả: tỉ lệ cạnh GT' test trúng danh sách thứ hai theo vị trí (mức cạnh)

| A_vi_tri | số cạnh GT | tỉ lệ | Course-order tiếp tục | Popularity | Content-based | R-GCN | SASRec |
|---|---|---|---|---|---|---|---|
| b. gần phía trước (+2..+5) | 12 | 0.0035 | 0.5000 | 0.0833 | 0.0833 | 0.2833 | 0.7333 |
| c. xa phía trước (>+5) | 2252 | 0.6624 | 0.1727 | 0.0000 | 0.0240 | 0.0425 | 0.0832 |
| d. phía sau / trùng (≤0) | 243 | 0.0715 | 0.0000 | 0.0206 | 0.1070 | 0.1210 | 0.0955 |
| e. khác khóa với video gần nhất | 893 | 0.2626 | 0.0011 | 0.0112 | 0.0090 | 0.0074 | 0.0027 |
| TẤT CẢ | 3400 | 1.0000 | 0.1165 | 0.0047 | 0.0262 | 0.0398 | 0.0652 |

