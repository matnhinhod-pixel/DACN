# Video mới không cần train lại — tự sinh bởi `src/eval/analysis.py --newvideo`

Thiết kế + tiêu chí chốt trước: docs/methodology.md "Video mới không cần train lại". C = video không có lượt xem nào trong train: **554/4098 video** (86 video dùng fallback TB toàn bộ). Thay hàng embedding đầu vào của C, giữ mọi tham số khác, KHÔNG train lại; 'đã học' kiểm khớp metrics.json. Pool global, warm user, R-GCN seed [42, 1, 2, 3, 4] (TB ± std), paired bootstrap 2000 lần theo user, CI 95%.

## 1. Kết quả

| cách | val R@10 | test R@10 |
|---|---|---|
| đã học | 0.1038 ± 0.0037 | 0.0698 ± 0.0105 |
| khởi tạo từ khóa | 0.1044 ± 0.0039 | 0.0703 ± 0.0104 |
| khởi tạo ngẫu nhiên | 0.1044 ± 0.0031 | 0.0699 ± 0.0110 |


| tiêu chí | val | test | kết luận |
|---|---|---|---|
| TC1 khóa − đã học: cận dưới CI > −0.005 | 3/5 seed | 5/5 seed | KHÔNG ĐẠT |
| TC2 khóa − ngẫu nhiên: CI>0 · CI<0 | 0/5 · 0/5 | 0/5 · 0/5 | không thấy khác biệt ổn định |


## 2. Từng seed (chênh TB [CI 95%])

| giai đoạn | seed | TC1 khóa − đã học | TC2 khóa − ngẫu nhiên |
|---|---|---|---|
| val | 42 | +0.0017 [+0.0003; +0.0035] | +0.0003 [-0.0015; +0.0022] |
| val | 1 | -0.0006 [-0.0050; +0.0038] | -0.0004 [-0.0047; +0.0037] |
| val | 2 | +0.0034 [+0.0004; +0.0074] | +0.0004 [-0.0006; +0.0016] |
| val | 3 | -0.0022 [-0.0076; +0.0025] | -0.0014 [-0.0044; +0.0003] |
| val | 4 | +0.0007 [-0.0010; +0.0025] | +0.0011 [-0.0008; +0.0032] |
| test | 42 | -0.0003 [-0.0019; +0.0013] | -0.0008 [-0.0027; +0.0008] |
| test | 1 | -0.0005 [-0.0048; +0.0029] | +0.0025 [-0.0001; +0.0061] |
| test | 2 | +0.0015 [-0.0010; +0.0049] | +0.0009 [-0.0003; +0.0023] |
| test | 3 | +0.0005 [-0.0010; +0.0021] | -0.0008 [-0.0037; +0.0011] |
| test | 4 | +0.0016 [-0.0022; +0.0052] | +0.0003 [-0.0026; +0.0026] |


## 3. Mô tả: cạnh GT test thuộc C (trên tổng 3951 cạnh GT test)

| cách | số cạnh GT test thuộc C | tỉ lệ lọt top-10 (TB seed) | tỉ lệ lọt top-100 | hạng trung vị (TB seed) |
|---|---|---|---|---|
| đã học | 192 | 0.0073 | 0.1490 | 427 |
| khởi tạo từ khóa | 192 | 0.0146 | 0.3302 | 178 |
| khởi tạo ngẫu nhiên | 192 | 0.0073 | 0.2448 | 258 |

