# Bài đã bỏ qua — R-GCN vs luật — tự sinh bởi `src/eval/analysis.py --skipped`

Warm user như L1 · R-GCN đã train (seed [42, 1, 2, 3, 4]), không train lại; R@10 toàn cục khớp metrics.json. S_u = video cùng khóa neo Course-order, trước vị trí neo, chưa xem; lọc S_u TRƯỚC rồi xếp hạng. Nhãn = S_u ∩ lượt xem sau mốc. Chấm trên sinh viên có ≥ 1 nhãn (cùng nhóm cho mọi phương pháp). Thiết kế + tiêu chí chốt trước: docs/methodology.md "Bài đã bỏ qua". **Phân tích bổ sung trên test L1 đã dùng** (test không còn mù). Chỉ đo "sẽ quay lại", không đo "đáng quay lại".


## Độ phủ

| giai đoạn | warm user | thiếu khóa neo | có ứng viên | có ≥ 1 nhãn | tỉ lệ có nhãn / có ứng viên | số ứng viên median (nhóm có nhãn) | số nhãn median | số SV có > 3 ứng viên |
|---|---|---|---|---|---|---|---|---|
| val | 689 | 0 | 647 | 91 | 0.141 | 39 | 2 | 91 |
| test | 841 | 0 | 807 | 91 | 0.113 | 68 | 2 | 90 |


## Kết quả (Hit@3 chính; Recall@3 và cột "> 3 ứng viên" chỉ mô tả)

| phương pháp | val Hit@3 | val Recall@3 | val Hit@3 (> 3 ứng viên) | test Hit@3 | test Recall@3 | test Hit@3 (> 3 ứng viên) |
|---|---|---|---|---|---|---|
| Gần neo nhất (lùi) | 0.2747 | 0.1910 | 0.2747 | 0.1868 | 0.1391 | 0.1778 |
| Popularity | 0.1538 | 0.1034 | 0.1538 | 0.1209 | 0.0815 | 0.1111 |
| Ngẫu nhiên (kỳ vọng) | 0.2719 | 0.1327 | 0.2719 | 0.1713 | 0.1044 | 0.1620 |
| R-GCN (TB ± std 5 seed) | 0.2462 ± 0.0214 | 0.1322 ± 0.0185 | 0.2462 ± 0.0214 | 0.1802 ± 0.0228 | 0.1203 ± 0.0235 | 0.1711 ± 0.0230 |


## Tiêu chí: R-GCN − Gần neo nhất (lùi), Hit@3, paired bootstrap theo sinh viên, CI 95%

| giai đoạn | seed | chênh Hit@3 | CI95 |
|---|---|---|---|
| val | 42 | -0.0440 | [-0.1648; +0.0659] |
| val | 1 | +0.0000 | [-0.1099; +0.1099] |
| val | 2 | -0.0549 | [-0.1648; +0.0549] |
| val | 3 | -0.0220 | [-0.1319; +0.0879] |
| val | 4 | -0.0220 | [-0.1319; +0.0772] |
| test | 42 | +0.0110 | [-0.0879; +0.1209] |
| test | 1 | -0.0110 | [-0.0879; +0.0659] |
| test | 2 | -0.0220 | [-0.1209; +0.0769] |
| test | 3 | -0.0330 | [-0.1319; +0.0769] |
| test | 4 | +0.0220 | [-0.0769; +0.1209] |


val: CI>0 0/5 seed, CI<0 0/5 · test: CI>0 0/5 seed, CI<0 0/5


**Kết luận theo tiêu chí chốt trước: không thấy khác biệt ổn định → khuyến nghị dùng luật gần neo nhất.**


## Mô tả (không kết luận): R-GCN − Popularity, Hit@3, CI 95%

| giai đoạn | seed | chênh Hit@3 | CI95 |
|---|---|---|---|
| val | 42 | +0.0769 | [+0.0000; +0.1648] |
| val | 1 | +0.1209 | [+0.0220; +0.2198] |
| val | 2 | +0.0659 | [-0.0220; +0.1538] |
| val | 3 | +0.0989 | [+0.0000; +0.1978] |
| val | 4 | +0.0989 | [+0.0000; +0.1978] |
| test | 42 | +0.0769 | [+0.0000; +0.1648] |
| test | 1 | +0.0549 | [-0.0220; +0.1319] |
| test | 2 | +0.0440 | [-0.0330; +0.1209] |
| test | 3 | +0.0330 | [-0.0440; +0.1099] |
| test | 4 | +0.0879 | [+0.0110; +0.1758] |


val: CI>0 1/5 seed, CI<0 0/5 · test: CI>0 1/5 seed, CI<0 0/5
