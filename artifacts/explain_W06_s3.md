# Fidelity W06_s3 — tự sinh bởi `src/eval/explain.py`

Model `rgcn_wd0_s3` · test · 250 gợi ý · 2142 đường (≤ 3 ngẫu nhiên/loại/gợi ý) · 10 đối chứng cục bộ/đường.
Faithful = Δscore > phân vị 90% Δscore đối chứng (ngẫu nhiên ⇒ 10%). Δscore = điểm trước − sau khi xóa (dương = đường giúp gợi ý).


## Đối chứng CHÍNH (chốt trước): cạnh cùng loại ngẫu nhiên trong đồ thị tính toán

| loại đường | số đường | có đối chứng | % faithful | p (> 10% ngẫu nhiên) | median Δscore đường | median Δscore đối chứng | TB (đường − đối chứng) | CI95 thấp | CI95 cao |
|---|---|---|---|---|---|---|---|---|---|
| P1_concept | 453 | 453/453 | 0.6071 | 0.0000 | 0.1033 | 0.0005 | 0.7700 | 0.5272 | 1.0396 |
| P2_same_course | 679 | 679/703 | 0.5582 | 0.0000 | 0.2110 | 0.0086 | 1.7022 | 1.3934 | 2.0190 |
| P3_enrolled | 285 | 285/285 | 0.5088 | 0.0000 | 0.1777 | 0.0047 | 0.3809 | 0.1912 | 0.5695 |
| P4_collaborative | 701 | 701/701 | 0.7004 | 0.0000 | 0.1970 | 0.0004 | 1.6558 | 1.3721 | 1.9666 |
| TẤT CẢ | 2118 | 2118/2142 | 0.6091 | 0.0000 | 0.1729 | 0.0013 | 1.3097 | 1.1579 | 1.4624 |

## Đối chứng CHẶT (khớp vị trí, thêm sau smoke-test): cạnh chạm student/video ← cạnh cùng loại khác của CHÍNH student/video đó

| loại đường | số đường | có đối chứng | % faithful | p (> 10% ngẫu nhiên) | median Δscore đường | median Δscore đối chứng | TB (đường − đối chứng) | CI95 thấp | CI95 cao |
|---|---|---|---|---|---|---|---|---|---|
| P1_concept | 421 | 421/453 | 0.2874 | 0.0000 | 0.0651 | -0.0057 | 0.1173 | 0.0470 | 0.1910 |
| P2_same_course | 546 | 546/703 | 0.2766 | 0.0000 | 0.0848 | 0.0133 | 0.2541 | 0.1434 | 0.3741 |
| P3_enrolled | 217 | 217/285 | 0.3364 | 0.0000 | -0.0947 | -0.0415 | -0.0050 | -0.2309 | 0.2129 |
| P4_collaborative | 606 | 606/701 | 0.3696 | 0.0000 | 0.1371 | -0.0174 | 0.3170 | 0.2205 | 0.4133 |
| TẤT CẢ | 1790 | 1790/2142 | 0.3179 | 0.0000 | 0.0922 | -0.0096 | 0.2118 | 0.1558 | 0.2688 |
