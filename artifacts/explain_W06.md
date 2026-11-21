# Fidelity W06 — tự sinh bởi `src/eval/explain.py`

Model `rgcn_wd0_s42` · test · 500 gợi ý · 4213 đường (≤ 3 ngẫu nhiên/loại/gợi ý) · 10 đối chứng cục bộ/đường.
Faithful = Δscore > phân vị 90% Δscore đối chứng (ngẫu nhiên ⇒ 10%). Δscore = điểm trước − sau khi xóa (dương = đường giúp gợi ý).


## Đối chứng CHÍNH (chốt trước): cạnh cùng loại ngẫu nhiên trong đồ thị tính toán

| loại đường | số đường | có đối chứng | % faithful | p (> 10% ngẫu nhiên) | median Δscore đường | median Δscore đối chứng | TB (đường − đối chứng) | CI95 thấp | CI95 cao | % rơi khỏi top-5 | median Δrank |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P1_concept | 947 | 947/947 | 0.6188 | 0.0000 | 0.1190 | 0.0002 | 0.7695 | 0.5962 | 0.9446 | 0.2365 | 0.0000 |
| P2_same_course | 1319 | 1319/1358 | 0.5686 | 0.0000 | 0.2579 | 0.0086 | 1.2592 | 1.0820 | 1.4374 | 0.4625 | 1.0000 |
| P3_enrolled | 537 | 537/537 | 0.7095 | 0.0000 | 0.5022 | 0.0086 | 1.0757 | 0.9214 | 1.2464 | 0.1899 | 0.0000 |
| P4_collaborative | 1371 | 1371/1371 | 0.6740 | 0.0000 | 0.1509 | 0.0003 | 1.2039 | 1.0281 | 1.3981 | 0.2735 | 0.0000 |
| TẤT CẢ | 4174 | 4174/4213 | 0.6327 | 0.0000 | 0.1890 | 0.0011 | 1.1063 | 1.0125 | 1.1999 | 0.3141 | 0.0000 |

## Đối chứng CHẶT (khớp vị trí, thêm sau smoke-test): cạnh chạm student/video ← cạnh cùng loại khác của CHÍNH student/video đó

| loại đường | số đường | có đối chứng | % faithful | p (> 10% ngẫu nhiên) | median Δscore đường | median Δscore đối chứng | TB (đường − đối chứng) | CI95 thấp | CI95 cao | % rơi khỏi top-5 | median Δrank |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P1_concept | 887 | 887/947 | 0.3213 | 0.0000 | 0.0950 | -0.0098 | 0.1578 | 0.0866 | 0.2307 | 0.1871 | 0.0000 |
| P2_same_course | 1074 | 1074/1358 | 0.3073 | 0.0000 | 0.0985 | -0.0029 | 0.2297 | 0.1416 | 0.3197 | 0.3520 | 0.0000 |
| P3_enrolled | 368 | 368/537 | 0.4158 | 0.0000 | 0.1718 | -0.0605 | 0.2852 | 0.1857 | 0.3864 | 0.0870 | -1.0000 |
| P4_collaborative | 1248 | 1248/1371 | 0.3462 | 0.0000 | 0.1089 | -0.0152 | 0.3015 | 0.2283 | 0.3717 | 0.2043 | 0.0000 |
| TẤT CẢ | 3577 | 3577/4213 | 0.3355 | 0.0000 | 0.1091 | -0.0145 | 0.2426 | 0.1997 | 0.2869 | 0.2323 | 0.0000 |
