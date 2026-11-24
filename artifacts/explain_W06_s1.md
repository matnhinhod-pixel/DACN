# Fidelity W06_s1 — tự sinh bởi `src/eval/explain.py`

Model `rgcn_wd0_s1` · test · 250 gợi ý · 2122 đường (≤ 3 ngẫu nhiên/loại/gợi ý) · 10 đối chứng cục bộ/đường.
Faithful = Δscore > phân vị 90% Δscore đối chứng (ngẫu nhiên ⇒ 10%). Δscore = điểm trước − sau khi xóa (dương = đường giúp gợi ý).


## Đối chứng CHÍNH (chốt trước): cạnh cùng loại ngẫu nhiên trong đồ thị tính toán

| loại đường | số đường | có đối chứng | % faithful | p (> 10% ngẫu nhiên) | median Δscore đường | median Δscore đối chứng | TB (đường − đối chứng) | CI95 thấp | CI95 cao |
|---|---|---|---|---|---|---|---|---|---|
| P1_concept | 471 | 471/471 | 0.6285 | 0.0000 | 0.2004 | 0.0003 | 1.0822 | 0.8103 | 1.3844 |
| P2_same_course | 663 | 663/683 | 0.5551 | 0.0000 | 0.3447 | 0.0091 | 1.3756 | 1.1240 | 1.6416 |
| P3_enrolled | 276 | 276/276 | 0.6377 | 0.0000 | 0.3430 | 0.0054 | 0.9644 | 0.7211 | 1.2215 |
| P4_collaborative | 691 | 691/692 | 0.6787 | 0.0000 | 0.2295 | 0.0003 | 1.5530 | 1.3012 | 1.8332 |
| TẤT CẢ | 2101 | 2101/2122 | 0.6230 | 0.0000 | 0.2697 | 0.0015 | 1.3141 | 1.1749 | 1.4606 |

## Đối chứng CHẶT (khớp vị trí, thêm sau smoke-test): cạnh chạm student/video ← cạnh cùng loại khác của CHÍNH student/video đó

| loại đường | số đường | có đối chứng | % faithful | p (> 10% ngẫu nhiên) | median Δscore đường | median Δscore đối chứng | TB (đường − đối chứng) | CI95 thấp | CI95 cao |
|---|---|---|---|---|---|---|---|---|---|
| P1_concept | 426 | 426/471 | 0.3380 | 0.0000 | 0.1544 | -0.0250 | 0.2681 | 0.1302 | 0.4044 |
| P2_same_course | 528 | 528/683 | 0.3352 | 0.0000 | 0.1261 | -0.0357 | 0.3959 | 0.1965 | 0.5957 |
| P3_enrolled | 209 | 209/276 | 0.3589 | 0.0000 | 0.1773 | -0.0694 | 0.0755 | -0.1362 | 0.2779 |
| P4_collaborative | 600 | 600/692 | 0.3333 | 0.0000 | 0.1523 | -0.0228 | 0.4260 | 0.2621 | 0.5891 |
| TẤT CẢ | 1763 | 1763/2122 | 0.3381 | 0.0000 | 0.1519 | -0.0295 | 0.3373 | 0.2468 | 0.4281 |
