# Fidelity W06_s2 — tự sinh bởi `src/eval/explain.py`

Model `rgcn_wd0_s2` · test · 250 gợi ý · 2128 đường (≤ 3 ngẫu nhiên/loại/gợi ý) · 10 đối chứng cục bộ/đường.
Faithful = Δscore > phân vị 90% Δscore đối chứng (ngẫu nhiên ⇒ 10%). Δscore = điểm trước − sau khi xóa (dương = đường giúp gợi ý).


## Đối chứng CHÍNH (chốt trước): cạnh cùng loại ngẫu nhiên trong đồ thị tính toán

| loại đường | số đường | có đối chứng | % faithful | p (> 10% ngẫu nhiên) | median Δscore đường | median Δscore đối chứng | TB (đường − đối chứng) | CI95 thấp | CI95 cao |
|---|---|---|---|---|---|---|---|---|---|
| P1_concept | 460 | 460/460 | 0.6522 | 0.0000 | 0.1564 | 0.0005 | 1.2765 | 0.9482 | 1.6229 |
| P2_same_course | 668 | 668/689 | 0.5674 | 0.0000 | 0.2453 | 0.0096 | 1.4421 | 1.1949 | 1.7021 |
| P3_enrolled | 290 | 290/290 | 0.5931 | 0.0000 | 0.2435 | 0.0050 | 0.6122 | 0.4285 | 0.8205 |
| P4_collaborative | 689 | 689/689 | 0.6923 | 0.0000 | 0.2249 | 0.0005 | 1.8329 | 1.5205 | 2.1717 |
| TẤT CẢ | 2107 | 2107/2128 | 0.6303 | 0.0000 | 0.2168 | 0.0015 | 1.4195 | 1.2624 | 1.5750 |

## Đối chứng CHẶT (khớp vị trí, thêm sau smoke-test): cạnh chạm student/video ← cạnh cùng loại khác của CHÍNH student/video đó

| loại đường | số đường | có đối chứng | % faithful | p (> 10% ngẫu nhiên) | median Δscore đường | median Δscore đối chứng | TB (đường − đối chứng) | CI95 thấp | CI95 cao |
|---|---|---|---|---|---|---|---|---|---|
| P1_concept | 410 | 410/460 | 0.3341 | 0.0000 | 0.1134 | -0.0318 | 0.2319 | 0.1352 | 0.3318 |
| P2_same_course | 534 | 534/689 | 0.2903 | 0.0000 | 0.0716 | -0.0258 | 0.1394 | 0.0303 | 0.2475 |
| P3_enrolled | 222 | 222/290 | 0.4099 | 0.0000 | 0.1609 | -0.0711 | 0.1690 | 0.0342 | 0.3104 |
| P4_collaborative | 594 | 594/689 | 0.3367 | 0.0000 | 0.1497 | -0.0311 | 0.3743 | 0.2857 | 0.4668 |
| TẤT CẢ | 1760 | 1760/2128 | 0.3312 | 0.0000 | 0.1218 | -0.0334 | 0.2440 | 0.1892 | 0.2990 |
