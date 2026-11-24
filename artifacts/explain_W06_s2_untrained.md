# Fidelity W06_s2_untrained — tự sinh bởi `src/eval/explain.py` · SANITY: model CHƯA train

Model `rgcn_wd0_s2` · test · 250 gợi ý · 2128 đường (≤ 3 ngẫu nhiên/loại/gợi ý) · 10 đối chứng cục bộ/đường.
Faithful = Δscore > phân vị 90% Δscore đối chứng (ngẫu nhiên ⇒ 10%). Δscore = điểm trước − sau khi xóa (dương = đường giúp gợi ý).


## Đối chứng CHÍNH (chốt trước): cạnh cùng loại ngẫu nhiên trong đồ thị tính toán

| loại đường | số đường | có đối chứng | % faithful | p (> 10% ngẫu nhiên) | median Δscore đường | median Δscore đối chứng | TB (đường − đối chứng) | CI95 thấp | CI95 cao |
|---|---|---|---|---|---|---|---|---|---|
| P1_concept | 460 | 460/460 | 0.4609 | 0.0000 | -0.0005 | -0.0000 | 0.0138 | 0.0048 | 0.0227 |
| P2_same_course | 668 | 668/689 | 0.3997 | 0.0000 | -0.0045 | -0.0004 | 0.0126 | 0.0045 | 0.0206 |
| P3_enrolled | 290 | 290/290 | 0.4345 | 0.0000 | 0.0010 | -0.0002 | 0.0237 | 0.0095 | 0.0389 |
| P4_collaborative | 689 | 689/689 | 0.5472 | 0.0000 | 0.0019 | -0.0000 | 0.0258 | 0.0182 | 0.0331 |
| TẤT CẢ | 2107 | 2107/2128 | 0.4661 | 0.0000 | 0.0003 | -0.0000 | 0.0187 | 0.0143 | 0.0231 |

## Đối chứng CHẶT (khớp vị trí, thêm sau smoke-test): cạnh chạm student/video ← cạnh cùng loại khác của CHÍNH student/video đó

| loại đường | số đường | có đối chứng | % faithful | p (> 10% ngẫu nhiên) | median Δscore đường | median Δscore đối chứng | TB (đường − đối chứng) | CI95 thấp | CI95 cao |
|---|---|---|---|---|---|---|---|---|---|
| P1_concept | 410 | 410/460 | 0.2000 | 0.0000 | -0.0030 | -0.0011 | -0.0073 | -0.0161 | 0.0015 |
| P2_same_course | 534 | 534/689 | 0.2360 | 0.0000 | -0.0102 | -0.0041 | -0.0097 | -0.0178 | -0.0014 |
| P3_enrolled | 222 | 222/290 | 0.3378 | 0.0000 | -0.0076 | -0.0150 | 0.0064 | -0.0075 | 0.0217 |
| P4_collaborative | 594 | 594/689 | 0.2391 | 0.0000 | 0.0002 | -0.0011 | 0.0071 | -0.0008 | 0.0150 |
| TẤT CẢ | 1760 | 1760/2128 | 0.2415 | 0.0000 | -0.0028 | -0.0019 | -0.0014 | -0.0061 | 0.0030 |
