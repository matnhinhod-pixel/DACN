# Fidelity W06_s4_untrained — tự sinh bởi `src/eval/explain.py` · SANITY: model CHƯA train

Model `rgcn_wd0_s4` · test · 250 gợi ý · 2120 đường (≤ 3 ngẫu nhiên/loại/gợi ý) · 10 đối chứng cục bộ/đường.
Faithful = Δscore > phân vị 90% Δscore đối chứng (ngẫu nhiên ⇒ 10%). Δscore = điểm trước − sau khi xóa (dương = đường giúp gợi ý).


## Đối chứng CHÍNH (chốt trước): cạnh cùng loại ngẫu nhiên trong đồ thị tính toán

| loại đường | số đường | có đối chứng | % faithful | p (> 10% ngẫu nhiên) | median Δscore đường | median Δscore đối chứng | TB (đường − đối chứng) | CI95 thấp | CI95 cao |
|---|---|---|---|---|---|---|---|---|---|
| P1_concept | 450 | 450/450 | 0.5044 | 0.0000 | 0.0015 | -0.0000 | 0.0066 | 0.0013 | 0.0126 |
| P2_same_course | 670 | 670/693 | 0.3776 | 0.0000 | -0.0065 | -0.0005 | -0.0096 | -0.0193 | -0.0005 |
| P3_enrolled | 279 | 279/279 | 0.2939 | 0.0000 | -0.0314 | -0.0002 | -0.0426 | -0.0531 | -0.0320 |
| P4_collaborative | 698 | 698/698 | 0.4914 | 0.0000 | 0.0005 | -0.0000 | 0.0142 | 0.0088 | 0.0199 |
| TẤT CẢ | 2097 | 2097/2120 | 0.4316 | 0.0000 | -0.0016 | -0.0000 | -0.0026 | -0.0066 | 0.0014 |

## Đối chứng CHẶT (khớp vị trí, thêm sau smoke-test): cạnh chạm student/video ← cạnh cùng loại khác của CHÍNH student/video đó

| loại đường | số đường | có đối chứng | % faithful | p (> 10% ngẫu nhiên) | median Δscore đường | median Δscore đối chứng | TB (đường − đối chứng) | CI95 thấp | CI95 cao |
|---|---|---|---|---|---|---|---|---|---|
| P1_concept | 410 | 410/450 | 0.2317 | 0.0000 | -0.0002 | -0.0007 | 0.0003 | -0.0072 | 0.0080 |
| P2_same_course | 541 | 541/693 | 0.2514 | 0.0000 | -0.0093 | -0.0062 | -0.0054 | -0.0132 | 0.0028 |
| P3_enrolled | 213 | 213/279 | 0.1596 | 0.0044 | -0.0309 | -0.0031 | -0.0267 | -0.0373 | -0.0166 |
| P4_collaborative | 599 | 599/698 | 0.2421 | 0.0000 | -0.0012 | -0.0001 | -0.0054 | -0.0106 | -0.0004 |
| TẤT CẢ | 1763 | 1763/2120 | 0.2326 | 0.0000 | -0.0033 | -0.0011 | -0.0067 | -0.0104 | -0.0031 |
