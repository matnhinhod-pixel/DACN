# Fidelity W06_s4 — tự sinh bởi `src/eval/explain.py`

Model `rgcn_wd0_s4` · test · 250 gợi ý · 2120 đường (≤ 3 ngẫu nhiên/loại/gợi ý) · 10 đối chứng cục bộ/đường.
Faithful = Δscore > phân vị 90% Δscore đối chứng (ngẫu nhiên ⇒ 10%). Δscore = điểm trước − sau khi xóa (dương = đường giúp gợi ý).


## Đối chứng CHÍNH (chốt trước): cạnh cùng loại ngẫu nhiên trong đồ thị tính toán

| loại đường | số đường | có đối chứng | % faithful | p (> 10% ngẫu nhiên) | median Δscore đường | median Δscore đối chứng | TB (đường − đối chứng) | CI95 thấp | CI95 cao |
|---|---|---|---|---|---|---|---|---|---|
| P1_concept | 450 | 450/450 | 0.6178 | 0.0000 | 0.1538 | 0.0004 | 0.9673 | 0.6958 | 1.2695 |
| P2_same_course | 670 | 670/693 | 0.6045 | 0.0000 | 0.3184 | 0.0091 | 1.5633 | 1.3123 | 1.8443 |
| P3_enrolled | 279 | 279/279 | 0.3763 | 0.0000 | -0.0383 | 0.0066 | 0.4247 | 0.2117 | 0.6531 |
| P4_collaborative | 698 | 698/698 | 0.7163 | 0.0000 | 0.2204 | 0.0005 | 1.6067 | 1.3458 | 1.8817 |
| TẤT CẢ | 2097 | 2097/2120 | 0.6142 | 0.0000 | 0.1952 | 0.0014 | 1.2984 | 1.1612 | 1.4351 |

## Đối chứng CHẶT (khớp vị trí, thêm sau smoke-test): cạnh chạm student/video ← cạnh cùng loại khác của CHÍNH student/video đó

| loại đường | số đường | có đối chứng | % faithful | p (> 10% ngẫu nhiên) | median Δscore đường | median Δscore đối chứng | TB (đường − đối chứng) | CI95 thấp | CI95 cao |
|---|---|---|---|---|---|---|---|---|---|
| P1_concept | 410 | 410/450 | 0.3073 | 0.0000 | 0.1013 | -0.0170 | 0.1352 | 0.0160 | 0.2425 |
| P2_same_course | 541 | 541/693 | 0.2976 | 0.0000 | 0.1512 | -0.0071 | 0.3846 | 0.2218 | 0.5692 |
| P3_enrolled | 213 | 213/279 | 0.0986 | 0.5607 | -0.1439 | 0.0917 | -0.2685 | -0.3624 | -0.1630 |
| P4_collaborative | 599 | 599/698 | 0.3172 | 0.0000 | 0.1533 | -0.0240 | 0.4177 | 0.2813 | 0.5695 |
| TẤT CẢ | 1763 | 1763/2120 | 0.2825 | 0.0000 | 0.1001 | -0.0103 | 0.2589 | 0.1817 | 0.3388 |
