# Fidelity W06_s1_untrained — tự sinh bởi `src/eval/explain.py` · SANITY: model CHƯA train

Model `rgcn_wd0_s1` · test · 250 gợi ý · 2122 đường (≤ 3 ngẫu nhiên/loại/gợi ý) · 10 đối chứng cục bộ/đường.
Faithful = Δscore > phân vị 90% Δscore đối chứng (ngẫu nhiên ⇒ 10%). Δscore = điểm trước − sau khi xóa (dương = đường giúp gợi ý).


## Đối chứng CHÍNH (chốt trước): cạnh cùng loại ngẫu nhiên trong đồ thị tính toán

| loại đường | số đường | có đối chứng | % faithful | p (> 10% ngẫu nhiên) | median Δscore đường | median Δscore đối chứng | TB (đường − đối chứng) | CI95 thấp | CI95 cao |
|---|---|---|---|---|---|---|---|---|---|
| P1_concept | 471 | 471/471 | 0.3907 | 0.0000 | -0.0036 | -0.0000 | -0.0061 | -0.0106 | -0.0014 |
| P2_same_course | 663 | 663/683 | 0.3695 | 0.0000 | -0.0088 | 0.0004 | -0.0113 | -0.0173 | -0.0055 |
| P3_enrolled | 276 | 276/276 | 0.4167 | 0.0000 | -0.0016 | 0.0002 | 0.0015 | -0.0096 | 0.0132 |
| P4_collaborative | 691 | 691/692 | 0.4370 | 0.0000 | -0.0008 | 0.0000 | -0.0044 | -0.0090 | 0.0001 |
| TẤT CẢ | 2101 | 2101/2122 | 0.4027 | 0.0000 | -0.0025 | 0.0000 | -0.0062 | -0.0092 | -0.0032 |

## Đối chứng CHẶT (khớp vị trí, thêm sau smoke-test): cạnh chạm student/video ← cạnh cùng loại khác của CHÍNH student/video đó

| loại đường | số đường | có đối chứng | % faithful | p (> 10% ngẫu nhiên) | median Δscore đường | median Δscore đối chứng | TB (đường − đối chứng) | CI95 thấp | CI95 cao |
|---|---|---|---|---|---|---|---|---|---|
| P1_concept | 426 | 426/471 | 0.2066 | 0.0000 | -0.0029 | -0.0013 | 0.0018 | -0.0042 | 0.0081 |
| P2_same_course | 528 | 528/683 | 0.2727 | 0.0000 | -0.0068 | -0.0035 | -0.0028 | -0.0107 | 0.0049 |
| P3_enrolled | 209 | 209/276 | 0.3206 | 0.0000 | -0.0097 | -0.0123 | -0.0089 | -0.0243 | 0.0054 |
| P4_collaborative | 600 | 600/692 | 0.2517 | 0.0000 | -0.0002 | -0.0006 | 0.0046 | -0.0010 | 0.0100 |
| TẤT CẢ | 1763 | 1763/2122 | 0.2552 | 0.0000 | -0.0019 | -0.0016 | 0.0001 | -0.0036 | 0.0038 |
