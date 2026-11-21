# Fidelity W06_untrained — tự sinh bởi `src/eval/explain.py` · SANITY: model CHƯA train

Model `rgcn_wd0_s42` · test · 500 gợi ý · 4213 đường (≤ 3 ngẫu nhiên/loại/gợi ý) · 10 đối chứng cục bộ/đường.
Faithful = Δscore > phân vị 90% Δscore đối chứng (ngẫu nhiên ⇒ 10%). Δscore = điểm trước − sau khi xóa (dương = đường giúp gợi ý).


## Đối chứng CHÍNH (chốt trước): cạnh cùng loại ngẫu nhiên trong đồ thị tính toán

| loại đường | số đường | có đối chứng | % faithful | p (> 10% ngẫu nhiên) | median Δscore đường | median Δscore đối chứng | TB (đường − đối chứng) | CI95 thấp | CI95 cao |
|---|---|---|---|---|---|---|---|---|---|
| P1_concept | 947 | 947/947 | 0.4583 | 0.0000 | 0.0001 | -0.0000 | 0.0000 | -0.0023 | 0.0023 |
| P2_same_course | 1319 | 1319/1358 | 0.3487 | 0.0000 | -0.0050 | -0.0004 | -0.0113 | -0.0148 | -0.0080 |
| P3_enrolled | 537 | 537/537 | 0.4767 | 0.0000 | 0.0025 | -0.0001 | 0.0028 | -0.0037 | 0.0093 |
| P4_collaborative | 1371 | 1371/1371 | 0.4595 | 0.0000 | -0.0001 | -0.0000 | 0.0027 | 0.0004 | 0.0050 |
| TẤT CẢ | 4174 | 4174/4213 | 0.4264 | 0.0000 | -0.0008 | -0.0000 | -0.0023 | -0.0039 | -0.0006 |

## Đối chứng CHẶT (khớp vị trí, thêm sau smoke-test): cạnh chạm student/video ← cạnh cùng loại khác của CHÍNH student/video đó

| loại đường | số đường | có đối chứng | % faithful | p (> 10% ngẫu nhiên) | median Δscore đường | median Δscore đối chứng | TB (đường − đối chứng) | CI95 thấp | CI95 cao |
|---|---|---|---|---|---|---|---|---|---|
| P1_concept | 887 | 887/947 | 0.2503 | 0.0000 | -0.0003 | -0.0004 | -0.0013 | -0.0043 | 0.0015 |
| P2_same_course | 1074 | 1074/1358 | 0.2570 | 0.0000 | -0.0037 | -0.0030 | -0.0007 | -0.0043 | 0.0030 |
| P3_enrolled | 368 | 368/537 | 0.3451 | 0.0000 | -0.0027 | -0.0037 | 0.0039 | -0.0032 | 0.0112 |
| P4_collaborative | 1248 | 1248/1371 | 0.2756 | 0.0000 | -0.0004 | -0.0003 | 0.0031 | 0.0004 | 0.0058 |
| TẤT CẢ | 3577 | 3577/4213 | 0.2709 | 0.0000 | -0.0009 | -0.0008 | 0.0009 | -0.0009 | 0.0028 |
