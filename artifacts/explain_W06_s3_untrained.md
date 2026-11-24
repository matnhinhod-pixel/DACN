# Fidelity W06_s3_untrained — tự sinh bởi `src/eval/explain.py` · SANITY: model CHƯA train

Model `rgcn_wd0_s3` · test · 250 gợi ý · 2142 đường (≤ 3 ngẫu nhiên/loại/gợi ý) · 10 đối chứng cục bộ/đường.
Faithful = Δscore > phân vị 90% Δscore đối chứng (ngẫu nhiên ⇒ 10%). Δscore = điểm trước − sau khi xóa (dương = đường giúp gợi ý).


## Đối chứng CHÍNH (chốt trước): cạnh cùng loại ngẫu nhiên trong đồ thị tính toán

| loại đường | số đường | có đối chứng | % faithful | p (> 10% ngẫu nhiên) | median Δscore đường | median Δscore đối chứng | TB (đường − đối chứng) | CI95 thấp | CI95 cao |
|---|---|---|---|---|---|---|---|---|---|
| P1_concept | 453 | 453/453 | 0.4746 | 0.0000 | -0.0003 | 0.0000 | -0.0001 | -0.0041 | 0.0039 |
| P2_same_course | 679 | 679/703 | 0.3667 | 0.0000 | -0.0069 | -0.0000 | -0.0046 | -0.0100 | 0.0007 |
| P3_enrolled | 285 | 285/285 | 0.2632 | 0.0000 | -0.0283 | 0.0000 | -0.0296 | -0.0403 | -0.0178 |
| P4_collaborative | 701 | 701/701 | 0.4508 | 0.0000 | -0.0009 | -0.0000 | 0.0012 | -0.0026 | 0.0049 |
| TẤT CẢ | 2118 | 2118/2142 | 0.4037 | 0.0000 | -0.0029 | -0.0000 | -0.0051 | -0.0080 | -0.0024 |

## Đối chứng CHẶT (khớp vị trí, thêm sau smoke-test): cạnh chạm student/video ← cạnh cùng loại khác của CHÍNH student/video đó

| loại đường | số đường | có đối chứng | % faithful | p (> 10% ngẫu nhiên) | median Δscore đường | median Δscore đối chứng | TB (đường − đối chứng) | CI95 thấp | CI95 cao |
|---|---|---|---|---|---|---|---|---|---|
| P1_concept | 421 | 421/453 | 0.2494 | 0.0000 | -0.0007 | -0.0018 | -0.0005 | -0.0048 | 0.0036 |
| P2_same_course | 546 | 546/703 | 0.2491 | 0.0000 | -0.0081 | -0.0043 | -0.0065 | -0.0132 | 0.0001 |
| P3_enrolled | 217 | 217/285 | 0.1889 | 0.0001 | -0.0427 | -0.0094 | -0.0398 | -0.0538 | -0.0258 |
| P4_collaborative | 606 | 606/701 | 0.2046 | 0.0000 | -0.0012 | -0.0005 | -0.0043 | -0.0079 | -0.0010 |
| TẤT CẢ | 1790 | 1790/2142 | 0.2268 | 0.0000 | -0.0034 | -0.0016 | -0.0084 | -0.0115 | -0.0051 |
