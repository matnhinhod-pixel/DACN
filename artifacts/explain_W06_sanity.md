# Sanity check W06 — model ĐÃ train vs CHƯA train (Adebayo et al. 2018), CÙNG đường/đối chứng

% faithful = Δscore > phân vị 90% đối chứng. Chênh = train − chưa train, ghép cặp theo đường; CI 95% bootstrap theo GỢI Ý (các đường của một gợi ý không độc lập).

| đối chứng | loại đường | số đường | % faithful ĐÃ train | % faithful CHƯA train | chênh | CI95 thấp | CI95 cao |
|---|---|---|---|---|---|---|---|
| CHÍNH | P1_concept | 947 | 0.6188 | 0.4583 | 0.1605 | 0.1091 | 0.2106 |
| CHÍNH | P2_same_course | 1319 | 0.5686 | 0.3487 | 0.2199 | 0.1768 | 0.2627 |
| CHÍNH | P3_enrolled | 537 | 0.7095 | 0.4767 | 0.2328 | 0.1830 | 0.2844 |
| CHÍNH | P4_collaborative | 1371 | 0.6740 | 0.4595 | 0.2144 | 0.1716 | 0.2547 |
| CHÍNH | TẤT CẢ | 4174 | 0.6327 | 0.4264 | 0.2063 | 0.1811 | 0.2315 |
| CHẶT | P1_concept | 887 | 0.3213 | 0.2503 | 0.0710 | 0.0242 | 0.1142 |
| CHẶT | P2_same_course | 1074 | 0.3073 | 0.2570 | 0.0503 | 0.0112 | 0.0874 |
| CHẶT | P3_enrolled | 368 | 0.4158 | 0.3451 | 0.0707 | 0.0081 | 0.1343 |
| CHẶT | P4_collaborative | 1248 | 0.3462 | 0.2756 | 0.0705 | 0.0335 | 0.1092 |
| CHẶT | TẤT CẢ | 3577 | 0.3355 | 0.2709 | 0.0646 | 0.0416 | 0.0875 |
