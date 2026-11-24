# Độ vững explainability qua seed (W06 task 5) — tự sinh bởi `src/eval/explain.py --seeds`

R-GCN `rgcn_wd0_s{seed}` · test · CÙNG 50 user × top-5 (mẫu seed 42; seed 42 cắt từ 100 user) · ≤ 3 đường/loại/gợi ý · 10 đối chứng. Chênh = % faithful đã train − chưa train (sanity, khởi tạo bằng seed train của run), CI 95% bootstrap theo gợi ý. 'tốt nhất' = đường Δscore lớn nhất mỗi gợi ý.

| seed | số đường | CHÍNH đã train | CHÍNH chưa train | CHÍNH chênh | CHÍNH CI thấp | CHÍNH CI cao | CHẶT đã train | CHẶT chưa train | CHẶT chênh | CHẶT CI thấp | CHẶT CI cao | tốt nhất chênh | tốt nhất CI thấp | tốt nhất CI cao |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 2139 | 0.6456 | 0.4353 | 0.2104 | 0.1749 | 0.2478 | 0.3405 | 0.2552 | 0.0853 | 0.0514 | 0.1186 | 0.0610 | 0.0203 | 0.1016 |
| 1 | 2101 | 0.6230 | 0.4027 | 0.2204 | 0.1799 | 0.2613 | 0.3381 | 0.2552 | 0.0828 | 0.0544 | 0.1130 | 0.0992 | 0.0537 | 0.1488 |
| 2 | 2107 | 0.6303 | 0.4661 | 0.1642 | 0.1301 | 0.1978 | 0.3312 | 0.2415 | 0.0898 | 0.0609 | 0.1196 | 0.0403 | 0.0081 | 0.0726 |
| 3 | 2118 | 0.6091 | 0.4037 | 0.2054 | 0.1689 | 0.2444 | 0.3179 | 0.2268 | 0.0911 | 0.0561 | 0.1244 | 0.0321 | -0.0120 | 0.0803 |
| 4 | 2097 | 0.6142 | 0.4316 | 0.1826 | 0.1488 | 0.2219 | 0.2825 | 0.2326 | 0.0499 | 0.0162 | 0.0843 | 0.0282 | -0.0081 | 0.0646 |
| mean ± std | 10562 (tổng) | 0.624 ± 0.014 | 0.428 ± 0.026 | 0.197 ± 0.023 | 5/5 seed CI > 0 |  | 0.322 ± 0.024 | 0.242 ± 0.013 | 0.080 ± 0.017 | 5/5 seed CI > 0 |  | 0.052 ± 0.029 | 3/5 seed CI > 0 |  |
