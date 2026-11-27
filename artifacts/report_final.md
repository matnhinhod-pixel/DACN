# Báo cáo kiểm định cuối (W09 việc 5) — tự sinh bởi `src/eval/report.py --final`

Seeds [42, 1, 2, 3, 4]; test + val; pool global; 841 / 689 warm user. Δ = R@10 (R-GCN đầy đủ − model), metric từng user TB qua seed, paired bootstrap theo user (2000 lần). p hai phía từ bootstrap (độ phân giải 1/2000), **hiệu chỉnh Holm** trong họ 10 so sánh, riêng từng phase. Kết luận 'vững' = p Holm < 0.05 ở CẢ val lẫn test, cùng dấu. 'seed R-GCN hơn' = số seed có R@10 (metrics.json) cao hơn.


## 1. So sánh chính có hiệu chỉnh so sánh bội

| họ | R-GCN − model | val Δ | val CI95 | val seed R-GCN hơn | test Δ | test CI95 | test seed R-GCN hơn | val p Holm | test p Holm | kết luận (Holm, val + test) |
|---|---|---|---|---|---|---|---|---|---|---|
| L1 | Popularity | 0.0860 | [+0.0716; +0.1008] | 5/5 | 0.0625 | [+0.0519; +0.0734] | 5/5 | ≤ 0.0050 | ≤ 0.0050 | R-GCN HƠN |
| L1 | Content-based | 0.0493 | [+0.0325; +0.0656] | 5/5 | 0.0232 | [+0.0107; +0.0360] | 5/5 | ≤ 0.0050 | ≤ 0.0050 | R-GCN HƠN |
| L1 · RQ3 | Course-order | -0.1118 | [-0.1373; -0.0873] | 0/5 | -0.1294 | [-0.1510; -0.1063] | 0/5 | ≤ 0.0050 | ≤ 0.0050 | R-GCN KÉM |
| L1 | LightGCN | 0.0009 | [-0.0095; +0.0117] | 3/5 | 0.0141 | [+0.0055; +0.0225] | 5/5 | 1 | 0.0050 | không khác biệt vững |
| L1 · RQ2 | GCN homogeneous | 0.0508 | [+0.0405; +0.0620] | 5/5 | 0.0374 | [+0.0295; +0.0460] | 5/5 | ≤ 0.0050 | ≤ 0.0050 | R-GCN HƠN |
| L1 · RQ1 | chỉ S–V (bỏ cả ba quan hệ) | 0.0444 | [+0.0341; +0.0548] | 5/5 | 0.0310 | [+0.0234; +0.0383] | 5/5 | ≤ 0.0050 | ≤ 0.0050 | R-GCN HƠN |
| W09 | bỏ covers | 0.0023 | [-0.0049; +0.0098] | 3/5 | 0.0084 | [+0.0021; +0.0148] | 4/5 | 1 | 0.0330 | không khác biệt vững |
| W09 | bỏ enrolled_in | 0.0123 | [+0.0049; +0.0202] | 5/5 | 0.0042 | [-0.0019; +0.0105] | 4/5 | ≤ 0.0050 | 0.3600 | không khác biệt vững |
| W09 | bỏ contains | 0.0251 | [+0.0169; +0.0335] | 5/5 | 0.0260 | [+0.0189; +0.0334] | 5/5 | ≤ 0.0050 | ≤ 0.0050 | R-GCN HƠN |
| W09 | không lọc concept | -0.0020 | [-0.0077; +0.0036] | 0/5 | 0.0015 | [-0.0031; +0.0060] | 2/5 | 1 | 0.5150 | không khác biệt vững |


## 2. Kiểm thống nhất số liệu docs ↔ artifacts (18/18 khớp)

| con số trong docs | đã ghi | tính lại | khớp |
|---|---|---|---|
| R-GCN test R@10 (mean) | 0.0698 | 0.069792 | ✓ |
| R-GCN test R@10 (std) | 0.0105 | 0.010452 | ✓ |
| LightGCN test R@10 | 0.0557 | 0.055702 | ✓ |
| Content-based test R@10 | 0.0466 | 0.046595 | ✓ |
| Course-order test R@10 | 0.1992 | 0.199192 | ✓ |
| chỉ S–V test R@10 | 0.0388 | 0.038768 | ✓ |
| GCN homogeneous test R@10 | 0.0324 | 0.032364 | ✓ |
| Popularity test R@10 | 0.0073 | 0.007277 | ✓ |
| R-GCN val R@10 | 0.1038 | 0.103812 | ✓ |
| LightGCN val R@10 | 0.1029 | 0.102905 | ✓ |
| paired R-GCN − LightGCN | 0.014 | 0.014089 | ✓ |
| paired R-GCN − chỉ S–V (RQ1) | 0.031 | 0.031024 | ✓ |
| paired R-GCN − homogeneous (RQ2) | 0.037 | 0.037427 | ✓ |
| paired R-GCN − Course-order (RQ3) | -0.129 | -0.129400 | ✓ |
| ablation bỏ covers test R@10 | 0.0614 | 0.061354 | ✓ |
| ablation bỏ enrolled_in test R@10 | 0.0656 | 0.065629 | ✓ |
| ablation bỏ contains test R@10 | 0.0438 | 0.043840 | ✓ |
| ablation không lọc concept test R@10 | 0.0683 | 0.068342 | ✓ |


Nguồn chi tiết: artifacts/report_L1.md · report_W09_ablation.md · analysis_W05.md · analysis_W09.md · explain_W06*.md (explainability có kiểm định riêng: chênh đã train − chưa train, 5/5 seed CI > 0).
