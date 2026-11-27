# W09 — Ablation quan hệ · tự sinh bởi `src/eval/report.py --ablation`

Seeds [42, 1, 2, 3, 4]; mean ± std qua seed; pool global; warm user. Tiêu chí chốt trước (docs/methodology.md): chênh R@10 (đầy đủ − biến thể) có CI95 bootstrap theo user (2000 lần) > 0 ở ≥ 4/5 seed trên CẢ val lẫn test.


## Bảng chính

| cấu hình | test recall@10 | test ndcg@10 | val recall@10 | val ndcg@10 | Δ test R@10 (so với đầy đủ) |
|---|---|---|---|---|---|
| R-GCN đầy đủ | 0.0698 ± 0.0105 | 0.0442 ± 0.0047 | 0.1038 ± 0.0037 | 0.0681 ± 0.0030 | +0.0000 |
| bỏ covers | 0.0614 ± 0.0037 | 0.0380 ± 0.0025 | 0.1016 ± 0.0079 | 0.0668 ± 0.0050 | -0.0084 |
| bỏ enrolled_in | 0.0656 ± 0.0052 | 0.0415 ± 0.0025 | 0.0915 ± 0.0048 | 0.0623 ± 0.0053 | -0.0042 |
| bỏ contains | 0.0438 ± 0.0060 | 0.0282 ± 0.0035 | 0.0787 ± 0.0044 | 0.0520 ± 0.0037 | -0.0260 |
| chỉ S–V (bỏ cả ba) | 0.0388 ± 0.0088 | 0.0242 ± 0.0057 | 0.0594 ± 0.0087 | 0.0386 ± 0.0053 | -0.0310 |
| không lọc concept (degree) | 0.0683 ± 0.0056 | 0.0426 ± 0.0012 | 0.1058 ± 0.0036 | 0.0683 ± 0.0025 | -0.0015 |


## Áp tiêu chí (từng seed, ghép cặp theo user)

| cấu hình | val: chênh TB | val: seed CI>0 (đầy đủ hơn) | val: seed CI<0 (biến thể hơn) | test: chênh TB | test: seed CI>0 (đầy đủ hơn) | test: seed CI<0 (biến thể hơn) | kết luận (≥4/5 seed, val + test) |
|---|---|---|---|---|---|---|---|
| bỏ covers | +0.0023 | 0/5 | 0/5 | +0.0084 | 2/5 | 0/5 | không thấy khác biệt ổn định |
| bỏ enrolled_in | +0.0123 | 2/5 | 0/5 | +0.0042 | 1/5 | 0/5 | không thấy khác biệt ổn định |
| bỏ contains | +0.0251 | 5/5 | 0/5 | +0.0260 | 4/5 | 0/5 | CÓ đóng góp riêng |
| chỉ S–V (bỏ cả ba) | +0.0444 | 5/5 | 0/5 | +0.0310 | 5/5 | 0/5 | đầy đủ HƠN có ý nghĩa |
| không lọc concept (degree) | -0.0020 | 0/5 | 0/5 | +0.0015 | 1/5 | 0/5 | không thấy khác biệt ổn định |


## Trùng lặp thông tin (test R@10, TB qua seed)

- giảm khi bỏ covers: +0.0084
- giảm khi bỏ enrolled_in: +0.0042
- giảm khi bỏ contains: +0.0260

- **tổng 3 lần bỏ-một: +0.0386** vs **bỏ cả ba (→ chỉ S–V): +0.0310**

- Đọc: tổng < bỏ cả ba ⇒ quan hệ mang thông tin TRÙNG nhau (gánh thay nhau khi bỏ một) · tổng ≈ bỏ cả ba ⇒ đóng góp gần như độc lập · tổng > bỏ cả ba ⇒ BỔ TRỢ: giá trị của một quan hệ phụ thuộc quan hệ khác (vd enrolled_in chỉ tới được video qua contains), nên bỏ một làm hỏng cả tổ hợp.

- Chênh (tổng − bỏ cả ba) = +0.0075; std test R@10 của model đầy đủ qua seed = 0.0105 → chênh NHỎ HƠN nhiễu giữa seed: không kết luận chắc về tương tác.


## Theo nhóm user (test · global · R@10, TB qua seed) — mô tả, không đổi kết luận chính

| nhóm (test, global, R@10) | số user | R-GCN đầy đủ | bỏ covers | bỏ enrolled_in | bỏ contains | chỉ S–V (bỏ cả ba) | không lọc concept (degree) |
|---|---|---|---|---|---|---|---|
| lịch sử 1–5 video | 409 | 0.0972 | 0.0884 | 0.0893 | 0.0593 | 0.0546 | 0.0938 |
| lịch sử 6–10 | 195 | 0.0653 | 0.0561 | 0.0690 | 0.0416 | 0.0353 | 0.0695 |
| lịch sử 11–20 | 133 | 0.0338 | 0.0236 | 0.0258 | 0.0228 | 0.0183 | 0.0330 |
| lịch sử >20 | 104 | 0.0164 | 0.0129 | 0.0171 | 0.0142 | 0.0092 | 0.0114 |
| GT có video chưa ai xem | 50 | 0.0371 | 0.0369 | 0.0414 | 0.0120 | 0.0034 | 0.0332 |
| GT toàn video đã có người xem | 791 | 0.0719 | 0.0629 | 0.0672 | 0.0459 | 0.0410 | 0.0706 |
| có khóa đăng ký | 747 | 0.0651 | 0.0574 | 0.0616 | 0.0458 | 0.0376 | 0.0646 |
| không có khóa đăng ký | 94 | 0.1068 | 0.0929 | 0.0973 | 0.0282 | 0.0479 | 0.0978 |
