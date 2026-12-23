# Experiment Log

> Mỗi run train/đánh giá ghi MỘT dòng. Đây là bằng chứng tái lập — khi hội đồng
> hỏi "sao em biết cái này tốt hơn", bảng này trả lời. Chỉ đổi 1 biến mỗi run.

| Ngày | Model | Config/đổi gì | Seed | Recall@5 | NDCG@5 | HitRate@5 | Nhận xét |
|------|-------|---------------|------|----------|--------|-----------|----------|
| 2026-11-11 | popularity | test · pool global · warm | 42 | 0.0036 | 0.0030 | 0.0119 | sàn: R@10=0,0073 [0,0037–0,0116]; cùng 10 video cho mọi người (cover@10 0,5%) |
| 2026-11-11 | course_order | test · pool global · warm | 42 | 0.1224 | 0.1156 | 0.2224 | MẠNH như dự đoán: R@10=0,1992 [0,1745–0,2223], ~27× popularity; mốc R-GCN phải vượt |
| 2026-11-13 | rgcn | test · pool global · warm · mặc định (h64, 2 lớp, lr .005, neg ngẫu nhiên), deterministic | 42 | 0.0341 | 0.0266 | 0.0939 | R@10=0,0668 [0,054–0,081]: ~9× popularity, ~1/3 course-order; best epoch 31/41, 4,8s/epoch CPU 1 luồng; loss↓ nhanh nhưng val chững → nghi negative quá dễ + thiếu tín hiệu thứ tự |
| 2026-11-13 | rgcn_hn05 | như mốc, chỉ đổi `train.hard_neg_ratio=0.5` (50% negative cùng khóa) | 42 | 0.0286 | 0.0241 | 0.0797 | KHÔNG GIỮ: val R@10 0,0818 < mốc 0,0889 (quyết theo val). Loss cuối 0,13 (mốc 0,03) → negative khó hơn thật, nhưng không giúp xếp hạng; best ep 14, dừng ep 24 |
| 2026-11-13 | rgcn_hn02 | như mốc, chỉ đổi `train.hard_neg_ratio=0.2` (20% negative cùng khóa) | 42 | 0.0350 | 0.0295 | 0.0868 | TẠM TỐT: val R@10 0,1029 > mốc 0,0889 (+0,014, CI chồng nhau); test R@10 0,0714. 1 seed — cần kiểm thêm seed trước khi giữ |
| 2026-11-13 | rgcn (mốc vs hn 0.2) | kiểm 3 seed: `hard_neg_ratio` 0 vs 0.2, còn lại như mốc · test = mean 3 seed của hn 0.2 | 42,1,2 | 0.0325 | 0.0283 | 0.0836 | GIỮ 0.2: val R@10 0,0982±0,0050 vs 0,0899±0,0060, thắng 3/3 seed (chênh +0,014/+0,003/+0,009, TB +0,008). Test R@10 0,0690±0,010 vs 0,0649±0,008. Cải thiện NHỎ, chưa có ý nghĩa thống kê (3 seed) |
| 2026-11-13 | rgcn_nic | mốc mới (hn 0.2), chỉ đổi `model.next_in_course=true` (+2 quan hệ, 4.343 cạnh) · test = mean 3 seed | 42,1,2 | 0.0318 | 0.0282 | 0.0840 | KHÔNG GIỮ: val R@10 0,0965±0,0046 vs 0,0982±0,0050 (thắng 1/3 seed: −0,011/−0,002/+0,008). Test R@10 0,0612±0,005 vs 0,0690±0,010. Thứ tự tĩnh của khóa không giúp |
| 2026-11-14 | rgcn_lr001 | tuning: mốc (hn 0.2), chỉ đổi `train.lr=0.001` (epochs trần 100) · test = mean 3 seed | 42,1,2 | 0.0300 | 0.0276 | 0.0880 | KHÔNG GIỮ: val R@10 0,0950±0,0006 vs 0,0982±0,005 (thua 3/3). Học chậm (best ep 43–50), ổn định hơn giữa seed. Test R@10 0,0601 |
| 2026-11-14 | rgcn_lr01 | tuning: mốc (hn 0.2), chỉ đổi `train.lr=0.01` (epochs trần 100) · test = mean 3 seed | 42,1,2 | 0.0303 | 0.0273 | 0.0868 | KHÔNG GIỮ: val R@10 0,0996±0,003 vs 0,0982 (+0,001, thắng 1/3: −0,002/−0,003/+0,008) → trong nhiễu, giữ lr 0.005. Test R@10 0,0656 |
| 2026-11-14 | rgcn_dp1 | tuning: mốc (hn 0.2), chỉ đổi `model.dropout=0.1` · test = mean 3 seed | 42,1,2 | 0.0377 | 0.0335 | 0.0995 | KHÔNG GIỮ: val R@10 0,1002±0,0039 vs 0,0982 (+0,002, thắng 1/3: −0,001/−0,003/+0,010) → nhiễu. Test R@10 0,0731 |
| 2026-11-14 | rgcn_dp5 | tuning: mốc (hn 0.2), chỉ đổi `model.dropout=0.5` · test = mean 3 seed | 42,1,2 | 0.0332 | 0.0289 | 0.0860 | KHÔNG GIỮ: val R@10 0,1020±0,005 vs 0,0982 (+0,004, thắng 2/3: −0,006/+0,002/+0,015) → trong 1 std, không đồng đều. Test R@10 0,0678 |
| 2026-11-14 | gcn_homogeneous | ĐỐI CHỨNG RQ2: cấu hình chốt, chỉ đổi `model.homogeneous=true` (1 quan hệ) · test = mean 3 seed | 42,1,2 | 0.0150 | 0.0143 | 0.0468 | R-GCN THẮNG RÕ: val R@10 0,0445±0,0068 vs 0,0982±0,005 (thua 3/3); test R@10 0,0336±0,007 vs 0,0690±0,010. Paired bootstrap test (TB 3 seed theo user): R-GCN − GCN = +0,035 [0,026–0,046] |
| 2026-11-14 | rgcn_sv | ĐỐI CHỨNG RQ1: cấu hình chốt, chỉ đổi `model.relations=[watched]` (2 quan hệ: watched + rev) · epochs trần 100 · test = mean 3 seed | 42,1,2 | 0.0163 | 0.0146 | 0.0464 | R-GCN ĐẦY ĐỦ THẮNG RÕ: val R@10 0,0503±0,0097 vs 0,0982 (thua 3/3); test R@10 0,0306±0,009 vs 0,0690±0,010. Paired bootstrap test: +0,038 [0,029–0,048]. User chỉ có GT cold-item (12): 0,000 vs 0,028 |
| 2026-11-14 | lightgcn | cấu hình chung (wd 1e-4), CHUNG trainer (BPR, hn 0.2, early stop) · test = mean 3 seed | 42,1,2 | 0.0133 | 0.0120 | 0.0392 | YẾU BẤT THƯỜNG: val R@10 0,0515±0,0026; loss đứng 0,41 từ ep ~12 (R-GCN 0,13) → nghi weight_decay |
| 2026-11-14 | lightgcn_wd0 | như trên, chỉ đổi `train.weight_decay=0` · test = mean 3 seed | 42,1,2 | 0.0258 | 0.0222 | 0.0674 | val R@10 0,1031±0,0044 (×2!) ≈ R-GCN; test R@10 0,0542±0,0026 |
| 2026-11-14 | rgcn_wd0 | cấu hình chốt, chỉ đổi `train.weight_decay=0` (công bằng: tune cùng biến) · test = mean 3 seed | 42,1,2 | 0.0372 | 0.0315 | 0.0920 | val R@10 0,1022±0,0021 vs 0,0982 (thắng 3/3, +0,004); test R@10 0,0745±0,011 → CHỐT wd 0 cho MỌI GNN (phương án A) |
| 2026-11-14 | gcn_homogeneous_wd0 | ĐỐI CHỨNG RQ2 chạy lại với cấu hình chốt mới (wd 0) · test = mean 3 seed | 42,1,2 | 0.0168 | 0.0148 | 0.0464 | val 0,0538±0,010 vs R-GCN 0,1022; test 0,0345±0,006 vs 0,0745. Paired test R-GCN − GCN: +0,040 [0,030–0,050] → RQ2 GIỮ |
| 2026-11-14 | rgcn_sv_wd0 | ĐỐI CHỨNG RQ1 chạy lại với wd 0 (`relations=[watched]`) · test = mean 3 seed | 42,1,2 | 0.0206 | 0.0177 | 0.0535 | val 0,0651±0,003; test 0,0430±0,008. Paired test R-GCN − chỉ S–V: +0,032 [0,023–0,041] → RQ1 GIỮ |
| 2026-11-15 | BẢNG L1 (5 seed) | cấu hình chốt, seed 3,4 thêm cho 4 GNN; 42/1/2 dùng lại (kiểm tái lập LightGCN s42: trùng tuyệt đối); baseline xác định chạy lại = trùng bản cũ · `src/eval/report.py` | 42,1,2,3,4 | 0.0347 | — | — | R-GCN test R@10 0,0698±0,0105 · LightGCN 0,0557 · chỉ S–V 0,0388 · homogeneous 0,0324 · Course-order 0,1992. Paired R-GCN − LightGCN +0,014 [0,006–0,023]. Đầy đủ: artifacts/report_L1.md |
| 2026-11-14 | content_based | test · pool global · warm · TF-IDF concept (covers lọc ≤100), cosine, phá hòa 1e-6×pop | — | 0.0250 | 0.0256 | 0.0832 | R@10=0,0466 [0,036–0,058]: ~6× popularity, < R-GCN (0,069), ≪ course-order. Pool khóa đăng ký: 0,0677. Lịch sử >20 video: val 0,023 > R-GCN 0,006. Xác định, không cần seed |
| 2026-11-14 | rgcn_rk5 | mốc (hn 0.2), chỉ đổi `model.recent_k=5` · test = mean 3 seed | 42,1,2 | 0.0227 | 0.0223 | 0.0706 | KHÔNG GIỮ: val R@10 0,0820±0,0032 vs 0,0982±0,005 (thua 3/3). Test R@10 0,0510 |
| 2026-11-14 | rgcn_rk10 | mốc (hn 0.2), chỉ đổi `model.recent_k=10` · test = mean 3 seed | 42,1,2 | 0.0304 | 0.0258 | 0.0781 | KHÔNG GIỮ: val R@10 0,0929±0,0046 (thua 3/3). Test R@10 0,0613. Nhưng user lịch sử >20: 0,013 → 0,028 (K=10) / 0,039 (K=5) |

## Ghi chú chạy quan trọng
- **2026-11-11 — khung đánh giá W04.** 841 warm user test (689 val). Pool chính `global` (4.098 video,
  không trần), phụ `enrolled_courses` (trần Recall test 0,828). Số đầy đủ: `artifacts/<model>/metrics.json`.
- **2026-11-11 — số đổi bất ngờ → đã truy nguyên.** Course-order cùng seed cho R@5 0,1208 rồi 0,1059.
  Nguyên nhân: `last[src] = dst` với chỉ số trùng — PyTorch không đảm bảo thứ tự ghi → "video gần
  nhất" chọn ngẫu nhiên. Sửa bằng scatter_reduce(amax) + test hồi quy. Sau sửa: 5 lần chạy đều 0,1224.
  Hai dòng log trước khi sửa đã xóa (không tái lập được).
- **2026-11-13 — R-GCN không tái lập → đã truy nguyên.** Cùng seed: R@10 0,0471 (best ep 17) rồi
  0,0645 (best ep 31). Nguyên nhân: CPU nhiều luồng cộng số thực khác thứ tự → loss lệch ~1e-8 ngay
  epoch 1, khuếch đại qua epoch. Sửa: `train.deterministic: true` (1 luồng + use_deterministic_algorithms),
  chậm hơn ~40%. Sau sửa 2 lần chạy trùng khớp tuyệt đối (0,0668). Dòng log 0,0471 đã thay.
  **Hệ quả phương pháp:** một nhiễu cỡ 1e-8 đã đổi R@10 tới ±0,02 → kết quả R-GCN rất nhạy →
  BẮT BUỘC báo cáo mean±std trên nhiều seed (≥5), không dùng một lần chạy.
- **2026-11-13 — R-GCN prototype (cổng W04 ĐẠT).** Train local CPU (graph nhỏ, chưa cần Kaggle).
  Thua Course-order rõ (CI không chồng). Giả thuyết (chưa kiểm): (1) student = trung bình lịch sử,
  không biết THỨ TỰ / video gần nhất — đúng tín hiệu Course-order khai thác; (2) negative ngẫu nhiên
  quá dễ (loss 0,46 → 0,03 nhưng val chững). Hướng thử, mỗi lần MỘT biến: cạnh next_in_course,
  hard negative cùng khóa, tuning lr/dropout.
- **2026-11-13 — W05 bước 1: hard negative cùng khóa.** Kiểm tái lập trước: `hard_neg_ratio=0` cho
  đúng 0,0668 (code mới không phá mốc). 0.5 hại (val 0,0818 < 0,0889): loss cuối 0,13 vs 0,03 → negative
  khó hơn thật, nhưng pool global giảm còn pool khóa đăng ký tăng nhẹ → quá nhiều negative cùng khóa
  làm model kém phân biệt GIỮA các khóa. 0.2 thắng 3/3 seed → giữ. Kết luận: giả thuyết "negative quá dễ"
  chỉ giải thích được một phần NHỎ khoảng cách với Course-order (0,069 vs 0,199).
  Ghi nhận cho tuning: seed 1 / ratio 0 có best epoch 48/50 → trần `epochs: 50` có thể đang cắt sớm.
- **2026-11-13 — W05 bước 2: cạnh next_in_course → kết quả ÂM.** Dựng trong model (cách B, từ contains +
  chapter_rank, 9.168 cặp → 4.343 cặp khác nhau vì cùng ccid lặp ở nhiều lần mở lớp). Val không đổi
  (0,0965 vs 0,0982, trong nhiễu). Diễn giải: R-GCN đã "biết" video nào cùng khóa qua course↔video
  (2 bước); thêm "video nào kề nhau" không bù được thứ Course-order thực sự dùng là **video user xem
  GẦN NHẤT** — student aggregate = trung bình toàn lịch sử, không có thời gian. → giả thuyết "thiếu
  thứ tự" cần tách làm hai: thứ tự NỘI DUNG (đã bác) và thứ tự THỜI GIAN của user (chưa kiểm).
- **2026-11-14 — W05: recent_k (student chỉ từ K video gần nhất) → ÂM tổng thể, nhưng lộ phát hiện
  quan trọng.** Val R@10 theo số video lịch sử (TB 3 seed, val, pool global):

  | n_history (số user) | mốc (toàn bộ) | K=10 | K=5 | Course-order |
  |---|---|---|---|---|
  | 1–5 (328) | **0,150** | 0,141 | 0,117 | 0,287 |
  | 6–10 (152) | **0,080** | 0,066 | 0,060 | 0,167 |
  | 11–20 (115) | 0,043 | 0,045 | **0,047** | 0,188 |
  | >20 (94) | 0,013 | 0,028 | **0,039** | 0,081 |

  (1) R-GCN tụt rất mạnh theo độ dài lịch sử (0,150 → 0,013, ×11), Course-order chỉ ×3,5 → trung bình
  lịch sử dài làm "loãng" student. (2) recent_k giúp user lịch sử dài (×3) nhưng hại user ngắn — nhóm
  này đông hơn (328/689) nên tổng thể giảm. User ≤5 video không bị cắt cạnh mà vẫn giảm → do embedding
  VIDEO cũng đổi (lớp 2 video nhận tin từ student lớp 1) + train khác đi. → Bằng chứng cho RQ3: khoảng
  cách lớn nhất với Course-order nằm ở user nhiều lịch sử. Hướng "kết hợp toàn bộ + gần đây" để ngoài
  phạm vi W05 (đã gần chạm giới hạn thời gian cải thiện R-GCN) — ghi làm hướng mở rộng.
- **2026-11-14 — Tuning nhẹ xong → CHỐT cấu hình R-GCN.** Quy tắc: chỉ đổi khi thắng rõ + đồng đều qua
  3 seed. epochs: bỏ qua (mốc dừng sớm ở ep 28–36 < trần 50, tăng trần không đổi kết quả). lr 0.001/0.01,
  dropout 0.1/0.5: tất cả nằm trong ±1 std của mốc (val 0,095–0,102) → giữ mặc định. Kết luận: R-GCN
  KHÔNG nhạy siêu tham số trong vùng thử → khoảng cách với Course-order (val ~0,10 vs ~0,21) là do
  CÁCH BIỂU DIỄN (student aggregate), không do tuning. Cấu hình chốt: h64 · 2 lớp · dropout 0.3 ·
  lr 0.005 · hard_neg_ratio 0.2 · next_in_course false · recent_k null. Val đã dùng cho 9 cấu hình →
  rủi ro overfit val nhỏ; test chưa dùng để chọn. (Tag dp1/dp5 = dropout 0.1/0.5.)
- **2026-11-14 — RQ2 (sơ bộ, 3 seed): R-GCN ≈ 2× GCN homogeneous.** Cùng code, cùng cấu hình, chỉ khác
  số quan hệ (8 vs 1). Test R@10 0,069 vs 0,034; paired bootstrap CI của chênh lệch [0,026–0,046] không
  chứa 0. Thắng ở 3/4 nhóm lịch sử (val: ≤5 0,150 vs 0,067 · 6–10 0,080 vs 0,032 · 11–20 0,043 vs 0,014;
  >20: 0,013 vs 0,022 — nhóm duy nhất GCN hơn). Cơ chế (giả thuyết): aggr mean gộp chung mọi hàng xóm
  của video — ~17 concept/video vs vài người xem → tín hiệu hành vi bị concept "nhấn chìm"; R-GCN lấy
  trung bình RIÊNG từng quan hệ rồi cộng bằng W_r riêng → giữ được tín hiệu người xem. Cần ≥5 seed (W05 #8).
- **2026-11-14 — Trần epochs 50 → 100.** R-GCN chỉ student–video (graph nhỏ, học chậm) chạm trần 50 cả 3
  seed (best ep 41/47/44). Nâng trần trong YAML; mọi run trước dừng sớm < 50 → không đổi. Chạy lại: chỉ
  seed 1 thay đổi (0,0418 → 0,0558, best ep 80); seed 42/2 tự dừng ở ep 51/54 → trùng số cũ.
- **2026-11-14 — RQ1 (sơ bộ, 3 seed): concept + course CÓ ÍCH.** R-GCN đầy đủ (8 quan hệ) test R@10 0,069
  vs chỉ student–video 0,031; paired CI [0,029–0,048]. Theo nhóm GT (test): user GT toàn video đã có người
  xem (791) 0,070 vs 0,032 → lợi ích KHÔNG chỉ do cold-start; user có GT cold-item (50) 0,05 vs 0,005 —
  không có nội dung thì video chưa ai xem gần như không thể được gợi ý. Thắng ở mọi nhóm n_history.
  **Kết hợp với RQ2:** chỉ student–video (0,031) ≈ GCN homogeneous trên graph đầy đủ (0,034) → thêm concept
  /course mà GỘP CHUNG quan hệ thì gần như không được gì; lợi ích heterogeneity chỉ hiện ra khi mô hình
  hóa từng quan hệ riêng. Cần 5 seed để chốt.
- **2026-11-14 — LightGCN lộ lỗ hổng tuning: weight_decay.** LightGCN với cấu hình đã tune cho R-GCN chỉ đạt
  val 0,052 — loss kẹt 0,41. Nguyên nhân: Adam `weight_decay` (L2 ghép vào gradient) kéo MỌI embedding về 0
  mỗi bước, kể cả node không có trong lô; LightGCN toàn embedding ID nên bị nặng (bài gốc chỉ phạt L2
  embedding trong lô). wd=0 → val 0,103 (×2). Công bằng → thử cùng biến cho R-GCN: 0,098 → 0,102 (3/3).
  **Chốt (sinh viên chọn A): `weight_decay: 0` cho MỌI GNN** — một quy trình train chung, chỉ khác mô hình.
  Đối chứng homogeneous + chỉ student–video chạy lại với wd 0. Bài học: "đừng coi thường baseline" — tune
  R-GCN mà không tune baseline đã suýt cho kết luận sai (R-GCN ×2 LightGCN).
  Quan sát chưa kiểm: val LightGCN ≈ R-GCN nhưng test LightGCN thấp hơn rõ (0,054 vs 0,075) — giả thuyết:
  lịch sử test có thêm cạnh val → nhiều video mà E⁽⁰⁾ ID chưa từng được train (transductive). Kiểm ở bước 10.
- **2026-11-14 — Kết quả với cấu hình chốt MỚI (wd 0), 3 seed, test R@10 pool global:**
  R-GCN 0,0745 · LightGCN 0,0542 · chỉ student–video 0,0430 · GCN homogeneous 0,0345 (Course-order 0,1992).
  Paired bootstrap R-GCN − X: homogeneous +0,040 [0,030–0,050] · chỉ S–V +0,032 [0,023–0,041] ·
  LightGCN +0,020 [0,011–0,030]. RQ1, RQ2 giữ nguyên kết luận. Mới: trên VAL, LightGCN (ID) 0,103 ≫
  R-GCN chỉ S–V (aggregate) 0,065 → trên cùng graph S–V, embedding ID học tốt hơn student aggregate;
  heterogeneity bù lại được khoảng cách đó (R-GCN đầy đủ 0,102). Các run cũ wd 1e-4 giữ trong log làm lịch sử.
- **2026-11-15 — W05 #10 phân tích (`src/eval/analysis.py`, nạp model.pt 5 seed; R@10 tính lại khớp metrics.json
  cả 4 model).** (A) 71,3% cạnh GT test nằm CÙNG KHÓA và PHÍA TRƯỚC video gần nhất [sửa 2026-12-03: bản cũ ghi 77% = tỉ lệ CÙNG KHÓA, gồm cả phía sau]; Course-order trúng 100%/95% GT
  +1/+2..+5, R-GCN ~20%. GT "quay lại" (6%): Course-order 0, R-GCN 0,11 → bổ trợ. 22,6% GT khác khóa: mọi model ≈ 0.
  (B) Video chỉ ở val (98 cạnh) / chưa ai xem (94): mọi GNN ≈ 0 top-10, Course-order 0,28. **Giả thuyết "LightGCN
  thua test vì video mới" BỊ BÁC** (R-GCN cũng 0). (C) Thứ hạng median video cold: R-GCN 384 · LightGCN 2.246 ·
  chỉ S–V 2.878. (D) RQ1, RQ2 thắng 5/5 seed cả val lẫn test; vs LightGCN: val +0,001 [−0,010; 0,012] (3/5) — ngang.
  (E) Giả thuyết THAY THẾ được xác nhận: user không có cạnh mới sau mốc train → R-GCN 0,045 ≈ LightGCN 0,047; user
  >3 cạnh mới → 0,063 vs 0,036 → lợi thế test của R-GCN đến từ student inductive (aggregate), không từ heterogeneity.
- **2026-11-15 — W06 task 1–2: thiết kế + correctness.** Thiết kế chốt TRƯỚC khi có số (methodology.md). Correctness
  trên 500 gợi ý R-GCN s42 (100 user × top-5, test): 4.213 đường thử, `verify_path` sai 0; 95,8% gợi ý có ≥ 1 đường
  (P1 74% · P2 94% · P3 84% · P4 93%); 4,2% gợi ý không có đường ≤ 3 bước. 9 giây.
- **2026-11-21 — W06 task 3 + 6: fidelity + sanity check.** Chạy nền `nohup setsid` + lưu dần (lần 2026-11-15 bị
  ngắt ở 30%, mất vì chưa lưu dần). 4.213 đường × (10 đối chứng chính + 10 chặt); ~70 phút; sanity (model chưa
  train, cùng đường) chạy song song. % faithful: đã train 63,3% (chính) / 33,6% (chặt) · chưa train 42,6% / 27,1%
  → chênh +20,6 [18,1–23,2] / +6,5 [4,2–8,8] điểm %. **Mức 10% (tiêu chí chốt trước) là ngưỡng sai — sanity check
  lộ ra**; kết luận: partial fidelity. Xóa một đường → rơi khỏi top-5 31%. Lỗi khi tổng hợp: `binom_sf` tràn số
  (n ≈ 4.000) → log-space; chữ ký file cũ thiếu khóa `untrained` → một lần chạy nhầm từ đầu, đã dừng sau ~5 phút
  và xóa file tạm; số đo không đổi.
- **2026-11-21 — W06 task 4: đường tốt nhất + câu giải thích (`explain.py --best`, từ parquet, không chạy lại).**
  Đường tốt nhất (max Δscore/gợi ý): faithful 95,0% (chính) / 88,6% (chặt) — nhưng model chưa train cùng cách chọn
  đạt 88,5% / 78,8% → thiên lệch chọn lọc lớn; chênh +6,5 [3,8–9,4] (chính) · +5,5 [−0,4; 11,5] (chặt, 253 cặp).
  Loại chọn nhiều nhất: P3 45%, P2 37%. 40,5% đường tốt nhất: Δscore > 0 mà hạng không tụt → P2/P3 giải thích
  "vì sao khóa này", không phải "vì sao video này". Ví dụ: artifacts/explain_examples_W06.md.
- **2026-11-22 → 11-24 — W06 task 5: độ vững explainability qua seed (`explain.py --seeds`).** R-GCN seed 1–4 × (đã
  train + chưa train), 50 user × top-5 (tập con của 100 user seed 42), bỏ Δrank; 8 lần chạy, 3 song song, ~47 phút/lần.
  Tiêu chí chốt TRƯỚC khi có số (≥ 4/5 seed CI > 0). Bị dừng theo yêu cầu ở 750/~2.130 đường (11-22) → chạy tiếp từ file
  tạm (11-24), không chạy lại. Chênh % faithful đã train − chưa train: **+19,7 ± 2,3 (chính) · +8,0 ± 1,7 (chặt), 5/5
  seed CI > 0** → partial fidelity VỮNG; đường tốt nhất +5,2 ± 2,9, chỉ 3/5. Seed 42 cắt 50 user (+21,0 / +8,5) khớp
  100 user (+20,6 / +6,5).
- Course-order pool hẹp < pool global (test R@10 0,1708 vs 0,1992): khi video gần nhất không thuộc khóa
  đã đăng ký, model theo thứ tự khóa khác — các video đó bị pool hẹp loại. Không phải lỗi.
- Course-order = thứ tự khóa + phá hòa bằng độ phổ biến (×0,001). Ghi rõ trong báo cáo.
- **2026-11-27 — W09 ablation quan hệ (`report.py --ablation` → artifacts/report_W09_ablation.md).** Thiết kế + tiêu
  chí chốt TRƯỚC (methodology "W09"): bỏ-một covers / enrolled_in / contains × 5 seed (`model.relations`, 6 quan hệ/biến
  thể — đã kiểm không tên nào bị bỏ âm thầm) + không lọc concept × 5 seed (graph/split riêng `data/processed/
  ablation_nofilter/`, split trùng bản gốc, chỉ covers 76.366 → 127.146; graph chính md5 không đổi). 20 run, 3 song song,
  `--no-log`. Test R@10: đầy đủ 0,0698 · bỏ covers 0,0614 · bỏ enrolled 0,0656 · **bỏ contains 0,0438 (CÓ đóng góp
  riêng, 5/5 val · 4/5 test)** · không lọc 0,0683. covers/enrolled/không lọc: không thấy khác biệt ổn định. Giả thuyết
  "covers cứu video cold" SAI (contains mới cứu). Diễn giải "trùng lặp" ban đầu chỉ có 2 trường hợp → sửa thành 3
  (tổng bỏ-một 0,0386 > bỏ cả ba 0,0310, nhưng chênh < std → không kết luận). Prerequisite bỏ khỏi W09 (không có trong graph).
- **2026-11-27 — W09 việc 4: phân tích lỗi + cold-start theo ablation (`analysis.py --ablation` → artifacts/analysis_W09.md).**
  R@10 tính lại khớp metrics.json mọi run; "không lọc concept" chấm trên graph riêng. GT cold: 81% nối lịch sử qua cùng
  khóa, 45% qua concept → bỏ contains hạng median cold 384 → 1.764. Giả thuyết "lịch sử hiếm người xem → R-GCN kém" (từ ca
  U_100203, ngoài tập đánh giá) SAI: nhóm hiếm nhất R-GCN 0,080 (cao nhất) — chỉ S–V tụt 0,010 → quan hệ dị thể cứu nhóm
  này. R-GCN ∪ Course-order 0,152 vs Course-order 0,139 (mức cạnh) → lai lợi ích nhỏ. Sửa: fillna trên object → notna().
- **2026-11-27 — W09 việc 5: kiểm định cuối (`report.py --final` → artifacts/report_final.md).** Họ 10 so sánh, paired
  bootstrap theo user, p hai phía, Holm riêng val/test. RQ1 HƠN · RQ2 HƠN · RQ3 KÉM · LightGCN không vững (chỉ test) ·
  bỏ contains có đóng góp · covers/enrolled/không lọc không vững — GIỮ NGUYÊN mọi kết luận; khớp tiêu chí đếm seed.
  Kiểm thống nhất 18/18 con số docs ↔ artifacts khớp. Sửa hiển thị: p chạm độ phân giải bootstrap → ghi "≤" (cận trên).

- **2026-12-03 — Kiểm tra bổ sung A: sinh viên mới (`analysis.py --cold`, không train lại).** Thiết kế + tiêu chí chốt
  trước (docs/methodology.md). 614 user cold test (235 có đăng ký trước mốc) · 750 val (397). Test R@10, nhóm có đăng
  ký: R-GCN 0,0409±0,006 vs Popularity 0,0275 → +0,013 nhưng CI>0 chỉ 1/5 seed test, 2/5 val → **không thấy khác biệt
  ổn định**. Nhóm không có gì: R-GCN trả 1 danh sách chung cho mọi người, **kém Popularity** (0,0086 vs 0,0260).
  Course-order/Content-based không lịch sử = Popularity (rơi về thứ tự phổ biến). LightGCN ~ngẫu nhiên (0,007).
  Giả thuyết "R-GCN hơn Popularity ở nhóm có đăng ký" KHÔNG đạt tiêu chí.
- **2026-12-03 — Kiểm tra bổ sung B: RQ2 cân tham số (`rgcn_b1_wd0_s*`, `model.num_bases=1`, 5 seed, `--no-log`).**
  Tham số tích chập 16.528 vs homogeneous 16.512. Test R@10 0,0589±0,0047 (val 0,0886) vs homogeneous 0,0324 →
  **B=1 HƠN (val 4/5, test 5/5 seed CI>0)** → lợi thế RQ2 không do số tham số. R-GCN đầy đủ − B=1: +0,011 test,
  2/5 seed → dung lượng thêm không có lợi ích vững.
- **2026-12-03 — Kiểm tra bổ sung C: tune LightGCN (`lightgcn_{lr001,lr01,L1,L3,hn0,hn05}_wd0_s{42,1,2}`, 18 run,
  `--no-log`, CHỈ val).** Mốc val 0,1031±0,0044. lr 0,001: 0,0952 (0/3; seed 42 chạm trần 100 epoch) · lr 0,01: 0,1031
  (1/3) · 1 lớp 0,0986 (0/3) · 3 lớp 0,0994 (0/3) · hard_neg 0: 0,0932 (0/3) · hard_neg 0,5: 0,1052 (2/3, trong nhiễu).
  **Không giá trị nào thắng 3/3 → giữ cấu hình; KHÔNG mở test.** Cấu hình tune cho R-GCN cũng là tốt nhất (trong lưới
  này) cho LightGCN → nghi vấn "LightGCN thiệt vì dùng cấu hình của R-GCN" không đứng. Bảng L1 giữ nguyên.
- **2026-12-06 — Tái lập từ commit sạch (`rgcn_repro_s42`, git d16e03f, worktree sạch, `--no-log`).** So với `rgcn_wd0_s42`
  (0f1f602-dirty): val R@10 0,1038207364 · test R@10 0,0816872038 · NDCG@10 và pool khóa đăng ký — **trùng từng chữ số**,
  cùng 27 epoch. → Cờ "-dirty" ở các run cũ không làm sai số liệu. Lệnh: `make -f tasks.mk repro`.
- **2026-12-06 — RQ4: tách watched theo mức phủ (`rgcn_ws50_wd0_s*`, `model.watch_split=0.5`, 10 quan hệ, 5 seed,
  `--no-log`; thiết kế + tiêu chí chốt TRƯỚC khi có số).** Val R@10 0,0973±0,0082 vs 0,1038 · test 0,0638±0,0062 vs
  0,0698. Paired bootstrap watch_split − R-GCN: val −0,0065 (CI>0 0/5, CI<0 1/5) · test −0,0059 (0/5, 1/5) →
  **không đạt: "không thấy khác biệt ổn định"** (hướng hơi âm). Mô tả: c trung vị 0,70 (test), 62% cạnh full; theo 3
  nhóm tỉ lệ xem kỹ đều chênh âm (−0,010 / −0,003 / −0,005); ‖W_r‖ của full và partial gần bằng nhau. → Mức phủ không
  bổ sung thông tin cho dự đoán video kế tiếp; GĐ2 việc 2.7 (demo "mức nắm concept") KHÔNG làm. Báo cáo:
  `python src/eval/report.py --rq4` → artifacts/report_RQ4.md.
- **2026-12-06 — GĐ4 cổng 0: hệ hai tầng (không train lại, CHỈ val; tiêu chí chốt trước trong methodology.md).**
  Tầng 1 = top-100 Course-order, tầng 2 = xếp lại bằng điểm `rgcn_wd0_s*` (5 seed). Recall@100 Course-order 0,6436
  (≥ 0,5 đạt) · R@10 Course-order 0,2156 · R@10 xếp lại 0,1760 ± 0,0072 (CI<0 5/5 seed) → **KHÔNG ĐẠT, không làm 4.2**.
  Mô tả: R-GCN full 0,1038 → lọc theo khóa 0,1760; trần oracle trong ứng viên 0,6326. Tầng 2 biết vị trí → hướng phát
  triển. Lệnh: `python src/eval/analysis.py --gate0` (in ra màn hình, ~5 giây).
- **2026-12-06 — Hướng ứng dụng (chỉ tầng phục vụ, không train, không đổi số liệu).** Hai thẻ "Học tiếp" (Course-order,
  `/next`) / "Có thể bạn bỏ lỡ" (R-GCN trừ "Học tiếp"; mô tả test user: 63,2% gợi ý nằm trước vị trí hiện tại) · phiên
  "Đã xem" (`/session`, tính lại embedding ~0,53 s CPU, chính xác, chỉ trong bộ nhớ) · một lý do chính (P4 > P1 > P3 > P2
  theo W06) + "Xem thêm". Implemented + Tested, chưa Validated với người dùng.
