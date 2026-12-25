# Phương pháp (Methodology)

## Định vị một câu
Research prototype chứng minh: trên dữ liệu MOOC thật, R-GCN trên heterogeneous
graph có cải thiện chất lượng gợi ý video học tiếp theo so với baseline hay
không, và cung cấp giải thích kiểm chứng được. KHÔNG phải sản phẩm thị trường.

## Bài toán (đã chốt)
- **Target:** Top-K gợi ý VIDEO học tiếp theo. Question/concept chỉ là tín hiệu
  trong graph, KHÔNG làm target.
- **Positive:** lần đầu sinh viên xem một video (bỏ xem lại cho MVP). "Video" = `ccid`
  (một ccid có nhiều `video_id` V_xxx theo từng lần mở lớp).
- **Candidate pool:** video thuộc khóa đã đăng ký + liên quan (pool hẹp — ghi rõ).
- **Phạm vi thời gian:** chỉ học kỳ thu 2020 (08–10/2020, giờ Asia/Shanghai). Split global
  temporal 70/15/15 trong cửa sổ này. (Đổi từ xuân ngày 2026-11-08: xuân chỉ có 114 video CS.)
- **Quy mô (ETL thật):** 4.845 student · 4.098 video · 63.212 cạnh watched.
- **Đánh giá:** full ranking, temporal split, Recall@5/10/20, NDCG, HitRate;
  **5 seeds**, mean±std + bootstrap CI (841 warm user test, 689 val). **Chỉ chấm warm users** (có lịch sử TRƯỚC mốc của giai đoạn; test: train + val);
  báo cáo riêng số user cold-start bị loại.

## Graph Vòng 1 (chốt W02, 2026-11-07)
```
student ─watched→ video ─covers→ concept
   └─enrolled_in→ course ─contains→ video      (+ cạnh ngược)
```
- Lọc CS = HỢP (course có nhãn `计算机科学与技术`) ∪ (video có concept đuôi `_计算机科学与技术`).
- `question` chuyển xuống Vòng 2: `concept-problem.txt` chỉ phủ ~20K bài, log làm bài
  nối được concept 0,04% (mẫu).
- `course` lên Vòng 1: ánh xạ video→ccid phủ 100% video của khóa CS; cần cho baseline
  Course-order và candidate pool theo khóa đăng ký.
- Số liệu và lý do chi tiết: `data/data_dictionary.md`.

## Câu hỏi nghiên cứu
- **RQ1:** Thông tin dị thể (concept, course) có cải thiện Recall/NDCG so với
  graph chỉ student–video không?
- **RQ2:** R-GCN (mô hình hóa theo từng relation) có hơn GCN đồng nhất trên
  cùng dữ liệu không?
- **RQ3:** R-GCN có vượt baseline Course-order không, và ở nhóm sinh viên nào
  (ít/nhiều tương tác)?
- **RQ4 (thêm 2026-12-06, mở rộng):** Phân biệt *xem kỹ* với *xem lướt* (mức độ tương tác, năng lực xấp xỉ)
  có cải thiện gợi ý không? Thiết kế: mục "RQ4 — mức độ tương tác".

## Model lõi
Popularity · Content-based · Course-order · LightGCN · R-GCN · đối chứng
homogeneous (GCN trên cùng graph coi là đồng nhất — tách lợi ích heterogeneity).

## Chống leakage (sống còn)
1. Temporal split theo mốc thời gian toàn cục.
2. Tách message-passing edges vs supervision edges trong train.
3. test_split_leakage.py phải PASS.
4. Cạnh phụ có thời gian (`enrolled_in`, từ `user.json` enroll_time): chỉ giữ cạnh có
   enroll_time < mốc train. KHÔNG suy ra đăng ký từ lượt xem ở val/test.
5. Cạnh nội dung tĩnh (`covers`, `contains`) không có thời gian và không chứa hành vi sinh viên
   → giữ cho mọi video kể cả video chỉ có ở test (đây là thứ cho phép gợi ý item cold-start).
   Lọc concept theo degree (`max_concept_degree`) chỉ đếm số video chứa concept, KHÔNG dùng
   lượt xem → không leakage.

## Split thật (`src/graph/split.py`, 2026-11-10)
- Mốc toàn cục: t_train = 30/09/2020 08:40, t_val = 13/10/2020 22:27 (giờ Bắc Kinh).
  Cạnh đúng bằng mốc thuộc phần sau. watched: train 44.246 (message 30.972 · supervision 13.274,
  ngẫu nhiên seed 42) · val 9.483 · test 9.483.
- Graph lịch sử theo giai đoạn (cạnh ngược thêm SAU khi cắt):

  | Dự đoán | watched trong graph | enrolled_in | Warm user được chấm |
  |---|---|---|---|
  | train (loss) | train-message | < t_train | — |
  | val | toàn bộ train | < t_train | 689 / 1.439 |
  | test | train + val | < t_val | **841 / 1.455** (3.951 cạnh) |

- Test dùng train+val làm lịch sử: khi dự đoán sau t_val, dữ liệu trước t_val là quá khứ. Model
  KHÔNG train lại trên val; cạnh val chỉ là ngữ cảnh. Mọi model nhận cùng lịch sử.
- 52 user train có toàn bộ cạnh train rơi vào supervision → không có lịch sử trong train-graph.
- Kiểm chứng: 18 test pass; cố tình gây 3 loại leakage (cạnh ngược trước split, không cắt
  enrolled_in, nhãn train trong graph) → cả 3 bị `check_no_leakage` chặn.

## Khung đánh giá (`src/eval/evaluate.py`, 2026-11-11)
- Vòng đời chung: `fit(train-graph)` một lần → `prepare(graph lịch sử của giai đoạn)` →
  `score_batch(users)` [B, N]. Model KHÔNG biết pool; evaluate.py áp mask pool + loại video đã xem.
- Pool = mask (`src/graph/sampling.py`, POOL_REGISTRY): **global** (chính) · **enrolled_courses**
  (phụ — khóa đăng ký TRƯỚC mốc, từ graph lịch sử). Recall dùng mẫu số = toàn bộ ground truth
  (kể cả ngoài pool) → trần của pool hẹp hiện rõ (test 0,828).
- Hòa điểm → video index nhỏ trước (sort ổn định) → kết quả tái lập. CI 95% bootstrap theo user.
- Lưu metric từng user (`per_user_<phase>.parquet`: n_history, n_gt_cold_item, has_enrollment…)
  → bootstrap/paired test, RQ3 (nhóm user), cold-start không cần chạy lại model.
- Kiểm chứng: `tests/test_evaluate.py` — khớp `metrics.evaluate_all` tính tay, video đã xem không
  bao giờ được xếp, pool hẹp đúng, chia lô không đổi kết quả.

## Baseline đầu tiên (test, pool global, 841 warm user, seed 42)
| Model | Recall@10 [CI 95%] | NDCG@10 | HitRate@10 |
|---|---|---|---|
| Popularity | 0,0073 [0,0037–0,0116] | 0,0044 | 0,0214 |
| R-GCN (prototype, mặc định, 2026-11-13) | 0,0668 [0,0543–0,0811] | 0,0394 | 0,1629 |
| Course-order | **0,1992** [0,1745–0,2223] | 0,1444 | 0,3163 |

## R-GCN prototype (`src/models/rgcn.py`, `src/train/trainer.py`)
- `RGCNConv` (Schlichtkrull et al. 2018): W_r riêng cho 8 quan hệ (4 + 4 ngược) + W_0 self-loop,
  aggr mean, 2 lớp, h=64. Student = MỘT vector chung + message passing (aggregate, inductive).
- BPR trên 13.274 cạnh supervision, negative ngẫu nhiên (user chưa xem trong train), Adam,
  early stopping theo val R@10 (cùng evaluate_model). Test không vào fit().
- Đối chứng RQ2 có sẵn: `model.homogeneous: true` → 1 quan hệ, mọi thứ khác giữ nguyên.
- **Tái lập:** `train.deterministic: true` (CPU 1 luồng). Nhiều luồng làm cùng seed ra R@10 0,047
  vs 0,065 → kết quả rất nhạy → bắt buộc nhiều seed.
- Kết quả đầu: thua Course-order rõ. Giả thuyết: thiếu tín hiệu thứ tự / video gần nhất; negative dễ.
- **W05 bước 1 — hard negative cùng khóa** (`train.hard_neg_ratio`, `sampling.CourseNegativeSampler`):
  với xác suất r, negative = video cùng khóa với positive mà user chưa xem (chỉ dùng cạnh `contains`
  tĩnh → không leakage). r = 0,2 thắng mốc 3/3 seed (val R@10 0,0982±0,005 vs 0,0899±0,006); r = 0,5
  làm hại. **Chốt r = 0,2.** Cải thiện nhỏ → "negative dễ" chỉ là nguyên nhân phụ.
- **W05 bước 2 — cạnh thứ tự khóa** (`model.next_in_course`, `rgcn.course_sequence_edges`): +2 quan hệ
  video→video kế tiếp/liền trước (4.343 cạnh). Val 0,0965±0,0046 vs 0,0982±0,005 (thắng 1/3 seed)
  → **không giữ** (mặc định false, để lại cho ablation). Kết luận: thứ tự NỘI DUNG không phải chỗ thiếu;
  thứ còn thiếu nhiều khả năng là thứ tự THỜI GIAN của user (video xem gần nhất) — student aggregate
  là trung bình không trọng số theo thời gian.
- **W05 — student từ K video gần nhất** (`model.recent_k`, `rgcn.recent_k_mask`, chỉ lọc cạnh
  video→student): K=5 val 0,0820, K=10 val 0,0929 — thua mốc 3/3 seed → **không giữ** (mặc định null).
  Phân tích theo nhóm: R-GCN mốc tụt từ 0,150 (≤5 video lịch sử) xuống 0,013 (>20 video); recent_k
  nâng nhóm >20 lên 0,039 nhưng hạ nhóm ≤5 (đông nhất). Kết luận cho RQ3: R-GCN aggregate yếu nhất ở
  user nhiều lịch sử. Kết hợp lịch sử đầy đủ + gần đây = hướng mở rộng (ngoài phạm vi W05).
- **Tuning nhẹ (2026-11-14):** lr {0,001; 0,01} và dropout {0,1; 0,5}, mỗi giá trị 3 seed, chọn theo val —
  không giá trị nào thắng rõ (val 0,095–0,102, mốc 0,0982±0,005) → R-GCN không nhạy siêu tham số; khoảng
  cách với Course-order nằm ở cách biểu diễn.
- **weight_decay (2026-11-14, phát hiện nhờ LightGCN):** Adam weight_decay 1e-4 kéo mọi embedding về 0 mỗi
  bước → LightGCN (embedding ID) chỉ đạt val 0,052, wd 0 → 0,103. Tune cùng biến cho R-GCN (công bằng):
  0,098 → 0,102 (3/3 seed). **Chốt wd 0 cho MỌI GNN** (một quy trình train chung).
- **Cấu hình chốt (dùng cho mọi GNN và mọi đối chứng):** h64, 2 lớp, dropout 0,3, lr 0,005, weight_decay 0,
  hard_neg_ratio 0,2, trần 100 epoch + early stopping val R@10 (patience 10), deterministic.
## BẢNG L1 — KHÓA 2026-11-15 (5 seed, cấu hình chốt)
Sinh lại: `make -f tasks.mk report` → `artifacts/report_L1.md` (đầy đủ: 2 pool, val, nhóm user).
GNN: mean ± std qua seed {42, 1, 2, 3, 4}; baseline xác định chạy 1 lần. Test · pool global · 841 warm user.

| Model | R@5 | **R@10** | R@20 | NDCG@10 | HR@10 | R-GCN − model (paired, R@10) [CI 95%] |
|---|---|---|---|---|---|---|
| Popularity | 0,0036 | 0,0073 | 0,0139 | 0,0044 | 0,0214 | +0,063 [0,052–0,073] |
| Content-based | 0,0250 | 0,0466 | 0,1005 | 0,0327 | 0,1296 | +0,023 [0,011–0,036] |
| **Course-order** | **0,1224** | **0,1992** | **0,3143** | **0,1444** | **0,3163** | **−0,129 [−0,151; −0,107]** |
| LightGCN | 0,0262±0,0011 | 0,0557±0,0027 | 0,1242±0,0026 | 0,0349±0,0016 | 0,1263±0,0087 | +0,014 [0,006–0,023] |
| GCN homogeneous (RQ2) | 0,0168±0,0042 | 0,0324±0,0052 | 0,0625±0,0098 | 0,0214±0,0028 | 0,0823±0,0104 | +0,037 [0,029–0,046] |
| R-GCN chỉ student–video (RQ1) | 0,0187±0,0053 | 0,0388±0,0088 | 0,0730±0,0137 | 0,0242±0,0057 | 0,0918±0,0166 | +0,031 [0,024–0,039] |
| **R-GCN** | 0,0347±0,0040 | **0,0698±0,0105** | 0,1379±0,0063 | 0,0442±0,0047 | 0,1555±0,0205 | — |

Pool `enrolled_courses` (phụ, trần 0,828): R-GCN 0,068 · chỉ S–V 0,064 · LightGCN 0,061 · homogeneous 0,054 ·
Content-based 0,068 · Course-order 0,171 → trong pool hẹp các GNN sát nhau (pool đã mang sẵn thông tin khóa).
Val (pool global): R-GCN 0,1038±0,004 ≈ LightGCN 0,1029±0,003 · chỉ S–V 0,059 · homogeneous 0,053 · Course-order 0,216.

- **RQ1 (5 seed):** concept + course CÓ ÍCH — R-GCN 0,070 vs chỉ S–V 0,039, paired +0,031 [0,024–0,039], cả val
  lẫn test (phần do nội dung quan hệ: xem "Đồ thị xáo trộn" — mới là xu hướng). Có ích cả ở user không dính cold-item (0,072 vs 0,041). Lưu ý: hard negative vẫn dùng `contains`
  khi train (giữ quy trình train) → chỉ ĐẦU VÀO model khác.
- **RQ2 (5 seed):** tách quan hệ CÓ ÍCH — R-GCN 0,070 vs homogeneous 0,032, paired +0,037 [0,029–0,046].
  Giả thuyết cơ chế: mean gộp chung khiến ~17 concept/video lấn át tín hiệu người xem.
- **RQ1 + RQ2:** homogeneous trên graph đầy đủ (0,032) ≤ chỉ S–V (0,039) → thêm concept/course mà gộp chung quan
  hệ thì không được gì; thông tin dị thể chỉ có ích khi mô hình hóa theo từng quan hệ.
- **RQ3 (5 seed): R-GCN THUA Course-order rõ** ở mọi nhóm (test 0,070 vs 0,199; Course-order hơn ở 256 user,
  R-GCN hơn ở 124). Chi tiết theo nhóm + giải thích: phân tích W05 #10.
- **LightGCN:** val ngang R-GCN (0,103 vs 0,104), test R-GCN hơn nhỏ nhưng có ý nghĩa (+0,014 [0,006–0,023]).

## Phân tích W05 #10 (2026-11-15) — `make -f tasks.mk analysis` → `artifacts/analysis_W05.md`
Nạp model.pt 5 seed, chấm lại test (Recall@10 tính lại khớp metrics.json). Số dưới là tỉ lệ CẠNH GT lọt top-10.

**A. Vì sao Course-order thắng (RQ3).** Xếp GT theo vị trí so với video user xem gần nhất (chapter_rank, khóa chung):

| Vị trí GT | % cạnh GT | Course-order | R-GCN | LightGCN |
|---|---|---|---|---|
| kế tiếp (+1) | 2,3% | 1,00 | 0,21 | 0,19 |
| gần phía trước (+2..+5) | 6,5% | 0,95 | 0,20 | 0,20 |
| xa phía trước (>+5) | 62,5% | 0,09 | 0,04 | 0,02 |
| phía sau / trùng (≤0) | 6,2% | **0,00** | **0,11** | **0,13** |
| khác khóa | 22,6% | 0,00 | 0,01 | 0,01 |

- 71,3% GT nằm CÙNG KHÓA và PHÍA TRƯỚC video gần nhất (77,4% cùng khóa, gồm cả phía sau) → sinh viên học theo thứ tự khóa; top-10 của Course-order
  = "10 video kế tiếp" → gần như trúng trọn GT trong +1..+10. Đây là cấu trúc bài toán, không phải lỗi của GNN.
- R-GCN chỉ trúng ~20% GT kề bên dù có cạnh course: nó biết video nào CÙNG KHÓA nhưng không biết user ĐANG Ở ĐÂU
  trong khóa (student = trung bình lịch sử; next_in_course + recent_k đã thử, không bù được).
- **Bổ trợ:** GT "phía sau / quay lại" (6%) Course-order = 0, GNN 0,11–0,13 → hai cách tiếp cận bổ sung cho nhau
  (gợi ý hướng lai: Course-order + GNN — ngoài phạm vi L1).
- 22,6% GT ở khóa khác → mọi model ≈ 0: chuyển khóa gần như không đoán được từ dữ liệu này.

**B–C. Video mới.** GT là video chỉ xuất hiện ở val (98) hoặc chưa ai xem (94): mọi GNN ≈ 0 trong top-10, Course-order
0,28. Nhưng thứ hạng median của video cold: R-GCN **384** · LightGCN 2.246 · chỉ S–V 2.878 (/4.098) → concept/course
đưa video mới lên top ~10% (RQ1 có cơ chế thật) nhưng chưa đủ vào top-10.

**D. Độ vững.** R-GCN thắng chỉ S–V và homogeneous ở **5/5 seed, cả val lẫn test** (paired CI không chứa 0) →
RQ1, RQ2 vững. R-GCN vs LightGCN: val +0,001 [−0,010; 0,012] (3/5 seed) — **không khác biệt**; test +0,014 (5/5).

**E. Vì sao R-GCN hơn LightGCN chỉ ở test** (giả thuyết B "video mới" bị BÁC — cả hai đều 0 ở đó):

| Số cạnh MỚI (xem sau mốc train) trong lịch sử test | user | R-GCN | LightGCN |
|---|---|---|---|
| 0 | 222 | 0,045 | 0,047 |
| 1–3 | 280 | 0,098 | 0,087 |
| >3 | 339 | **0,063** | **0,036** |

→ Ngang nhau khi không có lịch sử mới; R-GCN hơn khi user có lịch sử mới. Student của R-GCN là HÀM của lịch sử
(inductive) nên cập nhật ngay; LightGCN giữ embedding ID học từ train. Val không có lịch sử mới (lịch sử val = train)
→ giải thích vì sao hai model ngang nhau trên val. Lợi thế của R-GCN ở đây đến từ thiết kế student aggregate,
không phải từ heterogeneity.

## Trả lời RQ (L1, 2026-11-15)
- **RQ1 — CÓ.** Concept + course tăng R@10 từ 0,039 lên 0,070 (5/5 seed, val + test). Cơ chế: video mới được xếp cao hơn
  rõ (median 384 vs 2.878) và GT đã có người xem cũng trúng nhiều hơn.
  *Bổ sung 2026-12-10 (đối chứng đồ thị xáo trộn):* phần lợi ích do **nội dung** quan hệ (video nào thuộc concept/khóa
  nào), tách khỏi "có thêm cạnh", mới là xu hướng — CI > 0 val 5/5, test 3/5, chưa đạt tiêu chí. Diễn đạt RQ1 là "thêm
  quan hệ concept/khóa giúp R-GCN".
- **RQ2 — CÓ.** Tách quan hệ: 0,070 vs 0,032 (5/5 seed, val + test); gộp chung còn kém graph chỉ S–V.
- **RQ3 — KHÔNG.** R-GCN thua Course-order ở mọi nhóm (0,070 vs 0,199). Lý do: 71,3% video học tiếp theo nằm phía trước
  trong cùng khóa — tín hiệu "vị trí hiện tại trong khóa" mà Course-order dùng trực tiếp, còn R-GCN (student = trung
  bình lịch sử) không biểu diễn được. R-GCN chỉ hơn ở GT "quay lại" (0,11 vs 0) và xếp video mới tốt hơn GNN khác.

## Xử lý nhiễu concept
Kiểm tay 50 cặp concept–video (AI chấm): Sai 34%, chủ yếu từ chung chung gắn với rất nhiều
video. Bỏ concept có > 100 video (0,5% concept, 40% cạnh covers) → Sai còn 15%. Ngưỡng chọn
trên chính mẫu đó → kiểm bằng ablation (không lọc / 100 / bỏ covers). Chi tiết: `data_dictionary.md`.

## Explainability (hai mức) — thiết kế CHỐT 2026-11-15 (W06 task 1, trước khi có số)
Tham số: `configs/model_rgcn.yaml → explain`. Code: `src/eval/explain.py`.

- **Đối tượng:** top-5 gợi ý (pool global, loại video đã xem) của R-GCN `rgcn_wd0_s42` cho 100 warm user test
  chọn ngẫu nhiên (seed 42). 5 seed ở task 5.
- **Graph giải thích = graph lịch sử của giai đoạn đang chấm** (test: train + val) — đúng graph model dùng để
  ra gợi ý (stub ghi "train graph" → sửa: giải thích trên train graph là giải thích thứ model không nhìn thấy).
  Chỉ chứa quá khứ → không leakage.
- **Loại đường (độ dài ≤ 3):**

  | Mã | Đường | Câu giải thích |
  |---|---|---|
  | P1 | student –watched→ v′ –covers→ c ←covers– v | "Bạn đã xem v′, cùng concept c" |
  | P2 | student –watched→ v′ ←contains– k –contains→ v | "Cùng khóa k với v′ bạn đã xem" |
  | P3 | student –enrolled_in→ k –contains→ v | "Thuộc khóa k bạn đã đăng ký" |
  | P4 | student –watched→ v′ ←watched– s′ –watched→ v | "Người xem v′ cũng xem video này" |

  P1–P3 dị thể, P4 chỉ hành vi → so fidelity hai nhóm = thêm góc nhìn cho RQ1.
- **Correctness:** mọi cạnh của đường có thật trong graph lịch sử (kiểm bằng code + test). Báo cáo tỉ lệ gợi ý
  có ≥ 1 đường mỗi loại.
- **Fidelity (deletion test):** xóa TOÀN BỘ cạnh của đường, mỗi cạnh XÓA CẢ HAI CHIỀU (xuôi + rev_*; chỉ xóa
  một chiều → tin vẫn đi qua chiều kia → fidelity bị đánh giá thấp sai), chạy lại encoder, đo:
  Δscore = điểm trước − sau · Δrank (thứ hạng của v tụt bao nhiêu) · tỉ lệ v rơi khỏi top-5.
  Chạy lại trên đồ thị con 2 bước quanh {student, v} — PHẢI cho điểm trùng chạy toàn graph (test chứng minh).
- **Đối chứng (cục bộ, khó):** xóa cùng số cạnh, cùng loại quan hệ, lấy ngẫu nhiên trong vùng 2 bước của student
  ∪ v (trừ cạnh của chính đường), 10 lần/đường. Đối chứng toàn graph bị loại: cạnh gần như luôn ngoài vùng ảnh
  hưởng → thắng giả.
- **Chọn đường để thử:** 3 đường NGẪU NHIÊN mỗi loại / gợi ý (không chọn đường "đẹp" trước → tránh thiên lệch);
  task 4 mới xếp hạng đường theo Δscore đã đo.
- **Tiêu chí "faithful" (chốt trước):** một đường faithful nếu Δscore > phân vị 90% Δscore của 10 đối chứng.
  Báo cáo: % đường faithful theo loại (kỳ vọng ngẫu nhiên = 10%), median (Δscore đường − TB Δscore đối chứng)
  + bootstrap CI. Chỉ gọi giải thích là "faithful" khi % faithful > 10% có ý nghĩa thống kê.
- **Sanity (task 6):** lặp lại với model CHƯA train — nếu % faithful tương đương model đã train → phương pháp
  không phân biệt được, không dùng làm bằng chứng (Adebayo et al., NeurIPS 2018).
- **Dự đoán trước (để không "hợp lý hóa" sau):** student aggregate = trung bình lịch sử → xóa MỘT đường có thể
  chỉ đổi điểm ít; nếu % faithful thấp, kết luận là "giải thích một đường có fidelity thấp với model aggregate",
  không đổi tiêu chí.
- **Thay đổi sau smoke-test 10 gợi ý (task 3, 2026-11-15, TRƯỚC khi chạy mẫu đầy đủ):**
  1. *Sửa lỗi vùng đối chứng:* "vùng 2 bước" ban đầu lấy mọi cạnh có hai đầu trong vùng (`k_hop_subgraph`) — gồm cả
     cạnh chỉ nối node ở bước 2, KHÔNG ảnh hưởng điểm của 2 lớp R-GCN → đối chứng quá dễ. Sửa: vùng = ĐỒ THỊ TÍNH
     TOÁN (cạnh có đích ∈ {s, v} ∪ hàng xóm 1 bước); test chứng minh xóa cạnh ngoài vùng không đổi điểm.
  2. *Thêm đối chứng CHẶT (khớp vị trí), sinh viên chọn:* đối chứng chính vẫn nhặt phần lớn cạnh của NGƯỜI KHÁC
     (ảnh hưởng ~0 do mean), trong khi đường luôn có cạnh chạm thẳng student/video → đường có thể thắng chỉ vì VỊ
     TRÍ. Đối chứng chặt: cạnh chạm student ← cạnh cùng loại khác của chính student; chạm video ← của chính video;
     cạnh giữa ← như đối chứng chính. Đối chứng CHÍNH (chốt trước) giữ làm kết quả chính; đối chứng chặt báo cáo
     song song. Không đủ cạnh ứng viên → bỏ (không xóa ít cạnh hơn đường).
- **Kết quả correctness (task 2, 2026-11-15, `make -f tasks.mk explain`):** 500 gợi ý (100 user × top-5) của
  `rgcn_wd0_s42`. 4.213 đường được chọn thử (≤ 3/loại) → `verify_path` sai **0** (kiểm độc lập trên edge_index,
  cả hai chiều, nối liền, đúng điểm đầu/cuối). Gợi ý có ≥ 1 đường: **95,8%** · P1 concept 74,4% · P2 cùng khóa
  94,4% · P3 đăng ký 83,8% · P4 cộng tác 93,0%. Số đường / gợi ý (median): P1 3 · P2 14 · P3 1 · P4 52 → P4 và
  P2 rất nhiều → chọn ngẫu nhiên 3 đường là cần thiết. 21 gợi ý (4,2%) không có đường ≤ 3 bước nào → model
  gợi ý qua tín hiệu xa hơn (embedding học được); giải thích bằng đường KHÔNG phủ được các gợi ý này.

### Kết quả fidelity + sanity check (W06 task 3 + 6, 2026-11-21)
`make -f tasks.mk explain` (+ `--untrained --no-rank --tag _untrained`, + `--compare`) → `artifacts/explain_W06*.md`.
500 gợi ý · 4.213 đường · 10 đối chứng chính + 10 đối chứng chặt mỗi đường · R-GCN `rgcn_wd0_s42`.

| % faithful (Δscore > phân vị 90% đối chứng) | Đã train | **Chưa train** (sanity) | Chênh [CI 95%, bootstrap theo gợi ý] |
|---|---|---|---|
| Đối chứng CHÍNH — tất cả | 63,3% | **42,6%** | **+20,6 điểm %** [18,1–23,2] |
| · P1 concept / P2 cùng khóa | 61,9% / 56,9% | 45,8% / 34,9% | +16,1 / +22,0 |
| · P3 đăng ký / P4 cộng tác | 70,9% / 67,4% | 47,7% / 46,0% | +23,3 / +21,4 |
| Đối chứng CHẶT (khớp vị trí) — tất cả | 33,6% | **27,1%** | **+6,5 điểm %** [4,2–8,8] |

Xóa MỘT đường → gợi ý rơi khỏi top-5 ở 31% trường hợp (median Δrank 0).

**Đọc kết quả (đúng tiêu chí đã chốt trước + sanity check cũng đã chốt trước):**
1. Theo tiêu chí chốt trước, % faithful 63% ≫ 10% (p ≈ 0) → "đạt". NHƯNG sanity check cho thấy **mức 10% là
   ngưỡng so sánh SAI**: model CHƯA train đã đạt 43% — vì đối chứng cục bộ gần như không đổi điểm (mean trên nhiều
   hàng xóm), nên bất kỳ đường nào chạm thẳng student/video cũng "thắng" nhờ VỊ TRÍ/cấu trúc graph.
2. Phần thật sự đến từ điều model ĐÃ HỌC = chênh với model chưa train: **+20,6 điểm %** (đối chứng chính), CI không
   chứa 0 → giải thích có phản ánh cơ chế học được, có ý nghĩa thống kê, ở MỌI loại đường.
3. Với đối chứng chặt (loại bỏ lợi thế vị trí), chênh chỉ còn **+6,5 điểm %** — có ý nghĩa nhưng NHỎ.
4. **Kết luận trung thực:** giải thích bằng một đường có **fidelity một phần (partial fidelity)**: vượt model ngẫu
   nhiên có ý nghĩa, nhưng phần lớn hiệu ứng xóa cạnh đến từ cấu trúc graph và vị trí cạnh, không phải từ lập luận
   riêng của model. KHÔNG gọi là "faithful" không điều kiện. Khớp dự đoán trước: student aggregate = trung bình
   lịch sử → một đường chỉ là một phần nhỏ của lý do.
5. P3 (khóa đã đăng ký) có % faithful cao nhất ở cả hai đối chứng → ứng viên tốt nhất cho câu giải thích ở demo.

### Đường giải thích tốt nhất + câu giải thích (W06 task 4, 2026-11-21) — `explain.py --best`
→ `artifacts/explain_examples_W06.md` (bảng + 20 ví dụ). Mỗi gợi ý: đường có Δscore ĐO ĐƯỢC lớn nhất (≤ 12 đường).

| Đường tốt nhất | % faithful (chính) | % faithful (chặt) | Loại được chọn nhiều nhất |
|---|---|---|---|
| Đã train | 95,0% | 88,6% | P3 đăng ký 45% · P2 cùng khóa 37% · P4 10% · P1 8% |
| Chưa train (mốc chọn lọc) | 88,5% | 78,8% | P3 37% · P2 33% · P1 16% · P4 14% |
| **Chênh (ghép cặp theo gợi ý)** | **+6,5** [3,8–9,4] | +5,5 [−0,4; 11,5] (253 cặp) | |

- **Thiên lệch chọn lọc rất lớn:** chọn đường có Δ lớn nhất rồi kiểm faithful trên cùng dữ liệu → model CHƯA train cũng
  đạt 89%. Con số 95% một mình KHÔNG có nghĩa; chỉ phần chênh +6,5 điểm % (CI không chứa 0, đối chứng chính) là bằng
  chứng. Với đối chứng chặt, chênh +5,5 nhưng CI chứa 0 → chưa đủ bằng chứng.
- **Δscore ≠ Δrank:** 40,5% đường tốt nhất làm điểm GIẢM nhưng thứ hạng KHÔNG tụt (vd xóa cạnh đăng ký khóa: mọi video
  trong khóa cùng giảm, video khác giảm nhiều hơn → hạng của v còn tăng). → Đường P2/P3 giải thích "vì sao KHÓA này",
  không giải thích "vì sao VIDEO này trong khóa". Câu giải thích phải nói đúng phạm vi đó ở demo.
- Câu giải thích (mẫu tiếng Việt, tên gốc tiếng Trung — dịch ở W07) kèm bằng chứng: Δscore, số đối chứng bị vượt
  (chính/chặt), thứ hạng trước → sau; gắn "⚠ độ tin cậy thấp" khi không vượt phân vị 90% của cả hai đối chứng.
  4,2% gợi ý không có đường → ghi rõ "không giải thích được bằng đường".
- Quan sát định tính: có ví dụ concept chung chung (vd video "导学" — giới thiệu — được nối qua concept «基类对象»)
  → nhiễu concept (15% sai sau lọc) vẫn lộ ra trong câu giải thích.
- Lỗi phát hiện khi chạy đầy đủ (đã sửa, không đổi số đo): `binom_sf` tràn số với n ≈ 4.000 → tính trong không gian
  log; chữ ký cấu hình của file cũ thiếu khóa `untrained` → coi là False. Dữ liệu đo được lưu trước bước tổng hợp.

### Độ vững qua seed (W06 task 5, 2026-11-24) — ĐẠT tiêu chí chốt trước
R-GCN seed 1–4, 50 user × top-5 (tập con của 100 user seed 42), bỏ Δrank. Lệnh: xem `tasks.mk` (`RUN=`, `TAG=`);
bảng: `explain.py --seeds` → `artifacts/explain_W06_seeds.md` (seed 42 cắt về CÙNG 50 user). Chỉ model đổi giữa các
seed: mẫu user + RNG chọn đường + đối chứng theo `explain.seed`; model chưa train khởi tạo bằng seed train của run.

**Tiêu chí đọc (chốt 2026-11-22, TRƯỚC khi có số):**
- "Partial fidelity" **vững** nếu chênh (đối chứng CHÍNH) > 0 với CI không chứa 0 ở **≥ 4/5 seed**; nếu < 4/5 → ghi
  kết luận chỉ đúng cho seed 42.
- Đối chứng CHẶT và đường tốt nhất: báo cáo số seed có CI > 0, KHÔNG đổi kết luận chính (mẫu 50 user nhỏ → CI rộng).
- Báo cáo mean ± std qua 5 seed như bảng L1; không bỏ seed nào.

**Kết quả** (`artifacts/explain_W06_seeds.md`; 250 gợi ý × 5 seed, 10.562 đường):

| % faithful | Đã train | Chưa train | **Chênh (mean ± std)** | Seed có CI > 0 |
|---|---|---|---|---|
| Đối chứng CHÍNH | 62,4 ± 1,4 | 42,8 ± 2,6 | **+19,7 ± 2,3** (min +16,4 · max +22,0) | **5/5** |
| Đối chứng CHẶT | 32,2 ± 2,4 | 24,2 ± 1,3 | **+8,0 ± 1,7** (min +5,0 · max +9,1) | **5/5** |
| Đường tốt nhất (chính) | — | — | +5,2 ± 2,9 (min +2,8 · max +9,9) | 3/5 |

- **Partial fidelity VỮNG qua seed:** chênh đối chứng chính dương có ý nghĩa ở cả 5 seed (tiêu chí ≥ 4/5 → ĐẠT); đối chứng
  chặt cũng 5/5 → kết luận không phải đặc thù của seed 42. Seed 42 trên 50 user (+21,0 / +8,5) khớp kết quả 100 user
  (+20,6 / +6,5) → mẫu 50 user đủ đại diện.
- Đường tốt nhất: chênh luôn dương nhưng CI chứa 0 ở seed 3, 4 → bằng chứng "chọn đường Δ lớn nhất có thêm giá trị" là
  YẾU (đúng như dự kiến với 250 gợi ý/seed). Không đổi kết luận chính.

### Tổng kết Explainability (L2) — đoạn cho báo cáo
Hệ thống giải thích mỗi gợi ý bằng một **đường có thật trong graph lịch sử** nối sinh viên với video được gợi ý
(qua concept chung, khóa chung, khóa đã đăng ký, hoặc người học tương tự). Hai câu hỏi được tách riêng và đo riêng:

1. **Đúng (correctness) — ĐẠT trọn:** 100% đường được kiểm độc lập trên graph (0/4.213 sai); 95,8% gợi ý có ít nhất
   một đường ≤ 3 bước. 4,2% còn lại được ghi rõ là "không giải thích được bằng đường".
2. **Trung thành với model (fidelity) — ĐẠT MỘT PHẦN:** xóa đường khỏi graph làm điểm giảm nhiều hơn xóa cạnh ngẫu nhiên
   cùng loại ở 63% đường. Nhưng một model CHƯA train cũng đạt 43% trên cùng đường — phần lớn hiệu ứng đến từ cấu trúc
   graph (đường chạm thẳng sinh viên/video), không từ điều model học. Phần thực sự do model học được là +20,6 điểm %
   (CI 95% [18,1–23,2]); với đối chứng khớp vị trí chỉ còn +6,5 [4,2–8,8]. Đường giải thích tốt nhất mỗi gợi ý vượt
   mốc chọn lọc +6,5 điểm % [3,8–9,4]. **Vững qua 5 seed model:** +19,7 ± 2,3 (chính) và +8,0 ± 1,7 (chặt), CI > 0 ở
   5/5 seed; riêng lợi ích của "đường tốt nhất" chỉ có ý nghĩa ở 3/5 seed.

**Kết luận:** giải thích bằng đường của R-GCN là **đúng** và **có fidelity một phần** — tốt hơn ngẫu nhiên có ý nghĩa
thống kê, nhưng một đường chỉ là một phần nhỏ của lý do (student = trung bình lịch sử, đúng như dự đoán trước). Đường
qua khóa học (P2/P3) giải thích tốt "vì sao khóa này" hơn "vì sao video này". Bài học phương pháp: **nếu không có
sanity check với model chưa train, kết quả 63% (và 95% cho đường tốt nhất) sẽ bị báo cáo quá mức** — ngưỡng ngẫu nhiên
10% chốt trước là ngưỡng so sánh sai.

## W09 — Ablation quan hệ: thiết kế CHỐT 2026-11-27 (TRƯỚC khi có số)

**Câu hỏi:** RQ1 đã cho thấy gộp các quan hệ dị thể có ích (R-GCN 0,0698 vs chỉ S–V 0,0388, test R@10). W09 hỏi sâu
hơn: **mỗi quan hệ đóng góp RIÊNG bao nhiêu, và cứu nhóm nào?**

**Điều chỉnh phạm vi so với checklist:** prerequisite KHÔNG có trong graph (Vòng 2, `round2.enabled: false`; nhãn thủ
công chỉ 0,31% / 475 cạnh) → bỏ "ablation prerequisite" và "prerequisite thủ công vs dự đoán" khỏi W09, ghi vào hướng
mở rộng (Vòng 2).

**A. Leave-one-out (bỏ từng quan hệ, train LẠI từ đầu):**

| Cấu hình | `model.relations` | Thư mục artifacts | Giả thuyết (ghi trước) |
|---|---|---|---|
| Đầy đủ (có sẵn) | null (cả 4) | `rgcn_wd0_s{seed}` | mốc |
| Bỏ `covers` | [watched, enrolled_in, contains] | `rgcn_nocovers_wd0_s{seed}` | giảm ít tổng thể, giảm MẠNH ở video cold (video mới chỉ nối graph qua concept/khóa) |
| Bỏ `enrolled_in` | [watched, covers, contains] | `rgcn_noenroll_wd0_s{seed}` | giảm, rõ hơn ở sinh viên lịch sử ngắn |
| Bỏ `contains` | [watched, covers, enrolled_in] | `rgcn_nocontains_wd0_s{seed}` | giảm MẠNH NHẤT (77% GT cùng khóa; không contains thì enrolled_in cũng mất đường tới video) |
| Chỉ S–V (có sẵn, W05) | [watched] | `rgcn_sv_wd0_s{seed}` | 0,0388 — bỏ cả ba |

`watched` KHÔNG bỏ (quan hệ đích — mất toàn bộ tín hiệu cá nhân hóa). Bỏ một quan hệ = bỏ CẢ chiều ngược (`relations`
tự giữ/bỏ `rev_*`). Mọi thứ khác GIỐNG HỆT bảng L1: split, pool global, khung đánh giá, cấu hình chốt (h64, 2 lớp,
dropout 0,3, lr 0,005, wd 0, hard_neg 0,2, trần 100 epoch, early stopping val R@10), 5 seed {42, 1, 2, 3, 4},
deterministic CPU 1 luồng. Không tune riêng từng biến thể (đổi MỘT biến).

**Tiêu chí (chốt trước):**
- "Quan hệ X có đóng góp riêng" ⇔ bỏ X làm R@10 GIẢM với paired bootstrap theo user (2.000 lần) CI 95% không chứa 0 ở
  **≥ 4/5 seed, trên CẢ val lẫn test**. Không đạt → "không thấy đóng góp riêng" (KHÔNG nói "vô ích": có thể bị quan hệ
  khác gánh thay).
- Báo cáo mean ± std qua 5 seed (R@10, NDCG@10), không bỏ seed nào.
- **Trùng lặp thông tin:** so tổng mức giảm của 3 lần bỏ-một với mức giảm khi bỏ cả ba (đầy đủ → chỉ S–V). Tổng < mức
  giảm chung ⇒ các quan hệ mang thông tin trùng nhau (gánh thay nhau) — báo cáo, không coi là lỗi.
- Phân tích theo nhóm (việc 4, sau): video cold / sinh viên lịch sử ngắn–dài / GT cùng khóa vs khác khóa — mô tả, không
  dùng để đổi kết luận chính.

**B. Lọc concept (sau A):** `graph.max_concept_degree` null (không lọc) vs 100 (hiện tại); "bỏ hẳn covers" = A. Cần
graph + split RIÊNG (thư mục khác, KHÔNG ghi đè graph chính); kiểm split watched/enrolled TRÙNG bản gốc (chỉ covers đổi).
Cùng tiêu chí như A.

**Giới hạn:** leave-one-out đo đóng góp RIÊNG khi các quan hệ khác còn; cấu hình tune cho model đầy đủ (biến thể có thể
thiệt nhẹ); một học kỳ, subset CS.

### Kết quả ablation (2026-11-27) — `python src/eval/report.py --ablation` → `artifacts/report_W09_ablation.md`
20 run mới (3 bỏ-một × 5 seed + không lọc concept × 5 seed), ~2,5 phút/run CPU, cùng cấu hình chốt.

| Cấu hình | test R@10 | val R@10 | Δ test | Seed CI > 0 (val / test) | Kết luận theo tiêu chí |
|---|---|---|---|---|---|
| R-GCN đầy đủ | 0,0698 ± 0,0105 | 0,1038 ± 0,0037 | — | — | mốc |
| Bỏ `covers` | 0,0614 ± 0,0037 | 0,1016 ± 0,0079 | −0,0084 | 0/5 · 2/5 | không thấy khác biệt ổn định |
| Bỏ `enrolled_in` | 0,0656 ± 0,0052 | 0,0915 ± 0,0048 | −0,0042 | 2/5 · 1/5 | không thấy khác biệt ổn định |
| **Bỏ `contains`** | **0,0438 ± 0,0060** | **0,0787 ± 0,0044** | **−0,0260** | **5/5 · 4/5** | **CÓ đóng góp riêng** |
| Chỉ S–V (bỏ cả ba) | 0,0388 ± 0,0088 | 0,0594 ± 0,0087 | −0,0310 | 5/5 · 5/5 | đầy đủ hơn có ý nghĩa |
| Không lọc concept | 0,0683 ± 0,0056 | 0,1058 ± 0,0036 | −0,0015 | 0/5 · 1/5 | không thấy khác biệt ổn định |

**Đọc kết quả:**
1. **Cấu trúc khóa học (`contains`) là quan hệ duy nhất có đóng góp riêng đạt tiêu chí** — khớp giả thuyết ghi trước và
   phát hiện W05 (77% GT cùng khóa). `covers`, `enrolled_in`: xu hướng giảm khi bỏ nhưng KHÔNG vượt nhiễu giữa seed →
   "không thấy đóng góp riêng", KHÔNG nói "vô ích".
2. **Giả thuyết ghi trước SAI (báo cáo thẳng):** "bỏ `covers` giảm mạnh ở video cold" — nhóm GT có video chưa ai xem
   (50 user): bỏ covers 0,0369 vs đầy đủ 0,0371 (không đổi); thứ cứu video cold là `contains` (bỏ → 0,0120). Nhóm nhỏ.
3. `enrolled_in` (giả thuyết: giúp lịch sử ngắn): nhóm 1–5 video 0,0893 vs 0,0972 — xu hướng đúng chiều nhưng yếu;
   nhóm 6–10 ngược chiều. Không đủ bằng chứng.
4. `contains` đặc biệt quan trọng với sinh viên **không có khóa đăng ký** (94 user): 0,1068 → 0,0282.
5. **Lọc concept degree > 100 không đổi độ chính xác** (−0,0015, 1/5 seed) → lý do giữ bộ lọc là **chất lượng giải
   thích** (concept sai 34% → 15%, W02), không phải R@10.
6. **Tương tác:** tổng giảm 3 lần bỏ-một (0,0386) > giảm khi bỏ cả ba (0,0310) → gợi ý BỔ TRỢ (vd `enrolled_in` chỉ
   tới video qua `contains`), nhưng chênh 0,0075 < std model đầy đủ (0,0105) → không kết luận chắc.
7. Std của model đầy đủ (0,0105 test) lớn hơn mọi biến thể — seed 42 cao bất thường (0,0817); cả 5 seed đều được giữ.

### Phân tích lỗi + cold-start theo ablation (W09 việc 4, 2026-11-27) — `python src/eval/analysis.py --ablation`
→ `artifacts/analysis_W09.md`. MÔ TẢ (không đổi kết luận theo tiêu chí). Mức CẠNH GT (3.951 cạnh, 841 warm user);
R@10 tính lại khớp metrics.json mọi run; biến thể "không lọc concept" chấm trên graph CỦA NÓ (GT/user trùng split chính).

1. **Cơ chế cold-start = cấu trúc khóa học.** 81% cạnh GT là video cold nối được tới lịch sử qua "cùng khóa với video
   đã xem" (`contains`), chỉ 45% qua concept chung (`covers` đã lọc; 80% nếu không lọc). Thứ hạng median của GT cold:
   đầy đủ 384 · bỏ covers 256 · bỏ enrolled 360 · **bỏ contains 1.764** · chỉ S–V 2.878 → mất `contains` là mất đường
   tới video cold. Bỏ `covers` còn làm hạng cold TỐT hơn (top-100: 18% vs 11%) nhưng top-10 kém hơn (0,4% vs 1,5%) —
   tín hiệu lẫn lộn trên 94 cạnh → không kết luận.
2. **Giả thuyết từ ca `U_100203` SAI (báo cáo thẳng).** Ca này (6 video, mỗi video 1–2 người xem, gợi ý lạc đề, không có
   đường) nằm NGOÀI tập đánh giá (không có GT test). Kiểm trên 841 warm user, chia tứ phân vị theo "TB số người xem
   các video trong lịch sử": R-GCN đầy đủ ở nhóm hiếm nhất (Q1) = **0,080 — CAO NHẤT** trong 4 nhóm. Nhưng chỉ S–V tụt
   còn 0,010 ở Q1 (0,065 ở Q4), bỏ contains 0,032 → **quan hệ dị thể (nhất là khóa học) cứu sinh viên có lịch sử hiếm**,
   nơi tín hiệu cộng tác (watched) gần như không có. Bổ sung bằng chứng cho RQ1.
3. **R-GCN vs Course-order bổ sung nhau ÍT** (2×2 mức cạnh, trúng ở đa số seed): cả hai trúng 79 · chỉ Course-order 472
   · chỉ R-GCN 49 · cả hai trượt 3.351. Hợp hai model = 0,152 vs Course-order 0,139 → trần lợi ích của gợi ý LAI (mức
   cạnh) chỉ ~+1,3 điểm %. Phần riêng của R-GCN nằm ở GT **phía sau trong khóa** (quay lại: 0,105 vs 0) — nơi
   Course-order không bao giờ trúng. Hệ quả cho L3: lai "Course-order + R-GCN" lợi ích nhỏ; muốn vượt Course-order
   phải dự đoán được GT xa phía trước (+>5, 62% GT: Course-order 0,088, R-GCN 0,035).
4. GT là video chỉ xuất hiện ở val (98 cạnh): R-GCN mọi biến thể ≈ 0, Course-order 0,28 — video mới xuất hiện sau mốc
   train gần như không được R-GCN xếp lên dù đã có cạnh trong graph lịch sử test.

### Kiểm định cuối có hiệu chỉnh so sánh bội (W09 việc 5, 2026-11-27) — `python src/eval/report.py --final`
→ `artifacts/report_final.md`. Họ 10 so sánh chính (R-GCN đầy đủ − model: 6 của L1/RQ + 4 ablation). Metric từng user
TB qua seed, paired bootstrap theo user (2.000 lần), p hai phía, **hiệu chỉnh Holm** riêng val / test. "Vững" = p Holm
< 0,05 ở CẢ val lẫn test, cùng dấu. (p thô chạm độ phân giải 1/2.000 → p Holm ghi "≤", là cận trên.)

| So sánh | val Δ (p Holm) | test Δ (p Holm) | Seed R-GCN hơn (val / test) | Kết luận |
|---|---|---|---|---|
| RQ1: − chỉ S–V | +0,044 (≤ 0,005) | +0,031 (≤ 0,005) | 5/5 · 5/5 | **R-GCN HƠN** |
| RQ2: − GCN homogeneous | +0,051 (≤ 0,005) | +0,037 (≤ 0,005) | 5/5 · 5/5 | **R-GCN HƠN** |
| RQ3: − Course-order | −0,112 (≤ 0,005) | −0,129 (≤ 0,005) | 0/5 · 0/5 | **R-GCN KÉM** |
| − LightGCN | +0,001 (1) | +0,014 (0,005) | 3/5 · 5/5 | không khác biệt vững (chỉ test) |
| − Content-based / − Popularity | +0,049 / +0,086 | +0,023 / +0,063 | 5/5 · 5/5 | R-GCN HƠN |
| W09: − bỏ contains | +0,025 (≤ 0,005) | +0,026 (≤ 0,005) | 5/5 · 5/5 | **contains có đóng góp** |
| W09: − bỏ covers | +0,002 (1) | +0,008 (0,033) | 3/5 · 4/5 | không vững (chỉ test) |
| W09: − bỏ enrolled_in | +0,012 (≤ 0,005) | +0,004 (0,36) | 5/5 · 4/5 | không vững (chỉ val) |
| W09: − không lọc concept | −0,002 (1) | +0,002 (0,52) | 0/5 · 2/5 | không khác biệt |

- **Mọi kết luận RQ1–RQ3 và ablation GIỮ NGUYÊN sau Holm.** Hai cách kiểm độc lập (tiêu chí đếm seed ở việc 3 · gộp
  seed theo user + Holm ở đây) cho CÙNG kết luận ở cả 4 biến thể ablation → kết luận vững với lựa chọn thủ tục.
- `covers` có ý nghĩa CHỈ trên test, `enrolled_in` CHỈ trên val → mỗi cái giúp một giai đoạn, không ổn định: báo cáo
  là "xu hướng có ích, chưa vững", không phải "vô ích".
- **Kiểm thống nhất số liệu: 18/18 con số chính trong docs khớp artifacts** (bảng L1, paired, ablation) — không lỗi chép tay.

## Kiểm tra bổ sung (2026-12-03): thiết kế CHỐT TRƯỚC khi có số

Ba việc vá điểm yếu phương pháp tìm thấy khi rà soát. **Không đổi model chính, không đổi bảng L1.** Chung cho cả ba:
split, pool global, khung đánh giá, cấu hình chốt, 5 seed {42, 1, 2, 3, 4}, CPU 1 luồng xác định. Tiêu chí "khác biệt
vững" giống W09: hiệu R@10 theo user, paired bootstrap 2.000 lần, CI 95% không chứa 0 ở **≥ 4/5 seed, trên CẢ val lẫn
test**. Không đạt → "không thấy khác biệt ổn định".

**A. Sinh viên mới (cold user) — không train lại, chỉ chấm.** 614/1.455 user test (5.532 cạnh đáp án) không có lượt xem
nào trước mốc t_val nên bị loại khỏi bảng chính; 235 người trong số đó có đăng ký khóa trước mốc (cạnh `enrolled_in`).
- Chấm các model ĐÃ train (`model.pt`, không đổi gì) trên tập cold của val và test, chia hai nhóm: **có đăng ký** /
  **không có gì**. Model: R-GCN, R-GCN bỏ `enrolled_in` (W09, cơ chế), LightGCN, Popularity, Course-order, Content-based.
- Giả thuyết (ghi trước): nhóm có đăng ký — R-GCN hơn Popularity nhờ đường student → khóa → video. Nhóm không có gì —
  R-GCN trả CÙNG một danh sách cho mọi người (vector student chung), không cá nhân hóa; kỳ vọng ngang Popularity.
  LightGCN: embedding ID chưa học → gần ngẫu nhiên. Course-order/Content-based: không có lịch sử → rơi về thứ tự phổ biến.
- Tiêu chí: "R-GCN gợi ý được cho sinh viên mới có đăng ký" ⇔ R-GCN − Popularity đạt tiêu chí chung trên nhóm có đăng ký.
  Cơ chế: R-GCN − bỏ `enrolled_in` cùng tiêu chí. Nhóm không có gì: chỉ mô tả.
- Phân tích nhóm làm SAU khi khóa model → mô tả, không đổi kết luận RQ1–RQ3.

**B. RQ2 cân số tham số.** Lớp R-GCN có 73.856 tham số tích chập, GCN đồng nhất 16.512 (embedding bằng nhau, tổng 1,97M
vs 1,92M) → hội đồng có thể hỏi "R-GCN hơn vì nhiều tham số hơn?". Đối chứng: **R-GCN `num_bases: 1`** — mọi quan hệ
dùng CHUNG một ma trận V, khác nhau chỉ ở MỘT hệ số a_r (W_r = a_r·V) và ở chỗ lấy trung bình hàng xóm RIÊNG từng quan
hệ. Tham số tích chập 16.528 ≈ 16.512. Thư mục `rgcn_b1_wd0_s{seed}`, chỉ đổi một biến này.
- "Lợi thế RQ2 không do số tham số" ⇔ R-GCN(B=1) − GCN đồng nhất đạt tiêu chí chung.
- Mô tả thêm: R-GCN đầy đủ − R-GCN(B=1) = phần do dung lượng thêm.

**C. Tune LightGCN.** LightGCN đang dùng cấu hình tune cho R-GCN. Ngân sách tương đương R-GCN (lr, + 1 biến kiến trúc,
+ hard negative), đổi TỪNG biến, 3 seed {42, 1, 2}, CHỈ nhìn val:
1. lr ∈ {0,001; 0,01} (đang 0,005) → `lightgcn_lr001_wd0_s*`, `lightgcn_lr01_wd0_s*`
2. số lớp ∈ {1; 3} (đang 2), với lr tốt nhất → `lightgcn_L1…`, `lightgcn_L3…`
3. hard_neg_ratio ∈ {0; 0,5} (đang 0,2) → `lightgcn_hn0…`, `lightgcn_hn05…`

Giá trị mới chỉ được NHẬN nếu thắng mốc val R@10 ở **3/3 seed** (quy tắc đã dùng cho hard negative R-GCN). Nếu cấu hình
đổi: chạy đủ 5 seed rồi MỚI nhìn test; so lại R-GCN − LightGCN theo tiêu chí chung. Bảng L1 giữ nguyên làm bản gốc,
ghi kết quả mới cạnh nó. hidden_dim (64) không tune cho model nào.

### Kết quả A — sinh viên mới (2026-12-03) — `python src/eval/analysis.py --cold`
| R@10, pool global | test · có đăng ký (235) | test · không có gì (379) | val · có đăng ký (397) | val · không có gì (353) |
|---|---|---|---|---|
| Popularity (= Course-order = Content-based khi không có lịch sử) | 0,0275 | **0,0260** | 0,0578 | **0,0608** |
| R-GCN | **0,0409** ± 0,0060 | 0,0086 ± 0,0058 | **0,0694** ± 0,0154 | 0,0148 ± 0,0102 |
| R-GCN bỏ `enrolled_in` | 0,0176 ± 0,0050 | 0,0174 ± 0,0018 | 0,0404 ± 0,0139 | 0,0494 ± 0,0225 |
| LightGCN | 0,0094 ± 0,0018 | 0,0059 ± 0,0029 | 0,0099 ± 0,0022 | 0,0152 ± 0,0039 |

- **Có đăng ký:** R-GCN − Popularity +0,013 (test) / +0,012 (val) nhưng CI > 0 chỉ 1/5 · 2/5 seed → **không thấy khác
  biệt ổn định** (giả thuyết ghi trước KHÔNG đạt). R-GCN − bỏ `enrolled_in` +0,023 (test 4/5, val 3/5) → xu hướng: đường
  student → khóa → video là thứ giúp, chưa vững. Trong pool khóa đăng ký, Popularity 0,074 > R-GCN 0,059.
- **Không có gì:** R-GCN trả **một** danh sách cho mọi người (vector student chung) và danh sách này **kém Popularity
  ~3 lần**. → Hệ thống thật nên dùng Popularity (hoặc phổ biến trong khóa đăng ký) cho sinh viên chưa có lịch sử.
  **Đã áp dụng ở demo (2026-12-06):** không xem + không đăng ký → Popularity (`strategy="popularity"`, 379 sinh viên);
  có đăng ký mà chưa xem → vẫn R-GCN (**đổi 2026-12-24** → Popularity trong khóa đăng ký, mục "Sinh viên mới do quản trị
  thêm"). Sinh viên có lịch sử không đổi (top-K vẫn = evaluate).
- Kết luận: tính inductive của R-GCN giúp sinh viên có lịch sử MỚI (W05 E), nhưng **chưa đủ cho sinh viên hoàn toàn mới**.

### Kết quả B — RQ2 cân tham số (2026-12-03) — `python src/eval/report.py --extra`
| Model | tham số tích chập | test R@10 | val R@10 |
|---|---|---|---|
| R-GCN | 73.856 | 0,0698 ± 0,0105 | 0,1038 ± 0,0037 |
| R-GCN `num_bases: 1` | 16.528 | 0,0589 ± 0,0047 | 0,0886 ± 0,0049 |
| GCN homogeneous | 16.512 | 0,0324 ± 0,0052 | 0,0530 ± 0,0075 |

- B=1 − homogeneous: +0,027 test (5/5 seed CI > 0), +0,036 val (4/5) → **đạt tiêu chí: lợi thế RQ2 KHÔNG do số tham số**.
  Cùng dung lượng, chỉ cần tách trung bình hàng xóm theo quan hệ + 1 hệ số/quan hệ đã giữ ~70% khoảng cách.
- R-GCN đầy đủ − B=1: +0,011 test, +0,015 val, chỉ 2/5 seed → phần dung lượng thêm không có lợi ích vững.

### Kết quả C — tune LightGCN (2026-12-03) — `python src/eval/report.py --extra`
Mốc (cấu hình chung) val R@10 0,1031 ± 0,0044 (seed 42, 1, 2). Chỉ nhìn val:

| Biến | Giá trị | val R@10 | thắng mốc |
|---|---|---|---|
| lr | 0,001 · 0,01 | 0,0952 · 0,1031 | 0/3 · 1/3 |
| số lớp | 1 · 3 | 0,0986 · 0,0994 | 0/3 · 0/3 |
| hard_neg_ratio | 0 · 0,5 | 0,0932 · 0,1052 | 0/3 · 2/3 |

- **Không giá trị nào thắng 3/3 → giữ cấu hình, KHÔNG mở test, bảng L1 giữ nguyên.** Kết luận "R-GCN ≈ LightGCN trên
  val, hơn trên test (không vững sau Holm)" không đổi. Nghi vấn "LightGCN thiệt vì dùng cấu hình tune cho R-GCN" không
  đứng trong lưới đã thử. Giới hạn: lưới nhỏ (6 giá trị), không tune hidden_dim cho model nào.

## RQ4 — mức độ tương tác: thiết kế CHỐT 2026-12-06 (TRƯỚC khi có số)

**Động cơ.** Hệ thống hiện chỉ biết sinh viên *đã xem* video nào, không biết xem kỹ hay lướt. MOOCCubeX không có
nhãn đúng/sai nối được concept (0,04% log làm bài), nhưng log xem có từng đoạn: `start_point`, `end_point` (giây trong
video), `speed`, `local_start_time`. Soi trên file mẫu 100 MB (mọi ngành, xuân 2020; gộp theo cặp sinh viên–video):
phủ < 10% video: 36% · 10–50%: 29% · 50–90%: 19% · ≥ 90%: 16% → tín hiệu phân hóa mạnh. Xem lại hiếm (2,8% cặp)
→ không dùng. Log **không có độ dài video** → phải ước lượng. Cần kiểm lại phân bố trên đúng tập CS thu 2020 (báo cáo
cùng kết quả, không dùng để đổi thiết kế).

**Định nghĩa (mỗi graph lịch sử dùng mốc của chính nó: train/val → t_train, test → t_val; ký hiệu mốc = T).**
- Chỉ dùng đoạn có `local_start_time < T` và `end_point > start_point`. Các `video_id` cùng `ccid` gộp chung.
- Độ dài ước lượng D_T(v) = phân vị 90 của "end_point lớn nhất mỗi người xem" trên mọi người xem v trước T, nếu có
  ≥ 5 người xem; ít hơn → end_point lớn nhất quan sát được trước T. Báo cáo tỉ lệ cạnh rơi vào trường hợp dự phòng.
- Mức phủ c_T(u, v) = độ dài HỢP các khoảng [start, end] của u trên v (trước T) / D_T(v), kẹp vào [0, 1].
  Tốc độ xem không dùng (phủ tính theo giây video, không theo thời gian thực).

**Model.** Cờ `model.watch_split: 0.5` (null = như cũ). Cạnh `watched` (và chiều ngược) tách thành hai quan hệ:
`watched_full` (c ≥ 0,5) và `watched_partial` (c < 0,5) → 10 quan hệ thay vì 8. R-GCN vốn có trọng số riêng mỗi quan hệ
nên **không đổi kiến trúc**; chỉ đổi đúng một biến này, mọi thứ khác theo cấu hình chốt. Ngưỡng **cố định 0,5**, không
dò ngưỡng. Thư mục `rgcn_ws50_wd0_s{seed}`, 5 seed {42, 1, 2, 3, 4}.

**Không đổi.** Đáp án vẫn là "có xem" (bất kể mức phủ), split, tập cạnh, pool global, khung đánh giá. Mức phủ là thuộc
tính cạnh `coverage` trong graph lịch sử, model khác bỏ qua.

**Chống leakage.**
- ETL lưu đoạn xem kèm thời gian; `split.py` tính `coverage` cho từng graph lịch sử bằng mốc của graph đó.
- Test đơn vị: thêm đoạn xem sau mốc không làm đổi `coverage` hay D_T. Test dữ liệu thật: mọi đoạn dùng có thời gian < T.
- Tập cạnh, đáp án của `split.pt` tạo lại phải TRÙNG bản cũ; chạy lại `make -f tasks.mk repro` phải ra đúng số đã báo cáo.

**Tiêu chí (giống mục Kiểm tra bổ sung).** RQ4 **đạt** ⇔ R-GCN `watch_split` − R-GCN: hiệu R@10 theo user, paired
bootstrap 2.000 lần, CI 95% không chứa 0 ở **≥ 4/5 seed trên CẢ val lẫn test**. Không đạt → "không thấy khác biệt ổn
định": mức phủ không bổ sung thông tin cho bài toán dự đoán video kế tiếp. Một so sánh, ghi trước → báo cáo riêng,
không thêm vào họ Holm của L1 (đã khóa).

**Chỉ mô tả (không đổi kết luận):** phân bố c trên tập CS · kết quả chia theo nhóm sinh viên (tỉ lệ cạnh `watched_full`,
ba nhóm bằng nhau) · trọng số học được của hai quan hệ.

**Dữ liệu thật sau ETL (2026-12-06, trước khi train):** 603.170 đoạn xem; graph test: trung vị c = 0,70, **62% cạnh
`watched_full`** (train/val 64%), 8% cạnh dùng độ dài dự phòng, 47 cạnh train không có đoạn hợp lệ (c = 0). Phân bố
lệch về phía xem kỹ so với file mẫu nhưng hai quan hệ đều đủ lớn → giữ nguyên thiết kế (ngưỡng 0,5). Split tạo lại trùng
100% bản cũ (mốc, đáp án, warm, mọi cạnh); `make -f tasks.mk repro` ra đúng mọi số đã báo cáo.

**Demo (chỉ khi RQ4 đạt):** "mức nắm concept xấp xỉ" = trung bình c của các video thuộc concept đó trong lịch sử;
hiển thị kiểu "bạn đã xem kỹ concept X". Gọi là **xấp xỉ từ hành vi xem**, không gọi là năng lực: xem hết ≠ hiểu.

### Kết quả RQ4 (2026-12-06) — KHÔNG ĐẠT

`rgcn_ws50_wd0_s*` (5 seed) vs `rgcn_wd0_s*`, pool global, warm user (`python src/eval/report.py --rq4` →
artifacts/report_RQ4.md):

| | val R@10 | test R@10 | chênh TB (val · test) | seed CI>0 · CI<0 (val · test) |
|---|---|---|---|---|
| R-GCN (mốc) | 0,1038 ± 0,0037 | 0,0698 ± 0,0105 | | |
| R-GCN watch_split 0,5 | 0,0973 ± 0,0082 | 0,0638 ± 0,0062 | −0,0065 · −0,0059 | 0/5 · 1/5 — 0/5 · 1/5 |

**Kết luận theo tiêu chí chốt trước: "không thấy khác biệt ổn định"** — tách xem kỹ / xem lướt không giúp dự đoán video
kế tiếp (hướng hơi âm, chỉ 1/5 seed có CI < 0 nên cũng không kết luận "kém"). Mô tả (không đổi kết luận): cả ba nhóm sinh
viên theo tỉ lệ cạnh xem kỹ đều chênh âm (thấp −0,010 · giữa −0,003 · cao −0,005); chuẩn ‖W_r‖ của watched_full và
watched_partial gần bằng nhau (lớp 1: 8,10 vs 8,17) → model không tách bạch hai quan hệ. Giải thích khả dĩ (chưa kiểm
chứng): đáp án là "có xem" bất kể mức phủ, và tín hiệu chính của bài toán là vị trí trong khóa (RQ3), không phải độ kỹ;
tách quan hệ còn chia nhỏ hàng xóm → mean mỗi quan hệ nhiễu hơn. **Demo "mức nắm concept xấp xỉ" (GĐ2 việc 2.7) không
làm** theo điều kiện đã ghi. Kết quả âm này vẫn là một phát hiện: mức phủ — tín hiệu "năng lực xấp xỉ" duy nhất có sẵn
trong MOOCCubeX cho tập CS — không bổ sung thông tin cho R-GCN ở bài toán này.

## GĐ3 — Lộ trình theo mục tiêu (2026-12-06): Implemented, CHƯA Validated

**Lựa chọn (chốt với sinh viên).** Mục tiêu = **khóa X (+ video đích N, mặc định hết khóa)** — không dùng concept: mỗi
concept trung vị 1 video (p90 6), tên chỉ có tiếng Trung (25k concept, không dịch hết); 122 khóa đã có tên tiếng Việt.
Lộ trình **rút gọn theo điểm model**, thứ tự luôn theo chương (RQ3: thứ tự khóa là tín hiệu mạnh nhất).

**Thuật toán** (`ServingRecommender.learning_path`, API `/courses`, `/path`; thẻ "Lộ trình theo mục tiêu" trong
`frontend/index.html`; trên graph phục vụ — lịch sử trước mốc t_val):
1. Vị trí p = chapter_rank của video sinh viên **xem gần nhất** trong X (hòa thời điểm → video index lớn hơn) — cùng
   định nghĩa với baseline Course-order. Chưa xem video nào của X → p = 0.
2. Phần còn lại R = video của X có p < rank ≤ N mà sinh viên chưa xem. Video chưa xem PHÍA TRƯỚC p chỉ được đếm
   (`n_skipped_before`), không đưa vào lộ trình (người học đã chủ động đi tiếp).
3. |R| ≤ L (mặc định 10, `serving.path_length`) → lộ trình = R. Ngược lại giữ L video **điểm cao nhất** (cùng điểm với
   top-K: R-GCN, hoặc Popularity cho nhóm dự phòng), rồi **xếp lại theo chapter_rank**.
4. Mỗi bước kèm hạng trong gợi ý chung + đường giải thích P1–P4 (correctness kiểm bằng `verify_path`, fidelity chưa đo).

**Không có (nói rõ khi trình bày).** Không có quan hệ tiên quyết (0,31% nhãn) → "lộ trình" = thứ tự giáo trình được
rút gọn, không phải lập kế hoạch theo kiến thức nền. Không đánh giá offline (không có nhãn "đã đạt mục tiêu") hay
với người học → **Implemented, chưa Validated**. Rút gọn theo điểm có thể bỏ video nền tảng có điểm thấp.
Test (`tests/test_api.py`): mọi bước thuộc khóa, chưa xem, trong (p, N], đúng thứ tự chương; rút gọn đúng top-L theo
điểm; p tính lại độc lập khớp; API 404/422; E2E: thẻ hiện đúng các bước của `/path`.

## GĐ4 cổng 0 — hệ hai tầng: thiết kế CHỐT 2026-12-06 (TRƯỚC khi có số)

**Câu hỏi.** Có đáng xây hệ hai tầng (Course-order tạo ứng viên → R-GCN xếp hạng lại, ~3 ngày) không? Cổng 0 đo bằng
model ĐÃ train, KHÔNG train lại, **chỉ trên VAL** (test không chạm — để dành cho 4.2 nếu đi tiếp).

**Định nghĩa** (`python src/eval/analysis.py --gate0`; graph lịch sử `graphs["val"]`, đáp án `targets["val"]`, warm val):
- Tầng 1: C_u = **top-100** của Course-order hiện có (pool global, loại đã xem, sort ổn định — đúng `evaluate.py`).
  N = 100 cố định, không dò.
- Tầng 2 thử rẻ: xếp C_u theo điểm R-GCN `rgcn_wd0_s*` (5 seed), hòa → video index nhỏ trước.
- Kiểm nạp đúng: R@10 Course-order và R-GCN (full ranking) tính lại phải khớp `metrics.json` (val).

**Đo:** (1) Recall@100 của Course-order = **trần** của mọi tầng 2 · (2) R@10 Course-order · (3) R@10 xếp lại (TB 5 seed).
Chỉ mô tả: trần R@10 trong C_u (oracle: min(|GT ∩ C_u|, 10) / |GT|) · số ứng viên thật sự từ thứ tự khóa (điểm > EPS,
phần còn lại là phá hòa theo độ phổ biến) · paired bootstrap (3) − (2) theo seed.

**Tiêu chí đi tiếp 4.2 ⇔ (1) ≥ 0,5 VÀ TB qua seed của (3) ≥ (2).** Không đạt → dừng, ghi kết quả âm, sang GĐ5; không
thử biến thể khác (N khác, trộn điểm, …). Đạt → 4.2 có thiết kế + tiêu chí riêng (≥ 4/5 seed, val + test), chốt trước.
Không thêm vào họ Holm của L1.

### Kết quả cổng 0 (2026-12-06) — KHÔNG ĐẠT

VAL, 689 warm user, R@10 Course-order và R-GCN tính lại khớp `metrics.json` (cả 5 seed):

| đại lượng | giá trị |
|---|---|
| (1) Recall@100 Course-order — trần tầng 2 | 0,6436 (≥ 0,5: đạt) |
| (2) R@10 Course-order | 0,2156 |
| (3) R@10 Course-order top-100 → xếp lại bằng R-GCN | 0,1760 ± 0,0072 (< (2): **không đạt**) |
| mô tả: trần R@10 trong C_u (oracle) · R-GCN full ranking R@10 | 0,6326 · 0,1038 |
| mô tả: ứng viên từ thứ tự khóa / user (TB · trung vị) | 71,6 · 82 |

Chênh (3) − (2) theo seed: −0,028 … −0,048, CI 95% < 0 ở **5/5 seed** (mô tả). **Kết luận theo tiêu chí chốt trước:
không đi tiếp 4.2.** Diễn giải: lọc theo khóa giúp R-GCN rất nhiều (0,104 → 0,176 — thêm bằng chứng cho RQ3: thiếu thông
tin vị trí là điểm yếu chính), nhưng **trong** tập ứng viên, thứ tự "video kế tiếp" vẫn tốt hơn thứ tự theo điểm R-GCN.
Trần oracle 0,63 cho thấy còn khoảng trống lớn, nhưng thứ đóng được khoảng trống đó phải là một tầng 2 *biết vị trí*
(train trên tập ứng viên, đặc trưng khoảng cách tới video gần nhất) — chưa kiểm, ghi vào **Hướng phát triển**, không
thử thêm ở đây (tránh dò sau khi thấy số).

## Hướng ứng dụng (2026-12-06): Implemented + Tested, CHƯA Validated với người dùng

Mục tiêu: demo sát cách một sinh viên thật dùng hệ thống, **không đổi model, không train lại, không đổi số liệu L1/L2**.
Ba thay đổi, đều chỉ ở tầng phục vụ (`src/serving/`, `frontend/index.html`):

1. **Hai thẻ riêng** (dựa trên kết quả RQ3 + cổng 0: mỗi phương pháp làm đúng việc nó mạnh):
   - **"Học tiếp"** (`GET /next`) = Course-order: các video kế tiếp sau video xem gần nhất trong khóa neo (điểm > EPS,
     bỏ phần chỉ còn tie-break popularity). Đây là phương pháp mạnh nhất đã đo (test R@10 0,199 — bảng L1).
   - **"Có thể bạn bỏ lỡ"** (`GET /recommend?exclude_next=true`) = thứ hạng R-GCN như evaluate, **loại** các video đã
     nằm trong "Học tiếp" (cùng k). Mỗi gợi ý kèm `context`: *skipped* (nằm TRƯỚC vị trí hiện tại trong khóa — video
     bị bỏ qua), *ahead* (phía sau), *new* (khóa chưa học). Mô tả (test user, gợi ý R-GCN sau khi loại "Học tiếp"): 63,2% gợi ý là
     *skipped* → tên thẻ phản ánh đúng phần lớn nội dung.
   - Thẻ "bỏ lỡ" **không có metric offline tương ứng** (ground truth là video xem kế tiếp, không phải video "nên xem
     lại") → chỉ là Implemented; giá trị thật cần khảo sát người dùng (4.4, chưa quyết). Phân tích "Bài đã bỏ qua"
     (2026-12-11) đo riêng phần `skipped`: R-GCN không hơn luật gần neo nhất, cả hai ≈ ngẫu nhiên.
2. **Cập nhật trực tiếp khi bấm "Đã xem"** (`POST/GET/DELETE /session`): lượt xem giả định được thêm vào graph của
   RIÊNG sinh viên đó (cạnh watched + rev_watched, `edge_time` = mốc graph + i, coverage = 1) rồi tính lại embedding
   bằng **chính model đã train** (student = aggregate inductive → không cần train lại). Tính lại đầy đủ, chính xác
   (~0,5 s CPU), không xấp xỉ. Chỉ trong bộ nhớ: graph gốc + sinh viên khác không đổi (test kiểm), tối đa
   `serving.max_session_watches` lượt, LRU `serving.session_cache` sinh viên. "Học tiếp" và lộ trình GĐ3 cũng dùng
   graph phiên.
3. **Một lý do chính mỗi gợi ý**, các lý do còn lại trong "Xem thêm". Thứ tự `PRIMARY_ORDER` lấy từ kết quả W06 (không
   chọn lại sau khi thấy giao diện): đường cấp VIDEO trước (P4 cộng tác 67,4% faithful / +21,4 điểm so với chưa train,
   rồi P1 concept 61,9% / +16,1), đường cấp KHÓA sau (P3 70,9%, P2 56,9%) vì P2/P3 giải thích "vì sao khóa này" chứ
   không phải "vì sao video này". Mỗi lý do ghi rõ phạm vi (video / khóa).

Kiểm chứng (`tests/test_api.py`): "Học tiếp" = tính lại độc lập tiền tố Course-order; "bỏ lỡ" = thứ hạng evaluate trừ
"Học tiếp"; phiên xem = tính lại độc lập trên `graph.clone()` cho cùng điểm, sinh viên khác không đổi; E2E bấm "Đã xem"
→ hai thẻ đổi đúng. **Không** khẳng định hai thẻ giúp sinh viên học tốt hơn — chưa đo với người dùng.

## Trang Quản trị — trực quan hóa kết quả (2026-12-09): Implemented + Tested, chỉ MÔ TẢ

Không đổi model, không thêm thí nghiệm; mọi số tính lại từ artifacts bằng chính hàm của `report.py` / `analysis.py`
(không gõ tay). Dữ liệu test chỉ được HIỂN THỊ — model và cấu hình đã khóa từ W05, không chọn lại gì sau khi xem.

1. **"So với thực tế"** (`GET /admin/compare?student_id=…`, thẻ trong mục Tra cứu sinh viên, `admin.html?compare=<id>`):
   với một sinh viên test, đặt cạnh nhau top-10 của Popularity / Course-order / R-GCN và các video sinh viên đó THỰC SỰ
   xem tiếp (ground truth test), đánh dấu ✓ video trúng, kèm hạng của từng video thật trong mỗi phương pháp. Dùng graph
   gốc (`rec.base`), không bị phiên "Đã xem" ảnh hưởng. Test: R@10 hiển thị = `per_user_test.parquet` đã lưu; top-10
   R-GCN = `ranks_and_topk` của evaluate.
2. **Nhóm theo độ phổ biến lịch sử** (công tắc trong thẻ nhóm sinh viên): chia tứ phân vị theo số người xem trung bình của
   các video trong lịch sử (như W09 việc 4). Kết quả mô tả: R-GCN cao nhất ở nhóm lịch sử hiếm người xem, nhưng
   **Course-order vẫn cao hơn R-GCN ở mọi nhóm** → không có nhóm nào R-GCN thắng.
3. **"Mở rộng đã thử"** (`GET /admin/extensions`): biểu đồ CI từng seed của RQ4 (val + test) và cổng 0 GĐ4 (R-GCN đầy
   đủ / xếp lại top-100 Course-order / Course-order / trần oracle), cả hai **KHÔNG ĐẠT**. Test: số khớp report_RQ4.md và
   `analysis.py --gate0`.
4. **Thử thêm sau RQ3** (2026-12-12, `GET /admin/followups`, tải riêng ~3–4 phút lần đầu): thẻ "Xếp lại có học" (Recall@10
   test các phương pháp + CI TC1 từng seed + TC2, hệ số điểm R-GCN, nhóm +1 / +2..+5) và thẻ "Bài đã bỏ qua" (Hit@3 val ·
   test của luật / ngẫu nhiên / R-GCN / Popularity + CI R-GCN − luật từng seed). Gọi CHÍNH `analysis.ltr_compute(test=True)`
   và `analysis.skipped_compute`; test: số khớp analysis_ltr.md / analysis_skipped.md. Thẻ RQ3 thêm ghi chú tính từ API:
   tỉ lệ đáp án phía trước gần (≤ 5 bài) / xa (> 5 bài) kèm Recall của Course-order và R-GCN từng nhóm (bảng nhóm vị trí của
   trộn điểm), và kết quả 3 cách kết hợp với Course-order (hệ hai tầng · trộn điểm · xếp lại có học).

## Trộn điểm Course-order + R-GCN: thiết kế CHỐT 2026-12-10 (TRƯỚC khi có số)

**Câu hỏi:** phần cá nhân hóa theo lịch sử của HGNN có bổ sung được cho Course-order không? Course-order chỉ cá nhân
hóa theo VỊ TRÍ (hai sinh viên cùng vừa xem bài 3 nhận cùng danh sách); R-GCN theo toàn bộ lịch sử. Bảng A của
analysis_W05.md cho thấy hai cách mạnh ở hai loại GT khác nhau (Course-order: kế tiếp/gần phía trước; R-GCN: phía
sau/xem lại, Course-order = 0) → giả thuyết: trộn hơn từng cái riêng.

**Cách tính** (mỗi sinh viên, mỗi video trong pool global): `điểm = s_CO + λ · z(s_RGCN)`.
- `s_CO`: điểm Course-order giữ nguyên (1/khoảng cách trong khóa neo; ngoài khóa = phá hòa phổ biến ≤ 1e-3).
- `z(s_RGCN)`: điểm R-GCN chuẩn hóa theo TỪNG sinh viên trên pool (trừ trung bình, chia độ lệch chuẩn) để λ cùng
  nghĩa với mọi sinh viên.
- Lưới λ (cố định, không dò thêm): **0⁺, 0,001, 0,003, 0,01, 0,03, 0,1, 0,3, 1, 3**. 0⁺ = thứ tự từ điển: video trong
  khóa neo theo Course-order trước, phần còn lại xếp theo R-GCN thay cho độ phổ biến.
- Khác cổng 0: cổng 0 bỏ thứ tự Course-order (chỉ lọc top-100); ở đây thứ tự được GIỮ, R-GCN chỉ cộng thêm.

**Quy trình:** 5 model R-GCN đã train (`rgcn_wd0_s*`), KHÔNG train lại; cùng graph lịch sử, pool global, sort ổn
định như evaluate.py. Kiểm: λ = 0 phải cho đúng R@10 Course-order và R-GCN riêng phải khớp metrics.json (val + test).
**λ\* chọn CHỈ trên val** (R@10 TB 5 seed cao nhất; hòa → λ nhỏ hơn), rồi chạy test MỘT lần với λ\*.

**Tiêu chí:** trộn(λ\*) − Course-order, paired bootstrap theo user mỗi seed (BOOT, BOOT_SEED + seed): CI > 0 ở
≥ 4/5 seed trên CẢ val và test → **ĐẠT** ("R-GCN bổ sung cho Course-order"); CI < 0 ≥ 4/5 cả hai → KÉM; còn lại →
"không thấy khác biệt ổn định". Val dùng để chọn λ nên lạc quan → test là bằng chứng chính.
**Mô tả (không dùng kết luận):** tỉ lệ GT trúng top-10 theo nhóm vị trí a–e (bảng A W05) cho Course-order / R-GCN /
trộn(λ\*) trên test — phần tăng/giảm đến từ đâu.
Lệnh: `python src/eval/analysis.py --fusion` → artifacts/analysis_fusion.md.

### Kết quả trộn điểm (2026-12-10) — KHÔNG ĐẠT ("không thấy khác biệt ổn định")

| | val R@10 | test R@10 |
|---|---|---|
| Course-order | 0,2156 | 0,1992 |
| R-GCN riêng | 0,1038 ± 0,0037 | 0,0698 ± 0,0105 |
| trộn λ\* = 0,03 (chọn trên val) | 0,2165 ± 0,0010 | 0,2012 ± 0,0004 |

- Chênh so với Course-order: test +0,0016 → +0,0026, **dương ở cả 5 seed** nhưng CI chứa 0 ở 5/5 (val cũng 0/5)
  → theo tiêu chí chốt trước: không thấy khác biệt ổn định. Không gọi là "R-GCN bổ sung cho Course-order".
- λ ≤ 0,01 (kể cả 0⁺) gần như bằng Course-order: top-10 hầu như luôn đầy video trong khóa neo, phần phá hòa ít khi lọt
  top-10. λ ≥ 0,1 thì tụt (0,207 → 0,114 ở λ = 3): R-GCN đẩy video xuống thay chỗ bài kế tiếp.
- Mô tả theo vị trí (test, mức cạnh): nhóm d "phía sau / xem lại" — nơi R-GCN riêng đạt 0,105 — trộn chỉ lấy lại
  0,008; nhóm a/b giữ ≈ Course-order. → Trong top-10, chỗ cho video "quay lại" chỉ có được khi hy sinh bài kế tiếp;
  bằng chứng này + cổng 0: **trên dữ liệu này, cộng thêm R-GCN vào Course-order không thêm giá trị đo được.**
- Hệ quả cho hướng "đưa Δrank vào HGNN" (việc 2): tín hiệu chỉ là hướng dương nhỏ (~+0,002), không đạt tiêu chí.

## Đồ thị xáo trộn — đối chứng NỘI DUNG đồ thị: thiết kế CHỐT 2026-12-10 (TRƯỚC khi có số)

**Câu hỏi:** RQ1 (R-GCN đầy đủ 0,0698 > chỉ student–video 0,0388) có thể do **nội dung** quan hệ (video nào thuộc
concept/khóa nào) HAY chỉ do có **thêm cạnh** để lan truyền (mật độ, phân bố bậc)? RQ2 cân tham số đã loại "do số tham
số"; thí nghiệm này loại "do số cạnh".

**Cách làm — một biến:** cờ `model.shuffle_static: <seed>` (rgcn.py). Trước message passing, hai quan hệ TRI THỨC TĨNH
`covers` (video→concept) và `contains` (khóa→video) được **nối lại ngẫu nhiên giữ nguyên bậc** (degree-preserving):
hoán vị đầu đích giữa các cạnh cùng quan hệ, sửa cạnh trùng bằng hoán đổi ngẫu nhiên → mỗi video/concept/khóa giữ đúng
số cạnh, không cạnh trùng, nhưng "video nào nối với concept/khóa nào" là ngẫu nhiên. Chiều ngược (rev_*) = lật cạnh đã
nối lại. Giữ nguyên: `watched`, `enrolled_in`, cấu hình chốt, split, pool, hard negative cùng khóa (sampler vẫn dùng
`contains` THẬT → chỉ message passing đổi).
- Vì sao không xáo `enrolled_in`: là hành vi sinh viên có thời gian (cắt theo mốc), xáo trộn nhất quán qua các giai đoạn
  phức tạp và dễ rò thông tin tương lai; ablation W09 cũng cho thấy nó không có đóng góp riêng.
- Nhất quán: `covers`/`contains` trùng 100% giữa graph train/val/test (đã kiểm) và cách nối lại xác định theo seed →
  train và đánh giá thấy CÙNG đồ thị xáo trộn. Không leakage: chỉ dùng cạnh tĩnh.
- 5 seed {42, 1, 2, 3, 4}; seed xáo trộn = seed train (độ biến thiên của cách xáo nằm trong so sánh — thận trọng hơn).
  Tag `rgcn_shuffle_wd0_s{seed}`.

**Tiêu chí:** R-GCN thật − R-GCN xáo trộn, paired bootstrap theo user mỗi seed: CI > 0 ở ≥ 4/5 seed trên CẢ val và test →
**ĐẠT: nội dung đồ thị có ích, không chỉ số cạnh.** Ngược lại: không khẳng định được, RQ1 phải diễn đạt lại ("thêm
cấu trúc giúp", không phải "thông tin concept/khóa giúp").
**Mô tả (không kết luận):** R-GCN xáo trộn so với chỉ student–video (RQ1) — xáo trộn ≈ chỉ S–V ⇒ toàn bộ phần tăng
RQ1 đến từ nội dung; xáo trộn > chỉ S–V ⇒ một phần đến từ cấu trúc thêm vào. Tỉ lệ cạnh trùng với đồ thị thật sau xáo.
Lệnh: `make -f tasks.mk train-shuffle` → `python src/eval/report.py --shuffle` → artifacts/report_shuffle.md.

### Kết quả đồ thị xáo trộn (2026-12-10) — KHÔNG ĐẠT tiêu chí chốt (test 3/5 seed)

| (5 seed, pool global) | val R@10 | test R@10 |
|---|---|---|
| R-GCN đồ thị thật | 0,1038 ± 0,0037 | 0,0698 ± 0,0105 |
| R-GCN đồ thị xáo trộn | 0,0790 ± 0,0058 | 0,0497 ± 0,0058 |
| R-GCN chỉ student–video | 0,0594 ± 0,0087 | 0,0388 ± 0,0088 |

- **Tiêu chí** thật − xáo trộn: val +0,0248, CI > 0 **5/5** seed; test +0,0201, CI > 0 **3/5** (CI < 0: 0/5) → chưa đủ
  ≥ 4/5 ở test → theo luật chốt: **"không thấy khác biệt ổn định"**, KHÔNG được viết "nội dung đồ thị có ích" như kết
  luận đã kiểm chứng. Hướng nhất quán (dương ở mọi seed, cả hai giai đoạn) — nêu như bằng chứng gợi ý, không hơn.
- Mô tả: xáo trộn − chỉ S–V val +0,0196 (2/5), test +0,0109 (2/5) → xáo trộn nằm GIỮA: một phần mức tăng RQ1 có thể chỉ
  do có thêm cạnh/cấu trúc. Mức xáo: chỉ ~0,7% cạnh covers và ~10% cạnh contains trùng đồ thị thật.
- Hệ quả cho báo cáo: RQ1 diễn đạt là "thêm quan hệ concept/khóa giúp R-GCN (5/5 seed)"; phần "do NỘI DUNG quan hệ"
  chỉ được nói là có xu hướng (val 5/5, test 3/5), chưa đạt tiêu chí.

## Tầng 2 biết vị trí — xếp lại có học (learning-to-rank): thiết kế CHỐT 2026-12-11 (TRƯỚC khi có số)

Trạng thái: **Tested — KHÔNG ĐẠT** (kết quả bên dưới). Lệnh: `python src/eval/analysis.py --ltr` → artifacts/analysis_ltr.md
(~3 phút CPU). Không train lại GNN.

**Minh bạch về thời điểm.** Cổng 0 (2026-12-06) đã ghi "tầng 2 biết vị trí → Hướng phát triển, không thử thêm ở đây".
Thí nghiệm này được quyết định SAU khi thấy kết quả cổng 0 và trộn điểm → nó là lần thử thứ **3** trong cùng họ "kết hợp
Course-order với R-GCN" (cổng 0, trộn điểm, xếp lại có học). Để bù việc thử nhiều lần: tiêu chí 1 dùng **CI 98,3%**
(Bonferroni 0,05/3) thay vì 95%. Báo cáo kết quả phải nêu cả ba lần thử, không chỉ lần này.

**Câu hỏi.** (1) Một tầng 2 *có học*, biết vị trí trong khóa, có hơn Course-order không? (2) Khi đã có đặc trưng vị trí,
điểm R-GCN (đồ thị) có còn đóng góp không? — câu (2) là câu trả lời trực tiếp cho "HGNN để làm gì".

**Tập ứng viên** (cố định, không dò): C_u = top-100 Course-order ∪ top-100 R-GCN (`rgcn_wd0_s{seed}`), pool global, loại
đã xem — như `evaluate.py`. Thêm top-100 R-GCN vì nhóm "phía sau / xem lại" (R-GCN 0,105, Course-order 0) phần lớn không
nằm trong top-100 Course-order. Top-10 cuối cùng lấy trong C_u.

**Đặc trưng cho mỗi cặp (u, v ∈ C_u)** — chỉ từ graph lịch sử của giai đoạn; "video neo" = video xem gần nhất, đúng định
nghĩa Course-order:
- F1 vị trí: cùng khóa với video neo (0/1) · Δ = chapter_rank(v) − rank(video neo) (0 nếu khác khóa) · 5 cờ nhóm Δ:
  +1 · +2..+5 · +6..+20 · > +20 · ≤ 0 · điểm Course-order.
- F2 khóa: v thuộc khóa đã đăng ký (0/1) · v thuộc khóa sinh viên từng xem (0/1).
- F3 phổ biến: log(1 + số lượt xem v trong graph lịch sử).
- F4 đồ thị (biến của tiêu chí 2): điểm R-GCN chuẩn hóa z theo từng sinh viên trên pool (như trộn điểm) · log(hạng R-GCN).

**Mô hình** (cố định): hồi quy logistic L2 (scikit-learn, `StandardScaler` fit trên phần học), nhãn = v ∈ đáp án. Xếp C_u
theo xác suất giảm dần, hòa → thứ tự Course-order. Tham số duy nhất C ∈ {0,01; 0,1; 1; 10}.

**Chống leakage / chọn tham số.**
- KHÔNG học trên train: R-GCN đã học thuộc cạnh train → điểm R-GCN ở đó lệch.
- Học trên **VAL**: 5 phần chia theo sinh viên (`GroupKFold`); chọn C theo R@10 trung bình ngoài-phần (out-of-fold), hòa →
  C nhỏ hơn. Số val báo cáo = dự đoán out-of-fold.
- Rồi fit trên toàn val với C đã chọn → chấm **test đúng một lần** (đặc trưng trên graph lịch sử test).
- Một mô hình riêng cho mỗi seed R-GCN (5 seed) — cùng cách đếm seed như các thí nghiệm trước.
- Lưu ý đã biết: R-GCN dùng val để dừng sớm → số val hơi lạc quan; vì vậy tiêu chí bắt buộc CẢ test.

**Tiêu chí** (paired bootstrap theo user, 2000 lần, mỗi seed; R@10, pool global, warm user):
- **TC1 — hơn Course-order:** xếp lại − Course-order, **CI 98,3%** > 0 ở ≥ 4/5 seed trên CẢ val (out-of-fold) và test
  → "ĐẠT: hệ hai tầng có học hơn Course-order".
- **TC2 — đồ thị đóng góp khi đã có vị trí:** xếp lại đầy đủ − xếp lại bỏ F4 (cùng C_u; C chọn lại bằng CV riêng),
  CI 95% > 0 ở ≥ 4/5 seed trên CẢ val và test → "ĐẠT: điểm R-GCN bổ sung cho thông tin vị trí". Bản bỏ F4 vẫn dùng C_u có
  top-100 R-GCN → TC2 *đánh giá thấp* đóng góp của đồ thị (thận trọng).
- Không đạt → ghi kết quả âm, **không** thử biến thể khác (đặc trưng khác, MLP, N khác, thêm seed).

**Mô tả (không kết luận):** Recall@|C_u| (trần) · bảng nhóm vị trí a–e (test, mức cạnh) cho Course-order / R-GCN /
xếp lại / xếp lại bỏ F4 · hệ số logistic (đã chuẩn hóa, TB 5 seed) · C được chọn theo seed.

### Kết quả xếp lại có học (2026-12-11) — KHÔNG ĐẠT cả TC1 và TC2

Ghi chú hiện thực: 5 phần theo sinh viên = hoán vị user theo seed rồi chia lấy dư 5 (mỗi sinh viên nằm trọn một phần —
cùng tính chất "theo nhóm" như `GroupKFold`). C chọn trên val trước; test chấm một lần (chạy lại script lần 2 chỉ để sửa
tiêu đề bảng — tất định, mọi số trùng).

| (5 seed, pool global) | val R@10 | test R@10 |
|---|---|---|
| Course-order | 0,2156 | 0,1992 |
| R-GCN riêng | 0,1038 ± 0,0037 | 0,0698 ± 0,0105 |
| xếp lại đầy đủ | 0,2102 ± 0,0078 (out-of-fold) | 0,1984 ± 0,0031 |
| xếp lại bỏ F4 (không R-GCN) | 0,2151 ± 0,0006 (out-of-fold) | 0,1997 ± 0,0007 |
| trần: Recall trong C_u (mô tả) | 0,719 | 0,691 |

- **TC1** xếp lại − Course-order (CI 98,3%): CI > 0 ở **0/5** seed cả val lẫn test (CI < 0: 0/5) → "không thấy khác biệt
  ổn định". Chênh val −0,011 → +0,008 (dương 1/5), test −0,005 → +0,002 (dương 3/5).
- **TC2** đầy đủ − bỏ F4 (CI 95%): **0/5** cả val lẫn test → không đạt; trên val hướng còn hơi âm (4/5 seed).
- C chọn: đầy đủ C = 0,01 ở 4/5 seed (seed 42: C = 1) · bỏ F4 C = 0,1 hoặc 1 (CV gần như phẳng theo C).
- Mô tả — hệ số (đã chuẩn hóa, TB 5 seed): lớn nhất `in_watched_course` +0,65 · `d_6_20` +0,33 · `same_course` +0,33 ·
  **`rgcn_z` +0,26 ± 0,07** · `d_behind` −0,21 · `in_enrolled` −0,20. R-GCN được trọng số dương rõ.
- Mô tả — nhóm vị trí (test, mức cạnh): a (+1) Course-order 1,000 · đầy đủ 0,987 · bỏ F4 1,000; b (+2..+5) 0,953 · 0,925 ·
  0,953; c (> +5) 0,088 · 0,090 · 0,088; d (phía sau / xem lại) 0 · 0,008 · 0,003; e (khác khóa) 0 · 0,0002 · 0.
  → Thêm R-GCN lấy lại rất ít ở c/d nhưng làm rơi bài kế tiếp ở a/b; hai phần gần như triệt tiêu. Bỏ F4 thì mô hình học
  lại đúng Course-order (a/b trùng từng chữ số).
- Diễn giải (giả thuyết, chưa kiểm định): hồi quy logistic tối ưu log-loss trên mọi cặp (u, v) — ở đó điểm R-GCN tách được
  "khóa đang học" với "khóa khác" nên có trọng số dương — còn R@10 chỉ phụ thuộc thứ tự vài video kế tiếp, nơi R-GCN không
  phân biệt được (không biết vị trí).
- **Tổng hợp cả họ "kết hợp Course-order với R-GCN" (3 lần, đều chốt trước):** cổng 0 (R-GCN xếp lại top-100: KÉM, val
  0,176 < 0,216) · trộn điểm (+0,002, CI chứa 0 5/5) · xếp lại có học (≈ Course-order, CI chứa 0 5/5). → **Trên dữ liệu
  này, khi đã biết vị trí trong khóa, điểm R-GCN không thêm giá trị đo được cho dự đoán video kế tiếp.** Theo luật chốt
  trước: không thử biến thể khác (MLP, LambdaMART, đặc trưng khác…) — để ở Hướng phát triển, cần dữ liệu/thiết kế mới.

## Bài đã bỏ qua — R-GCN có đoán được video sinh viên quay lại không: thiết kế CHỐT 2026-12-11 (TRƯỚC khi có số)

Trạng thái: **Tested — không thấy khác biệt ổn định** (kết quả bên dưới). Lệnh: `python src/eval/analysis.py --skipped`
→ artifacts/analysis_skipped.md (~10 giây). Không train lại GNN; bảng L1 giữ nguyên.

**Câu hỏi.** Trong các video cùng khóa mà sinh viên đã bỏ qua *trước* vị trí đang học, R-GCN có xếp video họ thực sự quay
lại xem lên đầu tốt hơn luật đơn giản không? Đây là tác vụ HẸP của thẻ "Có thể bạn bỏ lỡ" (nhãn `skipped`), khác con số
10,5% nhóm d (mức cạnh, xếp hạng TOÀN CỤC rồi mới nhìn nhóm) → báo cáo riêng, không thay số cũ.
**Phạm vi diễn giải:** dữ liệu xem chỉ cho biết sinh viên *đã* quay lại xem gì ("sẽ quay lại"), KHÔNG cho biết bài nào
*đáng* quay lại (cần phép đo sư phạm riêng — ngoài phạm vi).

**Minh bạch.** Ý tưởng xuất hiện SAU khi đã thấy nhóm d trên test (W05, fusion, xếp lại có học) → test KHÔNG còn mù; đây là
*phân tích bổ sung trên test L1 đã dùng*. Không có cửa sổ thời gian độc lập để xác nhận (chỉ học kỳ thu 2020; xuân chỉ 114
video CS) → tiêu chí bắt buộc CẢ val và test. Cỡ mẫu đã đếm trước trên VAL (chưa chấm phương pháp nào): 689 warm user ·
0 thiếu khóa neo · 647 có ứng viên (median 34) · 64 có ≤ 3 ứng viên · **91 có ≥ 1 nhãn** (median 2) → CI sẽ rộng; kết quả
"không thấy khác biệt ổn định" là khả năng đã biết trước, chấp nhận.

**Sinh viên:** warm user của giai đoạn như L1 (không đổi ngưỡng ≥ 5 video — một biến mỗi lần; giới hạn "ngưỡng đếm trên cả
cửa sổ" đã ghi ở Giới hạn).

**Tập ứng viên** (cùng cho mọi phương pháp, chốt tại mốc, chỉ từ graph lịch sử của giai đoạn):
- Khóa neo + vị trí neo = đúng `CourseOrderRecommender.anchor()` (video xem gần nhất; khóa: đăng ký > xem nhiều nhất >
  index nhỏ).
- S_u = video thuộc khóa neo, `chapter_rank` < vị trí neo, chưa xem trong graph lịch sử.
- Lọc S_u TRƯỚC, rồi mới xếp hạng trong S_u (không lấy top-K toàn cục rồi lọc).

**Nhãn:** S_u ∩ cạnh đáp án của giai đoạn (lượt xem trong cửa sổ sau mốc; S_u đã loại video đã xem → là lượt xem lần đầu).

**Phương pháp xếp hạng trong S_u** — phá hòa chung, xác định: điểm → khoảng cách tới neo nhỏ hơn → video index nhỏ hơn.
- **Gần neo nhất (lùi)** — đối chứng chính: điểm = −(vị trí neo − chapter_rank), tức bài bỏ qua sát chỗ đang học nhất lên đầu.
- **Popularity** (mô tả): số lượt xem trong graph lịch sử.
- **Ngẫu nhiên** (mô tả): giá trị KỲ VỌNG giải tích, không bốc mẫu — Hit@3 = 1 − C(n−L, 3)/C(n, 3), Recall@3 = min(3, n)/n
  (n = |S_u|, L = số nhãn).
- **R-GCN**: checkpoint `rgcn_wd0_s{seed}` (5 seed {42, 1, 2, 3, 4}), `prepare(graph lịch sử)` → `score_batch` như
  evaluate.py; kiểm R@10 toàn cục khớp metrics.json trước khi dùng.

**Chỉ số** (trên sinh viên có S_u ≠ ∅ và ≥ 1 nhãn; mọi phương pháp chấm trên CÙNG nhóm): **Hit@3 — chỉ số chính**;
Recall@3 (`metrics.recall_at_k`, mẫu số = số nhãn) — mô tả. Độ phủ: số sinh viên có ứng viên, có ≥ 1 nhãn, tỉ lệ.

**Tiêu chí (một so sánh chính):** R-GCN − Gần neo nhất, Hit@3, paired bootstrap theo sinh viên (2000 lần, seed 42 + seed
R-GCN), mỗi seed:
- CI 95% > 0 ở ≥ 4/5 seed trên CẢ val và test → **"ĐẠT: R-GCN đoán lượt quay lại tốt hơn luật gần neo nhất"** → có bằng
  chứng dùng R-GCN cho thẻ "Có thể bạn bỏ lỡ" (phần `skipped`).
- CI 95% < 0 ở ≥ 4/5 seed trên cả hai → "luật gần neo nhất tốt hơn".
- Còn lại → "không thấy khác biệt ổn định" → khuyến nghị sản phẩm: dùng luật gần neo nhất (đơn giản, dễ giải thích).
- R-GCN vs Popularity / ngẫu nhiên, Recall@3, dòng riêng nhóm |S_u| > 3: CHỈ mô tả, không kết luận.
- Không đạt → ghi kết quả âm, không đổi K, chỉ số, tập ứng viên hay thêm seed.

### Kết quả bài đã bỏ qua (2026-12-11) — không thấy khác biệt ổn định → khuyến nghị luật gần neo nhất

Chạy một lần trên val + test (chạy lại lần 2 chỉ để sửa tiêu đề bảng — tất định, mọi số trùng). Độ phủ: val 689 warm user
· 647 có ứng viên · **91** có ≥ 1 nhãn (14%, median 39 ứng viên, 2 nhãn) · test 841 · 807 · **91** (11%, median 68, 2).
Không sinh viên nào thiếu khóa neo. Đếm val khớp lần đếm trước khi chốt.

| Hit@3 (cùng 91 sinh viên mỗi giai đoạn) | val | test |
|---|---|---|
| Gần neo nhất (lùi) — đối chứng chính | 0,275 | 0,187 |
| R-GCN (TB ± std 5 seed) | 0,246 ± 0,021 | 0,180 ± 0,023 |
| Ngẫu nhiên (kỳ vọng giải tích) | 0,272 | 0,171 |
| Popularity | 0,154 | 0,121 |

- **Tiêu chí** R-GCN − gần neo nhất (CI 95%): CI > 0 ở **0/5** seed cả val lẫn test (CI < 0: 0/5); chênh −0,055 → +0,022,
  CI rộng ~±0,11 (91 sinh viên) → **không thấy khác biệt ổn định** → khuyến nghị sản phẩm: luật gần neo nhất.
- Mô tả: R-GCN > Popularity ở 10/10 (seed × giai đoạn) nhưng CI > 0 chỉ 1/5 mỗi giai đoạn. Recall@3: gần neo nhất 0,191 /
  0,139 · R-GCN 0,132 / 0,120 · ngẫu nhiên 0,133 / 0,104 (val / test).
- Mô tả — điều đáng chú ý nhất: **không phương pháp nào vượt rõ mức ngẫu nhiên** (val: luật 0,275 ≈ ngẫu nhiên 0,272;
  R-GCN thấp hơn ngẫu nhiên một chút; Popularity thấp hẳn). Với dữ liệu xem hiện có, bài bỏ qua nào sẽ được quay lại gần
  như không đoán được bằng vị trí, độ phổ biến hay đồ thị. Lý do chọn luật là **dễ giải thích**, không phải chính xác hơn.
- Không thử luật khác (vd "bài đầu khóa trước") — ý tưởng nảy ra sau khi thấy số → vi phạm chốt trước; để Hướng phát triển.
- **Quyết định demo (2026-12-12): giữ nguyên** thẻ "Có thể bạn bỏ lỡ" (R-GCN trừ "Học tiếp"), chỉ sửa lời mô tả: nhãn
  `skipped` chỉ mô tả vị trí, không phải dự đoán nên quay lại. Lý do: thí nghiệm không cho thấy thẻ hiện tại sai mà cho
  thấy không phương pháp nào đoán được việc quay lại (kể cả luật gần neo nhất ≈ ngẫu nhiên) → thêm khối riêng theo luật
  cũng không có giá trị dự đoán.

## SASRec — mô hình biết thứ tự xem: thiết kế CHỐT 2026-12-18 (TRƯỚC khi có số)

Trạng thái: **Designed** (chưa code, chưa có số). Lệnh dự kiến: `python src/train/run.py --model sasrec --config
configs/model_sasrec.yaml --seed <s> --tag s<s>` → `python src/eval/report.py --sasrec` → artifacts/report_sasrec.md.

**Minh bạch về thời điểm.** Quyết định SAU khi đã thấy L1, cổng 0, trộn điểm và xếp lại có học → đây là lần thử thứ **4**
nhằm vượt Course-order trên cùng tập test. Khác ba lần trước: SASRec là một **mô hình mới** (không kết hợp Course-order
với R-GCN), nên không trái luật "không thử biến thể" của mục Xếp lại có học. Bù việc thử nhiều lần: TC1 dùng **CI 98,75%**
(Bonferroni 0,05/4). Báo cáo phải nêu cả bốn lần thử.

**Câu hỏi.** (1) Một mô hình *học* thứ tự xem (thay vì luật cứng theo chương) có hơn Course-order không? (2) Thứ tự xem có
phải là thông tin R-GCN còn thiếu không, tức SASRec có hơn R-GCN không? Câu (2) kiểm tra trực tiếp giải thích cho RQ3
("R-GCN không biết vị trí").

**Dữ liệu chuỗi (đo 2026-12-18, trước khi có số).** Độ dài lịch sử của warm user: val trung vị 6 (p25 3 · p75 13 · p90 26),
47,6% ≤ 5 video; test trung vị 6 (p90 23), 48,6% ≤ 5. Chuỗi ngắn là rủi ro đã biết cho SASRec.

**Mô hình** (Kang & McAuley 2018, cấu hình cố định, `configs/model_sasrec.yaml`):
- Chuỗi = video đã xem trong graph LỊCH SỬ của giai đoạn, xếp theo `edge_time` (hòa → index video), giữ 50 video cuối.
- Embedding video d = 64 + embedding vị trí học được · 2 khối self-attention nhân quả, 1 head · LayerNorm, dropout.
- Điểm(u, v) = h_cuối(u) · e_v trên MỌI video; pool, loại đã xem, chấm điểm: dùng CHUNG `evaluate.py`.
- Loss: **cross-entropy trên toàn bộ video** ở mọi vị trí của chuỗi (thay vì BCE 1 âm của bài gốc). Lý do: chỉ 4.098 video
  nên tính được softmax đầy đủ; cross-entropy được báo cáo là cải thiện SASRec rõ rệt (Klenitskiy & Vasilev 2023). Chọn
  cách mạnh hơn để không thua vì thiết lập yếu.
- Train: chuỗi từ graph train ĐẦY ĐỦ (cạnh message + nhãn = mọi lượt xem trước mốc val). Adam lr 0,001, weight_decay 0, lô
  128 sinh viên, trần 100 epoch, early stopping val R@10 (patience 10, cùng `evaluate_model`), CPU 1 luồng.
- Tham số duy nhất được chọn: **dropout ∈ {0,2; 0,5}** theo val R@10, seed 42. Rồi chạy 5 seed (42, 1, 2, 3, 4).
- Giới hạn đã biết: video chưa từng xem trong train (cold, ~14% video test) có embedding không được học, giống LightGCN.

**Chống leakage.** Chuỗi lúc chấm chỉ lấy từ graph lịch sử được truyền vào `prepare()` (val: train · test: train + val).
Test tự động: (a) mọi lượt xem trong chuỗi có thời điểm < mốc của giai đoạn, (b) thêm một cạnh "tương lai" vào graph khác
thì điểm không đổi. Test KHÔNG vào `fit()`.

**Tiêu chí** (paired bootstrap theo user, 2000 lần, mỗi seed; R@10, pool global, warm user; R-GCN = `rgcn_wd0_s{seed}`):
- **TC1 — hơn Course-order:** SASRec − Course-order, **CI 98,75%** > 0 ở ≥ 4/5 seed trên CẢ val và test → "ĐẠT: mô hình
  học thứ tự hơn luật theo chương".
- **TC2 — thứ tự là thông tin R-GCN thiếu:** SASRec − R-GCN, CI 95% > 0 ở ≥ 4/5 seed trên CẢ val và test → "ĐẠT". CI < 0
  ở ≥ 4/5 cả hai → "SASRec KÉM R-GCN". Còn lại → "không thấy khác biệt ổn định".
- Không đạt → ghi kết quả âm, **không** thử biến thể (bản lai R-GCN + SASRec, BERT4Rec, loss khác, max_len khác, thêm seed).
  Bản lai chỉ được làm nếu khai báo lại từ đầu như một thí nghiệm mới.
- Lưu ý: SASRec và R-GCN đều dừng sớm theo val → số val hơi lạc quan cho cả hai; vì vậy tiêu chí bắt buộc CẢ test.

**Mô tả (không kết luận):** bảng nhóm vị trí a–e (như mục Xếp lại có học) và nhóm độ dài lịch sử (≤ 5 · 6–20 · > 20) cho
Course-order / R-GCN / SASRec.

### Kết quả SASRec (2026-12-18) — TC1 KHÔNG ĐẠT · TC2 ĐẠT — `python src/eval/report.py --sasrec` → `artifacts/report_sasrec.md`
- Dropout chọn trên val (seed 42): 0,2 → val R@10 0,1641 · **0,5 → 0,1762** → chọn 0,5. Dừng sớm ở epoch 29–77, ~17–33 s/epoch
  (4 run song song), CPU.
- Test R@10: **Course-order 0,1992 · SASRec 0,1617 ± 0,0033 · R-GCN 0,0698 ± 0,0105** (val: 0,2156 · 0,1794 · 0,1038).
- **TC1 (SASRec − Course-order, CI 98,75%): KHÔNG ĐẠT** — chênh −0,036 (val) / −0,038 (test), CI < 0 ở 5/5 seed cả hai →
  SASRec **KÉM** Course-order rõ ràng. Lần thử thứ 4 vẫn không vượt được; theo luật chốt: không thử biến thể.
- **TC2 (SASRec − R-GCN, CI 95%): ĐẠT** — +0,076 (val) / +0,092 (test), CI > 0 ở 5/5 seed cả hai → câu hỏi 2: **phù hợp giả
  thuyết "R-GCN thiếu thứ tự xem"** (cùng lịch sử, R@10 test gấp ~2,3 lần). Không tách riêng được: SASRec khác cả kiến
  trúc lẫn loss (CE thay BPR) và không dùng concept/khóa.
- Mô tả (không kết luận), tỉ lệ cạnh GT test trúng top-10: nhóm a kế tiếp Course-order 1,00 · SASRec 0,86 · R-GCN 0,21;
  nhóm b (+2..+5) 0,95 · 0,78 · 0,20; nhóm d (phía sau/xem lại) 0 · 0,05 · 0,105 (R-GCN vẫn hơn ở đây). SASRec học được
  "bài kế tiếp" từ dữ liệu nhưng chưa chắc bằng luật biết thứ tự chương có sẵn.
- Theo độ dài lịch sử (R@10 test): ≤ 5 video (409 SV) 0,233 · 0,181 · 0,097; 6–20 (328) 0,185 · 0,156 · 0,053;
  > 20 (104) 0,113 · 0,104 · 0,016 — SASRec gần Course-order nhất khi lịch sử dài; R-GCN tụt mạnh (như W05 `recent_k`).
- Demo KHÔNG đổi (không có tiêu chí nào cho việc đưa SASRec vào demo; Course-order vẫn tốt nhất cho "Học tiếp").

## Ngoài 10 bài kế tiếp — cá nhân hóa có giá trị ở đâu: thiết kế CHỐT 2026-12-18 (TRƯỚC khi có số)
**Câu hỏi:** khi "Học tiếp" đã là 10 bài của Course-order, danh sách THỨ HAI (như thẻ "Có thể bạn bỏ lỡ") do R-GCN đưa ra có
trúng những video sinh viên thật sự xem tiếp mà 10 bài kia bỏ sót hơn các cách không học không?

**Minh bạch về thời điểm.** Câu hỏi đặt ra SAU khi đã thấy các bảng mô tả theo vị trí (L1, trộn điểm, SASRec): đã biết
Course-order top-10 trúng 0 ở nhóm d/e, R-GCN 0,105 ở nhóm d. Vì vậy (1) mốc chính KHÔNG phải Course-order top-10 (trúng 0
theo định nghĩa) mà là **Course-order tiếp tục** (bài 11–20 của chính luật: các bài xa hơn trong khóa neo, hết thì theo độ
phổ biến), (2) chấm cả val lẫn test, (3) câu hỏi khác các lần trước — Course-order GIỮ NGUYÊN danh sách chính, không bị thay
— nên dùng CI 95%; người đọc có thể tự áp ngưỡng chặt hơn từ bảng từng seed.

**Thiết lập** (model đã train, KHÔNG train lại; pool global, warm user, graph lịch sử của giai đoạn):
- N_u = top-10 Course-order. GT'_u = GT_u \ N_u. Chỉ giữ user có |GT'_u| ≥ 1 (báo số user).
- Mỗi phương pháp xếp hạng pool \ N_u (loại thêm 10 bài kia, như `exclude_next` ở demo) → L_u = top-10.
- Chỉ số: Recall'@10 = |L_u ∩ GT'_u| / |GT'_u|, trung bình theo user; paired bootstrap 2000 lần theo user, từng seed.
- Phương pháp: **R-GCN** (5 seed, model chính) · **Course-order tiếp tục** (mốc chính) · **Popularity** (không cá nhân hóa)
  · SASRec (5 seed) + Content-based chỉ MÔ TẢ.
- Kiểm tính đúng: Course-order top-10 và R-GCN top-10 trên pool đầy đủ phải ra đúng R@10 trong metrics.json.

**Tiêu chí** (mỗi tiêu chí: CI 95% > 0 ở ≥ 4/5 seed trên CẢ val lẫn test → ĐẠT; CI < 0 ≥ 4/5 cả hai → KÉM; còn lại →
"không thấy khác biệt ổn định"):
- **TC1:** R-GCN − Course-order tiếp tục.
- **TC2:** R-GCN − Popularity (cá nhân hóa có hơn danh sách chung không).
- Không đạt → ghi kết quả, KHÔNG thử biến thể (K khác, loại N_u kiểu khác, bản lai).

**Mô tả (không kết luận):** Recall' theo nhóm vị trí của cạnh GT' (c xa phía trước · d phía sau/xem lại · e khác khóa,
mức cạnh, test). Lệnh: `python src/eval/analysis.py --beyond` → `artifacts/analysis_beyond.md`.

### Kết quả ngoài 10 bài kế tiếp (2026-12-18) — TC1 KÉM · TC2 ĐẠT (~25 giây, không train lại)
- 86% cạnh GT nằm ngoài top-10 Course-order (test 3.400/3.951; 731/841 user có GT'; val 3.315/3.879, 591/689 user).
- Recall'@10 test (val): **Course-order tiếp tục 0,166 (0,213)** · SASRec 0,100 ± 0,004 (0,153) · **R-GCN 0,062 ± 0,008
  (0,088)** · Content-based 0,034 (0,042) · **Popularity 0,007 (0,014)**.
- **TC1 R-GCN − Course-order tiếp tục: KÉM** — CI < 0 ở 5/5 seed cả val lẫn test (chênh ≈ −0,10 đến −0,13). Kể cả cho
  danh sách thứ hai, "đi tiếp trong khóa" vẫn tốt hơn R-GCN: phần lớn GT' (66%) vẫn là bài xa phía trước trong khóa neo.
- **TC2 R-GCN − Popularity: ĐẠT** — CI > 0 ở 5/5 seed cả hai → cá nhân hóa bằng đồ thị hơn rõ danh sách chung.
- Mô tả (mức cạnh, test): nhóm d (xem lại) R-GCN 0,121 — cao nhất, Course-order 0 · nhóm e (khác khóa, 26% GT') mọi
  phương pháp ≤ 0,011 → **chưa phương pháp nào gợi ý được nội dung ngoài khóa đang học**.
- Kết luận cho báo cáo: giá trị riêng của R-GCN chỉ thấy ở nhóm "xem lại bài cũ" (mô tả, không phải tiêu chí); với câu
  hỏi chính, cấu trúc khóa vẫn thắng. Không thử biến thể.

## Video mới không cần train lại: thiết kế CHỐT 2026-12-18 (TRƯỚC khi có số)
**Câu hỏi:** khi trường thêm video mới (đã biết khóa + concept, chưa ai xem), có cần train lại R-GCN không? R-GCN cho mỗi
video một hàng embedding đầu vào riêng; video mới chưa có hàng đã học → cần một cách **khởi tạo** rồi để message passing
(contains/covers, sau này watched) làm phần còn lại.

**Mô phỏng.** C = video KHÔNG có cạnh watched nào trong train (message ∪ supervision) — model chưa từng thấy ai xem.
Tập node cố định nên hàng của C vẫn tồn tại và nhận gradient khi làm mẫu âm; mô phỏng "video mới" = **thay** hàng của C bằng
giá trị khởi tạo, giữ nguyên mọi tham số khác, rồi chấm như cũ (pool global, warm user, graph lịch sử, val + test). C chỉ suy
từ cạnh train → không dùng thông tin val/test. Ở test, một số video C đã có lượt xem trong val → message passing dùng được
(đúng như video mới đã có người xem, vẫn không train lại).

**Ba cách (cố định, không dò):**
- **Đã học** (mốc = model như đã báo cáo, R@10 test 0,0698).
- **Khởi tạo từ khóa** (đề xuất): trung bình hàng đã học của các video KHÔNG thuộc C cùng khóa (qua contains); không có →
  trung bình mọi video không thuộc C (báo số video dùng fallback).
- **Khởi tạo ngẫu nhiên** (cách thêm node ngây thơ): N(0; 0,1²) như lúc khởi tạo model, seed = seed model.

**Tiêu chí** (từng seed, paired bootstrap 2000 lần theo user, CI 95%, cả val lẫn test, ≥ 4/5 seed):
- **TC1 không kém hơn (non-inferiority):** khởi tạo từ khóa − đã học, cận dưới CI > −0,005 → "thêm video mới không cần
  train lại: ĐẠT". Lề 0,005 ≈ một nửa độ lệch chuẩn R@10 test giữa các seed (0,0105) — chốt trước, không đổi.
- **TC2:** khởi tạo từ khóa − ngẫu nhiên: CI > 0 → cách khởi tạo có ích; CI < 0 → kém; còn lại → "không thấy khác biệt ổn định".
- Không đạt → ghi kết quả, không thử cách khởi tạo khác (concept, trọng số, …).

**Mô tả:** số video C, % cạnh GT thuộc C, tỉ lệ cạnh GT thuộc C lọt top-10 và hạng trung vị của chúng theo từng cách.
Lệnh: `python src/eval/analysis.py --newvideo` → `artifacts/analysis_newvideo.md`. Hàm khởi tạo đặt trong `rgcn.py`
(`init_new_videos`) để serving dùng lại; unit test thêm vào `tests/test_rgcn.py`.

### Kết quả video mới (2026-12-18) — TC1 KHÔNG ĐẠT (val 3/5) · TC2 không thấy khác biệt ổn định (~16 giây)
- C = **554/4.098 video** chưa ai xem trong train (86 video dùng fallback); 192/3.951 cạnh GT test thuộc C.
- R@10 test (val): đã học 0,0698 (0,1038) · **khởi tạo từ khóa 0,0703 (0,1044)** · ngẫu nhiên 0,0699 (0,1044).
- **TC1 (không kém hơn, lề 0,005): KHÔNG ĐẠT** — test 5/5 seed đạt nhưng val chỉ 3/5 (seed 1 cận dưới −0,0050 — hụt
  sát lề; seed 3 −0,0076). Chênh TB gần 0 và dương (val +0,0006, test +0,0006): KHÔNG thấy kém đi, nhưng CI val quá rộng
  để chứng minh "không kém" trong lề đã chốt. Theo luật: không nới lề, không thử cách khác.
- **TC2 (khóa − ngẫu nhiên): không thấy khác biệt ổn định** (0/5 cả hai hướng) — trên R@10 toàn bộ, cách khởi tạo không
  tạo khác biệt đo được (C chỉ chiếm ~5% cạnh GT test).
- Mô tả (cạnh GT test thuộc C, TB 5 seed): hạng trung vị đã học 427 · **khởi tạo từ khóa 178** · ngẫu nhiên 258; lọt
  top-100 0,149 · 0,330 · 0,245; top-10 0,007 · 0,015 · 0,007. Khởi tạo từ khóa đẩy video mới lên gần hơn rõ (mô tả,
  không phải tiêu chí) — hàng "đã học" của C thực ra bị train đẩy xuống vì chỉ xuất hiện làm mẫu âm.
- Kết luận cho báo cáo: thêm video mới bằng `init_new_videos` **không làm hệ tệ đi** ở mức đo được, nhưng chưa đủ bằng
  chứng thống kê cho tuyên bố "không kém" theo lề chốt trước → trạng thái **Implemented + Tested**, chưa Validated.

## Đăng nhập + phân quyền (2026-12-12): Implemented + Tested, CHỈ phục vụ demo
Không đóng góp vào RQ; thêm để demo có hai tác nhân rõ ràng (sơ đồ use case) và để trang Quản trị — có R@10 từng sinh
viên — không mở cho mọi người. Chọn bản tối giản (B): **đăng nhập + phân quyền, KHÔNG có đăng ký** — tài khoản mới không
có lịch sử lẫn khóa đăng ký nên chỉ nhận Popularity (Kết quả A), không có gì để minh họa; đăng ký/quản lý tài khoản là
tính năng LMS (ngoài phạm vi).
- Tài khoản cố định `configs/auth.yaml`: `admin` + 20 sinh viên demo (tên = student_id). Chỉ lưu mã băm **scrypt** (n=2^14,
  r=8, p=1) + salt 16 byte riêng từng tài khoản; so sánh thời gian hằng; tên không tồn tại vẫn tốn một lần scrypt và trả
  CÙNG thông báo lỗi (không lộ tên nào có thật).
- Phiên: cookie HttpOnly, SameSite=Lax, 8 giờ = base64url(JSON {u, r, exp}) + HMAC-SHA256. Đọc được, không sửa được.
- Phân quyền ở **middleware** cho MỌI request (API + file tĩnh), mặc định cấm (`auth.decide`): công khai `/health`,
  `/login`, `/logout`, `/login.html`, `/vendor/` · sinh viên: danh sách API của trang sinh viên, MỌI giá trị `student_id`
  trong query phải là chính mình (`?student_id=a&student_id=b` cũng bị chặn) · quản trị: tất cả. Đường dẫn có `..` → 400.
- Chỉ thư viện chuẩn (hashlib, hmac, secrets) — không thêm phụ thuộc. E2E chuyển từ `--dump-dom` sang điều khiển
  Chromium qua DevTools Protocol (cần giữ cookie), đăng nhập qua form thật.
- Hạn chế: không chống dò mật khẩu (rate limit), không HTTPS, sinh viên không tự đổi mật khẩu, mật khẩu demo chung
  (2026-12-24: quản trị đặt lại mật khẩu được — mục "Quản trị vận hành" bên dưới).

## Sinh viên mới do quản trị thêm (2026-12-24): Implemented + Tested, CHƯA Validated
Mở rộng bản B ở trên (vẫn KHÔNG có tự đăng ký): **quản trị** tạo tài khoản + gán ≥ 1 khóa đăng ký (như phòng đào tạo ghi
danh vào lớp) → sinh viên đăng nhập, nhận gợi ý ngay từ đồ thị + model đã train. Không có đánh giá offline mới — căn cứ
là **Kết quả A** (sinh viên chưa có lịch sử, có đăng ký): R-GCN không hơn Popularity vững; trong pool khóa đăng ký
Popularity 0,074 > R-GCN 0,059. Chốt với sinh viên: dùng Kết quả A, không chạy đánh giá thêm.
- **Đồ thị:** node student MỚI (chỉ số ≥ 4.845) + cạnh `enrolled_in` (+ ngược) tới các khóa, thời điểm = mốc − 1, trong
  khung nhìn RIÊNG của sinh viên đó (`recommender.with_enrollments`) → embedding = vector student chung + message passing
  từ khóa (cùng cơ chế inductive như phiên "Đã xem"); KHÔNG train lại. Graph gốc + sinh viên khác không đổi (test).
- **Chiến lược** (`recommender.strategy`, áp dụng cho MỌI sinh viên chưa xem gì, kể cả trong dữ liệu):
  chưa xem + có đăng ký → `popularity_enrolled` = video xem nhiều nhất trong các khóa đã đăng ký (thẻ "Được xem nhiều trong
  khóa bạn đăng ký", lý do "N lượt xem của sinh viên khác") · "Học tiếp" = **bài mở đầu** các khóa (`course_start`, xen kẽ
  bài 1, bài 2… theo thứ tự quản trị chọn) — luật giáo trình, chưa đo · sau lượt "Đã xem" đầu tiên → Course-order + R-GCN.
  Thay quyết định 2026-12-06 ("có đăng ký mà chưa xem → vẫn R-GCN", lúc đó so với Popularity TOÀN CỤC).
- **Lưu trữ:** `data/accounts.json` (gitignored; chỉ mã băm scrypt, ghi nguyên tử; trước 2026-12-24 tên `new_students.json`).
  Mã NEW_001, NEW_002… **Không xóa, chỉ khóa**: tài khoản khóa không đăng nhập được, cookie đang mở bị từ chối ở request kế
  tiếp; quản trị vẫn xem được trang của sinh viên đó. Lượt "Đã xem" vẫn chỉ trong bộ nhớ.
- **API** (chỉ quản trị): `POST /admin/new_students` (thêm). Quản lý chung ở mục dưới.

### Quản trị vận hành: Tài khoản + Sinh viên (2026-12-24): Implemented + Tested
Trang Quản trị tách menu **Quản trị** (vận hành) và **Nghiên cứu** (Model & RQ, Explainability, Mở rộng đã thử, Dữ liệu,
Tra cứu R@10 — giữ nguyên số liệu tính từ artifacts). Không đổi model hay kết quả nào.
- **Tài khoản** (`GET /admin/accounts`): mọi tài khoản (quản trị, 20 sinh viên demo, sinh viên mới). Khóa / mở khóa MỌI
  tài khoản sinh viên (`POST /admin/accounts/{login}/lock`; quản trị không khóa được → không tự khóa mình khỏi hệ thống) ·
  đặt lại mật khẩu mọi tài khoản (`POST /admin/accounts/{login}/password`). Thay đổi trên tài khoản của `configs/auth.yaml`
  ghi vào `overrides` của `data/accounts.json` — file yaml (được commit) KHÔNG bị sửa. Cookie mang dấu 12 ký tự của mã băm
  mật khẩu → đặt lại mật khẩu thì phiên cũ hết hiệu lực ngay.
- **Sinh viên** (`GET /admin/roster`): toàn bộ 4.845 sinh viên của dữ liệu + sinh viên mới; số video đã xem, số khóa đăng
  ký, lần xem gần nhất tính trên graph phục vụ (TRƯỚC mốc — không lộ tương lai) + lượt "Đã xem" trong phiên; cách gợi ý =
  `recommender.strategy`; tài khoản gắn với mã (nếu có). Chỉ mã + số liệu học tập, KHÔNG dùng trường cá nhân của user.json.
  "Xem" mở trang sinh viên (`index.html?student=…`). Không cấp tài khoản cho sinh viên có sẵn (chốt với sinh viên).
- Trang "Bằng chứng nghiên cứu" `/admin/followups` lưu đệm ở `artifacts/admin_followups.json` (gitignored): đầu vào
  không đổi (mtime + cỡ của split, metrics/model 5 seed, config, analysis.py) → đọc file; đổi → tính lại ~2,5 phút.
- **Hạn chế:** hai sinh viên mới cùng khóa nhận CÙNG gợi ý tới khi xem video đầu tiên; không có sở thích/trình độ đầu vào
  (thêm loại quan hệ mới = phải train lại).

## Lý do cho sinh viên — lời giải thích dễ hiểu (2026-12-18): Implemented + Tested, CHƯA Validated với người dùng
Giải thích kiểu nghiên cứu (đường P1–P4, Δscore, fidelity) dành cho thầy/cô ở trang Quản trị. Sinh viên thấy tối đa 3 câu
**sự thật kiểm chứng được** trên graph lịch sử của chính họ (trước mốc phục vụ) — đây là **correctness** (câu nào cũng đúng
với dữ liệu), KHÔNG phải tuyên bố fidelity (câu đó không nói R-GCN "nghĩ" gì). `recommender.reasons`, theo thứ tự:
1. **Vị trí trong khóa** (chỉ thẻ "Có thể bạn bỏ lỡ"): bài r/n của khóa K, đang học tới bài p, đã xem w/n bài; hoặc khóa đã
   đăng ký chưa xem bài nào; hoặc khóa chưa học ("mở rộng sang nội dung mới").
2. **Bạn học có lịch sử chung:** số sinh viên khác đã xem ≥ 1 bài chung với bạn rồi xem bài này SAU đó (lần xem đầu), kèm
   một bài chung ví dụ (bài chung phổ biến nhất, hòa → index nhỏ). Đếm = 0 → không hiện câu này.
3. **Cùng chủ đề:** lấy từ đường P1 đang hiển thị ("cùng chủ đề «c» với bài «A» bạn đã xem").
- Thẻ "Học tiếp": nếu mức phủ bài gần nhất < 0,5 → ghi chú "bạn mới xem khoảng X% bài …" (không thể là lý do gợi ý vì
  video đã xem bị loại khỏi pool).
- Sinh viên KHÔNG thấy điểm, hạng, P1–P4, thẻ đồ thị; quản trị thấy thêm hộp "Chi tiết (nghiên cứu)".
- Test (`test_api.py`): mọi số trong câu khớp đếm brute-force trên lịch sử; không có từ chuyên môn (P1–P4, concept, node,
  R-GCN, điểm…); E2E: sinh viên thấy lý do, không thấy hộp nghiên cứu + đồ thị.
- Chưa đo sinh viên có hiểu/tin hơn không (không làm khảo sát — quyết định 2026-12-18).

## Hướng phát triển (cập nhật 2026-12-18)
- **Áp dụng với CSDL trường:** lịch sử xem + đăng ký + chương trình học từ LMS/CSDL thật thay MOOCCubeX; cùng khung
  đánh giá theo thời gian, cùng kiểm leakage.
- **Điểm bài tập theo chương:** MOOCCubeX có `problem.json` (exercise_id, vị trí) và `exercise-problem.txt`, nhưng điểm
  từng sinh viên chỉ nằm ở `user-problem.json` (21 GB) — vượt giới hạn máy/thời gian, chưa dùng. Với CSDL trường, lý do
  "bạn làm sai bài tập chương X" là hướng tự nhiên nhất.
- **Quan hệ tiên quyết:** nhãn prerequisite chỉ phủ 0,31% → chưa đủ làm lý do; cần nhãn từ giảng viên.
- **Tầng 2 biết vị trí** (mô hình khác LTR tuyến tính), **khảo sát người dùng** về lý do — chưa làm.

## Giới hạn đã biết (nêu rõ trong báo cáo)
- **Explainability đo trên 100 user × top-5 (seed 42) + 50 user × top-5 cho seed 1–4** (cùng một mẫu user → biến
  thiên giữa seed là do MODEL, không đo biến thiên do chọn user; chỉ giai đoạn test). Giải thích là
  MỘT đường, đo bằng xóa cạnh (deletion) — không đo được tương tác giữa nhiều đường, không phải giải thích nhân quả.
- **Không có tín hiệu đúng/sai** của sinh viên (bỏ question khỏi Vòng 1).
- **Một học kỳ** (thu 2020, 3 tháng) → kết luận không tự động tổng quát sang học kỳ khác.
  Học kỳ xuân (danh mục chỉ 114 video) để dành thí nghiệm phụ.
- **Chỉ warm users** (841/1.455 user test, 57,8%; 614 user chưa có lịch sử bị loại) → bảng chính không đại diện cho sinh viên mới;
  chấm riêng ở "Kết quả A": R-GCN không hơn Popularity vững với sinh viên mới, kém rõ khi không có cả đăng ký. Tập test nhỏ → độ dao động cao.
- **Có item cold-start:** 14,4% cạnh đáp án test (434/2.298 video, 18,9%) là video chưa xuất hiện trong đồ thị train.
  Đã chốt (2026-11-11): GIỮ trong candidate pool global — chỉ model dùng concept/course gợi ý được.
- **Ngưỡng user ≥5 video đếm trên cả cửa sổ** (trước split) → dùng nhẹ thông tin giai đoạn
  test để chọn user (dạng leakage tiền xử lý, Ji et al. TOIS). Chọn vì đơn giản và phổ biến;
  cách chặt hơn (chỉ đếm trong train) để dành nếu cần kiểm tra độ nhạy.
- **Múi giờ:** ranh giới cửa sổ cắt theo giờ người học (Asia/Shanghai, `configs/data.yaml`).
  `ts` lưu Unix giây nên split không phụ thuộc múi giờ.

- **Tên hiển thị ở demo là BẢN DỊCH MÁY** (Claude, 3.768 đoạn, `src/serving/translations_vi.csv`) — MỌI tên video
  (2026-12-14, 4.098 video) + mọi khóa + concept của 20 sinh viên demo; concept khác (~23 nghìn đoạn) vẫn hiện tiếng
  Trung trong lý do P1. Có thể sai ở thuật ngữ / concept nhiễu (đánh dấu `[mảnh]`). Chỉ đổi
  hiển thị: graph, model, thứ hạng, mọi số đo KHÔNG phụ thuộc bản dịch.

## Ngoài phạm vi
Online learning, retraining tự động, A/B test, feedback loop, LMS thật, dữ liệu
người dùng thật, khẳng định nhân quả lên điểm số, gợi ý document làm target, LLM.

## Dữ liệu
MOOCCubeX (bộ mooccube2), lọc Computer Science subset. License GPL-3.0.
Trích dẫn: Yu et al., MOOCCubeX, CIKM 2021.
Lưu ý chất lượng: concept trích tự động (nhiễu — kiểm mẫu tay); prerequisite CS
trộn nhãn thủ công và nhãn máy (tách riêng, ưu tiên nhãn thủ công).
