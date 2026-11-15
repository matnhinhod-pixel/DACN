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
  **5 seeds**, mean±std + bootstrap CI (chỉ ~487 warm user test). **Chỉ chấm warm users** (user test có lịch sử trong train);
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
  lẫn test. Có ích cả ở user không dính cold-item (0,072 vs 0,041). Lưu ý: hard negative vẫn dùng `contains`
  khi train (giữ quy trình train) → chỉ ĐẦU VÀO model khác.
- **RQ2 (5 seed):** tách quan hệ CÓ ÍCH — R-GCN 0,070 vs homogeneous 0,032, paired +0,037 [0,029–0,046].
  Giả thuyết cơ chế: mean gộp chung khiến ~17 concept/video lấn át tín hiệu người xem.
- **RQ1 + RQ2:** homogeneous trên graph đầy đủ (0,032) ≤ chỉ S–V (0,039) → thêm concept/course mà gộp chung quan
  hệ thì không được gì; thông tin dị thể chỉ có ích khi mô hình hóa theo từng quan hệ.
- **RQ3 (5 seed): R-GCN THUA Course-order rõ** ở mọi nhóm (test 0,070 vs 0,199; Course-order hơn ở 256 user,
  R-GCN hơn ở 124). Chi tiết theo nhóm + giải thích: phân tích W05 #10.
- **LightGCN:** val ngang R-GCN (0,103 vs 0,104), test R-GCN hơn nhỏ nhưng có ý nghĩa (+0,014 [0,006–0,023]).
  Giả thuyết khoảng cách val→test: kiểm ở W05 #10.

## Xử lý nhiễu concept
Kiểm tay 50 cặp concept–video (AI chấm): Sai 34%, chủ yếu từ chung chung gắn với rất nhiều
video. Bỏ concept có > 100 video (0,5% concept, 40% cạnh covers) → Sai còn 15%. Ngưỡng chọn
trên chính mẫu đó → kiểm bằng ablation (không lọc / 100 / bỏ covers). Chi tiết: `data_dictionary.md`.

## Explainability (hai mức)
- **Correctness:** đường giải thích có thật trong train graph.
- **Fidelity:** deletion test — xóa cạnh trong đường, đo điểm tụt.
Không tuyên bố "faithful" nếu chưa đo fidelity.

## Giới hạn đã biết (nêu rõ trong báo cáo)
- **Không có tín hiệu đúng/sai** của sinh viên (bỏ question khỏi Vòng 1).
- **Một học kỳ** (thu 2020, 3 tháng) → kết luận không tự động tổng quát sang học kỳ khác.
  Học kỳ xuân (danh mục chỉ 114 video) để dành thí nghiệm phụ.
- **Chỉ warm users** (~487 user test, 33,5%) → số liệu không đại diện cho sinh viên mới;
  cold-start user nằm ngoài phạm vi đánh giá chính. Tập test nhỏ → độ dao động cao.
- **Có item cold-start:** ~14% video trong test chưa xuất hiện trong train. Chốt ở W03 có đưa
  vào candidate pool không (đề xuất: có — chỉ model dùng concept/course gợi ý được).
- **Ngưỡng user ≥5 video đếm trên cả cửa sổ** (trước split) → dùng nhẹ thông tin giai đoạn
  test để chọn user (dạng leakage tiền xử lý, Ji et al. TOIS). Chọn vì đơn giản và phổ biến;
  cách chặt hơn (chỉ đếm trong train) để dành nếu cần kiểm tra độ nhạy.
- **Múi giờ:** ranh giới cửa sổ cắt theo giờ người học (Asia/Shanghai, `configs/data.yaml`).
  `ts` lưu Unix giây nên split không phụ thuộc múi giờ.

## Ngoài phạm vi
Online learning, retraining tự động, A/B test, feedback loop, LMS thật, dữ liệu
người dùng thật, khẳng định nhân quả lên điểm số, gợi ý document làm target, LLM.

## Dữ liệu
MOOCCubeX (bộ mooccube2), lọc Computer Science subset. License GPL-3.0.
Trích dẫn: Yu et al., MOOCCubeX, CIKM 2021.
Lưu ý chất lượng: concept trích tự động (nhiễu — kiểm mẫu tay); prerequisite CS
trộn nhãn thủ công và nhãn máy (tách riêng, ưu tiên nhãn thủ công).
