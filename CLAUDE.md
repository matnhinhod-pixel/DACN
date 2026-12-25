# CLAUDE.md — Hướng dẫn cho Claude Code làm việc trong repo này

> Đọc file này trước khi sửa bất cứ thứ gì. Trả lời bằng **tiếng Việt**, giữ thuật ngữ tiếng Anh cần thiết.

## 1. Dự án là gì

**Đồ án chuyên ngành (1 sinh viên năm 4).** Hệ gợi ý video học tiếp theo trên MOOC
bằng **Heterogeneous Graph Neural Network (R-GCN)**, có giải thích kiểm chứng được.

- **Bài toán:** Top-K next-resource recommendation — xếp hạng video/tài nguyên học tiếp
  theo cho một sinh viên, dựa trên lịch sử tương tác + heterogeneous graph.
- **Giá trị:** đây là **research prototype**, không phải sản phẩm thị trường. Điểm cốt lõi
  là *phương pháp và bằng chứng* (R-GCN có thật sự vượt baseline không, trong điều kiện nào).
- **Dataset:** MOOCCubeX (bundle mooccube2), **Computer Science subset**. License GPL-3.0.
- **Ngôn ngữ/stack:** Python 3, PyTorch + PyTorch Geometric, DuckDB/Polars (ETL), FastAPI (serving).

## 2. Ràng buộc phần cứng — QUYẾT ĐỊNH MỌI THỨ

- Máy: Dell Vostro 5510, i5-11320H, **8 GB RAM, KHÔNG GPU CUDA** (Intel Iris Xe), Ubuntu.
- Hệ quả bắt buộc:
  - **ETL phải streaming/chunk** (DuckDB → Parquet). KHÔNG `pd.read_json` cả file thô vào RAM.
  - **Train chạy local trên CPU** (graph nhỏ: R-GCN ~5 s/epoch, ~1 GB RAM). Kế hoạch cũ đẩy lên Kaggle
    không còn dùng; version trong `requirements.txt` vẫn giữ pin.
  - Tái lập: `train.deterministic: true` (CPU 1 luồng).
- Khi đề xuất code: luôn cân nhắc peak RAM. `make -f tasks.mk etl` đã kẹp `/usr/bin/time -v` để đo.

## 3. Nguyên tắc cốt lõi — CHỐNG VIBE-CODE (đọc kỹ)

Ban đầu các file nặng phương pháp là **stub có chủ đích** để sinh viên tự viết. Ngày 2026-11-10 sinh viên
chọn **mức C (AI viết) cho tất cả**; nay mọi file trong `src/` đã được hiện thực, không còn stub.
Điều vẫn giữ nguyên:
- Với phần nặng phương pháp (split, evaluate, rgcn, explain): **giải thích phương pháp trước**, kèm câu hỏi
  tự kiểm để sinh viên bảo vệ được.
- Đổi một biến mỗi run, chọn theo val, không nhìn test; chốt tiêu chí TRƯỚC khi có số.
- **Hỏi trước khi tạo file mới.** Tải về > 100 MB thì dừng và hỏi.

Test: `tests/test_{metrics,split_leakage,evaluate,rgcn,sasrec,explain,api}.py` — **134 pass** (2026-12-24; E2E cần
Chromium, test dùng dữ liệu thật skip nếu thiếu `data/`).

## 4. Quy ước làm việc

- **Config tách khỏi code.** Mọi tham số nằm trong `configs/*.yaml` (data, graph, split, model_rgcn).
  Đổi thí nghiệm = sửa YAML, KHÔNG hardcode trong `.py`.
- **Một model = một class kế thừa `BaseRecommender`** (fit + score). Đăng ký trong `MODEL_REGISTRY` ở `src/train/run.py`.
- **Đánh giá dùng CHUNG một khung** (`src/eval/`) cho mọi model: cùng candidate pool, ground truth, filtering.
  Dùng **full ranking**, KHÔNG sampled metrics (Krichene & Rendle 2020).
- **Leakage là kẻ thù số 1.** Số liệu đẹp bất thường → nghi leakage trước tiên.
  `tests/test_split_leakage.py` phải LUÔN pass; không được nới lỏng để cho qua.
- Phân biệt trạng thái rõ ràng khi báo cáo: **Proposed → Designed → Implemented → Tested → Validated.**
  Không gọi thứ chưa đo là "đã hoạt động". Không bịa số node/edge, paper, hay kết quả.

## 5. Lệnh hay dùng

Makefile tên là **`tasks.mk`** (tên "Makefile" bị công cụ chặn). Chạy kèm `-f tasks.mk`,
hoặc đổi tên một lần: `mv tasks.mk Makefile` rồi dùng `make <target>` như README.

```bash
make -f tasks.mk setup      # tạo .venv + torch CPU + requirements
make -f tasks.mk test       # pytest -v  (leakage BẮT BUỘC pass)
make -f tasks.mk etl        # lọc CS subset -> Parquet, đo peak RAM
make -f tasks.mk graph      # build HeteroData + temporal split
make -f tasks.mk baseline   # Popularity + Course-order + Content-based qua khung eval
make -f tasks.mk train-l1   # train lại 4 GNN bảng L1 × 5 seed (~1 giờ; L1_TAG=… để không ghi đè)
make -f tasks.mk repro      # R-GCN seed 42 → rgcn_repro_s42, so R@10 với rgcn_wd0_s42
make -f tasks.mk report     # bảng L1 từ artifacts (report-final: Holm + kiểm số liệu docs)
make -f tasks.mk api        # FastAPI + web tại 127.0.0.1:8000
```

## 6. Cấu trúc thư mục

```
configs/      tham số YAML (data, graph, split, model_rgcn)
src/etl/      lọc dữ liệu + build graph (streaming, an toàn 8GB)
src/graph/    schema + temporal split (chống leakage) + sampling
src/models/   base.py (interface) + baselines + lightgcn.py + rgcn.py
src/eval/     metrics + evaluate + explain + report + analysis
src/train/    trainer + run.py (MODEL_REGISTRY, entrypoint)
src/serving/  api.py (FastAPI) + recommender + db + translate
frontend/     index.html + admin.html + vendor/ (xem frontend/README.md)
tests/        xem mục 3 (test_split_leakage BẮT BUỘC pass)
docs/         methodology.md (RQ1-4 + mở rộng), architecture.md
data/         (gitignored, trừ data_dictionary.md)
notebooks/    eda.ipynb, kaggle_train.ipynb — khung trống, KHÔNG dùng
artifacts/    output train local (model.pt gitignored, giữ metrics.json + báo cáo .md)
```

## 7. Research Questions (xem docs/methodology.md)

- **RQ1:** Thông tin dị thể (concept, course) có ích không? (R-GCN đầy đủ vs chỉ student–video).
  → CÓ (5/5 seed); phần do NỘI DUNG quan hệ chỉ là xu hướng (đồ thị xáo trộn: test 3/5, 2026-12-10).
- **RQ2:** Message passing theo từng quan hệ (R-GCN) vs gộp chung (GCN homogeneous — đối chứng).
- **RQ3:** R-GCN vs Course-order (baseline tuần tự MẠNH), chia theo nhóm sinh viên.
- **RQ4 (mở rộng, chốt 2026-12-06):** tách `watched` thành xem kỹ / xem lướt (mức phủ ≥ 0,5) có giúp không → **KHÔNG** (2026-12-06).

Baselines bắt buộc: Popularity, Content-based, **Course-order (mạnh, đừng coi thường)**,
LightGCN, + GCN homogeneous làm đối chứng.

## 8. Trạng thái & việc tiếp theo

- **Đã xong:** khung thư mục, khung đánh giá (metrics + tests pass), configs, docs, interface.
  Môi trường local pin theo Kaggle (torch 2.11, PyG 2.8.1); Kaggle CLI kết nối được.
- **W02 — đã chốt dữ liệu (2026-11-07), GO có điều kiện:**
  - user-video CÓ timestamp (`seq[].segment[].local_start_time`, Unix giây, 100%).
  - Log dùng `video_id` V_xxx; concept dùng `ccid` → BẮT BUỘC nối qua `video_id-ccid.txt`.
  - Graph Vòng 1 = student, video(ccid), concept, course. `question` xuống Vòng 2.
  - Phạm vi: **học kỳ THU 08–10/2020** (đổi 2026-11-08 — xuân chỉ có 114 video CS);
    đánh giá chỉ warm users (ước tính W02 ~487; sau split thật: 841 user test → 5 seeds + bootstrap CI). Chi tiết: `docs/methodology.md`.
  - `data/raw/` đã đủ file Vòng 1, gồm `user-video.json` (3,2G) và `user.json` (807M).
- **ETL bước 1 xong (2026-11-08):** `src/etl/filter_cs.py` (sinh viên chọn mức C — AI viết)
  → `data/interim/interactions.parquet`: **4.845 user · 4.098 video · 63.212 cạnh**; 15 giây,
  peak RAM ~4 GB. `max_object_size` phải để 32 MB (256 MB gây OOM). Số thật trong `data_dictionary.md`.
- **Mức code: sinh viên chọn C (AI viết) cho TẤT CẢ stub (2026-11-10)** — vẫn giải thích
  phương pháp trước + câu hỏi tự kiểm cho file nặng phương pháp (split, evaluate, rgcn).
- **W02 khép (2026-11-10):** prerequisite (0,31% nhãn thủ công, 475 cạnh trong phạm vi), nhiễu
  concept (Sai 34% → lọc degree >100 còn 15%, `graph.yaml: max_concept_degree`), `user.json`
  (enroll_time = giờ Bắc Kinh, phủ 83,4% user; pool theo khóa đăng ký → trần Recall ~84%).
- **`build_edges.py` xong:** `data/interim/edges/` covers 127.146 · contains 9.290 (122 khóa) ·
  enrolled 15.656. Cạnh dùng **ID gốc**; đổi sang index ở `build_graph.py`. Lọc concept degree
  ở build_graph; cắt enroll_ts < mốc train ở split.py. `make -f tasks.mk etl` chạy cả hai bước.
- **`build_nodes.py` xong:** `data/processed/id_maps.json` + `data/interim/nodes/` — student 4.845 ·
  video 4.098 · concept 25.453 (giữ đủ, id ổn định qua ablation) · course 122. Chỉ thông tin tĩnh.
- **`build_graph.py` xong:** `data/processed/hetero_graph.pt` (3,45 MB) — graph đầy đủ CHƯA split,
  **chỉ cạnh xuôi** (cạnh ngược thêm SAU split để bản ngược của cạnh test không lọt vào graph).
  watched + enrolled_in có `edge_time`; contains có `edge_attr`=chapter_rank; covers đã lọc degree ≤100.
  Tên node/cạnh import từ `src/graph/schema.py` (một nguồn).
- **`split.py` xong (2026-11-10):** `data/processed/splits/split.pt` — mốc toàn cục 70/15/15,
  message/supervision ngẫu nhiên seed 42, graph lịch sử riêng cho train/val/test (test = train+val,
  chốt với sinh viên), cạnh ngược thêm sau cắt. Warm test 841 user / 3.951 cạnh.
  **Tests: 18 pass, 0 skip** (test split thật skip nếu thiếu data/). Đã thử gây leakage có chủ đích → bị chặn.
- **Cổng go/no-go W03: ĐẠT** (HeteroData Vòng 1 + split sạch), sớm ~8 ngày.
- **W04 — khung đánh giá + baseline (2026-11-11):**
  - Interface mới (`base.py`, tương thích ngược): `fit(train_graph)` → `prepare(history_graph)` →
    `score_batch(users)` [B, N]. Model không biết pool.
  - `sampling.py`: pool = mask có registry — **global (chính)** + **enrolled_courses (phụ, trần 0,828)**;
    luôn loại video đã xem; giữ item cold-start. `sample_negatives` cho BPR.
  - `evaluate.py`: chấm theo lô, sort ổn định, CI bootstrap, lưu `per_user_<phase>.parquet`.
  - `run.py` → `artifacts/<model>/metrics.json` + 1 dòng `experiment_log.md`. `make -f tasks.mk baseline`.
  - **Test (pool global): Popularity R@10 0,0073 · Course-order R@10 0,1992** (mốc phải vượt).
  - Tests: **29 pass** (thêm `tests/test_evaluate.py`).
  - Bài học: gán tensor theo chỉ số TRÙNG (`a[idx] = b`) không xác định thứ tự → dùng scatter_reduce.
- **R-GCN prototype xong (2026-11-13) — cổng go/no-go W04 ĐẠT:**
  - `rgcn.py`: RGCNConv 2 lớp, 8 quan hệ, student = vector chung + message passing (aggregate);
    cờ `model.homogeneous: true` = đối chứng RQ2 (cùng code, 1 quan hệ). `uses_validation=True`
    → run.py truyền val cho early stopping (test KHÔNG vào fit).
  - `trainer.py`: BPR, `sample_negatives`, early stopping val R@10. **Train local CPU ~4,8 s/epoch,
    RAM ~1 GB** → Kaggle chưa cần (để dành tuning/nhiều seed).
  - **Tái lập:** `train.deterministic: true` (CPU 1 luồng) — nhiều luồng làm cùng seed lệch R@10 ±0,02.
  - **Test (pool global): R-GCN R@10 0,0668 [0,054–0,081]** — 9× Popularity, ~1/3 Course-order (0,1992).
  - Tests: **36 pass** (thêm `tests/test_rgcn.py`). `run.py` có `--epochs --seed --tag`.
- **W05 (2026-11-13):** bước 1 hard negative cùng khóa (`train.hard_neg_ratio: 0.2`, GIỮ — val R@10
  0,0982±0,005 vs 0,0899, 3 seed) · bước 2 `model.next_in_course` (ÂM, mặc định false). `run.py --set k=v`
  ghi đè config. Tests **41 pass**. Giả thuyết còn lại: thiếu thứ tự THỜI GIAN của user (video gần nhất).
- **W05 (2026-11-14):** `model.recent_k` (ÂM; phát hiện R-GCN tụt 0,150 → 0,013 khi lịch sử dài) ·
  tuning lr/dropout trong nhiễu → **cấu hình CHỐT** (h64, 2 lớp, dropout 0.3, lr 0.005, hard_neg 0.2) ·
  `content_based.py` xong (test R@10 0,0466) · **RQ2 sơ bộ: R-GCN 0,069 vs GCN homogeneous 0,034**,
  paired bootstrap +0,035 [0,026–0,046]. Tests **45 pass**.
- **W05 (2026-11-14):** `model.relations` (RQ1: `[watched]` → test 0,043) · `lightgcn.py` xong (chung Trainer,
  test đối chiếu PyG) · **weight_decay 1e-4 → 0 cho MỌI GNN** (LightGCN val 0,052 → 0,103; R-GCN 0,098 → 0,102)
  · trần epochs 50 → 100. Test R@10 (3 seed): R-GCN 0,0745 · LightGCN 0,054 · chỉ S–V 0,043 · homogeneous
  0,035. Bảng đầy đủ: `docs/methodology.md`. Tests **48 pass**.
- **W05 XONG — L1 KHÓA (2026-11-15):** 5 seed; `src/eval/report.py` (`make -f tasks.mk report` → artifacts/report_L1.md)
  + `src/eval/analysis.py` (`make -f tasks.mk analysis`, nạp model.pt, kiểm R@10 khớp metrics.json → artifacts/
  analysis_W05.md). Test R@10: R-GCN 0,0698±0,0105 · LightGCN 0,0557 · Content 0,0466 · chỉ S–V 0,0388 ·
  homogeneous 0,0324 · Course-order 0,1992. **RQ1 CÓ · RQ2 CÓ** (5/5 seed, val + test) · **RQ3 KHÔNG**: 71% GT
  nằm phía trước trong cùng khóa → Course-order (10 video kế tiếp) gần như trúng trọn; R-GCN không biết vị trí
  hiện tại trong khóa. R-GCN ≈ LightGCN trên val; hơn trên test nhờ student inductive (user có lịch sử mới).
- **W06 — Explainability, L2 (2026-11-15 → 11-22):** `src/eval/explain.py` (thiết kế chốt TRƯỚC khi có số:
  `docs/methodology.md` mục Explainability). Đường P1 concept · P2 cùng khóa · P3 khóa đăng ký · P4 cộng tác (≤ 3 bước)
  trên graph lịch sử của giai đoạn. Lệnh: `make -f tasks.mk explain` → `explain-sanity` → `explain-compare` →
  `explain-best` (seed khác: `RUN=rgcn_wd0_s1 TAG=_s1 EXPLAIN_ARGS="--n-users 50 --no-rank"`). Fidelity ~1 giờ CPU/lần,
  lưu dần + chạy tiếp được; chạy nền bằng `nohup setsid` (phiên Claude kết thúc giết tiến trình con).
  - Correctness: 4.213 đường, **0 sai**; 95,8% gợi ý có đường.
  - Fidelity (xóa đường, cả hai chiều): % faithful 63% (đối chứng chính) / 34% (chặt, khớp vị trí). **Sanity check
    (model CHƯA train) đã 43% / 27%** → ngưỡng 10% so sánh sai; phần học được = **+20,6 / +6,5 điểm %** (CI không chứa 0)
    → **partial fidelity**, KHÔNG gọi "faithful" không điều kiện.
  - Đường tốt nhất (Δscore lớn nhất) 95% nhưng chưa train cũng 89% (thiên lệch chọn lọc) → chỉ phần chênh +6,5 là bằng
    chứng. P2/P3 giải thích "vì sao KHÓA này", không phải "vì sao VIDEO này" (40% giảm điểm mà hạng không tụt).
  - **Vững qua 5 seed** (2026-11-24, `explain.py --seeds` → artifacts/explain_W06_seeds.md; seed 1–4: 50 user, bỏ Δrank):
    chênh +19,7 ± 2,3 (chính) / +8,0 ± 1,7 (chặt), CI > 0 ở **5/5 seed** · đường tốt nhất +5,2 ± 2,9, chỉ 3/5.
  - Tests **65 pass** (thêm `tests/test_explain.py`).
- **W06 XONG — cổng cuối W06 ĐẠT (2026-11-24):** L1 + L2 vững, sớm ~2 tuần. Sinh viên chọn **hướng A**: W07 demo
  TRƯỚC, L3 SAU (giới hạn thời gian; L3 cắt đầu tiên nếu trễ).
- **W07 (2026-11-25):** `src/serving/` xong — `recommender.py` (top-K = evaluate, 0/100 lệch W06), `db.py` (DuckDB
  chỉ đọc, cắt theo mốc graph phục vụ t_val — chống leakage), `api.py` (/recommend, /profile, /students; nạp lười),
  `translate.py` + `translations_vi.csv` (dịch máy, chỉ hiển thị; 2026-12-14: 3.768 đoạn — MỌI tên video + khóa;
  concept ngoài 20 sinh viên demo còn tiếng Trung).
- **Frontend (2026-11-26):** `frontend/index.html` (HTML + JS thuần + Bootstrap vendor, offline) phục vụ tại `/` bởi
  `api.py` (mount CUỐI file). `make -f tasks.mk api` → http://127.0.0.1:8000/ (`?student=…&zh=1`).
- **E2E (2026-11-26):** `tests/test_api.py -k e2e` — uvicorn thật + Chromium headless; UI top-5 = evaluate.
- **W09 ablation (2026-11-27):** `make -f tasks.mk ablation` / `ablation-graph` / `ablation-nofilter`, bảng
  `python src/eval/report.py --ablation` → artifacts/report_W09_ablation.md. Test R@10: đầy đủ 0,0698 · **bỏ contains
  0,0438 (đóng góp riêng duy nhất đạt tiêu chí)** · bỏ covers 0,0614 · bỏ enrolled 0,0656 · không lọc concept 0,0683
  (không khác biệt). Giả thuyết "covers cứu video cold" SAI. Prerequisite không có trong graph → bỏ khỏi W09.
- **W09 việc 4 (2026-11-27):** `python src/eval/analysis.py --ablation` → artifacts/analysis_W09.md. Cold-start nhờ `contains`;
  nhóm lịch sử hiếm người xem R-GCN 0,080 (cao nhất; chỉ S–V 0,010); R-GCN ∪ Course-order chỉ +1,3 điểm % (mức cạnh).
- **W09 việc 5 (2026-11-27):** `make -f tasks.mk report-final` → artifacts/report_final.md — Holm trên 10 so sánh, mọi kết
  luận giữ nguyên (RQ1/RQ2 HƠN, RQ3 KÉM, contains có đóng góp); kiểm thống nhất 18/18 số liệu docs ↔ artifacts.
- **Giao diện (2026-11-29):** `frontend/index.html` — dashboard theo bố cục + màu Mazer, font Nunito ở
  `frontend/vendor/nunito/` (OFL); chỉ có trang Tổng quan của sinh viên, mục Quản trị còn "sắp có".
  Thẻ **Đồ thị giải thích** (Cytoscape.js 3.34.4, `frontend/vendor/cytoscape.min.js`, MIT) vẽ đường P1–P4 của top-5 từ
  `via_nodes` (API thêm tên node trung gian). **Trang Quản trị** `frontend/admin.html` (Model & RQ + Explainability) đọc
  `GET /admin/summary` — tính lại từ artifacts bằng chính hàm của report.py / explain.py. Thêm mục **Dữ liệu**
  (`/admin/data`: thống kê đồ thị + 5 kiểm tra leakage chạy lại trên split.pt) và **Tra cứu sinh viên** (`/admin/students`:
  R@10 từng sinh viên test). Không còn mục "sắp có". Tests **86 pass**.
- **Kiểm tra bổ sung (2026-12-03, methodology.md, tiêu chí chốt trước):** A sinh viên mới (`analysis.py --cold`): R-GCN không
  hơn Popularity vững (có đăng ký), KÉM rõ khi không có gì · B RQ2 cân tham số (`rgcn_b1_wd0_s*`, `num_bases: 1`): vẫn
  HƠN homogeneous → không do số tham số · C tune LightGCN (`report.py --extra`): không giá trị nào thắng 3/3 → giữ.
- **Làm chắc (2026-12-06):** `tasks.mk` thêm `train-l1`, `repro` · chạy lại R-GCN seed 42 từ commit sạch d16e03f → R@10
  val/test **trùng từng chữ số** · demo: không xem + không đăng ký → Popularity (`recommender.strategy`, 379 sinh viên;
  theo Kết quả A). Tests **87 pass**.
- **Kế hoạch tiếp (chốt với sinh viên 2026-12-06):** GĐ2 năng lực xấp xỉ từ hành vi xem (RQ4, dữ liệu sẵn trong
  `user-video.json`: start/end_point, speed) → GĐ3 gợi ý theo mục tiêu + lộ trình (chỉ demo, Implemented chưa Validated)
  → GĐ4 tùy chọn (cổng 0 hệ hai tầng / attention / khảo sát nhỏ) → GĐ5 báo cáo W10. Cắt khi trễ: GĐ4 → GĐ3 → GĐ2.
- **GĐ2 (2026-12-06):** 2.2 thiết kế RQ4 chốt (methodology.md) · 2.3 xong: `filter_cs.py` ghi thêm
  `data/interim/watch_segments.parquet`; `split.py` gắn `coverage` vào watched (mỗi graph một mốc, `configs/split.yaml`);
  split tạo lại trùng 100%, repro trùng mọi số; test chống leakage coverage (dữ liệu giả + thật). Bản sao lưu cũ:
  `data/backup_20261206/`. 2.5 cờ `model.watch_split` (rgcn.py `split_watched`, 10 quan hệ; `make -f tasks.mk train-rq4`)
  · 2.6 `report.py --rq4` → artifacts/report_RQ4.md: test R@10 0,0638 vs 0,0698, CI>0 0/5 seed (val + test) →
  **RQ4 KHÔNG ĐẠT** ("không thấy khác biệt ổn định", hướng hơi âm) → 2.7 demo KHÔNG làm. Tests **94 pass**.
- **GĐ3 (2026-12-06) — Implemented, CHƯA Validated:** lộ trình theo mục tiêu = khóa X (+ video đích). `recommender.py`
  `learning_path` (vị trí = video xem gần nhất trong khóa như Course-order; phần còn lại > L=10 → top-L điểm R-GCN,
  xếp lại theo chương), API `/courses` `/path`, thẻ "Lộ trình theo mục tiêu" ở index.html. Thiết kế: methodology.md
  "GĐ3". Tên video đã dịch hết (2026-12-14); tên concept ngoài 20 sinh viên demo còn tiếng Trung.
- **GĐ4 cổng 0 (2026-12-06) — KHÔNG ĐẠT:** `analysis.py --gate0` (chỉ val, không train lại): Course-order top-100 →
  R-GCN xếp lại R@10 0,176 ± 0,007 < Course-order 0,216 (CI<0 5/5 seed); trần Recall@100 0,64. → không làm 4.2 hệ hai
  tầng; "tầng 2 biết vị trí" vào Hướng phát triển. Attention (4.3) / khảo sát (4.4): chưa quyết.
- **Hướng ứng dụng (2026-12-06) — Implemented + Tested, CHƯA Validated** (methodology.md "Hướng ứng dụng"): thẻ "Học tiếp"
  = Course-order (`/next`) · "Có thể bạn bỏ lỡ" = R-GCN trừ "Học tiếp" (`/recommend?exclude_next=true`, kèm `context`
  skipped/ahead/new) · phiên "Đã xem" (`/session`) thêm cạnh vào graph RIÊNG sinh viên → tính lại embedding ~0,5 s, không
  train, chỉ trong bộ nhớ · một lý do chính theo `PRIMARY_ORDER` (P4, P1, P3, P2) + "Xem thêm".
- **Trực quan hóa Quản trị (2026-12-09, nhánh `sub`) — Implemented + Tested, chỉ mô tả** (methodology.md "Trang Quản
  trị"; 2026-12-11 thêm đồ thị xáo trộn + trộn điểm vào "Mở rộng đã thử" và ghi chú thẻ RQ1): `/admin/compare` "So với thực tế" (top-10 Popularity / Course-order / R-GCN cạnh video thật xem tiếp, ✓ trúng;
  khớp per_user_test.parquet) · nhóm theo độ phổ biến lịch sử (Course-order hơn R-GCN ở MỌI nhóm) · `/admin/extensions`
  "Mở rộng đã thử" (CI từng seed RQ4 + cổng 0). `report.seed_diffs`, `analysis.gate0_compute` tách ra để API dùng lại.
  2026-12-12: `/admin/followups` (tải riêng, ~3–4 phút lần đầu) → thẻ "Xếp lại có học" + "Bài đã bỏ qua" (gọi
  `analysis.ltr_compute` / `skipped_compute`, `analysis.ltr_verdict` tách ra); thẻ RQ3 thêm ghi chú nhóm vị trí + 3 cách kết hợp.
- **Trộn điểm Course-order + λ·R-GCN (2026-12-10, nhánh `sub`) — KHÔNG ĐẠT** (methodology.md "Trộn điểm", chốt trước):
  `analysis.py --fusion` → artifacts/analysis_fusion.md, không train lại. λ\* = 0,03 (val): test 0,2012 vs 0,1992, dương
  5/5 seed nhưng CI chứa 0 5/5 (val cũng vậy) → "không thấy khác biệt ổn định". Nhóm d (xem lại) R-GCN 0,105 → trộn 0,008.
- **Đồ thị xáo trộn (2026-12-10, nhánh `sub`) — KHÔNG ĐẠT tiêu chí** (methodology.md "Đồ thị xáo trộn", chốt trước):
  `model.shuffle_static: <seed>` nối lại covers + contains giữ bậc; `make -f tasks.mk train-shuffle` → `report.py --shuffle`.
  Test R@10 thật 0,0698 · xáo 0,0497 · chỉ S–V 0,0388; thật − xáo CI>0 val 5/5, test **3/5** → "nội dung đồ thị có ích"
  chỉ là xu hướng; RQ1 diễn đạt "thêm quan hệ concept/khóa giúp".
- **Xếp lại có học — tầng 2 biết vị trí (2026-12-11, nhánh `sub`) — KHÔNG ĐẠT TC1 + TC2** (methodology.md "Tầng 2 biết
  vị trí", chốt trước; lần thử thứ 3 cùng họ → TC1 CI 98,3%): `analysis.py --ltr` → artifacts/analysis_ltr.md (~3 phút).
  Logistic trên C_u = top-100 Course-order ∪ top-100 R-GCN, 13 đặc trưng (F1 vị trí · F2 khóa · F3 phổ biến · F4 R-GCN),
  C chọn bằng CV 5 phần theo sinh viên trên val, test chấm một lần. Test 0,1984 vs Course-order 0,1992, bỏ F4 0,1997;
  CI>0 0/5 cả val + test. `rgcn_z` hệ số +0,26 nhưng làm rơi bài kế tiếp (nhóm a/b). Không thử biến thể khác (luật chốt).
- **Bài đã bỏ qua (2026-12-11, nhánh `sub`) — không thấy khác biệt ổn định** (methodology.md "Bài đã bỏ qua", chốt trước;
  phân tích bổ sung trên test L1 đã dùng): `analysis.py --skipped` → artifacts/analysis_skipped.md (~10 giây). S_u = bài
  cùng khóa neo Course-order, trước vị trí neo, chưa xem; Hit@3 trên 91 sinh viên có nhãn (val + test). R-GCN − luật gần neo
  nhất CI>0 0/5 → khuyến nghị luật; mọi phương pháp ≈ ngẫu nhiên. **Demo giữ R-GCN (quyết định A, 2026-12-12)**, chỉ sửa
  mô tả thẻ: nhãn `skipped` = vị trí, không phải dự đoán nên quay lại.
- **Đăng nhập + phân quyền (2026-12-12, nhánh `sub`) — Implemented + Tested, CHỈ phục vụ demo** (methodology.md "Đăng
  nhập + phân quyền"): sinh viên chọn bản B — KHÔNG có đăng ký. `src/serving/auth.py` (scrypt + cookie ký HMAC, chỉ thư viện
  chuẩn) + middleware `api.py` (mặc định cấm) + `frontend/login.html` + `configs/auth.yaml` (admin + 20 sinh viên demo, chỉ
  mã băm; mật khẩu demo chung ghi ở README). Sinh viên chỉ xem chính mình, không vào `/admin*`. Test dùng phiên admin;
  E2E điều khiển Chromium qua DevTools Protocol (`Chrome` trong test_api.py) thay `--dump-dom` để giữ cookie.
- **SASRec (2026-12-18, nhánh `sub`) — TC1 KHÔNG ĐẠT · TC2 ĐẠT** (methodology.md "SASRec", chốt trước; lần thử thứ 4 →
  TC1 CI 98,75%): `src/models/sasrec.py` (causal self-attention, CE full softmax, `configs/model_sasrec.yaml`, dropout 0,5
  chọn trên val), `run.py --model sasrec --config configs/model_sasrec.yaml`, `report.py --sasrec` → artifacts/report_sasrec.md. Test R@10
  Course-order 0,1992 · SASRec 0,1617 · R-GCN 0,0698; SASRec − Course-order CI<0 5/5, SASRec − R-GCN CI>0 5/5 (val + test).
  Không thử biến thể; demo không đổi.
- **Ngoài 10 bài kế tiếp (2026-12-18) — TC1 KÉM · TC2 ĐẠT** (methodology.md, chốt trước): `analysis.py --beyond` →
  artifacts/analysis_beyond.md. Danh sách thứ hai (trừ top-10 Course-order), test Recall'@10: Course-order tiếp tục 0,166 ·
  SASRec 0,100 · R-GCN 0,062 · Popularity 0,007. R-GCN chỉ nổi ở nhóm xem lại (0,121); khác khóa: mọi phương pháp ≈ 0.
- **Video mới không cần train lại (2026-12-18) — TC1 KHÔNG ĐẠT (val 3/5) · TC2 không khác biệt** (methodology.md, chốt
  trước): `rgcn.init_new_videos` (hàng đầu vào = TB video cũ cùng khóa), `analysis.py --newvideo` →
  artifacts/analysis_newvideo.md. 554 video C; R@10 test 0,0698 → 0,0703; hạng trung vị GT thuộc C 427 → 178 (mô tả).
  Tests **129 pass** (thêm test init_new_videos).
- **Lý do cho sinh viên (2026-12-18) — Implemented + Tested, CHƯA Validated** (methodology.md "Lý do cho sinh viên"):
  `recommender.reasons` ≤ 3 câu sự thật trên lịch sử (vị trí trong khóa · bạn học xem tiếp · cùng chủ đề từ P1), không
  thuật ngữ; sinh viên không thấy điểm/P1–P4/đồ thị, quản trị thấy thêm "Chi tiết (nghiên cứu)". Không làm khảo sát.
- **Sinh viên mới do quản trị thêm (2026-12-24) — Implemented + Tested, CHƯA Validated** (methodology.md, căn cứ Kết quả A,
  không đánh giá thêm): mục "Sinh viên mới" ở admin.html → tài khoản + ≥ 1 khóa, lưu `data/accounts.json` (gitignored),
  KHÓA chứ không xóa. Node student mới + cạnh enrolled_in trong khung nhìn riêng (không train lại). Chưa xem gì + có đăng ký
  → `popularity_enrolled` + "Học tiếp" = bài mở đầu (`course_start`); sau "Đã xem" → Course-order + R-GCN. Tests **131 pass**.
- **Quản trị vận hành (2026-12-24) — Implemented + Tested:** admin.html tách menu Quản trị (Tài khoản · Sinh viên) / Nghiên cứu
  (số liệu giữ nguyên). Tài khoản: khóa mọi sinh viên, đặt lại mật khẩu mọi tài khoản (overrides trong `data/accounts.json`,
  `configs/auth.yaml` không sửa). Sinh viên: `/admin/roster` toàn bộ 4.845 + sinh viên mới (trước mốc, không trường cá nhân).
  `/admin/followups` lưu đệm `artifacts/admin_followups.json` (gitignored, tính lại khi đầu vào đổi).

## 9. Tài liệu nền sâu hơn

Ngữ cảnh đầy đủ (vai trò mentor, graph schema đề xuất 6 loại node, dataset dự phòng, Jira,
roadmap 10 tuần, rủi ro) nằm ở project doc **`PROJECT_CONTEXT_HGNN.md`** (trong Project DACN_NHAT).
Checklist hằng ngày: `DAILY_CHECKLIST_HGNN.md` ở gốc repo.
