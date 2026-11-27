# DAILY CHECKLIST — HGNN Personalized Learning Recommendation System

> **Cách dùng:** File tự chứa, mang sang bất kỳ hội thoại nào để quản lý. Mỗi ngày mở ra, tick việc, ghi log. Cập nhật phần "TRẠNG THÁI HIỆN TẠI" ở đầu file sau mỗi ngày — đó là thứ duy nhất cần đọc để biết đang ở đâu.
>
> **Ký hiệu:** `[ ]` chưa làm · `[x]` xong · `[~]` đang làm · `[!]` tắc/cần quyết định

---

## TRẠNG THÁI HIỆN TẠI (cập nhật mỗi ngày)

- **Ngày bắt đầu:** 2026-10-31
- **Tuần/Pha hiện tại:** W02 — Pha 1 (Dữ liệu) — trễ ~1 tuần so với roadmap
- **Tầng tham vọng đang ở:** L1 (Nền)
- **Tuần/Pha (cập nhật 2026-11-15):** **W05 XONG — L1 KHÓA** → W06 (Explainability, L2)
- **Tuần/Pha (cập nhật 2026-11-24):** **W06 XONG — L2 đạt (partial fidelity, vững 5/5 seed)** → W07 (demo FastAPI)
- **Việc đang làm dở (2026-11-27):** W09 việc 1–5 XONG → quyết định L3 (lai lợi ích nhỏ) hay sang W10
- **2026-11-15:** bảng L1 5 seed (`make -f tasks.mk report`) + phân tích (`make -f tasks.mk analysis`).
  RQ1 CÓ (0,070 vs 0,039) · RQ2 CÓ (0,070 vs 0,032) · RQ3 KHÔNG (Course-order 0,199: 77% GT phía trước
  trong cùng khóa). R-GCN ≈ LightGCN trên val, hơn trên test nhờ student inductive (lịch sử mới).
- **Đang tắc ở:** không
- **Đã chốt 2026-11-11:** pool global (chính) + enrolled_courses (phụ), giữ item cold-start
- **Đổi quyết định 2026-11-08:** học kỳ xuân → **thu 08–10/2020** (xuân chỉ 114 video CS)
- **Cổng go/no-go sắp tới:** cuối W03 — phải có HeteroData Vòng 1 + split sạch

---

## QUY TẮC VÀNG (đọc mỗi sáng, 20 giây)

1. Luôn có MỘT thứ chạy được end-to-end (từ W04).
2. Mỗi lần chỉ đổi MỘT biến, rồi mới chạy lại.
3. Cuối ngày phải có MỘT artifact nhìn thấy được (bảng số / commit / dòng log).
4. Số đẹp bất thường = nghi leakage trước, mừng sau.
5. Tham vọng cộng dồn, không thay thế: chưa khóa L1 thì không nhảy L3.

---

## NGHI THỨC HẰNG NGÀY (áp dụng mọi ngày kỹ thuật)

### Đầu ngày (5 phút)
- [ ] Đọc "TRẠNG THÁI HIỆN TẠI" + Quy tắc vàng
- [ ] Chọn 1–3 việc của hôm nay từ checklist tuần (đừng tham)
- [ ] Nêu rõ: hôm nay mình kiểm định/hoàn thành điều gì?

### Trong ngày (mỗi lần chạy experiment)
- [ ] Ghi rõ vì sao chạy run này (giả thuyết gì)
- [ ] Chỉ đổi 1 biến so với run trước
- [ ] Chạy qua ĐÚNG khung đánh giá cố định (không sửa metric giữa chừng)
- [ ] Ghi 1 dòng vào experiment log: ngày · config · seed · số · nhận xét
- [ ] Số đổi bất ngờ → dừng, truy nguyên trước khi đi tiếp

### Cuối ngày (10 phút)
- [ ] Commit Git (message rõ nghĩa)
- [ ] Cập nhật "TRẠNG THÁI HIỆN TẠI" ở đầu file
- [ ] Ghi: artifact hôm nay là gì? / còn tắc gì?
- [ ] Cập nhật Jira nếu task đổi trạng thái (dựa trên evidence thật)

---

## CHECKLIST THEO TUẦN

### PHA 0 — Thiết lập kỷ luật (làm NGAY, trước/đầu W02)
- [x] Khởi tạo repo theo cây thư mục, Git + tag theo tuần
- [x] `requirements.txt` pin version (TRÙNG với Kaggle)
- [x] `.gitignore` (để `data/` không bị commit)
- [x] Viết khung đánh giá TRƯỚC khi có model: `metrics.py` (Recall@K, NDCG@K, HitRate@K)
- [x] `test_split_leakage.py` (khung, chưa cần data)
- [x] Tạo file `experiment_log.md` (template: ngày·config·seed·số·nhận xét)

### W02 — Dữ liệu là cửa tử (phần 1)
- [x] Tải MỘT mẩu nhỏ MOOCCubeX (vài nghìn dòng mỗi loại), KHÔNG tải toàn bộ
- [x] Soi bằng mắt: user behavior, course, concept, prerequisite (prerequisite soi 2026-11-10)
- [x] **Xác minh có timestamp trong log video/question không** (sống còn) → CÓ
- [x] Kiểm tra ID match giữa các file (student/video/question) → cần `video_id-ccid.txt`
- [x] Kiểm log làm bài có trường đúng/sai không → có, nhưng question bỏ khỏi Vòng 1
- [x] Kiểm mẫu 50–100 cặp concept–video bằng tay → Sai 34% → lọc degree >100 còn 15% (AI chấm)
- [x] Tách prerequisite: nhãn thủ công vs nhãn máy dự đoán → 0,31% thủ công; 475 cạnh trong phạm vi thu
- [x] Viết `data_dictionary.md` thật (số node/edge, timestamps, độ phủ, chất lượng)
- [x] Dựng ETL streaming (DuckDB → Parquet), chạy được trên 8 GB RAM → 15 giây
- [x] Đo peak RAM bằng `/usr/bin/time -v` → 3,6–4,2 GB

### W03 — Dữ liệu là cửa tử (phần 2) + Graph
- [x] Build nodes + edges Vòng 1 (student, video, concept, course) → 4.845 · 4.098 · 25.453 · 122
- [x] Tạo `id_maps.json` (ID gốc ↔ index graph)
- [x] Build `HeteroData` → lưu `.pt` (3,45 MB, cạnh xuôi, chưa split)
- [x] Temporal split (train/val/test) → 44.246 / 9.483 / 9.483; warm test 841 user
- [x] **Chạy `test_split_leakage.py` cho PASS** (bắt buộc) → 18 pass; leakage cố ý bị chặn
- [x] Tách message-passing edges vs supervision edges → 30.972 / 13.274
- [x] **[CỔNG GO/NO-GO cuối W03]** Có HeteroData Vòng 1 + split sạch? (2026-11-10)
  - [x] CÓ → tiếp W04
  - [ ] KHÔNG → kích hoạt phương án lùi dataset (XES3G5M/EdNet) NGAY

### W04 — Dựng xương chạy được (Pha 2)
- [x] Popularity baseline qua khung đánh giá → test R@10 0,0073
- [x] Course-order baseline (quan trọng — rất có thể khó đánh bại) → test R@10 0,1992
- [x] R-GCN prototype → train local CPU (Kaggle chưa cần) · test R@10 0,0668
- [x] Đo thời gian/epoch, peak RAM → 4,8 s/epoch (1 luồng, deterministic), ~1 GB RAM
- [x] Mục tiêu: chuỗi end-to-end CHẠY (số chưa cần đẹp)
- [x] **[CỔNG GO/NO-GO cuối W04]** Pipeline ra số trên validation? (2026-11-13)
  - [x] CÓ → giữ nguyên kế hoạch
  - [ ] KHÔNG → cắt web ngay (Streamlit thay Next.js, SQLite thay Postgres)

### W05 — Hoàn thiện L1
- [x] Content-based baseline → test R@10 0,0466 (2026-11-14)
- [x] LightGCN baseline → test R@10 0,0542 (wd 0; lộ lỗi weight_decay → đổi wd 0 cho mọi GNN) (2026-11-14)
- [x] **Đối chứng homogeneous** (GCN trên cùng graph coi là đồng nhất) → 0,034 vs R-GCN 0,069 (3 seed)
- [x] Tuning R-GCN — hard negative 0,2 ✅ · next_in_course ❌ · recent_k ❌ · lr/dropout trong nhiễu → CHỐT
- [x] Khóa bảng số L1 (mean±std, 5 seeds) → `make -f tasks.mk report`, docs/methodology.md (2026-11-15)
- [x] Trả lời sơ bộ RQ1–RQ3 → RQ1 CÓ · RQ2 CÓ · RQ3 KHÔNG (docs/methodology.md, artifacts/analysis_W05.md)

### W06 — Chiều sâu L2: Explainability
- [x] Thiết kế giải thích (P1–P4, tiêu chí faithful chốt trước) → docs/methodology.md (2026-11-15)
- [x] Path explanation (correctness: đường có thật trong graph LỊCH SỬ) → 4.213 đường, sai 0; 95,8% gợi ý có đường
- [x] Fidelity test (xóa cạnh → điểm tụt bao nhiêu) → 63% faithful (chính) / 34% (chặt) (2026-11-21)
- [x] Sanity check model CHƯA train → 43% / 27% → phần do học được: +20,6 / +6,5 điểm % (partial fidelity)
- [x] Mỗi gợi ý có path + điểm fidelity → đường tốt nhất theo Δscore + câu giải thích (95,8% gợi ý có đường);
      sau trừ thiên lệch chọn lọc: +6,5 điểm % (chính); 40% đường giảm điểm mà hạng không tụt (2026-11-21)
- [x] Lệnh chạy lại (`tasks.mk`: explain → explain-sanity → explain-compare → explain-best) + tổng kết L2 cho báo cáo
      (docs/methodology.md) + CLAUDE.md mục 8 (2026-11-22)
- [x] Độ vững qua seed: fidelity + sanity check R-GCN seed 1–4 (50 user, bỏ Δrank) → chênh +19,7 ± 2,3 (chính) /
      +8,0 ± 1,7 (chặt), 5/5 seed CI > 0 → partial fidelity VỮNG (2026-11-24)
- [x] Tự hỏi: L1+L2 đã vững chưa? → CÓ (L1 khóa 5 seed; L2 partial fidelity vững 5/5 seed), sớm ~2 tuần, còn ~6 tuần
      → cổng ĐẠT. **Chốt hướng A (2026-11-24):** W07 demo TRƯỚC (lõi end-to-end), L3 SAU, có giới hạn thời gian
      (L3 là thứ cắt đầu tiên nếu trễ)

### W07–W08 — Demo và khép kín (Pha 4)
- [x] `src/serving/recommender.py` (2026-11-25): nạp model tĩnh + graph lịch sử test, top-K trùng evaluate (0/100 user
      lệch so với W06), đường giải thích qua verify_path; khởi động 4,5 s · 14 ms/request · RAM 572 MB
- [x] `src/serving/db.py` (2026-11-25): DuckDB in-memory chỉ đọc trên Parquet; mọi view cắt theo CÙNG mốc graph phục vụ
      (t_val) — test: lịch sử DB = cạnh watched graph cho MỌI student (lùi mốc 1 ngày → lệch 1.228 dòng → test fail)
- [x] FastAPI (2026-11-25): `/recommend` (top-K + đường, cảnh báo khi không có lịch sử) · `/profile` (lịch sử trước
      mốc, khóa, concept đã học) · `/students` (mẫu đều, chỉ user có lịch sử) · 404/422 · nạp lười (~3,6 s lần đầu,
      ~25 ms/request qua HTTP). `make -f tasks.mk api` chạy thật OK
- [x] Câu mẫu P4 sửa + gộp concept trùng khi hiển thị (Unicode \p{P}; bớt 237/25.315) (2026-11-25)
- [x] Dịch tên tiếng Trung — cách a, AI dịch sẵn (2026-11-25): `src/serving/translations_vi.csv` 468 đoạn, nhãn
      "dịch máy (Claude)", mảnh concept nhiễu đánh dấu `[mảnh]`; 20 sinh viên demo: 1.048 chuỗi, 0 còn chữ Hán;
      thứ hạng KHÔNG đổi (test). `make -f tasks.mk translate-export / translate-check`
- [x] Frontend tối giản (2026-11-26): `frontend/index.html` — HTML + JS thuần + Bootstrap 5.3.3 (vendor/, offline),
      FastAPI phục vụ tại `/` (cùng origin, không CORS); top-5 + đường (badge P1–P4), hồ sơ, nút tên gốc,
      `?student=&zh=1`; 20 sinh viên demo: 92/100 gợi ý có đường (U_100203 = ca kém, GIỮ để trung thực)
- [x] `test_api.py` — 10 test: serving = evaluate, DB cắt mốc (chống leakage), endpoint + mã lỗi (2026-11-25)
- [x] E2E test (2026-11-26): split.pt → model → uvicorn THẬT → Chromium headless (`--dump-dom`); UI top-5 = khung
      đánh giá (so theo data-video-id), tắt/bật tên gốc, ca không có đường (U_100203), ca không lịch sử (cảnh báo).
      Thử đảo thứ tự hiển thị → test FAIL. Không chạy lại ETL/train (đã có test riêng). Skip nếu thiếu Chromium

### W09 — Chiều sâu khoa học (Pha 5) — phần chấm điểm cao nhất
- [x] Ablation concept (2026-11-27): không lọc 0,0683 vs lọc 0,0698 → không khác biệt ổn định (lọc giữ vì chất lượng
      giải thích); bỏ hẳn covers 0,0614 → không thấy đóng góp riêng (0/5 val, 2/5 test)
- [x] Ablation bỏ từng quan hệ (2026-11-27): **bỏ contains 0,0438 — CÓ đóng góp riêng** (5/5 val, 4/5 test) · bỏ
      enrolled_in 0,0656 — không ổn định · prerequisite: KHÔNG có trong graph (Vòng 2) → bỏ khỏi W09
- [~] So sánh prerequisite thủ công vs dự đoán — BỎ (nhãn 0,31%, không trong graph) → hướng mở rộng Vòng 2
- [x] Error analysis + cold-start (2026-11-27, artifacts/analysis_W09.md): cold-start nhờ contains (81% GT cold nối qua
      khóa); lịch sử hiếm người xem KHÔNG làm R-GCN kém (giả thuyết sai) — quan hệ dị thể cứu nhóm này; lai với
      Course-order trần lợi ích nhỏ (+1,3 điểm %, mức cạnh)
- [x] Kiểm định thống kê (2026-11-27, artifacts/report_final.md): 5 seed, paired bootstrap theo user, Holm 10 so sánh
      → mọi kết luận giữ nguyên; kiểm thống nhất 18/18 số liệu docs ↔ artifacts
- [ ] (Nếu đạt) trình bày L3 như "hướng mở rộng đã thử nghiệm"

### W10 — Kể chuyện (Pha 6)
- [ ] Báo cáo: RQ → bằng chứng → kết luận mạch lạc
- [ ] Nêu rõ phần NGOÀI phạm vi + "để ra thị trường cần gì"
- [ ] Slide bảo vệ
- [ ] Tập trả lời câu hỏi hiểm (xem checklist chống vibe-code dưới)

---

## CHECKLIST CHỐNG "VIBE CODE" (tự kiểm ở mỗi mốc)

Phải TỰ trả lời được, không để AI quyết thay:
- [ ] Tôi chứng minh split không leakage bằng cách nào?
- [ ] Mọi model có dùng CÙNG candidate pool + ground truth + filtering không?
- [ ] Cạnh dùng làm nhãn train có bị lọt vào graph message-passing không?
- [ ] Vì sao R-GCN hơn/thua baseline? Tôi giải thích được cơ chế không?
- [ ] Số này tái lập được không (seed, config, checkpoint đã lưu)?
- [ ] Giải thích (explanation) có faithful không, hay chỉ là path đẹp?

---

## LẰN RANH KHÔNG BAO GIỜ VƯỢT

- KHÔNG cắt: khung đánh giá sạch · baseline lõi · đối chứng homogeneous · explainability
- KHÔNG đưa số không tái lập được vào báo cáo
- KHÔNG tin con số chưa chạy ≥3 seeds
- Khi trễ, cắt theo đúng thứ tự: **L3 → HAN/HGT → web phức tạp → Postgres**. Giữ lõi bằng mọi giá.

---

## PHẠM VI ĐÃ CHỐT (nhắc nhanh — tránh scope creep)

- **Target:** Top-K gợi ý VIDEO học tiếp theo (question/concept chỉ là tín hiệu trong graph, không phải target)
- **Positive:** lần đầu xem video (bỏ qua xem lại cho MVP)
- **Candidate pool:** video thuộc khóa đã đăng ký + khóa liên quan (pool hẹp — ghi rõ)
- **Graph Vòng 1 (chốt 2026-11-07):** student, video, concept, course + watched, covers, enrolled_in, contains
- **Graph Vòng 2 (nếu dữ liệu cho phép):** + question, attempted, tests, prerequisite
- **Dữ liệu:** CS = nhãn khóa ∪ concept CS · học kỳ thu 08–10/2020 · user ≥5 video · chấm warm users
  → 4.845 student · 4.098 video · 63.212 cạnh watched
- **Model lõi:** Popularity · Content-based · Course-order · LightGCN · R-GCN · đối chứng homogeneous
- **RQ1:** heterogeneity có cải thiện Recall/NDCG không?
- **RQ2:** R-GCN (per-relation) có hơn GCN (homogeneous) trên cùng dữ liệu không?
- **RQ3:** R-GCN có vượt Course-order không, và ở nhóm sinh viên nào?

---

## PHẦN CỨNG (nhắc nhanh)

- Dell Vostro 5510 · i5-11320H · **RAM 8 GB** · Iris Xe (KHÔNG CUDA) · **Ubuntu**
- ETL streaming ở local (DuckDB/Polars → Parquet), bật swap làm phao
- Train GNN đẩy lên **Kaggle** (local không GPU); pin version trùng local
- Baseline + FastAPI + demo chạy local tốt
