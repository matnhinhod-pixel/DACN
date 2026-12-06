# Data Dictionary (VIẾT TAY — artifact quan trọng nhất của W02)

> Ghi những gì BẠN THẤY THẬT trong dữ liệu, KHÔNG phải những gì tài liệu nói.
> Điền dần khi soi dữ liệu. Đây là căn cứ cho schema và là bằng chứng khi bảo vệ.
>
> Soi ngày 2026-11-07. Số liệu user-video / user-problem đo trên **100 MB đầu** mỗi file
> (`*.sample.json`, ~3% và ~0,4% file gốc) → phải đo lại khi chạy ETL trên file đầy đủ.

## Nguồn
- Dataset: MOOCCubeX (mooccube2), host: https://lfs.aminer.cn/misc/moocdata/data/mooccube2/
  (thư mục con: `entities/`, `relations/`, `prerequisites/`)
- Tài liệu trường: https://github.com/THU-KEG/MOOCCubeX/tree/main/docs (course-en.md, user-en.md)
- License: GPL-3.0 · Trích dẫn: Yu et al., CIKM 2021

## Câu hỏi sống còn (trả lời trước)
- [x] **user-video có timestamp không?** → **CÓ.** `seq[].segment[].local_start_time`,
  Unix giây (UTC). Có mặt ở 100% (875.471/875.471 segment). `seq` đã xếp theo thời gian
  (0/25.625 user lệch thứ tự).
- [x] **user-problem có đúng/sai + timestamp không?** → **CÓ.** `is_correct` (0/1) và
  `submit_time` (chuỗi `YYYY-MM-DD HH:MM:SS`), không thiếu dòng nào. `score` thiếu 55%.
- [x] ID student/video/question có khớp giữa các file không? → **Không khớp trực tiếp.**
  Log dùng `video_id` (V_xxx), `concept-video.txt` dùng `ccid` (hex 32 ký tự) → khớp 0%.
  Phải nối qua `relations/video_id-ccid.txt` (2.798.892 video_id → 230.263 ccid; một video
  được mở nhiều lớp nên nhiều video_id). Sau ánh xạ: 100% video log có ccid, 53,9% nối
  được tới concept. Bài tập: chỉ 0,04% log làm bài nối được concept.

## Bảng trường (điền khi soi)
### user-video.json (JSON Lines, mỗi dòng = 1 user)
| Trường | Kiểu | Ví dụ | Ghi chú |
|---|---|---|---|
| user_id | str | `U_112` | |
| seq[].video_id | str | `V_1395633` | đổi sang ccid qua video_id-ccid.txt |
| seq[].segment[].start_point | float | 130.0 | giây trong video |
| seq[].segment[].end_point | float | 190.0 | giây trong video |
| seq[].segment[].speed | float | 1.0 | tốc độ phát |
| seq[].segment[].local_start_time | int | 1588431144 | Unix giây → **timestamp dùng cho split** |

### user-problem.json (JSON Lines, mỗi dòng = 1 lần làm bài) — KHÔNG dùng ở Vòng 1
| Trường | Kiểu | Ví dụ | Ghi chú |
|---|---|---|---|
| log_id | str | `10000_6906522` | |
| problem_id | str | `Pm_6906522` | |
| user_id | str | `U_10000` | |
| is_correct | int | 0 / 1 | mẫu: 80% đúng |
| attempts | int | 1 | |
| score | float / null | null | thiếu 55% → dùng is_correct |
| submit_time | str | `2020-10-27 10:11:56` | mẫu: 05/2020 → 12/2020 |

### course.json / course-field.json
| Trường | Kiểu | Ví dụ | Ghi chú |
|---|---|---|---|
| id (course.json) | str | `C_584313` | course-field.json + user.json dùng số `584313` (không có `C_`) |
| field | list[str] | `["计算机科学与技术"]` | 3.234/3.781 khóa (86%) KHÔNG có nhãn |
| resource[].resource_id | str | `V_849`, `Ex_4691946` | V_ = video, Ex_ = nhóm bài tập |
| resource[].chapter | str | `1.1.1` | thứ tự chương → dùng cho Course-order |
| resource[].titles | list[str] | `["第一课 …", "导论", …]` | tối đa 3 cấp tiêu đề |
| course_name (course-field.json) | str | `“做中学”Java程序设计` | file chỉ có 632 khóa |

### Các file khác
| File | Trường / định dạng | Ghi chú |
|---|---|---|
| video_id-ccid.txt | `V_xxx \t ccid` | bảng nối bắt buộc |
| concept-video.txt | `concept \t ccid` | concept ID có đuôi ngành, vd `K_0 part_计算机科学与技术` |
| concept-problem.txt | `concept \t Pm_xxx` | chỉ ~20K bài có concept (2.871 bài CS) |
| user.json (đã xem 2 MB đầu, chưa tải) | `course_order` list[int], `enroll_time` list[str] | thời điểm đăng ký thật → cạnh enrolled_in. Có name/gender/year_of_birth: KHÔNG dùng |
| cs.json (prerequisite) | `c1`, `c2`, `ground_truth`, `text_predict`, `graph_predict` | Vòng 2 |

## Thống kê sau khi lọc CS subset (điền ở cuối W02)
Lọc CS = (khóa có nhãn `计算机科学与技术`) ∪ (video có concept đuôi `_计算机科学与技术`).
**Số tạm trên mẫu (đã thay bằng số thật ở mục dưới — giữ để đối chiếu):**
- Khóa CS: 63 (course.json) · video_id thuộc khóa CS: 4.755 · ccid CS: ~4,8K mỗi cách lọc
  (4.748 theo nhãn, 4.793 theo concept) · concept CS: 30.059
- Student CS (mẫu): 4.267; có ≥5 video: 1.963 · số video CS khác nhau / user:
  p50=4, p75=11, p90=29, p99=78, max=114
- Cạnh watched CS (mẫu, lần đầu xem, user ≥5): 39.876 · attempted: không dùng (Vòng 2)
- Khoảng thời gian: 99,99% năm 2020 (4 bản ghi lẻ 2013). Theo tháng (video CS):
  xuân 01–06/2020 = 67,4%, tháng 7 gần 0, thu 08–10/2020 = 32,6%.

## Số THẬT — file đầy đủ (ETL `filter_cs.py`, 2026-11-08)
`user-video.json` 3.179.221.944 B, 310.360 dòng (user); dòng dài nhất 16,7 MB.
Peak RAM 3,6–4,2 GB, ~15 giây (DuckDB `memory_limit=3GB`). 5 sanity check pass.

| Bước | Số |
|---|---|
| ccid CS theo nhãn / theo concept / hợp | 4.748 / 4.793 / **5.550** (cả hai: 3.991) |
| video_id (V_xxx) trỏ tới ccid CS | 181.979 |
| Cặp (user, ccid CS) lần đầu xem, mọi thời điểm | 329.278 · 38.422 user |
| Trong cửa sổ thu 08–10/2020 | 79.655 · 13.075 user |
| **Sau user ≥5 → `interactions.parquet`** | **63.212 cạnh · 4.845 user · 4.098 video** |
| Video CS / user | p50=9, p75=15, p90=25, p99=69, max=151 |
| Khoảng thời gian thực tế | 2020-08-02 → 2020-10-31 (giờ Asia/Shanghai) |
| `watch_segments.parquet` (RQ4, thêm 2026-12-06) | 603.170 đoạn xem của 63.212 cặp trên (mọi cặp có ≥1 đoạn; 1.099 đoạn end ≤ start bị bỏ khi tính) |
| Mức phủ c (graph test, mốc t_val) | trung vị 0,70 · **62% cạnh c ≥ 0,5** (train/val: 64%) · 8% cạnh dùng độ dài dự phòng (< 5 người xem) |

Thêm `watch_segments` (2026-12-06): ETL đọc log MỘT lần, giữ thêm `start_point`/`end_point`; `interactions.parquet`
và `cs_videos.parquet` tạo lại **trùng 100%** bản cũ; ~21 giây, peak RAM 4,2 GB. Log không có độ dài video → ước lượng
ở `split.py` (methodology.md "RQ4"). Khác file mẫu (mọi ngành, xuân: chỉ 35% cặp phủ ≥ 50%).

So sánh phạm vi trên file đầy đủ (user ≥5, split 70/15/15 theo thời gian):

| | Xuân 01–06 | **Thu 08–10** | Cả năm |
|---|---|---|---|
| User / cạnh | 10.548 / 222.890 | **4.845 / 63.212** | 15.255 / 287.157 |
| Số video | **114** | **4.098** | 4.103 |
| User test warm | 1.358 (51,7%) | **487 (33,5%)** | 385 (9,3%) |
| Video test đã có trong train | 100% | **86,1%** | 3,0% |

> Ghi chú 2026-12-03: bảng trên là **ước tính W02** để chọn cửa sổ, "warm" = có lịch sử trong train. Split thật
> (W03) cho test dùng lịch sử train + val → **841/1.455 user test warm (57,8%)**; chỉ tính lịch sử train: 459 (31,5%).

Xuân: tháng nào cũng đúng 114 video CS (vài khóa C++, CSDL, Linux…); video thu ~3.300/tháng.
**Bài học:** mẫu 100 MB không lộ ra điều này ("100% video test có trong train" là do danh mục
chỉ có 114 video, không phải dấu hiệu tốt).

## Cạnh phụ — `build_edges.py` (2026-11-10, 1,9 giây, peak RAM 0,8 GB, 11 sanity check pass)
File: `data/interim/edges/{covers,contains,enrolled}.parquet` — ID gốc, chưa đổi sang index.

| Cạnh | Số cạnh | Node | Ghi chú |
|---|---|---|---|
| covers (video→concept) | **127.146** | 25.453 concept · 3.712/4.098 video (90,6%) có concept | sau lọc degree ≤100: 76.366 cạnh · 25.315 concept · 3.696 video |
| contains (course→video) | **9.290** | 122 khóa · 4.098/4.098 video | trung bình 2,27 khóa/video (cùng video mở nhiều lớp); `chapter_rank` cho Course-order |
| enrolled (student→course) | **15.656** | 4.043/4.845 user | giữ MỌI enroll_ts (2019-09 → 2020-12); split.py cắt < mốc train |

## Node — `build_nodes.py` (2026-11-10, 0,6 giây, 0,44 GB, 15 sanity check pass)
`data/processed/id_maps.json` ({type: [id...]}, index = vị trí, sắp theo ID gốc) + `data/interim/nodes/*.parquet`.

| Node | Số | Thông tin tĩnh giữ lại (cho demo/dịch) |
|---|---|---|
| student | **4.845** | chỉ user_id (ẩn danh) |
| video | **4.098** | title, title_path, course_name; 2.207 video thuộc >1 khóa |
| concept | **25.453** | concept_name, concept_degree (giữ ĐỦ, lọc degree chỉ bỏ cạnh) |
| course | **122** | name, n_videos |

Không có đặc trưng tính từ lượt xem (tránh leakage). Tiêu đề lấy từ khóa có course_id nhỏ nhất.

## Graph — `build_graph.py` (2026-11-10, 3 giây, 0,48 GB) → `data/processed/hetero_graph.pt` (3,45 MB)
Graph ĐẦY ĐỦ chưa split, chỉ cạnh XUÔI (cạnh ngược thêm sau split). Nạp: `torch.load(..., weights_only=False)`.

| Edge type | Số cạnh | Thuộc tính |
|---|---|---|
| (student, watched, video) | 63.212 | `edge_time` 2020-08-02 → 2020-10-31 (UTC) |
| (video, covers, concept) | 76.366 (lọc degree ≤100; null → 127.146) | — |
| (student, enrolled_in, course) | 15.656 | `edge_time` = enroll_ts (CHƯA cắt mốc train) |
| (course, contains, video) | 9.290 | `edge_attr` = chapter_rank (1–503) |

Node: student 4.845 · video 4.098 · concept 25.453 (138 cô lập do lọc degree) · course 122.

## user.json (soi 2026-11-10, 806.781.726 B, 3.330.294 dòng)
Trường: `id` (U_xxx), `course_order` list[int], `enroll_time` list[timestamp], + name/gender/school/
year_of_birth (**KHÔNG dùng**; year_of_birth có giá trị rác như 2015, 6558).
- `course_order` và `enroll_time` luôn cùng độ dài (0 dòng lệch), không có NULL.
- ID khóa: `'C_' || course_order[i]` khớp `course.json`.
- **`enroll_time` là giờ Bắc Kinh** (chuỗi không múi giờ): coi là Asia/Shanghai thì 99,9% lượt xem
  có đăng ký TRƯỚC khi xem; coi là UTC chỉ 90,4% → chốt Asia/Shanghai.
- Phạm vi thu: **4.043 / 4.845 user (83,4%) có trong user.json** → 802 user không có cạnh enrolled_in.
  45.492 cạnh đăng ký của các user này (mọi khóa).
- **122 khóa** chứa video thu; **4.098/4.098 video thuộc ≥1 khóa** → cạnh contains phủ đủ.
- **84,4% lượt xem** (53.342/63.212) có khóa đã đăng ký chứa video đó → nếu candidate pool =
  "video thuộc khóa đã đăng ký" thì Recall tối đa ~84% (trần của pool hẹp — chốt ở W03).
- Có đăng ký đến 11–12/2020 (sau cửa sổ) → quy tắc "enroll_time < mốc train" là bắt buộc.

## Chất lượng dữ liệu
- [x] **Kiểm 50 cặp concept–video** (2026-11-10, phạm vi thu: 127.146 cặp, 25.453 concept).
  Mẫu ngẫu nhiên DuckDB `setseed(0.42)`. **Người chấm: AI (Claude), 1 người** — sinh viên chưa đối chiếu.
  Tiêu chí: Đ = concept là nội dung video · M = liên quan lỏng/quá chung · S = từ rác/không liên quan.
  - Kết quả: **Đ 16 (32%) · M 17 (34%) · S 17 (34%)** (n=50 → sai số ~±13%).
  - Cặp S phần lớn là từ đơn/chung chung (行 "dòng", 写 "viết", 步 "bước", 相信 "tin tưởng").
    Số video/concept (trung vị): **S = 197, Đ = 16** → concept càng phổ biến càng nhiễu (ý tưởng IDF).
  - Degree concept (số video chứa nó): p50=1, p90=6, p99=50, max=2.845.

  | Bỏ concept có > N video | Concept bỏ | Cạnh bỏ (/127.146) | Đ | S | Đ còn giữ |
  |---|---|---|---|---|---|
  | không lọc | 0 | 0 | 32% | 34% | 16/16 |
  | 200 | 71 | 40.973 | 38% | 22% | 15/16 |
  | **100 (chọn)** | **138 (0,5%)** | **50.780 (40%)** | **41%** | **15%** | **14/16** |
  | 50 | 252 | 58.881 | 40% | 13% | 12/16 |

  - → `max_concept_degree: 100` trong `configs/graph.yaml`. **Ngưỡng chọn trên chính 50 cặp này**
    → nguy cơ khớp mẫu → bắt buộc ablation (không lọc / lọc 100 / bỏ concept) ở W09.
- [x] **prerequisite cs.json** (đo 2026-11-10): 492.102 cặp = mọi cặp có thứ tự của **702 concept**.
  - `ground_truth`: **1 = 725 · 0 = 797 · -1 = 490.580** → chỉ **1.522 cặp (0,31%) có nhãn thủ công**;
    còn lại chỉ có xác suất máy (`text_predict`, `graph_predict` = [P(không), P(có)]).
  - Trên cặp có nhãn, máy đúng ~93–97% — nhưng nhiều khả năng máy được train trên chính các
    nhãn này → KHÔNG dùng làm ước lượng độ chính xác.
  - Nối với concept: tên trong cs.json = phần giữa `K_<tên>_计算机科学与技术`. 519/702 khớp concept
    CS, **507 khớp concept của video thu 2020** (tổng 25.453 concept).
  - Trong phạm vi thu: **475 cặp tiên quyết thủ công**; cặp chưa nhãn mà `graph_predict` > 0,5:
    **45.799** (gấp ~100 lần, nhiễu chưa rõ).
  - → Vòng 2: dùng **475 cạnh thủ công** làm chính; cạnh máy dự đoán chỉ làm ablation
    (so sánh thủ công vs dự đoán, W09).
- 46% video trong log không có concept → vẫn giữ làm node, chỉ thiếu cạnh covers.
- `cs.json` thật 90 MB (tài liệu ghi 133 MB).

## Quyết định rút ra
1. **Bỏ question khỏi Vòng 1** — concept-problem.txt chỉ phủ ~20K bài; log làm bài nối được
   concept 0,04% (25 dòng / 594.032). Chuyển xuống Vòng 2.
2. **Đưa course lên Vòng 1** — 100% video khóa CS có ccid; có thứ tự chương (Course-order)
   và `enroll_time` thật (cạnh enrolled_in không phải suy ra từ lượt xem).
3. **Lọc CS = hợp hai cách** — hai cách gần trùng nhau (~4,8K ccid), hợp tăng độ phủ.
4. **User ≥5 video CS, không ngưỡng trên** — max 114 video CS/user, không có ngoại lệ.
   (User "22.509 video" là tổng lượt xem mọi môn kể cả xem lại.)
5. **Chỉ học kỳ THU 2020 (08–10)** — *sửa 2026-11-08* (ban đầu chọn xuân dựa trên mẫu).
   File đầy đủ: xuân chỉ có 114 video CS → top-K trong 114 lựa chọn quá dễ, cạnh concept/course
   gần như vô nghĩa. Thu có 4.098 video; 14% video test chưa có trong train → R-GCN có thể gợi ý
   qua concept/course (bằng chứng cho RQ1). Đổi lại chỉ 487 warm user test → cần 5 seeds +
   bootstrap CI. Cả năm bị loại: mốc 70% rơi đúng ranh giới học kỳ (warm 9,3%). Bảng số ở trên.
   Xuân giữ làm thí nghiệm phụ (danh mục nhỏ) nếu còn thời gian.
6. **Chỉ chấm warm users** — user test không có lịch sử thì không model nào (trừ Popularity)
   gợi ý được; báo cáo riêng số user cold-start bị loại.
7. **enrolled_in chỉ lấy enroll_time < mốc train** — tránh leakage.
