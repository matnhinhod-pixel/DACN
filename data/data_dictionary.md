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

So sánh phạm vi trên file đầy đủ (user ≥5, split 70/15/15 theo thời gian):

| | Xuân 01–06 | **Thu 08–10** | Cả năm |
|---|---|---|---|
| User / cạnh | 10.548 / 222.890 | **4.845 / 63.212** | 15.255 / 287.157 |
| Số video | **114** | **4.098** | 4.103 |
| User test warm | 1.358 (51,7%) | **487 (33,5%)** | 385 (9,3%) |
| Video test đã có trong train | 100% | **86,1%** | 3,0% |

Xuân: tháng nào cũng đúng 114 video CS (vài khóa C++, CSDL, Linux…); video thu ~3.300/tháng.
**Bài học:** mẫu 100 MB không lộ ra điều này ("100% video test có trong train" là do danh mục
chỉ có 114 video, không phải dấu hiệu tốt).

## Chất lượng dữ liệu
- [ ] Kiểm 50–100 cặp concept–video bằng tay → ước lượng nhiễu: _(chưa làm)_
- [ ] prerequisite cs.json: tỷ lệ nhãn thủ công vs máy dự đoán: _(chưa đo — Vòng 2)_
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
