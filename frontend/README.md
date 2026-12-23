# Frontend

Demo tối giản: chọn sinh viên → gọi `GET /recommend` + `GET /profile` → hiển thị Top-5 video +
giải thích cho mỗi gợi ý, cùng hồ sơ học tập (khóa đăng ký, concept đã học, lịch sử xem).

**KÌM phạm vi:** chỉ đủ để trình diễn. Đừng để web ăn mất thời gian nghiên cứu.

## Đã chốt (W07, 2026-11-26)

- **Công nghệ: HTML + JS thuần + Bootstrap 5.3.3** (thay kế hoạch cũ Next.js → React → Streamlit): demo chỉ có
  3 khối, không cần framework; không npm, không build, không thêm dependency Python.
- `vendor/bootstrap.min.css` lưu trong repo (233 KB, giấy phép MIT) → demo chạy **offline**.
- **Giao diện (2026-11-28): bố cục + bảng màu theo Mazer** (https://github.com/zuramai/mazer, MIT) — chỉ tham khảo
  bố cục/mã màu, CSS tự viết, không chép mã. Màu: nền `#f2f7ff` / tối `#151521`, thẻ `#fff` / `#1e1e2d`,
  primary `#435ebe`, tiêu đề `#25396f`, chữ `#607080`; 4 màu icon thống kê = 4 loại giải thích
  (P1 `#9694ff` · P2 `#57caeb` · P3 `#5ddab4` · P4 `#ff7976`).
- Font **Nunito** (biến thiên, 3 subset latin / latin-ext / vietnamese ≈ 88 KB) trong `vendor/nunito/`, giấy phép
  SIL OFL 1.1 (`vendor/nunito/OFL.txt`), lấy từ npm `@fontsource-variable/nunito@5.2.7`.
- **Đồ thị giải thích (2026-11-29): Cytoscape.js 3.34.4** (`vendor/cytoscape.min.js`, 426 KB, MIT — văn bản license ở
  đầu file), lấy từ npm. Vẽ các đường P1–P4 của top-5 từ trường `via_nodes` của `/recommend` (tên node trung gian;
  test: `test_explanation_nodes_match_path_and_history`). Mặc định hiện gợi ý #1; "Tất cả" ẩn tên node trung gian.
  Nhãn vẽ trên canvas → không chèn HTML. Chỉ vẽ đường đã có ở thẻ gợi ý (≤ 1 mỗi loại), không vẽ cả đồ thị.
- **Trang Quản trị `admin.html` (2026-11-29):** Model & RQ (3 thẻ RQ, sơ đồ kiến trúc R-GCN, Recall@10 các model, ablation,
  bảng L1, kiểm định Holm) + Explainability (correctness, fidelity đã train vs chưa train, độ vững 5 seed, kết luận).
  Số lấy từ `GET /admin/summary` — API gọi lại CHÍNH `report.summary_table / final_tests` và `explain.compare_with_sanity /
  seed_table` trên artifacts (không gõ tay, không train); correctness kiểm lại `verify_path` trên mọi đường demo đang hiển
  thị. Lần đầu ~10–15 s (rồi giữ trong bộ nhớ). Cần `per_user_*.parquet` + `explain_fidelity*.parquet` (gitignored → clone
  mới trả 503).
  - **Dữ liệu** (`GET /admin/data`, ~3 s): sơ đồ 4 loại node/cạnh, mật độ + bậc node từ `hetero_graph.pt`, lọc concept,
    dòng thời gian chia train/val/test, và **5 kiểm tra chống leakage chạy lại trên `split.pt`** (cùng điều kiện
    `tests/test_split_leakage.py`; đã thử làm hỏng có chủ đích: lùi mốc 1 ngày → 712 / 3.806 vi phạm, trộn 100 nhãn → 100).
  - **Tra cứu sinh viên** (`GET /admin/students`): 841 sinh viên test, R@10 R-GCN (TB 5 seed) vs Course-order từ
    `report.per_user`; lọc / tìm / sắp xếp / phân trang, "Mở" → `index.html?student=…`. Ghi rõ: phân tích SAU khi chốt model.
- **Đăng nhập `login.html` (2026-12-12, chỉ phục vụ demo):** form POST `/login` (JSON) → cookie phiên HttpOnly ký HMAC.
  Phân quyền kiểm ở SERVER (`src/serving/auth.py`, middleware trong `api.py`, mặc định cấm): sinh viên chỉ gọi được API
  với `student_id` của mình, không vào `/admin*`; giao diện chỉ ẩn ô chọn sinh viên / mục Quản trị cho gọn. Hết phiên
  (API trả 401) → về `login.html?next=…`. Tài khoản + mật khẩu demo: README gốc.
- FastAPI phục vụ trang tại `/` (cùng origin với API → **không cần CORS**):

  ```bash
  make -f tasks.mk api        # rồi mở http://127.0.0.1:8000/
  ```

- Tham số URL: `?student=U_11810580` mở thẳng một sinh viên · `&zh=1` bật tên gốc tiếng Trung.
- Trang **không chứa logic** gợi ý/dịch — chỉ hiển thị JSON. Dữ liệu chèn bằng `textContent` (không `innerHTML`).
- Danh sách 20 sinh viên lấy đều theo chỉ số (`/students`), không chọn ca "đẹp": sinh viên đầu danh sách
  (`U_100203`) là ca R-GCN gợi ý lạc đề, không có đường giải thích — giữ nguyên để demo trung thực.
