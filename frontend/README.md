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
- FastAPI phục vụ trang tại `/` (cùng origin với API → **không cần CORS**):

  ```bash
  make -f tasks.mk api        # rồi mở http://127.0.0.1:8000/
  ```

- Tham số URL: `?student=U_11810580` mở thẳng một sinh viên · `&zh=1` bật tên gốc tiếng Trung.
- Trang **không chứa logic** gợi ý/dịch — chỉ hiển thị JSON. Dữ liệu chèn bằng `textContent` (không `innerHTML`).
- Danh sách 20 sinh viên lấy đều theo chỉ số (`/students`), không chọn ca "đẹp": sinh viên đầu danh sách
  (`U_100203`) là ca R-GCN gợi ý lạc đề, không có đường giải thích — giữ nguyên để demo trung thực.
