# EduGraph

EduGraph gợi ý **video học tiếp theo** cho sinh viên trên MOOC bằng **R-GCN**. R-GCN là một mạng nơ-ron đồ thị chạy
trên đồ thị dị thể gồm sinh viên, video, concept và khóa học. Mỗi gợi ý đi kèm lý do lấy từ chính lịch sử học của
sinh viên. Dự án là đồ án chuyên ngành tại HUTECH, ở dạng research prototype.

## Công nghệ sử dụng

| Phần | Công nghệ |
|---|---|
| Xử lý dữ liệu | Python 3.12, DuckDB, Polars, Parquet (streaming, chạy được trên máy 8 GB RAM) |
| Model | PyTorch, PyTorch Geometric (chỉ cần CPU) |
| Phục vụ | FastAPI |
| Giao diện | HTML + JavaScript thuần, Bootstrap, Cytoscape.js |
| Kiểm thử | pytest, Chromium headless (E2E) |

## Phương pháp

- **Đồ thị dị thể:** 4.845 sinh viên, 4.098 video, 25.453 concept, 122 khóa học. Có 4 loại cạnh: đã xem, thuộc
  concept, thuộc khóa, đăng ký khóa.
- **Chia theo thời gian:** tỉ lệ 70/15/15 với mốc thời gian chung cho mọi sinh viên. Cạnh chiều ngược chỉ được thêm
  sau khi đã chia, để dữ liệu tương lai không lọt vào train (chống leakage).
- **R-GCN:** 2 lớp, mỗi loại quan hệ có ma trận trọng số riêng. Học bằng loss BPR, dừng sớm theo Recall@10 trên val.
- **Đánh giá:** xếp hạng trên toàn bộ video (full ranking). R-GCN được so với các baseline Popularity, Course-order,
  Content-based, LightGCN và SASRec. Mỗi model học máy chạy 5 seed, khoảng tin cậy tính bằng bootstrap.
- **Giải thích:** dùng các đường đi tối đa 3 bước trên đồ thị (qua concept, cùng khóa, khóa đã đăng ký, bạn học
  khác). Đường được kiểm tra là có thật trong lịch sử học và có đo fidelity.

Thiết kế và kết quả từng thí nghiệm: [docs/methodology.md](docs/methodology.md).

## Kết quả chính

Tập test gồm 841 sinh viên. Số liệu là Recall@10 trên toàn bộ 4.098 video.

| Model | Recall@10 |
|---|---|
| Course-order (video kế tiếp trong khóa) | **0,1992** |
| SASRec | 0,1617 |
| **R-GCN** | 0,0698 |
| Popularity | 0,0073 |

- R-GCN tốt hơn Popularity khoảng 9 lần.
- R-GCN hơn bản chỉ dùng quan hệ sinh viên–video (RQ1) và hơn GCN đồng nhất (RQ2), ổn định ở cả 5/5 seed.
- R-GCN **chưa vượt Course-order**: 71% video sinh viên xem tiếp nằm ngay phía trước trong cùng khóa. Course-order nắm
  được thứ tự này, còn R-GCN thì không.

## Chạy nhanh

```bash
make -f tasks.mk setup && source .venv/bin/activate   # cài môi trường
make -f tasks.mk api                                  # mở http://127.0.0.1:8000/
```

| Tài khoản | Mật khẩu | Quyền |
|---|---|---|
| `admin` | `a` | Quản trị: xem mọi sinh viên và trang bằng chứng nghiên cứu |
| `1` … `20` | `a` | Sinh viên demo, xếp theo số video đã xem tăng dần; chỉ xem dữ liệu của mình |

Server cần có `data/` và model đã train trên máy (hai thứ này không có trong repo). Chạy test: `make -f tasks.mk test`.

## Dữ liệu và giấy phép

- Dữ liệu: **MOOCCubeX**, tập con ngành Khoa học máy tính, học kỳ thu 2020. Giấy phép GPL-3.0.
  Tải tại https://github.com/THU-KEG/MOOCCubeX, chỉ cần các file liệt kê trong `configs/data.yaml`.
- Trích dẫn: Yu et al., *MOOCCubeX: A Large Knowledge-centered Repository for Adaptive Learning in MOOCs*, CIKM 2021.
- Thư viện giao diện đi kèm: Bootstrap (MIT), Cytoscape.js (MIT), font Nunito (OFL).
