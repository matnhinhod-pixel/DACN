# HGNN Learning Recommendation System

Đồ án chuyên ngành: hệ gợi ý video học tiếp theo trên MOOC bằng Heterogeneous
Graph Neural Network (R-GCN), có giải thích kiểm chứng được.

> **Research prototype**, không phải sản phẩm thị trường. Giá trị nằm ở phương
> pháp và bằng chứng (R-GCN có vượt baseline không, trong điều kiện nào).

## Kết quả chính (test, pool toàn cục, 841 sinh viên)
| Model | Recall@10 |
|---|---|
| Course-order | 0,1992 |
| **R-GCN** (5 seed) | 0,0698 ± 0,0105 |
| LightGCN | 0,0557 |
| Content-based | 0,0466 |
| R-GCN chỉ student–video | 0,0388 |
| GCN đồng nhất | 0,0324 |
| Popularity | 0,0073 |

R-GCN hơn graph chỉ student–video (RQ1) và GCN đồng nhất (RQ2), nhưng **thua Course-order**
(RQ3). Với RQ1, đối chứng đồ thị xáo trộn cho thấy phần lợi ích do *nội dung* quan hệ concept/khóa mới là
xu hướng (test 3/5 seed), chưa đạt tiêu chí. Giải thích bằng đường đi đạt **partial fidelity**. Chi tiết, kiểm định và giới hạn:
[docs/methodology.md](docs/methodology.md).

Kiểm tra thêm (tiêu chí chốt trước khi có số):
- **Vì sao thua Course-order:** 71% video đáp án nằm phía trước trong cùng khóa; R-GCN không biết sinh viên đang ở đâu trong khóa.
- **Kết hợp với Course-order** (3 cách: R-GCN xếp lại, trộn điểm, xếp lại có học biết vị trí): không cách nào hơn Course-order
  ổn định → khi đã biết vị trí trong khóa, điểm R-GCN không thêm giá trị đo được.
- **Ablation:** bỏ quan hệ khóa–video (`contains`) làm R@10 tụt 0,0698 → 0,0438, đóng góp riêng duy nhất đạt tiêu chí.
- **RQ2 cân tham số:** R-GCN cùng số tham số với GCN đồng nhất vẫn hơn → lợi thế không do model lớn hơn.
- **Sinh viên mới:** chưa xem và chưa đăng ký thì R-GCN kém Popularity ~3 lần → demo dùng Popularity cho nhóm này.
- **Tái lập:** chạy lại từ commit sạch cho số trùng từng chữ số.

## Trạng thái
| Giai đoạn | Nội dung | Trạng thái |
|---|---|---|
| L1 | Bảng so sánh model, RQ1–RQ3, 5 seed, Holm | Xong |
| L2 | Giải thích bằng đường đi + fidelity có đối chứng | Xong |
| Demo | FastAPI + web sinh viên / quản trị | Xong |
| Làm chắc | Target train lại, tái lập, dự phòng sinh viên mới | Xong (2026-12-06) |
| GĐ2 | Năng lực xấp xỉ từ hành vi xem (RQ4) | Xong (2026-12-06): **không đạt** — mức phủ không giúp |
| GĐ3 | Gợi ý theo mục tiêu + lộ trình (chỉ demo) | Implemented, chưa Validated (2026-12-06): `/courses`, `/path`, thẻ lộ trình |
| GĐ4 | Tùy chọn: hệ hai tầng / attention / khảo sát nhỏ | Cổng 0 hệ hai tầng **không đạt** (2026-12-06): Course-order top-100 → R-GCN xếp lại 0,176 < Course-order 0,216 (val) → không làm 4.2 · **Hướng ứng dụng** (Implemented + Tested, chưa Validated): hai thẻ "Học tiếp" (Course-order) / "Có thể bạn bỏ lỡ" (R-GCN), bấm "Đã xem" → tính lại ~0,5 s không train lại, một lý do chính + "Xem thêm" |
| Trực quan hóa | Trang Quản trị: "So với thực tế", nhóm theo độ phổ biến, "Mở rộng đã thử" (2026-12-12 thêm xếp lại có học + bài đã bỏ qua) | Implemented + Tested (2026-12-09), chỉ mô tả, số tính lại từ artifacts |
| Đăng nhập | Đăng nhập + phân quyền (quản trị / sinh viên), KHÔNG có đăng ký; tài khoản cố định | Implemented + Tested (2026-12-12), **chỉ phục vụ demo**, không phải hệ thống bảo mật thực tế |
| Trộn điểm | Course-order + λ·R-GCN (λ chọn trên val, không train lại) | **Không đạt** (2026-12-10): test 0,2012 vs 0,1992, CI chứa 0 ở 5/5 seed — `analysis.py --fusion` |
| Đồ thị xáo trộn | Nối lại ngẫu nhiên covers + contains giữ bậc (đối chứng nội dung đồ thị) | **Không đạt tiêu chí** (2026-12-10): test 0,0698 vs xáo 0,0497; CI>0 val 5/5, test 3/5 — `report.py --shuffle` |
| Xếp lại có học | Tầng 2 biết vị trí: hồi quy logistic trên đặc trưng vị trí/khóa/phổ biến + R-GCN, học trên val | **Không đạt** (2026-12-11): test 0,1984 vs Course-order 0,1992; bỏ đặc trưng R-GCN 0,1997; CI>0 0/5 seed — `analysis.py --ltr` |
| Bài đã bỏ qua | Trong các bài cùng khóa đã bỏ qua trước vị trí đang học: R-GCN vs luật "gần neo nhất" đoán bài sẽ quay lại (Hit@3) | **Không khác biệt ổn định** (2026-12-11): test 0,180 vs luật 0,187 vs ngẫu nhiên 0,171 (91 sinh viên); CI>0 0/5 → khuyến nghị luật — `analysis.py --skipped` |

## Cài đặt (Ubuntu, CPU, Python 3.12)
Makefile của dự án tên là `tasks.mk`, nên lệnh nào cũng kèm `-f tasks.mk`.
```bash
make -f tasks.mk setup      # tạo .venv + torch CPU + dependencies
source .venv/bin/activate   # các lệnh dưới cần venv đang bật
make -f tasks.mk test       # leakage BẮT BUỘC pass
```
Clone mới chưa có `data/` và `model.pt` (không commit), nên test cần dữ liệu thật sẽ skip.

## Quy trình
| Lệnh (`make -f tasks.mk …`) | Việc |
|---|---|
| `etl` | Lọc CS subset từ file thô → Parquet (đo peak RAM) |
| `graph` | Build HeteroData + temporal split |
| `baseline` | Popularity, Course-order, Content-based qua khung đánh giá |
| `train-l1` | Train lại 4 model GNN của bảng L1 × 5 seed (~1 giờ CPU; ghi đè `*_wd0_s*`, đặt `L1_TAG=…` để giữ bản cũ) |
| `repro` | Train R-GCN seed 42 vào `rgcn_repro_s42` rồi so R@10 với `rgcn_wd0_s42` |
| `report`, `analysis` | Bảng L1 và phân tích RQ1–RQ3 từ artifacts đã train |
| `explain`, `explain-sanity`, `explain-compare`, `explain-best` | Giải thích + fidelity (mỗi lần fidelity ~1 giờ CPU) |
| `ablation`, `ablation-graph`, `ablation-nofilter` | Chạy ablation (5 seed) |
| `report-ablation`, `analysis-ablation`, `report-final` | Bảng ablation, phân tích lỗi, kiểm định Holm |
| `api` | FastAPI + giao diện web tại http://127.0.0.1:8000/ |

Train một model: `src/train/run.py`, ví dụ
```bash
python src/train/run.py --model rgcn --seed 1 --tag thu_s1 --no-log   # → artifacts/rgcn_thu_s1/
```
Tái lập đã kiểm (2026-12-06): R-GCN seed 42 chạy lại từ commit sạch d16e03f cho R@10 val/test **trùng từng chữ số**
với số đã báo cáo (CPU 1 luồng, `train.deterministic: true`).

## Giao diện
**Đăng nhập (2026-12-12, chỉ phục vụ demo):** mở trang nào cũng phải đăng nhập ở `/login.html`. Mật khẩu demo chung
**`a`** cho mọi tài khoản (đổi 2026-12-23): `admin` (quản trị) và 20 sinh viên demo, tên đăng nhập **`1` … `20`** xếp theo
số video đã xem TĂNG dần (`1` = U_13450354, 3 video · `20` = U_997506, 27 video); bảng tên ↔ mã sinh viên trong
`configs/auth.yaml` (file chỉ chứa mã băm scrypt). Không có đăng ký: sinh viên mới chỉ nhận Popularity
(Kết quả A) nên tài khoản mới không có gì để minh họa.

| | Sinh viên | Quản trị |
|---|---|---|
| `/` | chỉ dữ liệu của chính mình (API người khác → 403) | mọi sinh viên |
| `/admin.html`, `/admin/*` | bị chặn | ✓ |

Hạn chế (demo): không chống dò mật khẩu, không HTTPS, không đổi mật khẩu. Khóa ký phiên: biến môi trường `HGNN_SECRET`,
không đặt → sinh ngẫu nhiên mỗi lần khởi động (phải đăng nhập lại). Đổi mật khẩu: `python -m src.serving.auth hash`.

- `/` — sinh viên: top-5 gợi ý, đồ thị giải thích, hồ sơ học tập. Sinh viên chưa xem và chưa đăng ký khóa nào
  (379/4.845) được gợi ý bằng Popularity, có cảnh báo "không cá nhân hóa".
- `/admin.html` — model & RQ, explainability, dữ liệu, tra cứu sinh viên.

Cần `data/` và các artifacts đã train trên máy. Chi tiết: [frontend/README.md](frontend/README.md).

## Phần cứng & môi trường
- Ubuntu, i5-11320H, **8 GB RAM**, không GPU CUDA.
- ETL streaming (DuckDB → Parquet). **Toàn bộ train chạy trên CPU của máy này**
  (R-GCN ~5 giây/epoch, ~1 GB RAM), không dùng GPU cloud.
- Tái lập: `train.deterministic: true` (CPU 1 luồng); version pin trong `requirements.txt`.

## Cấu trúc
```
configs/     tham số (YAML) — đổi thí nghiệm không sửa code
src/etl/     lọc dữ liệu, build graph (streaming, 8 GB-safe)
src/graph/   schema + temporal split (chống leakage) + sampling
src/models/  baseline + R-GCN (cùng interface base.py)
src/eval/    metrics, full ranking, explainability, báo cáo
src/train/   vòng train, entrypoint
src/serving/ FastAPI (nạp model tĩnh)
frontend/    HTML + JS thuần, thư viện lưu sẵn (chạy offline)
tests/       leakage, metrics, evaluate, R-GCN, explain, API + E2E (87 test)
docs/        methodology.md, architecture.md
artifacts/   metrics.json + báo cáo (.md) của các run
```

## Nguyên tắc (xem DAILY_CHECKLIST)
1. Luôn có một thứ chạy end-to-end. 2. Đổi một biến mỗi run. 3. Mỗi ngày một
artifact. 4. Số đẹp bất thường → nghi leakage. 5. Chưa khóa lõi thì chưa mở rộng.

## Dữ liệu
MOOCCubeX (mooccube2), CS subset, học kỳ thu 2020. License GPL-3.0. Trích dẫn Yu et al., CIKM 2021.
Tải: https://github.com/THU-KEG/MOOCCubeX — chỉ tải file cần (xem `configs/data.yaml`).
