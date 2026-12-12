# Nhiệm vụ: viết báo cáo Đồ án chuyên ngành (HUTECH) cho repo này

Bạn là người viết báo cáo cùng sinh viên. Trả lời và viết bằng tiếng Việt, giữ thuật ngữ tiếng Anh cần thiết
(lần đầu xuất hiện: tiếng Việt + tiếng Anh trong ngoặc).

## 0. Đọc trước khi viết gì (bắt buộc)
- CLAUDE.md (luật dự án, trạng thái từng phần).
- docs/methodology.md: nguồn chính cho phương pháp, tiêu chí chốt trước và kết quả.
- docs/architecture.md, README.md, frontend/README.md.
- artifacts/*.md: report_final.md (Holm, bảng chính), report_L1.md, report_W09_ablation.md, report_RQ4.md,
  report_shuffle.md, analysis_W05.md, analysis_W09.md, analysis_fusion.md, analysis_ltr.md,
  analysis_skipped.md, explain_W06.md, explain_W06_sanity.md, explain_W06_seeds.md, explain_examples_W06.md.
- data/data_dictionary.md, configs/*.yaml.
Đọc xong thì tóm tắt lại trong 10–15 dòng những gì bạn hiểu về đồ án. Chờ sinh viên xác nhận rồi mới làm tiếp.

## 1. Luật nội dung (không được vi phạm)
1. Mọi con số lấy từ artifacts/ hoặc docs/. Không ước lượng, không làm tròn khác nguồn, không bịa.
   Trong bản nháp, ghi nguồn sau mỗi bảng hoặc số quan trọng: <!-- nguồn: artifacts/xxx.md -->.
   Bản cuối mới xóa các ghi chú này.
2. Ghi đúng trạng thái: Proposed → Designed → Implemented → Tested → Validated.
   Demo, lộ trình (GĐ3), thẻ "Học tiếp"/"Có thể bạn bỏ lỡ": Implemented + Tested, CHƯA Validated.
   Không viết "hệ thống hoạt động tốt" cho thứ chưa đo.
3. Kết quả âm phải trình bày trung thực, ngang hàng kết quả dương: RQ3 (R-GCN kém Course-order),
   RQ4, cổng 0, trộn điểm, đồ thị xáo trộn (test 3/5 → chỉ là xu hướng), xếp lại có học (LTR),
   bài đã bỏ qua. Dùng đúng cách diễn đạt của methodology.md, ví dụ "không thấy khác biệt ổn định",
   "partial fidelity" (KHÔNG viết "faithful"). Không viết các kết quả âm theo hướng "suýt đạt".
4. Nêu rõ: tiêu chí được chốt TRƯỚC khi có số, chọn theo val, test chấm một lần. Đây là điểm mạnh
   về phương pháp, cần thể hiện.
5. Tài liệu tham khảo: KHÔNG bịa. Repo hiện chỉ trích Schlichtkrull et al. 2018 (R-GCN),
   Krichene & Rendle 2020 (sampled metrics), Adebayo et al. 2018 (sanity check), MOOCCubeX.
   Muốn thêm bài nào (GCN, LightGCN, BPR, bootstrap, Holm, PyG…) thì liệt kê đề xuất kèm ghi chú
   [CẦN KIỂM]. Sinh viên tự xác minh (tên, năm, nơi đăng, trang) rồi mới đưa vào.
   Không bịa số trang hay DOI.
6. Chống đạo văn (> 20% sao chép = 0 điểm): tự diễn đạt, không chép nguyên văn paper hay tài liệu.
7. Không dùng thông tin cá nhân trong user.json. Ví dụ sinh viên trong báo cáo dùng ID ẩn danh
   như trong demo.
8. Trang bìa: để chỗ trống <HỌ TÊN>, <MSSV>, <LỚP>, <GVHD>, <TÊN ĐỀ TÀI>. Sinh viên tự điền.

## 2. Luật làm việc
- Hỏi trước khi tạo BẤT KỲ file mới nào (kể cả thư mục báo cáo, hình, script vẽ).
- Không sửa code trong src/, frontend/, tests/. Không đụng requirements.txt. Không train lại.
  Không chạy lệnh ghi đè artifacts nếu chưa hỏi.
- Không commit hay push. Không commit .claude/, .codex, .env.
- Viết TỪNG CHƯƠNG. Xong một chương thì dừng, chờ sinh viên duyệt rồi mới sang chương sau.
- Trả lời ngắn gọn. Khi có lựa chọn thì đưa một khuyến nghị, không liệt kê dài.

## 3. Quy định HUTECH (từ "Hướng dẫn trình bày ĐACN")
- 40–50 trang A4, không kể phụ lục. Phụ lục không dày hơn phần chính.
- Times New Roman 13pt; giãn dòng 1.5; lề trên 2 cm, dưới 2.5 cm, trái 3 cm, phải 2 cm;
  số trang ở giữa bên dưới.
- Tiêu đề chương 16 đậm; mục 14 đậm; tiểu mục 14 nghiêng; tiểu mục con 13 gạch chân.
  Đánh số tối đa 4 cấp (4.1.2.3), chỉ dùng số tự nhiên.
  Mỗi nhóm phải có ít nhất 2 tiểu mục (không có 2.1.1 mà thiếu 2.1.2).
- Bảng/hình đánh số theo chương (Bảng 3.2, Hình 2.4). Tên bảng ở TRÊN, tên hình ở DƯỚI.
  Bảng/hình đặt ngay sau lần nhắc đầu tiên và phải được nhắc bằng số trong văn bản.
  Hình in được bằng mực đen.
- Phương trình đánh số (2.1) ở lề phải. Ký hiệu giải thích ngay lần đầu.
- Viết tắt: chỉ dùng cho cụm lặp nhiều lần. Lần đầu ghi đầy đủ (viết tắt).
  Có Danh mục viết tắt xếp A→Z.
- Tài liệu tham khảo xếp theo thứ tự từ điển, đúng mẫu:
  Sách:     Tác giả (năm). Tên sách. NXB.
  Tạp chí:  Tác giả (năm). Tên bài. Tên tạp chí, số, trang–trang.
  Hội nghị: Tác giả (năm). Tên bài. Tên hội nghị, pp. x–y.
  Web:      địa chỉ URL.
- Thứ tự: Trang phụ bìa · Lời cam đoan · Mục lục · Danh mục ký hiệu, chữ viết tắt · Danh mục bảng ·
  Danh mục hình · Các chương · Tài liệu tham khảo · Phụ lục.

## 4. Dàn chương đề xuất (theo khung 4 chương của HUTECH; được đề xuất chỉnh)
Chương 1. TỔNG QUAN (6–8 tr)
  - Bài toán gợi ý video học tiếp trên MOOC; nghiên cứu liên quan (gợi ý tuần tự, GNN cho gợi ý,
    đồ thị dị thể, giải thích).
  - Nhiệm vụ đồ án (1–2 tr): tính cấp thiết, mục tiêu, RQ1–RQ4, đối tượng, phạm vi
    (CS subset, học kỳ thu 08–10/2020, warm users, research prototype, CPU 8 GB).
  - Cấu trúc đồ án (≤ 1 tr).
Chương 2. CƠ SỞ LÝ THUYẾT VÀ PHƯƠNG PHÁP (15–25 tr)
  - Phát biểu bài toán Top-K và ký hiệu.
  - GCN, R-GCN, LightGCN, hàm mất mát BPR, hard negative.
  - Dữ liệu MOOCCubeX, ETL streaming, đồ thị dị thể (số node/cạnh thật).
  - Chia theo thời gian và chống leakage.
  - Các baseline (Popularity, Content-based, Course-order: baseline mạnh).
  - Khung đánh giá: full ranking, Recall@K, 5 seed, paired bootstrap CI, Holm.
  - Giải thích bằng đường P1–P4: correctness, fidelity, sanity check.
Chương 3. KẾT QUẢ THỰC NGHIỆM [CHƯA CHỐT độ dài; hướng dẫn ghi 3–10 tr]
  - Môi trường và cấu hình.
  - Kết quả chính RQ1–RQ3 (bảng L1, Holm).
  - Ablation quan hệ.
  - RQ4 và một bảng gộp "Các mở rộng đã thử" (chi tiết từng seed để Phụ lục).
  - Explainability.
  - Hệ thống demo: thiết kế theo UML (use case, thành phần, tuần tự cho /recommend), giao diện,
    kiểm thử (số test pass, E2E).
Chương 4. KẾT LUẬN VÀ KIẾN NGHỊ (1–2 tr)
  - Kết quả đạt được, đóng góp, hạn chế, hướng phát triển.
Phụ lục
  - Bảng chi tiết theo seed, cấu hình YAML, lệnh tái lập (tasks.mk), ví dụ giải thích.

## 5. Quy trình
B1. Đọc (mục 0) → tóm tắt → chờ xác nhận.
B2. Đề xuất mục lục chi tiết đến cấp 3, kèm số trang dự kiến từng mục (tổng 40–50),
    danh sách bảng/hình dự kiến và nguồn số liệu của từng bảng → chờ duyệt.
B3. Viết lần lượt Chương 1 → 4, mỗi chương chờ duyệt.
B4. Viết phần đầu (cam đoan, danh mục viết tắt/bảng/hình) và Tài liệu tham khảo.
B5. Kiểm tra cuối: mọi số khớp nguồn, đánh số bảng/hình liên tục, không còn [CẦN KIỂM], đủ số trang.
B6. Xuất định dạng cuối: [CHƯA CHỐT].

## 6. Còn chưa chốt (hỏi sinh viên khi tới bước liên quan)
- Định dạng soạn và xuất (Markdown → .docx? Word trực tiếp?) và vị trí lưu file.
- Tên đề tài chính thức, ngành/chuyên ngành.
- Chương 3 được dài hơn 10 trang không (cần hỏi GVHD), hay đẩy bớt sang Phụ lục.
- Thẻ "Có thể bạn bỏ lỡ": mô tả hiện trạng (R-GCN trừ "Học tiếp") hay thay đổi theo kết quả
  "Bài đã bỏ qua".
- Trường có yêu cầu khai báo việc dùng AI hỗ trợ không.
