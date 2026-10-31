# Phương pháp (Methodology)

## Định vị một câu
Research prototype chứng minh: trên dữ liệu MOOC thật, R-GCN trên heterogeneous
graph có cải thiện chất lượng gợi ý video học tiếp theo so với baseline hay
không, và cung cấp giải thích kiểm chứng được. KHÔNG phải sản phẩm thị trường.

## Bài toán (đã chốt)
- **Target:** Top-K gợi ý VIDEO học tiếp theo. Question/concept chỉ là tín hiệu
  trong graph, KHÔNG làm target.
- **Positive:** lần đầu sinh viên xem một video (bỏ xem lại cho MVP).
- **Candidate pool:** video thuộc khóa đã đăng ký + liên quan (pool hẹp — ghi rõ).
- **Đánh giá:** full ranking, temporal split, Recall@5/10/20, NDCG, HitRate;
  ≥3 seeds, mean±std.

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

## Explainability (hai mức)
- **Correctness:** đường giải thích có thật trong train graph.
- **Fidelity:** deletion test — xóa cạnh trong đường, đo điểm tụt.
Không tuyên bố "faithful" nếu chưa đo fidelity.

## Ngoài phạm vi
Online learning, retraining tự động, A/B test, feedback loop, LMS thật, dữ liệu
người dùng thật, khẳng định nhân quả lên điểm số, gợi ý document làm target, LLM.

## Dữ liệu
MOOCCubeX (bộ mooccube2), lọc Computer Science subset. License GPL-3.0.
Trích dẫn: Yu et al., MOOCCubeX, CIKM 2021.
Lưu ý chất lượng: concept trích tự động (nhiễu — kiểm mẫu tay); prerequisite CS
trộn nhãn thủ công và nhãn máy (tách riêng, ưu tiên nhãn thủ công).
