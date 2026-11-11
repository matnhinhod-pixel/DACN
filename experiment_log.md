# Experiment Log

> Mỗi run train/đánh giá ghi MỘT dòng. Đây là bằng chứng tái lập — khi hội đồng
> hỏi "sao em biết cái này tốt hơn", bảng này trả lời. Chỉ đổi 1 biến mỗi run.

| Ngày | Model | Config/đổi gì | Seed | Recall@5 | NDCG@5 | HitRate@5 | Nhận xét |
|------|-------|---------------|------|----------|--------|-----------|----------|
| 2026-11-11 | popularity | test · pool global · warm | 42 | 0.0036 | 0.0030 | 0.0119 | sàn: R@10=0,0073 [0,0037–0,0116]; cùng 10 video cho mọi người (cover@10 0,5%) |
| 2026-11-11 | course_order | test · pool global · warm | 42 | 0.1224 | 0.1156 | 0.2224 | MẠNH như dự đoán: R@10=0,1992 [0,1745–0,2223], ~27× popularity; mốc R-GCN phải vượt |

## Ghi chú chạy quan trọng
- **2026-11-11 — khung đánh giá W04.** 841 warm user test (689 val). Pool chính `global` (4.098 video,
  không trần), phụ `enrolled_courses` (trần Recall test 0,828). Số đầy đủ: `artifacts/<model>/metrics.json`.
- **2026-11-11 — số đổi bất ngờ → đã truy nguyên.** Course-order cùng seed cho R@5 0,1208 rồi 0,1059.
  Nguyên nhân: `last[src] = dst` với chỉ số trùng — PyTorch không đảm bảo thứ tự ghi → "video gần
  nhất" chọn ngẫu nhiên. Sửa bằng scatter_reduce(amax) + test hồi quy. Sau sửa: 5 lần chạy đều 0,1224.
  Hai dòng log trước khi sửa đã xóa (không tái lập được).
- Course-order pool hẹp < pool global (test R@10 0,1708 vs 0,1992): khi video gần nhất không thuộc khóa
  đã đăng ký, model theo thứ tự khóa khác — các video đó bị pool hẹp loại. Không phải lỗi.
- Course-order = thứ tự khóa + phá hòa bằng độ phổ biến (×0,001). Ghi rõ trong báo cáo.
