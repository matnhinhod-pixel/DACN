# Data Dictionary (VIẾT TAY — artifact quan trọng nhất của W02)

> Ghi những gì BẠN THẤY THẬT trong dữ liệu, KHÔNG phải những gì tài liệu nói.
> Điền dần khi soi dữ liệu. Đây là căn cứ cho schema và là bằng chứng khi bảo vệ.

## Nguồn
- Dataset: MOOCCubeX (mooccube2), host: https://lfs.aminer.cn/misc/moocdata/data/mooccube2/
- License: GPL-3.0 · Trích dẫn: Yu et al., CIKM 2021

## Câu hỏi sống còn (trả lời trước)
- [ ] **user-video có timestamp không?** Trường tên gì? Định dạng? → _(điền)_
- [ ] **user-problem có đúng/sai + timestamp không?** → _(điền)_
- [ ] ID student/video/question có khớp giữa các file không? → _(điền)_

## Bảng trường (điền khi soi)
### user-video.json
| Trường | Kiểu | Ví dụ | Ghi chú |
|---|---|---|---|
|  |  |  |  |

### user-problem.json
| Trường | Kiểu | Ví dụ | Ghi chú |
|---|---|---|---|
|  |  |  |  |

### course.json / course-field.json
| Trường | Kiểu | Ví dụ | Ghi chú |
|---|---|---|---|
|  |  |  |  |

## Thống kê sau khi lọc CS subset (điền ở cuối W02)
- Số student: _(điền)_  |  video: _(điền)_  |  question: _(điền)_  |  concept: _(điền)_
- Số cạnh watched: _(điền)_  |  attempted: _(điền)_
- Khoảng thời gian (min–max timestamp): _(điền)_

## Chất lượng dữ liệu
- [ ] Kiểm 50–100 cặp concept–video bằng tay → ước lượng nhiễu: _(điền %)_
- [ ] prerequisite cs.json: tỷ lệ nhãn thủ công vs máy dự đoán: _(điền)_

## Quyết định rút ra
- (vd: dùng candidate pool hẹp theo khóa đăng ký vì ...)
