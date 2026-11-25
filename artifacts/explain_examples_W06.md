# Giải thích gợi ý W06 — tự sinh bởi `src/eval/explain.py --best`

Model `rgcn_wd0_s42` · test · 500 gợi ý. Mỗi gợi ý: đường có Δscore ĐO ĐƯỢC lớn nhất trong ≤ 3 đường ngẫu nhiên/loại. Chọn theo Δscore rồi kiểm faithful trên cùng dữ liệu → thiên lệch chọn lọc → áp DÙNG cách chọn cho model CHƯA train làm mốc: chỉ phần CHÊNH là đáng tin.

## Thống kê đường tốt nhất

| model | gợi ý có đường | % faithful (chính) | % faithful (chặt) | loại = P1_concept | loại = P2_same_course | loại = P3_enrolled | loại = P4_collaborative | % Δscore>0 mà hạng không tụt | CI95 |
|---|---|---|---|---|---|---|---|---|---|
| ĐÃ train | 479/500 | 0.9499 | 0.8863 | 0.0793 | 0.3716 | 0.4468 | 0.1023 | 0.4050 |  |
| CHƯA train (sanity) | 479/500 | 0.8852 | 0.7882 | 0.1566 | 0.3340 | 0.3716 | 0.1378 |  |  |
| CHÊNH (train − chưa train), chính | 479 cặp | 0.0647 |  |  |  |  |  |  | [0.038; 0.094] |
| CHÊNH (train − chưa train), chặt | 253 cặp |  | 0.0553 |  |  |  |  |  | [-0.004; 0.115] |

## Ví dụ (20 gợi ý đầu — 4 user × top-5; tên gốc tiếng Trung, dịch ở W07)

- **user 16 · #1** — Gợi ý «E.Insertionsort / 03E-3» vì bạn đã xem «E.Insertionsort / 03E-2» — cùng concept «前缀».  
  *Bằng chứng:* xóa đường này làm điểm giảm 1.646 — lớn hơn 10/10 đối chứng chính, 10/10 đối chứng chặt; thứ hạng #1 → #1.
- **user 16 · #2** — Gợi ý «E.Insertionsort / 03E-5» vì bạn đã xem «E.Insertionsort / 03E-2» — cùng concept «前缀».  
  *Bằng chứng:* xóa đường này làm điểm giảm 1.171 — lớn hơn 10/10 đối chứng chính, 10/10 đối chứng chặt; thứ hạng #2 → #2.
- **user 16 · #3** — Gợi ý «E.Insertionsort / 03E-6» vì nó cùng khóa «（疾风计划）数据结构(上)» với «E.Insertionsort / 03E-2» bạn đã xem.  
  *Bằng chứng:* xóa đường này làm điểm giảm 1.482 — lớn hơn 10/10 đối chứng chính, 10/10 đối chứng chặt; thứ hạng #3 → #13.
- **user 16 · #4** — Gợi ý «C.Sorted_list / 03C-1» vì nó cùng khóa «（疾风计划）数据结构(上)» với «E.Insertionsort / 03E-2» bạn đã xem.  
  *Bằng chứng:* xóa đường này làm điểm giảm 1.467 — lớn hơn 10/10 đối chứng chính, 10/10 đối chứng chặt; thứ hạng #4 → #15.
- **user 16 · #5** — Gợi ý «E.Insertionsort / 03E-8» vì nó cùng khóa «（疾风计划）数据结构(上)» với «D.Selectionsort / 03D-6» bạn đã xem.  
  *Bằng chứng:* xóa đường này làm điểm giảm 0.890 — lớn hơn 10/10 đối chứng chính, 7/10 đối chứng chặt; thứ hạng #5 → #12. ⚠ độ tin cậy thấp
- **user 46 · #1** — Gợi ý «基类与派生类类型转换 / 类型转换» vì nó cùng khóa «C++编程训练营» với «抽象类» bạn đã xem.  
  *Bằng chứng:* xóa đường này làm điểm giảm 0.512 — lớn hơn 10/10 đối chứng chính, 10/10 đối chứng chặt; thứ hạng #1 → #5.
- **user 46 · #2** — Gợi ý «导学» vì bạn đã xem «抽象类» — cùng concept «基类对象».  
  *Bằng chứng:* xóa đường này làm điểm giảm 0.156 — lớn hơn 10/10 đối chứng chính, 10/10 đối chứng chặt; thứ hạng #2 → #2.
- **user 46 · #3** — Gợi ý «派生类的构造和析构 / 派生类的复制构造函数» vì bạn đã xem «抽象类» — cùng concept «基类对象».  
  *Bằng chứng:* xóa đường này làm điểm giảm 0.198 — lớn hơn 10/10 đối chứng chính, 10/10 đối chứng chặt; thứ hạng #3 → #3.
- **user 46 · #4** — Gợi ý «模板 / 类模板» vì những người cũng đã xem «链表 / 链表的概念与结点类模板» như bạn đã xem video này.  
  *Bằng chứng:* xóa đường này làm điểm giảm 0.180 — lớn hơn 10/10 đối chứng chính, 9/10 đối chứng chặt; thứ hạng #4 → #4.
- **user 46 · #5** — Gợi ý «运算符重载 / 运算符重载的规则» vì nó cùng khóa «C++编程训练营» với «综合实例 / 第八章综合实例» bạn đã xem.  
  *Bằng chứng:* xóa đường này làm điểm giảm 0.422 — lớn hơn 10/10 đối chứng chính, 10/10 đối chứng chặt; thứ hạng #5 → #12.
- **user 70 · #1** — Gợi ý «6.2 用户故事与估算 / 讲课视频» vì nó cùng khóa «软件工程» với «5.2 项目沟通管理 / 讲课视频» bạn đã xem.  
  *Bằng chứng:* xóa đường này làm điểm giảm 0.819 — lớn hơn 10/10 đối chứng chính, 10/10 đối chứng chặt; thứ hạng #1 → #13.
- **user 70 · #2** — Gợi ý «4.3 敏捷开发过程 / 讲课视频» vì nó cùng khóa «软件工程» với «5.2 项目沟通管理 / 讲课视频» bạn đã xem.  
  *Bằng chứng:* xóa đường này làm điểm giảm 0.747 — lớn hơn 10/10 đối chứng chính, 10/10 đối chứng chặt; thứ hạng #2 → #12.
- **user 70 · #3** — Gợi ý «6.3 团队协作工具Tower / Tower工具介绍（1）» vì những người cũng đã xem «5.3 软件项目计划 / 讲课视频» như bạn đã xem video này.  
  *Bằng chứng:* xóa đường này làm điểm giảm 0.363 — lớn hơn 10/10 đối chứng chính, 10/10 đối chứng chặt; thứ hạng #3 → #4.
- **user 70 · #4** — Gợi ý «3.3 白盒测试方法 / 基本概念» vì những người cũng đã xem «5.3 软件项目计划 / 讲课视频» như bạn đã xem video này.  
  *Bằng chứng:* xóa đường này làm điểm giảm 0.439 — lớn hơn 10/10 đối chứng chính, 10/10 đối chứng chặt; thứ hạng #4 → #6.
- **user 70 · #5** — Gợi ý «4.1 软件过程 / 讲课视频» vì nó cùng khóa «软件工程» với «5.2 项目沟通管理 / 讲课视频» bạn đã xem.  
  *Bằng chứng:* xóa đường này làm điểm giảm 0.603 — lớn hơn 10/10 đối chứng chính, 10/10 đối chứng chặt; thứ hạng #5 → #17.
- **user 103 · #1** — Gợi ý «E.Insertionsort / 03E-3» vì nó thuộc khóa «数据结构(上)» bạn đã đăng ký.  
  *Bằng chứng:* xóa đường này làm điểm giảm 3.201 — lớn hơn 10/10 đối chứng chính, không có đối chứng chặt; thứ hạng #1 → #1.
- **user 103 · #2** — Gợi ý «C2.stack-App-parentheses / 04C2-1» vì nó thuộc khóa «数据结构(上)» bạn đã đăng ký.  
  *Bằng chứng:* xóa đường này làm điểm giảm 3.003 — lớn hơn 10/10 đối chứng chính, không có đối chứng chặt; thứ hạng #2 → #2.
- **user 103 · #3** — Gợi ý «B.Unsorted_list / 03B-4» vì nó thuộc khóa «数据结构(上)» bạn đã đăng ký.  
  *Bằng chứng:* xóa đường này làm điểm giảm 3.180 — lớn hơn 10/10 đối chứng chính, không có đối chứng chặt; thứ hạng #3 → #2.
- **user 103 · #4** — Gợi ý «E.Insertionsort / 03E-5» vì nó thuộc khóa «数据结构(上)» bạn đã đăng ký.  
  *Bằng chứng:* xóa đường này làm điểm giảm 3.187 — lớn hơn 10/10 đối chứng chính, không có đối chứng chặt; thứ hạng #4 → #2.
- **user 103 · #5** — Gợi ý «E.Insertionsort / 03E-2» vì nó thuộc khóa «数据结构(上)» bạn đã đăng ký.  
  *Bằng chứng:* xóa đường này làm điểm giảm 3.194 — lớn hơn 10/10 đối chứng chính, không có đối chứng chặt; thứ hạng #5 → #3.
