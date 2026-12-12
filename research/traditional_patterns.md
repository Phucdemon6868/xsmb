# Phương pháp soi cầu: cơ chế, công thức, kết quả kiểm chứng
Ngày truy cập nguồn: 2026-12-12 (URL trong sources.md). Ký hiệu: d = chữ số, S_t = tập lô kỳ t, p0 = 23,77%.
Số liệu từng biến thể (đúng ngoài mẫu, khoảng tin cậy, p hiệu chỉnh): reports/traditional_rules.csv.
Code: src/traditional_patterns.py, src/discovery.py.

| Phương pháp | Công thức kỳ t | Giả định ngầm | Ưu / nhược | Rủi ro ngụy tương quan | Kết quả |
|---|---|---|---|---|---|
| Lô rơi (trễ 1,2,3,7; theo giải ĐB, 1, 3, 6, 7; 2 nháy) | chọn S_{t-k} | kỳ trước ảnh hưởng kỳ sau | dễ hiểu / nhiều biến thể | chọn biến thể đẹp nhất sau khi xem | không biến thể nào đạt |
| Cầu đảo (trễ 1–7) | AB thuộc S_{t-k} -> BA | liên hệ AB-BA | dễ / không có cơ chế | 7 độ trễ = 7 lần thử | không đạt |
| Bóng dương (0-5,1-6,2-7,3-8,4-9) | đổi từng chữ số của đề, giải 7 | ánh xạ cố định có ý nghĩa | tái lập được / tuỳ tiện | nhiều bảng bóng khác nhau | không đạt |
| Bóng âm (0-7,1-4,2-9,3-6,5-8) | như trên | như trên | như trên | như trên | không đạt |
| Cầu tổng, chạm đề | (A+B) mod 10; đầu/đuôi chứa A hoặc B | tổng/chạm lan truyền | phủ rộng / chọn nhiều số nên hay "trúng" | hit rate cao do số lượng | không đạt |
| Đầu/đuôi câm, về nhiều | nhóm vắng hoặc đông nhất kỳ trước | cân bằng hoặc đà | hai giả định ngược nhau | chọn hướng sau khi xem | không đạt |
| Pascal thuận/nghịch | cộng kề mod 10 chuỗi ĐB+G1 (hoặc G1+ĐB) tới 2 số, lấy cả đảo | biến đổi mang thông tin | tái lập được / không cơ chế | — | không đạt |
| Ghép ĐB–G1, hiệu chữ số | xem code | như trên | — | — | không đạt |
| Lô gan >=5,10,15,20 kỳ | chọn n có gap>=d | "sắp về" | — | gambler's fallacy; mẫu gan dài nhỏ | không đạt |
| Số nóng / lạnh 30 kỳ | top 10 theo tần suất | đà / hồi quy | — | — | không đạt |
| Chuỗi về liên tiếp 1–7 kỳ | n có mặt k kỳ liền | đà | — | mẫu rất nhỏ khi k lớn (6 kỳ: 22 mẫu test cho 45%) | không đạt |
| Cầu vị trí (mọi cặp 107x107, trễ 1,2,3,7) | 10*d_i + d_j của kỳ t-k | vị trí chữ số mang thông tin | tự động / 45.796 giả thuyết | cực cao | 0 cầu qua BH; dữ liệu ngẫu nhiên cho chuỗi dài tương đương |
| Cặp A->B (ma trận 100x100) | P(B_t \| A_{t-k}) | bạc nhớ | có lift / 40.000 giả thuyết | cực cao | 0 cặp qua BH; lift top-100 về ~1 ngoài mẫu |
| Theo thứ trong tuần | tần suất riêng từng thứ | đài quay khác nhau | — | mẫu chia 7 | p đồng nhất = 0,36 |
