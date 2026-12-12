# Mô hình thống kê và học máy
| Mô hình | Công thức / thuật toán | Giả định | Ghi chú |
|---|---|---|---|
| Baseline | 1-0,99^27 | đều, độc lập | mốc so sánh |
| Tần suất thực nghiệm, Laplace | (k+a*p0)/(n+a) | dừng | Laplace a=1 quá khớp |
| Beta-Binomial | như trên, a chọn trên validation | p mỗi số ~ Beta | a chọn = 30000: co hẳn về p0 |
| Dirichlet-Multinomial | theta=(c+a/100)/(27n+a); 1-(1-theta)^27 | đa thức | |
| Cửa sổ 7/14/30, chồng lấn và rời (7/7/16) | trọng số dò lưới bước 0,1 | đà ngắn hạn | |
| EWMA | p0+lambda(e-p0) | trí nhớ giảm dần | |
| Markov 2 trạng thái, HMM 2 trạng thái | ma trận chuyển / Baum-Welch | trạng thái ẩn | |
| Survival theo gap | hazard gộp h(g) | xác suất phụ thuộc độ gan | |
| Chuyển tiếp trễ 1,2,3,7 | trung bình P(n\|m) làm trơn | bạc nhớ | |
| Poisson, Negative Binomial | hồi quy số nháy -> P(>=1) | GLM | |
| Logistic thường, L1, L2 | 56 đặc trưng | tuyến tính log-odds | |
| Random Forest, Extra Trees, LightGBM, XGBoost, CatBoost | cây | phi tuyến | chỉ LightGBM được dò siêu tham số |
| Ensemble | tổ hợp lồi tối thiểu log loss validation | | trọng số được phép = 0 |
Không dùng deep learning: tín hiệu đo được ở mức 0 nên mạng lớn hơn chỉ tăng quá khớp. Không chạy Optuna: dùng dò lưới nhỏ.
