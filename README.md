# Dự đoán lô tô XSMB
## Dùng hằng ngày
Bấm đúp CHAY_APP.bat (hoặc `python app.py`), trình duyệt mở http://127.0.0.1:8765, bấm DỰ ĐOÁN HÔM NAY.
- Trước 18:15 dự đoán cho hôm nay, sau đó cho ngày mai. Mỗi kỳ chỉ lưu một lần, không sửa, không xóa (data/history.sqlite).
- Nguồn chậm cập nhật thì nhập tay ở cuối trang.
- Thuật toán được cố định trong config/strategy.json. Muốn chọn lại: `python main.py backtest` rồi `python strategy_backtest.py`
  (làm thưa, ví dụ vài tháng một lần; không đổi chỉ vì vài ngày sai).
Chưa chế độ nào chứng minh được là hơn chọn ngẫu nhiên. Xem reports/strategy_backtest.json và reports/rules_extended.csv.

# Nghiên cứu xác suất XSMB
    python -m pip install -r requirements.txt   # Windows dùng numba, không cần gcc
    python main.py update      # nối các kỳ mới (tải 1 file CSV nguồn, chỉ thêm ngày chưa có)
    python main.py all         # backtest (~11 phút, 2 nhân) + nghiên cứu (~3 phút) + dự báo
    python -m pytest -q tests
    uvicorn api:app --app-dir src
Kết quả nằm ở reports/. Nguồn chưa có kỳ mới nhất thì thêm 1 dòng vào data/raw/manual_updates.csv.
Sau khi có kỳ mới phải chạy lại backtest trước khi predict (chương trình sẽ nhắc).
Khác cấu trúc đề xuất: một số module được gộp (data.py, models.py, feature_engineering.py).
Đặc trưng: xem src/feature_engineering.py (một số tên ứng viên trong đề bài được gộp hoặc đổi tên).

## Bản web (miễn phí, GitHub Pages)
1. Cài GitHub Desktop, đăng nhập, File > Add local repository > chọn thư mục này > create a repository > Publish (bỏ chọn "Keep this code private").
2. Trên github.com: repo > Settings > Pages > Source: GitHub Actions.
3. Repo > Actions > du-doan > Run workflow. Xong sẽ có địa chỉ https://<tên tài khoản>.github.io/<tên repo>/
Web tự cập nhật nhiều lần mỗi ngày. Nguồn thiếu kết quả: sửa data/raw/manual_updates.csv ngay trên github.com (thêm 1 dòng).
Lịch sử chính thức nằm ở data/history.json.
