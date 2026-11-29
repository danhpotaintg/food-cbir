# Hệ CSDL tìm kiếm ảnh món ăn (BTL CSDL đa phương tiện – Nhóm 23)

## Cấu trúc
- `features.py`  – tiền xử lý, tách mặt nạ, trích rút đặc trưng **màu / kết cấu / hình dạng & bố cục**
- `schema.sql`   – lược đồ MySQL (dish, image, color_feature, texture_feature, shape_feature, dist_stats)
- `db.py`        – truy cập CSDL (MySQL; SQLite để thử nhanh)
- `build_db.py`  – trích đặc trưng toàn bộ ảnh và nạp vào CSDL
- `search.py`    – độ đo tương đồng + truy vấn top‑K
- `evaluate.py`  – đánh giá leave‑one‑out (P@5, Top‑1, mAP, ablation, ma trận nhầm lẫn) → thư mục `results/`
- `cli_search.py`– tìm kiếm bằng dòng lệnh, in các giá trị trung gian
- `app.py`       – giao diện demo Streamlit

## Chạy
1. Giải nén ảnh thành `data/<tên món>/*.jpg` (31 thư mục con).
2. `pip install -r requirements.txt`
3. MySQL Workbench: mở và chạy `schema.sql`.
4. Đặt biến môi trường (Windows cmd):  `set FOOD_DB=mysql://root:MATKHAU@localhost:3306/food_cbir`
   (thử nhanh không cần MySQL: `set FOOD_DB=sqlite:///food_cbir.db`)
5. `python build_db.py --data data`   (nạp đặc trưng)
6. `python evaluate.py`               (số liệu cho phần 4c)
7. `streamlit run app.py`             (demo, phần 5)
   Nếu thư mục ảnh không phải `data`: `set FOOD_DATA=duong_dan_thu_muc_anh`
