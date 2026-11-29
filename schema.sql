-- schema.sql : CSDL quản trị đặc trưng ảnh món ăn (MySQL 8.x)
CREATE DATABASE IF NOT EXISTS food_cbir CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE food_cbir;

DROP TABLE IF EXISTS shape_feature;
DROP TABLE IF EXISTS texture_feature;
DROP TABLE IF EXISTS color_feature;
DROP TABLE IF EXISTS dist_stats;
DROP TABLE IF EXISTS image;
DROP TABLE IF EXISTS dish;

-- Món ăn (31 lớp = 31 thư mục con)
CREATE TABLE dish (
  dish_id    INT AUTO_INCREMENT PRIMARY KEY,
  dish_name  VARCHAR(100) NOT NULL UNIQUE
);

-- Ảnh gốc (metadata)
CREATE TABLE image (
  image_id   INT AUTO_INCREMENT PRIMARY KEY,
  dish_id    INT NOT NULL,
  file_name  VARCHAR(255) NOT NULL,
  file_path  VARCHAR(500) NOT NULL,       -- đường dẫn tương đối so với thư mục dữ liệu
  width      INT NOT NULL,
  height     INT NOT NULL,
  CONSTRAINT fk_image_dish FOREIGN KEY (dish_id) REFERENCES dish(dish_id) ON DELETE CASCADE,
  UNIQUE KEY uq_path (file_path)
);

-- Bộ đặc trưng 1: MÀU SẮC
CREATE TABLE color_feature (
  image_id   INT PRIMARY KEY,
  hsv_hist   JSON NOT NULL,   -- 256 giá trị (16 H x 4 S x 4 V), tổng = 1
  dominant   JSON NOT NULL,   -- 3 màu chủ đạo: [[L,a,b,tỉ lệ], ...]
  moments    JSON NOT NULL,   -- 9 giá trị: (mean,std,skew) của H,S,V
  CONSTRAINT fk_color_image FOREIGN KEY (image_id) REFERENCES image(image_id) ON DELETE CASCADE
);

-- Bộ đặc trưng 2: KẾT CẤU BỀ MẶT
CREATE TABLE texture_feature (
  image_id        INT PRIMARY KEY,
  lbp             JSON NOT NULL,   -- 10 bin LBP uniform
  glcm_contrast   FLOAT NOT NULL,
  glcm_dissim     FLOAT NOT NULL,
  glcm_homogen    FLOAT NOT NULL,
  glcm_energy     FLOAT NOT NULL,
  glcm_corr       FLOAT NOT NULL,
  edge_hist       JSON NOT NULL,   -- 8 hướng cạnh
  edge_density    FLOAT NOT NULL,
  CONSTRAINT fk_tex_image FOREIGN KEY (image_id) REFERENCES image(image_id) ON DELETE CASCADE
);

-- Bộ đặc trưng 3: HÌNH DẠNG & BỐ CỤC
CREATE TABLE shape_feature (
  image_id      INT PRIMARY KEY,
  area_ratio    FLOAT NOT NULL,
  perimeter     FLOAT NOT NULL,
  aspect_ratio  FLOAT NOT NULL,
  circularity   FLOAT NOT NULL,
  solidity      FLOAT NOT NULL,
  hu            JSON NOT NULL,     -- 7 Hu moments (log-scale, chuẩn hoá)
  layout        JSON NOT NULL,     -- 9 giá trị: HSV TB của 3 vòng đồng tâm
  CONSTRAINT fk_shape_image FOREIGN KEY (image_id) REFERENCES image(image_id) ON DELETE CASCADE
);

-- Thống kê khoảng cách (dùng chuẩn hoá các độ đo về cùng thang)
CREATE TABLE dist_stats (
  measure    VARCHAR(40) PRIMARY KEY,
  mean_dist  DOUBLE NOT NULL
);
