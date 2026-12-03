-- schema.sql : CSDL quản trị đặc trưng ảnh món ăn (MySQL 8.x)
CREATE DATABASE IF NOT EXISTS food_cbir CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE food_cbir;

DROP TABLE IF EXISTS csls_stats;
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
  hsv_hist   JSON NOT NULL,   -- Histogram HSV đồng tâm: toàn ảnh (256) + tâm (192) + viền (192) = 640 bin
  lab_hist   JSON NOT NULL,   -- Histogram Lab vùng màu món ăn (6x10x10 = 600 bin)
  dominant   JSON NOT NULL,   -- 5 màu chủ đạo trong Lab: [[L,a,b,tỉ lệ], ...]
  moments    JSON NOT NULL,   -- 9 giá trị: (mean,std,skew) của L,a,b
  CONSTRAINT fk_color_image FOREIGN KEY (image_id) REFERENCES image(image_id) ON DELETE CASCADE
);

-- Bộ đặc trưng 2: KẾT CẤU BỀ MẶT & VI CẤU TRÚC
CREATE TABLE texture_feature (
  image_id        INT PRIMARY KEY,
  lbp             JSON NOT NULL,   -- 70 bin Color-LBP đa tỉ lệ (L: R=1,2,3; a,b: R=1,2)
  glcm_contrast   FLOAT NOT NULL,
  glcm_dissim     FLOAT NOT NULL,
  glcm_homogen    FLOAT NOT NULL,
  glcm_energy     FLOAT NOT NULL,
  glcm_corr       FLOAT NOT NULL,
  edge_hist       JSON NOT NULL,   -- 8 hướng cạnh
  edge_density    FLOAT NOT NULL,
  vlad            JSON NOT NULL,   -- 192 chiều PCA-VLAD từ Dense Opponent-Lab RootSIFT
  CONSTRAINT fk_tex_image FOREIGN KEY (image_id) REFERENCES image(image_id) ON DELETE CASCADE
);

-- Bộ đặc trưng 3: HÌNH DẠNG & BỐ CỤC
CREATE TABLE shape_feature (
  image_id        INT PRIMARY KEY,
  area_ratio      FLOAT NOT NULL,
  perimeter       FLOAT NOT NULL,
  aspect_ratio    FLOAT NOT NULL,
  circularity     FLOAT NOT NULL,
  solidity        FLOAT NOT NULL,
  hu              JSON NOT NULL,     -- 7 Hu moments (log-scale, chuẩn hoá)
  layout          JSON NOT NULL,     -- 78 giá trị: Lab (mean,std) trên 4 vòng đồng tâm + lưới 3x3
  internal_shape  JSON NOT NULL,     -- 5 giá trị hình thái thành phần bên trong món ăn
  CONSTRAINT fk_shape_image FOREIGN KEY (image_id) REFERENCES image(image_id) ON DELETE CASCADE
);

-- Thống kê độ tương đồng (mean, std của từng độ đo thành phần để chuẩn hoá z-score)
CREATE TABLE dist_stats (
  measure    VARCHAR(40) PRIMARY KEY,
  mean_dist  DOUBLE NOT NULL,
  std_dist   DOUBLE NOT NULL DEFAULT 1.0
);

-- Thống kê độ tập trung láng giềng CSLS (giảm hiệu ứng hubness khi truy vấn)
CREATE TABLE csls_stats (
  image_id   INT PRIMARY KEY,
  r_val      DOUBLE NOT NULL,
  CONSTRAINT fk_csls_image FOREIGN KEY (image_id) REFERENCES image(image_id) ON DELETE CASCADE
);
