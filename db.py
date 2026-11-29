"""db.py - Lớp truy cập CSDL. Mặc định MySQL; có thể đổi sang SQLite (để test nhanh) qua biến môi trường.

  MySQL : set FOOD_DB=mysql://root:matkhau@localhost:3306/food_cbir
  SQLite: set FOOD_DB=sqlite:///food_cbir.db
"""
import json
import os
import re
import sqlite3
from urllib.parse import urlparse, unquote

import numpy as np

DB_URL = os.environ.get("FOOD_DB", "mysql://root:hoangdanh21@localhost:3306/food_cbir")

SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS dish (dish_id INTEGER PRIMARY KEY AUTOINCREMENT, dish_name TEXT UNIQUE NOT NULL);
CREATE TABLE IF NOT EXISTS image (image_id INTEGER PRIMARY KEY AUTOINCREMENT, dish_id INT NOT NULL,
  file_name TEXT, file_path TEXT UNIQUE, width INT, height INT);
CREATE TABLE IF NOT EXISTS color_feature (image_id INTEGER PRIMARY KEY, hsv_hist TEXT, dominant TEXT, moments TEXT);
CREATE TABLE IF NOT EXISTS texture_feature (image_id INTEGER PRIMARY KEY, lbp TEXT, glcm_contrast REAL, glcm_dissim REAL,
  glcm_homogen REAL, glcm_energy REAL, glcm_corr REAL, edge_hist TEXT, edge_density REAL);
CREATE TABLE IF NOT EXISTS shape_feature (image_id INTEGER PRIMARY KEY, area_ratio REAL, perimeter REAL, aspect_ratio REAL,
  circularity REAL, solidity REAL, hu TEXT, layout TEXT);
CREATE TABLE IF NOT EXISTS dist_stats (measure TEXT PRIMARY KEY, mean_dist REAL);
"""


class DB:
    def __init__(self, url: str = DB_URL):
        u = urlparse(url)
        self.kind = u.scheme
        if self.kind == "sqlite":
            path = unquote(u.path[1:]) if u.path.startswith("/") else u.path
            self.conn = sqlite3.connect(path)
            self.ph = "?"
        else:
            import pymysql
            self.conn = pymysql.connect(host=u.hostname, port=u.port or 3306, user=unquote(u.username or "root"),
                                        password=unquote(u.password or ""), database=u.path.lstrip("/"),
                                        charset="utf8mb4", autocommit=False)
            self.ph = "%s"

    # --- tiện ích
    def q(self, sql, params=()):
        cur = self.conn.cursor()
        cur.execute(sql.replace("?", self.ph), params)
        return cur

    def init_schema(self):
        """Với SQLite tự tạo bảng; với MySQL hãy chạy schema.sql trước."""
        if self.kind == "sqlite":
            self.conn.executescript(SQLITE_SCHEMA)

    def clear(self):
        for t in ["shape_feature", "texture_feature", "color_feature", "dist_stats", "image", "dish"]:
            self.q(f"DELETE FROM {t}")
        self.conn.commit()

    # --- ghi
    def get_dish_id(self, name):
        cur = self.q("SELECT dish_id FROM dish WHERE dish_name=?", (name,))
        row = cur.fetchone()
        if row:
            return row[0]
        cur = self.q("INSERT INTO dish(dish_name) VALUES(?)", (name,))
        return cur.lastrowid

    def insert_image(self, dish, file_name, file_path, feats):
        dish_id = self.get_dish_id(dish)
        h, w = feats["bgr"].shape[:2]
        cur = self.q("INSERT INTO image(dish_id,file_name,file_path,width,height) VALUES(?,?,?,?,?)",
                     (dish_id, file_name, file_path, w, h))
        iid = cur.lastrowid
        c, t, s = feats["color"], feats["texture"], feats["shape"]
        j = lambda a: json.dumps(np.asarray(a, dtype=float).round(6).tolist())
        self.q("INSERT INTO color_feature VALUES(?,?,?,?)", (iid, j(c["hsv_hist"]), j(c["dominant"]), j(c["moments"])))
        g = t["glcm"]
        self.q("INSERT INTO texture_feature VALUES(?,?,?,?,?,?,?,?,?)",
               (iid, j(t["lbp"]), *[float(x) for x in g], j(t["edge_hist"]), float(t["edge_density"])))
        sc = s["scalars"]
        self.q("INSERT INTO shape_feature VALUES(?,?,?,?,?,?,?,?)",
               (iid, *[float(x) for x in sc], j(s["hu"]), j(s["layout"])))
        return iid

    def save_stats(self, stats: dict):
        self.q("DELETE FROM dist_stats")
        for k, v in stats.items():
            self.q("INSERT INTO dist_stats VALUES(?,?)", (k, float(v)))
        self.conn.commit()

    # --- đọc toàn bộ đặc trưng vào bộ nhớ (cho bước tìm kiếm)
    def load_all(self) -> dict:
        cur = self.q("""SELECT i.image_id, d.dish_name, i.file_path,
                               c.hsv_hist, c.dominant, c.moments,
                               t.lbp, t.glcm_contrast, t.glcm_dissim, t.glcm_homogen, t.glcm_energy, t.glcm_corr,
                               t.edge_hist, t.edge_density,
                               s.area_ratio, s.perimeter, s.aspect_ratio, s.circularity, s.solidity, s.hu, s.layout
                        FROM image i JOIN dish d USING(dish_id)
                        JOIN color_feature c USING(image_id)
                        JOIN texture_feature t USING(image_id)
                        JOIN shape_feature s USING(image_id)
                        ORDER BY i.image_id""")
        rows = cur.fetchall()
        L = lambda x: np.array(json.loads(x) if isinstance(x, (str, bytes)) else x, dtype=np.float64)
        D = {k: [] for k in ["ids", "dish", "path", "hsv_hist", "dominant", "moments", "lbp", "glcm", "edge_hist",
                              "shape_sc", "hu", "layout"]}
        for r in rows:
            D["ids"].append(r[0]); D["dish"].append(r[1]); D["path"].append(r[2])
            D["hsv_hist"].append(L(r[3])); D["dominant"].append(L(r[4])); D["moments"].append(L(r[5]))
            D["lbp"].append(L(r[6]))
            D["glcm"].append(np.array([r[7], r[8], r[9], r[10], r[11], r[13]], dtype=np.float64))  # 5 GLCM + edge_density
            D["edge_hist"].append(L(r[12]))
            D["shape_sc"].append(np.array(r[14:19], dtype=np.float64)); D["hu"].append(L(r[19])); D["layout"].append(L(r[20]))
        for k in D:
            D[k] = np.array(D[k]) if k not in ("dish", "path") else np.array(D[k], dtype=object)
        return D
