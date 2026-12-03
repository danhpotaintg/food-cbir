"""db.py - Lớp truy cập CSDL. Mặc định MySQL; có thể đổi sang SQLite qua biến môi trường FOOD_DB.

  MySQL : set FOOD_DB=mysql://root:matkhau@localhost:3306/food_cbir
  SQLite: set FOOD_DB=sqlite:///food_cbir.db
"""
import json
import os
import re
import sqlite3
from urllib.parse import unquote, urlparse

import numpy as np

DB_URL = os.environ.get("FOOD_DB", "mysql://root:hoangdanh21@localhost:3306/food_cbir")

SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS dish (dish_id INTEGER PRIMARY KEY AUTOINCREMENT, dish_name TEXT UNIQUE NOT NULL);
CREATE TABLE IF NOT EXISTS image (image_id INTEGER PRIMARY KEY AUTOINCREMENT, dish_id INT NOT NULL,
  file_name TEXT, file_path TEXT UNIQUE, width INT, height INT);
CREATE TABLE IF NOT EXISTS color_feature (image_id INTEGER PRIMARY KEY, hsv_hist TEXT, lab_hist TEXT, dominant TEXT, moments TEXT);
CREATE TABLE IF NOT EXISTS texture_feature (image_id INTEGER PRIMARY KEY, lbp TEXT, glcm_contrast REAL, glcm_dissim REAL,
  glcm_homogen REAL, glcm_energy REAL, glcm_corr REAL, edge_hist TEXT, edge_density REAL, vlad TEXT);
CREATE TABLE IF NOT EXISTS shape_feature (image_id INTEGER PRIMARY KEY, area_ratio REAL, perimeter REAL, aspect_ratio REAL,
  circularity REAL, solidity REAL, hu TEXT, layout TEXT, internal_shape TEXT);
CREATE TABLE IF NOT EXISTS dist_stats (measure TEXT PRIMARY KEY, mean_dist REAL, std_dist REAL DEFAULT 1.0);
CREATE TABLE IF NOT EXISTS csls_stats (image_id INTEGER PRIMARY KEY, r_val REAL);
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
            db_name = u.path.lstrip("/")
            self.conn = pymysql.connect(
                host=u.hostname,
                port=u.port or 3306,
                user=unquote(u.username or "root"),
                password=unquote(u.password or ""),
                database=db_name,
                charset="utf8mb4",
                autocommit=False,
            )
            self.ph = "%s"

    def q(self, sql, params=()):
        cur = self.conn.cursor()
        cur.execute(sql.replace("?", self.ph), params)
        return cur

    def init_schema(self, reset: bool = False):
        """Khởi tạo hoặc đồng bộ lược đồ bảng cho cả SQLite và MySQL."""
        if self.kind == "sqlite":
            if reset:
                for t in ["csls_stats", "shape_feature", "texture_feature", "color_feature", "dist_stats", "image", "dish"]:
                    self.q(f"DROP TABLE IF EXISTS {t}")
                self.conn.commit()
            self.conn.executescript(SQLITE_SCHEMA)
            return

        if reset:
            schema_path = os.path.join(os.path.dirname(__file__), "schema.sql")
            with open(schema_path, "r", encoding="utf-8") as f:
                raw = re.sub(r"--[^\n]*", "", f.read())
            stmts = [s.strip() for s in raw.split(";") if s.strip()]
            for s in stmts:
                if s.upper().startswith(("CREATE DATABASE", "USE ")):
                    continue
                self.q(s)
            self.conn.commit()

    def clear(self):
        for t in ["csls_stats", "shape_feature", "texture_feature", "color_feature", "dist_stats", "image", "dish"]:
            self.q(f"DELETE FROM {t}")
        self.conn.commit()

    def existing_paths(self) -> set[str]:
        cur = self.q("SELECT file_path FROM image")
        return {r[0] for r in cur.fetchall()}

    def get_dish_id(self, name: str) -> int:
        cur = self.q("SELECT dish_id FROM dish WHERE dish_name=?", (name,))
        row = cur.fetchone()
        if row:
            return row[0]
        cur = self.q("INSERT INTO dish(dish_name) VALUES(?)", (name,))
        return cur.lastrowid

    def insert_image(self, dish: str, file_name: str, file_path: str, feats: dict) -> int:
        dish_id = self.get_dish_id(dish)
        h, w = feats["bgr"].shape[:2]
        cur = self.q(
            "INSERT INTO image(dish_id,file_name,file_path,width,height) VALUES(?,?,?,?,?)",
            (dish_id, file_name, file_path, w, h),
        )
        iid = cur.lastrowid
        c, t, s = feats["color"], feats["texture"], feats["shape"]
        j = lambda a: json.dumps(np.asarray(a, dtype=float).round(6).tolist())
        self.q(
            "INSERT INTO color_feature VALUES(?,?,?,?,?)",
            (iid, j(c["hsv_hist"]), j(c["lab_hist"]), j(c["dominant"]), j(c["moments"])),
        )
        g = t["glcm"]
        self.q(
            "INSERT INTO texture_feature VALUES(?,?,?,?,?,?,?,?,?,?)",
            (iid, j(t["lbp"]), *[float(x) for x in g], j(t["edge_hist"]), float(t["edge_density"]), j(t["vlad"])),
        )
        sc = s["scalars"]
        self.q(
            "INSERT INTO shape_feature VALUES(?,?,?,?,?,?,?,?,?)",
            (iid, *[float(x) for x in sc], j(s["hu"]), j(s["layout"]), j(s["internal_shape"])),
        )
        return iid

    def save_stats(self, stats: dict, csls_r: np.ndarray | None = None, ids: np.ndarray | None = None):
        self.q("DELETE FROM dist_stats")
        for k, (mu, sd) in stats.items():
            self.q("INSERT INTO dist_stats VALUES(?,?,?)", (k, float(mu), float(sd)))
        if csls_r is not None and ids is not None:
            self.q("DELETE FROM csls_stats")
            for iid, rv in zip(ids, csls_r):
                self.q("INSERT INTO csls_stats VALUES(?,?)", (int(iid), float(rv)))
        self.conn.commit()

    def load_all(self) -> dict:
        cur = self.q("""SELECT i.image_id, d.dish_name, i.file_path,
                               c.hsv_hist, c.lab_hist, c.dominant, c.moments,
                               t.lbp, t.glcm_contrast, t.glcm_dissim, t.glcm_homogen, t.glcm_energy, t.glcm_corr,
                               t.edge_hist, t.edge_density, t.vlad,
                               s.area_ratio, s.perimeter, s.aspect_ratio, s.circularity, s.solidity,
                               s.hu, s.layout, s.internal_shape,
                               COALESCE(cs.r_val, 0.0)
                        FROM image i JOIN dish d USING(dish_id)
                        JOIN color_feature c USING(image_id)
                        JOIN texture_feature t USING(image_id)
                        JOIN shape_feature s USING(image_id)
                        LEFT JOIN csls_stats cs USING(image_id)
                        ORDER BY i.image_id""")
        rows = cur.fetchall()
        L = lambda x: np.array(json.loads(x) if isinstance(x, (str, bytes)) else x, dtype=np.float32)
        keys = [
            "ids", "dish", "path", "hsv_hist", "lab_hist", "dominant", "moments",
            "lbp", "glcm", "edge_hist", "vlad", "shape_sc", "hu", "layout", "internal_shape", "csls_r",
        ]
        D = {k: [] for k in keys}
        for r in rows:
            D["ids"].append(r[0]); D["dish"].append(r[1]); D["path"].append(r[2])
            D["hsv_hist"].append(L(r[3])); D["lab_hist"].append(L(r[4]))
            D["dominant"].append(L(r[5])); D["moments"].append(L(r[6]))
            D["lbp"].append(L(r[7]))
            D["glcm"].append(np.array([r[8], r[9], r[10], r[11], r[12], r[14]], dtype=np.float32))
            D["edge_hist"].append(L(r[13])); D["vlad"].append(L(r[15]))
            D["shape_sc"].append(np.array(r[16:21], dtype=np.float32))
            D["hu"].append(L(r[21])); D["layout"].append(L(r[22])); D["internal_shape"].append(L(r[23]))
            D["csls_r"].append(float(r[24]))
        for k in D:
            D[k] = np.array(D[k]) if k not in ("dish", "path") else np.array(D[k], dtype=object)
        return D
