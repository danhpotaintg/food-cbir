"""build_db.py - Duyệt thư mục ảnh (data/<tên_món>/*.jpg), trích đặc trưng và nạp vào CSDL.
Dùng:  python build_db.py --data data
"""
import argparse
import os
import sys

from tqdm import tqdm

from db import DB
from features import extract_all
from search import Engine

EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", help="thư mục chính chứa các thư mục con = tên món ăn")
    ap.add_argument("--keep", action="store_true", help="không xoá dữ liệu cũ")
    a = ap.parse_args()
    db = DB(); db.init_schema()
    if not a.keep:
        db.clear()
    # Duyệt đệ quy: thư mục chứa ảnh trực tiếp = tên món ăn (chịu được việc thừa 1-2 cấp thư mục bao ngoài)
    files = []
    for root, _, names in os.walk(a.data):
        imgs = sorted(f for f in names if f.lower().endswith(EXT))
        if imgs:
            dish = os.path.basename(root)
            rel_dir = os.path.relpath(root, a.data).replace("\\", "/")
            files += [(dish, rel_dir, f) for f in imgs]
    if not files:
        sys.exit(f"Không tìm thấy ảnh nào trong '{a.data}'. Kiểm tra lại đường dẫn --data.")
    dishes = sorted({d for d, _, _ in files})
    print(f"{len(dishes)} món ăn, {len(files)} ảnh")
    bad = 0
    for d, rel_dir, f in tqdm(files):
        rel = f"{rel_dir}/{f}"
        try:
            feats = extract_all(os.path.join(a.data, rel_dir, f))
            db.insert_image(d, f, rel, feats)
        except Exception as e:
            bad += 1; print("Lỗi", rel, e, file=sys.stderr)
    db.conn.commit()
    eng = Engine(db.load_all())
    db.save_stats(eng.mean_d)
    print(f"Xong. Đã nạp {eng.n} ảnh ({bad} lỗi). Khoảng cách TB: ", {k: round(v, 4) for k, v in eng.mean_d.items()})


if __name__ == "__main__":
    main()
