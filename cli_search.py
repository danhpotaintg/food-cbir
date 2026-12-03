"""cli_search.py - Tìm top-5 từ dòng lệnh, in kết quả trung gian (phục vụ mục 4b của báo cáo).
python cli_search.py path/anh_truy_van.jpg [--no-csls]
"""
import argparse

import numpy as np

from db import DB
from features import extract_all
from search import Engine, query_from_features

ap = argparse.ArgumentParser()
ap.add_argument("image")
ap.add_argument("--no-csls", action="store_true", help="tắt giảm hiệu ứng hubness CSLS")
a = ap.parse_args()

np.set_printoptions(precision=3, suppress=True, linewidth=140)
f = extract_all(a.image)
print("== ĐẶC TRƯNG ẢNH TRUY VẤN ==")
print("HSV đồng tâm hist (top-8 bin):", np.sort(f["color"]["hsv_hist"])[::-1][:8])
print("Lab hist (top-8 bin):", np.sort(f["color"]["lab_hist"])[::-1][:8])
print("5 màu chủ đạo [L,a,b,tỉ lệ]:\n", f["color"]["dominant"])
print("Moment màu Lab:", f["color"]["moments"])
print("Color-LBP (70 bin, top-8):", np.sort(f["texture"]["lbp"])[::-1][:8])
print("GLCM [contrast,dissim,homog,energy,corr]:", f["texture"]["glcm"], "| edge_density:", float(f["texture"]["edge_density"]))
print("VLAD PCA-192 (norm):", float(np.linalg.norm(f["texture"]["vlad"])))
print("Hình dạng [diện tích,chu vi,tỉ lệ,độ tròn,độ đặc]:", f["shape"]["scalars"])
print("Hình thái bên trong [mật độ,dt_TB,dt_std,tròn_TB,tròn_std]:", f["shape"]["internal_shape"])
print("Bố cục Lab (4 vòng x 6 + 3x3 lưới x 6 = 78d), 4 vòng TB:", f["shape"]["layout"][:24].reshape(4, 6)[:, :3])

eng = Engine(DB().load_all())
res = eng.search(query_from_features(f), k=5, use_csls=not a.no_csls)
print("\n== TOP-5 ==")
for r in res:
    print(
        f"#{r['rank']} {r['path']:<45} sim={r['similarity']:.4f} D={r['distance']:.3f} | "
        + " ".join(f"{g}={v:.2f}" for g, v in r["group"].items())
    )
