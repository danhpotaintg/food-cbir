"""cli_search.py - Tìm top-5 từ dòng lệnh, in kết quả trung gian (phục vụ mục 4b của báo cáo).
python cli_search.py path/anh_truy_van.jpg [--data data]
"""
import argparse
import numpy as np
from db import DB
from features import extract_all
from search import Engine, query_from_features

ap = argparse.ArgumentParser(); ap.add_argument("image"); ap.add_argument("--data", default="data")
a = ap.parse_args()
np.set_printoptions(precision=3, suppress=True, linewidth=140)
f = extract_all(a.image)
print("== ĐẶC TRƯNG ẢNH TRUY VẤN ==")
print("HSV hist (top-8 bin):", np.sort(f["color"]["hsv_hist"])[::-1][:8])
print("Màu chủ đạo [L,a,b,tỉ lệ]:\n", f["color"]["dominant"])
print("Moment màu:", f["color"]["moments"])
print("LBP:", f["texture"]["lbp"]); print("GLCM [contrast,dissim,homog,energy,corr]:", f["texture"]["glcm"])
print("Hướng cạnh:", f["texture"]["edge_hist"], "| mật độ cạnh:", float(f["texture"]["edge_density"]))
print("Hình dạng [diện tích,chu vi,tỉ lệ,độ tròn,độ đặc]:", f["shape"]["scalars"])
print("Hu:", f["shape"]["hu"]); print("Bố cục (3 vòng x HSV):", f["shape"]["layout"])
eng = Engine(DB().load_all())
res = eng.search(query_from_features(f), k=5)
print("\n== TOP-5 ==")
for r in res:
    print(f"#{r['rank']} {r['path']:<40} sim={r['similarity']:.4f} D={r['distance']:.3f} | "
          + " ".join(f"{g}={v:.2f}" for g, v in r["group"].items()))
