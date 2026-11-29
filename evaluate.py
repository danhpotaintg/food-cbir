"""evaluate.py - Đánh giá hệ thống bằng leave-one-out: mỗi ảnh lần lượt là ảnh truy vấn, tìm trong các ảnh còn lại.
Độ đo: Precision@5 (P@5), Top-1 accuracy, Hit@5, mAP. Kết quả ghi ra thư mục results/.
"""
import itertools
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from db import DB
from search import Engine, FEATS, DEFAULT_W

OUT = "results"


def all_subdists(eng):
    n = eng.n
    M = {k: np.zeros((n, n)) for k in FEATS}
    for i in range(n):
        sd = eng.sub_dists({k: eng.D[k][i] for k in FEATS})
        for k in FEATS:
            M[k][i] = sd[k]
    return M


def combine_matrix(eng, M, w):
    from search import SUBS
    G = {g: sum(M[k] * v for k, v in subs.items()) / sum(subs.values()) for g, subs in SUBS.items()}
    return sum(w[g] * G[g] for g in G) / sum(w.values())


def metrics(Dm, labels):
    n = len(labels)
    Dm = Dm.copy(); np.fill_diagonal(Dm, np.inf)
    p5, top1, hit5, ap = [], [], [], []
    for i in range(n):
        order = np.argsort(Dm[i])[:n - 1]
        rel = (labels[order] == labels[i])
        p5.append(rel[:5].mean()); top1.append(rel[0]); hit5.append(rel[:5].any())
        if rel.sum() > 0:
            prec = np.cumsum(rel) / (np.arange(len(rel)) + 1)
            ap.append((prec * rel).sum() / rel.sum())
        else:
            ap.append(0.0)
    return {"P@5": np.mean(p5), "Top-1": np.mean(top1), "Hit@5": np.mean(hit5), "mAP": np.mean(ap)}, np.array(p5)


def main():
    os.makedirs(OUT, exist_ok=True)
    eng = Engine(DB().load_all())
    labels = np.array(eng.D["dish"])
    M = all_subdists(eng)
    n_classes = len(set(labels))
    print(f"{eng.n} ảnh, {n_classes} món. Ngẫu nhiên: P@5 ≈ {1 / n_classes:.3f}")

    # 1) Ablation: từng nhóm & kết hợp
    configs = {"Chỉ màu sắc": {"color": 1, "texture": 0, "shape": 0},
               "Chỉ kết cấu": {"color": 0, "texture": 1, "shape": 0},
               "Chỉ hình dạng & bố cục": {"color": 0, "texture": 0, "shape": 1},
               "Màu + Kết cấu": {"color": .5, "texture": .5, "shape": 0},
               "Màu + Hình dạng": {"color": .5, "texture": 0, "shape": .5},
               "Kết cấu + Hình dạng": {"color": 0, "texture": .5, "shape": .5},
               "Cả 3 (trọng số mặc định)": DEFAULT_W}
    rows = []
    for name, w in configs.items():
        m, _ = metrics(combine_matrix(eng, M, w), labels)
        rows.append({"Cấu hình": name, **m})
    # 2) Tìm trọng số tốt trên lưới
    best = None
    for wc in np.arange(0, 1.01, .1):
        for wt in np.arange(0, 1.01 - wc, .1):
            ws = 1 - wc - wt
            if wc + wt + ws == 0: continue
            w = {"color": wc, "texture": wt, "shape": ws}
            m, _ = metrics(combine_matrix(eng, M, w), labels)
            if best is None or m["P@5"] > best[1]["P@5"]:
                best = (w, m)
    rows.append({"Cấu hình": f"Trọng số tối ưu lưới (màu={best[0]['color']:.1f}, kết cấu={best[0]['texture']:.1f}, hình={best[0]['shape']:.1f})", **best[1]})
    ab = pd.DataFrame(rows); ab.to_csv(f"{OUT}/ablation.csv", index=False, encoding="utf-8-sig")
    print(ab.round(3).to_string(index=False))

    # 3) Theo từng món (cấu hình mặc định)
    Dm = combine_matrix(eng, M, DEFAULT_W)
    _, p5 = metrics(Dm, labels)
    per = pd.DataFrame({"dish": labels, "p5": p5}).groupby("dish")["p5"].agg(["mean", "count"]).sort_values("mean")
    per.columns = ["P@5", "Số ảnh"]; per.to_csv(f"{OUT}/per_class.csv", encoding="utf-8-sig")
    # ma trận nhầm lẫn top-1
    Dd = Dm.copy(); np.fill_diagonal(Dd, np.inf)
    nn = Dd.argmin(1)
    cls = sorted(set(labels))
    conf = pd.crosstab(pd.Categorical(labels, cls), pd.Categorical(labels[nn], cls), dropna=False)
    conf.to_csv(f"{OUT}/confusion_top1.csv", encoding="utf-8-sig")
    # cặp món hay nhầm
    pairs = [(a, b, conf.loc[a, b]) for a in cls for b in cls if a != b and conf.loc[a, b] > 0]
    pairs = sorted(pairs, key=lambda x: -x[2])[:10]
    pd.DataFrame(pairs, columns=["Món thật", "Bị nhầm thành", "Số ảnh"]).to_csv(f"{OUT}/top_confusions.csv", index=False, encoding="utf-8-sig")
    print("\nMón dễ nhất:", per.tail(3).index.tolist(), "| khó nhất:", per.head(3).index.tolist())

    # biểu đồ
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ab2 = ab.iloc[:7]
    ax.barh(ab2["Cấu hình"], ab2["P@5"], color="#4C78A8"); ax.axvline(1 / n_classes, color="r", ls="--", label="Ngẫu nhiên")
    ax.set_xlabel("Precision@5"); ax.legend(); ax.invert_yaxis(); fig.tight_layout(); fig.savefig(f"{OUT}/ablation.png", dpi=160)
    fig, ax = plt.subplots(figsize=(8, max(4, len(per) * .25)))
    ax.barh(per.index, per["P@5"], color="#59A14F"); ax.set_xlabel("Precision@5 theo món"); fig.tight_layout()
    fig.savefig(f"{OUT}/per_class.png", dpi=160)
    print("Đã ghi kết quả vào", OUT)


if __name__ == "__main__":
    main()
