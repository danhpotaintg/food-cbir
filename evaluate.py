"""evaluate.py - Đánh giá hệ thống bằng leave-one-out: mỗi ảnh lần lượt là ảnh truy vấn, tìm trong các ảnh còn lại.
Độ đo: Precision@5 (P@5), Top-1 accuracy, Hit@5, mAP. Kết quả ghi ra thư mục results/.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from db import DB
from search import CSLS_K, DEFAULT_W, Engine, SUBS

OUT = "results"


def combine_sim(z_mats: dict[str, np.ndarray], w: dict) -> np.ndarray:
    G = {g: sum(z_mats[k] * v for k, v in subs.items()) / sum(subs.values()) for g, subs in SUBS.items()}
    return sum(w[g] * G[g] for g in G) / max(sum(w.values()), 1e-9)


def apply_csls(S: np.ndarray, k: int = CSLS_K) -> np.ndarray:
    S_tmp = S.copy()
    np.fill_diagonal(S_tmp, -np.inf)
    kk = min(k, max(S.shape[0] - 1, 1))
    r = np.sort(S_tmp, axis=1)[:, -kk:].mean(axis=1)
    return 2.0 * S - r[:, None] - r[None, :]


def metrics(Sm: np.ndarray, labels: np.ndarray):
    n = len(labels)
    S = Sm.copy()
    np.fill_diagonal(S, -np.inf)
    p5, top1, hit5, ap = [], [], [], []
    for i in range(n):
        order = np.argsort(-S[i])[:n - 1]
        rel = (labels[order] == labels[i])
        p5.append(rel[:5].mean())
        top1.append(rel[0])
        hit5.append(rel[:5].any())
        if rel.sum() > 0:
            prec = np.cumsum(rel) / (np.arange(len(rel)) + 1)
            ap.append((prec * rel).sum() / rel.sum())
        else:
            ap.append(0.0)
    return {
        "P@5": float(np.mean(p5)),
        "Top-1": float(np.mean(top1)),
        "Hit@5": float(np.mean(hit5)),
        "mAP": float(np.mean(ap)),
    }, np.array(p5)


def main():
    os.makedirs(OUT, exist_ok=True)
    eng = Engine(DB().load_all())
    labels = np.array(eng.D["dish"])
    mats = eng.all_sim_matrices()
    z_mats = {k: (M - eng.sim_stats[k][0]) / eng.sim_stats[k][1] for k, M in mats.items()}

    n_classes = len(set(labels))
    print(f"{eng.n} ảnh, {n_classes} món. Ngẫu nhiên: P@5 ≈ {1 / n_classes:.3f}")

    # 1) Ablation: từng nhóm & kết hợp + CSLS
    configs = [
        ("Chỉ màu sắc", {"color": 1, "texture": 0, "shape": 0}, False),
        ("Chỉ kết cấu", {"color": 0, "texture": 1, "shape": 0}, False),
        ("Chỉ hình dạng & bố cục", {"color": 0, "texture": 0, "shape": 1}, False),
        ("Màu + Kết cấu", {"color": 0.5, "texture": 0.5, "shape": 0}, False),
        ("Màu + Hình dạng", {"color": 0.5, "texture": 0, "shape": 0.5}, False),
        ("Kết cấu + Hình dạng", {"color": 0, "texture": 0.5, "shape": 0.5}, False),
        ("Cả 3 (mặc định, không CSLS)", DEFAULT_W, False),
        ("Cả 3 + CSLS (mặc định)", DEFAULT_W, True),
    ]
    rows = []
    for name, w, use_csls in configs:
        S = combine_sim(z_mats, w)
        if use_csls:
            S = apply_csls(S)
        m, _ = metrics(S, labels)
        rows.append({"Cấu hình": name, **m})

    # 2) Tìm trọng số tối ưu trên lưới (+ CSLS)
    best = None
    for wc in np.arange(0, 1.01, 0.1):
        for wt in np.arange(0, 1.01 - wc, 0.1):
            ws = max(0.0, 1.0 - wc - wt)
            if wc + wt + ws == 0:
                continue
            w = {"color": float(wc), "texture": float(wt), "shape": float(ws)}
            S = apply_csls(combine_sim(z_mats, w))
            m, _ = metrics(S, labels)
            if best is None or m["P@5"] > best[1]["P@5"]:
                best = (w, m)
    rows.append({
        "Cấu hình": f"Tối ưu lưới + CSLS (màu={best[0]['color']:.1f}, kết cấu={best[0]['texture']:.1f}, hình={best[0]['shape']:.1f})",
        **best[1],
    })
    ab = pd.DataFrame(rows)
    ab.to_csv(f"{OUT}/ablation.csv", index=False, encoding="utf-8-sig")
    print(ab.round(4).to_string(index=False))

    # 3) Theo từng món (cấu hình mặc định + CSLS)
    Sm = apply_csls(combine_sim(z_mats, DEFAULT_W))
    _, p5 = metrics(Sm, labels)
    per = pd.DataFrame({"dish": labels, "p5": p5}).groupby("dish")["p5"].agg(["mean", "count"]).sort_values("mean")
    per.columns = ["P@5", "Số ảnh"]
    per.to_csv(f"{OUT}/per_class.csv", encoding="utf-8-sig")

    # Ma trận nhầm lẫn top-1
    S_diag = Sm.copy()
    np.fill_diagonal(S_diag, -np.inf)
    nn = S_diag.argmax(1)
    cls = sorted(set(labels))
    conf = pd.crosstab(pd.Categorical(labels, cls), pd.Categorical(labels[nn], cls), dropna=False)
    conf.to_csv(f"{OUT}/confusion_top1.csv", encoding="utf-8-sig")

    pairs = [(a, b, conf.loc[a, b]) for a in cls for b in cls if a != b and conf.loc[a, b] > 0]
    pairs = sorted(pairs, key=lambda x: -x[2])[:10]
    pd.DataFrame(pairs, columns=["Món thật", "Bị nhầm thành", "Số ảnh"]).to_csv(
        f"{OUT}/top_confusions.csv", index=False, encoding="utf-8-sig"
    )
    print("\nMón dễ nhất:", per.tail(3).index.tolist(), "| khó nhất:", per.head(3).index.tolist())

    # Biểu đồ
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ab2 = ab.iloc[:8]
    ax.barh(ab2["Cấu hình"], ab2["P@5"], color="#4C78A8")
    ax.axvline(1 / n_classes, color="r", ls="--", label="Ngẫu nhiên")
    ax.set_xlabel("Precision@5")
    ax.legend()
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(f"{OUT}/ablation.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, max(4, len(per) * 0.25)))
    ax.barh(per.index, per["P@5"], color="#59A14F")
    ax.set_xlabel("Precision@5 theo món")
    fig.tight_layout()
    fig.savefig(f"{OUT}/per_class.png", dpi=160)
    plt.close(fig)
    print("Đã ghi kết quả vào", OUT)


if __name__ == "__main__":
    main()
