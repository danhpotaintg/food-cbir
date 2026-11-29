"""search.py - Độ đo tương đồng & truy vấn top-K.

Khoảng cách tổng  D = w_color*d_color + w_texture*d_texture + w_shape*d_shape
mỗi d_group là trung bình có trọng số của các khoảng cách thành phần; mỗi khoảng cách thành phần
được chia cho giá trị trung bình của nó trên toàn CSDL (để các độ đo cùng thang).
Độ tương đồng  sim = 1 / (1 + D)  (thuộc (0,1], càng lớn càng giống).
"""
import numpy as np

SUBS = {  # nhóm -> {độ đo thành phần: trọng số trong nhóm}
    "color":   {"hsv_hist": 0.5, "dominant": 0.3, "moments": 0.2},
    "texture": {"lbp": 0.4, "glcm": 0.3, "edge_hist": 0.3},
    "shape":   {"shape_sc": 0.3, "hu": 0.2, "layout": 0.5},
}
DEFAULT_W = {"color": 0.4, "texture": 0.3, "shape": 0.3}
FEATS = ["hsv_hist", "dominant", "moments", "lbp", "glcm", "edge_hist", "shape_sc", "hu", "layout"]
EPS = 1e-9


def query_from_features(f: dict) -> dict:
    """Chuyển kết quả features.extract_all() về cùng dạng mảng như CSDL."""
    c, t, s = f["color"], f["texture"], f["shape"]
    return {"hsv_hist": c["hsv_hist"].astype(float), "dominant": c["dominant"].astype(float),
            "moments": c["moments"].astype(float), "lbp": t["lbp"].astype(float),
            "glcm": np.append(t["glcm"], t["edge_density"]).astype(float),
            "edge_hist": t["edge_hist"].astype(float), "shape_sc": s["scalars"].astype(float),
            "hu": s["hu"].astype(float), "layout": s["layout"].astype(float)}


class Engine:
    def __init__(self, data: dict):
        self.D = data
        self.n = len(data["ids"])
        # độ lệch chuẩn từng chiều (để chuẩn hoá các đặc trưng dạng vector dùng khoảng cách Euclid)
        self.sd = {k: np.maximum(data[k].std(axis=0), 1e-6) for k in ["moments", "glcm", "shape_sc", "hu", "layout"]}
        self.mean_d = {k: 1.0 for k in FEATS}
        self.mean_d = self._calc_means()

    # ---- các khoảng cách thành phần: 1 truy vấn vs toàn bộ CSDL -> mảng N ----
    def sub_dists(self, q: dict, norm=True) -> dict:
        D = self.D
        out = {}
        out["hsv_hist"] = 1.0 - np.minimum(D["hsv_hist"], q["hsv_hist"]).sum(1)            # 1 - giao histogram
        out["dominant"] = self._dominant_dist(q["dominant"])
        for k in ["moments", "glcm", "shape_sc", "hu", "layout"]:                            # Euclid trên dữ liệu đã z-score
            out[k] = np.linalg.norm((D[k] - q[k]) / self.sd[k], axis=1)
        a, b = D["lbp"], q["lbp"]
        out["lbp"] = 0.5 * (((a - b) ** 2) / (a + b + EPS)).sum(1)                          # chi-bình phương
        out["edge_hist"] = 0.5 * np.abs(D["edge_hist"] - q["edge_hist"]).sum(1)             # L1/2
        if norm:
            out = {k: v / self.mean_d[k] for k, v in out.items()}
        return out

    def _dominant_dist(self, qd):
        """Khoảng cách màu chủ đạo (đối xứng): trung bình có trọng số tỉ lệ màu của khoảng cách Lab gần nhất."""
        Dd = self.D["dominant"]                       # N x 3 x 4
        dist = np.linalg.norm(Dd[:, :, None, :3] - qd[None, None, :, :3], axis=3)   # N x 3(db) x 3(q)
        d_q = (dist.min(axis=1) * qd[None, :, 3]).sum(1)               # mỗi màu của q -> màu db gần nhất
        d_d = (dist.min(axis=2) * Dd[:, :, 3]).sum(1)                  # mỗi màu db -> màu q gần nhất
        return 0.5 * (d_q + d_d) / 100.0

    def _calc_means(self):
        acc = {k: 0.0 for k in FEATS}
        cnt = 0
        for i in range(self.n):
            q = {k: self.D[k][i] for k in FEATS}
            sd = self.sub_dists(q, norm=False)
            for k in FEATS:
                s = sd[k].copy(); s[i] = 0
                acc[k] += s.sum()
            cnt += self.n - 1
        return {k: max(acc[k] / cnt, EPS) for k in FEATS}

    # ---- gộp ----
    def combine(self, sd: dict, w=None, sub_w=None):
        w = w or DEFAULT_W
        sub_w = sub_w or SUBS
        groups = {}
        for g, subs in sub_w.items():
            tot = sum(subs.values())
            groups[g] = sum(sd[k] * v for k, v in subs.items()) / tot
        D = sum(w[g] * groups[g] for g in groups) / sum(w.values())
        return D, groups

    def search(self, q: dict, k=5, w=None, exclude_id=None):
        sd = self.sub_dists(q)
        D, groups = self.combine(sd, w)
        if exclude_id is not None:
            D = D.copy(); D[self.D["ids"] == exclude_id] = np.inf
        order = np.argsort(D)[:k]
        res = []
        for r, i in enumerate(order, 1):
            res.append({"rank": r, "index": int(i), "image_id": int(self.D["ids"][i]), "dish": self.D["dish"][i],
                        "path": self.D["path"][i], "distance": float(D[i]), "similarity": float(1 / (1 + D[i])),
                        "group": {g: float(groups[g][i]) for g in groups},
                        "sub": {kk: float(sd[kk][i]) for kk in FEATS}})
        return res
