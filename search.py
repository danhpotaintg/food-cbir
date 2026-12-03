"""search.py - Độ đo tương đồng, chuẩn hoá z-score, giảm hiệu ứng hubness (CSLS) & truy vấn top-K.

Với mỗi đặc trưng thành phần, tính độ tương đồng s_k (Hellinger / Cosine trên vector chuẩn hoá),
chuẩn hoá theo z-score z_k = (s_k - mean_k) / std_k trên toàn CSDL rồi gộp có trọng số theo 3 nhóm:
  S = Σ w_nhóm · S_nhóm
Có thể bật CSLS (Cross-Domain Similarity Local Scaling) để giảm điểm ảnh "trung tâm giả" (hubness).
"""
from __future__ import annotations

import numpy as np

SUBS = {
    "color":   {"hsv_hist": 0.45, "lab_hist": 0.35, "dominant": 0.10, "moments": 0.10},
    "texture": {"vlad": 0.55, "lbp": 0.35, "glcm": 0.05, "edge_hist": 0.05},
    "shape":   {"layout": 0.85, "internal_shape": 0.05, "shape_sc": 0.05, "hu": 0.05},
}
DEFAULT_W = {"color": 0.40, "texture": 0.35, "shape": 0.25}
HELLINGER_FEATS = ["hsv_hist", "lab_hist", "lbp", "edge_hist"]
ZCOS_FEATS = ["moments", "glcm", "shape_sc", "hu", "layout", "internal_shape"]
FEATS = ["hsv_hist", "lab_hist", "dominant", "moments", "vlad", "lbp", "glcm", "edge_hist",
         "layout", "internal_shape", "shape_sc", "hu"]
EPS = 1e-9
CSLS_K = 15


def _l2_rows(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return (X / np.maximum(n, EPS)).astype(np.float32)


def _l2_vec(x: np.ndarray) -> np.ndarray:
    return (x / max(float(np.linalg.norm(x)), EPS)).astype(np.float32)


def _hellinger_rows(X: np.ndarray) -> np.ndarray:
    X = np.maximum(X, 0.0)
    X = X / np.maximum(X.sum(axis=1, keepdims=True), EPS)
    return _l2_rows(np.sqrt(X))


def _hellinger_vec(x: np.ndarray) -> np.ndarray:
    x = np.maximum(x, 0.0)
    x = x / max(float(x.sum()), EPS)
    return _l2_vec(np.sqrt(x))


def query_from_features(f: dict) -> dict:
    """Chuyển kết quả features.extract_all() về cùng dạng mảng như CSDL."""
    c, t, s = f["color"], f["texture"], f["shape"]
    return {
        "hsv_hist": c["hsv_hist"].astype(np.float32),
        "lab_hist": c["lab_hist"].astype(np.float32),
        "dominant": c["dominant"].astype(np.float32),
        "moments": c["moments"].astype(np.float32),
        "lbp": t["lbp"].astype(np.float32),
        "glcm": np.append(t["glcm"], t["edge_density"]).astype(np.float32),
        "edge_hist": t["edge_hist"].astype(np.float32),
        "vlad": t["vlad"].astype(np.float32),
        "shape_sc": s["scalars"].astype(np.float32),
        "hu": s["hu"].astype(np.float32),
        "layout": s["layout"].astype(np.float32),
        "internal_shape": s["internal_shape"].astype(np.float32),
    }


class Engine:
    def __init__(self, data: dict):
        self.D = data
        self.n = len(data["ids"])
        self.mu = {}
        self.sd = {}
        self.db_vec = {}

        for k in HELLINGER_FEATS:
            self.db_vec[k] = _hellinger_rows(data[k].astype(np.float32))
        self.db_vec["vlad"] = _l2_rows(data["vlad"].astype(np.float32))

        for k in ZCOS_FEATS:
            X = data[k].astype(np.float32)
            self.mu[k] = X.mean(axis=0)
            self.sd[k] = np.maximum(X.std(axis=0), 1e-6)
            self.db_vec[k] = _l2_rows((X - self.mu[k]) / self.sd[k])

        self.sim_stats = self._calc_sim_stats()
        self.csls_r = self._calc_csls_r(DEFAULT_W)

    def _dominant_sim(self, qd: np.ndarray) -> np.ndarray:
        """Độ tương đồng màu chủ đạo đối xứng trong Lab (thuộc ~[0, 1])."""
        Dd = self.D["dominant"].astype(np.float32)
        qd = qd.astype(np.float32)
        dist = np.linalg.norm(Dd[:, :, None, :3] - qd[None, None, :, :3], axis=3)
        d_q = (dist.min(axis=1) * qd[None, :, 3]).sum(1)
        d_d = (dist.min(axis=2) * Dd[:, :, 3]).sum(1)
        return 1.0 - 0.5 * (d_q + d_d) / 100.0

    def all_sim_matrices(self) -> dict[str, np.ndarray]:
        """Tính nhanh toàn bộ ma trận tương đồng N x N (chưa chuẩn hoá z-score) cho đánh giá & thống kê."""
        mats = {}
        for k in HELLINGER_FEATS + ["vlad"] + ZCOS_FEATS:
            V = self.db_vec[k]
            mats[k] = (V @ V.T).astype(np.float32)
        # dominant
        n = self.n
        dom = np.zeros((n, n), dtype=np.float32)
        Dd = self.D["dominant"].astype(np.float32)
        for i in range(n):
            dom[i] = self._dominant_sim(Dd[i])
        mats["dominant"] = dom
        return mats

    def _calc_sim_stats(self) -> dict[str, tuple[float, float]]:
        if self.n <= 1:
            return {k: (0.0, 1.0) for k in FEATS}
        mats = self.all_sim_matrices()
        stats = {}
        mask = ~np.eye(self.n, dtype=bool)
        for k, M in mats.items():
            vals = M[mask]
            stats[k] = (float(vals.mean()), max(float(vals.std()), 1e-6))
        return stats

    def _calc_csls_r(self, w: dict) -> np.ndarray:
        """Tính r_db[j] = trung bình k độ tương đồng cao nhất của ảnh j trong CSDL."""
        if self.n <= 1:
            return np.zeros(self.n, dtype=np.float32)
        mats = self.all_sim_matrices()
        z_mats = {k: (M - self.sim_stats[k][0]) / self.sim_stats[k][1] for k, M in mats.items()}
        S, _ = self.combine(z_mats, w)
        np.fill_diagonal(S, -np.inf)
        k = min(CSLS_K, max(self.n - 1, 1))
        return np.sort(S, axis=1)[:, -k:].mean(axis=1).astype(np.float32)

    def sub_sims(self, q: dict, norm: bool = True) -> dict[str, np.ndarray]:
        out = {}
        for k in HELLINGER_FEATS:
            out[k] = self.db_vec[k] @ _hellinger_vec(q[k].astype(np.float32))
        out["vlad"] = self.db_vec["vlad"] @ _l2_vec(q["vlad"].astype(np.float32))
        for k in ZCOS_FEATS:
            qv = _l2_vec((q[k].astype(np.float32) - self.mu[k]) / self.sd[k])
            out[k] = self.db_vec[k] @ qv
        out["dominant"] = self._dominant_sim(q["dominant"])
        if norm:
            out = {k: (v - self.sim_stats[k][0]) / self.sim_stats[k][1] for k, v in out.items()}
        return out

    def combine(self, z_sims: dict, w: dict | None = None, sub_w: dict | None = None):
        w = w or DEFAULT_W
        sub_w = sub_w or SUBS
        groups = {}
        for g, subs in sub_w.items():
            tot = sum(subs.values())
            groups[g] = sum(z_sims[k] * v for k, v in subs.items()) / tot
        S = sum(w[g] * groups[g] for g in groups) / max(sum(w.values()), EPS)
        return S, groups

    def search(self, q: dict, k: int = 5, w: dict | None = None, exclude_id: int | None = None, use_csls: bool = True):
        z_sims = self.sub_sims(q, norm=True)
        S, groups = self.combine(z_sims, w)
        if exclude_id is not None:
            S = S.copy()
            S[self.D["ids"] == exclude_id] = -np.inf

        if use_csls and self.n > CSLS_K:
            r_db = self.csls_r if (w is None or w == DEFAULT_W) else self._calc_csls_r(w)
            valid = S[np.isfinite(S)]
            kk = min(CSLS_K, len(valid))
            r_q = float(np.sort(valid)[-kk:].mean()) if kk > 0 else 0.0
            score = 2.0 * S - r_q - r_db
        else:
            score = S

        if exclude_id is not None:
            score = score.copy()
            score[self.D["ids"] == exclude_id] = -np.inf

        order = np.argsort(-score)[:k]
        res = []
        for r, i in enumerate(order, 1):
            sc = float(score[i])
            dist = float(np.exp(-0.5 * sc))
            sim = float(1.0 / (1.0 + dist))
            res.append({
                "rank": r,
                "index": int(i),
                "image_id": int(self.D["ids"][i]),
                "dish": self.D["dish"][i],
                "path": self.D["path"][i],
                "score": sc,
                "distance": dist,
                "similarity": sim,
                "group": {g: float(np.exp(-0.5 * groups[g][i])) for g in groups},
                "sub": {kk: float(np.exp(-0.5 * z_sims[kk][i])) for kk in FEATS},
            })
        return res
