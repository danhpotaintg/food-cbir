"""
features.py - Trích rút đặc trưng ảnh món ăn: MÀU SẮC, KẾT CẤU BỀ MẶT, HÌNH DẠNG & BỐ CỤC.

Mỗi ảnh -> dict gồm 3 nhóm đặc trưng:
  color   : hsv_hist (640, đồng tâm), lab_hist (600), dominant (5 x [L,a,b,tỉ lệ]), moments (9, Lab)
  texture : lbp (70, Color-LBP đa tỉ lệ), glcm (5), edge_hist (8), edge_density (1),
            opp_sift (128x384), vlad (192, PCA-VLAD từ Dense Opponent-Lab RootSIFT)
  shape   : scalars (5), hu (7), layout (78, Spatial Lab 4 vòng + lưới 3x3), internal_shape (5)
"""
from __future__ import annotations

import os
import cv2
import numpy as np
from scipy.cluster.vq import kmeans2
from skimage.feature import graycomatrix, graycoprops

IMG_SIZE = 256
N_DOMINANT = 5
VLAD_K = 48
VLAD_PCA_DIM = 192
DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(__file__), "vlad_model.npz")

# Bảng tra LBP đồng nhất bất biến quay (rotation-invariant uniform, P=8 -> 10 bin)
_RIU2_LUT = np.zeros(256, dtype=np.int32)
for _v in range(256):
    _bits = [(_v >> _i) & 1 for _i in range(8)]
    _trans = sum(_bits[_i] != _bits[(_i + 1) % 8] for _i in range(8))
    _RIU2_LUT[_v] = sum(_bits) if _trans <= 2 else 9

# Dense keypoints trên vùng lõi món ăn đã đưa về 96x96 (64 điểm x 2 tỉ lệ = 128 keypoints)
_DENSE_KPS = [
    cv2.KeyPoint(float(x), float(y), s)
    for s in (8.0, 16.0)
    for y in range(10, 87, 11)
    for x in range(10, 87, 11)
]
_SIFT = cv2.SIFT_create()


# --------------------------------------------------------------------------
# 0. Tiền xử lý: đọc ảnh, đưa về 256x256, tách mặt nạ (mask) & vùng lõi món ăn
# --------------------------------------------------------------------------

def load_image(path: str) -> np.ndarray:
    """Đọc ảnh (hỗ trợ đường dẫn Unicode, PNG có alpha) -> BGR 256x256 uint8."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Không đọc được ảnh: {path}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        img = (img[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    return cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


def segment_food(bgr: np.ndarray) -> np.ndarray:
    """Mặt nạ nhị phân (uint8 0/255) của vùng món ăn + đĩa/bát."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    border = np.concatenate([
        lab[:4].reshape(-1, 3), lab[-4:].reshape(-1, 3),
        lab[:, :4].reshape(-1, 3), lab[:, -4:].reshape(-1, 3),
    ])
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(lab - bg, axis=2)
    mask = (dist > 12).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = ((labels == largest) * 255).astype(np.uint8)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    if cnts:
        cv2.drawContours(filled, cnts, -1, 255, thickness=-1)
    if filled.sum() / 255 < 0.05 * IMG_SIZE * IMG_SIZE:
        filled[:] = 255
    return filled


def food_core_and_crop(bgr: np.ndarray, mask: np.ndarray):
    """Tạo mặt nạ vùng lõi (loại bớt thành bát/đĩa) và ảnh crop 96x96 vùng món ăn."""
    eroded = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    core = eroded if eroded.sum() > 500 * 255 else mask
    ys, xs = np.where(core > 0)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop_bgr = cv2.resize(bgr[y0:y1, x0:x1], (96, 96), interpolation=cv2.INTER_AREA)
    return core, crop_bgr


# --------------------------------------------------------------------------
# 1. MÀU SẮC
# --------------------------------------------------------------------------

def color_features(bgr: np.ndarray, core: np.ndarray) -> dict:
    m = core > 0
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # (a) Histogram HSV đồng tâm: toàn lõi (256) + tâm (192) + viền (192) = 640 bin
    M = cv2.moments(core, binaryImage=True)
    cx, cy = (M["m10"] / M["m00"], M["m01"] / M["m00"]) if M["m00"] > 0 else (IMG_SIZE / 2.0, IMG_SIZE / 2.0)
    yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE]
    r = np.hypot(xx - cx, yy - cy)
    rmax = max(float(r[m].max()), 1.0)
    in_mask = (m & (r < 0.55 * rmax)).astype(np.uint8) * 255
    out_mask = (m & (r >= 0.55 * rmax)).astype(np.uint8) * 255

    h_glob = cv2.calcHist([hsv], [0, 1, 2], core, [16, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
    h_in = cv2.calcHist([hsv], [0, 1, 2], in_mask, [12, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
    h_out = cv2.calcHist([hsv], [0, 1, 2], out_mask, [12, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
    hsv_hist = np.concatenate([
        h_glob / max(h_glob.sum(), 1e-9),
        h_in / max(h_in.sum(), 1e-9),
        h_out / max(h_out.sum(), 1e-9),
    ]).astype(np.float32)

    # (b) Histogram Lab tập trung vùng sắc độ thực của món ăn (6x10x10 = 600 bin)
    lab_hist = cv2.calcHist([lab], [0, 1, 2], core, [6, 10, 10], [0, 256, 85, 195, 85, 210]).flatten()
    lab_hist = (lab_hist / max(lab_hist.sum(), 1e-9)).astype(np.float32)

    # (c) 5 màu chủ đạo trong không gian Lab trên vùng lõi
    lab_px = lab[m].astype(np.float32)
    if len(lab_px) > 4000:
        idx = np.random.RandomState(0).choice(len(lab_px), 4000, replace=False)
        lab_s = lab_px[idx]
    else:
        lab_s = lab_px
    k = min(N_DOMINANT, len(lab_s))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    cv2.setRNGSeed(0)
    _, lbl, centers = cv2.kmeans(lab_s, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    ratio = np.bincount(lbl.flatten(), minlength=k) / len(lbl)
    order = np.argsort(-ratio)
    dom = np.zeros((N_DOMINANT, 4), np.float32)
    for i, j in enumerate(order):
        dom[i] = [*centers[j], ratio[j]]

    # (d) Moment màu (mean, std, skew) trên không gian Lab tuyến tính (tránh sai số vòng Hue)
    lab_f = lab_px / 255.0
    mom = []
    for ch in range(3):
        v = lab_f[:, ch].astype(np.float64)
        mu, sd = v.mean(), v.std()
        sk = np.cbrt(np.mean((v - mu) ** 3))
        mom += [mu, sd, sk]
    return {
        "hsv_hist": hsv_hist,
        "lab_hist": lab_hist,
        "dominant": dom,
        "moments": np.array(mom, np.float32),
    }


# --------------------------------------------------------------------------
# 2. KẾT CẤU BỀ MẶT & VI CẤU TRÚC
# --------------------------------------------------------------------------

def _fast_lbp_riu2(ch: np.ndarray, R: int) -> np.ndarray:
    h, w = ch.shape
    c = ch[R:h - R, R:w - R]
    offsets = [(0, R), (-R, R), (-R, 0), (-R, -R), (0, -R), (R, -R), (R, 0), (R, R)]
    code = np.zeros_like(c, dtype=np.uint8)
    for bit, (dy, dx) in enumerate(offsets):
        nb = ch[R + dy:h - R + dy, R + dx:w - R + dx]
        code |= ((nb >= c).astype(np.uint8) << bit)
    hist = np.bincount(_RIU2_LUT[code.ravel()], minlength=10).astype(np.float32)
    return hist / max(hist.sum(), 1e-9)


def _root_norm(d: np.ndarray) -> np.ndarray:
    d = d.astype(np.float32)
    return np.sqrt(d / np.maximum(d.sum(axis=1, keepdims=True), 1e-9))


def texture_features(bgr: np.ndarray, core: np.ndarray, crop_bgr: np.ndarray) -> dict:
    crop_lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
    crop_L = crop_lab[:, :, 0]

    # (a) Color-LBP đa tỉ lệ (L: R=1,2,3; a,b: R=1,2 -> 70 bin)
    lbp_hist = np.concatenate([
        *[_fast_lbp_riu2(crop_L, R) for R in (1, 2, 3)],
        *[_fast_lbp_riu2(crop_lab[:, :, 1], R) for R in (1, 2)],
        *[_fast_lbp_riu2(crop_lab[:, :, 2], R) for R in (1, 2)],
    ]).astype(np.float32)

    # (b) GLCM (16 mức xám trên vùng lõi, d=1, 4 hướng)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    inner = core > 0
    g16 = np.where(inner, (gray // 16).astype(np.uint8), 0)
    ys, xs = np.where(inner)
    crop = g16[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    glcm = graycomatrix(
        crop, distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=16, symmetric=True, normed=True,
    )
    props = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]
    glcm_vec = np.array([graycoprops(glcm, p).mean() for p in props], np.float32)
    glcm_vec[0] /= 225.0
    glcm_vec[1] /= 15.0

    # (c) Histogram hướng cạnh (8 hướng) + mật độ cạnh mạnh
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    ang = np.arctan2(gy, gx) % np.pi
    b = np.minimum((ang / np.pi * 8).astype(int), 7)
    eh = np.bincount(b[inner], weights=mag[inner], minlength=8)
    eh = (eh / max(eh.sum(), 1e-9)).astype(np.float32)
    edge_density = np.float32((mag[inner] > 80).mean())

    # (d) Dense Opponent-Lab RootSIFT (128 keypoints x 384 chiều)
    _, dL = _SIFT.compute(crop_L, _DENSE_KPS)
    _, da = _SIFT.compute(crop_lab[:, :, 1], _DENSE_KPS)
    _, db = _SIFT.compute(crop_lab[:, :, 2], _DENSE_KPS)
    opp_sift = np.hstack([_root_norm(dL), 0.6 * _root_norm(da), 0.6 * _root_norm(db)])
    opp_sift /= np.maximum(np.linalg.norm(opp_sift, axis=1, keepdims=True), 1e-9)

    return {
        "lbp": lbp_hist,
        "glcm": glcm_vec,
        "edge_hist": eh,
        "edge_density": edge_density,
        "opp_sift": opp_sift.astype(np.float32),
        "vlad": np.zeros(VLAD_PCA_DIM, np.float32),
    }


# --------------------------------------------------------------------------
# 3. HÌNH DẠNG & BỐ CỤC
# --------------------------------------------------------------------------

def shape_features(bgr: np.ndarray, mask: np.ndarray, crop_bgr: np.ndarray) -> dict:
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c)
    peri = cv2.arcLength(c, True)
    _, _, w, h = cv2.boundingRect(c)
    hull_area = max(cv2.contourArea(cv2.convexHull(c)), 1e-9)
    circularity = float(4 * np.pi * area / max(peri ** 2, 1e-9))
    scalars = np.array([
        area / (IMG_SIZE * IMG_SIZE),
        peri / (4 * IMG_SIZE),
        w / max(h, 1),
        min(circularity, 1.0),
        area / hull_area,
    ], np.float32)
    hu = cv2.HuMoments(cv2.moments(c)).flatten()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    hu = np.clip(hu, 0, 20).astype(np.float32) / 20.0

    # Bố cục không gian Lab: 4 vòng đồng tâm + lưới 3x3 trên vùng lõi (78 chiều)
    lab_f = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32) / 255.0
    M = cv2.moments(mask, binaryImage=True)
    cx, cy = (M["m10"] / M["m00"], M["m01"] / M["m00"]) if M["m00"] > 0 else (IMG_SIZE / 2.0, IMG_SIZE / 2.0)
    yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE]
    r = np.hypot(xx - cx, yy - cy)
    m_full = mask > 0
    rmax = max(float(r[m_full].max()), 1.0)
    layout = []
    edges = [0.0, 0.25, 0.5, 0.75, 1.0001]
    for i in range(4):
        ring = m_full & (r >= edges[i] * rmax) & (r < edges[i + 1] * rmax)
        if ring.sum() > 0:
            vals = lab_f[ring]
            layout.extend(vals.mean(0)); layout.extend(vals.std(0))
        else:
            layout.extend([0.0] * 6)

    crop_lab_f = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB).astype(np.float32) / 255.0
    for gy in range(3):
        for gx in range(3):
            patch = crop_lab_f[gy * 32:(gy + 1) * 32, gx * 32:(gx + 1) * 32].reshape(-1, 3)
            layout.extend(patch.mean(0)); layout.extend(patch.std(0))

    # Hình thái thành phần nguyên liệu bên trong (phân ngưỡng Otsu 2 chiều trên L)
    crop_L = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(crop_L, (5, 5), 0)
    _, th1 = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, th2 = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    blob_areas, blob_circs = [], []
    for th in (th1, th2):
        bcnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for bc in bcnts:
            ba = cv2.contourArea(bc)
            if 15 <= ba <= 4000:
                bp = cv2.arcLength(bc, True)
                blob_areas.append(ba / (96.0 * 96.0))
                blob_circs.append(min(4 * np.pi * ba / max(bp ** 2, 1e-9), 1.0))
    if blob_areas:
        ba_arr, bc_arr = np.array(blob_areas), np.array(blob_circs)
        ishape = [len(ba_arr) / 100.0, ba_arr.mean(), ba_arr.std(), bc_arr.mean(), bc_arr.std()]
    else:
        ishape = [0.0] * 5

    return {
        "scalars": scalars,
        "hu": hu,
        "layout": np.array(layout, np.float32),
        "internal_shape": np.array(ishape, np.float32),
    }


# --------------------------------------------------------------------------
# 4. VLAD + PCA (từ điển thị giác không giám sát)
# --------------------------------------------------------------------------

def _raw_vlad(descs: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    c_sq = (centroids ** 2).sum(axis=1)[None, :]
    d_sq = (descs ** 2).sum(axis=1)[:, None]
    assign = (d_sq + c_sq - 2.0 * (descs @ centroids.T)).argmin(axis=1)
    K, dim = centroids.shape
    V = np.zeros((K, dim), dtype=np.float32)
    for c in range(K):
        m = assign == c
        if m.any():
            V[c] = (descs[m] - centroids[c]).sum(axis=0)
    v = V.ravel()
    v = np.sign(v) * np.sqrt(np.abs(v))
    return v / max(float(np.linalg.norm(v)), 1e-9)


def fit_vlad_model(opp_sift_list: list[np.ndarray], K: int = VLAD_K, pca_dim: int = VLAD_PCA_DIM, seed: int = 42) -> tuple[dict, np.ndarray]:
    """Học bộ từ điển k-means và ma trận PCA (nhanh qua Gram matrix XX^T) từ danh sách descriptor."""
    all_d = np.vstack([d[::2] for d in opp_sift_list])
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(all_d), min(25000, len(all_d)), replace=False)
    centroids, _ = kmeans2(all_d[idx], K, minit="points", iter=25, seed=seed)
    centroids = centroids.astype(np.float32)

    raw_mat = np.vstack([_raw_vlad(d, centroids) for d in opp_sift_list])
    pca_mu = raw_mat.mean(axis=0).astype(np.float32)
    Xc = (raw_mat - pca_mu).astype(np.float64)

    # Dùng eigh trên Gram matrix (N x N) để tính PCA chính xác chỉ trong <0.2 giây
    gram = Xc @ Xc.T
    eigvals, eigvecs = np.linalg.eigh(gram)
    order = np.argsort(-eigvals)[:min(pca_dim, len(eigvals))]
    pos_vals = np.maximum(eigvals[order], 1e-12)
    U = eigvecs[:, order]
    Vt = (U.T @ Xc) / np.sqrt(pos_vals)[:, None]
    Vt = Vt.astype(np.float32)
    if Vt.shape[0] < pca_dim:
        pad = np.zeros((pca_dim - Vt.shape[0], Vt.shape[1]), dtype=np.float32)
        Vt = np.vstack([Vt, pad])

    model = {"centroids": centroids, "pca_mu": pca_mu, "pca_vt": Vt}
    vlad_vecs = (raw_mat - pca_mu) @ Vt.T
    vlad_vecs /= np.maximum(np.linalg.norm(vlad_vecs, axis=1, keepdims=True), 1e-9)
    return model, vlad_vecs.astype(np.float32)


def encode_vlad(opp_sift: np.ndarray, model: dict) -> np.ndarray:
    v = _raw_vlad(opp_sift, model["centroids"].astype(np.float32))
    proj = (v - model["pca_mu"].astype(np.float32)) @ model["pca_vt"].astype(np.float32).T
    return (proj / max(float(np.linalg.norm(proj)), 1e-9)).astype(np.float32)


def save_vlad_model(model: dict, path: str = DEFAULT_MODEL_PATH):
    np.savez_compressed(
        path,
        centroids=model["centroids"].astype(np.float32),
        pca_mu=model["pca_mu"].astype(np.float32),
        pca_vt=model["pca_vt"].astype(np.float16),
    )


def load_vlad_model(path: str = DEFAULT_MODEL_PATH) -> dict | None:
    if not os.path.exists(path):
        return None
    d = np.load(path)
    return {
        "centroids": d["centroids"].astype(np.float32),
        "pca_mu": d["pca_mu"].astype(np.float32),
        "pca_vt": d["pca_vt"].astype(np.float32),
    }


# --------------------------------------------------------------------------
def extract_all(path_or_bgr, vlad_model: dict | None = None) -> dict:
    """Trả về dict: {'bgr','mask','core','color','texture','shape'}"""
    bgr = load_image(path_or_bgr) if isinstance(path_or_bgr, str) else path_or_bgr
    mask = segment_food(bgr)
    core, crop_bgr = food_core_and_crop(bgr, mask)
    tex = texture_features(bgr, core, crop_bgr)
    if vlad_model is None:
        vlad_model = load_vlad_model()
    if vlad_model is not None:
        tex["vlad"] = encode_vlad(tex["opp_sift"], vlad_model)
    return {
        "bgr": bgr,
        "mask": mask,
        "core": core,
        "color": color_features(bgr, core),
        "texture": tex,
        "shape": shape_features(bgr, mask, crop_bgr),
    }
