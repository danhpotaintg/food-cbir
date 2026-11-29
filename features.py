"""
features.py - Trích rút đặc trưng ảnh món ăn: MÀU SẮC, KẾT CẤU BỀ MẶT, HÌNH DẠNG & BỐ CỤC.

Mỗi ảnh -> 1 dict gồm 3 nhóm đặc trưng (đúng 3 bộ thuộc tính trong báo cáo mục II):
  color   : hsv_hist (256), dominant (k x [L,a,b,tỉ lệ]), moments (9)
  texture : lbp (10), glcm (5), edge_hist (8), edge_density (1)
  shape   : scalars (area_ratio, perimeter, aspect_ratio, circularity, solidity),
            hu (7), layout (radial 3 vòng x [H,S,V] = 9)
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

IMG_SIZE = 256

# --------------------------------------------------------------------------
# 0. Tiền xử lý: đọc ảnh, đưa về 256x256, tách mặt nạ (mask) vùng món ăn
# --------------------------------------------------------------------------

def load_image(path: str) -> np.ndarray:
    """Đọc ảnh (hỗ trợ đường dẫn Unicode, PNG có alpha) -> BGR 256x256 uint8.
    Nếu ảnh có kênh alpha thì phần trong suốt được tô trắng."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Không đọc được ảnh: {path}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        img = (img[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return img


def segment_food(bgr: np.ndarray) -> np.ndarray:
    """Mặt nạ nhị phân (uint8 0/255) của vùng món ăn + đĩa/bát.
    Ảnh đã xoá nền => nền gần như đồng nhất. Ước lượng màu nền từ viền ảnh rồi
    lấy các điểm ảnh khác màu nền; làm sạch bằng morphology, giữ thành phần liên
    thông lớn nhất và lấp lỗ."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    border = np.concatenate([lab[:4].reshape(-1, 3), lab[-4:].reshape(-1, 3),
                             lab[:, :4].reshape(-1, 3), lab[:, -4:].reshape(-1, 3)])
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
    # nếu tách thất bại (mask quá nhỏ) -> dùng cả ảnh
    if filled.sum() / 255 < 0.05 * IMG_SIZE * IMG_SIZE:
        filled[:] = 255
    return filled


# --------------------------------------------------------------------------
# 1. MÀU SẮC
# --------------------------------------------------------------------------
H_BINS, S_BINS, V_BINS = 16, 4, 4          # 16*4*4 = 256 bin
N_DOMINANT = 3


def color_features(bgr: np.ndarray, mask: np.ndarray) -> dict:
    m = mask > 0
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # Histogram màu HSV 3 chiều trong vùng món ăn (H: 0-179, S/V: 0-255)
    hist = cv2.calcHist([hsv], [0, 1, 2], mask, [H_BINS, S_BINS, V_BINS],
                        [0, 180, 0, 256, 0, 256]).flatten()
    hist = hist / max(hist.sum(), 1e-9)

    # Màu chủ đạo: k-means trong không gian Lab (khoảng cách màu gần cảm nhận người)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[m].astype(np.float32)
    if len(lab) > 4000:                      # lấy mẫu cho nhanh, kết quả ổn định
        idx = np.random.RandomState(0).choice(len(lab), 4000, replace=False)
        lab_s = lab[idx]
    else:
        lab_s = lab
    k = min(N_DOMINANT, len(lab_s))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    cv2.setRNGSeed(0)
    _, lbl, centers = cv2.kmeans(lab_s, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    ratio = np.bincount(lbl.flatten(), minlength=k) / len(lbl)
    order = np.argsort(-ratio)               # sắp theo tỉ lệ giảm dần
    dom = np.zeros((N_DOMINANT, 4), np.float32)
    for i, j in enumerate(order):
        dom[i] = [*centers[j], ratio[j]]
    # Moment màu (mean, std, skewness) của kênh H(vòng, dùng sin/cos không cần -> dùng trực tiếp), S, V
    mom = []
    for ch in range(3):
        v = hsv[:, :, ch][m].astype(np.float64)
        mu, sd = v.mean(), v.std()
        sk = np.cbrt(np.mean((v - mu) ** 3))
        mom += [mu / (180 if ch == 0 else 255), sd / (180 if ch == 0 else 255), sk / (180 if ch == 0 else 255)]
    return {"hsv_hist": hist.astype(np.float32), "dominant": dom, "moments": np.array(mom, np.float32)}


# --------------------------------------------------------------------------
# 2. KẾT CẤU BỀ MẶT
# --------------------------------------------------------------------------
LBP_P, LBP_R = 8, 1


def texture_features(bgr: np.ndarray, mask: np.ndarray) -> dict:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    m = mask > 0
    # Co mặt nạ vài pixel để tránh viền đĩa/bát làm nhiễu kết cấu
    inner = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    if inner.sum() < 500:
        inner = m

    # (a) LBP đồng nhất (uniform, P=8,R=1 -> 10 bin): mô tả vi cấu trúc hạt/sợi/sần
    lbp = local_binary_pattern(gray, LBP_P, LBP_R, method="uniform")
    lbp_hist = np.bincount(lbp[inner].astype(int), minlength=LBP_P + 2).astype(np.float64)
    lbp_hist /= max(lbp_hist.sum(), 1e-9)

    # (b) GLCM (16 mức xám, d=1, 4 hướng) -> contrast, dissimilarity, homogeneity, energy, correlation
    g16 = (gray // 16).astype(np.uint8)
    g16 = np.where(inner, g16, 0)
    ys, xs = np.where(inner)
    crop = g16[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    glcm = graycomatrix(crop, distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=16, symmetric=True, normed=True)
    props = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]
    glcm_vec = np.array([graycoprops(glcm, p).mean() for p in props], np.float32)
    glcm_vec[0] /= 225.0        # contrast tối đa (L-1)^2 = 225
    glcm_vec[1] /= 15.0         # dissimilarity tối đa L-1 = 15

    # (c) Histogram hướng cạnh (8 hướng, trọng số theo độ lớn gradient): sợi mì/bún => hướng đa dạng
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    ang = (np.arctan2(gy, gx) % np.pi)       # 0..pi (cạnh không phân biệt chiều)
    b = np.minimum((ang / np.pi * 8).astype(int), 7)
    eh = np.bincount(b[inner], weights=mag[inner], minlength=8)
    eh = eh / max(eh.sum(), 1e-9)
    edge_density = float((mag[inner] > 80).mean())   # tỉ lệ điểm ảnh là cạnh mạnh (độ "sần")
    return {"lbp": lbp_hist.astype(np.float32), "glcm": glcm_vec,
            "edge_hist": eh.astype(np.float32), "edge_density": np.float32(edge_density)}


# --------------------------------------------------------------------------
# 3. HÌNH DẠNG & BỐ CỤC
# --------------------------------------------------------------------------

def shape_features(bgr: np.ndarray, mask: np.ndarray) -> dict:
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c)
    peri = cv2.arcLength(c, True)
    x, y, w, h = cv2.boundingRect(c)
    hull = cv2.convexHull(c)
    hull_area = max(cv2.contourArea(hull), 1e-9)
    circularity = float(4 * np.pi * area / max(peri ** 2, 1e-9))
    scalars = np.array([
        area / (IMG_SIZE * IMG_SIZE),         # diện tích món/ảnh
        peri / (4 * IMG_SIZE),                # chu vi chuẩn hoá
        w / max(h, 1),                        # tỉ lệ rộng/cao
        min(circularity, 1.0),                # độ tròn
        area / hull_area,                     # độ đặc (solidity)
    ], np.float32)
    hu = cv2.HuMoments(cv2.moments(c)).flatten()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)     # log-scale cho Hu moments
    hu = np.clip(hu, 0, 20).astype(np.float32) / 20.0

    # Bố cục: màu trung bình HSV theo 3 vòng đồng tâm quanh trọng tâm (tâm / giữa / rìa)
    M = cv2.moments(mask, binaryImage=True)
    cx, cy = (M["m10"] / M["m00"], M["m01"] / M["m00"]) if M["m00"] > 0 else (IMG_SIZE / 2, IMG_SIZE / 2)
    yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE]
    r = np.hypot(xx - cx, yy - cy)
    rmax = max(r[mask > 0].max(), 1.0)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    layout = []
    edges = [0, 1 / 3, 2 / 3, 1.0001]
    for i in range(3):
        ring = (mask > 0) & (r >= edges[i] * rmax) & (r < edges[i + 1] * rmax)
        if ring.sum() == 0:
            layout += [0, 0, 0]
        else:
            layout += [hsv[:, :, 0][ring].mean() / 180, hsv[:, :, 1][ring].mean() / 255,
                       hsv[:, :, 2][ring].mean() / 255]
    return {"scalars": scalars, "hu": hu, "layout": np.array(layout, np.float32)}


# --------------------------------------------------------------------------
def extract_all(path_or_bgr) -> dict:
    """Trả về dict: {'bgr','mask','color','texture','shape'}"""
    bgr = load_image(path_or_bgr) if isinstance(path_or_bgr, str) else path_or_bgr
    mask = segment_food(bgr)
    return {"bgr": bgr, "mask": mask,
            "color": color_features(bgr, mask),
            "texture": texture_features(bgr, mask),
            "shape": shape_features(bgr, mask)}
