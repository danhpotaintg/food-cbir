"""app.py - Demo hệ thống tìm kiếm ảnh món ăn tương đồng. Chạy: streamlit run app.py"""
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from db import DB
from features import DEFAULT_MODEL_PATH, extract_all, load_vlad_model
from search import DEFAULT_W, FEATS, Engine, query_from_features

st.set_page_config(page_title="Tìm kiếm ảnh món ăn", layout="wide")
DATA_DIR = os.environ.get("FOOD_DATA", "data")


@st.cache_resource
def get_engine():
    return Engine(DB().load_all())


def rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def lab2rgb(lab):
    px = np.uint8([[np.clip(lab[:3], 0, 255)]])
    return cv2.cvtColor(px, cv2.COLOR_LAB2RGB)[0, 0] / 255.0


st.title("🍜 Hệ CSDL đa phương tiện – Tìm kiếm ảnh món ăn tương đồng")
eng = get_engine()
tab1, tab2 = st.tabs(["🔎 Tìm kiếm", "🗄️ CSDL & Thêm ảnh"])

with st.sidebar:
    st.header("Trọng số nhóm đặc trưng")
    wc = st.slider("Màu sắc", 0.0, 1.0, DEFAULT_W["color"], 0.05)
    wt = st.slider("Kết cấu & vi cấu trúc", 0.0, 1.0, DEFAULT_W["texture"], 0.05)
    ws = st.slider("Hình dạng & bố cục", 0.0, 1.0, DEFAULT_W["shape"], 0.05)
    use_csls = st.checkbox("Giảm nhiễu Hubness (CSLS)", value=True)
    k = st.slider("Số ảnh trả về", 1, 10, 5)
    st.caption(f"CSDL: {eng.n} ảnh, {len(set(eng.D['dish']))} món")
W = {"color": wc, "texture": wt, "shape": ws}

with tab1:
    up = st.file_uploader("Tải ảnh món ăn truy vấn (jpg/png/webp)", type=["jpg", "jpeg", "png", "webp"])
    pick = None
    if up is None:
        pick = st.selectbox("…hoặc chọn một ảnh có sẵn trong CSDL làm truy vấn", [""] + list(eng.D["path"]))
    if sum(W.values()) == 0:
        st.warning("Cần ít nhất một trọng số > 0")
    elif up is not None or pick:
        if up is not None:
            arr = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
            arr = cv2.resize(arr, (256, 256), interpolation=cv2.INTER_AREA)
            f = extract_all(arr)
            excl = None
        else:
            f = extract_all(os.path.join(DATA_DIR, pick))
            excl = int(eng.D["ids"][list(eng.D["path"]).index(pick)])
        q = query_from_features(f)

        st.subheader("1. Ảnh truy vấn & tiền xử lý")
        c1, c2, c3 = st.columns(3)
        c1.image(rgb(f["bgr"]), caption="Ảnh 256×256", use_container_width=True)
        c2.image(f["core"], caption="Mặt nạ lõi món ăn (loại viền bát)", use_container_width=True)
        c3.image(rgb(cv2.bitwise_and(f["bgr"], f["bgr"], mask=f["core"])), caption="Vùng trích đặc trưng", use_container_width=True)

        st.subheader("2. Kết quả trung gian: đặc trưng của ảnh truy vấn")
        a, b, c = st.columns(3)
        with a:
            st.markdown("**Màu sắc**")
            fig, ax = plt.subplots(figsize=(4, 2))
            ax.bar(range(len(f["color"]["hsv_hist"])), f["color"]["hsv_hist"], width=1)
            ax.set_title("Histogram HSV đồng tâm (640 bin)", fontsize=9)
            st.pyplot(fig); plt.close(fig)
            dom = f["color"]["dominant"]
            fig, ax = plt.subplots(figsize=(4, 0.8))
            x0 = 0
            for row in dom:
                ax.barh(0, row[3], left=x0, color=lab2rgb(row[:3]))
                if row[3] >= 0.08:
                    ax.text(x0 + row[3] / 2, 0, f"{row[3]:.0%}", ha="center", va="center", fontsize=7, color="w",
                            bbox=dict(fc="k", alpha=0.4, lw=0, pad=1))
                x0 += row[3]
            ax.axis("off"); ax.set_title("5 màu chủ đạo (k-means, Lab)", fontsize=9)
            st.pyplot(fig); plt.close(fig)
            st.dataframe(pd.DataFrame([f["color"]["moments"]], columns=[f"{ch}_{m}" for ch in "Lab" for m in ("mean", "std", "skew")]).round(3), hide_index=True)

        with b:
            st.markdown("**Kết cấu bề mặt & Vi cấu trúc**")
            fig, ax = plt.subplots(figsize=(4, 2))
            ax.bar(range(len(f["texture"]["lbp"])), f["texture"]["lbp"], color="#59A14F")
            ax.set_title("Color-LBP đa tỉ lệ (70 bin)", fontsize=9)
            st.pyplot(fig); plt.close(fig)
            fig, ax = plt.subplots(figsize=(4, 2))
            ax.bar(range(48), f["texture"]["vlad"][:48], color="#E15759")
            ax.set_title("PCA-VLAD (48 thành phần đầu / 192d)", fontsize=9)
            st.pyplot(fig); plt.close(fig)
            st.dataframe(pd.DataFrame([[*f["texture"]["glcm"], float(f["texture"]["edge_density"])]],
                                      columns=["contrast", "dissim", "homog", "energy", "corr", "edge_density"]).round(4), hide_index=True)

        with c:
            st.markdown("**Hình dạng & Bố cục không gian**")
            st.dataframe(pd.DataFrame([f["shape"]["scalars"]], columns=["area_ratio", "perimeter", "aspect", "circularity", "solidity"]).round(4), hide_index=True)
            st.dataframe(pd.DataFrame([f["shape"]["internal_shape"]], columns=["mật_độ", "dt_TB", "dt_std", "tròn_TB", "tròn_std"]).round(4), hide_index=True)
            rings = f["shape"]["layout"][:24].reshape(4, 6)[:, :3]
            st.dataframe(pd.DataFrame(rings, index=["Tâm", "Vòng 2", "Vòng 3", "Rìa"], columns=["L_mean", "a_mean", "b_mean"]).round(3))

        st.subheader(f"3. Top-{k} ảnh giống nhất")
        res = eng.search(q, k=k, w=W, exclude_id=excl, use_csls=use_csls)
        cols = st.columns(k)
        for col, r in zip(cols, res):
            img = cv2.imdecode(np.fromfile(os.path.join(DATA_DIR, r["path"]), np.uint8), cv2.IMREAD_COLOR)
            col.image(rgb(img), use_container_width=True)
            col.markdown(f"**#{r['rank']} {r['dish']}**  \nsim = **{r['similarity']:.3f}**  \nD = {r['distance']:.3f}")
            col.caption(f"màu {r['group']['color']:.2f} · kết cấu {r['group']['texture']:.2f} · hình {r['group']['shape']:.2f}")

        st.subheader("4. Kết quả trung gian: tính độ tương đồng")
        df = pd.DataFrame([{
            "Hạng": r["rank"], "Ảnh": r["path"], "Món": r["dish"],
            **{f"d_{kk}": r["sub"][kk] for kk in FEATS},
            "D_màu": r["group"]["color"], "D_kết cấu": r["group"]["texture"], "D_hình": r["group"]["shape"],
            "D tổng": r["distance"], "Similarity": r["similarity"],
        } for r in res])
        st.dataframe(df.round(3), hide_index=True, use_container_width=True)
        st.caption("d_* : khoảng cách thành phần chuẩn hoá (<1 là giống hơn trung bình). "
                   "D tổng = exp(-0.5·S); Similarity = 1/(1+D).")

with tab2:
    db = DB()
    st.subheader("➕ Thêm ảnh mới vào CSDL (Incremental Insert)")
    dishes_list = sorted(set(eng.D["dish"]))
    with st.form("add_img_form"):
        c_a, c_b = st.columns(2)
        pick_dish = c_a.selectbox("Chọn món có sẵn", ["<Nhập tên món mới>"] + dishes_list)
        new_dish = c_b.text_input("Hoặc nhập tên món mới (nếu chọn <Nhập tên món mới>)")
        new_files = st.file_uploader("Chọn ảnh món ăn mới cần nạp", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True)
        submitted = st.form_submit_button("Trích đặc trưng & Nạp vào CSDL")
    if submitted:
        target_dish = new_dish.strip() if pick_dish == "<Nhập tên món mới>" else pick_dish
        if not target_dish or not new_files:
            st.error("Vui lòng chọn/nhập tên món và tải lên ít nhất 1 ảnh.")
        else:
            model = load_vlad_model(DEFAULT_MODEL_PATH)
            # Tìm thư mục lưu cùng nhóm nếu món đã có trong data
            match_dirs = [os.path.dirname(p) for p, d in zip(eng.D["path"], eng.D["dish"]) if d == target_dish]
            rel_dir = match_dirs[0] if match_dirs else target_dish
            abs_dir = os.path.join(DATA_DIR, rel_dir)
            os.makedirs(abs_dir, exist_ok=True)
            added = 0
            for uf in new_files:
                fname = uf.name
                rel_path = f"{rel_dir}/{fname}".replace("\\", "/")
                out_path = os.path.join(abs_dir, fname)
                if os.path.exists(out_path):
                    stem, ext = os.path.splitext(fname)
                    fname = f"{stem}_{np.random.randint(1000, 9999)}{ext}"
                    rel_path = f"{rel_dir}/{fname}".replace("\\", "/")
                    out_path = os.path.join(abs_dir, fname)
                with open(out_path, "wb") as fout:
                    fout.write(uf.getbuffer())
                feats = extract_all(out_path, vlad_model=model)
                db.insert_image(target_dish, fname, rel_path, feats)
                added += 1
            db.conn.commit()
            new_eng = Engine(db.load_all())
            db.save_stats(new_eng.sim_stats, new_eng.csls_r, new_eng.D["ids"])
            st.cache_resource.clear()
            st.success(f"Đã nạp thành công {added} ảnh vào món '{target_dish}'. CSDL hiện có {new_eng.n} ảnh!")
            st.rerun()

    st.subheader("Thống kê theo món")
    cnt = pd.DataFrame(eng.D["dish"], columns=["Món"]).value_counts().reset_index(name="Số ảnh")
    st.dataframe(cnt, hide_index=True)
    st.subheader("Mẫu dữ liệu các bảng trong MySQL (20 dòng đầu)")
    for t in ["image", "color_feature", "texture_feature", "shape_feature", "dist_stats", "csls_stats"]:
        cur = db.q(f"SELECT * FROM {t} LIMIT 20")
        cols = [d[0] for d in cur.description]
        st.markdown(f"**{t}**")
        st.dataframe(pd.DataFrame(cur.fetchall(), columns=cols), use_container_width=True)
