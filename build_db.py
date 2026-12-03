"""build_db.py - Duyệt thư mục ảnh (data/.../<tên_món>/*.jpg), trích đặc trưng và nạp vào CSDL.

Dùng:
  Xây mới hoàn toàn : python build_db.py --data data
  Thêm ảnh mới      : python build_db.py --data data --keep
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
import sys
import time

from tqdm import tqdm

from db import DB
from features import (
    DEFAULT_MODEL_PATH,
    encode_vlad,
    extract_all,
    fit_vlad_model,
    load_vlad_model,
    save_vlad_model,
)
from search import Engine

EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _extract_worker(args):
    full_path, idx = args
    return idx, extract_all(full_path, vlad_model=False)


def _extract_raw_no_model(full_path: str) -> dict:
    from features import color_features, food_core_and_crop, load_image, segment_food, shape_features, texture_features

    bgr = load_image(full_path)
    mask = segment_food(bgr)
    core, crop_bgr = food_core_and_crop(bgr, mask)
    return {
        "bgr": bgr,
        "mask": mask,
        "core": core,
        "color": color_features(bgr, core),
        "texture": texture_features(bgr, core, crop_bgr),
        "shape": shape_features(bgr, mask, crop_bgr),
    }


def _pool_task(item):
    idx, full_path = item
    try:
        return idx, _extract_raw_no_model(full_path), None
    except Exception as e:
        return idx, None, str(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", help="thư mục chính chứa các thư mục con = tên món ăn")
    ap.add_argument("--keep", action="store_true", help="giữ dữ liệu cũ và chỉ nạp thêm ảnh mới")
    ap.add_argument("--workers", type=int, default=4, help="số tiến trình trích đặc trưng song song")
    a = ap.parse_args()

    files = []
    for root, _, names in os.walk(a.data):
        imgs = sorted(f for f in names if f.lower().endswith(EXT))
        if imgs:
            dish = os.path.basename(root)
            rel_dir = os.path.relpath(root, a.data).replace("\\", "/")
            files += [(dish, rel_dir, f) for f in imgs]
    if not files:
        sys.exit(f"Không tìm thấy ảnh nào trong '{a.data}'. Kiểm tra lại đường dẫn --data.")

    db = DB()
    t0 = time.time()

    if a.keep:
        db.init_schema(reset=False)
        model = load_vlad_model(DEFAULT_MODEL_PATH)
        if model is None:
            sys.exit("Chưa có vlad_model.npz. Hãy chạy build_db.py không có --keep để khởi tạo CSDL trước.")
        existing = db.existing_paths()
        new_files = [(d, rd, f) for (d, rd, f) in files if f"{rd}/{f}" not in existing]
        if not new_files:
            print(f"Không có ảnh mới nào (CSDL đã có {len(existing)} ảnh).")
            return
        print(f"Tìm thấy {len(new_files)} ảnh mới (giữ nguyên {len(existing)} ảnh đã có)...")
        bad = 0
        for d, rd, f in tqdm(new_files):
            rel = f"{rd}/{f}"
            try:
                feats = extract_all(os.path.join(a.data, rd, f), vlad_model=model)
                db.insert_image(d, f, rel, feats)
            except Exception as e:
                bad += 1
                print("Lỗi", rel, e, file=sys.stderr)
        db.conn.commit()
        eng = Engine(db.load_all())
        db.save_stats(eng.sim_stats, eng.csls_r, eng.D["ids"])
        print(f"Đã thêm {len(new_files) - bad} ảnh mới ({bad} lỗi). Tổng CSDL: {eng.n} ảnh ({time.time() - t0:.1f}s).")
        return

    # Xây mới hoàn toàn: reset schema, trích đặc trưng song song, học VLAD + PCA, nạp CSDL
    db.init_schema(reset=True)
    dishes = sorted({d for d, _, _ in files})
    print(f"{len(dishes)} món ăn, {len(files)} ảnh — đang trích rút đặc trưng...")

    results = [None] * len(files)
    bad = 0
    tasks = [(i, os.path.join(a.data, rd, f)) for i, (_, rd, f) in enumerate(files)]
    if a.workers > 1:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for idx, feat, err in tqdm(ex.map(_pool_task, tasks, chunksize=8), total=len(tasks)):
                if err:
                    bad += 1
                    print("Lỗi", files[idx], err, file=sys.stderr)
                else:
                    results[idx] = feat
    else:
        for idx, full_path in tqdm(tasks):
            try:
                results[idx] = _extract_raw_no_model(full_path)
            except Exception as e:
                bad += 1
                print("Lỗi", files[idx], e, file=sys.stderr)

    valid_idx = [i for i, r in enumerate(results) if r is not None]
    print("Đang học từ điển thị giác VLAD-48 + nén PCA-192...")
    opp_list = [results[i]["texture"]["opp_sift"] for i in valid_idx]
    model, vlad_vecs = fit_vlad_model(opp_list)
    save_vlad_model(model, DEFAULT_MODEL_PATH)

    for k_idx, i in enumerate(valid_idx):
        results[i]["texture"]["vlad"] = vlad_vecs[k_idx]
        d, rd, f = files[i]
        rel = f"{rd}/{f}"
        db.insert_image(d, f, rel, results[i])
    db.conn.commit()

    eng = Engine(db.load_all())
    db.save_stats(eng.sim_stats, eng.csls_r, eng.D["ids"])
    print(f"Xong trong {time.time() - t0:.1f}s. Đã nạp {eng.n} ảnh ({bad} lỗi) vào {db.kind}.")


if __name__ == "__main__":
    main()
