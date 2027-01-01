"""生成 'measured+pseudo' 数据：360 伪投影 + 25 实测投影共同训练（P0-3 消融）。

对应审稿 P0-3：TSPT 学生默认只用 360 伪投影、丢弃 25 实测投影；
本脚本把两者合并（385 张），检验"保留实测投影是否更好"。

用法：
    python scripts/gen_pkd_measured_data.py --case s0014_L1
输出 data/{case}_25v_pkd_measured/
"""
import os
import json
import shutil
import argparse

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJ_ROOT, "data")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, help="如 s0014_L1")
    args = ap.parse_args()
    case = args.case

    src_pkd = os.path.join(DATA_DIR, f"{case}_25v_pkd")   # 360 伪投影
    src_25v = os.path.join(DATA_DIR, f"{case}_25v")       # 25 实测投影
    out_dir = os.path.join(DATA_DIR, f"{case}_25v_pkd_measured")

    if not os.path.exists(src_pkd) or not os.path.exists(src_25v):
        raise FileNotFoundError(f"缺 {src_pkd} 或 {src_25v}")

    m_pkd = json.load(open(os.path.join(src_pkd, "meta_data.json"), encoding="utf-8"))
    m_25v = json.load(open(os.path.join(src_25v, "meta_data.json"), encoding="utf-8"))

    os.makedirs(os.path.join(out_dir, "proj_train"), exist_ok=True)
    train_meta = []
    # 1. 360 伪投影
    for i, entry in enumerate(m_pkd["proj_train"]):
        fname = f"proj_train_{i:04d}.npy"
        shutil.copy(os.path.join(src_pkd, entry["file_path"]),
                    os.path.join(out_dir, "proj_train", fname))
        train_meta.append({"file_path": f"proj_train/{fname}", "angle": entry["angle"]})
    # 2. 25 实测投影（追加）
    offset = len(m_pkd["proj_train"])
    for i, entry in enumerate(m_25v["proj_train"]):
        fname = f"proj_train_{offset + i:04d}.npy"
        shutil.copy(os.path.join(src_25v, entry["file_path"]),
                    os.path.join(out_dir, "proj_train", fname))
        train_meta.append({"file_path": f"proj_train/{fname}", "angle": entry["angle"]})

    # 3. 评估数据（vol_gt + proj_test 与 TSPT 一致）
    shutil.copy(os.path.join(src_pkd, "vol_gt.npy"), os.path.join(out_dir, "vol_gt.npy"))
    os.makedirs(os.path.join(out_dir, "proj_test"), exist_ok=True)
    for entry in m_pkd["proj_test"]:
        shutil.copy(os.path.join(src_pkd, entry["file_path"]),
                    os.path.join(out_dir, entry["file_path"]))

    # 4. 初始化点云（复用）
    src_init = [f for f in os.listdir(src_pkd) if f.startswith("init_") and f.endswith(".npy")]
    if src_init:
        shutil.copy(os.path.join(src_pkd, src_init[0]),
                    os.path.join(out_dir, f"init_{case}_25v_pkd_measured.npy"))

    # 5. meta_data.json
    meta = {
        "scanner": m_pkd["scanner"],
        "radius": m_pkd.get("radius", 1.0),
        "bbox": m_pkd.get("bbox", [[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]]),
        "vol": "vol_gt.npy",
        "proj_train": train_meta,
        "proj_test": m_pkd["proj_test"],
    }
    with open(os.path.join(out_dir, "meta_data.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"完成: {out_dir}")
    print(f"  proj_train: {len(train_meta)} 张 (360 伪投影 + 25 实测投影)")
    print(f"  proj_test:  {len(m_pkd['proj_test'])} 张")


if __name__ == "__main__":
    main()
