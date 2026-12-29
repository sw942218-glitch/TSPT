"""
消融：360-GT（oracle）——直接把真实 GT 体积投影成 360 张伪投影。

与 gen_pkd_data.py / gen_fbp_proj.py 的区别仅在"投影来源体积"：
    baseline  = vol_gt.npy（真实 GT，25 视角）
    FBP→360   = fbp_25v.npy（25 视角 FDK，含噪，360 视角）
    PKD       = teacher_vol.npy（教师去噪体积，360 视角）
    360-GT    = vol_gt.npy（真实 GT，360 视角）  ← 本脚本，oracle 上界

用于回答：教师体积与真实 GT 之间还差多少？360-GT 给出"伪投影路线"的理论上界。
    360-GT ≈ PKD  → 教师已接近完美，无多少提升空间；
    360-GT ≫ PKD  → 教师不完美，PKD 仍有被教师质量拖累的余量。

输出 data/{case}_25v_gt360/（与 _25v_pkd 同构，只是 proj_train 来自真实 GT）。

Usage:
    python scripts/gen_gt_proj.py --case s0014_L1_25v
    python scripts/gen_gt_proj.py --case s0014_L1_25v --n_views 360
"""
import os
import json
import shutil
import argparse
import numpy as np
import torch  # MUST import before tigre (CUDA DLL deps)
import tigre
from tigre.utilities import CTnoise

from gen_pkd_data import get_tigre_geometry, DATA_DIR, CONFIG
import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True, help="如 s0014_L1_25v")
    parser.add_argument("--n_views", type=int, default=360)
    parser.add_argument("--noise", action="store_true", default=True)
    args = parser.parse_args()

    with open(CONFIG, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    scanner = config["scanner"]

    src_dir = os.path.join(DATA_DIR, args.case)                 # {case}_25v
    gt_path = os.path.join(DATA_DIR, args.case.replace("_25v", ""), "vol_gt.npy")
    out_dir = os.path.join(DATA_DIR, f"{args.case}_gt{args.n_views}")

    if not os.path.exists(gt_path):
        raise FileNotFoundError(f"未找到 {gt_path}，请确认基础椎骨目录存在 vol_gt.npy。")

    print(f"GT 源体积: {gt_path}")
    print(f"输出目录:  {out_dir}")

    # 1. 加载 GT 体积并前向投影
    gt = np.load(gt_path).astype(np.float32)
    gt = np.clip(gt, 0, 1)
    print(f"GT 体积: shape={gt.shape}, range=[{gt.min():.3f}, {gt.max():.3f}]")
    vol_tigre = np.transpose(gt, (2, 1, 0)).copy()

    geo = get_tigre_geometry(scanner)
    angles_rad = np.linspace(0.0, 2.0 * np.pi, args.n_views, endpoint=False)
    projs = tigre.Ax(vol_tigre, geo, angles_rad)
    projs = projs[:, ::-1, :]
    if args.noise:
        projs = CTnoise.add(projs, Poisson=1e5, Gaussian=np.array([0, 10]))
        projs[projs < 0] = 0

    os.makedirs(os.path.join(out_dir, "proj_train"), exist_ok=True)
    train_meta = []
    for i in range(len(projs)):
        fname = f"proj_train_{i:04d}.npy"
        np.save(os.path.join(out_dir, "proj_train", fname), projs[i])
        train_meta.append({"file_path": f"proj_train/{fname}", "angle": float(angles_rad[i])})

    # 2. 复制评估用数据（真实 GT / 初始化 / 测试投影，与 PKD 完全一致）
    shutil.copy(os.path.join(src_dir, "vol_gt.npy"), os.path.join(out_dir, "vol_gt.npy"))
    src_init = [f for f in os.listdir(src_dir) if f.startswith("init_") and f.endswith(".npy")]
    if src_init:
        shutil.copy(os.path.join(src_dir, src_init[0]),
                    os.path.join(out_dir, f"init_{os.path.basename(out_dir)}.npy"))
    os.makedirs(os.path.join(out_dir, "proj_test"), exist_ok=True)
    src_test = os.path.join(src_dir, "proj_test")
    if os.path.isdir(src_test):
        for f in os.listdir(src_test):
            shutil.copy(os.path.join(src_test, f), os.path.join(out_dir, "proj_test", f))
        with open(os.path.join(src_dir, "meta_data.json"), encoding="utf-8") as f:
            test_meta = json.load(f)["proj_test"]
    else:
        test_meta = []

    # 3. meta
    scanner_meta = {
        "mode": scanner["mode"], "DSD": scanner["DSD"], "DSO": scanner["DSO"],
        "nDetector": scanner["nDetector"], "sDetector": scanner["sDetector"],
        "nVoxel": scanner["nVoxel"], "sVoxel": scanner["sVoxel"],
        "offOrigin": scanner.get("offOrigin", [0, 0, 0]),
        "offDetector": scanner.get("offDetector", [0, 0]),
        "accuracy": scanner.get("accuracy", 0.5),
        "noise": args.noise, "totalAngle": 360,
        "startAngle": scanner.get("startAngle", 0.0),
    }
    meta = {"scanner": scanner_meta, "radius": 1.0,
            "bbox": [[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]],
            "vol": "vol_gt.npy", "proj_train": train_meta, "proj_test": test_meta}
    with open(os.path.join(out_dir, "meta_data.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"完成！{len(train_meta)} 张 GT 伪投影 -> {out_dir}")


if __name__ == "__main__":
    main()
