"""
公平性消融：不用教师网络，直接把 25 视角的 FDK 重建体积投影成 360 张伪投影。

与 gen_pkd_data.py 的唯一区别：伪投影的来源体积
    PKD  = teacher_vol.npy（教师 U-Net 输出的干净体积，含跨病人先验）
    FBP  = fbp_25v.npy   （25 视角 FDK 直接重建，无先验、含噪）

用于隔离贡献：baseline(25真实) < FBP→360 < PKD(教师→360)，
两者差距 = 教师网络"去噪 + 先验"的贡献。

输出 data/{case}_25v_fbp360/（与 _25v_pkd 同构，只是 proj_train 来自 FDK）。

Usage:
    python scripts/gen_fbp_proj.py --case s0014_L1_25v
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

    src_dir = os.path.join(DATA_DIR, args.case)              # {case}_25v
    fbp_path = os.path.join(DATA_DIR, args.case.replace("_25v", ""), "fbp_25v.npy")
    out_dir = os.path.join(DATA_DIR, f"{args.case}_fbp{args.n_views}")

    if not os.path.exists(fbp_path):
        raise FileNotFoundError(f"未找到 {fbp_path}，请先运行 make_fbp.py。")

    print(f"FBP 源体积: {fbp_path}")
    print(f"输出目录:   {out_dir}")

    # 1. 加载 FDK 体积并前向投影
    fbp = np.load(fbp_path).astype(np.float32)
    fbp = np.clip(fbp, 0, 1)
    print(f"FDK 体积: shape={fbp.shape}, range=[{fbp.min():.3f}, {fbp.max():.3f}]")
    vol_tigre = np.transpose(fbp, (2, 1, 0)).copy()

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

    print(f"完成！{len(train_meta)} 张 FDK 伪投影 -> {out_dir}")


if __name__ == "__main__":
    main()
