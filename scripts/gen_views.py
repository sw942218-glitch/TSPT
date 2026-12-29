"""
从单个 vol_gt.npy 批量生成多视角数据目录（用于多视角基线实验）。

流程：读取 data/{case}/vol_gt.npy，对每个视角数 nv 生成：
    data/{case}_{nv}v/
      ├── vol_gt.npy          （复制自源体积）
      ├── proj_train/         （nv 张带噪锥束投影）
      ├── proj_test/          （100 张测试投影）
      ├── init_{case}.npy     （FDK 初始化点云 50000 点）
      └── meta_data.json

Usage:
    python scripts/gen_views.py --case s0004_L1                  # 默认 25/50/75/100/180v
    python scripts/gen_views.py --case s0004_L1 --views 25,50
"""
import yaml
import json
import numpy as np
import os
import argparse
import torch  # MUST import before tigre (CUDA DLL deps)
import tigre
import tigre.algorithms as algs
from tigre.utilities.geometry import Geometry
from tigre.utilities import CTnoise

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJ_ROOT, "data")
CONFIG = os.path.join(PROJ_ROOT, "configs", "default.yaml")


def get_geometry(scanner):
    """搭建 TIGRE 锥束几何（与 gen_pkd_data.py / 03_tigre_projections.py 一致）。"""
    geo = Geometry()
    geo.mode = scanner["mode"]
    geo.DSD = scanner["DSD"]
    geo.DSO = scanner["DSO"]
    geo.nDetector = np.array(scanner["nDetector"])
    geo.sDetector = np.array(scanner["sDetector"])
    geo.dDetector = geo.sDetector / geo.nDetector
    geo.nVoxel = np.array(scanner["nVoxel"][::-1])
    geo.sVoxel = np.array(scanner["sVoxel"][::-1])
    geo.dVoxel = geo.sVoxel / geo.nVoxel
    geo.offOrigin = np.array(scanner["offOrigin"][::-1])
    geo.offDetector = np.array([scanner["offDetector"][1], scanner["offDetector"][0], 0])
    geo.accuracy = scanner.get("accuracy", 0.5)
    return geo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True, help="源 case 名，如 s0004_L1")
    parser.add_argument("--views", default="25,50,75,100,180",
                        help="逗号分隔的视角数列表")
    parser.add_argument("--n_points", type=int, default=50000)
    parser.add_argument("--n_test", type=int, default=100)
    args = parser.parse_args()

    with open(CONFIG, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    scanner = config["scanner"]

    src_vol = os.path.join(DATA_DIR, args.case, "vol_gt.npy")
    if not os.path.exists(src_vol):
        raise FileNotFoundError(f"未找到 {src_vol}，请先运行 01_extract_vertebra.py 生成源体积。")

    geo = get_geometry(scanner)
    vol = np.load(src_vol).astype(np.float32)
    vol_t = np.transpose(vol, (2, 1, 0)).copy()  # TIGRE 期望 (X, Y, Z)

    views = [int(v) for v in args.views.split(",")]
    print(f"源体积: {src_vol}  shape={vol.shape}")
    print(f"视角列表: {views}")

    for nv in views:
        out_dir = os.path.join(DATA_DIR, f"{args.case}_{nv}v")
        os.makedirs(os.path.join(out_dir, "proj_train"), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "proj_test"), exist_ok=True)

        # 复制真实 GT（评估用）
        np.save(os.path.join(out_dir, "vol_gt.npy"), vol)

        # 训练投影（等间隔角度 + 泊松/高斯噪声）
        angles = np.linspace(0, 360, nv + 1)[:nv]
        angles_rad = np.deg2rad(angles)
        projs = tigre.Ax(vol_t, geo, angles_rad)
        projs = projs[:, ::-1, :]
        projs = CTnoise.add(projs, Poisson=1e5, Gaussian=np.array([0, 10]))
        projs[projs < 0] = 0

        tmeta = []
        for i in range(len(projs)):
            fname = f"proj_train_{i:04d}.npy"
            np.save(os.path.join(out_dir, "proj_train", fname), projs[i])
            tmeta.append({"file_path": f"proj_train/{fname}", "angle": float(angles_rad[i])})

        # 测试投影（随机角度，不加噪声）
        test_angles = np.sort(np.random.rand(args.n_test) * 2 * np.pi)
        projs_t = tigre.Ax(vol_t, geo, test_angles)
        projs_t = projs_t[:, ::-1, :]
        smeta = []
        for i in range(len(projs_t)):
            fname = f"proj_test_{i:04d}.npy"
            np.save(os.path.join(out_dir, "proj_test", fname), projs_t[i])
            smeta.append({"file_path": f"proj_test/{fname}", "angle": float(test_angles[i])})

        # FDK 初始化点云
        vol_fdk = algs.fdk(projs[:, ::-1, :], geo, angles_rad)
        vol_fdk = np.transpose(vol_fdk, (2, 1, 0))
        vol_fdk = np.clip(vol_fdk, 0, None)
        vol_fdk = vol_fdk / (vol_fdk.max() + 1e-8)

        mask = vol_fdk > 0.05
        indices = np.argwhere(mask)
        if len(indices) == 0:
            print(f"  [WARN] {nv}v: FDK 全零，跳过")
            continue
        if len(indices) < args.n_points:
            indices = np.tile(indices, (args.n_points // len(indices) + 1, 1))
        idx = np.random.choice(len(indices), args.n_points, replace=False)
        pts = indices[idx].astype(np.float32)

        nz, ny, nx = vol_fdk.shape
        xyz = np.zeros((args.n_points, 3), dtype=np.float64)
        xyz[:, 0] = pts[:, 2] / (nx - 1) * 2 - 1
        xyz[:, 1] = pts[:, 1] / (ny - 1) * 2 - 1
        xyz[:, 2] = pts[:, 0] / (nz - 1) * 2 - 1
        dens = np.clip(vol_fdk[pts[:, 0].astype(int), pts[:, 1].astype(int),
                               pts[:, 2].astype(int)] * 0.15, 0.005, 0.5)
        np.save(os.path.join(out_dir, f"init_{os.path.basename(out_dir)}.npy"),
                np.hstack([xyz, dens.reshape(-1, 1)]))

        # meta_data.json
        scanner_save = {"mode": scanner["mode"], "DSD": scanner["DSD"], "DSO": scanner["DSO"],
                        "nDetector": scanner["nDetector"], "sDetector": scanner["sDetector"],
                        "nVoxel": scanner["nVoxel"], "sVoxel": scanner["sVoxel"],
                        "offOrigin": scanner["offOrigin"], "offDetector": scanner["offDetector"],
                        "accuracy": scanner.get("accuracy", 0.5), "noise": True,
                        "totalAngle": 360, "startAngle": scanner.get("startAngle", 0.0)}
        meta = {"scanner": scanner_save, "radius": 1.0, "bbox": [[-1, -1, -1], [1, 1, 1]],
                "vol": "vol_gt.npy", "proj_train": tmeta, "proj_test": smeta}
        with open(os.path.join(out_dir, "meta_data.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        print(f"  {args.case}_{nv}v: {nv} 视角完成")

    print("全部视角生成完成")


if __name__ == "__main__":
    main()
