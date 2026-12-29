"""
P1 item 11（inverse-crime 鲁棒性）：用替代前向算子生成 25 视角投影。

主实验的投影由 TIGRE 默认算子 'Siddon'（ray-driven 线积分）正投得到；
3DGS 学生的投影损失用 R²-Gaussian 的可微 X 射线光栅器（体素化 + 射线积分）计算。
二者算子不同，故非严格 inverse crime，但绝对 PSNR 仍可能因"理想前向模型匹配"而偏乐观。

本脚本用 'interpolated'（三线性插值前向模型）重新生成同一病例的 25 视角含噪投影
+ FDK 初始化点云，输出到 data/{case}_25v_altop/。训练后与 Siddon 基线比较
PSNR 下降幅度，量化对前向算子的敏感度。

Usage:
    python scripts/gen_altop_data.py --case s0034_L1 --proj_type interpolated
"""
import yaml
import json
import numpy as np
import os
import argparse
import torch  # MUST import before tigre (CUDA DLL deps)
import tigre
import tigre.algorithms as algs
from tigre.utilities import CTnoise

from gen_views import get_geometry  # 复用几何搭建，与主实验完全一致

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJ_ROOT, "data")
CONFIG = os.path.join(PROJ_ROOT, "configs", "default.yaml")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True, help="源 case 名，如 s0034_L1")
    parser.add_argument("--proj_type", default="interpolated",
                        help="替代前向算子（TIGRE projection_type）")
    parser.add_argument("--views", type=int, default=25)
    parser.add_argument("--suffix", default="altop",
                        help="输出目录后缀，最终为 {case}_{views}v_{suffix}")
    parser.add_argument("--n_points", type=int, default=50000)
    parser.add_argument("--n_test", type=int, default=100)
    args = parser.parse_args()

    with open(CONFIG, encoding="utf-8") as f:
        scanner = yaml.safe_load(f)["scanner"]

    src_vol = os.path.join(DATA_DIR, args.case, "vol_gt.npy")
    if not os.path.exists(src_vol):
        raise FileNotFoundError(f"未找到 {src_vol}，请先运行 01_extract_vertebra.py 生成源体积。")

    geo = get_geometry(scanner)
    vol = np.load(src_vol).astype(np.float32)
    vol_t = np.transpose(vol, (2, 1, 0)).copy()  # TIGRE 期望 (X, Y, Z)

    out_dir = os.path.join(DATA_DIR, f"{args.case}_{args.views}v_{args.suffix}")
    os.makedirs(os.path.join(out_dir, "proj_train"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "proj_test"), exist_ok=True)
    print(f"源体积: {src_vol}  shape={vol.shape}")
    print(f"输出: {out_dir}  前向算子: {args.proj_type}")

    # 复制真实 GT（评估用）
    np.save(os.path.join(out_dir, "vol_gt.npy"), vol)

    # 训练投影（等间隔角度 + 泊松/高斯噪声），用替代算子正投
    angles = np.linspace(0, 360, args.views + 1)[:args.views]
    angles_rad = np.deg2rad(angles)
    projs = tigre.Ax(vol_t, geo, angles_rad, projection_type=args.proj_type)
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
    projs_t = tigre.Ax(vol_t, geo, test_angles, projection_type=args.proj_type)
    projs_t = projs_t[:, ::-1, :]
    smeta = []
    for i in range(len(projs_t)):
        fname = f"proj_test_{i:04d}.npy"
        np.save(os.path.join(out_dir, "proj_test", fname), projs_t[i])
        smeta.append({"file_path": f"proj_test/{fname}", "angle": float(test_angles[i])})

    # FDK 初始化点云（与 gen_views.py 一致，从含噪投影重建）
    vol_fdk = algs.fdk(projs[:, ::-1, :], geo, angles_rad)
    vol_fdk = np.transpose(vol_fdk, (2, 1, 0))
    vol_fdk = np.clip(vol_fdk, 0, None)
    vol_fdk = vol_fdk / (vol_fdk.max() + 1e-8)

    mask = vol_fdk > 0.05
    indices = np.argwhere(mask)
    if len(indices) == 0:
        raise RuntimeError(f"FDK 全零，{args.case} 无法初始化")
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

    # meta_data.json（几何字段与主实验一致，保证 preflight 通过）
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

    print(f"  完成: {out_dir}（{args.views} 视角，{args.proj_type}）")


if __name__ == "__main__":
    main()
