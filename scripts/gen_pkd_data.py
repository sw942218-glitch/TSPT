"""
PKD (Projection-space Knowledge Distillation) 伪投影数据生成。

用教师模型重建出的体积 (teacher_vol.npy) 经 TIGRE 前向投影，生成 N 张伪投影，
作为学生模型的训练数据。学生只用伪投影训练，评估仍用真实 GT。

生成逻辑（与控制组对比已验证）：
    vol_gt.npy      直接复制（真实 GT，用于评估）
    init_*.npy      直接复制（初始化点云，仅改名）
    proj_test/      直接复制（100 张真实测试投影）
    proj_train/     全新生成（N 张教师伪投影，替换真实投影）

Usage:
    python scripts/gen_pkd_data.py --case s0004_L1_25v            # 默认 360 张 → *_pkd
    python scripts/gen_pkd_data.py --case s0004_L1_25v --n_views 90   # 消融 → *_pkd_90
    python scripts/gen_pkd_data.py --case s0004_L1_25v --n_views 180  # → *_pkd_180
    python scripts/gen_pkd_data.py --case s0004_L1_25v --n_views 720  # → *_pkd_720
"""
import numpy as np
import torch  # MUST import before tigre (CUDA DLL deps)
import tigre
from tigre.utilities.geometry import Geometry
from tigre.utilities import CTnoise
import yaml
import json
import os
import shutil
import argparse
from time import time

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJ_ROOT, "data")
CONFIG = os.path.join(PROJ_ROOT, "configs", "default.yaml")


def get_tigre_geometry(scanner):
    """根据 config 搭建 TIGRE 锥束几何（与 03_tigre_projections.py 一致）。"""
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
    parser.add_argument("--case", required=True,
                        help="控制组数据目录名（含 teacher_vol.npy），如 s0004_L1_25v")
    parser.add_argument("--n_views", type=int, default=360,
                        help="伪投影数量（默认 360，消融可设 90/180/720）")
    parser.add_argument("--noise", action="store_true", default=False,
                        help="对伪投影添加泊松+高斯噪声（默认不加=干净伪投影）")
    args = parser.parse_args()

    with open(CONFIG, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    scanner = config["scanner"]

    src_dir = os.path.join(DATA_DIR, args.case)
    teacher_path = os.path.join(src_dir, "teacher_vol.npy")

    # 输出目录命名：360 → *_pkd，其余 → *_pkd_{n}；不加噪声时 → 后缀 _clean
    suffix = "pkd" if args.n_views == 360 else f"pkd_{args.n_views}"
    if not args.noise:
        suffix += "_clean"
    out_dir = os.path.join(DATA_DIR, f"{args.case}_{suffix}")

    if not os.path.exists(teacher_path):
        raise FileNotFoundError(
            f"未找到教师体积 {teacher_path}\n"
            f"请先用 180v 教师模型重建并保存 teacher_vol.npy 到控制组目录。")

    print(f"源目录:   {src_dir}")
    print(f"输出目录: {out_dir}")
    print(f"伪投影数: {args.n_views}")

    # ---------- 1. 加载教师体积并前向投影 ----------
    teacher = np.load(teacher_path).astype(np.float32)
    print(f"教师体积: shape={teacher.shape}, range=[{teacher.min():.3f}, {teacher.max():.3f}]")

    # TIGRE 期望 (X, Y, Z) 顺序，而 teacher_vol.npy 是 (Z, Y, X)
    vol_tigre = np.transpose(teacher, (2, 1, 0)).copy()

    geo = get_tigre_geometry(scanner)
    angles_rad = np.linspace(0.0, 2.0 * np.pi, args.n_views, endpoint=False)

    t0 = time()
    print(f"生成 {args.n_views} 张伪投影 ...")
    projs = tigre.Ax(vol_tigre, geo, angles_rad)
    projs = projs[:, ::-1, :]  # TIGRE 翻转约定

    if args.noise:
        projs = CTnoise.add(projs, Poisson=1e5, Gaussian=np.array([0, 10]))
        projs[projs < 0] = 0

    os.makedirs(os.path.join(out_dir, "proj_train"), exist_ok=True)
    train_meta = []
    for i in range(len(projs)):
        fname = f"proj_train_{i:04d}.npy"
        np.save(os.path.join(out_dir, "proj_train", fname), projs[i])
        train_meta.append({"file_path": f"proj_train/{fname}",
                           "angle": float(angles_rad[i])})
    print(f"伪投影完成: {time() - t0:.1f}s")

    # ---------- 2. 复制评估用数据（真实 GT 不变）----------
    shutil.copy(os.path.join(src_dir, "vol_gt.npy"), os.path.join(out_dir, "vol_gt.npy"))

    # 初始化点云直接复用控制组，仅改名
    src_init = [f for f in os.listdir(src_dir) if f.startswith("init_") and f.endswith(".npy")]
    if src_init:
        shutil.copy(os.path.join(src_dir, src_init[0]),
                    os.path.join(out_dir, f"init_{args.case}_{suffix}.npy"))

    # 测试投影直接复制（来自真实 GT，保证公平评估）
    os.makedirs(os.path.join(out_dir, "proj_test"), exist_ok=True)
    src_test = os.path.join(src_dir, "proj_test")
    if os.path.isdir(src_test):
        for f in os.listdir(src_test):
            shutil.copy(os.path.join(src_test, f), os.path.join(out_dir, "proj_test", f))
        # 从控制组 meta 读测试角度
        with open(os.path.join(src_dir, "meta_data.json"), encoding="utf-8") as f:
            test_meta = json.load(f)["proj_test"]
    else:
        test_meta = []

    # ---------- 3. 写 meta_data.json ----------
    scanner_meta = {
        "mode": scanner["mode"], "DSD": scanner["DSD"], "DSO": scanner["DSO"],
        "nDetector": scanner["nDetector"], "sDetector": scanner["sDetector"],
        "nVoxel": scanner["nVoxel"], "sVoxel": scanner["sVoxel"],
        "offOrigin": scanner.get("offOrigin", [0, 0, 0]),
        "offDetector": scanner.get("offDetector", [0, 0]),
        "accuracy": scanner.get("accuracy", 0.5),
        "noise": args.noise,
        "totalAngle": 360,
        "startAngle": scanner.get("startAngle", 0.0),
    }
    meta = {
        "scanner": scanner_meta,
        "radius": 1.0,
        "bbox": [[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]],
        "vol": "vol_gt.npy",
        "proj_train": train_meta,
        "proj_test": test_meta,
    }
    with open(os.path.join(out_dir, "meta_data.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"\n完成！输出: {out_dir}")
    print(f"  proj_train: {len(train_meta)} 张伪投影")
    print(f"  proj_test:  {len(test_meta)} 张真实测试投影")
    print(f"下一步: python kd3d_r2gaussian/train.py -s {out_dir} -m ../output/{args.case}_{suffix}")


if __name__ == "__main__":
    main()
