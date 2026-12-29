"""
为每个椎骨生成 25 视角的 ASD-POCS 重建（经典稀疏角迭代重建），作为下限参照。

TIGRE 的 asd_pocs 是 Sidky-Kao-Pan 稀疏角 CT 经典方法（TV 正则 + POCS）。
几何 + 噪声 + 归一化与 make_fbp.py / gen_views.py 完全一致，
PSNR 口径与 collect_results.py 的 vol_psnr 一致（pixel_max=1.0）。

输出：
    data/{case}/asdpocs_25v.npy      （256³, [0,1]，归一化重建体积）
    output/asdpocs_results.json       （每椎骨 PSNR，供补入论文对比）

Usage:
    python scripts/make_asdpocs.py --limit 5    # 冒烟测试（前 5 个椎骨）
    python scripts/make_asdpocs.py --cases s0014_L1 s0014_L2
    python scripts/make_asdpocs.py              # 全部含 vol_gt.npy 的椎骨
    python scripts/make_asdpocs.py --niter 50   # 调整迭代次数（默认 50）
"""
import os
import re
import json
import argparse
import numpy as np
# TIGRE 2.2.0 uses np.int / np.float / np.bool internally, removed in NumPy >= 1.24.
for _k, _v in {"int": int, "float": float, "bool": bool,
               "object": object, "str": str}.items():
    if not hasattr(np, _k):
        setattr(np, _k, _v)

import torch  # MUST import before tigre (CUDA DLL deps)
import tigre
import tigre.algorithms as algs
from tigre.utilities.geometry import Geometry
from tigre.utilities import CTnoise
import yaml
from tqdm import tqdm

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJ_ROOT, "data")
CONFIG = os.path.join(PROJ_ROOT, "configs", "default.yaml")
OUT_DIR = os.path.join(PROJ_ROOT, "..", "output")

N_VIEWS = 25
PAT = re.compile(r"^(s\d+)_(L\d+)$")


def get_geometry(scanner):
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


def vol_psnr(a, b):
    mse = np.mean((a - b) ** 2)
    return 10 * np.log10(1.0 / mse) if mse > 0 else float("inf")


def make_asdpocs(case_dir, geo, niter, alpha=0.002, tviter=20):
    gt = np.load(os.path.join(case_dir, "vol_gt.npy")).astype(np.float32)
    vol_t = np.transpose(gt, (2, 1, 0)).copy()

    angles = np.linspace(0, 360, N_VIEWS + 1)[:N_VIEWS]
    angles_rad = np.deg2rad(angles)
    projs = tigre.Ax(vol_t, geo, angles_rad)
    projs = projs[:, ::-1, :]
    projs = CTnoise.add(projs, Poisson=1e5, Gaussian=np.array([0, 10]))
    projs[projs < 0] = 0

    vol_asp = algs.asd_pocs(projs[:, ::-1, :], geo, angles_rad, niter=niter,
                            alpha=alpha, tviter=tviter)
    vol_asp = np.transpose(vol_asp, (2, 1, 0))  # 回到 (Z, Y, X)
    vol_asp = np.clip(vol_asp, 0, None)
    vol_asp = vol_asp / (vol_asp.max() + 1e-8)
    return gt, vol_asp.astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--niter", type=int, default=50, help="ASD-POCS 迭代次数")
    parser.add_argument("--alpha", type=float, default=0.002, help="TV 步长（默认 0.002，调低可减过度平滑）")
    parser.add_argument("--tviter", type=int, default=20, help="每次外迭代的 TV 子迭代数")
    parser.add_argument("--tag", type=str, default="", help="输出文件名后缀（如 n1000），避免覆盖默认结果并支持断点续跑")
    args = parser.parse_args()

    with open(CONFIG, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    geo = get_geometry(config["scanner"])

    if args.cases:
        cases = args.cases
    else:
        cases = sorted(d for d in os.listdir(DATA_DIR)
                       if PAT.match(d) and os.path.exists(os.path.join(DATA_DIR, d, "vol_gt.npy")))
    if args.limit > 0:
        cases = cases[:args.limit]

    results = {}
    for c in tqdm(cases, desc="ASD-POCS", ncols=90):
        case_dir = os.path.join(DATA_DIR, c)
        out_path = os.path.join(case_dir, f"asdpocs_{N_VIEWS}v_{args.tag}.npy" if args.tag else f"asdpocs_{N_VIEWS}v.npy")
        if os.path.exists(out_path) and not args.force:
            gt = np.load(os.path.join(case_dir, "vol_gt.npy")).astype(np.float32)
            asp = np.load(out_path).astype(np.float32)
        else:
            try:
                gt, asp = make_asdpocs(case_dir, geo, args.niter, args.alpha, args.tviter)
                np.save(out_path, asp)
            except Exception as e:
                tqdm.write(f"  [FAIL] {c}: {e}")
                continue
        results[c] = vol_psnr(gt, asp)

    os.makedirs(OUT_DIR, exist_ok=True)
    out_json = os.path.join(OUT_DIR, f"asdpocs_results_{args.tag}.json" if args.tag else "asdpocs_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"niter": args.niter, "n_views": N_VIEWS,
                   "results": {k: float(v) for k, v in results.items()}}, f, indent=2)

    if results:
        vals = list(results.values())
        print(f"\nASD-POCS ({N_VIEWS} 视角, niter={args.niter}): "
              f"{len(vals)} 椎骨, PSNR {np.mean(vals):.2f} +/- {np.std(vals):.2f} dB")
        print(f"结果已写入 {out_json}")
    else:
        print("无结果")


if __name__ == "__main__":
    main()
