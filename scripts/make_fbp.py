"""
为每个椎骨生成 25 视角的 FBP(FDK) 重建体积，作为教师网络的输入。

在 data/{case}/ 下保存 fbp_25v.npy（256³, [0,1]），与 vol_gt.npy 同目录。
几何 + 噪声与 gen_views.py 完全一致（锥束、DSD=7、DSO=5、512² 探测器、泊松+高斯噪声），
保证教师网络看到的稀疏视角数据与 3DGS 学生基线一致。

Usage:
    python scripts/make_fbp.py                        # 处理全部含 vol_gt.npy 的椎骨
    python scripts/make_fbp.py --cases s0001_L1 s0004_L2
    python scripts/make_fbp.py --limit 5              # 只处理前 5 个（用于冒烟测试）
    python scripts/make_fbp.py --force                # 覆盖已存在的 fbp_25v.npy
"""
import os
import re
import argparse
import numpy as np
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

N_VIEWS = 25  # 稀疏视角数（与学生基线一致）
PAT = re.compile(r"^(s\d+)_(L\d+)$")  # 只匹配纯椎骨目录，排除 *_25v / *_pkd 等


def get_geometry(scanner):
    """搭建 TIGRE 锥束几何（与 gen_views.py / gen_pkd_data.py 一致）。"""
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


def make_fbp(case_dir, geo, out_path, n_views):
    vol = np.load(os.path.join(case_dir, "vol_gt.npy")).astype(np.float32)
    vol_t = np.transpose(vol, (2, 1, 0)).copy()  # TIGRE 期望 (X, Y, Z)

    angles = np.linspace(0, 360, n_views + 1)[:n_views]
    angles_rad = np.deg2rad(angles)

    projs = tigre.Ax(vol_t, geo, angles_rad)
    projs = projs[:, ::-1, :]
    projs = CTnoise.add(projs, Poisson=1e5, Gaussian=np.array([0, 10]))
    projs[projs < 0] = 0

    vol_fdk = algs.fdk(projs[:, ::-1, :], geo, angles_rad)
    vol_fdk = np.transpose(vol_fdk, (2, 1, 0))  # 回到 (Z, Y, X)
    vol_fdk = np.clip(vol_fdk, 0, None)
    vol_fdk = vol_fdk / (vol_fdk.max() + 1e-8)
    np.save(out_path, vol_fdk.astype(np.float32))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 个（0=全部）")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--views", type=int, default=25, help="视角数（视角消融用）")
    args = parser.parse_args()

    with open(CONFIG, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    geo = get_geometry(config["scanner"])

    if args.cases:
        cases = args.cases
    else:
        cases = sorted(d for d in os.listdir(DATA_DIR)
                       if PAT.match(d)
                       and os.path.exists(os.path.join(DATA_DIR, d, "vol_gt.npy")))
    if args.limit > 0:
        cases = cases[:args.limit]

    done = skip = fail = 0
    for c in tqdm(cases, desc="生成 FBP", ncols=90):
        case_dir = os.path.join(DATA_DIR, c)
        out_path = os.path.join(case_dir, f"fbp_{args.views}v.npy")
        if os.path.exists(out_path) and not args.force:
            skip += 1
            continue
        try:
            make_fbp(case_dir, geo, out_path, args.views)
            done += 1
        except Exception as e:
            fail += 1
            tqdm.write(f"  [FAIL] {c}: {e}")

    print(f"完成: 生成 {done}, 跳过(已存在) {skip}, 失败 {fail}")


if __name__ == "__main__":
    main()
