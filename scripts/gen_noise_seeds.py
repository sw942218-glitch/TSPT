"""
噪声抽样 ×3（评审 item 14）：用不同随机种子生成 3 组独立噪声实现。

TIGRE 的 CTnoise.add 使用固定种子（curand 默认），因此直接重跑不会产生不同噪声。
本脚本按 CTnoise.add 的已验证约定（见 CTnoise.py 源码）用 numpy 可设种子重实现：

    I  = Poisson * exp(-p / max p)          # 线积分 → 探测器强度（Poisson=1e5 光子数）
    I' = Poisson(I) + N(0, 10)              # 泊松散粒噪声 + 高斯电子噪声（强度域）
    p' = -log(I' / Poisson) * max p         # 强度 → 线积分

与 gen_gt_proj.py 的区别仅在于噪声源：用 numpy RNG（可设种子）替代 TIGRE 固定种子 RNG。
其余（几何、角度、翻转、复制评估数据、meta）完全一致。

输出：data/{case}_25v_ns{seed}（GT 源 × 25 视角，3 个种子）。

Usage:
    python scripts/gen_noise_seeds.py --case s0014_L1 --seeds 1,2,3
"""
import os
import json
import shutil
import argparse
import numpy as np
import torch  # MUST import before tigre (CUDA DLL deps)
import tigre

from gen_pkd_data import get_tigre_geometry, DATA_DIR, CONFIG
import yaml


def add_noise_seeded(projections, seed, poisson=1e5, gauss_sigma=10.0):
    """按 TIGRE CTnoise.add 约定，用给定种子添加泊松+高斯噪声（强度域）。"""
    rng = np.random.default_rng(seed)
    max_proj = np.max(projections)
    intensity = poisson * np.exp(-projections / max_proj)
    # 泊松散粒噪声（均值=intensity）+ 高斯电子噪声（mu=0, sigma=10）
    noisy = rng.poisson(intensity).astype(np.float32) + \
            rng.normal(0.0, gauss_sigma, intensity.shape).astype(np.float32)
    noisy = np.clip(noisy, 1e-6, None)  # 避免 log(0)
    out = -np.log(noisy / poisson) * max_proj
    return out.astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True, help="如 s0014_L1（不带 _25v 后缀）")
    parser.add_argument("--seeds", default="1,2,3", help="逗号分隔的随机种子")
    parser.add_argument("--n_views", type=int, default=25)
    args = parser.parse_args()

    with open(CONFIG, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    scanner = config["scanner"]

    src_dir = os.path.join(DATA_DIR, f"{args.case}_25v")   # 复用其 vol_gt/init/proj_test
    gt_path = os.path.join(DATA_DIR, args.case, "vol_gt.npy")
    if not os.path.exists(gt_path):
        raise FileNotFoundError(f"未找到 {gt_path}")
    if not os.path.isdir(src_dir):
        raise FileNotFoundError(f"未找到源目录 {src_dir}（先跑 gen_views.py --case {args.case}）")

    gt = np.load(gt_path).astype(np.float32)
    gt = np.clip(gt, 0, 1)
    vol_tigre = np.transpose(gt, (2, 1, 0)).copy()

    geo = get_tigre_geometry(scanner)
    angles_rad = np.linspace(0.0, 2.0 * np.pi, args.n_views, endpoint=False)

    # 无噪声前向投影（一次，供三个种子共享）
    projs_noiseless = tigre.Ax(vol_tigre, geo, angles_rad)
    projs_noiseless = projs_noiseless[:, ::-1, :]

    for seed in [int(s) for s in args.seeds.split(",")]:
        out_dir = os.path.join(DATA_DIR, f"{args.case}_25v_ns{seed}")
        os.makedirs(os.path.join(out_dir, "proj_train"), exist_ok=True)

        projs = add_noise_seeded(projs_noiseless, seed=seed)
        projs[projs < 0] = 0

        train_meta = []
        for i in range(len(projs)):
            fname = f"proj_train_{i:04d}.npy"
            np.save(os.path.join(out_dir, "proj_train", fname), projs[i])
            train_meta.append({"file_path": f"proj_train/{fname}", "angle": float(angles_rad[i])})

        # 复制评估数据（与 gen_gt_proj.py 一致）
        shutil.copy(os.path.join(src_dir, "vol_gt.npy"), os.path.join(out_dir, "vol_gt.npy"))
        src_init = [f for f in os.listdir(src_dir) if f.startswith("init_") and f.endswith(".npy")]
        if src_init:
            shutil.copy(os.path.join(src_dir, src_init[0]),
                        os.path.join(out_dir, f"init_{os.path.basename(out_dir)}.npy"))
        os.makedirs(os.path.join(out_dir, "proj_test"), exist_ok=True)
        if os.path.isdir(os.path.join(src_dir, "proj_test")):
            for f in os.listdir(os.path.join(src_dir, "proj_test")):
                shutil.copy(os.path.join(src_dir, "proj_test", f),
                            os.path.join(out_dir, "proj_test", f))
            with open(os.path.join(src_dir, "meta_data.json"), encoding="utf-8") as f:
                test_meta = json.load(f)["proj_test"]
        else:
            test_meta = []

        scanner_meta = {
            "mode": scanner["mode"], "DSD": scanner["DSD"], "DSO": scanner["DSO"],
            "nDetector": scanner["nDetector"], "sDetector": scanner["sDetector"],
            "nVoxel": scanner["nVoxel"], "sVoxel": scanner["sVoxel"],
            "offOrigin": scanner.get("offOrigin", [0, 0, 0]),
            "offDetector": scanner.get("offDetector", [0, 0]),
            "accuracy": scanner.get("accuracy", 0.5),
            "noise": True, "totalAngle": 360,
            "startAngle": scanner.get("startAngle", 0.0),
            "noise_seed": seed,
        }
        meta = {"scanner": scanner_meta, "radius": 1.0,
                "bbox": [[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]],
                "vol": "vol_gt.npy", "proj_train": train_meta, "proj_test": test_meta}
        with open(os.path.join(out_dir, "meta_data.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        print(f"完成 seed={seed}: {len(train_meta)} 张带噪投影 -> {out_dir}")

    print("全部种子完成")


if __name__ == "__main__":
    main()
