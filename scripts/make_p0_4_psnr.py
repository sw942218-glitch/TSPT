"""P0-4 预算测试的 PSNR 收集：读 60k 训练的 vol_pred，算 vs vol_gt 的 PSNR/SSIM。
与 make_asdpocs_ssim.py 同口径（PSNR MAX=1；SSIM 11x11 高斯窗 3 轴平均）。
用法：python scripts/make_p0_4_psnr.py
"""
import os
import json
import numpy as np
from scipy.ndimage import convolve

PKD = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(PKD, "spine_ct_recon", "data")
OUT = os.path.join(PKD, "output")

SUBSET = ["s0014", "s0022", "s0024", "s0028"]
LEVELS = ["L1", "L2", "L3", "L4", "L5"]


def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    return 10 * np.log10(1.0 / mse) if mse > 0 else float("inf")


def ssim3d(a, b):
    ax = np.arange(11) - 5
    g = np.exp(-0.5 * (ax / 1.5) ** 2)
    g /= g.sum()
    w = np.outer(g, g)
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    axis_means = []
    for axis in (0, 1, 2):
        vals = []
        for i in range(a.shape[axis]):
            if axis == 0:
                s1, s2 = a[i], b[i]
            elif axis == 1:
                s1, s2 = a[:, i, :], b[:, i, :]
            else:
                s1, s2 = a[:, :, i], b[:, :, i]
            if s1.max() <= 0:
                continue
            mu1 = convolve(s1, w, mode="constant", cval=0.0)
            mu2 = convolve(s2, w, mode="constant", cval=0.0)
            sg1 = convolve(s1 * s1, w, mode="constant", cval=0.0) - mu1 * mu1
            sg2 = convolve(s2 * s2, w, mode="constant", cval=0.0) - mu2 * mu2
            sg12 = convolve(s1 * s2, w, mode="constant", cval=0.0) - mu1 * mu2
            m = ((2 * mu1 * mu2 + C1) * (2 * sg12 + C2)) / \
                ((mu1 * mu1 + mu2 * mu2 + C1) * (sg1 + sg2 + C2))
            vals.append(float(m.mean()))
        axis_means.append(float(np.mean(vals)) if vals else 0.0)
    return float(np.mean(axis_means))


rows = {}
missing = []
for s in SUBSET:
    for l in LEVELS:
        c = f"{s}_{l}"
        gt_path = os.path.join(DATA, c, "vol_gt.npy")
        vp = os.path.join(OUT, f"p0_4_budget60k_{c}", "point_cloud",
                          "iteration_60000", "vol_pred.npy")
        if not (os.path.exists(gt_path) and os.path.exists(vp)):
            missing.append(c)
            continue
        gt = np.load(gt_path).astype(np.float32)
        pred = np.load(vp).astype(np.float32)
        rows[c] = {"psnr": psnr(gt, pred), "ssim": ssim3d(gt, pred)}

n = len(rows)
print(f"已完成 {n}/20 椎体  缺失: {missing if missing else '无'}")
if rows:
    p = np.array([rows[c]["psnr"] for c in sorted(rows)])
    s = np.array([rows[c]["ssim"] for c in sorted(rows)])
    print(f"60k 预算测试 (n={n}):")
    print(f"  PSNR  mean={p.mean():.2f}  SD={p.std(ddof=1):.2f}")
    print(f"  SSIM  mean={s.mean():.4f}  SD={s.std(ddof=1):.4f}")
    # 对比：教师 37.30 (n=54)，30k TSPT 33.75 (n=54)
    print(f"  对照：30k TSPT = 33.75 (n=54)；教师 = 37.30 (n=54)")
    with open(os.path.join(OUT, "p0_4_budget60k_results.json"), "w", encoding="utf-8") as f:
        json.dump({"niter": 60000, "results": {k: {"psnr": v["psnr"], "ssim": v["ssim"]}
                                               for k, v in sorted(rows.items())}}, f, indent=2)
    print("已写入 p0_4_budget60k_results.json")
else:
    print("无已完成结果（训练可能尚未跑完）")
