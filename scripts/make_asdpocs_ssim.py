"""给现有 ASD-POCS (niter=500) 体积补 SSIM + 中位数/IQR，口径与论文一致。
SSIM 与 make_qual_fig.py 的 ssim3d 相同（11x11 高斯窗, sigma=1.5, C1=0.01^2, C2=0.03^2, 沿 3 轴平均）。"""
import os
import argparse
import numpy as np
from scipy.ndimage import convolve

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(PROJ, "spine_ct_recon", "data")

SUBSET = ["s0014", "s0022", "s0024", "s0028"]
LEVELS = ["L1", "L2", "L3", "L4", "L5"]

ap = argparse.ArgumentParser()
ap.add_argument("--tag", type=str, default="", help="结果文件名后缀，如 n1000")
args = ap.parse_args()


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


rows = []
missing = []
for s in SUBSET:
    for l in LEVELS:
        case = f"{s}_{l}"
        gt_path = os.path.join(DATA, case, "vol_gt.npy")
        asp_path = os.path.join(DATA, case, f"asdpocs_25v_{args.tag}.npy" if args.tag else "asdpocs_25v.npy")
        if not (os.path.exists(gt_path) and os.path.exists(asp_path)):
            missing.append(case)
            continue
        gt = np.load(gt_path).astype(np.float32)
        asp = np.load(asp_path).astype(np.float32)
        rows.append((case, psnr(gt, asp), ssim3d(gt, asp)))

print(f"有效椎骨: {len(rows)}  缺失: {missing if missing else '无'}")
p = np.array([r[1] for r in rows])
s = np.array([r[2] for r in rows])
print(f"\nASD-POCS (niter=500, 25 视角, n={len(rows)}):")
print(f"  PSNR  mean={p.mean():.2f}  SD={p.std(ddof=1):.2f}  median={np.median(p):.2f}  "
      f"IQR=[{np.percentile(p,25):.2f}, {np.percentile(p,75):.2f}]")
print(f"  SSIM  mean={s.mean():.4f}  SD={s.std(ddof=1):.4f}  median={np.median(s):.4f}")
print("\n逐例:")
for case, pp, ss in sorted(rows):
    print(f"  {case:10s}  PSNR={pp:6.2f}  SSIM={ss:.4f}")
