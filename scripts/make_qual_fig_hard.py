"""
硬病例定性图（s0106_L5，全集唯一负增益椎骨）：GT / FDK / baseline / TSPT / teacher。
回应评审"定性图只挑了最好病例"的意见 —— 并列展示最难病例的切片与误差。

用法：
    python scripts/make_qual_fig_hard.py --case s0106_L5
输出到 D:/CT/PKD/output/figs/：
    fig_hard_slices_{case}.png
    fig_hard_error_{case}.png
"""
import os
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PKD = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTPUT_BASE = os.path.join(PKD, "output")
DATA_BASE = os.path.join(PKD, "spine_ct_recon", "data")
FIG_DIR = os.path.join(OUTPUT_BASE, "figs")

METHODS = ["gt", "fdk", "baseline", "tspT", "teacher"]
LABELS = ["GT", "FDK", "baseline", "TSPT", "teacher"]
ORIENT = ["axial", "coronal", "sagittal"]


def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    return 10 * np.log10(1.0 / mse) if mse > 0 else float("inf")


def ssim3d(a, b):
    """与论文口径一致：2D 逐切片 SSIM（高斯窗 11x11、sigma=1.5、C1=0.01^2、C2=0.03^2），
    沿 3 轴平均，跳过 GT 空切片。"""
    from scipy.ndimage import convolve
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


def find_vol_pred(case, mode):
    for prefix in ("exp", "pilot"):
        p = os.path.join(OUTPUT_BASE, f"{prefix}_{case}_{mode}",
                         "point_cloud", "iteration_30000", "vol_pred.npy")
        if os.path.exists(p):
            return p
    return None


def load_method(case, method):
    gt = np.load(os.path.join(DATA_BASE, case, "vol_gt.npy"))
    if method == "gt":
        return gt
    if method == "fdk":
        p = os.path.join(DATA_BASE, case, "fbp_25v.npy")
    elif method == "teacher":
        p = os.path.join(DATA_BASE, f"{case}_25v", "teacher_vol.npy")
    elif method == "baseline":
        p = find_vol_pred(case, "25v")
    elif method == "tspT":
        p = find_vol_pred(case, "25v_pkd")
    else:
        raise ValueError(method)
    if p is None or not os.path.exists(p):
        return None
    return np.load(p)


def slice_of(vol, orient, zc, yc, xc):
    if orient == "axial":
        return vol[zc]
    if orient == "coronal":
        return vol[:, yc]
    return vol[:, :, xc]


def centers(gt):
    idx = np.where(gt > 0.5)
    zc, yc, xc = (int(np.mean(i)) for i in idx)
    return (min(max(zc, 0), gt.shape[0] - 1),
            min(max(yc, 0), gt.shape[1] - 1),
            min(max(xc, 0), gt.shape[2] - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="s0106_L5")
    args = ap.parse_args()
    case = args.case

    gt = load_method(case, "gt")
    vols, psnrs = [], []
    for m in METHODS:
        v = load_method(case, m)
        if v is None:
            print(f"[WARN] {case}: {m} 缺失，跳过整个图")
            return
        vols.append(v)
        psnrs.append(psnr(v, gt) if m != "gt" else None)

    zc, yc, xc = centers(gt)

    # ---- 切片图 ----
    fig, axes = plt.subplots(3, len(METHODS), figsize=(12, 6))
    for i, orient in enumerate(ORIENT):
        for j, (v, lbl, p) in enumerate(zip(vols, LABELS, psnrs)):
            ax = axes[i][j]
            ax.imshow(slice_of(v, orient, zc, yc, xc).T, cmap="gray",
                      vmin=0, vmax=1, origin="lower")
            ax.axis("off")
            if i == 0:
                ax.set_title(f"{lbl}\n{p:.1f} dB" if p is not None else lbl, fontsize=10)
        axes[i][0].set_ylabel(orient, fontsize=11)
    fig.suptitle(f"Hard case — {case}", y=0.99, fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    os.makedirs(FIG_DIR, exist_ok=True)
    out1 = os.path.join(FIG_DIR, f"fig_hard_slices_{case}.png")
    plt.savefig(out1, dpi=200, bbox_inches="tight")
    plt.close()

    # ---- 误差图（log 色标）----
    err_methods = METHODS[1:]
    err_vols = vols[1:]
    errs = [np.abs(v - gt) for v in err_vols]
    floor, ceil = 1e-5, 0.25
    log_errs = [np.log10(np.clip(e, floor, ceil)) for e in errs]
    vmin, vmax = np.log10(floor), np.log10(ceil)

    fig, axes = plt.subplots(3, len(err_methods), figsize=(12, 6))
    for i, orient in enumerate(ORIENT):
        for j, le in enumerate(log_errs):
            ax = axes[i][j]
            im = ax.imshow(slice_of(le, orient, zc, yc, xc).T, cmap="inferno",
                           vmin=vmin, vmax=vmax, origin="lower")
            ax.axis("off")
            if i == 0:
                ax.set_title(LABELS[j + 1], fontsize=10)
        axes[i][0].set_ylabel(f"|err| {orient}", fontsize=11)
    fig.colorbar(im, ax=axes.ravel().tolist(),
                 ticks=np.log10([1e-5, 1e-4, 1e-3, 1e-2, 1e-1]),
                 label=r"|error| (log$_{10}$)", fraction=0.046, pad=0.02)
    fig.suptitle(f"Hard case error — {case}", y=0.99, fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out2 = os.path.join(FIG_DIR, f"fig_hard_error_{case}.png")
    plt.savefig(out2, dpi=200, bbox_inches="tight")
    plt.close()

    # ---- caption 用指标 ----
    print(f"[metrics] {case}")
    for lbl, v in zip(LABELS, vols):
        if lbl == "GT":
            continue
        print(f"  {lbl:9s}  PSNR={psnr(v, gt):6.2f} dB   SSIM={ssim3d(gt, v):.4f}   "
              f"RMSE={np.sqrt(np.mean((v - gt) ** 2)):.4f}")

    print(f"已保存 {out1}")
    print(f"已保存 {out2}")


if __name__ == "__main__":
    main()
