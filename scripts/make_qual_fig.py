"""
P0-7 定性图：多平面切片 + |误差| 图 + 皮质骨/椎管放大（兑现 §3.4 的定性承诺）。

用法：
    python scripts/make_qual_fig.py --case s0022_L1

输出到 output/figs/：
    fig_qual_slices_{case}.png   GT + 6 方法 × 3 方向切片（灰阶，窗 [0,1]）
    fig_qual_error_{case}.png    6 方法 × 3 方向 |误差| 图 + 皮质骨/椎管放大 ROI

方法映射（对照表 tab:ablation-matrix 与评审 P0-7 六方法清单）：
    fdk       FDK 25 视角解析重建（fbp_25v.npy）
    baseline  3DGS，GT 源 × 25 视角（25v）
    clean25   3DGS，教师源 × 25 视角（25v_pkd_25，即 25-denoised）
    tspT      3DGS，教师源 × 360 视角（25v_pkd，即 TSPT）
    gt360     3DGS，GT 源 × 360 视角（25v_gt360，即 360-GT）
    teacher   2.5D U-Net 去噪体积（teacher_vol.npy）
    gt        真值体积（vol_gt.npy，仅作切片参照）
"""
import os
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTPUT_BASE = os.path.join(PROJ_ROOT, "output")
DATA_BASE = os.path.join(PROJ_ROOT, "spine_ct_recon", "data")
FIG_DIR = os.path.join(OUTPUT_BASE, "figs")

METHODS = ["gt", "fdk", "baseline", "clean25", "tspT", "gt360", "teacher"]
LABELS = ["GT", "FDK", "baseline", "25-denoised", "TSPT", "360-GT", "teacher"]
ERR_METHODS = ["fdk", "baseline", "clean25", "tspT", "gt360", "teacher"]
ERR_LABELS = ["FDK", "baseline", "25-denoised", "TSPT", "360-GT", "teacher"]
ORIENT = ["axial", "coronal", "sagittal"]


def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    return 10 * np.log10(1.0 / mse) if mse > 0 else float("inf")


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def ssim3d(a, b):
    """与论文口径一致：r2_gaussian.utils.image_utils.metric_vol 的 2D 逐切片 SSIM
    （高斯窗 11x11、sigma=1.5、C1=0.01^2、C2=0.03^2），沿 3 轴平均，跳过 GT 空切片。
    已用 final_results.json 的 s0022_L1 逐椎骨 SSIM 校验（diff < 0.0002）。"""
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


def paper_psnr(case, method):
    """Use the paper's PSNR (final_results.json / p0_ablation.json) so that the
    in-figure numbers match the caption and tables exactly."""
    fr = json.load(open(os.path.join(OUTPUT_BASE, "final_results.json"), encoding="utf-8"))["per_case"]
    p0 = json.load(open(os.path.join(OUTPUT_BASE, "p0_ablation.json"), encoding="utf-8"))["results"]
    if method == "fdk":
        return fr[case]["fdk"]
    if method == "baseline":
        return fr[case]["baseline"]
    if method == "clean25":
        return p0[case + "_25v_pkd_25"]["psnr"]
    if method == "tspT":
        return fr[case]["pkd"]
    if method == "gt360":
        return p0[case + "_25v_gt360"]["psnr"]
    if method == "teacher":
        return fr[case]["teacher"]
    return None


def load_method(case, method):
    gt_path = os.path.join(DATA_BASE, case, "vol_gt.npy")
    gt = np.load(gt_path)
    if method == "gt":
        return gt, None
    if method == "fdk":
        p = os.path.join(DATA_BASE, case, "fbp_25v.npy")
    elif method == "teacher":
        p = os.path.join(DATA_BASE, f"{case}_25v", "teacher_vol.npy")
    elif method == "baseline":
        p = find_vol_pred(case, "25v")
    elif method == "clean25":
        p = find_vol_pred(case, "25v_pkd_25")
    elif method == "tspT":
        p = find_vol_pred(case, "25v_pkd")
    elif method == "gt360":
        p = find_vol_pred(case, "25v_gt360")
    else:
        raise ValueError(method)
    if p is None or not os.path.exists(p):
        return None, None
    return np.load(p), paper_psnr(case, method)


def slice_of(vol, orient, zc, yc, xc):
    if orient == "axial":
        return vol[zc]
    if orient == "coronal":
        return vol[:, yc]
    return vol[:, :, xc]


def pick_slice_centers(gt):
    """用皮质骨（>0.5）3D 质心决定三个正交切面，保证切面穿过椎体。"""
    idx = np.where(gt > 0.5)
    zc, yc, xc = (int(np.mean(i)) for i in idx)
    return min(max(zc, 0), gt.shape[0] - 1), min(max(yc, 0), gt.shape[1] - 1), \
           min(max(xc, 0), gt.shape[2] - 1)


def roi_box(gt, zc, half=48):
    """在轴向切片上以皮质骨质心为中心的 ROI 框，裁剪到体积边界内。"""
    ys, xs = np.where(gt[zc] > 0.5)
    yc, xc = int(np.mean(ys)), int(np.mean(xs))
    y0, y1 = max(0, yc - half), min(gt.shape[1], yc + half)
    x0, x1 = max(0, xc - half), min(gt.shape[2], xc + half)
    return y0, y1, x0, x1


def make_slices(case):
    vols, psnrs = [], []
    for m in METHODS:
        v, p = load_method(case, m)
        vols.append(v)
        psnrs.append(p)
    if any(v is None for v in vols):
        print(f"[WARN] {case}: 部分体积缺失，跳过切片图")
        return None

    gt = vols[METHODS.index("gt")]
    zc, yc, xc = pick_slice_centers(gt)

    fig, axes = plt.subplots(3, len(METHODS), figsize=(14, 6.5))
    for i, orient in enumerate(ORIENT):
        for j, (v, label, p) in enumerate(zip(vols, LABELS, psnrs)):
            ax = axes[i][j]
            ax.imshow(slice_of(v, orient, zc, yc, xc).T, cmap="gray",
                      vmin=0, vmax=1, origin="lower")
            ax.axis("off")
            if i == 0:
                t = label
                if p is not None:
                    t += f"\n{p:.1f} dB"
                ax.set_title(t, fontsize=10)
        axes[i][0].set_ylabel(orient, fontsize=11)

    fig.suptitle(f"Multi-plane reconstruction — {case}", y=0.99, fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, f"fig_qual_slices_{case}.png")
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    return out


def make_error(case):
    vols, psnrs = [], []
    for m in ERR_METHODS:
        v, p = load_method(case, m)
        vols.append(v)
        psnrs.append(p)
    gt = load_method(case, "gt")[0]
    if any(v is None for v in vols) or gt is None:
        print(f"[WARN] {case}: 部分体积缺失，跳过误差图")
        return None

    zc, yc, xc = pick_slice_centers(gt)
    errs = [np.abs(v - gt) for v in vols]

    # ---- 统一对数色标 + 单条 colorbar：横向可直接对比亮度 ----
    # FDK 误差(0.02~0.2)与学习方法(1e-4~0.05)相差约 3 个量级，线性共享色标会让
    # 学习方法几乎全黑；取 log10 压缩后二者同框可比，截断到 [floor, ceil]。
    floor, ceil = 1e-5, 0.25
    log_errs = [np.log10(np.clip(e, floor, ceil)) for e in errs]
    vmin, vmax = np.log10(floor), np.log10(ceil)

    # 4 行 × 6 列 + 右缘 1 窄列放共享 colorbar
    fig = plt.figure(figsize=(13, 8.2))
    gs = GridSpec(4, 7, figure=fig, height_ratios=[1, 1, 1, 1.02],
                  hspace=0.42, wspace=0.06, width_ratios=[1] * 6 + [0.12])

    im0 = None
    row0_axes = []
    for i, orient in enumerate(ORIENT):
        for j, le in enumerate(log_errs):
            ax = fig.add_subplot(gs[i, j])
            im = ax.imshow(slice_of(le, orient, zc, yc, xc).T, cmap="inferno",
                           vmin=vmin, vmax=vmax, origin="lower")
            if im0 is None:
                im0 = im
            ax.axis("off")
            if i == 0:
                ax.set_title(ERR_LABELS[j], fontsize=10)
                row0_axes.append(ax)
            if j == 0:
                ax.set_ylabel(f"|err| {orient}", fontsize=11)

    # ---- ROI 定位：两个 ROI 都定义在同一 zc 切片上，与轴向误差图(row0)一致 ----
    # 皮质骨框：>0.5 密质壳质心为中心的方形框（覆盖椎体主体）
    bys, bxs = np.where(gt[zc] > 0.5)
    cy, cx = int(np.mean(bys)), int(np.mean(bxs))
    cort_half = 40
    cort_y0, cort_y1 = max(0, cy - cort_half), min(gt.shape[1], cy + cort_half)
    cort_x0, cort_x1 = max(0, cx - cort_half), min(gt.shape[2], cx + cort_half)

    # 椎管框：皮质骨框内最暗区(<0.3)质心为中心的小方框
    sub = gt[zc, cort_y0:cort_y1, cort_x0:cort_x1]
    dys, dxs = np.where(sub < 0.3)
    if len(dys) == 0:
        cy2, cx2 = (cort_y0 + cort_y1) // 2, (cort_x0 + cort_x1) // 2
    else:
        cy2, cx2 = cort_y0 + int(np.mean(dys)), cort_x0 + int(np.mean(dxs))
    can_half = 16
    can_y0, can_y1 = max(0, cy2 - can_half), min(gt.shape[1], cy2 + can_half)
    can_x0, can_x1 = max(0, cx2 - can_half), min(gt.shape[2], cx2 + can_half)

    # 在轴向误差图 6 列上画定位框：cortical=青，canal=绿（与底行标题同色呼应）
    for ax in row0_axes:
        ax.add_patch(Rectangle((cort_x0, cort_y0), cort_x1 - cort_x0, cort_y1 - cort_y0,
                               fill=False, ec="#00e5ff", lw=1.4))
        ax.add_patch(Rectangle((can_x0, can_y0), can_x1 - can_x0, can_y1 - can_y0,
                               fill=False, ec="#39ff14", lw=1.4))

    # ---- 底行 ROI 结构原图(灰度) ----
    roi_rows = [("cortical", "#00e5ff", (cort_y0, cort_y1, cort_x0, cort_x1)),
                ("canal", "#39ff14", (can_y0, can_y1, can_x0, can_x1))]
    col = 0
    for roi_name, color, (y0, y1, x0, x1) in roi_rows:
        for nm, m in [("GT", "gt"), ("FDK", "fdk"), ("TSPT", "tspT")]:
            v = gt if m == "gt" else load_method(case, m)[0]
            ax = fig.add_subplot(gs[3, col])
            ax.imshow(v[zc, y0:y1, x0:x1].T, cmap="gray", vmin=0, vmax=1,
                      origin="lower")
            ax.set_title(f"{roi_name}\n{nm}", fontsize=10, color=color)
            if col == 0:
                ax.set_ylabel("ROI\nstructure", fontsize=10)
            ax.axis("off")
            col += 1

    # ---- 单条共享 colorbar（log10 刻度，标注原始误差量级）----
    cax = fig.add_subplot(gs[0:3, 6])
    cb = fig.colorbar(im0, cax=cax)
    ticks = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    cb.set_ticks(np.log10(ticks))
    cb.set_ticklabels(["$10^{-5}$", "$10^{-4}$", "$10^{-3}$", "$10^{-2}$", "$10^{-1}$"])
    cb.set_label(r"|error|  (log$_{10}$)", fontsize=10)

    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, f"fig_qual_error_{case}.png")
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()

    # 打印 caption 用指标
    print(f"[metrics] {case}")
    for lbl, v in zip(ERR_LABELS, vols):
        print(f"  {lbl:9s}  PSNR={psnr(v, gt):6.2f} dB   SSIM={ssim3d(gt, v):.4f}   RMSE={rmse(v, gt):.4f}")

    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default="s0022_L1")
    args = parser.parse_args()

    o1 = make_slices(args.case)
    o2 = make_error(args.case)
    print(f"已保存 {o1}")
    print(f"已保存 {o2}")


if __name__ == "__main__":
    main()
