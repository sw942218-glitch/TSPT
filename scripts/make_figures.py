"""
论文图表生成（①）。

用法：
    python scripts/make_figures.py --case s0022_L1        # 定性切片图 + 收敛曲线
    python scripts/make_figures.py --quant                # 定量图（方法阶梯 + 逐椎骨对比）
    python scripts/make_figures.py --case s0022_L1 --quant

输出到 output/figs/ 目录：
    fig_qual_{case}.png        5 方法(FDK/baseline/PKD/teacher/GT) × 3 方向切片
    fig_convergence_{case}.png PSNR vs 迭代（baseline vs PKD）
    fig_method_ladder.png      方法阶梯柱状图（含误差棒）
    fig_per_vertebra.png       逐椎骨 baseline vs PKD 分组柱状图
"""
import os
import re
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTPUT_BASE = os.path.join(PROJ_ROOT, "output")
DATA_BASE = os.path.join(PROJ_ROOT, "spine_ct_recon", "data")
FIG_DIR = os.path.join(OUTPUT_BASE, "figs")


def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    return 10 * np.log10(1.0 / mse) if mse > 0 else float("inf")


def find_vol_pred(case, mode):
    """定位 3DGS 重建体积。mode = '25v'（baseline）或 '25v_pkd'（PKD）。"""
    name = f"{case}_{mode}"
    for prefix in ("exp", "pilot"):
        p = os.path.join(OUTPUT_BASE, f"{prefix}_{name}",
                         "point_cloud", "iteration_30000", "vol_pred.npy")
        if os.path.exists(p):
            return p
    return None


def load_volume(case, method):
    """method: fdk / baseline / pkd / teacher / gt -> (vol, psnr_vs_gt)。"""
    gt_path = os.path.join(DATA_BASE, case, "vol_gt.npy")
    gt = np.load(gt_path) if os.path.exists(gt_path) else None

    if method == "gt":
        return gt, None
    if method == "fdk":
        p = os.path.join(DATA_BASE, case, "fbp_25v.npy")
    elif method == "teacher":
        p = os.path.join(DATA_BASE, f"{case}_25v", "teacher_vol.npy")
    elif method == "baseline":
        p = find_vol_pred(case, "25v")
    elif method == "pkd":
        p = find_vol_pred(case, "25v_pkd")
    else:
        raise ValueError(method)
    if p is None or not os.path.exists(p):
        return None, None
    vol = np.load(p)
    return vol, (psnr(vol, gt) if gt is not None else None)


def make_qual(case):
    methods = ["fdk", "baseline", "pkd", "teacher", "gt"]
    labels = ["FDK", "baseline", "PKD", "Teacher", "GT"]
    vols, psnrs = [], []
    for m in methods:
        v, p = load_volume(case, m)
        vols.append(v)
        psnrs.append(p)

    if any(v is None for v in vols):
        print(f"[WARN] {case}: 部分体积缺失，跳过定性图")
        return

    # 取中心切片
    D, H, W = vols[0].shape
    z, y, x = D // 2, H // 2, W // 2

    fig, axes = plt.subplots(3, 5, figsize=(15, 9))
    orients = [("Axial (z)", lambda v: v[z]), ("Coronal (y)", lambda v: v[:, y]),
               ("Sagittal (x)", lambda v: v[:, :, x])]
    for i, (oname, slicer) in enumerate(orients):
        for j, v in enumerate(vols):
            ax = axes[i][j]
            ax.imshow(slicer(v).T, cmap="gray", vmin=0, vmax=1, origin="lower")
            ax.axis("off")
            if i == 0:
                t = labels[j]
                if psnrs[j] is not None and j < 4:
                    t += f"\n{psnrs[j]:.1f} dB"
                ax.set_title(t, fontsize=11)
        axes[i][0].set_ylabel(oname, fontsize=12)

    plt.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, f"fig_qual_{case}.png")
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"已保存 {out}")


def make_convergence(case):
    curves = {}
    for mode in ("25v", "25v_pkd"):
        for prefix in ("exp", "pilot"):
            log = os.path.join(OUTPUT_BASE, f"{prefix}_{case}_{mode}.log")
            if not os.path.exists(log):
                continue
            its, ps = [], []
            with open(log, encoding="utf-8", errors="ignore") as f:
                for line in f:
                    m = re.search(r"ITER (\d+)\] Evaluating: psnr3d ([\d.]+)", line)
                    if m:
                        its.append(int(m.group(1)))
                        ps.append(float(m.group(2)))
            curves[mode] = (its, ps)
            break
    if "25v" not in curves or "25v_pkd" not in curves:
        print(f"[WARN] {case}: 缺收敛日志")
        return

    plt.figure(figsize=(6, 4.5))
    plt.plot(curves["25v"][0], curves["25v"][1], "o-", label="baseline (25 views)", color="#4C72B0")
    plt.plot(curves["25v_pkd"][0], curves["25v_pkd"][1], "s-", label="PKD (360 pseudo)", color="#C44E52")
    plt.xlabel("Iteration")
    plt.ylabel("3D PSNR (dB)")
    plt.title(f"Convergence — {case}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, f"fig_convergence_{case}.png")
    plt.savefig(out, dpi=200)
    plt.close()
    print(f"已保存 {out}")


def make_quant():
    fr_path = os.path.join(OUTPUT_BASE, "final_results.json")
    if not os.path.exists(fr_path):
        print("[ERR] 先运行 collect_results.py 生成 final_results.json")
        return
    with open(fr_path, encoding="utf-8") as f:
        fr = json.load(f)
    per_case = fr["per_case"]
    s = fr["summary"]

    # 图1：方法阶梯
    methods = ["fdk", "baseline", "pkd"]
    names = ["FDK", "3DGS\nbaseline", "3DGS\n+ PKD"]
    means = [s["fdk_mean"], s["baseline_mean"], s["pkd_mean"]]
    stds = [0, s["baseline_std"], s["pkd_std"]]
    # 教师上界单独画一条虚线
    teacher = s.get("teacher_mean")

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    colors = ["#8C8C8C", "#4C72B0", "#C44E52"]
    bars = ax.bar(names, means, yerr=stds, capsize=5, color=colors, width=0.6)
    for b, m in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, m + 0.3, f"{m:.2f}", ha="center", fontsize=11)
    if teacher:
        ax.axhline(teacher, ls="--", color="green", lw=1.5, label=f"Teacher U-Net ({teacher:.2f})")
        ax.legend()
    ax.set_ylabel("3D PSNR (dB)")
    ax.set_ylim(0, max(means + [teacher or 0]) + 3)
    ax.set_title("Sparse-view CT reconstruction (25 views)")
    plt.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    out1 = os.path.join(FIG_DIR, "fig_method_ladder.png")
    plt.savefig(out1, dpi=200)
    plt.close()
    print(f"已保存 {out1}")

    # 图2：逐椎骨 baseline vs PKD
    cases = sorted(per_case.keys())
    b = [per_case[c].get("baseline") or 0 for c in cases]
    p = [per_case[c].get("pkd") or 0 for c in cases]
    x = np.arange(len(cases))
    w = 0.38
    fig, ax = plt.subplots(figsize=(max(8, len(cases) * 0.5), 4.5))
    ax.bar(x - w / 2, b, w, label="baseline", color="#4C72B0")
    ax.bar(x + w / 2, p, w, label="PKD", color="#C44E52")
    ax.set_ylabel("3D PSNR (dB)")
    ax.set_xticks(x)
    ax.set_xticklabels(cases, rotation=60, ha="right", fontsize=8)
    ax.legend()
    ax.set_title("Per-vertebra: baseline vs PKD")
    plt.tight_layout()
    out2 = os.path.join(FIG_DIR, "fig_per_vertebra.png")
    plt.savefig(out2, dpi=200)
    plt.close()
    print(f"已保存 {out2}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default=None, help="定性图/收敛曲线用的椎骨")
    parser.add_argument("--quant", action="store_true", help="生成定量图")
    args = parser.parse_args()

    if args.case:
        make_qual(args.case)
        make_convergence(args.case)
    if args.quant:
        make_quant()
    if not args.case and not args.quant:
        print("请指定 --case 或 --quant")


if __name__ == "__main__":
    main()
