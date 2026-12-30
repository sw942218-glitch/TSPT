"""
伪投影数消融图（④）：PKD PSNR 随伪投影数（90/180/360/720）的饱和曲线。

数据来源：
    output/pkd_views_ablation.json  （90/180/720 伪投影 PKD）
    output/final_results.json       （360 伪投影 PKD = 主结果；baseline 作参考线）

输出 output/figs/fig_pkd_views_ablation.png

Usage:
    python scripts/make_pkd_views_fig.py
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTPUT_BASE = os.path.join(PROJ_ROOT, "output")
FIG_DIR = os.path.join(OUTPUT_BASE, "figs")


def parse_name(name):
    """'s0014_L1_25v_pkd_90' -> (case, n_views)。"""
    # 去掉 '_25v_pkd_' 之前是 case，之后是伪投影数
    case = name.split("_25v_pkd_")[0]
    n = int(name.rsplit("_", 1)[1])
    return case, n


def main():
    summary_path = os.path.join(OUTPUT_BASE, "pkd_views_ablation_20v_summary.json")
    if not os.path.exists(summary_path):
        print("[ERR] 缺少 pkd_views_ablation_20v_summary.json")
        return
    with open(summary_path, encoding="utf-8") as f:
        summary = json.load(f)["summary"]

    n_views = [90, 180, 360, 720]
    means = [summary[str(n)]["mean"] for n in n_views]
    stds = [summary[str(n)]["std"] for n in n_views]

    # baseline (n=20) 参考线
    base_mean = 31.70
    fr_path = os.path.join(OUTPUT_BASE, "final_results.json")
    if os.path.exists(fr_path):
        with open(fr_path, encoding="utf-8") as f:
            per_case = json.load(f)["per_case"]
        base_vals = [per_case[c]["baseline"] for c in per_case if "baseline" in per_case[c]]
        base_mean = np.mean(base_vals) if base_vals else 31.70

    fig, ax = plt.subplots(figsize=(6, 4.5))
    x = np.arange(len(n_views))
    ax.axhline(base_mean, ls="--", color="#4C72B0", lw=1.5,
               label=f"baseline (no pseudo, {base_mean:.2f})")
    ax.errorbar(x, means, yerr=stds, marker="s", ls="-", color="#C44E52",
                capsize=4, label="TSPT", lw=1.8)

    # 标注相邻档增益（体现饱和）
    for i in range(len(n_views) - 1):
        d = round(means[i + 1], 2) - round(means[i], 2)
        ax.annotate(f"+{d:.2f}", ((x[i] + x[i + 1]) / 2,
                                  (means[i] + means[i + 1]) / 2 + 0.05),
                    ha="center", fontsize=8, color="#555555")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}" for n in n_views])
    ax.set_xlabel("Number of pseudo-projections")
    ax.set_ylabel("3D PSNR (dB)")
    ax.set_title("Pseudo-projection count ablation (n=20 vertebrae)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, ls="--")
    plt.tight_layout()

    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, "fig_pkd_views_ablation.png")
    plt.savefig(out, dpi=200)
    plt.close()
    print(f"已保存 {out}")
    print(f"  baseline 参考线: {base_mean:.2f} dB")
    for n, m, s in zip(n_views, means, stds):
        print(f"  {n:>4} 伪投影: PKD {m:.2f}±{s:.2f} dB")


if __name__ == "__main__":
    main()
