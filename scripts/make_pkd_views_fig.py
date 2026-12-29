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
    pv_path = os.path.join(OUTPUT_BASE, "pkd_views_ablation.json")
    if not os.path.exists(pv_path):
        print("[ERR] 先运行 run_exp.py 生成 pkd_views_ablation.json")
        return
    with open(pv_path, encoding="utf-8") as f:
        pv = json.load(f).get("results", {})

    fr_path = os.path.join(OUTPUT_BASE, "final_results.json")
    if not os.path.exists(fr_path):
        print("[ERR] 先运行 collect_results.py 生成 final_results.json")
        return
    with open(fr_path, encoding="utf-8") as f:
        per_case = json.load(f)["per_case"]

    # 汇总：case -> {n_views: psnr}
    data = {}
    for name, v in pv.items():
        ps = v.get("psnr")
        if ps is None:
            continue
        case, n = parse_name(name)
        data.setdefault(case, {})[n] = ps

    # 360 来自主结果；baseline 也取同批 case
    cases = sorted(data.keys())
    for case in cases:
        if case in per_case:
            if per_case[case].get("pkd") is not None:
                data[case][360] = per_case[case]["pkd"]
            if per_case[case].get("baseline") is not None:
                data[case]["baseline"] = per_case[case]["baseline"]

    n_views = [90, 180, 360, 720]
    means, stds = [], []
    for n in n_views:
        vals = [data[c][n] for c in cases if n in data[c]]
        means.append(np.mean(vals) if vals else np.nan)
        stds.append(np.std(vals) if len(vals) > 1 else 0.0)

    base_vals = [data[c]["baseline"] for c in cases if "baseline" in data[c]]
    base_mean = np.mean(base_vals) if base_vals else np.nan

    fig, ax = plt.subplots(figsize=(6, 4.5))
    x = np.arange(len(n_views))
    ax.axhline(base_mean, ls="--", color="#4C72B0", lw=1.5,
               label=f"baseline (no pseudo, {base_mean:.2f})")
    ax.errorbar(x, means, yerr=stds, marker="s", ls="-", color="#C44E52",
                capsize=4, label="3DGS + PKD", lw=1.8)

    # 标注相邻档增益（体现饱和）
    for i in range(len(n_views) - 1):
        d = means[i + 1] - means[i]
        ax.annotate(f"+{d:.2f}", ((x[i] + x[i + 1]) / 2,
                                  (means[i] + means[i + 1]) / 2 + 0.05),
                    ha="center", fontsize=8, color="#555555")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}" for n in n_views])
    ax.set_xlabel("Number of pseudo-projections")
    ax.set_ylabel("3D PSNR (dB)")
    ax.set_title(f"Pseudo-projection count ablation (n={len(cases)} vertebrae)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, ls="--")
    plt.tight_layout()

    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, "fig_pkd_views_ablation.png")
    plt.savefig(out, dpi=200)
    plt.close()
    print(f"已保存 {out}")
    print(f"  覆盖 {len(cases)} 椎骨: {', '.join(cases)}")
    print(f"  baseline 参考线: {base_mean:.2f} dB")
    for n, m, s in zip(n_views, means, stds):
        print(f"  {n:>4} 伪投影: PKD {m:.2f}±{s:.2f} dB")


if __name__ == "__main__":
    main()
