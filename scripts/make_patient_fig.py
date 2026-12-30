"""患者级 baseline vs TSPT 对比图（Fig S2）。
色盲可读：TSPT 用 hatch；标注椎体数 != 5 的患者（s0062=3, s0088=1）。"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTPUT_BASE = os.path.join(PROJ_ROOT, "output")
FIG_DIR = os.path.join(OUTPUT_BASE, "figs")


def main():
    with open(os.path.join(OUTPUT_BASE, "patient_stats.json"), encoding="utf-8") as f:
        d = json.load(f)
    per_patient = d["per_patient"]
    pats = sorted(per_patient.keys())
    baseline = [per_patient[p]["baseline_psnr"] for p in pats]
    tsp = [per_patient[p]["pkd_psnr"] for p in pats]
    n_vert = [per_patient[p]["n_vertebrae"] for p in pats]

    x = np.arange(len(pats))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.bar(x - w / 2, baseline, w, label="baseline", color="#4C72B0")
    ax.bar(x + w / 2, tsp, w, label="TSPT", color="#C44E52", hatch="//")

    for i, p in enumerate(pats):
        if n_vert[i] != 5:
            ax.annotate(f"n={n_vert[i]}", (x[i], max(baseline[i], tsp[i]) + 0.15),
                        ha="center", fontsize=8, color="#333333")

    ax.set_xticks(x)
    ax.set_xticklabels(pats, fontsize=8)
    ax.set_xlabel("Patient")
    ax.set_ylabel("3D PSNR (dB)")
    ax.set_title("Patient-level comparison: baseline vs TSPT")
    ax.set_ylim(28, 37)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3, ls="--")
    plt.tight_layout()

    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, "fig_patient_level.png")
    plt.savefig(out, dpi=200)
    plt.close()
    print(f"已保存 {out}")
    for p, b, t, n in zip(pats, baseline, tsp, n_vert):
        print(f"  {p}: baseline {b:.2f}, TSPT {t:.2f}, n={n}")


if __name__ == "__main__":
    main()
