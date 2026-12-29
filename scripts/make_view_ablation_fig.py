"""
视角数消融图（②）：baseline / PKD / 教师 三条折线随视角数（10/15/25）变化。

数据来源：
    output/view_ablation.json   （10/15 视角 baseline + PKD）
    output/final_results.json   （25 视角 baseline + PKD）
    data/{c}_{v}v/teacher_vol.npy vs vol_gt.npy（教师在各视角的 PSNR）

输出 output/figs/fig_view_ablation.png（带误差棒，n=3 椎骨）

Usage:
    python scripts/make_view_ablation_fig.py
"""
import os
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


def parse_name(name):
    """'s0014_L1_10v' / 's0014_L1_10v_pkd' -> (case, view, is_pkd)。"""
    is_pkd = name.endswith("_pkd")
    base = name[:-4] if is_pkd else name
    idx = base.rfind("_")
    case = base[:idx]
    view = int(base[idx + 1:-1])  # 去掉前导 '_' 和结尾 'v'
    return case, view, is_pkd


def teacher_psnr(case, view):
    """教师体积在该视角下的 PSNR（teacher_vol vs vol_gt）。"""
    t = os.path.join(DATA_BASE, f"{case}_{view}v", "teacher_vol.npy")
    g = os.path.join(DATA_BASE, case, "vol_gt.npy")
    if not (os.path.exists(t) and os.path.exists(g)):
        return None
    return psnr(np.load(t), np.load(g))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--views", default="10,15,25", help="要画的视角数（逗号分隔）")
    args = parser.parse_args()
    views = [int(v) for v in args.views.split(",")]

    # 1. 读 10/15 视角的 baseline + PKD
    va_path = os.path.join(OUTPUT_BASE, "view_ablation.json")
    if not os.path.exists(va_path):
        print("[ERR] 先运行 run_exp.py 生成 view_ablation.json")
        return
    with open(va_path, encoding="utf-8") as f:
        va = json.load(f).get("results", {})

    # 2. 读 25 视角的 baseline + PKD（final_results.json 的 per_case）
    fr_path = os.path.join(OUTPUT_BASE, "final_results.json")
    if not os.path.exists(fr_path):
        print("[ERR] 先运行 collect_results.py 生成 final_results.json")
        return
    with open(fr_path, encoding="utf-8") as f:
        per_case = json.load(f)["per_case"]

    # 3. 汇总：case -> {view: {'base':, 'pkd':, 'teacher':}}
    data = {}
    for name, v in va.items():
        ps = v.get("psnr")
        if ps is None:
            continue
        case, view, is_pkd = parse_name(name)
        d = data.setdefault(case, {})
        d.setdefault(view, {})["pkd" if is_pkd else "base"] = ps

    for case, v in per_case.items():
        if case not in data:
            continue
        if v.get("baseline") is not None:
            data[case].setdefault(25, {})["base"] = v["baseline"]
        if v.get("pkd") is not None:
            data[case].setdefault(25, {})["pkd"] = v["pkd"]

    # 只保留所有视角都有 baseline+PKD 的 case（保证曲线一致）
    cases = []
    for case, vd in data.items():
        if all(w in vd and "base" in vd[w] and "pkd" in vd[w] for w in views):
            cases.append(case)
    cases.sort()
    if not cases:
        print("[ERR] 没有在所有视角下都完整的 case")
        return

    # 4. 计算教师 PSNR
    for case in cases:
        for w in views:
            data[case][w]["teacher"] = teacher_psnr(case, w)

    # 5. 求均值±std
    def stat(key):
        mean, std = [], []
        for w in views:
            vals = [data[c][w][key] for c in cases if data[c][w].get(key) is not None]
            mean.append(np.mean(vals) if vals else np.nan)
            std.append(np.std(vals) if len(vals) > 1 else 0.0)
        return np.array(mean), np.array(std)

    base_m, base_s = stat("base")
    pkd_m, pkd_s = stat("pkd")
    tea_m, tea_s = stat("teacher")

    # 6. 画图
    fig, ax = plt.subplots(figsize=(6, 4.5))
    x = np.arange(len(views))
    ax.errorbar(x, tea_m, yerr=tea_s, marker="^", ls="--", color="green",
                capsize=4, label="Teacher U-Net", lw=1.5)
    ax.errorbar(x, pkd_m, yerr=pkd_s, marker="s", ls="-", color="#C44E52",
                capsize=4, label="3DGS + PKD", lw=1.8)
    ax.errorbar(x, base_m, yerr=base_s, marker="o", ls="-", color="#4C72B0",
                capsize=4, label="3DGS baseline", lw=1.8)

    # 标注 PKD 相对 baseline 的增益
    for i, w in enumerate(views):
        gain = pkd_m[i] - base_m[i]
        ax.annotate(f"+{gain:.2f}", (i, (pkd_m[i] + base_m[i]) / 2),
                    textcoords="offset points", xytext=(8, 0),
                    fontsize=8, color="#C44E52", va="center")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{w} views" for w in views])
    ax.set_xlabel("Number of views")
    ax.set_ylabel("3D PSNR (dB)")
    ax.set_title(f"View-count ablation (n={len(cases)} vertebrae)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, ls="--")
    plt.tight_layout()

    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, "fig_view_ablation.png")
    plt.savefig(out, dpi=200)
    plt.close()
    print(f"已保存 {out}")
    print(f"  覆盖 {len(cases)} 椎骨: {', '.join(cases)}")
    for i, w in enumerate(views):
        print(f"  {w:>2} views: baseline {base_m[i]:.2f}±{base_s[i]:.2f}  "
              f"PKD {pkd_m[i]:.2f}±{pkd_s[i]:.2f}  "
              f"教师 {tea_m[i]:.2f}±{tea_s[i]:.2f}  Δ={pkd_m[i]-base_m[i]:+.2f}")


if __name__ == "__main__":
    main()
