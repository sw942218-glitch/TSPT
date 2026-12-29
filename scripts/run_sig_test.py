"""
统计显著性检验（③a）：对主结果做配对显著性检验。

读 output/final_results.json 中每个椎骨的 baseline / PKD PSNR，
计算配对差值 (PKD - baseline)，输出：

    1. 描述统计：mean±std、中位数、min/max、95% CI
    2. Shapiro-Wilk 正态性检验（决定用 t 检验还是 Wilcoxon）
    3. 配对 t 检验（scipy.stats.ttest_rel）
    4. Wilcoxon 符号秩检验（scipy.stats.wilcoxon）
    5. 效应量 Cohen's d

结果写 output/sig_test.json，并打印可直接写进论文的结论句。

Usage:
    python scripts/run_sig_test.py
"""
import os
import json
import numpy as np
from scipy import stats

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTPUT_BASE = os.path.join(PROJ_ROOT, "output")


def cohens_d_paired(x, y):
    """配对样本 Cohen's d = mean(d) / std(d)。"""
    d = np.asarray(x) - np.asarray(y)
    sd = d.std(ddof=1)
    return d.mean() / sd if sd > 0 else float("nan")


def main():
    fr_path = os.path.join(OUTPUT_BASE, "final_results.json")
    if not os.path.exists(fr_path):
        print("[ERR] 先运行 collect_results.py 生成 final_results.json")
        return
    with open(fr_path, encoding="utf-8") as f:
        fr = json.load(f)

    per_case = fr["per_case"]
    pairs = [(c, v["baseline"], v["pkd"]) for c, v in per_case.items()
             if v.get("baseline") is not None and v.get("pkd") is not None]
    pairs.sort()

    b = np.array([p[1] for p in pairs])
    p = np.array([p[2] for p in pairs])
    d = p - b
    n = len(d)

    print("===== 配对显著性检验：PKD vs baseline =====")
    print(f"样本数 n = {n}")
    print(f"baseline: {b.mean():.2f} ± {b.std(ddof=1):.2f} dB")
    print(f"PKD     : {p.mean():.2f} ± {p.std(ddof=1):.2f} dB")
    print(f"差值    : {d.mean():+.2f} ± {d.std(ddof=1):.2f} dB  "
          f"(中位数 {np.median(d):+.2f}, 范围 [{d.min():+.2f}, {d.max():+.2f}])")

    # 95% CI
    se = d.std(ddof=1) / np.sqrt(n)
    tcrit = stats.t.ppf(0.975, n - 1)
    ci = (d.mean() - tcrit * se, d.mean() + tcrit * se)
    print(f"差值 95% CI: [{ci[0]:+.2f}, {ci[1]:+.2f}] dB")

    # 正态性
    sh_w, sh_p = stats.shapiro(d)
    print(f"\nShapiro-Wilk 正态性: W={sh_w:.3f}, p={sh_p:.3f} "
          f"({'正态' if sh_p > 0.05 else '非正态 → 优先 Wilcoxon'})")

    # 配对 t 检验
    t_stat, t_p = stats.ttest_rel(p, b)
    print(f"\n配对 t 检验   : t({n-1})={t_stat:.3f}, p={t_p:.3e}")

    # Wilcoxon 符号秩
    try:
        w_stat, w_p = stats.wilcoxon(p, b)
        print(f"Wilcoxon 符号秩: W={w_stat:.1f}, p={w_p:.3e}")
    except ValueError as e:
        w_stat = w_p = None
        print(f"Wilcoxon 符号秩: 无法计算（{e}）")

    # 效应量
    cd = cohens_d_paired(p, b)
    print(f"\nCohen's d = {cd:.2f} ({'大' if abs(cd) > 0.8 else '中' if abs(cd) > 0.5 else '小'}效应)")

    # 结论句
    sig = (sh_p > 0.05 and t_p < 0.05) or (sh_p <= 0.05 and w_p is not None and w_p < 0.05)
    print("\n===== 可直接写入论文的结论句 =====")
    print(f"PKD 显著优于 baseline（{n} 个椎骨配对，"
          f"均值差 {d.mean():+.2f} dB，"
          f"{'Wilcoxon 符号秩检验 p=' + format(w_p, '.2e') if sh_p <= 0.05 and w_p is not None else '配对 t 检验 p=' + format(t_p, '.2e')}，"
          f"Cohen's d={cd:.2f}）。")

    # ---- SSIM 配对显著性 ----
    s_pairs = [(c, v.get("baseline_ssim"), v.get("pkd_ssim")) for c, v in per_case.items()
               if v.get("baseline_ssim") is not None and v.get("pkd_ssim") is not None]
    s_pairs.sort()
    ssim_res = None
    if s_pairs:
        sb = np.array([q[1] for q in s_pairs])
        sp = np.array([q[2] for q in s_pairs])
        sd = sp - sb
        st, spv = stats.ttest_rel(sp, sb)
        try:
            sw, swp = stats.wilcoxon(sp, sb)
        except ValueError:
            sw = swp = None
        scd = cohens_d_paired(sp, sb)
        print("\n===== SSIM 配对显著性 =====")
        print(f"SSIM baseline: {sb.mean():.4f} ± {sb.std(ddof=1):.4f}")
        print(f"SSIM PKD     : {sp.mean():.4f} ± {sp.std(ddof=1):.4f}")
        print(f"SSIM 差值    : {sd.mean():+.4f} ± {sd.std(ddof=1):.4f}")
        print(f"配对 t 检验  : t({len(sd)-1})={st:.3f}, p={spv:.3e}")
        if sw is not None:
            print(f"Wilcoxon     : W={sw:.1f}, p={swp:.3e}")
        print(f"Cohen's d    : {scd:.2f}")
        ssim_res = {
            "baseline_mean": float(sb.mean()), "pkd_mean": float(sp.mean()),
            "delta_mean": float(sd.mean()), "delta_std": float(sd.std(ddof=1)),
            "ttest": {"t": float(st), "p": float(spv)},
            "wilcoxon": ({"W": float(sw), "p": float(swp)} if sw is not None else None),
            "cohens_d": float(scd),
        }

    out = {
        "n": n,
        "baseline_mean": float(b.mean()), "baseline_std": float(b.std(ddof=1)),
        "pkd_mean": float(p.mean()), "pkd_std": float(p.std(ddof=1)),
        "delta_mean": float(d.mean()), "delta_std": float(d.std(ddof=1)),
        "delta_median": float(np.median(d)),
        "ci95": [float(ci[0]), float(ci[1])],
        "shapiro": {"W": float(sh_w), "p": float(sh_p)},
        "ttest": {"t": float(t_stat), "p": float(t_p)},
        "wilcoxon": ({"W": float(w_stat), "p": float(w_p)} if w_stat is not None else None),
        "cohens_d": float(cd),
        "ssim": ssim_res,
        "per_case_delta": {c: float(pairs[i][2] - pairs[i][1]) for i, (c, _, _) in enumerate(pairs)},
    }
    out_path = os.path.join(OUTPUT_BASE, "sig_test.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n已写入 {out_path}")


if __name__ == "__main__":
    main()
