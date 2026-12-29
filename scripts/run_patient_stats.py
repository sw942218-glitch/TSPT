"""
P0-1 统计重做：按病人聚类（n = 病人数 = 4），替代 n = 20 独立假设。

读 output/final_results.json，把 20 个椎骨按病人（s0014/22/24/28）聚类，
输出病人级描述统计。**不再报告 p 值与 Cohen's d**（n=4 过小，且椎骨在病人内
强相关，原 p=1.4e-18 / d=7.68 虚高，予以撤回）。

同时输出：
  1. 病人级表格（每病人 baseline / PKD / Δ 均值）
  2. 病人级描述统计（"4/4 病人正增益"）
  3. 方差分解 + 组内相关系数 ICC(1)（量化"椎骨在病人内有多相关"，论证为何必须聚类）
  4. 可直接写进论文、替换原 p 值句的结论句

结果写 output/patient_stats.json。

Usage:
    python scripts/run_patient_stats.py
"""
import os
import json
import numpy as np

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTPUT_BASE = os.path.join(PROJ_ROOT, "output")


def icc1(deltas_by_patient):
    """单因素随机效应 ICC(1)（平衡设计，每病人 m 个椎骨）。

    ICC(1) = (MS_between - MS_within) / (MS_between + (m-1)*MS_within)
    设计效应 = 1 + (m-1)*ICC；有效样本数 = N / 设计效应。
    """
    k = len(deltas_by_patient)
    ms = np.array([np.mean(d) for d in deltas_by_patient])
    grand = np.mean(ms)
    ss_between = sum(len(d) * (np.mean(d) - grand) ** 2 for d in deltas_by_patient)
    ss_within = sum(((np.array(d) - np.mean(d)) ** 2).sum() for d in deltas_by_patient)
    N = sum(len(d) for d in deltas_by_patient)
    ms_between = ss_between / (k - 1)
    ms_within = ss_within / (N - k)
    m0 = N / k  # 平均簇大小
    icc = (ms_between - ms_within) / (ms_between + (m0 - 1) * ms_within)
    design_effect = 1 + (m0 - 1) * icc
    return icc, design_effect, N / design_effect


def main():
    fr_path = os.path.join(OUTPUT_BASE, "final_results.json")
    if not os.path.exists(fr_path):
        print("[ERR] 先运行 collect_results.py 生成 final_results.json")
        return
    with open(fr_path, encoding="utf-8") as f:
        fr = json.load(f)
    per_case = fr["per_case"]

    # 聚类：key = {patient}_{level}，patient = 第一个 "_" 之前的字段
    patients = {}
    for c, v in per_case.items():
        if v.get("baseline") is None or v.get("pkd") is None:
            continue
        pat = c.split("_")[0]
        patients.setdefault(pat, []).append((c, v["baseline"], v["pkd"],
                                             v.get("baseline_ssim"),
                                             v.get("pkd_ssim")))

    pat_order = sorted(patients.keys())
    n_pat = len(pat_order)
    n_vert = sum(len(patients[p]) for p in pat_order)

    print("=" * 72)
    print("P0-1 病人级聚类统计（分析单位 = 病人，不是椎骨）")
    print("=" * 72)
    print(f"病人数 n = {n_pat}，椎骨数 = {n_vert}")
    print()

    # ---- 1. 病人级表格 ----
    pat_base, pat_pkd, pat_delta = {}, {}, {}
    pat_dssim = {}
    deltas_by_patient = []
    print(f"{'病人':<8}{'椎骨数':>6}{'baseline':>11}{'PKD':>10}{'Δ PSNR':>10}{'Δ SSIM':>10}")
    print("-" * 72)
    for p in pat_order:
        rows = patients[p]
        bs = np.array([r[1] for r in rows])
        pk = np.array([r[2] for r in rows])
        d = pk - bs
        deltas_by_patient.append(d)
        pat_base[p] = bs.mean()
        pat_pkd[p] = pk.mean()
        pat_delta[p] = d.mean()
        # SSIM（仅当该病人所有椎骨都有 ssim 时计算）
        ssim_rows = [(r[3], r[4]) for r in rows if r[3] is not None and r[4] is not None]
        dssim = None
        if len(ssim_rows) == len(rows):
            sb = np.array([s[0] for s in ssim_rows])
            sp = np.array([s[1] for s in ssim_rows])
            dssim = float(sp.mean() - sb.mean())
        pat_dssim[p] = dssim
        dssim_s = f"{dssim:+.4f}" if dssim is not None else "  N/A"
        print(f"{p:<8}{len(rows):>6}{bs.mean():>11.2f}{pk.mean():>10.2f}"
              f"{d.mean():>+10.2f}{dssim_s:>10}")

    # ---- 2. 病人级描述统计 ----
    deltas = np.array([pat_delta[p] for p in pat_order])
    print("\n" + "=" * 72)
    print(f"病人级描述统计（n = {n_pat}，不做推断检验）")
    print("=" * 72)
    print(f"Δ PSNR 均值   : {deltas.mean():+.2f} ± {deltas.std(ddof=1):.2f} dB")
    print(f"Δ PSNR 中位数 : {np.median(deltas):+.2f} dB")
    print(f"Δ PSNR 范围   : [{deltas.min():+.2f}, {deltas.max():+.2f}] dB")
    print(f"正增益病人数  : {int((deltas > 0).sum())}/{n_pat}")

    # ---- 3. 方差分解 + ICC ----
    all_delta = np.concatenate(deltas_by_patient)
    within_sds = [d.std(ddof=1) for d in deltas_by_patient]
    icc, deff, n_eff = icc1(deltas_by_patient)
    print("\n" + "=" * 72)
    print("方差分解 + 组内相关（论证为何必须聚类）")
    print("=" * 72)
    print(f"跨椎骨 SD（{n_vert} 椎骨当独立） : {all_delta.std(ddof=1):.3f} dB")
    print(f"跨病人 SD（{n_pat} 病人均值）    : {deltas.std(ddof=1):.3f} dB")
    print(f"病人内 SD（平均，每病人椎骨数） : {np.mean(within_sds):.3f} dB")
    print(f"组内相关系数 ICC(1)              : {icc:.3f}")
    print(f"设计效应                          : {deff:.2f}")
    print(f"有效样本数                        : {n_vert} -> {n_eff:.1f}")
    print("→ 椎骨在病人内非独立，以椎骨为单位会高估有效样本量，")
    print("  原 p=1.4e-18 与 Cohen's d=7.68 因 n=20 独立假设而虚高，予以撤回。")

    # ---- 4. 结论句 ----
    print("\n" + "=" * 72)
    print("可直接写进论文的替代结论句（替换原 p 值句）")
    print("=" * 72)
    print(f"在 {n_pat} 名病人的 {n_vert} 个腰椎椎骨上，TSPT 相对稀疏基线均有正增益：")
    print(f"病人级平均提升 {deltas.mean():+.2f} dB（病人间范围 {deltas.min():+.2f} ~ "
          f"{deltas.max():+.2f} dB），{int((deltas > 0).sum())}/{n_pat} 病人全部为正。")
    print(f"由于椎骨在病人内高度相关（ICC={icc:.2f}，有效样本数≈{n_eff:.0f}），")
    print("以病人为分析单位做描述性报告，不报告基于 n=20 独立假设的 p 值或效应量。")

    # ---- 写 JSON ----
    out = {
        "n_patients": n_pat,
        "n_vertebrae": n_vert,
        "per_patient": {
            p: {
                "n_vertebrae": len(patients[p]),
                "baseline_psnr": round(float(pat_base[p]), 3),
                "pkd_psnr": round(float(pat_pkd[p]), 3),
                "delta_psnr": round(float(pat_delta[p]), 3),
                "delta_ssim": (round(pat_dssim[p], 4) if pat_dssim[p] is not None else None),
            }
            for p in pat_order
        },
        "patient_level_delta_psnr": {
            "mean": round(float(deltas.mean()), 3),
            "std": round(float(deltas.std(ddof=1)), 3),
            "median": round(float(np.median(deltas)), 3),
            "min": round(float(deltas.min()), 3),
            "max": round(float(deltas.max()), 3),
            "n_positive": int((deltas > 0).sum()),
        },
        "variance_decomposition": {
            "cross_vertebra_sd": round(float(all_delta.std(ddof=1)), 4),
            "cross_patient_sd": round(float(deltas.std(ddof=1)), 4),
            "mean_within_patient_sd": round(float(np.mean(within_sds)), 4),
            "icc1": round(float(icc), 3),
            "design_effect": round(float(deff), 2),
            "effective_n": round(float(n_eff), 1),
        },
    }
    out_path = os.path.join(OUTPUT_BASE, "patient_stats.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n已写入 {out_path}")


if __name__ == "__main__":
    main()
