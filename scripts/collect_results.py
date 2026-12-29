"""
汇总所有实验结果，输出论文用的完整表格（PSNR + SSIM）+ final_results.json。

合并来源：
    output/pilot_results.json   （s0014 的 baseline/pkd，[psnr, ssim]）
    output/main_scaleup.json    （s0022/s0024/s0028 的 baseline/pkd，{psnr, ssim}）
    output/fbp_ablation.json    （s0014 的 FBP→360 消融）
    output/teacher/results.json （教师 test PSNR）

输出：
    1. 控制台 markdown 表格（逐椎骨 PSNR + 方法阶梯 PSNR/SSIM）
    2. output/final_results.json（供 make_figures.py / run_sig_test.py 使用）

SSIM 口径与 train.py 一致：复用 r2_gaussian.utils.image_utils.metric_vol。

Usage:
    python scripts/collect_results.py
"""
import os
import sys
import json
import numpy as np

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTPUT_BASE = os.path.join(PROJ_ROOT, "output")
DATA_BASE = os.path.join(PROJ_ROOT, "spine_ct_recon", "data")

# 复用 train.py 的 SSIM 实现，保证口径一致
sys.path.append(os.path.join(PROJ_ROOT, "kd3d_r2gaussian"))
from r2_gaussian.utils.image_utils import metric_vol  # noqa: E402


def load_json(path):
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def vol_psnr(a, b):
    mse = np.mean((a - b) ** 2)
    return 10 * np.log10(1.0 / mse) if mse > 0 else float("inf")


def vol_ssim(a, b):
    """a=GT, b=pred；与 train.py 的 ssim3d 同口径。"""
    s, _ = metric_vol(a, b, "ssim")
    return s


def main():
    pilot = load_json(os.path.join(OUTPUT_BASE, "pilot_results.json")).get("results", {})
    main = load_json(os.path.join(OUTPUT_BASE, "main_scaleup.json")).get("results", {})
    fbp = load_json(os.path.join(OUTPUT_BASE, "fbp_ablation.json")).get("results", {})
    teacher = load_json(os.path.join(PROJ_ROOT, "spine_ct_recon", "output",
                                     "teacher", "results.json"))

    # 逐椎骨合并（PSNR + SSIM）
    per_case = {}
    # s0014（pilot：{baseline:[psnr,ssim], pkd:[psnr,ssim]}）
    for c, v in pilot.items():
        per_case.setdefault(c, {})["baseline"] = v["baseline"][0]
        per_case.setdefault(c, {})["baseline_ssim"] = v["baseline"][1]
        per_case.setdefault(c, {})["pkd"] = v["pkd"][0]
        per_case.setdefault(c, {})["pkd_ssim"] = v["pkd"][1]
    # s0022/24/28（main：data_name -> {psnr, ssim}）
    for name, v in main.items():
        psnr = v.get("psnr")
        if psnr is None:
            continue
        ssim = v.get("ssim")
        if name.endswith("_pkd"):
            c = name[:-8]  # 去掉 "_25v_pkd"
            per_case.setdefault(c, {})["pkd"] = psnr
            per_case.setdefault(c, {})["pkd_ssim"] = ssim
        else:
            c = name[:-4]  # 去掉 "_25v"
            per_case.setdefault(c, {})["baseline"] = psnr
            per_case.setdefault(c, {})["baseline_ssim"] = ssim
    # FBP 消融（s0014，data_name = s0014_L1_25v_fbp360）
    for name, v in fbp.items():
        c = name.replace("_25v_fbp360", "")
        per_case.setdefault(c, {})["fbp360"] = v.get("psnr")
        per_case.setdefault(c, {})["fbp360_ssim"] = v.get("ssim")

    # 计算 FDK 基线与教师的 PSNR/SSIM（fbp_25v / teacher_vol vs gt）
    for c in per_case:
        gt_path = os.path.join(DATA_BASE, c, "vol_gt.npy")
        if not os.path.exists(gt_path):
            continue
        gt_vol = np.load(gt_path)
        fbp_path = os.path.join(DATA_BASE, c, "fbp_25v.npy")
        if os.path.exists(fbp_path):
            fbp_vol = np.load(fbp_path)
            per_case[c]["fdk"] = vol_psnr(gt_vol, fbp_vol)
            per_case[c]["fdk_ssim"] = vol_ssim(gt_vol, fbp_vol)
        t_path = os.path.join(DATA_BASE, f"{c}_25v", "teacher_vol.npy")
        if os.path.exists(t_path):
            t_vol = np.load(t_path)
            per_case[c]["teacher"] = vol_psnr(gt_vol, t_vol)
            per_case[c]["teacher_ssim"] = vol_ssim(gt_vol, t_vol)

    cases = sorted(per_case.keys())

    # ---- 逐椎骨 PSNR 表 ----
    print("\n===== 逐椎骨结果（PSNR）=====")
    print(f"{'case':<14}{'FDK':>8}{'FBP360':>8}{'baseline':>10}{'PKD':>9}{'Δ(PKD-bas)':>12}")
    b_all, p_all, f_all, d_all = [], [], [], []
    for c in cases:
        d = per_case[c]
        b = d.get("baseline")
        p = d.get("pkd")
        fdk = d.get("fdk")
        f360 = d.get("fbp360")
        delta = (p - b) if (p is not None and b is not None) else None
        if b is not None:
            b_all.append(b)
        if p is not None:
            p_all.append(p)
        if fdk is not None:
            f_all.append(fdk)
        if delta is not None:
            d_all.append(delta)
        print(f"{c:<14}{fdk if fdk else 0:>8.2f}"
              f"{f360 if f360 else 0:>8.2f}"
              f"{b if b else 0:>10.2f}"
              f"{p if p else 0:>9.2f}"
              f"{delta if delta is not None else 0:>+12.2f}")

    # ---- 方法阶梯 PSNR ----
    teacher_mean = teacher.get("test_psnr_mean") if teacher else None
    teacher_std = teacher.get("test_psnr_std") if teacher else None
    print("\n===== 方法阶梯汇总（PSNR）=====")
    rows = [
        ("FDK (25视角解析重建)", f_all),
        ("FBP→360 (无教师消融)", [v["fbp360"] for v in per_case.values() if "fbp360" in v]),
        ("3DGS baseline (25视角)", b_all),
        ("3DGS + PKD (提出)", p_all),
    ]
    print(f"{'方法':<26}{'PSNR':>16}{'样本数':>8}")
    for name, vals in rows:
        if vals:
            print(f"{name:<26}{np.mean(vals):>14.2f} ± {np.std(vals):<5.2f}  {len(vals):>6}")
    if teacher_mean:
        n = len(teacher.get("per_sample", [])) if teacher.get("per_sample") else 0
        print(f"{'教师 U-Net (54病人测试集)':<26}{teacher_mean:>14.2f} ± {teacher_std:<5.2f}  {n:>6}")
    # 教师（20 椎骨，与其它方法同口径）
    t20 = [v["teacher"] for v in per_case.values() if "teacher" in v]
    if t20:
        print(f"{'教师 U-Net (20椎骨)':<26}{np.mean(t20):>14.2f} ± {np.std(t20):<5.2f}  {len(t20):>6}")

    # ---- 方法阶梯 SSIM ----
    print("\n===== 方法阶梯汇总（SSIM）=====")
    s_rows = [
        ("FDK", [v["fdk_ssim"] for v in per_case.values() if "fdk_ssim" in v]),
        ("FBP→360", [v["fbp360_ssim"] for v in per_case.values() if "fbp360_ssim" in v]),
        ("3DGS baseline", [v["baseline_ssim"] for v in per_case.values() if "baseline_ssim" in v]),
        ("3DGS + PKD", [v["pkd_ssim"] for v in per_case.values() if "pkd_ssim" in v]),
        ("教师 U-Net", [v["teacher_ssim"] for v in per_case.values() if "teacher_ssim" in v]),
    ]
    print(f"{'方法':<26}{'SSIM':>16}{'样本数':>8}")
    for name, vals in s_rows:
        if vals:
            print(f"{name:<26}{np.mean(vals):>14.4f} ± {np.std(vals):<5.4f}  {len(vals):>6}")

    # ---- PKD 提升 ----
    if d_all:
        print(f"\nPKD 平均提升 (PSNR): {np.mean(d_all):+.2f} ± {np.std(d_all):.2f} dB (n={len(d_all)})")
    sd_all = []
    for v in per_case.values():
        if v.get("pkd_ssim") is not None and v.get("baseline_ssim") is not None:
            sd_all.append(v["pkd_ssim"] - v["baseline_ssim"])
    if sd_all:
        print(f"PKD 平均提升 (SSIM): {np.mean(sd_all):+.4f} ± {np.std(sd_all):.4f} (n={len(sd_all)})")

    out = {
        "per_case": per_case,
        "summary": {
            "fdk_mean": float(np.mean(f_all)) if f_all else None,
            "fdk_ssim_mean": float(np.mean([v["fdk_ssim"] for v in per_case.values() if "fdk_ssim" in v])) if any("fdk_ssim" in v for v in per_case.values()) else None,
            "baseline_mean": float(np.mean(b_all)) if b_all else None,
            "baseline_std": float(np.std(b_all)) if b_all else None,
            "baseline_ssim_mean": float(np.mean([v["baseline_ssim"] for v in per_case.values() if "baseline_ssim" in v])) if any("baseline_ssim" in v for v in per_case.values()) else None,
            "pkd_mean": float(np.mean(p_all)) if p_all else None,
            "pkd_std": float(np.std(p_all)) if p_all else None,
            "pkd_ssim_mean": float(np.mean([v["pkd_ssim"] for v in per_case.values() if "pkd_ssim" in v])) if any("pkd_ssim" in v for v in per_case.values()) else None,
            "delta_mean": float(np.mean(d_all)) if d_all else None,
            "delta_std": float(np.std(d_all)) if d_all else None,
            "delta_ssim_mean": float(np.mean(sd_all)) if sd_all else None,
            "teacher_mean": teacher_mean,
            "teacher_std": teacher_std,
            "teacher_20v_ssim_mean": float(np.mean([v["teacher_ssim"] for v in per_case.values() if "teacher_ssim" in v])) if any("teacher_ssim" in v for v in per_case.values()) else None,
        },
    }
    out_path = os.path.join(OUTPUT_BASE, "final_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n已写入 {out_path}")


if __name__ == "__main__":
    main()
