"""
结构保真度分析（评审 item 12）：量化教师先验驱动的结构保持。

对每个评估椎骨，对 5 个方法（FDK / baseline / TSPT / 360-GT / teacher）计算：

  1) 皮质骨体积误差  EV = |V_m - V_gt| / V_gt，V = #(vol > 0.5)
  2) 皮质骨 Dice      Dice = 2|M_m ∩ M_gt| / (|M_m| + |M_gt|)，M = (vol > 0.5)
  3) 梯度幅值比      GR = mean|∇vol_m| / mean|∇vol_gt|（边缘锐度，接近 1 = 结构保持好）
  4) 高频能量比      HF = sum_{|k|>k0} |FFT|^2 之比（检测过平滑）

输出 output/structure_fidelity.json + 打印汇总表。

Usage:
    python scripts/structure_fidelity.py                 # 全部 20 椎骨
    python scripts/structure_fidelity.py --cases s0014_L1 s0022_L1
"""
import os
import json
import argparse
import numpy as np

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTPUT_BASE = os.path.join(PROJ_ROOT, "output")
DATA_BASE = os.path.join(PROJ_ROOT, "spine_ct_recon", "data")

METHODS = ["fdk", "baseline", "tspT", "gt360", "teacher"]
LABELS = ["FDK", "baseline", "TSPT", "360-GT", "teacher"]
THRESH = 0.5


def find_vol_pred(case, mode):
    for prefix in ("exp", "pilot"):
        p = os.path.join(OUTPUT_BASE, f"{prefix}_{case}_{mode}",
                         "point_cloud", "iteration_30000", "vol_pred.npy")
        if os.path.exists(p):
            return p
    return None


def load_method(case, method):
    gt_path = os.path.join(DATA_BASE, case, "vol_gt.npy")
    gt = np.load(gt_path)
    if method == "fdk":
        p = os.path.join(DATA_BASE, case, "fbp_25v.npy")
    elif method == "teacher":
        p = os.path.join(DATA_BASE, f"{case}_25v", "teacher_vol.npy")
    elif method == "baseline":
        p = find_vol_pred(case, "25v")
    elif method == "tspT":
        p = find_vol_pred(case, "25v_pkd")
    elif method == "gt360":
        p = find_vol_pred(case, "25v_gt360")
    else:
        raise ValueError(method)
    if p is None or not os.path.exists(p):
        return None
    return np.load(p)


def grad_mag(vol):
    gz, gy, gx = np.gradient(vol.astype(np.float64))
    return np.sqrt(gx**2 + gy**2 + gz**2)


def hf_energy(vol, k0=16):
    """高频能量：径向频率 > k0 的傅里叶功率占比。"""
    f = np.fft.fftn(vol.astype(np.float64))
    ps = np.abs(f) ** 2
    kz, ky, kx = np.mgrid[0:vol.shape[0], 0:vol.shape[1], 0:vol.shape[2]]
    kz = np.minimum(kz, vol.shape[0] - kz)
    ky = np.minimum(ky, vol.shape[1] - ky)
    kx = np.minimum(kx, vol.shape[2] - kx)
    kr = np.sqrt(kz**2 + ky**2 + kx**2)
    hf = ps[kr > k0].sum()
    total = ps.sum()
    return hf / total if total > 0 else 0.0


def metrics(m, gt):
    # 体积已在同一骨窗归一化空间（约 [0, ~0.85–0.89]），直接取原始值、固定阈值 0.5。
    m = np.clip(m, 0, None).astype(np.float64)
    gt = np.clip(gt, 0, None).astype(np.float64)

    Mm = m > THRESH
    Mg = gt > THRESH
    Vm, Vg = Mm.sum(), Mg.sum()
    ev = abs(Vm - Vg) / (Vg + 1e-8)
    dice = 2 * (Mm & Mg).sum() / (Vm + Vg + 1e-8)
    gr = grad_mag(m).mean() / (grad_mag(gt).mean() + 1e-8)
    hf_ratio = hf_energy(m) / (hf_energy(gt) + 1e-12)
    return {"ev": float(ev), "dice": float(dice), "grad_ratio": float(gr),
            "hf_ratio": float(hf_ratio)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", default=None)
    args = parser.parse_args()

    if args.cases:
        cases = args.cases
    else:
        cases = [f"{p}_{v}" for p in ["s0014", "s0022", "s0024", "s0028"]
                 for v in ["L1", "L2", "L3", "L4", "L5"]]

    out = {}
    for case in cases:
        gt = np.load(os.path.join(DATA_BASE, case, "vol_gt.npy"))
        out[case] = {}
        for method, label in zip(METHODS, LABELS):
            m = load_method(case, method)
            if m is None:
                out[case][method] = None
                print(f"[SKIP] {case} {label}: 缺体积")
                continue
            out[case][method] = metrics(m, gt)

    with open(os.path.join(OUTPUT_BASE, "structure_fidelity.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    # 汇总：各指标在方法上的均值（只统计有值的椎骨）
    print("\n================ 结构保真度汇总 ================")
    agg = {m: {"ev": [], "dice": [], "grad_ratio": [], "hf_ratio": []} for m in METHODS}
    for case, d in out.items():
        for m in METHODS:
            if d.get(m):
                for k in ("ev", "dice", "grad_ratio", "hf_ratio"):
                    agg[m][k].append(d[m][k])
    print(f"{'method':<10} {'Dice↑':>8} {'EV↓':>8} {'GradRatio':>10} {'HFratio':>8}  n")
    for m, label in zip(METHODS, LABELS):
        if agg[m]["dice"]:
            dice = np.mean(agg[m]["dice"]); ev = np.mean(agg[m]["ev"])
            gr = np.mean(agg[m]["grad_ratio"]); hf = np.mean(agg[m]["hf_ratio"])
            n = len(agg[m]["dice"])
            print(f"{label:<10} {dice:>8.4f} {ev:>8.4f} {gr:>10.4f} {hf:>8.4f}  {n}")
    print(f"\n已写入 output/structure_fidelity.json")


if __name__ == "__main__":
    main()
