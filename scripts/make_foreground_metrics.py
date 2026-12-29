"""
前景 PSNR 与 HU 域 MAE 计算（回应审稿"缺前景/HU 指标"的意见）。

背景：256³ 体积里椎体只占一小部分，大面积近均匀背景会抬高全体积 PSNR/SSIM。
本脚本在"前景掩膜"（GT > 阈值）内计算 PSNR 与 HU 域 MAE，并同时报全体积值做对照。

HU 换算：体积经 (HU+500)/2000 归一化到 [0,1]，故 HU = v*2000 - 500，
HU 域 MAE = 2000 * mean(|pred - gt|)（掩膜内）。

用法：
    python scripts/make_foreground_metrics.py --case s0014_L1
    python scripts/make_foreground_metrics.py --case s0014_L1 --threshold 0.2
    python scripts/make_foreground_metrics.py --case s0014_L1 --pred path/to/vol_pred.npy --name tspT
"""
import os
import argparse
import numpy as np

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_BASE = os.path.join(PROJ_ROOT, "data")


def psnr(gt, pred, mask):
    mse = np.mean((gt[mask] - pred[mask]) ** 2)
    return 10 * np.log10(1.0 / mse) if mse > 0 else float("inf")


def hu_mae(gt, pred, mask):
    return 2000.0 * np.mean(np.abs(gt[mask] - pred[mask]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, help="如 s0014_L1")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="前景掩膜阈值（归一化骨窗空间，0.5=皮质骨，0.2=含松质骨）")
    ap.add_argument("--pred", default=None, help="额外的方法 vol_pred.npy 路径")
    ap.add_argument("--name", default="student", help="额外方法的名称")
    args = ap.parse_args()

    gt_path = os.path.join(DATA_BASE, args.case, "vol_gt.npy")
    gt = np.load(gt_path).astype(np.float64)
    mask = gt > args.threshold
    print(f"case={args.case}  前景阈值={args.threshold}  前景体素占比={mask.mean():.2%}")

    methods = []
    # FDK
    p = os.path.join(DATA_BASE, args.case, "fbp_25v.npy")
    if os.path.exists(p):
        methods.append(("FDK", np.load(p).astype(np.float64)))
    # 教师
    p = os.path.join(DATA_BASE, f"{args.case}_25v", "teacher_vol.npy")
    if os.path.exists(p):
        methods.append(("teacher", np.load(p).astype(np.float64)))
    # 额外（学生）
    if args.pred and os.path.exists(args.pred):
        methods.append((args.name, np.load(args.pred).astype(np.float64)))

    print(f"\n{'方法':<10}{'全PSNR':>10}{'前景PSNR':>10}{'前景HU-MAE':>12}")
    for name, v in methods:
        full_psnr = psnr(gt, v, np.ones_like(mask, dtype=bool))
        fg_psnr = psnr(gt, v, mask)
        fg_mae = hu_mae(gt, v, mask)
        print(f"{name:<10}{full_psnr:>10.2f}{fg_psnr:>10.2f}{fg_mae:>12.1f}")


if __name__ == "__main__":
    main()
