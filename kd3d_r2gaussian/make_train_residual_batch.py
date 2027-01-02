"""
批量计算 20 个椎骨的 360-GT 学生对自身 GT 训练投影的拟合残差，输出汇总表。

前置：先重训 360-GT（保证 point_cloud.pickle 存在），见 run_exp.py。

用法（在 kd3d_r2gaussian 目录下，r2_gaussian 环境）：
    python make_train_residual_batch.py --iter 30000
"""
import os
import re
import sys
import argparse
import subprocess
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))   # kd3d_r2gaussian
TPST = os.path.dirname(HERE)                        # D:\CT\TPST
CASES = [f"{p}_{v}" for p in ["s0014", "s0022", "s0024", "s0028"]
         for v in ["L1", "L2", "L3", "L4", "L5"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iter", type=int, default=30000)
    args = ap.parse_args()

    rows = []
    for c in CASES:
        source = os.path.join(TPST, "spine_ct_recon", "data", f"{c}_25v_gt360")
        model = os.path.join(TPST, "output", f"exp_{c}_25v_gt360")
        pickle = os.path.join(model, "point_cloud", f"iteration_{args.iter}", "point_cloud.pickle")
        if not os.path.exists(pickle):
            print(f"[SKIP] {c}: 缺 point_cloud.pickle（需先重训）", flush=True)
            continue

        r = subprocess.run(
            [sys.executable, os.path.join(HERE, "make_train_residual.py"),
             "--source_path", source, "--model_path", model,
             "--iter", str(args.iter), "--quiet"],
            capture_output=True, text=True, cwd=HERE,
        )
        psnr = rmse = None
        for line in r.stdout.splitlines():
            if "投影域 PSNR" in line:
                psnr = line.split(":", 1)[1].strip()
            if "投影域 RMSE" in line:
                rmse = line.split(":", 1)[1].strip()
        rows.append((c, psnr, rmse))
        print(f"{c:11s}  PSNR {psnr}   RMSE {rmse}", flush=True)

    print("\n=== 汇总（投影域 PSNR 均值）===")
    vals = []
    for c, p, _ in rows:
        m = re.search(r"([\d.]+) ± ([\d.]+)", p or "")
        if m:
            vals.append(float(m.group(1)))
    if vals:
        print(f"  已完成 {len(vals)}/{len(CASES)} 个椎体")
        print(f"  投影域 PSNR 均值: {statistics.mean(vals):.2f} dB  (± {statistics.pstdev(vals):.2f} dB)")
    else:
        print("  无可用结果（所有 case 都缺 pickle）")


if __name__ == "__main__":
    main()
