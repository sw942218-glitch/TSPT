"""
P0 消融训练驱动：批量训练 25-clean 与 360-GT 的 40 个数据目录。

对每个评估椎骨（默认 s0014/22/24/28 × L1-L5，共 20 个）：
    {c}_25v_pkd_25   （25-clean，教师体积 → 25 视角）
    {c}_25v_gt360    （360-GT，真实 GT → 360 视角）

内部调用 run_exp.py 做并行训练 + 解析 psnr3d/ssim3d，结果写 output/{out}.json。

Usage:
    python scripts/run_p0_ablation_train.py                              # 全部 40 目录
    python scripts/run_p0_ablation_train.py --cases s0014_L1 --out smoke_test  # 冒烟测试
"""
import os
import subprocess
import sys
import argparse

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

DEFAULT_CASES = [f"{p}_{v}" for p in ["s0014", "s0022", "s0024", "s0028"]
                 for v in ["L1", "L2", "L3", "L4", "L5"]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", default=None,
                        help="椎骨列表（不带视角后缀），默认全部 20 个评估椎骨")
    parser.add_argument("--iters", type=int, default=30000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", default="p0_ablation")
    args = parser.parse_args()

    cases = args.cases if args.cases else DEFAULT_CASES
    data = []
    for c in cases:
        data.append(f"{c}_25v_pkd_25")
        data.append(f"{c}_25v_gt360")

    cmd = [sys.executable, os.path.join(SCRIPT_DIR, "run_exp.py"),
           "--data"] + data + \
          ["--iters", str(args.iters), "--workers", str(args.workers),
           "--out", args.out]

    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=SCRIPT_DIR)


if __name__ == "__main__":
    main()
