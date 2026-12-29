"""
统计显著性实验（③）：多种子（默认 3）重跑 baseline 和 PKD，报 mean±std。

train.py 已加 --seed 参数。每个 data_name × seed 组合独立训练一次，
解析最终 psnr3d，汇总成 mean±std，写 output/stats_results.json。

Usage:
    python scripts/run_stats.py --data s0014_L1_25v s0014_L1_25v_pkd --runs 3 --workers 2
"""
import os
import re
import json
import argparse
import subprocess
import sys
import threading
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
K3D_DIR = os.path.join(PROJ_ROOT, "kd3d_r2gaussian")
DATA_BASE = os.path.join(PROJ_ROOT, "spine_ct_recon", "data")
OUTPUT_BASE = os.path.join(PROJ_ROOT, "output")

_lock = threading.Lock()


def run_one(data_name, seed, iters):
    data_path = os.path.join(DATA_BASE, data_name)
    output_path = os.path.join(OUTPUT_BASE, f"exp_{data_name}_seed{seed}")
    log_file = os.path.join(OUTPUT_BASE, f"exp_{data_name}_seed{seed}.log")
    os.makedirs(OUTPUT_BASE, exist_ok=True)

    cmd = [sys.executable, "-u", os.path.join(K3D_DIR, "train.py"),
           "-s", data_path, "-m", output_path, "--iterations", str(iters),
           "--seed", str(seed)]

    with open(log_file, "w", encoding="utf-8") as f:
        proc = subprocess.Popen(cmd, cwd=K3D_DIR, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        out = []
        for line in proc.stdout:
            out.append(line)
            f.write(line)
        proc.wait()

    text = "".join(out)
    psnrs = [float(x) for x in re.findall(r"psnr3d\s+([\d.]+)", text)]
    return data_name, seed, (psnrs[-1] if psnrs else None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--runs", type=int, default=3, help="随机种子数")
    parser.add_argument("--iters", type=int, default=30000)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    jobs = [(d, s) for d in args.data for s in range(args.runs)]
    results = {d: [] for d in args.data}

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, d, s, args.iters): (d, s) for d, s in jobs}
        with tqdm(total=len(jobs), desc="统计实验", ncols=100) as pbar:
            for fut in as_completed(futs):
                d, s, psnr = fut.result()
                results[d].append((s, psnr))
                pbar.update(1)
                pbar.set_postfix_str(f"{d} seed{s}={psnr:.2f}" if psnr else f"{d} FAIL")

    # 汇总
    print("\n===== 统计汇总（mean±std over seeds）=====")
    summary = {}
    for d in args.data:
        vals = [p for s, p in sorted(results[d]) if p is not None]
        if vals:
            summary[d] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)),
                          "per_seed": vals}
            print(f"  {d:<28} {np.mean(vals):.2f} ± {np.std(vals):.2f}  "
                  f"(seeds: {[f'{v:.2f}' for v in vals]})")
        else:
            print(f"  {d:<28} 全部失败")

    out_json = os.path.join(OUTPUT_BASE, "stats_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"runs": args.runs, "results": summary}, f, indent=2)
    print(f"\n已写入 {out_json}")


if __name__ == "__main__":
    main()
