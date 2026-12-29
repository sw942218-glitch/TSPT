"""
通用 3DGS 训练驱动（支持并行）：对一批数据目录跑 train.py，解析最终 psnr3d/ssim3d。

每个 data_name 对应 data/{data_name} 目录（含 proj_train/proj_test/vol_gt/meta_data.json）。
训练日志写 output/exp_{data_name}.log，结果增量写 output/{out_name}.json。

--workers N：并行跑 N 个训练。GPU 8GB、单任务约 0.5-0.9GB，建议 2-3。

Usage:
    python scripts/run_exp.py --data s0014_L1_25v_pkd s0014_L1_25v_fbp360 --iters 30000 --workers 2 --out fbp_ablation
"""
import os
import re
import json
import argparse
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from preflight import check_data_dir

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
K3D_DIR = os.path.join(PROJ_ROOT, "kd3d_r2gaussian")
DATA_BASE = os.path.join(PROJ_ROOT, "spine_ct_recon", "data")
OUTPUT_BASE = os.path.join(PROJ_ROOT, "output")

_lock = threading.Lock()


def run_one(data_name, iters, edge_tv=False, tv_beta=2.0, tag=""):
    """训练单个数据目录，返回 (data_name, psnr, ssim) 或 (data_name, None, None)。"""
    data_path = os.path.join(DATA_BASE, data_name)
    suffix = f"_{tag}" if tag else ("_edgetv" if edge_tv else "")
    output_path = os.path.join(OUTPUT_BASE, f"exp_{data_name}{suffix}")
    log_file = os.path.join(OUTPUT_BASE, f"exp_{data_name}{suffix}.log")
    os.makedirs(OUTPUT_BASE, exist_ok=True)

    # 训练前预检（论文 5.6.1 功能测试）：数据目录 / 投影完整 / 几何一致
    ok, msgs = check_data_dir(data_name)
    if not ok:
        with _lock:
            print(f"[PREFLIGHT FAIL] {data_name}:", flush=True)
            for m in msgs:
                print("  " + m, flush=True)
        return data_name, None, None

    cmd = [sys.executable, "-u", os.path.join(K3D_DIR, "train.py"),
           "-s", data_path, "-m", output_path, "--iterations", str(iters)]
    if edge_tv:
        cmd += ["--edge_tv", "--tv_beta", str(tv_beta)]

    with _lock:
        print(f"\n[START] {data_name}", flush=True)
    with open(log_file, "w", encoding="utf-8") as f:
        proc = subprocess.Popen(cmd, cwd=K3D_DIR, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        out = []
        for line in proc.stdout:
            out.append(line)
            f.write(line)
            m = re.search(r"ITER (\d+)\] Evaluating: psnr3d ([\d.]+), ssim3d ([\d.]+)", line)
            if m and int(m.group(1)) % 10000 == 0:
                with _lock:
                    print(f"    [{data_name}] ITER {int(m.group(1)):>6} psnr3d {m.group(2)}", flush=True)
        proc.wait()

    if proc.returncode != 0:
        with _lock:
            print(f"[CRASH] {data_name}: train.py 退出码 {proc.returncode}（可能 OOM）", flush=True)
        return data_name, None, None

    text = "".join(out)
    psnrs = [float(x) for x in re.findall(r"psnr3d\s+([\d.]+)", text)]
    ssims = [float(x) for x in re.findall(r"ssim3d\s+([\d.]+)", text)]
    if not psnrs:
        with _lock:
            print(f"[FAIL] {data_name}: 未解析到 psnr3d", flush=True)
        return data_name, None, None
    with _lock:
        print(f"[DONE] {data_name}: psnr3d {psnrs[-1]:.3f}, ssim3d {ssims[-1]:.3f}", flush=True)
    return data_name, psnrs[-1], ssims[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--iters", type=int, default=30000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", default="exp_results")
    parser.add_argument("--edge_tv", action="store_true", default=False,
                        help="使用边缘保持的密度加权 TV 损失（改进实验）")
    parser.add_argument("--tv_beta", type=float, default=2.0,
                        help="密度加权 TV 的 beta 参数")
    parser.add_argument("--tag", default="",
                        help="输出目录后缀（区分不同实验，如 teacherinit）")
    args = parser.parse_args()

    results = {}
    out_json = os.path.join(OUTPUT_BASE, f"{args.out}.json")

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, d, args.iters, args.edge_tv, args.tv_beta, args.tag): d for d in args.data}
        for fut in as_completed(futs):
            d, psnr, ssim = fut.result()
            results[d] = {"psnr": psnr, "ssim": ssim}
            # 增量写结果（防止中途崩溃丢数据）
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump({"iters": args.iters, "results": results}, f, indent=2)

    # 汇总打印
    print("\n\n================ 汇总 ================")
    ok = {k: v for k, v in results.items() if v["psnr"] is not None}
    for k in sorted(ok):
        print(f"  {k:<28} psnr {ok[k]['psnr']:.3f}  ssim {ok[k]['ssim']:.3f}")
    print(f"\n结果已写入 {out_json}")


if __name__ == "__main__":
    main()
