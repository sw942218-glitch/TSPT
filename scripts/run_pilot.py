"""
PKD pilot：对 test 椎骨跑 3DGS 学生 baseline(25v) vs PKD(25v_pkd)，对比最终 PSNR/SSIM。

每个 case 跑两组：
    baseline = data/{case}_25v         （25 张真实带噪投影）
    pkd      = data/{case}_25v_pkd     （360 张教师伪投影）
训练后解析最终 psnr3d/ssim3d，写 output/pilot_results.json 汇总。

Usage:
    python scripts/run_pilot.py --cases s0014_L1 s0014_L2 s0014_L3 --iters 30000
"""
import os
import re
import json
import argparse
import subprocess
import sys

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
K3D_DIR = os.path.join(PROJ_ROOT, "kd3d_r2gaussian")
DATA_BASE = os.path.join(PROJ_ROOT, "spine_ct_recon", "data")
OUTPUT_BASE = os.path.join(PROJ_ROOT, "output")


def run_one(data_name, iters):
    """训练单个数据目录，返回 (final_psnr, final_ssim, 全部psnr)。"""
    data_path = os.path.join(DATA_BASE, data_name)
    output_path = os.path.join(OUTPUT_BASE, f"pilot_{data_name}")
    log_file = os.path.join(OUTPUT_BASE, f"pilot_{data_name}.log")
    os.makedirs(OUTPUT_BASE, exist_ok=True)

    cmd = [sys.executable, "-u", os.path.join(K3D_DIR, "train.py"),
           "-s", data_path, "-m", output_path, "--iterations", str(iters)]

    print(f"\n[START] {data_name}  (log: {os.path.basename(log_file)})", flush=True)
    with open(log_file, "w", encoding="utf-8") as f:
        proc = subprocess.Popen(cmd, cwd=K3D_DIR, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        out = []
        for line in proc.stdout:
            out.append(line)
            f.write(line)
            if "psnr3d" in line:
                m = re.search(r"ITER (\d+)\] Evaluating: psnr3d ([\d.]+), ssim3d ([\d.]+)", line)
                if m:
                    print(f"    [ITER {int(m.group(1)):>6}] psnr3d {m.group(2)}, "
                          f"ssim3d {m.group(3)}", flush=True)
        proc.wait()

    text = "".join(out)
    psnrs = [float(x) for x in re.findall(r"psnr3d\s+([\d.]+)", text)]
    ssims = [float(x) for x in re.findall(r"ssim3d\s+([\d.]+)", text)]
    if not psnrs:
        print(f"    [FAIL] {data_name}: 未解析到 psnr3d", flush=True)
        return None, None
    return psnrs[-1], ssims[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--iters", type=int, default=30000)
    args = parser.parse_args()

    results = {}
    for c in args.cases:
        results[c] = {}
        results[c]["baseline"] = run_one(f"{c}_25v", args.iters)
        results[c]["pkd"] = run_one(f"{c}_25v_pkd", args.iters)

    # 汇总
    print("\n\n================ 汇总 ================")
    print(f"{'case':<12}{'baseline_psnr':>15}{'pkd_psnr':>15}{'delta':>10}")
    deltas = []
    for c in args.cases:
        b = results[c]["baseline"]
        p = results[c]["pkd"]
        bps = b[0] if b and b[0] is not None else float("nan")
        pps = p[0] if p and p[0] is not None else float("nan")
        d = pps - bps
        deltas.append(d)
        print(f"{c:<12}{bps:>15.2f}{pps:>15.2f}{d:>+10.2f}")

    deltas = [d for d in deltas if d == d]  # 去掉 nan
    if deltas:
        print(f"\nPKD 平均提升: {sum(deltas)/len(deltas):+.2f} dB  "
              f"(n={len(deltas)})")

    out_json = os.path.join(OUTPUT_BASE, "pilot_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"iters": args.iters, "results": results}, f, indent=2)
    print(f"结果已写入 {out_json}")


if __name__ == "__main__":
    main()
