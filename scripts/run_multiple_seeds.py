"""
Run training multiple times with different random seeds to report mean±std.
Outputs: PSNR and SSIM for each run, plus summary statistics.

Usage:
    python scripts/run_multiple_seeds.py --data s0004_L1_25v --runs 3
    python scripts/run_multiple_seeds.py --data s0004_L1_25v_pkd --runs 3
"""
import subprocess
import os
import sys
import numpy as np
import argparse
import json

K3D_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                       "kd3d_r2gaussian")
DATA_BASE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
OUTPUT_BASE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output")


def run_training(data_name, seed, output_suffix):
    """Run train.py and return the final PSNR/SSIM."""
    data_path = os.path.join(DATA_BASE, data_name)
    output_path = os.path.join(OUTPUT_BASE, f"{data_name}_seed{seed}_{output_suffix}")

    # Run training
    cmd = [
        sys.executable,
        os.path.join(K3D_DIR, "train.py"),
        "-s", data_path,
        "-m", output_path,
        "--quiet",
    ]
    # Use seed via environment or config
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = str(seed)

    print(f"\n{'='*60}")
    print(f"Running {data_name} with seed {seed}")
    print(f"{'='*60}")

    result = subprocess.run(cmd, cwd=K3D_DIR, env=env,
                           capture_output=True, text=True)

    # Parse PSNR/SSIM from output
    psnr, ssim = None, None
    for line in result.stdout.split("\n"):
        if "psnr3d" in line and "Evaluating" in line:
            # [ITER 30000] Evaluating: psnr3d 32.322, ssim3d 0.959, ...
            parts = line.split(",")
            for p in parts:
                p = p.strip()
                if p.startswith("psnr3d"):
                    psnr = float(p.split()[-1])
                if p.startswith("ssim3d"):
                    ssim = float(p.split()[-1])
        if "Training complete" in line:
            break

    if result.returncode != 0:
        print(f"ERROR: {result.stderr[-500:]}")

    return psnr, ssim


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True,
                       help="Data directory name (e.g., s0004_L1_25v)")
    parser.add_argument("--runs", type=int, default=3,
                       help="Number of runs (default: 3)")
    parser.add_argument("--tag", default="",
                       help="Tag for output naming")
    args = parser.parse_args()

    seeds = [42, 123, 456, 789, 1024][:args.runs]

    psnrs = []
    ssims = []

    for i, seed in enumerate(seeds):
        tag = args.tag or "rep"
        psnr, ssim = run_training(args.data, seed, f"{tag}{i+1}")

        if psnr is not None:
            psnrs.append(psnr)
            ssims.append(ssim)
            print(f"  Run {i+1}/{args.runs} (seed={seed}): PSNR={psnr:.2f}, SSIM={ssim:.4f}")
        else:
            print(f"  Run {i+1}/{args.runs} (seed={seed}): FAILED")

    print(f"\n{'='*60}")
    print(f"SUMMARY: {args.data} ({len(psnrs)}/{args.runs} runs)")
    print(f"{'='*60}")
    if psnrs:
        psnrs = np.array(psnrs)
        ssims = np.array(ssims)
        print(f"PSNR: {psnrs.mean():.2f} +/- {psnrs.std():.2f} dB")
        print(f"SSIM: {ssims.mean():.4f} +/- {ssims.std():.4f}")
        print(f"\nTable row:")
        print(f"{args.data}: PSNR={psnrs.mean():.2f}±{psnrs.std():.2f}, SSIM={ssims.mean():.4f}±{ssims.std():.4f}")

        # Save to JSON
        result = {
            "data": args.data,
            "n_runs": len(psnrs),
            "psnr_mean": float(psnrs.mean()),
            "psnr_std": float(psnrs.std()),
            "psnr_values": [float(x) for x in psnrs],
            "ssim_mean": float(ssims.mean()),
            "ssim_std": float(ssims.std()),
            "ssim_values": [float(x) for x in ssims],
        }
        result_file = os.path.join(OUTPUT_BASE, f"{args.data}_stats.json")
        with open(result_file, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\nSaved: {result_file}")


if __name__ == "__main__":
    main()
