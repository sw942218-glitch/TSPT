"""
P0 消融数据生成驱动：批量生成 25-clean 与 360-GT 两个消融的数据目录。

对每个评估椎骨（默认 s0014/22/24/28 × L1-L5，共 20 个）：
    25-clean : gen_pkd_data.py --case {c}_25v --n_views 25  → {c}_25v_pkd_25
    360-GT   : gen_gt_proj.py   --case {c}_25v              → {c}_25v_gt360

已存在的目录自动跳过（幂等，可安全重跑）。

Usage:
    python scripts/run_p0_ablation_data.py                          # 全部 20 椎骨
    python scripts/run_p0_ablation_data.py --cases s0014_L1 s0014_L2 # 冒烟测试
"""
import os
import subprocess
import sys
import argparse

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "data")

DEFAULT_CASES = [f"{p}_{v}" for p in ["s0014", "s0022", "s0024", "s0028"]
                 for v in ["L1", "L2", "L3", "L4", "L5"]]


def run(cmd):
    print("+ " + " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=SCRIPT_DIR)
    if r.returncode != 0:
        print(f"  [FAIL] 返回码 {r.returncode}: {' '.join(cmd)}", flush=True)
        return False
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", default=None,
                        help="椎骨列表（不带视角后缀），默认全部 20 个评估椎骨")
    args = parser.parse_args()

    cases = args.cases if args.cases else DEFAULT_CASES

    for c in cases:
        view_dir = os.path.join(DATA_DIR, f"{c}_25v")
        if not os.path.isdir(view_dir):
            print(f"[SKIP] {c}: 缺 {c}_25v 目录（先跑 gen_views.py --case {c}）", flush=True)
            continue

        # 25-clean：教师体积 → 25 视角
        out1 = os.path.join(DATA_DIR, f"{c}_25v_pkd_25")
        if os.path.isdir(out1):
            print(f"[SKIP] 已存在 {c}_25v_pkd_25", flush=True)
        else:
            run([sys.executable, os.path.join(SCRIPT_DIR, "gen_pkd_data.py"),
                 "--case", f"{c}_25v", "--n_views", "25"])

        # 360-GT：真实 GT → 360 视角
        out2 = os.path.join(DATA_DIR, f"{c}_25v_gt360")
        if os.path.isdir(out2):
            print(f"[SKIP] 已存在 {c}_25v_gt360", flush=True)
        else:
            run([sys.executable, os.path.join(SCRIPT_DIR, "gen_gt_proj.py"),
                 "--case", f"{c}_25v"])

    print("\n完成。下一步用 run_exp.py 批量训练这些目录（见评审意见与整改方案.md 第 3 步）。")


if __name__ == "__main__":
    main()
