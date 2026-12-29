"""
视角消融数据准备（②）：为指定椎骨生成 10/15 视角的完整数据链。

对每个 case × view 组合依次执行：
    1. gen_views --case {c} --views {N}        -> data/{c}_{N}v/（N 张真实投影）
    2. make_fbp --cases {c} --views {N}        -> data/{c}/fbp_{N}v.npy（教师输入）
    3. gen_teacher_vols --case {c} --views {N} -> data/{c}_{N}v/teacher_vol.npy
    4. gen_pkd_data --case {c}_{N}v            -> data/{c}_{N}v_pkd/（360 伪投影）

数据备好后，用 run_exp.py 训练 baseline({N}v) 和 PKD({N}v_pkd)。

Usage:
    python scripts/run_view_data.py --cases s0014_L1 s0014_L2 --views 10,15
"""
import os
import sys
import argparse
import subprocess
from tqdm import tqdm

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPTS = os.path.join(PROJ_ROOT, "spine_ct_recon", "scripts")


def run(cmd):
    r = subprocess.run(cmd, cwd=PROJ_ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        tail = (r.stderr or r.stdout or "").strip().split("\n")[-3:]
        tqdm.write(f"    [ERR] {' '.join(cmd[-3:])}\n" + "\n".join(tail))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--views", default="10,15", help="逗号分隔的视角数")
    args = parser.parse_args()

    views = [int(v) for v in args.views.split(",")]
    py = sys.executable

    combos = [(c, n) for c in args.cases for n in views]
    for c, n in tqdm(combos, desc="视角消融数据", ncols=100):
        tqdm.write(f"  [{c} @ {n} views]")
        run([py, "-u", os.path.join(SCRIPTS, "gen_views.py"), "--case", c,
             "--views", str(n)])
        run([py, "-u", os.path.join(SCRIPTS, "make_fbp.py"), "--cases", c,
             "--views", str(n)])
        run([py, "-u", os.path.join(SCRIPTS, "gen_teacher_vols.py"), "--case", c,
             "--views", str(n)])
        run([py, "-u", os.path.join(SCRIPTS, "gen_pkd_data.py"),
             "--case", f"{c}_{n}v"])

    print(f"\n完成。接下来训练（示例，把列表按需扩展）：")
    print(f"python scripts/run_exp.py --data "
          f"{' '.join(f'{c}_{n}v {c}_{n}v_pkd' for c in args.cases for n in views)} "
          f"--workers 2 --out view_ablation")


if __name__ == "__main__":
    main()
