"""
伪投影数量消融数据（④）：生成 90/180/720 张伪投影的 PKD 数据。

gen_pkd_data.py 已支持 --n_views；360 张的 {case}_25v_pkd 已存在，
这里补 90/180/720 -> {case}_25v_pkd_90 / _180 / _720。

数据备好后用 run_exp.py 训练对比：
    baseline({case}_25v) vs PKD_{n}({case}_25v_pkd_{n})

Usage:
    python scripts/run_pkd_views_data.py --cases s0014_L1 s0014_L2 --n_views 90,180,720
"""
import os
import sys
import argparse
import subprocess
from tqdm import tqdm

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPTS = os.path.join(PROJ_ROOT, "spine_ct_recon", "scripts")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", required=True, help="如 s0014_L1 s0014_L2")
    parser.add_argument("--n_views", default="90,180,720", help="逗号分隔的伪投影数")
    args = parser.parse_args()

    nvs = [int(v) for v in args.n_views.split(",")]
    py = sys.executable

    combos = [(c, n) for c in args.cases for n in nvs]
    for c, n in tqdm(combos, desc="伪投影数消融数据", ncols=100):
        src = f"{c}_25v"  # 需已含 teacher_vol.npy（gen_teacher_vols 生成）
        tqdm.write(f"  [{c} @ {n} 伪投影]")
        r = subprocess.run([py, "-u", os.path.join(SCRIPTS, "gen_pkd_data.py"),
                            "--case", src, "--n_views", str(n)],
                           cwd=PROJ_ROOT, capture_output=True, text=True)
        if r.returncode != 0:
            tail = (r.stderr or r.stdout or "").strip().split("\n")[-3:]
            tqdm.write(f"    [ERR] {c} @ {n}\n" + "\n".join(tail))

    print(f"\n完成。训练示例：")
    print(f"python scripts/run_exp.py --data "
          f"{' '.join(f'{c}_25v_pkd_{n}' for c in args.cases for n in nvs)} "
          f"--workers 2 --out pkd_views_ablation")


if __name__ == "__main__":
    main()
