"""
P1 item 10：为 54 椎体／12 患者扩展生成数据（新增 34 个测试椎骨）。

对每个新增测试椎骨（split.json test 中除 s0014/22/24/28 外的椎骨）：
    1) gen_views.py  --case {c} --views 25        -> data/{c}_25v/
    2) gen_teacher_vols.py --case {c}             -> data/{c}_25v/teacher_vol.npy（记录教师 PSNR）
    3) gen_pkd_data.py --case {c}_25v             -> data/{c}_25v_pkd/

已存在则跳过。教师 PSNR 汇总写入 output/p1_expand54_teacher_psnr.json。

Usage:
    python scripts/gen_expand54_data.py                # 全部 34 个新增椎骨
    python scripts/gen_expand54_data.py --cases s0034_L1  # 冒烟测试
"""
import os
import re
import json
import argparse
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_ROOT = os.path.dirname(SCRIPT_DIR)          # spine_ct_recon/
DATA_DIR = os.path.join(PROJ_ROOT, "data")
OUT_DIR = os.path.join(os.path.dirname(PROJ_ROOT), "output")  # D:/CT/PKD/output
ORIGINAL_PATIENTS = {"s0014", "s0022", "s0024", "s0028"}

PSNR_RE = re.compile(r"teacher PSNR\s+([\d.]+)\s+dB")


def new_test_cases():
    with open(os.path.join(DATA_DIR, "split.json"), encoding="utf-8") as f:
        split = json.load(f)
    return [f"{p}_{v}" for p, v in split["samples"]["test"]
            if p not in ORIGINAL_PATIENTS]


def run(cmd, **kw):
    print("+ " + " ".join(cmd), flush=True)
    return subprocess.run(cmd, **kw)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", default=None)
    args = parser.parse_args()

    cases = args.cases if args.cases else new_test_cases()
    py = sys.executable  # r2_gaussian env（已在其中运行）

    teacher_psnr = {}
    if os.path.exists(os.path.join(OUT_DIR, "p1_expand54_teacher_psnr.json")):
        with open(os.path.join(OUT_DIR, "p1_expand54_teacher_psnr.json"), encoding="utf-8") as f:
            teacher_psnr = json.load(f)

    for c in cases:
        print(f"\n===== {c} =====", flush=True)
        view_dir = os.path.join(DATA_DIR, f"{c}_25v")
        pkd_dir = os.path.join(DATA_DIR, f"{c}_25v_pkd")

        # 1) gen_views
        if not os.path.isdir(view_dir):
            r = run([py, os.path.join(SCRIPT_DIR, "gen_views.py"),
                     "--case", c, "--views", "25"],
                    capture_output=True, text=True)
            if r.returncode != 0:
                print(f"  [FAIL] gen_views {c}:\n{r.stdout}\n{r.stderr}", flush=True)
                continue
        else:
            print(f"  [SKIP] gen_views（已存在 {c}_25v）", flush=True)

        # 2) gen_teacher_vols
        teacher_path = os.path.join(view_dir, "teacher_vol.npy")
        if not os.path.exists(teacher_path):
            r = run([py, os.path.join(SCRIPT_DIR, "gen_teacher_vols.py"),
                     "--case", c], capture_output=True, text=True)
            out = (r.stdout or "") + (r.stderr or "")
            m = PSNR_RE.search(out)
            if m:
                teacher_psnr[c] = float(m.group(1))
                print(f"  teacher PSNR {m.group(1)} dB", flush=True)
            else:
                print(f"  [WARN] 未解析到教师 PSNR:\n{out}", flush=True)
        else:
            print(f"  [SKIP] gen_teacher_vols（已存在 teacher_vol.npy）", flush=True)

        # 3) gen_pkd_data
        if not os.path.isdir(pkd_dir):
            r = run([py, os.path.join(SCRIPT_DIR, "gen_pkd_data.py"),
                     "--case", f"{c}_25v"], capture_output=True, text=True)
            if r.returncode != 0:
                print(f"  [FAIL] gen_pkd_data {c}:\n{r.stdout}\n{r.stderr}", flush=True)
                continue
        else:
            print(f"  [SKIP] gen_pkd_data（已存在 {c}_25v_pkd）", flush=True)

    if teacher_psnr:
        with open(os.path.join(OUT_DIR, "p1_expand54_teacher_psnr.json"), "w",
                  encoding="utf-8") as f:
            json.dump(teacher_psnr, f, indent=2, sort_keys=True)
        vals = list(teacher_psnr.values())
        print(f"\n教师 PSNR 汇总：{len(vals)} 个新增椎骨，均值 {sum(vals)/len(vals):.2f} dB")


if __name__ == "__main__":
    main()
