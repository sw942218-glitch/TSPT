"""
功能测试（论文 5.6.1）：预检 + 端到端冒烟训练。

逐项覆盖论文 5.6.1 所列 7 项，最终打印 PASS/FAIL 汇总：
  1. 数据目录（GT 源 vol_gt.npy 存在）
  2. 扫描几何（与 configs/default.yaml 一致，且 FDK/教师/GT 三源同坐标系）
  3. 投影数量（25 / 360 幅完整，磁盘与 meta_data.json 一致）
  4. 教师检查点（best.pt 存在且可加载）
  5. 伪投影生成（teacher_vol.npy 存在，PKD 360 幅伪投影完整）
  6. 学生训练（冒烟：--iterations N 跑出 psnr3d）
  7. 三维指标汇总（vol_pred.npy 与 vol_gt.npy 独立重算 PSNR）

用法：
    python scripts/run_functional_test.py --case s0014_L1 --iters 200
    python scripts/run_functional_test.py --case s0014_L1 --skip-train   # 只预检不训练

退出码：任一检查失败返回 1。
"""
import os
import re
import argparse
import subprocess
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import preflight  # noqa: E402

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # spine_ct_recon/
PKD_ROOT = os.path.dirname(PROJ_ROOT)                                     # D:\\CT\\PKD
K3D_DIR = os.path.join(PKD_ROOT, "kd3d_r2gaussian")
DATA_DIR = os.path.join(PROJ_ROOT, "data")
OUT_DIR = os.path.join(PKD_ROOT, "output")
TEACHER_PT = os.path.join(PROJ_ROOT, "output", "teacher", "best.pt")


def _psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(1.0 / mse)


def _run_smoke(case, iters):
    """冒烟训练 baseline，返回 (ok, psnr_str, log_text)。"""
    data_name = f"{case}_25v"
    model_dir = os.path.join(OUT_DIR, f"functional_test_{case}_25v")
    log_file = os.path.join(OUT_DIR, f"functional_test_{case}_25v.log")
    os.makedirs(OUT_DIR, exist_ok=True)

    cmd = [sys.executable, "-u", os.path.join(K3D_DIR, "train.py"),
           "-s", os.path.join(DATA_DIR, data_name), "-m", model_dir,
           "--iterations", str(iters)]
    print("[RUN] " + " ".join(cmd))
    text = ""
    with open(log_file, "w", encoding="utf-8") as f:
        proc = subprocess.Popen(cmd, cwd=K3D_DIR, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            text += line
            f.write(line)
            if "psnr3d" in line:
                print("    " + line.strip())
        proc.wait()

    psnrs = re.findall(r"psnr3d\s+([\d.]+)", text)
    psnr_str = psnrs[-1] if psnrs else None   # 取最终迭代的 psnr3d（首次评估为迭代 1）
    ok = proc.returncode == 0 and psnr_str is not None
    return ok, psnr_str, text, model_dir


def main():
    parser = argparse.ArgumentParser(description="功能测试（预检 + 冒烟）")
    parser.add_argument("--case", default="s0014_L1", help="冒烟测试用的椎骨")
    parser.add_argument("--iters", type=int, default=200, help="冒烟训练的迭代数")
    parser.add_argument("--skip-train", action="store_true", help="只做预检，不跑冒烟训练")
    args = parser.parse_args()

    results = []   # (name, ok, detail)

    def report(name, ok, detail=""):
        results.append((name, ok, detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))

    scanner = preflight.load_scanner()

    # ---- 1/2/3. 数据目录 / 扫描几何 / 投影数量（baseline 25v + PKD 360 各查一遍）----
    ok1 = ok2 = ok3 = True
    for d, label in [("_25v", "baseline 25 视角"), ("_25v_pkd", "PKD 360 伪投影")]:
        data_name = f"{args.case}{d}"
        print(f"[preflight] {data_name} ({label})")
        sub_ok, sub_msgs = preflight.check_data_dir_exists(data_name)
        ok1 = ok1 and sub_ok
        for m in sub_msgs:
            print(m)
        sub_ok, sub_msgs = preflight.check_geometry(data_name, scanner)
        ok2 = ok2 and sub_ok
        for m in sub_msgs:
            print(m)
        sub_ok, sub_msgs = preflight.check_projections(data_name)
        ok3 = ok3 and sub_ok
        for m in sub_msgs:
            print(m)
    report("1. 数据目录（GT 源 vol_gt.npy）", ok1)

    # ---- 2. 扫描几何 + 三源同坐标系（FDK 源 / 教师源 / GT 源 体积形状一致）----
    fbp = os.path.join(DATA_DIR, args.case, "fbp_25v.npy")
    gt = os.path.join(DATA_DIR, args.case, "vol_gt.npy")
    teacher_vol = os.path.join(DATA_DIR, f"{args.case}_25v", "teacher_vol.npy")
    shapes = {}
    for name, p in [("FDK源", fbp), ("教师源", teacher_vol), ("GT源", gt)]:
        if os.path.isfile(p):
            shapes[name] = tuple(np.load(p, mmap_mode="r").shape)
        else:
            ok2 = False
            print(f"  [FAIL] {name} 缺失: {p}")
    if len(shapes) == 3 and len(set(shapes.values())) == 1:
        print(f"  [OK] 三源体积形状一致: {shapes}")
    else:
        ok2 = False
        print(f"  [FAIL] 三源体积形状{'不一致' if len(shapes) == 3 else '不完整'}: {shapes}")
    report("2. 扫描几何（三源同坐标系）", ok2)

    report("3. 投影数量（25 / 360 幅完整）", ok3)

    # ---- 4. 教师检查点 ----
    if os.path.isfile(TEACHER_PT):
        import torch
        try:
            torch.load(TEACHER_PT, map_location="cpu")
            report("4. 教师检查点 best.pt", True, "存在且可加载")
        except Exception as e:
            report("4. 教师检查点 best.pt", False, f"加载失败: {e}")
    else:
        report("4. 教师检查点 best.pt", False, f"不存在: {TEACHER_PT}")

    # ---- 5. 伪投影生成：教师体积存在（PKD 360 伪投影的来源；完整性见第 3 项）----
    if os.path.isfile(teacher_vol):
        report("5. 伪投影生成（教师体积 teacher_vol.npy）", True, "存在")
    else:
        report("5. 伪投影生成（教师体积 teacher_vol.npy）", False, f"缺失: {teacher_vol}")

    # ---- 6. 学生训练（冒烟） / 7. 三维指标汇总 ----
    if not args.skip_train:
        ok, psnr_str, _text, model_dir = _run_smoke(args.case, args.iters)
        report("6. 学生训练（冒烟）", ok,
               f"psnr3d = {psnr_str} dB" if ok else "未跑出 psnr3d")

        if ok:
            iterdir = os.path.join(model_dir, "point_cloud", f"iteration_{args.iters}")
            vol_pred = os.path.join(iterdir, "vol_pred.npy")
            if os.path.isfile(vol_pred) and os.path.isfile(gt):
                vp = np.load(vol_pred)
                vg = np.load(gt)
                p = _psnr(vg, vp)
                report("7. 三维指标汇总（vol_pred vs vol_gt）", np.isfinite(p),
                       f"PSNR = {p:.2f} dB")
            else:
                report("7. 三维指标汇总（vol_pred vs vol_gt）", False,
                       f"缺 {vol_pred} 或 {gt}")
        else:
            report("7. 三维指标汇总（vol_pred vs vol_gt）", False, "训练失败，跳过")
    else:
        report("6. 学生训练（冒烟）", True, "已跳过（--skip-train）")
        report("7. 三维指标汇总（vol_pred vs vol_gt）", True, "已跳过（--skip-train）")

    # ---- 汇总 ----
    n_fail = sum(1 for _, ok, _ in results if not ok)
    print("\n" + "=" * 60)
    print(f"功能测试完成：{len(results)} 项，{n_fail} 项失败")
    for name, ok, detail in results:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    raise SystemExit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
