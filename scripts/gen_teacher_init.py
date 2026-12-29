"""
用教师重建体积（teacher_vol.npy）替代 FDK 体积，生成学生模型的初始化点云。

背景：
    学生（R²-Gaussian）现在从 FDK 体积（~19 dB）初始化，再靠教师伪投影往上爬。
    教师体积（~37 dB）只来自 25 视角 FDK，不含 GT，用它做初始化无泄漏、且起点好得多。

流程：
    1. 定位 teacher_vol.npy：优先取 {pkd_dir}/teacher_vol.npy，否则去控制组
       data/{base}_25v/teacher_vol.npy 找（base = 去掉 _pkd / _pkd_{n} 后缀）。
    2. 归一化 -> 阈值选骨 -> 采样 n_points -> 按 gen_views.py 相同的坐标映射写点云。
    3. 备份原 FDK 点云为 init_*.fdk.bak.npy，再覆盖 init_*.npy。
       训练代码 initialize.py 会自动读新的 init_*.npy，无需改训练代码。

Usage:
    python scripts/gen_teacher_init.py --cases s0014_L1_25v_pkd s0014_L2_25v_pkd \
        s0014_L3_25v_pkd s0014_L4_25v_pkd s0014_L5_25v_pkd
    # 选骨百分位/点数/密度标度可调：
    python scripts/gen_teacher_init.py --cases s0014_L1_25v_pkd --top_pct 1.0
"""
import os
import re
import argparse
import numpy as np

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJ_ROOT, "data")


def locate_teacher_vol(pkd_dir):
    """找到对应教师体积。返回路径或 None。"""
    direct = os.path.join(pkd_dir, "teacher_vol.npy")
    if os.path.exists(direct):
        return direct
    # 去掉 _pkd / _pkd_{n} 后缀得到控制组（控制组本身已含 _25v，如 s0014_L1_25v）
    base = re.sub(r"_pkd(_\d+)?$", "", os.path.basename(pkd_dir))
    cand = os.path.join(DATA_DIR, base, "teacher_vol.npy")
    if os.path.exists(cand):
        return cand
    return None


def build_init(teacher_path, out_path, n_points, top_pct, density_scale):
    vol = np.load(teacher_path).astype(np.float32)
    vol = np.clip(vol, 0, None)
    vol_norm = vol / (vol.max() + 1e-8)  # 归一化到 [0,1]

    # 自适应阈值：取最亮的 top_pct% 体素（骨在教师体积里约是最亮的 1-2%）
    threshold = np.percentile(vol_norm, 100.0 - top_pct)
    mask = vol_norm > threshold
    frac = mask.mean()
    indices = np.argwhere(mask)
    n_avail = len(indices)
    if n_avail == 0:
        raise ValueError(f"top_pct={top_pct} 下无体素，请调大 --top_pct")

    # 采样 n_points（不足则重复）
    if n_avail < n_points:
        indices = np.tile(indices, (n_points // n_avail + 1, 1))
    idx = np.random.choice(len(indices), n_points, replace=False)
    pts = indices[idx].astype(np.float32)

    nz, ny, nx = vol.shape
    # 与 gen_views.py 完全一致的坐标映射：world(X,Y,Z) <- index(z,y,x)
    xyz = np.zeros((n_points, 3), dtype=np.float64)
    xyz[:, 0] = pts[:, 2] / (nx - 1) * 2 - 1
    xyz[:, 1] = pts[:, 1] / (ny - 1) * 2 - 1
    xyz[:, 2] = pts[:, 0] / (nz - 1) * 2 - 1
    dens = np.clip(vol_norm[pts[:, 0].astype(int), pts[:, 1].astype(int),
                            pts[:, 2].astype(int)] * density_scale, 0.005, 0.5)

    np.save(out_path, np.hstack([xyz, dens.reshape(-1, 1)]))
    return {
        "teacher_min": float(vol.min()),
        "teacher_max": float(vol.max()),
        "threshold": float(threshold),
        "frac_above_thresh": float(frac),
        "n_avail": int(n_avail),
        "dens_min": float(dens.min()),
        "dens_max": float(dens.max()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", required=True,
                        help="pkd 数据目录名，如 s0014_L1_25v_pkd")
    parser.add_argument("--top_pct", type=float, default=2.0,
                        help="取最亮的 top_pct%% 体素（骨约占最亮 1-2%%，默认 2.0）")
    parser.add_argument("--n_points", type=int, default=50000)
    parser.add_argument("--density_scale", type=float, default=0.15,
                        help="密度 = 归一化值 * density_scale，与 FDK init 一致")
    args = parser.parse_args()

    for case in args.cases:
        pkd_dir = os.path.join(DATA_DIR, case)
        if not os.path.isdir(pkd_dir):
            print(f"[SKIP] {case}: 目录不存在")
            continue
        teacher_path = locate_teacher_vol(pkd_dir)
        if teacher_path is None:
            print(f"[SKIP] {case}: 未找到 teacher_vol.npy（直接和控制组都找了）")
            continue

        init_path = os.path.join(pkd_dir, f"init_{case}.npy")
        bak_path = os.path.join(pkd_dir, f"init_{case}.fdk.bak.npy")
        # 备份原 FDK 点云（只备份一次，避免覆盖备份）
        if os.path.exists(init_path) and not os.path.exists(bak_path):
            os.rename(init_path, bak_path)
            print(f"[BACKUP] {case}: 原 FDK 点云 -> init_{case}.fdk.bak.npy")

        info = build_init(teacher_path, init_path, args.n_points,
                          args.top_pct, args.density_scale)
        print(f"[DONE] {case}:")
        print(f"       教师体范围 [{info['teacher_min']:.3f}, {info['teacher_max']:.3f}]")
        print(f"       自适应阈值 {info['threshold']:.3f}（top {args.top_pct}%%）"
              f" -> 体素占比 {info['frac_above_thresh']:.1%} (可用 {info['n_avail']})")
        print(f"       密度范围 [{info['dens_min']:.3f}, {info['dens_max']:.3f}]")

    print("\n完成。训练代码无需改动，直接跑 run_exp.py 即可（会自动读新的 init_*.npy）。")


if __name__ == "__main__":
    main()
