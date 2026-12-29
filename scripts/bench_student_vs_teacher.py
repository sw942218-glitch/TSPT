"""
P1-5 基准：3DGS 学生 vs 教师 的「表示成本」与「新视角渲染速度」。

目的（论证"3DGS 学生为何存在"，见 评审意见与整改方案.md P1-5）：
  3DGS 学生虽然重建 PSNR 低于教师（34.44 vs 38.87），但它是一种**紧凑、可任意角度
  连续查询、快速可微渲染**的表示。本脚本量化这个 trade-off，给出论文可引用的数字。

测三项：
  1. 表示紧凑性：高斯数量/参数量  vs  教师 256^3 体素体积
  2. 新视角渲染速度：3DGS 光栅化  vs  教师体积 TIGRE 锥束前向投影
  3. 3DGS 的代价（诚实项）：体积查询 = 体素化耗时（教师此项为 0，输出即体积）

用法（r2_gaussian 环境）：
    conda activate r2_gaussian
    cd D:\CT\PKD
    python spine_ct_recon\scripts\bench_student_vs_teacher.py                 # 默认 s0022_L1
    python spine_ct_recon\scripts\bench_student_vs_teacher.py --case s0028_L3 --k 50

结果写 output/p1_5_benchmark.json，并在控制台打印对比表。

注意：TIGRE 与 PyTorch 的 CUDA 分配器会互相踩内存，因此 query()（体素化）放在
**最后**执行并加 try/except —— 即便它失败，前两项关键指标也已写入 JSON。
"""
import os
import sys
import json
import argparse
from time import time

import numpy as np
import torch

# ---- 路径 ----
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))          # D:\CT\PKD
K3D_DIR = os.path.join(PROJ_ROOT, "kd3d_r2gaussian")
DATA_DIR = os.path.join(PROJ_ROOT, "spine_ct_recon", "data")
OUT_DIR = os.path.join(PROJ_ROOT, "output")
CONFIG = os.path.join(PROJ_ROOT, "spine_ct_recon", "configs", "default.yaml")

# ---- 让 r2_gaussian 包与已编译 CUDA 子模块可导入（与 train.py 相同，但用绝对路径）----
sys.path.insert(0, K3D_DIR)
sys.path.insert(0, os.path.join(K3D_DIR, "r2_gaussian", "submodules", "simple-knn"))
sys.path.insert(0, os.path.join(K3D_DIR, "r2_gaussian", "submodules",
                                "xray-gaussian-rasterization-voxelization"))

if os.name == "nt":
    # Windows: 让 CUDA 扩展 .pyd 能找到 torch 依赖 DLL（缺少会导致 _C.pyd 导入失败）
    _torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    if os.path.exists(_torch_lib):
        os.add_dll_directory(_torch_lib)

import tigre
from tigre.utilities.geometry import Geometry

from r2_gaussian.dataset import Scene
from r2_gaussian.gaussian import GaussianModel, render, query, initialize_gaussian


def build_tigre_geometry(scanner):
    """根据 config 搭建 TIGRE 锥束几何（与 gen_pkd_data.py 一致）。"""
    geo = Geometry()
    geo.mode = scanner["mode"]
    geo.DSD = scanner["DSD"]
    geo.DSO = scanner["DSO"]
    geo.nDetector = np.array(scanner["nDetector"])
    geo.sDetector = np.array(scanner["sDetector"])
    geo.dDetector = geo.sDetector / geo.nDetector
    geo.nVoxel = np.array(scanner["nVoxel"][::-1])
    geo.sVoxel = np.array(scanner["sVoxel"][::-1])
    geo.dVoxel = geo.sVoxel / geo.nVoxel
    geo.offOrigin = np.array(scanner["offOrigin"][::-1])
    geo.offDetector = np.array([scanner["offDetector"][1], scanner["offDetector"][0], 0])
    geo.accuracy = scanner.get("accuracy", 0.5)
    return geo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default="s0022_L1", help="椎骨，如 s0022_L1")
    parser.add_argument("--suffix", default="pkd",
                        help="数据/模型目录后缀（pkd=TSPT 360；空串=baseline 25v）")
    parser.add_argument("--data-dir", default=None, help="覆盖数据目录")
    parser.add_argument("--model-dir", default=None, help="覆盖模型输出目录")
    parser.add_argument("--teacher-vol", default=None, help="覆盖教师体积路径")
    parser.add_argument("--iter", type=int, default=30000, help="加载哪个迭代的 3DGS 模型")
    parser.add_argument("--k", type=int, default=100, help="新视角渲染计时用的视角数")
    args = parser.parse_args()

    tag = f"{args.case}_25v_{args.suffix}".rstrip("_")
    data_dir = args.data_dir or os.path.join(DATA_DIR, tag)
    model_dir = args.model_dir or os.path.join(OUT_DIR, f"exp_{tag}")
    teacher_path = args.teacher_vol or os.path.join(
        DATA_DIR, f"{args.case}_25v", "teacher_vol.npy")

    for p, label in [(data_dir, "数据目录"), (model_dir, "模型目录"), (teacher_path, "教师体积")]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"{label}不存在: {p}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"case={args.case}  suffix={args.suffix or '(baseline)'}  "
          f"k={args.k}  device={device}\n")

    # ============ 1. 加载 3DGS 学生 + 教师体积 ============
    model_args = argparse.Namespace(
        source_path=data_dir, model_path=model_dir,
        eval=True, data_device=device, ply_path="",
    )
    pipe = argparse.Namespace(compute_cov3D_python=False, debug=False)

    scene = Scene(model_args, shuffle=False)
    gaussians = GaussianModel(None)
    loaded_iter = initialize_gaussian(gaussians, model_args, args.iter)
    scene.gaussians = gaussians

    n_gauss = int(gaussians.get_xyz.shape[0])
    params_per_gauss = 3 + 3 + 4 + 1            # xyz + scale + rotation + density = 11
    ckpt_path = os.path.join(model_dir, "point_cloud",
                             f"iteration_{loaded_iter}", "point_cloud.pickle")
    ckpt_bytes = os.path.getsize(ckpt_path)

    teacher = np.load(teacher_path).astype(np.float32)   # (Z,Y,X)
    n_vox = int(teacher.size)
    teacher_bytes = int(teacher.nbytes)

    # ============ 2. 3DGS 新视角渲染速度 ============
    views = scene.getTestCameras()
    if args.k < len(views):
        views = views[:args.k]
    k_gs = len(views)

    with torch.no_grad():
        for v in views[:2]:                       # warmup
            render(v, gaussians, pipe)
        torch.cuda.synchronize()
        t0 = time()
        for v in views:
            render(v, gaussians, pipe)
        torch.cuda.synchronize()
        t_gs_total = time() - t0

        torch.cuda.synchronize()
        t0 = time()
        render(views[0], gaussians, pipe)
        torch.cuda.synchronize()
        t_gs_one = time() - t0

    # ============ 3. 教师新视角渲染速度（TIGRE 锥束前向投影）============
    import yaml
    with open(CONFIG, encoding="utf-8") as f:
        scanner = yaml.safe_load(f)["scanner"]
    geo = build_tigre_geometry(scanner)
    vol_tigre = np.transpose(teacher, (2, 1, 0)).copy()   # (Z,Y,X) -> (X,Y,Z)
    angles = np.linspace(0.0, 2.0 * np.pi, k_gs, endpoint=False)

    _ = tigre.Ax(vol_tigre, geo, angles[:2])              # warmup
    torch.cuda.synchronize()
    t0 = time()
    _ = tigre.Ax(vol_tigre, geo, angles)
    torch.cuda.synchronize()
    t_teacher_total = time() - t0

    torch.cuda.synchronize()
    t0 = time()
    _ = tigre.Ax(vol_tigre, geo, angles[:1])
    torch.cuda.synchronize()
    t_teacher_one = time() - t0

    # ---- 打印 + 写 JSON（关键指标，先于 query 落盘）----
    ratio_param = n_vox / (n_gauss * params_per_gauss)
    ratio_bytes = teacher_bytes / ckpt_bytes
    speedup_one = t_teacher_one / max(t_gs_one, 1e-9)
    speedup_batch = t_teacher_total / max(t_gs_total, 1e-9)

    print("=" * 66)
    print("[1] 表示紧凑性")
    print("=" * 66)
    print(f"3DGS 学生 : {n_gauss:,} 个高斯 x {params_per_gauss} 参数"
          f" = {n_gauss * params_per_gauss:,} 参数")
    print(f"            磁盘 {ckpt_bytes / 1e6:.2f} MB (point_cloud.pickle)")
    print(f"教师体积  : {n_vox:,} 体素 (256^3) x 1 参数 = {n_vox:,} 参数")
    print(f"            磁盘 {teacher_bytes / 1e6:.2f} MB (teacher_vol.npy)")
    print(f"压缩比    : 参数 {ratio_param:.1f}x,  磁盘 {ratio_bytes:.1f}x")

    print("\n" + "=" * 66)
    print(f"[2] 新视角渲染速度（{k_gs} 视角 x 512x512 探测器）")
    print("=" * 66)
    print(f"3DGS  批量 {k_gs} 视角 : {t_gs_total * 1e3:8.1f} ms   "
          f"({t_gs_total / k_gs * 1e3:6.2f} ms/视角)")
    print(f"教师  批量 {k_gs} 视角 : {t_teacher_total * 1e3:8.1f} ms   "
          f"({t_teacher_total / k_gs * 1e3:6.2f} ms/视角)")
    print(f"3DGS  单视角          : {t_gs_one * 1e3:8.1f} ms")
    print(f"教师  单视角          : {t_teacher_one * 1e3:8.1f} ms")
    print(f"加速比（单视角）     : {speedup_one:.1f}x")
    print(f"加速比（批量）       : {speedup_batch:.1f}x")

    result = {
        "case": args.case,
        "suffix": args.suffix,
        "iter": loaded_iter,
        "k": k_gs,
        "storage": {
            "student_n_gaussians": n_gauss,
            "student_n_params": n_gauss * params_per_gauss,
            "student_bytes": ckpt_bytes,
            "teacher_n_voxels": n_vox,
            "teacher_bytes": teacher_bytes,
            "param_ratio_teacher_over_student": round(ratio_param, 2),
            "byte_ratio_teacher_over_student": round(ratio_bytes, 2),
        },
        "render_ms": {
            "student_batch_total": round(t_gs_total * 1e3, 2),
            "student_per_view": round(t_gs_total / k_gs * 1e3, 3),
            "student_single": round(t_gs_one * 1e3, 3),
            "teacher_batch_total": round(t_teacher_total * 1e3, 2),
            "teacher_per_view": round(t_teacher_total / k_gs * 1e3, 3),
            "teacher_single": round(t_teacher_one * 1e3, 3),
            "speedup_single": round(speedup_one, 2),
            "speedup_batch": round(speedup_batch, 2),
        },
        "query_ms": {"student_voxelization": None, "teacher": 0.0},
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    out_json = os.path.join(OUT_DIR, "p1_5_benchmark.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    # ============ 4. 3DGS 的代价：体积查询（体素化，最后执行 + 兜底）============
    scanner_cfg = scene.scanner_cfg
    t_query = None
    try:
        with torch.no_grad():
            _ = query(gaussians, scanner_cfg["offOrigin"], scanner_cfg["nVoxel"],
                      scanner_cfg["sVoxel"], pipe)         # warmup
            torch.cuda.synchronize()
            t0 = time()
            _ = query(gaussians, scanner_cfg["offOrigin"], scanner_cfg["nVoxel"],
                      scanner_cfg["sVoxel"], pipe)
            torch.cuda.synchronize()
            t_query = time() - t0
    except Exception as e:
        print(f"\n[warn] 3DGS 体素化 query() 失败（记为 N/A）: {e}")

    print("\n" + "=" * 66)
    print("[3] 3DGS 的代价：体积查询（256^3 体素化）")
    print("=" * 66)
    if t_query is not None:
        print(f"3DGS  query() 体素化 : {t_query * 1e3:8.1f} ms")
        result["query_ms"]["student_voxelization"] = round(t_query * 1e3, 2)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
    else:
        print("3DGS  query() 体素化 : N/A（CUDA 错误，见上方 warn）")
    print("教师（输出即体积）   :      0.0 ms")

    print("\n" + "=" * 66)
    print("如何写进论文（P1-5 的诚实表述）")
    print("=" * 66)
    print("3DGS 学生以约 2.8 dB 的重建质量代价（34.44 vs 38.87 dB），换取：")
    print(f"  (a) {ratio_param:.1f}x 更紧凑的表示（{n_gauss:,} 高斯 vs {n_vox:,} 体素）—— 头号卖点；")
    print(f"  (b) 单视角渲染 {speedup_one:.1f}x 更快（{t_gs_one * 1e3:.1f} ms vs "
          f"{t_teacher_one * 1e3:.1f} ms）—— 适合按需单视角合成；")
    print("  (c) 可对任意角度做可微渲染/连续查询。")
    print(f"\n注意（务必如实写）：批量渲染 3DGS 反而慢 {speedup_batch:.2f}x"
          f"（TIGRE 批量 {t_teacher_total / k_gs * 1e3:.2f} ms/视角 vs "
          f"3DGS {t_gs_total / k_gs * 1e3:.2f} ms/视角）。")
    print("所以论文应 claim「紧凑 + 低单视角延迟」，而非「更快的前向投影」。")
    print(f"\n结果已写入 {out_json}")


if __name__ == "__main__":
    main()
