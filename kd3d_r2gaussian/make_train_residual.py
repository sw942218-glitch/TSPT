"""
量化学生对自身训练投影的拟合残差（评审 §3-4 / §5-8 的 "practical plateau" 关键证据）。

做法：加载已训练的 R²-Gaussian 学生（point_cloud.pickle），用可微光栅器在 360 个
训练角度渲染投影，与训练伪投影（proj_train）比投影域 PSNR / RMSE。

    残差小  -> 学生贴合了自己的训练投影，缺口来自教师残差/前向模型不一致；
    残差大  -> 表示容量或优化未收敛。

用法（必须在 kd3d_r2gaussian 目录下，用 r2_gaussian 环境）：
    python make_train_residual.py --case s0014_L1
    python make_train_residual.py --case s0014_L1 --iter 30000 --quiet
"""
import os
import sys
import io
import argparse
import contextlib

import numpy as np
import torch

# 让 CUDA 扩展（simple_knn / xray rasterizer）可导入
sys.path.insert(0, "./submodules/simple-knn")
sys.path.insert(0, "./submodules/xray-gaussian-rasterization-voxelization")
sys.path.insert(0, ".")

from r2_gaussian.arguments import ModelParams, PipelineParams
from r2_gaussian.dataset import Scene
from r2_gaussian.gaussian import GaussianModel, render


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="s0014_L1", help="椎体名，如 s0014_L1")
    ap.add_argument("--iter", type=int, default=30000, help="迭代轮数，默认 30000")
    ap.add_argument("--source_path", default=None, help="数据目录（含 meta_data.json 与 proj_train），默认自动推导")
    ap.add_argument("--model_path", default=None, help="模型目录（含 point_cloud/iteration_*/point_cloud.pickle）")
    ap.add_argument("--quiet", action="store_true", help="抑制场景加载的进度打印")
    args = ap.parse_args()

    HERE = os.path.dirname(os.path.abspath(__file__))   # kd3d_r2gaussian
    TPST = os.path.dirname(HERE)                        # D:\CT\TPST
    source_path = args.source_path or os.path.join(TPST, "spine_ct_recon", "data", f"{args.case}_25v_pkd")
    model_path = args.model_path or os.path.join(TPST, "output", f"exp_{args.case}_25v_pkd")
    pickle_path = os.path.join(model_path, "point_cloud", f"iteration_{args.iter}", "point_cloud.pickle")

    assert os.path.exists(source_path), f"数据目录不存在: {source_path}"
    assert os.path.exists(pickle_path), f"模型 pickle 不存在: {pickle_path}"

    # 用默认参数构造 ModelParams / PipelineParams
    parser = argparse.ArgumentParser()
    lp = ModelParams(parser)
    pp = PipelineParams(parser)
    _a = parser.parse_args([])
    dataset = lp.extract(_a)
    pipe = pp.extract(_a)
    dataset.source_path = os.path.abspath(source_path)
    dataset.model_path = os.path.abspath(model_path)

    # 加载场景（360 个训练相机 + 训练投影 + scanner 配置）
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf if args.quiet else sys.stdout):
        scene = Scene(dataset, shuffle=False)

    # 加载训练好的高斯基元
    gaussians = GaussianModel()
    gaussians.load_ply(pickle_path)

    train_cams = scene.getTrainCameras()
    psnrs, rmses = [], []
    with torch.no_grad():
        for i, cam in enumerate(train_cams):
            pkg = render(cam, gaussians, pipe)
            rendered = pkg["render"].squeeze().cpu().numpy()   # (H, W)
            gt = cam.original_image.squeeze().cpu().numpy()    # (H, W)
            gmax = float(gt.max())
            mse = float(np.mean((rendered - gt) ** 2))
            psnr = 10.0 * np.log10((gmax ** 2) / mse) if mse > 0 else float("inf")
            psnrs.append(psnr)
            rmses.append(float(np.sqrt(mse)))
            if not args.quiet and (i + 1) % 90 == 0:
                print(f"  {i+1}/{len(train_cams)} 投影已处理")

    psnrs = np.array(psnrs)
    rmses = np.array(rmses)
    case_name = os.path.basename(model_path)
    if case_name.startswith("exp_"):
        case_name = case_name[4:]
    print(f"\n=== {case_name} 学生训练投影残差（iteration {args.iter}）===")
    print(f"  训练投影数: {len(psnrs)}")
    print(f"  投影域 PSNR: {psnrs.mean():.2f} ± {psnrs.std():.2f} dB  (min {psnrs.min():.2f}, max {psnrs.max():.2f})")
    print(f"  投影域 RMSE: {rmses.mean():.6f} ± {rmses.std():.6f}")


if __name__ == "__main__":
    main()
