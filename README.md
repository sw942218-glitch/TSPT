# TSPT: Teacher-Synthesized Pseudo-Projection Training for Sparse-View Cone-Beam CT

本仓库是论文 **"Teacher-synthesized pseudo-projections for sparse-view cone-beam CT: a controlled study of source quality and view density"** 的代码实现。

## 方法概述

稀疏视角（25 视角）锥束 CT 重建是一个病态逆问题。本方法（TSPT）用**跨患者训练的 2.5D U-Net 教师**先对 25 视角 FDK 重建体积去噪，再用 **TIGRE 前向投影**把去噪体积合成 **360 张伪投影**，最后用这些伪投影训练一个**逐椎体的 R²-Gaussian 学生**。

核心发现：
- 视角密度是增益的直接来源，去噪源是"使能条件"而非"主导贡献"（去噪源在 25/360 视角都比 GT 源低 0.41 / 1.60 dB）；
- 投影监督下 R²-Gaussian 存在一个**实用平台（practical plateau）**，360-GT oracle 仍比体素教师低 2.83 dB，且加倍训练只提高 3D PSNR 0.22 dB（n=20；单椎体 +0.21 dB）。

## 环境依赖

| 项 | 版本 |
|---|---|
| 操作系统 | Windows 11 |
| GPU | NVIDIA GeForce RTX 5060 Laptop, 8 GB |
| CUDA | 12.8 |
| Python | 3.9.25 |
| PyTorch | 2.8.0+cu128 |
| TIGRE | 2.2.0 (PyTIGRE) |

其余依赖见 `kd3d_r2gaussian/requirements.txt`。

## 数据

使用 **TotalSegmentator v2**（117 结构 / 1228 CT 图像），Zenodo DOI：`10.5281/zenodo.10047292`，许可证 CC BY 4.0。

复现者请自行从 Zenodo 下载数据，无需随仓库上传。

## 目录结构

```
.
├── configs/                  # TIGRE 扫描几何与实验配置
├── scripts/                  # 数据预处理、教师训练、伪投影生成、评估脚本
├── kd3d_r2gaussian/          # R²-Gaussian 代码（含 train.py 学生训练）
└── split.json                # 患者划分（75 患者 = 52 train / 11 val / 12 test，seed 42）
```

## 复现流程

1. **提取椎体**：`scripts/01_extract_vertebra.py`
2. **生成投影**：`scripts/gen_views.py`、`scripts/gen_gt_proj.py`、`scripts/gen_fbp_proj.py`
3. **训练教师**：`scripts/train_teacher.py`（2.5D U-Net）
4. **教师推理**：`scripts/gen_teacher_vols.py`（去噪体积）
5. **生成伪投影**：`scripts/gen_pkd_data.py`（TSPT 数据，默认带 Poisson+Gaussian 噪声）
6. **FDK / ASD-POCS 基线**：`scripts/make_fbp.py`、`scripts/make_asdpocs.py`
7. **训练学生**：`kd3d_r2gaussian/train.py`
8. **评估**：`scripts/collect_results.py`、`scripts/make_foreground_metrics.py`、`scripts/make_ablation_stats.py`

> 详细步骤见 `TPST/论文文档/安装运行流程.md` 与 `TPST/论文文档/实验步骤汇总.md`（如已一并上传）。

## 教师代码说明

论文使用的教师是 **`scripts/train_teacher.py`**（2.5D U-Net：输入 3 个相邻轴向切片、预测中心切片）。`kd3d_r2gaussian/` 下的 `cnn_pretrain.py` 与 `train_with_distillation.py` 是**早期探索的 3D 投影→体积 CNN（已废弃，未用于论文）**，复现时请勿将二者当作教师。

## 外部依赖（submodules）

`kd3d_r2gaussian/submodules/` 中的 CUDA 扩展（simple-knn、xray-gaussian-rasterization-voxelization 等）来自外部仓库，本仓库以源码形式包含；如需重新获取请参考 R²-Gaussian 官方仓库。

## 引用

如使用本代码，请引用：

> Wang Y, Xie F. Teacher-synthesized pseudo-projections for sparse-view cone-beam CT: a controlled study of source quality and view density. *Medical Engineering & Physics*（投稿中）.

R²-Gaussian 方法请同时引用：

> Zha R, Lin TJ, Cai Y, et al. R²-Gaussian: Rectifying Radiative Gaussian Splatting for Tomographic Reconstruction. *Advances in Neural Information Processing Systems (NeurIPS)*, 2024.
