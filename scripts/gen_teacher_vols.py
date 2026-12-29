"""
用训练好的教师网络（FBP→U-Net, 2.5D）对椎骨做整卷重建，生成教师体积。

输入  = data/{case}/fbp_25v.npy（25 视角 FDK 重建，256³, [0,1]）
输出  = data/{case}_25v/teacher_vol.npy（干净体积，256³, [0,1]）
        供 gen_pkd_data.py 前向投影生成 360 张伪投影。

同时统计每个 case 的教师重建 PSNR（相对真实 vol_gt.npy），
写入 output/teacher/teacher_vols_psnr.json —— 这是 PKD 能达到的上界参考。

Usage:
    python scripts/gen_teacher_vols.py --case s0014_L1
    python scripts/gen_teacher_vols.py --split test --limit 5
    python scripts/gen_teacher_vols.py --split test          # 全部 test 椎骨
"""
import os
import re
import json
import argparse
import numpy as np
import torch
from tqdm import tqdm

from train_teacher import UNet, reconstruct, PROJ_ROOT, DATA_DIR, OUT_DIR

BEST_PT = os.path.join(OUT_DIR, "best.pt")
PAT = re.compile(r"^(s\d+)_(L\d+)$")  # 纯椎骨目录


def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(1.0 / mse)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default=None, help="单个椎骨，如 s0014_L1")
    parser.add_argument("--split", default=None, help="train/val/test，处理该划分全部椎骨")
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 个（0=全部）")
    parser.add_argument("--force", action="store_true", help="覆盖已存在的 teacher_vol.npy")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--views", type=int, default=25, help="视角数（视角消融用）")
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"

    # 组装 case 列表
    if args.case:
        cases = [args.case]
    elif args.split:
        with open(os.path.join(DATA_DIR, "split.json"), encoding="utf-8") as f:
            split = json.load(f)
        cases = [f"{p}_{v}" for p, v in split["samples"][args.split]]
    else:
        cases = sorted(d for d in os.listdir(DATA_DIR)
                       if PAT.match(d)
                       and os.path.exists(os.path.join(DATA_DIR, d, f"fbp_{args.views}v.npy"))
                       and os.path.exists(os.path.join(DATA_DIR, d, "vol_gt.npy")))
    if args.limit > 0:
        cases = cases[:args.limit]

    if not os.path.exists(BEST_PT):
        raise FileNotFoundError(f"未找到教师权重 {BEST_PT}，请先运行 train_teacher.py。")

    model = UNet(in_ch=3, out_ch=1, base=32).to(device)
    model.load_state_dict(torch.load(BEST_PT, map_location=device))
    model.eval()

    results = {}
    done = skip = fail = 0
    fbp_name = f"fbp_{args.views}v.npy"
    for c in tqdm(cases, desc="教师重建", ncols=90):
        src = os.path.join(DATA_DIR, c)                       # 纯椎骨目录，含 fbp_{N}v.npy
        view_dir = os.path.join(DATA_DIR, f"{c}_{args.views}v")  # gen_views.py 生成的视角目录
        out_path = os.path.join(view_dir, "teacher_vol.npy")

        if not os.path.exists(os.path.join(src, fbp_name)):
            fail += 1
            tqdm.write(f"  [FAIL] {c}: 缺 {fbp_name}")
            continue
        if not os.path.isdir(view_dir):
            fail += 1
            tqdm.write(f"  [FAIL] {c}: 缺 {c}_{args.views}v 目录，请先运行 gen_views.py --case {c} --views {args.views}")
            continue
        if os.path.exists(out_path) and not args.force:
            skip += 1
            continue

        try:
            pred, gt = reconstruct(model, src, in_ch=3, device=device, batch=32,
                                   fbp_name=fbp_name)
            pred = np.clip(pred, 0, 1)
            np.save(out_path, pred.astype(np.float32))
            p = psnr(pred, gt)
            results[c] = p
            done += 1
            tqdm.write(f"  {c}: teacher PSNR {p:.2f} dB")
        except Exception as e:
            fail += 1
            tqdm.write(f"  [FAIL] {c}: {e}")

    # 汇总
    if results:
        vals = list(results.values())
        print(f"\n完成: 生成 {done}, 跳过(已存在) {skip}, 失败 {fail}")
        print(f"教师体积 PSNR 均值 {np.mean(vals):.2f} +/- {np.std(vals):.2f} dB  ({len(vals)} 样本)")
        out_json = os.path.join(OUT_DIR, "teacher_vols_psnr.json")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump({"mean": float(np.mean(vals)), "std": float(np.std(vals)),
                       "per_sample": results}, f, indent=2)
        print(f"已写入 {out_json}")
    else:
        print(f"完成: 生成 {done}, 跳过(已存在) {skip}, 失败 {fail}")


if __name__ == "__main__":
    main()
