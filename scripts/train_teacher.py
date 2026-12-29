"""
教师网络训练：FBP → 干净体积（2.5D U-Net，FBPConvNet 思路）。

输入 = 25 视角 FDK 重建体积 fbp_25v.npy（256³, [0,1]）
目标 = 真值体积 vol_gt.npy（256³, [0,1]）
网络 = 2.5D U-Net（3 张相邻轴向切片作为输入通道 → 预测中心切片）

训练/验证/测试样本由 data/split.json 决定（按病人划分，防泄漏）。
最终在 test 划分上报告 3D PSNR 均值±标准差，用于对比 3DGS 学生基线的 ~32 dB。

Usage:
    python scripts/train_teacher.py                       # 完整训练
    python scripts/train_teacher.py --epochs 1 --steps 10 --max-train 4 --max-val 2   # 冒烟测试
"""
import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJ_ROOT, "data")
OUT_DIR = os.path.join(PROJ_ROOT, "output", "teacher")


# ---------------- 网络 ----------------
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, base=32):
        super().__init__()
        self.enc1 = DoubleConv(in_ch, base)
        self.enc2 = DoubleConv(base, base * 2)
        self.enc3 = DoubleConv(base * 2, base * 4)
        self.enc4 = DoubleConv(base * 4, base * 8)
        self.bottleneck = DoubleConv(base * 8, base * 16)
        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2)
        self.dec4 = DoubleConv(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = DoubleConv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = DoubleConv(base * 2, base)
        self.out = nn.Conv2d(base, out_ch, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        e4 = self.enc4(F.max_pool2d(e3, 2))
        b = self.bottleneck(F.max_pool2d(e4, 2))
        d4 = self.dec4(torch.cat([self.up4(b), e4], 1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.out(d1)


# ---------------- 数据 ----------------
class SliceDataset(Dataset):
    """随机采样轴向切片（3 通道上下文），带内存缓存避免反复读磁盘。"""

    def __init__(self, samples, in_ch=3, cache_size=16):
        self.items = []
        for p, v in samples:
            base = os.path.join(DATA_DIR, f"{p}_{v}")
            if os.path.exists(os.path.join(base, "fbp_25v.npy")) and \
               os.path.exists(os.path.join(base, "vol_gt.npy")):
                self.items.append(base)
        self.in_ch = in_ch
        self.cache_size = min(cache_size, len(self.items))
        self.cache = {}
        self.refresh()

    def refresh(self):
        """随机加载 cache_size 个完整体积进内存，每个 epoch 换一批。"""
        self.cache = {}
        chosen = np.random.choice(self.items, self.cache_size, replace=False)
        for base in chosen:
            fbp = np.load(os.path.join(base, "fbp_25v.npy"))
            gt = np.load(os.path.join(base, "vol_gt.npy"))
            self.cache[base] = (fbp, gt)

    def __len__(self):
        return len(self.items) * 32  # 每个样本 32 个随机切片/epoch

    def __getitem__(self, idx):
        keys = list(self.cache.keys())
        fbp, gt = self.cache[keys[np.random.randint(len(keys))]]
        D = fbp.shape[0]
        z = np.random.randint(D)
        half = self.in_ch // 2
        zs = [min(max(z + dz, 0), D - 1) for dz in range(-half, half + 1)]
        x = np.stack([fbp[zz] for zz in zs]).astype(np.float32)  # (in_ch, H, W)
        y = gt[z:z + 1].astype(np.float32)  # (1, H, W)
        return torch.from_numpy(x), torch.from_numpy(y)


def reconstruct(model, base, in_ch, device, batch=32, fbp_name="fbp_25v.npy"):
    """整卷重建（批量，吃满 GPU），返回 (pred, gt)，均为 (D,H,W) float32 numpy。"""
    fbp = np.load(os.path.join(base, fbp_name))
    gt = np.load(os.path.join(base, "vol_gt.npy"))
    D, H, W = fbp.shape
    half = in_ch // 2
    # 用 edge 填充构造 (D, in_ch, H, W) 的上下文，避免逐切片循环
    padded = np.pad(fbp, ((half, half), (0, 0), (0, 0)), mode="edge")
    ctx = np.stack([padded[z:z + D] for z in range(in_ch)], axis=1)
    out = np.zeros((D, H, W), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for i in range(0, D, batch):
            x = torch.from_numpy(ctx[i:i + batch]).to(device)
            out[i:i + batch] = model(x)[:, 0].cpu().numpy()
    return out, gt


def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(1.0 / mse)


def evaluate(model, samples, in_ch, device, batch=32):
    psnrs = []
    for p, v in samples:
        base = os.path.join(DATA_DIR, f"{p}_{v}")
        if not os.path.exists(os.path.join(base, "fbp_25v.npy")):
            continue
        pred, gt = reconstruct(model, base, in_ch, device, batch)
        psnrs.append(psnr(pred, gt))
    return float(np.mean(psnrs)), float(np.std(psnrs)), psnrs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--steps", type=int, default=300, help="每 epoch 训练步数")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--in-ch", type=int, default=3)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--max-train", type=int, default=0, help="限制训练样本数（0=全部）")
    parser.add_argument("--max-val", type=int, default=0, help="限制验证样本数（0=全部）")
    parser.add_argument("--val-every", type=int, default=5, help="每 N 个 epoch 验证一次")
    parser.add_argument("--val-batch", type=int, default=32)
    parser.add_argument("--cache-size", type=int, default=16, help="内存缓存的体积数")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(DATA_DIR, "split.json"), encoding="utf-8") as f:
        split = json.load(f)

    train_s = split["samples"]["train"]
    val_s = split["samples"]["val"]
    test_s = split["samples"]["test"]
    if args.max_train:
        train_s = train_s[:args.max_train]
    if args.max_val:
        val_s = val_s[:args.max_val]

    print(f"train样本 {len(train_s)}, val样本 {len(val_s)}, test样本 {len(test_s)}",
          flush=True)

    ds = SliceDataset(train_s, in_ch=args.in_ch, cache_size=args.cache_size)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0,
                    pin_memory=True)

    model = UNet(in_ch=args.in_ch, out_ch=1, base=args.base).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_val = -1
    for ep in range(1, args.epochs + 1):
        ds.refresh()
        model.train()
        tl = 0.0
        it = iter(dl)
        for _ in range(args.steps):
            x, y = next(it)
            x, y = x.to(args.device), y.to(args.device)
            opt.zero_grad()
            loss = F.l1_loss(model(x), y)
            loss.backward()
            opt.step()
            tl += loss.item()
        sched.step()

        if ep % args.val_every == 0 or ep == args.epochs:
            val_mean, val_std, _ = evaluate(model, val_s, args.in_ch,
                                            args.device, args.val_batch)
            tag = ""
            if val_mean > best_val:
                best_val = val_mean
                tag = " *"
                torch.save(model.state_dict(), os.path.join(OUT_DIR, "best.pt"))
            print(f"epoch {ep:3d}  loss {tl / args.steps:.4f}  "
                  f"val PSNR {val_mean:.2f}+/-{val_std:.2f}{tag}", flush=True)
        else:
            print(f"epoch {ep:3d}  loss {tl / args.steps:.4f}", flush=True)

    # 最终测试
    model.load_state_dict(torch.load(os.path.join(OUT_DIR, "best.pt")))
    test_mean, test_std, test_psnrs = evaluate(model, test_s, args.in_ch,
                                               args.device, args.val_batch)
    print(f"\n===== TEST 结果 =====\nPSNR {test_mean:.2f} +/- {test_std:.2f} dB  "
          f"({len(test_psnrs)} 样本)", flush=True)
    verdict = "PASS: 教师达标 (>=32)" if test_mean >= 32 else "FAIL: 教师未达标 (<32)"
    print(f"3DGS 学生基线参考: ~32.3 dB   =>   {verdict}", flush=True)

    res = {"test_psnr_mean": test_mean, "test_psnr_std": test_std,
           "best_val_psnr": best_val, "per_sample": test_psnrs}
    with open(os.path.join(OUT_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"结果已写入 {os.path.join(OUT_DIR, 'results.json')}", flush=True)


if __name__ == "__main__":
    main()
