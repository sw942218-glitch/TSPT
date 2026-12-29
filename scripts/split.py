"""
按病人划分 train/val/test（默认 70/15/15），固定随机种子，可复现。

只统计 data/ 下实际含 vol_gt.npy 的纯椎骨目录（sNNNN_LN 格式），
同一病人的所有椎骨保证落在同一划分，避免数据泄漏。

Usage:
    python scripts/split.py --ratio 70,15,15 --seed 42
输出:
    data/split.json    {"seed":.., "patients":{pid:split}, "samples":{split:[[pid,vert],..]}}
"""
import os
import re
import json
import argparse
import numpy as np

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJ_ROOT, "data")

PAT = re.compile(r"^(s\d+)_(L\d+)$")  # 只匹配纯椎骨目录，排除 *_25v / *_pkd 等


def list_samples():
    samples = []  # list of (patient, vertebra)
    for d in sorted(os.listdir(DATA_DIR)):
        m = PAT.match(d)
        if not m:
            continue
        if os.path.exists(os.path.join(DATA_DIR, d, "vol_gt.npy")):
            samples.append((m.group(1), m.group(2)))
    return samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ratio", default="70,15,15")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    r = [int(x) for x in args.ratio.split(",")]
    assert len(r) == 3 and sum(r) == 100, "--ratio 需为 3 个整数且和为 100"

    samples = list_samples()
    patients = sorted({p for p, _ in samples})
    n = len(patients)

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(patients)

    n_train = round(n * r[0] / 100)
    n_val = round(n * r[1] / 100)
    n_test = n - n_train - n_val

    train_p = set(perm[:n_train])
    val_p = set(perm[n_train:n_train + n_val])
    test_p = set(perm[n_train + n_val:])

    patient_split = {}
    split_samples = {"train": [], "val": [], "test": []}
    for p, v in samples:
        s = "train" if p in train_p else ("val" if p in val_p else "test")
        patient_split[p] = s
        split_samples[s].append([p, v])

    out = {
        "seed": args.seed,
        "ratio": args.ratio,
        "n_patients": n,
        "n_samples": len(samples),
        "counts": {k: len(v) for k, v in split_samples.items()},
        "patients": patient_split,
        "samples": split_samples,
    }

    out_path = os.path.join(DATA_DIR, "split.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"病人总数: {n}, 椎骨样本总数: {len(samples)}")
    print(f"划分: train={n_train}病人/{len(split_samples['train'])}样本, "
          f"val={n_val}/{len(split_samples['val'])}, test={n_test}/{len(split_samples['test'])}")
    print(f"已写入: {out_path}")


if __name__ == "__main__":
    main()
