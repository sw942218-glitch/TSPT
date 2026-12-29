"""
训练前预检（供 run_exp.py 与 run_functional_test.py 复用）。

对应论文 5.6.1「功能测试」的三类检查：
  1. 数据目录存在，且含 vol_gt.npy（GT 源）
  2. meta_data.json 可读，proj_train 磁盘数量与记录一致（投影完整）
  3. 扫描几何与 configs/default.yaml 一致（FDK 源 / 教师源 / GT 源使用相同坐标系）

用法：
    python scripts/preflight.py --data s0014_L1_25v s0014_L1_25v_pkd

退出码：任一数据目录检查失败返回 1。
"""
import os
import json
import argparse

import yaml

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # spine_ct_recon/
DATA_DIR = os.path.join(PROJ_ROOT, "data")
CONFIG = os.path.join(PROJ_ROOT, "configs", "default.yaml")

# 与「扫描几何 / 坐标系」相关的字段（mode / 探测器 / 扫描半径 / 体素 / 偏移）
GEO_KEYS = ("mode", "DSD", "DSO", "nDetector", "sDetector",
            "nVoxel", "sVoxel", "offOrigin", "offDetector")

# 项目实际使用过的视角数（主实验 25/360；消融 10/15/90/180/720）
KNOWN_VIEWS = {10, 15, 25, 90, 180, 360, 720}


def _close(a, b, tol=1e-6):
    """标量 / 列表的容差比较（应对 JSON 浮点表示误差）。"""
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b))
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return a == b


def load_scanner():
    """读取 configs/default.yaml 的 scanner 段（几何基准）。"""
    with open(CONFIG, encoding="utf-8") as f:
        return yaml.safe_load(f)["scanner"]


def check_data_dir_exists(data_name):
    """检查 1：数据目录存在且含 vol_gt.npy（GT 源）。返回 (ok, msgs)。"""
    data_path = os.path.join(DATA_DIR, data_name)
    if not os.path.isdir(data_path):
        return False, [f"  [FAIL] 数据目录不存在: {data_name}"]
    if os.path.isfile(os.path.join(data_path, "vol_gt.npy")):
        return True, ["  [OK] 数据目录存在，vol_gt.npy 存在"]
    return False, ["  [FAIL] 缺 vol_gt.npy（GT 源）"]


def check_projections(data_name):
    """检查 2：meta_data.json 可读 + proj_train 磁盘数量与记录一致（投影完整）。返回 (ok, msgs)。"""
    data_path = os.path.join(DATA_DIR, data_name)
    meta_path = os.path.join(data_path, "meta_data.json")
    if not os.path.isfile(meta_path):
        return False, ["  [FAIL] 缺 meta_data.json"]
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    proj_dir = os.path.join(data_path, "proj_train")
    n_disk = len(os.listdir(proj_dir)) if os.path.isdir(proj_dir) else 0
    n_meta = len(meta.get("proj_train", []))
    if n_disk == 0:
        return False, ["  [FAIL] proj_train 为空"]
    if n_disk != n_meta:
        return False, [f"  [FAIL] proj_train 磁盘数量({n_disk}) 与 meta_data.json 记录({n_meta}) 不一致"]
    if n_disk not in KNOWN_VIEWS:
        return False, [f"  [FAIL] 投影数量 {n_disk} 不在项目已知视角数集合 {sorted(KNOWN_VIEWS)}"]
    return True, [f"  [OK] 投影数量完整: {n_disk} 幅"]


def check_geometry(data_name, scanner=None):
    """检查 3：扫描几何与 configs/default.yaml 一致（FDK/教师/GT 三源同坐标系）。返回 (ok, msgs)。"""
    scanner = scanner if scanner is not None else load_scanner()
    meta_path = os.path.join(DATA_DIR, data_name, "meta_data.json")
    if not os.path.isfile(meta_path):
        return False, ["  [FAIL] 缺 meta_data.json"]
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    mscanner = meta.get("scanner", {})
    msgs = []
    ok = True
    for k in GEO_KEYS:
        if k not in mscanner:
            ok = False
            msgs.append(f"  [FAIL] meta_data.json 缺几何字段 {k}")
        elif not _close(scanner[k], mscanner[k]):
            ok = False
            msgs.append(f"  [FAIL] 几何字段 {k} 不一致: config={scanner[k]} vs meta={mscanner[k]}")
    if ok:
        msgs.append("  [OK] 扫描几何与 config 一致（FDK/教师/GT 同坐标系）")
    return ok, msgs


def check_data_dir(data_name, scanner=None, verbose=False):
    """预检单个数据目录（聚合 1-3 三项检查），返回 (ok: bool, msgs: list[str])。

    不加载大 .npy 体积，只做存在性 / 元数据 / 几何一致性检查（轻量，训练前可高频调用）。
    """
    scanner = scanner if scanner is not None else load_scanner()
    msgs = []
    ok = True
    for sub_ok, sub_msgs in (check_data_dir_exists(data_name),
                             check_projections(data_name),
                             check_geometry(data_name, scanner)):
        ok = ok and sub_ok
        msgs.extend(sub_msgs)
    if verbose:
        for m in msgs:
            print(m)
    return ok, msgs


def main():
    parser = argparse.ArgumentParser(description="训练前预检")
    parser.add_argument("--data", nargs="+", required=True, help="要预检的数据目录名")
    args = parser.parse_args()

    scanner = load_scanner()
    all_ok = True
    for d in args.data:
        print(f"[preflight] {d}")
        ok, msgs = check_data_dir(d, scanner, verbose=True)
        if not ok:
            all_ok = False
    print(f"[preflight] {'全部通过' if all_ok else '存在失败项'}")
    raise SystemExit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
