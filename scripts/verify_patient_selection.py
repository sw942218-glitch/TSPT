"""
数据筛选审计脚本（投稿备查）—— 验证"75 名患者 = 按 case ID 升序前 75 个含非空腰椎的病例"

【用途】论文 Methods 披露：75 名患者 = 按 case ID 升序、前 75 个含 ≥1 个非空腰椎分割掩码的
TotalSegmentator 病例（874/1228 病例含腰椎）。本脚本可复现该口径，供审稿备查。

【背景】TotalSegmentator 的 1228 例中，头部/颈部/胸部 CT 无腰椎，其 vertebrae_L*.nii.gz
掩码为空（全零）。数据提取脚本 01_extract_vertebra.py 按字母序遍历、跳过空掩码，
故实际留存的 75 名患者恰为"前 75 个有腰椎的病例"。

【对应审稿意见】审稿意见_独立审核_v2.md 的 m5："874/1228 含腰椎"与"first 75"属作者自述、
需留档筛选脚本备查 —— 本脚本即为该存档。

【用法】python verify_patient_selection.py   （需 nibabel，r2_gaussian 环境）
"""
import os
import json
import numpy as np
import nibabel as nib

DATA_DIR = r"D:\CT\data"
SPLIT_PATH = r"D:\CT\PKD\spine_ct_recon\data\split.json"
N_SELECT = 75
LUMBAR = ["L1", "L2", "L3", "L4", "L5"]


def has_lumbar(case_dir):
    """该 case 是否含 ≥1 个非空腰椎分割掩码。"""
    seg = os.path.join(case_dir, "segmentations")
    if not os.path.isdir(seg):
        return False
    for lv in LUMBAR:
        p = os.path.join(seg, f"vertebrae_{lv}.nii.gz")
        if os.path.exists(p) and np.asarray(nib.load(p).get_fdata()).sum() > 0:
            return True
    return False


def main():
    cases = sorted(d for d in os.listdir(DATA_DIR)
                   if d.startswith("s") and os.path.isdir(os.path.join(DATA_DIR, d)))
    lumbar = [c for c in cases if has_lumbar(os.path.join(DATA_DIR, c))]
    first75 = set(lumbar[:N_SELECT])

    with open(SPLIT_PATH, encoding="utf-8") as f:
        split = json.load(f)
    patients = set(split["patients"].keys())

    print(f"TotalSegmentator 总病例数: {len(cases)}")
    print(f"含 >=1 非空腰椎的病例数: {len(lumbar)}")
    print(f"前 {N_SELECT} 个有腰椎的病例 == split.json 的 {len(patients)} 名患者: "
          f"{first75 == patients}")
    if first75 != patients:
        print("  只在 split.json:", sorted(patients - first75))
        print("  只在前75腰椎:", sorted(first75 - patients))
    else:
        print("=> 结论：75 名患者 = 按 case ID 升序前 75 个含非空腰椎的病例（可复现，供审稿备查）。")


if __name__ == "__main__":
    main()
