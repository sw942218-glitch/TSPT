"""
Step 1: Extract individual vertebrae from TotalSegmentator CT scans.
Uses segmentation masks to crop each vertebra to a compact 256^3 volume.

Usage:
    python scripts/01_extract_vertebra.py --case s0000 --vertebra L1
    python scripts/01_extract_vertebra.py --all --vertebra L1 --limit 10
"""
import nibabel as nib
import numpy as np
import os
import argparse
import SimpleITK as sitk
import yaml

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_ct_and_mask(case_dir, vertebra):
    """Load CT and vertebra segmentation mask."""
    ct = nib.load(os.path.join(case_dir, "ct.nii.gz"))
    ct_arr = np.asarray(ct.get_fdata(), dtype=np.float32)
    spacing = ct.header["pixdim"][1:4]  # (x, y, z)

    mask_path = os.path.join(case_dir, "segmentations", f"vertebrae_{vertebra}.nii.gz")
    if not os.path.exists(mask_path):
        return None, None, None

    mask = nib.load(mask_path)
    mask_arr = np.asarray(mask.get_fdata()) > 0
    return ct_arr, mask_arr, spacing


def crop_to_vertebra(ct_arr, mask_arr, pad_mm=10, spacing=None, target_shape=(256, 256, 256)):
    """Crop CT to vertebra region with padding, then resize to target_shape."""
    if mask_arr.sum() == 0:
        return None

    # Find bounding box in voxel coords
    zz, yy, xx = np.where(mask_arr)
    z_min, z_max = zz.min(), zz.max()
    y_min, y_max = yy.min(), yy.max()
    x_min, x_max = xx.min(), xx.max()

    # Add padding (in mm → voxels)
    if spacing is not None:
        pad_z = int(pad_mm / spacing[2])
        pad_y = int(pad_mm / spacing[1])
        pad_x = int(pad_mm / spacing[0])
    else:
        pad_z = pad_y = pad_x = 10

    z_min = max(0, z_min - pad_z)
    y_min = max(0, y_min - pad_y)
    x_min = max(0, x_min - pad_x)
    z_max = min(ct_arr.shape[0] - 1, z_max + pad_z)
    y_max = min(ct_arr.shape[1] - 1, y_max + pad_y)
    x_max = min(ct_arr.shape[2] - 1, x_max + pad_x)

    # Crop
    cropped = ct_arr[z_min:z_max+1, y_min:y_max+1, x_min:x_max+1]

    # Convert to SimpleITK for resampling
    img = sitk.GetImageFromArray(cropped)
    crop_size = img.GetSize()
    phys_size = [crop_size[i] * spacing[i] for i in range(3)]
    new_spacing = [phys_size[i] / target_shape[i] for i in range(3)]

    resampler = sitk.ResampleImageFilter()
    resampler.SetSize(target_shape[::-1])
    resampler.SetOutputSpacing(new_spacing)
    resampler.SetInterpolator(sitk.sitkLinear)
    resampled = resampler.Execute(img)

    arr = sitk.GetArrayFromImage(resampled)

    # Normalize to [0, 1] using bone window (-500, 1500 HU)
    arr = np.clip(arr, -500, 1500)
    arr = (arr + 500) / 2000  # [0, 1]
    return arr.astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default="s0000")
    parser.add_argument("--vertebra", default="L1", help="e.g., L1-L5, T1-T12, C1-C7")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--config", default=os.path.join(PROJ_ROOT, "configs/default.yaml"))
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f) if os.path.exists(args.config) else {}

    source_base = config.get("source", "e:/CT")
    output_base = config.get("output_dir", "e:/CT/spine_ct_recon/data")
    vertebra = args.vertebra

    if args.all:
        cases = sorted([d for d in os.listdir(source_base) if d.startswith("s0")])
        cases = cases[:args.limit]
    else:
        cases = [args.case]

    print(f"Extracting vertebrae {vertebra} from {len(cases)} case(s)")
    success = 0
    for case in cases:
        ct_arr, mask_arr, spacing = load_ct_and_mask(
            os.path.join(source_base, case), vertebra)
        if ct_arr is None:
            continue

        vol = crop_to_vertebra(ct_arr, mask_arr, spacing=spacing)
        if vol is None:
            continue

        out_dir = os.path.join(output_base, f"{case}_{vertebra}")
        os.makedirs(out_dir, exist_ok=True)
        np.save(os.path.join(out_dir, "vol_gt.npy"), vol)
        print(f"  {case}_{vertebra}: {vol.shape}, range=[{vol.min():.3f},{vol.max():.3f}]")
        success += 1

    print(f"Done: {success}/{len(cases)} succeeded")


if __name__ == "__main__":
    main()
