"""
4.4：给 3x2 消融矩阵补 SD 与配对差值 95% CI。

数据来源（均 20 椎体子集 s0014/s0022/s0024/s0028）：
- final_results.json    baseline(GT 25v), pkd(TSPT 360), fbp360(FDK 360), fdk, teacher
- matrix_ablation.json  fbp25(FDK 25v), fbp360(FDK 360)
- p0_ablation.json      pkd_25(教师源 25v=25-denoised), gt360(GT 360v=360-GT)
"""
import json
import os
import numpy as np
from scipy import stats

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "output")

final = json.load(open(os.path.join(OUT, "final_results.json"), encoding="utf-8"))["per_case"]
matrix = json.load(open(os.path.join(OUT, "matrix_ablation.json"), encoding="utf-8"))["results"]
p0 = json.load(open(os.path.join(OUT, "p0_ablation.json"), encoding="utf-8"))["results"]


def norm_matrix(k):
    # sXXXX_LX_25v_fbp25 -> sXXXX_LX
    for suf in ("_25v_fbp25", "_25v_fbp360"):
        if k.endswith(suf):
            return k[: -len(suf)]
    return None


def norm_p0(k):
    for suf in ("_25v_pkd_25", "_25v_gt360"):
        if k.endswith(suf):
            return k[: -len(suf)]
    return None


verts = sorted(final.keys())  # 20 椎体，按名字
rows = {}
for v in verts:
    fbp25 = None
    fbp360 = None
    for k, val in matrix.items():
        if norm_matrix(k) == v:
            if k.endswith("_25v_fbp25"):
                fbp25 = val["psnr"]
            elif k.endswith("_25v_fbp360"):
                fbp360 = val["psnr"]
    pkd25 = None
    for k, val in p0.items():
        if norm_p0(k) == v and k.endswith("_25v_pkd_25"):
            pkd25 = val["psnr"]
    gt360 = None
    for k, val in p0.items():
        if norm_p0(k) == v and k.endswith("_25v_gt360"):
            gt360 = val["psnr"]
    rows[v] = {
        "fbp25": fbp25, "fbp360": fbp360,
        "pkd25": pkd25, "pkd360": final[v]["pkd"],
        "gt25": final[v]["baseline"], "gt360": gt360,
    }

print("椎体数:", len(rows))
# 检查缺失
for v, d in rows.items():
    missing = [k for k, val in d.items() if val is None]
    if missing:
        print("缺失:", v, missing)

cells = {
    "FDK→25": "fbp25", "FDK→360": "fbp360",
    "25-denoised": "pkd25", "TSPT": "pkd360",
    "3DGS baseline": "gt25", "360-GT": "gt360",
}

print("\n=== 每格 mean ± SD (ddof=1, n=20) ===")
means = {}
for label, key in cells.items():
    vals = np.array([rows[v][key] for v in verts], dtype=float)
    means[label] = (float(vals.mean()), float(vals.std(ddof=1)))
    print(f"{label:14s} {vals.mean():6.2f} ± {vals.std(ddof=1):.2f}")

print("\n=== 配对差值 (25→360, 同一椎体配对, n=20) ===")
pairs = [
    ("FDK 源: 25→360", "fbp360", "fbp25"),
    ("教师源: 25→360", "pkd360", "pkd25"),
    ("GT 源: 25→360", "gt360", "gt25"),
]
tcrit = stats.t.ppf(0.975, df=19)
for label, a, b in pairs:
    da = np.array([rows[v][a] for v in verts], dtype=float)
    db = np.array([rows[v][b] for v in verts], dtype=float)
    diff = da - db
    m = diff.mean()
    sd = diff.std(ddof=1)
    ci = tcrit * sd / np.sqrt(20)
    t, p = stats.ttest_rel(da, db)
    print(f"{label:18s} {m:+5.2f} ± {sd:.2f} dB   95%CI [{m-ci:+.2f}, {m+ci:+.2f}]  "
          f"paired t={t:.2f}, p={p:.2e}")

# 交互效应提示：三种源的 25→360 增益是否不同（重复测量单向 ANOVA 的差值）
print("\n=== 交互效应(探索性): 三源增益差值的重复测量 ANOVA ===")
d_fdk = np.array([rows[v]["fbp360"] - rows[v]["fbp25"] for v in verts])
d_tea = np.array([rows[v]["pkd360"] - rows[v]["pkd25"] for v in verts])
d_gt = np.array([rows[v]["gt360"] - rows[v]["gt25"] for v in verts])
f, p = stats.f_oneway(d_fdk, d_tea, d_gt)
print(f"F(2,57)={f:.2f}, p={p:.2e}  (注意: 差值含跨椎体相关性，此 ANOVA 仅作粗略提示)")
