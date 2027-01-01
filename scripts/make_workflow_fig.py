"""重画 Fig 1（数据流程）与 Fig 2（TSPT 框架，竖向）。
- bbox 让方框自动贴合文字
- 箭头 zorder 设高，保证在方框之上
- Fig2 原生宽度 8 英寸（放论文约 9pt 字号，不重叠）
- x_T 下标
输出 image2.png / image3.png。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

BLUE = "#2c5f8a"
LIGHT = "#eef3fa"
GREEN = "#3a7d44"
GREENL = "#eef6ee"
ORANGE = "#c85a17"
ORANGEL = "#fff3e0"
GRAY = "#555555"

FS = 16.0


def box(ax, x, y, title, body, fc=LIGHT, ec=BLUE):
    text = r"$\bf{%s}$" % title + "\n" + body
    ax.text(x, y, text, ha="center", va="center", fontsize=FS,
            color="#1a1a1a", linespacing=1.3,
            bbox=dict(boxstyle="round,pad=0.42", fc=fc, ec=ec, lw=1.3))


def arrow(ax, x, ymid, length=0.7, color=GRAY):
    ax.add_patch(FancyArrowPatch((x, ymid + length / 2), (x, ymid - length / 2),
                                 arrowstyle="-|>", mutation_scale=20,
                                 color=color, lw=2.2, zorder=5))


def fig1(out):
    fig, ax = plt.subplots(figsize=(11, 15))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 24.5)
    ax.axis("off")

    ax.text(6.2, 23.6, "Data processing and experimental workflow",
            ha="center", va="top", fontsize=22, fontweight="bold", color="#111111")

    cx = 4.4
    ys = [21.7, 18.9, 16.1, 13.3, 10.5, 7.7, 4.9, 2.1]
    box(ax, cx, ys[0], "TotalSegmentator lumbar vertebrae",
        "75 patients · 332 vertebrae\n(train 52 / val 11 / test 12)")
    box(ax, cx, ys[1], "Vertebra preprocessing",
        "crop (10 mm) · bone window [−500, 1500] HU\nnormalize (HU+500)/2000 · resample 256³")
    box(ax, cx, ys[2], "25-view cone-beam projections (TIGRE)",
        "Poisson(1×10⁵) + Gaussian(0, 10)")
    box(ax, cx, ys[3], "FDK reconstruction (25 views)", "noisy volume")
    box(ax, cx, ys[4], "2.5D U-Net teacher (cross-patient)",
        "trained on 52 patients → denoised volume $x_T$", fc=GREENL, ec=GREEN)
    box(ax, cx, ys[5], "Projection source × view count",
        "source: FDK / $x_T$ / GT\nviews: 25 / 360")
    box(ax, cx, ys[6], "R²-Gaussian student", "per-vertebra · 30 000 iterations")
    box(ax, cx, ys[7], "Evaluation", "3D PSNR / SSIM vs ground truth")

    for i in range(len(ys) - 1):
        arrow(ax, cx, (ys[i] + ys[i + 1]) / 2)

    rows = [
        ("FDK→25", "19.28 ± 0.53 dB"),
        ("FDK→360", "20.19 ± 0.71 dB"),
        ("R²-Gaussian baseline (25-view)", "31.70 ± 0.14 dB"),
        ("25-denoised", "31.29 ± 0.28 dB"),
        ("TSPT", "34.44 ± 0.47 dB"),
        ("360-GT", "36.04 ± 0.12 dB"),
    ]
    lines = ["six-cell ablation\n(20-vertebra subset)"] + \
            [f"{k}  =  {v}" for k, v in rows]
    ax.text(10.3, 7.0, "\n".join(lines), ha="left", va="center",
            fontsize=13.5, color="#1a1a1a", linespacing=1.45,
            bbox=dict(boxstyle="round,pad=0.5", fc="#fffaf0", ec=GREEN, lw=1.2))

    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print("saved", out)


def fig2(out):
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 14.5)
    ax.axis("off")

    ax.text(6.0, 13.8, "Overall framework of TSPT",
            ha="center", va="top", fontsize=22, fontweight="bold", color="#111111")

    cx = 4.2
    ys = [11.2, 8.2, 5.0, 1.9]
    box(ax, cx, ys[0], "25-view FDK volume", "noisy · streak artifacts")
    box(ax, cx, ys[1], "2.5D U-Net teacher",
        "denoised volume $x_T$", fc=GREENL, ec=GREEN)
    box(ax, cx, ys[2], "TIGRE forward projection",
        "360 pseudo-projections",
        fc=ORANGEL, ec=ORANGE)
    box(ax, cx, ys[3], "R²-Gaussian student", "per-vertebra · 30 000 iterations")

    for i in range(len(ys) - 1):
        arrow(ax, cx, (ys[i] + ys[i + 1]) / 2)

    # 右侧 "distillation" 括号，覆盖 teacher → TIGRE（开口朝左）
    bx = 9.0
    top = ys[1] + 1.0
    bot = ys[2] - 0.9
    ax.plot([bx, bx], [bot, top], color=ORANGE, lw=1.8, zorder=5)
    ax.plot([bx - 0.5, bx], [top, top], color=ORANGE, lw=1.8, zorder=5)
    ax.plot([bx - 0.5, bx], [bot, bot], color=ORANGE, lw=1.8, zorder=5)
    ax.text(bx + 1.3, (top + bot) / 2, "distillation", fontsize=17,
            fontweight="bold", color=ORANGE, ha="left", va="center")

    ax.text(6.0, 0.15,
            "Distillation: teacher-synthesized pseudo-projections (training data, not soft labels)\n"
            "Teacher and student exchange files only (no joint backpropagation)",
            ha="center", va="center", fontsize=11.5, color="#555555", linespacing=1.45)

    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print("saved", out)


if __name__ == "__main__":
    import sys
    which = sys.argv[2] if len(sys.argv) > 2 else "1"
    out = sys.argv[1] if len(sys.argv) > 1 else "image2.png"
    (fig2 if which == "2" else fig1)(out)
