"""数据量—准确率曲线（2026-12-18 之二的改动清单，改动 3；README 第 46 节）：形状小网络只用一部分训练运行训，整段检验差多少。
只读训练记录和整段检验的结果，不跑模型，几秒钟。

用法（在本工程根目录，用带 PyTorch 的环境，见 README）：
    python -m worldmodel.figures.learning_curve OUT_DIR CURVE_DIR KIND
CURVE_DIR 里每个点、每个种子一个模型文件夹 KIND_runs{25,50,100}_seed{0,1,2}（model.shape_net --train-runs-fraction 训的，里面有
TRAINING.json；check_holds --largest-fraction-min 0.5 在第 45 节合起来的数据上写的 CHECK_HOLDS_SCOPE.npz），和 compare_holds 写的
COMPARE_HOLDS_runs50_to_100.json、COMPARE_HOLDS_runs25_to_100.json（差 = 100 % − 少的那份）。
写出 OUT_DIR/learning_curve.png、.pdf 和 OUT_DIR/LEARNING_CURVE.json。

图：横轴是训练运行数（按倍数画）。a 整段误差 |模型 − 真实|（ln(长/宽) 的整段变化）的平均，b 五档答对率（clumps.elongation_level）。
    每个种子一个空心点（同一个横坐标上左右稍微错开），三个种子的平均连成线；灰色虚线 = 永远答"不变"（整段变化 0、第 2 档）。
    图例在两张小图上面，两张共用。
    a 里另写 100 % 减 50 %、减 25 % 的成对的差和 95 % 范围（compare_holds 的整段误差）。
    只用 9 个模型都有答案的段，三个点用的是同一批段（compare_holds 只要求比的那 6 个模型都有答案，段数可能多一两段）。
LEARNING_CURVE.json：每个点的训练运行数、训练样本数、每个种子的一步验证误差（挑最好的那一遍）、整段误差和答对率（每个种子的、三个种子的平均），
    "永远答不变"的两个数，用了几段，两个成对比较的整段误差、答对率的差和范围。
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

from . import style
from .field import DOWN, UP
from ..model import clumps

PARTS = (25, 50, 100)                     # 训练运行的百分比
SEEDS = (0, 1, 2)
MAIN, LIGHT, REFERENCE = "#0072B2", "#56B4E9", "#7A7A7A"   # 平均（Okabe–Ito 的蓝）、每个种子（天蓝）、永远答"不变"
SPREAD = (0.93, 1.0, 1.075)               # 三个种子的点在横轴上错开（乘在训练运行数上）


def seed_numbers(made, keep):
    """一个模型在 keep 这些段上：整段误差的平均、五档答对率。made：它的 CHECK_HOLDS_SCOPE.npz。"""
    true, said = made["true_change_ln"][keep], made["model_change_ln"][keep]
    return dict(error_ln=float(np.mean(np.abs(said - true))),
                level_accuracy=float(np.mean(clumps.elongation_level(said) == clumps.elongation_level(true))))


def main(out_dir, curve_dir, kind):
    style.use_arial()
    curve_dir = Path(curve_dir)
    folders = {part: [curve_dir / f"{kind}_runs{part}_seed{k}" for k in SEEDS] for part in PARTS}
    made = {folder: dict(np.load(folder / "CHECK_HOLDS_SCOPE.npz")) for group in folders.values() for folder in group}
    first = next(iter(made.values()))["first_row"]
    for folder, one in made.items():
        if not np.array_equal(one["first_row"], first):
            raise ValueError(f"{folder} 的保持段和别的模型的不是同一批（first_row 不同）")
    keep = np.logical_and.reduce([one["answered"] for one in made.values()])
    true = next(iter(made.values()))["true_change_ln"][keep]
    points = []
    for part in PARTS:
        records = [json.loads((folder / "TRAINING.json").read_text()) for folder in folders[part]]
        seeds = [seed_numbers(made[folder], keep) for folder in folders[part]]
        points.append(dict(percent=part, runs=records[0]["train_runs"]["count"], training_samples=records[0]["samples"]["train"],
                           validation_error=[record["best"]["validation"] for record in records],
                           **{key: dict(seeds=[one[key] for one in seeds], mean=float(np.mean([one[key] for one in seeds])))
                              for key in ("error_ln", "level_accuracy")}))
    unchanged = dict(error_ln=float(np.mean(np.abs(true))), level_accuracy=float(np.mean(clumps.elongation_level(true) == 2)))
    paired = {}
    for part in (50, 25):
        compared = json.loads((curve_dir / f"COMPARE_HOLDS_runs{part}_to_100.json").read_text())
        paired[f"runs{part}_to_100"] = dict(holds_used=compared["holds_used"], runs=compared["runs"],
                                            **{key: compared[key]["new_minus_old"] for key in ("error_ln", "level_accuracy")})

    fig, (a, b) = plt.subplots(1, 2, figsize=(120 / 25.4, 57 / 25.4))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.225, top=0.84, wspace=0.36)
    runs = np.array([point["runs"] for point in points], dtype=float)
    for ax, key, scale, label in ((a, "error_ln", 1.0, f"Whole-hold error, |Δln(L/W)| {DOWN}"),
                                  (b, "level_accuracy", 100.0, f"Five-level accuracy (%) {UP}")):
        ax.set_xscale("log")
        ax.axhline(unchanged[key] * scale, color=REFERENCE, lw=0.8, ls=(0, (4, 2)), zorder=1)
        for j, shift in enumerate(SPREAD):
            ax.scatter(runs * shift, [point[key]["seeds"][j] * scale for point in points], s=11, facecolor="white", edgecolor=LIGHT, lw=0.8, zorder=3)
        ax.plot(runs, [point[key]["mean"] * scale for point in points], color=MAIN, lw=1.1, marker="o", ms=3.6, zorder=4)
        ax.set_xticks(runs)
        ax.set_xticklabels([f"{point['runs']}\n({point['percent']} %)" for point in points])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlim(runs[0] / 1.3, runs[-1] * 1.3)
        ax.set_xlabel("Training runs")
        ax.set_ylabel(label)
    a.set_ylim(0, unchanged["error_ln"] * 1.32)
    b.set_ylim(30, 75)
    style.letter(a, "a", dx=-0.17)
    style.letter(b, "b", dx=-0.17)
    signed = lambda value: f"{value:+.4f}".replace("-", "−")          # 负号用 −，不用连字符
    lines = [f"100 % − {part} %: {signed(d['value'])} ({signed(d['low'])} to {signed(d['high'])})"
             for part, d in ((50, paired["runs50_to_100"]["error_ln"]), (25, paired["runs25_to_100"]["error_ln"]))]
    a.text(0.03, 0.04, "Paired difference, 95 % range\n" + "\n".join(lines), transform=a.transAxes, fontsize=6, ha="left", va="bottom",
           bbox=dict(boxstyle="square,pad=0.25", facecolor="white", edgecolor="none", alpha=0.65))
    fig.legend([Line2D([], [], ls="none", marker="o", ms=3.6, mfc="white", mec=LIGHT, mew=0.8),
                Line2D([], [], color=MAIN, lw=1.1, marker="o", ms=3.6), Line2D([], [], color=REFERENCE, lw=0.8, ls=(0, (4, 2)))],
               ["Each seed", "Mean of 3 seeds", "Always “unchanged”"], loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3,
               handlelength=2.2, columnspacing=2.0, borderaxespad=0.2)
    style.save(fig, out_dir, "learning_curve")
    record = dict(curve_dir=str(curve_dir), kind=kind, holds_used=int(keep.sum()), holds=int(len(first)), points=points,
                  always_unchanged=unchanged, paired_differences=paired)
    (Path(out_dir) / "LEARNING_CURVE.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:4])
