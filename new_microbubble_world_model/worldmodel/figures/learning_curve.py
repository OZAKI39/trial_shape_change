"""数据量—准确率曲线（2026-12-18 之二的改动清单，改动 3；README 第 46 节）：形状小网络用多少训练运行训，整段检验差多少。
只读训练记录和整段检验的结果，不跑模型，几秒钟。

用法（在本工程根目录，用带 PyTorch 的环境，见 README）：
    python -m worldmodel.figures.learning_curve OUT_DIR CURVE_DIR KIND
CURVE_DIR 里每个点、每个种子一个模型文件夹 KIND_runs{25,50,100,200}_seed{0,1,2}（model.shape_net 训的，里面有 TRAINING.json；
check_holds --largest-fraction-min 0.5 在第 45 节合起来的数据上写的 CHECK_HOLDS_SCOPE.npz）。文件夹名里的百分比按第 38 节那一批的
384 条训练运行算：25、50、100 是在那一批上用 --train-runs-fraction 取的，200 是在 data/20261218_train_runs_with_512 上用全部训练运行训的
（原来的 384 条加再造的那一批算完的 382 条，共 766 条；那一批有两条运行停掉了，见 README 第 46 节）。每个点实际用了几条训练运行，
读各自 TRAINING.json 的 train_runs.count。另有 compare_holds 写的 COMPARE_HOLDS_runs100_to_200.json、COMPARE_HOLDS_runs50_to_100.json、
COMPARE_HOLDS_runs25_to_100.json（差 = 多的那份 − 少的那份）。
写出 OUT_DIR/learning_curve.png、.pdf 和 OUT_DIR/LEARNING_CURVE.json。

图：横轴是训练运行数（按倍数画，刻度写实际的条数）。a 整段误差 |模型 − 真实|（ln(长/宽) 的整段变化）的平均，b 五档答对率
    （clumps.elongation_level）。每个种子一个空心点（同一个横坐标上左右稍微错开），三个种子的平均连成线；灰色虚线 = 永远答"不变"
    （整段变化 0、第 2 档）。图例在两张小图上面，两张共用。
    a 里另写三个成对的差和 95 % 范围（compare_holds 的整段误差），按训练运行的条数写。
    只用 12 个模型都有答案的段，四个点用的是同一批段（compare_holds 只要求比的那 6 个模型都有答案，段数可能多一两段）。
LEARNING_CURVE.json：每个点的训练运行数、训练样本数、每个种子的一步验证误差（挑最好的那一遍）、整段误差和答对率（每个种子的、三个种子的平均），
    "永远答不变"的两个数，用了几段，三个成对比较的整段误差、答对率的差和范围。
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

PARTS = (25, 50, 100, 200)                # 训练运行数，按第 38 节那一批的 384 条算的百分比
PAIRS = ((100, 200), (50, 100), (25, 100))  # 成对比较（少的那份, 多的那份）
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
    for fewer, more in PAIRS:
        compared = json.loads((curve_dir / f"COMPARE_HOLDS_runs{fewer}_to_{more}.json").read_text())
        paired[f"runs{fewer}_to_{more}"] = dict(holds_used=compared["holds_used"], runs=compared["runs"],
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
        ax.set_xticklabels([str(point["runs"]) for point in points])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlim(runs[0] / 1.3, runs[-1] * 1.3)
        ax.set_xlabel("Training runs")
        ax.set_ylabel(label)
    a.set_ylim(0, unchanged["error_ln"] * 1.32)
    b.set_ylim(30, 75)
    style.letter(a, "a", dx=-0.17)
    style.letter(b, "b", dx=-0.17)
    signed = lambda value: f"{value:+.3f}".replace("-", "−")          # 负号用 −，不用连字符
    count = {point["percent"]: point["runs"] for point in points}      # 每个点实际用了几条训练运行
    lines = [f"{count[more]} − {count[fewer]}: {signed(d['value'])} ({signed(d['low'])} to {signed(d['high'])})"
             for fewer, more in PAIRS for d in [paired[f"runs{fewer}_to_{more}"]["error_ln"]]]
    a.text(0.03, 0.04, "Paired difference, 95 % range\n" + "\n".join(lines), transform=a.transAxes, fontsize=7, ha="left", va="bottom",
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
