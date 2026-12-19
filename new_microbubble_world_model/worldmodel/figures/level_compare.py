"""两组带档次头的模型（各自三个种子合抽）在同一批测试段上比档次概率和档次范围（2026-12-19，README 第 47 节）：原来的默认模型
（形状小网络用 384 条训练运行训）和用 766 条训练运行训的小网络重训了档次头的（比完以后换成了默认模型）。只读已经写好的检验结果，
不跑模型，十几秒。

用法（在本工程根目录，用带 PyTorch 的环境，见 README）：
    python -m worldmodel.figures.level_compare OUT_DIR OLD_DIR NEW_DIR DATA_DIR
OLD_DIR、NEW_DIR  两组的检验结果：check_levels 写的 CHECK_LEVELS_SCOPE.npz、.json，三个种子文件夹（field_no_plates_shape_levels_seed0–2）
                  里 check_holds 写的 CHECK_HOLDS_SCOPE.npz；NEW_DIR 里还要有 compare_holds 写的 COMPARE_HOLDS.json（旧 = OLD_DIR 的三个种子，
                  新 = NEW_DIR 的）。两组要在同一份样本上检验过（保持段相同，不同就报错）。这一次 OLD_DIR = models/20261218_check_runs，
                  NEW_DIR = models/20261219_766_train_runs。
DATA_DIR          检验用的样本（data/20261218_check_runs_with_512）：验证段是哪条运行的，从这里查。
写出 OUT_DIR/LEVEL_COMPARE.json 和 OUT_DIR/fig_level_compare.png、.pdf。

每组只用两组都算的测试段（合抽时每个种子答得出的份数都不少于一半）：档次范围（阈值取各自 CHECK_LEVELS_SCOPE.json 的，都在同样的验证段上定）
的覆盖、平均几档，对数损失、Brier 分数减基础概率，最可能的一档答对（check_runs.test_numbers，区间同第 45 节，重抽 300 次）；可靠性表；
范围全在"变长、明显变长"里的段数和其中真的至少变长的。概率偏向"变长"用 check_runs.lean，测试段、验证段都取全部的段（同第 45 节的"全部"）。
成对的差（新 − 旧，重抽 2000 次）取 COMPARE_HOLDS.json 的 levels，写在 a–e 格的横轴下面。
"""
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import style
from .check_runs import lean, test_numbers
from .field import DOWN, INK, UP

SCOPE = "_SCOPE"
STEM = "field_no_plates_shape_levels_seed"
GROUPS = ("old", "new")
RUNS = dict(old=384, new=766)                   # 两组的形状小网络各用几条训练运行训（README 第 46 节），只用来写图里的名字
COLOURS = dict(old="#9A9A9A", new="#0072B2")   # 灰 = 现在的默认模型，蓝 = 新的（Okabe–Ito 的蓝）
LIGHT = dict(old="#D6D6D6", new="#A6CBE3")     # h 格里范围全在"变长"、却没有真的至少变长的那一截


def read(folder):
    """一组模型的检验结果 →（合抽的 CHECK_LEVELS_SCOPE.npz 的内容, 同名 .json, 三个种子的 CHECK_HOLDS_SCOPE.npz 的内容）。"""
    folder = Path(folder)
    pooled = dict(np.load(folder / f"CHECK_LEVELS{SCOPE}.npz"))
    record = json.loads((folder / f"CHECK_LEVELS{SCOPE}.json").read_text())
    made = [dict(np.load(seed_dir / f"CHECK_HOLDS{SCOPE}.npz")) for seed_dir in sorted(folder.glob(STEM + "[0-9]*"))]
    return pooled, record, made


def main(out_dir, old_dir, new_dir, data_dir):
    groups = dict(old=read(old_dir), new=read(new_dir))
    first = groups["old"][0]
    for name, (pooled, _, _) in groups.items():
        for key in ("first_row", "val_first_row"):
            if not np.array_equal(pooled[key], first[key]):
                raise ValueError(f"{name} 这一组的保持段（{key}）和旧的一组不是同一批")
    both = groups["old"][0]["counted"] & groups["new"][0]["counted"]
    seed, true_level = first["seed"], first["true_level"]
    val_seed = np.load(Path(data_dir) / "dataset_main_clump.npz")["seed"][first["val_first_row"]]
    numbers = dict(old_dir=str(old_dir), new_dir=str(new_dir), data_dir=str(data_dir), training_runs=RUNS, test_holds=int(both.sum()),
                   runs=int(len(np.unique(seed[both]))), paired=json.loads((Path(new_dir) / "COMPARE_HOLDS.json").read_text())["levels"], groups={})
    for name, (pooled, record, made) in groups.items():
        within = pooled["range"]
        only_longer = both & within[:, 3:].any(1) & ~within[:, :3].any(1)            # 范围全在第 3、4 档里的段
        numbers["groups"][name] = dict(
            range_threshold=record["range_threshold"], threshold_holds=record["threshold_holds"],
            test=test_numbers(pooled["probabilities"][both], np.array(record["base_probabilities"]), true_level[both], seed[both],
                              dict(own=record["range_threshold"])),
            range_only_longer=dict(holds=int(only_longer.sum()), truly_longer=int((only_longer & (true_level >= 3)).sum())),
            lean=dict(test=lean(made, "level_draws", "true_change_ln", np.ones(len(seed), bool), seed),
                      validation=lean(made, "val_level_draws", "val_true_change_ln", np.ones(len(val_seed), bool), val_seed)))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "LEVEL_COMPARE.json").write_text(json.dumps(numbers, indent=1, ensure_ascii=False) + "\n")
    figure(numbers, out_dir)


def figure(numbers, out_dir):
    """八格：a 档次范围的覆盖，b 范围平均几档，c、d 对数损失、Brier 分数减基础概率，e 最可能的一档答对，f 概率偏向"变长"，
    g 可靠性，h 范围全在"变长"里的段数。每格里两组（旧、新）一种颜色。"""
    test = {name: numbers["groups"][name]["test"] for name in GROUPS}
    paired = numbers["paired"]
    style.use_arial()
    matplotlib.rcParams.update({"xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.labelsize": 7})
    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 4.6))
    grid = fig.add_gridspec(2, 4, left=0.075, right=0.98, top=0.85, bottom=0.12, wspace=0.6, hspace=0.72)
    a, b, c, d, e, f, g, h = (fig.add_subplot(grid[row, column]) for row in range(2) for column in range(4))
    dash, dot = dict(color=INK, lw=0.7, ls=(0, (3, 2)), zorder=5), dict(color=INK, lw=0.7, ls=(0, (1, 1.5)), zorder=5)
    ticks = [f"{RUNS[name]} runs" for name in GROUPS]

    def pair(ax, take, scale=1.0):
        """两根柱子（旧、新）：take(组名) → {value, low, high}，柱高是 value，竖线是 95 % 区间。"""
        for x, name in enumerate(GROUPS):
            value = take(name)
            ax.bar(x, scale * value["value"], width=0.62, color=COLOURS[name], lw=0, zorder=2)
            ax.plot([x, x], [scale * value["low"], scale * value["high"]], color=INK, lw=0.6, solid_capstyle="butt", zorder=3)
        ax.set_xlim(-0.6, 1.6)
        ax.set_xticks([0, 1], ticks)

    def delta(ax, key, scale=1.0, unit="", digits=3):
        """横轴下面写成对的差（新 − 旧）和它的 95 % 区间。"""
        value = paired[key]["new_minus_old"]
        signed = lambda number: f"{scale * number:+.{digits}f}".replace("-", "−")
        ax.set_xlabel(f"Δ {signed(value['value'])}{unit} ({signed(value['low'])} to {signed(value['high'])})")

    # a、b：档次范围
    pair(a, lambda name: test[name]["coverage_own"], 100.0)
    a.axhline(90, **dash)
    a.axhline(80, **dot)
    a.set_ylim(50, 100)
    a.set_ylabel("Coverage (%)")
    delta(a, "range_coverage", 100.0, " pts", 1)
    pair(b, lambda name: test[name]["levels_own"])
    b.set_ylim(0, 3)
    b.set_ylabel(f"Levels in the range {DOWN}")
    delta(b, "range_levels", digits=2)

    # c、d：减基础概率的；e：最可能的一档
    for ax, key, word in ((c, "log_loss", f"Log loss − base rates {DOWN}"), (d, "brier", f"Brier score − base rates {DOWN}")):
        pair(ax, lambda name: test[name][f"{key}_minus_base"])
        ax.axhline(0, **dash)
        ax.set_ylabel(word)
        delta(ax, key)
    pair(e, lambda name: test[name]["most_likely_accuracy"], 100.0)
    e.plot([-0.4, 1.4], [100 * test["old"]["unchanged_accuracy"]["value"]] * 2, **dash)   # 同一批段，两组一样
    e.set_ylim(0, 100)
    e.set_ylabel(f"Most likely level correct (%) {UP}")
    delta(e, "most_likely_accuracy", 100.0, " pts", 1)

    # f：概率偏向"变长"（柱子 = 三个种子的平均，白点 = 每个种子）
    width = 0.36
    for centre, kind in enumerate(("test", "validation")):
        for k, name in enumerate(GROUPS):
            x, value = centre + (k - 0.5) * width, numbers["groups"][name]["lean"][kind]
            f.bar(x, value["mean"]["value"], width=0.88 * width, color=COLOURS[name], lw=0, zorder=2)
            f.plot([x, x], [value["mean"]["low"], value["mean"]["high"]], color=INK, lw=0.6, solid_capstyle="butt", zorder=3)
            f.plot(x + np.array([-0.07, 0.0, 0.07]), value["seeds"], "o", ms=2.4, mfc="white", mec=INK, mew=0.45, lw=0, zorder=4)
    f.axhline(0, **dash)
    f.set_xlim(-0.55, 1.55)
    f.set_xticks([0, 1], ["Test", "Validation"])
    f.set_xlabel("Holds")
    f.set_ylabel("Sampled mean − true\nchange of ln(L/W)")

    # g：可靠性（"至少变长"的概率，三段）
    g.plot([0, 1], [0, 1], color="#BDBDBD", lw=0.8, zorder=1)
    for name, marker, face in zip(GROUPS, ("o", "s"), (COLOURS["old"], "none")):     # 新的一组用空心方块，两组的点重合时旧的也看得见
        rows = [row for row in test[name]["reliability"] if row["holds"]]
        g.plot([row["said"] for row in rows], [row["actual"] for row in rows], "-", marker=marker, color=COLOURS[name], ms=3.6, lw=0.9,
               mfc=face, mec=COLOURS[name] if face == "none" else "white", mew=0.6, zorder=3)
    g.set_xlim(0, 1)
    g.set_ylim(0, 1)
    g.set_aspect("equal", adjustable="box")
    g.set_xlabel("Predicted P(at least longer)")
    g.set_ylabel("Observed fraction")

    # h：范围全在"变长、明显变长"里的段（整根 = 段数，深色那截 = 其中真的至少变长的）
    for x, name in enumerate(GROUPS):
        count = numbers["groups"][name]["range_only_longer"]
        h.bar(x, count["holds"], width=0.62, color=LIGHT[name], lw=0, zorder=2)
        h.bar(x, count["truly_longer"], width=0.62, color=COLOURS[name], lw=0, zorder=3)
        h.text(x, count["holds"] + 1.5, f"{count['truly_longer']} / {count['holds']}", ha="center", va="bottom", fontsize=7)
    h.set_xlim(-0.6, 1.6)
    h.set_ylim(0, 1.25 * max(numbers["groups"][name]["range_only_longer"]["holds"] for name in GROUPS))
    h.set_xticks([0, 1], ticks)
    h.set_ylabel("Test holds")

    titles = ("Coverage of the 90% level range", "Width of the level range", "Log loss, five levels", "Brier score, at least longer",
              "Most likely level", "Lean toward “longer”", "Reliability, test holds", "Range only “longer”")
    for k, (letter, title) in enumerate(zip("abcdefgh", titles)):
        box = grid[k // 4, k % 4].get_position(fig)          # 按格子定位：g 格是正方形，按它自己的框放，小标题会比同一行的低
        fig.text(box.x0 - 0.06, box.y1 + 0.03, letter, fontsize=8, fontweight="bold", ha="left", va="bottom")
        fig.text(box.x0 - 0.06 + 0.02, box.y1 + 0.03, title, fontsize=7, ha="left", va="bottom")
    # 最上面两行图例：两组的颜色和 Δ 的意思；各格里的线和点（格子里不放图例）
    rows = ([Patch(color=COLOURS["old"], label=f"Shape network trained on {RUNS['old']} runs (previous default)"),
             Patch(color=COLOURS["new"], label=f"Shape network trained on {RUNS['new']} runs"),
             Line2D([], [], lw=0, label=f"Δ, paired difference {RUNS['new']} − {RUNS['old']} runs (95% CI)")],
            [Line2D([], [], color=INK, lw=0.6, label="95% CI"),
             Line2D([], [], marker="o", ms=2.4, mfc="white", mec=INK, mew=0.45, lw=0, label="Seed (f)"),
             Line2D([], [], label="Target 90% (a)", **dash), Line2D([], [], label="Criterion 80% (a)", **dot),
             Line2D([], [], label="Always “unchanged” (e)", **dash)])
    for handles, height in zip(rows, (1.0, 0.962)):
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, height), ncol=len(handles), borderaxespad=0.3,
                   handlelength=1.6, handleheight=0.9, handletextpad=0.4, columnspacing=1.4, frameon=False)
    style.save(fig, out_dir, "fig_level_compare")
    plt.close(fig)


if __name__ == "__main__":
    main(*sys.argv[1:])
