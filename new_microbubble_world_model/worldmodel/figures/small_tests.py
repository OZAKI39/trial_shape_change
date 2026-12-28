"""两个小试验“只加坡”“只换阵列”的图（README 第 65 节）。图上的字是英文（泡泡团写 cluster）。

用法（在本工程根目录；只要 numpy 和 matplotlib）：
    python -m worldmodel.figures.small_tests OUT_DIR REPORT_JSON
REPORT_JSON：data/20261228_run_scripts/small_tests/report.py 写的汇总（SMALL_TESTS.json）。

OUT_DIR/fig_small_tests（PNG + PDF；183 毫米宽）：
    a–c  只加坡，三种任务各一格（稳住、顺着推力搬 200 微米、逆着推力搬 200 微米）：团心沿通道相对目标的位置（纵）对走了几步（横），
         一条任务一条线，颜色 = 坡度；灰带 = 目标两侧 20 微米（到位的圈只看位置，带画的是沿通道这一个方向）；
         线的末端：实心圆 = 结束时在圈里，空心圆 = 不在，叉 = 出事
    d    只加坡：每个坡度到位几条（12 条里；柱分成三种任务），点线 = 过关线
    e    只加坡：稳住的任务里，每一步团心沿通道挪了多少（每个坡度一个箱：4 条任务的全部步；点 = 平均）
    f    只加坡：每个坡度下控制器挑的动作，按类别占全部决策的比例
    g    只换阵列：每种开法到位几条（18 条里）和 95 % Wilson 区间，点线 = 过关线；有出事的任务时柱上写几条
    h    只换阵列：模型预测和实际的差落在第 59 节范围里的比例（搬运、其余两类动作的位置）
    i    只换阵列：控制器挑的动作，按类别占全部决策的比例
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import style

MM = 1 / 25.4
HEIGHT_MM = 196.0
TILT_COLOURS = {"0": "#9ECAE1", "5": "#3182BD", "10": "#08306B"}      # 坡度是有次序的量：同一种颜色由浅到深
TASKS = (("stay", "Hold still for 20 steps"), ("with", "Move 200 µm with the push"), ("against", "Move 200 µm against the push"))
TASK_SHADES = ("#08306B", "#3182BD", "#9ECAE1")                       # d 的柱里三种任务
SETTINGS = (("reference", "Chip helmet,\nfixed recipe", "#7A7A7A"), ("copied_below", "Two-ring array, lower\ndisc copies the disc above", "#E69F00"),
            ("solved", "Two-ring array,\ndiscs solved for each pit", "#0072B2"))
KINDS = (("Sound\noff", ("off",)), ("Long pit,\none pair", ("0", "1", "2", "3")), ("Round pit,\none pair", ("4",)),
         ("Long pit,\nthree pairs", ("5", "6", "7", "8")), ("Round pit,\nthree pairs", ("9", "10", "11", "12", "13")),
         ("Moving,\ntwo steps", ("23", "24", "25", "26")))                # 候选按类别归并（图里不写候选号）


def use_style():
    """Arial，全部的字不小于 7 号。"""
    style.use_arial()
    plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def shares(picked):
    """每个候选被挑中的次数 → 各个类别占全部决策的比例（KINDS 的次序）。"""
    total = sum(picked.values())
    return [sum(picked.get(number, 0) for number in numbers) / total for _, numbers in KINDS]


def grouped_bars(ax, series, labels, top):
    """几组并排的柱：series = [(颜色, 一组数)]，每个类别一簇。"""
    width = 0.8 / len(series)
    for k, (colour, values) in enumerate(series):
        ax.bar(np.arange(len(labels)) + width * (k - (len(series) - 1) / 2), values, width=width * 0.9, color=colour)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, linespacing=0.95)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0.0, top)


def draw(out_dir, report_json):
    use_style()
    report = json.loads(Path(report_json).read_text())
    slope, array = report["slope"], report["array"]
    tilts = list(slope)
    within = 20.0
    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, HEIGHT_MM * MM))
    column = lambda k: 0.090 + 0.325 * k

    # a–c：只加坡，沿通道相对目标的位置
    for k, (task, title) in enumerate(TASKS):
        ax = fig.add_axes([column(k), 0.730, 0.235, 0.180])
        ax.axhspan(-within, within, color="#E3E3E3", lw=0)
        for tilt in tilts:
            for row in slope[tilt]["tasks"]:
                if row["task"] != task:
                    continue
                steps, along = row["steps_at"], row["along_um"]
                steps = steps + [row["steps"]] * (len(along) - len(steps))
                ax.plot(steps, along, color=TILT_COLOURS[tilt], lw=0.9)
                bad = row["ended"].startswith(("event", "simulation ended")) or row["ended"] == "flung"
                ax.plot(steps[-1], along[-1], ls="", marker="x" if bad else "o", ms=4.0, mew=1.0, color=TILT_COLOURS[tilt],
                        mfc=TILT_COLOURS[tilt] if row["reached_position"] else "white")
        ax.set_title(title, pad=4)
        ax.set_xlim(0, 20.6)
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.set_xlabel("Control step")
        if k == 0:
            ax.set_ylabel("Cluster centre along the channel,\nrelative to the goal (µm)")
        style.letter(ax, "abc"[k], dx=-0.20, dy=1.03)
    handles = [Line2D([], [], color=TILT_COLOURS[tilt], lw=1.2, label=f"Chip tilted {tilt}°") for tilt in tilts]
    handles += [Patch(color="#E3E3E3", label=f"Within {within:g} µm of the goal"),
                Line2D([], [], ls="", marker="o", ms=4, color="#555555", label="Ends inside the tolerance"),
                Line2D([], [], ls="", marker="o", ms=4, mfc="white", color="#555555", label="Ends outside")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.968), ncol=6, columnspacing=1.4, handlelength=1.4, handletextpad=0.5)

    # d：每个坡度到位几条
    ax = fig.add_axes([column(0), 0.455, 0.235, 0.170])
    floor = np.zeros(len(tilts))
    for (task, title), shade in zip(TASKS, TASK_SHADES):
        counts = np.array([slope[tilt]["by_task"][task] for tilt in tilts])
        ax.bar(range(len(tilts)), counts, bottom=floor, width=0.62, color=shade, edgecolor="white", lw=0.8, label=title)
        floor = floor + counts
    for x, tilt in enumerate(tilts):
        ax.annotate(f"{slope[tilt]['reached']} of {slope[tilt]['total']}", xy=(x, floor[x]), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom")
    needed = [one["reached_needed"] for one in slope.values() if "reached_needed" in one][0]
    ax.axhline(needed, color="black", lw=0.6, ls=(0, (1, 1.5)))
    ax.set_xticks(range(len(tilts)))
    ax.set_xticklabels([f"{tilt}°" for tilt in tilts])
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Tilt of the chip")
    ax.set_ylabel("Tasks ending within 20 µm\nof the goal (of 12)")
    ax.set_ylim(0, 21.0)
    ax.set_yticks([0, 4, 8, 12])
    ax.legend(loc="upper left", borderaxespad=0.0, handlelength=1.0, labelspacing=0.2)
    style.letter(ax, "d", dx=-0.20, dy=1.03)

    # e：稳住时每一步挪了多少
    ax = fig.add_axes([column(1), 0.455, 0.235, 0.170])
    moved = [np.concatenate([np.array(one["shift_um"])[:, 0] for one in slope[tilt]["stay"].values()]) for tilt in tilts]
    boxes = ax.boxplot(moved, positions=range(len(tilts)), widths=0.5, patch_artist=True, showfliers=True, flierprops=dict(marker="o", ms=2.2, mew=0.5),
                       medianprops=dict(color="white", lw=1.0), whiskerprops=dict(lw=0.7), capprops=dict(lw=0.7))
    for patch, tilt in zip(boxes["boxes"], tilts):
        patch.set(facecolor=TILT_COLOURS[tilt], edgecolor="none")
    ax.plot(range(len(tilts)), [values.mean() for values in moved], ls="", marker="D", ms=3.2, mfc="white", mec="black", mew=0.8, zorder=5)
    ax.axhline(0.0, color="#888888", lw=0.5, zorder=0)
    ax.set_xticks(range(len(tilts)))
    ax.set_xticklabels([f"{tilt}°" for tilt in tilts])
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Tilt of the chip")
    ax.set_ylabel("Shift along the channel in one\nstep while holding still (µm)")
    style.letter(ax, "e", dx=-0.20, dy=1.03)

    # f：只加坡，挑了哪些动作
    ax = fig.add_axes([column(2), 0.455, 0.235, 0.170])
    grouped_bars(ax, [(TILT_COLOURS[tilt], shares(slope[tilt]["picked"])) for tilt in tilts], [name for name, _ in KINDS], 1.0)
    ax.set_ylabel("Share of the decisions")
    ax.tick_params(axis="x", labelrotation=90)
    style.letter(ax, "f", dx=-0.20, dy=1.03)

    # g–i：只换阵列
    rows = dict(reference=report["reference"], **array)
    ax = fig.add_axes([column(0), 0.110, 0.235, 0.180])
    for x, (key, _, colour) in enumerate(SETTINGS):
        one = rows[key]
        low, high = (np.array(one["interval_95"]) * one["total"]).tolist()
        ax.bar(x, one["reached"], width=0.62, color=colour)
        ax.errorbar(x, one["reached"], yerr=[[one["reached"] - low], [high - one["reached"]]], color="black", lw=0.8, capsize=2.5, capthick=0.8)
        events = f"\n{len(one['ended_badly'])} with an event" if one["ended_badly"] else ""
        ax.annotate(f"{one['reached']} of {one['total']}{events}", xy=(x, high), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", linespacing=0.95)
    needed = [one["reached_needed"] for one in array.values()][0]
    ax.axhline(needed, color="black", lw=0.6, ls=(0, (1, 1.5)))
    ax.set_xticks(range(len(SETTINGS)))
    ax.set_xticklabels(["Chip\nhelmet", "Two rings,\ncopied", "Two rings,\nsolved"], linespacing=0.95)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Tasks reaching the goal (of 18)")
    ax.set_ylim(0, 21.5)
    ax.set_yticks([0, 6, 12, 18])
    style.letter(ax, "g", dx=-0.20, dy=1.03)

    ax = fig.add_axes([column(1), 0.110, 0.235, 0.180])
    kinds = (("transport", "Moving,\ntwo steps"), ("other", "Other\nactions"))
    grouped_bars(ax, [(colour, [rows[key]["error_range"]["inside"][kind]["position_um"]["share"] for kind, _ in kinds]) for key, _, colour in SETTINGS],
                 [name for _, name in kinds], 1.36)
    for k, (key, _, _) in enumerate(SETTINGS):
        for x, (kind, _) in enumerate(kinds):
            part = rows[key]["error_range"]["inside"][kind]["position_um"]
            ax.annotate(f"{part['inside']}/{part['samples']}", xy=(x + 0.8 / 3 * (k - 1), part["share"]), xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", rotation=90)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("Share of actions with position\nerror inside the measured range")
    style.letter(ax, "h", dx=-0.20, dy=1.03)

    ax = fig.add_axes([column(2), 0.110, 0.235, 0.180])
    grouped_bars(ax, [(colour, shares(rows[key]["picked"])) for key, _, colour in SETTINGS], [name for name, _ in KINDS], 1.0)
    ax.set_ylabel("Share of the decisions")
    ax.tick_params(axis="x", labelrotation=90)
    style.letter(ax, "i", dx=-0.20, dy=1.03)
    fig.legend(handles=[Patch(color=colour, label=label.replace("\n", " ")) for _, label, colour in SETTINGS] +
                       [Line2D([], [], color="black", lw=0.6, ls=(0, (1, 1.5)), label="Pass line")],
               loc="upper center", bbox_to_anchor=(0.53, 0.352), ncol=4, columnspacing=1.6, handlelength=1.2)
    fig.text(0.012, 0.978, "Slope only: tilted chip, chip helmet", fontweight="bold", ha="left", va="bottom")
    fig.text(0.012, 0.360, "Array only: flat chip, discs of the two-ring array", fontweight="bold", ha="left", va="bottom")
    style.save(fig, out_dir, "fig_small_tests")
    plt.close(fig)


if __name__ == "__main__":
    draw(*sys.argv[1:3])
