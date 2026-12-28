"""漂移量 b 的三个闭环试验、求解放宽竖直斜率的图（README 第 66 节）。图上的字是英文（泡泡团写 cluster）。

用法（在本工程根目录；只要 numpy 和 matplotlib）：
    python -m worldmodel.figures.drift_tests tests OUT_DIR REPORT_JSON
    python -m worldmodel.figures.drift_tests pits  OUT_DIR PITS_JSON EARLIER_PITS_JSON
REPORT_JSON：data/20261228_run_scripts/drift_tests/report.py 写的汇总（DRIFT_TESTS.json）；PITS_JSON：竖直斜率放宽以后的那张表
（data/20261228_drift_tests/pits_vertical_1pct/PITS.json），EARLIER_PITS_JSON：第 65 节严格为 0 的那张（data/20261228_force_account_solved/PITS.json）。

OUT_DIR/fig_drift_tests（PNG + PDF；183 毫米宽）。三种做法的颜色：灰 = 第 65 节不记漂移量的那一遍，蓝 = 记漂移量、初值 0（甲），
橙 = 记漂移量、规划给初值（乙）：
    a–f  试验一：团心沿通道相对目标的位置（纵）对走了几步（横），上一行 5°、下一行 10°，三种任务各一格，一条任务一条线；
         灰带 = 目标两侧 20 微米；线的末端：实心圆 = 结束时在圈里，空心圆 = 不在，叉 = 出事（团被甩）
    g    试验一：每个坡度、每种做法到位几条（12 条里），点线 = 过关线
    h    试验二、试验三：到位几条和 95 % Wilson 区间，点线 = 各自的过关线
    i    试验一稳住的任务：漂移量沿通道的分量（纵）对第几次决策（横），一条任务一条线（橙线的起点 = 规划给的初值）
    j    模型的位置预测和实际的差落在第 59 节范围里的比例：不带漂移量（空心）、带漂移量（实心），每一遍一组
    k    带漂移量以后每一步还差多少（沿通道；相机看到的 − 模型说的 − 漂移量）：全关、保持用的候选、搬运三类动作
    l    保持用的坑偏开团心不少于 5 微米时，团朝坑底走了偏开距离的几成（中位数和四分位）：模型说的（空心）、相机看到的（实心），
         三种坑、三个坡度；记漂移量的各遍合起来；点线 = 正好走到坑底
OUT_DIR/fig_pits_vertical（PNG + PDF）：
    a    18 个候选的每个坑（22 个）在芯片的 helmet 上、坑底沿通道离开对准点 100 微米时做到的陡度：竖直斜率严格为 0（灰）、放宽到
         不超过水平的 1 %（蓝）；横线 = 要的陡度
    b    放宽以后坑底处竖直斜率 ÷ 水平陡度（对准点上、离开 100 微米），点线 = 1 %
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
METHODS = (("before", "No drift term", "#8C8C8C"), ("feedback", "Drift term, starting at zero", "#0072B2"),
           ("planned", "Drift term, starting at the planned value", "#E69F00"))
TASKS = (("stay", "Hold still for 20 steps"), ("with", "Move 200 µm with the push"), ("against", "Move 200 µm against the push"))
ACTIONS = (("off", "Sound off"), ("hold", "Holding pits"), ("transport", "Moving"))
PITS = (("long pit, one pair", "Long pit,\none pair"), ("round pit, one pair", "Round pit,\none pair"),
        ("long pit, three pairs", "Long pit,\nthree pairs"))               # report.py 里保持用的坑的种类 → 图上的名字


def use_style():
    """Arial，全部的字不小于 7 号。"""
    style.use_arial()
    plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def tests(out_dir, report_json):
    use_style()
    report = json.loads(Path(report_json).read_text())
    slope = report["slope"]
    within = 20.0
    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 215.0 * MM))
    column = lambda k: 0.085 + 0.320 * k
    letters = iter("abcdefghijkl")

    # a–f：试验一，沿通道相对目标的位置；上一行 5°、下一行 10°
    for row, tilt in enumerate(("5", "10")):
        for k, (task, title) in enumerate(TASKS):
            ax = fig.add_axes([column(k), 0.785 - 0.205 * row, 0.255, 0.147])
            ax.axhspan(-within, within, color="#E6E6E6", lw=0)
            for name, _, colour in METHODS:
                for one in slope[tilt].get(name, {}).get("tasks", []):
                    if one["task"] != task:
                        continue
                    ax.plot(one["steps_at"], one["along_um"], color=colour, lw=0.8, alpha=0.9, zorder=2 if name == "before" else 3)
                    bad = one["ended"].startswith(("event", "simulation ended")) or one["ended"] == "flung"
                    ax.plot(one["steps_at"][-1], one["along_um"][-1], "x" if bad else "o", color=colour, ms=3.6, mew=0.8,
                            mfc=colour if one["reached_position"] else "white", zorder=4, clip_on=False)
            ax.set_xlim(0, 20)
            ax.set_xticks(range(0, 21, 5))
            ax.set_title(f"{title}, chip tilted {tilt}°", pad=3)
            if row == 1:
                ax.set_xlabel("Steps taken")
            if k == 0:
                ax.set_ylabel("Cluster centre along the\nchannel, from the goal (µm)")
            style.letter(ax, next(letters), dx=-0.20 if k == 0 else -0.12, dy=1.04)
    fig.legend(handles=[Line2D([], [], color=colour, lw=1.2, label=label) for _, label, colour in METHODS]
               + [Patch(color="#E6E6E6", label="Within 20 µm of the goal"),
                  Line2D([], [], color="#444444", marker="o", ls="", ms=3.6, label="Ended inside"),
                  Line2D([], [], color="#444444", marker="o", mfc="white", ls="", ms=3.6, label="Ended outside"),
                  Line2D([], [], color="#444444", marker="x", ls="", ms=3.6, mew=0.8, label="Ended with the cluster thrown")],
               loc="upper center", bbox_to_anchor=(0.5, 0.999), ncol=4, handlelength=1.6, columnspacing=1.4)

    # g：试验一，每个坡度、每种做法到位几条
    ax = fig.add_axes([column(0), 0.330, 0.255, 0.155])
    width = 0.26
    for k, (name, _, colour) in enumerate(METHODS):
        for t, tilt in enumerate(slope):
            if name in slope[tilt]:
                one = slope[tilt][name]
                ax.bar(t + width * (k - 1), one["reached"], width=width * 0.9, color=colour)
                ax.text(t + width * (k - 1), one["reached"] - 0.3, str(one["reached"]), ha="center", va="top", color="white")
    ax.axhline(11, color="#222222", lw=0.6, ls=":")
    ax.text(2.48, 11.15, "pass line", ha="right", va="bottom")
    ax.set_xlim(-0.5, 2.5)
    ax.set_xticks(range(len(slope)))
    ax.set_xticklabels([f"{tilt}°" for tilt in slope])
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Chip tilt")
    ax.set_ylim(0, 14)
    ax.set_yticks(range(0, 13, 4))
    ax.set_ylabel("Tasks ending within\n20 µm of the goal (of 12)")
    style.letter(ax, next(letters), dx=-0.20, dy=1.04)

    # h：试验二、试验三
    ax = fig.add_axes([column(1), 0.330, 0.255, 0.155])
    bars = [("Flat chip, exam,\nno drift term", report["reference"], "#8C8C8C", 16), ("Flat chip, exam,\ndrift term", report["exam"], "#0072B2", 16)]
    if "rehearsal" in report:
        planned = "expected_um" in json.loads((Path(report["rehearsal"]["folder"]) / "config.json").read_text())["drift"]
        bars.append(("Two-ring array,\ntilted 10°, drift term", report["rehearsal"], "#E69F00" if planned else "#0072B2", 10))
    for k, (label, one, colour, line) in enumerate(bars):
        share = one["reached"] / one["total"]
        low, high = one["interval_95"]
        ax.bar(k, share, width=0.6, color=colour)
        ax.errorbar(k, share, yerr=[[share - low], [high - share]], color="#222222", lw=0.7, capsize=2)
        ax.text(k, 0.04, f"{one['reached']} of {one['total']}", ha="center", va="bottom", color="white")
        ax.plot([k - 0.38, k + 0.38], [line / one["total"]] * 2, color="#222222", lw=0.6, ls=":")
    ax.text(len(bars) - 0.58, bars[-1][3] / bars[-1][1]["total"], "pass\nline", ha="left", va="center", linespacing=0.95)
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels([label for label, _, _, _ in bars], linespacing=0.95)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, len(bars) - 0.1)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Share of tasks\nreaching the goal")
    style.letter(ax, next(letters), dx=-0.16, dy=1.04)

    # i：稳住的任务里漂移量沿通道的分量
    ax = fig.add_axes([column(2), 0.330, 0.255, 0.155])
    shades = {"5": 0.55, "10": 1.0}
    for tilt in ("5", "10"):
        for name, _, colour in METHODS[1:]:
            one = slope[tilt].get(name)
            if one is None:
                continue
            for task in one["tasks"]:
                if task["task"] == "stay":
                    ax.plot(range(len(task["drift_um"])), [b[0] for b in task["drift_um"]], color=colour, lw=0.8, alpha=shades[tilt])
    ax.set_xlabel("Decision number (hold-still tasks)")
    ax.set_ylabel("Drift term along the channel\n(µm per step)")
    ax.set_ylim(-24, 36)
    ax.text(0.98, 0.99, "pale lines: 5°; full lines: 10°", transform=ax.transAxes, ha="right", va="top")
    style.letter(ax, next(letters), dx=-0.18, dy=1.04)

    # j：预测落在范围里的比例，不带、带漂移量
    ax = fig.add_axes([column(0), 0.060, 0.255, 0.165])
    spots, labels = [], []
    for t, tilt in enumerate(slope):
        for k, (name, _, colour) in enumerate(METHODS):
            one = slope[tilt].get(name)
            if one is None:
                continue
            x = t + 0.27 * (k - 1)
            said = one["predictions"]
            ax.plot(x, said["inside"] / said["actions"], "o", ms=4.2, mfc="white", mec=colour, mew=0.9)
            if "inside_with_b" in said:
                ax.plot(x, said["inside_with_b"] / said["actions"], "o", ms=4.2, color=colour)
                ax.plot([x, x], [said["inside"] / said["actions"], said["inside_with_b"] / said["actions"]], color=colour, lw=0.7, zorder=1)
    ax.set_xticks(range(len(slope)))
    ax.set_xticklabels([f"{tilt}°" for tilt in slope])
    ax.set_xlabel("Chip tilt")
    ax.set_ylim(0.3, 1.02)
    ax.set_ylabel("Share of position predictions\ninside the measured error range")
    ax.legend(handles=[Line2D([], [], color="#444444", marker="o", mfc="white", ls="", ms=4.2, label="Model alone"),
                       Line2D([], [], color="#444444", marker="o", ls="", ms=4.2, label="Model + drift term")], loc="lower left", handletextpad=0.3)
    style.letter(ax, next(letters), dx=-0.20, dy=1.04)

    # k：带漂移量以后每一步还差多少（沿通道），三类动作
    ax = fig.add_axes([column(1), 0.060, 0.255, 0.165])
    width = 0.20
    order = [(tilt, name, colour) for tilt in ("5", "10") for name, _, colour in METHODS[1:] if name in slope[tilt]]
    for k, (tilt, name, colour) in enumerate(order):
        kinds = slope[tilt][name]["predictions"]["by_kind"]
        values = [kinds[kind].get("per_step_with_b_um", [np.nan])[0] for kind, _ in ACTIONS]
        ax.bar(np.arange(len(ACTIONS)) + width * (k - (len(order) - 1) / 2), values, width=width * 0.9, color=colour, alpha=0.55 if tilt == "5" else 1.0)
    ax.axhline(0, color="#222222", lw=0.6)
    ax.set_xticks(range(len(ACTIONS)))
    ax.set_xticklabels([label for _, label in ACTIONS])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Shift along the channel left\nunexplained (µm per step)")
    ax.text(0.98, 0.98, "pale bars: 5°; full bars: 10°", transform=ax.transAxes, ha="right", va="top")
    style.letter(ax, next(letters), dx=-0.18, dy=1.04)

    # l：保持用的坑偏开团心时，团朝坑底走了偏开距离的几成：模型说的（空心）、相机看到的（实心）；记漂移量的各遍合起来
    ax = fig.add_axes([column(2), 0.060, 0.255, 0.165])
    ax.axhline(1.0, color="#222222", lw=0.6, ls=":")
    ax.axhline(0.0, color="#222222", lw=0.6)
    ticks, names = [], []
    for g, (pit, label) in enumerate(PITS):
        for t, tilt in enumerate(slope):
            x = g * 3.6 + t
            for who, face, shift in (("said", "white", -0.16), ("seen", "#222222", 0.16)):
                each = [value for name in ("feedback", "planned") if name in slope[tilt]
                        for value in slope[tilt][name]["held"]["share"].get(pit, {}).get(who, {}).get("each", [])]
                if each:
                    low, middle, high = np.percentile(each, [25, 50, 75])
                    ax.errorbar(x + shift, middle, yerr=[[middle - low], [high - middle]], color="#222222", lw=0.7, capsize=1.5, zorder=2)
                    ax.plot(x + shift, middle, "o", ms=3.8, mfc=face, mec="#222222", mew=0.8, zorder=3)
            ticks.append(x)
            names.append(f"{tilt}°")
        ax.text(g * 3.6 + 1, 1.0, label, transform=ax.get_xaxis_transform(), ha="center", va="top", linespacing=0.95)
    ax.set_xticks(ticks)
    ax.set_xticklabels(names)
    ax.set_xlabel("Chip tilt")
    ax.set_ylim(-0.9, 3.6)
    ax.set_ylabel("Shift toward the pit bottom\n÷ its distance from the cluster")
    ax.text(0.02, 1.05, "pit bottom", transform=ax.get_yaxis_transform(), ha="left", va="bottom")
    ax.legend(handles=[Line2D([], [], color="#222222", marker="o", mfc="white", ls="", ms=3.8, label="Model"),
                       Line2D([], [], color="#222222", marker="o", ls="", ms=3.8, label="Seen")], loc="center left", bbox_to_anchor=(0.0, 0.66),
              handletextpad=0.3)
    style.letter(ax, next(letters), dx=-0.18, dy=1.04)
    style.save(fig, out_dir, "fig_drift_tests")


def pits(out_dir, pits_json, earlier_json):
    use_style()
    loose, strict = (json.loads(Path(path).read_text())["table"] for path in (pits_json, earlier_json))
    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 80.0 * MM))
    spots = np.arange(len(loose))
    names = [str(row["candidate"]) + ("" if row["candidate"] < 23 else f".{row['step']}") for row in loose]   # 搬运的候选两步：号.第几步
    ax = fig.add_axes([0.075, 0.205, 0.555, 0.595])
    ax.bar(spots - 0.2, [row["got"]["chip_helmet"]["100"]["horizontal"] for row in strict], width=0.36, color="#8C8C8C")
    ax.bar(spots + 0.2, [row["got"]["chip_helmet"]["100"]["horizontal"] for row in loose], width=0.36, color="#0072B2")
    for k, row in enumerate(loose):
        ax.plot([k - 0.42, k + 0.42], [row["wanted"]] * 2, color="#222222", lw=0.8)
    ax.set_xticks(spots)
    ax.set_xticklabels(names, rotation=90)
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Pit of each candidate action (moving actions 23–26 have two steps)")
    ax.set_ylabel("Horizontal slope at the pit bottom\n(units of wavenumber × single-disc pressure)")
    ax.set_title("Pit bottom 100 µm from the aim point along the channel", pad=3)
    ax.set_ylim(0, 4.8)
    style.letter(ax, "a", dx=-0.11, dy=1.04)

    ax = fig.add_axes([0.735, 0.205, 0.245, 0.595])
    for off, colour in (("0", "#56B4E9"), ("100", "#D55E00")):
        ax.plot(spots, [100.0 * row["got"]["chip_helmet"][off]["vertical"] / row["got"]["chip_helmet"][off]["horizontal"] for row in loose],
                "o", ms=3.2, color=colour)
    ax.axhline(1.0, color="#222222", lw=0.6, ls=":")
    ax.text(len(loose) - 0.6, 0.98, "largest allowed", ha="right", va="top")
    ax.set_xticks(spots[::3])
    ax.set_xticklabels(names[::3], rotation=90)
    ax.set_xlabel("Pit of each candidate action")
    ax.set_ylabel("Vertical slope ÷ horizontal slope (%)")
    ax.set_title("Vertical slope allowed up to 1 %", pad=3)
    ax.set_ylim(-0.05, 1.12)
    style.letter(ax, "b", dx=-0.22, dy=1.04)
    fig.legend(handles=[Line2D([], [], color="#222222", lw=0.8, label="Wanted slope"), Patch(color="#8C8C8C", label="Vertical slope exactly zero"),
                        Patch(color="#0072B2", label="Vertical slope at most 1 % of the horizontal slope"),
                        Line2D([], [], color="#56B4E9", marker="o", ls="", ms=3.2, label="Pit at the aim point"),
                        Line2D([], [], color="#D55E00", marker="o", ls="", ms=3.2, label="Pit 100 µm from the aim point")],
               loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=5, handlelength=1.4, columnspacing=1.2, handletextpad=0.4,
               title="One-ring chip helmet, 16 discs, each pit solved on demand")
    style.save(fig, out_dir, "fig_pits_vertical")


if __name__ == "__main__":
    dict(tests=tests, pits=pits)[sys.argv[1]](*sys.argv[2:])
