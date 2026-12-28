"""“一对的坑不偏开”“三对的长条坑用积分控制摆”两种做法的三个闭环试验的图（README 第 67 节）。图上的字是英文（泡泡团写 cluster）。

用法（在本工程根目录；只要 numpy 和 matplotlib）：
    python -m worldmodel.figures.integral_hold tests OUT_DIR REPORT_JSON PULL_JSON
    python -m worldmodel.figures.integral_hold swirl OUT_DIR SCAN_JSON
REPORT_JSON：data/20261228_run_scripts/integral_hold/report.py 写的汇总（HOLD_TESTS.json）；PULL_JSON：同一个文件夹里 pull_readings.py
写的“坑偏开多远、团朝它走多少”（PULL_READINGS.json，这一轮两种做法、三个坡度各一遍）。

OUT_DIR/fig_integral_hold（PNG + PDF；183 毫米宽）。四种做法的颜色：浅灰 = 第 65 节不记漂移量的那一遍，深灰 = 第 66 节记漂移量、保持用的
坑都可以偏开，蓝 = 这一轮只有三对的长条坑可以偏开，橙 = 再加上积分控制：
    a–f  试验一：团心沿通道相对目标的位置（纵）对走了几步（横），上一行 5°、下一行 10°，三种任务各一格，一条任务一条线（深灰、蓝、橙；
         深灰的画粗垫在下面——它和蓝的在挑到一对的坑以前是同一条线）；灰带 = 目标两侧 20 微米；线的末端：实心圆 = 结束时在圈里，空心圆 = 不在，叉 = 出事；逆着推力搬的一格画到 40 步，
         竖的点线 = 过关线数到的第 20 步
    g    试验一：每个坡度、每种做法到位几条（12 条里；逆着推力搬的按第 20 步数），点线 = 过关线
    h    试验二（有试验三时加上它，最右一根）：到位几条和 95 % Wilson 区间，点线 = 各自的过关线；哪种做法看颜色
    i    试验一稳住的任务：团心在目标 20 微米以内的步数占比，每个坡度、每种做法（四条任务合起来）
    j    积分控制的偏移量沿通道的分量（纵）对第几次决策（横），稳住的任务，5°、10° 各四条；横的点线 = 照这一轮量到的“推多少 ÷ 拉几成”
         估的稳下来的值
    k    漂移量沿通道的分量对第几次决策，10° 稳住的任务，三种记漂移量的做法
    l    三对的长条坑：团沿零线的法向走了多少（纵）对坑沿法向偏开多远（横），这一轮两种做法合起来，三个坡度各一种颜色，
         线 = 各自拟的直线（PULL_JSON 的 along_normal）

SCAN_JSON：同一个文件夹里 swirl_scan.py 写的“排练里被漩涡数检查拦停的决策的离线复算”（SWIRL_SCAN.json）。
OUT_DIR/fig_swirl_scan（PNG + PDF；183 毫米宽）。黑 = 求解迭代 50 轮（定下来的），蓝 = 20 轮：
    a    新阵列上按需要求解的长条的坑，坑底正下方对准平面上的漩涡数（纵）对零线的方向（横），8 个位置各一条细线；横的点线 = 闭环的检查线，
         竖的灰线 = 第 65 节定轮数时查的四个方向，橙点 = 排练里被拦停的三次决策上长条坑的各个候选当时记下的漩涡数
    b    每次决策时零线离最近的 45° 整数倍多少度：第 65 节平放的考试（灰）和这一轮的排练（橙）各一条阶梯线，三角 = 被拦停的三次；
         浅色的一段 = a 里漩涡数过线的方向所在的范围（方向每 5° 扫一个，所以这一段的左端只准到 2.5°）
    c    能做到的最大陡度：20 轮的（纵）对 50 轮的（横），每个（位置，方向）一个点，斜线 = 相等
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
METHODS = (("without", "No drift term", "#C9C9C9"), ("feedback", "Drift term; any holding pit may be offset", "#7A7A7A"),
           ("lines", "Drift term; only three-pair long pits offset", "#0072B2"), ("integral", "Same, three-pair long pits placed by integral offset", "#E69F00"))
TASKS = (("stay", "Hold still for 20 steps"), ("with", "Move 200 µm with the push"), ("against", "Move 200 µm against the push"))
TILTS = (("0", "#8C8C8C"), ("5", "#009E73"), ("10", "#CC79A7"))        # 三个坡度的颜色（j、l）
LONG_THREE = "long pit, three pairs"


def use_style():
    """Arial，全部的字不小于 7 号。"""
    style.use_arial()
    plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def tests(out_dir, report_json, pull_json):
    use_style()
    report, pull = json.loads(Path(report_json).read_text()), json.loads(Path(pull_json).read_text())["loops"]
    slope = report["slope"]
    within = 20.0
    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 222.0 * MM))
    column = lambda k: 0.085 + 0.320 * k
    letters = iter("abcdefghijkl")
    drawn = [one for one in METHODS if one[0] != "without"]           # 轨迹只画记漂移量的三种

    # a–f：试验一，沿通道相对目标的位置；上一行 5°、下一行 10°
    for row, tilt in enumerate(("5", "10")):
        for k, (task, title) in enumerate(TASKS):
            ax = fig.add_axes([column(k), 0.775 - 0.198 * row, 0.255, 0.140])
            ax.axhspan(-within, within, color="#E6E6E6", lw=0)
            for name, _, colour in drawn:
                for one in slope[tilt].get(name, {}).get("tasks", []):
                    if one["task"] != task:
                        continue
                    under = name == "feedback"                        # 这种做法和下一种常常重合，画粗垫在下面
                    ax.plot(one["steps_at"], one["along_um"], color=colour, lw=2.0 if under else 0.8, alpha=0.55 if under else 0.9, zorder=2 if under else 3)
                    bad = one["ended"].startswith(("event", "simulation ended")) or one["ended"] == "flung"
                    ax.plot(one["steps_at"][-1], one["along_um"][-1], "x" if bad else "o", color=colour, ms=3.6, mew=0.8,
                            mfc=colour if one["reached_at_end"] else "white", zorder=4, clip_on=False)
            longest = 40 if task == "against" else 20
            ax.set_xlim(0, longest)
            ax.set_xticks(range(0, longest + 1, longest // 4))
            if task == "against":
                ax.axvline(20, color="#222222", lw=0.6, ls=":")
            ax.set_title(f"{title}, chip tilted {tilt}°", pad=3)
            if row == 1:
                ax.set_xlabel("Steps taken")
            if k == 0:
                ax.set_ylabel("Cluster centre along the\nchannel, from the goal (µm)")
            style.letter(ax, next(letters), dx=-0.20 if k == 0 else -0.12, dy=1.04)
    fig.legend(handles=[Patch(color=colour, label=label) for _, label, colour in METHODS]
               + [Patch(color="#E6E6E6", label="Within 20 µm of the goal"),
                  Line2D([], [], color="#222222", lw=0.6, ls=":", label="Pass line (g, h); step 20, where it is counted (c, f)"),
                  Line2D([], [], color="#444444", marker="o", ls="", ms=3.6, label="Ended inside"),
                  Line2D([], [], color="#444444", marker="o", mfc="white", ls="", ms=3.6, label="Ended outside"),
                  Line2D([], [], color="#444444", marker="x", ls="", ms=3.6, mew=0.8, label="Ended with an event")],
               loc="upper center", bbox_to_anchor=(0.5, 0.999), ncol=3, handlelength=1.4, columnspacing=1.2, labelspacing=0.3)

    # g：试验一，每个坡度、每种做法到位几条
    ax = fig.add_axes([column(0), 0.335, 0.255, 0.140])
    width = 0.2
    for k, (name, _, colour) in enumerate(METHODS):
        for t, tilt in enumerate(slope):
            if name in slope[tilt]:
                one = slope[tilt][name]
                ax.bar(t + width * (k - 1.5), one["reached"], width=width * 0.9, color=colour)
                ax.text(t + width * (k - 1.5), one["reached"] + 0.15, str(one["reached"]), ha="center", va="bottom")
    ax.axhline(11, color="#222222", lw=0.6, ls=":")
    ax.set_xlim(-0.5, 2.5)
    ax.set_xticks(range(len(slope)))
    ax.set_xticklabels([f"{tilt}°" for tilt in slope])
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Chip tilt")
    ax.set_ylim(0, 14.5)
    ax.set_yticks(range(0, 13, 4))
    ax.set_ylabel("Tasks reaching the goal (of 12)")
    ax.set_title("Tilted chip, three kinds of task", pad=3)
    style.letter(ax, next(letters), dx=-0.20, dy=1.04)

    # h：试验二（和试验三）
    ax = fig.add_axes([column(1), 0.335, 0.255, 0.140])
    colour_of = {name: colour for name, _, colour in METHODS}
    bars = [(report["exam"]["reference"], colour_of["without"], 16)]
    bars += [(report["exam"][name], colour_of[name], 16) for name in ("feedback", "lines", "integral") if name in report["exam"]]
    groups = [((len(bars) - 1) / 2, "Flat chip, exam")]              # 横轴只写是哪个试验；哪种做法看颜色
    for name, one in report.get("rehearsal", {}).items():
        groups.append((len(bars), "Two-ring array,\ntilted 10°"))
        bars.append((one, colour_of[name], one["reached_needed"]))
    for k, (one, colour, line) in enumerate(bars):
        share = one["reached"] / one["total"]
        low, high = one["interval_95"]
        ax.bar(k, share, width=0.6, color=colour)
        ax.errorbar(k, share, yerr=[[share - low], [high - share]], color="#222222", lw=0.7, capsize=2)
        ax.text(k, 1.03, f"{one['reached']}/{one['total']}", ha="center", va="bottom")
        ax.plot([k - 0.38, k + 0.38], [line / one["total"]] * 2, color="#222222", lw=0.6, ls=":")
    ax.set_xticks([at for at, _ in groups])
    ax.set_xticklabels([label for _, label in groups], linespacing=0.95)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, len(bars) - 0.4)
    ax.set_ylim(0, 1.14)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_ylabel("Share reaching the goal")
    ax.set_title("Other tests, with 95 % intervals", pad=3)
    style.letter(ax, next(letters), dx=-0.12, dy=1.04)

    # i：稳住的任务，20 微米以内的步数占比
    ax = fig.add_axes([column(2), 0.335, 0.255, 0.140])
    for k, (name, _, colour) in enumerate(METHODS):
        for t, tilt in enumerate(slope):
            stay = slope[tilt].get(name, {}).get("stay")
            if stay:
                share = sum(one["steps_within"] for one in stay.values()) / sum(one["steps"] for one in stay.values())
                ax.bar(t + width * (k - 1.5), 100 * share, width=width * 0.9, color=colour)
                ax.text(t + width * (k - 1.5), 100 * share + 1.5, f"{100 * share:.0f}", ha="center", va="bottom")
    ax.set_xlim(-0.5, 2.5)
    ax.set_xticks(range(len(slope)))
    ax.set_xticklabels([f"{tilt}°" for tilt in slope])
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Chip tilt")
    ax.set_ylim(0, 114)
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel("Share of steps (%)")
    ax.set_title("Hold-still tasks: steps within 20 µm of the goal", pad=3)
    style.letter(ax, next(letters), dx=-0.12, dy=1.04)

    # j：积分控制的偏移量（稳住的任务）
    ax = fig.add_axes([column(0), 0.065, 0.255, 0.170])
    for tilt, colour in TILTS[1:]:
        one = slope[tilt].get("integral")
        if one is None:
            continue
        for row in one["tasks"]:
            if row["task"] == "stay":
                ax.plot(range(len(row["integral_um"])), [c[0] for c in row["integral_um"]], color=colour, lw=0.8, marker="o", ms=1.8)
        fit = pull.get(f"integral {tilt}", {}).get(LONG_THREE, {}).get("along_normal", {})
        if "g" in fit:
            ax.axhline(fit["push_um"] / fit["g"], color=colour, lw=0.6, ls=":")
    ax.axhline(0, color="#BBBBBB", lw=0.5, zorder=0)
    ax.set_xlabel("Decision")
    ax.set_ylabel("Offset along the channel (µm)")
    ax.set_ylim(top=1.65 * ax.get_ylim()[1])
    ax.set_title("Integral offset in the hold-still tasks", pad=3)
    ax.legend(handles=[Line2D([], [], color=colour, lw=1.0, label=f"Tilted {tilt}°") for tilt, colour in TILTS[1:]]
              + [Line2D([], [], color="#444444", lw=0.6, ls=":", label="Expected steady value")], loc="upper left", handlelength=1.4, labelspacing=0.25,
              borderaxespad=0.2)
    style.letter(ax, next(letters), dx=-0.20, dy=1.04)

    # k：漂移量（10° 稳住的任务）
    ax = fig.add_axes([column(1), 0.065, 0.255, 0.170])
    for name, _, colour in drawn:
        for row in slope["10"].get(name, {}).get("tasks", []):
            if row["task"] == "stay":
                ax.plot(range(len(row["drift_um"])), [b[0] for b in row["drift_um"]], color=colour, lw=0.8, alpha=0.9)
    ax.axhline(0, color="#BBBBBB", lw=0.5, zorder=0)
    ax.set_xlabel("Decision")
    ax.set_ylabel("Drift term along the channel\n(µm per step)")
    ax.set_title("Drift term in the hold-still tasks, tilted 10°", pad=3)
    style.letter(ax, next(letters), dx=-0.12, dy=1.04)

    # l：三对的长条坑，沿法向偏开多远、走了多少
    ax = fig.add_axes([column(2), 0.065, 0.255, 0.170])
    for tilt, colour in TILTS:
        each = np.array([row for name in ("lines", "integral") for row in pull.get(f"{name} {tilt}", {}).get(LONG_THREE, {}).get("each", [])]).reshape(-1, 5)
        if not len(each):
            continue
        facing = np.where(each[:, 4] < 0, -1.0, 1.0)                  # 法向统一取朝通道正方向的那一侧
        ax.plot(each[:, 2] * facing, each[:, 3] * facing, "o", color=colour, ms=2.0, alpha=0.55, mew=0)
        inputs = np.column_stack([each[:, 2] * facing, np.abs(each[:, 4])])
        (g, push), *_ = np.linalg.lstsq(inputs, each[:, 3] * facing, rcond=None)
        span = np.array([-40.0, 40.0])
        ax.plot(span, g * span + push * np.abs(each[:, 4]).mean(), color=colour, lw=0.8, label=f"Tilted {tilt}°: slope {g:.2f}")
    ax.axhline(0, color="#BBBBBB", lw=0.5, zorder=0)
    ax.axvline(0, color="#BBBBBB", lw=0.5, zorder=0)
    ax.set_xlabel("Pit offset along the zero-line normal (µm)")
    ax.set_ylabel("Cluster move along the normal (µm)")
    ax.set_title("Three-pair long pits, one action each", pad=3)
    ax.legend(loc="upper left", handlelength=1.4, labelspacing=0.25, borderaxespad=0.2)
    style.letter(ax, next(letters), dx=-0.12, dy=1.04)

    style.save(fig, out_dir, "fig_integral_hold")


def swirl(out_dir, scan_json):
    use_style()
    scan = json.loads(Path(scan_json).read_text())
    table, line = scan["map"], scan["map"]["line"]
    angles = np.array(table["zero_line_deg"])
    off = np.abs((angles + 22.5) % 45.0 - 22.5)                       # 每个方向离最近的 45° 整数倍多少度
    rounds = (("50", "50 solver rounds (the setting in use)", "#222222"), ("20", "20 solver rounds", "#0072B2"))
    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 76.0 * MM))

    # a：漩涡数对零线的方向
    ax = fig.add_axes([0.065, 0.165, 0.375, 0.570])
    for checked in (0, 45, 90, 135):
        ax.axvline(checked, color="#D0D0D0", lw=1.6, zorder=0)
    for key, _, colour in rounds:
        for row in table["by_rounds"][key]["below"]:
            ax.plot(angles, row, color=colour, lw=0.7, alpha=0.75, zorder=3 if key == "20" else 2)
    ax.axhline(line, color="#222222", lw=0.6, ls=":")
    met = [(row["zero_line_deg"], row["recorded"]) for one in scan["stopped"] for row in one["rows"]]
    ax.plot(*zip(*met), "o", color="#E69F00", ms=3.2, mec="white", mew=0.4, zorder=5, clip_on=False)
    ax.set_xlim(0, 180)
    ax.set_xticks(range(0, 181, 45))
    ax.set_ylim(0, 0.09)
    ax.set_xlabel("Zero-line direction of the long pit (°)")
    ax.set_ylabel("Swirl number under the pit bottom")
    ax.set_title("Solved long pits on the two-ring array, eight places", pad=3)
    style.letter(ax, "a", dx=-0.13, dy=1.04)
    fig.legend(handles=[Line2D([], [], color=colour, lw=1.0, label=label) for _, label, colour in rounds]
               + [Line2D([], [], color="#222222", lw=0.6, ls=":", label="Check line of the controller"),
                  Line2D([], [], color="#D0D0D0", lw=1.6, label="Directions checked when 50 rounds was chosen"),
                  Line2D([], [], color="#E69F00", marker="o", ls="", ms=3.2, label="Long-pit candidates at the three stopped decisions"),
                  Line2D([], [], color="#E69F00", marker="v", ls="", ms=3.6, mec="#222222", mew=0.4, label="Stopped decisions (b)"),
                  Patch(color="#F3E3C2", label="Directions with a swirl number above the line in a (b)")],
               loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.6, columnspacing=1.4, labelspacing=0.3)

    # b：每次决策时零线离最近的 45° 整数倍多少度
    ax = fig.add_axes([0.525, 0.165, 0.185, 0.570])
    over = off[(np.array(table["by_rounds"]["50"]["below"]) > line).any(axis=0)]
    ax.axvspan(over.min() - 2.5, 22.5, color="#F3E3C2", lw=0, zorder=0)
    edges = np.arange(0.0, 25.1, 2.5)
    loops = (("exam", "Flat exam", "#7A7A7A"), ("rehearsal", "Rehearsal, 10° tilt", "#E69F00"))
    for key, label, colour in loops:
        counts = np.histogram(scan["directions"][key], bins=edges)[0]
        ax.stairs(counts, edges, color=colour, lw=1.0, label=f"{label} ({len(scan['directions'][key])})")
    ax.plot(scan["directions"]["rehearsal_stopped"], [1.5] * len(scan["directions"]["rehearsal_stopped"]), "v", color="#E69F00", ms=3.6, mec="#222222", mew=0.4,
            zorder=5)
    ax.set_xlim(0, 22.5)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_ylim(0, 1.45 * ax.get_ylim()[1])
    ax.set_xlabel("Zero line: degrees from the\nnearest multiple of 45°")
    ax.set_ylabel("Decisions")
    ax.set_title("Directions met in closed loop", pad=3)
    ax.legend(loc="upper right", handlelength=0.9, handletextpad=0.4, labelspacing=0.25, borderaxespad=0.1)
    style.letter(ax, "b", dx=-0.24, dy=1.04)

    # c：能做到的最大陡度，20 轮对 50 轮
    ax = fig.add_axes([0.795, 0.165, 0.185, 0.570])
    many, few = (np.array(table["by_rounds"][key]["largest_slope"]).ravel() for key in ("50", "20"))
    span = [min(many.min(), few.min()) - 0.01, max(many.max(), few.max()) + 0.01]
    ax.plot(span, span, color="#BBBBBB", lw=0.6, zorder=0)
    ax.plot(many, few, "o", color="#0072B2", ms=2.0, alpha=0.55, mew=0)
    ax.set_xlim(span)
    ax.set_ylim(span)
    ax.set_xlabel("Largest slope, 50 rounds")
    ax.set_ylabel("Largest slope, 20 rounds")
    ax.set_title("Steepness the array can make", pad=3)
    style.letter(ax, "c", dx=-0.24, dy=1.04)

    style.save(fig, out_dir, "fig_swirl_scan")


if __name__ == "__main__":
    dict(tests=tests, swirl=swirl)[sys.argv[1]](*sys.argv[2:])
