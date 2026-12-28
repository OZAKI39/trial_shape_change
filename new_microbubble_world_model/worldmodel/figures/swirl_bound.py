"""求解里加“漩涡数的要求”、闭环的漩涡检查只挡候选：离线核对和两个闭环试验的图（README 第 68 节）。图上的字是英文（泡泡团写 cluster）。

用法（在本工程根目录；只要 numpy 和 matplotlib）：
    python -m worldmodel.figures.swirl_bound check OUT_DIR CHECK_JSON
    python -m worldmodel.figures.swirl_bound tests OUT_DIR REPORT_JSON
CHECK_JSON：data/20261228_run_scripts/swirl_bound/swirl_check.py 写的离线核对（SWIRL_CHECK.json）。
OUT_DIR/fig_swirl_bound_check（PNG + PDF；183 毫米宽）。黑 = 现在的求解，蓝 = 另带漩涡数的要求：
    a    新阵列上按需要求解的长条的坑，对准平面上坑底正对处的漩涡数（纵）对零线的方向（横），8 个位置各一条细线；横的点线 = 闭环的
         检查线，横的虚线 = 这次离线核对的过关线
    b    同 a，纵轴换成离坑底正对处 40 微米的一圈（8 个方向）上最大的漩涡数
    c    排练里被拦停的三次决策上长条坑的 24 个候选：团心处的漩涡数，带要求的（纵）对闭环当时记下的（横）；竖的点线 = 闭环的检查线，
         横的虚线 = 过关线，斜线 = 相等
    d    能做到的最大陡度：带要求的（纵）对现在的（横），288 个坑和 24 个候选各一个点，斜线 = 相等
    e    照用户试算的设置在本程序里重算（上限只管坑底周围那一圈，坑底在对准点正上方 30 微米）：坑底正对处 40 微米以内最大的漩涡数（纵）
         对零线的方向（横）；黑 = 现在的求解 50 轮，灰 = 现在的求解 20 轮，蓝 = 带要求 50 轮

REPORT_JSON：同一个文件夹里 report.py 写的两个闭环试验的汇总（SWIRL_TESTS.json）。
OUT_DIR/fig_swirl_bound_tests（PNG + PDF；183 毫米宽）。灰 = 原来的那一遍（排练：第 67 节；平放的考试：第 65.6 节），蓝 = 这一轮：
    a    每一遍到位几条和 95 % Wilson 区间，点线 = 各自的过关线；柱子上方写“到位 ÷ 总数”，原来的排练另写被拦停的条数
    b    这一轮两遍里每次决策时压、搬两族各个候选的漩涡数（横，对数刻度的计数在纵轴），竖的点线 = 闭环的检查线
    c    每次决策时零线离最近的 45° 整数倍多少度，各遍一条阶梯线
    d–f  第 67 节被拦停的三条任务：团心离目标位置多远（纵）对走了几步（横），灰 = 第 67 节（走到被拦停为止，叉 = 拦停处），蓝 = 这一轮；
         灰带 = 目标周围 20 微米
    g    排练里稳住的任务（跑到底的）：每一步以后团心离目标多远，灰 = 第 67 节（三条，另一条被拦停，在 d），蓝 = 这一轮（四条）
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from . import style
from .integral_hold import MM, use_style

NOW, BOUND, FEWER = "#222222", "#0072B2", "#9A9A9A"                   # 现在的求解、带漩涡数的要求、现在的求解少迭代几轮
BEFORE = "#8C8C8C"                                                    # 闭环原来的那一遍


def check(out_dir, check_json):
    use_style()
    made = json.loads(Path(check_json).read_text())
    table, lines, tried = made["map"], made["lines"], made["user_setting"]
    angles = np.array(table["zero_line_deg"])
    check_line = 0.05                                                 # 闭环的检查线（candidates.swirl_max）
    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 122.0 * MM))

    # a、b：漩涡数对零线的方向
    for letter, key, left, label in (("a", "below", 0.065, "Swirl number under the pit bottom"), ("b", "ring", 0.565, "Largest swirl number 40 µm around")):
        ax = fig.add_axes([left, 0.585, 0.415, 0.300])
        for name, colour in (("now", NOW), ("with", BOUND)):
            for row in table[name][key]:
                ax.plot(angles, row, color=colour, lw=0.7, alpha=0.8, zorder=3 if name == "with" else 2)
        ax.axhline(check_line, color="#222222", lw=0.6, ls=":")
        ax.axhline(lines["swirl_max"], color="#222222", lw=0.6, ls="--")
        ax.set_xlim(0, 180)
        ax.set_xticks(range(0, 181, 45))
        ax.set_ylim(0, 0.09)
        ax.set_xlabel("Zero-line direction of the long pit (°)")
        ax.set_ylabel(label)
        style.letter(ax, letter, dx=-0.12, dy=1.04)
    fig.legend(handles=[Line2D([], [], color=NOW, lw=1.0, label="Solver as it is (50 rounds)"),
                        Line2D([], [], color=BOUND, lw=1.0, label="Solver with the bound on the slope along the zero line (50 rounds)"),
                        Line2D([], [], color=FEWER, lw=1.0, label="Solver as it is, 20 rounds (e)"),
                        Line2D([], [], color="#222222", lw=0.6, ls=":", label="Check line of the controller (0.05)"),
                        Line2D([], [], color="#222222", lw=0.6, ls="--", label="Pass line of this offline check (0.03)")],
               loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.6, columnspacing=1.4, labelspacing=0.3)

    # c：被拦停的三次决策上的 24 个候选
    ax = fig.add_axes([0.065, 0.105, 0.185, 0.330])
    recorded = np.array([row["recorded"] for row in made["stopped"]])
    bounded = np.array([row["with"]["swirl"] for row in made["stopped"]])
    ax.plot([0, 0.07], [0, 0.07], color="#BBBBBB", lw=0.6, zorder=0)
    ax.axvline(check_line, color="#222222", lw=0.6, ls=":")
    ax.axhline(lines["swirl_max"], color="#222222", lw=0.6, ls="--")
    ax.plot(recorded, bounded, "o", color=BOUND, ms=3.0, mec="white", mew=0.4, clip_on=False, zorder=3)
    ax.set_xlim(0, 0.07)
    ax.set_ylim(0, 0.07)
    ax.set_xticks([0, 0.02, 0.04, 0.06])
    ax.set_yticks([0, 0.02, 0.04, 0.06])
    ax.set_xlabel("Swirl number recorded\nin the rehearsal")
    ax.set_ylabel("Swirl number with the bound")
    ax.set_title("24 long-pit candidates at the\nthree stopped decisions", pad=3)
    style.letter(ax, "c", dx=-0.27, dy=1.10)

    # d：能做到的最大陡度
    ax = fig.add_axes([0.335, 0.105, 0.185, 0.330])
    before = np.concatenate([np.array(table["now"]["largest_slope"]).ravel(), [row["now"]["largest_slope"] for row in made["stopped"]]])
    after = np.concatenate([np.array(table["with"]["largest_slope"]).ravel(), [row["with"]["largest_slope"] for row in made["stopped"]]])
    span = [min(before.min(), after.min()) - 0.01, max(before.max(), after.max()) + 0.01]
    ax.plot(span, span, color="#BBBBBB", lw=0.6, zorder=0)
    ax.plot(before, after, "o", color=BOUND, ms=2.0, alpha=0.55, mew=0)
    ax.set_xlim(span)
    ax.set_ylim(span)
    ax.set_xticks([3.80, 3.85, 3.90])
    ax.set_yticks([3.80, 3.85, 3.90])
    ax.set_xlabel("Largest slope, solver as it is")
    ax.set_ylabel("Largest slope with the bound")
    ax.set_title("Steepness the array can make", pad=3)
    style.letter(ax, "d", dx=-0.27, dy=1.10)

    # e：用户试算的设置
    ax = fig.add_axes([0.605, 0.105, 0.375, 0.330])
    rounds = str(made["solve_now"]["rounds"])
    for key, name, colour in (("20", "now", FEWER), (rounds, "now", NOW), (rounds, "with", BOUND)):
        ax.plot(angles, tried["by_rounds"][key][name]["swirl"], color=colour, lw=0.9, marker="o", ms=1.8)
    ax.axhline(check_line, color="#222222", lw=0.6, ls=":")
    ax.set_xlim(0, 180)
    ax.set_xticks(range(0, 181, 45))
    ax.set_ylim(0, 0.07)
    ax.set_yticks([0, 0.02, 0.04, 0.06])
    ax.set_xlabel("Zero-line direction of the long pit (°)")
    ax.set_ylabel("Largest swirl number within 40 µm")
    ax.set_title("Pressure cap only around the pit bottom;\npit bottom 30 µm above the aim point", pad=3)
    style.letter(ax, "e", dx=-0.13, dy=1.10)

    style.save(fig, out_dir, "fig_swirl_bound_check")


def tests(out_dir, report_json):
    use_style()
    report = json.loads(Path(report_json).read_text())
    rehearsal, exam = report["rehearsal"], report["exam"]
    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 122.0 * MM))

    # a：每一遍到位几条
    ax = fig.add_axes([0.065, 0.600, 0.270, 0.290])
    bars = [(0.0, rehearsal["before"], BEFORE, rehearsal["now"]["reached_needed"]), (0.8, rehearsal["now"], BOUND, rehearsal["now"]["reached_needed"]),
            (2.2, exam["before"], BEFORE, exam["now"]["reached_needed"]), (3.0, exam["now"], BOUND, exam["now"]["reached_needed"])]
    for x, one, colour, needed in bars:
        share = 100 * one["reached"] / one["total"]
        low, high = (100 * value for value in one["interval_95"])
        ax.bar(x, share, 0.62, color=colour, yerr=[[share - low], [high - share]], error_kw=dict(lw=0.6, capsize=1.6, capthick=0.6))
        said = f"{one['reached']}/{one['total']}" + (f"\n{len(one['errors'])} stopped" if one["errors"] else "")
        ax.text(x, high + 2, said, ha="center", va="bottom", fontsize=7)
        ax.plot([x - 0.4, x + 0.4], [100 * needed / one["total"]] * 2, color="#222222", lw=0.6, ls=":")
    ax.set_xticks([0.4, 2.6])
    ax.set_xticklabels(["Rehearsal:\ntwo-ring array, tilted 10°", "Exam on the two-ring\narray, flat"])
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Tasks reached (%)")
    style.letter(ax, "a", dx=-0.19, dy=1.06)

    # b：每次决策时压、搬两族各个候选的漩涡数
    ax = fig.add_axes([0.420, 0.600, 0.235, 0.290])
    edges = np.arange(0.0, 0.0601, 0.0025)
    for one, colour, label in ((rehearsal["now"], BOUND, "Rehearsal"), (exam["now"], "#56B4E9", "Exam")):
        values = np.concatenate(one["swirl"]["values"])
        ax.stairs(np.histogram(np.minimum(values, edges[-1] - 1e-9), bins=edges)[0], edges, color=colour, lw=1.0, label=f"{label} ({len(values)})")
    ax.axvline(rehearsal["now"]["swirl"]["line"], color="#222222", lw=0.6, ls=":")
    ax.set_yscale("log")
    ax.set_xlim(0, 0.06)
    ax.set_xticks([0, 0.02, 0.04, 0.06])
    ax.set_xlabel("Swirl number of a long-pit or transport\ncandidate at the cluster centre")
    ax.set_ylabel("Candidates")
    ax.legend(loc="upper right", bbox_to_anchor=(0.80, 1.0), handlelength=0.9, handletextpad=0.4, labelspacing=0.25, borderaxespad=0.1)
    style.letter(ax, "b", dx=-0.21, dy=1.06)

    # c：每次决策时零线离最近的 45° 整数倍多少度
    ax = fig.add_axes([0.745, 0.600, 0.235, 0.290])
    edges = np.arange(0.0, 25.1, 2.5)
    for one, colour, label in ((rehearsal["before"], BEFORE, "Rehearsal before"), (rehearsal["now"], BOUND, "Rehearsal"), (exam["now"], "#56B4E9", "Exam")):
        ax.stairs(np.histogram(one["off_45_deg"], bins=edges)[0], edges, color=colour, lw=1.0, label=f"{label} ({len(one['off_45_deg'])})")
    ax.set_xlim(0, 22.5)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_ylim(0, 1.5 * ax.get_ylim()[1])
    ax.set_xlabel("Zero line: degrees from the\nnearest multiple of 45°")
    ax.set_ylabel("Decisions")
    ax.legend(loc="upper right", handlelength=0.9, handletextpad=0.4, labelspacing=0.25, borderaxespad=0.1)
    style.letter(ax, "c", dx=-0.21, dy=1.06)

    # d–f：第 67 节被拦停的三条任务
    kinds = ("Hold still", "Move 200 µm with the push", "Move 200 µm against the push")
    for k, (name, one) in enumerate(rehearsal["stopped_before"].items()):
        ax = fig.add_axes([0.065 + 0.226 * k, 0.105, 0.165, 0.300])
        before, now = one["from_goal_um"]["before"], one["from_goal_um"]["now"]
        ax.axhspan(0, 20, color="#E6E6E6", lw=0, zorder=0)
        ax.plot(range(len(before)), before, color=BEFORE, lw=1.0)
        ax.plot(len(before) - 1, before[-1], "x", color="#222222", ms=4.0, mew=0.9, zorder=4)
        ax.plot(range(len(now)), now, color=BOUND, lw=1.0)
        ax.set_xlim(0, max(len(before), len(now)) - 1)
        ax.set_ylim(0, None)
        ax.set_xlabel("Steps")
        if k == 0:
            ax.set_ylabel("Cluster centre from the goal (µm)")
        ax.set_title(f"Start {name.split('_')[1]}:\n{kinds[int(name.split('_')[2])].lower()}", pad=3)
        style.letter(ax, "def"[k], dx=-0.22, dy=1.12)

    # g：排练里稳住的四条任务
    ax = fig.add_axes([0.800, 0.105, 0.180, 0.300])
    ax.axhspan(0, 20, color="#E6E6E6", lw=0, zorder=0)
    for one, colour in ((rehearsal["before"], BEFORE), (rehearsal["now"], BOUND)):
        for stay in one.get("stay", {}).values():
            ax.plot(range(1, len(stay["from_goal_um"]) + 1), stay["from_goal_um"], color=colour, lw=0.8, alpha=0.9)
    ax.set_xlim(1, 20)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_ylim(0, None)
    ax.set_xlabel("Steps")
    ax.set_ylabel("Cluster centre from the goal (µm)")
    ax.set_title("Hold-still tasks\nthat ran to the end", pad=3)
    style.letter(ax, "g", dx=-0.36, dy=1.12)

    fig.legend(handles=[Line2D([], [], color=BEFORE, lw=1.4, label="Before: solver as it was; a swirl number above the line stops the task"),
                        Line2D([], [], color=BOUND, lw=1.4, label="Now: solver with the bound; a swirl number above the line blocks the candidate"),
                        Line2D([], [], color="#222222", lw=0.6, ls=":", label="Pass line (a); check line of the controller (b)"),
                        Line2D([], [], color="#222222", marker="x", ls="", ms=4.0, mew=0.9, label="Task stopped by the check (d–f)")],
               loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.6, columnspacing=1.4, labelspacing=0.3)
    style.save(fig, out_dir, "fig_swirl_bound_tests")


if __name__ == "__main__":
    dict(check=check, tests=tests)[sys.argv[1]](*sys.argv[2:])
