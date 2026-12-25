"""“补偏离中心的闭环数据”这一轮的图（“第 12 轮改动清单：补偏离中心的闭环数据（固定显卡开关，成绩只看总数）”，README 第 62 节）。
图上的字是英文（泡泡团写 cluster）。

用法（在本工程根目录；只要 numpy 和 matplotlib）：
    python -m worldmodel.figures.off_centre data  OUT_DIR REPORT_JSON LOOP_DIR TRAIN_DATA
    python -m worldmodel.figures.off_centre model OUT_DIR REPORT_JSON CHECKS_DIR
    python -m worldmodel.figures.off_centre steps OUT_DIR STEPS_JSON
REPORT_JSON：data/20261225_run_scripts/round12/report.py 写的汇总；LOOP_DIR：480 条收数据的闭环任务的文件夹；TRAIN_DATA：并进闭环任务
以后的训练样本文件夹（dataset_main_clump.npz；候选号不小于 FIRST_NUMBER 的行是这一轮并进去的）；CHECKS_DIR：train.sh 写的重答
（retold_<模型>_<组名>.json）所在的文件夹；STEPS_JSON：planner/steps_to_go.py 写的结果。

data  OUT_DIR/fig_off_centre_data（PNG + PDF；183 毫米宽，五格）：
    a  每种控制器一小格：160 个目标相对起点的位置（横 = 沿通道，纵 = 横跨通道），一个目标一个点；颜色 = 这条任务怎么结束的，
       点的形状 = 起点是圆的还是长的；十字 = 起点。小格的标题写到位几条
    b  到位率和它的 95 % Wilson 区间：每种控制器三个点 —— 全部 160 条、圆的起点 80 条、长的起点 80 条
    c  总步数：每种控制器一根柱（160 条任务走的步数之和），柱上写数
    d  强线形声阱的每一步：沿通道漂了多少（纵）对这一步之前团离芯片中心的沿通道位置（横）；这一轮的数据和确认考试两遍里模型的步
       各一种颜色，各画拟合的直线，图例里写斜率
    e  线形声阱对准团心的步（团的等效直径不小于 LARGE_UM）在训练样本里按沿通道位置的分布：原来的训练集和这一轮并进去的各一条
model OUT_DIR/fig_off_centre_model（PNG + PDF；183 毫米宽，四格）：
    a  过关线 12-2 的 13 步（按执行时团的沿通道位置排）：每一步三个点 —— 实测的沿通道漂移、默认模型预测的、新模型预测的；
       横线 = 各自的平均，虚线 = 过关线
    b  第 60 节确认考试里执行过的强线形声阱的全部步（两种控制器的任务都算）：模型预测的沿通道漂移（纵）对实测的（横），
       默认模型、新模型各一种颜色；斜线 = 预测和实测一样
    c  26 条模型任务：每条一行，新模型和默认模型各用了几步（默认模型在考试的 18 条上有两遍），没到位的画空心；标题写总数
    d  两类动作的位置误差范围：默认模型和新模型各一根柱，柱上写范围和样本数
steps OUT_DIR/fig_steps_to_go（PNG + PDF；183 毫米宽，四格）：
    a  检验轨迹的每个决策点：估计的“还差几步”对真实剩余步数
    b  和真实剩余步数的排序相关：学出来的函数、手写的打分；虚线 = 事先定的 0.85
    c  16 道搬运题的第一次决策：照“还差几步”最小挑的是不是搬运
    d  强拉长步：强拉长减弱拉长的“还差几步”，把团推出圈的步和没推出圈的步分开
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from . import style
from .unit_model import ENDS, ending

CONTROLLERS = (("hand", "Fixed rule", "#CC79A7"), ("model", "Model", "#0072B2"), ("model_explore", "Model with random picks", "#E69F00"))
STRONG_LINES = (5, 6, 7, 8)                                           # 强的线形声阱的候选号
LARGE_UM = 120.0                                                      # e：等效直径不小于它算大团
FIRST_NUMBER = 123                                                    # e：候选号不小于它的行是这一轮并进去的闭环任务
NEW, EARLIER, MEASURED = "#0072B2", "#9A9A9A", "#000000"              # 这一轮的 / 以前的 / 实测的
EXAM_GROUPS = ("back", "far", "across", "rounder", "move_reshape")    # 确认考试的五组
TASK_GROUPS = (("expected", "shape", "Reach a shape"), ("expected", "move", "Move 150 µm along the channel"), ("back", "move", "Move 150 µm back"),
               ("far", "move", "Move 300 µm along the channel"), ("across", "move", "Move 100 µm across the channel"),
               ("rounder", "shape", "Make a long cluster rounder"), ("move_reshape", "move", "Move 150 µm, then reshape"))   # model 的 c：结果文件夹、任务种类、图里的名字
START_NAMES = {130055: "Round start 1", 130063: "Round start 2", 130071: "Long start 1", 130079: "Long start 2"}   # 四个考试用的起点


def results_of(loop_dir):
    """一遍闭环里做完的任务：(TASK.json, RESULT.json) 一列。"""
    loop_dir = Path(loop_dir)
    names = [name for name in json.loads((loop_dir / "TASKS.json").read_text()) if (loop_dir / "tasks" / name / "RESULT.json").is_file()]
    return [(json.loads((loop_dir / "tasks" / name / "TASK.json").read_text()), json.loads((loop_dir / "tasks" / name / "RESULT.json").read_text())) for name in names]


def strong_line_steps(some):
    """一批任务里执行过的强线形声阱的步（做完以后量得到状态的）：(之前的沿通道位置, 沿通道漂了多少)。同 report.py。"""
    place, drift = [], []
    for one in some:
        after = [step["state"] for step in one["history"][1:]] + [one["state"]]
        for step, state in zip(one["history"], after):
            if step["candidate"] in STRONG_LINES and state is not None:
                place.append(step["state"]["along_um"])
                drift.append(state["along_um"] - step["state"]["along_um"])
    return np.array(place), np.array(drift)


def data(out_dir, report_json, loop_dir, train_data):
    """收数据的 480 条任务的图（见本文件开头）。"""
    style.use_arial()
    report = json.loads(Path(report_json).read_text())
    tasks = results_of(loop_dir)
    width = style.PAGE_WIDTH_IN
    map_w, map_h, left, top, gap = 3.05, 3.05 * 230 / 640, 0.52, 0.24, 0.30   # 英寸：a 的一小格多宽多高，左边、上面留白，小格之间的缝
    key_top = top + 3 * map_h + 2 * gap + 0.40                        # a 的图例从哪里往下写
    low = key_top + 0.42 + 0.62                                       # d、e 两格的上沿（它们的图例写在格子上面）
    height = low + 1.75 + 0.44
    fig = plt.figure(figsize=(width, height))
    box = lambda x_in, top_in, w_in, h_in: fig.add_axes([x_in / width, 1 - (top_in + h_in) / height, w_in / width, h_in / height])

    used = set()
    for k, (key, name, _) in enumerate(CONTROLLERS):                  # a
        ax = box(left, top + k * (map_h + gap), map_w, map_h)
        mine = [(task, one) for task, one in tasks if one["controller"] == key]
        ax.plot(0, 0, marker="+", ms=7, color="black", mew=0.8, zorder=2)
        for task, one in mine:
            used.add(ending(one))
            ax.plot(one["goal"]["along_um"] - task["start"]["along_um"], one["goal"]["across_um"] - task["start"]["across_um"], ls="none",
                    marker="^" if one["long"] else "o", ms=3.6, mfc=ENDS[ending(one)][1], mec="#444444", mew=0.3, zorder=3 + (ending(one) != 0))
        ax.set_xlim(-320, 320)
        ax.set_ylim(-115, 115)
        ax.set_aspect("equal")
        ax.set_yticks([-100, 0, 100])
        ax.set_ylabel("Across (µm)")
        ax.text(0.0, 1.03, f"{name}: reached {sum(one['success'] for _, one in mine)} of {len(mine)}", transform=ax.transAxes, ha="left", va="bottom", fontsize=7)
        if k == 0:
            style.letter(ax, "a", dx=-0.10, dy=1.03)
        if k < 2:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Goal position along the channel, relative to the start (µm)")
    fig.legend(handles=[Line2D([], [], ls="none", marker="s", ms=4.5, mfc=ENDS[j][1], mec="#444444", mew=0.3, label=ENDS[j][0]) for j in sorted(used)]
               + [Line2D([], [], ls="none", marker="o", ms=3.6, mfc="white", mec="#444444", mew=0.5, label="Round start"),
                  Line2D([], [], ls="none", marker="^", ms=3.6, mfc="white", mec="#444444", mew=0.5, label="Long start"),
                  Line2D([], [], ls="none", marker="+", ms=6, color="black", mew=0.8, label="Start position")],
               loc="upper left", bbox_to_anchor=((left - 0.08) / width, 1 - key_top / height), ncol=4, fontsize=7, frameon=False,
               columnspacing=1.1, handletextpad=0.3, labelspacing=0.3, borderaxespad=0.0)

    right = left + map_w + 0.78                                       # b、c 的左沿
    ax = box(right, top + 0.16, width - right - 0.12, 1.39)           # b（图例写在格子上面）
    marks = (("all", "All goals", "o", True, -0.2), ("round_starts", "Round starts", "o", False, 0.0), ("long_starts", "Long starts", "^", False, 0.2))
    lowest = 1.0
    for k, (key, name, colour) in enumerate(CONTROLLERS):
        for part, label, marker, filled, shift in marks:
            row = report["collected"][key] if part == "all" else report["collected"][key][part]
            share, (lo, hi) = row["reached_share"], row["interval_95"]
            lowest = min(lowest, lo)
            ax.errorbar(k + shift, share, yerr=[[max(share - lo, 0.0)], [max(hi - share, 0.0)]], color=colour, lw=0.8, capsize=1.8, capthick=0.8, marker=marker, ms=4.6 if filled else 4.0,
                        mfc=colour if filled else "white", mec=colour, mew=0.9, zorder=3)
    ax.set_xticks(range(len(CONTROLLERS)))
    ax.set_xticklabels([name.replace(" with ", "\nwith ") for _, name, _ in CONTROLLERS], fontsize=7)
    ax.set_xlim(-0.55, len(CONTROLLERS) - 0.45)
    ax.set_ylim(np.floor(lowest * 10 - 0.5) / 10, 1.005)
    ax.set_ylabel("Share of goals reached\n(95 % interval)")
    ax.legend(handles=[Line2D([], [], ls="none", marker=marker, ms=4.6 if filled else 4.0, mfc="#555555" if filled else "white", mec="#555555", mew=0.9, label=label)
                       for _, label, marker, filled, _ in marks], loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, fontsize=7, handletextpad=0.2, columnspacing=0.9,
              borderaxespad=0.2)
    style.letter(ax, "b", dx=-0.17, dy=1.12)

    ax = box(right, top + 1.55 + 0.72, width - right - 0.12, 3 * map_h + 2 * gap - 1.55 - 0.72)   # c
    totals = [report["collected"][key]["total_steps"] for key, _, _ in CONTROLLERS]
    ax.bar(range(len(CONTROLLERS)), totals, width=0.56, color=[colour for _, _, colour in CONTROLLERS], edgecolor="none")
    for k, total in enumerate(totals):
        ax.text(k, total, f"{total:,}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(len(CONTROLLERS)))
    ax.set_xticklabels([name.replace(" with ", "\nwith ") for _, name, _ in CONTROLLERS], fontsize=7)
    ax.set_xlim(-0.55, len(CONTROLLERS) - 0.45)
    ax.set_ylim(0, max(totals) * 1.14)
    ax.set_ylabel("Steps used in total\n(160 tasks)")
    style.letter(ax, "c", dx=-0.17, dy=1.03)

    ax = box(left, low, 3.55, 1.75)                                   # d
    exam_dirs = [Path(folder) / group for folder in ("data/20261223_closed_loop_exam", "data/20261224_closed_loop_exam_group_gpu")
                 for group in ("back", "far", "across", "rounder", "move_reshape")]
    sets = ((strong_line_steps([one for _, one in tasks]), report["drift"]["new_data"], NEW, "o", "Tasks of this round, all three controllers"),
            (strong_line_steps([one for folder in exam_dirs for _, one in results_of(folder) if one["controller"] == "model"]), report["drift"]["exam_two_runs_model"],
             "#D55E00", "D", "Confirmation exam, model (two runs)"))
    for (place, drift), fit, colour, marker, label in sets:
        ax.plot(place, drift, ls="none", marker=marker, ms=2.6 if marker == "o" else 2.9, mfc=colour, mec="white", mew=0.25, alpha=0.85, zorder=3 if marker == "D" else 2)
        ends = np.array(fit["place_low_high_um"])
        ax.plot(ends, fit["intercept_um"] + fit["slope"] * ends, color=colour, lw=1.1, marker=marker, ms=3.0, mfc=colour, mec="white", mew=0.25, markevery=[], zorder=4,
                label=f"{label}: slope {fit['slope']:.3f} (n = {fit['steps']})".replace("-", "−"))
    ax.axhline(0, color="#999999", lw=0.5, zorder=1)
    ax.set_xlabel("Position along the channel before the step,\nfrom the chip centre (µm)")
    ax.set_ylabel("Drift along the channel\nin one step (µm)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=7, handlelength=1.4, labelspacing=0.3, borderaxespad=0.2)
    style.letter(ax, "d", dx=-0.11, dy=1.20)

    ax = box(left + 3.55 + 0.78, low, width - (left + 3.55 + 0.78) - 0.12, 1.75)   # e
    rows = np.load(Path(train_data) / "dataset_main_clump.npz")
    aimed = (rows["clump"] == 0) & (rows["trap_kind"] == 0) & (rows["aim_offset_um"] == 0) & (rows["before_extra"][:, 0, 1] >= LARGE_UM)
    added = rows["fork_candidate"] >= FIRST_NUMBER
    edges = np.arange(-350, 351, 50)
    for keep, colour, label in ((aimed & ~added, EARLIER, "Training set before this round"), (aimed & added, NEW, "Added in this round")):
        place = rows["before"][keep, 0, 0]
        counts = np.histogram(place, edges)[0]
        ax.stairs(counts, edges, color=colour, lw=1.1, label=f"{label} (n = {int(((place >= edges[0]) & (place <= edges[-1])).sum()):,})")
    ax.set_yscale("log")
    ax.set_xlim(edges[0], edges[-1])
    ax.set_xlabel("Position along the channel before the step,\nfrom the chip centre (µm)")
    ax.set_ylabel("Steps with a line trap centred on\na cluster of at least 120 µm")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=7, handlelength=1.4, labelspacing=0.3, borderaxespad=0.2)
    style.letter(ax, "e", dx=-0.19, dy=1.20)
    style.save(fig, out_dir, "fig_off_centre_data")


def model(out_dir, report_json, checks_dir):
    """新模型的四条过关线的图（见本文件开头）。"""
    style.use_arial()
    report = json.loads(Path(report_json).read_text())
    width = style.PAGE_WIDTH_IN
    rows_c = report["line_12_4"]["each"]
    high_c = 0.118 * (len(rows_c) + len(TASK_GROUPS)) + 0.1           # c 多高：一条任务一行，每组前面空一行写组名
    top, high_a, low = 0.50, 1.75, 0.50 + 1.75 + 1.22                 # 英寸：上面留白、a 和 b 多高、c 和 d 的上沿
    height = low + high_c + 0.42
    fig = plt.figure(figsize=(width, height))
    box = lambda x_in, top_in, w_in, h_in: fig.add_axes([x_in / width, 1 - (top_in + h_in) / height, w_in / width, h_in / height])
    kinds = (("measured_um", "Measured", MEASURED, "o"), ("default_model_um", "Default model", EARLIER, "s"), ("new_model_um", "Model trained further in this round", NEW, "D"))

    ax = box(0.52, top, 3.75, high_a)                                 # a
    line = report["line_12_2"]
    some = sorted(line["each"], key=lambda one: one["along_um"])
    for key, label, colour, marker in kinds:
        ax.plot(range(len(some)), [one[key] for one in some], ls="none", marker=marker, ms=3.8, mfc=colour, mec="white", mew=0.3, zorder=3)
        value = line[key.replace("_um", "_mean_um")]
        ax.axhline(value, color=colour, lw=0.9, zorder=2, label=f"{label}: mean {value:+.1f} µm".replace("-", "−"))
    ax.axhline(line["needed_um"], color="black", lw=0.6, ls=(0, (4, 2)), zorder=1, label=f"Pass line for the model: {line['needed_um']:g} µm")
    ax.set_xticks(range(len(some)))
    ax.set_xticklabels([f"{one['along_um']:.0f}" for one in some], fontsize=7)
    ax.set_xlim(-0.6, len(some) - 0.4)
    ax.set_xlabel("Position along the channel before the step, from the chip centre (µm)")
    ax.set_ylabel("Drift along the channel\nin one strong line-trap step (µm)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=7, handlelength=1.4, labelspacing=0.3, columnspacing=1.2, borderaxespad=0.2)
    style.letter(ax, "a", dx=-0.09, dy=1.12)

    ax = box(0.52 + 3.75 + 0.72, top, 1.75, high_a)                   # b
    ax.set_anchor("S")
    told = {name: [task for group in EXAM_GROUPS for task in json.loads((Path(checks_dir) / f"retold_{name}_{group}.json").read_text())["tasks"]]
            for name in ("default", "off_centre")}
    reach = [0.0, 0.0]
    for name, colour, marker in (("default", EARLIER, "s"), ("off_centre", NEW, "D")):
        acts = [one for task in told[name] for one in task["actions"] if one["candidate"] in STRONG_LINES and one["measured"] is not None]
        measured = np.array([one["measured"]["along_um"] - one["state"]["along_um"] for one in acts])
        said = np.array([np.mean(one["told"]["along_um"]) - one["state"]["along_um"] for one in acts])
        ax.plot(measured, said, ls="none", marker=marker, ms=2.9, mfc=colour, mec="white", mew=0.25, alpha=0.9, zorder=3 if name == "off_centre" else 2)
        reach = [min(reach[0], measured.min(), said.min()), max(reach[1], measured.max(), said.max())]
    reach = [np.floor(reach[0] - 1), np.ceil(reach[1] + 1)]
    ax.plot(reach, reach, color="black", lw=0.6, ls=(0, (4, 2)), zorder=1)
    ax.axhline(0, color="#999999", lw=0.5, zorder=0)
    ax.axvline(0, color="#999999", lw=0.5, zorder=0)
    ax.set_xlim(*reach)
    ax.set_ylim(*reach)
    ax.set_aspect("equal")
    ax.set_xlabel("Measured drift along the channel (µm)")
    ax.set_ylabel("Predicted drift (µm)")
    ax.text(0.0, 1.03, f"All strong line-trap steps\nof the exam (n = {len(measured)})", transform=ax.transAxes, ha="left", va="bottom", fontsize=7, linespacing=1.15)
    style.letter(ax, "b", dx=-0.16, dy=1.03)

    left_c, wide_c = 1.62, 2.65
    ax = box(left_c, low, wide_c, high_c)                             # c
    edge = (0.06 - left_c) / wide_c                                   # 页面左边 0.06 英寸处，换成这一格的横坐标
    y, ticks, names = 0.0, [], []
    for group, kind, title in TASK_GROUPS:
        ax.text(edge, y, title, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7)
        y += 1
        for one in [one for one in rows_c if one["group"] == group and one["name"].startswith(kind) and one["name"].endswith("_model")]:
            for old in one["default_model"]:
                ax.plot(old["steps"], y, ls="none", marker="s", ms=3.6, mfc=EARLIER if old["reached"] else "white", mec=EARLIER, mew=0.8, zorder=2)
            ax.plot(one["steps"], y, ls="none", marker="D", ms=3.6, mfc=NEW if one["reached"] else "white", mec=NEW, mew=0.8, zorder=3)
            ticks.append(y)
            names.append(START_NAMES[int(one["name"].split("_")[1])])
            y += 1
    ax.set_yticks(ticks)
    ax.set_yticklabels(names, fontsize=7)
    ax.set_ylim(y - 0.3, -0.7)
    ax.set_xlim(0, max(max(one["steps"], *(old["steps"] for old in one["default_model"])) for one in rows_c) + 2)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="x", color="#E6E6E6", lw=0.4)
    ax.set_axisbelow(True)
    ax.set_xlabel("Steps used")
    new, old = report["line_12_4"]["new_model"], report["line_12_4"]["default_model"]
    before = [old["expected"]["reached"] + run["reached"] for run in old["exam_runs"]]
    ax.text(edge + 0.20 / wide_c, 1.0 + 0.30 / high_c, f"Model trained further in this round: reached {new['reached']} of {new['tasks']}, {new['events']} events, {new['total_steps']} steps\n"
            f"Default model: reached {' and '.join(str(count) for count in before)} of {old['expected']['tasks'] + old['exam_runs'][0]['tasks']} (two runs of the exam tasks)",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=7, linespacing=1.2)
    ax.legend(handles=[Line2D([], [], ls="none", marker="D", ms=3.6, mfc=NEW, mec=NEW, mew=0.8, label="Model trained further in this round"),
                       Line2D([], [], ls="none", marker="s", ms=3.6, mfc=EARLIER, mec=EARLIER, mew=0.8, label="Default model"),
                       Line2D([], [], ls="none", marker="o", ms=3.6, mfc="white", mec="#555555", mew=0.8, label="Open marker: goal not reached")],
              loc="lower left", bbox_to_anchor=(edge - 0.02, 1.0), ncol=3, fontsize=7, handletextpad=0.2, columnspacing=0.9, borderaxespad=0.2)
    ax.text(edge, 1.0 + 0.47 / high_c, "c", transform=ax.transAxes, fontsize=8, fontweight="bold", ha="left", va="bottom")

    left = left_c + wide_c + 0.95
    ax = box(left, low, width - left - 0.12, min(high_c, 2.1))        # d
    ranges = report["line_12_3"]
    for k, (key, name) in enumerate((("transport", "Transport"), ("other", "Other\nactions"))):
        for shift, which, colour in ((-0.25, "default_model", EARLIER), (0.25, "new_model", NEW)):
            one = ranges[which]["ranges"][key]["position_um"]
            ax.bar(k + shift, one["range"], width=0.44, color=colour, edgecolor="none")
            ax.text(k + shift, one["range"], f"{one['range']:.1f}\n(n = {one['samples']})", ha="center", va="bottom", fontsize=7, linespacing=1.1)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Transport", "Other\nactions"], fontsize=7)
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0, 1.25 * max(ranges[which]["ranges"]["transport"]["position_um"]["range"] for which in ("default_model", "new_model")))
    ax.set_ylabel("Measured 90 % range of the\nposition error of one action (µm)")
    ax.legend(handles=[Line2D([], [], ls="none", marker="s", ms=4.5, mfc=EARLIER, mec="none", label="Default model"),
                       Line2D([], [], ls="none", marker="s", ms=4.5, mfc=NEW, mec="none", label="Model trained further in this round")],
              loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=1, fontsize=7, handletextpad=0.2, labelspacing=0.3, borderaxespad=0.2)
    style.letter(ax, "d", dx=-0.22, dy=1.17)
    style.save(fig, out_dir, "fig_off_centre_model")


def steps(out_dir, steps_json):
    """“还差几步”的离线检查的图（见本文件开头）。"""
    style.use_arial()
    made = json.loads(Path(steps_json).read_text())
    four, points = made["four_numbers"], {name: np.array(values) for name, values in made["points"].items() if name != "tasks"}
    width, height = style.PAGE_WIDTH_IN, 2.55
    fig = plt.figure(figsize=(width, height))
    box = lambda x_in, w_in: fig.add_axes([x_in / width, 0.48 / height, w_in / width, (height - 0.48 - 0.42) / height])
    head = lambda ax, text, title: (style.letter(ax, text, dx=-0.02, dy=1.09), ax.text(0.02, 1.09, title, transform=ax.transAxes, ha="left", va="bottom", fontsize=7))

    ax = box(0.42, 1.45)                                              # a
    deciding = ~points["final"].astype(bool)
    true, estimate = points["true"][deciding], points["estimate"][deciding]
    shift = np.random.default_rng(0).uniform(-0.3, 0.3, len(true))    # 真实剩余步数是整数：左右错开一点，点不叠在一起
    ax.plot(true + shift, estimate, ls="none", marker="o", ms=2.2, mfc=NEW, mec="none", alpha=0.45, zorder=2)
    reach = max(true.max(), estimate.max()) + 1
    ax.plot([0, reach], [0, reach], color="black", lw=0.6, ls=(0, (4, 2)), zorder=3)
    ax.set_xlim(0, reach)
    ax.set_ylim(0, reach)
    ax.set_xlabel("Steps actually left")
    ax.set_ylabel("Estimated steps to go")
    ax.text(0.04, 0.96, f"Mean absolute error\n{four['accuracy']['mean_abs_error']:.2f} steps\n(n = {four['accuracy']['decision_points']})", transform=ax.transAxes, ha="left", va="top",
            fontsize=7, linespacing=1.15)
    head(ax, "a", "Decision points of the exam tasks")

    ax = box(0.42 + 1.45 + 0.62, 1.05)                                # b
    values = (four["accuracy"]["rank_correlation"], four["accuracy"]["hand_score_rank_correlation"])
    ax.bar([0, 1], values, width=0.56, color=[NEW, EARLIER], edgecolor="none")
    for k, value in enumerate(values):
        ax.text(k, value, f"{value:.2f}", ha="center", va="bottom", fontsize=7)
    ax.axhline(made["config"]["read"]["rank_correlation_min"], color="black", lw=0.6, ls=(0, (4, 2)))
    ax.text(-0.45, made["config"]["read"]["rank_correlation_min"] + 0.012, f"Pre-set line: {made['config']['read']['rank_correlation_min']:g}", ha="left", va="bottom", fontsize=7)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Learned\nsteps to go", "Hand-written\nscore"], fontsize=7)
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Rank correlation with\nthe steps actually left")
    head(ax, "b", "Ordering")

    ax = box(0.42 + 1.45 + 0.62 + 1.05 + 0.62, 0.85)                  # c
    first = four["first_decisions"]
    ax.bar([0, 1], [first["transport"], first["tasks"] - first["transport"]], width=0.56, color=[NEW, EARLIER], edgecolor="none")
    for k, value in enumerate((first["transport"], first["tasks"] - first["transport"])):
        inside = value > first["tasks"] / 2                             # 高的柱子把数写在柱子里，不和上面的线挤在一起
        ax.text(k, value - 0.35 if inside else value, str(value), ha="center", va="top" if inside else "bottom", fontsize=7, color="white" if inside else "black")
    ax.axhline(first["tasks"], color="black", lw=0.6, ls=(0, (4, 2)))
    ax.text(-0.45, first["tasks"] + 0.2, f"Pre-set line: {first['tasks']}", ha="left", va="bottom", fontsize=7)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Transport", "Another\naction"], fontsize=7)
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(0, first["tasks"] * 1.16)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel(f"Move tasks ({first['tasks']}), by the first action\nwith the fewest steps to go")
    head(ax, "c", "First decisions")

    left = 0.42 + 1.45 + 0.62 + 1.05 + 0.62 + 0.85 + 0.72
    ax = box(left, width - left - 0.10)                               # d
    rows = four["stretch_steps"]["each"]
    circle = made["config"]["standards"][0]["tolerance_um"]
    for pushed, colour, marker, label in ((True, "#D55E00", "D", "Pushed out of the circle"), (False, NEW, "o", "Stayed inside")):
        some = [one for one in rows if one["pushed_out"] == pushed]
        ax.plot([one["distance_after_um"] for one in some], [one["strong_steps_to_go"] - one["weak_steps_to_go"] for one in some], ls="none", marker=marker, ms=3.4,
                mfc=colour, mec="white", mew=0.3, label=f"{label} (n = {len(some)})", zorder=3)
    ax.axhline(0, color="#999999", lw=0.5, zorder=1)
    ax.axvline(circle, color="black", lw=0.6, ls=(0, (4, 2)), zorder=1)
    ax.set_xlabel("Distance from the goal\nafter the strong stretch (µm)")
    ax.set_ylabel("Steps to go after the strong stretch\nminus after the weak stretch")
    ax.legend(loc="lower right", bbox_to_anchor=(1.04, 0.99), fontsize=7, handletextpad=0.2, labelspacing=0.25, borderaxespad=0.2)
    style.letter(ax, "d", dx=-0.30, dy=1.09)
    style.save(fig, out_dir, "fig_steps_to_go")


if __name__ == "__main__":
    dict(data=data, model=model, steps=steps)[sys.argv[1]](*sys.argv[2:])
