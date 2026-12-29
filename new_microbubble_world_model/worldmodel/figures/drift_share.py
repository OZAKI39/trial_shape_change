"""默认模型的“连着走”、把自由漂移直接加进位置的答案：这一轮的图（README 第 71 节）。图上的字是英文（泡泡团写 cluster）。

用法（在本工程根目录；只要 numpy 和 matplotlib）：
    python -m worldmodel.figures.drift_share route OUT_DIR READINGS_JSON
READINGS_JSON：data/20261229_run_scripts/drift_share/route_readings.py 写的（8 条“连着走”每一步、每次决策的数）。出两张（PNG + PDF；183 毫米宽），
每张都是 4 个起点各一列、两条路线（顺着推力走、顶着推力走）各占上下两行：
    OUT_DIR/fig_drift_share_route_steps
        每条路线的上一行：每一步团心实际挪了多少；蓝 = 稳住的步，绿 = 往路标走的步，空心 = 全关的那一步（量自由漂移），
                          橙红 = 超过界线（配置里的 flung_um）的那一步，任务在这一步结束；虚线 = 界线
        每条路线的下一行：每一步以后团心离当前要到的点多远；点线 = 算“到了”的圈的半径（配置里的 tasks.move.tolerance_um）
    OUT_DIR/fig_drift_share_route_terms
        每条路线的上一行：每次决策时控制器的漂移量和积分偏移（都取沿通道的分量）
        每条路线的下一行：每次决策的 18 个候选里，因为失败把握超过 hazard_max 被挡掉的有几个

    python -m worldmodel.figures.drift_share lines OUT_DIR LINE_JSON [NAME=EARLIER_JSON …]
LINE_JSON：data/20261229_run_scripts/drift_share/lines.py 写的第一条线（同名的 .npz 里是每条样本）；EARLIER_JSON：别的模型在同一批样本上的
（只取它们的斜率画在 g、h 里，NAME 是图例里的名字，空格写成下划线）。OUT_DIR/fig_drift_share_line_one（PNG + PDF；183 毫米宽）：
    a–c  减慢倍数小于 2：一对的长条坑、三对的长条坑（横 = 这一步团心实际挪的，只画这一步真实没有失败的样本）、全关（横 = 交进去的
         自由漂移）；纵 = 模型说的位移。都取推力方向上的分量（推力比小于 0.1 的组合取沿通道的）。蓝点 = 样本，灰虚线 = 相等，
         黑线 = 最小二乘直线（过关线看它的斜率）。每格的范围取这一格样本的 1 %–99 % 再放宽一成，范围外的样本不画、条数写在格里。
    d–f  同 a–c，减慢倍数不小于 2
    g、h 各个模型在这三格的斜率（g 减慢倍数小于 2，h 不小于 2）；小点 = 三个种子各自的，虚线 = 0.8，点线 = 1.25

    python -m worldmodel.figures.drift_share report OUT_DIR LINE_JSON EXAM_JSON
EXAM_JSON：同一个 lines.py 用 all_failure_only 在检验分叉上写的（只有失败出口那一张表）。OUT_DIR/fig_drift_share_report（PNG + PDF；183 毫米宽）：
    a    六种动作 × 减慢倍数两组：这一步真实失败的占多少（蓝 = 进训练的大团新样本，橙 = 检验分叉；实心 = 减慢倍数小于 2，空心 = 不小于 2）
    b    真实失败的步里，失败把握超过 0.2 的占多少
    c    真实失败的步里，失败把握超过 0.5 的占多少
    d    真实没失败的步里，失败把握超过 0.2 的占多少
    e    失败把握的平均 ÷ 真实失败的比例（对数刻度；点线 = 1）
    f    长条的坑：位置预测差的中位数（纵）对“量完自由漂移以后的第几步”（横），减慢倍数两组各一条线；虚线 = 把量到的自由漂移和
         实际位移直接相减的中位数（量到的数过期了多少）
    g    同 f，全关
    h    学出来的份额：四格长条的坑和两格全关里，最陡的方向、最平的方向各漏过去几成（三份模型的平均）

    python -m worldmodel.figures.drift_share later OUT_DIR LINE_TWO_JSON LINE_TWO_DEFAULT_JSON COMBOS_JSON REPORT_JSON EARLIER_REPORT_JSON
LINE_TWO_JSON、LINE_TWO_DEFAULT_JSON：lines.py 用 all 在检验分叉上写的（新模型的、默认模型的；带各自的误差范围）；COMBOS_JSON：
planner/thrust.py 写的组合表（取考试起点的五个组合各是什么）；REPORT_JSON：data/20261228_run_scripts/integral_hold/report.py 在这一轮
的闭环上写的；EARLIER_REPORT_JSON：同一个脚本在第 67 节写的（data/20261228_integral_hold/HOLD_TESTS.json）。
OUT_DIR/fig_drift_share_later（PNG + PDF；183 毫米宽）：
    a    检验分叉的五个组合：位置预测落在这一版模型自己的误差范围里的占多少（蓝 = 新模型，灰 = 默认模型）；虚线 = 80 %
    b    芯片上 0°、5°、10° 各 12 条闭环和平放的考试 18 条：到位几条（蓝 = 新模型、量自由漂移、不带漂移量；灰 = 默认模型带漂移量和
         积分控制，第 67 节）；短横线 = 各自要到位的条数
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
from .integral_hold import MM, use_style
from .thrust import ALL, EXAM, KINDS, LARGE_FROM, SLOW, TRAINING

HOLD, MOVE, OVER = "#0072B2", "#009E73", "#D55E00"                    # 稳住的步、往路标走的步、超过界线的那一步
TERMS = (("b_um", "Drift term", "#222222"), ("c_um", "Integral offset", "#CC79A7"))
ROUTES = ("Route along the push", "Route against the push")           # 任务名里的 00、01
CELLS = (("one_pair_long", "One-pair long pit"), ("three_pair_long", "Three-pair long pit"), ("all_off", "Sound off"))
MODELS = ("#8C8C8C", "#E69F00", "#0072B2")                            # g、h 里各个模型的颜色（最后一个 = 这一版）
OUTLET = (("failed_share", "Steps that truly\nfailed (%)"), ("found_above_0.2", "Failed steps with failure\nconfidence above 0.2 (%)"),
          ("found_above_0.5", "Failed steps with failure\nconfidence above 0.5 (%)"), ("wary_share_of_fine", "Steps that did not fail,\nconfidence above 0.2 (%)"))
ACTIONS = tuple((kind if kind != "transport" else "transport_steps", label) for kind, label, _ in KINDS)


def route(out_dir, readings_json):
    use_style()
    made = json.loads(Path(readings_json).read_text())
    config = json.loads((Path(made["out_dir"]) / "config.json").read_text())
    reach = config["tasks"]["move"]["tolerance_um"]
    seeds = sorted({task["seed"] for task in made["tasks"]})
    tasks = {(task["seed"], int(task["name"].split("_")[2])): task for task in made["tasks"]}
    width, left, gap = 0.186, 0.088, 0.234
    rows = (0.800, 0.625, 0.345, 0.170)                               # 四行的下沿：两条路线各两行
    height = 0.122

    def frame(title_rows):
        fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 156.0 * MM))
        for k, title in enumerate(ROUTES):
            fig.text(left, rows[2 * k] + height + 0.038, title, ha="left", va="bottom", fontweight="bold")
        axes = {}
        for column, seed in enumerate(seeds):
            for k in range(2):
                for part in range(2):
                    ax = fig.add_axes([left + gap * column, rows[2 * k + part], width, height])
                    ax.set_xlim(0.3, max(tasks[(seed, 0)]["steps"], tasks[(seed, 1)]["steps"]) + 0.7)
                    if part == 0:
                        ax.set_title(f"Start {seed}", loc="left", pad=3)
                        ax.tick_params(labelbottom=False)
                    else:
                        ax.set_xlabel("Step of the task")
                    if column == 0:
                        ax.set_ylabel(title_rows[part])
                    axes[(seed, k, part)] = ax
        return fig, axes

    # 第一张：每一步挪了多少、离当前的点多远
    fig, axes = frame(("Centre move in\nthe step (µm)", "Distance to the\ncurrent point (µm)"))
    top_move = max(step["moved_um"] for task in made["tasks"] for step in task["steps_list"]) * 1.08
    top_away = max(step["away_um"] for task in made["tasks"] for step in task["steps_list"]) * 1.08
    for (seed, k), task in tasks.items():
        steps = task["steps_list"]
        count = np.arange(1, len(steps) + 1)
        moved = np.array([step["moved_um"] for step in steps])
        ax = axes[(seed, k, 0)]
        for n, step in enumerate(steps):
            colour = OVER if step["moved_um"] > made["flung_um"] else (HOLD if step["leg"] in (0, 6) else MOVE)
            ax.bar(count[n], moved[n], width=0.72, color="white" if step["candidate"] is None else colour, edgecolor=colour, linewidth=0.6)
        ax.axhline(made["flung_um"], color="#222222", lw=0.6, ls="--")
        ax.set_ylim(0, top_move)
        ax.set_yticks([0, 50, 100, 150])
        ax = axes[(seed, k, 1)]
        ax.plot(count, [step["away_um"] for step in steps], "-o", color="#222222", lw=0.8, ms=2.2)
        ax.axhline(reach, color="#222222", lw=0.6, ls=":")
        ax.set_ylim(0, top_away)
        ax.set_yticks([0, 100, 200])
    fig.legend(handles=[Patch(facecolor=HOLD, edgecolor=HOLD, label="Holding step"), Patch(facecolor=MOVE, edgecolor=MOVE, label="Step towards a waypoint"),
                        Patch(facecolor="white", edgecolor=HOLD, label="Sound off (free drift measured)"),
                        Patch(facecolor=OVER, edgecolor=OVER, label=f"Step over the {made['flung_um']:.0f} µm limit (task ends)"),
                        Line2D([], [], color="#222222", lw=0.6, ls="--", label=f"{made['flung_um']:.0f} µm limit"),
                        Line2D([], [], color="#222222", lw=0.6, ls=":", label=f"{reach:.0f} µm circle")],
               loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, handlelength=1.4, columnspacing=2.0, handletextpad=0.5)
    style.save(fig, out_dir, "fig_drift_share_route_steps")
    plt.close(fig)

    # 第二张：每次决策的漂移量和积分偏移、被 hazard_max 挡掉的候选
    fig, axes = frame(("Along the\nchannel (µm)", "Candidates blocked\n(of 18)"))
    values = [one[key][0] for task in made["tasks"] for one in task["decisions"] for key, _, _ in TERMS]
    low, high = min(values + [0.0]), max(values)
    for (seed, k), task in tasks.items():
        first = task["steps_list"][0]["step"]
        count = np.array([one["step"] - first + 1 for one in task["decisions"]])
        ax = axes[(seed, k, 0)]
        for key, _, colour in TERMS:
            ax.plot(count, [one[key][0] for one in task["decisions"]], "-o", color=colour, lw=0.8, ms=2.2)
        ax.axhline(0.0, color="#8C8C8C", lw=0.5)
        ax.set_ylim(low - 0.08 * (high - low), high + 0.08 * (high - low))
        ax = axes[(seed, k, 1)]
        ax.bar(count, [one["blocked_by_hazard"] for one in task["decisions"]], width=0.72, color="#7A7A7A")
        ax.set_ylim(0, 18)
        ax.set_yticks([0, 6, 12, 18])
    fig.legend(handles=[Line2D([], [], color=colour, lw=0.8, marker="o", ms=2.2, label=f"{label} at the decision") for _, label, colour in TERMS]
               + [Patch(facecolor="#7A7A7A", label=f"Candidates with failure confidence above {made['hazard_max']:g}")],
               loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, handlelength=1.6, columnspacing=1.6, handletextpad=0.5)
    style.save(fig, out_dir, "fig_drift_share_route_terms")


def lines(out_dir, line_json, *earlier):
    use_style()
    made, each = json.loads(Path(line_json).read_text()), np.load(Path(line_json).with_suffix(".npz"))
    models = [(name.replace("_", " "), json.loads(Path(path).read_text())) for name, path in (one.split("=", 1) for one in earlier)]
    models.append(("This model", made))
    true, said, free = ((each[key] * each["way"]).sum(axis=1) for key in ("true_move_um", "said_move_um", "free_drift_um"))
    large = each["used"] & (each["start_seed"] >= LARGE_FROM)
    slow = np.where(each["slow_factor"] < made["slow_split"], SLOW[0][0], SLOW[1][0])
    height_mm = 126.0
    side = 0.150                                                      # 每格是正方形：宽占整版的这么多
    tall = side * 183.0 / height_mm
    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, height_mm * MM))
    for row, (group, title) in enumerate(SLOW):
        bottom = 0.585 - 0.500 * row
        fig.text(0.070, bottom + tall + 0.132, title, ha="left", va="bottom", fontweight="bold")
        for column, (kind, label) in enumerate(CELLS):
            ax = fig.add_axes([0.070 + 0.218 * column, bottom, side, tall])
            off = kind == "all_off"
            cell = made["all_off"][group] if off else made["long_pits"][f"{kind}/{group}"]
            keep = large & (each["kind"] == kind) & (slow == group) & (off | ~each["failed"])
            x, y = (free if off else true)[keep], said[keep]
            low, high = np.percentile(np.concatenate([x, y]), [1, 99])
            low, high = low - 0.1 * (high - low) - 1.0, high + 0.1 * (high - low) + 1.0
            shown = (x >= low) & (x <= high) & (y >= low) & (y <= high)
            ax.plot(x[shown], y[shown], "o", ms=1.6, mfc=TRAINING, mec="none", alpha=0.35, rasterized=True, zorder=2)
            ax.plot([low, high], [low, high], color="#8C8C8C", lw=0.6, ls="--", zorder=3)
            ax.plot([low, high], [cell["slope"] * low + cell["intercept_um"], cell["slope"] * high + cell["intercept_um"]], color=ALL, lw=0.9, zorder=4)
            ax.set_xlim(low, high)
            ax.set_ylim(low, high)
            ax.locator_params(nbins=3)
            note = f"slope {cell['slope']:.2f}\nn = {cell['samples']:,}" + (f" ({int((~shown).sum()):,} off scale)" if (~shown).any() else "")
            ax.text(0.0, 1.04, f"{label}\n{note}", transform=ax.transAxes, ha="left", va="bottom", linespacing=1.2)
            ax.set_xlabel("Free drift given to the model (µm)" if off else "Measured move (µm)")
            if column == 0:
                ax.set_ylabel("Model's move (µm)")
            style.letter(ax, "abcdef"[3 * row + column], dx=-0.20, dy=1.40)

        # g、h：各个模型在这三格的斜率
        ax = fig.add_axes([0.762, bottom, 0.225, tall])
        for column, (kind, label) in enumerate(CELLS):
            for k, (name, one) in enumerate(models):
                cell = one["all_off"][group] if kind == "all_off" else one["long_pits"][f"{kind}/{group}"]
                at = column + 0.24 * (k - (len(models) - 1) / 2)
                colour = MODELS[k - len(models)]
                ax.plot([at] * len(cell["by_seed"]), cell["by_seed"], "o", ms=1.8, mfc="white", mec=colour, mew=0.5, zorder=3)
                ax.plot(at, cell["slope"], "o", ms=4.0, mfc=colour, mec="none", zorder=4, label=name if column == 0 else None)
        ax.axhline(made["slope_min"], color="#222222", lw=0.6, ls="--")
        ax.axhline(made["returned_between"][1], color="#222222", lw=0.6, ls=":")
        ax.axhline(0.0, color="#8C8C8C", lw=0.5)
        ax.set_xlim(-0.55, len(CELLS) - 0.45)
        ax.set_ylim(-0.12, 1.42)
        ax.set_xticks(range(len(CELLS)))
        ax.set_xticklabels([label.replace(" long pit", "\nlong pit").replace("Sound off", "Sound\noff") for _, label in CELLS])
        ax.set_ylabel("Slope")
        if row == 0:
            ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.02), handletextpad=0.2, borderaxespad=0.0, labelspacing=0.25)
        style.letter(ax, "gh"[row], dx=-0.17, dy=1.40)
    style.save(fig, out_dir, "fig_drift_share_line_one")


def report(out_dir, line_json, exam_json):
    use_style()
    made, exam = json.loads(Path(line_json).read_text()), json.loads(Path(exam_json).read_text())
    sets = ((made, TRAINING, "Large-cluster training forks"), (exam, EXAM, "Exam-start forks (never trained on)"))
    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 150.0 * MM))

    def outlet(ax, key, log=False):
        for row, (kind, _) in enumerate(ACTIONS):
            for s, (one, colour, _) in enumerate(sets):
                for g, (group, _) in enumerate(SLOW):
                    value = one["failure_outlet"][f"{kind}/{group}"][key]
                    if value is not None:
                        ax.plot(value, row + 0.2 * (2 * s + g - 1.5), "o", ms=3.2, mfc=colour if g == 0 else "white", mec=colour, mew=0.7)
        ax.set_ylim(len(ACTIONS) - 0.45, -0.55)
        ax.set_yticks(range(len(ACTIONS)))
        if log:
            ax.set_xscale("log")
            ax.set_xlim(0.35, 5.6)
            ax.set_xticks([0.5, 1, 2, 4])
            ax.set_xticklabels(["0.5", "1", "2", "4"])
            ax.set_xticks([], minor=True)
            ax.axvline(1.0, color="#222222", lw=0.6, ls=":")
        else:
            ax.set_xlim(-0.04, 1.04)
            ax.set_xticks([0, 0.5, 1])
            ax.set_xticklabels(["0", "50", "100"])

    for column, (key, title) in enumerate(OUTLET):
        ax = fig.add_axes([0.150 + 0.172 * column, 0.610, 0.140, 0.275])
        outlet(ax, key)
        ax.set_yticklabels([label for _, label in ACTIONS] if column == 0 else [])
        ax.set_xlabel(title)
        style.letter(ax, "abcd"[column], dx=-0.05, dy=1.03)
    ax = fig.add_axes([0.150 + 0.172 * 4, 0.610, 0.140, 0.275])
    outlet(ax, "calibration_ratio", log=True)
    ax.set_yticklabels([])
    ax.set_xlabel("Mean confidence ÷\nshare that truly failed")
    style.letter(ax, "e", dx=-0.05, dy=1.03)
    fig.legend(handles=[Line2D([], [], ls="none", marker="o", ms=3.2, mfc=colour if g == 0 else "white", mec=colour, mew=0.7, label=f"{name}, {title[0].lower()}{title[1:]}")
                        for _, colour, name in sets for g, (_, title) in enumerate(SLOW)],
               loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, handletextpad=0.2, columnspacing=1.6, labelspacing=0.3)

    # f、g：误差对“量完以后的第几步”
    shades = ("#D55E00", "#0072B2")                                   # 减慢倍数小于 2、不小于 2
    for column, (name, title) in enumerate((("long_pits", "Long pits"), ("all_off", "Sound off"))):
        ax = fig.add_axes([0.085 + 0.305 * column, 0.165, 0.220, 0.270])
        for g, (group, label) in enumerate(SLOW):
            steps = made["by_fork_step"][f"{name}/{group}"]
            count = [one["fork_step"] for one in steps]
            ax.plot(count, [one["distance_median_um"] for one in steps], "-o", color=shades[g], lw=0.9, ms=2.6, label=label)
            ax.plot(count, [one["free_drift_minus_true_median_um"] for one in steps], "--s", color=shades[g], lw=0.7, ms=2.2, mfc="white", mew=0.6)
        ax.set_xticks(count)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Step of the fork (1 = free drift just measured)")
        ax.set_ylabel("Median difference (µm)")
        ax.set_title(title, loc="left", pad=3)
        style.letter(ax, "fg"[column], dx=-0.16, dy=1.03)
    fig.legend(handles=[Line2D([], [], color=shades[g], lw=0.9, label=label) for g, (_, label) in enumerate(SLOW)]
               + [Line2D([], [], color="#222222", lw=0.9, marker="o", ms=2.6, label="Model's position against the measured one"),
                  Line2D([], [], color="#222222", lw=0.7, ls="--", marker="s", ms=2.2, mfc="white", mew=0.6, label="Measured free drift against the measured move")],
               loc="lower left", bbox_to_anchor=(0.075, 0.0), ncol=2, handletextpad=0.4, columnspacing=1.6)

    # h：学出来的份额
    ax = fig.add_axes([0.735, 0.165, 0.250, 0.270])
    names = [(kind, group, "< 2" if g == 0 else "≥ 2") for kind, _ in CELLS for g, (group, _) in enumerate(SLOW)]
    for column, (_, label) in enumerate(CELLS):
        ax.text(2 * column + 0.5, -0.135, label.replace(" long pit", "\nlong pit"), transform=ax.get_xaxis_transform(), ha="center", va="top", linespacing=1.1)
    for n, (kind, group, _) in enumerate(names):
        cell = made["all_off"][group] if kind == "all_off" else made["long_pits"][f"{kind}/{group}"]
        if "drift_share" in cell:
            ax.plot(n - 0.14, cell["drift_share"]["steepest"], "o", ms=3.6, mfc="#222222", mec="none")
            ax.plot(n + 0.14, cell["drift_share"]["flattest"], "o", ms=3.6, mfc="white", mec="#222222", mew=0.7)
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylim(-0.04, 1.04)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([label for _, _, label in names])
    ax.set_xlabel("Wall slow-down factor, for each action", labelpad=24)
    ax.set_ylabel("Share of the free drift passed on")
    ax.legend(handles=[Line2D([], [], ls="none", marker="o", ms=3.6, mfc="#222222", mec="none", label="Steepest direction of the pit"),
                       Line2D([], [], ls="none", marker="o", ms=3.6, mfc="white", mec="#222222", mew=0.7, label="Flattest direction")],
              loc="lower left", bbox_to_anchor=(0.0, 1.02), handletextpad=0.2, borderaxespad=0.0, labelspacing=0.25)
    style.letter(ax, "h", dx=-0.14, dy=1.03)
    style.save(fig, out_dir, "fig_drift_share_report")


def later(out_dir, line_json, default_json, combos_json, report_json, earlier_json):
    use_style()
    new, old = (json.loads(Path(path).read_text())["inside_range"]["by_slot"] for path in (line_json, default_json))
    combos = next(iter(json.loads(Path(combos_json).read_text())["exam"].values()))
    report, earlier = json.loads(Path(report_json).read_text()), json.loads(Path(earlier_json).read_text())
    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 72.0 * MM))
    grey = MODELS[0]

    # a：落在范围里的比例
    ax = fig.add_axes([0.075, 0.290, 0.400, 0.490])
    for k, (one, colour, name) in enumerate(((old, grey, "Default model"), (new, MODELS[2], "Model with the free drift added to the answer"))):
        at = np.arange(len(combos)) + 0.38 * (k - 0.5)
        share = [100 * one[str(combo["slot"])]["share"] for combo in combos]
        ax.bar(at, share, width=0.34, color=colour, label=name)
        for x, value in zip(at, share):
            ax.text(x, value + 1.5, f"{value:.0f}", ha="center", va="bottom")
    ax.axhline(80.0, color="#222222", lw=0.6, ls="--")
    ax.set_ylim(0, 100)
    ax.set_xticks(range(len(combos)))
    ax.set_xticklabels([f"{combo['tilt_deg']:.0f}°" + (" across" if "toward_deg" in combo else "") + "\n" + ("vessel-like\nwall" if combo["wall"] == "vessel" else "chip\nwall")
                        for combo in combos])
    ax.set_xlabel("Tilt and wall slow-down of the exam forks")
    ax.set_ylabel("Position predictions inside the\nmodel's own error range (%)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), handlelength=1.2, borderaxespad=0.0, labelspacing=0.25)
    style.letter(ax, "a", dx=-0.13, dy=1.26)

    # b：闭环到位几条
    ax = fig.add_axes([0.590, 0.290, 0.395, 0.490])
    groups = [(f"{tilt}° tilt\n(12 tasks)", earlier["slope"][tilt]["integral"], report["slope"][tilt]["integral"]) for tilt in ("0", "5", "10")]
    groups.append(("Flat exam\n(18 tasks)", earlier["exam"]["integral"], report["exam"]["integral"]))
    for n, (_, before, now) in enumerate(groups):
        for k, (one, colour) in enumerate(((before, grey), (now, MODELS[2]))):
            at = n + 0.38 * (k - 0.5)
            ax.bar(at, one["reached"], width=0.34, color=colour)
            ax.text(at, max(one["reached"], now["reached_needed"]) + 0.3, str(one["reached"]), ha="center", va="bottom")      # 数字写在"要几条"那条线的上面
        ax.plot([n - 0.42, n + 0.42], [now["reached_needed"]] * 2, color="#222222", lw=0.8, ls="--")
    ax.set_ylim(0, 21)
    ax.set_yticks([0, 6, 12, 18])
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([name for name, _, _ in groups])
    ax.set_ylabel("Closed-loop tasks that reached the goal")
    ax.legend(handles=[Patch(facecolor=grey, label="Default model: drift term, integral offset"),
                       Patch(facecolor=MODELS[2], label="New model: measured free drift, integral offset"),
                       Line2D([], [], color="#222222", lw=0.8, ls="--", label="Needed")],
              loc="lower left", bbox_to_anchor=(0.0, 1.02), handlelength=1.2, borderaxespad=0.0, labelspacing=0.25)
    style.letter(ax, "b", dx=-0.11, dy=1.26)
    style.save(fig, out_dir, "fig_drift_share_later")


if __name__ == "__main__":
    dict(route=route, lines=lines, report=report, later=later)[sys.argv[1]](*sys.argv[2:])
