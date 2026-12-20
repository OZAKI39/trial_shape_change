"""大团靶子、外推检验和闭环的图（“改动清单（第二轮）：把模型和控制搬到 130 微米以上的大团”，README 第 49 节）。
图上的字是英文（泡泡团写 cluster，喇叭写 transducer）。

用法（在本工程根目录；只要 numpy 和 matplotlib）：
    python -m worldmodel.figures.large_targets targets OUT_DIR TARGET_TEST_DIR FORK_TEST_DIR
    python -m worldmodel.figures.large_targets models  OUT_DIR GROUPS_JSON ONE_STEP_JSON NAME=图上的名字 [NAME=图上的名字 ...]
    python -m worldmodel.figures.large_targets loop    OUT_DIR CLOSED_LOOP_DIR
TARGET_TEST_DIR、FORK_TEST_DIR：planner/fork_test.py score 写的文件夹，前一个是大团靶子的分叉，后一个是上一轮的分叉（全部起点）；
GROUPS_JSON、ONE_STEP_JSON：fork_test groups、one_step 写的；CLOSED_LOOP_DIR：planner/closed_loop.py 的 OUT_DIR（要先 collect）。

targets  OUT_DIR/fig_large_targets（PNG + PDF；183 毫米宽，四格，横轴都是 14 种声阱的候选号，上方标出它们是哪几类）：
    一个靶子的一个分叉一个点，颜色 = 哪一档，圆点 = 圆的起点、三角 = 长的起点（图例在整张图的上方）；灰色的短横线和竖线 = 上一轮起点直径不小于
    FORK_TEST.json 里 diameter_edges_um 最后一个界线的那一组的中位数和上下四分位。
    a  保持 6 步以后真实的 ln(长 ÷ 宽) 的变化（只有撑到最后一步的分叉）；虚线 = 算“变长”“变圆”的界线
    b  第 1 步里主要的团挪了多远（微米，对数刻度；第 1 步以后团还在的分叉）
    c  面积之比：6 步以后 ÷ 分叉那一刻（撑到最后一步的分叉）
    d  每种候选的分叉怎么结束的：撑到 6 步、出了画面、出了事（新定义）、别的原因没撑到，各几个
models   OUT_DIR/fig_large_models（PNG + PDF；四格）：
    a  从真实状态出发只推一步的偏差（实线）和连着往后推时这一步的增量的偏差（虚线），线形三对，按声阱已经开到第几步；
       起点直径在界线上下各一种颜色
    b  整段变化的误差 |模型 − 真实|：每组起点（A = 上一轮的大起点，B = 大团靶子）每个模型一个点，竖线 = 95 % 范围
    c  偏差（模型 − 真实）：线形三对、点形三对（长的起点），同样的排法
    d  模型挑的声阱的成功率（变长、变圆合起来），和手工规则并排
loop     OUT_DIR/fig_closed_loop（PNG + PDF；四格）：
    a  “变到指定的形状”的任务：每一步以后 ln(长 ÷ 宽) 离目标还差多少，一条任务一条线，颜色 = 哪种控制器（不带幅度系数的模型画成
       粗的灰线垫在下面，它和带系数的走得一样时还看得见）；灰带 = 算成功的范围；没成功的在最后一个点上打叉
    b  “搬运并保持形状”的任务：每一步以后离目标位置还有多远（微米）
    c  每种控制器成功几条（两个任务分开）
    d  带幅度系数的控制器每条任务结束时的三个幅度系数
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

HERE = Path(__file__).resolve().parents[2]
LEGEND_ALPHA = 0.65
TIERS = {130.0: ("#0072B2", "130 µm clusters"), 160.0: ("#D55E00", "160 µm clusters"), 200.0: ("#009E73", "200 µm clusters")}
EARLIER = "#8A8A8A"
FAMILIES = (((0, 3), "Line, one pair"), ((4, 4), "Point,\ntwo pairs"), ((5, 8), "Line, three pairs"), ((9, 9), "Point,\nthree pairs"),
            ((10, 13), "Point, three pairs,\naimed 40 µm off"))             # 候选号的几类，画在每格上方
TICKS = ("0°", "45°", "90°", "135°", "", "0°", "45°", "90°", "135°", "", "across +", "along +", "across −", "along −")
CONTROLLERS = dict(hand=("#0072B2", "Fixed rule"), model=("#9A9A9A", "Model, no gain correction"), model_gain=("#E69F00", "Model with gain correction"))
MODEL_COLOURS = ("#9A9A9A", "#0072B2", "#E69F00", "#009E73")


def candidate_axis(ax, labels=True):
    """横轴 = 14 个候选：刻度写方向，上方用浅色的带子和字标出是哪一类声阱。"""
    ax.set_xlim(-0.6, 13.6)
    ax.set_xticks(range(14))
    ax.set_xticklabels(TICKS if labels else [""] * 14, rotation=90 if labels else 0)
    for k, ((first, last), words) in enumerate(FAMILIES):
        if k % 2 == 0:
            ax.axvspan(first - 0.5, last + 0.5, color="#F2F2F2", zorder=0, lw=0)
        ax.text((first + last) / 2, 1.02, words, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=5.5, linespacing=0.95)


def scattered(ax, values, tier, long, rng):
    """一个靶子的一个分叉一个点（values：起点 × 候选，空值不画）。"""
    for s in range(values.shape[0]):
        x = np.arange(values.shape[1]) + rng.uniform(-0.22, 0.22, values.shape[1])
        ax.plot(x, values[s], ls="", marker="^" if long[s] else "o", ms=3.0, mfc=TIERS[tier[s]][0], mec="white", mew=0.3, zorder=3)


def earlier(ax, values):
    """上一轮那一组：每个候选的中位数（短横线）和上下四分位（竖线）。"""
    for c in range(values.shape[1]):
        some = values[:, c][~np.isnan(values[:, c])]
        if len(some):
            low, middle, high = np.percentile(some, [25, 50, 75])
            ax.plot([c, c], [low, high], color=EARLIER, lw=1.0, zorder=2)
            ax.plot([c - 0.32, c + 0.32], [middle, middle], color=EARLIER, lw=1.4, zorder=2)


def targets(out_dir, target_dir, fork_dir):
    style.use_arial()
    record = json.loads((Path(target_dir) / "FORK_TEST.json").read_text())
    made, old = np.load(Path(target_dir) / "FORK_TEST.npz"), np.load(Path(fork_dir) / "FORK_TEST.npz")
    listed = json.loads((HERE / record["states_json"]).read_text())["states"]
    tier, long = np.array([one["tier_um"] for one in listed]), made["long"]
    big = old["start_diameter_um"] >= record["config"]["test"]["diameter_edges_um"][-1]
    first = lambda one: np.hypot(one["true_move_first_um"][..., 0], one["true_move_first_um"][..., 1])
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 2, figsize=(style.PAGE_WIDTH_IN, 5.6))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.865, bottom=0.13, wspace=0.2, hspace=0.46)
    (a, b), (c, d) = axes
    for ax, name, label in ((a, "true_change_ln", "Change of ln(length / width) over 6 steps"), (c, "area_ratio", "Area after 6 steps / area at the start")):
        earlier(ax, old[name][big])
        scattered(ax, made[name], tier, long, rng)
        ax.set_ylabel(label)
    edge = record["level_edges"][0]
    for y in (-edge, edge):
        a.axhline(y, color="black", lw=0.5, ls=(0, (3, 2)), zorder=1)
    c.axhline(1.0, color="black", lw=0.5, ls=(0, (3, 2)), zorder=1)
    earlier(b, first(old)[big])
    scattered(b, first(made), tier, long, rng)
    b.set_yscale("log")
    b.set_ylabel("Distance moved in the first step (µm)")
    kept = made["survived"]
    out, event = made["out_of_view"], made["event"]
    other = ~kept & ~out & ~event
    bottom = np.zeros(made["survived"].shape[1])
    for flags, colour, words in ((kept & ~event, "#BDBDBD", "Kept 6 steps"), (out, "#E69F00", "Left the view"), (event, "#D55E00", "Split or lost bubbles"),
                                 (other, "#56B4E9", "Ended early, other")):
        count = flags.sum(0)
        d.bar(np.arange(len(count)), count, bottom=bottom, color=colour, width=0.72, label=words, zorder=2)
        bottom += count
    d.set_ylabel("Forks")
    d.set_ylim(0, made["survived"].shape[0] * 1.45)
    d.legend(loc="upper left", ncol=2, frameon=True, framealpha=LEGEND_ALPHA, facecolor="white", edgecolor="none", handlelength=1.0, columnspacing=1.0)
    for ax, mark in zip((a, b, c, d), "abcd"):
        candidate_axis(ax)
        style.letter(ax, mark, dx=-0.07, dy=1.08)
    for ax in (c, d):
        ax.set_xlabel("Trap held for 6 steps\n(angle of the zero line to the long axis, or side the aim is shifted to)")
    present = [t for t in TIERS if (tier == t).any()]
    handles = ([Line2D([], [], ls="", marker="o", ms=3.5, mfc=TIERS[t][0], mec="white", mew=0.3, label=TIERS[t][1]) for t in present]
               + [Line2D([], [], ls="", marker="o", ms=3.5, mfc="white", mec="black", mew=0.5, label="Round start"),
                  Line2D([], [], ls="", marker="^", ms=3.5, mfc="white", mec="black", mew=0.5, label="Long start"),
                  Line2D([], [], color=EARLIER, lw=1.4, label=f"Earlier fork test, clusters of {old['start_diameter_um'][big].min():.0f}–"
                                                              f"{old['start_diameter_um'][big].max():.0f} µm (median, quartiles)")])
    fig.legend(handles=handles, loc="upper center", ncol=len(present) + 2, frameon=False, handlelength=1.2, columnspacing=1.6, bbox_to_anchor=(0.5, 1.0))
    style.save(fig, out_dir, "fig_large_targets")


def with_range(ax, x, one, colour, marker="o", hollow=False):
    """一个带 95 % 范围的数：点和竖线。hollow：空心的点。"""
    ax.plot([x, x], [one["low"], one["high"]], color=colour, lw=0.9, zorder=2)
    ax.plot(x, one["value"], ls="", marker=marker, ms=3.6, mfc="white" if hollow else colour, mec=colour if hollow else "white",
            mew=0.8 if hollow else 0.3, zorder=3)


def models(out_dir, groups_json, one_step_json, named):
    style.use_arial()
    record, one = json.loads(Path(groups_json).read_text()), json.loads(Path(one_step_json).read_text())
    names = dict(word.split("=", 1) for word in named)
    groups = [group for group in ("A", "B") if group in record["groups"]]
    words = dict(A="Earlier fork test,\nclusters of 80 µm or more", B="Large targets,\n130 µm and more")
    fig, axes = plt.subplots(2, 2, figsize=(style.PAGE_WIDTH_IN, 5.0))
    fig.subplots_adjust(left=0.09, right=0.985, top=0.955, bottom=0.11, wspace=0.27, hspace=0.42)
    (a, b), (c, d) = axes
    edge = one["diameter_edge_um"]
    for key, colour, label in (("line_three_pair_smaller", "#0072B2", f"Clusters under {edge:.0f} µm"), ("line_three_pair_larger", "#D55E00", f"Clusters of {edge:.0f} µm or more")):
        cells = one["table"][key]
        steps = [cell["held_steps"] for cell in cells]
        a.plot(steps, [cell["one_step"] for cell in cells], color=colour, marker="o", ms=3, label=f"{label}: one step from the true state")
        a.plot(steps, [cell["rolled"] for cell in cells], color=colour, marker="s", ms=3, ls=(0, (3, 2)), label=f"{label}: same step inside a rollout")
    a.axhline(0, color="black", lw=0.5)
    a.set_xlabel("Step of the hold (line trap, three pairs)")
    a.set_ylabel("Model − truth,\nchange of ln(length / width) in this step")
    a.set_ylim(-0.135, 0.095)                                     # 下面留出放图例的地方
    a.legend(loc="lower right", frameon=True, framealpha=LEGEND_ALPHA, facecolor="white", edgecolor="none")

    def placed(ax, pick, offsets=(0.0,), markers=("o",), hollow=(False, False)):
        """每组起点一簇、每个模型一个位置；pick(这一组里这个模型的各个数) → 要画的几个数。"""
        width = 0.8 / len(names)
        for g, group in enumerate(groups):
            for m, name in enumerate(names):
                if name in record["groups"][group]:
                    for value, shift, marker, empty in zip(pick(record["groups"][group][name]), offsets, markers, hollow):
                        with_range(ax, g + (m - (len(names) - 1) / 2) * width + shift, value, MODEL_COLOURS[m], marker, empty)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([f"{words[group]}\n({record['groups'][group]['states']} starts)" for group in groups])
        ax.set_xlim(-0.6, len(groups) - 0.4)

    placed(b, lambda made: (made["error_ln"],))
    b.set_ylabel("|Model − truth|, change of ln(length / width)\nover 6 steps")
    b.set_ylim(0, 0.42)                                           # 上面留出放图例的地方
    b.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.6, mfc=MODEL_COLOURS[m], mec="white", mew=0.3, label=label) for m, label in enumerate(names.values())],
             loc="upper right", frameon=True, framealpha=LEGEND_ALPHA, facecolor="white", edgecolor="none")
    placed(c, lambda made: (made["bias"]["line_three_pair"], made["bias"]["point_three_pair_long_states"]), offsets=(-0.035, 0.035), markers=("o", "D"))
    c.axhline(0, color="black", lw=0.5)
    c.set_ylabel("Model − truth, change of ln(length / width)\nover 6 steps")
    c.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.6, mfc="black", mec="white", mew=0.3, label="Line trap, three pairs"),
                      Line2D([], [], ls="", marker="D", ms=3.4, mfc="black", mec="white", mew=0.3, label="Point trap, three pairs (long starts)")],
             loc="lower left", frameon=True, framealpha=LEGEND_ALPHA, facecolor="white", edgecolor="none")
    placed(d, lambda made: (made["success"]["both"]["model"], made["success"]["both"]["hand"]), offsets=(-0.035, 0.035), markers=("o", "s"), hollow=(False, True))
    d.set_ylabel("Share of goals reached\n(make longer, make rounder)")
    d.set_ylim(0, 1.05)
    d.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.6, mfc="black", mec="white", mew=0.3, label="Trap picked by the model"),
                      Line2D([], [], ls="", marker="s", ms=3.6, mfc="white", mec="black", mew=0.8, label="Fixed rule (same for every model)")],
             loc="lower left", frameon=True, framealpha=LEGEND_ALPHA, facecolor="white", edgecolor="none")
    for ax, mark in zip((a, b, c, d), "abcd"):
        style.letter(ax, mark, dx=-0.09, dy=1.02)
    style.save(fig, out_dir, "fig_large_models")


def loop(out_dir, loop_dir):
    style.use_arial()
    loop_dir = Path(loop_dir)
    record = json.loads((loop_dir / "CLOSED_LOOP.json").read_text())
    cfg = record["config"]
    fig, axes = plt.subplots(2, 2, figsize=(style.PAGE_WIDTH_IN, 5.0))
    fig.subplots_adjust(left=0.08, right=0.985, top=0.95, bottom=0.1, wspace=0.26, hspace=0.36)
    (a, b), (c, d) = axes
    for one in record["results"]:
        made = json.loads((loop_dir / "tasks" / one["name"] / "RESULT.json").read_text())
        states = [entry["state"] for entry in made["history"]] + ([made["state"]] if made["state"] is not None else [])
        steps = np.arange(len(states))
        colour = CONTROLLERS[one["controller"]][0]
        ls = "-" if one["tier_um"] == cfg["tiers_um"][0] else (0, (4, 1.5))
        # 不带幅度系数的模型画粗一点、垫在下面：它和带系数的走得一样时还看得见
        look = dict(lw=2.2, alpha=0.55, zorder=2) if one["controller"] == "model" else dict(lw=0.8, alpha=0.9, zorder=3)
        if one["kind"] == "shape":
            a.plot(steps, [state["ratio_ln"] - one["goal"]["ratio_ln"] for state in states], color=colour, ls=ls, **look)
            ax = a
        else:
            b.plot(steps, [np.hypot(state["along_um"] - one["goal"]["along_um"], state["across_um"] - one["goal"]["across_um"]) for state in states],
                   color=colour, ls=ls, **look)
            ax = b
        if not made["success"]:                                   # 没成功的在最后一个点上打叉
            ax.plot(steps[-1], ax.lines[-1].get_ydata()[-1], ls="", marker="x", ms=3.5, color=colour)
    tolerance = cfg["tasks"]["shape"]["tolerance_ln"]
    a.axhspan(-tolerance, tolerance, color="#DDDDDD", zorder=0, lw=0)
    a.set_xlabel("Control step")
    a.set_ylabel("ln(length / width) − goal")
    a.set_title("Task: reach a given shape", fontsize=7)
    b.axhspan(0, cfg["tasks"]["move"]["tolerance_um"], color="#DDDDDD", zorder=0, lw=0)
    b.set_xlabel("Control step")
    b.set_xticks(range(int(max(line.get_xdata()[-1] for line in b.lines)) + 1))
    b.set_ylabel("Distance to the goal position (µm)")
    b.set_title(f"Task: move {cfg['tasks']['move']['along_um']:.0f} µm along the channel and keep the shape", fontsize=7)
    handles = ([Line2D([], [], color=colour, lw=1.0, label=words) for colour, words in CONTROLLERS.values()]
               + [Line2D([], [], color="black", lw=0.8, ls="-", label=f"{cfg['tiers_um'][0]:.0f} µm cluster")]
               + ([Line2D([], [], color="black", lw=0.8, ls=(0, (4, 1.5)), label=f"{cfg['tiers_um'][1]:.0f} µm cluster")] if len(cfg["tiers_um"]) > 1 else [])
               + [Line2D([], [], ls="", marker="x", ms=3.5, color="black", label="Ended without reaching the goal"), Patch(color="#DDDDDD", label="Counts as reached")])
    a.legend(handles=handles, loc="upper right", frameon=True, framealpha=LEGEND_ALPHA, facecolor="white", edgecolor="none")
    kinds = dict(shape="Reach a given shape", move="Move and keep the shape")
    for k, (controller, (colour, words)) in enumerate(CONTROLLERS.items()):
        for j, kind in enumerate(kinds):
            one = record["by_controller"][controller][kind]
            c.bar(j + (k - 1) * 0.26, one["successes"], width=0.24, color=colour, label=words if j == 0 else None, zorder=2)
            c.text(j + (k - 1) * 0.26, one["successes"] + 0.1, f"{one['successes']}/{one['tasks']}", ha="center", va="bottom", fontsize=6)
    c.set_xticks(range(len(kinds)))
    c.set_xticklabels(list(kinds.values()))
    c.set_ylabel("Tasks that reached the goal")
    c.set_ylim(0, max(one["tasks"] for one in record["by_controller"]["hand"].values()) * 1.25)
    c.legend(loc="upper right", frameon=True, framealpha=LEGEND_ALPHA, facecolor="white", edgecolor="none")
    gains = dict(line="Shape change,\nline traps", point="Shape change,\npoint traps", move="Displacement")
    rng = np.random.default_rng(0)
    for k, name in enumerate(gains):
        for j, (kind, marker) in enumerate((("shape", "o"), ("move", "s"))):
            values = record["by_controller"]["model_gain"][kind]["gains_at_the_end"][name]
            d.plot(k + (j - 0.5) * 0.3 + rng.uniform(-0.08, 0.08, len(values)), values, ls="", marker=marker, ms=3.4, mfc=CONTROLLERS["model_gain"][0],
                   mec="white", mew=0.3)
    d.axhline(1.0, color="black", lw=0.5, ls=(0, (3, 2)))
    d.set_xticks(range(len(gains)))
    d.set_xticklabels(list(gains.values()))
    d.set_ylabel("Gain at the end of the task\n(seen change / model's change)")
    d.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.4, mfc=CONTROLLERS["model_gain"][0], mec="white", mew=0.3, label="Shape tasks"),
                      Line2D([], [], ls="", marker="s", ms=3.4, mfc=CONTROLLERS["model_gain"][0], mec="white", mew=0.3, label="Move tasks")],
             loc="upper left", frameon=True, framealpha=LEGEND_ALPHA, facecolor="white", edgecolor="none")
    for ax, mark in zip((a, b, c, d), "abcd"):
        style.letter(ax, mark, dx=-0.09, dy=1.02)
    style.save(fig, out_dir, "fig_closed_loop")


if __name__ == "__main__":
    if sys.argv[1] == "targets":
        targets(*sys.argv[2:5])
    elif sys.argv[1] == "models":
        models(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
    else:
        loop(*sys.argv[2:4])
