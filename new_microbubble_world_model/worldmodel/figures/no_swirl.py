"""“找一种不带漩涡的办法搬动大团”这一轮的图（“改动清单（第三轮）”，README 第 50 节）。图上的字是英文（泡泡团写 cluster）。

用法（在本工程根目录；只要 numpy 和 matplotlib）：
    python -m worldmodel.figures.no_swirl rotation  OUT_DIR ROTATION_DIR
    python -m worldmodel.figures.no_swirl transport OUT_DIR TRANSPORT_DIR [NAME]
    python -m worldmodel.figures.no_swirl loop      OUT_DIR CLOSED_LOOP_DIR EARLIER_LOOP_DIR
    python -m worldmodel.figures.no_swirl new_actions OUT_DIR FIRST_STEP_JSON LOOP_DIR_BEFORE LOOP_DIR_AFTER
ROTATION_DIR：planner/rotation.py measure 写的文件夹（ROTATION.json、ROTATION.npz）；TRANSPORT_DIR：planner/transport.py score 写的文件夹
（TRANSPORT.json、TRANSPORT.npz）；NAME：图的文件名（不写 = fig_transport）；CLOSED_LOOP_DIR：planner/closed_loop.py 这一轮的 OUT_DIR
（要先 collect），EARLIER_LOOP_DIR：上一轮的（只取同样几个起点的任务来比）。

rotation  OUT_DIR/fig_rotation（PNG + PDF；183 毫米宽，三格）：
    a  每步转角绝对值的中位数（度，对数刻度）：横轴是团的大小组（上一轮分叉检验的起点按直径分的四组，和大团靶子的各档），
       每类声阱一条线
    b  点形的三类声阱：每个分叉头一步的头 20.4 毫秒里，团的转向和声压的相位增加的方向相同的分叉占几成，同样的横轴
    c  点形三对（对准团心）：每个分叉头一步头 20.4 毫秒“顺着相位增加的方向”的转角，对那时团里的泡数；被甩的分叉（有一步团心挪动
       超过界线）打叉；灰带 = 没被甩的里泡数最多的和被甩的里泡数最少的之间
transport  OUT_DIR/NAME（PNG + PDF；183 毫米宽，上面一行四格、下面一行每种做法一小格）。横轴都是各种搬运的做法（代号见图下的说明；
    清单的 A = 把线形声阱的零线放在团心前方，B = 这样一步、垂直的线形声阱一步轮流，B0 = 两条线形声阱都过团心，P = 调弱的点形三对）；
    一个起点一个点，圆点 = 圆的起点、三角 = 长的起点，红叉 = 这个分叉不平稳（出了事、被甩或者没走满）：
    a  6 步以后团心沿搬运方向走了多远（没走满的分叉画它最后一个看得到的位置）；黑色短横线 = 指令，灰色虚短横线 = 指令的一半（判据的界线）
    b  6 步以后团心横着偏了多少；虚线 = 判据的界线
       （a、b 的纵轴只画到线形声阱的做法用得着的范围，不平稳的分叉超出去的画在边上）
    c  每一步团转了多少度（绝对值，各步的中位数；对数刻度）
    d  6 步前后 ln(长 ÷ 宽) 变了多少
    e  每种做法一小格：团心的轨迹（横轴 = 沿通道，纵轴 = 横向，都从分叉那一刻的位置算起，微米；一个起点一条线，点 = 每一步以后）
new_actions  OUT_DIR/fig_new_actions（PNG + PDF；四格；README 第 51 节：训练里加了大团靶子和搬运的分叉以后的模型，和默认模型并排）。
    FIRST_STEP_JSON：planner/transport.py first_step 在没见过的大团起点上写的（两组模型，先默认模型、后新模型）；
    LOOP_DIR_*：全部候选都放开的闭环，前一个用默认模型、后一个用新模型。
    a  没见过的大团起点上，各类声阱的第 1 步：模型说的位移长度 ÷ 真实的（中位数，对数刻度）；灰带 = 0.5–2
    b  同样这些分叉里被甩的（真实位移超过界线）：模型说的位移长度的中位数
    c  闭环的搬运任务怎么结束的（到位、出事或被甩、步数用完），两个模型 × 三种控制器
    d  闭环里带模型的两种控制器挑的动作各有几次：点形声阱、线形声阱、用线形声阱搬运、全关

loop  OUT_DIR/fig_closed_loop（PNG + PDF；四格）：
    a  “变到指定的形状”的任务：ln(长 ÷ 宽) 离目标还差多少，横轴是已经走了几步（搬运的动作一个是两步）；一条任务一条线，颜色 = 哪种
       控制器（不带幅度系数的模型画成粗的灰线垫在下面）；灰带 = 算成功的范围；没成功的在最后一个点上打叉
    b  “搬运并保持形状”的任务：离目标位置还有多远（微米）
    c  每种控制器成功几条（两个任务分开）：实心 = 这一轮，空心 = 上一轮同样几个起点上的（那时点形声阱还在候选里）
    d  每种控制器挑的动作各有几次（两个任务合起来）：线形一对、线形三对、用线形声阱搬运、全关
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
from matplotlib.ticker import FuncFormatter

from . import style

LEGEND_ALPHA = 0.65
TRAPS = (("#56B4E9", "o", "Line trap, one pair"), ("#0072B2", "s", "Line trap, three pairs"), ("#E69F00", "^", "Point trap, two pairs"),
         ("#D55E00", "D", "Point trap, three pairs"), ("#CC79A7", "v", "Point trap, three pairs,\naimed 40 µm off-centre"))   # 顺序同 rotation.CLASSES
FLUNG, KEPT = "#D55E00", "#0072B2"
CONTROLLERS = dict(hand=("#0072B2", "Fixed rule"), model=("#9A9A9A", "Model, no gain correction"), model_gain=("#E69F00", "Model with gain correction"))
PICKS = (("Line trap, one pair", "#56B4E9"), ("Line trap, three pairs", "#0072B2"), ("Transport with line traps", "#009E73"), ("All off", "#BDBDBD"))


def group_axis(ax, groups):
    """横轴 = 团的大小组：直径分的几组写直径，大团靶子的档写“哪一档（几个泡一个粒子）”；两部分之间一条细竖线，上方各标一行字。"""
    words = [name.replace(" µm", "") if "tier" not in name else name.split(" µm")[0] + "\n(" + name.split(", ")[1].split(" ")[0] + "/p)" for name in groups]
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(words)
    ax.set_xlim(-0.5, len(groups) - 0.5)
    first_tier = next(k for k, name in enumerate(groups) if "tier" in name)
    ax.axvline(first_tier - 0.5, color="#9A9A9A", lw=0.5, ls=(0, (3, 2)))
    for middle, words in (((first_tier - 1) / 2, "Earlier fork test"), ((first_tier + len(groups) - 1) / 2, "Built large clusters")):
        ax.text(middle, 1.02, words, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6, color="#555555")
    ax.set_xlabel("Cluster diameter (µm)\n(in brackets: bubbles per simulated particle)")


def rotation(out_dir, rotation_dir):
    style.use_arial()
    record = json.loads((Path(rotation_dir) / "ROTATION.json").read_text())
    made = np.load(Path(rotation_dir) / "ROTATION.npz")
    groups, classes = record["groups"], record["classes"]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(style.PAGE_WIDTH_IN, 2.75))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.83, bottom=0.235, wspace=0.36)

    for (colour, marker, _), label in zip(TRAPS, classes):
        row = record["table"][label]
        at = [k for k, name in enumerate(groups) if name in row]
        a.plot(at, [row[groups[k]]["turn_abs_median_deg"] for k in at], color=colour, marker=marker, ms=3.4, mec="white", mew=0.3, lw=0.9)
    a.set_yscale("log")
    a.set_ylabel("Median |turn| of the cluster per step (°)")
    group_axis(a, groups)

    for (colour, marker, _), label in list(zip(TRAPS, classes))[2:]:
        row = record["direction"][label]["by_group"]
        at = [k for k, name in enumerate(groups) if name in row]
        b.plot(at, [100 * row[groups[k]]["opening_step_in_swirl_sense_share"] for k in at], color=colour, marker=marker, ms=3.4, mec="white", mew=0.3, lw=0.9)
    b.set_ylim(-4, 104)
    b.set_ylabel("Forks turning in the sense of the field's\nphase winding, first 20 ms (%)")
    group_axis(b, groups)

    mine = made["fork_class"] == classes.index("point, three pairs")
    count, turn, flung = made["fork_bubbles"][mine], made["fork_first_turn_in_swirl_sense_deg"][mine], made["fork_flung"][mine]
    edge = record["flung_by_bubbles"]["point, three pairs"]
    c.axvspan(edge["most_bubbles_not_flung"], edge["fewest_bubbles_flung"], color="#E6E6E6", lw=0, zorder=0)
    c.axhline(0.0, color="black", lw=0.5, zorder=1)
    c.plot(count[~flung], turn[~flung], ls="", marker="o", ms=3.0, mfc=KEPT, mec="white", mew=0.3, zorder=3)
    c.plot(count[flung], turn[flung], ls="", marker="x", ms=4.0, mec=FLUNG, mew=1.0, zorder=4)
    c.set_xscale("log")
    c.set_yscale("symlog", linthresh=1.0, linscale=0.5)
    c.set_yticks([-100, -10, -1, 0, 1, 10, 100])
    c.set_yticklabels(["−100", "−10", "−1", "0", "1", "10", "100"])
    c.set_ylim(-150, 300)
    c.set_xlabel("Bubbles in the cluster")
    c.set_ylabel("Turn in the first 20 ms, in the sense of\nthe field's phase winding (°)")
    c.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.4, mfc=KEPT, mec="white", mew=0.3, label="Stayed in place"),
                      Line2D([], [], ls="", marker="x", ms=4.0, mec=FLUNG, mew=1.0, label=f"Flung (moved > {record['config']['flung_um']:.0f} µm\nin one step)")],
             loc="upper left", frameon=True, framealpha=LEGEND_ALPHA, facecolor="white", edgecolor="none", handletextpad=0.3, borderpad=0.3)
    c.text(0.5, 1.02, "Point trap, three pairs, aimed at the centre", transform=c.transAxes, ha="center", va="bottom", fontsize=6, color="#555555")

    fig.legend(handles=[Line2D([], [], color=colour, marker=marker, ms=3.4, mec="white", mew=0.3, lw=0.9, label=words.replace("\n", " "))
                        for colour, marker, words in TRAPS],
               loc="upper center", ncol=5, frameon=False, handlelength=1.6, columnspacing=1.4, bbox_to_anchor=(0.5, 1.0))
    for ax, mark in zip((a, b, c), "abc"):
        style.letter(ax, mark, dx=-0.16, dy=1.06)
    style.save(fig, out_dir, "fig_rotation")


def transport(out_dir, transport_dir, name="fig_transport"):
    style.use_arial()
    record = json.loads((Path(transport_dir) / "TRANSPORT.json").read_text())
    made = np.load(Path(transport_dir) / "TRANSPORT.npz")
    codes, long, smooth = [str(code) for code in made["codes"]], made["long"], made["smooth"]
    limits = record["config"]["criteria"]
    place = made["place_um"] - made["place_um"][:, :, :1]           # 起点 × 做法 ×（步 + 1）× 2：从分叉那一刻算起（沿、横）
    reached = np.array([[row[np.isfinite(row[:, 0])][-1] for row in one] for one in place])   # 最后一个看得到的位置
    turn = np.nanmedian(np.abs(made["turn_deg"]), axis=-1)
    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 4.5))
    top = fig.add_gridspec(1, 4, left=0.075, right=0.99, top=0.9, bottom=0.5, wspace=0.5)
    low = fig.add_gridspec(1, len(codes), left=0.075, right=0.99, top=0.33, bottom=0.115, wspace=0.12)
    a, b, c, d = (fig.add_subplot(top[0, k]) for k in range(4))
    rng = np.random.default_rng(0)

    def dots(ax, values, shown=None):
        """一个起点一个点（起点 × 做法）；不平稳的分叉打红叉。shown：纵轴画到的范围，不平稳的分叉超出去的画在边上。"""
        for s in range(values.shape[0]):
            x = np.arange(values.shape[1]) + rng.uniform(-0.2, 0.2, values.shape[1])
            fine = smooth[s] & np.isfinite(values[s])
            ax.plot(x[fine], values[s][fine], ls="", marker="^" if long[s] else "o", ms=3.4, mfc=KEPT, mec="white", mew=0.3, zorder=3)
            rough = values[s][~smooth[s]] if shown is None else np.clip(values[s][~smooth[s]], *shown)
            ax.plot(x[~smooth[s]], rough, ls="", marker="x", ms=3.6, mec=FLUNG, mew=0.9, zorder=4, clip_on=False)
        if shown is not None:
            ax.set_ylim(*shown)
        ax.set_xticks(range(len(codes)))
        ax.set_xticklabels(codes, rotation=90)
        ax.set_xlim(-0.6, len(codes) - 0.4)

    dots(a, reached[..., 0], (-60.0, 320.0))
    for k, wanted in enumerate(made["commanded_um"]):
        a.plot([k - 0.34, k + 0.34], [wanted, wanted], color="black", lw=1.1, zorder=2)
        a.plot([k - 0.34, k + 0.34], [limits["moved_share_min"] * wanted] * 2, color="#8A8A8A", lw=0.9, ls=(0, (2, 1.5)), zorder=2)
    a.axhline(0.0, color="#C8C8C8", lw=0.4, zorder=1)
    a.set_ylabel("Moved along the channel\nafter 6 steps (µm)")
    dots(b, np.abs(reached[..., 1]), (0.0, 210.0))
    b.axhline(limits["sideways_max_um"], color="black", lw=0.5, ls=(0, (3, 2)), zorder=1)
    b.set_ylabel("Sideways offset\nafter 6 steps (µm)")
    dots(c, turn)
    c.set_yscale("log")
    for axis_ticks in (c.yaxis.set_major_formatter, c.yaxis.set_minor_formatter):   # 刻度写成平常的数，不写成 10 的几次方
        axis_ticks(FuncFormatter(lambda value, _: f"{value:g}" if f"{value:e}"[0] in "125" else ""))
    c.set_ylabel("Median |turn| per step (°)")
    dots(d, np.where(np.isfinite(made["change_ln"]), made["change_ln"], np.nan))
    d.axhline(0.0, color="black", lw=0.5, zorder=1)
    d.set_ylabel("Change of ln(length / width)\nover 6 steps")
    for ax, mark in zip((a, b, c, d), "abcd"):
        style.letter(ax, mark, dx=-0.34, dy=1.03)

    span = max(60.0, float(np.nanpercentile(np.abs(np.where(smooth[..., None, None], place, np.nan)), 100)) * 1.12)
    colours = ("#0072B2", "#56B4E9", "#E69F00", "#CC79A7")
    for k, code in enumerate(codes):
        ax = fig.add_subplot(low[0, k])
        ax.axhline(0.0, color="#C8C8C8", lw=0.4, zorder=1)
        ax.axvline(0.0, color="#C8C8C8", lw=0.4, zorder=1)
        for s in range(place.shape[0]):
            ax.plot(place[s, k, :, 0], place[s, k, :, 1], color=colours[s % len(colours)], lw=0.8, marker="^" if long[s] else "o", ms=2.0, mec="none", zorder=3)
        ax.set_xlim(-span, span)
        ax.set_ylim(-span, span)
        ax.set_aspect("equal")
        ax.set_xticks([-200, 0, 200])
        ax.set_yticks([-200, 0, 200])
        ax.set_title(code + ("" if smooth[:, k].all() else " (not smooth)"), fontsize=6.5, pad=2)
        ax.tick_params(labelleft=k == 0)
        if k == 0:
            ax.set_ylabel("Across the\nchannel (µm)")
            style.letter(ax, "e", dx=-0.62, dy=1.06)
    fig.text(0.53, 0.012, "Along the channel, from the position at the fork (µm); one line per start, one marker per step; the view is cut at ±"
             f"{span:.0f} µm", ha="center", va="bottom", fontsize=7)
    fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.4, mfc=KEPT, mec="white", mew=0.3, label="Round start"),
                        Line2D([], [], ls="", marker="^", ms=3.4, mfc=KEPT, mec="white", mew=0.3, label="Long start"),
                        Line2D([], [], ls="", marker="x", ms=3.6, mec=FLUNG, mew=0.9, label="Not smooth (event, flung or ended early)"),
                        Line2D([], [], color="black", lw=1.1, label="Commanded"),
                        Line2D([], [], color="#8A8A8A", lw=0.9, ls=(0, (2, 1.5)), label="Half of the command")],
               loc="upper center", ncol=5, frameon=False, handlelength=1.4, columnspacing=1.5, bbox_to_anchor=(0.5, 1.0))
    style.save(fig, out_dir, name)


def loop(out_dir, loop_dir, earlier_dir):
    style.use_arial()
    loop_dir = Path(loop_dir)
    record = json.loads((loop_dir / "CLOSED_LOOP.json").read_text())
    earlier = json.loads((Path(earlier_dir) / "CLOSED_LOOP.json").read_text())
    cfg = record["config"]
    seeds = {one["seed"] for one in record["results"]}
    fig, axes = plt.subplots(2, 2, figsize=(style.PAGE_WIDTH_IN, 5.0))
    fig.subplots_adjust(left=0.08, right=0.985, top=0.95, bottom=0.1, wspace=0.26, hspace=0.36)
    (a, b), (c, d) = axes
    picked = {controller: np.zeros(len(PICKS), int) for controller in cfg["controllers"]}
    for one in record["results"]:
        made = json.loads((loop_dir / "tasks" / one["name"] / "RESULT.json").read_text())
        states = [entry["state"] for entry in made["history"]] + ([made["state"]] if made["state"] is not None else [])
        steps = np.concatenate([[0], np.cumsum([entry["steps"] for entry in made["history"]])])[:len(states)]
        colour = CONTROLLERS[one["controller"]][0]
        look = dict(lw=2.2, alpha=0.55, zorder=2) if one["controller"] == "model" else dict(lw=0.8, alpha=0.9, zorder=3)
        if one["kind"] == "shape":
            ax, values = a, [state["ratio_ln"] - one["goal"]["ratio_ln"] for state in states]
        else:
            ax, values = b, [np.hypot(state["along_um"] - one["goal"]["along_um"], state["across_um"] - one["goal"]["across_um"]) for state in states]
        ax.plot(steps, values, color=colour, marker="o", ms=1.8, mec="none", **look)
        if not made["success"]:                                   # 没成功的在最后一个点上打叉
            ax.plot(steps[-1], values[-1], ls="", marker="x", ms=3.5, color=colour, zorder=4)
        for entry in made["history"]:
            number = entry["candidate"]
            kind = 3 if number is None else 2 if number in cfg["candidates"]["move"] else 0 if number < 4 else 1
            picked[one["controller"]][kind] += 1
    tolerance = cfg["tasks"]["shape"]["tolerance_ln"]
    a.axhspan(-tolerance, tolerance, color="#DDDDDD", zorder=0, lw=0)
    a.set_xlabel("Steps taken")
    a.set_ylabel("ln(length / width) − goal")
    a.set_title("Task: reach a given shape", fontsize=7)
    b.axhspan(0, cfg["tasks"]["move"]["tolerance_um"], color="#DDDDDD", zorder=0, lw=0)
    b.set_xlabel("Steps taken")
    b.set_ylabel("Distance to the goal position (µm)")
    b.set_title(f"Task: move {cfg['tasks']['move']['along_um']:.0f} µm along the channel and keep the shape", fontsize=7)
    handles = ([Line2D([], [], color=colour, lw=1.0, label=words) for colour, words in CONTROLLERS.values()]
               + [Line2D([], [], ls="", marker="x", ms=3.5, color="black", label="Ended without reaching the goal"), Patch(color="#DDDDDD", label="Counts as reached")])
    a.legend(handles=handles, loc="upper right", frameon=True, framealpha=LEGEND_ALPHA, facecolor="white", edgecolor="none")

    kinds = dict(shape="Reach a given shape", move="Move and keep the shape")
    for k, (controller, (colour, words)) in enumerate(CONTROLLERS.items()):
        for j, kind in enumerate(kinds):
            one = record["by_controller"][controller][kind]
            before = [old for old in earlier["results"] if old["controller"] == controller and old["kind"] == kind and old["seed"] in seeds]
            c.bar(j + (k - 1) * 0.28 - 0.065, sum(old["success"] for old in before), width=0.12, facecolor="white", edgecolor=colour, lw=0.8, zorder=2)
            c.bar(j + (k - 1) * 0.28 + 0.065, one["successes"], width=0.12, color=colour, zorder=2)
            c.text(j + (k - 1) * 0.28, max(one["successes"], sum(old["success"] for old in before)) + 0.1,
                   f"{sum(old['success'] for old in before)} → {one['successes']}", ha="center", va="bottom", fontsize=6)
    c.set_xticks(range(len(kinds)))
    c.set_xticklabels(list(kinds.values()))
    c.set_ylabel(f"Tasks that reached the goal (of {record['by_controller']['hand']['shape']['tasks']})")
    c.set_ylim(0, record["by_controller"]["hand"]["shape"]["tasks"] * 1.75)
    c.set_yticks(range(record["by_controller"]["hand"]["shape"]["tasks"] + 1))
    c.legend(handles=[Patch(facecolor=colour, edgecolor="none", label=words) for colour, words in CONTROLLERS.values()]
             + [Patch(facecolor="white", edgecolor="black", lw=0.8, label="Earlier round, same starts (point traps allowed)"),
                Patch(facecolor="black", edgecolor="none", label="This round (line traps only)")],
             loc="upper left", ncol=1, frameon=True, framealpha=LEGEND_ALPHA, facecolor="white", edgecolor="none")

    bottom = np.zeros(len(CONTROLLERS))
    for k, (words, colour) in enumerate(PICKS):
        count = np.array([picked[controller][k] for controller in CONTROLLERS])
        d.bar(np.arange(len(CONTROLLERS)), count, bottom=bottom, color=colour, width=0.6, label=words, zorder=2)
        bottom += count
    d.set_xticks(range(len(CONTROLLERS)))
    d.set_xticklabels([words.replace(", ", ",\n").replace(" with ", "\nwith ") for _, words in CONTROLLERS.values()])
    d.set_ylabel("Actions chosen (both tasks)")
    d.set_ylim(0, bottom.max() * 1.4)
    d.legend(loc="upper left", ncol=2, frameon=True, framealpha=LEGEND_ALPHA, facecolor="white", edgecolor="none", columnspacing=1.0)
    for ax, mark in zip((a, b, c, d), "abcd"):
        style.letter(ax, mark, dx=-0.09, dy=1.02)
    style.save(fig, out_dir, "fig_closed_loop")


def new_actions(out_dir, large_json, loop_before, loop_after):
    style.use_arial()
    large = json.loads(Path(large_json).read_text())
    loops = [json.loads((Path(folder) / "CLOSED_LOOP.json").read_text()) for folder in (loop_before, loop_after)]
    names = list(large["models"])                                  # 先默认模型，后新模型
    words = ("Default model", "Model trained with the new fork data")
    colours = ("#9A9A9A", "#E69F00")
    labels = list(large["models"][names[0]]["classes"])
    short = [label.replace("point trap, three pairs, aimed off-centre", "point, 3 pairs,\naimed off-centre").replace("point trap, three pairs", "point,\n3 pairs")
             .replace("point trap, two pairs", "point,\n2 pairs").replace("line trap, centred", "line,\ncentred").replace("transport with line traps", "transport\n(line traps)")
             for label in labels]
    fig, axes = plt.subplots(2, 2, figsize=(style.PAGE_WIDTH_IN, 5.2))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.9, bottom=0.11, wspace=0.27, hspace=0.55)
    (a, b), (c, d) = axes
    for k, name in enumerate(names):
        table = large["models"][name]["classes"]
        at = np.arange(len(labels)) + (k - 0.5) * 0.24
        a.plot(at, [table[label]["length_ratio"] or np.nan for label in labels], ls="", marker="o", ms=4.2, mfc=colours[k], mec="white", mew=0.4, zorder=3)
        b.bar(at, [table[label]["flung_said_um"] or 0.0 for label in labels], width=0.22, color=colours[k], zorder=2)
        for x, label in zip(range(len(labels)), labels):          # 两个模型比的是同一批分叉：个数只写一次
            if k == 0 and table[label]["flung_forks"]:
                b.text(x, max(large["models"][name]["classes"][label]["flung_said_um"] or 0.0 for name in names) + 3,
                       f"{table[label]['flung_forks']} forks", ha="center", va="bottom", fontsize=5.5)
    a.axhspan(0.5, 2.0, color="#E6E6E6", lw=0, zorder=0)
    a.axhline(1.0, color="black", lw=0.5, zorder=1)
    a.set_yscale("log")
    a.set_ylabel("Predicted / true displacement\nin the first step (median)")
    b.axhline(large["flung_um"], color="black", lw=0.5, ls=(0, (3, 2)), zorder=1)
    b.set_ylabel("Predicted first-step displacement of\nthe forks that were flung (median, µm)")
    for ax in (a, b):
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(short)
        ax.set_xlim(-0.6, len(labels) - 0.4)
        ax.set_title(f"{large['start_states']} large clusters not seen in training, {large['forks']} forks", fontsize=7)

    ends = (("Reached the goal", "#009E73"), ("Event or flung", "#D55E00"), ("Steps used up", "#BDBDBD"))
    controllers = list(CONTROLLERS)
    for k, record in enumerate(loops):
        counts = np.zeros((len(controllers), len(ends)))
        for one in record["results"]:
            if one["kind"] == "move":
                thrown = one["ended"].startswith(("event", "simulation ended")) or one["ended"] == "flung"
                counts[controllers.index(one["controller"]), 0 if one["success"] else 1 if thrown else 2] += 1
        bottom = np.zeros(len(controllers))
        for j, (label, colour) in enumerate(ends):
            c.bar(np.arange(len(controllers)) + (k - 0.5) * 0.36, counts[:, j], bottom=bottom, width=0.32, color=colour, edgecolor="black" if k else "none",
                  lw=0.6, label=label if k == 0 else None, zorder=2)
            bottom += counts[:, j]
        picked = np.zeros(4)
        for one in record["results"]:
            if one["controller"] != "hand":
                made = json.loads((Path((loop_before, loop_after)[k]) / "tasks" / one["name"] / "RESULT.json").read_text())
                for entry in made["history"]:
                    number = entry["candidate"]
                    picked[3 if number is None else 2 if number in record["config"]["candidates"]["move"]
                           else 0 if number in record["config"]["candidates"]["point"] else 1] += 1
        d.bar(np.arange(4) + (k - 0.5) * 0.36, picked, width=0.32, color=colours[k], label=words[k], zorder=2)
    c.set_xticks(range(len(controllers)))
    c.set_xticklabels([CONTROLLERS[name][1].replace(", ", ",\n").replace(" with ", "\nwith ") for name in controllers])
    c.set_ylabel("Move tasks (of 4 starts)")
    c.set_ylim(0, 6.4)
    c.set_title("Closed loop with every trap allowed\n(left bar: default model; outlined right bar: new model)", fontsize=6.5)
    c.legend(loc="upper left", ncol=3, frameon=True, framealpha=LEGEND_ALPHA, facecolor="white", edgecolor="none", columnspacing=1.0)
    d.set_xticks(range(4))
    d.set_xticklabels(["Point traps", "Line traps", "Transport\n(line traps)", "All off"])
    d.set_ylabel("Actions chosen by the two\nmodel controllers (both tasks)")
    d.set_ylim(0, max(d.get_ylim()[1], 1) * 1.25)
    d.legend(loc="upper left", frameon=True, framealpha=LEGEND_ALPHA, facecolor="white", edgecolor="none")
    fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=4.2, mfc=colour, mec="white", mew=0.4, label=label) for colour, label in zip(colours, words)]
               + [Patch(color="#E6E6E6", label="Within a factor of 2")], loc="upper center", ncol=3, frameon=False, columnspacing=1.6, bbox_to_anchor=(0.5, 1.0))
    for ax, mark in zip((a, b, c, d), "abcd"):
        style.letter(ax, mark, dx=-0.1, dy=1.04)
    style.save(fig, out_dir, "fig_new_actions")


if __name__ == "__main__":
    dict(rotation=rotation, transport=transport, loop=loop, new_actions=new_actions)[sys.argv[1]](*sys.argv[2:])
