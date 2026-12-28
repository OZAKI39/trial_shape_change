"""“力的账”的图（血管环境第二步的 A）。图上的字是英文（泡泡团写 cluster，音调写 frequency，不用工程里的简称）。

用法（在本工程根目录，用仿真器的环境）：
    python -m worldmodel.figures.force_account setting OUT_DIR ACCOUNT_DIR
    python -m worldmodel.figures.force_account route   OUT_DIR ACCOUNT_DIR [EARLIER_DIR]
    python -m worldmodel.figures.force_account pits    OUT_DIR ACCOUNT_DIR
ACCOUNT_DIR：vessel/force_account.py 写 SLOPES.json、FORCE_ACCOUNT.json、PITS.json 的文件夹；EARLIER_DIR：另一种开法的那一份账
（给了就在 e、f 两格里用灰色画上它“只算声场直接给的”那几条线，当对照）。

setting  OUT_DIR/fig_trap_setting（183 毫米宽）：新阵列上喇叭的设置怎么算。
    a–d  只开一对、波谷对准团心的线形声阱，过这一对连线的竖直面里的声压幅值（横 = 沿连线的水平方向，纵 = 高度；真实比例）：
         芯片用的 helmet（参照）；新阵列照原来的写法一对一对设；新阵列只开上圈；新阵列下圈照抄上圈。圆圈 = 130 微米的团
    e    四种声阱在团心处“竖直方向的声压斜率 ÷ 水平方向的声压斜率”
    f    四种声阱在团心处水平方向的声压斜率（已按上限调小以后）
route    OUT_DIR/fig_force_account（183 毫米宽，六格，横轴都是沿路线走了多远；浅色带 = 4 个团的范围）：
    a    管顶的坡度（往分叉那一头走是上坡为正）
    b    不开声场时团顺坡滑的速度（线 = 4 个团的平均）
    c    需要的力：浮力沿管顶的分量、搬运时的阻力、两样相加（线 = 平均）
    d    能给的力：保持用的声阱里最大的、搬运用的声阱里最大的（线 = 4 个团里最小的）；实线 = 整份声力，虚线 = 只算声场直接给的那一部分
    e    余量 = 能给的 ÷ 需要的（同样的画法），点线 = 过关线
    f    保持用的声阱里，团离阱心多远声力才抵得住浮力沿管顶的分量（线 = 4 个团里最大的；两种读法；账里有过关线时画上）
pits     OUT_DIR/fig_pits（183 毫米宽）：按需要求解（planner/pits.py）。
    a    核对：新阵列、坑底在对准点上，长条的坑零线取各个方向时能做到的最大陡度；圆的坑；理论极限；灰色 = 事先另算的数
    b    求解迭代的轮数取各个数时，闭环实际用的长条的坑能做到的最大陡度（竖线 = 各处、各方向的范围）
    c    同样的轮数下，对准平面上离坑底一圈的漩涡数里最大的；点线 = 闭环挑候选前的检查线
    d、e 18 个候选（搬运的两步各一格）要的陡度，和在芯片的 helmet、新阵列上做到的：团在对准点上；团沿通道离开对准点 100 微米
    f–h  新阵列上解出来的坑的声压幅值：长条的坑，过坑底的水平面；同一个坑，垂直于零线的竖直面；圆的坑，过坑底的水平面
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch
from matplotlib.ticker import FuncFormatter, NullFormatter

from microbubble.acoustics import WaterDiscs

from ..datagen.helmet import load_discs
from . import style

HERE = Path(__file__).resolve().parents[2]
MM = 1 / 25.4
WAYS = dict(chip_helmet=("#7A7A7A", "Chip helmet\n(reference)"),
            direct=("#E69F00", "Two-ring array,\ndiscs set pair by pair"),
            upper_ring=("#009E73", "Two-ring array,\nupper ring only"),
            mirrored=("#0072B2", "Two-ring array, lower\ndisc copies the disc above"))
TRAPS = dict(line_one_pair="Line trap,\none pair", line_three_pairs="Line trap,\nthree pairs",
             point_one_pair="Point trap,\none pair", point_three_pairs="Point trap,\nthree pairs")
FAMILIES = dict(hold=("#0072B2", "Traps used for holding"), transport=("#D55E00", "Traps used for moving"))
EARLIER = dict(hold="#9BC4DF", transport="#EDB48E")        # route 的对照（另一种开法的那一份账）：同一族的浅色
PLACES = dict(W1="Straight\nsection", W2="Bend", W3="Fork")
READINGS = {"": "-", "_direct": (0, (4, 2))}          # 两种读法的线型：整份声力；只算声场直接给的那一部分
READING_NAMES = {"": "Whole sound force (as the simulator gives it)", "_direct": "Only the part the field exerts directly on the bubbles"}
MAP_HALF_UM = 450.0                       # 声压图画多大：团心两侧各这么远
MAP_STEP_UM = 5.0
CLUSTER_UM = 130.0
SETTING_HEIGHT_MM = 114.0                 # fig_trap_setting 的高
PITS_HEIGHT_MM = 212.0                    # fig_pits 的高
PIT_MAP_HALF_UM = 400.0                   # fig_pits 的声压图画多大：坑底两侧各这么远
PIT_EXAMPLES = (5, 9)                     # fig_pits 的声压图画哪两个候选：长条的坑（三对的陡度）、圆的坑


def use_style():
    """Arial，全部的字不小于 7 号。"""
    style.use_arial()
    plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def setting(out_dir, account_dir):
    use_style()
    slopes = json.loads((Path(account_dir) / "SLOPES.json").read_text())
    tall = SETTING_HEIGHT_MM * MM
    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, tall))
    across = np.arange(-MAP_HALF_UM, MAP_HALF_UM + MAP_STEP_UM / 2, MAP_STEP_UM)
    s, z = np.meshgrid(across, across)
    maps = []
    for way in WAYS:
        discs = load_discs(HERE / slopes["discs"][way])
        one = slopes["traps"][way]["line_one_pair"]
        on = np.flatnonzero(np.array(one["amplitude_Pa_eq"]) > 0)
        heading = np.array(discs[on[0]]["center_local_m"])[:2]                    # 开着的头一片指向的水平方向 = 这一对连线的水平方向
        heading = heading / np.linalg.norm(heading)
        points_m = 1e-6 * (s.ravel()[:, None] * np.array([heading[0], heading[1], 0.0]) + z.ravel()[:, None] * np.array([0.0, 0.0, 1.0]))
        source = WaterDiscs(discs, slopes["tone_Hz"])
        drive = np.array(one["amplitude_Pa_eq"]) * np.exp(1j * np.array(one["timing_rad"]))
        maps.append(np.abs(drive @ source.evaluate(points_m, source.quadrature_order(slopes["tone_Hz"]))[0]).reshape(s.shape) / 1e3)
    top = max(one.max() for one in maps)
    side = 0.180
    for column, ((way, (colour, label)), kPa) in enumerate(zip(WAYS.items(), maps)):
        ax = fig.add_axes([0.070 + 0.213 * column, 0.605, side, side * style.PAGE_WIDTH_IN / tall])
        image = ax.imshow(kPa, origin="lower", extent=[-MAP_HALF_UM, MAP_HALF_UM, -MAP_HALF_UM, MAP_HALF_UM], cmap="Blues", vmin=0.0, vmax=top, interpolation="bilinear")
        ax.add_patch(Circle((0.0, 0.0), CLUSTER_UM / 2, fill=False, ec="black", lw=0.7))
        ax.set_title(label, color=colour, pad=4, fontweight="bold", linespacing=1.0)
        ax.set_xlabel("Along the disc pair (µm)")
        ax.set_xticks([-400, 0, 400])
        ax.set_yticks([-400, 0, 400])
        if column == 0:
            ax.set_ylabel("Height (µm)")
        else:
            ax.set_yticklabels([])
        for edge in ("top", "right"):
            ax.spines[edge].set_visible(True)
        style.letter(ax, "abcd"[column], dx=-0.08 if column else -0.30, dy=1.03)
    bar = fig.add_axes([0.925, 0.605, 0.012, side * style.PAGE_WIDTH_IN / tall])
    fig.colorbar(image, cax=bar, label="Pressure amplitude (kPa)")
    bar.yaxis.set_tick_params(width=0.6, length=2.5)

    width = 0.2
    for letter, left, wide, key, label in (("e", 0.085, 0.33, "vertical_over_horizontal", "Vertical ÷ horizontal\npressure slope"),
                                           ("f", 0.515, 0.47, "horizontal", "Horizontal pressure slope\n(one disc alone = 1)")):
        ax = fig.add_axes([left, 0.225, wide, 0.20])
        for k, (way, (colour, _)) in enumerate(WAYS.items()):
            values = [slopes["traps"][way][trap][key] for trap in TRAPS]
            at = np.arange(len(TRAPS)) + width * (k - (len(WAYS) - 1) / 2)
            ax.bar(at, values, width=width * 0.9, color=colour)
            for x, value in zip(at, values):
                ax.annotate(f"{value:.2f}" if value > 1e-9 else "0", xy=(x, value), xytext=(0, 1.5), textcoords="offset points",
                            ha="center", va="bottom", fontsize=7, rotation=90 if value > 1e-9 else 0)
        ax.set_xticks(range(len(TRAPS)))
        ax.set_xticklabels(TRAPS.values())
        ax.tick_params(axis="x", length=0)
        ax.set_ylabel(label)
        ax.set_ylim(0.0, 1.3 if key == "vertical_over_horizontal" else 6.2)
        fig.text(left - 0.08, 0.225 + 0.20 + 0.012, letter, fontsize=8, fontweight="bold", ha="left", va="bottom")
    fig.legend(handles=[Patch(color=colour, label=label.replace("\n", " ")) for colour, label in WAYS.values()] +
                       [Line2D([], [], marker="o", ms=5.5, mfc="none", mec="black", mew=0.7, ls="", label="Cluster, 130 µm across")],
               loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, columnspacing=1.6, handlelength=1.2)
    style.save(fig, out_dir, "fig_trap_setting")
    plt.close(fig)


def route(out_dir, account_dir, earlier_dir=None):
    use_style()
    account = json.loads((Path(account_dir) / "FORCE_ACCOUNT.json").read_text())
    way, starts = account["route"], list(account["starts"].values())
    earlier = None if earlier_dir is None else list(json.loads((Path(earlier_dir) / "FORCE_ACCOUNT.json").read_text())["starts"].values())
    before = lambda key: np.array([one[key] for one in earlier])            # 另一种开法的那一份账里的同一项
    distance = np.array(way["distance_mm"])
    marks = {name: distance[way["work_point"].index(name)] for name in PLACES}
    every = lambda key: np.array([one[key] for one in starts])
    fig, axes = plt.subplots(2, 3, figsize=(style.PAGE_WIDTH_IN, 118 * MM), sharex=True)
    fig.subplots_adjust(left=0.098, right=0.99, top=0.80 if earlier is None else 0.775, bottom=0.085, wspace=0.47, hspace=0.24)

    def spread(ax, values, colour, line=np.mean, **how):
        """4 个团的范围（浅色带）和其中一条线（line：平均、最小或最大）。"""
        ax.fill_between(distance, values.min(axis=0), values.max(axis=0), color=colour, alpha=0.22, lw=0)
        return ax.plot(distance, line(values, axis=0), color=colour, **how)

    ax = axes[0, 0]
    ax.plot(distance, way["slope_deg"], color="black", lw=1.2)
    ax.axhline(0.0, color="#888888", lw=0.5)
    ax.set_ylabel("Slope of the lumen top (°)\nuphill towards the fork > 0")

    ax = axes[0, 1]
    spread(ax, every("slide_mm_s"), "black", lw=1.2)
    ax.axhline(0.0, color="#888888", lw=0.5)
    ax.set_ylabel("Sliding speed with the sound off\n(mm/s), towards the fork > 0")

    ax = axes[0, 2]
    spread(ax, every("need_pN") / 1e3, "black", lw=1.2, label="Sum")
    spread(ax, every("need_buoyancy_pN") / 1e3, "#009E73", lw=1.0, label="Buoyancy along the lumen top")
    spread(ax, every("need_drag_pN") / 1e3, "#CC79A7", lw=1.0, label=f"Drag at {account['config']['account']['transport_speed_mm_s']:g} mm/s")
    ax.set_ylabel("Force needed (nN)")
    ax.set_ylim(0.0, 1.75 * (every("need_pN") / 1e3).max())
    ax.legend(loc="upper left", handlelength=1.4, borderaxespad=0.1, labelspacing=0.25)

    for ax, name, label in ((axes[1, 0], "give_{}_pN", "Largest restoring force along\nthe vessel (nN)"), (axes[1, 1], "margin_{}", "Margin (largest restoring force ÷\nforce needed)")):
        for family, (colour, _) in FAMILIES.items():
            for tag, dashes in READINGS.items():
                spread(ax, every(name.format(family + tag)) / (1e3 if "pN" in name else 1.0), colour, line=np.min, lw=1.3, ls=dashes)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel(label)
    axes[1, 1].axhline(account["config"]["account"]["margin_min"], color="black", lw=0.6, ls=(0, (1, 1.5)))
    if earlier is not None:
        for family in FAMILIES:
            axes[1, 1].plot(distance, before(f"margin_{family}_direct").min(axis=0), color=EARLIER[family], lw=1.0, ls=READINGS["_direct"], zorder=1)

    ax = axes[1, 2]
    for tag, dashes in READINGS.items():
        if f"hold_offset{tag}_um" in starts[0]:
            spread(ax, every(f"hold_offset{tag}_um"), FAMILIES["hold"][0], line=np.max, lw=1.3, ls=dashes)
    if earlier is not None:
        ax.plot(distance, before("hold_offset_um").max(axis=0), color=EARLIER["hold"], lw=1.0, zorder=1)
    if "hold_offset_max_um" in account["config"]["account"]:
        ax.axhline(account["config"]["account"]["hold_offset_max_um"], color="black", lw=0.6, ls=(0, (1, 1.5)))
    ax.set_ylabel("Offset from the trap centre at which\nthe trap balances buoyancy (µm)")
    ax.set_ylim(0.0, None)

    for letter, ax in zip("abcdef", axes.ravel()):
        for name in PLACES:
            ax.axvline(marks[name], color="#BBBBBB", lw=0.5, zorder=0)
        ax.set_xlim(distance[0], distance[-1])
        style.letter(ax, letter, dx=-0.30, dy=1.03)
    for ax in axes[0]:
        for name, text in PLACES.items():
            ax.annotate(text, xy=(marks[name], 1.0), xycoords=("data", "axes fraction"), xytext=(0, 2), textcoords="offset points",
                        ha={"W1": "left", "W2": "center", "W3": "right"}[name], va="bottom", fontsize=7, linespacing=0.95)
    for ax in axes[1]:
        ax.set_xlabel("Distance along the route (mm)")
    handles = [Line2D([], [], color=colour, lw=1.3, label=label) for colour, label in FAMILIES.values()]
    handles += [Line2D([], [], color="#555555", lw=1.3, ls=dashes, label=READING_NAMES[tag]) for tag, dashes in READINGS.items()]
    handles += [Patch(color="#BBBBBB", label="Range of the four clusters (line: worst of the four; a–c: mean)"),
                Line2D([], [], color="black", lw=0.6, ls=(0, (1, 1.5)), label="Pass line")]
    if earlier is not None:
        handles += [Line2D([], [], color=colour, lw=1.0, label=f"{FAMILIES[family][1]}, lower disc copies the disc above (e, f)") for family, colour in EARLIER.items()]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 1.0), ncol=2, columnspacing=1.8, handlelength=2.2)
    style.save(fig, out_dir, "fig_force_account")
    plt.close(fig)


def pits(out_dir, account_dir):
    use_style()
    record = json.loads((Path(account_dir) / "PITS.json").read_text())
    check, scan, rows = record["check"], record["rounds_scan"], record["table"]
    blue, grey, green = WAYS["mirrored"][0], WAYS["chip_helmet"][0], WAYS["upper_ring"][0]
    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, PITS_HEIGHT_MM * MM))
    slope_label = "Pressure slope at the pit bottom\n(one disc alone = 1)"

    # a：核对
    ax = fig.add_axes([0.075, 0.800, 0.245, 0.150])
    ax.axhspan(*check["expected"]["long"], color="#DDDDDD", lw=0)
    for value in (check["expected"]["round"], check["expected"]["limit"]):
        ax.axhline(value, color="#BBBBBB", lw=2.4)
    ax.plot(check["zero_line_deg"], check["long_by_angle"], "-o", color=blue, lw=1.0, ms=2.6)
    ax.axhline(check["got"]["round"], color=green, lw=1.0, ls=(0, (4, 2)))
    ax.axhline(check["got"]["limit"], color="black", lw=0.8, ls=(0, (1, 1.5)))
    for text, height, colour in (("Limit for two opposite beams", check["got"]["limit"] + 0.03, "black"), ("Long pit", min(check["long_by_angle"]) - 0.13, blue),
                                 ("Round pit", check["got"]["round"] + 0.03, green), ("Grey: independent calculation", 3.33, "#666666")):
        ax.text(0.0, height, text, color=colour, ha="left", va="bottom")
    ax.set_xlim(-5, 180)
    ax.set_xticks([0, 45, 90, 135, 180])
    ax.set_ylim(3.3, 4.3)
    ax.set_xlabel("Direction of the zero line (°)")
    ax.set_ylabel("Largest slope at the pit bottom\n(one disc alone = 1)")
    style.letter(ax, "a", dx=-0.24, dy=1.03)

    # b、c：轮数
    at = np.arange(len(scan["by_rounds"]))
    names = [str(one["rounds"]) for one in scan["by_rounds"]]
    ax = fig.add_axes([0.415, 0.800, 0.235, 0.150])
    low, high = np.array([one["long_in_use"] for one in scan["by_rounds"]]).T
    ax.vlines(at, low, high, color=blue, lw=1.6)
    ax.plot(at, (low + high) / 2, "o", color=blue, ms=3.0)
    ax.set_ylabel("Largest slope of the long pits\nused in the closed loop")
    ax.set_yticks([3.4, 3.6, 3.8, 4.0])
    ax.set_ylim(3.4, 4.0)
    style.letter(ax, "b", dx=-0.25, dy=1.03)
    ay = fig.add_axes([0.750, 0.800, 0.235, 0.150])
    ay.plot(at, [one["swirl_max"] for one in scan["by_rounds"]], "-o", color=blue, lw=1.0, ms=3.0)
    ay.axhline(scan["swirl_line"], color="black", lw=0.6, ls=(0, (1, 1.5)))
    ay.annotate("Limit checked before\nan action is offered", xy=(0.0, scan["swirl_line"]), xytext=(0, 2), textcoords="offset points", ha="left", va="bottom", linespacing=0.95)
    ay.set_yscale("log")
    ay.set_ylim(5e-4, 0.6)
    ay.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ay.yaxis.set_minor_formatter(NullFormatter())
    ay.set_ylabel(f"Largest swirl number {scan['ring_um']:g} µm\nfrom the pit bottom")
    style.letter(ay, "c", dx=-0.25, dy=1.03)
    for one in (ax, ay):
        one.set_xticks(at)
        one.set_xticklabels(names)
        one.set_xlabel("Rounds of the solver")
        one.axvline(names.index(str(record["solve"]["rounds"])), color="#CCCCCC", lw=5.0, zorder=0)

    # d、e：18 个候选
    groups = (("Long pit,\none-pair slope", 0, 3), ("Round", 4, 4), ("Long pit,\nthree-pair slope", 5, 8), ("Round", 9, 9),
              ("Round pit, bottom\n40 µm off the cluster", 10, 13), ("Moving the cluster in two steps:\npit ahead of the cluster, then pit on it", 14, 21))
    for letter, bottom, off, title in (("d", 0.545, "0", "Cluster at the aim point"),
                                       ("e", 0.335, "100", "Cluster 100 µm from the aim point along the channel")):
        ax = fig.add_axes([0.075, bottom, 0.910, 0.130])
        where = np.arange(len(rows))
        ax.plot(where, [row["wanted"] for row in rows], ls="", marker="_", ms=11, mew=1.3, color="black", label="Wanted")
        ax.plot(where - 0.17, [row["got"]["chip_helmet"][off]["horizontal"] for row in rows], ls="", marker="s", ms=3.6, mfc="white", mec=grey, mew=1.0,
                label="Chip helmet (one ring of 16 discs)")
        ax.plot(where + 0.17, [row["got"]["new_array"][off]["horizontal"] for row in rows], ls="", marker="o", ms=3.8, color=blue, mec="none",
                label="Two-ring array")
        for _, first, last in groups[:-1]:
            ax.axvline(last + 0.5, color="#BBBBBB", lw=0.5)
        ax.set_xlim(-0.6, len(rows) - 0.4)
        ax.set_ylim(-0.25, 4.9)
        ax.set_yticks([0, 1, 2, 3, 4])
        ax.set_xticks(where)
        ax.set_xticklabels([str(row["candidate"]) if row["candidate"] < 23 else f"{row['candidate']}\nstep {row['step']}" for row in rows], linespacing=0.95)
        ax.tick_params(axis="x", length=0)
        ax.set_ylabel(slope_label)
        ax.text(0.0, 1.30 if letter == "d" else 1.02, title, transform=ax.transAxes, ha="left", va="bottom", fontweight="bold")
        if letter == "d":
            for text, first, last in groups:
                ax.text((first + last) / 2, 5.0, text, ha="center", va="bottom", linespacing=0.95)
            ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.26), ncol=3, columnspacing=1.6, handlelength=1.2, borderaxespad=0.0)
        else:
            ax.set_xlabel("Action in the list of 18 (number)")
        style.letter(ax, letter, dx=-0.065, dy=1.30 if letter == "d" else 1.02)

    # f–h：新阵列上解出来的坑
    discs = load_discs(HERE / record["discs"]["new_array"])
    source = WaterDiscs(discs, check["tone_Hz"])
    line = np.arange(-PIT_MAP_HALF_UM, PIT_MAP_HALF_UM + MAP_STEP_UM / 2, MAP_STEP_UM)
    u, v = np.meshgrid(line, line)
    long, circle = (next(row for row in rows if row["candidate"] == number) for number in PIT_EXAMPLES)
    turn = np.radians(long["zero_line_deg"])
    across = np.array([-np.sin(turn), np.cos(turn), 0.0])

    def amplitude_kPa(row, first, second):
        """这个候选在新阵列上（团在对准点上）的声压幅值，取过坑底、由 first、second 两个方向张成的平面。"""
        one = row["got"]["new_array"]["0"]
        points_m = np.array(one["bottom_m"]) + 1e-6 * (u.ravel()[:, None] * first + v.ravel()[:, None] * second)
        drive = np.array(one["amplitude_Pa_eq"]) * np.exp(1j * np.array(one["timing_rad"]))
        return np.abs(drive @ source.evaluate(points_m, source.quadrature_order(check["tone_Hz"]))[0]).reshape(u.shape) / 1e3

    flat = (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    maps = ((long, flat, "Long pit, plane through the pit bottom", "x (µm)", "y, along the channel (µm)"),
            (long, (across, np.array([0.0, 0.0, 1.0])), "Same pit, upright plane across the zero line", "Across the zero line (µm)", "Height above the pit bottom (µm)"),
            (circle, flat, "Round pit, plane through the pit bottom", "x (µm)", "y, along the channel (µm)"))
    side, tall = 0.200, 0.200 * style.PAGE_WIDTH_IN / (PITS_HEIGHT_MM * MM)
    drawn = [amplitude_kPa(row, first, second) for row, (first, second), _, _, _ in maps]
    for column, ((_, (first, _), title, x_label, y_label), kPa) in enumerate(zip(maps, drawn)):
        ax = fig.add_axes([0.085 + 0.300 * column, 0.072, side, tall])
        image = ax.imshow(kPa, origin="lower", extent=[-PIT_MAP_HALF_UM, PIT_MAP_HALF_UM] * 2, cmap="Blues", vmin=0.0, vmax=max(one.max() for one in drawn),
                          interpolation="bilinear")
        if first is flat[0]:
            ax.add_patch(Circle((0.0, 0.0), CLUSTER_UM / 2, fill=False, ec="black", lw=0.7))
        ax.set_title(title, pad=4)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label, labelpad=1)
        ax.set_xticks([-300, 0, 300])
        ax.set_yticks([-300, 0, 300])
        for edge in ("top", "right"):
            ax.spines[edge].set_visible(True)
        style.letter(ax, "fgh"[column], dx=-0.20, dy=1.03)
    bar = fig.add_axes([0.905, 0.072, 0.012, tall])
    fig.colorbar(image, cax=bar, label="Pressure amplitude (kPa)")
    bar.yaxis.set_tick_params(width=0.6, length=2.5)
    fig.text(0.085, 0.006, "Circle: cluster, 130 µm across (in the upright plane the cluster is a thin layer at the pit bottom).", ha="left", va="bottom")
    style.save(fig, out_dir, "fig_pits")
    plt.close(fig)


if __name__ == "__main__":
    dict(setting=setting, route=route, pits=pits)[sys.argv[1]](*sys.argv[2:])
