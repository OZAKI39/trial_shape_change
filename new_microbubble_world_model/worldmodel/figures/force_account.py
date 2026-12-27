"""“力的账”的图（血管环境第二步的 A）。图上的字是英文（泡泡团写 cluster，音调写 frequency，不用工程里的简称）。

用法（在本工程根目录，用仿真器的环境）：
    python -m worldmodel.figures.force_account setting OUT_DIR ACCOUNT_DIR
    python -m worldmodel.figures.force_account route   OUT_DIR ACCOUNT_DIR
ACCOUNT_DIR：vessel/force_account.py 写 SLOPES.json、FORCE_ACCOUNT.json 的文件夹。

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
    f    保持用的声阱里，团离阱心多远声力才抵得住浮力沿管顶的分量（线 = 4 个团里最大的）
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
PLACES = dict(W1="Straight\nsection", W2="Bend", W3="Fork")
READINGS = {"": "-", "_direct": (0, (4, 2))}          # 两种读法的线型：整份声力；只算声场直接给的那一部分
READING_NAMES = {"": "Whole sound force (as the simulator gives it)", "_direct": "Only the part the field exerts directly on the bubbles"}
MAP_HALF_UM = 450.0                       # 声压图画多大：团心两侧各这么远
MAP_STEP_UM = 5.0
CLUSTER_UM = 130.0
SETTING_HEIGHT_MM = 114.0                 # fig_trap_setting 的高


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


def route(out_dir, account_dir):
    use_style()
    account = json.loads((Path(account_dir) / "FORCE_ACCOUNT.json").read_text())
    way, starts = account["route"], list(account["starts"].values())
    distance = np.array(way["distance_mm"])
    marks = {name: distance[way["work_point"].index(name)] for name in PLACES}
    every = lambda key: np.array([one[key] for one in starts])
    fig, axes = plt.subplots(2, 3, figsize=(style.PAGE_WIDTH_IN, 118 * MM), sharex=True)
    fig.subplots_adjust(left=0.098, right=0.99, top=0.80, bottom=0.085, wspace=0.47, hspace=0.24)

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

    ax = axes[1, 2]
    spread(ax, every("hold_offset_um"), FAMILIES["hold"][0], line=np.max, lw=1.3)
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
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 1.0), ncol=2, columnspacing=1.8, handlelength=2.2)
    style.save(fig, out_dir, "fig_force_account")
    plt.close(fig)


if __name__ == "__main__":
    dict(setting=setting, route=route)[sys.argv[1]](*sys.argv[2:4])
