"""阻力算法改动和“弄松一步”（2026-12-14，修改方案的问题一、二、三）的图和动画（英文）。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境）：
    python -m worldmodel.figures.flow one DATA_DIR FLOW_DIR DRAG_DIR DRAG_BONDED_DIR TRAP_ROOT OLD_TRAP_DIR OUT_DIR [CASE]
    python -m worldmodel.figures.flow two FLOW_DIR OUT_DIR
    python -m worldmodel.figures.flow three DATA_DIR NODE_ROOT HOLD_ROOT BOTH_ROOT OUT_DIR [START] [LAW]
FLOW_DIR：planner/flow.py 的 OUT_DIR。DRAG_DIR、DRAG_BONDED_DIR：planner/drag.py 照 configs/drag_rpy.json、configs/drag_rpyb.json 算的两个
文件夹。TRAP_ROOT：planner/trap.py 照 configs/trap_rpy.json 算的那些文件夹的上一层（里面一种算法一个文件夹；用 contact_body、
contact_rpy、contact_rpyb 三个）；OLD_TRAP_DIR：2026-12-12“声阱的形状”测试的文件夹（每个粒子各受各的）。CASE：动画用第几个起点（不写 = 中团里直径居中的那个）。
NODE_ROOT、HOLD_ROOT、BOTH_ROOT：planner/cycle.py 照 configs/loosen_node.json、configs/loosen_hold.json、configs/loosen_both.json 算的
那些文件夹的上一层（里面一种算法一个文件夹）。START：动画用这一轮里第几个起点（不写 = 1）；LAW：动画用哪种算法的结果
（不写 = contact_rpyb）。

one 写出（问题一：平移和变形的快慢）：
    fig_problem1.png / .pdf   六格数据图
        a  不走时间步：整团平移的速度是“每个粒子各受各的”的几倍，对团的直径（整团阻力、粒子间流体相互影响）
        b  不走时间步：往零线上压扁的快慢是“每个粒子各受各的”的几倍，对团的直径
        c  T1：粒子间流体相互影响 ÷ 整团阻力 的平移速度（均匀的力；声阱的力，不分块和“粘成一块”两种），灰带 = 通过标准 1.1–1.3
        d  T2：声阱挪一下以后团走完 63 % 用了多久，各种算法对整团阻力；空心 = 仿真小步减半
        e  对照：压实的中团（原样）在线形声阱里 1 秒以后的长宽比 ÷ 起点，各种算法（每个点一次仿真，横线 = 中位数）
        f  摊开的团：线形声阱那一段里宽度走完 63 % 用了多久，各种算法
    problem1_compact.mp4、problem1_spread.mp4（各另存最后一刻的 .png、.pdf）
        动画：同一个中团（原样 / 摊开），线形 → 点形 → 线形声阱，四种算法各一格；下面是长宽比 ÷ 起点、每个粒子挨着几个邻居随时间
    PROBLEM1.json             图上用到的数
two 写出（问题二：粒子一脱离就突然变快）：
    fig_problem2.png / .pdf   三格数据图
        a  一个粒子离开团：它相对团的速度对挪开的距离，四种算法
        b  8 个粒子的一小块离开团：同上
        c  挪开过程中速度一下子变成几倍（相邻两格之间最大的那一次），对这一份有几个粒子
    problem2_detach.mp4       动画：同一个团，一小块被同样的力往外拉，四种算法各一格；下面是缝随时间怎么变
    PROBLEM2.json             图上用到的数
three 写出（问题三：弄松的时候团留不留在原地）：
    fig_problem3.png / .pdf   六格数据图。a–e：一个点 = 一个起点的一种弄松，算一步（0.102 秒）；横 = 这一步结束时团的中心挪了多远，
                              纵 = 每个粒子少挨了几个邻居；灰底 = 通过（挪动小于 10 µm、少挨 1 个以上）；空心 = 相机里已经不是一个团
        a  波峰压在团上的弄松，几种阻力算法
        b  在零点上弄松（方案的 3a）
        c  波峰的弄松和点形声阱交替（方案 3b 的近似）
        d  波峰的弄松、同时出点形声阱（方案 3b 的正式做法：两个音调的声力相加）
        e  零点上的弄松配点形声阱：圆 = 交替，三角 = 同时
        f  每一类弄松里最好的一种设置：6 个起点里几个三项都通过，几种阻力算法
      图上画 body（现状）、contact_body（只做 1a）、contact_rpyb（1a + 1b，粘成一块的粒子当成不变形的一块）三种；contact_rpy
      （1a + 1b，不分块）不出声时团也自己变松，只记进 PROBLEM3.json
    problem3_loosen.mp4（另存最后一刻的 .png、.pdf）
        动画：同一个起点、同一种阻力算法，四种弄松各一格（画面按后三格定大小，第一格的团会被甩出画面）；下面是团的中心
        挪了多远（对数纵轴）、每个粒子挨着几个邻居随时间
    PROBLEM3.json             图上用到的数（每种算法、每种设置、每个起点）
"""

import json
import sys
from pathlib import Path

import imageio_ffmpeg
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.collections import EllipseCollection
from matplotlib.lines import Line2D

from ..datagen import helmet
from ..planner import pairs
from ..planner.cycle import KINDS, PLATES
from ..planner.loosen import LOOSER, WHOLE
from . import pairs as pair_figures
from . import style
from . import trap as trap_figures
from .architecture import FRAME, INK, MAIN
from .hold_modes import DPI, FRAMES_PER_SECOND, HEIGHT_IN, HOLD_FRAMES, WIDTH_IN, spread_of
from .objective import FIELD_MAP
from .pairs import GREY, LEGEND_ALPHA, PRESSURE_TOP_KPA, TEXT_PT
from .runs import Run

HERE = Path(__file__).resolve().parents[2]
# 各种算法在图上的颜色（Okabe–Ito）、记号和名字
LAW_COLOURS = dict(each="#0072B2", contact="#56B4E9", body="#E69F00", contact_body="#D55E00", rpy="#CC79A7", contact_rpy="#009E73",
                   rpyb="#8C8C8C", contact_rpyb=INK)
LAW_MARKS = dict(each="o", contact="v", body="s", contact_body="D", rpy="^", contact_rpy="P", rpyb="X", contact_rpyb="*")
LAW_WORDS = dict(each="Own drag", contact="Own drag,\ncontact radius", body="Whole-cluster drag", contact_body="Whole-cluster drag,\ncontact radius",
                 rpy="Flow coupling", contact_rpy="Flow coupling,\ncontact radius", rpyb="Flow coupling,\nbonded blocks",
                 contact_rpyb="Flow coupling, bonded\nblocks, contact radius")
LAW_SHORT = dict(each="Own\ndrag", body="Whole-\ncluster", contact_body="Whole-\ncluster,\ncontact", rpy="Flow\ncoupling", contact_rpy="Flow\ncoupling,\ncontact",
                 rpyb="Flow,\nbonded", contact_rpyb="Flow,\nbonded,\ncontact")
LAW_TILE = dict(LAW_WORDS, contact_rpyb="Flow coupling,\nbonded blocks,\ncontact radius")   # 动画一格里的名字（窄一点，给右上角的时刻让地方）
PIECE = "#E69F00"                  # 脱离的那一份的颜色
MOVIE_STILL_MS = 40.0              # 脱离的动画另存的那一张取这一刻
PASS_BAND = "#E4E4E4"              # 通过标准那一段的底色
REACH = 1 - np.exp(-1)             # 走完 63 %
MOVIE_EVERY = 5                    # 动画每隔几个存下来的时刻画一张（一张 = 20.4 毫秒）
DETACH_EVERY = 4                   # 脱离的动画每隔几个小步画一张（一张 = 2.04 毫秒）
MOVED_MAX_UM = 10.0                # “弄松一步”的通过标准：团的中心挪动小于这么多（少挨的邻居不少于 LOOSER，相机里的主体不少于 WHOLE）
MOVED_FLOOR_UM = 0.3               # 画在对数横轴上时，挪动比这还小的都画在这里
# 弄松分成几类：波峰 / 零点，各自整步都出（不带后缀）、和点形声阱交替（_hold）、同时出点形声阱（_both）
FAMILIES = ("crest", "node", "crest_hold", "node_hold", "crest_both", "node_both")
FAMILY_WORDS = dict(crest="Crest", node="Zero\npoint", crest_hold="Crest,\ntrap in\nturns", node_hold="Zero\npoint,\ntrap in\nturns",
                    crest_both="Crest,\ntrap at\nonce", node_both="Zero\npoint,\ntrap at\nonce")
LOOSEN_LAWS = ("body", "contact_body", "contact_rpy", "contact_rpyb")   # 读哪几种算法的结果（各轮文件夹里别的名字不读），都记进 PROBLEM3.json
LOOSEN_DRAWN = ("body", "contact_body", "contact_rpyb")                 # 画在图上的。contact_rpy（不分块）不出声团也自己变松，它的“通过”不算数，不画
LOOSEN_TILES = (("node", 36.0, 0.0, 1.0, 0.0, 0.0), ("node", 0.0, 0.9, 1.0, 0.0, 0.0), ("hold", 36.0, 0.0, 1.0, 0.00102, 0.0),
                ("both", 36.0, 0.0, 1.0, 0.0, 1.0))
# 动画的四格：(哪一轮, “音调 × 直径”, 跷跷板频率的几倍, 弄松每片的强弱, 交替时一轮里弄松几秒, 同时出的点形声阱的强弱)
TILE_HUES = ("#E69F00", "#CC79A7", "#D55E00", "#009E73")


def legend_box(ax, handles, title=None, **more):
    """画面里左上角带半透明白底的图例。"""
    options = dict(handles=handles, title=title, title_fontsize=TEXT_PT, alignment="left", loc="upper left", bbox_to_anchor=(0.03, 0.97), fancybox=False,
                   facecolor="white", edgecolor="none", borderpad=0.4, labelspacing=0.3, handletextpad=0.5, handlelength=1.3, borderaxespad=0.0,
                   fontsize=TEXT_PT, **more)
    ax.add_artist(ax.legend(frameon=True, framealpha=LEGEND_ALPHA, **options))
    ax.legend(frameon=False, **options).set_zorder(7)


def framed(ax):
    """动画里的一格：不要刻度，四边画框。"""
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(True)
        side.set_linewidth(FRAME)
        side.set_color(INK)


def trap_tables(data_dir, folders):
    """每种算法的“声阱的形状”结果：{算法: (plans, record, trapped, measured, figures.trap.read 给的各项)}。"""
    out = {}
    for law, folder in folders.items():
        plans, record = np.load(folder / "PLANS.npz"), json.loads((folder / "PLANS.json").read_text())
        trapped, measured = np.load(folder / "TRAPPED.npz"), np.load(folder / "MEASURED.npz")
        out[law] = (plans, record, trapped, measured, trap_figures.read(data_dir, folder, plans, record, trapped, measured))
    return out


def narrowing_s(times_s, width, last):
    """线形声阱那一段里，宽度从起点走到这一段结束时的值，走完 63 % 用了多久（秒；这一段结束时没有变窄的是 NaN）。"""
    if not width[last] < width[0]:
        return np.nan
    level = width[0] - REACH * (width[0] - width[last])
    k = np.flatnonzero(width[:last + 1] <= level)[0]
    return times_s[k - 1] + (times_s[k] - times_s[k - 1]) * (width[k - 1] - level) / (width[k - 1] - width[k])


def one(data_dir, flow_dir, drag_dir, drag_bonded_dir, trap_root, old_trap_dir, out_dir, case=None):
    data_dir, flow_dir, out_dir = Path(data_dir), Path(flow_dir), Path(out_dir)
    style.use_arial()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    speeds, record = np.load(flow_dir / "SPEEDS.npz"), json.loads((flow_dir / "SPEEDS.json").read_text())
    laws = record["laws"]
    over = lambda name, law: speeds[name][:, laws.index(law)] / speeds[name][:, 0]
    numbers = dict(static={})
    fig, axes = plt.subplots(2, 3, figsize=(style.PAGE_WIDTH_IN, 4.5))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.10, top=0.955, wspace=0.42, hspace=0.42)
    batch_fill = lambda b, colour: colour if record["batches"][b] == "loose" else "none"

    def scatter(ax, values, law, label):
        for b in range(len(record["batches"])):
            at = speeds["batch"] == b
            ax.plot(speeds["diameter_um"][at], values[at], ls="", marker=LAW_MARKS[law], ms=3.4, mew=0.7, color=LAW_COLOURS[law],
                    mfc=batch_fill(b, LAW_COLOURS[law]), label=label if b == 0 else None, zorder=3)

    ax = axes[0, 0]
    for law in ("body", "rpy"):
        scatter(ax, over("translate_um_s", law), law, LAW_WORDS[law])
    for b, word in enumerate(("Filled", "Open")):                # 两批起点：实心 = 松的大团，空心 = 压实的团（b、c 两格同样）
        ax.plot([], [], ls="", marker="o", ms=3.4, mew=0.7, color=GREY, mfc=batch_fill(b, GREY),
                label=f"{word}: {int((speeds['batch'] == b).sum())} {'loose' if record['batches'][b] == 'loose' else 'packed'} clusters")
    ax.set_yscale("log")
    ax.set_ylim(top=3e4)
    ax.set_xlabel("Cluster diameter (µm)")
    ax.set_ylabel("Translation speed ÷ own drag")
    ax.legend(loc="upper left", handletextpad=0.3, borderaxespad=0.2, labelspacing=0.25)
    style.letter(ax, "a", dx=-0.17)

    ax = axes[0, 1]
    for law in ("contact", "body", "rpy", "contact_rpyb"):
        scatter(ax, over("squeeze_per_s", law), law, LAW_WORDS[law].replace("\n", " "))
    ax.set_yscale("log")
    ax.set_ylim(0.6, 400)
    ax.set_xlabel("Cluster diameter (µm)")
    ax.set_ylabel("Squeeze rate ÷ own drag")
    ax.legend(loc="upper left", handletextpad=0.3, borderaxespad=0.2, labelspacing=0.25)
    style.letter(ax, "b", dx=-0.17)

    ax = axes[0, 2]
    ax.axhspan(1.1, 1.3, color=PASS_BAND, zorder=0, label="Pass band, 1.1–1.3")
    trap_ratio = over("translate_um_s", "rpy") / over("translate_um_s", "body")
    bonded_ratio = over("translate_um_s", "contact_rpyb") / over("translate_um_s", "body")
    for values, colour, marker, label in ((speeds["uniform_over_solid"], GREY, "o", "Same force on every particle\n(÷ solid sphere)"),
                                          (trap_ratio, LAW_COLOURS["rpy"], "^", "Line trap, flow coupling\n(÷ whole-cluster drag)"),
                                          (bonded_ratio, LAW_COLOURS["contact_rpyb"], "*", "Line trap, bonded blocks\n(÷ whole-cluster drag)")):
        for b in range(len(record["batches"])):
            at = speeds["batch"] == b
            ax.plot(speeds["diameter_um"][at], values[at], ls="", marker=marker, ms=3.4, mew=0.7, color=colour, mfc=batch_fill(b, colour),
                    label=label if b == 0 else None, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(0.9, 80)
    ax.set_yticks([1, 2, 5, 10])
    ax.set_yticklabels(["1", "2", "5", "10"])
    ax.minorticks_off()
    ax.set_xlabel("Cluster diameter (µm)")
    ax.set_ylabel("Translation speed, ratio")
    ax.legend(loc="upper left", handletextpad=0.3, borderaxespad=0.2, labelspacing=0.45)
    style.letter(ax, "c", dx=-0.17)
    for b, label in enumerate(record["batches"]):
        at = speeds["batch"] == b
        numbers["static"][label] = dict(
            starts=int(at.sum()), diameter_um=[float(speeds["diameter_um"][at].min()), float(speeds["diameter_um"][at].max())],
            particles=[int(speeds["particles"][at].min()), int(speeds["particles"][at].max())],
            touching=[float(speeds["touching"][at].min()), float(speeds["touching"][at].max())],
            translate_over_each={law: [float(v) for v in np.percentile(over("translate_um_s", law)[at], [0, 50, 100])] for law in laws[1:]},
            squeeze_over_each={law: [float(v) for v in np.percentile(over("squeeze_per_s", law)[at], [0, 50, 100])] for law in laws[1:]},
            drag_radius_each_over_body=[float(v) for v in np.percentile((speeds["each_um"] / speeds["body_um"])[at], [0, 50, 100])],
            rpy_over_body_trap_force=[float(v) for v in np.percentile(trap_ratio[at], [0, 50, 100])],
            rpy_over_body_trap_force_within_1p1_1p3=int(((trap_ratio[at] >= 1.1) & (trap_ratio[at] <= 1.3)).sum()),
            contact_rpyb_over_body_trap_force=[float(v) for v in np.percentile(bonded_ratio[at], [0, 50, 100])],
            contact_rpyb_over_body_trap_force_within_1p1_1p3=int(((bonded_ratio[at] >= 1.1) & (bonded_ratio[at] <= 1.3)).sum()),
            rpy_over_solid_uniform_force=[float(v) for v in np.percentile(speeds["uniform_over_solid"][at], [0, 50, 100])],
            rpy_over_solid_uniform_force_within_1p1_1p3=int(((speeds["uniform_over_solid"][at] >= 1.1) & (speeds["uniform_over_solid"][at] <= 1.3)).sum()),
            particle_speed_over_mean=[float(speeds["uniform_low"][at].min()), float(speeds["uniform_high"][at].max())],
            interaction_force_ms={str(int(n)): [float(v) for v in np.percentile(speeds["rpy_ms"][at & (speeds["all_particles"] == n)], [0, 50, 100])]
                                  for n in np.unique(speeds["all_particles"][at])})

    # d：声阱挪一下
    ax = axes[1, 0]
    followed = {}
    for folder in (Path(drag_dir), Path(drag_bonded_dir)):
        table, names = np.load(folder / "FOLLOWED.npz"), json.loads((folder / "FOLLOWED.json").read_text())["laws"]
        for k, law in enumerate(names):
            at = np.flatnonzero((table["job_law"] == k) & (table["job_kind"] == 0))
            order = at[np.lexsort((table["job_value"][at], table["job_start"][at]))]
            followed[law] = dict(reach_ms=table["reach_s"][order] * 1e3, share=table["share"][order], done=table["done"][order],
                                 stretch=(table["size_across_um"][order, np.isfinite(table["times_s"][order]).sum(axis=1) - 1]
                                          / table["size_across_um"][order, 0]))
    low, high = 4.0, 50.0
    ax.plot([low, high], [low, high], color=GREY, lw=0.6, zorder=1)
    for law in ("contact_body", "rpy", "contact_rpy", "contact_rpyb"):
        ax.plot(followed["body"]["reach_ms"], followed[law]["reach_ms"], ls="", marker=LAW_MARKS[law], ms=3.4, mew=0.7, color=LAW_COLOURS[law],
                label=LAW_WORDS[law], zorder=3)
        if law + "_fine" in followed:
            ax.plot(followed["body"]["reach_ms"], followed[law + "_fine"]["reach_ms"], ls="", marker=LAW_MARKS[law], ms=3.4, mew=0.5,
                    color=LAW_COLOURS[law], mfc="none", zorder=4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(low * 2, high)
    ax.set_ylim(low, high * 4)
    ax.set_xticks([10, 20, 40])
    ax.set_xticklabels(["10", "20", "40"])
    ax.set_yticks([5, 10, 20, 40])
    ax.set_yticklabels(["5", "10", "20", "40"])
    ax.minorticks_off()
    ax.set_xlabel("Time to cover 63 % of the trap shift,\nwhole-cluster drag (ms)")
    ax.set_ylabel("Same, other drag laws (ms)")
    ax.legend(loc="upper left", handletextpad=0.3, borderaxespad=0.2, labelspacing=0.25)
    style.letter(ax, "d", dx=-0.17)
    numbers["trap_shift"] = {
        law: dict(reach_ms=[float(v) for v in np.percentile(one["reach_ms"], [0, 50, 100])], finished=int(one["done"].sum()), runs=int(len(one["done"])),
                  over_body=[float(v) for v in np.percentile(one["reach_ms"] / followed["body"]["reach_ms"], [0, 50, 100])],
                  width_along_zero_line_end_over_start=[float(v) for v in np.percentile(one["stretch"], [0, 50, 100])],
                  **({"fine_over_normal": [float(v) for v in np.percentile(followed[law + "_fine"]["reach_ms"] / one["reach_ms"], [0, 50, 100])],
                      "fine_differs_more_than_3_percent": int((np.abs(followed[law + "_fine"]["reach_ms"] / one["reach_ms"] - 1) > 0.03).sum())}
                     if law + "_fine" in followed else {}))
        for law, one in followed.items() if not law.endswith("_fine")}

    # e、f：压实的团、摊开的团在声阱里
    folders = dict(each=Path(old_trap_dir), **{law: Path(trap_root) / law for law in ("contact_body", "contact_rpy", "contact_rpyb")})
    tables = trap_tables(data_dir, folders)
    numbers["trap_shape"] = {}
    for column, (arm, name, ylabel) in enumerate(((0, "as is", "Length ÷ width after the first line trap,\nrelative to the start"),
                                                  (1, "spread", "Time for 63 % of the narrowing (ms)"))):
        ax = axes[1, 1 + column]
        for k, (law, (plans, record_, trapped, measured, r)) in enumerate(tables.items()):
            moments, times_s = trapped["moments"], trapped["times_s"]
            end = int(np.flatnonzero(np.diff(trapped["step_trap"]) != 0)[0] + 1)          # 第一段线形声阱结束是第几步结束
            medium = (plans["size"] == record_["sizes"].index("medium"))[:, None] & (plans["group_spread"] == arm)[None]
            large = (plans["size"] == record_["sizes"].index("large"))[:, None] & (plans["group_spread"] == arm)[None]
            dense_s = np.arange(r["across"].shape[-1]) * float(times_s[1] - times_s[0]) / (moments[1] - moments[0])
            for where, fill, shift in ((medium, LAW_COLOURS[law], -0.16), (large, "none", 0.16)):
                ok = where & r["done"]
                if arm == 0:
                    values = (r["aspect"][..., moments[end]] / r["aspect"][..., 0])[ok]
                else:
                    values = 1e3 * np.array([narrowing_s(dense_s, r["across"][c, g], moments[end]) for c, g in zip(*np.nonzero(ok))])
                ax.plot(np.full(len(values), k + shift), values, ls="", marker="o", ms=2.6, mew=0.6, color=LAW_COLOURS[law], mfc=fill, alpha=0.85, zorder=3)
                ax.plot([k + shift - 0.13, k + shift + 0.13], [np.nanmedian(values)] * 2, color=INK, lw=1.0, zorder=4)
                size = "medium" if where is medium else "large"
                numbers["trap_shape"].setdefault(law, {})[f"{size}_{name.replace(' ', '_')}"] = dict(
                    runs=int(where.sum()), finished=int(ok.sum()),
                    **({"aspect_over_start_after_line": spread_of(values),
                        "aspect_over_start_after_point": spread_of((r["aspect"][..., moments[2 * end]] / r["aspect"][..., 0])[ok]),
                        "touching_at_start": spread_of(r["touching"][..., 0][ok]), "touching_after_line": spread_of(r["touching"][..., end][ok]),
                        "centre_moved_after_line_um": spread_of(r["drift"][..., end][ok])} if arm == 0 else
                       {"narrowing_63_percent_ms": spread_of(values),
                        "width_after_line_over_start": spread_of((r["across"][..., moments[end]] / r["across"][..., 0])[ok]),
                        "aspect_over_start_after_line": spread_of((r["aspect"][..., moments[end]] / r["aspect"][..., 0])[ok]),
                        "centre_moved_after_line_um": spread_of(r["drift"][..., end][ok])}))
        ax.set_xticks(range(len(tables)))
        ax.set_xticklabels([LAW_SHORT[law] for law in tables], fontsize=5)
        ax.set_ylabel(ylabel)
        if arm == 0:
            ax.axhline(1, color=GREY, lw=0.5, zorder=1)
            ax.set_ylim(0.87, 2.0)
            ax.text(0.03, 0.97, "Packed clusters, as is", transform=ax.transAxes, ha="left", va="top", fontsize=6)
        else:
            ax.set_yscale("log")
            ax.set_ylim(10, 4000)
            ax.set_yticks([10, 30, 100, 300, 1000])
            ax.set_yticklabels(["10", "30", "100", "300", "1000"])
            ax.minorticks_off()
            ax.text(0.03, 0.97, "Clusters spread out first", transform=ax.transAxes, ha="left", va="top", fontsize=6)
        ax.plot([], [], ls="", marker="o", ms=2.6, color=INK, label="Medium")
        ax.plot([], [], ls="", marker="o", ms=2.6, color=INK, mfc="none", label="Large")
        ax.legend(loc="upper right", handletextpad=0.2, borderaxespad=0.2, labelspacing=0.2)
        style.letter(ax, "ef"[column], dx=-0.17)
    style.save(fig, out_dir, "fig_problem1")
    plt.close(fig)

    # 动画：同一个中团，原样、摊开各一条
    plans, record_, trapped, measured, _ = tables["each"]
    medium = np.flatnonzero(plans["size"] == record_["sizes"].index("medium"))
    case = int(medium[np.argsort(plans["width_um"][medium, 0])[len(medium) // 2]]) if case is None else int(case)
    discs = helmet.load_discs(HERE / json.loads((data_dir / "runs" / f"run_{plans['seed'][case]:06d}" / "RUN.json").read_text())["config"]["helmet"]["file"])
    numbers["movies"] = {name: trap_movie(data_dir, folders, tables, case, arm, discs, out_dir / f"problem1_{name}.mp4")
                         for arm, name in enumerate(("compact", "spread"))}
    (out_dir / "PROBLEM1.json").write_text(json.dumps(numbers, indent=1) + "\n")
    print("saved", out_dir / "PROBLEM1.json")


def trap_movie(data_dir, folders, tables, case, arm, discs, path):
    """同一个起点、同一组（第一个方向；arm = 0 原样、1 摊开），几种算法各一格。返回图上用到的数。"""
    plans, record, trapped, _, _ = next(iter(tables.values()))
    g = int(np.flatnonzero((plans["group_spread"] == arm) & (plans["group_pair"] == plans["group_pair"][0]))[0])
    run = Run(data_dir / "runs" / f"run_{plans['seed'][case]:06d}")
    first_frame = int(plans["step"][case]) * run.frames_per_step
    _, inside, bubbles = pairs.main_members(run.folder, int(plans["step"][case]), plans["main_id"][case])
    _, outline_along, outline_across = next(o for o in run.outlines(first_frame) if o[0] == plans["main_id"][case])
    centre = plans["centre_m"][case, [1, 0]] * 1e6
    radii_um = run.radii_m * 1e6
    moved = {law: np.load(folder / "executions" / f"case_{case:03d}_{record['groups'][g]}" / "outcome.npz") for law, folder in folders.items()}
    longest = max(moved.values(), key=lambda m: len(m["dense_times_s"]))
    times_ms, steps = longest["dense_times_s"] * 1e3, trapped["step_trap"]
    step_of = np.minimum(np.searchsorted(trapped["moments"], np.arange(len(times_ms)), side="right") - 1, len(steps) - 1)
    half = 1.25 * max(np.percentile(np.abs(m["dense_positions_m"][:, inside][:, :, [1, 0]] * 1e6 - centre), 99.5) for m in moved.values()) + 2 * radii_um.max()
    close = np.linspace(-half, half, 81)
    axis = plans["pair_axis"][plans["group_pair"][g]]
    fields = []
    for kind in range(len(trap_figures.TRAPS)):
        amplitude, timing_rad = trapped["amplitude_Pa_eq"][case, g, kind], trapped["timing_rad"][case, g, kind]
        fields.append(pair_figures.pressure_map(discs, np.flatnonzero(amplitude > 0), float(trapped["tone_Hz"]), amplitude, timing_rad,
                                                centre[0] + close, centre[1] + close, plans["centre_m"][case, 2]) / 1e3)
    touching = {law: np.array([trap_figures.packing(x.astype(float) * 1e6, radii_um, inside, bubbles)[0] for x in m["dense_positions_m"]])
                for law, m in moved.items()}

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=DPI)
    place = lambda x, y, w, h: fig.add_axes([x / WIDTH_IN, y / HEIGHT_IN, w / WIDTH_IN, h / HEIGHT_IN])
    tile, pitch = 1.72, 1.76
    shows = []
    for a, (law, m) in enumerate(moved.items()):
        ax = place(0.06 + a * pitch, HEIGHT_IN - 0.04 - tile, tile, tile)
        image = ax.imshow(fields[0], cmap=FIELD_MAP, vmin=0, vmax=PRESSURE_TOP_KPA, interpolation="bilinear", zorder=0,
                          extent=(centre[0] - half, centre[0] + half, centre[1] + half, centre[1] - half))
        reach = 4 * half * np.array([-1, 1])
        ax.plot(centre[0] + reach * axis[0], centre[1] - reach * axis[1], color=INK, lw=0.5, zorder=2)
        cross, = ax.plot(centre[0] + reach * axis[1], centre[1] + reach * axis[0], color=INK, lw=0.5, zorder=2, visible=False)
        if arm == 0:
            ax.plot(outline_along, outline_across, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=4)
        legend_box(ax, [Line2D([], [], color=LAW_COLOURS[law], lw=1.6, label=LAW_TILE[law])])
        dot = EllipseCollection(2 * radii_um, 2 * radii_um, 0.0, units="xy", offsets=np.zeros((len(radii_um), 2)), offset_transform=ax.transData,
                                facecolors=np.where(inside, MAIN, GREY), edgecolors="white", linewidths=0.25, zorder=6)
        ax.add_collection(dot)
        ax.set_xlim(centre[0] - half, centre[0] + half)
        ax.set_ylim(centre[1] + half, centre[1] - half)
        framed(ax)
        if a == len(moved) - 1:
            stamp = ax.text(0.97, 0.97, "", transform=ax.transAxes, ha="right", va="top", fontsize=TEXT_PT, color=INK, zorder=7,
                            bbox=dict(facecolor="white", edgecolor="none", alpha=LEGEND_ALPHA, pad=1.5))
        shows.append((dot, m["dense_positions_m"], image, cross))
    bar = next(length for length in (20, 50, 100, 200) if length > 0.3 * half)
    below = (HEIGHT_IN - 0.04 - tile - 0.10) / HEIGHT_IN
    fig.add_artist(Line2D([0.06 / WIDTH_IN, (0.06 + bar * tile / (2 * half)) / WIDTH_IN], [below, below], transform=fig.transFigure, color=INK,
                          lw=1.4, solid_capstyle="butt"))
    fig.text((0.06 + bar * tile / (2 * half) + 0.06) / WIDTH_IN, below, f"{bar} µm", ha="left", va="center", fontsize=TEXT_PT, color=INK)

    cursors, shown = [], {}
    for column, name in enumerate(("Length ÷ width, relative to the start", "Touching neighbours per particle")):
        ax = place(0.52 + column * 2.92, 0.40, 2.30, 1.36)
        trap_figures.phase_bands(ax, dict(step_trap=steps, times_s=trapped["times_s"] * 1e3))
        if column == 0:
            ax.axhline(1, color=GREY, lw=0.5, zorder=1)
        for a, (law, m) in enumerate(moved.items()):
            reached = len(m["dense_times_s"])
            aspect = tables[law][4]["aspect"][case, g]
            curve = aspect[:reached] / aspect[0] if column == 0 else touching[law]
            ax.plot(m["dense_times_s"] * 1e3, curve, color=LAW_COLOURS[law], lw=1.3, zorder=3 + a)
            shown.setdefault(law, {})["aspect_over_start_at_end" if column == 0 else "touching_at_start_and_end"] = (
                float(curve[-1]) if column == 0 else [float(curve[0]), float(curve[-1])])
        cursors.append(ax.axvline(0, color=INK, lw=0.8, zorder=8))
        ax.set_xlim(times_ms[0], times_ms[-1])
        ax.set_xlabel("Time (ms)", labelpad=1)
        ax.set_ylabel(name, labelpad=3)
    fig.legend(handles=[Line2D([], [], color=MAIN, marker="o", ms=3.5, lw=0, label="Main cluster"),
                        Line2D([], [], color=INK, lw=0.5, label="Zero-pressure line")]
               + ([Line2D([], [], color=INK, lw=0.7, ls=(0, (3, 2)), label="Start outline")] if arm == 0 else []),
               loc="upper left", bbox_to_anchor=(6.08 / WIDTH_IN, 1.86 / HEIGHT_IN), fontsize=TEXT_PT, handlelength=1.3, labelspacing=0.3, borderaxespad=0.0)
    bar_ax = place(6.08, 0.52, 1.00, 0.09)
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, PRESSURE_TOP_KPA), cmap=FIELD_MAP), cax=bar_ax, orientation="horizontal",
                 ticks=[0, 6, 12], extend="max").set_label("Pressure amplitude (kPa)", labelpad=2)
    bar_ax.tick_params(length=2)

    def show(frame):
        kind = steps[step_of[frame]]
        for dot, positions_m, image, cross in shows:
            dot.set_offsets(positions_m[min(frame, len(positions_m) - 1)][:, [1, 0]] * 1e6)
            image.set_data(fields[kind])
            cross.set_visible(kind == 1)
        stamp.set_text(f"{trap_figures.TRAP_WORDS[kind]}\nt = {times_ms[frame]:.0f} ms")
        for cursor in cursors:
            cursor.set_xdata([times_ms[frame], times_ms[frame]])

    writer = FFMpegWriter(fps=FRAMES_PER_SECOND, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "16"])
    with writer.saving(fig, str(path), dpi=DPI):
        for frame in list(range(0, len(times_ms), MOVIE_EVERY)) + [len(times_ms) - 1] * HOLD_FRAMES:
            show(frame)
            writer.grab_frame()
    fig.savefig(path.with_suffix(".png"), dpi=600)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    print("saved", path)
    return dict(start=int(plans["from_case"][case]), seed=int(plans["seed"][case]), step=int(plans["step"][case]), group=record["groups"][g],
                view_half_um=float(half), laws=shown)


def two(flow_dir, out_dir):
    flow_dir, out_dir = Path(flow_dir), Path(out_dir)
    style.use_arial()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    table, record = np.load(flow_dir / "DETACH.npz"), json.loads((flow_dir / "DETACH.json").read_text())
    laws, counts, gaps = record["laws"], table["piece_particles"], table["gaps_um"]
    # 挪开过程中相邻两格之间速度最大的一次变化（变大、变小都算，写成不小于 1 的倍数；起点 × 份 × 算法）。
    # 这一份在算的范围里一直没和团分开的不算
    ratio = table["speed"][..., 1:] / table["speed"][..., :-1]
    change = np.maximum(ratio, 1 / ratio).max(axis=-1)
    change[np.isnan(table["unlink_um"])] = np.nan
    fig, axes = plt.subplots(1, 3, figsize=(style.PAGE_WIDTH_IN, 2.7))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.155, top=0.80, wspace=0.36)
    # a、b 用哪个起点：一个粒子、8 个粒子的那一份都在算的范围里和团分开了的第一个
    eight = int(np.flatnonzero(counts == 8)[0])
    c = int(np.flatnonzero(np.isfinite(table["unlink_um"][:, 0]) & np.isfinite(table["unlink_um"][:, eight]))[0])
    for column, p in enumerate((0, eight)):
        ax = axes[column]
        for w, law in enumerate(laws):
            ax.plot(gaps, table["speed"][c, p, w], color=LAW_COLOURS[law], lw=1.2, zorder=3 + w)
        ax.axvline(table["unlink_um"][c, p], color=GREY, lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.axvline(record["bond_gap_m"] * 1e6, color=GREY, lw=0.6, ls=(0, (1, 1.5)), zorder=1)
        ax.set_yscale("log")
        ax.set_ylim(0.5, 60)
        ax.set_xlim(0, gaps[-1])
        ax.set_xlabel("Distance the piece is moved out (µm)")
        ax.set_ylabel("Speed of the piece relative to the cluster\n÷ own drag")
        ax.text(0.97, 0.05, "One particle leaves" if p == 0 else f"A piece of {counts[p]} particles leaves", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=6)
        style.letter(ax, "ab"[column], dx=-0.17)
    ax = axes[2]
    for w, law in enumerate(laws):
        for k in range(len(table["case"])):
            ax.plot(counts, change[k, :, w], ls="", marker=LAW_MARKS[law], ms=3.6, mew=0.7, color=LAW_COLOURS[law], mfc="none", zorder=3 + w)
    ax.axhline(1, color=GREY, lw=0.5, zorder=1)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_ylim(0.8, 60)
    ax.set_xticks(counts)
    ax.set_xticklabels([str(n) for n in counts])
    ax.set_xlabel("Particles in the piece that leaves")
    ax.set_ylabel("Largest sudden change of its speed (×)")
    style.letter(ax, "c", dx=-0.17)
    fig.legend(handles=[Line2D([], [], color=LAW_COLOURS[law], lw=1.2, marker=LAW_MARKS[law], ms=3.6, mew=0.7, mfc="none",
                               label=LAW_WORDS[law].replace("\n", " ")) for law in laws]
               + [Line2D([], [], color=GREY, lw=0.6, ls=(0, (1, 1.5)), label="Adhesion range (0.2 µm)"),
                  Line2D([], [], color=GREY, lw=0.6, ls=(0, (3, 2)), label="Last link to the cluster opens")],
               loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=3, columnspacing=1.6, handlelength=2.2, handletextpad=0.5, labelspacing=0.3)
    style.save(fig, out_dir, "fig_problem2")
    plt.close(fig)
    numbers = dict(force_pN=record["settings"]["detach"]["force_pN"], starts=[int(k) for k in table["case"]], piece_particles=[int(n) for n in counts],
                   unlink_um=table["unlink_um"].tolist(), piece_radius_um=table["piece_radius_um"].tolist(),
                   largest_sudden_change={law: change[:, :, w].tolist() for w, law in enumerate(laws)},
                   largest_sudden_change_range={law: dict(single=[float(np.nanmin(change[:, 0, w])), float(np.nanmax(change[:, 0, w]))],
                                                          pieces=[float(np.nanmin(change[:, 1:, w])), float(np.nanmax(change[:, 1:, w]))])
                                                for w, law in enumerate(laws)},
                   shown_start=int(table["case"][c]))

    # 动画：8 个粒子的一小块被往外拉。画面转成“往外拉的方向朝右”，团放在左边
    k = int(table["case"][c])
    axis = table[f"{k:02d}_axis"][:2]
    turned = table[f"{k:02d}_x_um"][:, :2] @ np.column_stack([axis, [-axis[1], axis[0]]])      # （沿拉的方向, 垂直于它）
    radii, piece = table[f"{k:02d}_r_um"], table[f"{k:02d}_piece_{counts[eight]:02d}"]
    times_ms, gap = table["times_s"] * 1e3, table["gap_um"][c, eight]
    reach = np.abs(turned).max() + radii.max()
    half = reach + 32.0
    left = -reach - 8.0                                                  # 画面左边
    last = int(np.argmax((gap >= 2 * half - (turned[piece, 0].min() - left)).all(axis=0))) or len(times_ms) - 1   # 四格里这一份都出了画面的那一刻
    still = int(np.searchsorted(times_ms, MOVIE_STILL_MS))
    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=DPI)
    place = lambda x0, y0, w, h: fig.add_axes([x0 / WIDTH_IN, y0 / HEIGHT_IN, w / WIDTH_IN, h / HEIGHT_IN])
    tile, pitch = 1.72, 1.76
    dots = []
    for w, law in enumerate(laws):
        ax = place(0.06 + w * pitch, HEIGHT_IN - 0.04 - tile, tile, tile)
        legend_box(ax, [Line2D([], [], color=LAW_COLOURS[law], lw=1.6, label=LAW_TILE[law])])
        dot = EllipseCollection(2 * radii, 2 * radii, 0.0, units="xy", offsets=turned, offset_transform=ax.transData,
                                facecolors=np.where(piece, PIECE, MAIN), edgecolors="white", linewidths=0.25, zorder=6)
        ax.add_collection(dot)
        ax.set_xlim(left, left + 2 * half)
        ax.set_ylim(half + 14, -half + 14)           # 团往下放一点，上面留给图例
        framed(ax)
        if w == 0:
            ax.plot([left + 6, left + 26], [half + 8, half + 8], color=INK, lw=1.4, solid_capstyle="butt", zorder=7)
            ax.text(left + 16, half + 6, "20 µm", ha="center", va="bottom", fontsize=TEXT_PT, color=INK)
        if w == len(laws) - 1:
            stamp = ax.text(0.97, 0.97, "", transform=ax.transAxes, ha="right", va="top", fontsize=TEXT_PT, color=INK, zorder=7,
                            bbox=dict(facecolor="white", edgecolor="none", alpha=LEGEND_ALPHA, pad=1.5))
        dots.append(dot)
    curve = place(0.52, 0.40, 4.93, 1.36)
    for w, law in enumerate(laws):
        curve.plot(times_ms, gap[w], color=LAW_COLOURS[law], lw=1.3, zorder=3 + w)
    curve.set_xlim(0, times_ms[last])
    curve.set_ylim(0, 60)
    curve.set_xlabel("Time (ms)", labelpad=1)
    curve.set_ylabel("Distance between the piece\nand the cluster (µm)", labelpad=3)
    cursor = curve.axvline(0, color=INK, lw=0.8, zorder=8)
    fig.legend(handles=[Line2D([], [], color=MAIN, marker="o", ms=3.5, lw=0, label="Cluster"),
                        Line2D([], [], color=PIECE, marker="o", ms=3.5, lw=0, label=f"Piece of {counts[eight]} particles")],
               loc="upper left", bbox_to_anchor=(5.74 / WIDTH_IN, 1.86 / HEIGHT_IN), frameon=False, fontsize=TEXT_PT, handlelength=1.3, labelspacing=0.3,
               borderaxespad=0.0)
    fig.text(5.78 / WIDTH_IN, 1.42 / HEIGHT_IN, f"The same pull of {record['settings']['detach']['force_pN']:.0f} pN on\nevery particle of the piece,\n"
             "towards the right. Drag laws\nonly: no contact, no adhesion,\nno sound. The view moves\nwith the cluster.", ha="left", va="top",
             fontsize=TEXT_PT, color=INK, linespacing=1.35)

    def show(n):
        for w, dot in enumerate(dots):
            dot.set_offsets(turned + np.where(piece[:, None], gap[w, n], 0.0) * np.array([1.0, 0.0]))
        stamp.set_text(f"t = {times_ms[n]:.0f} ms")
        cursor.set_xdata([times_ms[n], times_ms[n]])

    writer = FFMpegWriter(fps=FRAMES_PER_SECOND, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "16"])
    path = out_dir / "problem2_detach.mp4"
    with writer.saving(fig, str(path), dpi=DPI):
        for n in list(range(0, last + 1, DETACH_EVERY)) + [last] * HOLD_FRAMES:
            show(n)
            writer.grab_frame()
    show(still)                                       # 另存的那一张取中途的一刻：这时几格的差别最清楚
    fig.savefig(path.with_suffix(".png"), dpi=600)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    print("saved", path)
    numbers["movie"] = dict(start=k, piece_particles=int(counts[eight]), still_ms=float(times_ms[still]), last_ms=float(times_ms[last]),
                            gap_um_at_still={law: float(gap[w, still]) for w, law in enumerate(laws)},
                            time_ms_to_open_30_um={law: (float(times_ms[np.argmax(gap[w] >= 30.0)]) if (gap[w] >= 30.0).any() else None)
                                                   for w, law in enumerate(laws)})
    (out_dir / "PROBLEM2.json").write_text(json.dumps(numbers, indent=1) + "\n")
    print("saved", out_dir / "PROBLEM2.json")


def loosened(folder):
    """一轮“弄松一步”（planner/cycle.py）：每一次（起点 × 组）结束时的三项，和每一组是哪一类弄松。"""
    c, record = np.load(folder / "CYCLED.npz"), json.loads((folder / "PLANS.json").read_text())
    last = np.maximum(np.isfinite(c["frame_touching"]).sum(axis=-1) - 1, 0)                 # 每一次的最后一张画面（没算完的都是 NaN）
    end = lambda name: np.take_along_axis(c[name], last[..., None], axis=-1)[..., 0]
    part = c["group_loosen_part_s"] if "group_loosen_part_s" in c.files else np.zeros(len(c["groups"]))
    hold = c["group_hold_part_s"] if "group_hold_part_s" in c.files else np.zeros(len(c["groups"]))
    both = c["group_hold_strength"] if "group_hold_strength" in c.files else np.zeros(len(c["groups"]))
    kinds = []
    for g in range(len(c["groups"])):
        if KINDS[c["step_kind"][g, 0]] != "loosen":
            kinds.append("trap_only")
        elif not (c["group_product"][g] or c["group_dipole_factor"][g]):
            kinds.append("silent")
        else:
            kinds.append(("crest" if c["group_product"][g] else "node") + ("_hold" if part[g] else "_both" if both[g] else ""))
    moved, lost, share = end("frame_moved_um"), c["frame_touching"][..., 0] - end("frame_touching"), end("frame_camera_share")
    passed = c["done"] & (moved < MOVED_MAX_UM) & (lost >= LOOSER) & (share >= WHOLE)
    words = [dict(kind=kinds[g], product=float(c["group_product"][g]), dipole_factor=float(c["group_dipole_factor"][g]),
                  strength=float(c["group_loosen_strength"][g]), plates=PLATES[c["group_plates"][g]],
                  loosen_ms=float(part[g] * 1e3), trap_ms=float(hold[g] * 1e3), trap_strength_at_once=float(both[g])) for g in range(len(c["groups"]))]
    return dict(c=c, record=record, kinds=np.array(kinds), words=words, done=c["done"], moved=moved, lost=lost, share=share, passed=passed)


def three(data_dir, node_root, hold_root, both_root, out_dir, start=1, law="contact_rpyb"):
    data_dir, out_dir, start = Path(data_dir), Path(out_dir), int(start)
    style.use_arial()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    rounds = {name: {law_: loosened(Path(root) / law_) for law_ in LOOSEN_LAWS if (Path(root) / law_ / "CYCLED.npz").exists()}
              for name, root in (("node", node_root), ("hold", hold_root), ("both", both_root))}
    laws = [name for name in LOOSEN_DRAWN if any(name in tables for tables in rounds.values())]

    fig, axes = plt.subplots(2, 3, figsize=(style.PAGE_WIDTH_IN, 4.9))
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.115, top=0.885, wspace=0.34, hspace=0.40)
    numbers = dict(criteria=dict(centre_moved_below_um=MOVED_MAX_UM, neighbours_lost_at_least=LOOSER, camera_share_at_least=WHOLE), laws={})
    for (letter, families, title), ax in zip((("a", ("crest",), "Crest on the cluster"), ("b", ("node",), "Zero point on the cluster"),
                                             ("c", ("crest_hold",), "Crest and point trap\nin turns"),
                                             ("d", ("crest_both",), "Crest and point trap\nat once"),
                                             ("e", ("node_hold", "node_both"), "Zero point with the point trap")), axes.flat):
        ax.axvspan(MOVED_FLOOR_UM * 0.7, MOVED_MAX_UM, ymin=0, ymax=1, color=PASS_BAND, zorder=0, lw=0)
        ax.axhspan(-10, LOOSER, color="white", zorder=0.5, lw=0)
        ax.axhline(0, color=GREY, lw=0.5, zorder=1)
        stopped = runs = 0
        for tables in rounds.values():
            for w, name in enumerate(laws):
                if name not in tables:
                    continue
                t = tables[name]
                for family in families:
                    at = np.isin(t["kinds"], [family])
                    done = t["done"][:, at]
                    runs, stopped = runs + done.size, stopped + int((~done).sum())
                    for whole in (True, False):
                        pick = done & ((t["share"][:, at] >= WHOLE) == whole)
                        ax.plot(np.maximum(t["moved"][:, at][pick], MOVED_FLOOR_UM), t["lost"][:, at][pick], ls="", marker="^" if family == "node_both" else "o",
                                ms=3.2, mew=0.7, color=LAW_COLOURS[name], mfc=LAW_COLOURS[name] if whole else "none", alpha=0.85, zorder=3 + w)
        ax.set_xscale("log")
        ax.set_xlim(MOVED_FLOOR_UM * 0.7, 1500)
        ax.set_ylim(-1.6, 6.4)
        ax.set_yticks(range(-1, 6))
        ax.set_xticks([1, 10, 100, 1000])
        ax.set_xticklabels(["1", "10", "100", "1000"])
        ax.set_xlabel("Distance the centre moved (µm)")
        ax.set_ylabel("Touching neighbours lost per particle")
        ax.text(0.97, 0.97, f"{title}\n{runs} runs, {stopped} stopped early", transform=ax.transAxes, ha="right", va="top", fontsize=6, linespacing=1.3)
        style.letter(ax, letter, dx=-0.14)
    ax = axes[1, 2]
    width = 0.8 / len(laws)
    for name in LOOSEN_LAWS:
        w = laws.index(name) if name in laws else None
        numbers["laws"][name] = {}
        for k, family in enumerate(FAMILIES):
            best = None
            for label, tables in rounds.items():
                if name not in tables or not (tables[name]["kinds"] == family).any():
                    continue
                t = tables[name]
                rows = [dict(t["words"][g], group=str(t["c"]["groups"][g]), tone_kHz=[float(v) / 1e3 for v in t["c"]["step_tone_Hz"][:, g, 0]],
                             finished=int(t["done"][:, g].sum()), passed=int(t["passed"][:, g].sum()),
                             start=[int(v) for v in t["c"]["from_case"]], centre_moved_um=[float(v) for v in t["moved"][:, g]],
                             neighbours_lost=[float(v) for v in t["lost"][:, g]], camera_share=[float(v) for v in t["share"][:, g]])
                        for g in np.flatnonzero(t["kinds"] == family)]
                best = max(rows, key=lambda row: (row["passed"], row["finished"]))   # 通过的起点最多的那一种；一样多时取算完的多的
                numbers["laws"][name][family] = dict(settings=rows, best_group=best["group"], best_passed=best["passed"], starts=len(best["start"]))
            if best is not None and w is not None:
                ax.bar(k - 0.4 + width * (w + 0.5), best["passed"], width * 0.9, color=LAW_COLOURS[name], zorder=3)
                ax.plot([k - 0.4 + width * (w + 0.5)], [0.08], ls="", marker="_", ms=5, mew=1.2, color=LAW_COLOURS[name], zorder=4)
        for label, tables in rounds.items():                                  # 对照（不出声、整步只出声阱）和图上没画的算法也记下来
            if name in tables:
                t = tables[name]
                for kind in ("silent", "trap_only"):
                    for g in np.flatnonzero(t["kinds"] == kind):
                        numbers["laws"][name][f"{kind}_{label}"] = dict(group=str(t["c"]["groups"][g]), finished=int(t["done"][:, g].sum()),
                                                                         centre_moved_um=[float(v) for v in t["moved"][:, g]],
                                                                         neighbours_lost=[float(v) for v in t["lost"][:, g]])
    ax.set_xticks(range(len(FAMILIES)))
    ax.set_xticklabels([FAMILY_WORDS[family] for family in FAMILIES], fontsize=5.5)
    ax.set_ylim(0, 6.3)
    ax.set_yticks(range(7))
    ax.set_ylabel("Starts meeting all three criteria,\nbest setting of each kind (of 6)")
    style.letter(ax, "f", dx=-0.14)
    fig.legend(handles=[Line2D([], [], color=LAW_COLOURS[name], lw=0, marker="o", ms=3.6, label=LAW_WORDS[name].replace("\n", " ")) for name in laws]
               + [Line2D([], [], color=INK, lw=0, marker="o", ms=3.6, mfc="none", mew=0.7, label="No longer one cluster in the camera view"),
                  Line2D([], [], color=INK, lw=0, marker="^", ms=3.6, label="Panel e: trap at once (circles: in turns)"),
                  plt.Rectangle((0, 0), 1, 1, color=PASS_BAND, label=f"Pass: moved < {MOVED_MAX_UM:.0f} µm and lost ≥ {LOOSER:.0f} neighbour")],
               loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=3, columnspacing=1.6, handletextpad=0.5, labelspacing=0.3)
    style.save(fig, out_dir, "fig_problem3")
    plt.close(fig)

    numbers["movie"] = loosen_movie(data_dir, {label: (Path(root) / law, rounds[label][law])
                                               for label, root in (("node", node_root), ("hold", hold_root), ("both", both_root))},
                                    start, law, out_dir / "problem3_loosen.mp4")
    (out_dir / "PROBLEM3.json").write_text(json.dumps(numbers, indent=1) + "\n")
    print("saved", out_dir / "PROBLEM3.json")


def loosen_movie(data_dir, tables, case, law, path):
    """同一个起点、同一种阻力算法，LOOSEN_TILES 的几种弄松各一格。tables：{哪一轮: (文件夹, loosened 给的各项)}。返回图上用到的数。"""
    tiles = []
    for label, product, factor, strength, part_s, at_once in LOOSEN_TILES:
        folder, t = tables[label]
        c = t["c"]
        fits = np.flatnonzero(np.isclose(c["group_product"], product) & np.isclose(c["group_dipole_factor"], factor) & np.isclose(c["group_loosen_strength"], strength)
                              & np.array([np.isclose(one["loosen_ms"], part_s * 1e3) and np.isclose(one["trap_strength_at_once"], at_once) for one in t["words"]]))
        g = int(fits[np.argmin(c["group_hold_part_s"][fits])]) if part_s else int(fits[0])   # 同样的弄松时长有几种交替时取一轮最短的
        tiles.append((folder, t, g))
    plans = np.load(tiles[0][0] / "PLANS.npz")
    run = Run(data_dir / "runs" / f"run_{plans['seed'][case]:06d}")
    discs = helmet.load_discs(HERE / run.cfg["helmet"]["file"])
    first_frame = int(plans["step"][case]) * run.frames_per_step
    _, inside, bubbles = pairs.main_members(run.folder, int(plans["step"][case]), plans["main_id"][case])
    _, outline_along, outline_across = next(o for o in run.outlines(first_frame) if o[0] == plans["main_id"][case])
    centre, radii_um = plans["centre_m"][case, [1, 0]] * 1e6, run.radii_m * 1e6
    weights = bubbles[inside] / bubbles[inside].sum()
    moved = []
    for folder, t, g in tiles:
        one = folder / "executions" / f"case_{case:03d}_{t['c']['groups'][g]}"
        outcome = np.load(one / "outcome.npz")
        moved.append((outcome["dense_positions_m"].astype(float), outcome["dense_times_s"] * 1e3, np.load(one / "measured.npz")))
    times_ms = max((m[1] for m in moved), key=len)
    # 画面按后几格定大小：第一格（整步都出波峰的弄松）的团会被甩出很远，照它定的话别的格里团就小得看不清了
    half = 1.25 * max(np.percentile(np.abs(m[0][:, inside][:, :, [1, 0]] * 1e6 - centre), 99.5) for m in moved[1:]) + 2 * radii_um.max()
    close = np.linspace(-half, half, 81)
    pair_count = len(plans["pair_axis"])

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=DPI)
    place = lambda x, y, w, h: fig.add_axes([x / WIDTH_IN, y / HEIGHT_IN, w / WIDTH_IN, h / HEIGHT_IN])
    tile, pitch = 1.72, 1.76
    shows, shown, curves = [], [], []
    for a, ((folder, t, g), (positions_m, own_ms, measured)) in enumerate(zip(tiles, moved)):
        c, words = t["c"], t["words"][g]
        ax = place(0.06 + a * pitch, HEIGHT_IN - 0.04 - tile, tile, tile)
        on = np.flatnonzero(measured["step_amplitude_Pa_eq"][0] > 0)
        field = pair_figures.pressure_map(discs, on, float(measured["step_tone_Hz"][0]), measured["step_amplitude_Pa_eq"][0], measured["step_timing_rad"][0],
                                          centre[0] + close, centre[1] + close, plans["centre_m"][case, 2]) / 1e3
        ax.imshow(field, cmap=FIELD_MAP, vmin=0, vmax=PRESSURE_TOP_KPA, interpolation="bilinear", zorder=0,
                  extent=(centre[0] - half, centre[0] + half, centre[1] + half, centre[1] - half))
        if words["loosen_ms"] or words["trap_strength_at_once"]:           # 配了点形声阱的那几格：画出它的零点（两条零线的交点）
            axis = plans["pair_axis"][(int(c["group_pair"][g]) + int(plans["turn"][case])) % pair_count]
            reach = 4 * half * np.array([-1, 1])
            ax.plot(centre[0] + reach * axis[0], centre[1] - reach * axis[1], color=INK, lw=0.5, zorder=2)
            ax.plot(centre[0] + reach * axis[1], centre[1] + reach * axis[0], color=INK, lw=0.5, zorder=2)
        ax.plot(outline_along, outline_across, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=4)
        name = ("Crest" if words["kind"].startswith("crest") else "Zero point") + f", {measured['step_tone_Hz'][0] / 1e3:.0f} kHz"
        name += (f",\n{words['loosen_ms']:.0f} ms, then {words['trap_ms']:.0f} ms\npoint trap" if words["loosen_ms"] else
                 f",\nstrength {words['strength']:g}, with\npoint trap at {words['trap_strength_at_once']:g}" if words["trap_strength_at_once"]
                 else ",\nwhole step")
        legend_box(ax, [Line2D([], [], color=TILE_HUES[a], lw=1.6, label=name)])
        dot = EllipseCollection(2 * radii_um, 2 * radii_um, 0.0, units="xy", offsets=np.zeros((len(radii_um), 2)), offset_transform=ax.transData,
                                facecolors=np.where(inside, MAIN, GREY), edgecolors="white", linewidths=0.25, zorder=6)
        ax.add_collection(dot)
        ax.set_xlim(centre[0] - half, centre[0] + half)
        ax.set_ylim(centre[1] + half, centre[1] - half)
        framed(ax)
        if a == len(tiles) - 1:
            stamp = ax.text(0.97, 0.97, "", transform=ax.transAxes, ha="right", va="top", fontsize=TEXT_PT, color=INK, zorder=7,
                            bbox=dict(facecolor="white", edgecolor="none", alpha=LEGEND_ALPHA, pad=1.5))
        shows.append((dot, positions_m))
        middle = np.einsum("p,tpk->tk", weights, positions_m[:, inside]) * 1e6
        curves.append((own_ms, np.linalg.norm(middle[:, :2] - middle[0, :2], axis=1),
                       np.array([trap_figures.packing(x * 1e6, radii_um, inside, bubbles)[0] for x in positions_m])))
        shown.append(dict(words, round=folder.parent.name, group=str(c["groups"][g]), tone_kHz=float(measured["step_tone_Hz"][0]) / 1e3, finished=bool(t["done"][case, g]),
                          centre_moved_um=float(t["moved"][case, g]), neighbours_lost=float(t["lost"][case, g]), camera_share=float(t["share"][case, g]),
                          particles_centre_moved_um_at_end=float(curves[-1][1][-1]), touching_at_start_and_end=[float(curves[-1][2][0]), float(curves[-1][2][-1])]))
    bar = next(length for length in (20, 50, 100, 200, 500) if length > 0.3 * half)
    below = (HEIGHT_IN - 0.04 - tile - 0.10) / HEIGHT_IN
    fig.add_artist(Line2D([0.06 / WIDTH_IN, (0.06 + bar * tile / (2 * half)) / WIDTH_IN], [below, below], transform=fig.transFigure, color=INK,
                          lw=1.4, solid_capstyle="butt"))
    fig.text((0.06 + bar * tile / (2 * half) + 0.06) / WIDTH_IN, below, f"{bar} µm", ha="left", va="center", fontsize=TEXT_PT, color=INK)

    cursors = []
    for column, name in enumerate(("Distance the cluster centre moved (µm)", "Touching neighbours per particle")):
        ax = place(0.52 + column * 2.92, 0.40, 2.30, 1.36)
        if column == 0:
            ax.axhline(MOVED_MAX_UM, color=GREY, lw=0.6, ls=(0, (3, 2)), zorder=1)
        for a, curve in enumerate(curves):
            ax.plot(curve[0], np.maximum(curve[1], MOVED_FLOOR_UM) if column == 0 else curve[2], color=TILE_HUES[a], lw=1.3, zorder=3 + a)
        if column == 0:
            ax.set_yscale("log")
            ax.set_ylim(MOVED_FLOOR_UM, 1000)
            ax.set_yticks([1, 10, 100, 1000])
            ax.set_yticklabels(["1", "10", "100", "1000"])
        cursors.append(ax.axvline(0, color=INK, lw=0.8, zorder=8))
        ax.set_xlim(times_ms[0], times_ms[-1])
        ax.set_xlabel("Time (ms)", labelpad=1)
        ax.set_ylabel(name, labelpad=3)
    fig.legend(handles=[Line2D([], [], color=MAIN, marker="o", ms=3.5, lw=0, label="Main cluster"),
                        Line2D([], [], color=INK, lw=0.7, ls=(0, (3, 2)), label="Start outline"),
                        Line2D([], [], color=INK, lw=0.5, label="Trap zero lines"),
                        Line2D([], [], color=GREY, lw=0.6, ls=(0, (3, 2)), label=f"{MOVED_MAX_UM:.0f} µm")],
               loc="upper left", bbox_to_anchor=(6.08 / WIDTH_IN, 1.90 / HEIGHT_IN), fontsize=TEXT_PT, handlelength=1.3, labelspacing=0.3, borderaxespad=0.0)
    fig.text(6.08 / WIDTH_IN, 1.14 / HEIGHT_IN, "Maps: loosening sound.\nDrag law:\n" + LAW_TILE[law], ha="left", va="top", fontsize=5.5, color=INK,
             linespacing=1.25)
    bar_ax = place(6.08, 0.50, 1.00, 0.09)
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, PRESSURE_TOP_KPA), cmap=FIELD_MAP), cax=bar_ax, orientation="horizontal",
                 ticks=[0, 6, 12], extend="max").set_label("Pressure amplitude (kPa)", labelpad=2)
    bar_ax.tick_params(length=2)

    def show(frame):
        for dot, positions_m in shows:
            dot.set_offsets(positions_m[min(frame, len(positions_m) - 1)][:, [1, 0]] * 1e6)
        stamp.set_text(f"t = {times_ms[frame]:.0f} ms")
        for cursor in cursors:
            cursor.set_xdata([times_ms[frame], times_ms[frame]])

    writer = FFMpegWriter(fps=FRAMES_PER_SECOND, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "16"])
    with writer.saving(fig, str(path), dpi=DPI):
        for frame in list(range(len(times_ms))) + [len(times_ms) - 1] * HOLD_FRAMES:
            show(frame)
            writer.grab_frame()
    fig.savefig(path.with_suffix(".png"), dpi=600)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    print("saved", path)
    return dict(start=int(plans["from_case"][case]), seed=int(plans["seed"][case]), step=int(plans["step"][case]), law=law, view_half_um=float(half), tiles=shown)


if __name__ == "__main__":
    dict(one=one, two=two, three=three)[sys.argv[1]](*sys.argv[2:])
