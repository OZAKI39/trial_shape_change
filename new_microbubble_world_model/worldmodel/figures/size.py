"""“团的大小”测试和大团的计时：图、动画和数。

起点由 planner/size.py 造（单独一个大团，2000–16000 个泡），算是 planner/cycle.py 原样算的（configs/size_cycle.json：
只用声阱压的对照，和两种“弄松 → 压”），计时是 planner/size.py timing 量的。

用法（在本工程根目录，用仿真器的环境，PYTHONPATH 同造样本时一样）：
    python -m worldmodel.figures.size test STARTS_DIR TEST_DIRS TIMING_DIR EARLIER_DIR OUT_DIR [no]
    python -m worldmodel.figures.size groups GROUPS_JSON FORCES_DIR OUT_DIR [no]      # 一组放几个泡的对比，见本说明最后
STARTS_DIR：planner/size.py 写的起点文件夹；TEST_DIRS：planner/cycle.py 的结果，几个文件夹用逗号隔开（各组要一样）；
TIMING_DIR：计时结果（里面的 *.json 都读）；EARLIER_DIR：以前“整团阻力”下重算的那一轮（data/20261213_cycle_body），
只取它不弄松的对照当背景；写 no = 不做动画。
写出 OUT_DIR/fig_size.png/.pdf、size_trap.mp4、size_loosen_36.mp4、size_loosen_48.mp4（及同名 .png/.pdf：最后一张画面）、SIZE_TEST.json。

几个量（前三个的定义同 figures/cycle.py）：
    直径       起点时从上往下看的直径（2√5 × 水平位置的标准差，两个方向平均）
    长宽比     沿垂直方向的大小 ÷ 沿头一对连线的大小，再除以起点时的值；线形声阱把团往零线上压，这个数该大于 1
    一眼看得出  长宽比到 1.5 倍以上，量的那一刻相机看团又没散
    挨着几个    每个粒子平均碰着几个别的粒子（松紧）
    压实以后的变化  头一个线形声阱里，压了 COMPACT_AFTER_STEPS 步以后（这时刚长出来的松团已经压实）到这个声阱结束，
               长宽比又变成了几倍。以前那一轮的起点本来就是压实的，同样这么量，两边可以直接比
    漂了多远    团的中心离起点时的位置多远。声阱一直对着起点时的位置；线形声阱不拦着团沿零线走

fig_size：
    a   只用声阱压，团是松的（刚长出来）：横 = 起点时的直径，纵 = 头一个线形声阱结束时的长宽比。一个起点一个点：蓝圆 = 圆球，
        橙方 = 扁团，灰圈 = 以前那一轮的起点（压实的）。虚线 = “一眼看得出”的标准
    b   只用声阱压，团压实以后：横 = 压实那一刻的直径，纵 = 压实以后的变化。记号同 a；空心 = 这个声阱结束时团已经漂出
        DRIFTED_UM 微米以上
    c   先弄松再压：横 = 起点时的直径，纵 = 头一个线形声阱结束时的长宽比，一个点 = 一次计算（两种弄松各一种颜色）。
        实心 = 量的那一刻相机看是一个团，空心 = 散着（这时量到的只是最大那一块）。没算完的没有点，个数在 SIZE_TEST.json 里
    d   一个仿真小步用多久：横 = 粒子数，纵 = 毫秒（都是对数）。灰 = 每个小步重新分解，绿 = 旧分解 + 迭代修正；点上的数 = 快了几倍。
        只画两种做法都量了的起点
size_trap.mp4：四格 = 四种泡数的圆球各一个（种子 0），只用声阱压；每格按自己走过的范围放大。size_loosen_XX.mp4：同样四个起点，
先弄松再压，两种弄松（“音调 × 直径”= XX）各一段。

groups：一组放几个泡（GROUPS_JSON = configs/size_forces.json 里列的几批：同样的泡，只有分组不同；第一批当参照）。FORCES_DIR：
planner/size.py forces 写的声力核对结果。写出 OUT_DIR/fig_size_groups.png/.pdf、size_groups.mp4、SIZE_GROUPS.json。
    a   同一个团（GROUP_SHOWN 那个起点）、只用声阱压，长宽比随时间怎么变，画到头一个线形声阱结束，每批一条线；竖线 = 线形声阱打开的时刻
    b   只用声阱压，头一个线形声阱结束时的长宽比：横 = 参照那批，纵 = 别的批，一个点 = 一个起点；斜线 = 两批一样。
        实心 = 这一批里团最薄的方向排得下 5 层以上的粒子，空心 = 不到 5 层
    c   先弄松再压，同样的横纵轴和记号，一个点 = 一次计算（两批里量的那一刻相机看都是一个团的才画）
    d   声力核对：横 = 音调（只开一对喇叭、波谷压在团上的那几次），纵 = 声力对团的两个方向的力矩（Σ 粒子离中心的距离 × 力，
        沿喇叭连线和垂直于它各一个）合起来和“每个泡单独算”差多少（moment_error：0 = 一样，1 = 差得和力矩本身一样大），
        每批一条线（中位数）加各个团的点
size_groups.mp4：同一个起点、只用声阱压，每批一格。
"""

import json
import sys
from pathlib import Path

import imageio_ffmpeg
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

from . import cycle as cycle_figures
from . import style
from .pairs import GREY

SHAPE_LOOKS = dict(ball=("#0072B2", "o", "Ball"), flat=("#E69F00", "s", "Flat (width ≈ 2 × thickness)"))
LOOSENING_COLOURS = ("#CC79A7", "#009E73")     # 两种弄松
SOLVER_LOOKS = dict(full=(GREY, "Refactorised every substep"), reuse=("#009E73", "Kept factorisation + correction"))
MOVIE_SIZES = ("ball_2000", "ball_4000", "ball_7000", "ball_10000")     # 动画的四格
COMPACT_AFTER_STEPS = 4                                                   # 线形声阱压了这么多步以后算“已经压实”
DRIFTED_UM = 100.0                                                        # 线形声阱结束时团的中心漂出这么远，图 b 里画成空心
EACH = ("line", "line_whole", "creep", "creep_whole", "touching_compact", "diameter_compact", "thrown_um", "done", "have", "touching_after_line",
        "moved_after_line_um", "moved_after_point_um", "moved_at_end_um", "seconds")


def measured(test_dir):
    """一个结果文件夹里每一次计算（起点 × 组）的几个数，和 (表, PLANS.json)。

    line、line_whole：头一个线形声阱结束时的长宽比、那一刻相机看是不是一个团（cycle.outcomes）；creep、creep_whole：压实以后的
    变化、压实那一刻和这个声阱结束时相机看是不是都是一个团；touching_compact、diameter_compact：压实那一刻每个粒子挨着几个、直径；
    touching_after_line：头一个线形声阱结束时每个粒子挨着几个；thrown_um：头一步（弄松的那一步）结束时团的中心离起点多远；
    moved_after_line_um、moved_after_point_um、moved_at_end_um：头一个线形声阱、点形声阱、全部结束时团的中心离起点多远；
    seconds：这一次仿真用了多久。
    """
    table, record = cycle_figures.read(test_dir), json.loads((Path(test_dir) / "PLANS.json").read_text())
    made = cycle_figures.outcomes(table)
    cases, groups = table["done"].shape
    out = {name: np.full((cases, groups), np.nan) for name in ("creep", "touching_compact", "diameter_compact", "thrown_um", "touching_after_line",
                                                               "moved_after_line_um", "moved_after_point_um", "moved_at_end_um", "seconds")}
    out.update(line=made["line"], line_whole=made["line_whole"], done=table["done"], have=table["have"], creep_whole=np.zeros((cases, groups), bool))
    for g, phases in enumerate(table["phases"]):
        line_begin, line_end = next((a, b) for kind, a, b in phases if kind == "line")
        compact = line_begin + COMPACT_AFTER_STEPS * table["per_step"]
        out["creep"][:, g] = table["ratio"][:, g, line_end] / table["ratio"][:, g, compact]
        out["touching_compact"][:, g] = table["frame_touching"][:, g, compact]
        out["diameter_compact"][:, g] = table["frame_diameter_um"][:, g, compact]
        out["touching_after_line"][:, g] = table["frame_touching"][:, g, line_end]
        out["thrown_um"][:, g] = table["frame_moved_um"][:, g, table["per_step"]]
        out["moved_after_line_um"][:, g] = table["frame_moved_um"][:, g, line_end]
        out["moved_after_point_um"][:, g] = table["frame_moved_um"][:, g, next(b for kind, _, b in phases if kind == "point")]
        out["moved_at_end_um"][:, g] = table["frame_moved_um"][:, g, phases[-1][2]]
        out["creep_whole"][:, g] = (table["frame_camera_share"][:, g, [compact, line_end]] >= cycle_figures.WHOLE).all(axis=1) & table["done"][:, g]
        for case in range(cases):
            path = Path(test_dir) / "executions" / f"case_{case:03d}_{record['groups'][g]}" / "measured.npz"
            if path.is_file():
                out["seconds"][case, g] = float(np.load(path)["seconds"])
    return out, table, record


def gathered(starts_dir, test_dirs):
    """几个结果文件夹接在一起。返回 (每个起点的 dict 清单, 每一次计算的几个数（起点 × 组）, 各组的“音调 × 直径”,
    [(文件夹, 表, PLANS.json, 这个文件夹的头一个起点在清单里排第几), ...])。"""
    plans = np.load(Path(starts_dir) / "PLANS.npz")
    sizes = json.loads((Path(starts_dir) / "PLANS.json").read_text())["sizes"]
    rows, parts, sources = [], [], []
    for test_dir in test_dirs:
        numbers, table, record = measured(test_dir)
        sources.append((Path(test_dir), table, record, len(rows)))
        parts.append(numbers)
        for case, seed in enumerate(table["seed"]):
            source = int(np.flatnonzero(plans["seed"] == seed)[0])
            shape, bubbles = sizes[plans["size"][source]].split("_")
            rows.append(dict(run=int(seed), size=sizes[plans["size"][source]], shape=shape, bubbles=int(bubbles), particles=int(plans["particles"][source]),
                             diameter_um=float(table["diameter_at_start_um"][case]), width_um=float(plans["width_um"][source]),
                             length_um=float(plans["length_um"][source]), thickness_um=float(plans["thickness_um"][source]),
                             touching_at_start=float(table["touching_at_start"][case]), first_pair=int(plans["turn"][source])))
    return rows, {name: np.concatenate([part[name] for part in parts]) for name in EACH}, sources[0][1]["group_product"], sources


def figure(rows, each, products, earlier, timings, out_dir):
    """earlier：以前那一轮不弄松的对照，dict：diameter、line（量的时候没散的那些起点）和 diameter_compact、creep、drifted（同样）。"""
    fig, axes = plt.subplots(2, 2, figsize=(style.PAGE_WIDTH_IN, 5.0))
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.085, top=0.965, wspace=0.22, hspace=0.30)
    diameter = np.array([row["diameter_um"] for row in rows])
    shapes = np.array([row["shape"] for row in rows])
    control = int(np.flatnonzero(products == 0)[0])
    loosened = [int(g) for g in np.flatnonzero(products > 0)]
    shape_handles = [Line2D([], [], color=colour, marker=marker, ms=3.6, mec="white", mew=0.4, lw=0, label=label) for colour, marker, label in SHAPE_LOOKS.values()]
    earlier_handle = Line2D([], [], marker="o", ms=3.2, mfc="none", mec=GREY, mew=0.7, lw=0, label="Earlier starts (compact)")

    def trap_only(ax, x, y, whole, stayed, old_x, old_y, note, more=()):
        ax.plot(old_x, old_y, "o", ms=3.2, mfc="none", mec=GREY, mew=0.7, zorder=2)
        for shape, (colour, marker, _) in SHAPE_LOOKS.items():
            for filled in (True, False):
                chosen = (shapes == shape) & whole & (stayed == filled)
                ax.plot(x[chosen], y[chosen], marker, ms=3.6, color=colour, mfc=colour if filled else "none", mec="white" if filled else colour,
                        mew=0.4 if filled else 0.7, lw=0, zorder=3)
        ax.legend(handles=shape_handles + [earlier_handle] + list(more), loc="upper left", handletextpad=0.2, borderaxespad=0.2, labelspacing=0.25)
        ax.text(0.98, 0.97, note, transform=ax.transAxes, ha="right", va="top", fontsize=7)

    trap_only(axes[0, 0], diameter, each["line"][:, control], each["line_whole"][:, control], np.ones(len(rows), bool), earlier["diameter"], earlier["line"],
              f"Trap only. New starts are loose:\n{np.nanmin([row['touching_at_start'] for row in rows]):.1f}–{np.nanmax([row['touching_at_start'] for row in rows]):.1f} touching neighbours")
    axes[0, 0].set_xlabel("Diameter at the start (µm)")
    axes[0, 0].set_ylabel("Length-to-width ratio after the line trap")
    pressed = each["touching_compact"][each["creep_whole"][:, control], control]
    trap_only(axes[0, 1], each["diameter_compact"][:, control], each["creep"][:, control], each["creep_whole"][:, control],
              each["moved_after_line_um"][:, control] < DRIFTED_UM, earlier["diameter_compact"], earlier["creep"],
              f"Trap only, once pressed compact:\n{pressed.min():.1f}–{pressed.max():.1f} touching neighbours",
              [Line2D([], [], marker="o", ms=3.2, mfc="none", mec="k", mew=0.7, lw=0, label=f"Drifted more than {DRIFTED_UM:g} µm")])
    axes[0, 1].set_xlabel(f"Diameter after {COMPACT_AFTER_STEPS} steps of the line trap (µm)")
    axes[0, 1].set_ylabel(f"Ratio change, last {10 - COMPACT_AFTER_STEPS} steps of the line trap")

    ax = axes[1, 0]
    for g, colour in zip(loosened, LOOSENING_COLOURS):
        for shape, (_, marker, _) in SHAPE_LOOKS.items():
            of_shape = (shapes == shape) & each["done"][:, g]
            for whole in (True, False):
                chosen = of_shape & (each["line_whole"][:, g] == whole) & np.isfinite(each["line"][:, g])
                ax.plot(diameter[chosen], each["line"][chosen, g], marker, ms=3.6, color=colour, mfc=colour if whole else "none",
                        mec="white" if whole else colour, mew=0.4 if whole else 0.7, lw=0, zorder=3)
    ax.legend(handles=[Line2D([], [], color=colour, marker="o", ms=3.6, mec="white", mew=0.4, lw=0, label=f"Loosened first, {products[g]:g} MHz·µm")
                       for g, colour in zip(loosened, LOOSENING_COLOURS)]
              + [Line2D([], [], marker="o", ms=3.2, mfc="none", mec="k", mew=0.7, lw=0, label="Not one cluster when measured")],
              loc="upper right", handletextpad=0.2, borderaxespad=0.2, labelspacing=0.25)
    ax.set_xlabel("Diameter at the start (µm)")
    ax.set_ylabel("Length-to-width ratio after the line trap")
    # a、b 两格（只用声阱压）用同一个纵轴范围，c（弄松过的，散得开）自己一个
    for group, letters, values in ((axes.flat[:2], "ab", [each["line"][:, control], each["creep"][:, control], earlier["line"], earlier["creep"]]),
                                   (axes.flat[2:3], "c", [each["line"][:, loosened]])):
        top = 1.12 * max(cycle_figures.OBVIOUS, *(np.nanmax(v) for v in values))
        bottom = min(0.9, min(np.nanmin(v) for v in values) - 0.04 * (top - 1))
        for ax, letter in zip(group, letters):
            ax.axhline(cycle_figures.OBVIOUS, color="k", lw=0.5, ls=(0, (3, 2)), zorder=1)
            ax.axhline(1, color=GREY, lw=0.5, zorder=1)
            ax.set_xlim(30, 1.06 * diameter.max())
            ax.set_ylim(bottom, top)
            style.letter(ax, letter, dx=-0.13)

    ax = axes[1, 1]
    paired = {row["particles"] for row in timings.get("one_thread", []) if row["variant"] == "reuse"}   # 两种做法都量了的那些起点
    curves = {variant: np.array(sorted((row["particles"], row["step_ms"]["forces"] + row["step_ms"]["contact"])
                                       for row in timings.get("one_thread", []) if row["variant"] == variant and row["particles"] in paired))
              for variant in SOLVER_LOOKS}
    for variant, (colour, _) in SOLVER_LOOKS.items():
        if len(curves[variant]):
            ax.plot(*curves[variant].T, color=colour, lw=1.1, marker="o", ms=3.2, mec="white", mew=0.4, zorder=3)
    if len(curves["full"]) and len(curves["full"]) == len(curves["reuse"]):
        for (particles, full), (_, reuse) in zip(curves["full"], curves["reuse"]):
            ax.annotate(f"×{full / reuse:.2f}", (particles, reuse), xytext=(0, -9), textcoords="offset points", ha="center", fontsize=7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.margins(x=0.08, y=0.14)
    if len(curves["full"]):
        ax.set_xticks(curves["full"][:, 0], [f"{count:g}" for count in curves["full"][:, 0]])
        ax.set_yticks([10, 20, 50, 100, 200], ["10", "20", "50", "100", "200"])
        ax.minorticks_off()
    ax.set_xlabel("Particles (groups of 16 bubbles)")
    ax.set_ylabel("Time per substep (ms)")
    ax.legend(handles=[Line2D([], [], color=colour, lw=1.1, marker="o", ms=3.2, mec="white", mew=0.4, label=label) for colour, label in SOLVER_LOOKS.values()],
              loc="upper left", handletextpad=0.4, borderaxespad=0.2, labelspacing=0.25)
    style.letter(ax, "d", dx=-0.13)
    style.save(fig, out_dir, "fig_size")
    plt.close(fig)


def rank(x, y):
    """秩相关（一个量跟着另一个量一起变大还是变小；+1 = 总是一起变大，0 = 没有关系）和它的 p 值、点数。"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    result = spearmanr(x, y)
    return dict(starts=int(len(x)), rank_correlation=float(result.statistic), p_value=float(result.pvalue))


def main(starts_dir, test_dirs, timing_dir, earlier_dir, out_dir, movies="yes"):
    starts_dir, out_dir = Path(starts_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    style.use_arial()
    rows, each, products, sources = gathered(starts_dir, test_dirs.split(","))
    names = [f"g{g:04d}" for g in range(len(products))]
    control = int(np.flatnonzero(products == 0)[0])
    diameter = np.array([row["diameter_um"] for row in rows])
    shapes = np.array([row["shape"] for row in rows])

    # 以前那一轮（整团阻力）不弄松的对照：算完、量的那一刻相机看是一个团的那些起点
    old, old_table, _ = measured(earlier_dir)
    old_control = int(np.flatnonzero(old_table["group_product"] == 0)[0])
    kept, kept_creep = old["line_whole"][:, old_control], old["creep_whole"][:, old_control]
    earlier = dict(diameter=old_table["diameter_at_start_um"][kept], line=old["line"][kept, old_control],
                   touching=old_table["touching_at_start"][kept], diameter_compact=old["diameter_compact"][kept_creep, old_control],
                   creep=old["creep"][kept_creep, old_control], touching_compact=old["touching_compact"][kept_creep, old_control],
                   moved_after_line_um=old["moved_after_line_um"][kept, old_control], moved_at_end_um=old["moved_at_end_um"][kept, old_control])

    timings = {path.stem: json.loads(path.read_text())["rows"] for path in sorted(Path(timing_dir).glob("*.json"))}
    figure(rows, each, products, earlier, timings, out_dir)

    for case, row in enumerate(rows):
        row["runs"] = {names[g]: dict(
            loosening_product=float(products[g]), computed=bool(each["have"][case, g]), finished=bool(each["done"][case, g]),
            seconds=float(each["seconds"][case, g]), ratio_after_line=float(each["line"][case, g]), one_cluster_after_line=bool(each["line_whole"][case, g]),
            touching_after_line=float(each["touching_after_line"][case, g]), ratio_change_once_compact=float(each["creep"][case, g]),
            one_cluster_while_compact=bool(each["creep_whole"][case, g]), touching_when_compact=float(each["touching_compact"][case, g]),
            diameter_when_compact_um=float(each["diameter_compact"][case, g]), moved_in_first_step_um=float(each["thrown_um"][case, g]),
            moved_after_line_um=float(each["moved_after_line_um"][case, g]), moved_after_point_um=float(each["moved_after_point_um"][case, g]),
            moved_at_end_um=float(each["moved_at_end_um"][case, g])) for g in range(len(names))}
    by_size = {}
    for size in dict.fromkeys(row["size"] for row in rows):
        chosen = np.array([row["size"] == size for row in rows])
        by_size[size] = dict(
            starts=int(chosen.sum()), particles=[row["particles"] for row, yes in zip(rows, chosen) if yes],
            diameter_um=cycle_figures.quartiles(diameter[chosen]),
            thickness_um=cycle_figures.quartiles([row["thickness_um"] for row, yes in zip(rows, chosen) if yes]),
            touching_at_start=cycle_figures.quartiles([row["touching_at_start"] for row, yes in zip(rows, chosen) if yes]),
            **{names[g]: dict(finished=int(each["done"][chosen, g].sum()),
                              one_cluster_after_line=int(each["line_whole"][chosen, g].sum()),
                              ratio_after_line=sorted(float(v) for v in each["line"][chosen & each["line_whole"][:, g], g]),
                              obvious_after_line=int(((each["line"][:, g] >= cycle_figures.OBVIOUS) & each["line_whole"][:, g] & chosen).sum()),
                              ratio_change_once_compact=sorted(float(v) for v in each["creep"][chosen & each["creep_whole"][:, g], g]),
                              touching_when_compact=sorted(float(v) for v in each["touching_compact"][chosen & each["creep_whole"][:, g], g]),
                              moved_in_first_step_um=sorted(float(v) for v in each["thrown_um"][chosen & each["done"][:, g], g]),
                              moved_after_line_um=sorted(float(v) for v in each["moved_after_line_um"][chosen & each["done"][:, g], g]),
                              moved_after_point_um=sorted(float(v) for v in each["moved_after_point_um"][chosen & each["done"][:, g], g]),
                              moved_at_end_um=sorted(float(v) for v in each["moved_at_end_um"][chosen & each["done"][:, g], g]),
                              minutes_per_run=sorted(float(v) / 60 for v in each["seconds"][chosen & each["done"][:, g], g])) for g in range(len(names))})
    loose, pressed = each["line_whole"][:, control], each["creep_whole"][:, control] & (each["moved_after_line_um"][:, control] < DRIFTED_UM)
    trend = dict(
        loose_ratio_after_line_vs_diameter={label: rank(diameter[loose & chosen], each["line"][loose & chosen, control])
                                            for label, chosen in (("all", np.ones(len(rows), bool)), *((shape, shapes == shape) for shape in SHAPE_LOOKS))},
        ratio_change_once_compact_vs_diameter={
            "new_starts": rank(each["diameter_compact"][pressed, control], each["creep"][pressed, control]),
            "new_and_earlier_starts": rank(np.concatenate([each["diameter_compact"][pressed, control], earlier["diameter_compact"]]),
                                           np.concatenate([each["creep"][pressed, control], earlier["creep"]]))},
        moved_after_line_vs_diameter=rank(diameter[each["done"][:, control]], each["moved_after_line_um"][each["done"][:, control], control]),
        loosened_ratio_after_line_vs_diameter={names[g]: rank(diameter[each["line_whole"][:, g]], each["line"][each["line_whole"][:, g], g])
                                               for g in np.flatnonzero(products > 0)})

    shown = {}
    if movies != "no":
        for name, g, note in (("size_trap", control, "Trap only, no loosening.\nSame commands in every\npanel."),
                              *((f"size_loosen_{products[g]:g}", int(g), f"One loosening step before\neach trap ({products[g]:g} MHz·µm).")
                                for g in np.flatnonzero(products > 0))):
            tiles = []
            for size in MOVIE_SIZES:
                case = next(k for k, row in enumerate(rows) if row["size"] == size and row["first_pair"] == rows[0]["first_pair"])
                folder, table, record, first = next(one for one in sources[::-1] if one[3] <= case)
                tiles.append((case - first, g, f"{rows[case]['bubbles']} bubbles,\n{rows[case]['diameter_um']:.0f} µm", f"{size}, first seed",
                              (folder, table, record)))
            if all(each["done"][next(k for k, row in enumerate(rows) if row["size"] == size and row["first_pair"] == rows[0]["first_pair"]), g]
                   for size in MOVIE_SIZES):
                shown[name] = cycle_figures.movie(starts_dir, sources[0][0], sources[0][1], sources[0][2], tiles, note, out_dir / f"{name}.mp4", False,
                                                  top_kPa=cycle_figures.STRONG_TOP_KPA)
    (out_dir / "SIZE_TEST.json").write_text(json.dumps(dict(
        groups={names[g]: float(products[g]) for g in range(len(names))}, obvious=cycle_figures.OBVIOUS, trends=trend, by_size=by_size, starts=rows,
        earlier_starts={key: np.asarray(value).tolist() for key, value in earlier.items()}, timing=timings, movies=shown), indent=1, ensure_ascii=False) + "\n")


def moment_error(row):
    """声力核对的一行（planner/size.py forces 的 rows 里的一个）：两个方向的力矩合起来和标准差多少 = 差的大小 ÷ 标准的大小。"""
    standard = np.array([row["squeeze_standard_pN_um"], row["stretch_standard_pN_um"]])
    return float(np.linalg.norm(standard * [row["squeeze_ratio"] - 1, row["stretch_ratio"] - 1]) / np.linalg.norm(standard))


GROUP_COLOURS = (GREY, "#0072B2", "#D55E00")   # 各批（一组几个泡）的颜色，第一批是参照
GROUP_SHOWN = 10000                             # 图 a 和动画用哪个起点（运行的编号）
LAYERS_ENOUGH = 5.0                             # 团最薄的方向至少排得下这么多层粒子，形状才算分得清


def groups(groups_json, forces_dir, out_dir, movies="yes"):
    settings, out_dir = json.loads(Path(groups_json).read_text()), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    style.use_arial()
    names = list(settings["batches"])
    batches = {}
    for name in names:
        starts_dir = Path(settings["batches"][name])
        rows, each, products, sources = gathered(starts_dir, [settings["tests"][name]])
        layers = []
        for row in rows:
            start = np.load(starts_dir / "runs" / f"run_{row['run']:06d}" / "start.npz")
            layers.append(row["thickness_um"] / (2e6 * np.median(start["radii_m"])))
            row.update(particle_diameter_um=float(2e6 * np.median(start["radii_m"])), layers_across_thickness=float(layers[-1]),
                       adhesion_force_pN=float(json.loads((starts_dir / "runs" / f"run_{row['run']:06d}" / "RUN.json").read_text())["start"]["adhesion_force_N"] * 1e12))
        batches[name] = dict(starts_dir=starts_dir, rows=rows, each=each, products=products, table=sources[0][1], record=sources[0][2],
                             test_dir=sources[0][0], runs=np.array([row["run"] for row in rows]), layers=np.array(layers))
    lead = batches[names[0]]
    control = int(np.flatnonzero(lead["products"] == 0)[0])
    loosened = [int(g) for g in np.flatnonzero(lead["products"] > 0)]
    checks = [json.loads(path.read_text()) for path in sorted(Path(forces_dir).glob("FORCES_*.json"))]

    fig, axes = plt.subplots(2, 2, figsize=(style.PAGE_WIDTH_IN, 5.0))
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.085, top=0.965, wspace=0.22, hspace=0.30)
    words = {name: f"{name} bubbles per particle" for name in names}

    ax = axes[0, 0]
    for name, colour in zip(names, GROUP_COLOURS):
        one, case = batches[name], int(np.flatnonzero(batches[name]["runs"] == GROUP_SHOWN)[0])
        line_begin, line_end = next((a, b) for kind, a, b in one["table"]["phases"][control] if kind == "line")
        ratio = one["table"]["ratio"][case, control, :line_end + 1]
        ax.plot(one["table"]["frame_s"][:line_end + 1], ratio, color=colour, lw=1.1, label=words[name], zorder=3)
    ax.axvline(lead["table"]["frame_s"][line_begin], color="k", lw=0.4, ls=(0, (1, 2)), zorder=1)
    ax.axhline(1, color=GREY, lw=0.5, zorder=1)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Length-to-width ratio")
    ax.legend(loc="upper left", bbox_to_anchor=(0.14, 1.0), handletextpad=0.4, borderaxespad=0.2, labelspacing=0.25)
    ax.text(0.98, 0.04, f"Same cluster ({lead['rows'][int(np.flatnonzero(lead['runs'] == GROUP_SHOWN)[0])]['bubbles']} bubbles),\nline trap on from the dotted line", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7)
    style.letter(ax, "a", dx=-0.13)

    agreement = {}
    for ax, letter, columns, label in ((axes[0, 1], "b", [control], "trap only"), (axes[1, 0], "c", loosened, "loosened first")):
        top, bottom = cycle_figures.OBVIOUS, 0.9
        for name, colour in zip(names[1:], GROUP_COLOURS[1:]):
            one = batches[name]
            pairs = [(int(np.flatnonzero(lead["runs"] == run)[0]), k) for k, run in enumerate(one["runs"]) if run in lead["runs"]]
            a, b = np.array(pairs).T
            x, y = lead["each"]["line"][a][:, columns], one["each"]["line"][b][:, columns]
            both = lead["each"]["line_whole"][a][:, columns] & one["each"]["line_whole"][b][:, columns]
            enough = np.repeat((one["layers"][b] >= LAYERS_ENOUGH)[:, None], len(columns), axis=1)
            for filled in (True, False):
                chosen = both & (enough == filled)
                ax.plot(x[chosen], y[chosen], "o", ms=3.6, color=colour, mfc=colour if filled else "none", mec="white" if filled else colour,
                        mew=0.4 if filled else 0.7, lw=0, zorder=3)
            top = max(top, np.nanmax(x[both]), np.nanmax(y[both]))
            bottom = min(bottom, min(np.nanmin(x[both]), np.nanmin(y[both])) - 0.04 * (top - 1))
            agreement[f"{label}, {name} vs {names[0]}"] = dict(
                pairs=int(both.sum()), **{key: value for key, value in rank(x[both], y[both]).items() if key != "starts"},
                ratio_of_ratios=cycle_figures.quartiles(y[both] / x[both]), ratio_10_90=[float(v) for v in np.percentile(y[both] / x[both], (10, 90))],
                with_enough_layers=dict(pairs=int((both & enough).sum()), ratio_of_ratios=cycle_figures.quartiles((y / x)[both & enough])),
                one_cluster_in_reference=int(lead["each"]["line_whole"][a][:, columns].sum()), one_cluster_in_this_batch=int(one["each"]["line_whole"][b][:, columns].sum()),
                obvious_in_reference=int(((x >= cycle_figures.OBVIOUS) & lead["each"]["line_whole"][a][:, columns]).sum()),
                obvious_in_this_batch=int(((y >= cycle_figures.OBVIOUS) & one["each"]["line_whole"][b][:, columns]).sum()), runs_compared=int(both.size))
        ax.plot([bottom, 1.08 * top], [bottom, 1.08 * top], color="k", lw=0.5, zorder=1)
        ax.set_xlim(bottom, 1.08 * top)
        ax.set_ylim(bottom, 1.08 * top)
        ax.set_xlabel(f"Ratio after the line trap, {names[0]} per particle")
        ax.set_ylabel("Ratio after the line trap, larger particles")
        if letter == "b":
            ax.legend(handles=[Line2D([], [], color=colour, marker="o", ms=3.6, mec="white", mew=0.4, lw=0, label=words[name]) for name, colour in zip(names[1:], GROUP_COLOURS[1:])]
                      + [Line2D([], [], marker="o", ms=3.2, mfc="none", mec="k", mew=0.7, lw=0, label=f"Fewer than {LAYERS_ENOUGH:g} particle layers thick")],
                      loc="upper left", handletextpad=0.2, borderaxespad=0.2, labelspacing=0.25)
        ax.text(0.98, 0.04, label[0].upper() + label[1:], transform=ax.transAxes, ha="right", va="bottom", fontsize=7)
        style.letter(ax, letter, dx=-0.13)

    ax = axes[1, 1]
    swept = sorted({row["tone_Hz"] for check in checks for row in check["rows"] if row["sound"].startswith("pair_")})
    for name, colour in zip(names, GROUP_COLOURS):
        values = np.array([[next(moment_error(row) for row in check["rows"] if row["batch"] == name and row["sound"].startswith("pair_") and row["tone_Hz"] == tone)
                            for tone in swept] for check in checks])
        for line in values:
            ax.plot(np.array(swept) / 1e6, line, "o", ms=2.6, color=colour, mec="none", alpha=0.55, zorder=2)
        ax.plot(np.array(swept) / 1e6, np.median(values, axis=0), color=colour, lw=1.1, label=words[name], zorder=3)
    ax.set_yscale("log")
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel("Relative difference in force moments")
    ax.legend(loc="upper right", handletextpad=0.4, borderaxespad=0.2, labelspacing=0.25)
    ax.text(0.98, 0.04, "Against every bubble computed on its own.\nOne pair on, trough on the cluster", transform=ax.transAxes, ha="right", va="bottom", fontsize=7)
    style.letter(ax, "d", dx=-0.13)
    style.save(fig, out_dir, "fig_size_groups")
    plt.close(fig)

    by_size = {}
    for name in names:
        one = batches[name]
        for size in dict.fromkeys(row["size"] for row in one["rows"]):
            chosen = np.array([row["size"] == size for row in one["rows"]])
            by_size.setdefault(size, {})[name] = dict(
                starts=int(chosen.sum()), particles=cycle_figures.quartiles([row["particles"] for row, yes in zip(one["rows"], chosen) if yes]),
                particle_diameter_um=cycle_figures.quartiles([row["particle_diameter_um"] for row, yes in zip(one["rows"], chosen) if yes]),
                layers_across_thickness=cycle_figures.quartiles(one["layers"][chosen]),
                adhesion_force_pN=cycle_figures.quartiles([row["adhesion_force_pN"] for row, yes in zip(one["rows"], chosen) if yes]),
                touching_at_start=cycle_figures.quartiles([row["touching_at_start"] for row, yes in zip(one["rows"], chosen) if yes]),
                **{f"g{g:04d}": dict(finished=int(one["each"]["done"][chosen, g].sum()), one_cluster_after_line=int(one["each"]["line_whole"][chosen, g].sum()),
                                     ratio_after_line=sorted(float(v) for v in one["each"]["line"][chosen & one["each"]["line_whole"][:, g], g]),
                                     ratio_change_once_compact=sorted(float(v) for v in one["each"]["creep"][chosen & one["each"]["creep_whole"][:, g], g]),
                                     moved_after_line_um=sorted(float(v) for v in one["each"]["moved_after_line_um"][chosen & one["each"]["done"][:, g], g]),
                                     moved_in_first_step_um=sorted(float(v) for v in one["each"]["thrown_um"][chosen & one["each"]["done"][:, g], g]),
                                     minutes_per_run=sorted(float(v) / 60 for v in one["each"]["seconds"][chosen & one["each"]["done"][:, g], g]))
                   for g in range(len(lead["products"]))})
    shown = None
    if movies != "no":
        tiles = [(int(np.flatnonzero(batches[name]["runs"] == GROUP_SHOWN)[0]), control, f"{name} bubbles\nper particle", "same start in every batch",
                  (batches[name]["test_dir"], batches[name]["table"], batches[name]["record"], batches[name]["starts_dir"])) for name in names]
        shown = cycle_figures.movie(lead["starts_dir"], lead["test_dir"], lead["table"], lead["record"], tiles,
                                    "Same bubbles and commands.\nOnly the number of\nbubbles per particle\ndiffers.", out_dir / "size_groups.mp4", True,
                                    top_kPa=cycle_figures.STRONG_TOP_KPA)
    (out_dir / "SIZE_GROUPS.json").write_text(json.dumps(dict(
        batches=names, groups={f"g{g:04d}": float(product) for g, product in enumerate(lead["products"])}, layers_enough=LAYERS_ENOUGH,
        agreement_of_ratio_after_line=agreement,
        trap_only_trend_with_diameter={name: dict(
            ratio_after_line=rank(np.array([row["diameter_um"] for row in one["rows"]])[one["each"]["line_whole"][:, control]],
                                  one["each"]["line"][one["each"]["line_whole"][:, control], control]),
            ratio_change_once_compact=rank(   # 同 SIZE_TEST.json：线形声阱结束时漂出 DRIFTED_UM 以上的不算
                one["each"]["diameter_compact"][one["each"]["creep_whole"][:, control] & (one["each"]["moved_after_line_um"][:, control] < DRIFTED_UM), control],
                one["each"]["creep"][one["each"]["creep_whole"][:, control] & (one["each"]["moved_after_line_um"][:, control] < DRIFTED_UM), control]),
            moved_after_line=rank(np.array([row["diameter_um"] for row in one["rows"]])[one["each"]["done"][:, control]],
                                  one["each"]["moved_after_line_um"][one["each"]["done"][:, control], control])) for name, one in batches.items()},
        by_size=by_size,
        force_moment_error=[dict(run=check["run"], bubbles=check["bubbles"], diameter_um=check["diameter_um"], thickness_um=check["thickness_um"],
                                 **{name: {row["sound"]: moment_error(row) for row in check["rows"] if row["batch"] == name} for name in names}) for check in checks],
        force_checks=checks, movie=shown), indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    dict(test=main, groups=groups)[sys.argv[1]](*sys.argv[2:])
