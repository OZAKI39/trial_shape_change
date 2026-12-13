"""“声阱的形状”测试的图和动画（英文）：先线形声阱、再点形声阱、再线形声阱，团原样（紧）和摊开（松）各走一遍。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境）：
    python -m worldmodel.figures.trap DATA_DIR TRAP_DIR OUT_DIR [MOVIES]
TRAP_DIR：planner/trap.py plan 出题、run 算完、planner/pairs.py measure 量过的文件夹。MOVIES：不写 = 图和动画都做；no = 只画图、算数。
写出：
    TRAP_TEST.json       图上用到的全部数
    fig_trap_shape       a：团顺着声阱那条线的长短 ÷ 往线上压的方向上的宽窄（长宽比），除以它起点时的值（1 = 和起点一样）随时间；
                         b：每个粒子挨着几个邻居（团有多紧）随时间。
                         四种起点（中等的团原样、摊开；大的团原样、摊开）各一条线 = 这一种的各次的中位数，色带 = 上下四分位；
                         底色分三段：线形、点形、线形
    trap_<名字>.mp4       动画（另存最后一刻的 .png、.pdf）：同一个起点，从左到右是第一个方向的原样、摊开，第二个方向的原样、摊开。
                         上 = 粒子在声压幅值的底色上怎么动（底色随声阱换）；下 = 长宽比 ÷ 起点时的长宽比、每个粒子挨着几个邻居随时间。
                         medium、large = 这一档大小的起点里，摊开的那两次走完时的长宽比最接近这一档中位数的那个起点；
                         loose_start = 原样时每个粒子挨着的邻居最少的那个起点（自己就松的团）
量法：
    长短、宽窄   主要的团（起点那一刻在它里面的那些粒子）的位置在这两个方向上的标准差（按每个粒子代表几个泡加权；pairs.measure 的 spread_um2）
    挨着         两个粒子表面相隔不到 TOUCH_GAP_UM 算挨着。每个粒子挨着几个 = 团里各粒子的平均
    最大的一块   挨着的粒子连成一块；最大的一块里的泡占全团的几成（1 = 整团连在一起）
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
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from ..datagen import helmet
from ..planner import pairs
from ..planner.trap import TRAPS
from . import pairs as pair_figures
from . import style
from .architecture import FRAME, INK, MAIN
from .hold_modes import DPI, FRAMES_PER_SECOND, HEIGHT_IN, HOLD_FRAMES, WIDTH_IN, spread_of
from .objective import FIELD_MAP
from .pairs import GREY, LEGEND_ALPHA, PRESSURE_TOP_KPA, TEXT_PT
from .runs import Run

HERE = Path(__file__).resolve().parents[2]
TOUCH_GAP_UM = 0.5                 # 两个粒子表面相隔不到这么多算挨着（粘力的作用范围是 0.2 微米）
DIAMETER = 2 * np.sqrt(5)          # 均匀的球：直径 = 一个方向上位置的标准差 × 2√5
TRAP_WORDS = ("Line trap", "Point trap")
ARM_WORDS = ("as is", "spread")
SIZE_COLOURS = {"medium": MAIN, "large": "#1F4E79"}       # 中等的团、大的团
ARM_LINES = ((0, (3, 1.6)), "-")                          # 原样用虚线，摊开用实线
BAND = "#F1F1F1"                                          # 点形声阱那一段的底色
MOVIE_EVERY = 5                    # 动画每隔几个存下来的时刻画一张（一张 = 20.4 毫秒）
TILE_COLOURS = ("#8E2B2B", MAIN)   # 动画下面的曲线：原样、摊开
TILE_LINES = ("-", (0, (3, 1.6)))  # 动画下面的曲线：第一个方向、第二个方向


def packing(positions_um, radii_um, inside, bubbles):
    """这一刻主要的团有多紧、连成几块。positions_um：全部粒子 × 3。返回 (每个粒子平均挨着几个, 最大的一块里的泡占全团的几成,
    团外面有几个粒子挨上了团)。"""
    gap = np.linalg.norm(positions_um[:, None] - positions_um[None], axis=-1) - radii_um[:, None] - radii_um[None]
    touch = gap < TOUCH_GAP_UM
    np.fill_diagonal(touch, False)
    within = touch[np.ix_(inside, inside)]
    label = connected_components(csr_matrix(within), directed=False)[1]
    in_piece = np.bincount(label, weights=bubbles[inside])
    return within.sum(axis=1).mean(), in_piece.max() / in_piece.sum(), int(touch[np.ix_(~inside, inside)].any(axis=1).sum())


def read(data_dir, trap_dir, plans, record, trapped, measured):
    """每个起点 × 组的各项数（没算到的时刻是 NaN）。返回 dict：
        done（起点 × 组）            30 步算完没有
        across, along（… × 存下来的时刻）   往线上压的方向上的宽窄、顺着线的方向上的长短（微米，标准差）
        aspect（… × 存下来的时刻）    长短 ÷ 宽窄
        touching, largest, joined（… × 步）   每一步开始那一刻（最后一个 = 走完）：每个粒子挨着几个、最大的一块占几成、外面挨上来几个粒子
        dense_touching（… × 存下来的时刻）   每个存下来的时刻每个粒子挨着几个（动画用；只算 dense 里给的那些起点）
        wish_across, wish_along（… × 步）   这一步开始那一刻，声力想让团的宽窄、长短这一步变多少（%）
        drift（… × 步）              团的中心离起点时的中心多远（微米）
    """
    groups, moments = record["groups"], trapped["moments"]
    axes = plans["pair_axis"][plans["group_pair"]]                   # 组 × 2：这一组那一对喇叭的连线方向（横、沿）= 往线上压的方向
    lines = np.column_stack([-axes[:, 1], axes[:, 0]])               # 声阱那条线的方向
    spread = measured["spread_um2"]                                  # 起点 × 组 × 存下来的时刻 × 2 × 2
    across = np.sqrt(np.einsum("gc,sgtcd,gd->sgt", axes, spread, axes))
    along = np.sqrt(np.einsum("gc,sgtcd,gd->sgt", lines, spread, lines))
    step_s = float(np.diff(trapped["times_s"])[0])
    shape = spread.shape[:2] + (len(moments),)
    touching, largest, joined = np.full(shape, np.nan), np.full(shape, np.nan), np.full(shape, np.nan)
    for case in range(shape[0]):
        folder = data_dir / "runs" / f"run_{plans['seed'][case]:06d}"
        _, inside, bubbles = pairs.main_members(folder, int(plans["step"][case]), plans["main_id"][case])
        radii_um = np.load(folder / "start.npz")["radii_m"] * 1e6
        for g, group in enumerate(groups):
            moved = np.load(trap_dir / "executions" / f"case_{case:03d}_{group}" / "outcome.npz")["dense_positions_m"]
            for n, moment in enumerate(moments[moments < len(moved)]):
                touching[case, g, n], largest[case, g, n], joined[case, g, n] = packing(moved[moment].astype(float) * 1e6, radii_um, inside, bubbles)
    centre = measured["centre_um"]
    return dict(done=measured["done"], across=across, along=along, aspect=along / across, touching=touching, largest=largest, joined=joined,
                wish_across=100 * step_s * trapped["rate_along"], wish_along=100 * step_s * trapped["rate_across"],
                drift=np.linalg.norm(centre[:, :, moments] - centre[:, :, :1], axis=-1))


def arms(plans, record):
    """四种起点：[(名字, 大小那一档的名字, 0 原样 / 1 摊开, 起点 × 组里哪些属于这一种), ...]。"""
    out = []
    for name in record["settings"]["starts"]["sizes"]:
        of_size = plans["size"] == record["sizes"].index(name)
        for arm, word in enumerate(ARM_WORDS):
            factor = record["settings"]["starts"]["spread"][name][arm]
            label = f"{name.capitalize()} clusters, {word}" + (f" ×{factor:g}" if arm else "")
            out.append((label, name, arm, of_size[:, None] & (plans["group_spread"] == arm)[None]))
    return out


def numbers(plans, record, trapped, measured, r):
    """写进 TRAP_TEST.json 的数。"""
    moments, steps = trapped["moments"], trapped["step_trap"]
    ends = np.flatnonzero(np.append(np.diff(steps) != 0, True)) + 1                    # 每一段结束是第几步结束
    grown = lambda v, a, b: 100 * np.log(v[..., moments[b]] / v[..., moments[a]])      # 从第 a 步开始到第 b 步开始变了多少（%）
    rows = {}
    for label, _, _, where in arms(plans, record):
        ok = where & r["done"]
        row = dict(runs=int(where.sum()), finished=int(ok.sum()), diameter_at_start_um=spread_of(plans["width_um"][where]),
                   width_at_start_um=spread_of(DIAMETER * r["across"][..., 0][ok]), length_at_start_um=spread_of(DIAMETER * r["along"][..., 0][ok]),
                   aspect_at_start=spread_of(r["aspect"][..., 0][ok]), touching_neighbours_at_start=spread_of(r["touching"][..., 0][ok]),
                   largest_piece_share_at_start=spread_of(r["largest"][..., 0][ok]),
                   first_step=dict(force_wants_width_percent=spread_of(r["wish_across"][..., 0][ok]),
                                   width_change_percent=spread_of(grown(r["across"], 0, 1)[ok]),
                                   width_change_over_force_wants=spread_of((grown(r["across"], 0, 1) / r["wish_across"][..., 0])[ok]),
                                   force_wants_length_percent=spread_of(r["wish_along"][..., 0][ok]),
                                   length_change_percent=spread_of(grown(r["along"], 0, 1)[ok])))
        begin = 0
        for p, end in enumerate(ends):
            row[f"phase_{p + 1}_{TRAPS[steps[begin]]}"] = dict(
                steps=[int(begin + 1), int(end)],
                width_change_in_this_phase_percent=spread_of(grown(r["across"], begin, end)[ok]),
                length_change_in_this_phase_percent=spread_of(grown(r["along"], begin, end)[ok]),
                width_change_since_start_percent=spread_of(grown(r["across"], 0, end)[ok]),
                length_change_since_start_percent=spread_of(grown(r["along"], 0, end)[ok]),
                width_at_end_um=spread_of(DIAMETER * r["across"][..., moments[end]][ok]),
                length_at_end_um=spread_of(DIAMETER * r["along"][..., moments[end]][ok]),
                aspect_at_end=spread_of(r["aspect"][..., moments[end]][ok]),
                aspect_over_start_at_end=spread_of((r["aspect"][..., moments[end]] / r["aspect"][..., 0])[ok]),
                aspect_change_in_this_phase_percent=spread_of(grown(r["aspect"], begin, end)[ok]),
                touching_neighbours_at_end=spread_of(r["touching"][..., end][ok]),
                largest_piece_share_at_end=spread_of(r["largest"][..., end][ok]),
                runs_with_largest_piece_below_0p9=int((r["largest"][..., end][ok] < 0.9).sum()),
                runs_with_outside_particles_joined=int((r["joined"][..., end][ok] > 0).sum()),
                centre_moved_um=spread_of(r["drift"][..., end][ok]))
            begin = end
        row["camera_pieces_at_end"] = {str(int(v)): int(n) for v, n in zip(*np.unique(measured["pieces"][ok], return_counts=True))}
        row["camera_length_width_at_start_um"] = [spread_of(measured["camera_before"][..., k][ok]) for k in (3, 4)]
        row["camera_length_width_at_end_um"] = [spread_of(measured["camera_after"][..., k][ok & (measured["pieces"] > 0)]) for k in (3, 4)]
        rows[label] = row
    per_run = []
    for case in range(len(plans["row"])):
        for g, group in enumerate(record["groups"]):
            per_run.append(dict(start=int(plans["from_case"][case]), seed=int(plans["seed"][case]), step=int(plans["step"][case]),
                                size=record["sizes"][plans["size"][case]], group=group, spread_factor=float(plans["spread_factor"][case, g]),
                                finished=bool(r["done"][case, g]), diameter_at_start_um=float(plans["width_um"][case, g]),
                                width_um_at_start_and_phase_ends=[float(DIAMETER * r["across"][case, g, moments[n]]) for n in np.append(0, ends)],
                                length_um_at_start_and_phase_ends=[float(DIAMETER * r["along"][case, g, moments[n]]) for n in np.append(0, ends)],
                                aspect_at_start_and_phase_ends=[float(r["aspect"][case, g, moments[n]]) for n in np.append(0, ends)],
                                touching_at_start_and_phase_ends=[float(r["touching"][case, g, n]) for n in np.append(0, ends)],
                                largest_piece_at_phase_ends=[float(r["largest"][case, g, n]) for n in ends],
                                camera_pieces_at_end=int(measured["pieces"][case, g])))
    return dict(settings=record["settings"], tone_MHz=float(trapped["tone_Hz"]) / 1e6, step_s=float(np.diff(trapped["times_s"])[0]),
                phases=[TRAPS[steps[end - 1]] for end in ends], phase_end_steps=[int(end) for end in ends],
                stem_peak_kPa={name: spread_of(trapped["stem_peak_Pa"][..., kind] / 1e3) for kind, name in enumerate(TRAPS)},
                pressure_at_start_centre_kPa={name: spread_of(trapped["centre_Pa"][..., kind] / 1e3) for kind, name in enumerate(TRAPS)},
                arms=rows, per_run=per_run,
                use="width = 往线上压的方向（那一对喇叭的连线方向）上的大小，length = 顺着声阱那条线的方向上的大小（位置的标准差，按泡数加权）；"
                    "aspect = length ÷ width；变了多少都是 100 × ln（后 ÷ 前）。带 _um 的 width、length = 标准差 × 2√5（当成均匀的球时就是它的直径）；"
                    "diameter_at_start_um = 两个横向一起算的同一种直径。"
                    f"touching = 团里每个粒子平均挨着几个（表面相隔不到 {TOUCH_GAP_UM} 微米）；largest_piece = 挨着的粒子连成的最大的一块里的泡占全团的几成；"
                    "outside_particles_joined = 起点时不在团里的粒子挨上了团。force_wants = 这一步开始那一刻只算力（声力 ÷ 水的阻力），不管接触和粘力。"
                    "camera_* = 相机画面里量的（摊开的团起点时在相机里不一定是一个团，只作参考）。每个 spread 给的是个数、中位数、上下四分位。")


def phase_bands(ax, trapped, words=True):
    """按声阱分段的底色（点形那一段是浅灰），上沿写每一段是哪种声阱。"""
    steps, times = trapped["step_trap"], trapped["times_s"]
    edges = np.concatenate([[0], np.flatnonzero(np.diff(steps) != 0) + 1, [len(steps)]])
    for begin, end in zip(edges[:-1], edges[1:]):
        if steps[begin] == 1:
            ax.axvspan(times[begin], times[end], color=BAND, lw=0, zorder=0)
        if words:
            ax.text((times[begin] + times[end]) / 2, 1.02, TRAP_WORDS[steps[begin]], transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=TEXT_PT, color=INK)


def figure_shape(plans, record, trapped, measured, r, out_dir):
    """a：长宽比 ÷ 起点时的长宽比随时间；b：每个粒子挨着几个邻居随时间。四种起点各一条中位数的线和上下四分位的色带。"""
    fig, (left, right) = plt.subplots(1, 2, figsize=(style.PAGE_WIDTH_IN, 2.75))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.15, top=0.80, wspace=0.24)
    times, moments = measured["times_s"], trapped["moments"]
    for label, name, arm, where in arms(plans, record):
        ok, look = where & r["done"], dict(color=SIZE_COLOURS[name], ls=ARM_LINES[arm], lw=1.3)
        for ax, x, values in ((left, times, r["aspect"][ok] / r["aspect"][ok][:, :1]), (right, times[moments], r["touching"][ok])):
            low, mid, high = np.percentile(values, [25, 50, 75], axis=0)
            ax.fill_between(x, low, high, color=SIZE_COLOURS[name], alpha=0.16, lw=0, zorder=2)
            ax.plot(x, mid, zorder=3, label=label, **look)
    left.axhline(1, color=GREY, lw=0.5, zorder=1)
    for ax, name in ((left, "Length ÷ width, relative to the start"), (right, "Touching neighbours per group of 16 bubbles")):
        phase_bands(ax, trapped)
        ax.set_xlim(times[0], times[-1])
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(name)
    fig.legend(*left.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.53, 1.0), ncol=4, fontsize=TEXT_PT, handlelength=2.4,
               columnspacing=1.6, handletextpad=0.5)
    for ax, letter in ((left, "a"), (right, "b")):
        fig.text(ax.get_position().x0 - 0.055, 0.86, letter, fontsize=8, fontweight="bold", ha="left", va="bottom", color=INK)
    style.save(fig, out_dir, "fig_trap_shape")
    plt.close(fig)


def typical(plans, record, trapped, r, name):
    """动画用哪个起点：这一档大小的起点里，摊开的那几次走完时长宽比的中位数最接近这一档全部摊开的次的中位数的那个。"""
    of_size, spread = plans["size"] == record["sizes"].index(name), plans["group_spread"] == 1
    final = np.where(r["done"], r["aspect"][..., trapped["moments"][-1]], np.nan)[:, spread]           # 起点 × 摊开的那几组
    own = np.nanmedian(final, axis=1)
    return int(np.where(of_size & np.isfinite(own), np.abs(own - np.nanmedian(final[of_size])), np.inf).argmin())


def movie(data_dir, trap_dir, plans, record, trapped, measured, r, case, discs, path):
    """一个起点的动画：两个方向 × 原样、摊开，一共四格。返回图上用到的数。"""
    run = Run(data_dir / "runs" / f"run_{plans['seed'][case]:06d}")
    first_frame = int(plans["step"][case]) * run.frames_per_step
    _, inside, bubbles = pairs.main_members(run.folder, int(plans["step"][case]), plans["main_id"][case])
    _, outline_along, outline_across = next(o for o in run.outlines(first_frame) if o[0] == plans["main_id"][case])
    centre = plans["centre_m"][case, [1, 0]] * 1e6                                           # （沿, 横），微米
    order = np.lexsort((plans["group_spread"], plans["group_pair"]))                         # 先按方向，再原样、摊开
    groups = [record["groups"][g] for g in order]
    moved = [np.load(trap_dir / "executions" / f"case_{case:03d}_{group}" / "outcome.npz") for group in groups]
    longest = max(moved, key=lambda m: len(m["dense_times_s"]))
    times_ms, steps = longest["dense_times_s"] * 1e3, trapped["step_trap"]
    step_of = np.minimum(np.searchsorted(trapped["moments"], np.arange(len(times_ms)), side="right") - 1, len(steps) - 1)   # 每个时刻在第几步里
    radii_um = run.radii_m * 1e6
    trail = np.concatenate([m["dense_positions_m"][:, inside][:, :, [1, 0]].reshape(-1, 2) * 1e6 for m in moved])
    half = 1.3 * (np.abs(trail - centre).max() + radii_um.max())                             # 四周留出空，图例少挡粒子
    # 每一格每个存下来的时刻每个粒子挨着几个
    dense_touching = [np.array([packing(x.astype(float) * 1e6, radii_um, inside, bubbles)[0] for x in m["dense_positions_m"]]) for m in moved]

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=DPI)
    place = lambda x, y, w, h: fig.add_axes([x / WIDTH_IN, y / HEIGHT_IN, w / WIDTH_IN, h / HEIGHT_IN])
    tile, pitch, close = 1.72, 1.76, np.linspace(-half, half, 81)
    dots, maps, crosses = [], [], []
    for a, (g, m) in enumerate(zip(order, moved)):
        ax = place(0.06 + a * pitch, HEIGHT_IN - 0.04 - tile, tile, tile)
        axis = plans["pair_axis"][plans["group_pair"][g]]
        fields = []
        for kind in range(len(TRAPS)):
            amplitude, timing_rad = trapped["amplitude_Pa_eq"][case, g, kind], trapped["timing_rad"][case, g, kind]
            fields.append(pair_figures.pressure_map(discs, np.flatnonzero(amplitude > 0), float(trapped["tone_Hz"]), amplitude, timing_rad,
                                                    centre[0] + close, centre[1] + close, plans["centre_m"][case, 2]) / 1e3)
        maps.append((ax.imshow(fields[0], cmap=FIELD_MAP, vmin=0, vmax=PRESSURE_TOP_KPA, interpolation="bilinear", zorder=0,
                               extent=(centre[0] - half, centre[0] + half, centre[1] + half, centre[1] - half)), fields))
        # 声压为零的线：线形声阱时只有垂直于这一对连线的那一条；点形声阱时再加上顺着连线的那一条，两条的交点就是声阱
        reach = 4 * half * np.array([-1, 1])
        ax.plot(centre[0] + reach * axis[0], centre[1] - reach * axis[1], color=INK, lw=0.5, zorder=2)
        crosses.append(ax.plot(centre[0] + reach * axis[1], centre[1] + reach * axis[0], color=INK, lw=0.5, zorder=2, visible=False)[0])
        if plans["group_spread"][g] == 0:
            ax.plot(outline_along, outline_across, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=4)
        keys = [[Line2D([], [], color=MAIN, marker="o", ms=3.5, lw=0, label="Main cluster"),
                 Line2D([], [], color=INK, lw=0.7, ls=(0, (3, 2)), label="Start outline")],
                [Line2D([], [], color=INK, lw=0.5, label="Zero-pressure line")]][min(a, 1)] if a < 2 else []
        factor = plans["spread_factor"][case, g]
        title = f"Pair {plans['group_pair'][g]}, " + ("as is" if factor == 1 else f"spread ×{factor:g}")
        options = dict(handles=keys, title=title, title_fontsize=TEXT_PT, alignment="left", loc="upper left", bbox_to_anchor=(0.03, 0.97),
                       fancybox=False, facecolor="white", edgecolor="none", borderpad=0.4, labelspacing=0.3, handletextpad=0.5, handlelength=1.3,
                       borderaxespad=0.0, fontsize=TEXT_PT)
        ax.add_artist(ax.legend(frameon=True, framealpha=LEGEND_ALPHA, **options))
        ax.legend(frameon=False, **options).set_zorder(7)
        dot = EllipseCollection(2 * radii_um, 2 * radii_um, 0.0, units="xy", offsets=np.zeros((len(radii_um), 2)), offset_transform=ax.transData,
                                facecolors=np.where(inside, MAIN, GREY), edgecolors="white", linewidths=0.25, zorder=6)
        ax.add_collection(dot)
        dots.append((dot, m["dense_positions_m"]))
        ax.set_xlim(centre[0] - half, centre[0] + half)
        ax.set_ylim(centre[1] + half, centre[1] - half)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(True)
            side.set_linewidth(FRAME)
            side.set_color(INK)
        if a == len(groups) - 1:   # 时刻和这一刻是哪种声阱写在最右一格的右上角
            stamp = ax.text(0.97, 0.97, "", transform=ax.transAxes, ha="right", va="top", fontsize=TEXT_PT, color=INK, zorder=7,
                            bbox=dict(facecolor="white", edgecolor="none", alpha=LEGEND_ALPHA, pad=1.5))
    # 比例尺画在第一格下面
    bar = next(length for length in (20, 50, 100, 200) if length > 0.3 * half)
    below = (HEIGHT_IN - 0.04 - tile - 0.10) / HEIGHT_IN
    fig.add_artist(Line2D([0.06 / WIDTH_IN, (0.06 + bar * tile / (2 * half)) / WIDTH_IN], [below, below], transform=fig.transFigure, color=INK,
                          lw=1.4, solid_capstyle="butt"))
    fig.text((0.06 + bar * tile / (2 * half) + 0.06) / WIDTH_IN, below, f"{bar} µm", ha="left", va="center", fontsize=TEXT_PT, color=INK)

    # 下面：长宽比 ÷ 起点时的长宽比、每个粒子挨着几个邻居随时间（每一格一条线）；右下：四条线各是哪一格、声压的色标
    cursors, looks = [], [dict(color=TILE_COLOURS[plans["group_spread"][g]], ls=TILE_LINES[a // 2], lw=1.3) for a, g in enumerate(order)]
    curves = ([r["aspect"][case, g] / r["aspect"][case, g, 0] for g in order], dense_touching)
    for column, name in enumerate(("Length ÷ width, relative to the start", "Touching neighbours per group")):
        ax = place(0.52 + column * 2.92, 0.40, 2.30, 1.36)
        phase_bands(ax, dict(step_trap=steps, times_s=trapped["times_s"] * 1e3))
        if column == 0:
            ax.axhline(1, color=GREY, lw=0.5, zorder=1)
        for a, m in enumerate(moved):
            reached = len(m["dense_times_s"])
            ax.plot(m["dense_times_s"] * 1e3, curves[column][a][:reached], zorder=3 + a, **looks[a])
        cursors.append(ax.axvline(0, color=INK, lw=0.8, zorder=8))
        ax.set_xlim(times_ms[0], times_ms[-1])
        ax.set_xlabel("Time (ms)", labelpad=1)
        ax.set_ylabel(name, labelpad=3)
    fig.legend(handles=[Line2D([], [], label=f"Pair {plans['group_pair'][g]}, " + ("as is" if plans["group_spread"][g] == 0 else "spread"), **look)
                        for g, look in zip(order, looks)],
               loc="upper left", bbox_to_anchor=(6.08 / WIDTH_IN, 1.86 / HEIGHT_IN), fontsize=TEXT_PT, handlelength=2.2, labelspacing=0.3, borderaxespad=0.0)
    bar_ax = place(6.08, 0.52, 1.00, 0.09)
    # 色标上端 = 一对喇叭的波峰处的声压；点形声阱两对都开，离声阱远的地方比这更高，画成最深的颜色（色标右端的尖角）
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, PRESSURE_TOP_KPA), cmap=FIELD_MAP), cax=bar_ax, orientation="horizontal",
                 ticks=[0, 6, 12], extend="max").set_label("Pressure amplitude (kPa)", labelpad=2)
    bar_ax.tick_params(length=2)

    def show(frame):
        kind = steps[step_of[frame]]
        for (dot, positions_m), (image, fields), cross in zip(dots, maps, crosses):
            dot.set_offsets(positions_m[min(frame, len(positions_m) - 1)][:, [1, 0]] * 1e6)
            image.set_data(fields[kind])
            cross.set_visible(kind == 1)
        stamp.set_text(f"{TRAP_WORDS[kind]}\nt = {times_ms[frame]:.0f} ms")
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
    ends = trapped["moments"][np.append(np.flatnonzero(np.diff(steps) != 0) + 1, len(steps))]
    return dict(start=int(plans["from_case"][case]), seed=int(plans["seed"][case]), step=int(plans["step"][case]), groups=groups,
                view_half_um=float(half), aspect_at_start_and_phase_ends=[[float(r["aspect"][case, g, n]) for n in np.append(0, ends)] for g in order],
                touching_at_start_and_end=[[float(t[0]), float(t[-1])] for t in dense_touching])


def main(data_dir, trap_dir, out_dir, movies="yes"):
    style.use_arial()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    data_dir, trap_dir, out_dir = Path(data_dir), Path(trap_dir), Path(out_dir)
    plans, record = np.load(trap_dir / "PLANS.npz"), json.loads((trap_dir / "PLANS.json").read_text())
    measured, trapped = np.load(trap_dir / "MEASURED.npz"), np.load(trap_dir / "TRAPPED.npz")
    cfg = json.loads(next(iter(sorted(data_dir.glob("runs/run_*/RUN.json")))).read_text())["config"]
    discs = helmet.load_discs(HERE / cfg["helmet"]["file"])
    out_dir.mkdir(parents=True, exist_ok=True)
    r = read(data_dir, trap_dir, plans, record, trapped, measured)
    summary = dict(numbers(plans, record, trapped, measured, r), trap_dir=str(trap_dir), movies=[])
    figure_shape(plans, record, trapped, measured, r, out_dir)
    chosen = [(name, typical(plans, record, trapped, r, name), f"{name} starts: final aspect of the spread runs closest to the median")
              for name in record["settings"]["starts"]["sizes"]]
    loosest = int(r["touching"][:, plans["group_spread"] == 0, 0].min(axis=1).argmin())
    chosen.append(("loose_start", loosest, "the start with the fewest touching neighbours as it is"))
    for name, case, rule in (chosen if movies == "yes" else ()):
        summary["movies"].append(dict(file=f"trap_{name}.mp4", chosen_among=rule,
                                      **movie(data_dir, trap_dir, plans, record, trapped, measured, r, case, discs, out_dir / f"trap_{name}.mp4")))
    (out_dir / "TRAP_TEST.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print("saved", out_dir / "TRAP_TEST.json")


if __name__ == "__main__":
    main(*sys.argv[1:5])
