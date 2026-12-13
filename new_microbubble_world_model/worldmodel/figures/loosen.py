"""“找弄松的旋钮”的图和动画（英文）：已有的数据里，什么样的旋钮把压实的团重新弄松、又不把它吹散。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境）：
    python -m worldmodel.figures.loosen DATA_DIR SEARCH_DIR OUT_DIR [MOVIES]
SEARCH_DIR：planner/loosen.py 的 measure、search 写了 LOOSEN.npz、LOOSEN.json、FOUND.json 的文件夹。MOVIES：不写 = 图和动画都做；no = 只画图。
写出：
    LOOSEN_FIGURES.json   图和动画上用到的数（搜索本身的数在 SEARCH_DIR/FOUND.json）
    fig_loosen_tone       a：压实的团、波峰压在团上的那些步里，“变松了又没散”的占百分之几随音调怎么变，每个直径档一条线；
                          b：同样的步按“音调 × 团的直径”排，“变松了又没散”和“散了”各占百分之几；灰色的一段 = 合适的一段；
                          c：在合适的一段里变松了又没散的团，变松之前、变松那一步之后、再下一步之后每个粒子挨着几个邻居，
                             按下一步的旋钮分三种（点 = 中位数，竖线 = 上下四分位；括号里 = 有几步）：团上几乎没有声音；
                             波峰压在团上、音调低（音调 × 直径不到 20）；波峰压在团上、音调高（音调 × 直径不小于 60）
    loosen_one_pair.mp4   动画（另存最后一刻的 .png、.pdf）：“只开一对喇叭”测试里波峰压在团上的一步（0.102 秒），四格：
                          小团在高一些的音调、中等的团在合适的音调、大团在合适的一段里的音调、同一个中等的团在最高的音调（对照）。
                          上 = 粒子在声压幅值的底色上怎么动；下 = 每个粒子挨着几个邻居、直径 ÷ 起点时的直径随时间
四格怎么挑（都按规则，不挑好看的）：
    够格的起点 起点时每个粒子挨着不少于 TILE_TOUCHING_MIN 个（比搜索里“压实的”宽一点：按 5.5 个算，测试的 15 个起点里只有中等的团够格）
    中等的团   够格、音调 × 直径落在合适的一段里的那些“起点 × 音调”，按 8 个方向的中位数（每个粒子挨着的个数变了多少）排，取正中的那一个
    小团       够格、音调和上面不同、音调 × 直径在合适的一段里或者离它不到一格（搜索时音调 × 直径一格的宽度）的那些里，直径最小的
    大团       同上，直径最大的
    对照       和“中等的团”同一个起点，测试里最高的那个音调
    每一格的方向 = 这个起点、这个音调的 8 个方向里，每个粒子挨着的个数的变化排在正中的那一个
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
from ..planner.loosen import STATE, state, surface_gaps
from . import pairs as pair_figures
from . import style
from .architecture import FRAME, INK, KNOB, MAIN
from .hold_modes import DPI, FRAMES_PER_SECOND, HEIGHT_IN, HOLD_FRAMES, WIDTH_IN
from .objective import FIELD_MAP
from .pairs import GREY, LEGEND_ALPHA, PRESSURE_TOP_KPA, TEXT_PT
from .runs import Run

HERE = Path(__file__).resolve().parents[2]
CLASS_COLOURS = ("#9CC4E4", "#4489CA", "#1F5F9E", "#0B3558")   # 直径档从小到大：同一种蓝从浅到深；最大的一档用灰色虚线
STEPS_MIN = 10                    # 一格里少于这么多步的不画
BAND_COLOUR = "#E6E6E6"
NEXT_LOOKS = (("Almost no sound", GREY, "s"), ("Crest, low frequency", "#1F5F9E", "o"), ("Crest, high frequency", KNOB, "o"))   # c 图的三种下一步
TILE_COLOURS = ("#E69F00", MAIN, "#009E73", GREY)                                               # 动画四格各自的曲线颜色
MEDIAN, QUARTILES = 2, (1, 3)     # planner/loosen.py 的 PERCENTILES 里中位数、上下四分位排第几
TILE_TOUCHING_MIN = 5.0           # 动画用的起点，起点时每个粒子挨着不少于这么多个


def figure_tone(found, out_dir):
    """a：变松了又没散的占比随音调，每个直径档一条线；b：按音调 × 直径排；c：变松之前、之后、再下一步之后挨着几个邻居。"""
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(style.PAGE_WIDTH_IN, 2.55), gridspec_kw=dict(width_ratios=(1.15, 1.15, 1.1)))
    fig.subplots_adjust(left=0.062, right=0.995, bottom=0.165, top=0.90, wspace=0.30)
    share = lambda rows, name: np.array([row[name] if row["steps"] >= STEPS_MIN else np.nan for row in rows])

    tones = np.mean(found["tone_bins_MHz"], axis=1)
    for k, ((low, high), rows) in enumerate(zip(found["diameter_classes_um"], found["by_tone_and_diameter"])):
        look = dict(color=CLASS_COLOURS[k], lw=1.3, label=f"{low:g}–{high:g} µm") if high else dict(color=GREY, lw=1.0, ls=(0, (3, 1.6)), label=f"≥ {low:g} µm")
        left.plot(tones, share(rows, "looser_and_whole_percent"), marker="o", ms=2.2, zorder=3 + k, **look)
    left.set_xlabel("Frequency (MHz)")
    left.set_ylabel("Looser and still one cluster (% of steps)")
    left.set_xlim(0, 2.8)
    left.legend(title="Cluster diameter", title_fontsize=TEXT_PT, fontsize=TEXT_PT, loc="upper right", handlelength=2.0, labelspacing=0.3,
                borderaxespad=0.2)

    products = np.mean(found["product_bins_MHz_um"], axis=1)
    middle.axvspan(*found["band_MHz_um"], color=BAND_COLOUR, lw=0, zorder=0)
    middle.plot(products, share(found["by_product"], "looser_and_whole_percent"), color=MAIN, lw=1.3, marker="o", ms=2.2, zorder=3)
    middle.plot(products, share(found["by_product"], "not_whole_percent"), color=KNOB, lw=1.3, marker="o", ms=2.2, zorder=3)
    middle.set_xlabel("Frequency × cluster diameter (MHz·µm)")
    middle.set_ylabel("Share of steps (%)")
    middle.set_xlim(0, 90)
    middle.text(np.mean(found["band_MHz_um"]), 101, "{:g}–{:g}".format(*found["band_MHz_um"]), ha="center", va="bottom", fontsize=TEXT_PT, color=INK)
    middle.legend(handles=[Line2D([], [], color=MAIN, lw=1.3, marker="o", ms=2.2, label="Looser, still\none cluster"),
                           Line2D([], [], color=KNOB, lw=1.3, marker="o", ms=2.2, label="No longer\none cluster")],
                  fontsize=TEXT_PT, loc="upper right", handlelength=1.8, labelspacing=0.5, borderaxespad=0.2)
    for ax in (left, middle):
        ax.set_ylim(0, 100)

    kinds = found["next_step"]["kinds"]
    for k, (kind, (label, colour, marker)) in enumerate(zip((kinds[0], kinds[1], kinds[-1]), NEXT_LOOKS)):
        stages = [kind[name]["percentiles"] for name in ("neighbours_before_loosening", "neighbours_before", "neighbours_after")]
        x = np.arange(3) + 0.09 * (k - 1)
        right.plot(x, [stage[MEDIAN] for stage in stages], color=colour, lw=1.1, marker=marker, ms=3.2, zorder=3 + k, label=f"{label} ({kind['steps']})")
        right.vlines(x, [stage[QUARTILES[0]] for stage in stages], [stage[QUARTILES[1]] for stage in stages], color=colour, lw=0.9, zorder=3 + k)
    right.set_xticks(np.arange(3), ["Compact", "After the\nloosening step", "After the\nnext step"])
    right.tick_params(axis="x", labelsize=TEXT_PT, length=0)
    right.set_xlim(-0.35, 2.35)
    right.set_ylim(2.5, 9.0)
    right.set_yticks(np.arange(3, 8))
    right.set_ylabel("Touching neighbours per group of 16 bubbles")
    right.legend(title="Next step (number of steps)", title_fontsize=TEXT_PT, fontsize=TEXT_PT, loc="upper center", handlelength=1.8,
                 labelspacing=0.3, borderaxespad=0.2)
    for ax, letter in ((left, "a"), (middle, "b"), (right, "c")):
        fig.text(ax.get_position().x0 - 0.052, 0.925, letter, fontsize=8, fontweight="bold", ha="left", va="bottom", color=INK)
    style.save(fig, out_dir, "fig_loosen_tone")
    plt.close(fig)


def pick_tiles(found, test):
    """动画四格各用哪个“起点 × 音调”（规则见本文件开头）。返回 [(第几个起点, 这一种旋钮的名字, 这一格是什么), ...]。"""
    band, one_bin = found["band_MHz_um"], np.diff(found["product_bins_MHz_um"][0])[0]
    crest = {kind: row for kind, row in found["tests"][test].items() if kind.endswith("crest")}
    rows = [(kind, row["tone_MHz"], start) for kind, row in crest.items() for start in row["per_start"]
            if start["touching_at_start"] >= TILE_TOUCHING_MIN]
    # 音调 × 直径离合适的一段多远（在里面 = 0）
    outside = lambda row: max(band[0] - row[1] * row[2]["diameter_at_start_um"], row[1] * row[2]["diameter_at_start_um"] - band[1], 0.0)
    inside = sorted((row for row in rows if outside(row) == 0), key=lambda row: row[2]["neighbours_change_median_min_max"][0])
    medium = inside[len(inside) // 2]
    near = [row for row in rows if row[1] != medium[1] and outside(row) <= one_bin]
    small, large = (pick(near, key=lambda row: row[2]["diameter_at_start_um"]) for pick in (min, max))
    highest = max(crest, key=lambda kind: crest[kind]["tone_MHz"])
    return [(small[2]["start"], small[0], "smallest start with another tone in or next to the band"),
            (medium[2]["start"], medium[0], "start in the band with the middle change of touching neighbours"),
            (large[2]["start"], large[0], "largest start with another tone in or next to the band"),
            (medium[2]["start"], highest, "same start as the second panel, highest tone of the test")]


def movie(data_dir, test_dir, touching, tiles, discs, path):
    """四格的动画：每一格一个“起点 × 音调”的一步。touching：这个测试每一次计算里每个粒子挨着几个（起点 × 组 × 时刻；
    planner/loosen.py measure 量的）。返回图上用到的数。"""
    plans, executed = np.load(test_dir / "PLANS.npz"), np.load(test_dir / "EXECUTED.npz")
    groups = json.loads((test_dir / "PLANS.json").read_text())["groups"]

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=DPI)
    place = lambda x, y, w, h: fig.add_axes([x / WIDTH_IN, y / HEIGHT_IN, w / WIDTH_IN, h / HEIGHT_IN])
    tile, pitch = 1.72, 1.76
    dots, curves, shown = [], [], []
    for a, (case, kind, why) in enumerate(tiles):
        # 这个起点、这个音调的 8 个方向里，每个粒子挨着的个数的变化排在正中的那个方向
        mine = [g for g, group in enumerate(groups) if group.split("_", 1)[-1] == kind]
        change = touching[case, mine, -1] - touching[case, mine, 0]
        g = mine[np.argsort(change)[len(mine) // 2]]
        group = groups[g]
        run = Run(data_dir / "runs" / f"run_{plans['seed'][case]:06d}")
        first_frame = int(plans["step"][case]) * run.frames_per_step
        _, inside, bubbles = pairs.main_members(run.folder, int(plans["step"][case]), plans["main_id"][case])
        _, outline_along, outline_across = next(o for o in run.outlines(first_frame) if o[0] == plans["main_id"][case])
        outcome = np.load(test_dir / "executions" / f"case_{case:03d}_{group}" / "outcome.npz")
        moved, times_ms, radii_um = outcome["dense_positions_m"], outcome["dense_times_s"] * 1e3, run.radii_m * 1e6
        states = np.array([state(x.astype(float) * 1e6, surface_gaps(x.astype(float) * 1e6, radii_um), inside, bubbles) for x in moved])
        centre = plans["centre_m"][case, [1, 0]] * 1e6                                           # （沿, 横），微米
        half = 1.3 * (np.abs(moved[:, inside][:, :, [1, 0]] * 1e6 - centre).max() + radii_um.max())
        tone_Hz, amplitude, timing_rad = (plans[f"{group}_{name}"][case] for name in ("tone_Hz", "amplitude_Pa_eq", "timing_rad"))
        close = np.linspace(-half, half, 81)
        field = pair_figures.pressure_map(discs, np.flatnonzero(amplitude > 0), float(tone_Hz), amplitude, timing_rad, centre[0] + close,
                                          centre[1] + close, plans["centre_m"][case, 2]) / 1e3

        ax = place(0.06 + a * pitch, HEIGHT_IN - 0.04 - tile, tile, tile)
        ax.imshow(field, cmap=FIELD_MAP, vmin=0, vmax=PRESSURE_TOP_KPA, interpolation="bilinear", zorder=0,
                  extent=(centre[0] - half, centre[0] + half, centre[1] + half, centre[1] - half))
        ax.plot(outline_along, outline_across, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=4)
        diameter = states[0, STATE.index("diameter_um")]
        keys = [Line2D([], [], color=TILE_COLOURS[a], lw=1.6, label=f"{diameter:.0f} µm, {tone_Hz / 1e6:.2f} MHz")]
        keys += [Line2D([], [], color=MAIN, marker="o", ms=3.5, lw=0, label="Main cluster"),
                 Line2D([], [], color=INK, lw=0.7, ls=(0, (3, 2)), label="Start outline")] if a == 0 else []
        options = dict(handles=keys, loc="upper left", bbox_to_anchor=(0.03, 0.97), fancybox=False, facecolor="white", edgecolor="none", borderpad=0.4,
                       labelspacing=0.3, handletextpad=0.5, handlelength=1.3, borderaxespad=0.0, fontsize=TEXT_PT)
        ax.add_artist(ax.legend(frameon=True, framealpha=LEGEND_ALPHA, **options))
        ax.legend(frameon=False, **options).set_zorder(7)
        dot = EllipseCollection(2 * radii_um, 2 * radii_um, 0.0, units="xy", offsets=np.zeros((len(radii_um), 2)), offset_transform=ax.transData,
                                facecolors=np.where(inside, MAIN, GREY), edgecolors="white", linewidths=0.25, zorder=6)
        ax.add_collection(dot)
        dots.append((dot, moved))
        # 每一格的大小不一样，各画一条比例尺（左下角）
        bar = next(length for length in (10, 20, 50, 100) if length > 0.3 * half)
        low = centre[1] + 0.90 * half
        ax.plot([centre[0] - 0.92 * half, centre[0] - 0.92 * half + bar], [low, low], color=INK, lw=1.4, solid_capstyle="butt", zorder=7)
        ax.text(centre[0] - 0.92 * half + bar / 2, low - 0.03 * half, f"{bar} µm", ha="center", va="bottom", fontsize=TEXT_PT, color=INK, zorder=7,
                bbox=dict(facecolor="white", edgecolor="none", alpha=LEGEND_ALPHA, pad=1.0))
        ax.set_xlim(centre[0] - half, centre[0] + half)
        ax.set_ylim(centre[1] + half, centre[1] - half)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(True)
            side.set_linewidth(FRAME)
            side.set_color(INK)
        if a == len(tiles) - 1:    # 时刻写在最右一格的右上角
            stamp = ax.text(0.97, 0.97, "", transform=ax.transAxes, ha="right", va="top", fontsize=TEXT_PT, color=INK, zorder=7,
                            bbox=dict(facecolor="white", edgecolor="none", alpha=LEGEND_ALPHA, pad=1.5))
        curves.append((times_ms, states[:, STATE.index("touching")], states[:, STATE.index("diameter_um")] / diameter))
        pieces = int((executed[f"{group}_after_mask"][case] & (executed[f"{group}_after_from"][case][:, 0] > 0)).sum())
        shown.append(dict(start=int(case), seed=int(plans["seed"][case]), step=int(plans["step"][case]), group=group, chosen_as=why,
                          tone_MHz=float(tone_Hz / 1e6), diameter_at_start_um=float(diameter), tone_times_diameter_MHz_um=float(tone_Hz / 1e6 * diameter),
                          particles=int(inside.sum()), on_cluster_start_kPa=float(plans[f"{group}_centre_Pa"][case] / 1e3), view_half_um=float(half),
                          touching_at_start_and_end=[float(states[0, 0]), float(states[-1, 0])],
                          diameter_growth_percent=float(100 * np.log(states[-1, 3] / states[0, 3])),
                          largest_piece_at_end=float(states[-1, STATE.index("largest")]), camera_pieces_at_end=pieces))

    # 下面：每个粒子挨着几个邻居、直径 ÷ 起点时的直径随时间（每一格一条线）；右下：声压的色标
    cursors = []
    for column, name in enumerate(("Touching neighbours per group", "Diameter, relative to the start")):
        ax = place(0.52 + column * 2.92, 0.40, 2.30, 1.36)
        if column == 1:
            ax.axhline(1, color=GREY, lw=0.5, zorder=1)
        for a, curve in enumerate(curves):
            ax.plot(curve[0], curve[1 + column], color=TILE_COLOURS[a], lw=1.3, zorder=3 + a)
        cursors.append(ax.axvline(0, color=INK, lw=0.8, zorder=8))
        ax.set_xlim(curves[0][0][0], curves[0][0][-1])
        ax.set_xlabel("Time (ms)", labelpad=1)
        ax.set_ylabel(name, labelpad=3)
    fig.text(6.08 / WIDTH_IN, 1.70 / HEIGHT_IN, "One opposite pair on,\ncrest on the cluster.\nPanel labels: cluster\ndiameter, frequency.",
             ha="left", va="top", fontsize=TEXT_PT, color=INK, linespacing=1.35)
    bar_ax = place(6.08, 0.52, 1.00, 0.09)
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, PRESSURE_TOP_KPA), cmap=FIELD_MAP), cax=bar_ax, orientation="horizontal",
                 ticks=[0, 6, 12]).set_label("Pressure amplitude (kPa)", labelpad=2)
    bar_ax.tick_params(length=2)
    times_ms = curves[0][0]

    def show(frame):
        for dot, positions_m in dots:
            dot.set_offsets(positions_m[frame][:, [1, 0]] * 1e6)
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
    return shown


def main(data_dir, search_dir, out_dir, movies="yes"):
    style.use_arial()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    data_dir, search_dir, out_dir = Path(data_dir), Path(search_dir), Path(out_dir)
    found, record, table = json.loads((search_dir / "FOUND.json").read_text()), json.loads((search_dir / "LOOSEN.json").read_text()), np.load(search_dir / "LOOSEN.npz")
    out_dir.mkdir(parents=True, exist_ok=True)
    figure_tone(found, out_dir)
    # “只开一对喇叭”的测试：只有它有波峰压在团上的几个音调（它的 PLANS.npz 里记了每一组的音调）
    t, test_dir = next((t, Path(test)) for t, test in enumerate(record["tests"]) if "group_tone_Hz" in np.load(Path(test) / "PLANS.npz").files)
    tiles = pick_tiles(found, test_dir.name)
    summary = dict(search_dir=str(search_dir), band_MHz_um=found["band_MHz_um"], movie_test=str(test_dir))
    if movies == "yes":
        cfg = json.loads(next(iter(sorted(data_dir.glob("runs/run_*/RUN.json")))).read_text())["config"]
        summary["movie"] = movie(data_dir, test_dir, table[f"test{t}_touching"], tiles, helmet.load_discs(HERE / cfg["helmet"]["file"]),
                                 out_dir / "loosen_one_pair.mp4")
    else:
        summary["movie"] = [dict(start=int(case), kind=kind, chosen_as=why) for case, kind, why in tiles]
    (out_dir / "LOOSEN_FIGURES.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print("saved", out_dir / "LOOSEN_FIGURES.json")


if __name__ == "__main__":
    main(*sys.argv[1:5])
