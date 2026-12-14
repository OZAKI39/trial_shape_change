"""“整团阻力”验证测试的图和动画（planner/drag.py 的结果）。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境）：
    python -m worldmodel.figures.drag SITE_JSON DATA_DIR DRAG_DIR OUT_DIR [SPEED] [MEDIUM] [LARGE]
DRAG_DIR：planner/drag.py 的 OUT_DIR。SPEED：动画用声阱走多快的那几次（微米每秒，不写 = 200）。MEDIUM、LARGE：动画用哪个中团、
哪个大团（PLANS.npz 里第几个起点；不写 = 走时间步的那几个起点里每一档直径居中的那个）。写出（OUT_DIR）：
    fig_drag.png / .pdf      三格数据图：
        a  27 个起点的三种阻力（写成半径）对团的直径：每个粒子各受各的、整团当一个实心球、一堆粘死的球
        b  声阱挪一下以后团走完 63 % 用了多久：仿真量到的对“阻力 ÷ 声阱每挪 1 微米多出的拉力”估出来的；两种阻力，另有小步减半的
        c  声阱匀速走：最后团走的距离 ÷ 声阱走的距离，对声阱的速度；两种阻力，每个起点一条细线（中团实线、大团虚线），粗线是六个起点的中间值
    drag_follow.mp4 / .png / .pdf   动画：同一个中团、同一个大团，声阱以 SPEED 匀速走，两种阻力各一格（底色 = 声压幅值，
                             黑线 = 声压为零的那条线）；下面一格是团的中心和声阱沿连线方向的位置随时间
    DRAG.json                图上用到的数
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.collections import EllipseCollection
from matplotlib.lines import Line2D

from ..planner import drag
from . import pairs as pair_figures
from . import style
from .architecture import FRAME, INK, MAIN
from .cycle import TILE_COLOURS
from .hold_modes import DPI, FRAMES_PER_SECOND, HEIGHT_IN, HOLD_FRAMES, WIDTH_IN
from .objective import FIELD_MAP
from .pairs import GREY, LEGEND_ALPHA, TEXT_PT
from .runs import Run

LAWS = ("each", "body", "body_fine")   # 这张图是给第一次测试（configs/drag_test.json）画的：那一次的三种算法，顺序同它的 PLANS.json
LAW_COLOURS = dict(each="#0072B2", body="#E69F00")      # 数据图里两种阻力的颜色（Okabe–Ito）
LAW_WORDS = dict(each="Each particle its own drag", body="Whole-cluster drag")
SIZE_WORDS = {1: "Medium cluster", 2: "Large cluster"}
SIZE_LINES = {1: "-", 2: (0, (3, 2))}                # 数据图 c 里每个起点一条细线：中团实线，大团虚线
MOVIE_EVERY = 5                    # 动画每隔这么多个存下来的时刻取一张（10.2 毫秒一张）
HEADROOM_UM = 30.0                 # 动画每一格的画面往上多留这么多，图例盖不到团
TOP_KPA = 30.0                     # 声压底色的上端（竖通道里声压的上限）
QUARTILES = (25, 50, 75)


def spread(values):
    """最小、中间、最大。"""
    return [float(np.min(values)), float(np.median(values)), float(np.max(values))]


def numbers(table):
    """图上和 README 里用到的数。"""
    made = {}
    for size, name in ((1, "medium"), (2, "large")):
        at = table["size"] == size
        made[name] = dict(
            starts=int(at.sum()), diameter_um=spread(table["diameter_at_start_um"][at]), particles=spread(table["particles"][at]),
            each_um=spread(table["each_um"][at]), body_um=spread(table["body_um"][at]), rigid_um=spread(table["rigid_um"][at]),
            each_over_body=spread(table["each_um"][at] / table["body_um"][at]), each_over_rigid=spread(table["each_um"][at] / table["rigid_um"][at]),
            rigid_over_body=spread(table["rigid_um"][at] / table["body_um"][at]),
            stiffness_uN_m=[float(v) for v in np.percentile(table["stiffness_N_m"][at] * 1e6, QUARTILES)],
            pull_max_pN=[float(v) for v in np.percentile(table["pull_max_pN"][at], QUARTILES)],
            settle_s={law: [float(v) for v in np.percentile(table["settle_s"][at, k], QUARTILES)] for k, law in enumerate(LAWS[:2])},
            fastest_um_s={law: [float(v) for v in np.percentile(table["fastest_um_s"][at, k], QUARTILES)] for k, law in enumerate(LAWS[:2])})
    law, kind, start = table["job_law"], table["job_kind"], table["job_start"]
    made["jobs"] = dict(all=int(len(law)), computed=int(table["have"].sum()), done=int(table["done"].sum()))
    step = {}
    for k, name in enumerate(LAWS):
        at = (law == k) & (kind == 0) & table["done"]
        estimate = table["settle_s"][start[at], min(k, 1)]
        step[name] = dict(runs=int(at.sum()), reached=int(np.isfinite(table["reach_s"][at]).sum()), reach_s=spread(table["reach_s"][at][np.isfinite(table["reach_s"][at])]),
                          measured_over_estimated=spread((table["reach_s"][at] / estimate)[np.isfinite(table["reach_s"][at])]),
                          share_at_end=spread(table["share"][at]), joined_min=float(np.nanmin(table["joined"][at])),
                          by_offset={f"{offset:.0f}": spread(table["reach_s"][at & (table["job_value"] == offset)][np.isfinite(table["reach_s"][at & (table["job_value"] == offset)])])
                                     for offset in np.unique(table["job_value"][at])})
    both = {int(s): {f"{o:.0f}": float(table["reach_s"][(law == 2) & (kind == 0) & (start == s) & (table["job_value"] == o)][0]
                                       / table["reach_s"][(law == 1) & (kind == 0) & (start == s) & (table["job_value"] == o)][0])
                     for o in np.unique(table["job_value"][kind == 0])} for s in np.unique(start)}
    step["fine_over_normal_reach"] = spread([value for one in both.values() for value in one.values()])
    made["step"] = step
    move = {}
    for k, name in enumerate(LAWS[:2]):
        move[name] = {}
        for speed in np.unique(table["job_value"][kind == 1]):
            at = (law == k) & (kind == 1) & (table["job_value"] == speed) & table["done"]
            move[name][f"{speed:.0f}"] = dict(runs=int(at.sum()), share=spread(table["share"][at]), lag_um=spread(table["lag_um"][at]),
                                             followed=int((table["share"][at] >= 0.9).sum()), joined_min=float(np.nanmin(table["joined"][at])),
                                             up_um=spread(np.array([row[np.isfinite(row)][-1] for row in table["up_um"][at]])))
    made["move"] = move
    return made


def data_figure(table, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(style.PAGE_WIDTH_IN, 2.35))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.17, top=0.90, wspace=0.42)
    law, kind, start = table["job_law"], table["job_kind"], table["job_start"]

    ax = axes[0]
    for name, colour, marker, label in (("each_um", LAW_COLOURS["each"], "o", "Each particle its own drag"),
                                        ("body_um", LAW_COLOURS["body"], "s", "Whole cluster as one solid sphere"),
                                        ("rigid_um", INK, "x", "Rigid cluster of spheres in water")):
        ax.plot(table["diameter_at_start_um"], table[name], ls="", marker=marker, ms=3.2 if marker != "x" else 3.6, mew=0.7,
                mfc="none" if marker != "x" else None, color=colour, label=label, zorder=3 if marker == "x" else 2)
    ax.set_yscale("log")
    ax.set_ylim(8, 3e4)
    ax.set_xlabel("Cluster diameter (µm)")
    ax.set_ylabel("Drag radius of the whole cluster (µm)")
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.41), handletextpad=0.3, borderaxespad=0.2)
    style.letter(ax, "a", dx=-0.16)

    ax = axes[1]
    low, high = 3e-3, 6.0
    ax.plot([low, high], [low, high], color=GREY, lw=0.6, zorder=1)
    for k, (name, colour, marker, size, label) in enumerate((("each", LAW_COLOURS["each"], "o", 3.2, LAW_WORDS["each"]),
                                                             ("body", LAW_COLOURS["body"], "s", 3.2, LAW_WORDS["body"]),
                                                             ("body_fine", INK, "+", 3.8, "Whole-cluster drag,\nhalf the time step"))):
        at = (law == k) & (kind == 0) & table["done"]
        ax.plot(table["settle_s"][start[at], min(k, 1)], table["reach_s"][at], ls="", marker=marker, ms=size, mew=0.7,
                mfc="none" if marker != "+" else None, color=colour, label=label, zorder=2 + k)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_xlabel("Estimated from drag ÷ trap stiffness (s)")
    ax.set_ylabel("Time to cover 63 % of the trap shift (s)")
    ax.legend(loc="lower right", handletextpad=0.3, borderaxespad=0.2)
    style.letter(ax, "b", dx=-0.16)

    ax = axes[2]
    speeds = np.unique(table["job_value"][kind == 1])
    for k, name in enumerate(LAWS[:2]):
        every = []
        for s in np.unique(start):
            at = [np.flatnonzero((law == k) & (kind == 1) & (start == s) & (table["job_value"] == speed))[0] for speed in speeds]
            every.append(np.where(table["done"][at], table["share"][at], np.nan))
            ax.plot(speeds, every[-1], color=LAW_COLOURS[name], lw=0.6, alpha=0.6, ls=SIZE_LINES[int(table["size"][s])], zorder=2)
        ax.plot(speeds, np.nanmedian(every, axis=0), color=LAW_COLOURS[name], lw=1.4, marker="o" if k == 0 else "s", ms=3.2, mfc="white", label=LAW_WORDS[name], zorder=3)
    for size, words in SIZE_WORDS.items():
        ax.plot([], [], color=GREY, lw=0.6, ls=SIZE_LINES[size], label=words)
    ax.set_xscale("log")
    ax.set_xticks(speeds)
    ax.set_xticklabels([f"{speed:.0f}" for speed in speeds])
    ax.minorticks_off()
    ax.set_ylim(-0.25, 1.8)                        # 1 以上空出来放图例
    ax.set_yticks(np.arange(0.0, 1.01, 0.2))
    ax.set_xlabel("Speed of the trap (µm s$^{-1}$)")
    ax.set_ylabel("Cluster travel ÷ trap travel")
    ax.legend(loc="upper left", handletextpad=0.4, borderaxespad=0.2)
    style.letter(ax, "c", dx=-0.16)
    style.save(fig, out_dir, "fig_drag")
    plt.close(fig)


def movie(site, data_dir, drag_dir, table, record, speed, picks, path):
    """四格的动画：picks 里每个起点两格（每个粒子各受各的阻力、整团阻力），声阱以 speed 匀速走。返回图上用到的数。"""
    names, step_s = record["jobs"], record["step_s"]
    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=DPI)
    place = lambda x, y, w, h: fig.add_axes([x / WIDTH_IN, y / HEIGHT_IN, w / WIDTH_IN, h / HEIGHT_IN])
    tiles = [(start, k) for start in picks for k in range(2)]
    tile = (WIDTH_IN - 0.08) / len(tiles) - 0.04
    pitch = tile + 0.04
    curve = place(0.52, 0.40, 4.93, 1.36)
    shows, shown = [], []
    for a, (start, k) in enumerate(tiles):
        j = int(np.flatnonzero((table["job_start"] == start) & (table["job_law"] == k) & (table["job_kind"] == 1) & (table["job_value"] == speed))[0])
        scene = drag.Scene(site, data_dir, table, start, record["settings"]["trap"])
        run = Run(scene.folder)
        steps = int(table["job_steps"][j])
        trap_um = table["job_trap_um"][j, :steps]
        commands = scene.knobs(trap_um)
        outcome = np.load(drag_dir / "executions" / names[j] / "outcome.npz")
        moved, times_s = outcome["dense_positions_m"], outcome["dense_times_s"]
        keep = list(range(0, len(moved), MOVIE_EVERY))
        step_of = np.clip(np.ceil(times_s / step_s - 1e-9).astype(int) - 1, 0, steps - 1)
        radii_um = run.radii_m * 1e6
        axis = scene.axis[[1, 0]]                                             # 画面里的方向：（沿, 横）
        # 画面的中心：起点和声阱走到头的地方的正中，再往上挪一截（上面留给图例）
        middle = scene.centre_m[[1, 0]] * 1e6 + trap_um[-1] / 2 * axis - np.array([0.0, HEADROOM_UM])
        half = trap_um[-1] / 2 + 0.5 * float(table["diameter_at_start_um"][picks].max()) + 30.0 + HEADROOM_UM
        close = np.linspace(-half, half, 81)
        on = np.flatnonzero(commands[0]["amplitude_Pa_eq"] > 0)
        fields = [pair_figures.pressure_map(scene.discs, on, one["tone_Hz"], one["amplitude_Pa_eq"], one["timing_rad"], middle[0] + close,
                                            middle[1] + close, scene.centre_m[2]) / 1e3 for one in commands]
        first_frame = int(table["step"][start]) * run.frames_per_step
        _, outline_along, outline_across = next(o for o in run.outlines(first_frame) if o[0] == table["main_id"][start])

        ax = place(0.06 + a * pitch, HEIGHT_IN - 0.04 - tile, tile, tile)
        image = ax.imshow(fields[0], cmap=FIELD_MAP, vmin=0, vmax=TOP_KPA, interpolation="bilinear", zorder=0,
                          extent=(middle[0] - half, middle[0] + half, middle[1] + half, middle[1] - half))
        ax.plot(outline_along, outline_across, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=4)
        across = np.array([-axis[1], axis[0]])
        zero_line, = ax.plot([], [], color=INK, lw=0.9, zorder=5)
        keys = [Line2D([], [], color=TILE_COLOURS[a], lw=1.6, label=f"{SIZE_WORDS[int(table['size'][start])]},\n{LAW_WORDS[LAWS[k]].lower()}")]
        options = dict(handles=keys, loc="upper left", bbox_to_anchor=(0.03, 0.97), fancybox=False, facecolor="white", edgecolor="none", borderpad=0.4,
                       labelspacing=0.3, handletextpad=0.5, handlelength=1.3, borderaxespad=0.0, fontsize=TEXT_PT)
        ax.add_artist(ax.legend(frameon=True, framealpha=LEGEND_ALPHA, **options))
        ax.legend(frameon=False, **options).set_zorder(7)
        dot = EllipseCollection(2 * radii_um, 2 * radii_um, 0.0, units="xy", offsets=np.zeros((len(radii_um), 2)), offset_transform=ax.transData,
                                facecolors=np.where(scene.inside, MAIN, GREY), edgecolors="white", linewidths=0.25, zorder=6)
        ax.add_collection(dot)
        if a == 0:
            bar, low = 50, middle[1] + 0.90 * half
            ax.plot([middle[0] - 0.92 * half, middle[0] - 0.92 * half + bar], [low, low], color=INK, lw=1.4, solid_capstyle="butt", zorder=7)
            ax.text(middle[0] - 0.92 * half + bar / 2, low - 0.03 * half, f"{bar} µm", ha="center", va="bottom", fontsize=TEXT_PT, color=INK, zorder=7,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=LEGEND_ALPHA, pad=1.0))
        ax.set_xlim(middle[0] - half, middle[0] + half)
        ax.set_ylim(middle[1] + half, middle[1] - half)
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
        n = int(np.isfinite(table["times_s"][j]).sum())
        curve.plot(table["times_s"][j, :n], table["along_um"][j, :n], color=TILE_COLOURS[a], lw=1.3, zorder=3 + a)
        if a == 0:
            curve.plot(table["times_s"][j, :n], table["trap_um"][j, :n], color=INK, lw=0.9, zorder=2)
        shows.append(dict(image=image, dot=dot, moved=moved, times_s=times_s, keep=keep, step_of=step_of, fields=fields, zero_line=zero_line,
                          origin=scene.centre_m[[1, 0]] * 1e6, axis=axis, across=across, trap_um=trap_um, reach=3 * half))
        shown.append(dict(start=int(start), seed=int(table["seed"][start]), step=int(table["step"][start]), job=names[j], law=LAWS[k],
                          diameter_at_start_um=float(table["diameter_at_start_um"][start]), view_half_um=float(half),
                          share=float(table["share"][j]), lag_um=float(table["lag_um"][j])))
    cursor = curve.axvline(0, color=INK, lw=0.8, zorder=8)
    curve.set_xlim(0, shows[0]["times_s"][-1])
    curve.set_xlabel("Time (s)", labelpad=1)
    curve.set_ylabel("Position along the pair axis (µm)", labelpad=3)
    # 各格共用的图例项和说明放在右边一栏（每一格左上角只留这一格自己的名字，不盖住团）
    fig.legend(handles=[Line2D([], [], color=MAIN, marker="o", ms=3.5, lw=0, label="Main cluster"),
                        Line2D([], [], color=INK, lw=0.7, ls=(0, (3, 2)), label="Start outline"),
                        Line2D([], [], color=INK, lw=0.9, label="Zero-pressure line")],
               loc="upper left", bbox_to_anchor=(5.74 / WIDTH_IN, 2.20 / HEIGHT_IN), frameon=False, borderpad=0.0, labelspacing=0.3, handletextpad=0.5,
               handlelength=1.3, borderaxespad=0.0, fontsize=TEXT_PT)
    fig.text(5.78 / WIDTH_IN, 1.62 / HEIGHT_IN, f"Line trap from three\npairs of plates, moved at\n{speed:.0f} µm s$^{{-1}}$ (one jump\nevery {step_s:.3f} s). Black\ncurve: zero-pressure line.",
             ha="left", va="top", fontsize=TEXT_PT, color=INK, linespacing=1.35)
    bar_ax = place(5.78, 0.52, 1.00, 0.09)
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, TOP_KPA), cmap=FIELD_MAP), cax=bar_ax, orientation="horizontal",
                 ticks=[0, TOP_KPA / 2, TOP_KPA]).set_label("Pressure amplitude (kPa)", labelpad=2)
    bar_ax.tick_params(length=2)

    def show(k):
        for one in shows:
            m = one["keep"][k]
            one["dot"].set_offsets(one["moved"][m][:, [1, 0]] * 1e6)
            one["image"].set_data(one["fields"][int(one["step_of"][m])])
            at = one["origin"] + one["trap_um"][int(one["step_of"][m])] * one["axis"]
            ends = np.array([at - one["reach"] * one["across"], at + one["reach"] * one["across"]])
            one["zero_line"].set_data(ends[:, 0], ends[:, 1])
        now_s = shows[0]["times_s"][shows[0]["keep"][k]]
        stamp.set_text(f"t = {now_s:.2f} s")
        cursor.set_xdata([now_s, now_s])

    writer = FFMpegWriter(fps=FRAMES_PER_SECOND, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "16"])
    with writer.saving(fig, str(path), dpi=DPI):
        for k in list(range(len(shows[0]["keep"]))) + [len(shows[0]["keep"]) - 1] * HOLD_FRAMES:
            show(k)
            writer.grab_frame()
    fig.savefig(path.with_suffix(".png"), dpi=600)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    print("saved", path)
    return shown


def main(site_json, data_dir, drag_dir, out_dir, speed=200.0, medium=None, large=None):
    import imageio_ffmpeg

    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    style.use_arial()
    data_dir, drag_dir, out_dir = Path(data_dir), Path(drag_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table, record = np.load(drag_dir / "FOLLOWED.npz"), json.loads((drag_dir / "FOLLOWED.json").read_text())
    made = numbers(table)
    data_figure(table, out_dir)
    chosen = np.array(record["chosen_starts"])
    picks = [int(wanted) if wanted is not None else int(chosen[table["size"][chosen] == size][np.argsort(table["diameter_at_start_um"][chosen[table["size"][chosen] == size]])[1]])
             for wanted, size in ((medium, 1), (large, 2))]
    made["movie"] = dict(speed_um_s=float(speed), tiles=movie(json.loads(Path(site_json).read_text()), data_dir, drag_dir, table, record, float(speed), picks,
                                                              out_dir / "drag_follow.mp4"))
    (out_dir / "DRAG.json").write_text(json.dumps(made, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
