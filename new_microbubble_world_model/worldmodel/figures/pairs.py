"""“只开一对相对的喇叭”的测试的图和动画（英文）。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境）：
    python -m worldmodel.figures.pairs SITE_JSON DATA_DIR TEST_DIR OUT_DIR
TEST_DIR：planner/pairs.py 和 planner/execute.py 写了 PLANS、EXECUTED、MEASURED 的那个文件夹。写出：
    PAIR_TEST.json                图上用到的全部数
    fig_pair_direction.png/.pdf   一张数据图：主要的团沿这一对喇叭的连线方向被挤了多少（和垂直方向比），按音调、先后分开，旁边是声音全关时的
    pair_<档>_f<音调>_<先后>.mp4  动画（另存最后一刻的 .png、.pdf）：同一个起点、同一个音调和先后，8 个方向各一格，中间一格是声音全关

动画的每一格：底色 = 这一组旋钮的声压幅值（主要的团所在的那一层高度上），圆点 = 仿真器里的粒子（一个粒子 = 一组 16 个泡，
画成它的接触半径那么大；蓝 = 起点时在主要的团里的，灰 = 别的），虚线 = 起点那张相机画面里主要的团的轮廓，
细实线 = 这一对喇叭的连线方向；右下角的小图 = 同一张声压图缩小到看得见整个通道宽度（黑线 = 通道侧壁，小方框 = 这一格画的那一块）。
右边的曲线：主要的团沿这一对喇叭连线方向的大小 ÷ 垂直方向的大小（都除以起点时的值；大小 = 粒子位置在那个方向上的标准差），
红 = 8 个方向各一条，灰 = 声音全关时沿同样 8 个方向量的。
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
from matplotlib.patches import Rectangle

from ..datagen import helmet
from ..planner import pairs
from . import style
from .architecture import FRAME, INK, KNOB, MAIN
from .objective import FIELD_MAP
from .runs import Run, walled_stem_um

HERE = Path(__file__).resolve().parents[2]
GREY = "#8C8C8C"
FRAMES_PER_SECOND = 10
HOLD_FRAMES = 8                # 动画最后一刻多停这么多张
WIDTH_IN, HEIGHT_IN, DPI = 7.2, 4.05, 800 / 3  # 每英寸这么多点时正好是 1920 × 1080 个像素
TEXT_PT = 7.0                  # 画面里的字和坐标轴的名字一样大
LEGEND_ALPHA = 0.65            # 画面里的字下面的白底有多不透明
PRESSURE_TOP_KPA = 12.0        # 声压底色的上端：两片喇叭都开到最大时波峰处的声压
INSET = 0.31                   # 小图的边长占一格的几成
INSET_MARGIN_UM = 40.0         # 小图比通道每边多画这么多微米
TIMING_WORDS = ("crest on the cluster", "trough on the cluster")


def pressure_wave(discs, pair, tone_Hz, amplitude, timing_rad, along_um, across_um, height_m):
    """一对喇叭的声压（复数，Pa：大小 = 幅值，角度 = 这一处的声压比别处早晚多少）在一张网格上的样子（横 × 沿；高度都是 height_m）。
    只算开着的这两片。"""
    source = helmet.sound_source([discs[k] for k in pair], tone_Hz, "cpu", None)
    along, across = np.meshgrid(np.asarray(along_um) * 1e-6, np.asarray(across_um) * 1e-6)
    points = np.column_stack([across.ravel(), along.ravel(), np.full(along.size, height_m)])  # 仿真器的坐标：x 横，y 沿，z 向上
    each = source.evaluate(points, source.quadrature_order(tone_Hz))[0]
    return ((amplitude[list(pair)] * np.exp(1j * timing_rad[list(pair)])) @ each).reshape(along.shape)


def pressure_map(discs, pair, tone_Hz, amplitude, timing_rad, along_um, across_um, height_m):
    """一对喇叭的声压幅值（Pa）在一张网格上的样子（pressure_wave 的大小）。"""
    return np.abs(pressure_wave(discs, pair, tone_Hz, amplitude, timing_rad, along_um, across_um, height_m))


def relative_stretch(spread_um2, axis):
    """沿 axis 方向的大小 ÷ 垂直方向的大小，再除以起点时的值（时刻）。axis：单位向量（横、沿）。"""
    ratio = pairs.size_along(spread_um2, axis) / pairs.size_along(spread_um2, np.array([-axis[1], axis[0]]))
    return ratio / ratio[..., :1]


def boxed(ax, handles, labels):
    """一格画面左上角里面的字：一列，下面垫半透明的白底。白底画在泡泡下面（不盖住泡泡），字再在泡泡上面画一遍（泡泡走到这里时字还看得见）。"""
    options = dict(handles=handles, labels=labels, loc="upper left", bbox_to_anchor=(0.03, 0.97), ncol=1, fancybox=False, facecolor="white",
                   edgecolor="none", borderpad=0.4, labelspacing=0.3, handletextpad=0.5, handlelength=1.3, borderaxespad=0.0, fontsize=TEXT_PT)
    ax.add_artist(ax.legend(frameon=True, framealpha=LEGEND_ALPHA, **options))
    ax.legend(frameon=False, **options).set_zorder(7)


def movie(data_dir, test_dir, plans, record, case, tone_Hz, group, title, stem, discs, path, every=1):
    """一个起点、一种旋钮（8 个方向各一组）的动画：8 个方向各一格 + 声音全关一格 + 一张曲线。返回图上用到的数。

    group：第 k 对喇叭那一组旋钮叫什么，k 的位置写 {k}（比如 "d{k}_f0500_trough"）；title：写在曲线上方的这种旋钮的名字；
    every：存下来的时刻每隔几个画一张。没算完的那一组：那一格停在它算到的最后一刻，格子里写明停在什么时刻，曲线画到那一刻为止。
    """
    run = Run(data_dir / "runs" / f"run_{plans['seed'][case]:06d}")
    first_frame = int(plans["step"][case]) * run.frames_per_step
    _, inside, bubbles = pairs.main_members(run.folder, int(plans["step"][case]), plans["main_id"][case])
    weights = bubbles[inside] / bubbles[inside].sum()
    centre = plans["centre_m"][case, [1, 0]] * 1e6                       # （沿, 横），微米
    _, outline_along, outline_across = next(o for o in run.outlines(first_frame) if o[0] == plans["main_id"][case])
    wide = stem["half_width"] + INSET_MARGIN_UM                             # 小图的半边长
    order = np.argsort(record["pair_axis_deg"])                             # 格子按连线方向从小到大排
    names = [group.format(k=k) for k in order] + ["off"]
    moved = {name: np.load(test_dir / "executions" / f"case_{case:03d}_{name}" / "outcome.npz") for name in names}
    times_ms = moved["off"]["dense_times_s"] * 1e3
    spread = {name: pairs.centre_and_spread(moved[name]["dense_positions_m"][:, inside, :2].astype(float) * 1e6, weights)[1] for name in names}
    # 每一格画同一块地方：装得下起点的轮廓和主要的团在每一格里一路上的位置；团不怎么挪时，起点的团占中间四成
    trail = np.concatenate([moved[name]["dense_positions_m"][:, inside][:, :, [1, 0]].reshape(-1, 2) * 1e6 for name in names]
                          + [np.column_stack([outline_along, outline_across])])
    middle = (trail.min(axis=0) + trail.max(axis=0)) / 2                 # 这一块的中心（沿, 横）
    half = max(1.2 * max(np.ptp(outline_along), np.ptp(outline_across)) + 6.0, 0.5 * np.ptp(trail, axis=0).max() + run.radii_m.max() * 1e6 + 14.0)
    # 小图放在团一路上经过得最少的那个角（右下、左下、右上里挑；左上角留给字）
    fx, fy = ((trail - middle) / (2 * half) + 0.5).T                   # 这一块里的位置：0–1，从左到右、从上到下
    edge = INSET + run.radii_m.max() * 1e6 / (2 * half)
    corners = (("right", "bottom", (fx > 1 - edge) & (fy > 1 - edge)), ("left", "bottom", (fx < edge) & (fy > 1 - edge)),
               ("right", "top", (fx > 1 - edge) & (fy < edge)))
    inset_side, inset_level, _ = min(corners, key=lambda corner: corner[2].sum())
    others = any((np.abs(moved[name]["dense_positions_m"][:, ~inside][:, :, [1, 0]] * 1e6 - middle).max(axis=2) < half).any() for name in names)

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=DPI)
    place = lambda x, y, w, h: fig.add_axes([x / WIDTH_IN, y / HEIGHT_IN, w / WIDTH_IN, h / HEIGHT_IN])
    tile, gap = 1.30, 0.04
    cells = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2), (1, 1)]  # 8 个方向绕一圈，声音全关在中间
    dots, close = [], np.linspace(-half, half, 81)
    # 泡泡、虚线各是什么：分在第一排的几格里，一格说一样，每格的字最多两行，不压到团上
    shared = ([Line2D([], [], color=MAIN, marker="o", ms=3.5, lw=0, label="Main cluster")]
              + ([Line2D([], [], color=GREY, marker="o", ms=3.5, lw=0, label="Other bubbles")] if others else [])
              + [Line2D([], [], color=INK, lw=0.7, ls=(0, (3, 2)), label="Start outline")])
    for name, (row, col), k in zip(names, cells, list(order) + [None]):
        ax = place(0.04 + col * (tile + gap), HEIGHT_IN - 0.04 - tile - row * (tile + gap), tile, tile)
        inset = ax.inset_axes([1 - INSET if inset_side == "right" else 0.0, 0.0 if inset_level == "bottom" else 1 - INSET, INSET, INSET])
        if k is None:
            field = wide_field = np.zeros((2, 2))
            ax.text(0.05, 0.95, "Sound off", transform=ax.transAxes, ha="left", va="top", fontsize=TEXT_PT, color=INK)
            bar = next(length for length in (20, 50, 100, 200) if length > 0.3 * half)
            begin = middle[0] - 0.9 * half if (inset_side, inset_level) != ("left", "bottom") else middle[0] + 0.9 * half - bar  # 比例尺在下边、不被小图占的那一头
            ax.plot([begin, begin + bar], [middle[1] + 0.88 * half] * 2, color=INK, lw=1.4, solid_capstyle="butt")
            ax.text(begin + bar / 2, middle[1] + 0.84 * half, f"{bar} µm", ha="center", va="bottom", fontsize=TEXT_PT, color=INK)
        else:
            knobs = [plans[f"{name}_{item}"][case] for item in ("amplitude_Pa_eq", "timing_rad")]
            axis = plans["pair_axis"][k]
            field = pressure_map(discs, record["pairs"][k], tone_Hz, *knobs, middle[0] + close, middle[1] + close, plans["centre_m"][case, 2])
            wide_field = pressure_map(discs, record["pairs"][k], tone_Hz, *knobs, middle[0] + np.linspace(-wide, wide, 113),
                                      np.linspace(-wide, wide, 113), plans["centre_m"][case, 2])
            # 连线方向：过起点时团的中心的一条细线
            ax.plot(centre[0] + 4 * half * axis[1] * np.array([-1, 1]), centre[1] + 4 * half * axis[0] * np.array([-1, 1]), color=INK, lw=0.5, zorder=2)
            handles = [Line2D([], [], color=INK, lw=0.5, label=f"Pair axis {record['pair_axis_deg'][k]:.0f}°")]
            boxed(ax, handles + (shared[col:col + 1] if row == 0 else []), None)
            if len(moved[name]["dense_times_s"]) < len(times_ms):      # 没算完：写在下边、不被小图占的那一头
                left_side = (inset_side, inset_level) != ("left", "bottom")
                ax.text(0.04 if left_side else 0.96, 0.04, f"Run stopped at {moved[name]['dense_times_s'][-1] * 1e3:.0f} ms", transform=ax.transAxes,
                        ha="left" if left_side else "right", va="bottom", fontsize=TEXT_PT, color=INK, zorder=7,
                        bbox=dict(boxstyle="square,pad=0.25", facecolor="white", alpha=LEGEND_ALPHA, edgecolor="none"))
        ax.imshow(field / 1e3, cmap=FIELD_MAP, vmin=0, vmax=PRESSURE_TOP_KPA, interpolation="bilinear", zorder=0,
                  extent=(middle[0] - half, middle[0] + half, middle[1] + half, middle[1] - half))
        ax.plot(outline_along, outline_across, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=4)
        radii_um = run.radii_m * 1e6
        colours = np.where(inside, MAIN, GREY)
        dot = EllipseCollection(2 * radii_um, 2 * radii_um, 0.0, units="xy", offsets=np.zeros((len(radii_um), 2)), offset_transform=ax.transData,
                                facecolors=colours, edgecolors="white", linewidths=0.25, zorder=6)  # 画在左上角的字的白底上面，不被它盖住
        ax.add_collection(dot)
        dots.append((dot, moved[name]["dense_positions_m"]))
        ax.set_xlim(middle[0] - half, middle[0] + half)
        ax.set_ylim(middle[1] + half, middle[1] - half)
        inset.imshow(wide_field / 1e3, cmap=FIELD_MAP, vmin=0, vmax=PRESSURE_TOP_KPA, interpolation="bilinear",
                     extent=(middle[0] - wide, middle[0] + wide, wide, -wide))
        for across in (-stem["half_width"], stem["half_width"]):
            inset.plot([middle[0] - wide, middle[0] + wide], [across, across], color=INK, lw=0.5)
        inset.add_patch(Rectangle((middle[0] - half, middle[1] - half), 2 * half, 2 * half, fill=False, edgecolor=INK, lw=0.5))
        inset.set_xlim(middle[0] - wide, middle[0] + wide)
        inset.set_ylim(wide, -wide)
        for axes in (ax, inset):
            axes.set_aspect("equal")
            axes.set_xticks([])
            axes.set_yticks([])
            for side in axes.spines.values():
                side.set_visible(True)
                side.set_linewidth(FRAME)
                side.set_color(INK)

    # 右边：曲线和色标
    left = 0.04 + 3 * (tile + gap) + 0.62
    ax = place(left, 1.38, WIDTH_IN - 0.12 - left, 2.20 - 0.29 * title.count("\n"))   # 标题多一行，曲线这张图就矮一点，标题不出画面
    for k in order:
        ax.plot(times_ms, relative_stretch(spread["off"], plans["pair_axis"][k]), color=GREY, lw=0.6, zorder=1)
    traces = []
    for name, k in zip(names[:-1], order):
        traces.append(relative_stretch(spread[name], plans["pair_axis"][k]))
        ax.plot(times_ms[:len(traces[-1])], traces[-1], color=KNOB, lw=0.8, zorder=2)
    cursor = ax.axvline(0, color=INK, lw=0.8, zorder=3)
    stamp = fig.text(1 - 0.12 / WIDTH_IN, 1 - 0.06 / HEIGHT_IN, "", ha="right", va="top", fontsize=TEXT_PT, color=INK)  # 时刻在整幅画面的右上角
    ax.set_xlim(times_ms[0], times_ms[-1])
    ax.set_xlabel("Time (ms)", labelpad=1)
    ax.set_ylabel("Size along pair axis / size across it\n(relative to start)", labelpad=3)
    ax.legend(handles=[Line2D([], [], color=KNOB, lw=0.8, label="Pair on, 8 directions"), Line2D([], [], color=GREY, lw=0.6, label="Sound off, same 8 axes")],
              title=title, title_fontsize=TEXT_PT, fontsize=TEXT_PT, loc="lower left",
              bbox_to_anchor=(0.0, 1.02), borderaxespad=0.0, alignment="left", handlelength=1.4)
    bar_ax = place(left, 0.62, WIDTH_IN - 0.12 - left, 0.09)
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, PRESSURE_TOP_KPA), cmap=FIELD_MAP), cax=bar_ax, orientation="horizontal",
                 ticks=[0, 4, 8, 12]).set_label("Pressure amplitude (kPa)", labelpad=2)
    bar_ax.tick_params(length=2)

    def show(frame):
        for dot, positions_m in dots:
            dot.set_offsets(positions_m[min(frame, len(positions_m) - 1)][:, [1, 0]] * 1e6)
        stamp.set_text(f"t = {times_ms[frame]:.0f} ms")
        cursor.set_xdata([times_ms[frame], times_ms[frame]])

    writer = FFMpegWriter(fps=FRAMES_PER_SECOND, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "16"])
    with writer.saving(fig, str(path), dpi=DPI):
        for frame in list(range(0, len(times_ms), every)) + [len(times_ms) - 1] * HOLD_FRAMES:
            show(frame)
            writer.grab_frame()
    fig.savefig(path.with_suffix(".png"), dpi=600)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    print("saved", path)
    return dict(case=int(case), seed=int(plans["seed"][case]), step=int(plans["step"][case]), tone_Hz=float(tone_Hz),
                tile_half_um=float(half), pair_axis_deg=[float(record["pair_axis_deg"][k]) for k in order],
                reached_ms=[float(moved[name]["dense_times_s"][-1] * 1e3) for name in names[:-1]],
                relative_stretch_at_end=[float(trace[-1]) for trace in traces],
                relative_stretch_at_end_sound_off=[float(relative_stretch(spread["off"], plans["pair_axis"][k])[-1]) for k in order])


def stretch(before_um2, after_um2, axis):
    """一群粒子散开的样子从 before 变成 after（各是 起点 × 2 × 2），沿 axis（单位向量：横、沿）量。返回五项，各是（起点）：
    沿 axis、垂直于 axis 的大小变了多少（ln(之后 ÷ 之前)）；被拉得最长的方向和 axis 差多少度（0–90）；这个方向本身（0–180，
    0 = 沿竖通道）；被拉得最长的方向比被压得最短的方向多变了多少（ln）。"""
    side = np.array([-axis[1], axis[0]])
    change = [np.log(pairs.size_along(after_um2, v) / pairs.size_along(before_um2, v)) for v in (axis, side)]
    # 起点的形状先"归圆"，再看之后哪个方向被拉得最长：C0^(-1/2) · C1 · C0^(-1/2) 最大的那个特征方向
    value, vector = np.linalg.eigh(before_um2)
    whiten = np.einsum("nij,nj,nkj->nik", vector, 1 / np.sqrt(value), vector)
    value, vector = np.linalg.eigh(np.einsum("nij,njk,nkl->nil", whiten, after_um2, whiten))
    longest = vector[:, :, -1]                                     # 单位向量（横、沿）
    cosine = np.abs(longest @ axis)
    return (change[0], change[1], np.degrees(np.arccos(np.clip(cosine, 0, 1))), np.degrees(np.arctan2(longest[:, 0], longest[:, 1])) % 180,
            0.5 * np.log(value[:, 1] / value[:, 0]))


def squeeze(plans, measured, record):
    """每个起点、每一组旋钮一步以后的几个数（起点 × 音调 × 先后 × 方向；声音全关的是 起点 × 方向，沿同样 8 个方向量）：
        along, across   主要的团沿这一对喇叭的连线方向、垂直方向的大小变了多少（ln(一步以后 ÷ 起点)）
        stretch_deg     被拉得最长的方向和连线方向差多少度（0–90；0 = 顺着连线被拉长，90 = 顺着连线被压扁）
        stretch_lab_deg 被拉得最长的方向本身（0–180，0 = 沿竖通道；和连线方向的量法相同）
        uneven          被拉得最长的方向比被压得最短的方向多变了多少（ln；不管朝哪个方向，变形有多大）
        moved_um        中心挪了多远
        pieces          相机画面里由主要的团变来的团有几个
    """
    tones = np.unique(plans["group_tone_Hz"][plans["group_tone_Hz"] > 0])
    index = {(int(k), float(tone), int(trough)): g for g, (k, tone, trough) in
             enumerate(zip(plans["group_pair"], plans["group_tone_Hz"], plans["group_trough"]))}
    off = record["groups"].index("off")
    axes, spread = plans["pair_axis"], measured["spread_um2"]

    def one(g, k):
        """第 g 组旋钮下、沿第 k 对喇叭的方向量（一步以后和起点比）。"""
        return stretch(spread[:, g, 0], spread[:, g, -1], axes[k])

    shape = (len(plans["row"]), len(tones), 2, len(axes))
    out = {name: np.zeros(shape) for name in ("along", "across", "stretch_deg", "stretch_lab_deg", "uneven", "moved_um", "pieces")}
    out["done"] = np.zeros(shape, bool)
    for (k, tone, trough), g in index.items():
        if k < 0:
            continue
        where = (slice(None), int(np.searchsorted(tones, tone)), trough, k)
        out["along"][where], out["across"][where], out["stretch_deg"][where], out["stretch_lab_deg"][where], out["uneven"][where] = one(g, k)
        out["moved_um"][where] = np.linalg.norm(measured["centre_um"][:, g, -1] - measured["centre_um"][:, g, 0], axis=1)
        out["pieces"][where], out["done"][where] = measured["pieces"][:, g], measured["done"][:, g]
    still = [one(off, k) for k in range(len(axes))]
    out.update(off_along=np.stack([v[0] for v in still], axis=1), off_across=np.stack([v[1] for v in still], axis=1),
               off_done=measured["done"][:, off], tones_Hz=tones,
               off_moved_um=np.linalg.norm(measured["centre_um"][:, off, -1] - measured["centre_um"][:, off, 0], axis=1))
    return out


def numbers(plans, measured, record, s):
    """写进 PAIR_TEST.json 的数。s：squeeze 给的。"""
    spread = lambda v: dict(median=float(np.median(v)), p10=float(np.percentile(v, 10)), p25=float(np.percentile(v, 25)),
                            p75=float(np.percentile(v, 75)), p90=float(np.percentile(v, 90)))
    relative = 100 * (s["along"] - s["across"])          # 沿连线方向比垂直方向多变了百分之几（负 = 顺着连线被压扁）
    floor = float(np.abs(100 * (s["off_along"] - s["off_across"])).max())   # 声音全关时这个数最大有多大
    table = {}
    for t, tone in enumerate(s["tones_Hz"]):
        for trough, timing in enumerate(pairs.TIMINGS):
            done = s["done"][:, t, trough]
            rows = {}
            for name, cases in [("all", np.ones(len(plans["row"]), bool))] + [(size, plans["size"] == n) for n, size in enumerate(record["sizes"])]:
                keep = done & cases[:, None]
                d = relative[:, t, trough][keep]
                rows[name] = dict(
                    counted=int(keep.sum()), along_minus_across_percent=spread(d), share_stretched_along=float((d > 0).mean()),
                    share_beyond_sound_off=float((np.abs(d) > floor).mean()), share_beyond_5_percent=float((np.abs(d) > 5).mean()),
                    along_percent=spread(100 * s["along"][:, t, trough][keep]), across_percent=spread(100 * s["across"][:, t, trough][keep]),
                    share_longest_stretch_within_22deg_of_axis=float((s["stretch_deg"][:, t, trough][keep] < 22.5).mean()),
                    share_longest_stretch_within_22deg_of_perpendicular=float((s["stretch_deg"][:, t, trough][keep] > 67.5).mean()),
                    moved_um=spread(s["moved_um"][:, t, trough][keep]), share_split_in_camera_view=float((s["pieces"][:, t, trough][keep] > 1).mean()),
                    share_lost_in_camera_view=float((s["pieces"][:, t, trough][keep] == 0).mean()))
            # 同一个起点 8 个方向的符号一致不一致：8 个方向里同一种符号最多占几个（按起点），中位数
            whole = done.all(axis=1)
            same = np.maximum((relative[:, t, trough] > 0).sum(axis=1), (relative[:, t, trough] < 0).sum(axis=1))
            rows["directions_with_the_same_sign_per_start_median"] = float(np.median(same[whole]))
            # 同一个起点换 8 个方向：被拉得最长的方向是跟着连线转（follows_pair），还是不管开哪一对都朝同一个方向（fixed_in_place）。
            # 各是 0–1：8 个方向的"两倍角"单位向量的平均有多长；1 = 完全一致，8 个随便的方向平均约 0.31
            follows = np.abs(np.exp(2j * np.radians(s["stretch_lab_deg"][:, t, trough] - np.array(record["pair_axis_deg"]))).mean(axis=1))
            fixed = np.abs(np.exp(2j * np.radians(s["stretch_lab_deg"][:, t, trough])).mean(axis=1))
            rows["longest_stretch_follows_pair"] = spread(follows[whole])
            rows["longest_stretch_fixed_in_place"] = spread(fixed[whole])
            rows["starts_where_it_follows_pair_more_than_fixed"] = f"{int((follows > fixed)[whole].sum())}/{int(whole.sum())}"
            rows["uneven_percent"] = spread(100 * s["uneven"][:, t, trough][done])
            rows["centre_pressure_kPa"] = spread(np.stack([plans[f"d{k}_f{round(tone / 1e3):04d}_{timing}_centre_Pa"] for k in range(relative.shape[3])]) / 1e3)
            table[f"{tone / 1e6:g} MHz {timing}"] = rows
    return dict(test_dir=str(record.get("test_dir", "")), starts=int(len(plans["row"])), one_step_simulations=int(measured["done"].size),
                finished=int(measured["done"].sum()), not_finished=[f"case {c} {record['groups'][g]}" for c, g in zip(*np.nonzero(~measured["done"]))],
                starts_list=[dict(case=c, seed=int(plans["seed"][c]), step=int(plans["step"][c]), size=record["sizes"][plans["size"][c]],
                                  particles_in_main_cluster=int(measured["members"][c]), bubbles_in_main_cluster=int(measured["member_bubbles"][c]),
                                  camera_length_um=float(measured["camera_before"][c, 0, 3]), camera_width_um=float(measured["camera_before"][c, 0, 4]))
                             for c in range(len(plans["row"]))],
                sound_off=dict(along_minus_across_percent_largest=floor, moved_um=spread(s["off_moved_um"][s["off_done"]]),
                               along_percent=spread(100 * s["off_along"][s["off_done"]])),
                by_tone_and_timing=table,
                use="along_minus_across_percent：主要的团沿这一对喇叭的连线方向的大小变了百分之几，减去垂直方向变了百分之几（都按 ln 算再乘 100；"
                    "正 = 顺着连线被拉长，负 = 顺着连线被压扁）。每个数来自一个起点 × 一个方向。")


SIZE_COLOURS = ("#A9CBEB", MAIN, "#1F4E79")   # 小、中、大的团：同一种蓝，由浅到深
LINEAR_PERCENT = 1.0                          # 纵轴在 ±1 % 以内按线性画，之外按对数画


def figure(plans, record, s, out_dir):
    """数据图：每个点 = 一个起点 × 一个方向；横向按音调、先后分开，最左边是声音全关。"""
    fig, ax = plt.subplots(figsize=(style.PAGE_WIDTH_IN, 3.0))
    fig.subplots_adjust(left=0.09, right=0.99, top=0.91, bottom=0.17)
    rng = np.random.default_rng(0)
    relative = 100 * (s["along"] - s["across"])

    def strip(x, values, colour):
        ax.plot(x + rng.uniform(-0.085, 0.085, len(values)), values, "o", ms=1.7, mfc=colour, mec="none", alpha=0.75, zorder=2)
        ax.plot([x - 0.11, x + 0.11], [np.median(values)] * 2, color=INK, lw=1.0, zorder=3)

    for n in range(len(record["sizes"])):
        cases = (plans["size"] == n) & s["off_done"]
        strip(-1.0 + 0.26 * (n - 1), (100 * (s["off_along"] - s["off_across"]))[cases].ravel(), GREY)
    ticks, labels = [-1.0], ["Sound off"]
    for t, tone in enumerate(s["tones_Hz"]):
        for trough, timing in enumerate(pairs.TIMINGS):
            x = 2.3 * t + trough + 0.5
            ticks.append(x)
            labels.append(timing)
            for n in range(len(record["sizes"])):
                keep = s["done"][:, t, trough] & (plans["size"] == n)[:, None]
                strip(x + 0.26 * (n - 1), relative[:, t, trough][keep], SIZE_COLOURS[n])
        ax.text(2.3 * t + 1.0, -0.115, f"{tone / 1e6:g} MHz", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7)
    ax.axhline(0, color=INK, lw=0.5, zorder=1)
    ax.set_yscale("symlog", linthresh=LINEAR_PERCENT, linscale=0.6)
    ax.set_yticks([-100, -30, -10, -3, -1, 0, 1, 3, 10, 30, 100])
    ax.set_yticklabels(["−100", "−30", "−10", "−3", "−1", "0", "1", "3", "10", "30", "100"])
    ax.minorticks_off()
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_xlim(-1.6, 2.3 * len(s["tones_Hz"]) - 0.2)
    ax.set_ylabel("Change along pair axis − change across it (%)")
    ax.legend(handles=[Line2D([], [], marker="o", ms=3, lw=0, color=c, label=f"{name.capitalize()} cluster") for name, c in zip(record["sizes"], SIZE_COLOURS)]
              + [Line2D([], [], color=INK, lw=1.0, label="Median")], loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=4, fontsize=7,
              handletextpad=0.3, columnspacing=1.2, borderaxespad=0.2)
    style.save(fig, out_dir, "fig_pair_direction")
    plt.close(fig)


def typical_start(plans, s, size):
    """动画用哪个起点：这一档里，“沿连线方向比垂直方向多变了多少”在各个音调、先后下都最接近这一档中位数的那个起点。"""
    cases = np.flatnonzero((plans["size"] == size) & s["done"].all(axis=(1, 2, 3)) & s["off_done"])
    profile = (s["along"] - s["across"])[cases].mean(axis=3).reshape(len(cases), -1)   # 起点 ×（音调 × 先后）：8 个方向的平均
    middle, width = np.median(profile, axis=0), profile.std(axis=0) + 1e-12
    return int(cases[np.argmin((np.abs(profile - middle) / width).sum(axis=1))])


def main(site_json, data_dir, test_dir, out_dir, movies="typical"):
    style.use_arial()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    site, data_dir, test_dir, out_dir = json.loads(Path(site_json).read_text()), Path(data_dir), Path(test_dir), Path(out_dir)
    plans, record = np.load(test_dir / "PLANS.npz"), json.loads((test_dir / "PLANS.json").read_text())
    measured = np.load(test_dir / "MEASURED.npz")
    cfg = json.loads(next(iter(sorted(data_dir.glob("runs/run_*/RUN.json")))).read_text())["config"]
    stem, discs = walled_stem_um(site, cfg), helmet.load_discs(HERE / cfg["helmet"]["file"])
    out_dir.mkdir(parents=True, exist_ok=True)
    s = squeeze(plans, measured, record)
    summary = dict(numbers(plans, measured, record, s), test_dir=str(test_dir), movies=[])
    figure(plans, record, s, out_dir)
    for size, name in enumerate(record["sizes"]):
        case = typical_start(plans, s, size)
        for tone in s["tones_Hz"]:
            for trough, timing in enumerate(pairs.TIMINGS):
                if movies == "all" or name == "medium":
                    stem_name = f"f{round(tone / 1e3):04d}_{timing}"
                    summary["movies"].append(dict(file=f"pair_{name}_{stem_name}.mp4", size=name, timing=timing,
                                                  **movie(data_dir, test_dir, plans, record, case, tone, "d{k}_" + stem_name,
                                                          f"{tone / 1e6:g} MHz, {TIMING_WORDS[trough]}", stem, discs,
                                                          out_dir / f"pair_{name}_{stem_name}.mp4")))
    (out_dir / "PAIR_TEST.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print("saved", out_dir / "PAIR_TEST.json")


if __name__ == "__main__":
    main(*sys.argv[1:6])
