"""集体模态这一段的整个流程，用一个真实的团从头走一遍（英文）：声音怎么压在团上 → 整团怎么振 → 团自己的跷跷板频率 →
音调在它的哪一边决定声力往哪边使 → 团怎么变形 → 变形又把这个频率挪走，回到“音调在哪一边”。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境）：
    python -m worldmodel.figures.modes_flow SITE_JSON DATA_DIR FOLLOW_DIR FLOW_DIR OUT_DIR [MOVIES]
FOLLOW_DIR：“音调跟着团走”的测试的文件夹（planner/follow.py 算完、planner/pairs.py measure 量过）。FLOW_DIR：planner/spectrum.py halves
写的文件夹（HALVES.npz）。MOVIES：不写 = 图和动画都做；no = 只画图、算数。
用的团：和 figures/follow.py 的 follow_medium.mp4 是同一个（中团里 follow 换过音调的那些（起点, 方向）中最典型的一个）。
图上每个粒子的振动、受的力是在这里现算的（spectrum.Start.solve：仿真器在一条运行里算力用的同一个对象），不推进时间。
写出：
    fig_modes_flow          流程图，两行、每行 4 格，全是这个团的真实数。上一行 = 起点，下一行 = 音调不变、走完变得最多的那一步以后
                            （用下一步的旋钮、在那一刻的粒子位置上现算）。每行从左到右：这一刻的声压（声压为零的线压在团上，两半受的
                            声压相反）→ 每个粒子同一刻是胀还是缩（两半反着来 = 跷跷板）→ 响应随音调怎么变（圈 = 团此刻自己的
                            跷跷板频率，竖线 = 用的音调）→ 声力想让团沿连线、横着连线一步各变多少（粗箭头只表示方向，数字是大小）
    fig_modes_flow_force    全部 15 个起点 × 8 个方向：声力想让“两半相隔的距离”“每一半自己的长短”每一步各变多少，随“音调 ÷ 团自己的
                            跷跷板频率”怎么变（按横轴分段：线 = 中位数，带 = 中间一半）
    modes_flow_sweep.mp4    起点那一刻把音调从跷跷板频率的 0.5 倍扫到 1.5 倍：左 = 声压一个周期里怎么变（底色）、每个粒子怎么胀缩
                            （颜色和大小）、声力想让它相对整团怎么动（箭头，每个音调各自缩放到一样长）；右 = 响应曲线、声力想让
                            两半相隔的距离和每一半自己的长短各变多少
    modes_flow_run.mp4      真实的 10 步：左 fixed、右 follow。粒子在声压幅值的底色上怎么动，箭头 = 这一刻声力想让它相对整团怎么动
                            （长短按速度的平方根画）；右边 = 音调和团此刻的跷跷板频率随时间；两半相隔的距离、每一半自己的长短随时间
    MODES_FLOW.json         图上用到的数；另有 along_the_run：真实的 10 步里两种做法各自每一步开始那一刻，声力想让团一步变多少，和这一步里
                            团真的变了多少
（两段动画各另存最后一刻的 .png、.pdf。）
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
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

from ..datagen import helmet
from ..planner import spectrum
from ..planner.follow import ARMS
from . import follow
from . import pairs as pair_figures
from . import style
from .architecture import FRAME, INK, KNOB, MAIN
from .follow import ARM_COLOURS, HALF_COLOURS, TILE_WORDS
from .hold_modes import DPI, HEIGHT_IN, HOLD_FRAMES, MOVIE_EVERY, WIDTH_IN, spread_of
from .objective import FIELD_MAP
from .pairs import GREY, LEGEND_ALPHA, PRESSURE_TOP_KPA, TEXT_PT
from .runs import Run
from .spectrum import PULSE, SWING

HERE = Path(__file__).resolve().parents[2]
SIGNED_MAP = LinearSegmentedColormap.from_list("signed", ["#8E78B8", "#FFFFFF", "#E9A15B"])   # 这一刻的声压：负（紫）— 零（白）— 正（橙）
SWEEP_SPAN = (0.5, 1.5)        # 扫音调的动画从团自己跷跷板频率的几倍扫到几倍
FRAMES_PER_TONE = 12           # 扫音调的动画里每个音调放这么多张（正好一个声音周期）
SWEEP_FRAMES_PER_SECOND = 12
RUN_FRAMES_PER_SECOND = 10
ARROW_SHARE = 0.13             # 最长的箭头占一格边长的几成
ARROW_UM, ARROW_GAP_UM, LABEL_OFF_UM = 13.0, 3.0, 15.0   # 流程图里的粗箭头：多长、离团边多远、数字离箭头多远（微米）
PALE = "#C8D3DF"               # 流程图里画粗箭头的那两格，粒子用的浅色
FORCE_EDGES = (0.50, 0.60, 0.70, 0.78, 0.86, 0.94, 1.02, 1.10, 1.25, 1.50)   # fig_modes_flow_force 横轴分成这几段
LINEAR_PERCENT = 1.0           # 纵轴在 ±这么多 % 以内按线性画，之外按对数画


def example(data_dir, follow_dir):
    """用哪个团、哪个方向（同 follow_medium.mp4），和它在“音调跟着团走”的测试里的全部读数。"""
    plans, record = np.load(follow_dir / "PLANS.npz"), json.loads((follow_dir / "PLANS.json").read_text())
    measured, followed = np.load(follow_dir / "MEASURED.npz"), np.load(follow_dir / "FOLLOWED.npz")
    r = follow.read(followed, plans, measured)
    follow.halves(data_dir, follow_dir, plans, followed, r)
    both, tone = r["done"].all(axis=1), r["tone_Hz"][:, 1, :, :-1]
    medium = record["sizes"].index("medium")
    case, k = follow.typical(r, both & (tone != tone[..., :1]).any(axis=-1) & (plans["size"] == medium)[:, None])
    return dict(plans=plans, record=record, measured=measured, followed=followed, r=r, case=case, k=k)


def state(one, k, tone, amplitude, timing_rad, positions_m=None):
    """用这一组旋钮、在这些粒子位置上（不写 = 起点）算一次力。返回 dict：amplitude、timing_rad（旋钮）、centre_m、away_m（主要的团
    此刻的中心、每个粒子离它多远）、pressure（每个粒子处的声压，复数）、vibration、alone（每个粒子联立求解的、各振各的体积振动，
    复数）、velocity（声力想让每个粒子相对整团怎么动：沿、横，米每秒）、seesaw、seesaw_alone、rate_along、rate_across、rate_apart、
    rate_half。"""
    one.set_tone(float(tone))
    positions_m = one.positions_m if positions_m is None else positions_m
    force, vibration, alone = one.solve(amplitude, timing_rad, positions_m)
    centre_m = one.weights @ positions_m[one.inside]
    got = one.read(force, vibration, alone, positions_m[one.inside] - centre_m, one.axes[k])
    got["rate_apart"], got["rate_half"] = one.halves(force, positions_m[one.inside] - centre_m, one.axes[k])
    got.update(amplitude=amplitude, timing_rad=timing_rad, centre_m=centre_m, away_m=positions_m[one.inside] - centre_m,
               pressure=force["pressure_Pa"][one.inside], vibration=vibration[one.inside], alone=alone[one.inside],
               velocity=one.relative_velocity(force)[:, [1, 0]])
    return got


def at_start(one, k, tones):
    """起点那一刻、第 k 对喇叭、波谷压在团上，每个音调算一次力。返回 dict：state 的各项，第一维都是音调。"""
    out = {}
    for tone in tones:
        timing_rad, amplitude = next((c[3][0], c[4][0]) for c in one.commands(float(tone)) if c[:2] == (k, 1))
        for name, value in state(one, k, tone, amplitude, timing_rad).items():
            out.setdefault(name, []).append(value)
    return {name: np.array(values) for name, values in out.items()}


def phased(one, k, pressure, vibration, away_m):
    """把声压和振动对到同一个钟上：第 0 张 = 团沿连线方向前一半的声压最高的那一刻。返回 (这个钟的转角, 每个粒子的振动 ÷ 团里最大的
    （复数）)。乘上 exp(2πi × 一个周期里走到哪) 再取实部，就是那一刻的值。"""
    along = away_m @ np.array([one.axes[k][0], one.axes[k][1], 0.0])
    turn = np.exp(-1j * np.angle(one.weights @ (pressure * along)))
    return turn, vibration * turn / np.abs(vibration).max()


def arrows(velocity, longest_um, top):
    """箭头（微米）：方向 = 速度的方向，长短 = longest_um × √(速度 ÷ top)，最长 longest_um。velocity：粒子 × 2。"""
    speed = np.linalg.norm(velocity, axis=1)
    return velocity / np.maximum(speed, 1e-300)[:, None] * (longest_um * np.sqrt(np.minimum(speed / top, 1.0)))[:, None]


def framed(ax, middle, half):
    """一格画面：画到哪里、不要刻度、细框。"""
    ax.set_xlim(middle[0] - half, middle[0] + half)
    ax.set_ylim(middle[1] + half, middle[1] - half)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(True)
        side.set_linewidth(FRAME)
        side.set_color(INK)


def note(ax, words, x=0.04, y=0.96, ha="left", va="top"):
    """格子里的一句话，下面垫半透明的白底。"""
    ax.text(x, y, words, transform=ax.transAxes, ha=ha, va=va, fontsize=TEXT_PT, color=INK, linespacing=1.25, zorder=8,
            bbox=dict(boxstyle="square,pad=0.25", facecolor="white", alpha=LEGEND_ALPHA, edgecolor="none"))


def scale_bar(ax, middle, half):
    bar = next(length for length in (10, 20, 50, 100, 200) if length > 0.3 * half)
    ax.plot([middle[0] + 0.90 * half - bar, middle[0] + 0.90 * half], [middle[1] + 0.90 * half] * 2, color=INK, lw=1.4, solid_capstyle="butt", zorder=8)
    ax.text(middle[0] + 0.90 * half - bar / 2, middle[1] + 0.86 * half, f"{bar} µm", ha="center", va="bottom", fontsize=TEXT_PT, color=INK, zorder=8)


def particles(ax, offsets, radii_um, **kw):
    dots = EllipseCollection(2 * radii_um, 2 * radii_um, 0.0, units="xy", offsets=offsets, offset_transform=ax.transData, **kw)
    ax.add_collection(dots)
    return dots


def symlog(ax, ticks):
    """纵轴：±LINEAR_PERCENT 以内线性，之外对数。"""
    ax.set_yscale("symlog", linthresh=LINEAR_PERCENT, linscale=0.6)
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:g}".replace("-", "−") for t in ticks])
    ax.yaxis.set_minor_locator(plt.NullLocator())


def percent(value):
    """图上写的“一步变多少”：超过 ±100 % 的只写超过了（力 ÷ 阻力折出来的数，团挤紧以后其实缩不动）。"""
    return ("> +100 %" if value > 0 else "< −100 %") if abs(value) > 100 else f"{value:+.0f} %".replace("-", "−")


def block_arrows(ax, middle, half, axis, radii_um, shot, step_s):
    """声力想让团沿连线、横着连线各变多少：各一对粗箭头，朝外 = 变长（红），朝里 = 变短（蓝）；箭头一样长，只表示方向，
    大小写在每对箭头中靠画面右边的那一个旁边。"""
    flat, centre = shot["away_m"][:, [1, 0]] * 1e6, shot["centre_m"][[1, 0]] * 1e6
    for direction, name in ((np.array([axis[1], axis[0]]), "rate_along"), (np.array([axis[0], -axis[1]]), "rate_across")):
        change = 100 * step_s * shot[name]
        reach = (np.abs(flat @ direction) + radii_um).max() + ARROW_GAP_UM
        for side in sorted((1.0, -1.0), key=lambda side: side * direction[0]):        # 靠画面右边的那一个后画，数字写在它旁边
            near, far = centre + side * direction * reach, centre + side * direction * (reach + ARROW_UM)
            tail, tip = (near, far) if change > 0 else (far, near)
            ax.annotate("", xy=tip, xytext=tail, zorder=7, arrowprops=dict(arrowstyle="-|>", mutation_scale=7, lw=1.5, shrinkA=0, shrinkB=0,
                                                                          color=KNOB if change > 0 else MAIN))
        across = np.array([-direction[1], direction[0]])
        spot = min(((near + far) / 2 + sign * LABEL_OFF_UM * across for sign in (1.0, -1.0)), key=lambda p: np.abs(p - middle).max())
        ax.text(*spot, percent(change), ha="center", va="center", fontsize=TEXT_PT, color=INK, zorder=8)


def figure_flow(ex, one, shot, tones, discs, run, out_dir):
    """流程图（见本文件开头）。返回图上用到的数。"""
    plans, record, followed, r, case, k = (ex[name] for name in ("plans", "record", "followed", "r", "case", "k"))
    g = r["index"][0, k]                                                    # fixed 那一组
    axis, weights, step_s = plans["pair_axis"][k], one.weights, ex["step_s"]
    radii_um = one.start["radii_m"][one.inside] * 1e6
    first_frame = int(plans["step"][case]) * run.frames_per_step
    _, outline_along, outline_across = next(o for o in run.outlines(first_frame) if o[0] == plans["main_id"][case])
    own = r["dipole_Hz"][case, 0, k]                                        # 团此刻自己的跷跷板频率（每一步结束）
    used = int(np.abs(tones - r["tone_Hz"][case, 0, k, 0]).argmin())        # 用的音调
    jump = int(np.nanargmax(r["step_along"][case, 0, k]))                   # 变得最多的那一步
    moved = np.load(Path(ex["follow_dir"]) / "executions" / f"case_{case:03d}_{followed['groups'][g]}" / "outcome.npz")
    moments, tones_MHz = followed["moments"], followed["tones_Hz"] / 1e6
    after_ms = 1e3 * followed["times_s"][jump + 1]
    # 两个时刻：起点；音调不变走完变得最多的那一步以后（用下一步的旋钮、在那一刻的粒子位置上算一次力）
    start = {name: values[used] for name, values in shot.items()}
    later = state(one, k, tones[used], followed["amplitude_Pa_eq"][case, g, jump + 1], followed["timing_rad"][case, g, jump + 1],
                  moved["dense_positions_m"][moments[jump + 1]].astype(float))
    states = (start, later)
    flats = [(s["centre_m"] + s["away_m"])[:, [1, 0]] * 1e6 for s in states]
    # 画面：两个时刻的团和箭头都放得下，6 格用同一个范围
    everything = np.concatenate(flats + [np.column_stack([outline_along, outline_across])])
    middle = (everything.min(axis=0) + everything.max(axis=0)) / 2
    half = 0.5 * np.ptp(everything, axis=0).max() + radii_um.max() + 8.0
    for s, flat in zip(states, flats):
        for direction in (np.array([axis[1], axis[0]]), np.array([axis[0], -axis[1]])):
            reach = (np.abs((flat - s["centre_m"][[1, 0]] * 1e6) @ direction) + radii_um).max() + ARROW_GAP_UM + ARROW_UM
            for side in (1.0, -1.0):
                half = max(half, np.abs(s["centre_m"][[1, 0]] * 1e6 + side * direction * reach - middle).max() + 10.0)
    close = np.linspace(-half, half, 121)
    turns, swings, waves = [], [], []
    for s in states:
        turn, swing = phased(one, k, s["pressure"], s["vibration"], s["away_m"])
        waves.append(turn * pair_figures.pressure_wave(discs, record["pairs"][k], float(tones[used]), s["amplitude"], s["timing_rad"],
                                                       middle[0] + close, middle[1] + close, plans["centre_m"][case, 2]) / 1e3)
        swings.append(swing.real)
    top_kPa = float(np.ceil(max(np.abs(w).max() for w in waves)))

    tall, tile, wide = 4.10, 1.40, 1.62
    fig = plt.figure(figsize=(WIDTH_IN, tall))
    place = lambda x, y, w, h: fig.add_axes([x / WIDTH_IN, y / tall, w / WIDTH_IN, h / tall])
    columns = (0.06, 1.66, 3.78, 5.72)                                      # 四列的左边（第三列是曲线，前面留出纵轴的字）
    rows = (tall - 0.40 - tile, tall - 0.40 - 2 * tile - 0.42)
    letter = lambda name, x, y: fig.text(x / WIDTH_IN, (y + tile + 0.03) / tall, name, fontsize=8, fontweight="bold", ha="left", va="bottom", color=INK)
    axis_line = lambda ax: ax.plot(middle[0] + 4 * half * axis[1] * np.array([-1, 1]), middle[1] + 4 * half * axis[0] * np.array([-1, 1]), color=INK,
                                   lw=0.5, zorder=2)
    outline = lambda ax: ax.plot(outline_along, outline_across, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=6)
    shown = tones_MHz <= 2.85 * own[0] / 1e6
    gains = r["gain"][case, 0, k]
    for row, (y, s, flat, wave, swing, step, names) in enumerate(zip(rows, states, flats, waves, swings, (0, jump + 1), ("abcd", "efgh"))):
        # 这一刻的声压（团前一半的声压最高的那一刻）
        ax = place(columns[0], y, tile, tile)
        ax.imshow(wave.real, cmap=SIGNED_MAP, vmin=-top_kPa, vmax=top_kPa, interpolation="bilinear", zorder=0,
                  extent=(middle[0] - half, middle[0] + half, middle[1] + half, middle[1] - half))
        axis_line(ax)
        particles(ax, flat, radii_um, facecolors="none", edgecolors=INK, linewidths=0.4, zorder=5)
        framed(ax, middle, half)
        note(ax, "Start\nPressure at one moment" if not row else f"After {after_ms:.0f} ms at the\nsame frequency")
        letter(names[0], columns[0], y)
        if row:
            outline(ax)
            bar_ax = place(columns[0] + 0.20, y - 0.13, tile - 0.40, 0.07)
            fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-top_kPa, top_kPa), cmap=SIGNED_MAP), cax=bar_ax, orientation="horizontal",
                         ticks=[-top_kPa, 0, top_kPa]).set_label("Pressure (kPa)", labelpad=1)
            bar_ax.set_xticklabels([f"−{top_kPa:g}", "0", f"{top_kPa:g}"])
            bar_ax.tick_params(length=2)
        else:
            scale_bar(ax, middle, half)
        # 每个粒子同一刻是胀还是缩
        ax = place(columns[1], y, tile, tile)
        axis_line(ax)
        particles(ax, flat, radii_um, array=swing, cmap=SWING, norm=plt.Normalize(-1, 1), edgecolors=INK, linewidths=0.3, zorder=5)
        framed(ax, middle, half)
        front = weights @ (swing * (s["away_m"] @ np.array([axis[0], axis[1], 0.0]) > 0))
        if not row:
            note(ax, "Volume change of each\nparticle, same moment")
        note(ax, f"{'Shrunk' if front < 0 else 'Swollen'} where the\npressure is high", y=0.04, va="bottom")
        letter(names[1], columns[1], y)
        if row:
            outline(ax)
            bar_ax = place(columns[1] + 0.20, y - 0.13, tile - 0.40, 0.07)
            fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-1, 1), cmap=SWING), cax=bar_ax, orientation="horizontal", ticks=[-1, 0, 1])
            bar_ax.set_xticklabels(["Most shrunk", "0", "Most swollen"])
            bar_ax.tick_params(length=2)
        # 响应随音调怎么变；竖线 = 用的音调，圈 = 团此刻自己的跷跷板频率
        ax = place(columns[2], y + 0.30, wide, tile - 0.30)
        if row:
            ax.plot(tones_MHz[shown], gains[0][shown], color=GREY, lw=1.0, zorder=2)
            ax.text(own[0] / 1e6 + 0.10, 0.4 * np.nanmax(gains[0]), "Start", ha="left", va="center", fontsize=TEXT_PT, color=GREY)
        ax.plot(tones_MHz[shown], gains[step][shown], color=MAIN, lw=1.4, zorder=3)
        ax.plot([own[step] / 1e6], [np.nanmax(gains[step])], "o", ms=4, mfc="white", mec=MAIN, mew=1.0, zorder=4)
        ax.axvline(tones[used] / 1e6, color=INK, lw=0.8, zorder=1)
        ax.set_xlim(tones_MHz[shown][0], tones_MHz[shown][-1])
        ax.set_ylim(0, 1.12 * np.nanmax(gains[[0, jump + 1]][:, shown]))
        ax.set_xlabel("Frequency (MHz)", labelpad=1)
        ax.set_ylabel("Dipole vibration:\ncluster / bubbles alone", labelpad=2)
        ax.set_yticks([0, 4, 8, 12])
        ratio = tones[used] / own[step]
        ax.text(0.99, 0.97, f"Frequency in use =\n{ratio:.2f} × dipole-mode\nfrequency ({'below' if ratio < 1 else 'above'})", transform=ax.transAxes,
                ha="right", va="top", fontsize=TEXT_PT, color=INK, linespacing=1.25)
        letter(names[2], columns[2] - 0.50, y)
        if not row:
            ax.legend(handles=[Line2D([], [], color=INK, lw=0.8, label="Frequency in use"),
                               Line2D([], [], color=MAIN, marker="o", ms=4, mfc="white", mew=1.0, lw=0, label="Dipole-mode frequency of the cluster")],
                      loc="lower left", bbox_to_anchor=(-0.22, 1.01), borderaxespad=0.0, fontsize=TEXT_PT, handlelength=1.3, labelspacing=0.2)
        # 声力想让团怎么变
        ax = place(columns[3], y, tile, tile)
        axis_line(ax)
        particles(ax, flat, radii_um, facecolors=PALE, edgecolors="white", linewidths=0.2, zorder=4)
        block_arrows(ax, middle, half, axis, radii_um, s, step_s)
        framed(ax, middle, half)
        if not row:
            note(ax, "Sound force alone:\nchange in one step")
        letter(names[3], columns[3], y)
        if row:
            outline(ax)
            ax.legend(handles=[Line2D([], [], color=KNOB, marker=">", ms=3, lw=1.5, label="Longer"),
                               Line2D([], [], color=MAIN, marker=">", ms=3, lw=1.5, label="Shorter")],
                      loc="upper center", bbox_to_anchor=(0.5, -0.03), borderaxespad=0.0, ncol=2, fontsize=TEXT_PT, handlelength=1.3, columnspacing=1.2)
        # 一行里的三个箭头
        for x in (columns[0] + tile + 0.03, columns[1] + tile + 0.03, columns[2] + wide + 0.09):
            fig.add_artist(FancyArrowPatch((x / WIDTH_IN, (y + tile / 2) / tall), ((x + 0.15) / WIDTH_IN, (y + tile / 2) / tall), transform=fig.transFigure,
                                           arrowstyle="-|>", mutation_scale=8, lw=1.0, color=INK))
    # 从第一行末尾绕回第二行开头的箭头：音调不变走了这么久
    turn_y, left_x, right_x = rows[0] - 0.25, columns[0] + tile / 2, columns[3] + tile / 2
    fig.add_artist(Line2D([right_x / WIDTH_IN, right_x / WIDTH_IN, left_x / WIDTH_IN], [(rows[0] - 0.03) / tall, turn_y / tall, turn_y / tall],
                          transform=fig.transFigure, color=INK, lw=1.0, solid_joinstyle="miter"))
    fig.add_artist(FancyArrowPatch((left_x / WIDTH_IN, turn_y / tall), (left_x / WIDTH_IN, (rows[1] + tile + 0.02) / tall), transform=fig.transFigure,
                                   arrowstyle="-|>", mutation_scale=8, lw=1.0, color=INK, shrinkA=0, shrinkB=0))
    fig.text((columns[1] + tile / 2) / WIDTH_IN, (turn_y + 0.03) / tall,
             f"Frequency held at {tones[used] / 1e6:.2f} MHz for {jump + 1} steps ({after_ms:.0f} ms): the cluster is pulled apart",
             ha="center", va="bottom", fontsize=TEXT_PT, color=INK)
    style.save(fig, out_dir, "fig_modes_flow")
    plt.close(fig)
    lag = lambda s: float(-np.degrees(np.angle(s["seesaw"] / s["seesaw_alone"])))
    per_step = lambda s: {name: float(100 * step_s * s[name]) for name in ("rate_along", "rate_across", "rate_apart", "rate_half")}
    return dict(frequency_in_use_MHz=float(tones[used] / 1e6), own_dipole_MHz_at_start=float(own[0] / 1e6), largest_step=jump,
                time_after_ms=float(after_ms), own_dipole_MHz_after=float(own[jump + 1] / 1e6), pressure_colour_top_kPa=top_kPa,
                view_half_um=float(half), lag_behind_bubbles_alone_deg=dict(start=lag(start), after=lag(later)),
                sound_force_alone_per_step_percent=dict(start=per_step(start), after=per_step(later)),
                real_change_by_then_percent=dict(along=float(r["along_only"][case, 0, k, jump + 1]), two_halves_apart=float(r["apart"][case, 0, k, jump + 1]),
                                                 each_half_own_length=float(r["half"][case, 0, k, jump + 1]),
                                                 middle_share_over_start=float(r["middle"][case, 0, k, jump + 1])),
                in_the_largest_step_percent=dict(along=float(r["step_along"][case, 0, k, jump]), two_halves_apart=float(r["step_apart"][case, 0, k, jump]),
                                                 each_half_own_length=float(r["step_half"][case, 0, k, jump]),
                                                 middle_share_change_over_start_share=float(r["step_middle"][case, 0, k, jump])))


def by_ratio(halves, step_s, cases):
    """HALVES.npz 的这些起点 × 8 个方向 × 全部音调，按“音调 ÷ 团自己的跷跷板频率”分段：声力想让两半相隔的距离、每一半自己的长短
    一步各变多少（%）。"""
    ratio = halves["tones_Hz"] / halves["dipole_Hz"][cases][..., None]
    apart, half = 100 * step_s * halves["rate_apart"][cases], 100 * step_s * halves["rate_half"][cases]
    rows = []
    for low, high in zip(FORCE_EDGES[:-1], FORCE_EDGES[1:]):
        pick = (ratio >= low) & (ratio < high)
        rows.append(dict(ratio_from=low, ratio_to=high, evaluations=int(pick.sum()), ratio_median=float(np.median(ratio[pick])),
                         two_halves_apart_percent_per_step=spread_of(apart[pick]), each_half_own_length_percent_per_step=spread_of(half[pick]),
                         along_percent_per_step=spread_of(100 * step_s * halves["rate_along"][cases][pick]),
                         across_percent_per_step=spread_of(100 * step_s * halves["rate_across"][cases][pick]),
                         share_two_halves_pushed_apart=float((apart[pick] > 0).mean()), share_each_half_lengthened=float((half[pick] > 0).mean()),
                         share_apart_while_each_half_shortened=float(((apart[pick] > 0) & (half[pick] < 0)).mean())))
    return rows


def figure_force(halves, record, step_s, out_dir):
    """全部起点 × 方向：声力想让两半相隔的距离（红）、每一半自己的长短（蓝）一步各变多少，随音调 ÷ 团自己的跷跷板频率怎么变。
    线 = 每一段的中位数，带 = 中间一半。返回每一段的数（全部、小、中、大）。"""
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    fig.subplots_adjust(left=0.17, right=0.97, top=0.86, bottom=0.17)
    rows = by_ratio(halves, step_s, slice(None))
    across = [row["ratio_median"] for row in rows]
    ax.axhline(0, color=INK, lw=0.5, zorder=1)
    ax.axvline(1, color=INK, lw=0.5, ls=(0, (3, 2)), zorder=1)
    for colour, key in zip(HALF_COLOURS, ("two_halves_apart_percent_per_step", "each_half_own_length_percent_per_step")):
        ax.fill_between(across, [row[key]["p25"] for row in rows], [row[key]["p75"] for row in rows], color=colour, alpha=0.18, lw=0, zorder=2)
        ax.plot(across, [row[key]["median"] for row in rows], color=colour, lw=1.4, marker="o", ms=3.2, mec=INK, mew=0.25, zorder=3)
    ax.set_xlim(FORCE_EDGES[0], FORCE_EDGES[-1])
    ax.set_xlabel("Frequency / dipole-mode frequency of the cluster")
    ax.set_ylabel("Change the sound force alone\nwould make in one step (%)")
    ax.legend(handles=[Line2D([], [], color=HALF_COLOURS[0], lw=1.4, marker="o", ms=3.2, mec=INK, mew=0.25, label="Distance between the two halves"),
                       Line2D([], [], color=HALF_COLOURS[1], lw=1.4, marker="o", ms=3.2, mec=INK, mew=0.25, label="Length of each half")],
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=1, fontsize=6, handlelength=1.8, handletextpad=0.4, borderaxespad=0.2, labelspacing=0.25)
    style.save(fig, out_dir, "fig_modes_flow_force")
    plt.close(fig)
    return dict(all=rows, **{size: by_ratio(halves, step_s, halves["size"] == n) for n, size in enumerate(record["sizes"])})


def along_run(ex, one):
    """沿着真实的 10 步、两种做法各自每一步开始那一刻：用这一步的旋钮、在那一刻的粒子位置上算一次力，声力想让团一步变多少（%），
    和这一步里团真的变了多少（%）放在一起。返回每种做法一个 dict（每项 10 个数）。"""
    followed, r, case, k = (ex[name] for name in ("followed", "r", "case", "k"))
    out = {}
    for a, arm in enumerate(ARMS):
        g = r["index"][a, k]
        moved = np.load(Path(ex["follow_dir"]) / "executions" / f"case_{case:03d}_{followed['groups'][g]}" / "outcome.npz")
        rows = [state(one, k, r["tone_Hz"][case, a, k, n], followed["amplitude_Pa_eq"][case, g, n], followed["timing_rad"][case, g, n],
                      moved["dense_positions_m"][moment].astype(float)) for n, moment in enumerate(followed["moments"][:-1])]
        out[arm] = dict(frequency_MHz=[float(v) for v in r["tone_Hz"][case, a, k, :-1] / 1e6],
                        frequency_over_own_dipole_at_step_start=[float(v) for v in r["tone_over"][case, a, k]],
                        lag_behind_bubbles_alone_deg=[float(-np.degrees(np.angle(row["seesaw"] / row["seesaw_alone"]))) for row in rows],
                        sound_force_alone_per_step_percent={name: [float(100 * ex["step_s"] * row[name]) for row in rows]
                                                            for name in ("rate_along", "rate_across", "rate_apart", "rate_half")},
                        real_change_in_the_step_percent=dict(along=[float(v) for v in r["step_along"][case, a, k]],
                                                             two_halves_apart=[float(v) for v in r["step_apart"][case, a, k]],
                                                             each_half_own_length=[float(v) for v in r["step_half"][case, a, k]]))
    return out


def movie_sweep(ex, one, shot, tones, discs, run, path):
    """起点那一刻把音调扫一遍的动画（见本文件开头）。"""
    plans, record, r, case, k = (ex[name] for name in ("plans", "record", "r", "case", "k"))
    axis, centre = plans["pair_axis"][k], plans["centre_m"][case, [1, 0]] * 1e6
    flat, radii_um = one.positions_m[one.inside][:, [1, 0]] * 1e6, one.start["radii_m"][one.inside] * 1e6
    first_frame = int(plans["step"][case]) * run.frames_per_step
    _, outline_along, outline_across = next(o for o in run.outlines(first_frame) if o[0] == plans["main_id"][case])
    half = 0.5 * max(np.ptp(outline_along), np.ptp(outline_across)) + 22.0
    own = r["dipole_Hz"][case, 0, k, 0]
    close = np.linspace(-half, half, 121)
    waves, swings = [], []
    for n, tone in enumerate(tones):
        turn, swing = phased(one, k, shot["pressure"][n], shot["vibration"][n], one.away_m)
        waves.append(turn * pair_figures.pressure_wave(discs, record["pairs"][k], float(tone), shot["amplitude"][n], shot["timing_rad"][n],
                                                       centre[0] + close, centre[1] + close, plans["centre_m"][case, 2]) / 1e3)
        swings.append(swing)
    top_kPa = float(np.ceil(max(np.abs(w).max() for w in waves)))
    gain = np.abs(shot["seesaw"] / shot["seesaw_alone"])
    apart, each = 100 * ex["step_s"] * shot["rate_apart"], 100 * ex["step_s"] * shot["rate_half"]

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=DPI)
    place = lambda x, y, w, h: fig.add_axes([x / WIDTH_IN, y / HEIGHT_IN, w / WIDTH_IN, h / HEIGHT_IN])
    tile = 3.30
    ax = place(0.05, HEIGHT_IN - 0.05 - tile, tile, tile)
    field = ax.imshow(waves[0].real, cmap=SIGNED_MAP, vmin=-top_kPa, vmax=top_kPa, interpolation="bilinear", zorder=0,
                      extent=(centre[0] - half, centre[0] + half, centre[1] + half, centre[1] - half))
    ax.plot(centre[0] + 4 * half * axis[1] * np.array([-1, 1]), centre[1] + 4 * half * axis[0] * np.array([-1, 1]), color=INK, lw=0.5, zorder=2)
    dots = particles(ax, flat, radii_um, array=swings[0].real, cmap=SWING, norm=plt.Normalize(-1, 1), edgecolors=INK, linewidths=0.3, zorder=5)
    push = [arrows(shot["velocity"][n], ARROW_SHARE * 2 * half, np.linalg.norm(shot["velocity"][n], axis=1).max()) for n in range(len(tones))]
    quiver = ax.quiver(flat[:, 0], flat[:, 1], push[0][:, 0], push[0][:, 1], angles="xy", scale_units="xy", scale=1, color=INK, width=0.0045,
                       headwidth=3.4, headlength=3.8, headaxislength=3.4, zorder=6)
    framed(ax, centre, half)
    keys = [Line2D([], [], color=KNOB, marker="o", ms=4, mec=INK, mew=0.3, lw=0, label="Particle of the main cluster, swollen"),
            Line2D([], [], color=MAIN, marker="o", ms=4, mec=INK, mew=0.3, lw=0, label="Particle of the main cluster, shrunk"),
            Line2D([], [], color=INK, marker=">", ms=3, lw=0.9, label="Force on the particle, relative to the cluster\n(rescaled at each frequency)"),
            Line2D([], [], color=INK, lw=0.5, label=f"Pair axis {record['pair_axis_deg'][k]:.0f}°")]
    ax.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.02, 0.98), frameon=True, fancybox=False, facecolor="white", framealpha=LEGEND_ALPHA,
              edgecolor="none", borderpad=0.4, labelspacing=0.3, handletextpad=0.5, handlelength=1.3, borderaxespad=0.0, fontsize=TEXT_PT)
    where = dict(x=0.98, y=0.02, s="", transform=ax.transAxes, ha="right", va="bottom", fontsize=TEXT_PT, linespacing=1.25)
    words = ax.text(color=INK, zorder=8, bbox=dict(facecolor="white", edgecolor="none", alpha=LEGEND_ALPHA, pad=1.5), **where)
    bar = next(length for length in (10, 20, 50, 100, 200) if length > 0.15 * half)
    below = (HEIGHT_IN - 0.05 - tile - 0.14) / HEIGHT_IN
    fig.add_artist(Line2D([0.05 / WIDTH_IN, (0.05 + bar * tile / (2 * half)) / WIDTH_IN], [below, below], transform=fig.transFigure, color=INK, lw=1.4,
                          solid_capstyle="butt"))
    fig.text((0.05 + bar * tile / (2 * half) + 0.06) / WIDTH_IN, below, f"{bar} µm", ha="left", va="center", fontsize=TEXT_PT, color=INK)
    bar_ax = place(0.05 + 1.40, HEIGHT_IN - 0.05 - tile - 0.20, tile - 1.50, 0.08)
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-top_kPa, top_kPa), cmap=SIGNED_MAP), cax=bar_ax, orientation="horizontal",
                 ticks=[-top_kPa, 0, top_kPa]).set_label("Pressure at this moment (kPa)", labelpad=1)
    bar_ax.set_xticklabels([f"−{top_kPa:g}", "0", f"{top_kPa:g}"])
    bar_ax.tick_params(length=2)

    left, wide = 0.05 + tile + 0.72, WIDTH_IN - 0.12 - (0.05 + tile + 0.72)
    top = place(left, 2.30, wide, 1.28)
    top.plot(tones / 1e6, gain, color=MAIN, lw=1.4, zorder=3)
    top.axvline(own / 1e6, color=INK, lw=0.5, ls=(0, (3, 2)), zorder=1)
    spot = [top.plot([], [], "o", ms=5, mfc="white", mec=INK, mew=1.0, zorder=5)[0]]
    top.set_xlim(tones[0] / 1e6, tones[-1] / 1e6)
    top.set_ylim(0, 1.1 * gain.max())
    top.set_xticklabels([])
    top.set_ylabel("Dipole vibration of the cluster /\nsame bubbles alone", labelpad=2)
    low = place(left, 0.62, wide, 1.50)
    low.axhline(0, color=INK, lw=0.5, zorder=1)
    low.axvline(own / 1e6, color=INK, lw=0.5, ls=(0, (3, 2)), zorder=1)
    for colour, values in zip(HALF_COLOURS, (apart, each)):
        low.plot(tones / 1e6, values, color=colour, lw=1.4, zorder=3)
        spot.append(low.plot([], [], "o", ms=5, mfc="white", mec=colour, mew=1.0, zorder=5)[0])
    symlog(low, [-100, -10, -1, 0, 1, 10, 100])
    low.set_xlim(tones[0] / 1e6, tones[-1] / 1e6)
    low.set_xlabel("Frequency (MHz)", labelpad=1)
    low.set_ylabel("What the sound force alone\nwould do in one step (%)", labelpad=2)
    top.legend(handles=[Line2D([], [], color=INK, lw=0.5, ls=(0, (3, 2)), label="Dipole-mode frequency of the cluster"),
                        Line2D([], [], color=HALF_COLOURS[0], lw=1.4, label="Distance between the two halves"),
                        Line2D([], [], color=HALF_COLOURS[1], lw=1.4, label="Length of each half")],
               loc="lower left", bbox_to_anchor=(0.0, 1.02), borderaxespad=0.0, ncol=1, fontsize=TEXT_PT, handlelength=1.6, labelspacing=0.25)
    stamp = fig.text(1 - 0.12 / WIDTH_IN, 1 - 0.06 / HEIGHT_IN, "", ha="right", va="top", fontsize=TEXT_PT, color=INK)

    def show(frame):
        n, turn = frame // FRAMES_PER_TONE, np.exp(2j * np.pi * (frame % FRAMES_PER_TONE) / FRAMES_PER_TONE)
        now = (swings[n] * turn).real
        field.set_data((waves[n] * turn).real)
        dots.set_array(now)
        dots._widths = dots._heights = 0.5 * 2 * radii_um * (1 + PULSE * now)     # EllipseCollection 存的是半轴长
        quiver.set_UVC(push[n][:, 0], push[n][:, 1])
        words.set_text(f"{tones[n] / 1e6:.2f} MHz = {tones[n] / own:.2f} × dipole-mode frequency of the cluster\nSound force alone, in one step: "
                       f"two halves apart {percent(apart[n])},\neach half {percent(each[n])}")
        for mark, values in zip(spot, (gain, apart, each)):
            mark.set_data([tones[n] / 1e6], [values[n]])
        stamp.set_text(f"t = {(frame % FRAMES_PER_TONE) / FRAMES_PER_TONE:.2f} acoustic periods")

    writer = FFMpegWriter(fps=SWEEP_FRAMES_PER_SECOND, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "16"])
    with writer.saving(fig, str(path), dpi=DPI):
        for frame in range(FRAMES_PER_TONE * len(tones)):
            show(frame)
            writer.grab_frame()
    show(FRAMES_PER_TONE * int(np.abs(tones - r["tone_Hz"][case, 0, k, 0]).argmin()))
    fig.savefig(path.with_suffix(".png"), dpi=600)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    print("saved", path)
    return dict(frequencies_MHz=[float(t / 1e6) for t in tones], frequency_over_own_dipole=[float(t / own) for t in tones],
                gain=[float(v) for v in gain], two_halves_apart_percent_per_step=[float(v) for v in apart],
                each_half_own_length_percent_per_step=[float(v) for v in each],
                lag_behind_bubbles_alone_deg=[float(v) for v in -np.degrees(np.angle(shot["seesaw"] / shot["seesaw_alone"]))],
                pressure_colour_top_kPa=top_kPa)


def movie_run(ex, one, discs, run, path):
    """真实的 10 步、两种做法的动画（见本文件开头）。"""
    plans, record, followed, r, case, k = (ex[name] for name in ("plans", "record", "followed", "r", "case", "k"))
    axis, centre = plans["pair_axis"][k], plans["centre_m"][case, [1, 0]] * 1e6
    inside, radii_um = one.inside, run.radii_m * 1e6
    first_frame = int(plans["step"][case]) * run.frames_per_step
    _, outline_along, outline_across = next(o for o in run.outlines(first_frame) if o[0] == plans["main_id"][case])
    groups = [str(followed["groups"][g]) for g in r["index"][:, k]]
    moved = [np.load(Path(ex["follow_dir"]) / "executions" / f"case_{case:03d}_{group}" / "outcome.npz") for group in groups]
    times_ms, moments = moved[0]["dense_times_s"] * 1e3, followed["moments"]
    steps = len(moments) - 1
    frames = list(range(0, len(times_ms), MOVIE_EVERY))
    trail = np.concatenate([m["dense_positions_m"][:, inside][:, :, [1, 0]].reshape(-1, 2) * 1e6 for m in moved]
                           + [np.column_stack([outline_along, outline_across])])
    middle = (trail.min(axis=0) + trail.max(axis=0)) / 2
    half = 0.5 * np.ptp(trail, axis=0).max() + radii_um.max() + 34.0
    close = np.linspace(-half, half, 81)
    tone_Hz, dipole_MHz = r["tone_Hz"][case, :, k], r["dipole_Hz"][case, :, k] / 1e6
    # 每一张画面：用这一步的旋钮、在这一刻的粒子位置上算一次力（一种做法算完再算另一种，音调少换几次）
    pushes = []
    for a in range(len(ARMS)):
        g, rows = r["index"][a, k], []
        for frame in frames:
            n = min(int(np.searchsorted(moments, frame, side="right") - 1), steps - 1)
            one.set_tone(float(tone_Hz[a, n]))
            force, _, _ = one.solve(followed["amplitude_Pa_eq"][case, g, n], followed["timing_rad"][case, g, n],
                                    moved[a]["dense_positions_m"][frame].astype(float))
            rows.append(one.relative_velocity(force)[:, [1, 0]])
        pushes.append(np.array(rows))
    fastest = float(np.percentile(np.linalg.norm(np.concatenate(pushes), axis=-1), 99))

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=DPI)
    place = lambda x, y, w, h: fig.add_axes([x / WIDTH_IN, y / HEIGHT_IN, w / WIDTH_IN, h / HEIGHT_IN])
    tile, pitch = 2.34, 2.40
    tiles = []
    for a, m in enumerate(moved):
        g = r["index"][a, k]
        ax = place(0.04 + a * pitch, HEIGHT_IN - 0.04 - tile, tile, tile)
        fields, made = [], {}
        for n in range(steps):
            tone = float(tone_Hz[a, n])
            if tone not in made:
                made[tone] = pair_figures.pressure_map(discs, record["pairs"][k], tone, followed["amplitude_Pa_eq"][case, g, n],
                                                       followed["timing_rad"][case, g, n], middle[0] + close, middle[1] + close,
                                                       plans["centre_m"][case, 2]) / 1e3
            fields.append(made[tone])
        field = ax.imshow(fields[0], cmap=FIELD_MAP, vmin=0, vmax=PRESSURE_TOP_KPA, interpolation="bilinear", zorder=0,
                          extent=(middle[0] - half, middle[0] + half, middle[1] + half, middle[1] - half))
        ax.plot(centre[0] + 4 * half * axis[1] * np.array([-1, 1]), centre[1] + 4 * half * axis[0] * np.array([-1, 1]), color=INK, lw=0.5, zorder=2)
        ax.plot(outline_along, outline_across, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=4)
        dots = particles(ax, np.zeros((len(radii_um), 2)), radii_um, facecolors=np.where(inside, MAIN, GREY), edgecolors="white", linewidths=0.25, zorder=5)
        start = m["dense_positions_m"][0][inside][:, [1, 0]] * 1e6
        quiver = ax.quiver(start[:, 0], start[:, 1], start[:, 0] * 0, start[:, 1] * 0, angles="xy", scale_units="xy", scale=1, color=INK, width=0.0055,
                           headwidth=3.4, headlength=3.8, headaxislength=3.4, zorder=6)
        keys = [[Line2D([], [], color=MAIN, marker="o", ms=3.5, lw=0, label="Main cluster"),
                 Line2D([], [], color=INK, marker=">", ms=3, lw=0.9, label="Force on the particle,\nrelative to the cluster")],
                [Line2D([], [], color=INK, lw=0.7, ls=(0, (3, 2)), label="Start outline"),
                 Line2D([], [], color=INK, lw=0.5, label=f"Pair axis {record['pair_axis_deg'][k]:.0f}°")]][a]
        options = dict(handles=keys, title=TILE_WORDS[a], title_fontsize=TEXT_PT, alignment="left", loc="upper left", bbox_to_anchor=(0.03, 0.97),
                       fancybox=False, facecolor="white", edgecolor="none", borderpad=0.4, labelspacing=0.3, handletextpad=0.5, handlelength=1.3,
                       borderaxespad=0.0, fontsize=TEXT_PT)
        ax.add_artist(ax.legend(frameon=True, framealpha=LEGEND_ALPHA, **options))
        ax.legend(frameon=False, **options).set_zorder(9)
        where = dict(x=0.97, y=0.03, s="", transform=ax.transAxes, ha="right", va="bottom", fontsize=TEXT_PT, linespacing=1.25)
        words = (ax.text(color="none", zorder=1, bbox=dict(facecolor="white", edgecolor="none", alpha=LEGEND_ALPHA, pad=1.5), **where),
                 ax.text(color=INK, zorder=9, **where))
        framed(ax, middle, half)
        tiles.append((field, fields, dots, m["dense_positions_m"], quiver, words))
    bar = next(length for length in (20, 50, 100, 200) if length > 0.3 * half)
    below = (HEIGHT_IN - 0.04 - tile - 0.12) / HEIGHT_IN
    fig.add_artist(Line2D([0.04 / WIDTH_IN, (0.04 + bar * tile / (2 * half)) / WIDTH_IN], [below, below], transform=fig.transFigure, color=INK, lw=1.4,
                          solid_capstyle="butt"))
    fig.text((0.04 + bar * tile / (2 * half) + 0.06) / WIDTH_IN, below, f"{bar} µm", ha="left", va="center", fontsize=TEXT_PT, color=INK)
    bar_ax = place(0.04 + pitch, HEIGHT_IN - 0.04 - tile - 0.16, tile, 0.08)
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, PRESSURE_TOP_KPA), cmap=FIELD_MAP), cax=bar_ax, orientation="horizontal",
                 ticks=[0, 4, 8, 12]).set_label("Pressure amplitude (kPa)", labelpad=1)
    bar_ax.tick_params(length=2)

    left = 0.04 + 2 * pitch + 0.50
    wide = WIDTH_IN - 0.10 - left
    step_ms = followed["times_s"] * 1e3
    ax = place(left, 2.20, wide, 1.02)
    for a in range(len(ARMS)):
        ax.plot(step_ms, dipole_MHz[a], color=ARM_COLOURS[a], lw=1.2, marker="o", ms=2.4, zorder=3 + a)
        ax.step(step_ms, np.append(tone_Hz[a, :-1], tone_Hz[a, -2]) / 1e6, where="post", color=ARM_COLOURS[a], lw=1.2, ls=(0, (3, 1.5)), zorder=3 + a)
    cursors = [ax.axvline(0, color=INK, lw=0.8, zorder=6)]
    ax.set_xlim(times_ms[0], times_ms[-1])
    ax.set_xticklabels([])
    ax.set_ylabel("Frequency (MHz)", labelpad=2)
    ax.legend(handles=[Line2D([], [], color=ARM_COLOURS[0], lw=1.2, label="Fixed"), Line2D([], [], color=ARM_COLOURS[1], lw=1.2, label="Follows"),
                       Line2D([], [], color=INK, lw=1.2, marker="o", ms=2.4, label="Dipole-mode frequency\nof the cluster now"),
                       Line2D([], [], color=INK, lw=1.2, ls=(0, (3, 1.5)), label="Frequency in use")],
              loc="lower left", bbox_to_anchor=(-0.22, 1.03), borderaxespad=0.0, ncol=2, fontsize=TEXT_PT, handlelength=1.6, labelspacing=0.25,
              columnspacing=0.8)
    ax = place(left, 0.46, wide, 1.22)
    ax.axhline(0, color=GREY, lw=0.6, zorder=1)
    for a in range(len(ARMS)):
        ax.plot(step_ms, r["apart"][case, a, k], color=ARM_COLOURS[a], lw=1.2, marker="o", ms=2.4, zorder=3 + a)
        ax.plot(step_ms, r["half"][case, a, k], color=ARM_COLOURS[a], lw=1.2, ls=(0, (1, 1.2)), zorder=3 + a)
    cursors.append(ax.axvline(0, color=INK, lw=0.8, zorder=6))
    ax.set_xlim(times_ms[0], times_ms[-1])
    ax.set_xlabel("Time (ms)", labelpad=1)
    ax.set_ylabel("Change since the start (%)", labelpad=2)
    ax.legend(handles=[Line2D([], [], color=INK, lw=1.2, marker="o", ms=2.4, label="Distance between the two halves"),
                       Line2D([], [], color=INK, lw=1.2, ls=(0, (1, 1.2)), label="Length of each half")],
              loc="lower left", bbox_to_anchor=(-0.22, 1.03), borderaxespad=0.0, ncol=1, fontsize=TEXT_PT, handlelength=1.6, labelspacing=0.25)
    stamp = fig.text(1 - 0.10 / WIDTH_IN, 1 - 0.06 / HEIGHT_IN, "", ha="right", va="top", fontsize=TEXT_PT, color=INK)

    def show(index):
        frame = frames[index]
        used = min(int(np.searchsorted(moments, frame, side="right") - 1), steps - 1)
        for a, (field, fields, dots, positions_m, quiver, words) in enumerate(tiles):
            now = positions_m[frame][:, [1, 0]] * 1e6
            field.set_data(fields[used])
            dots.set_offsets(now)
            push = arrows(pushes[a][index], ARROW_SHARE * 2 * half, fastest)
            quiver.set_offsets(now[inside])
            quiver.set_UVC(push[:, 0], push[:, 1])
            for word in words:
                word.set_text(f"In use: {tone_Hz[a, used] / 1e6:.2f} MHz = {r['tone_over'][case, a, k, used]:.2f} ×\ndipole-mode frequency at step start")
        stamp.set_text(f"t = {times_ms[frame]:.0f} ms")
        for cursor in cursors:
            cursor.set_xdata([times_ms[frame], times_ms[frame]])

    writer = FFMpegWriter(fps=RUN_FRAMES_PER_SECOND, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "16"])
    with writer.saving(fig, str(path), dpi=DPI):
        for index in list(range(len(frames))) + [len(frames) - 1] * HOLD_FRAMES:
            show(index)
            writer.grab_frame()
    fig.savefig(path.with_suffix(".png"), dpi=600)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    print("saved", path)
    return dict(groups=groups, arrow_longest_at_um_per_s=1e6 * fastest, frames=len(frames),
                frequency_MHz_by_step=[[float(v) for v in row[:-1]] for row in tone_Hz / 1e6],
                two_halves_apart_percent_by_step=[[float(v) for v in row] for row in r["apart"][case, :, k]],
                each_half_own_length_percent_by_step=[[float(v) for v in row] for row in r["half"][case, :, k]])


def main(site_json, data_dir, follow_dir, flow_dir, out_dir, movies="yes"):
    style.use_arial()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    data_dir, follow_dir, flow_dir, out_dir = Path(data_dir), Path(follow_dir), Path(flow_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ex = example(data_dir, follow_dir)
    plans, record, case, k = ex["plans"], ex["record"], ex["case"], ex["k"]
    ex.update(follow_dir=str(follow_dir), step_s=float(np.diff(ex["followed"]["times_s"])[0]))
    run = Run(data_dir / "runs" / f"run_{plans['seed'][case]:06d}")
    discs = helmet.load_discs(HERE / run.cfg["helmet"]["file"])
    one = spectrum.Start(site_json, data_dir, follow_dir, case)
    own = ex["r"]["dipole_Hz"][case, 0, k, 0]
    tones = one.tones[(one.tones >= SWEEP_SPAN[0] * own - 1.0) & (one.tones <= SWEEP_SPAN[1] * own + 1.0)]
    shot = at_start(one, k, tones)
    halves = np.load(flow_dir / "HALVES.npz")
    summary = dict(cluster=dict(case=int(case), seed=int(plans["seed"][case]), step=int(plans["step"][case]), size=record["sizes"][int(plans["size"][case])],
                                particles=int(one.inside.sum()), bubbles=int(one.bubbles[one.inside].sum()), pair_axis_deg=float(record["pair_axis_deg"][k])),
                   fig_modes_flow=figure_flow(ex, one, shot, tones, discs, run, out_dir),
                   fig_modes_flow_force=figure_force(halves, record, ex["step_s"], out_dir),
                   along_the_run=along_run(ex, one),
                   use="per_step：声力 ÷ 阻力按一步（0.102 秒）折成的 %（不管接触和粘力，是这一刻力想让团怎么变；团是挤紧的，几样都是负的"
                       "不等于团会缩，要看它们之间差多少）；rate_apart / two_halves_apart = 沿连线方向从中心把团分成两半，两半的中心相隔的距离；"
                       "rate_half / each_half_own_length = 每一半自己沿连线方向的长短；lag = 整团两半反着振的节拍比同一批泡各振各的慢了多少度"
                       "（慢过 90° = 音调在团自己的跷跷板频率上面）；after = 音调不变、走完变得最多的那一步以后的那一刻。",
                   follow_dir=str(follow_dir), flow_dir=str(flow_dir))
    if movies == "yes":
        summary["modes_flow_sweep"] = movie_sweep(ex, one, shot, tones, discs, run, out_dir / "modes_flow_sweep.mp4")
        summary["modes_flow_run"] = movie_run(ex, one, discs, run, out_dir / "modes_flow_run.mp4")
    (out_dir / "MODES_FLOW.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print("saved", out_dir / "MODES_FLOW.json")


if __name__ == "__main__":
    main(*sys.argv[1:7])
