"""主要的团的集体响应谱（worldmodel.planner.spectrum 写的 SPECTRUM.npz）画成图，外加"整团怎么振"的动画。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境）：
    python -m worldmodel.figures.spectrum SITE_JSON DATA_DIR TEST_DIR SPECTRUM_DIR OUT_DIR
TEST_DIR：pairs.py 的测试（起点、真算出来的一步变形）；SPECTRUM_DIR：spectrum.py 的输出。写出 OUT_DIR 下：
    fig_collective_response   小、中、大各一个典型起点：整团的振动 ÷ 同一批泡单独振动，随音调怎么变。实线 = 波峰压在团上时
                              全团体积振动之和（一起呼吸）；虚线 = 波谷压在团上时两半反着振的那一份（跷跷板，8 个方向的平均）
    fig_mode_frequency        15 个起点：两种振法各自最强的音调（模态频率）和团的半径；横虚线 = pairs 测试用过的 4 个音调；
                              灰色短横 = 把团当成一团均匀的泡水混合物的公式给的值（见 formula）
    fig_stretch_tendency      波谷压在团上时，这一刻的声力想让团顺着连线比垂直方向多拉长多少（不管接触和粘力），
                              横轴 = 音调 ÷ 这个团自己的跷跷板频率；每个起点一条线（8 个方向的平均）
    fig_measured_by_mode      pairs 测试里真算出来的一步变形，按同一个横轴重排；点 = 一个起点 × 一个音调（8 个方向的中位数，
                              竖线 = 上下四分位）
    fig_crest_outward         波峰压在团上时，这一刻的声力把团里多大一份（按泡数）往外推，横轴 = 音调 ÷ 这个团自己的呼吸频率；
                              每个起点一条线（8 个方向的平均）
    collective_modes.mp4      三个典型起点的两种振法：每个粒子按它这一刻胀大（红）还是缩小（蓝）上色（另存振得最大那一刻的 png、pdf）
    COLLECTIVE_SPECTRUM.json  图上的数、每个起点的两个频率、和测试结果的对照
模态频率怎么读：音调每 50 kHz 一个，取"整团的振动 ÷ 单独振动"最大的那个音调。跷跷板随连线方向略有不同，每个方向各读一个，
起点的值取 8 个方向的中位数。
"""

import json
import sys
from pathlib import Path

import imageio_ffmpeg
import matplotlib
import workflows.f10ag as f10ag

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.collections import EllipseCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

from ..planner import pairs, spectrum
from . import pairs as pair_figures
from . import style
from .architecture import FRAME, INK, KNOB, MAIN
from .pairs import GREY, LEGEND_ALPHA, SIZE_COLOURS, TEXT_PT

SWING = LinearSegmentedColormap.from_list("swing", [MAIN, "#FFFFFF", KNOB])  # 缩小（蓝）— 不变（白）— 胀大（红）
FRAMES_PER_CYCLE, CYCLES, FRAMES_PER_SECOND = 24, 3, 12
WIDTH_IN, HEIGHT_IN, DPI = 7.2, 4.05, 800 / 3  # 每英寸这么多点时正好是 1920 × 1080 个像素
PULSE = 0.18                   # 动画里粒子的半径跟着振动最多变这么多（只为看得清，不是真实的幅度）
LINEAR_PERCENT = 1.0           # 纵轴在 ±这么多 % 以内按线性画，之外按对数画
MODE_WORDS = ("Breathing mode", "Dipole mode")
FORMULA_X = np.array([np.pi / 2, np.pi])  # 均匀泡云公式里"一起呼吸""跷跷板"各自的 x


def modes(sp):
    """从响应谱读出每个起点的两个模态。返回 dict：
    breathing（起点 × 音调）、dipole（起点 × 音调 × 方向）：整团的振动 ÷ 单独振动；
    f_breathing（起点）、f_dipole_each（起点 × 方向）、f_dipole（起点：8 个方向的中位数）：最强的音调（Hz）。"""
    breathing = np.abs(sp["volume"][:, :, 0] / sp["volume_alone"][:, :, 0]).mean(axis=2)
    dipole = np.abs(sp["seesaw"][:, :, 1] / sp["seesaw_alone"][:, :, 1])
    each = sp["tones_Hz"][dipole.argmax(axis=1)]
    return dict(breathing=breathing, dipole=dipole, f_breathing=sp["tones_Hz"][breathing.argmax(axis=1)], f_dipole_each=each,
                f_dipole=np.median(each, axis=1))


def formula(sp, bubble):
    """把团当成一团均匀的泡水混合物时的两个频率：f = f0 / sqrt(1 + 3β/x²)，β = 泡数 × 泡的半径 ÷ 团的半径，x 见 FORMULA_X。
    f0：仿真器里中位大小的那个泡自己的共振频率（带壳、小振幅的算式，不计阻尼）。式子和系数取自用户整理的
    《微泡簇一阶声辐射力》，没有对过原始文献，只用来和仿真器读出的频率对照。返回 (f0, 起点 × [一起呼吸, 跷跷板])，Hz。"""
    r, squeeze = bubble["radius_m"], 2 * bubble["sigma_initial_N_m"] / bubble["radius_m"]
    stiffness = 3 * bubble["polytropic_exponent"] * (bubble["ambient_pressure_Pa"] + squeeze) - squeeze + 4 * bubble["elasticity_N_m"] / r
    f0 = np.sqrt(stiffness / bubble["density_kg_m3"]) / (2 * np.pi * r)
    beta = sp["member_bubbles"] * r / (sp["radius_um"] * 1e-6)
    return f0, f0 / np.sqrt(1 + 3 * beta[:, None] / FORMULA_X ** 2)


def tendency(sp, step_s):
    """波谷压在团上时，这一刻的力想让团顺着连线比垂直方向多拉长多少（% 每步；起点 × 音调 × 方向）。"""
    return 100 * step_s * (sp["rate_along"] - sp["rate_across"])[:, :, 1]


def log_axis(ax, ticks):
    ax.set_xscale("log")
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{tick:g}" for tick in ticks])
    ax.minorticks_off()


def percent_axis(ax, ticks):
    ax.set_yscale("symlog", linthresh=LINEAR_PERCENT, linscale=0.6)
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{tick:g}".replace("-", "−") for tick in ticks])
    ax.minorticks_off()
    ax.axhline(0, color=INK, lw=0.5, zorder=1)


def size_legend(record):
    return [Line2D([], [], color=c, lw=1.2, label=f"{name.capitalize()} cluster") for name, c in zip(record["sizes"], SIZE_COLOURS)]


def figure_response(sp, m, record, typical, out_dir):
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    fig.subplots_adjust(left=0.14, right=0.98, top=0.83, bottom=0.14)
    tones = sp["tones_Hz"] / 1e6
    for n, case in enumerate(typical):
        ax.plot(tones, m["breathing"][case], color=SIZE_COLOURS[n], lw=1.0)
        ax.plot(tones, m["dipole"][case].mean(axis=1), color=SIZE_COLOURS[n], lw=1.0, ls=(0, (3, 1.5)))
    ax.axhline(1, color=INK, lw=0.5, zorder=1)
    log_axis(ax, [0.1, 0.2, 0.5, 1, 2])
    ax.set_yscale("log")
    ax.set_yticks([0.01, 0.1, 1, 10])
    ax.set_yticklabels(["0.01", "0.1", "1", "10"])
    ax.set_xlim(tones[0], tones[-1])
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel("Collective vibration / vibration of the same bubbles alone")
    ax.legend(handles=size_legend(record) + [Line2D([], [], color=INK, lw=1.0, label="Breathing: total volume, crest on the cluster"),
                                             Line2D([], [], color=INK, lw=1.0, ls=(0, (3, 1.5)), label="Dipole: half against half, trough on the cluster")],
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=6, handlelength=1.8, columnspacing=1.0, borderaxespad=0.2)
    style.save(fig, out_dir, "fig_collective_response")
    plt.close(fig)


def figure_frequency(sp, m, record, tested_Hz, uniform_Hz, out_dir):
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    fig.subplots_adjust(left=0.12, right=0.98, top=0.78, bottom=0.13)
    for tone in tested_Hz:
        ax.axhline(tone / 1e6, color=GREY, lw=0.5, ls=(0, (1, 2)), zorder=1)
    for case, radius in enumerate(sp["radius_um"]):
        colour = SIZE_COLOURS[sp["size"][case]]
        each = m["f_dipole_each"][case] / 1e6
        ax.plot([radius, radius], [each.min(), each.max()], color=colour, lw=0.7, zorder=2)
        ax.plot([radius] * 2, uniform_Hz[case] / 1e6, "_", ms=6, mew=0.8, color=GREY, zorder=4)
        ax.plot(radius, m["f_dipole"][case] / 1e6, "o", ms=3.6, mfc="white", mec=colour, mew=0.9, zorder=3)
        ax.plot(radius, m["f_breathing"][case] / 1e6, "o", ms=3.6, mfc=colour, mec="none", zorder=3)
    ax.set_xlim(8, 42)
    ax.set_ylim(0, 2.9)
    ax.set_xlabel("Cluster radius (µm)")
    ax.set_ylabel("Mode frequency (MHz)")
    ax.legend(handles=[Line2D([], [], marker="o", ms=3.6, lw=0, mfc=INK, mec="none", label="Breathing mode"),
                       Line2D([], [], marker="o", ms=3.6, lw=0, mfc="white", mec=INK, mew=0.9, label="Dipole mode (bar: 8 pair directions)"),
                       Line2D([], [], marker="_", ms=6, mew=0.8, lw=0, color=GREY, label="Uniform bubbly-cloud formula"),
                       Line2D([], [], color=GREY, lw=0.5, ls=(0, (1, 2)), label="Frequencies of the pair test")]
              + [Line2D([], [], marker="o", ms=3.6, lw=0, color=c, label=f"{name.capitalize()} cluster") for name, c in zip(record["sizes"], SIZE_COLOURS)],
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=6, handletextpad=0.4, columnspacing=1.0, borderaxespad=0.2)
    style.save(fig, out_dir, "fig_mode_frequency")
    plt.close(fig)


def relative_axis(ax):
    ax.axvline(1, color=GREY, lw=0.5, ls=(0, (1, 2)), zorder=1)
    log_axis(ax, [0.1, 0.2, 0.5, 1, 2, 5])
    ax.set_xlim(0.08, 6.5)
    ax.set_xlabel("Frequency / dipole-mode frequency of the cluster")


def figure_tendency(sp, m, record, free, out_dir):
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    fig.subplots_adjust(left=0.15, right=0.98, top=0.90, bottom=0.14)
    for case in range(len(sp["size"])):
        ax.plot(sp["tones_Hz"] / m["f_dipole"][case], free[case].mean(axis=1), color=SIZE_COLOURS[sp["size"][case]], lw=0.7, alpha=0.9, zorder=2)
    percent_axis(ax, [-10, -1, 0, 1, 10, 100])
    relative_axis(ax)
    ax.set_ylabel("Stretch tendency along pair axis − across it\n(% per step, contact and adhesion ignored)")
    ax.legend(handles=size_legend(record), loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, fontsize=6, handlelength=1.6, columnspacing=1.0,
              borderaxespad=0.2)
    style.save(fig, out_dir, "fig_stretch_tendency")
    plt.close(fig)


def figure_outward(sp, m, record, out_dir):
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    fig.subplots_adjust(left=0.13, right=0.98, top=0.90, bottom=0.14)
    for case in range(len(sp["size"])):
        ax.plot(sp["tones_Hz"] / m["f_breathing"][case], sp["outward_share"][case, :, 0].mean(axis=1), color=SIZE_COLOURS[sp["size"][case]], lw=0.7,
                alpha=0.9, zorder=2)
    ax.axvline(1, color=GREY, lw=0.5, ls=(0, (1, 2)), zorder=1)
    log_axis(ax, [0.2, 0.5, 1, 2, 5, 10])
    ax.set_xlim(0.17, 12)
    ax.set_ylim(0, 0.7)
    ax.set_xlabel("Frequency / breathing-mode frequency of the cluster")
    ax.set_ylabel("Share of the cluster pushed outward")
    ax.legend(handles=size_legend(record), loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, fontsize=6, handlelength=1.6, columnspacing=1.0,
              borderaxespad=0.2)
    style.save(fig, out_dir, "fig_crest_outward")
    plt.close(fig)


def figure_measured(sp, m, record, s, out_dir):
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    fig.subplots_adjust(left=0.15, right=0.98, top=0.90, bottom=0.14)
    measured = 100 * (s["along"] - s["across"])[:, :, 1]            # 起点 × 测试的音调 × 方向
    for case in range(len(sp["size"])):
        colour = SIZE_COLOURS[sp["size"][case]]
        for t, tone in enumerate(s["tones_Hz"]):
            x = tone / m["f_dipole"][case]
            low, middle, high = np.percentile(measured[case, t], [25, 50, 75])
            ax.plot([x, x], [low, high], color=colour, lw=0.6, zorder=2)
            ax.plot(x, middle, "o", ms=2.6, mfc=colour, mec="none", zorder=3)
    percent_axis(ax, [-10, -3, -1, 0, 1, 3, 10, 30])
    relative_axis(ax)
    ax.set_ylabel("Change along pair axis − change across it\nafter one step (%)")
    ax.legend(handles=[Line2D([], [], marker="o", ms=3, lw=0.6, color=c, label=f"{name.capitalize()} cluster") for name, c in zip(record["sizes"], SIZE_COLOURS)],
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, fontsize=6, handletextpad=0.4, columnspacing=1.0, borderaxespad=0.2)
    style.save(fig, out_dir, "fig_measured_by_mode")
    plt.close(fig)


def movie(site_json, data_dir, test_dir, sp, m, record, typical, path):
    """三个典型起点 × 两种振法，一个声音周期放 FRAMES_PER_CYCLE 张，连放 CYCLES 个周期。返回每一格用的起点、音调、方向。"""
    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=DPI)
    place = lambda x, y, w, h: fig.add_axes([x / WIDTH_IN, y / HEIGHT_IN, w / WIDTH_IN, h / HEIGHT_IN])
    tile, gap = 1.96, 0.045
    tiles, used = [], []
    for n, case in enumerate(typical):
        # 一起呼吸：波峰压在团上（哪一对喇叭都一样，用第 0 对）；跷跷板：波谷压在团上，用振得最厉害的那个方向和它最强的音调
        best = int(m["dipole"][case].max(axis=0).argmax())
        for row, (tone, pair, trough) in enumerate(((m["f_breathing"][case], 0, 0), (m["f_dipole_each"][case, best], best, 1))):
            shown = spectrum.pattern(site_json, data_dir, test_dir, case, float(tone), pair, trough)
            along, across = shown["flat_um"][:, 1], shown["flat_um"][:, 0]
            axis = shown["axis"]
            # 把这一格的"第 0 张"对到振得最大的那一刻：一起呼吸看体积之和，跷跷板看两半的差
            lead = shown["vibration"].sum() if row == 0 else shown["vibration"] @ (shown["flat_um"] @ axis)
            swing = shown["vibration"] * np.exp(-1j * np.angle(lead)) / np.abs(shown["vibration"]).max()
            half = np.abs(shown["flat_um"]).max() + shown["radii_um"].max() * (1 + PULSE) + 0.36 * np.ptp(shown["flat_um"], axis=0).max() + 3.0
            ax = place(0.04 + n * (tile + gap), HEIGHT_IN - 0.04 - tile - row * (tile + gap), tile, tile)
            if row == 1:
                ax.plot(4 * half * axis[1] * np.array([-1, 1]), 4 * half * axis[0] * np.array([-1, 1]), color=INK, lw=0.5, zorder=2)
            dots = EllipseCollection(2 * shown["radii_um"], 2 * shown["radii_um"], 0.0, units="xy", offsets=np.column_stack([along, across]),
                                     offset_transform=ax.transData, cmap=SWING, norm=plt.Normalize(-1, 1), edgecolors=INK, linewidths=0.3, zorder=3)
            ax.add_collection(dots)
            ax.text(0.04, 0.96, f"{record['sizes'][n].capitalize()} cluster, {tone / 1e6:.2f} MHz\n{MODE_WORDS[row]}, {pairs.TIMINGS[trough]} on the cluster",
                    transform=ax.transAxes, ha="left", va="top", fontsize=TEXT_PT, color=INK, linespacing=1.3, zorder=5,
                    bbox=dict(boxstyle="square,pad=0.3", facecolor="white", alpha=LEGEND_ALPHA, edgecolor="none"))
            if row == 1 and n == 0:                                 # 线是什么只在这一排的第一格写一次，放在两行字的下面
                ax.legend(handles=[Line2D([], [], color=INK, lw=0.5, label="Pair axis")], loc="upper left", bbox_to_anchor=(0.025, 0.80), frameon=True,
                          fancybox=False, facecolor="white", framealpha=LEGEND_ALPHA, edgecolor="none", borderpad=0.3, handletextpad=0.5,
                          handlelength=1.3, borderaxespad=0.0, fontsize=TEXT_PT)
            bar = next(length for length in (5, 10, 20, 50) if length > 0.25 * half)
            ax.plot([0.88 * half - bar, 0.88 * half], [0.88 * half] * 2, color=INK, lw=1.4, solid_capstyle="butt")
            ax.text(0.88 * half - bar / 2, 0.84 * half, f"{bar} µm", ha="center", va="bottom", fontsize=TEXT_PT, color=INK)
            ax.set_xlim(-half, half)
            ax.set_ylim(half, -half)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for side in ax.spines.values():
                side.set_visible(True)
                side.set_linewidth(FRAME)
                side.set_color(INK)
            tiles.append((dots, swing, shown["radii_um"]))
            used.append(dict(size=record["sizes"][n], case=int(case), mode=MODE_WORDS[row], tone_Hz=float(tone), timing=pairs.TIMINGS[trough],
                             pair_axis_deg=float(record["pair_axis_deg"][pair]), particles=int(len(swing)),
                             share_swelling_at_first_frame=float((swing.real > 0).mean())))
    left = 0.04 + 3 * (tile + gap) + 0.30
    bar_ax = place(left, 1.55, 0.10, 1.60)
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-1, 1), cmap=SWING), cax=bar_ax, ticks=[-1, 0, 1]).set_label(
        "Volume change of each particle\n(relative to the largest in the cluster)", labelpad=3)
    bar_ax.set_yticklabels(["−1", "0", "1"])
    bar_ax.tick_params(length=2)
    stamp = fig.text(1 - 0.10 / WIDTH_IN, 1 - 0.06 / HEIGHT_IN, "", ha="right", va="top", fontsize=TEXT_PT, color=INK)  # 时刻在整幅画面的右上角

    def show(frame):
        turn = np.exp(2j * np.pi * frame / FRAMES_PER_CYCLE)
        for dots, swing, radii_um in tiles:
            now = (swing * turn).real
            dots.set_array(now)
            dots._widths = dots._heights = 0.5 * 2 * radii_um * (1 + PULSE * now)  # EllipseCollection 存的是半轴长
        stamp.set_text(f"t = {frame / FRAMES_PER_CYCLE:.2f} acoustic periods")

    writer = FFMpegWriter(fps=FRAMES_PER_SECOND, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "16"])
    with writer.saving(fig, str(path), dpi=DPI):
        for frame in range(FRAMES_PER_CYCLE * CYCLES):
            show(frame)
            writer.grab_frame()
    show(0)
    fig.savefig(path.with_suffix(".png"), dpi=600)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    print("saved", path)
    return used


def screening(site_json, data_dir, test_dir, sp, record, typical):
    """最高的那个音调、波峰压在团上时，典型起点里每个粒子的振动 ÷ 它各振各的时的振动：靠里的一半、靠外的一半各自的中位数
    （按离团中心的远近分两半）。看"远高于模态时泡几乎不振"是不是靠里的更厉害。"""
    out = []
    for n, case in enumerate(typical):
        shown = spectrum.pattern(site_json, data_dir, test_dir, case, float(sp["tones_Hz"][-1]), 0, 0)
        ratio, distance = np.abs(shown["vibration"] / shown["alone"]), shown["distance_um"]
        inner = distance <= np.median(distance)
        out.append(dict(size=record["sizes"][n], case=int(case), tone_MHz=float(sp["tones_Hz"][-1] / 1e6), particles=int(len(ratio)),
                        inner_half_median=float(np.median(ratio[inner])), outer_half_median=float(np.median(ratio[~inner])),
                        rank_correlation_with_distance_from_centre=float(spearmanr(distance, ratio).statistic)))
    return out


def numbers(sp, m, record, plans, measured, s, free, step_s, f0, uniform_Hz):
    """图上的数和对照，整理成 COLLECTIVE_SPECTRUM.json 的内容。"""
    tones = sp["tones_Hz"]
    tested = [int(np.flatnonzero(tones == tone)[0]) for tone in s["tones_Hz"]]
    mean_free = free.mean(axis=2)                                   # 起点 × 音调
    starts = []
    for case in range(len(sp["size"])):
        top = int(mean_free[case].argmax())
        outward = sp["outward_share"][case, :, 0].mean(axis=1)      # 波峰压在团上：音调
        starts.append(dict(case=case, seed=int(sp["seed"][case]), step=int(sp["step"][case]), size=record["sizes"][sp["size"][case]],
                           particles=int(sp["members"][case]), bubbles=int(sp["member_bubbles"][case]), radius_um=float(sp["radius_um"][case]),
                           breathing_MHz=float(m["f_breathing"][case] / 1e6), breathing_times_alone=float(m["breathing"][case].max()),
                           dipole_MHz=float(m["f_dipole"][case] / 1e6), dipole_MHz_range=[float(m["f_dipole_each"][case].min() / 1e6), float(m["f_dipole_each"][case].max() / 1e6)],
                           dipole_times_alone=float(m["dipole"][case].max(axis=0).mean()),
                           formula_breathing_MHz=float(uniform_Hz[case, 0] / 1e6), formula_dipole_MHz=float(uniform_Hz[case, 1] / 1e6),
                           strongest_stretch_MHz=float(tones[top] / 1e6), strongest_stretch_over_dipole=float(tones[top] / m["f_dipole"][case]),
                           strongest_stretch_percent_per_step=float(mean_free[case, top]),
                           highest_tone_with_stretch_MHz=float(tones[np.flatnonzero(mean_free[case] > 0).max()] / 1e6),
                           share_of_tones_below_dipole_with_stretch=float((mean_free[case, tones <= m["f_dipole"][case]] > 0).mean()),
                           share_of_tones_above_twice_dipole_with_squeeze=float((mean_free[case, tones >= 2 * m["f_dipole"][case]] < 0).mean()),
                           most_pushed_outward_MHz=float(tones[outward.argmax()] / 1e6), most_pushed_outward_share=float(outward.max()),
                           most_pushed_outward_over_breathing=float(tones[outward.argmax()] / m["f_breathing"][case]),
                           smallest_check_value=float(sp["smallest"][case].min())))
    seen = 100 * (s["along"] - s["across"])                         # 起点 × 测试的音调 × 先后 × 方向
    wanted = 100 * step_s * (sp["rate_along"] - sp["rate_across"])[:, tested]
    compare = {}
    for timing, name in enumerate(pairs.TIMINGS):
        a, b = wanted[:, :, timing].ravel(), seen[:, :, timing].ravel()
        compare[name] = dict(runs=int(a.size), rank_correlation=float(spearmanr(a, b).statistic), share_same_sign=float(np.mean(np.sign(a) == np.sign(b))),
                             median_abs_tendency_percent=float(np.median(np.abs(a))), median_abs_measured_percent=float(np.median(np.abs(b))))
    ratio = s["tones_Hz"][None, :] / m["f_dipole"][:, None]
    trough = seen[:, :, 1]
    bins = []
    for low, high in ((0.0, 0.7), (0.7, 1.3), (1.3, 2.0), (2.0, 3.0), (3.0, 4.5), (4.5, 9.0)):
        inside = trough[(ratio >= low) & (ratio < high)].ravel()
        bins.append(dict(frequency_over_dipole=[low, high], runs=int(inside.size), share_stretched_along=float((inside > 0).mean()),
                         median_percent=float(np.median(inside)), quartiles_percent=[float(np.percentile(inside, 25)), float(np.percentile(inside, 75))]))
    per_pair = trough.mean(axis=2)
    order = dict(with_tone=float(spearmanr(np.broadcast_to(s["tones_Hz"][None], ratio.shape).ravel(), per_pair.ravel()).statistic),
                 with_tone_over_dipole=float(spearmanr(ratio.ravel(), per_pair.ravel()).statistic),
                 with_tendency=float(spearmanr(mean_free[:, tested].ravel(), per_pair.ravel()).statistic))
    crest = []
    column = {group: g for g, group in enumerate(record["groups"])}
    for n, name in enumerate(record["sizes"]):
        cases = np.flatnonzero(sp["size"] == n)
        for t, tone in zip(tested, s["tones_Hz"]):
            groups = [column[f"d{k}_f{round(tone / 1e3):04d}_crest"] for k in range(sp["pair_axis"].shape[0])]
            crest.append(dict(size=name, tone_MHz=float(tone / 1e6), tone_over_breathing=float(tone / np.median(m["f_breathing"][cases])),
                              radius_tendency_percent_per_step=float(np.median(100 * step_s * sp["rate_radius"][cases, t, 0])),
                              share_of_cluster_pushed_outward=float(np.median(sp["outward_share"][cases, t, 0])),
                              measured_share_split=float((measured["pieces"][np.ix_(cases, groups)] > 1).mean())))
    against = np.column_stack([m["f_breathing"], m["f_dipole"]]) / uniform_Hz
    uniform = dict(single_bubble_resonance_MHz=float(f0 / 1e6), breathing_simulator_over_formula=[float(against[:, 0].min()), float(against[:, 0].max())],
                   dipole_simulator_over_formula=[float(against[:, 1].min()), float(against[:, 1].max())],
                   dipole_over_breathing_simulator=[float((m["f_dipole"] / m["f_breathing"]).min()), float((m["f_dipole"] / m["f_breathing"]).max())],
                   use="f = f0 / sqrt(1 + 3β/x²)，β = 泡数 × 泡半径 ÷ 团半径，x = π/2（呼吸）、π（跷跷板）；f0 = 中位大小的泡自己的共振频率"
                       "（带壳、小振幅、不计阻尼）。式子取自用户整理的 PDF，系数没有对过原始文献。")
    # 波峰压在团上：按 音调 ÷ 这个团自己的呼吸频率 分段，这一刻的力把多大一份往外推，和测试里真算出来裂开了多少次
    over = tones[None, :] / m["f_breathing"][:, None]
    pushed = sp["outward_share"][:, :, 0].mean(axis=2)             # 起点 × 音调
    split = np.stack([[(measured["pieces"][case, [column[f"d{k}_f{round(tone / 1e3):04d}_crest"] for k in range(sp["pair_axis"].shape[0])]] > 1).mean()
                       for tone in s["tones_Hz"]] for case in range(len(sp["size"]))])   # 起点 × 测试的音调：8 个方向里裂开的占几成
    crest_bins = []
    for low, high in ((0.0, 0.8), (0.8, 1.5), (1.5, 2.5), (2.5, 4.5), (4.5, 20.0)):
        inside, tested_inside = (over >= low) & (over < high), (over[:, tested] >= low) & (over[:, tested] < high)
        crest_bins.append(dict(frequency_over_breathing=[low, high], start_tone_pairs=int(inside.sum()), median_share_pushed_outward=float(np.median(pushed[inside])),
                               share_with_more_than_a_tenth_pushed_outward=float((pushed[inside] > 0.1).mean()),
                               measured_runs=int(8 * tested_inside.sum()),
                               measured_share_split=float(split[tested_inside].mean()) if tested_inside.any() else None))
    return dict(starts=starts, uniform_cloud_formula=uniform, tendency_vs_measured=compare, crest_by_frequency_over_breathing=crest_bins,
                crest_share_of_force_evaluations_with_radius_tendency_positive=float((sp["rate_radius"][:, :, 0] > 0).mean()), measured_trough_by_frequency_over_dipole=bins,
                rank_correlation_of_measured_trough_change=order, crest_on_the_cluster=crest,
                use="breathing / dipole：整团一起呼吸 / 两半反着振（跷跷板）最强的音调。tendency：照这一刻的声力、不管接触和粘力估的"
                    "变形快慢，只当方向和相对大小看。measured：pairs 测试里仿真器真算出来的一步。")


def main(site_json, data_dir, test_dir, spectrum_dir, out_dir):
    style.use_arial()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    site, data_dir, test_dir, out_dir = json.loads(Path(site_json).read_text()), Path(data_dir), Path(test_dir), Path(out_dir)
    sp = np.load(Path(spectrum_dir) / "SPECTRUM.npz")
    plans, record = np.load(test_dir / "PLANS.npz"), json.loads((test_dir / "PLANS.json").read_text())
    measured = np.load(test_dir / "MEASURED.npz")
    step_s = json.loads(next(iter(sorted(data_dir.glob("runs/run_*/RUN.json")))).read_text())["config"]["knobs"]["step_s"]
    s = pair_figures.squeeze(plans, measured, record)
    m, free = modes(sp), tendency(sp, step_s)
    f0, uniform_Hz = formula(sp, f10ag.load_pretrain_policy(Path(site["simulator_root"]))["apecss_response"]["bubble"])
    typical = [pair_figures.typical_start(plans, s, size) for size in range(len(record["sizes"]))]
    out_dir.mkdir(parents=True, exist_ok=True)
    figure_response(sp, m, record, typical, out_dir)
    figure_frequency(sp, m, record, s["tones_Hz"], uniform_Hz, out_dir)
    figure_tendency(sp, m, record, free, out_dir)
    figure_measured(sp, m, record, s, out_dir)
    figure_outward(sp, m, record, out_dir)
    summary = dict(numbers(sp, m, record, plans, measured, s, free, step_s, f0, uniform_Hz), spectrum_dir=str(spectrum_dir), test_dir=str(test_dir),
                   typical_starts=[int(case) for case in typical], vibration_inside_at_highest_tone=screening(site_json, data_dir, test_dir, sp, record, typical),
                   movie=movie(site_json, data_dir, test_dir, sp, m, record, typical, out_dir / "collective_modes.mp4"))
    (out_dir / "COLLECTIVE_SPECTRUM.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print("saved", out_dir / "COLLECTIVE_SPECTRUM.json")


if __name__ == "__main__":
    main(*sys.argv[1:6])
