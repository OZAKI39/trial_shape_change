"""旋钮的两个声压数在一批样本里是什么样子。

两个数（configs/generator.json 的 helmet 一节）：
    single_disc_pressure_at_aim_Pa   只开一片、强弱开到 1 时，对准点处的声压
    largest_pressure_in_stem_Pa      一步旋钮下竖通道里声压最大处不许超过的值（超过就整步按比例调小）

用法（在本工程根目录，PYTHONPATH 同造样本时一样）：
    python -m worldmodel.figures.loudness SITE_JSON DATA_DIR OUT_DIR
写出 OUT_DIR/fig_loudness、OUT_DIR/fig_loudness_choice（各 PNG + PDF）和 OUT_DIR/LOUDNESS.json（图上的数、挑了哪几步）。

fig_loudness_choice：一片的声压取别的值会怎样（随机抽旋钮，抽法同造样本，全部音调合在一起）：
    a–d  一片的声压取 3、6、9、12 kPa 时，竖通道里最大的声压（超过上限的已调小到上限）
    e    竖通道里最大的声压（中位数和 10–90 %）随一片的声压
    f    被上限调小的步占几成，随一片的声压
图上的灰带是第一块 T 形通道芯片上条纹最强处的声压（T_CHIP_PEAK_KPA）。

fig_loudness：
    a–c  三个音调下各一步真实旋钮在竖通道里的声压图（挑法固定：这个音调的各步里，最大声压最接近整批中位数的那一步）
    d    随机抽旋钮时"竖通道里最大的声压 ÷ 一片的声压"随音调（每个音调抽 draws 次，抽法同造样本）
    e    整批样本里每一步竖通道里最大的声压，和每个泡所在位置的声压
    f    这两个量随音调
    g    交给模型的泡泡团这一步有没有分裂，随它所在位置的声压，分几段音调
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from ..datagen import chip, helmet
from . import style
from .runs import Run

HERE = Path(__file__).resolve().parents[2]
BLUE, ORANGE, GREEN, RED, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#7A7A7A"
PRESSURE_MAP = LinearSegmentedColormap.from_list("pressure", ["#FFFFFF", "#9ECAE1", "#0072B2", "#08306B"])
MAP_TONES_HZ = (250e3, 1150e3, 2750e3)
TONE_BANDS_MHZ = ((0.1, 0.65), (0.7, 0.95), (1.0, 1.5), (1.55, 2.45), (2.5, 2.75))
# 第一块 T 形通道芯片（2026-11-17，2.75 MHz，只开一片）条纹最强处的声压：仿真里取 15 kPa 时泡聚到条纹上的快慢和录像一致，
# 录像落在 15 和 20 kPa 之间（仿真器 inputs/local_field_tchip_20261117.json 的来由）。不是用探头量的。
T_CHIP_PEAK_KPA = (15.0, 20.0)
CHOICE_SINGLES_KPA = (3.0, 6.0, 9.0, 12.0)
BAND_COLOURS = (GREY, ORANGE, RED, GREEN, BLUE)


def per_unit(discs, tone_Hz, points_m, site):
    """这个音调下每片圆片每单位声源幅值在各点产生的声压（片 × 点，复数）。"""
    source = helmet.sound_source(discs, tone_Hz, site["field"], site["device"])
    return source.evaluate(points_m, source.quadrature_order(tone_Hz))[0]


def weighted_percentile(values, weights, percent):
    """带权重的分位数。"""
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return np.interp(np.asarray(percent) / 100 * cumulative[-1], cumulative, values[order])


def random_draw_ratios(discs, cfg, stem, site, draws):
    """每个音调随机抽 draws 次旋钮：竖通道里最大的声压 ÷ 一片开到最大时对准点的声压。返回（音调, 音调 × draws 的比值）。"""
    tones = helmet.tones_Hz(cfg["knobs"])
    points = np.vstack([np.zeros((1, 3)), helmet.stem_grid(stem, cfg["helmet"])])  # 第 0 个点是对准点
    rng = np.random.default_rng([0, 6])
    ratios = np.zeros((len(tones), draws))
    for i, tone in enumerate(tones):
        pressure = per_unit(discs, tone, points, site)
        relative = pressure[:, 1:] / np.abs(pressure[:, :1])
        on = rng.random((draws, len(discs))) < cfg["knobs"]["on_probability"]
        u = on * rng.random((draws, len(discs))) * np.exp(1j * rng.uniform(0.0, 2 * np.pi, (draws, len(discs))))
        for first in range(0, draws, 500):
            ratios[i, first:first + 500] = np.abs(u[first:first + 500] @ relative).max(axis=1)
    return tones, ratios


def pressure_at_particles(data_dir, seeds, discs, site):
    """整批每一步开始时每个粒子所在位置的声压。

    返回一个清单，每步一项：dict(seed, step, tone_Hz, pressure_Pa（每个粒子）, bubbles（每个粒子代表几个泡）,
    owner（每个粒子在这一步开始的画面里属于哪个泡泡团，0 = 不属于任何一个）)。
    """
    rows, by_tone = [], {}
    for seed in seeds:
        run = Run(data_dir / "runs" / f"run_{seed:06d}")
        bubbles = np.bincount(run.start["member_group"], minlength=len(run.radii_m))
        for step in range(run.steps):
            row = dict(seed=seed, step=step, tone_Hz=float(run.knobs["tone_Hz"][step]), bubbles=bubbles, owner=run.owners(step))
            u = run.knobs["amplitude_Pa_eq"][step] * np.exp(1j * run.knobs["timing_rad"][step])
            by_tone.setdefault(row["tone_Hz"], []).append((row, run.positions_m[step * run.frames_per_step].astype(float), u))
            rows.append(row)
    for tone, items in by_tone.items():  # 同一个音调的点放在一起算一次
        pressure = per_unit(discs, tone, np.vstack([x for _, x, _ in items]), site)
        first = 0
        for row, x, u in items:
            row["pressure_Pa"] = np.abs(u @ pressure[:, first:first + len(x)])
            first += len(x)
    return rows


def pick_map_steps(data):
    """每个要画图的音调挑一步：这个音调的各步里，竖通道最大声压最接近整批中位数的那一步。返回 [(种子, 步), ...]。"""
    middle = np.median(data["stem_peak_Pa"])
    picks = []
    for tone in MAP_TONES_HZ:
        rows = np.flatnonzero(data["tone_Hz"] == tone)
        n = rows[np.argmin(np.abs(data["stem_peak_Pa"][rows] - middle))]
        picks.append((int(data["seed"][n]), int(data["step"][n])))
    return picks


def figure_choice(ratios, cfg, out_dir):
    """一片的声压取别的值会怎样。ratios：random_draw_ratios 给的比值（音调 × 抽的次数）。"""
    single, cap = cfg["helmet"]["single_disc_pressure_at_aim_Pa"] / 1e3, cfg["helmet"]["largest_pressure_in_stem_Pa"] / 1e3
    ratio = ratios.ravel()
    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 4.3))
    top = fig.add_gridspec(1, 4, left=0.075, right=0.985, top=0.94, bottom=0.6, wspace=0.14)
    bottom = fig.add_gridspec(1, 2, left=0.075, right=0.985, top=0.44, bottom=0.105, wspace=0.26)
    edges = np.arange(0, cap + 1.5, 1.0)
    histograms = []
    for column, (value, tag) in enumerate(zip(CHOICE_SINGLES_KPA, "abcd")):
        ax = fig.add_subplot(top[column], sharey=histograms[0] if histograms else None)
        ax.axvspan(*T_CHIP_PEAK_KPA, color="#BDBDBD", alpha=0.6, lw=0, label="T chip, strongest spot")
        ax.hist(np.minimum(value * ratio, cap), bins=edges, weights=np.full(len(ratio), 100 / len(ratio)), color=BLUE, lw=0)
        ax.axvline(cap, color="k", lw=0.6, ls=(0, (4, 2)), label="cap")
        ax.text(0.04, 0.97, f"one disc: {value:g} kPa", transform=ax.transAxes, ha="left", va="top", fontsize=6)
        ax.set_xticks([0, 10, 20, 30])
        ax.set_xlabel("Largest pressure in stem (kPa)")
        if column == 0:
            ax.set_ylabel("Share of steps (%)")
            ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.9), handlelength=1.2, borderaxespad=0.3, labelspacing=0.25)
        else:
            ax.tick_params(labelleft=False)
        style.letter(ax, tag, dx=-0.02 if column else -0.2, dy=1.0)
        histograms.append(ax)
    histograms[0].set_yscale("log")
    histograms[0].set_ylim(0.05, 150)
    histograms[0].set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    histograms[0].minorticks_off()

    sweep = np.arange(1.0, 15.01, 0.25)
    capped = np.minimum(sweep[:, None] * ratio[None, ::7], cap)  # 每 7 个取 1 个，省内存
    low, mid, high = np.percentile(capped, [10, 50, 90], axis=1)
    squeezed = 100 * (sweep[:, None] * ratio[None, ::7] > cap).mean(axis=1)
    at = int(np.argmin(np.abs(sweep - single)))
    ax = fig.add_subplot(bottom[0])
    ax.axhspan(*T_CHIP_PEAK_KPA, color="#BDBDBD", alpha=0.6, lw=0, label="T chip, strongest spot")
    ax.fill_between(sweep, low, high, color=BLUE, alpha=0.2, lw=0, label="10–90 % of steps")
    ax.plot(sweep, mid, color=BLUE, label="median")
    ax.axhline(cap, color="k", lw=0.6, ls=(0, (4, 2)), label="cap")
    ax.plot(sweep[at], mid[at], "o", ms=4, mfc="white", mec="k", mew=0.7, label="used")
    ax.set_ylim(0, cap + 3)
    ax.set_xlabel("One-disc pressure at aim point (kPa)")
    ax.set_ylabel("Largest pressure in stem (kPa)")
    ax.legend(loc="lower right", handlelength=1.4, borderaxespad=0.2, labelspacing=0.25, ncol=2, columnspacing=1.0)
    style.letter(ax, "e", dx=-0.1, dy=1.0)
    ax = fig.add_subplot(bottom[1])
    ax.plot(sweep, squeezed, color=BLUE)
    ax.plot(sweep[at], squeezed[at], "o", ms=4, mfc="white", mec="k", mew=0.7, label="used")
    ax.set_ylim(0, 100)
    ax.set_xlabel("One-disc pressure at aim point (kPa)")
    ax.set_ylabel("Steps scaled down (%)")
    ax.legend(loc="upper left", handlelength=1.0, borderaxespad=0.2)
    style.letter(ax, "f", dx=-0.1, dy=1.0)
    style.save(fig, out_dir, "fig_loudness_choice")
    plt.close(fig)
    table = []
    for value in (3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 12.0):
        k = int(np.argmin(np.abs(sweep - value)))
        table.append(dict(one_disc_kPa=value, largest_in_stem_kPa=dict(p10=round(float(low[k]), 1), median=round(float(mid[k]), 1),
                                                                      p90=round(float(high[k]), 1)),
                          percent_of_steps_scaled_down=round(float(squeezed[k]), 1),
                          percent_of_steps_inside_t_chip_band=round(100 * float(np.mean((capped[k] >= T_CHIP_PEAK_KPA[0])
                                                                                        & (capped[k] <= T_CHIP_PEAK_KPA[1]))), 1),
                          percent_of_steps_below_t_chip_band=round(100 * float(np.mean(capped[k] < T_CHIP_PEAK_KPA[0])), 1)))
    return dict(t_chip_strongest_spot_kPa=list(T_CHIP_PEAK_KPA), by_one_disc_pressure=table)


def figure_loudness(data_dir, data, cfg, site, discs, stem, tones, ratios, out_dir):
    draws = ratios.shape[1]
    single, cap = cfg["helmet"]["single_disc_pressure_at_aim_Pa"], cfg["helmet"]["largest_pressure_in_stem_Pa"]
    # 版面按英寸摆：声压图的宽高比要和竖通道一样，三张叠在左上，右边是色条和 d，下面一排是 e、f、g
    width_in, map_width_in, gap_in, low_in, row_in = style.PAGE_WIDTH_IN, 3.45, 0.2, 0.42, 1.85
    map_height_in = map_width_in * 2 * stem["half_width_m"] / (stem["y_high_m"] - stem["y_low_m"])
    maps_bottom_in = low_in + row_in + 0.75
    maps_top_in = maps_bottom_in + 3 * map_height_in + 2 * gap_in
    height_in = maps_top_in + 0.32
    fig = plt.figure(figsize=(width_in, height_in))

    def place(left_in, bottom_in, wide_in, tall_in):
        return fig.add_axes([left_in / width_in, bottom_in / height_in, wide_in / width_in, tall_in / height_in])

    bottom_row = [place(left_in, low_in, 1.7, row_in) for left_in in (0.62, 3.01, 5.4)]

    # a–c：三个音调下各一步真实旋钮的声压图（半高处）
    picks = pick_map_steps(data)
    step_m = 10e-6
    across = np.arange(-stem["half_width_m"] + step_m / 2, stem["half_width_m"], step_m)
    along = np.arange(stem["y_low_m"] + step_m / 2, stem["y_high_m"], step_m)
    grid_x, grid_y = np.meshgrid(across, along, indexing="ij")
    points = np.column_stack([grid_x.ravel(), grid_y.ravel(), np.zeros(grid_x.size)])
    extent = (stem["y_low_m"] * 1e6, stem["y_high_m"] * 1e6, stem["half_width_m"] * 1e6, -stem["half_width_m"] * 1e6)
    maps = []
    for row, ((seed, step), tag) in enumerate(zip(picks, "abc")):
        knobs = np.load(data_dir / "runs" / f"run_{seed:06d}" / "knobs.npz")
        tone = float(knobs["tone_Hz"][step])
        u = knobs["amplitude_Pa_eq"][step] * np.exp(1j * knobs["timing_rad"][step])
        pressure = np.abs(u @ per_unit(discs, tone, points, site)).reshape(grid_x.shape)
        ax = place(0.62, maps_top_in - (row + 1) * map_height_in - row * gap_in, map_width_in, map_height_in)
        image = ax.imshow(pressure / 1e3, cmap=PRESSURE_MAP, vmin=0, vmax=cap / 1e3, extent=extent, interpolation="nearest")
        i, j = np.unravel_index(np.argmax(pressure), pressure.shape)
        ax.plot(along[j] * 1e6, across[i] * 1e6, "o", ms=4, mfc="none", mec="k", mew=0.6, label="largest pressure")
        ax.plot(0, 0, "+", ms=5, color="k", mew=0.6, label="aim point")
        ax.set_aspect("auto")
        ax.set_yticks([-500, 0, 500])
        ax.set_ylabel("Across (µm)", labelpad=1)
        ax.text(1.0, 1.03, f"{tone / 1e6:.2f} MHz", transform=ax.transAxes, ha="right", va="bottom", fontsize=6)
        for side in ax.spines.values():
            side.set_visible(True)
        if row < 2:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Along stem (µm)", labelpad=1)
        if row == 0:
            ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, handlelength=0.8, borderaxespad=0.1, columnspacing=1.0,
                      handletextpad=0.3)
        style.letter(ax, tag, dx=-0.145, dy=0.84)
        maps.append(dict(seed=seed, step=step + 1, tone_Hz=tone, largest_at_half_height_kPa=float(pressure.max() / 1e3),
                         stem_peak_kPa=float(knobs["stem_peak_Pa"][step] / 1e3), median_kPa=float(np.median(pressure) / 1e3)))
    bar = fig.colorbar(image, cax=place(0.62 + map_width_in + 0.08, maps_bottom_in, 0.09, maps_top_in - maps_bottom_in))
    bar.set_label("Pressure (kPa)", labelpad=2)
    bar.outline.set_linewidth(0.5)

    # d：随机抽旋钮时，竖通道里最大的声压是一片的几倍
    ax = place(5.3, maps_bottom_in, 1.8, maps_top_in - maps_bottom_in)
    low, mid, high, top_one = np.percentile(ratios, [10, 50, 90, 99], axis=1)
    ax.fill_between(tones / 1e6, low, high, color=BLUE, alpha=0.2, lw=0, label="10–90 % of draws")
    ax.plot(tones / 1e6, mid, color=BLUE, label="median")
    ax.plot(tones / 1e6, top_one, color="#08306B", label="99th percentile")
    ax.axhline(cap / single, color="k", lw=0.6, ls=(0, (4, 2)), label="cap")
    ax.set_ylim(0, 7.6)
    ax.set_xlabel("Tone (MHz)")
    ax.set_ylabel("Largest pressure in stem ÷ one-disc pressure")
    ax.legend(loc="lower right", handlelength=1.4, borderaxespad=0.2, labelspacing=0.25)
    style.letter(ax, "d", dx=-0.22, dy=0.975)

    # 整批：每一步开始时每个粒子处的声压（按泡数加权）
    full = sorted({int(seed) for seed in data["seed"]})
    rows = pressure_at_particles(data_dir, full, discs, site)
    everywhere = np.concatenate([row["pressure_Pa"] for row in rows]) / 1e3
    weight = np.concatenate([row["bubbles"] for row in rows]).astype(float)
    tone_of = np.concatenate([np.full(len(row["pressure_Pa"]), row["tone_Hz"]) for row in rows])
    peak = data["stem_peak_Pa"] / 1e3

    # e：最大处的声压（每步一个数）和泡所在位置的声压（每个泡一个数）
    ax = bottom_row[0]
    edges = np.arange(0, cap / 1e3 + 1.5, 1.0)
    ax.hist(peak, bins=edges, weights=np.full(len(peak), 100 / len(peak)), histtype="stepfilled", color=GREY, alpha=0.55, lw=0,
            label="largest in stem")
    ax.hist(everywhere, bins=edges, weights=100 * weight / weight.sum(), histtype="step", color=BLUE, lw=0.9, label="at the bubbles")
    ax.set_xlabel("Pressure (kPa)")
    ax.set_ylabel("Share of steps or bubbles (%)")
    ax.set_xticks([0, 10, 20, 30])
    ax.legend(loc="upper right", handlelength=1.0, borderaxespad=0.0, labelspacing=0.25)
    style.letter(ax, "e", dx=-0.27, dy=1.0)

    # f：这两个量随音调（中位数；泡所在位置另画 10–90 % 的范围）
    ax = bottom_row[1]
    at_bubbles = np.array([weighted_percentile(everywhere[tone_of == tone], weight[tone_of == tone], [10, 50, 90]) for tone in tones])
    ax.plot(tones / 1e6, [np.median(peak[data["tone_Hz"] == tone]) for tone in tones], color=GREY, label="largest in stem")
    ax.fill_between(tones / 1e6, at_bubbles[:, 0], at_bubbles[:, 2], color=BLUE, alpha=0.2, lw=0)
    ax.plot(tones / 1e6, at_bubbles[:, 1], color=BLUE, label="at the bubbles")
    ax.set_ylim(0, cap / 1e3)
    ax.set_xlabel("Tone (MHz)")
    ax.set_ylabel("Pressure (kPa)")
    ax.legend(loc="upper right", handlelength=1.2, borderaxespad=0.0, labelspacing=0.25)
    style.letter(ax, "f", dx=-0.27, dy=1.0)

    # g：交给模型的每个泡泡团这一步有没有分裂，随它所在位置的声压（它的泡的平均），分几段音调
    by_step = {(row["seed"], row["step"]): row for row in rows}
    clump_pressure, clump_split, clump_tone = [], [], []
    for n in range(len(data["seed"])):
        row = by_step[int(data["seed"][n]), int(data["step"][n])]
        for i in np.flatnonzero(data["before_mask"][n]):
            mine = row["owner"] == data["before_id"][n, i]
            if mine.any():
                clump_pressure.append(np.average(row["pressure_Pa"][mine], weights=row["bubbles"][mine]) / 1e3)
                clump_split.append((data["after_from"][n, :, i] > 0).sum() > 1)
                clump_tone.append(row["tone_Hz"] / 1e6)
    clump_pressure, clump_split, clump_tone = np.array(clump_pressure), np.array(clump_split), np.array(clump_tone)
    ax = bottom_row[2]
    edges = np.arange(0, cap / 1e3 + 0.1, 3.0)
    centre = (edges[:-1] + edges[1:]) / 2
    split_table = []
    for (a, b), colour in zip(TONE_BANDS_MHZ, BAND_COLOURS):
        band = (clump_tone >= a - 1e-6) & (clump_tone <= b + 1e-6)
        count = np.array([(band & (clump_pressure >= lo) & (clump_pressure < hi)).sum() for lo, hi in zip(edges[:-1], edges[1:])])
        rate = np.array([100 * clump_split[band & (clump_pressure >= lo) & (clump_pressure < hi)].mean() if c >= 30 else np.nan
                         for (lo, hi), c in zip(zip(edges[:-1], edges[1:]), count)])
        ax.plot(centre, rate, "-o", ms=2, color=colour, label=f"{a:.2f}–{b:.2f}")
        split_table.append(dict(tones_MHz=[a, b], clumps=int(band.sum()), split_percent=round(100 * float(clump_split[band].mean()), 1),
                                by_pressure=[dict(kPa=[float(lo), float(hi)], clumps=int(c), split_percent=None if np.isnan(r) else round(float(r), 1))
                                             for lo, hi, c, r in zip(edges[:-1], edges[1:], count, rate)]))
    ax.set_xlim(0, cap / 1e3)
    ax.set_xticks([0, 10, 20, 30])
    ax.set_ylim(0, 1.45 * ax.get_ylim()[1])
    ax.set_xlabel("Pressure at the clump (kPa)")
    ax.set_ylabel("Clumps that split (%)")
    ax.legend(title="Tone (MHz)", title_fontsize=6, loc="upper left", handlelength=1.4, borderaxespad=0.0, labelspacing=0.2,
              ncol=2, columnspacing=1.0)
    style.letter(ax, "g", dx=-0.27, dy=1.0)

    style.save(fig, out_dir, "fig_loudness")
    plt.close(fig)
    above = ratios > cap / single
    return dict(
        single_disc_pressure_at_aim_kPa=single / 1e3, largest_pressure_in_stem_kPa=cap / 1e3, maps=maps,
        random_draws=dict(per_tone=draws, tones=len(tones),
                          ratio_median_range=[float(mid.min()), float(mid.max())], ratio_p90_range=[float(high.min()), float(high.max())],
                          ratio_p99_range=[float(top_one.min()), float(top_one.max())],
                          percent_of_draws_above_cap=round(100 * float(above.mean()), 2),
                          percent_above_cap_per_tone_range=[round(100 * float(above.mean(axis=1).min()), 2),
                                                            round(100 * float(above.mean(axis=1).max()), 2)]),
        batch=dict(steps=len(peak), percent_of_steps_at_cap=round(100 * float(np.mean(peak >= cap / 1e3 - 1e-9)), 2),
                   largest_in_stem_kPa=dict(zip(("p10", "median", "p90"), np.percentile(peak, [10, 50, 90]).round(2).tolist())),
                   at_the_bubbles_kPa=dict(zip(("p10", "median", "p90", "p99"),
                                               weighted_percentile(everywhere, weight, [10, 50, 90, 99]).round(2).tolist())),
                   percent_of_bubbles_above_15_kPa=round(100 * float(weight[everywhere > 15].sum() / weight.sum()), 1),
                   percent_of_bubbles_above_18_kPa=round(100 * float(weight[everywhere > 18].sum() / weight.sum()), 1),
                   at_the_bubbles_median_per_tone_kPa_range=[float(at_bubbles[:, 1].min()), float(at_bubbles[:, 1].max())]),
        clumps=dict(count=len(clump_split), split_percent=round(100 * float(clump_split.mean()), 1), by_tone_band=split_table),
    )


def main(site_json, data_dir, out_dir, draws=4000):
    style.use_arial()
    site = json.loads(Path(site_json).read_text())
    data_dir = Path(data_dir)
    cfg = json.loads((HERE / "configs" / "generator.json").read_text())
    discs = helmet.load_discs(HERE / cfg["helmet"]["file"])
    stem = chip.walled_stem(chip.load_cavity(Path(site["simulator_root"]), cfg["chip"]["apparatus"]))
    data = dict(np.load(data_dir / "dataset.npz"))
    tones, ratios = random_draw_ratios(discs, cfg, stem, site, int(draws))
    numbers = figure_loudness(data_dir, data, cfg, site, discs, stem, tones, ratios, out_dir)
    numbers["other_one_disc_pressures"] = figure_choice(ratios, cfg, out_dir)
    (Path(out_dir) / "LOUDNESS.json").write_text(json.dumps(numbers, indent=1) + "\n")
    print(json.dumps(numbers, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
