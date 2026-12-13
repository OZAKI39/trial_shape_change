"""扁的泡泡团往哪边转，是不是由它所在位置的声场决定。只用样本和造样本时的声场公式，不用模型。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境）：
    python -m worldmodel.figures.turning DATA_DIR OUT_DIR
写出 OUT_DIR/fig_turning（PNG + PDF）和 OUT_DIR/TURNING.json（图上的数、挑了哪个团）。

看哪些团：整批样本里没有分裂合并的团；"扁的团" = 之前扁的程度 (长 − 宽) / (长 + 宽) 超过 ELONGATED（圆的团长轴方向没有意义）。
转了几度 = 之后的长轴方向 − 之前的，折到 −90°…90°，朝"横跨通道"那边转为正。
声场的"拧劲"（twist）：泡在低音调下被拉向声音大的地方，高音调下被拉向声音小的地方（团往哪边挪就是这样定的，见 slope.py），
    所以声场对团上每一点的拉力方向 = ± |p|² 的斜率。沿长轴从一头到另一头取 POINTS 个点，每个点的拉力对团中心的力矩加起来取平均：
    拧劲 = 平均[ 这个点离中心多远 ×（长轴方向 × 斜率）]，正的 = 斜率把长轴朝角度增大的方向拧。
    它等于把团当成一根杆、让每一点都顺着斜率走时，这根杆转的方向。低音调下团应当顺着拧劲转，高音调下应当逆着转。
图（绿 = 相机看到的；黑 = 相机看到的和声场公式算的之间的关系）：
    a  一个真实的扁团（高音调那一段里最平常的一个，挑法见下）：底色是这一步旋钮在它周围的 |p|²（越深越大），
       黑椭圆 = 之前，绿椭圆 = 之后；两头的黑箭头 = 声场对这一头的拉力减去对团中心的拉力（把团拧转、拉长的那一部分）
    b  团所在位置的声压越大，转得越多：转的角度（绝对值）的中位数
    c  转的角度和拧劲的排序相关，分六段音调（0 = 没有关系）
    d  往声场说的那边去的占几成：挪动（真实挪动超过 MOVED_UM）对转向（转了超过 CLEAR_TURN_DEG），低音调、高音调各一组；虚线 = 瞎猜
    e  转得多的团，面积也变得多：按转了几度分档，面积变化（绝对值）的中位数
    f  高音调那一段：转的角度和拧劲的排序相关，按团所在位置的声压分档
a 里的团怎么挑：高音调那一段、之前扁的程度超过 CLEARLY_ELONGATED、转了超过 CLEAR_TURN_DEG 的团里，
    "转了几度（绝对值）"和"拧劲（绝对值）"在这些团里的排位都最接近正中的那一个。
带状范围和误差线：把运行整条有放回重抽 BOOTSTRAPS 次得到的 2.5 %–97.5 % 范围。
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from scipy.stats import rankdata, spearmanr

from ..datagen import helmet
from ..datagen.practice import sound_at
from . import style
from .deformation import ELONGATED, turn
from .practice import BANDS_MHZ, GRID, HALF_UM, MOVED_UM
from .slope import interval

GREEN, GREY = "#009E73", "#7A7A7A"
POINTS = 9                 # 沿长轴取几个点
CLEAR_TURN_DEG = 1.0       # 转了超过这么多的团才谈"往哪边转"
CLEARLY_ELONGATED = 0.3    # a 图里的例子从这么扁的团里挑，画出来才看得清长轴
TONE_BANDS_MHZ = ((0.10, 0.30), (0.35, 0.55), (0.60, 0.95), (1.00, 1.45), (1.50, 1.95), (2.00, 2.75))
PRESSURE_EDGES_KPA = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 40.0)
HIGH_PRESSURE_EDGES_KPA = (0.0, 4.0, 8.0, 40.0)
TURN_EDGES_DEG = (0.0, 3.0, 10.0, 30.0, 90.0)
PULL_SIGN = (+1.0, -1.0)   # 低音调那一段拉力顺着斜率，高音调那一段逆着（BANDS_MHZ 的第一段、最后一段）


def inside(tone_MHz, band):
    return (tone_MHz > band[0] - 0.01) & (tone_MHz < band[1] + 0.01)


def points_with_range(ax, x, parts, colour):
    """一串带范围的点连成线。"""
    value = np.array([part["value"] for part in parts])
    ax.errorbar(x, value, yerr=[value - [part["low"] for part in parts], [part["high"] for part in parts] - value],
                color=colour, marker="o", ms=2.6, lw=0.8, ecolor="k", elinewidth=0.4)


def main(data_dir, out_dir):
    style.use_arial()
    data_dir = Path(data_dir)
    data = dict(np.load(data_dir / "dataset.npz"))
    cfg = json.loads(next(iter(sorted(data_dir.glob("runs/run_*/RUN.json")))).read_text())["config"]
    discs = helmet.load_discs(Path(__file__).resolve().parents[2] / cfg["helmet"]["file"])
    rng = np.random.default_rng(0)

    # 没有分裂合并的团：之前、之后
    quiet = ~(data["split"] | data["merge"] | data["merge_with_other"])
    row, slot = np.nonzero(data["after_mask"] & quiet[:, None])
    parent = data["after_from"][row, slot].argmax(axis=1)
    before, after = data["before"][row, parent, :8].astype(float), data["after"][row, slot].astype(float)
    seed, tone = data["seed"][row], data["tone_Hz"][row] / 1e6
    flat = lambda numbers: (numbers[:, 3] - numbers[:, 4]) / (numbers[:, 3] + numbers[:, 4])
    turned = turn(after[:, 5] - before[:, 5])
    move = after[:, :2] - before[:, :2]
    area_change = 100 * np.abs(np.log(after[:, 2] / before[:, 2]))

    # 声场：沿每个团的长轴取 POINTS 个点（正中那个点就是团的中心）
    angle = np.deg2rad(before[:, 5])
    axis = np.stack([np.cos(angle), np.sin(angle)], axis=-1)                       # 长轴方向（沿、横）
    reach = 0.5 * before[:, 3, None] * np.linspace(-1.0, 1.0, POINTS)              # 团 × 点：离中心多远（微米）
    squared, slope = sound_at(data["tone_Hz"][row], data["strength"][row], data["timing_rad"][row],
                              before[:, None, :2] + reach[:, :, None] * axis[:, None], cfg, discs)
    twist = (reach * (axis[:, None, 0] * slope[..., 1] - axis[:, None, 1] * slope[..., 0])).mean(axis=1)
    pressure_kPa = np.sqrt(squared[:, POINTS // 2]) / 1e3
    slope_here = slope[:, POINTS // 2]
    along_slope = (move * slope_here).sum(axis=1)                                  # 正的 = 朝声音变大的一边挪

    elongated = flat(before) > ELONGATED
    each = lambda used, statistic: interval(lambda times: statistic(np.repeat(used, times)), seed[used], rng)
    rank = lambda used: each(used, lambda pairs: spearmanr(turned[pairs], twist[pairs])[0])

    # b：声压越大转得越多
    by_pressure = []
    for low, high in zip(PRESSURE_EDGES_KPA[:-1], PRESSURE_EDGES_KPA[1:]):
        used = np.flatnonzero(elongated & (pressure_kPa >= low) & (pressure_kPa < high))
        by_pressure.append(dict(pressure_kPa=[low, high], clumps=int(len(used)), median_pressure_kPa=float(np.median(pressure_kPa[used])),
                                median_turn_deg=each(used, lambda pairs: np.median(np.abs(turned[pairs]))),
                                median_move_um=float(np.median(np.hypot(*move[used].T)))))
    # c：转向和拧劲的排序相关，分音调
    by_tone = []
    for band in TONE_BANDS_MHZ:
        used = np.flatnonzero(elongated & inside(tone, band))
        by_tone.append(dict(band_MHz=list(band), clumps=int(len(used)), median_turn_deg=float(np.median(np.abs(turned[used]))), rank_correlation=rank(used)))
    # d：往声场说的那边去的占几成
    way = {}
    for name, band, sign in zip(("low", "high"), (BANDS_MHZ[0], BANDS_MHZ[-1]), PULL_SIGN):
        moved = np.flatnonzero(inside(tone, band) & (np.hypot(*move.T) > MOVED_UM))
        turning = np.flatnonzero(inside(tone, band) & elongated & (np.abs(turned) > CLEAR_TURN_DEG))
        way[name] = dict(band_MHz=list(band), pull_sign=sign,
                         moves=dict(clumps=int(len(moved)), **each(moved, lambda pairs: np.mean(sign * along_slope[pairs] > 0))),
                         turns=dict(clumps=int(len(turning)), **each(turning, lambda pairs: np.mean(sign * twist[pairs] * turned[pairs] > 0))))
    # e：转得多的团，形状也变得多
    by_turn = []
    for low, high in zip(TURN_EDGES_DEG[:-1], TURN_EDGES_DEG[1:]):
        used = np.flatnonzero(elongated & (np.abs(turned) >= low) & (np.abs(turned) < high))
        by_turn.append(dict(turn_deg=[low, high], clumps=int(len(used)), median_area_change_percent=each(used, lambda pairs: np.median(area_change[pairs])),
                            flat_before_median=float(np.median(flat(before)[used])), flat_after_median=float(np.median(flat(after)[used])),
                            round_after_share=float(np.mean(flat(after)[used] < 0.1)), median_pressure_kPa=float(np.median(pressure_kPa[used]))))
    # f：高音调那一段，按声压分档
    high_band = BANDS_MHZ[-1]
    high_by_pressure = []
    for low, high in zip(HIGH_PRESSURE_EDGES_KPA[:-1], HIGH_PRESSURE_EDGES_KPA[1:]):
        used = np.flatnonzero(elongated & inside(tone, high_band) & (pressure_kPa >= low) & (pressure_kPa < high))
        high_by_pressure.append(dict(pressure_kPa=[low, high], clumps=int(len(used)), median_turn_deg=float(np.median(np.abs(turned[used]))),
                                     rank_correlation=rank(used)))

    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 4.1))
    upper = fig.add_gridspec(1, 3, left=0.03, right=0.985, top=0.93, bottom=0.62, wspace=0.42, width_ratios=(1.55, 1, 1))  # a 的右边留给图例
    lower = fig.add_gridspec(1, 3, left=0.085, right=0.985, top=0.43, bottom=0.14, wspace=0.5)
    axes = [fig.add_subplot(grid[0, k]) for grid in (upper, lower) for k in range(3)]

    # a：一个真实的扁团
    ax = axes[0]
    fit = np.flatnonzero(inside(tone, high_band) & (flat(before) > CLEARLY_ELONGATED) & (np.abs(turned) > CLEAR_TURN_DEG))
    place = lambda value: rankdata(np.abs(value[fit])) / len(fit) - 0.5
    i = fit[np.argmin(place(turned) ** 2 + place(twist) ** 2)]
    centre = before[i, :2]
    span = np.linspace(-HALF_UM, HALF_UM, GRID)
    along, across = np.meshgrid(centre[0] + span, centre[1] + span)
    shade, _ = sound_at(data["tone_Hz"][[row[i]]], data["strength"][[row[i]]], data["timing_rad"][[row[i]]],
                        np.stack([along.ravel(), across.ravel()], axis=-1)[None], cfg, discs)
    ax.imshow(shade.reshape(GRID, GRID), extent=(along.min(), along.max(), across.max(), across.min()), cmap="Greys", vmin=shade.min(),
              vmax=shade.max() + 0.6 * np.ptp(shade), interpolation="bilinear")
    ax.add_patch(Ellipse(centre, before[i, 3], before[i, 4], angle=before[i, 5], facecolor="none", edgecolor="k", lw=0.8))
    ax.add_patch(Ellipse(after[i, :2], after[i, 3], after[i, 4], angle=after[i, 5], facecolor="none", edgecolor=GREEN, lw=0.8))
    pull = PULL_SIGN[-1] * (slope[i, [0, -1]] - slope_here[i])                      # 两头的拉力减去中心的拉力
    pull = 0.4 * HALF_UM * pull / np.hypot(*pull.T).max()
    for end, vector in zip(centre + reach[i, [0, -1], None] * axis[i], pull):
        ax.annotate("", xy=end + vector, xytext=end, arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2, mutation_scale=7, shrinkA=0, shrinkB=0))
    ax.plot([centre[0] + 0.5 * HALF_UM, centre[0] + 0.5 * HALF_UM + 20], [centre[1] + 0.86 * HALF_UM] * 2, color="k", lw=1.2, solid_capstyle="butt")
    ax.text(centre[0] + 0.5 * HALF_UM + 10, centre[1] + 0.82 * HALF_UM, "20 µm", ha="center", va="bottom", fontsize=6)
    ax.set_xlim(along.min(), along.max())
    ax.set_ylim(across.max(), across.min())
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(True)
    ax.legend(handles=[Line2D([], [], color="k", label="before"), Line2D([], [], color=GREEN, label="after"),
                       Line2D([], [], color="k", marker=">", ms=3, label="field's pull on the ends,\nrelative to the centre")],
              loc="lower left", bbox_to_anchor=(1.03, 0.0), handlelength=1.3, borderaxespad=0.0, labelspacing=0.4)
    ax.set_anchor("W")
    example = dict(seed=int(seed[i]), step=int(data["step"][row[i]]), tone_MHz=float(tone[i]), candidates=int(len(fit)),
                   flat_before=float(flat(before)[i]), turn_deg=float(turned[i]), twist=float(twist[i]),
                   turned_the_way_the_field_says=bool(PULL_SIGN[-1] * twist[i] * turned[i] > 0), pressure_kPa=float(pressure_kPa[i]))

    # b
    ax = axes[1]
    points_with_range(ax, [part["median_pressure_kPa"] for part in by_pressure], [part["median_turn_deg"] for part in by_pressure], GREEN)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
    ax.minorticks_off()
    ax.set_xlabel("Sound pressure at the clump (kPa)")
    ax.set_ylabel("Median turn of the\nlong axis in one step (°)")
    ax.set_ylim(0, None)
    # c
    ax = axes[2]
    ax.axhline(0, color=GREY, lw=0.6)
    points_with_range(ax, [np.mean(part["band_MHz"]) for part in by_tone], [part["rank_correlation"] for part in by_tone], "k")
    ax.set_xlabel("Tone (MHz)")
    ax.set_ylabel("Rank correlation,\nturn vs field's twist")
    ax.set_ylim(-1, 1)
    # d
    ax = axes[3]
    ax.axhline(50, color="k", lw=0.4, ls=(0, (4, 3)))
    names = []
    for column, (name, kind) in enumerate((("low", "moves"), ("low", "turns"), ("high", "moves"), ("high", "turns"))):
        part = way[name][kind]
        ax.errorbar(column, 100 * part["value"], yerr=[[100 * (part["value"] - part["low"])], [100 * (part["high"] - part["value"])]],
                    fmt="o", ms=3.0, color=GREEN, ecolor="k", elinewidth=0.4)
        names.append(kind)
    ax.set_xticks(range(4), names)
    for column, name in ((0.5, "low"), (2.5, "high")):  # 每一段音调写在它那两列的下面
        ax.text(column, -0.2, f"{way[name]['band_MHz'][0]:g}–{way[name]['band_MHz'][1]:g} MHz", transform=ax.get_xaxis_transform(), ha="center", va="top")
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Going the way\nthe field says (%)")
    # e
    ax = axes[4]
    points_with_range(ax, range(len(by_turn)), [part["median_area_change_percent"] for part in by_turn], GREEN)
    ax.set_xticks(range(len(by_turn)), [f"{part['turn_deg'][0]:g}–{part['turn_deg'][1]:g}" for part in by_turn])
    ax.set_xlim(-0.5, len(by_turn) - 0.5)
    ax.set_xlabel("Turn of the long axis (°)")
    ax.set_ylabel("Median area change\nin the same step (%)")
    ax.set_ylim(0, None)
    # f
    ax = axes[5]
    ax.axhline(0, color=GREY, lw=0.6)
    points_with_range(ax, range(len(high_by_pressure)), [part["rank_correlation"] for part in high_by_pressure], "k")
    ax.set_xticks(range(len(high_by_pressure)), [f"{part['pressure_kPa'][0]:g}–{part['pressure_kPa'][1]:g}" for part in high_by_pressure])
    ax.set_xlim(-0.5, len(high_by_pressure) - 0.5)
    ax.set_xlabel("Sound pressure at the clump (kPa)")
    ax.set_ylabel("Rank correlation,\nturn vs field's twist")
    ax.set_ylim(-1, 1)

    for ax, text in zip(axes, "abcdef"):
        style.letter(ax, text, dx=-0.02 if text == "a" else -0.27)  # a 没有纵轴的字，字母贴着图
    style.save(fig, out_dir, "fig_turning")

    all_elongated = np.flatnonzero(elongated)
    record = dict(data_dir=str(data_dir.resolve()), runs=int(len(np.unique(seed))), quiet_clumps=int(len(row)), elongated=ELONGATED,
                  elongated_clumps=int(len(all_elongated)), points_along_the_long_axis=POINTS, clear_turn_deg=CLEAR_TURN_DEG, moved_um=MOVED_UM,
                  median_turn_deg=float(np.median(np.abs(turned[all_elongated]))), median_length_um=float(np.median(before[all_elongated, 3])),
                  by_pressure=by_pressure, by_tone=by_tone, way_the_field_says=way, by_turn=by_turn,
                  high_tones_by_pressure=dict(band_MHz=list(high_band), bins=high_by_pressure), example=example)
    (Path(out_dir) / "TURNING.json").write_text(json.dumps(record, indent=1, ensure_ascii=False))
    print("elongated clumps", len(all_elongated), "of", len(row), "| example", example)
    for part in by_pressure:
        print(f"  pressure {part['pressure_kPa']} kPa: n {part['clumps']} median turn {part['median_turn_deg']['value']:.2f} "
              f"({part['median_turn_deg']['low']:.2f}..{part['median_turn_deg']['high']:.2f}) move {part['median_move_um']:.2f} um")
    for part in by_tone:
        r = part["rank_correlation"]
        print(f"  tone {part['band_MHz']} MHz: n {part['clumps']} rank correlation {r['value']:+.2f} ({r['low']:+.2f}..{r['high']:+.2f})")
    for name in way:
        for kind in ("moves", "turns"):
            part = way[name][kind]
            print(f"  {name} {kind}: n {part['clumps']} the way the field says {100 * part['value']:.0f}% ({100 * part['low']:.0f}..{100 * part['high']:.0f})")
    for part in by_turn:
        m = part["median_area_change_percent"]
        print(f"  turn {part['turn_deg']} deg: n {part['clumps']} area change {m['value']:.1f}% ({m['low']:.1f}..{m['high']:.1f}) round after {100 * part['round_after_share']:.0f}%")
    for part in high_by_pressure:
        r = part["rank_correlation"]
        print(f"  high tones, pressure {part['pressure_kPa']} kPa: n {part['clumps']} rank correlation {r['value']:+.2f} ({r['low']:+.2f}..{r['high']:+.2f})")


if __name__ == "__main__":
    main(*sys.argv[1:3])
