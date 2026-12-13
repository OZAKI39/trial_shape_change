"""“保持”测试里，团变形以后它自己的跷跷板频率挪到了哪里、保持用的音调落在它的哪一边（英文图和动画）。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境）：
    python -m worldmodel.figures.hold_modes DATA_DIR HOLD_DIR DEFORMED_DIR OUT_DIR [MOVIES]
HOLD_DIR：保持测试的文件夹（PLANS、MEASURED、executions）；DEFORMED_DIR：planner/spectrum.py deformed 写了 DEFORMED.npz 的文件夹。
MOVIES：不写 = 图和动画都做；no = 只画图、算数。写出：
    HOLD_MODES.json        图上用到的全部数
    fig_modes_shift        团被顺着连线拉长了多少（横）和它此刻自己的跷跷板频率是起点时的几成（纵）；每个点 = 一次仿真的一步结束那一刻
    fig_modes_side         随保持的时间：保持用的音调已经落到团此刻的跷跷板频率上面的那些次占几成（每个倍数一条线）
    fig_modes_next         音调在团此刻的跷跷板频率下面 / 上面时：声音沿连线方向的力朝外的占几成、下一步里团真的顺着连线变长的占几成
    modes_<档>.mp4          动画（另存最后一刻的 .png、.pdf）：同一个起点、同一个方向、三个倍数各一列。上 = 粒子在声压底色上怎么动，
                           下 = 这一步开始时整团"两半反着振"的响应随音调怎么变（灰 = 起点时），竖线 = 保持用的音调
两样读数：
  "此刻自己的跷跷板频率"：同 figures/spectrum.py，波谷压在团此刻的中心、只开这一对喇叭时，"两半反着振的那一份 ÷ 各振各的"
  最大的那个音调。表里每 50 kHz 才有一个音调，所以另外用最大的那一点和左右两点（取对数）配一条抛物线，读它的顶点
  （planner/spectrum.py 的 dipole_peak；read 里的 fine）。
  "音调在它的哪一边"：用保持测试原样的旋钮算，整团"两半反着振"的节拍比各振各的慢了多少度。慢不到 90°（四分之一拍）= 音调在
  此刻的跷跷板频率下面，慢过 90° = 在上面（和推秋千一样：推得比秋千自己的节拍慢，秋千跟得上；推得快，秋千落在后面）。
  这一样不受"每 50 kHz 一个音调"的限制，所以"哪一边"都按它算。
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
from ..planner import pairs, spectrum
from . import hold
from . import pairs as pair_figures
from . import style
from .architecture import FRAME, INK, MAIN
from .hold import RATIO_COLOURS
from .objective import FIELD_MAP
from .pairs import GREY, LEGEND_ALPHA, PRESSURE_TOP_KPA, TEXT_PT
from .runs import Run

HERE = Path(__file__).resolve().parents[2]
WIDTH_IN, HEIGHT_IN, DPI = 7.2, 4.05, 800 / 3   # 动画一张画面 1920 × 1080 像素
FRAMES_PER_SECOND, HOLD_FRAMES, MOVIE_EVERY = 10, 8, 2
SHIFT_EDGES = (-200.0, -30.0, -10.0, -2.0, 2.0, 10.0, 30.0, 60.0, 400.0)   # "拉长了多少"分成这几段，各取一个中位数（%）
SHIFT_SHOWN, SHIFT_RANGE = (-80.0, 130.0), (0.55, 1.45)                  # fig_modes_shift 横轴（%）、纵轴画到哪里
QUICK_MOMENTS = (5, 8, 12, 25, 50, 100, 150, 200, 250)                   # HOLD_MODES.json 里列出保持过程中这几个存下来的时刻的形状


def read(deformed, plans, measured, t):
    """从 DEFORMED.npz 读出每个起点 × 倍数 × 方向 × 步的几个数（t：hold.over_time 的结果）。返回 dict（没算到的是 NaN）：
        gain（… × 音调）   两半反着振的那一份 ÷ 各振各的
        grid, fine         团此刻自己的跷跷板频率（Hz）：表里最强的那个音调；抛物线顶点
        held_over          保持用的音调 ÷ fine
        lag_deg            保持用的音调下，整团"两半反着振"比各振各的慢了多少度；above：慢过 90°（音调在此刻的跷跷板频率上面）
        gain_held          保持用的音调下，两半反着振的那一份 ÷ 各振各的（用保持测试原样的旋钮算）
        force_along, force_across   用保持测试原样的旋钮算的此刻的力：想让团沿连线、垂直连线各变大多少（% 每步，正 = 朝外）
        total              到这一步结束，团真的沿连线比垂直方向多变了多少（%，ln × 100）；change（… 少一步）：其中这一步里变的
        change_along, change_across（… 少一步）   这一步里团沿连线、垂直连线的大小各变了多少（%）
        reached            这一刻算到了没有；index（倍数 × 方向）：这一组在 DEFORMED.npz 的组里是第几个；ratios
    """
    tones, step_s, moments = deformed["tones_Hz"], float(np.diff(deformed["times_s"])[0]), deformed["moments"]
    ratios, axes = t["ratios"], plans["pair_axis"]
    index = np.array([[int(np.flatnonzero((deformed["group_pair"] == k) & (deformed["group_ratio"] == ratio))[0])
                       for k in range(len(axes))] for ratio in ratios])
    by = lambda name: deformed[name][:, index]
    reached = by("reached")
    over = lambda a, b: np.divide(a, b, out=np.full(a.shape, np.nan, complex), where=np.isfinite(a))   # 没算到的留 NaN
    gain = np.abs(over(by("seesaw"), by("seesaw_alone")))
    grid, fine = spectrum.dipole_peak(tones, gain, reached)
    held = over(by("held_seesaw"), by("held_seesaw_alone"))
    lag = -np.degrees(np.angle(held))
    total = t["change"][..., moments]
    spread = measured["spread_um2"][:, t["index"]][:, :, :, moments]                               # 起点 × 倍数 × 方向 × 步 × 2 × 2
    size = lambda turn: 100 * np.log(np.stack([pairs.size_along(spread[:, :, k], turn(axes[k])) for k in range(len(axes))], axis=2))
    return dict(gain=gain, grid=grid, fine=fine, held_over=by("held_tone_Hz")[..., None] / fine, lag_deg=lag, above=lag > 90, gain_held=np.abs(held), reached=reached,
                force_along=100 * step_s * by("held_rate_along"), force_across=100 * step_s * by("held_rate_across"),
                total=total, change=np.diff(total, axis=-1), change_along=np.diff(size(lambda axis: axis), axis=-1),
                change_across=np.diff(size(lambda axis: np.array([-axis[1], axis[0]])), axis=-1), index=index, ratios=ratios)


def spread_of(values):
    """这些数（不算 NaN）有几个、中位数、上下四分位。"""
    values = values[np.isfinite(values)]
    return dict(counted=int(len(values)), **({} if len(values) == 0 else dict(
        median=float(np.median(values)), p25=float(np.percentile(values, 25)), p75=float(np.percentile(values, 75)))))


def share(hit, counted):
    """counted 里 hit 的占几成（一个都没有时是 None）。"""
    return float(hit[counted].mean()) if counted.any() else None


def sides(r, cases, ratio):
    """音调在团此刻的跷跷板频率下面 / 上面的那些步（每一步开始那一刻）各是什么样。cases：哪些起点；ratio：第几个倍数（None = 全部）。"""
    pick = lambda v: v[cases] if ratio is None else v[cases, ratio]
    above, change = pick(r["above"])[..., :-1], pick(r["change"])
    along, across = pick(r["force_along"])[..., :-1], pick(r["force_across"])[..., :-1]
    out = {}
    for name, side in (("below", np.isfinite(change) & ~above), ("above", np.isfinite(change) & above)):
        out[name] = dict(steps=int(side.sum()), force_along_percent_per_step=spread_of(along[side]), share_force_along_outward=share(along > 0, side),
                         force_across_percent_per_step=spread_of(across[side]), share_force_across_outward=share(across > 0, side),
                         share_force_along_minus_across_positive=share(along > across, side),
                         change_along_minus_across_percent=spread_of(change[side]), share_stretches_along_pair_axis=share(change > 0, side),
                         share_longer_along=share(pick(r["change_along"]) > 0, side), share_wider_across=share(pick(r["change_across"]) > 0, side))
    return out


def crossing(r, cases, ratio):
    """这些次里，音调是哪一步落到团此刻的跷跷板频率上面的，那时团被拉长了多少，最后变成什么样。"""
    above, total = r["above"][cases, ratio], r["total"][cases, ratio]
    ever, first = above.any(axis=-1), above.argmax(axis=-1)
    crossed, never, final = ever & ~above[..., 0], ~ever, total[..., -1]
    at = np.take_along_axis(total, first[..., None], axis=-1)[..., 0]
    end = lambda runs: dict(spread_of(final[runs]), share_stretched=share(final > 0, runs & np.isfinite(final)))
    return dict(runs=int(above[..., 0].size), above_at_start=int(above[..., 0].sum()), never_above=int(never.sum()),
                first_above_after_steps={str(int(n)): int((crossed & (first == n)).sum()) for n in np.unique(first[crossed])},
                change_when_first_above_percent=spread_of(at[crossed]), end_change_if_above_within_2_steps=end(ever & (first <= 2)),
                end_change_if_never_above=end(never))


def numbers(deformed, plans, record, measured, t, r):
    """写进 HOLD_MODES.json 的数。"""
    steps, everyone = len(deformed["moments"]) - 1, np.ones(len(plans["row"]), bool)
    groups = [("all", everyone)] + [(size, plans["size"] == n) for n, size in enumerate(record["sizes"])]
    over_time, cross, side = {}, {}, {}
    for i, ratio in enumerate(r["ratios"]):
        for name, cases in groups:
            rows = {}
            for step in range(steps + 1):
                ok = r["reached"][cases, i][..., step]
                value = lambda key: r[key][cases, i][..., step]
                rows[f"after_{step}_steps"] = dict(
                    runs=int(ok.sum()), share_held_above_own_dipole=share(value("above"), ok), lag_deg=spread_of(value("lag_deg")),
                    own_dipole_MHz=spread_of(value("fine") / 1e6), own_dipole_relative_to_start=spread_of(value("fine") / r["fine"][cases, i][..., 0]),
                    share_strongest_table_tone_moved=share(value("grid") != r["grid"][cases, i][..., 0], ok),
                    held_over_own_dipole=spread_of(value("held_over")), share_held_above_fitted_peak=share(value("held_over") > 1, ok),
                    dipole_response_at_held_frequency=spread_of(value("gain_held")),
                    force_along_percent_per_step=spread_of(value("force_along")), share_force_along_outward=share(value("force_along") > 0, ok),
                    force_across_percent_per_step=spread_of(value("force_across")),
                    change_so_far_percent=spread_of(r["total"][cases, i][..., step]))
            over_time.setdefault(f"x{ratio:.1f}", {})[name] = rows
            cross.setdefault(f"x{ratio:.1f}", {})[name] = crossing(r, cases, i)
            side.setdefault(f"x{ratio:.1f}", {})[name] = sides(r, cases, i)
    side["all_ratios"] = {name: sides(r, cases, None) for name, cases in groups}
    later = r["reached"] & (np.arange(steps + 1) > 0)
    shift = r["fine"] / r["fine"][..., :1]
    edges = SHIFT_EDGES
    binned = [dict(change_so_far_from_percent=float(low), to_percent=float(high), **spread_of(shift[later & (r["total"] > low) & (r["total"] <= high)]))
              for low, high in zip(edges[:-1], edges[1:])]
    quick = {f"x{ratio:.1f}": {size: {f"{1e3 * measured['times_s'][m]:.0f}_ms": float(np.nanmedian(t["change"][plans["size"] == n, i][..., m]))
                                       for m in QUICK_MOMENTS} for n, size in enumerate(record["sizes"])} for i, ratio in enumerate(r["ratios"])}
    both = r["reached"] & np.isfinite(r["held_over"])
    return dict(starts=int(len(plans["row"])), groups=int(len(deformed["groups"])), steps=steps, tones=int(len(deformed["tones_Hz"])),
                states=int(deformed["reached"].sum()), states_after_start=int(later.sum()),
                share_states_where_both_readings_of_the_side_agree=share(r["above"] == (r["held_over"] > 1), both),
                shift_and_stretch=dict(rank_correlation=rank_correlation(shift[later], r["total"][later]), binned=binned,
                                       points_outside_the_figure=int((later & ((r["total"] <= SHIFT_SHOWN[0]) | (r["total"] >= SHIFT_SHOWN[1])
                                                                               | (shift <= SHIFT_RANGE[0]) | (shift >= SHIFT_RANGE[1]))).sum())),
                below_or_above=side, when_above=cross, over_time=over_time, change_inside_the_hold_median_percent=quick,
                use="own_dipole：团此刻自己的跷跷板频率（只开这一组自己那一对喇叭、波谷压在团此刻的中心时最强的音调，抛物线顶点）；"
                    "above / below：保持用的音调在它上面 / 下面（按 lag_deg > 90 算，lag_deg = 保持用的音调下整团两半反着振比各振各的慢了多少度）；"
                    "force_along、force_across：用保持测试原样的旋钮算的那一刻的力想让团沿连线、垂直连线各变大多少（% 每步，正 = 朝外，"
                    "不管接触和粘力）；change：量出来的沿连线比垂直方向多变了多少（%，ln × 100）；dipole_response_at_held_frequency："
                    "保持用的音调下整团两半反着振的那一份 ÷ 各振各的。below_or_above 里一步 = 一次仿真的一步，按这一步开始那一刻音调在哪一边分。")


def rank_correlation(a, b):
    """两列数按大小排的名次之间的相关系数（Spearman）。"""
    rank = lambda v: np.argsort(np.argsort(v)).astype(float)
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def figure_shift(r, out_dir):
    """拉长了多少（横）和此刻的跷跷板频率是起点时的几成（纵）：每个点 = 一次仿真的一步结束那一刻；黑线 = 每一段的中位数。"""
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    fig.subplots_adjust(left=0.14, right=0.97, top=0.80, bottom=0.14)
    later = r["reached"] & (np.arange(r["reached"].shape[-1]) > 0)
    shift = r["fine"] / r["fine"][..., :1]
    shown = later & (r["total"] > SHIFT_SHOWN[0]) & (r["total"] < SHIFT_SHOWN[1]) & (shift > SHIFT_RANGE[0]) & (shift < SHIFT_RANGE[1])
    ax.axhline(1, color=GREY, lw=0.6, zorder=1)
    ax.axvline(0, color=GREY, lw=0.6, zorder=1)
    for i in range(len(r["ratios"])):
        ax.plot(r["total"][:, i][shown[:, i]], shift[:, i][shown[:, i]], "o", ms=1.5, mfc=RATIO_COLOURS[i], mec="none", alpha=0.4, zorder=2 + i)
    middle = [(np.median(r["total"][pick]), np.median(shift[pick])) for low, high in zip(SHIFT_EDGES[:-1], SHIFT_EDGES[1:])
              for pick in [later & (r["total"] > low) & (r["total"] <= high)]]
    ax.plot(*np.array(middle).T, color=INK, lw=1.4, marker="o", ms=3, mfc="white", mec=INK, mew=0.9, zorder=6)
    ax.set_xlim(*SHIFT_SHOWN)
    ax.set_ylim(*SHIFT_RANGE)
    ax.set_xlabel("Stretch along pair axis − across it since the start (%)")
    ax.set_ylabel("Current dipole-mode frequency /\ndipole-mode frequency at start")
    ax.legend(handles=hold.ratio_handles(r, marker="o", ms=3, lw=0) + [Line2D([], [], color=INK, lw=1.4, marker="o", ms=3, mfc="white", mec=INK,
                                                                                mew=0.9, label="Median of all")],
              title="Held frequency at start", title_fontsize=6, alignment="left",
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=6, handletextpad=0.4, columnspacing=1.0, borderaxespad=0.2)
    style.save(fig, out_dir, "fig_modes_shift")
    plt.close(fig)


def figure_side(deformed, r, out_dir):
    """随时间：音调已经落到团此刻的跷跷板频率上面的那些次占几成（每个倍数一条线；只算算到这一刻的那些次）。"""
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    fig.subplots_adjust(left=0.15, right=0.88, top=0.80, bottom=0.14)
    times_s = deformed["times_s"]
    for i, ratio in enumerate(r["ratios"]):
        above, reached = r["above"][:, i].reshape(-1, len(times_s)), r["reached"][:, i].reshape(-1, len(times_s))
        part = 100 * (above & reached).sum(axis=0) / reached.sum(axis=0)
        ax.plot(times_s, part, color=RATIO_COLOURS[i], lw=1.6, marker="o", ms=2.6, zorder=4, clip_on=False)
        ax.annotate(f"{ratio:.1f} ×", (times_s[-1], part[-1]), xytext=(4, 0), textcoords="offset points", ha="left", va="center", fontsize=6, color=INK)
    ax.set_xlim(times_s[0], times_s[-1] + 0.01)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Time the command is held (s)")
    ax.set_ylabel("Runs with the held frequency above the\ncluster's current dipole-mode frequency (%)")
    ax.legend(handles=hold.ratio_handles(r, lw=1.6, marker="o", ms=2.6), title="Held frequency at start", title_fontsize=6, alignment="left",
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=6, handlelength=1.6, columnspacing=1.0, borderaxespad=0.2)
    style.save(fig, out_dir, "fig_modes_side")
    plt.close(fig)


def figure_next(r, out_dir):
    """音调在团此刻的跷跷板频率下面 / 上面的那些步：沿连线方向的力朝外的占几成，这一步里团真的顺着连线变长的占几成。"""
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    fig.subplots_adjust(left=0.13, right=0.97, top=0.84, bottom=0.17)
    side = sides(r, np.ones(r["above"].shape[0], bool), None)
    bars = (("share_force_along_outward", GREY, "Sound force along the pair axis points outward"),
            ("share_stretches_along_pair_axis", MAIN, "Cluster stretches along the pair axis during the step"))
    for n, name in enumerate(("below", "above")):
        for b, (key, colour, _) in enumerate(bars):
            value = 100 * side[name][key]
            ax.bar(n + (b - 0.5) * 0.24, value, width=0.20, color=colour, zorder=3)
            ax.text(n + (b - 0.5) * 0.24, value + 1.5, f"{value:.0f}", ha="center", va="bottom", fontsize=6, color=INK)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"Below\n({side['below']['steps']} steps)", f"Above\n({side['above']['steps']} steps)"])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Held frequency relative to the cluster's current dipole-mode frequency")
    ax.set_ylabel("Share of steps (%)")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=colour, label=label) for _, colour, label in bars], loc="lower left", bbox_to_anchor=(0.0, 1.0),
              fontsize=6, handlelength=1.0, handleheight=0.8, borderaxespad=0.2)
    style.save(fig, out_dir, "fig_modes_next")
    plt.close(fig)


def typical_direction(measured, t, r, case):
    """动画用哪个方向：这个起点三个倍数都算完的方向里，保持完以后"沿连线比垂直方向多变了多少"在三个倍数下都最接近
    这个起点 8 个方向的中位数的那个。"""
    final = r["total"][case, :, :, -1]                                                        # 倍数 × 方向
    done = measured["done"][case][t["index"]].all(axis=0)
    middle, width = np.nanmedian(final, axis=1, keepdims=True), np.nanstd(final, axis=1, keepdims=True) + 1e-12
    score = np.where(done, (np.abs(final - middle) / width).sum(axis=0), np.inf)
    return int(score.argmin())


def movie(data_dir, hold_dir, plans, record, measured, deformed, t, r, case, discs, path):
    """一个起点、一个方向、三个倍数的动画。返回图上用到的数。

    格子里写的倍数 = 保持用的音调 ÷ 这一对喇叭下团起点时的跷跷板频率（和下面的曲线、右边的图是同一个数）；保持测试出题时
    用的是 8 个方向平均的跷跷板频率，所以具体到一对喇叭不一定正好是 0.8、0.9、1.0。
    """
    k = typical_direction(measured, t, r, case)
    run = Run(data_dir / "runs" / f"run_{plans['seed'][case]:06d}")
    first_frame = int(plans["step"][case]) * run.frames_per_step
    _, inside, _ = pairs.main_members(run.folder, int(plans["step"][case]), plans["main_id"][case])
    _, outline_along, outline_across = next(o for o in run.outlines(first_frame) if o[0] == plans["main_id"][case])
    centre, axis = plans["centre_m"][case, [1, 0]] * 1e6, plans["pair_axis"][k]              # （沿, 横），微米
    groups = [str(deformed["groups"][g]) for g in r["index"][:, k]]
    moved = [np.load(hold_dir / "executions" / f"case_{case:03d}_{group}" / "outcome.npz") for group in groups]
    times_ms, tones_MHz = moved[0]["dense_times_s"] * 1e3, deformed["tones_Hz"] / 1e6
    trail = np.concatenate([m["dense_positions_m"][:, inside][:, :, [1, 0]].reshape(-1, 2) * 1e6 for m in moved]
                           + [np.column_stack([outline_along, outline_across])])
    middle = (trail.min(axis=0) + trail.max(axis=0)) / 2
    half = max(1.2 * max(np.ptp(outline_along), np.ptp(outline_across)) + 6.0, 0.5 * np.ptp(trail, axis=0).max() + run.radii_m.max() * 1e6 + 14.0)

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=DPI)
    place = lambda x, y, w, h: fig.add_axes([x / WIDTH_IN, y / HEIGHT_IN, w / WIDTH_IN, h / HEIGHT_IN])
    tile, pitch, close = 1.66, 1.74, np.linspace(-half, half, 81)
    gains = r["gain"][case, :, k]                                                             # 倍数 × 步 × 音调
    shown = tones_MHz <= min(tones_MHz[-1], 2.6 * plans["own_dipole_Hz"][case] / 1e6)        # 曲线只画到起点跷跷板频率的 2.6 倍
    dots, curves, marks = [], [], []
    for i, (group, m) in enumerate(zip(groups, moved)):
        tone = float(plans[f"{group}_tone_Hz"][case])
        ax = place(0.04 + i * pitch, HEIGHT_IN - 0.04 - tile, tile, tile)
        field = pair_figures.pressure_map(discs, record["pairs"][k], tone, plans[f"{group}_amplitude_Pa_eq"][case], plans[f"{group}_timing_rad"][case],
                                          middle[0] + close, middle[1] + close, plans["centre_m"][case, 2])
        ax.imshow(field / 1e3, cmap=FIELD_MAP, vmin=0, vmax=PRESSURE_TOP_KPA, interpolation="bilinear", zorder=0,
                  extent=(middle[0] - half, middle[0] + half, middle[1] + half, middle[1] - half))
        ax.plot(centre[0] + 4 * half * axis[1] * np.array([-1, 1]), centre[1] + 4 * half * axis[0] * np.array([-1, 1]), color=INK, lw=0.5, zorder=2)
        ax.plot(outline_along, outline_across, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=4)
        keys = [[Line2D([], [], color=MAIN, marker="o", ms=3.5, lw=0, label="Main cluster")],
                [Line2D([], [], color=INK, lw=0.7, ls=(0, (3, 2)), label="Start outline")],
                [Line2D([], [], color=INK, lw=0.5, label=f"Pair axis {record['pair_axis_deg'][k]:.0f}°")]][i]
        options = dict(handles=keys, title=f"Held at {tone / 1e6:.2f} MHz =\n{r['held_over'][case, i, k, 0]:.2f} × dipole-mode frequency\nof the cluster at start",
                       title_fontsize=TEXT_PT, alignment="left", loc="upper left", bbox_to_anchor=(0.03, 0.97), fancybox=False, facecolor="white",
                       edgecolor="none", borderpad=0.4, labelspacing=0.3, handletextpad=0.5, handlelength=1.3, borderaxespad=0.0, fontsize=TEXT_PT)
        ax.add_artist(ax.legend(frameon=True, framealpha=LEGEND_ALPHA, **options))
        ax.legend(frameon=False, **options).set_zorder(7)
        radii_um = run.radii_m * 1e6
        dot = EllipseCollection(2 * radii_um, 2 * radii_um, 0.0, units="xy", offsets=np.zeros((len(radii_um), 2)), offset_transform=ax.transData,
                                facecolors=np.where(inside, MAIN, GREY), edgecolors="white", linewidths=0.25, zorder=6)
        ax.add_collection(dot)
        dots.append((dot, m["dense_positions_m"]))
        if i == 0:
            bar = next(length for length in (20, 50, 100, 200) if length > 0.3 * half)
            ax.plot([middle[0] - 0.9 * half, middle[0] - 0.9 * half + bar], [middle[1] + 0.88 * half] * 2, color=INK, lw=1.4, solid_capstyle="butt")
            ax.text(middle[0] - 0.9 * half + bar / 2, middle[1] + 0.84 * half, f"{bar} µm", ha="center", va="bottom", fontsize=TEXT_PT, color=INK)
        ax.set_xlim(middle[0] - half, middle[0] + half)
        ax.set_ylim(middle[1] + half, middle[1] - half)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(True)
            side.set_linewidth(FRAME)
            side.set_color(INK)
        # 下面：这一步开始时的响应曲线
        ax = place(0.04 + i * pitch + 0.50, 0.42, tile - 0.52, 1.62)
        ax.plot(tones_MHz[shown], gains[i, 0][shown], color=GREY, lw=1.0, zorder=2)
        curves.append(ax.plot(tones_MHz[shown], gains[i, 0][shown], color=MAIN, lw=1.4, zorder=3)[0])
        marks.append(ax.plot([], [], "o", ms=4, mfc="white", mec=MAIN, mew=1.0, zorder=4)[0])
        ax.axvline(tone / 1e6, color=INK, lw=0.8, zorder=1)
        ax.set_xlim(tones_MHz[shown][0], tones_MHz[shown][-1])
        ax.set_ylim(0, 1.08 * np.nanmax(gains[:, :, shown]))
        ax.set_xlabel("Frequency (MHz)", labelpad=1)
        if i == 0:
            ax.set_ylabel("Dipole vibration of the cluster /\nvibration of the same bubbles alone", labelpad=3)
        else:
            ax.set_yticklabels([])

    # 右边：保持用的音调 ÷ 此刻的跷跷板频率，和声压的色标
    left = 0.04 + 3 * pitch + 0.42
    fig.legend(handles=[Line2D([], [], color=MAIN, lw=1.4, label="Dipole vibration now"), Line2D([], [], color=GREY, lw=1.0, label="At start"),
                        Line2D([], [], color=MAIN, marker="o", ms=4, mfc="white", mew=1.0, lw=0, label="Current dipole-mode\nfrequency"),
                        Line2D([], [], color=INK, lw=0.8, label="Held frequency")], loc="upper left", fontsize=TEXT_PT, handlelength=1.3,
               bbox_to_anchor=((left - 0.30) / WIDTH_IN, 1.78 / HEIGHT_IN), borderaxespad=0.0, labelspacing=0.3)
    ax = place(left, 2.20, WIDTH_IN - 0.12 - left, 1.22)
    ax.axhline(1, color=GREY, lw=0.8, ls=(0, (3, 2)), zorder=1)
    for i in range(len(r["ratios"])):
        ax.plot(deformed["times_s"] * 1e3, r["held_over"][case, i, k], color=RATIO_COLOURS[i], lw=1.2, marker="o", ms=2.4, zorder=3)
    cursor = ax.axvline(0, color=INK, lw=0.8, zorder=4)
    ax.set_xlim(times_ms[0], times_ms[-1])
    ax.set_xlabel("Time (ms)", labelpad=1)
    ax.set_ylabel("Held frequency /\ncurrent dipole-mode frequency", labelpad=3)
    ax.legend(handles=[Line2D([], [], color=c, lw=1.2, label=f"Held at {plans[f'{group}_tone_Hz'][case] / 1e6:.2f} MHz")
                       for group, c in zip(groups, RATIO_COLOURS)],
              loc="lower left", bbox_to_anchor=(0.0, 1.02), borderaxespad=0.0, fontsize=TEXT_PT, handlelength=1.3, labelspacing=0.25)
    stamp = fig.text(1 - 0.12 / WIDTH_IN, 1 - 0.06 / HEIGHT_IN, "", ha="right", va="top", fontsize=TEXT_PT, color=INK)
    bar_ax = place(left, 0.62, WIDTH_IN - 0.12 - left, 0.09)
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, PRESSURE_TOP_KPA), cmap=FIELD_MAP), cax=bar_ax, orientation="horizontal",
                 ticks=[0, 4, 8, 12]).set_label("Pressure amplitude (kPa)", labelpad=2)
    bar_ax.tick_params(length=2)

    moments = deformed["moments"]

    def show(frame):
        step = int(np.searchsorted(moments, frame, side="right") - 1)                          # 这一刻在第几步里
        for dot, positions_m in dots:
            dot.set_offsets(positions_m[min(frame, len(positions_m) - 1)][:, [1, 0]] * 1e6)
        for i, (curve, mark) in enumerate(zip(curves, marks)):
            curve.set_ydata(gains[i, step][shown])
            mark.set_data([r["fine"][case, i, k, step] / 1e6], [np.nanmax(gains[i, step])])
        stamp.set_text(f"t = {times_ms[frame]:.0f} ms")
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
    return dict(case=int(case), seed=int(plans["seed"][case]), step=int(plans["step"][case]), pair_axis_deg=float(record["pair_axis_deg"][k]),
                groups=groups, held_MHz=[float(plans[f"{group}_tone_Hz"][case] / 1e6) for group in groups],
                own_dipole_MHz_by_step=[[float(v) for v in row] for row in r["fine"][case, :, k] / 1e6],
                held_over_own_dipole_by_step=[[float(v) for v in row] for row in r["held_over"][case, :, k]])


def main(data_dir, hold_dir, deformed_dir, out_dir, movies="yes"):
    style.use_arial()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    data_dir, hold_dir, out_dir = Path(data_dir), Path(hold_dir), Path(out_dir)
    plans, record = np.load(hold_dir / "PLANS.npz"), json.loads((hold_dir / "PLANS.json").read_text())
    measured, deformed = np.load(hold_dir / "MEASURED.npz"), np.load(Path(deformed_dir) / "DEFORMED.npz")
    cfg = json.loads(next(iter(sorted(data_dir.glob("runs/run_*/RUN.json")))).read_text())["config"]
    discs = helmet.load_discs(HERE / cfg["helmet"]["file"])
    out_dir.mkdir(parents=True, exist_ok=True)
    t = hold.over_time(plans, measured)
    r = read(deformed, plans, measured, t)
    summary = dict(numbers(deformed, plans, record, measured, t, r), hold_dir=str(hold_dir), deformed_dir=str(deformed_dir), movies=[])
    figure_shift(r, out_dir)
    figure_side(deformed, r, out_dir)
    figure_next(r, out_dir)
    for size, name in (enumerate(record["sizes"]) if movies == "yes" else ()):
        case = hold.typical_start(plans, measured, t, size)
        summary["movies"].append(dict(file=f"modes_{name}.mp4", size=name,
                                      **movie(data_dir, hold_dir, plans, record, measured, deformed, t, r, case, discs, out_dir / f"modes_{name}.mp4")))
    (out_dir / "HOLD_MODES.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print("saved", out_dir / "HOLD_MODES.json")


if __name__ == "__main__":
    main(*sys.argv[1:6])
