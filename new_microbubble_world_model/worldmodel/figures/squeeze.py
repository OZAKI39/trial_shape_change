"""“拉 + 四面压”的测试的图和动画（英文）：拉的那一对喇叭之外，再加开垂直的那一对、让它的波峰压在团上，强弱分几档，和不加的比。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境）：
    python -m worldmodel.figures.squeeze DATA_DIR SQUEEZE_DIR FOLLOW_DIR OUT_DIR [MOVIES]
SQUEEZE_DIR：planner/follow.py squeeze 出题、run 算完、planner/pairs.py measure 量过的文件夹。FOLLOW_DIR：“音调跟着团走”测试的文件夹，
只用来核对：不加的那一档和那个测试的 fixed 是同一组旋钮、走同一段程序，粒子位置应该逐位相同。MOVIES：不写 = 图和动画都做；
no = 只画图、算数。
写出：
    SQUEEZE_TEST.json      图上用到的全部数
    fig_squeeze_halves     a：走完以后，两半的中心相隔的距离、每一半自己的长短各比起点变了多少（纵），按垂直那一对的强弱分档（横）；
                           每个（起点, 方向）一个点，横杠 = 中位数。整团均匀变长时两样一样大。
                           b：每一档里算完的那些次按全过程分成三种各占几成：路上被扯开过的、没被扯开又变长了的、没被扯开也没怎么变长的
                           （见 outcomes）
    squeeze_<名字>.mp4      动画（另存最后一刻的 .png、.pdf）：同一个起点、同一个方向，从左到右是不加、加几档。上 = 粒子在声压幅值的
                           底色上怎么动；下 = 两半相隔的距离、每一半自己的长短随时间。example = figures/modes_flow.py 流程图上的那个团；
                           slow = 不加时路上被扯开、加到 SLOW_LEVEL 那一档没被扯开又变长了的那些（起点, 方向）里，那一档变长的多少
                           最接近它们的中位数的一个；apart = 每一档路上都被扯开的那些里，最重的一档变长的多少最接近它们的中位数的一个
量法同 figures/follow.py：沿连线方向从中心把团分成两半（pairs.two_halves）。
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
from . import follow
from . import pairs as pair_figures
from . import style
from .architecture import FRAME, INK, KNOB, MAIN
from .follow import APART_MIDDLE, HALF_COLOURS
from .hold_modes import DPI, FRAMES_PER_SECOND, HEIGHT_IN, HOLD_FRAMES, MOVIE_EVERY, WIDTH_IN, share, spread_of
from .objective import FIELD_MAP
from .pairs import GREY, LEGEND_ALPHA, PRESSURE_TOP_KPA, TEXT_PT
from .runs import Run

HERE = Path(__file__).resolve().parents[2]
SQUEEZE_COLOURS = ("#8E2B2B", "#A9CBEB", MAIN, "#1F4E79")   # 不加（同 fixed 的红）；加的几档：同一种蓝，由浅到深
EXAMPLE = (9, 6)               # figures/modes_flow.py 流程图上的那个团：“音调跟着团走”测试的第几个起点、第几对喇叭
TEAR_STEP_PERCENT = 25.0       # 一步里沿连线变长这么多以上，算“这一步是被扯开的”（同 figures/follow.py 分段的最后一段）
LONG_PERCENT = 10.0            # 走完以后沿连线变长这么多以上，算“变长了”
LAST_STEPS = 3                 # “走到最后还在不在变长”看最后这么多步
OUTCOMES = ("not_longer", "longer_not_pulled_apart", "pulled_apart_on_the_way")
OUTCOME_WORDS = ("Not longer (< 10 %)", "Longer, not pulled apart", "Pulled apart on the way")
OUTCOME_COLOURS = ("#D6D6D6", MAIN, KNOB)
SLOW_LEVEL = 0.15              # 第二段动画从哪一档“没被扯开又变长了”的那些（起点, 方向）里挑
SHOWN_PERCENT = (-40.0, 115.0)  # fig_squeeze_halves 的 a 图纵轴画到哪里；更大的点画在上沿，旁边写出它的数
JITTER_SEED = 0                # fig_squeeze_halves 里的点左右错开用的随机数


def words(level):
    """这一档在图上叫什么。"""
    return "Pull only" if level == 0 else f"+ {100 * level:.0f} % squeeze"


def read(data_dir, squeeze_dir, plans, followed, measured):
    """每个起点 × 档 × 方向的各项数（figures/follow.py 的 read、halves；第二维是垂直那一对的强弱，由小到大）。
    返回 (各项数, 几档强弱)。"""
    levels = np.unique(plans["group_squeeze"])
    index = np.array([[int(np.flatnonzero((plans["group_pair"] == k) & (plans["group_squeeze"] == level))[0])
                       for k in range(len(plans["pair_axis"]))] for level in levels])
    r = follow.read(followed, plans, measured, index)
    follow.halves(data_dir, squeeze_dir, plans, followed, r)
    return r, levels


def first_tear(r):
    """每个起点 × 档 × 方向第几步第一次被扯开（一步里沿连线变长了 TEAR_STEP_PERCENT 以上；从 1 数起，没有 = 0）。"""
    torn = r["step_along"] >= TEAR_STEP_PERCENT
    return np.where(torn.any(axis=-1), torn.argmax(axis=-1) + 1, 0)


def outcomes(r):
    """每个起点 × 档 × 方向按全过程算哪一种：−1 没算完；2 路上被扯开过（有一步里沿连线变长了 TEAR_STEP_PERCENT 以上，或者某一步
    走完时中间那一段的泡不到起点时的 APART_MIDDLE 倍；后来又被压回去的也算）；其余的看走完那一刻：1 变长了（沿连线变长
    LONG_PERCENT 以上），0 没怎么变长。只看走完那一刻会把“先被扯开、又被压回去”的当成均匀变长，所以按全过程分。"""
    thin = np.where(np.isfinite(r["middle"]), r["middle"], np.inf).min(axis=-1) < APART_MIDDLE
    torn = (first_tear(r) > 0) | thin
    return np.where(r["done"], np.where(torn, 2, (r["along_only"][..., -1] >= LONG_PERCENT).astype(int)), -1)


def same_as_fixed(squeeze_dir, follow_dir, plans, followed, r):
    """核对：不加的那一档和“音调跟着团走”测试的 fixed，存下来的粒子位置是不是逐位相同。"""
    same, compared, largest = 0, 0, 0.0
    for case, old in enumerate(plans["from_case"]):
        for k in range(len(plans["pair_axis"])):
            ours = np.load(squeeze_dir / "executions" / f"case_{case:03d}_{followed['groups'][r['index'][0, k]]}" / "outcome.npz")["dense_positions_m"]
            theirs = np.load(follow_dir / "executions" / f"case_{old:03d}_d{k}_fixed" / "outcome.npz")["dense_positions_m"]
            compared += 1
            same += int(np.array_equal(ours, theirs))
            if ours.shape == theirs.shape:
                largest = max(largest, float(np.abs(ours.astype(float) - theirs.astype(float)).max()) * 1e6)
    return dict(runs_compared=compared, runs_with_identical_positions=same, largest_difference_um=largest)


def numbers(squeeze_dir, follow_dir, plans, record, followed, measured, r, levels):
    """写进 SQUEEZE_TEST.json 的数。"""
    done = r["done"]                                                                  # 起点 × 档 × 方向
    end = lambda name, a: np.where(done[:, a], r[name][:, a][..., -1], np.nan)        # 走完那一刻（没算完的不算）
    step_along = np.where(np.isfinite(r["step_along"]), r["step_along"], -np.inf).max(axis=-1)   # 一步里沿连线变长最多的那一步
    apart = (r["middle"][..., -1] < APART_MIDDLE) & done                              # 走完以后被扯成两坨
    moved = np.linalg.norm(measured["centre_um"][:, r["index"]][..., -1, :] - measured["centre_um"][:, r["index"]][..., 0, :], axis=-1)
    kind, first = outcomes(r), first_tear(r)
    last = r["step_along"][..., -LAST_STEPS:].sum(axis=-1)                           # 最后几步里沿连线一共又变长了多少
    rows = {}
    for a, level in enumerate(levels):
        ok = done[:, a]
        rows[f"squeeze_{level:.2f}"] = dict(
            runs=int(ok.size), finished=int(ok.sum()),
            pressure_on_cluster_at_start_kPa=spread_of(followed["start_centre_Pa"][:, r["index"][a], 0] / 1e3),
            along_axis_change_at_end_percent=spread_of(end("along_only", a)),
            across_axis_change_at_end_percent=spread_of(end("across", a)),
            two_halves_apart_at_end_percent=spread_of(end("apart", a)),
            each_half_own_length_at_end_percent=spread_of(end("half", a)),
            middle_share_at_end_over_start=spread_of(end("middle", a)),
            share_two_halves_pulled_apart_at_end=share(apart[:, a], ok),
            outcome_counts={name: int((kind[:, a] == n).sum()) for n, name in enumerate(OUTCOMES)},
            share_pulled_apart_on_the_way=share(kind[:, a] == 2, ok),
            along_axis_change_of_those_longer_not_pulled_apart_percent=spread_of(np.where(kind[:, a] == 1, r["along_only"][:, a][..., -1], np.nan)),
            their_lengthening_in_the_last_steps_percent=spread_of(np.where(kind[:, a] == 1, last[:, a], np.nan)),
            share_more_than_one_piece_at_end=share(measured["pieces"][:, r["index"][a]] > 1, ok),
            largest_lengthening_in_one_step_percent=spread_of(np.where(ok, step_along[:, a], np.nan)),
            share_with_a_step_of_tear_size=share(step_along[:, a] >= TEAR_STEP_PERCENT, ok),
            lengthening_in_the_first_step_percent=spread_of(r["step_along"][:, a][..., 0]),
            frequency_over_own_dipole_at_start=spread_of(r["tone_over"][:, a][..., 0]),
            frequency_over_own_dipole_at_end=spread_of(end("tone_over", a)),
            own_dipole_at_end_relative_to_start=spread_of(end("dipole_Hz", a) / r["dipole_Hz"][:, a][..., 0]),
            share_frequency_above_own_dipole_at_end=share(r["above"][:, a][..., -1], ok),
            force_wants_along_at_start_percent_per_step=spread_of(r["force_along"][:, a][..., 0]),
            force_wants_across_at_start_percent_per_step=spread_of(r["force_across"][:, a][..., 0]),
            cluster_centre_moved_um=spread_of(np.where(ok, moved[:, a], np.nan)))
        if a > 0:
            both = ok & done[:, 0]
            rows[f"squeeze_{level:.2f}"]["against_pull_only"] = dict(
                pairs_finished_in_both=int(both.sum()),
                along_axis_change_difference_percent=spread_of((end("along_only", a) - end("along_only", 0))[both]),
                two_halves_apart_difference_percent=spread_of((end("apart", a) - end("apart", 0))[both]),
                each_half_own_length_difference_percent=spread_of((end("half", a) - end("half", 0))[both]),
                pulled_apart_at_end_with_pull_only=int((apart[:, 0] & both).sum()),
                of_those_not_pulled_apart_at_end_with_squeeze=int((apart[:, 0] & ~apart[:, a] & both).sum()),
                not_pulled_apart_at_end_with_pull_only=int((~apart[:, 0] & both).sum()),
                of_those_pulled_apart_at_end_with_squeeze=int((~apart[:, 0] & apart[:, a] & both).sum()),
                pulled_apart_on_the_way_with_pull_only=int((both & (kind[:, 0] == 2)).sum()),
                of_those_not_pulled_apart_with_squeeze=int((both & (kind[:, 0] == 2) & (kind[:, a] != 2)).sum()),
                of_those_pulled_apart_later_with_squeeze=int((both & (kind[:, 0] == 2) & (kind[:, a] == 2) & (first[:, a] > first[:, 0])).sum()),
                of_those_pulled_apart_at_the_same_step=int((both & (kind[:, 0] == 2) & (kind[:, a] == 2) & (first[:, a] == first[:, 0])).sum()),
                of_those_pulled_apart_earlier_with_squeeze=int((both & (kind[:, 0] == 2) & (kind[:, a] == 2) & (first[:, a] < first[:, 0])).sum()),
                not_pulled_apart_on_the_way_with_pull_only=int((both & (kind[:, 0] != 2)).sum()),
                of_those_pulled_apart_with_squeeze=int((both & (kind[:, 0] != 2) & (kind[:, a] == 2)).sum()),
                outcome_with_squeeze_by_outcome_with_pull_only={
                    before: {after: int(((kind[:, 0] == m) & (kind[:, a] == n)).sum()) for n, after in enumerate(OUTCOMES)}
                    for m, before in enumerate(OUTCOMES)})
    by_pair = [dict(start=int(plans["from_case"][case]), pair=int(k), **{name: [None if not done[case, a, k] else round(float(r[key][case, a, k, -1]), 2)
                                                                                 for a in range(len(levels))]
                                                                          for name, key in (("along_axis_change_percent", "along_only"),
                                                                                            ("two_halves_apart_percent", "apart"),
                                                                                            ("each_half_own_length_percent", "half"),
                                                                                            ("middle_share_over_start", "middle"))},
                    outcome=[None if not done[case, a, k] else OUTCOMES[kind[case, a, k]] for a in range(len(levels))],
                    first_step_pulled_apart=[None if not done[case, a, k] else int(first[case, a, k]) for a in range(len(levels))],
                    lengthening_in_the_last_steps_percent=[None if not done[case, a, k] else round(float(last[case, a, k]), 2) for a in range(len(levels))])
               for case in range(done.shape[0]) for k in range(done.shape[2])]
    return dict(starts=int(done.shape[0]), directions=int(done.shape[2]), steps=len(followed["moments"]) - 1,
                squeeze_levels=[float(level) for level in levels], sizes=record["settings"]["starts"]["sizes"],
                by_squeeze=rows, by_start_and_pair=by_pair,
                pull_only_against_the_fixed_frequency_runs=same_as_fixed(squeeze_dir, follow_dir, plans, followed, r),
                use="squeeze：垂直那一对喇叭的强弱是拉的那一对的几成（0 = 不加，和“音调跟着团走”测试的 fixed 是同一组旋钮）。各项都是走完 10 步那一刻"
                    "比起点变了多少（%，ln × 100）：along_axis、across_axis = 团沿连线、横着连线的大小；two_halves_apart、each_half_own_length = "
                    "沿连线方向从中心把团分成两半，两半的中心相隔的距离、每一半自己的长短（整团均匀变长时两样一样大）；middle_share = 离中心不到"
                    f"半个标准差的泡占的份额是起点时的几成；pulled_apart = 这个份额不到起点时的 {APART_MIDDLE} 倍；step_of_tear_size = 有一步里沿连线"
                    f"变长了 {TEAR_STEP_PERCENT:g} % 以上；force_wants = 起点那一刻这一组旋钮的声力想让团一步变多少（不管接触和粘力）；"
                    "cluster_centre_moved = 走完以后团的中心离起点多远。by_start_and_pair：每个（起点, 方向）一行，每项 4 个数依次是几档。"
                    f"pulled_apart_at_end 只看走完那一刻。outcome：按全过程分三种。pulled_apart_on_the_way = 路上被扯开过：有一步里沿连线变长了 "
                    f"{TEAR_STEP_PERCENT:g} % 以上，或者某一步走完时 middle_share 不到 {APART_MIDDLE} 倍（后来又被压回去的也算）；其余的看走完那一刻，"
                    f"longer_not_pulled_apart = 沿连线变长 {LONG_PERCENT:g} % 以上，not_longer = 不到。{TEAR_STEP_PERCENT:g} % 和 {APART_MIDDLE} 倍是"
                    f"“音调跟着团走”测试里原有的线；{LONG_PERCENT:g} % 这条线和“按全过程分”是看过这次的结果以后定的，不是事先定的。"
                    f"first_step_pulled_apart = 第几步第一次被扯开（0 = 没有）；lengthening_in_the_last_steps = 最后 {LAST_STEPS} 步里沿连线一共又变长了多少。")


def figure_halves(r, levels, out_dir):
    """a：走完以后两半相隔的距离、每一半自己的长短各变了多少，按垂直那一对的强弱分档；b：每一档里按全过程分的三种结果各占几成。"""
    fig = plt.figure(figsize=(5.6, 2.7))
    left = fig.add_axes([0.10, 0.17, 0.47, 0.62])
    right = fig.add_axes([0.70, 0.17, 0.285, 0.62])
    rng = np.random.default_rng(JITTER_SEED)
    done, ticks = r["done"], ["0"] + [f"{100 * level:.0f}" for level in levels[1:]]
    left.axhline(0, color=INK, lw=0.5, zorder=1)
    for a in range(len(levels)):
        for side, (colour, key) in enumerate(zip(HALF_COLOURS, ("apart", "half"))):
            values = r[key][:, a][..., -1][done[:, a]]
            at = a + (side - 0.5) * 0.36
            inside = values <= SHOWN_PERCENT[1]
            left.plot(at + rng.uniform(-0.11, 0.11, inside.sum()), values[inside], "o", ms=2.2, mfc=colour, mec="none", alpha=0.45, zorder=3)
            for value in values[~inside]:   # 画不下的点：画在上沿，旁边写出它的数
                left.plot(at, SHOWN_PERCENT[1] - 3, "^", ms=3, mfc=colour, mec="none", zorder=3)
                left.text(at + 0.08, SHOWN_PERCENT[1] - 3, f"{value:.0f}", ha="left", va="center", fontsize=6, color=INK)
            left.plot([at - 0.15, at + 0.15], [np.median(values)] * 2, color=INK, lw=1.4, solid_capstyle="butt", zorder=4)
    left.set_xticks(range(len(levels)))
    left.set_xticklabels(ticks)
    left.set_xlim(-0.55, len(levels) - 0.45)
    left.set_ylim(*SHOWN_PERCENT)
    left.set_xlabel("Strength of the squeezing pair (% of the pulling pair)")
    left.set_ylabel("Change after 10 steps (%)")
    left.legend(handles=[Line2D([], [], color=HALF_COLOURS[0], marker="o", ms=3, mec="none", lw=0, label="Distance between the two halves"),
                         Line2D([], [], color=HALF_COLOURS[1], marker="o", ms=3, mec="none", lw=0, label="Length of each half"),
                         Line2D([], [], color=INK, lw=1.4, label="Median")],
                loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=6, handletextpad=0.4, columnspacing=0.9, borderaxespad=0.2, labelspacing=0.25)
    kind = outcomes(r)
    counts = np.array([[(kind[:, a] == n).sum() for n in (1, 2, 0)] for a in range(len(levels))])   # 从下往上：没被扯开又变长了、路上被扯开过、没怎么变长
    shares = 100 * counts / counts.sum(axis=1, keepdims=True)
    for column, n in enumerate((1, 2, 0)):
        bottom = shares[:, :column].sum(axis=1)
        right.bar(range(len(levels)), shares[:, column], bottom=bottom + (0.8 if column else 0.0), width=0.66, color=OUTCOME_COLOURS[n],
                  edgecolor="none", zorder=3)
        for a in range(len(levels)):
            if counts[a, column]:   # 太薄的一段，数写在柱子右边
                thin = shares[a, column] < 6
                right.text(a + (0.38 if thin else 0.0), bottom[a] + shares[a, column] / 2 + (0.8 if column else 0.0), f"{counts[a, column]}",
                           ha="left" if thin else "center", va="center", fontsize=6, color=INK, zorder=4)
    right.set_xticks(range(len(levels)))
    right.set_xticklabels(ticks)
    right.set_ylim(0, 102)
    right.set_xlabel("Strength of the\nsqueezing pair (%)")
    right.set_ylabel("Finished runs (%)")
    right.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=OUTCOME_COLOURS[n], lw=0, label=OUTCOME_WORDS[n]) for n in (0, 2, 1)],
                 loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=1, fontsize=6, handlelength=1.0, handletextpad=0.4, borderaxespad=0.2, labelspacing=0.2)
    for ax, letter, back in ((left, "a", 0.085), (right, "b", 0.095)):
        fig.text(ax.get_position().x0 - back, 0.975, letter, fontsize=8, fontweight="bold", ha="left", va="top", color=INK)
    style.save(fig, out_dir, "fig_squeeze_halves")
    plt.close(fig)


def typical(r, among, a):
    """动画用哪个起点、哪个方向：among（起点 × 方向）这一批里，第 a 档走完以后沿连线变长的多少最接近这一批的中位数的那个。"""
    along = r["along_only"][:, a][..., -1]
    case, k = np.unravel_index(np.where(among, np.abs(along - np.median(along[among])), np.inf).argmin(), among.shape)
    return int(case), int(k)


def movie(data_dir, squeeze_dir, plans, record, followed, r, levels, case, k, discs, path):
    """一个起点、一个方向、几档强弱的动画。返回图上用到的数。"""
    run = Run(data_dir / "runs" / f"run_{plans['seed'][case]:06d}")
    first_frame = int(plans["step"][case]) * run.frames_per_step
    _, inside, bubbles = pairs.main_members(run.folder, int(plans["step"][case]), plans["main_id"][case])
    weights = bubbles[inside] / bubbles[inside].sum()
    _, outline_along, outline_across = next(o for o in run.outlines(first_frame) if o[0] == plans["main_id"][case])
    centre, axis = plans["centre_m"][case, [1, 0]] * 1e6, plans["pair_axis"][k]              # （沿, 横），微米
    side_axis = plans["pair_axis"][(k + len(plans["pair_axis"]) // 2) % len(plans["pair_axis"])]
    groups = [str(followed["groups"][g]) for g in r["index"][:, k]]
    moved = [np.load(squeeze_dir / "executions" / f"case_{case:03d}_{group}" / "outcome.npz") for group in groups]
    longest = max(moved, key=lambda m: len(m["dense_times_s"]))
    times_ms = longest["dense_times_s"] * 1e3
    trail = np.concatenate([m["dense_positions_m"][:, inside][:, :, [1, 0]].reshape(-1, 2) * 1e6 for m in moved]
                           + [np.column_stack([outline_along, outline_across])])
    middle = (trail.min(axis=0) + trail.max(axis=0)) / 2
    half = max(1.2 * max(np.ptp(outline_along), np.ptp(outline_across)) + 6.0, 0.5 * np.ptp(trail, axis=0).max() + run.radii_m.max() * 1e6 + 14.0)
    # 每一档、每个存下来的时刻：两半相隔的距离、每一半自己的长短比起点变了多少（%）
    grown = lambda v: 100 * np.log(v / v[0])
    parts = [[grown(v) for v in pairs.two_halves(m["dense_positions_m"][:, inside, :2].astype(float) * 1e6 @ axis, weights)[:2]] for m in moved]

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=DPI)
    place = lambda x, y, w, h: fig.add_axes([x / WIDTH_IN, y / HEIGHT_IN, w / WIDTH_IN, h / HEIGHT_IN])
    tile, pitch, close = 1.72, 1.76, np.linspace(-half, half, 81)
    dots, on_cluster = [], []
    for a, (group, m) in enumerate(zip(groups, moved)):
        g = r["index"][a, k]
        ax = place(0.06 + a * pitch, HEIGHT_IN - 0.04 - tile, tile, tile)
        amplitude, timing_rad = followed["amplitude_Pa_eq"][case, g, 0], followed["timing_rad"][case, g, 0]
        field = pair_figures.pressure_map(discs, np.flatnonzero(amplitude > 0), float(followed["tone_Hz"][case, g, 0]), amplitude, timing_rad,
                                          middle[0] + close, middle[1] + close, plans["centre_m"][case, 2]) / 1e3
        on_cluster.append(float(followed["start_centre_Pa"][case, g, 0]) / 1e3)
        ax.imshow(field, cmap=FIELD_MAP, vmin=0, vmax=PRESSURE_TOP_KPA, interpolation="bilinear", zorder=0,
                  extent=(middle[0] - half, middle[0] + half, middle[1] + half, middle[1] - half))
        ax.plot(centre[0] + 4 * half * axis[1] * np.array([-1, 1]), centre[1] + 4 * half * axis[0] * np.array([-1, 1]), color=INK, lw=0.5, zorder=2)
        if a > 0:
            ax.plot(centre[0] + 4 * half * side_axis[1] * np.array([-1, 1]), centre[1] + 4 * half * side_axis[0] * np.array([-1, 1]), color=INK, lw=0.5,
                    ls=(0, (1, 2)), zorder=2)
        ax.plot(outline_along, outline_across, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=4)
        keys = [[Line2D([], [], color=MAIN, marker="o", ms=3.5, lw=0, label="Main cluster"),
                 Line2D([], [], color=INK, lw=0.7, ls=(0, (3, 2)), label="Start outline")],
                [Line2D([], [], color=INK, lw=0.5, label="Pulling pair axis"),
                 Line2D([], [], color=INK, lw=0.5, ls=(0, (1, 2)), label="Squeezing pair axis")]][min(a, 1)] if a < 2 else []
        options = dict(handles=keys, title=words(levels[a]), title_fontsize=TEXT_PT, alignment="left", loc="upper left", bbox_to_anchor=(0.03, 0.97),
                       fancybox=False, facecolor="white", edgecolor="none", borderpad=0.4, labelspacing=0.3, handletextpad=0.5, handlelength=1.3,
                       borderaxespad=0.0, fontsize=TEXT_PT)
        ax.add_artist(ax.legend(frameon=True, framealpha=LEGEND_ALPHA, **options))
        ax.legend(frameon=False, **options).set_zorder(7)
        ax.text(0.97, 0.03, f"{on_cluster[-1]:.1f} kPa on the cluster", transform=ax.transAxes, ha="right", va="bottom", fontsize=TEXT_PT, color=INK,
                zorder=7, bbox=dict(facecolor="white", edgecolor="none", alpha=LEGEND_ALPHA, pad=1.5))
        radii_um = run.radii_m * 1e6
        dot = EllipseCollection(2 * radii_um, 2 * radii_um, 0.0, units="xy", offsets=np.zeros((len(radii_um), 2)), offset_transform=ax.transData,
                                facecolors=np.where(inside, MAIN, GREY), edgecolors="white", linewidths=0.25, zorder=6)
        ax.add_collection(dot)
        dots.append((dot, m["dense_positions_m"]))
        ax.set_xlim(middle[0] - half, middle[0] + half)
        ax.set_ylim(middle[1] + half, middle[1] - half)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(True)
            side.set_linewidth(FRAME)
            side.set_color(INK)
        if a == len(groups) - 1:   # 时刻写在最右一格的右上角
            stamp = ax.text(0.97, 0.97, "", transform=ax.transAxes, ha="right", va="top", fontsize=TEXT_PT, color=INK, zorder=7,
                            bbox=dict(facecolor="white", edgecolor="none", alpha=LEGEND_ALPHA, pad=1.5))
    # 比例尺画在第一格下面
    bar = next(length for length in (20, 50, 100, 200) if length > 0.3 * half)
    below = (HEIGHT_IN - 0.04 - tile - 0.10) / HEIGHT_IN
    fig.add_artist(Line2D([0.06 / WIDTH_IN, (0.06 + bar * tile / (2 * half)) / WIDTH_IN], [below, below], transform=fig.transFigure, color=INK,
                          lw=1.4, solid_capstyle="butt"))
    fig.text((0.06 + bar * tile / (2 * half) + 0.06) / WIDTH_IN, below, f"{bar} µm", ha="left", va="center", fontsize=TEXT_PT, color=INK)

    # 下面：两半相隔的距离、每一半自己的长短随时间（每一档一条线）；右下：几档的颜色、声压的色标
    cursors = []
    for column, name in enumerate(("Distance between the two halves (%)", "Length of each half (%)")):
        ax = place(0.52 + column * 2.92, 0.40, 2.30, 1.42)
        ax.axhline(0, color=GREY, lw=0.6, zorder=1)
        for a, m in enumerate(moved):
            ax.plot(m["dense_times_s"] * 1e3, parts[a][column], color=SQUEEZE_COLOURS[a], lw=1.3, zorder=3 + a)
        cursors.append(ax.axvline(0, color=INK, lw=0.8, zorder=8))
        ax.set_xlim(times_ms[0], times_ms[-1])
        ax.set_xlabel("Time (ms)", labelpad=1)
        ax.set_ylabel(name, labelpad=3)
    fig.legend(handles=[Line2D([], [], color=c, lw=1.3, label=words(level)) for c, level in zip(SQUEEZE_COLOURS, levels)],
               loc="upper left", bbox_to_anchor=(6.08 / WIDTH_IN, 1.86 / HEIGHT_IN), fontsize=TEXT_PT, handlelength=1.6, labelspacing=0.3,
               borderaxespad=0.0)
    bar_ax = place(6.08, 0.52, 1.00, 0.09)
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, PRESSURE_TOP_KPA), cmap=FIELD_MAP), cax=bar_ax, orientation="horizontal",
                 ticks=[0, 4, 8, 12]).set_label("Pressure amplitude (kPa)", labelpad=2)
    bar_ax.tick_params(length=2)

    def show(frame):
        for dot, positions_m in dots:
            dot.set_offsets(positions_m[min(frame, len(positions_m) - 1)][:, [1, 0]] * 1e6)
        stamp.set_text(f"t = {times_ms[frame]:.0f} ms")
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
    return dict(start=int(plans["from_case"][case]), seed=int(plans["seed"][case]), step=int(plans["step"][case]), pair=int(k),
                pair_axis_deg=float(record["pair_axis_deg"][k]), groups=groups, frequency_MHz=float(followed["tone_Hz"][case, r["index"][0, k], 0]) / 1e6,
                pressure_on_cluster_at_start_kPa=on_cluster,
                two_halves_apart_at_end_percent=[float(p[0][-1]) for p in parts], each_half_own_length_at_end_percent=[float(p[1][-1]) for p in parts],
                middle_share_at_end_over_start=[float(v) for v in r["middle"][case, :, k, -1]])


def main(data_dir, squeeze_dir, follow_dir, out_dir, movies="yes"):
    style.use_arial()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    data_dir, squeeze_dir, follow_dir, out_dir = Path(data_dir), Path(squeeze_dir), Path(follow_dir), Path(out_dir)
    plans, record = np.load(squeeze_dir / "PLANS.npz"), json.loads((squeeze_dir / "PLANS.json").read_text())
    measured, followed = np.load(squeeze_dir / "MEASURED.npz"), np.load(squeeze_dir / "FOLLOWED.npz")
    cfg = json.loads(next(iter(sorted(data_dir.glob("runs/run_*/RUN.json")))).read_text())["config"]
    discs = helmet.load_discs(HERE / cfg["helmet"]["file"])
    out_dir.mkdir(parents=True, exist_ok=True)
    r, levels = read(data_dir, squeeze_dir, plans, followed, measured)
    summary = dict(numbers(squeeze_dir, follow_dir, plans, record, followed, measured, r, levels), squeeze_dir=str(squeeze_dir),
                   follow_dir=str(follow_dir), movies=[])
    figure_halves(r, levels, out_dir)
    kind, a = outcomes(r), int(np.flatnonzero(np.isclose(levels, SLOW_LEVEL))[0])
    slow = (kind[:, 0] == 2) & (kind[:, a] == 1)                                      # 起点 × 方向：不加时路上被扯开，加到这一档没被扯开又变长了
    always = (kind == 2).all(axis=1)                                                  # 起点 × 方向：每一档路上都被扯开
    chosen = [("example", "the cluster of the process figure (fig_modes_flow)", (int(np.flatnonzero(plans["from_case"] == EXAMPLE[0])[0]), EXAMPLE[1]), 1),
              ("slow", f"pulled apart on the way with pull only, longer and not pulled apart at squeeze {SLOW_LEVEL}", typical(r, slow, a), int(slow.sum())),
              ("apart", "pulled apart on the way at every squeeze level", typical(r, always, len(levels) - 1), int(always.sum()))]
    for name, what, (case, k), among in (chosen if movies == "yes" else ()):
        summary["movies"].append(dict(file=f"squeeze_{name}.mp4", chosen_among=what, pairs_to_choose_from=among,
                                      **movie(data_dir, squeeze_dir, plans, record, followed, r, levels, case, k, discs, out_dir / f"squeeze_{name}.mp4")))
    (out_dir / "SQUEEZE_TEST.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print("saved", out_dir / "SQUEEZE_TEST.json")


if __name__ == "__main__":
    main(*sys.argv[1:6])
