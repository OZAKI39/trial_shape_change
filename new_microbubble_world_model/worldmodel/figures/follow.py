"""“音调跟着团走”的测试的图和动画（英文）：音调每一步跟着团此刻的跷跷板频率走（follow），和只在起点定一次、之后不变（fixed）比。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境）：
    python -m worldmodel.figures.follow DATA_DIR FOLLOW_DIR HOLD_DIR OUT_DIR [MOVIES]
FOLLOW_DIR：planner/follow.py 算完、planner/pairs.py measure 量过的文件夹。HOLD_DIR：“保持”测试的文件夹，只用来核对：
第一步的音调和保持测试 0.8 倍那一组相同的那些次，fixed 应该和保持测试是同一个结果。MOVIES：不写 = 图和动画都做；no = 只画图、算数。
写出：
    FOLLOW_TEST.json       图上用到的全部数
    fig_follow_time        随时间：团沿连线比垂直方向多变了多少（中位数），两种做法 × 小、中、大的团各一条线
    fig_follow_side        随时间：这一步用的音调落在团此刻的跷跷板频率上面的那些次占几成，两种做法各一条线
    fig_follow_end         每个起点 × 方向一个点：横 = fixed 走完以后的变形，纵 = follow 走完以后的变形
    fig_follow_ratio       一步里团被拉长了多少（纵）和这一步开始时“音调 ÷ 团此刻的跷跷板频率”（横）：两种做法的每一步放在一起，
                           按横轴分段取中位数，小、中、大的团各一条线
    fig_follow_halves      “被拉长”是整团均匀变长还是两半被拉开：一步里团沿连线方向变长了多少（横）里面，两半的中心相隔的距离、
                           每一半自己的长短各变了多少（纵），按横轴分段取中位数
    follow_<档>.mp4        动画（另存最后一刻的 .png、.pdf）：同一个起点、同一个方向，左 fixed、右 follow。上 = 粒子在声压底色上怎么动
                           （follow 的底色每一步跟着音调换）；下 = 这一步开始时整团“两半反着振”的响应随音调怎么变，竖线 = 这一步用的音调；
                           右 = 音调和团此刻的跷跷板频率随时间、团被拉长了多少随时间。每一档用 follow 换过音调的（起点, 方向）里最典型的一个
    follow_reversed.mp4    同上，用的是 fixed 走完以后团反而顺着连线变短了的那些（起点, 方向）里最典型的一个
两样读数同 figures/hold_modes.py：“此刻自己的跷跷板频率”= 扫音调得到的曲线的抛物线顶点（FOLLOWED.npz 的 dipole_Hz）；
“音调在它的哪一边”= 用这一步的旋钮原样算，整团“两半反着振”的节拍比各振各的慢了多少度，慢过 90° = 在上面。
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
from ..planner.follow import ARMS
from . import pairs as pair_figures
from . import style
from .architecture import FRAME, INK, KNOB, MAIN
from .hold_modes import DPI, FRAMES_PER_SECOND, HEIGHT_IN, HOLD_FRAMES, MOVIE_EVERY, WIDTH_IN, rank_correlation, share, spread_of
from .objective import FIELD_MAP
from .pairs import GREY, LEGEND_ALPHA, PRESSURE_TOP_KPA, SIZE_COLOURS, TEXT_PT
from .runs import Run

HERE = Path(__file__).resolve().parents[2]
ARM_COLOURS = ("#8E2B2B", MAIN)                                      # fixed（同“保持”测试 0.8 倍的红）、follow
ARM_WORDS = ("Frequency fixed after the start", "Frequency follows the cluster")
TILE_WORDS = ("Frequency fixed", "Frequency follows the cluster")   # 动画里两格左上角的字
SIZE_LINES = ((0, (1, 1.2)), (0, (4, 1.5)), "-")                     # fig_follow_time 里小、中、大的团各用哪种线
END_SHOWN = ((-100.0, 300.0), (-50.0, 200.0))                        # fig_follow_end 横轴、纵轴画到哪里（%）
RATIO_EDGES = (0.70, 0.78, 0.82, 0.86, 0.90, 0.95, 1.00, 1.10, 2.00)  # “音调 ÷ 团此刻的跷跷板频率”分成这几段，各取一个中位数
RATIO_STEPS_MIN = 5                                                  # 一段里不到这么多步就不画、不列
STRETCH_EDGES = (1.0, 3.0, 6.0, 12.0, 25.0, 400.0)                   # 一步里沿连线方向变长了多少分成这几段（%），各取一个中位数
APART_MIDDLE = 0.5                                                   # 中间那一段的泡只剩起点时的这么多成以下，算“两半被拉开了”
HALF_COLOURS = (KNOB, MAIN)                                          # fig_follow_halves：两半相隔的距离、每一半自己的长短


def read(followed, plans, measured, index=None):
    """每个起点 × 做法（0 fixed、1 follow）× 方向的各项数（没算到的是 NaN）。index（做法 × 方向）：每一格是 PLANS.json 的 groups 里
    第几个；不写 = 按 fixed、follow 分（figures/squeeze.py 按垂直那一对的强弱分几档，自己给）。返回 dict：
        index（做法 × 方向）        这一组是 PLANS.json 的 groups 里第几个
        done（起点 × 做法 × 方向）   10 步算完没有
        change（… × 存下来的时刻）   团沿连线比垂直方向多变了多少（%，ln × 100）；along、across：两个方向各自的大小变了多少（%）
        total（… × 步）             change 在每一步开始那一刻（最后一个 = 走完）的值；step_change（… 少一步）：这一步里变的
        reached（… × 步）           这一刻算到了没有
        dipole_Hz（… × 步）         团此刻自己的跷跷板频率；gain（… × 步 × 音调）：两半反着振的那一份 ÷ 各振各的
        tone_Hz（… × 步）           从这一刻开始的那一步用的音调；tone_over = tone_Hz ÷ dipole_Hz
        lag_deg, above（… × 步）    用这一步的旋钮原样算，整团两半反着振比各振各的慢了多少度；慢过 90°（音调在此刻的跷跷板频率上面）
        force_along, force_across   这一步的旋钮在这一刻想让团沿连线、垂直连线各变大多少（% 每步，正 = 朝外）
    """
    axes, moments = plans["pair_axis"], followed["moments"]
    step_s = float(np.diff(followed["times_s"])[0])
    if index is None:
        index = np.array([[int(np.flatnonzero((followed["group_pair"] == k) & (followed["group_follow"] == a))[0]) for k in range(len(axes))]
                          for a in range(len(ARMS))])
    by = lambda name: followed[name][:, index]
    spread = measured["spread_um2"][:, index]                                        # 起点 × 做法 × 方向 × 存下来的时刻 × 2 × 2
    size = lambda turn: np.stack([pairs.size_along(spread[:, :, k], turn(axes[k])) for k in range(len(axes))], axis=2)
    grown = lambda v: 100 * np.log(v / v[..., :1])
    along, across = grown(size(lambda axis: axis)), grown(size(lambda axis: np.array([-axis[1], axis[0]])))
    over = lambda a, b: np.divide(a, b, out=np.full(a.shape, np.nan, complex), where=np.isfinite(a))   # 没算到的留 NaN
    lag = -np.degrees(np.angle(over(by("next_seesaw"), by("next_seesaw_alone"))))
    total = (along - across)[..., moments]
    return dict(index=index, done=measured["done"][:, index], change=along - across, along=along, across=across, total=total,
                step_change=np.diff(total, axis=-1), reached=by("reached"), dipole_Hz=by("dipole_Hz"),
                gain=np.abs(over(by("seesaw"), by("seesaw_alone"))), tone_Hz=by("tone_Hz"), tone_over=by("tone_Hz") / by("dipole_Hz"),
                lag_deg=lag, above=lag > 90, force_along=100 * step_s * by("next_rate_along"), force_across=100 * step_s * by("next_rate_across"))


def halves(data_dir, follow_dir, plans, followed, r):
    """团是整团均匀变长，还是两半被拉开（pairs.two_halves，每一步结束那一刻量）。给 r 加上（各是 起点 × 做法 × 方向 × 步，没算到的是 NaN）：
        along_only、apart、half   沿连线方向的大小、两半的中心相隔的距离、每一半自己的长短，各比起点时变了多少（%，ln × 100）
        middle                    中间那一段（离中心不到半个标准差）的泡占的份额是起点时的几成
        step_along、step_apart、step_half、step_middle（… 少一步）   这一步里各变了多少（step_middle：middle 这一步里的增减）"""
    moments, axes = followed["moments"], plans["pair_axis"]
    shape = r["total"].shape
    got = {name: np.full(shape, np.nan) for name in ("whole", "apart", "half", "middle")}
    for case in range(shape[0]):
        _, inside, bubbles = pairs.main_members(data_dir / "runs" / f"run_{plans['seed'][case]:06d}", int(plans["step"][case]), plans["main_id"][case])
        weights = bubbles[inside] / bubbles[inside].sum()
        for a in range(shape[1]):
            for k in range(shape[2]):
                moved = np.load(follow_dir / "executions" / f"case_{case:03d}_{followed['groups'][r['index'][a, k]]}" / "outcome.npz")
                flat = moved["dense_positions_m"][moments[moments < len(moved["dense_times_s"])]][:, inside, :2].astype(float) * 1e6
                along = flat @ axes[k]
                n = len(along)
                got["whole"][case, a, k, :n] = np.sqrt(((along - along @ weights[:, None]) ** 2) @ weights)
                got["apart"][case, a, k, :n], got["half"][case, a, k, :n], got["middle"][case, a, k, :n] = pairs.two_halves(along, weights)
    grown = lambda v: 100 * np.log(v / v[..., :1])
    r.update(along_only=grown(got["whole"]), apart=grown(got["apart"]), half=grown(got["half"]), middle=got["middle"] / got["middle"][..., :1])
    r.update(step_along=np.diff(r["along_only"], axis=-1), step_apart=np.diff(r["apart"], axis=-1), step_half=np.diff(r["half"], axis=-1),
             step_middle=np.diff(r["middle"], axis=-1))


def even_or_apart(r, cases):
    """两种做法的每一步放在一起，按这一步里团沿连线方向变长了多少分段：变长的那一份里，两半相隔的距离、每一半自己的长短各变了多少。
    整团均匀变长时两样一样大。cases：哪些起点。"""
    along, apart, half, middle = (r[name][cases] for name in ("step_along", "step_apart", "step_half", "step_middle"))
    rows = []
    for low, high in zip(STRETCH_EDGES[:-1], STRETCH_EDGES[1:]):
        pick = np.isfinite(along) & (along >= low) & (along < high)
        if pick.sum() >= RATIO_STEPS_MIN:
            rows.append(dict(along_from_percent=low, along_to_percent=high, steps=int(pick.sum()), along_axis_change_percent=spread_of(along[pick]),
                             two_halves_apart_percent=spread_of(apart[pick]), each_half_own_length_percent=spread_of(half[pick]),
                             middle_share_change_over_start_share=spread_of(middle[pick])))
    return rows


def sides(r, cases, arm):
    """这种做法里，音调在团此刻的跷跷板频率下面 / 上面的那些步（每一步开始那一刻）各是什么样。cases：哪些起点。"""
    above, change = r["above"][cases, arm][..., :-1], r["step_change"][cases, arm]
    along = r["force_along"][cases, arm][..., :-1]
    out = {}
    for name, side in (("below", np.isfinite(change) & ~above), ("above", np.isfinite(change) & above)):
        out[name] = dict(steps=int(side.sum()), share_force_along_outward=share(along > 0, side),
                         share_stretches_along_pair_axis=share(change > 0, side), change_along_minus_across_percent=spread_of(change[side]))
    return out


def by_ratio(r, cases):
    """两种做法的每一步放在一起，按这一步开始时“音调 ÷ 团此刻的跷跷板频率”分段：这一步里团变了多少。cases：哪些起点。"""
    ratio, change, above = r["tone_over"][cases][..., :-1], r["step_change"][cases], r["above"][cases][..., :-1]
    rows = []
    for low, high in zip(RATIO_EDGES[:-1], RATIO_EDGES[1:]):
        pick = np.isfinite(change) & (ratio >= low) & (ratio < high)
        if pick.sum() >= RATIO_STEPS_MIN:
            rows.append(dict(ratio_from=low, ratio_to=high, steps=int(pick.sum()), steps_fixed=int(pick[:, 0].sum()), steps_follow=int(pick[:, 1].sum()),
                             ratio_median=float(np.median(ratio[pick])), change_in_the_step_percent=spread_of(change[pick]),
                             share_stretches_along_pair_axis=share(change > 0, pick), share_frequency_above_own_dipole=share(above, pick),
                             along_axis_change_percent=spread_of(r["step_along"][cases][pick]),
                             two_halves_apart_percent=spread_of(r["step_apart"][cases][pick]),
                             each_half_own_length_percent=spread_of(r["step_half"][cases][pick]),
                             middle_share_change_over_start_share=spread_of(r["step_middle"][cases][pick])))
    return rows


def crossing(r, cases):
    """fixed：音调是哪些次落到团此刻的跷跷板频率上面的，这些次起点时“音调 ÷ 跷跷板频率”是多少，和一直没落上去的那些次比。"""
    above, ratio = r["above"][cases, 0], r["tone_over"][cases, 0]
    crossed, never = above.any(axis=-1), ~above.any(axis=-1) & r["done"][cases, 0]
    before = np.take_along_axis(ratio, np.maximum(above.argmax(axis=-1) - 1, 0)[..., None], axis=-1)[..., 0]
    return dict(runs=int(crossed.size), runs_where_the_frequency_got_above=int(crossed.sum()),
                first_above_after_steps=spread_of(above.argmax(axis=-1)[crossed].astype(float)),
                ratio_at_start_of_those_runs=spread_of(ratio[..., 0][crossed]), ratio_one_step_before=spread_of(before[crossed]),
                ratio_at_start_of_finished_runs_that_never_got_above=spread_of(ratio[..., 0][never]))


def same_as_hold(hold_dir, plans, followed, measured, r):
    """核对：第一步的音调和“保持”测试 0.8 倍那一组相同的那些次，fixed 的结果和保持测试差多少（两边都是从头到尾同一组旋钮）。"""
    hold_dir = Path(hold_dir)
    held, hold_measured = np.load(hold_dir / "PLANS.npz"), np.load(hold_dir / "MEASURED.npz")
    groups = json.loads((hold_dir / "PLANS.json").read_text())["groups"]
    same, apart = 0, []
    for k in range(len(plans["pair_axis"])):
        g, f = groups.index(f"d{k}_x080"), r["index"][0, k]
        match = (held[f"d{k}_x080_tone_Hz"] == followed["tone_Hz"][:, f, 0]) & measured["done"][:, f] & hold_measured["done"][:, g]
        same += int((held[f"d{k}_x080_tone_Hz"] == followed["tone_Hz"][:, f, 0]).sum())
        apart += [np.abs(measured["centre_um"][match, f] - hold_measured["centre_um"][match, g]).max(axis=(1, 2)),
                  np.abs(np.sqrt(np.trace(measured["spread_um2"][match, f], axis1=-2, axis2=-1))
                         - np.sqrt(np.trace(hold_measured["spread_um2"][match, g], axis1=-2, axis2=-1))).max(axis=1)]
    centre = np.concatenate(apart[::2])
    return dict(runs_with_the_same_first_frequency=same, of_runs=int(followed["tone_Hz"][:, r["index"][0], 0].size),
                compared_runs_finished_in_both=int(len(centre)),
                runs_with_cluster_centre_within_um={f"{limit:g}": int((centre < limit).sum()) for limit in (0.001, 0.1, 1.0)},
                largest_difference_of_cluster_centre_um=float(centre.max()),
                largest_difference_of_cluster_size_um=float(np.concatenate(apart[1::2]).max()))


def numbers(hold_dir, plans, record, followed, measured, r):
    """写进 FOLLOW_TEST.json 的数。"""
    steps, moments, everyone = len(followed["moments"]) - 1, followed["moments"], np.ones(len(plans["row"]), bool)
    groups = [("all", everyone)] + [(size, plans["size"] == n) for n, size in enumerate(record["sizes"])]
    final, both = r["total"][..., -1], r["done"].all(axis=1)                          # 起点 × 做法 × 方向；起点 × 方向
    highest = np.nanmax(r["change"], axis=-1)
    used = r["tone_Hz"][:, 1, :, :-1]                                                 # follow 每一步用的音调（起点 × 方向 × 步；没算到的步是空的）
    changed = np.isfinite(used) & (used != used[..., :1])                             # 这一步的音调和第一步不一样
    switches = (np.diff(r["tone_Hz"][:, 1, :, :-1], axis=-1) != 0) & np.isfinite(r["tone_Hz"][:, 1, :, 1:-1])
    out = {}
    for name, cases in groups:
        rows = {}
        for a, arm in enumerate(ARMS):
            over_time = {}
            for step in range(steps + 1):
                ok = r["reached"][cases, a][..., step]
                value = lambda key: r[key][cases, a][..., step]
                over_time[f"after_{step}_steps"] = dict(
                    runs=int(ok.sum()), change_so_far_percent=spread_of(value("total")), share_stretched=share(value("total") > 0, ok),
                    share_frequency_above_own_dipole=share(value("above"), ok), frequency_over_own_dipole=spread_of(value("tone_over")),
                    own_dipole_relative_to_start=spread_of(value("dipole_Hz") / r["dipole_Hz"][cases, a][..., 0]),
                    frequency_MHz=spread_of(value("tone_Hz") / 1e6), share_force_along_outward=share(value("force_along") > 0, ok))
            rows[arm] = dict(runs=int(r["done"][cases, a].size), finished=int(r["done"][cases, a].sum()),
                             end_change_percent=spread_of(final[cases, a]), share_stretched_at_end=share(final[cases, a] > 0, r["done"][cases, a]),
                             share_stretched_more_than_30_percent_at_end=share(final[cases, a] > 30, r["done"][cases, a]),
                             largest_change_during_the_run_percent=spread_of(np.where(r["done"][cases, a], highest[cases, a], np.nan)),
                             share_ended_10_percent_below_the_largest_change=share(highest[cases, a] - final[cases, a] > 10, r["done"][cases, a]),
                             pieces_at_end=spread_of(np.where(r["done"][cases, a], measured["pieces"][:, r["index"][a]][cases], np.nan).astype(float)),
                             share_more_than_one_piece_at_end=share(measured["pieces"][:, r["index"][a]][cases] > 1, r["done"][cases, a]),
                             along_axis_change_at_end_percent=spread_of(np.where(r["done"][cases, a], r["along_only"][cases, a][..., -1], np.nan)),
                             two_halves_apart_at_end_percent=spread_of(np.where(r["done"][cases, a], r["apart"][cases, a][..., -1], np.nan)),
                             each_half_own_length_at_end_percent=spread_of(np.where(r["done"][cases, a], r["half"][cases, a][..., -1], np.nan)),
                             middle_share_at_end_over_start=spread_of(np.where(r["done"][cases, a], r["middle"][cases, a][..., -1], np.nan)),
                             share_two_halves_pulled_apart_at_end=share(r["middle"][cases, a][..., -1] < APART_MIDDLE, r["done"][cases, a]),
                             below_or_above=sides(r, cases, a), over_time=over_time)
        gain = (final[:, 1] - final[:, 0])[cases]
        rows["follow_minus_fixed"] = dict(pairs_finished_in_both=int(both[cases].sum()), end_change_difference_percent=spread_of(gain[both[cases]]),
                                          share_follow_stretched_more=share(gain > 0, both[cases]),
                                          share_follow_more_by_10_percent=share(gain > 10, both[cases]),
                                          share_follow_less_by_10_percent=share(gain < -10, both[cases]))
        moved = changed[cases].any(axis=-1)
        rows["frequency_changes_in_follow"] = dict(
            runs=int(moved.size), share_runs_where_the_frequency_changed=float(moved.mean()),
            changes_per_run=spread_of(switches[cases].sum(axis=-1).astype(float)),
            last_frequency_over_first=spread_of((r["tone_Hz"][:, 1, :, -2] / r["tone_Hz"][:, 1, :, 0])[cases]),
            end_change_difference_percent_where_it_changed=spread_of(gain[both[cases] & moved]),
            end_change_difference_percent_where_it_did_not=spread_of(gain[both[cases] & ~moved]))
        back = both[cases] & (final[cases, 0] < 0)
        rows["where_fixed_ended_shorter_along_the_pair_axis"] = dict(
            pairs=int(back.sum()), fixed_end_change_percent=spread_of(final[cases, 0][back]), follow_end_change_percent=spread_of(final[cases, 1][back]),
            share_follow_stretched_at_end=share(final[cases, 1] > 0, back))
        rows["fixed_frequency_getting_above"] = crossing(r, cases)
        rows["change_in_a_step_by_frequency_over_own_dipole"] = by_ratio(r, cases)
        rows["change_in_a_step_even_or_two_halves_apart"] = even_or_apart(r, cases)
        out[name] = rows
    quick = {arm: {size: {f"{1e3 * measured['times_s'][m]:.0f}_ms": float(np.nanmedian(r["change"][plans["size"] == n, a][..., m]))
                          for m in moments[1:]} for n, size in enumerate(record["sizes"])} for a, arm in enumerate(ARMS)}
    ok = both & np.isfinite(final[:, 0]) & np.isfinite(final[:, 1])
    return dict(starts=int(len(plans["row"])), directions=int(len(plans["pair_axis"])), steps=steps, ratio=record["settings"]["commands"]["ratio"],
                states_scanned=int(followed["reached"].sum()), by_size=out, change_during_the_run_median_percent=quick,
                rank_correlation_of_end_change_fixed_and_follow=rank_correlation(final[:, 0][ok], final[:, 1][ok]),
                points_outside_fig_follow_end=int((ok & ~shown_at_end(final)).sum()),
                frequency_over_own_dipole_in_follow=dict(smallest=float(np.nanmin(r["tone_over"][:, 1, :, :-1])),
                                                         largest=float(np.nanmax(r["tone_over"][:, 1, :, :-1]))),
                fixed_against_the_hold_test=same_as_hold(hold_dir, plans, followed, measured, r),
                use="fixed：只用起点那一次读数定音调，10 步不变；follow：每一步开始前重新读团此刻的跷跷板频率，音调定在它的 ratio 倍（表里最近的音调）。"
                    "change：团沿连线比垂直方向多变了多少（%，ln × 100，正 = 顺着连线被拉长）；own_dipole：团此刻自己的跷跷板频率；"
                    "above：这一步用的音调在它上面（整团两半反着振比各振各的慢过 90°）；below_or_above 里一步 = 一次仿真的一步，按这一步开始"
                    "那一刻音调在哪一边分；pieces：走完以后相机画面里由主要的团变来的团有几个。"
                    "two_halves_apart、each_half_own_length：沿连线方向从中心把团分成两半，两半的中心相隔的距离、每一半自己的长短各变了多少"
                    "（%，ln × 100；整团均匀变长时两样一样大）；middle_share：离中心不到半个标准差的泡占的份额是起点时的几成（一步里的那一项 = 这一步里它增减了多少）；"
                    f"pulled_apart：这个份额不到起点时的 {APART_MIDDLE} 倍。")


def shown_at_end(final):
    """fig_follow_end 画得下的那些（起点, 方向）。final：起点 × 做法 × 方向。"""
    return ((final[:, 0] > END_SHOWN[0][0]) & (final[:, 0] < END_SHOWN[0][1]) & (final[:, 1] > END_SHOWN[1][0]) & (final[:, 1] < END_SHOWN[1][1]))


def arm_handles(**style_kw):
    return [Line2D([], [], color=c, label=words, **style_kw) for c, words in zip(ARM_COLOURS, ARM_WORDS)]


def figure_time(plans, record, measured, r, out_dir):
    """随时间：两种做法（颜色）× 小、中、大的团（线型）各一条线 = 算到这一刻的那些次的中位数。"""
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    fig.subplots_adjust(left=0.14, right=0.97, top=0.80, bottom=0.14)
    times_s = measured["times_s"]
    ax.axhline(0, color=INK, lw=0.5, zorder=1)
    for a in range(len(ARMS)):
        for n in range(len(record["sizes"])):
            ax.plot(times_s, np.nanmedian(r["change"][plans["size"] == n, a].reshape(-1, len(times_s)), axis=0), color=ARM_COLOURS[a], lw=1.4,
                    ls=SIZE_LINES[n], zorder=3 + a)
    ax.set_xlim(times_s[0], times_s[-1])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Stretch along pair axis − across it,\nmedian (%)")
    ax.legend(handles=[Line2D([], [], color=GREY, lw=1.4, ls=line, label=f"{name.capitalize()} clusters")
                       for name, line in zip(record["sizes"], SIZE_LINES)] + arm_handles(lw=1.4),
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=6, handlelength=2.2, columnspacing=1.0, borderaxespad=0.2, labelspacing=0.25)
    style.save(fig, out_dir, "fig_follow_time")
    plt.close(fig)


def figure_side(followed, r, out_dir):
    """随时间：这一步用的音调落在团此刻的跷跷板频率上面的那些次占几成（只算算到这一刻的那些次）。"""
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    fig.subplots_adjust(left=0.15, right=0.97, top=0.86, bottom=0.14)
    times_s = followed["times_s"]
    for a in range(len(ARMS)):
        above, reached = r["above"][:, a].reshape(-1, len(times_s)), r["reached"][:, a].reshape(-1, len(times_s))
        ax.plot(times_s, 100 * (above & reached).sum(axis=0) / reached.sum(axis=0), color=ARM_COLOURS[a], lw=1.6, marker="o", ms=2.6, zorder=4,
                clip_on=False)
    ax.set_xlim(times_s[0], times_s[-1] + 0.01)
    ax.set_ylim(0, 40)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Runs with the frequency above the\ncluster's current dipole-mode frequency (%)")
    ax.legend(handles=arm_handles(lw=1.6, marker="o", ms=2.6), loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=1, fontsize=6, handlelength=1.6,
              borderaxespad=0.2, labelspacing=0.25)
    style.save(fig, out_dir, "fig_follow_side")
    plt.close(fig)


def figure_end(plans, record, r, out_dir):
    """每个起点 × 方向一个点（两种做法都算完的）：横 = fixed 走完以后的变形，纵 = follow 走完以后的变形；斜线上 = 两种做法一样。"""
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    fig.subplots_adjust(left=0.15, right=0.97, top=0.90, bottom=0.17)
    final, both = r["total"][..., -1], r["done"].all(axis=1)
    ax.plot(END_SHOWN[1], END_SHOWN[1], color=GREY, lw=0.6, zorder=1)
    ax.axhline(0, color=GREY, lw=0.6, zorder=1)
    ax.axvline(0, color=GREY, lw=0.6, zorder=1)
    inside = both & shown_at_end(final)
    for n in range(len(record["sizes"])):
        pick = inside & (plans["size"] == n)[:, None]
        ax.plot(final[:, 0][pick], final[:, 1][pick], "o", ms=2.6, mfc=SIZE_COLOURS[n], mec=INK, mew=0.25, alpha=0.9, zorder=3 + n)
    ax.set_xlim(*END_SHOWN[0])
    ax.set_ylim(*END_SHOWN[1])
    ax.set_xlabel("Stretch along − across after 10 steps,\nfrequency fixed after the start (%)")
    ax.set_ylabel("Stretch along − across after 10 steps,\nfrequency follows the cluster (%)")
    ax.legend(handles=[Line2D([], [], color=c, marker="o", ms=3, mec=INK, mew=0.25, lw=0, label=f"{name.capitalize()} cluster")
                       for name, c in zip(record["sizes"], SIZE_COLOURS)] + [Line2D([], [], color=GREY, lw=0.6, label="Equal")],
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=4, fontsize=6, handletextpad=0.3, columnspacing=0.9, borderaxespad=0.2)
    style.save(fig, out_dir, "fig_follow_end")
    plt.close(fig)


def figure_ratio(plans, record, r, out_dir):
    """一步里团变了多少（纵）和这一步开始时“音调 ÷ 团此刻的跷跷板频率”（横）：两种做法的每一步放在一起，每一段取中位数。
    浅灰的一条 = follow 用过的范围。"""
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    fig.subplots_adjust(left=0.14, right=0.97, top=0.84, bottom=0.20)
    used = r["tone_over"][:, 1, :, :-1]
    ax.axvspan(np.nanmin(used), np.nanmax(used), color=GREY, alpha=0.18, lw=0, zorder=0)
    ax.axhline(0, color=INK, lw=0.5, zorder=1)
    ax.axvline(1, color=INK, lw=0.5, ls=(0, (3, 2)), zorder=1)
    for n in range(len(record["sizes"])):
        rows = by_ratio(r, plans["size"] == n)
        ax.plot([row["ratio_median"] for row in rows], [row["change_in_the_step_percent"]["median"] for row in rows], color=SIZE_COLOURS[n], lw=1.4,
                marker="o", ms=3, mec=INK, mew=0.25, zorder=3 + n)
    ax.set_xlim(0.72, 1.25)
    ax.set_xlabel("Frequency / current dipole-mode frequency\nof the cluster at the start of the step")
    ax.set_ylabel("Stretch along − across\nduring the step, median (%)")
    ax.legend(handles=[Line2D([], [], color=c, lw=1.4, marker="o", ms=3, mec=INK, mew=0.25, label=f"{name.capitalize()} clusters")
                       for name, c in zip(record["sizes"], SIZE_COLOURS)]
              + [plt.Rectangle((0, 0), 1, 1, color=GREY, alpha=0.18, lw=0, label="Range used by the following rule")],
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=6, handlelength=1.5, handletextpad=0.4, columnspacing=0.9, borderaxespad=0.2,
              labelspacing=0.25)
    style.save(fig, out_dir, "fig_follow_ratio")
    plt.close(fig)


def figure_halves(r, out_dir):
    """一步里团沿连线方向变长了多少（横）里面，两半相隔的距离、每一半自己的长短各变了多少（纵）。两种做法、全部大小的每一步放在一起，
    按横轴分段取中位数。斜线 = 整团均匀变长（两样和整团变得一样多）。"""
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    fig.subplots_adjust(left=0.15, right=0.97, top=0.84, bottom=0.17)
    rows = even_or_apart(r, slice(None))
    across = [row["along_axis_change_percent"]["median"] for row in rows]
    ax.plot([1, 100], [1, 100], color=GREY, lw=0.8, ls=(0, (3, 2)), zorder=1)
    for colour, key in zip(HALF_COLOURS, ("two_halves_apart_percent", "each_half_own_length_percent")):
        ax.plot(across, [row[key]["median"] for row in rows], color=colour, lw=1.4, marker="o", ms=3.2, mec=INK, mew=0.25, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.2, 70)
    ax.set_ylim(1.2, 70)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(plt.FixedLocator([2, 5, 10, 20, 50]))
        axis.set_major_formatter(plt.FixedFormatter(["2", "5", "10", "20", "50"]))
        axis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("Lengthening of the cluster along the pair axis\nduring the step, median (%)")
    ax.set_ylabel("Change during the step, median (%)")
    ax.legend(handles=[Line2D([], [], color=HALF_COLOURS[0], lw=1.4, marker="o", ms=3.2, mec=INK, mew=0.25, label="Distance between the two halves"),
                       Line2D([], [], color=HALF_COLOURS[1], lw=1.4, marker="o", ms=3.2, mec=INK, mew=0.25, label="Length of each half"),
                       Line2D([], [], color=GREY, lw=0.8, ls=(0, (3, 2)), label="Even lengthening")],
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=6, handlelength=1.8, handletextpad=0.4, columnspacing=0.9, borderaxespad=0.2,
              labelspacing=0.25)
    style.save(fig, out_dir, "fig_follow_halves")
    plt.close(fig)


def typical(r, among):
    """动画用哪个起点、哪个方向：among（起点 × 方向）这一批里，两种做法走完以后的变形都最接近这一批的中位数的那个。"""
    final = r["total"][..., -1]                                                       # 起点 × 做法 × 方向
    score = np.zeros(among.shape)
    for a in range(len(ARMS)):
        score += np.abs(final[:, a] - np.median(final[:, a][among])) / (final[:, a][among].std() + 1e-12)
    case, k = np.unravel_index(np.where(among, score, np.inf).argmin(), among.shape)
    return int(case), int(k)


def movie(data_dir, follow_dir, plans, record, followed, measured, r, case, k, discs, path):
    """一个起点、一个方向、两种做法的动画。返回图上用到的数。"""
    run = Run(data_dir / "runs" / f"run_{plans['seed'][case]:06d}")
    first_frame = int(plans["step"][case]) * run.frames_per_step
    _, inside, _ = pairs.main_members(run.folder, int(plans["step"][case]), plans["main_id"][case])
    _, outline_along, outline_across = next(o for o in run.outlines(first_frame) if o[0] == plans["main_id"][case])
    centre, axis = plans["centre_m"][case, [1, 0]] * 1e6, plans["pair_axis"][k]              # （沿, 横），微米
    groups = [str(followed["groups"][g]) for g in r["index"][:, k]]
    moved = [np.load(follow_dir / "executions" / f"case_{case:03d}_{group}" / "outcome.npz") for group in groups]
    times_ms, tones_MHz, moments = moved[0]["dense_times_s"] * 1e3, followed["tones_Hz"] / 1e6, followed["moments"]
    steps = len(moments) - 1
    trail = np.concatenate([m["dense_positions_m"][:, inside][:, :, [1, 0]].reshape(-1, 2) * 1e6 for m in moved]
                           + [np.column_stack([outline_along, outline_across])])
    middle = (trail.min(axis=0) + trail.max(axis=0)) / 2
    half = max(1.2 * max(np.ptp(outline_along), np.ptp(outline_across)) + 6.0, 0.5 * np.ptp(trail, axis=0).max() + run.radii_m.max() * 1e6 + 14.0)

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=DPI)
    place = lambda x, y, w, h: fig.add_axes([x / WIDTH_IN, y / HEIGHT_IN, w / WIDTH_IN, h / HEIGHT_IN])
    tile, pitch, close = 2.02, 2.10, np.linspace(-half, half, 81)
    gains, tone_Hz, dipole_MHz = r["gain"][case, :, k], r["tone_Hz"][case, :, k], r["dipole_Hz"][case, :, k] / 1e6   # 做法 × 步（× 音调）
    shown = tones_MHz <= min(tones_MHz[-1], 2.6 * dipole_MHz[0, 0])                           # 曲线只画到起点跷跷板频率的 2.6 倍
    dots, maps, curves, marks, lines, notes = [], [], [], [], [], []
    for a, (group, m) in enumerate(zip(groups, moved)):
        g = r["index"][a, k]
        ax = place(0.04 + a * pitch, HEIGHT_IN - 0.04 - tile, tile, tile)
        # 每一步的声压底色：这一步的旋钮（音调没换的步用同一张）
        fields, made = [], {}
        for n in range(steps):
            tone = float(tone_Hz[a, n])
            if tone not in made:
                made[tone] = pair_figures.pressure_map(discs, record["pairs"][k], tone, followed["amplitude_Pa_eq"][case, g, n],
                                                       followed["timing_rad"][case, g, n], middle[0] + close, middle[1] + close,
                                                       plans["centre_m"][case, 2]) / 1e3
            fields.append(made[tone])
        maps.append((ax.imshow(fields[0], cmap=FIELD_MAP, vmin=0, vmax=PRESSURE_TOP_KPA, interpolation="bilinear", zorder=0,
                               extent=(middle[0] - half, middle[0] + half, middle[1] + half, middle[1] - half)), fields))
        ax.plot(centre[0] + 4 * half * axis[1] * np.array([-1, 1]), centre[1] + 4 * half * axis[0] * np.array([-1, 1]), color=INK, lw=0.5, zorder=2)
        ax.plot(outline_along, outline_across, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=4)
        keys = [[Line2D([], [], color=MAIN, marker="o", ms=3.5, lw=0, label="Main cluster"),
                 Line2D([], [], color=INK, lw=0.7, ls=(0, (3, 2)), label="Start outline")],
                [Line2D([], [], color=INK, lw=0.5, label=f"Pair axis {record['pair_axis_deg'][k]:.0f}°")]][a]
        options = dict(handles=keys, title=TILE_WORDS[a], title_fontsize=TEXT_PT, alignment="left", loc="upper left", bbox_to_anchor=(0.03, 0.97),
                       fancybox=False, facecolor="white", edgecolor="none", borderpad=0.4, labelspacing=0.3, handletextpad=0.5, handlelength=1.3,
                       borderaxespad=0.0, fontsize=TEXT_PT)
        ax.add_artist(ax.legend(frameon=True, framealpha=LEGEND_ALPHA, **options))
        ax.legend(frameon=False, **options).set_zorder(7)
        where = dict(x=0.97, y=0.03, s="", transform=ax.transAxes, ha="right", va="bottom", fontsize=TEXT_PT, linespacing=1.25)
        notes.append((ax.text(color="none", zorder=1, bbox=dict(facecolor="white", edgecolor="none", alpha=LEGEND_ALPHA, pad=1.5), **where),
                      ax.text(color=INK, zorder=7, **where)))
        radii_um = run.radii_m * 1e6
        dot = EllipseCollection(2 * radii_um, 2 * radii_um, 0.0, units="xy", offsets=np.zeros((len(radii_um), 2)), offset_transform=ax.transData,
                                facecolors=np.where(inside, MAIN, GREY), edgecolors="white", linewidths=0.25, zorder=6)
        ax.add_collection(dot)
        dots.append((dot, m["dense_positions_m"]))
        if a == 0:
            # 比例尺画在这一格下面（格子里左上角是字，下边是这一步用的音调）
            bar = next(length for length in (20, 50, 100, 200) if length > 0.3 * half)
            below = (HEIGHT_IN - 0.04 - tile - 0.10) / HEIGHT_IN
            fig.add_artist(Line2D([0.04 / WIDTH_IN, (0.04 + bar * tile / (2 * half)) / WIDTH_IN], [below, below], transform=fig.transFigure, color=INK,
                                  lw=1.4, solid_capstyle="butt"))
            fig.text((0.04 + bar * tile / (2 * half) + 0.06) / WIDTH_IN, below, f"{bar} µm", ha="left", va="center", fontsize=TEXT_PT, color=INK)
        ax.set_xlim(middle[0] - half, middle[0] + half)
        ax.set_ylim(middle[1] + half, middle[1] - half)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(True)
            side.set_linewidth(FRAME)
            side.set_color(INK)
        # 下面：这一步开始时的响应曲线，竖线 = 这一步用的音调
        ax = place(0.04 + a * pitch + 0.50, 0.42, tile - 0.52, 1.20)
        ax.plot(tones_MHz[shown], gains[a, 0][shown], color=GREY, lw=1.0, zorder=2)
        curves.append(ax.plot(tones_MHz[shown], gains[a, 0][shown], color=ARM_COLOURS[a], lw=1.4, zorder=3)[0])
        marks.append(ax.plot([], [], "o", ms=4, mfc="white", mec=ARM_COLOURS[a], mew=1.0, zorder=4)[0])
        lines.append(ax.axvline(tone_Hz[a, 0] / 1e6, color=INK, lw=0.8, zorder=1))
        ax.set_xlim(tones_MHz[shown][0], tones_MHz[shown][-1])
        ax.set_ylim(0, 1.08 * np.nanmax(gains[:, :, shown]))
        ax.set_xlabel("Frequency (MHz)", labelpad=1)
        if a == 0:
            ax.set_ylabel("Dipole vibration of the cluster /\nvibration of the same bubbles alone", labelpad=3)
        else:
            ax.set_yticklabels([])

    # 右边：音调和团此刻的跷跷板频率随时间；团被拉长了多少随时间；声压的色标
    left = 0.04 + 2 * pitch + 0.52
    wide = WIDTH_IN - 0.12 - left
    step_ms = followed["times_s"] * 1e3
    ax = place(left, 2.36, wide, 0.98)
    for a in range(len(ARMS)):
        ax.plot(step_ms, dipole_MHz[a], color=ARM_COLOURS[a], lw=1.2, marker="o", ms=2.4, zorder=3 + a)
        ax.step(step_ms, np.append(tone_Hz[a, :-1], tone_Hz[a, -2]) / 1e6, where="post", color=ARM_COLOURS[a], lw=1.2, ls=(0, (3, 1.5)), zorder=3 + a)
    cursors = [ax.axvline(0, color=INK, lw=0.8, zorder=6)]
    ax.set_xlim(times_ms[0], times_ms[-1])
    ax.set_xticklabels([])
    ax.set_ylabel("Frequency (MHz)", labelpad=3)
    ax.legend(handles=[Line2D([], [], color=ARM_COLOURS[0], lw=1.2, label="Fixed"), Line2D([], [], color=ARM_COLOURS[1], lw=1.2, label="Follows"),
                       Line2D([], [], color=INK, lw=1.2, marker="o", ms=2.4, label="Current dipole-mode\nfrequency of the cluster"),
                       Line2D([], [], color=INK, lw=1.2, ls=(0, (3, 1.5)), label="Frequency in use")],
              loc="lower left", bbox_to_anchor=(0.0, 1.02), borderaxespad=0.0, ncol=2, fontsize=TEXT_PT, handlelength=1.6, labelspacing=0.25,
              columnspacing=0.8)
    ax = place(left, 1.18, wide, 0.98)
    ax.axhline(0, color=GREY, lw=0.6, zorder=1)
    for a in range(len(ARMS)):
        ax.plot(times_ms, r["change"][case, a, k], color=ARM_COLOURS[a], lw=1.2, zorder=3 + a)
    cursors.append(ax.axvline(0, color=INK, lw=0.8, zorder=6))
    ax.set_xlim(times_ms[0], times_ms[-1])
    ax.set_xlabel("Time (ms)", labelpad=1)
    ax.set_ylabel("Stretch along pair axis\n− across it (%)", labelpad=3)
    stamp = fig.text(1 - 0.12 / WIDTH_IN, 1 - 0.06 / HEIGHT_IN, "", ha="right", va="top", fontsize=TEXT_PT, color=INK)
    bar_ax = place(left, 0.52, wide, 0.09)
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, PRESSURE_TOP_KPA), cmap=FIELD_MAP), cax=bar_ax, orientation="horizontal",
                 ticks=[0, 4, 8, 12]).set_label("Pressure amplitude (kPa)", labelpad=2)
    bar_ax.tick_params(length=2)

    def show(frame):
        step = int(np.searchsorted(moments, frame, side="right") - 1)                          # 这一刻在第几步里（最后一刻 = 走完）
        used = min(step, steps - 1)                                                            # 这一刻用着的是第几步的旋钮
        for dot, positions_m in dots:
            dot.set_offsets(positions_m[min(frame, len(positions_m) - 1)][:, [1, 0]] * 1e6)
        for a in range(len(ARMS)):
            maps[a][0].set_data(maps[a][1][used])
            curves[a].set_ydata(gains[a, step][shown])
            marks[a].set_data([dipole_MHz[a, step]], [np.nanmax(gains[a, step])])
            lines[a].set_xdata([tone_Hz[a, used] / 1e6] * 2)
            for note in notes[a]:
                note.set_text(f"In use: {tone_Hz[a, used] / 1e6:.2f} MHz = {r['tone_over'][case, a, k, used]:.2f} ×\ndipole-mode frequency at step start")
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
    return dict(case=int(case), seed=int(plans["seed"][case]), step=int(plans["step"][case]), pair_axis_deg=float(record["pair_axis_deg"][k]),
                groups=groups, frequency_MHz_by_step=[[float(v) for v in row[:-1]] for row in tone_Hz / 1e6],
                own_dipole_MHz_by_step=[[float(v) for v in row] for row in dipole_MHz],
                end_change_percent=[float(v) for v in r["total"][case, :, k, -1]])


def main(data_dir, follow_dir, hold_dir, out_dir, movies="yes"):
    style.use_arial()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    data_dir, follow_dir, out_dir = Path(data_dir), Path(follow_dir), Path(out_dir)
    plans, record = np.load(follow_dir / "PLANS.npz"), json.loads((follow_dir / "PLANS.json").read_text())
    measured, followed = np.load(follow_dir / "MEASURED.npz"), np.load(follow_dir / "FOLLOWED.npz")
    cfg = json.loads(next(iter(sorted(data_dir.glob("runs/run_*/RUN.json")))).read_text())["config"]
    discs = helmet.load_discs(HERE / cfg["helmet"]["file"])
    out_dir.mkdir(parents=True, exist_ok=True)
    r = read(followed, plans, measured)
    halves(data_dir, follow_dir, plans, followed, r)
    summary = dict(numbers(hold_dir, plans, record, followed, measured, r), follow_dir=str(follow_dir), hold_dir=str(hold_dir), movies=[])
    figure_time(plans, record, measured, r, out_dir)
    figure_side(followed, r, out_dir)
    figure_end(plans, record, r, out_dir)
    figure_ratio(plans, record, r, out_dir)
    figure_halves(r, out_dir)
    # 动画：每一档里 follow 换过音调的（起点, 方向）中最典型的一个；再加 fixed 走完以后团反而变短了的那些里最典型的一个
    both, tone = r["done"].all(axis=1), r["tone_Hz"][:, 1, :, :-1]
    changed = both & (tone != tone[..., :1]).any(axis=-1)
    chosen = [(name, f"{name} cluster, frequency changed when following", changed & (plans["size"] == size)[:, None])
              for size, name in enumerate(record["sizes"])]
    chosen.append(("reversed", "fixed frequency ended with the cluster shorter along the pair axis", both & (r["total"][:, 0, :, -1] < 0)))
    for name, what, among in (chosen if movies == "yes" else ()):
        case, k = typical(r, among)
        summary["movies"].append(dict(file=f"follow_{name}.mp4", chosen_among=what, pairs_to_choose_from=int(among.sum()),
                                      size=record["sizes"][int(plans["size"][case])],
                                      **movie(data_dir, follow_dir, plans, record, followed, measured, r, case, k, discs, out_dir / f"follow_{name}.mp4")))
    (out_dir / "FOLLOW_TEST.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print("saved", out_dir / "FOLLOW_TEST.json")


if __name__ == "__main__":
    main(*sys.argv[1:6])
