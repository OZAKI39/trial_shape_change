"""“保持”测试的图和动画（英文）：波谷压在主要的团上，音调取团自己跷跷板频率的几个倍数，同一组旋钮连着保持几步。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境）：
    python -m worldmodel.figures.hold SITE_JSON DATA_DIR TEST_DIR OUT_DIR [MOVIES]
MOVIES：不写 = 图和动画都做；no = 只画图、算数，不做动画。
TEST_DIR：planner/pairs.py hold、planner/execute.py、planner/pairs.py measure 写了 PLANS、EXECUTED、MEASURED 的那个文件夹。写出：
    HOLD_TEST.json        图上用到的全部数
    fig_hold_time         随时间：主要的团沿这一对喇叭的连线方向比垂直方向多变了多少。每个倍数一条线 = 15 个起点 × 8 个方向的中位数；
                          灰 = 声音全关时沿同样 8 个方向量的（各次散得多开看 fig_hold_end）
    fig_hold_direction    随时间：被拉得最长的方向落在连线方向 ±22.5° 以内的那些次占几成（方向和连线没有关系时是 25 %）
    fig_hold_end          保持完以后沿连线方向比垂直方向多变了多少：每个点 = 一个起点 × 一个方向，横向按倍数分开，最左边是声音全关
    fig_hold_aspect       保持完以后相机画面里由主要的团变来的最大的团的长 ÷ 宽，排法同上
    hold_<档>_x<倍数>.mp4  动画（另存最后一刻的 .png、.pdf）：同一个起点、同一个倍数，8 个方向各一格，中间一格是声音全关；
                          底色 = 声压幅值，圆点 = 粒子，画法同 figures/pairs.py。每一档用哪个起点见 typical_start
没算完的那些次（有粒子走到了有壁那一段的外面，仿真器停下）：随时间的图用到它停下为止；保持完以后的图不算它。
"""

import json
import sys
from pathlib import Path

import imageio_ffmpeg
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from ..datagen import helmet
from ..planner import pairs
from . import pairs as pair_figures
from . import style
from .architecture import INK, KNOB
from .pairs import GREY, SIZE_COLOURS
from .runs import walled_stem_um

HERE = Path(__file__).resolve().parents[2]
MOVIE_EVERY = 2                # 动画里存下来的时刻每隔几个画一张
STEPS_SHOWN = (1, 2, 5, 10)    # HOLD_TEST.json 里列出保持了这么多步以后的数
RATIO_COLOURS = ("#8E2B2B", KNOB, "#EE9C98")   # 音调是团自己跷跷板频率的 0.8、0.9、1.0 倍：同一种红，离跷跷板频率越远越深
NEAR_DEG = 22.5                # 被拉得最长的方向和连线方向差得不到这么多度，算"顺着连线"


def over_time(plans, measured):
    """主要的团沿连线方向比垂直方向多变了多少（%，ln × 100）随时间。返回 dict：
        ratios                          音调是团自己跷跷板频率的几倍
        index（倍数 × 方向）             这一组旋钮是 PLANS.json 的 groups 里第几个；off_index：声音全关那一组
        change（起点 × 倍数 × 方向 × 时刻）、off（起点 × 方向 × 时刻）   没算到的时刻是 NaN
    """
    spread, axes = measured["spread_um2"], plans["pair_axis"]
    ratios = np.unique(plans["group_ratio"][plans["group_ratio"] > 0])

    def along_minus_across(g, k):
        axis, side = axes[k], np.array([-axes[k][1], axes[k][0]])
        return 100 * (np.log(pairs.size_along(spread[:, g], axis) / pairs.size_along(spread[:, g, :1], axis))
                      - np.log(pairs.size_along(spread[:, g], side) / pairs.size_along(spread[:, g, :1], side)))

    index = np.array([[int(np.flatnonzero((plans["group_pair"] == k) & (plans["group_ratio"] == ratio))[0]) for k in range(len(axes))]
                      for ratio in ratios])
    off = int(np.flatnonzero(plans["group_pair"] < 0)[0])
    return dict(ratios=ratios, index=index, off_index=off,
                change=np.stack([np.stack([along_minus_across(index[r, k], k) for k in range(len(axes))], axis=1) for r in range(len(ratios))], axis=1),
                off=np.stack([along_minus_across(off, k) for k in range(len(axes))], axis=1))


def direction(plans, measured, t):
    """每个时刻和起点比：被拉得最长的方向和连线方向差多少度（0–90）、这个方向比被压得最短的方向多变了多少（%，ln × 100）。
    各是 起点 × 倍数 × 方向 × 时刻；起点那一刻和没算到的时刻是 NaN。"""
    spread, axes = measured["spread_um2"], plans["pair_axis"]
    degrees = np.full(t["change"].shape, np.nan)
    uneven = np.full(t["change"].shape, np.nan)
    for r in range(t["index"].shape[0]):
        for k in range(t["index"].shape[1]):
            after = spread[:, t["index"][r, k], 1:]                          # 起点 × 时刻 × 2 × 2
            ok = np.isfinite(after[..., 0, 0])
            before = np.broadcast_to(spread[:, t["index"][r, k], :1], after.shape)
            _, _, degrees[:, r, k, 1:][ok], _, value = pair_figures.stretch(before[ok], after[ok], axes[k])
            uneven[:, r, k, 1:][ok] = 100 * value
    return degrees, uneven


def at_end(plans, measured, t, degrees, uneven):
    """保持完以后的几个数（起点 × 倍数 × 方向；只算算完的，别的是 NaN）：
        change        沿连线方向比垂直方向多变了多少（%）
        stretch_deg   被拉得最长的方向和连线方向差多少度（0–90）
        uneven        被拉得最长的方向比被压得最短的方向多变了多少（%）
        moved_um      主要的团的中心挪了多远
        aspect        相机画面里由主要的团变来的最大的团的长 ÷ 宽（裂成几个也只看最大的；看不到了是 NaN）
        waist         那个最大的团的腰：沿长轴看，中间一半里最窄处的宽 ÷ 全长上最宽处的宽（1 = 没有腰，越小越像哑铃）
        pieces        相机画面里由主要的团变来的团有几个
    另有 done（起点 × 倍数 × 方向）、off_change（起点 × 方向）、aspect_before、waist_before、off_aspect、off_waist、off_done（各是 起点）。"""
    done, camera, off = measured["done"][:, t["index"]], measured["camera_after"], t["off_index"]
    pieces = measured["pieces"][:, t["index"]]
    moved = np.linalg.norm(measured["centre_um"][:, :, -1] - measured["centre_um"][:, :, 0], axis=-1)[:, t["index"]]
    seen = done & (pieces > 0)
    width = camera[:, :, 4][:, t["index"]]
    off_seen = measured["done"][:, off] & (measured["pieces"][:, off] > 0)
    return dict(done=done, change=np.where(done, t["change"][..., -1], np.nan), stretch_deg=np.where(done, degrees[..., -1], np.nan),
                uneven=np.where(done, uneven[..., -1], np.nan), moved_um=np.where(done, moved, np.nan), pieces=np.where(done, pieces, np.nan),
                aspect=np.where(seen, camera[:, :, 3][:, t["index"]] / np.where(seen, width, 1), np.nan),
                waist=np.where(seen, camera[:, :, 6][:, t["index"]], np.nan), waist_before=measured["camera_before"][:, off, 6],
                off_waist=np.where(off_seen, camera[:, off, 6], np.nan),
                off_done=measured["done"][:, off], off_change=np.where(measured["done"][:, off, None], t["off"][..., -1], np.nan),
                aspect_before=measured["camera_before"][:, off, 3] / measured["camera_before"][:, off, 4],
                off_aspect=np.where(off_seen, camera[:, off, 3] / np.where(off_seen, camera[:, off, 4], 1), np.nan))


def moment(times_s, steps, after):
    """保持了 after 步的那个时刻是存下来的第几个。"""
    return round(after * (len(times_s) - 1) / steps)


def stopped_by(data_dir, test_dir, plans, record, measured, stem):
    """没算完的那些次各是谁走到了有壁那一段的尽头：[dict(case, group, reached_s, in_main_cluster), ...]。"""
    out = []
    for case in np.flatnonzero(~measured["done"].all(axis=1)):
        _, inside, _ = pairs.main_members(data_dir / "runs" / f"run_{plans['seed'][case]:06d}", int(plans["step"][case]), plans["main_id"][case])
        for g in np.flatnonzero(~measured["done"][case]):
            last = np.load(test_dir / "executions" / f"case_{case:03d}_{record['groups'][g]}" / "outcome.npz")["dense_positions_m"][-1, :, 1] * 1e6
            nearest = int(np.argmin(np.minimum(last - stem["along_low"], stem["along_high"] - last)))
            out.append(dict(case=int(case), group=record["groups"][g], reached_s=float(measured["reached_s"][case, g]),
                            in_main_cluster=bool(inside[nearest])))
    return out


def numbers(plans, measured, record, t, degrees, uneven, e, stopped):
    """写进 HOLD_TEST.json 的数。"""
    steps, times_s = int(plans["steps"]), measured["times_s"]
    spread = lambda v: dict(counted=int(np.isfinite(v).sum()), median=float(np.nanmedian(v)), p25=float(np.nanpercentile(v, 25)),
                            p75=float(np.nanpercentile(v, 75)))
    share = lambda hit, counted: float(hit[counted].mean())
    table = {}
    for r, ratio in enumerate(t["ratios"]):
        for name, cases in [("all", np.ones(len(plans["row"]), bool))] + [(size, plans["size"] == n) for n, size in enumerate(record["sizes"])]:
            ok = e["done"][cases, r]
            row = dict(runs=int(ok.size), finished=int(ok.sum()))
            for after in STEPS_SHOWN:
                at = moment(times_s, steps, after)
                change, angle = t["change"][cases, r][:, :, at], degrees[cases, r][:, :, at]
                row[f"after_{after}_steps"] = dict(
                    along_minus_across_percent=dict(spread(change), share_stretched_along=share(change > 0, np.isfinite(change))),
                    share_longest_stretch_near_axis=share(angle < NEAR_DEG, np.isfinite(angle)),
                    share_longest_stretch_near_perpendicular=share(angle > 90 - NEAR_DEG, np.isfinite(angle)),
                    uneven_percent=spread(uneven[cases, r][:, :, at]))
            row.update(finished_centre_moved_um=spread(e["moved_um"][cases, r]),
                       finished_share_split_in_camera_view=share(e["pieces"][cases, r] > 1, ok),
                       finished_share_lost_in_camera_view=share(e["pieces"][cases, r] == 0, ok),
                       finished_camera_length_over_width=spread(e["aspect"][cases, r]),
                       finished_share_camera_length_over_width_above_1p5=share(e["aspect"][cases, r] > 1.5, np.isfinite(e["aspect"][cases, r])),
                       finished_camera_waist=spread(e["waist"][cases, r]), camera_waist_at_start=spread(e["waist_before"][cases]),
                       camera_length_over_width_at_start=spread(e["aspect_before"][cases]))
            table.setdefault(f"x{ratio:.1f}", {})[name] = row
    return dict(starts=int(len(plans["row"])), simulations=int(measured["done"].size), steps_held=steps, held_s=float(times_s[-1]),
                finished=int(measured["done"].sum()), not_finished=stopped,
                not_finished_because_of_a_main_cluster_particle=int(sum(s["in_main_cluster"] for s in stopped)),
                near_axis_means_within_deg=NEAR_DEG,
                starts_list=[dict(case=c, seed=int(plans["seed"][c]), step=int(plans["step"][c]), size=record["sizes"][plans["size"][c]],
                                  bubbles=int(measured["member_bubbles"][c]), own_dipole_MHz=float(plans["own_dipole_Hz"][c] / 1e6),
                                  tones_MHz=[float(plans[f"{record['groups'][t['index'][r, 0]]}_tone_Hz"][c] / 1e6) for r in range(len(t["ratios"]))],
                                  finished=int(measured["done"][c].sum()),
                                  after_hold_along_minus_across_percent_median=[float(np.nanmedian(t["change"][c, r, :, -1])) for r in range(len(t["ratios"]))],
                                  after_hold_directions_stretched_along=[int((t["change"][c, r, :, -1] > 0).sum()) for r in range(len(t["ratios"]))],
                                  after_hold_directions_counted=[int(np.isfinite(t["change"][c, r, :, -1]).sum()) for r in range(len(t["ratios"]))])
                             for c in range(len(plans["row"]))],
                sound_off=dict(finished=int(e["off_done"].sum()), after_hold_along_minus_across_percent=spread(e["off_change"]),
                               after_hold_abs_largest=float(np.nanmax(np.abs(e["off_change"]))), camera_length_over_width=spread(e["off_aspect"]),
                               camera_waist=spread(e["off_waist"])),
                by_ratio_and_size=table,
                use="along_minus_across_percent：主要的团沿这一对喇叭的连线方向的大小变了百分之几，减去垂直方向变了百分之几（都按 ln 算再乘 100；"
                    "正 = 顺着连线被拉长，负 = 顺着连线被压扁）。每个数来自一个起点 × 一个方向；after_N_steps 用的是算到那一刻的全部那些次，"
                    "finished_ 开头的只算算完的那些次。near_axis：被拉得最长的方向和连线方向差不到 near_axis_means_within_deg 度。")


def typical_start(plans, measured, t, size):
    """动画用哪个起点：这一档里 25 次都算完的起点中，保持完以后"沿连线方向比垂直方向多变了多少"（8 个方向的中位数）在三个倍数下
    都最接近这一档各起点的中位数的那个。"""
    profile = np.nanmedian(t["change"][..., -1], axis=2)                                  # 起点 × 倍数
    cases = np.flatnonzero(plans["size"] == size)
    middle, width = np.median(profile[cases], axis=0), profile[cases].std(axis=0) + 1e-12
    cases = cases[measured["done"][cases].all(axis=1)]
    return int(cases[np.argmin((np.abs(profile[cases] - middle) / width).sum(axis=1))])


def ratio_handles(t, **style_kw):
    return [Line2D([], [], color=c, label=f"{ratio:.1f} × dipole-mode frequency", **style_kw) for ratio, c in zip(t["ratios"], RATIO_COLOURS)]


def figure_time(measured, t, out_dir):
    """随时间：每个倍数一条线（全部起点 × 方向里算到这一刻的那些次的中位数）。"""
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    fig.subplots_adjust(left=0.13, right=0.88, top=0.84, bottom=0.14)
    times_s = measured["times_s"]
    ax.axhline(0, color=INK, lw=0.5, zorder=1)
    ax.plot(times_s, np.nanmedian(t["off"].reshape(-1, len(times_s)), axis=0), color=GREY, lw=1.2, zorder=2)
    for r, ratio in enumerate(t["ratios"]):
        middle = np.nanmedian(np.swapaxes(t["change"], 0, 1)[r].reshape(-1, len(times_s)), axis=0)
        ax.plot(times_s, middle, color=RATIO_COLOURS[r], lw=1.6, zorder=4)
        ax.annotate(f"{ratio:.1f} ×", (times_s[-1], middle[-1]), xytext=(3, 0), textcoords="offset points", ha="left", va="center", fontsize=6, color=INK)
    ax.set_xlim(times_s[0], times_s[-1])
    ax.set_xlabel("Time the command is held (s)")
    ax.set_ylabel("Change along pair axis −\nchange across it, median (%)")
    ax.legend(handles=ratio_handles(t, lw=1.6) + [Line2D([], [], color=GREY, lw=1.2, label="Sound off")],
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=6, handlelength=1.4, columnspacing=1.0, borderaxespad=0.2)
    style.save(fig, out_dir, "fig_hold_time")
    plt.close(fig)


def figure_direction(measured, t, degrees, out_dir):
    """随时间：被拉得最长的方向落在连线方向 ±NEAR_DEG 以内的那些次占几成。虚线 = 方向和连线没有关系时。"""
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    fig.subplots_adjust(left=0.16, right=0.88, top=0.84, bottom=0.14)
    times_s = measured["times_s"][1:]
    ax.axhline(100 * NEAR_DEG / 90, color=GREY, lw=0.8, ls=(0, (3, 2)), zorder=1)
    for r, ratio in enumerate(t["ratios"]):
        angle = np.swapaxes(degrees, 0, 1)[r].reshape(-1, degrees.shape[-1])[:, 1:]
        near = 100 * np.nansum(angle < NEAR_DEG, axis=0) / np.isfinite(angle).sum(axis=0)
        ax.plot(times_s, near, color=RATIO_COLOURS[r], lw=1.6, zorder=4)
        ax.annotate(f"{ratio:.1f} ×", (times_s[-1], near[-1]), xytext=(3, 0), textcoords="offset points", ha="left", va="center", fontsize=6, color=INK)
    ax.set_xlim(0, times_s[-1])
    ax.set_ylim(0, 100)
    ax.set_xlabel("Time the command is held (s)")
    ax.set_ylabel(f"Longest stretch within {NEAR_DEG:g}°\nof the pair axis (% of runs)")
    ax.legend(handles=ratio_handles(t, lw=1.6) + [Line2D([], [], color=GREY, lw=0.8, ls=(0, (3, 2)), label="No relation to the pair axis")],
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=6, handlelength=1.6, columnspacing=1.0, borderaxespad=0.2)
    style.save(fig, out_dir, "fig_hold_direction")
    plt.close(fig)


def strips(ax, plans, record, t, on, off):
    """一排一排的点：最左边是声音全关（灰），往右每个倍数一组，组里小、中、大的团各一条；短横 = 中位数。
    on：起点 × 倍数 ×（…），off：起点 ×（…）。"""
    rng = np.random.default_rng(0)

    def strip(x, values, colour):
        values = values[np.isfinite(values)]
        ax.plot(x + rng.uniform(-0.085, 0.085, len(values)), values, "o", ms=1.7, mfc=colour, mec="none", alpha=0.75, zorder=2)
        ax.plot([x - 0.11, x + 0.11], [np.median(values)] * 2, color=INK, lw=1.0, zorder=3)

    for n in range(len(record["sizes"])):
        strip(-1.0 + 0.26 * (n - 1), off[plans["size"] == n].ravel(), GREY)
        for r in range(on.shape[1]):
            strip(r + 0.26 * (n - 1), on[plans["size"] == n, r].ravel(), SIZE_COLOURS[n])
    ax.set_xticks([-1.0] + list(range(len(t["ratios"]))))
    ax.set_xticklabels(["Sound off"] + [f"{ratio:.1f}" for ratio in t["ratios"]])
    ax.set_xlim(-1.6, len(t["ratios"]) - 0.4)
    ax.set_xlabel("Frequency / dipole-mode frequency of the cluster")
    ax.legend(handles=[Line2D([], [], color=c, marker="o", ms=3, lw=0, label=f"{name.capitalize()} cluster") for name, c in zip(record["sizes"], SIZE_COLOURS)]
              + [Line2D([], [], color=INK, lw=1.0, label="Median")], loc="lower left",
              bbox_to_anchor=(0.0, 1.0), ncol=4, fontsize=6, handletextpad=0.3, columnspacing=0.9, borderaxespad=0.2)


def figure_end(plans, record, t, e, out_dir):
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    fig.subplots_adjust(left=0.16, right=0.98, top=0.90, bottom=0.14)
    ax.axhline(0, color=INK, lw=0.5, zorder=1)
    strips(ax, plans, record, t, e["change"], e["off_change"])
    ax.set_ylabel("Change along pair axis − change across it\nafter the hold (%)")
    style.save(fig, out_dir, "fig_hold_end")
    plt.close(fig)


def figure_aspect(plans, record, t, e, out_dir):
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    fig.subplots_adjust(left=0.16, right=0.98, top=0.90, bottom=0.14)
    strips(ax, plans, record, t, e["aspect"], e["off_aspect"][:, None])
    ax.set_ylim(1, None)
    ax.set_ylabel("Length / width of largest cluster\nin camera view after the hold")
    style.save(fig, out_dir, "fig_hold_aspect")
    plt.close(fig)


def main(site_json, data_dir, test_dir, out_dir, movies="yes"):
    style.use_arial()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    site, data_dir, test_dir, out_dir = json.loads(Path(site_json).read_text()), Path(data_dir), Path(test_dir), Path(out_dir)
    plans, record = np.load(test_dir / "PLANS.npz"), json.loads((test_dir / "PLANS.json").read_text())
    measured = np.load(test_dir / "MEASURED.npz")
    cfg = json.loads(next(iter(sorted(data_dir.glob("runs/run_*/RUN.json")))).read_text())["config"]
    stem, discs = walled_stem_um(site, cfg), helmet.load_discs(HERE / cfg["helmet"]["file"])
    out_dir.mkdir(parents=True, exist_ok=True)
    t = over_time(plans, measured)
    degrees, uneven = direction(plans, measured, t)
    e = at_end(plans, measured, t, degrees, uneven)
    summary = dict(numbers(plans, measured, record, t, degrees, uneven, e, stopped_by(data_dir, test_dir, plans, record, measured, stem)),
                   test_dir=str(test_dir), movies=[])
    figure_time(measured, t, out_dir)
    figure_direction(measured, t, degrees, out_dir)
    figure_end(plans, record, t, e, out_dir)
    figure_aspect(plans, record, t, e, out_dir)
    for size, name in (enumerate(record["sizes"]) if movies == "yes" else ()):
        case = typical_start(plans, measured, t, size)
        for r, ratio in enumerate(t["ratios"]):
            tag = f"x{round(100 * ratio):03d}"
            tone = float(plans[f"d0_{tag}_tone_Hz"][case])
            summary["movies"].append(dict(file=f"hold_{name}_{tag}.mp4", size=name, ratio=float(ratio),
                                          **pair_figures.movie(data_dir, test_dir, plans, record, case, tone, "d{k}_" + tag,
                                                               f"{tone / 1e6:.2f} MHz = {tone / plans['own_dipole_Hz'][case]:.2f} × dipole-mode frequency,\n"
                                                               "trough on the cluster", stem, discs, out_dir / f"hold_{name}_{tag}.mp4", MOVIE_EVERY)))
    (out_dir / "HOLD_TEST.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print("saved", out_dir / "HOLD_TEST.json")


if __name__ == "__main__":
    main(*sys.argv[1:6])
