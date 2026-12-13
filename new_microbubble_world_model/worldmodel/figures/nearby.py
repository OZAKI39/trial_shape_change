"""近处的团（多半是没交给模型的小团）对一个团有没有影响：离多远，会不会并进来，两个团是不是互相靠拢，模型在这种时候答得怎样。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境；不需要 PyTorch）：
    python -m worldmodel.figures.nearby SITE_JSON DATA_DIR OUT_DIR MODEL_DIR [MODEL_DIR …]
每个 MODEL_DIR 是同一种训练办法的一次训练，里面要有 worldmodel.model.check 写的 PREDICTIONS.npz。
写出 OUT_DIR/fig_nearby_clumps（PNG + PDF）和 NEARBY_CLUMPS.json（图上的数）。

量法：
    "隔多远" = 两个团边到边的距离：中心距 − 两个团的等效半径（面积相同的圆的半径）。
    "交给模型的团" = 这一步开始那张画面里面积最大的 4 个；"没交给模型的团" = 画面里其余的团。
    "并进来了没交给模型的团" = 这条样本记了 merge_with_other，并且由这个团变来的某个团里有不是来自那 4 个团的泡。
    两个团"互相靠拢" = 这一步头尾两张画面里都在（编号没变）的两个团，中心距变小了；这一步里并到一起的两个团不在里面。
蓝 = 交给模型的团，灰 = 没交给模型的团、"猜它不动"，绿 = 仿真器里真实发生的，橙 = 模型。
误差线：把运行整条有放回重抽得到的 95 % 范围。

fig_nearby_clumps：
    a  一个真实的例子，这一步开始和结束时相机画面的一小块：测试运行里并进来了没交给模型的团、别的事都没有的那些团，
       按这一步开始时和那个小团隔多远排，取正中间的一个
    b  一个交给模型的团到最近的另一个交给模型的团（蓝）、到最近的没交给模型的团（灰）的中心距，折成它自己的长的几倍：
       不超过横轴这么多的占几成
    c  按这一步开始时和最近的没交给模型的团隔多远分档：这一步里并进来了没交给模型的团的占几成
    d  按这一步开始时隔多远分档：两个团互相靠拢的占几成（0.5 = 互不相干），三段音调各一种记号
    e  模型答的面积差多少（|ln(答的 ÷ 真实的)| 的平均）：并进来了没交给模型的团的那些、其余的；每次训练一个橙点，灰 = 猜它不动
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from . import style
from .batch import draw_window
from .centre import BANDS_MHZ
from .performance import DARK, DASH, GREEN, GREY, ORANGE, pick
from .planner import BLUE, bar
from .runs import Run, walled_stem_um
from .slope import interval

GAP_EDGES_UM = (10.0, 20.0, 40.0, 80.0, 160.0)  # c、d 图分档的分界
PAIRS_WITHIN_UM = 400.0                         # d 图只看隔得不超过这么远的两个团
EXAMPLE_GAP_UM = (10.0, 40.0)                   # a 图的例子从开始时隔这么远的里面取（太近看不出是两个团）
BAND_MARKS = ("o", "s", "^")


def gather(data_dir, raw):
    """把每条运行的跟踪表过一遍。返回（clumps, pairs），都是 {名字: 数组}：

    clumps  一行 = 一条样本里一个交给模型的团：row（dataset.npz 的第几行）、clump（第几个）、seed、length_um、
            given_um / other_um（到最近的另一个交给模型的团、最近的没交给模型的团的中心距）、gap_um（到后者边到边隔多远；
            画面里没有别的团时是无穷大）、other_id（后者的编号）、within_160（边到边 160 微米以内一共有几个别的团）、
            joined（这一步里并进来了没交给模型的团）
    pairs   一行 = 一步里头尾都在的两个团：seed、tone_MHz、gap_um（开始时隔多远）、change_um（中心距变了多少）
    """
    index = {(int(s), int(k)): n for n, (s, k) in enumerate(zip(raw["seed"], raw["step"]))}
    outside = 1.0 - raw["after_from"].sum(axis=2)
    clumps = dict(row=[], clump=[], seed=[], length_um=[], given_um=[], other_um=[], gap_um=[], other_id=[], within_160=[], joined=[])
    pairs = dict(seed=[], tone_MHz=[], gap_um=[], change_um=[])
    for folder in sorted(Path(data_dir).glob("runs/run_*")):
        record = json.loads((folder / "RUN.json").read_text())
        cfg, seed = record["config"], record["seed"]
        um = cfg["camera"]["um_per_px"]
        frames_per_step = round(cfg["knobs"]["step_s"] / cfg["simulation"]["fixed_step_s"]) // cfg["simulation"]["save_every_steps"]
        with np.load(folder / "objects.npz") as o:
            frame, ident, x, y, radius, length = o["frame"], o["id"], o["cx"] * um, o["cy"] * um, o["eq_diam"] * um / 2, o["major"] * um
        for step in range(record["steps_done"]):
            n = index.get((seed, step))
            if n is None:
                continue
            now, later = np.flatnonzero(frame == step * frames_per_step), np.flatnonzero(frame == (step + 1) * frames_per_step)
            given = raw["before_id"][n][raw["before_mask"][n]]
            is_given = np.isin(ident[now], given)
            for c, i in enumerate(given):
                me = now[ident[now] == i][0]
                apart = np.hypot(x[now] - x[me], y[now] - y[me])
                gap = apart - radius[now] - radius[me]
                others, mates = ~is_given, is_given & (now != me)
                nearest = np.flatnonzero(others)[np.argmin(gap[others])] if others.any() else -1
                slots = raw["after_mask"][n] & (raw["after_from"][n][:, c] > 0)
                clumps["row"].append(n)
                clumps["clump"].append(c)
                clumps["seed"].append(seed)
                clumps["length_um"].append(length[me])
                clumps["given_um"].append(apart[mates].min() if mates.any() else np.nan)
                clumps["other_um"].append(apart[nearest] if nearest >= 0 else np.nan)
                clumps["gap_um"].append(gap[nearest] if nearest >= 0 else np.inf)
                clumps["other_id"].append(ident[now][nearest] if nearest >= 0 else 0)
                clumps["within_160"].append(int((gap[now != me] < 160.0).sum()))
                clumps["joined"].append(bool(raw["merge_with_other"][n] and (outside[n][slots] > 1e-6).any()))
            end = {int(i): row for i, row in zip(ident[later], later)}
            stayed = np.array([row for row in now if int(ident[row]) in end], dtype=int)
            if len(stayed) > 1:
                after = np.array([end[int(ident[row])] for row in stayed])
                a, b = np.triu_indices(len(stayed), 1)
                before_um = np.hypot(x[stayed][a] - x[stayed][b], y[stayed][a] - y[stayed][b])
                gap = before_um - radius[stayed][a] - radius[stayed][b]
                keep = gap < PAIRS_WITHIN_UM
                pairs["seed"].append(np.full(keep.sum(), seed))
                pairs["tone_MHz"].append(np.full(keep.sum(), raw["tone_Hz"][n] / 1e6))
                pairs["gap_um"].append(gap[keep])
                pairs["change_um"].append((np.hypot(x[after][a] - x[after][b], y[after][a] - y[after][b]) - before_um)[keep])
    return {name: np.array(values) for name, values in clumps.items()}, {name: np.concatenate(values) for name, values in pairs.items()}


def share(flags, seed, rng):
    """flags 为真的占几成，和它的 95 % 范围。"""
    flags = flags.astype(float)
    return dict(interval(lambda times: float((flags * times).sum() / times.sum()), seed, rng), count=int(len(flags)))


def area_errors(raw, model_dir, rng):
    """一次训练：模型和"猜它不动"答的面积差多少，分成并进来了没交给模型的团的那些真实的团（joined）、其余的（rest）。
    只用两种答法都配上了的真实的团。"""
    pred = np.load(model_dir / "PREDICTIONS.npz")
    rows = pred["rows"]
    code = {name: pred[f"{name}_sample"] * raw["after"].shape[1] + pred[f"{name}_truth"] for name in ("model", "still")}
    _, mine, theirs = np.intersect1d(code["model"], code["still"], return_indices=True)
    sample, truth = pred["model_sample"][mine], pred["model_truth"][mine]
    n = rows[sample]
    true = raw["after"][n, truth, 2]
    error = dict(model=np.abs(np.log(pred["numbers"][sample, pred["model_answer"][mine], 2] / true)),
                 still=np.abs(np.log(raw["before"][n, pred["still_answer"][theirs], 2] / true)))
    joined = raw["merge_with_other"][n] & (1.0 - raw["after_from"][n, truth].sum(axis=1) > 1e-6)
    seed = raw["seed"][n]
    mean = lambda values, which: interval(lambda times: float((values[which] * times).sum() / times.sum()), seed[which], rng)
    return {kind: dict(clumps=int(which.sum()), model=mean(error["model"], which), still=mean(error["still"], which))
            for kind, which in (("joined", joined), ("rest", ~joined))}


def main(site_json, data_dir, out_dir, *model_dirs):
    style.use_arial()
    data_dir = Path(data_dir)
    site = json.loads(Path(site_json).read_text())
    raw = dict(np.load(data_dir / "dataset.npz"))
    rng = np.random.default_rng(0)
    clumps, pairs = gather(data_dir, raw)
    gap, joined, seed = clumps["gap_um"], clumps["joined"], clumps["seed"]
    percentiles = lambda values: {str(q): float(np.nanpercentile(values, q)) for q in (5, 25, 50, 75, 95)}
    order = np.argsort(gap, kind="stable")
    rank = np.empty(len(gap))
    rank[order] = np.arange(len(gap))
    out = dict(
        clumps=int(len(gap)), runs=int(len(np.unique(seed))),
        samples_merge_with_other=float(raw["merge_with_other"].mean()), samples_merge_among_given=float(raw["merge"].mean()),
        nearest_given_um=percentiles(clumps["given_um"]), nearest_given_own_lengths=percentiles(clumps["given_um"] / clumps["length_um"]),
        nearest_other_um=percentiles(clumps["other_um"]), nearest_other_own_lengths=percentiles(clumps["other_um"] / clumps["length_um"]),
        gap_to_nearest_other_um=percentiles(np.where(np.isfinite(gap), gap, np.nan)),
        joined=share(joined, seed, rng),
        gap_before_joining_um=percentiles(gap[joined]),
        joined_with_other_within={f"{limit:g}_um": float((gap[joined] < limit).mean()) for limit in (40.0, 80.0, 160.0)},
        clumps_with_other_within={f"{limit:g}_um": float((gap < limit).mean()) for limit in (40.0, 80.0, 160.0)},
        # 按"隔得近"排，把会并进来的排在前面的本事（1 = 全排在前面，0.5 = 瞎猜）
        joining_ranked_by_nearness=float(1.0 - (rank[joined].sum() - joined.sum() * (joined.sum() - 1) / 2) / (joined.sum() * (~joined).sum())),
        clumps_within_160_um=dict(percentiles(clumps["within_160"]), three_or_fewer=float((clumps["within_160"] <= 3).mean())),
    )

    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 4.6))
    views = fig.add_gridspec(1, 2, left=0.035, right=0.52, top=0.935, bottom=0.55, wspace=0.06)
    top = fig.add_gridspec(1, 1, left=0.66, right=0.985, top=0.935, bottom=0.615)
    low = fig.add_gridspec(1, 3, left=0.085, right=0.985, top=0.43, bottom=0.125, wspace=0.5)
    edges = (-np.inf, *GAP_EDGES_UM, np.inf)
    labels = [f"<{GAP_EDGES_UM[0]:g}"] + [f"{a:g}–{b:g}" for a, b in zip(GAP_EDGES_UM[:-1], GAP_EDGES_UM[1:])]

    # a：一个真实的例子
    pred = np.load(Path(model_dirs[0]) / "PREDICTIONS.npz")
    simple = ~(raw["split"] | raw["merge"])[clumps["row"]] & raw["before_mask"][clumps["row"]].all(axis=1)
    fit = np.flatnonzero(joined & simple & np.isin(clumps["row"], pred["rows"]) & (gap > EXAMPLE_GAP_UM[0]) & (gap < EXAMPLE_GAP_UM[1]))
    k = int(fit[pick(gap[fit], 50)])
    n, c = int(clumps["row"][k]), int(clumps["clump"][k])
    run = Run(data_dir / "runs" / f"run_{raw['seed'][n]:06d}")
    step, s = int(raw["step"][n]), run.samples
    slot = int(np.argmax(s["after_from"][step][:, c]))
    neighbour = next(np.array([along.mean(), across.mean()]) for i, along, across in run.outlines(step * run.frames_per_step) if i == clumps["other_id"][k])
    points = np.array([s["before"][step, c, :2], s["after"][step, slot, :2], neighbour])
    centre = (points.min(axis=0) + points.max(axis=0)) / 2
    half = np.ptp(points, axis=0).max() / 2 + 0.75 * max(s["before"][step, c, 3], s["after"][step, slot, 3]) + 12.0
    for column, (frame, ident, note) in enumerate(((step * run.frames_per_step, int(s["before_id"][step, c]), "start of step"),
                                                   ((step + 1) * run.frames_per_step, int(s["after_id"][step, slot]), "end of step"))):
        ax = fig.add_subplot(views[column])
        draw_window(ax, run, frame, walled_stem_um(site, run.cfg), {ident: BLUE}, centre, half, note=note)
        if column == 0:
            style.letter(ax, "a", dx=0.0, dy=1.02)
    fig.legend(handles=[Line2D([], [], color=BLUE, lw=1.0, label="clump given to the model"), Line2D([], [], color=style.OTHER_COLOUR, lw=1.0, label="clump not given")],
               loc="lower left", bbox_to_anchor=(0.07, 0.93), ncol=2, handlelength=1.8, columnspacing=1.4, borderaxespad=0.2)
    out["example"] = dict(seed=int(raw["seed"][n]), step=step + 1, clump=c, gap_um=float(gap[k]), nearest_given_um=float(clumps["given_um"][k]),
                          tone_MHz=float(raw["tone_Hz"][n] / 1e6), area_before_um2=float(s["before"][step, c, 2]), area_after_um2=float(s["after"][step, slot, 2]),
                          candidates=int(len(fit)))

    # b：最近的交给模型的团、最近的没交给模型的团，各有多远
    ax = fig.add_subplot(top[0])
    for values, colour, label in ((clumps["given_um"], BLUE, "nearest clump given to the model"), (clumps["other_um"], style.OTHER_COLOUR, "nearest clump not given")):
        ordered = np.sort((values / clumps["length_um"])[np.isfinite(values)])
        ax.plot(ordered, np.arange(1, len(ordered) + 1) / len(ordered), color=colour, lw=1.0, label=label)
    ax.set_xscale("log")
    ax.set_xlim(0.5, 60)
    ax.set_ylim(0, 1.02)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value, _: f"{value:g}"))
    ax.set_xlabel("Centre distance (own lengths)")
    ax.set_ylabel("Share of clumps nearer")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), handlelength=1.8, borderaxespad=0.2)
    style.letter(ax, "b", dx=-0.2, dy=1.0)

    # c：隔得越近，并进来的越多
    ax = fig.add_subplot(low[0])
    out["joined_by_gap"] = []
    for x, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        mine = (gap >= a) & (gap < b)
        part = share(joined[mine], seed[mine], rng)
        bar(ax, x, part, dict(marker="o", mfc=GREEN, mec=GREEN))
        out["joined_by_gap"].append(dict(gap_from_um=None if x == 0 else a, gap_to_um=b if np.isfinite(b) else None, share_of_clumps=float(mine.mean()),
                                         share_of_all_joined=float(joined[mine].sum() / joined.sum()), joined=part))
    ax.set_ylim(0, 0.7)
    ax.set_xlim(-0.6, len(edges) - 1.4)
    ax.set_xticks(range(len(edges) - 1))
    ax.set_xticklabels(labels + [f">{GAP_EDGES_UM[-1]:g}"], rotation=40, ha="right", rotation_mode="anchor")
    ax.set_xlabel("Gap to the nearest clump not given (µm)")
    ax.set_ylabel("Share that take it in\nwithin the step")
    style.letter(ax, "c", dx=-0.3)

    # d：近的两个团互相靠拢
    ax = fig.add_subplot(low[1])
    out["approaching_by_gap"] = []
    pair_edges = (-np.inf, *GAP_EDGES_UM, PAIRS_WITHIN_UM)
    for band, ((low_MHz, high_MHz), mark) in enumerate(zip(BANDS_MHZ, BAND_MARKS)):
        in_band = (pairs["tone_MHz"] > low_MHz - 0.01) & (pairs["tone_MHz"] < high_MHz + 0.01)
        for x, (a, b) in enumerate(zip(pair_edges[:-1], pair_edges[1:])):
            mine = in_band & (pairs["gap_um"] >= a) & (pairs["gap_um"] < b)
            part = share(pairs["change_um"][mine] < 0, pairs["seed"][mine], rng)
            bar(ax, x + (band - 1) * 0.22, part, dict(marker=mark, mfc=GREEN, mec=GREEN), size=3.4)
            out["approaching_by_gap"].append(dict(tone_from_MHz=low_MHz, tone_to_MHz=high_MHz, gap_from_um=None if x == 0 else a, gap_to_um=b, approaching=part,
                                                  median_change_um=float(np.median(pairs["change_um"][mine]))))
    ax.axhline(0.5, color=GREY, lw=0.8, ls=DASH)
    ax.set_ylim(0, 1.0)
    ax.set_xlim(-0.6, len(pair_edges) - 1.4)
    ax.set_xticks(range(len(pair_edges) - 1))
    ax.set_xticklabels(labels + [f"{GAP_EDGES_UM[-1]:g}–{PAIRS_WITHIN_UM:g}"], rotation=40, ha="right", rotation_mode="anchor")
    ax.set_xlabel("Gap between two clumps (µm)")
    ax.set_ylabel("Share of pairs moving\ncloser together")
    ax.legend(handles=[Line2D([], [], marker=mark, ls="none", ms=3.4, mfc=GREEN, mec=GREEN, label=f"{a:g}–{b:g} MHz") for (a, b), mark in zip(BANDS_MHZ, BAND_MARKS)],
              loc="lower right", handletextpad=0.2, borderaxespad=0.3)
    style.letter(ax, "d", dx=-0.3)

    # e：并进来了没交给模型的团的时候，模型答的面积
    ax = fig.add_subplot(low[2])
    out["area_error"] = []
    for m, model_dir in enumerate(model_dirs):
        part = area_errors(raw, Path(model_dir), rng)
        for x, kind in enumerate(("joined", "rest")):
            bar(ax, x + 0.12 + (m - (len(model_dirs) - 1) / 2) * 0.13, part[kind]["model"], dict(marker="o", mfc=ORANGE, mec=ORANGE), size=3.4)
            if m == 0:
                bar(ax, x - 0.28, part[kind]["still"], dict(marker="o", mfc=GREY, mec=GREY), size=3.4)
        out["area_error"].append(dict(model_dir=str(model_dir), **part))
    ax.set_ylim(0, 0.3)
    ax.set_xlim(-0.6, 1.6)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["took in a clump\nnot given", "the rest"])
    ax.set_ylabel("Error of the answered area\n(|ln ratio|)")
    ax.legend(handles=[Line2D([], [], marker="o", ls="none", ms=3.4, mfc=GREY, mec=GREY, label="no change"),
                       Line2D([], [], marker="o", ls="none", ms=3.4, mfc=ORANGE, mec=ORANGE, label="model")],
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, handletextpad=0.2, columnspacing=1.0, borderaxespad=0.2)
    style.letter(ax, "e", dx=-0.3)

    style.save(fig, out_dir, "fig_nearby_clumps")
    plt.close(fig)
    (Path(out_dir) / "NEARBY_CLUMPS.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
