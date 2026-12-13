""""主要的团 + 近邻"的模型里，图网络（主要的团和近邻之间的连线）起没起作用：改交给模型的近邻，看它给主要的团的答案变不变。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境；不需要 PyTorch）：
    python -m worldmodel.figures.neighbour_use SITE_JSON DATA_DIR OUT_DIR MODEL_DIR [MODEL_DIR …]
MODEL_DIR：同一种办法的一次或几次训练，每个先跑 worldmodel.model.neighbour_use（写 NEIGHBOUR_USE.npz）。
写出 OUT_DIR/fig_neighbour_use、fig_neighbour_split（PNG + PDF）和 NEIGHBOUR_USE.json（图上的数）。

用的是 4 个团都在、主要的团一步以后还是一个团的测试样本。误差线：把测试运行整条有放回重抽得到的 95 % 范围。
绿 = 相机看到的真实结果；实心橙 = 模型，近邻原样；空心橙圆 = 模型，最近的近邻被挪到这个距离；空心橙方块 = 模型，三个近邻换成别的样本里的。

fig_neighbour_use：
    a  "挪动"是怎么做的，画在一条真实样本这一步开始时的相机画面上（主要的团是画面里最大的那个、最近的近邻原来隔 EXAMPLE_GAP_UM 的那些样本，
       按隔多远排，取正中间的一条）：
       蓝方块 = 主要的团，蓝圆 = 最近的近邻原来的位置，小蓝圈 = 它被挪到的几个位置（沿原来的方向，边到边隔 5、15、30、60、120 微米；320 微米的在画面外）
    b  面积比原来大了 GREW（10 %）以上的样本占几成，按最近的近邻隔多远分六档：相机看到的、模型答的（都按真实隔多远分档），
       和把最近的近邻挪到这一档以后模型答的（全部样本）
    c  主要的团朝最近的近邻那边挪了多少（微米，平均；负的 = 背着它走）：同样三条
    d  只是挪动的团（没有分裂合并，真实挪动超过 MOVED_UM）：模型说的挪动方向对了几成，近邻原样、近邻换掉
    e  近邻换掉以后模型的答案挪开了多远（位置差的中位数），和模型自己说这个团一步挪多远（中位数）比；按最近的近邻原来隔多远分三档
    f  答的面积差多少（|ln(答的 ÷ 真实的)| 的平均）：并进了近邻的那些样本、其余的样本；近邻原样、近邻换掉
只写在 NEIGHBOUR_USE.json 里的：没有并的样本里，主要的团朝最近的近邻那边挪的占几成、挪了多少的中位数（真实的、模型答的；toward_share_quiet、toward_median_quiet_um）。

fig_neighbour_split（裂开和近邻有没有关系；4 个团都在的样本，主要的团裂没裂开都算）：
    裂开分两种：自己裂开（变成的团里只有主要的团自己的泡）；裂开并且有一块和别的团混在一起（变成的某个团里还有别的团的泡）。
    a  相机看到的，整批样本里容易裂的音调（SPLIT_TONES_MHZ）：两种裂开各占几成，按最近的近邻隔多远分六档
    b  测试样本、所有音调：主要的团平均多变出几个团（变成的团数 − 1）。相机看到的、模型说的（4 个格子的把握之和 − 1；都按真实隔多远分档），
       和把最近的近邻挪到这一档以后模型说的
    c  两种裂开各自排得出来吗（排序的本事；这一种裂开和没裂开的样本比）：按模型说的团数排，近邻原样、近邻换掉；黑方块 = 只按离最近的近邻多远排
NEIGHBOUR_USE.json 的 splitting 里另有：别的音调和所有音调的同一套数；没有和别的团混在一起的样本里自己裂开的占几成（own_among_unmixed）；
    主要的团是上一步刚裂出来的占几成（fresh_fragment）；容易裂的音调下，主要的团按面积分三等份，近邻在 CLOSE_UM 以内、以外各裂开几成。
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
from .main_clump import EXAMPLE_GAP_UM, GAP_EDGES_UM, GREW, GROWTH_GAP_EDGES_UM, MAIN_MARK, NEAR_MARK, NEW_MARK, RULE_MARK, TRUE_MARK, ranked
from .performance import DASH, GREEN, GREY, ORANGE, pick
from .planner import BLUE, bar
from .runs import Run, walled_stem_um
from .slope import MOVED_UM, interval

MOVED_MARK = dict(marker="o", mfc="white", mec=ORANGE)    # 最近的近邻被挪到这个距离
SWAPPED_MARK = dict(marker="s", mfc="white", mec=ORANGE)  # 三个近邻换成别的样本里的
SPLIT_TONES_MHZ = (0.6, 1.45)  # 容易裂的音调（第 13 节：这一段里团最容易裂开）
CLOSE_UM = 20.0                # "近邻离得很近"：边到边隔这么多以内
MIXED_MARK = dict(marker="s", mfc="white", mec=GREEN)       # 裂开，并且有一块和别的团混在一起
ALL_SPLITS_MARK = dict(marker="D", mfc=GREEN, mec=GREEN)    # 所有音调、两种裂开合在一起


def classes(edges):
    """分档的坐标轴标签。"""
    return [f"<{edges[0]:g}"] + [f"{a:g}–{b:g}" for a, b in zip(edges[:-1], edges[1:])] + [f">{edges[-1]:g}"]


def gather(new, probe):
    """一次训练的探查结果，只留主要的团一步以后还是一个团的样本。返回 {名字: 数组}，一行一条样本。"""
    n = probe["row"]
    keep = new["after_mask"][n].sum(axis=1) == 1
    n = n[keep]
    start, true = new["before"][n, 0, :8], new["after"][n, 0]
    toward = probe["toward"][keep]
    grown = lambda numbers: np.log(numbers[..., 2] / start[:, 2])
    lean = lambda numbers: ((numbers[..., :2] - start[:, :2]) * toward).sum(axis=-1)
    return dict(
        example=n, seed=new["seed"][n], gap_um=new["before_gap_um"][n, 1], start=start, true=true,
        quiet=~(new["merge"] | new["merge_with_other"])[n], joined=(new["after_from"][n, 0, 1:].sum(axis=1) > 0) | new["merge_with_other"][n],
        real=probe["real"][keep], swapped=probe["swapped"][keep], swapped_ok=probe["swapped_ok"][keep], placed_ok=probe["placed_ok"][:, keep],
        grown=dict(true=grown(true), real=grown(probe["real"][keep]), placed=grown(probe["placed"][:, keep])),
        lean=dict(true=lean(true), real=lean(probe["real"][keep]), placed=lean(probe["placed"][:, keep])))


def numbers(g, rng):
    """一次训练的各项数（见文件开头 b–f）。"""
    seed = g["seed"]
    mean = lambda values, which: dict(interval(lambda times: float((values[which] * times).sum() / times.sum()), seed[which], rng), examples=int(which.sum()))
    middle = lambda values, which: dict(interval(lambda times: float(np.median(np.repeat(values[which], times))), seed[which], rng), examples=int(which.sum()))
    out = dict(examples=int(len(seed)))
    edges = (-np.inf, *GROWTH_GAP_EDGES_UM, np.inf)
    out["by_gap"] = []
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        here, there = (g["gap_um"] >= a) & (g["gap_um"] < b), g["placed_ok"][k]
        out["by_gap"].append(dict(
            gap_from_um=None if k == 0 else a, gap_to_um=b if np.isfinite(b) else None, joined=mean(g["joined"].astype(float), here),
            grew={name: mean((g["grown"][name] > np.log(1.0 + GREW)).astype(float), here) for name in ("true", "real")}
            | dict(placed=mean((g["grown"]["placed"][k] > np.log(1.0 + GREW)).astype(float), there)),
            growth={name: mean(g["grown"][name], here) for name in ("true", "real")} | dict(placed=mean(g["grown"]["placed"][k], there)),
            toward_um={name: mean(g["lean"][name], here) for name in ("true", "real")} | dict(placed=mean(g["lean"]["placed"][k], there)),
            toward_share_quiet={name: mean((g["lean"][name] > 0).astype(float), here & g["quiet"]) for name in ("true", "real")},
            toward_median_quiet_um={name: float(np.median(g["lean"][name][here & g["quiet"]])) for name in ("true", "real")}))
    # 近邻换掉
    ok = g["swapped_ok"]
    true_move = g["true"][:, :2] - g["start"][:, :2]
    far = np.hypot(*true_move.T)
    clear = ok & g["quiet"] & (far > MOVED_UM)
    cosine, area = {}, {}
    for name in ("real", "swapped"):
        move = g[name][:, :2] - g["start"][:, :2]
        cosine[name] = (move * true_move).sum(axis=1) / (np.hypot(*move.T) * far + 1e-12)
        area[name] = np.abs(np.log(g[name][:, 2] / g["true"][:, 2]))
    out["direction"] = dict(real=mean(cosine["real"], clear), swapped=mean(cosine["swapped"], clear), swapped_minus_real=mean(cosine["swapped"] - cosine["real"], clear))
    out["area_error"] = {kind: dict(real=mean(area["real"], which), swapped=mean(area["swapped"], which), swapped_minus_real=mean(area["swapped"] - area["real"], which))
                         for kind, which in (("joined", ok & g["joined"]), ("rest", ok & ~g["joined"]))}
    shift, stated = np.hypot(*(g["swapped"][:, :2] - g["real"][:, :2]).T), np.hypot(*(g["real"][:, :2] - g["start"][:, :2]).T)
    out["answer_shift_um"] = dict(all=middle(shift, ok), stated_move=middle(stated, ok), area_change=middle(np.abs(np.log(g["swapped"][:, 2] / g["real"][:, 2])), ok))
    edges = (-np.inf, *GAP_EDGES_UM, np.inf)
    out["answer_shift_by_gap"] = [dict(gap_from_um=None if k == 0 else a, gap_to_um=b if np.isfinite(b) else None, shift=middle(shift, which), stated_move=middle(stated, which))
                                  for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])) for which in [ok & (g["gap_um"] >= a) & (g["gap_um"] < b)]]
    return out


def splitting(new, probes, rng):
    """裂开和近邻的关系：相机看到的（整批、测试样本）和模型说的。返回写进记录的 dict。

    裂开分两种：自己裂开（变成的团里只有主要的团自己的泡）；裂开并且有一块和别的团混在一起（变成的某个团里还有别的团的泡）。
    """
    full = new["before_mask"].all(axis=1)
    gap, split, seed, area = new["before_gap_um"][:, 1], new["split"], new["seed"], new["before"][:, 0, 2]
    mixing = new["merge"] | new["merge_with_other"]
    kinds = dict(split=split, own=split & ~mixing, mixed=split & mixing)
    tone_MHz = new["tone_Hz"] / 1e6
    prone = (tone_MHz > SPLIT_TONES_MHZ[0] - 0.01) & (tone_MHz < SPLIT_TONES_MHZ[1] + 0.01)
    share = lambda flags, which: dict(interval(lambda times: float((flags[which] * times).sum() / times.sum()), seed[which], rng), examples=int(which.sum()))
    shares = lambda which: dict({name: share(flags.astype(float), which) for name, flags in kinds.items()},
                                own_among_unmixed=share(kinds["own"].astype(float), which & ~mixing))
    edges = (-np.inf, *GROWTH_GAP_EDGES_UM, np.inf)
    spans = [dict(gap_from_um=None if k == 0 else a, gap_to_um=b if np.isfinite(b) else None) for k, (a, b) in enumerate(zip(edges[:-1], edges[1:]))]
    within = [(gap >= a) & (gap < b) for a, b in zip(edges[:-1], edges[1:])]
    # 上一步刚裂出来的团：上一步有一个主要的团裂开了，这一步的主要的团是它变成的团之一
    came_from = {(int(run), int(step), int(i)): n for n, (run, step) in enumerate(zip(seed, new["step"])) for i in new["after_id"][n][new["after_mask"][n]]}
    parent = np.array([came_from.get((int(run), int(step) - 1, int(i)), -1) for run, step, i in zip(seed, new["step"], new["before_id"][:, 0])])
    fresh = (parent >= 0) & split[parent]

    out = dict(split_tones_MHz=list(SPLIT_TONES_MHZ), close_um=CLOSE_UM, examples=int(full.sum()), all=shares(full), split_tones=shares(full & prone))
    out["camera_by_gap"] = [dict(span, all=shares(full & here), split_tones=shares(full & here & prone), other_tones=shares(full & here & ~prone),
                                 fresh_fragment=share(fresh.astype(float), full & here & (parent >= 0))) for span, here in zip(spans, within)]
    thirds = np.percentile(area[full & prone], [0, 100 / 3, 200 / 3, 100])
    out["camera_split_tones_by_size"] = [dict(area_from_um2=float(a), area_to_um2=float(b), close=shares(sized & (gap < CLOSE_UM)), far=shares(sized & (gap >= CLOSE_UM)))
                                         for a, b in zip(thirds[:-1], thirds[1:]) for sized in [full & prone & (area >= a) & (area <= b)]]
    out["trainings"] = []
    for probe in probes:
        n = probe["row"]
        said, truth, ok = probe["real_pieces"] - 1.0, new["after_mask"][n].sum(axis=1) - 1.0, probe["swapped_ok"]
        mean = lambda values, which: dict(interval(lambda times: float((values[which] * times).sum() / times.sum()), seed[n][which], rng), examples=int(which.sum()))
        foreseen = {}
        for name in ("own", "mixed"):  # 这一种裂开和没裂开的样本比
            use = ok & (kinds[name][n] | ~split[n])
            foreseen[name] = dict(examples=int(use.sum()), split=int(kinds[name][n][use].sum()),
                                  real=ranked(probe["real_pieces"][use], kinds[name][n][use], seed[n][use], rng),
                                  swapped=ranked(probe["swapped_pieces"][use], kinds[name][n][use], seed[n][use], rng),
                                  gap_alone=ranked(-gap[n][use], kinds[name][n][use], seed[n][use], rng))
        out["trainings"].append(dict(
            examples=int(len(n)), split=int(split[n].sum()),
            extra_pieces_by_gap=[dict(span, true=mean(truth, here[n]), real=mean(said, here[n]), placed=mean(probe["placed_pieces"][k] - 1.0, probe["placed_ok"][k]))
                                 for k, (span, here) in enumerate(zip(spans, within))],
            foreseen=dict(foreseen, all=dict(real=ranked(probe["real_pieces"][ok], split[n][ok], seed[n][ok], rng),
                                             swapped=ranked(probe["swapped_pieces"][ok], split[n][ok], seed[n][ok], rng))),
            confidence_change=float(np.median(np.abs(probe["swapped_pieces"][ok] - probe["real_pieces"][ok])))))
    return out


def figure_split(part, out_dir):
    """fig_neighbour_split（见文件开头）。part：splitting() 的结果。"""
    count = len(part["trainings"])
    spread = lambda k: (k - (count - 1) / 2) * 0.07
    bins = len(GROWTH_GAP_EDGES_UM) + 1
    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 2.85))
    grid = fig.add_gridspec(1, 3, left=0.09, right=0.985, top=0.74, bottom=0.27, wspace=0.62)

    ax = fig.add_subplot(grid[0])
    for key, mark, offset in (("own", TRUE_MARK, -0.1), ("mixed", MIXED_MARK, 0.1)):
        ax.plot(np.arange(bins) + offset, [each["split_tones"][key]["value"] for each in part["camera_by_gap"]], color=GREEN, lw=1.0, zorder=2)
        for x, each in enumerate(part["camera_by_gap"]):
            bar(ax, x + offset, each["split_tones"][key], mark, size=3.4)
    low, high = part["split_tones_MHz"]
    ax.set_ylim(0, 0.25)
    ax.set_ylabel(f"Share of main clumps\n(tones {low:g}–{high:g} MHz)")
    style.letter(ax, "a", dx=-0.3)

    ax = fig.add_subplot(grid[1])
    first = part["trainings"][0]["extra_pieces_by_gap"]
    ax.plot(range(bins), [each["true"]["value"] for each in first], color=GREEN, lw=1.0, zorder=2)
    for x, each in enumerate(first):
        bar(ax, x, each["true"], ALL_SPLITS_MARK, size=3.4)
    for m, training in enumerate(part["trainings"]):
        for x, each in enumerate(training["extra_pieces_by_gap"]):
            bar(ax, x - 0.26 + spread(m), each["real"], NEW_MARK, size=2.6)
            bar(ax, x + 0.26 + spread(m), each["placed"], MOVED_MARK, size=2.6)
    ax.set_ylim(0, None)
    ax.set_ylabel("Extra clumps per main clump")
    style.letter(ax, "b", dx=-0.3)
    for ax in fig.axes:
        ax.set_xlim(-0.6, bins - 0.4)
        ax.set_xticks(range(bins))
        ax.set_xticklabels(classes(GROWTH_GAP_EDGES_UM), fontsize=6, rotation=35, ha="right", rotation_mode="anchor")
        ax.set_xlabel("Gap to the nearest neighbour (µm)")

    ax = fig.add_subplot(grid[2])
    for x, name in enumerate(("own", "mixed")):
        bar(ax, x + 0.27, part["trainings"][0]["foreseen"][name]["gap_alone"], RULE_MARK)
        for m, training in enumerate(part["trainings"]):
            bar(ax, x - 0.27 + spread(m), training["foreseen"][name]["real"], NEW_MARK)
            bar(ax, x + spread(m), training["foreseen"][name]["swapped"], SWAPPED_MARK)
    ax.axhline(0.5, color=GREY, lw=0.8, ls=DASH)
    ax.set_ylim(0.2, 1.0)
    ax.set_xlim(-0.6, 1.6)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["split\non its own", "split, a piece\njoined another clump"])
    ax.set_ylabel("Ranking score")
    style.letter(ax, "c", dx=-0.3)

    fig.legend(handles=[Line2D([], [], color=GREEN, lw=1.0, ms=3.6, **TRUE_MARK, label="camera, split on its own"),
                        Line2D([], [], color=GREEN, lw=1.0, ms=3.6, **MIXED_MARK, label="camera, split and a piece joined another clump"),
                        Line2D([], [], color=GREEN, lw=1.0, ms=3.6, **ALL_SPLITS_MARK, label="camera, all tones and splits"),
                        Line2D([], [], ls="none", ms=3.6, **NEW_MARK, label="model, real neighbours"),
                        Line2D([], [], ls="none", ms=3.6, **MOVED_MARK, label="model, nearest neighbour moved to this gap"),
                        Line2D([], [], ls="none", ms=3.6, **SWAPPED_MARK, label="model, neighbours swapped"),
                        Line2D([], [], ls="none", ms=3.6, **RULE_MARK, label="gap to the nearest neighbour alone")],
               loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=3, handlelength=2.6, columnspacing=1.6)
    style.save(fig, out_dir, "fig_neighbour_split")
    plt.close(fig)


def main(site_json, data_dir, out_dir, *model_dirs):
    style.use_arial()
    data_dir = Path(data_dir)
    site = json.loads(Path(site_json).read_text())
    new = dict(np.load(data_dir / "dataset_main_clump.npz"))
    rng = np.random.default_rng(0)
    probes = [dict(np.load(Path(folder) / "NEIGHBOUR_USE.npz")) for folder in model_dirs]
    gathered = [gather(new, probe) for probe in probes]
    placed_gaps = probes[0]["placed_gaps_um"]
    record = dict(grew=GREW, placed_gaps_um=placed_gaps.tolist(), trainings=[dict(model_dir=str(folder), **numbers(g, rng)) for folder, g in zip(model_dirs, gathered)])
    count = len(gathered)
    spread = lambda k: (k - (count - 1) / 2) * 0.13

    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 4.9))
    view = fig.add_gridspec(1, 1, left=0.02, right=0.3, top=0.88, bottom=0.52)
    top = fig.add_gridspec(1, 2, left=0.42, right=0.985, top=0.88, bottom=0.585, wspace=0.42)
    low = fig.add_gridspec(1, 3, left=0.09, right=0.985, top=0.385, bottom=0.115, wspace=0.62)

    # a：挪动是怎么做的（第一次训练）
    g = gathered[0]
    fit = np.flatnonzero((g["gap_um"] > EXAMPLE_GAP_UM[0]) & (g["gap_um"] < EXAMPLE_GAP_UM[1]) & g["placed_ok"].all(axis=0) & (new["clump"][g["example"]] == 0))
    k = int(fit[pick(g["gap_um"][fit], 50)])
    n = int(g["example"][k])
    run = Run(data_dir / "runs" / f"run_{new['seed'][n]:06d}")
    step = int(new["step"][n])
    main_place, near_place = new["before"][n, 0, :2], new["before"][n, 1, :2]
    radius = np.sqrt(new["before"][n, :2, 2] / np.pi)
    toward = (near_place - main_place) / np.hypot(*(near_place - main_place))
    spots = main_place + toward * (placed_gaps + radius.sum())[:, None]
    half = placed_gaps[-2] / 2 + radius.sum() + 22.0
    centre = main_place + toward * (placed_gaps[-2] + radius[1]) / 2
    ax = fig.add_subplot(view[0])
    draw_window(ax, run, step * run.frames_per_step, walled_stem_um(site, run.cfg), {int(new["before_id"][n, c]): BLUE for c in (0, 1)}, centre, half, note="start of step")
    ax.plot(*np.array([main_place, main_place + toward * 3 * half]).T, color=BLUE, lw=0.6, ls=DASH, zorder=3)
    ax.plot(*spots.T, ls="none", marker="o", ms=3.0, mfc="none", mec=BLUE, mew=0.8, zorder=5)
    ax.plot(*near_place, **NEAR_MARK, zorder=4)
    ax.plot(*main_place, **MAIN_MARK, zorder=5)
    style.letter(ax, "a", dx=0.02, dy=1.02)
    record["example"] = dict(seed=int(new["seed"][n]), step=step + 1, clump=int(new["clump"][n]), tone_MHz=float(new["tone_Hz"][n] / 1e6), gap_um=float(g["gap_um"][k]),
                             candidates=int(len(fit)), spots_in_window=int((np.abs(spots - centre).max(axis=1) < half).sum()))

    # b、c：按最近的近邻隔多远分六档
    bins = len(GROWTH_GAP_EDGES_UM) + 1
    for cell, letter, key, label in ((top[0], "b", "grew", f"Share whose area grew\nby more than {100 * GREW:.0f} %"),
                                     (top[1], "c", "toward_um", "Move toward the\nnearest neighbour (µm)")):
        ax = fig.add_subplot(cell)
        first = record["trainings"][0]["by_gap"]
        ax.plot(range(bins), [each[key]["true"]["value"] for each in first], color=GREEN, lw=1.0, zorder=2)
        for x, each in enumerate(first):
            bar(ax, x, each[key]["true"], TRUE_MARK, size=3.4)
        for m, part in enumerate(record["trainings"]):
            for x, each in enumerate(part["by_gap"]):
                bar(ax, x - 0.26 + spread(m) * 0.6, each[key]["real"], NEW_MARK, size=2.6)
                bar(ax, x + 0.26 + spread(m) * 0.6, each[key]["placed"], MOVED_MARK, size=2.6)
        if key == "toward_um":
            ax.axhline(0.0, color=GREY, lw=0.8, ls=DASH)
        else:
            ax.set_ylim(0, 0.7)
        ax.set_xlim(-0.6, bins - 0.4)
        ax.set_xticks(range(bins))
        ax.set_xticklabels(classes(GROWTH_GAP_EDGES_UM), fontsize=6, rotation=35, ha="right", rotation_mode="anchor")
        ax.set_xlabel("Gap to the nearest neighbour (µm)")
        ax.set_ylabel(label)
        style.letter(ax, letter, dx=-0.3)

    # d：近邻换掉以后，方向
    ax = fig.add_subplot(low[0])
    for m, part in enumerate(record["trainings"]):
        bar(ax, 0 + spread(m), part["direction"]["real"], NEW_MARK)
        bar(ax, 1 + spread(m), part["direction"]["swapped"], SWAPPED_MARK)
    ax.axhline(0.0, color=GREY, lw=0.8, ls=DASH)
    ax.set_ylim(-0.05, 1.0)
    ax.set_xlim(-0.6, 1.6)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["real\nneighbours", "swapped\nneighbours"])
    ax.set_ylabel("Model's direction score")
    style.letter(ax, "d", dx=-0.3)

    # e：近邻换掉以后答案挪开了多远
    ax = fig.add_subplot(low[1])
    for m, part in enumerate(record["trainings"]):
        for x, each in enumerate(part["answer_shift_by_gap"]):
            bar(ax, x - 0.2 + spread(m) * 0.7, each["stated_move"], NEW_MARK, size=3.0)
            bar(ax, x + 0.2 + spread(m) * 0.7, each["shift"], SWAPPED_MARK, size=3.0)
    ax.set_ylim(0, None)
    ax.set_xlim(-0.6, len(GAP_EDGES_UM) + 0.6)
    ax.set_xticks(range(len(GAP_EDGES_UM) + 1))
    ax.set_xticklabels(classes(GAP_EDGES_UM))
    ax.set_xlabel("Gap to the nearest neighbour (µm)")
    ax.set_ylabel("Model's stated move and shift\nof its answer (µm, median)")
    style.letter(ax, "e", dx=-0.3)

    # f：近邻换掉以后，答的面积
    ax = fig.add_subplot(low[2])
    for x, kind in enumerate(("joined", "rest")):
        for m, part in enumerate(record["trainings"]):
            bar(ax, x - 0.2 + spread(m) * 0.7, part["area_error"][kind]["real"], NEW_MARK, size=3.0)
            bar(ax, x + 0.2 + spread(m) * 0.7, part["area_error"][kind]["swapped"], SWAPPED_MARK, size=3.0)
    ax.set_ylim(0, 0.4)
    ax.set_xlim(-0.6, 1.6)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["took in a\nneighbour", "the rest"])
    ax.set_ylabel("Error of the answered area\n(|ln ratio|)")
    style.letter(ax, "f", dx=-0.3)

    fig.legend(handles=[Line2D([], [], color=BLUE, lw=1.0, marker="s", ms=4.5, mfc="none", mec=BLUE, label="main clump and its nearest neighbour"),
                        Line2D([], [], ls="none", marker="o", ms=3.0, mfc="none", mec=BLUE, mew=0.8, label="places the neighbour is moved to"),
                        Line2D([], [], color=GREEN, lw=1.0, ms=3.6, **TRUE_MARK, label="camera"),
                        Line2D([], [], ls="none", ms=3.6, **NEW_MARK, label="model, real neighbours"),
                        Line2D([], [], ls="none", ms=3.6, **MOVED_MARK, label="model, nearest neighbour moved to this gap"),
                        Line2D([], [], ls="none", ms=3.6, **SWAPPED_MARK, label="model, neighbours swapped")],
               loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=3, handlelength=2.6, columnspacing=1.6)
    style.save(fig, out_dir, "fig_neighbour_use")
    plt.close(fig)
    record["splitting"] = splitting(new, probes, rng)
    figure_split(record["splitting"], out_dir)
    (Path(out_dir) / "NEIGHBOUR_USE.json").write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
