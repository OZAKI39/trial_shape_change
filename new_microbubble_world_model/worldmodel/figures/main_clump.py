""""主要的团 + 近邻"的模型和原来的模型（画面里最大的 4 个团）在同样的测试运行、同样的团上对比。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境；不需要 PyTorch）：
    python -m worldmodel.figures.main_clump SITE_JSON DATA_DIR OUT_DIR OLD_DIR[,OLD_DIR…] NEW_DIR[,NEW_DIR…]
OLD_DIR、NEW_DIR：两种模型各几次训练的文件夹（个数相同，第 k 个和第 k 个比），里面要有 worldmodel.model.check 写的 PREDICTIONS.npz。
写出 OUT_DIR/fig_main_clump_model（PNG + PDF）和 MAIN_CLUMP_MODEL.json（图上的数）。

怎么比：一道题 = 一个主要的团（测试样本里面积最大的 4 个团之一）在一步以后变成的一个团。只比两种模型都配上了答案的题，
"猜它不动"= 把主要的团原样当作答案。误差线：把测试运行整条有放回重抽得到的 95 % 范围。
绿 = 相机看到的真实结果，橙 = 模型（空心、虚线 = 原来的模型，实心、实线 = 主要的团 + 近邻），灰 = 猜它不动。

fig_main_clump_model：
    a  一个真实的例子，这一步开始时相机画面的一小块：并进来了一个原来的模型看不到的小团、别的事都没有的那些题，
       按这一步开始时和那个小团隔多远排，取正中间的一个。蓝 = 交给新模型的团（方块 = 主要的团，圆 = 近邻，连线 = 图网络里的连线）
    b  同一块画面，这一步结束时：绿 = 主要的团变成的团，椭圆 = 两种模型答的团
    c  只是挪动的团（这一步没有分裂、合并，真实挪动超过 MOVED_UM）：模型说的挪动方向对了几成
    d  答的面积差多少（|ln(答的 ÷ 真实的)| 的平均）：并进来了原来的模型看不到的团的那些题、其余的题
    e  主要的团没有裂开的那些题，按这一步开始时离最近的团多远分档：面积比原来大了 GREW（10 %）以上的题占几成（真实的、两种模型答的）
    f  事先看不看得出（排序的本事：1 = 真发生的全排在前面，0.5 = 瞎猜）：
       "会并进别的团"按模型答的面积比原来大了多少排（主要的团没有裂开的那些题；黑方块 = 只按离最近的团多远排）；
       "会裂开"按模型说的由这个团变来的团数排（新模型 = 4 个格子的把握相加；原来的模型 = 每个格子的把握 × 它指着这个团的成数，相加）
按离最近的团多远分三档、答的位置比"猜它不动"更接近真实位置的题占几成，只写在 MAIN_CLUMP_MODEL.json 里（closer_than_no_change_by_gap）。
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

from . import style
from .batch import draw_window
from .performance import DARK, DASH, GREEN, GREY, ORANGE, pick
from .planner import BLUE, bar
from .runs import Run, walled_stem_um
from .slope import MOVED_UM, interval

GAP_EDGES_UM = (40.0, 160.0)                           # 位置那一项按离最近的团多远分三档的两个分界
GROWTH_GAP_EDGES_UM = (10.0, 20.0, 40.0, 80.0, 160.0)  # e 图分档的分界（和 figures.nearby 相同）
GREW = 0.10                                            # e 图：面积比原来大了这么多（10 %）以上算"面积变大了"
EXAMPLE_GAP_UM = (10.0, 40.0)                          # a 图的例子从开始时隔这么远的里面取（和 figures.nearby 相同）
OLD_MARK, NEW_MARK, STILL_MARK = dict(marker="o", mfc="white", mec=ORANGE), dict(marker="o", mfc=ORANGE, mec=ORANGE), dict(marker="o", mfc=GREY, mec=GREY)
TRUE_MARK, RULE_MARK = dict(marker="o", mfc=GREEN, mec=GREEN), dict(marker="s", mfc="white", mec="k")
MAIN_MARK = dict(marker="s", ls="none", ms=8.0, mfc="none", mec=BLUE, mew=1.5)   # a 图里主要的团（和 figures.centre 相同）
NEAR_MARK = dict(marker="o", ls="none", ms=8.0, mfc="none", mec=BLUE, mew=0.9)   # a 图里交给新模型的近邻


def questions(old, new, pred_old, pred_new):
    """一对训练（原来的模型、主要的团 + 近邻的模型）都配上了答案的题。返回 {名字: 数组}，一行一道题：

    example（新样本文件的第几行）、truth（要答的第几个团）、seed、origin / true / old / new（主要的团原样、真实的团、两种模型答的团，各 8 个数）、
    quiet（这条样本没有分裂合并）、one（主要的团没有裂开）、gap_um（开始时主要的团和最近的团隔多远）、joined（这个团里有来自别的团的泡）、
    unseen（并进来的泡里有原来的模型看不到的团的：原样本记了 merge_with_other，而且这个团里有不是来自那 4 个团的泡）。
    """
    answered = {}  # (原样本的第几行, 第几大的团, 之后那个团的编号) → 原来的模型答的 8 个数
    row = pred_old["rows"][pred_old["model_sample"]]
    for r, t, numbers in zip(row, pred_old["model_truth"], pred_old["numbers"][pred_old["model_sample"], pred_old["model_answer"]]):
        for c in np.flatnonzero(old["after_from"][r, t] > 0):
            answered[(int(r), int(c), int(old["after_id"][r, t]))] = numbers
    n, truth = pred_new["rows"][pred_new["model_sample"]], pred_new["model_truth"]
    said = pred_new["numbers"][pred_new["model_sample"], pred_new["model_answer"]]
    keys = [(int(new["row"][i]), int(new["clump"][i]), int(new["after_id"][i, t])) for i, t in zip(n, truth)]
    both = np.array([key in answered for key in keys])
    n, truth = n[both], truth[both]
    slot_in_old = {(int(r), int(i)): t for r in np.unique(new["row"][n]) for t, i in enumerate(old["after_id"][r]) if old["after_mask"][r, t]}
    old_slot = np.array([slot_in_old[(int(new["row"][i]), int(new["after_id"][i, t]))] for i, t in zip(n, truth)])
    return dict(
        example=n, truth=truth, seed=new["seed"][n], origin=new["before"][n, 0, :8], true=new["after"][n, truth],
        old=np.array([answered[key] for key, keep in zip(keys, both) if keep]), new=said[both],
        quiet=~(new["split"] | new["merge"] | new["merge_with_other"])[n], one=~new["split"][n],
        gap_um=np.where(new["before_mask"][n, 1], new["before_gap_um"][n, 1], np.inf),
        joined=(new["after_from"][n, truth, 1:].sum(axis=1) > 0) | (new["merge_with_other"][n] & (1.0 - new["after_from"][n, truth].sum(axis=1) > 1e-6)),
        unseen=old["merge_with_other"][new["row"][n]] & (1.0 - old["after_from"][new["row"][n], old_slot].sum(axis=1) > 1e-6))


def ranking(score, flags):
    """按 score 从大到小排，把 flags 为真的排在前面的本事（ROC 曲线下的面积）。"""
    order = np.argsort(score, kind="stable")
    rank = np.empty(len(score))
    rank[order] = np.arange(1, len(score) + 1)
    hits = flags.sum()
    return float((rank[flags].sum() - hits * (hits + 1) / 2) / (hits * (len(flags) - hits)))


def ranked(score, flags, seed, rng):
    """ranking(score, flags) 和它的 95 % 范围（整条运行重抽）。"""
    return interval(lambda times: ranking(np.repeat(score, times), np.repeat(flags, times)), seed, rng)


def numbers(q, rng):
    """一对训练在"都配上了答案的题"上的各项数（见文件开头 c–f）。"""
    seed = q["seed"]
    mean = lambda values, which: dict(interval(lambda times: float((values[which] * times).sum() / times.sum()), seed[which], rng), questions=int(which.sum()))
    true_move = q["true"][:, :2] - q["origin"][:, :2]
    far = np.hypot(*true_move.T)
    out = dict(questions=int(len(seed)))
    clear = q["quiet"] & (far > MOVED_UM)
    apart, area, cosine = {}, {}, {}
    for name in ("old", "new", "origin"):
        move = q[name][:, :2] - q["origin"][:, :2]
        apart[name] = np.hypot(*(q[name][:, :2] - q["true"][:, :2]).T)
        area[name] = np.abs(np.log(q[name][:, 2] / q["true"][:, 2]))
        cosine[name] = (move * true_move).sum(axis=1) / (np.hypot(*move.T) * far + 1e-12)
    everything = np.ones(len(seed), bool)
    out["direction"] = {name: mean(cosine[name], clear) for name in ("old", "new")}
    out["direction"]["new_minus_old"] = mean(cosine["new"] - cosine["old"], clear)
    out["position_error_um"] = {name: dict(interval(lambda times: float(np.median(np.repeat(apart[name], times))), seed, rng)) for name in ("old", "new", "origin")}
    out["area_error"] = {kind: {name: mean(area[name], which) for name in ("old", "new", "origin")}
                         for kind, which in (("unseen", q["unseen"]), ("rest", ~q["unseen"]), ("all", everything))}
    for kind, which in (("unseen", q["unseen"]), ("rest", ~q["unseen"])):
        out["area_error"][kind].update(new_minus_old=mean(area["new"] - area["old"], which), new_minus_origin=mean(area["new"] - area["origin"], which),
                                       old_minus_origin=mean(area["old"] - area["origin"], which))
    edges = (-np.inf, *GAP_EDGES_UM, np.inf)
    out["closer_than_no_change_by_gap"] = [
        dict(gap_from_um=None if k == 0 else a, gap_to_um=b if np.isfinite(b) else None,
             **{name: mean((apart[name] < apart["origin"]).astype(float), (q["gap_um"] >= a) & (q["gap_um"] < b)) for name in ("old", "new")})
        for k, (a, b) in enumerate(zip(edges[:-1], edges[1:]))]
    # 主要的团没有裂开的题：面积变大了多少
    one = q["one"]
    grown = {name: np.log(q[name][:, 2] / q["origin"][:, 2]) for name in ("true", "old", "new")}
    edges = (-np.inf, *GROWTH_GAP_EDGES_UM, np.inf)
    out["grew_by_gap"] = [
        dict(gap_from_um=None if k == 0 else a, gap_to_um=b if np.isfinite(b) else None, joined=mean(q["joined"].astype(float), which),
             true_median_growth=float(np.median(grown["true"][which])), new_median_growth=float(np.median(grown["new"][which])),
             **{name: mean((grown[name] > np.log(1.0 + GREW)).astype(float), which) for name in ("true", "old", "new")})
        for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])) for which in [one & (q["gap_um"] >= a) & (q["gap_um"] < b)]]
    out["joining_foreseen"] = dict(questions=int(one.sum()), joined=int(q["joined"][one].sum()), gap_alone=ranked(-q["gap_um"][one], q["joined"][one], seed[one], rng),
                                   **{name: ranked(grown[name][one], q["joined"][one], seed[one], rng) for name in ("old", "new")})
    return out


def splitting(new, pred_old, pred_new, rng):
    """"这个主要的团会不会裂开"事先看不看得出：全部测试样本（新样本文件里的），按模型说的由这个团变来的团数排。"""
    n = pred_new["rows"]
    where = {int(r): k for k, r in enumerate(pred_old["rows"])}
    k = np.array([where[int(r)] for r in new["row"][n]])
    pieces = dict(new=pred_new["sure"].sum(axis=1), old=(pred_old["sure"][k] * pred_old["points"][k, :, new["clump"][n]]).sum(axis=1))
    split = new["split"][n]
    return dict(examples=int(len(n)), split=int(split.sum()), **{name: ranked(pieces[name], split, new["seed"][n], rng) for name in ("old", "new")})


def main(site_json, data_dir, out_dir, old_dirs, new_dirs):
    style.use_arial()
    data_dir = Path(data_dir)
    site = json.loads(Path(site_json).read_text())
    old_dirs, new_dirs = old_dirs.split(","), new_dirs.split(",")
    old, new = dict(np.load(data_dir / "dataset.npz")), dict(np.load(data_dir / "dataset_main_clump.npz"))
    rng = np.random.default_rng(0)
    asked, record = [], dict(grew=GREW, trainings=[])
    for a, b in zip(old_dirs, new_dirs):
        pred_old, pred_new = dict(np.load(Path(a) / "PREDICTIONS.npz")), dict(np.load(Path(b) / "PREDICTIONS.npz"))
        asked.append(questions(old, new, pred_old, pred_new))
        record["trainings"].append(dict(old_dir=a, new_dir=b, **numbers(asked[-1], rng), splitting_foreseen=splitting(new, pred_old, pred_new, rng)))
    count = len(asked)
    spread = lambda k: (k - (count - 1) / 2) * 0.13

    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 4.75))
    views = fig.add_gridspec(1, 2, left=0.02, right=0.6, top=0.875, bottom=0.535, wspace=0.06)
    top = fig.add_gridspec(1, 1, left=0.745, right=0.985, top=0.875, bottom=0.555)
    low = fig.add_gridspec(1, 3, left=0.09, right=0.985, top=0.4, bottom=0.115, wspace=0.62)

    # a、b：一个真实的例子（第一对训练）
    q = asked[0]
    fit = np.flatnonzero(q["unseen"] & q["one"] & (q["gap_um"] > EXAMPLE_GAP_UM[0]) & (q["gap_um"] < EXAMPLE_GAP_UM[1]))
    k = int(fit[pick(q["gap_um"][fit], 50)])
    n, t = int(q["example"][k]), int(q["truth"][k])
    run = Run(data_dir / "runs" / f"run_{new['seed'][n]:06d}")
    stem = walled_stem_um(site, run.cfg)
    step = int(new["step"][n])
    points = np.array([q[name][k, :2] for name in ("origin", "true", "old", "new")])
    centre = (points.min(axis=0) + points.max(axis=0)) / 2
    half = np.ptp(points, axis=0).max() / 2 + 0.75 * max(q[name][k, 3] for name in ("origin", "true", "old", "new")) + 12.0
    given = np.flatnonzero(new["before_mask"][n])
    place = new["before"][n, :, :2]
    ax = fig.add_subplot(views[0])
    draw_window(ax, run, step * run.frames_per_step, stem, {int(new["before_id"][n, c]): BLUE for c in given}, centre, half, note="start of step")
    for c in given[1:]:
        ax.plot(*np.array([place[0], place[c]]).T, color=BLUE, lw=0.8, zorder=3)
    ax.plot(*place[given[1:]].T, **NEAR_MARK, zorder=4)
    ax.plot(*place[0], **MAIN_MARK, zorder=5)
    style.letter(ax, "a", dx=0.02, dy=1.02)
    ax = fig.add_subplot(views[1])
    draw_window(ax, run, (step + 1) * run.frames_per_step, stem, {int(new["after_id"][n, t]): GREEN}, centre, half, note="end of step")
    for name, dashes in (("old", DASH), ("new", "-")):
        ax.add_patch(Ellipse(q[name][k, :2], q[name][k, 3], q[name][k, 4], angle=q[name][k, 5], fill=False, edgecolor=ORANGE, lw=1.1, ls=dashes))
    style.letter(ax, "b", dx=0.02, dy=1.02)
    inside = np.abs(place[given] - centre).max(axis=1) < half
    record["example"] = dict(seed=int(new["seed"][n]), step=step + 1, clump=int(new["clump"][n]), tone_MHz=float(new["tone_Hz"][n] / 1e6), gap_um=float(q["gap_um"][k]),
                             candidates=int(len(fit)), neighbours_given=int(len(given) - 1), neighbours_in_window=int(inside.sum() - 1),
                             neighbour_gaps_um=new["before_gap_um"][n, given[1:]].tolist(),
                             area_um2={name: float(q[name][k, 2]) for name in ("origin", "true", "old", "new")})

    # c：挪动的方向
    ax = fig.add_subplot(top[0])
    for m, part in enumerate(record["trainings"]):
        bar(ax, 0 + spread(m), part["direction"]["old"], OLD_MARK)
        bar(ax, 1 + spread(m), part["direction"]["new"], NEW_MARK)
    ax.axhline(0.0, color=GREY, lw=0.8, ls=DASH)
    ax.set_ylim(-0.05, 1.0)
    ax.set_xlim(-0.6, 1.6)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["four largest\nclumps", "main clump +\nneighbours"])
    ax.set_ylabel("Model's direction score")
    style.letter(ax, "c", dx=-0.3)

    # d：并进来了原来的模型看不到的团的时候，答的面积
    ax = fig.add_subplot(low[0])
    for x, kind in enumerate(("unseen", "rest")):
        bar(ax, x - 0.3, record["trainings"][0]["area_error"][kind]["origin"], STILL_MARK, size=3.4)
        for m, part in enumerate(record["trainings"]):
            bar(ax, x - 0.1 + m * 0.09, part["area_error"][kind]["old"], OLD_MARK, size=3.4)
            bar(ax, x + 0.22 + m * 0.09, part["area_error"][kind]["new"], NEW_MARK, size=3.4)
    ax.set_ylim(0, 0.3)
    ax.set_xlim(-0.6, 1.7)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["took in a clump\nnot among the\nfour largest", "the rest"])
    ax.set_ylabel("Error of the answered area\n(|ln ratio|)")
    style.letter(ax, "d", dx=-0.3)

    # e：离最近的团近的、远的，面积变大了的题占几成
    ax = fig.add_subplot(low[1])
    bins = len(GROWTH_GAP_EDGES_UM) + 1
    ax.plot(range(bins), [each["true"]["value"] for each in record["trainings"][0]["grew_by_gap"]], color=GREEN, lw=1.0, zorder=2)
    for x, each in enumerate(record["trainings"][0]["grew_by_gap"]):
        bar(ax, x, each["true"], TRUE_MARK, size=3.4)
    for m, part in enumerate(record["trainings"]):
        for x, each in enumerate(part["grew_by_gap"]):
            bar(ax, x - 0.26 + spread(m) * 0.6, each["old"], OLD_MARK, size=2.6)
            bar(ax, x + 0.26 + spread(m) * 0.6, each["new"], NEW_MARK, size=2.6)
    ax.set_ylim(0, 0.7)
    ax.set_xlim(-0.6, bins - 0.4)
    ax.set_xticks(range(bins))
    ax.set_xticklabels([f"<{GROWTH_GAP_EDGES_UM[0]:g}"] + [f"{a:g}–{b:g}" for a, b in zip(GROWTH_GAP_EDGES_UM[:-1], GROWTH_GAP_EDGES_UM[1:])]
                       + [f">{GROWTH_GAP_EDGES_UM[-1]:g}"], fontsize=6, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_xlabel("Gap to the nearest clump (µm)")
    ax.set_ylabel(f"Share whose area grew\nby more than {100 * GREW:.0f} %")
    style.letter(ax, "e", dx=-0.3)

    # f：会不会并进别的团、会不会裂开，事先看不看得出
    ax = fig.add_subplot(low[2])
    bar(ax, -0.36, record["trainings"][0]["joining_foreseen"]["gap_alone"], RULE_MARK, size=3.4)
    for x, kind in enumerate(("joining_foreseen", "splitting_foreseen")):
        for m, part in enumerate(record["trainings"]):
            bar(ax, x - 0.12 + m * 0.09, part[kind]["old"], OLD_MARK, size=3.4)
            bar(ax, x + 0.2 + m * 0.09, part[kind]["new"], NEW_MARK, size=3.4)
    ax.axhline(0.5, color=GREY, lw=0.8, ls=DASH)
    ax.set_ylim(0.3, 1.0)
    ax.set_xlim(-0.65, 1.65)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["takes in\na clump", "splits"])
    ax.set_ylabel("Ranking score")
    style.letter(ax, "f", dx=-0.3)

    fig.legend(handles=[Line2D([], [], color=BLUE, lw=1.0, marker="s", ms=4.5, mfc="none", mec=BLUE, label="main clump and its neighbours, start of step"),
                        Line2D([], [], color=GREEN, lw=1.0, ms=3.6, **TRUE_MARK, label="camera, end of step"),
                        Line2D([], [], ls="none", ms=3.6, **STILL_MARK, label="no change"),
                        Line2D([], [], ls="none", ms=3.6, **RULE_MARK, label="gap to the nearest clump alone"),
                        Line2D([], [], color=ORANGE, lw=1.1, ls=DASH, ms=3.6, **OLD_MARK, label="model, four largest clumps"),
                        Line2D([], [], color=ORANGE, lw=1.1, ms=3.6, **NEW_MARK, label="model, main clump + neighbours")],
               loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=3, handlelength=2.6, columnspacing=1.6)
    style.save(fig, out_dir, "fig_main_clump_model")
    plt.close(fig)
    (Path(out_dir) / "MAIN_CLUMP_MODEL.json").write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:6])
