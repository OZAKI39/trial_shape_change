""""几成把握这个近邻的泡会混进来"这个出口的依据：标签长什么样、随远近和音调怎么变、混进来以后面积变成多少。
只读"主要的团 + 近邻"的样本，不用模型，不重新模拟。

用法（在本工程根目录，用仿真器的环境，见 README）：
    python -m worldmodel.figures.mix_in SITE_JSON DATA_DIR OUT_DIR
写出 OUT_DIR/fig_mix_in（PNG + PDF）和 MIX_IN.json（图上的数）。

标签（每个近邻一个，样本里已有）：一步以后，由主要的团变来的团里有没有原来在这个近邻里的泡（after_from > 0）。
    a  一条真实样本，这一步开始：主要的团（方框）、三个近邻（圆圈）和连线；粗圆圈 = 泡混进来了的近邻。
       例子取法：主要的团是画面里最大的，只有最近的近邻混进来、它原来隔 EXAMPLE_GAP_UM，主要的团变成一个团，
       三个近邻的中心都在 EXAMPLE_WITHIN_UM 以内；按面积变大了多少排在正中间的一条
    b  同一条样本，这一步结束：绿 = 由主要的团变来的团
    c  打算加的出口在网络里的位置（示意；橙框 = 新加的）
    d  近邻的泡混进来的占几成，按这个近邻和主要的团边到边隔多远分六档，三段音调分开画（整批样本，每个近邻算一个）
    e  只有一个近邻混进来、主要的团变成一个团的样本：一步以后的面积 ÷ 主要的团原来的面积（灰），÷ 两个团原来的面积之和（黑）
MIX_IN.json 里另有：第几近的近邻各混进来几成，一步里有几个近邻混进来，只按"隔多远"排的排序的本事（整批、测试运行）。
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from . import style
from .batch import draw_window
from .main_clump import EXAMPLE_GAP_UM, GROWTH_GAP_EDGES_UM, MAIN_MARK, NEAR_MARK, TRUE_MARK, ranked
from .neighbour_use import classes
from .performance import DARK, DASH, GREEN, GREY, ORANGE, pick
from .planner import BLUE, bar
from .runs import Run, walled_stem_um
from .slope import interval

TONE_EDGES_MHZ = (0.575, 1.475)   # 三段音调的两个分界（0.1–0.55、0.6–1.45、1.5–2.75 MHz）
EXAMPLE_WITHIN_UM = 150.0         # a 图的例子：三个近邻的中心都离主要的团的中心这么近以内
TEST_REMAINDER, SEED_MODULUS = 7, 8  # 测试运行：种子除以 8 余 7（同 configs/model_main_clump.json）
NEAR_RING = dict(NEAR_MARK, ms=11.0)                                          # 近邻（圈比团大，不挡住团）
MIXED_NEAR_RING = dict(NEAR_RING, mew=2.4)                                    # 泡混进来了的近邻
TONE_MARKS = (TRUE_MARK, dict(marker="s", mfc="white", mec=GREEN), dict(marker="D", mfc=GREEN, mec=GREEN))


def labels(data):
    """（样本, 团）：一步以后由主要的团变来的团里有没有原来在这个团里的泡；主要的团自己那一列是假。"""
    mixed = ((data["after_from"] > 0) & data["after_mask"][:, :, None]).any(axis=1)
    mixed[:, 0] = False
    return mixed & data["before_mask"]


def numbers(data, mixed, rng):
    """写进记录的数。"""
    node = data["before_mask"].copy()
    node[:, 0] = False
    seed = np.repeat(data["seed"][:, None], node.shape[1], axis=1)
    band = np.repeat(np.digitize(data["tone_Hz"] / 1e6, TONE_EDGES_MHZ)[:, None], node.shape[1], axis=1)
    gap = data["before_gap_um"]
    share = lambda which: dict(interval(lambda times: float((mixed[which] * times).sum() / times.sum()), seed[which], rng), nodes=int(which.sum()))
    edges = (-np.inf, *GROWTH_GAP_EDGES_UM, np.inf)
    count = mixed.sum(axis=1)
    test = (data["seed"] % SEED_MODULUS == TEST_REMAINDER)[:, None] & node
    out = dict(tone_edges_MHz=list(TONE_EDGES_MHZ), examples=int(len(mixed)), nodes=int(node.sum()), mixed_nodes=int(mixed.sum()), all=share(node),
               by_rank=[share(node & (np.arange(node.shape[1]) == j)) for j in range(1, node.shape[1])],
               examples_by_mixing_neighbours=[int((count == k).sum()) for k in range(node.shape[1])],
               by_gap=[dict(gap_from_um=None if k == 0 else a, gap_to_um=b if np.isfinite(b) else None, all=share(node & (gap >= a) & (gap < b)),
                            by_tone=[share(node & (gap >= a) & (gap < b) & (band == t)) for t in range(len(TONE_EDGES_MHZ) + 1)])
                       for k, (a, b) in enumerate(zip(edges[:-1], edges[1:]))],
               gap_alone=dict(all=ranked(-gap[node], mixed[node], seed[node], rng),
                              test=dict(ranked(-gap[test], mixed[test], seed[test], rng), nodes=int(test.sum()), mixed_nodes=int(mixed[test].sum()))))
    return out


def one_mixing(data, mixed):
    """只有一个近邻混进来、主要的团变成一个团、没有别的团的泡的样本：行号，和三个面积（主要的团、那个近邻、一步以后）。"""
    rows = np.flatnonzero((mixed.sum(axis=1) == 1) & (data["after_mask"].sum(axis=1) == 1) & ~data["merge_with_other"])
    which = mixed[rows].argmax(axis=1)
    return rows, data["before"][rows, 0, 2], data["before"][rows, which, 2], data["after"][rows, 0, 2]


def pipeline(ax):
    """c 图：出口加在哪里。"""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    def box(x, y, text, colour=DARK, width=0.2, height=0.3):
        ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0,rounding_size=0.02", fc="white", ec=colour, lw=1.0 if colour == DARK else 1.4))
        ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=6)

    def arrow(start, end, text=None, colour=DARK, place=(0.0, 0.035)):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=7, lw=0.9, color=colour, shrinkA=0, shrinkB=0))
        if text:
            ax.text((start[0] + end[0]) / 2 + place[0], (start[1] + end[1]) / 2 + place[1], text, ha="center", va="bottom", fontsize=6)

    box(0.0, 0.62, "main clump,\n3 neighbours,\nknobs")
    box(0.27, 0.62, "notes\n(2 message\nrounds)")
    box(0.54, 0.62, "4 slots\nread the notes")
    box(0.81, 0.62, "4 answers", width=0.19)
    box(0.27, 0.08, "mix-in\nconfidence\nper neighbour", colour=ORANGE)
    box(0.54, 0.08, "mix-in\nyes / no\nper neighbour", colour=ORANGE)
    box(0.81, 0.08, "camera", colour=GREEN, width=0.19)
    arrow((0.2, 0.77), (0.27, 0.77))
    arrow((0.47, 0.77), (0.54, 0.77))
    arrow((0.74, 0.77), (0.81, 0.77))
    arrow((0.37, 0.62), (0.37, 0.38), colour=ORANGE)
    arrow((0.47, 0.23), (0.54, 0.23), colour=ORANGE)
    arrow((0.81, 0.23), (0.74, 0.23), colour=GREEN)
    ax.text(0.505, 0.03, "in use", ha="center", va="top", fontsize=6)
    ax.text(0.775, 0.03, "in training", ha="center", va="top", fontsize=6)
    arrow((0.64, 0.38), (0.64, 0.62), colour=ORANGE)


def main(site_json, data_dir, out_dir):
    style.use_arial()
    data_dir = Path(data_dir)
    site = json.loads(Path(site_json).read_text())
    data = dict(np.load(data_dir / "dataset_main_clump.npz"))
    rng = np.random.default_rng(0)
    mixed = labels(data)
    record = numbers(data, mixed, rng)

    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 4.7))
    views = fig.add_gridspec(1, 2, left=0.02, right=0.47, top=0.88, bottom=0.545, wspace=0.06)
    top = fig.add_gridspec(1, 1, left=0.535, right=0.985, top=0.86, bottom=0.565)
    low = fig.add_gridspec(1, 2, left=0.09, right=0.985, top=0.385, bottom=0.12, wspace=0.32)

    # a、b：一条真实样本
    place = data["before"][:, :, :2]
    reach = np.hypot(*(place[:, 1:] - place[:, :1]).transpose(2, 0, 1)).max(axis=1)
    gap = data["before_gap_um"][:, 1]
    fit = np.flatnonzero(data["before_mask"].all(axis=1) & (data["clump"] == 0) & mixed[:, 1] & (mixed.sum(axis=1) == 1) & (data["after_mask"].sum(axis=1) == 1)
                         & ~data["merge_with_other"] & (gap > EXAMPLE_GAP_UM[0]) & (gap < EXAMPLE_GAP_UM[1]) & (reach < EXAMPLE_WITHIN_UM))
    n = int(fit[pick(data["after"][fit, 0, 2] / data["before"][fit, 0, 2], 50)])
    run = Run(data_dir / "runs" / f"run_{data['seed'][n]:06d}")
    stem, step = walled_stem_um(site, run.cfg), int(data["step"][n])
    radius = np.sqrt(data["before"][n, :, 2] / np.pi)
    centre = (place[n].min(axis=0) + place[n].max(axis=0)) / 2
    half = float(np.abs(place[n] - centre).max(axis=1).max() + radius.max() + 18.0)
    ax = fig.add_subplot(views[0])
    draw_window(ax, run, step * run.frames_per_step, stem, {int(i): BLUE for i in data["before_id"][n]}, centre, half, note="start of step")
    for j in range(1, 4):
        ax.plot(*place[n, [0, j]].T, color=BLUE, lw=0.6, ls=DASH, zorder=3)
        ax.plot(*place[n, j], **(MIXED_NEAR_RING if mixed[n, j] else NEAR_RING), zorder=4)
    ax.plot(*place[n, 0], **MAIN_MARK, zorder=5)
    style.letter(ax, "a", dx=0.02, dy=1.02)
    ax = fig.add_subplot(views[1])
    draw_window(ax, run, (step + 1) * run.frames_per_step, stem, {int(i): GREEN for i in data["after_id"][n][data["after_mask"][n]]}, centre, half, note="end of step")
    style.letter(ax, "b", dx=0.02, dy=1.02)
    record["example"] = dict(seed=int(data["seed"][n]), step=step, tone_MHz=float(data["tone_Hz"][n] / 1e6), gap_um=float(gap[n]), candidates=int(len(fit)),
                             area_before_um2=float(data["before"][n, 0, 2]), neighbour_area_um2=float(data["before"][n, 1, 2]), area_after_um2=float(data["after"][n, 0, 2]))

    ax = fig.add_subplot(top[0])
    pipeline(ax)
    style.letter(ax, "c", dx=-0.04, dy=1.06)

    # d：标签随远近、音调怎么变
    bins = len(GROWTH_GAP_EDGES_UM) + 1
    ax = fig.add_subplot(low[0])
    for t, mark in enumerate(TONE_MARKS):
        offset = (t - 1) * 0.16
        ax.plot(np.arange(bins) + offset, [each["by_tone"][t]["value"] for each in record["by_gap"]], color=GREEN, lw=1.0, zorder=2)
        for x, each in enumerate(record["by_gap"]):
            bar(ax, x + offset, each["by_tone"][t], mark, size=3.4)
    ax.set_xlim(-0.6, bins - 0.4)
    ax.set_xticks(range(bins))
    ax.set_xticklabels(classes(GROWTH_GAP_EDGES_UM))
    ax.set_ylim(0, 0.7)
    ax.set_xlabel("Gap between the neighbour and the main clump (µm)")
    ax.set_ylabel("Share of neighbours\nwhose bubbles mix in")
    ax.legend(handles=[Line2D([], [], color=GREEN, lw=1.0, ms=3.6, **mark, label=label)
                       for mark, label in zip(TONE_MARKS, ("camera, tones 0.1–0.55 MHz", "camera, tones 0.6–1.45 MHz", "camera, tones 1.5–2.75 MHz"))],
              loc="upper right", handlelength=2.6)
    style.letter(ax, "d", dx=-0.16)

    # e：混进来以后面积变成多少
    rows, main_area, near_area, after_area = one_mixing(data, mixed)
    alone, summed = after_area / main_area, after_area / (main_area + near_area)
    spread = lambda ratio: dict(median=float(np.median(ratio)), low_quartile=float(np.percentile(ratio, 25)), high_quartile=float(np.percentile(ratio, 75)),
                                log_miss_median=float(np.median(np.abs(np.log(ratio)))))
    quiet = (mixed.sum(axis=1) == 0) & (data["after_mask"].sum(axis=1) == 1) & ~data["merge_with_other"]
    record["one_neighbour_mixes_in"] = dict(examples=int(len(rows)), after_over_main=spread(alone), after_over_main_plus_neighbour=spread(summed),
                                            neighbour_over_main_median=float(np.median(near_area / main_area)),
                                            no_mixing=dict(examples=int(quiet.sum()), after_over_main=spread(data["after"][quiet, 0, 2] / data["before"][quiet, 0, 2])))
    ax = fig.add_subplot(low[1])
    edges = np.geomspace(0.4, 4.0, 41)
    for ratio, colour in ((alone, GREY), (summed, "k")):
        ax.hist(ratio, bins=edges, weights=np.full(len(ratio), 1 / len(ratio)), histtype="step", color=colour, lw=1.0)
    ax.axvline(1.0, color=DARK, lw=0.6, ls=DASH)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 4])
    ax.set_xticklabels(["0.5", "1", "2", "4"])
    ax.set_xticks([], minor=True)
    ax.set_ylim(0, 0.17)
    ax.set_xlabel("Area after the step ÷ area before")
    ax.set_ylabel("Share of main clumps\nthat took in one neighbour")
    ax.legend(handles=[Line2D([], [], color=GREY, lw=1.0, label="before = main clump"), Line2D([], [], color="k", lw=1.0, label="before = main clump + that neighbour")],
              loc="upper right", handlelength=2.0)
    style.letter(ax, "e", dx=-0.16)

    fig.legend(handles=[Line2D([], [], **MAIN_MARK, label="main clump"), Line2D([], [], **NEAR_RING, label="neighbour"),
                        Line2D([], [], **MIXED_NEAR_RING, label="neighbour whose bubbles mix in"),
                        Line2D([], [], color=GREEN, lw=1.0, label="what the main clump became")],
               loc="upper left", bbox_to_anchor=(0.02, 0.995), ncol=4, handlelength=2.0, columnspacing=1.4, markerscale=0.6)
    style.save(fig, out_dir, "fig_mix_in")
    plt.close(fig)
    Path(out_dir, "MIX_IN.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
