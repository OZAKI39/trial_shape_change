"""交给模型的四个团离得多远；离得远近和模型答得好坏、规划程序的结果有没有关系；模型在多大的挪动上分得清。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境；不需要 PyTorch）：
    python -m worldmodel.figures.spacing SITE_JSON DATA_DIR MODEL_DIR TEST_DIR OUT_DIR
MODEL_DIR 里要有 worldmodel.model.check 写的 PREDICTIONS.npz 和 worldmodel.model.neighbours 写的 NEIGHBOURS.npz；
TEST_DIR 是规划程序第一次测试的文件夹（PLANS.npz、JUDGED.npz）。
写出 OUT_DIR/fig_clump_spacing（PNG + PDF）和 CLUMP_SPACING.json（图上的数）。

"最近的邻居" = 交给模型的 4 个团里离这个团最近的另一个，量中心到中心；4 个之外的小团不算。
橙 = 模型，蓝 = 规划程序的旋钮在仿真器里的结果，灰虚线 = 瞎猜的水平。误差线：把测试运行整条有放回重抽得到的 95 % 范围。

fig_clump_spacing：
    a  一张真实的相机画面：4 个团都在的测试样本里，"4 个团各自到最近邻居的距离的平均"排在正中间的那一条，这一步开始时的画面。
       蓝色轮廓 = 交给模型的 4 个团，灰色轮廓 = 其余的小团。
    b  测试样本里每个团到最近邻居的距离，折成它自己的长的几倍；竖线 = 中位数
    c  只是挪动的团按到最近邻居的距离从近到远分三组，每组里模型说的挪动方向对了几成（1 = 全对，0 = 瞎猜）
    d  模型说一个团一步挪多远（实线），和把另外三个团换成别的样本里的团以后模型给这个团的答案变了多少（虚线）：
       不超过横轴这么多微米的占几成
    e  规划程序第一次测试的案例按"4 个团各自到最近邻居的距离的平均"从近到远分三组，
       每组里规划程序的旋钮所有的团一起比"猜它不动"更接近目标的案例占几成
    f  只是挪动的团按真实挪了多远分五档，每档里模型答的位置比"猜它不动"更接近真实位置的团占几成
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
from .performance import DARK, DASH, GREY, ORANGE, pick
from .planner import BLUE
from .runs import Run, draw_view, walled_stem_um
from .slope import MOVED_UM, interval

MOVE_EDGES_UM = (2.0, 5.0, 10.0, 30.0)  # f 图：真实挪动分五档的四个分界


def nearest(before, mask):
    """每条样本里每个团到最近的另一个团的中心距离（样本 × 团，微米）；没有这个团、或只有它一个时是 nan。"""
    apart = np.hypot(before[:, :, None, 0] - before[:, None, :, 0], before[:, :, None, 1] - before[:, None, :, 1])
    apart[~(mask[:, :, None] & mask[:, None, :]) | np.eye(mask.shape[1], dtype=bool)] = np.inf
    out = apart.min(axis=2)
    out[~np.isfinite(out)] = np.nan
    return out


def thirds(values):
    """把 values 从小到大分成个数相同的三组：每个值属于第几组（0、1、2），和三组各自的范围。"""
    edges = np.percentile(values, [0, 100 / 3, 200 / 3, 100])
    group = np.clip(np.searchsorted(edges, values, side="right") - 1, 0, 2)
    return group, [(float(low), float(high)) for low, high in zip(edges[:-1], edges[1:])]


def dot(ax, x, part, colour):
    ax.errorbar(x, part["value"], yerr=[[part["value"] - part["low"]], [part["high"] - part["value"]]], fmt="none", ecolor=DARK, elinewidth=0.6,
                capsize=1.5, capthick=0.6, zorder=3)
    ax.plot(x, part["value"], "o", ms=4.0, color=colour, mec=colour, zorder=4, clip_on=False)


def main(site_json, data_dir, model_dir, test_dir, out_dir):
    style.use_arial()
    data_dir, model_dir, test_dir = Path(data_dir), Path(model_dir), Path(test_dir)
    site = json.loads(Path(site_json).read_text())
    raw, pred, swaps = np.load(data_dir / "dataset.npz"), np.load(model_dir / "PREDICTIONS.npz"), np.load(model_dir / "NEIGHBOURS.npz")
    plans, judged = np.load(test_dir / "PLANS.npz"), np.load(test_dir / "JUDGED.npz")
    rng = np.random.default_rng(0)
    rows = pred["rows"]
    before, mask, seed = raw["before"][rows], raw["before_mask"][rows], raw["seed"][rows]
    near = nearest(before, mask)
    there = np.isfinite(near)
    lengths = (near / before[:, :, 3])[there]
    out = dict(test_samples=int(len(rows)), clumps=int(there.sum()),
               nearest_um={str(q): float(np.percentile(near[there], q)) for q in (5, 25, 50, 75, 95)},
               nearest_in_own_lengths={str(q): float(np.percentile(lengths, q)) for q in (5, 25, 50, 75, 95)},
               clump_length_um=float(np.median(before[:, :, 3][there])), nearer_than_3_lengths=float((lengths < 3).mean()))

    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 5.3))
    top = fig.add_gridspec(1, 2, left=0.065, right=0.985, top=0.955, bottom=0.555, wspace=0.2, width_ratios=[2.25, 1.0])
    low = fig.add_gridspec(1, 4, left=0.065, right=0.985, top=0.4, bottom=0.115, wspace=0.52)

    # a：一张真实的画面
    full = np.flatnonzero(mask.all(axis=1))
    n = int(full[pick(near[full].mean(axis=1), 50)])
    run = Run(data_dir / "runs" / f"run_{seed[n]:06d}")
    step = int(raw["step"][rows[n]])
    ax = fig.add_subplot(top[0])
    draw_view(ax, run, step * run.frames_per_step, walled_stem_um(site, run.cfg), {int(i): BLUE for i in run.samples["before_id"][step]})
    for line in ax.lines:
        if line.get_color() == BLUE:
            line.set_linewidth(1.1)
    ax.set_xlabel("Along the stem (µm)")
    ax.set_ylabel("Across the stem (µm)")
    ax.legend(handles=[Line2D([], [], color=BLUE, lw=1.1, label="the four clumps given to the model"),
                       Line2D([], [], color=style.OTHER_COLOUR, lw=0.5, label="other clumps"), Line2D([], [], color="k", lw=0.5, label="channel wall")],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.8, columnspacing=1.4, borderaxespad=0.2)
    style.letter(ax, "a", dx=-0.07, dy=1.0)
    out["view"] = dict(seed=int(seed[n]), step=step + 1, nearest_um=[float(v) for v in near[n]], objects_in_view=int(raw["objects_in_view"][rows[n]]))

    # b：到最近邻居的距离是自己的长的几倍
    ax = fig.add_subplot(top[1])
    ax.hist(np.minimum(lengths, 40.0), bins=np.arange(0, 41, 2), color="#B8B8B8", edgecolor="white", linewidth=0.4)
    ax.axvline(np.median(lengths), color=DARK, lw=0.8)
    ax.set_xlim(0, 40)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_xticklabels(["0", "10", "20", "30", "≥40"])
    ax.set_xlabel("Distance to the nearest given clump\n(own lengths)")
    ax.set_ylabel("Clumps")
    ax.legend(handles=[Line2D([], [], color=DARK, lw=0.8, label="median")], loc="upper right")
    style.letter(ax, "b", dx=-0.2, dy=1.0)

    # c：离得近的、远的，模型说的方向对了几成
    sample, parent, true, said = pred["move_sample"], pred["move_parent"], pred["move_true"], pred["move_model"]
    far, error = np.hypot(*true.T), np.hypot(*(said - true).T)
    cosine = (said * true).sum(axis=1) / (np.hypot(*said.T) * far + 1e-12)
    own = near[sample, parent]
    paired = np.isfinite(own)
    group, ranges = thirds(own[paired])
    ax = fig.add_subplot(low[0])
    out["model_by_spacing"] = []
    for k, (a, b) in enumerate(ranges):
        mine = np.flatnonzero(paired)[group == k]
        moved = mine[far[mine] > MOVED_UM]
        part = interval(lambda times: float((cosine[moved] * times).sum() / times.sum()), seed[sample[moved]], rng)
        dot(ax, k, part, ORANGE)
        out["model_by_spacing"].append(dict(nearest_from_um=a, nearest_to_um=b, clumps=int(len(mine)), direction=part,
                                            model_error_um=float(np.median(error[mine])), no_change_error_um=float(np.median(far[mine]))))
    ax.axhline(0.0, color=GREY, lw=0.8, ls=DASH)
    ax.set_ylim(-0.05, 1.0)
    ax.set_xlim(-0.6, 2.6)
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{a:.0f}–\n{b:.0f}" for a, b in ranges])
    ax.set_xlabel("Distance to the nearest\ngiven clump (µm)")
    ax.set_ylabel("Model's direction score")
    style.letter(ax, "c", dx=-0.3)

    # d：换掉另外三个团，答案变多少
    ax = fig.add_subplot(low[1])
    for values, dashes, label in ((swaps["stated_move_um"], "-", "model's stated move"), (swaps["change_um"], DASH, "change when the other\nthree clumps are swapped")):
        ordered = np.sort(values)
        ax.plot(ordered, np.arange(1, len(ordered) + 1) / len(ordered), color=ORANGE, lw=1.0, ls=dashes, label=label)
    ax.set_xscale("log")
    ax.set_xlim(0.03, 100)
    ax.set_ylim(0, 1.02)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value, _: f"{value:g}"))
    ax.set_xlabel("Micrometres")
    ax.set_ylabel("Share of answers below")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=2.2, borderaxespad=0.2)
    style.letter(ax, "d", dx=-0.3)
    out["neighbour_swap"] = dict(swaps=int(len(swaps["change_um"])),
                                 stated_move_um={str(q): float(np.percentile(swaps["stated_move_um"], q)) for q in (25, 50, 75)},
                                 change_um={str(q): float(np.percentile(swaps["change_um"], q)) for q in (25, 50, 75, 90)},
                                 change_below_1_um=float((swaps["change_um"] < 1.0).mean()))

    # e：规划程序的结果和离得远近
    case_rows, case_seed = plans["row"], plans["seed"]
    spread = np.nanmean(nearest(raw["before"][case_rows], raw["before_mask"][case_rows]), axis=1)
    counted = np.isfinite(judged["planner_score"])
    closer = judged["planner_score"] < judged["still_score"]
    group, ranges = thirds(spread[counted])
    ax = fig.add_subplot(low[2])
    out["planner_by_spacing"] = []
    for k, (a, b) in enumerate(ranges):
        mine = np.flatnonzero(counted)[group == k]
        part = interval(lambda times: float((closer[mine] * times).sum() / times.sum()), case_seed[mine], rng)
        dot(ax, k, part, BLUE)
        out["planner_by_spacing"].append(dict(mean_nearest_from_um=a, mean_nearest_to_um=b, cases=int(len(mine)), all_clumps_closer_than_no_change=part))
    ax.axhline(0.5, color=GREY, lw=0.8, ls=DASH)
    ax.set_ylim(0, 1.0)
    ax.set_xlim(-0.6, 2.6)
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{a:.0f}–\n{b:.0f}" for a, b in ranges])
    ax.set_xlabel("Mean distance to the nearest\ngiven clump (µm)")
    ax.set_ylabel("Planner: share of cases closer\nto the goal than no change")
    style.letter(ax, "e", dx=-0.3)

    # f：挪得小的、挪得大的，模型分不分得清
    ax = fig.add_subplot(low[3])
    out["model_by_move_size"] = []
    edges = (0.0, *MOVE_EDGES_UM, np.inf)
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        mine = np.flatnonzero((far >= a) & (far < b))
        part = interval(lambda times: float(((error < far)[mine] * times).sum() / times.sum()), seed[sample[mine]], rng)
        dot(ax, k, part, ORANGE)
        out["model_by_move_size"].append(dict(true_move_from_um=a, true_move_to_um=b if np.isfinite(b) else None, clumps=int(len(mine)),
                                              share_of_clumps=float(len(mine) / len(far)), model_closer_than_no_change=part,
                                              model_error_um=float(np.median(error[mine])), no_change_error_um=float(np.median(far[mine]))))
    ax.axhline(0.5, color=GREY, lw=0.8, ls=DASH)
    ax.set_ylim(0, 1.0)
    ax.set_xlim(-0.6, len(edges) - 1.4)
    ax.set_xticks(range(len(edges) - 1))
    ax.set_xticklabels([f"<{MOVE_EDGES_UM[0]:g}"] + [f"{a:g}–{b:g}" for a, b in zip(MOVE_EDGES_UM[:-1], MOVE_EDGES_UM[1:])] + [f">{MOVE_EDGES_UM[-1]:g}"], rotation=40, ha="right",
                       rotation_mode="anchor")
    ax.set_xlabel("True move of the clump (µm)")
    ax.set_ylabel("Model: share of clumps closer\nto the truth than no change")
    style.letter(ax, "f", dx=-0.3)

    style.save(fig, out_dir, "fig_clump_spacing")
    plt.close(fig)
    (Path(out_dir) / "CLUMP_SPACING.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:6])
