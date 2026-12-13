""""只看主要的团、图网络改成一个中心节点"这个想法的几项依据。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境；不需要 PyTorch）：
    python -m worldmodel.figures.centre SITE_JSON DATA_DIR TEST_DIR PLANNER_JSON OUT_DIR MODEL_DIR [MODEL_DIR …]
TEST_DIR 是规划程序第一次测试的文件夹（PLANS.npz、JUDGED.npz）；PLANNER_JSON 是 figures.planner 写的 PLANNER_TEST.json；
每个 MODEL_DIR 是同一种训练办法的一次训练，里面要有 worldmodel.model.check 写的 PREDICTIONS.npz 和
worldmodel.model.neighbours 写的 NEIGHBOURS.npz。
写出 OUT_DIR/fig_centre_node（PNG + PDF）和 CENTRE_NODE.json（图上的数）。

绿 = 仿真器里真实发生的，橙 = 模型，蓝 = 规划程序的旋钮在仿真器里的结果，黑菱形 = 随便抽的一组旋钮。
误差线：把运行整条有放回重抽得到的 95 % 范围。

fig_centre_node：
    a  一个真实的案例（PLANNER_JSON 的 table_case）这一步开始时的相机画面，交给模型的 4 个团两两连线：现在的图网络
    b  同一张画面，只有主要的团和另外三个团连线：有一个中心节点的图网络
    c  模型说的挪动方向对了几成：邻居是真的（实心），和把另外三个团换成别的样本里的团（空心）；
       同样那些团、同样的旋钮，每次训练一对点
    d  同一步里两个团真实的挪动方向像不像（夹角余弦的平均；1 = 总是同一个方向，0 = 各走各的），按音调分三段；
       只是挪动、都挪了超过 MOVED_UM 的两个团
    e  规划程序第一次测试：主要的团、主要的团之外的团，比"猜它不动"更接近目标的占几成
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
from .performance import DARK, DASH, GREEN, GREY, ORANGE
from .planner import BLUE, bar
from .runs import Run, draw_view, walled_stem_um
from .slope import MOVED_UM, interval

BANDS_MHZ = ((0.1, 0.3), (0.35, 0.95), (1.0, 2.75))  # 和 worldmodel.model.check 的三段相同
MAIN_MARK = dict(marker="s", ls="none", ms=8.0, mfc="none", mec=BLUE, mew=1.5)   # a、b 图里主要的团
OTHER_MARK = dict(marker="o", ls="none", ms=8.0, mfc="none", mec=BLUE, mew=0.9)  # a、b 图里交给模型的另外几个团


def swapped_neighbours(raw, model_dir, rng):
    """一次训练：只是挪动、真实挪动超过 MOVED_UM 的团上，模型说的方向对了几成（邻居是真的 own、换掉了的 swapped、两者之差）。"""
    pred, swaps = np.load(model_dir / "PREDICTIONS.npz"), np.load(model_dir / "NEIGHBOURS.npz")
    rows = pred["rows"]
    truth = {(int(rows[n]), int(c)): move for n, c, move in zip(pred["move_sample"], pred["move_parent"], pred["move_true"])}
    known = np.array([(int(r), int(c)) in truth for r, c in zip(swaps["row"], swaps["clump"])])
    row, clump = swaps["row"][known], swaps["clump"][known]
    true = np.array([truth[(int(r), int(c))] for r, c in zip(row, clump)])
    far, origin = np.hypot(*true.T), raw["before"][row, clump, :2]
    clear = far > MOVED_UM
    cosine, error = {}, {}
    for name, key in (("own", "place_um"), ("swapped", "swapped_place_um")):
        said = swaps[key][known] - origin
        cosine[name] = ((said * true).sum(axis=1) / (np.hypot(*said.T) * far + 1e-12))[clear]
        error[name] = np.hypot(*(said - true).T)
    seed = raw["seed"][row][clear]
    mean = lambda values: (lambda times: float((values * times).sum() / times.sum()))
    return dict(swaps=int(clear.sum()), own=interval(mean(cosine["own"]), seed, rng), swapped=interval(mean(cosine["swapped"]), seed, rng),
                swapped_minus_own=interval(mean(cosine["swapped"] - cosine["own"]), seed, rng),
                error_um=dict(own=float(np.median(error["own"])), swapped=float(np.median(error["swapped"]))),
                answer_change_um=float(np.median(swaps["change_um"])))


def moving_together(raw, rng):
    """同一步里两个团真实的挪动方向的夹角余弦，按音调分段：平均、同在一边（余弦 > 0）的占几成。用整批样本。"""
    quiet = ~(raw["split"] | raw["merge"] | raw["merge_with_other"])
    row, slot = np.nonzero(raw["after_mask"] & quiet[:, None])
    parent = raw["after_from"][row, slot].argmax(axis=1)
    move = np.full(raw["before"].shape[:2] + (2,), np.nan)
    move[row, parent] = raw["after"][row, slot, :2] - raw["before"][row, parent, :2]
    far = np.hypot(move[..., 0], move[..., 1])
    first, second = np.triu_indices(move.shape[1], 1)
    both = (far[:, first] > MOVED_UM) & (far[:, second] > MOVED_UM)  # nan 比不过，自动不算
    sample, pair = np.nonzero(both)
    a, b = move[sample, first[pair]], move[sample, second[pair]]
    cosine = (a * b).sum(axis=1) / (far[sample, first[pair]] * far[sample, second[pair]])
    tone_MHz, seed = raw["tone_Hz"][sample] / 1e6, raw["seed"][sample]
    out = []
    for low, high in BANDS_MHZ:
        mine = (tone_MHz > low - 0.01) & (tone_MHz < high + 0.01)
        out.append(dict(tone_from_MHz=low, tone_to_MHz=high, pairs=int(mine.sum()),
                        cosine=interval(lambda times: float((cosine[mine] * times).sum() / times.sum()), seed[mine], rng),
                        same_side=interval(lambda times: float(((cosine[mine] > 0) * times).sum() / times.sum()), seed[mine], rng)))
    return out


def main(site_json, data_dir, test_dir, planner_json, out_dir, *model_dirs):
    style.use_arial()
    data_dir, test_dir = Path(data_dir), Path(test_dir)
    site, planner = json.loads(Path(site_json).read_text()), json.loads(Path(planner_json).read_text())
    raw = np.load(data_dir / "dataset.npz")
    plans, judged = np.load(test_dir / "PLANS.npz"), np.load(test_dir / "JUDGED.npz")
    rng = np.random.default_rng(0)
    out = {}

    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 4.5))
    top = fig.add_gridspec(1, 2, left=0.065, right=0.985, top=0.915, bottom=0.545, wspace=0.14)
    low = fig.add_gridspec(1, 3, left=0.085, right=0.985, top=0.4, bottom=0.115, wspace=0.5)

    # a、b：同一张真实画面上的两种连线
    k = planner["table_case"]["case"]
    run = Run(data_dir / "runs" / f"run_{plans['seed'][k]:06d}")
    step, s = int(plans["step"][k]), run.samples
    centre = int(s["after_from"][step, int(judged["main"][k])].argmax())
    given = np.flatnonzero(s["before_mask"][step])
    place = s["before"][step, :, :2]
    wirings = ([(a, b) for i, a in enumerate(given) for b in given[i + 1:]], [(centre, b) for b in given if b != centre])
    for column, (name, links) in enumerate(zip("ab", wirings)):
        ax = fig.add_subplot(top[column])
        draw_view(ax, run, step * run.frames_per_step, walled_stem_um(site, run.cfg), {int(s["before_id"][step, c]): BLUE for c in given})
        for a, b in links:
            ax.plot(*place[[a, b]].T, color=DARK, lw=0.7, zorder=3)
        others = [c for c in given if c != centre]
        ax.plot(*place[others].T, **OTHER_MARK, zorder=4)   # 空心的记号套在团外面，团本身还看得见
        ax.plot(*place[centre], **MAIN_MARK, zorder=5)
        ax.set_xlabel("Along the stem (µm)")
        if column == 0:
            ax.set_ylabel("Across the stem (µm)")
        else:
            ax.set_yticklabels([])
        style.letter(ax, name, dx=-0.03 if column else -0.09, dy=1.0)
    out["view"] = dict(case=int(k), seed=int(plans["seed"][k]), step=step + 1, links_now=len(wirings[0]), links_with_centre=len(wirings[1]))

    # c：邻居是真的、换掉了的，模型说的方向对了几成
    ax = fig.add_subplot(low[0])
    out["neighbours"] = []
    for n, model_dir in enumerate(model_dirs):
        part = swapped_neighbours(raw, Path(model_dir), rng)
        offset = (n - (len(model_dirs) - 1) / 2) * 0.16
        bar(ax, 0 + offset, part["own"], dict(marker="o", mfc=ORANGE, mec=ORANGE))
        bar(ax, 1 + offset, part["swapped"], dict(marker="o", mfc="white", mec=ORANGE))
        out["neighbours"].append(dict(model_dir=str(model_dir), **part))
    ax.axhline(0.0, color=GREY, lw=0.8, ls=DASH)
    ax.set_ylim(-0.05, 1.0)
    ax.set_xlim(-0.6, 1.6)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["own\nneighbours", "neighbours\nswapped"])
    ax.set_ylabel("Model's direction score")
    style.letter(ax, "c", dx=-0.22)

    # d：同一步里两个团是不是一起走
    ax = fig.add_subplot(low[1])
    out["moving_together"] = moving_together(raw, rng)
    for x, part in enumerate(out["moving_together"]):
        bar(ax, x, part["cosine"], dict(marker="o", mfc=GREEN, mec=GREEN))
    ax.axhline(0.0, color=GREY, lw=0.8, ls=DASH)
    ax.set_ylim(-0.1, 1.0)
    ax.set_xlim(-0.6, len(BANDS_MHZ) - 0.4)
    ax.set_xticks(range(len(BANDS_MHZ)))
    ax.set_xticklabels([f"{a:g}–{b:g}" for a, b in BANDS_MHZ])
    ax.set_xlabel("Tone (MHz)")
    ax.set_ylabel("Two clumps in one step:\ncosine between their moves")
    style.letter(ax, "d", dx=-0.3)

    # e：规划程序第一次测试里主要的团和其余的团
    ax = fig.add_subplot(low[2])
    out["planner_test"] = {}
    for name, mark, offset in (("random", dict(marker="D", mfc="k", mec="k"), -0.1), ("planner", dict(marker="o", mfc=BLUE, mec=BLUE), 0.1)):
        group = planner["groups"][name]
        parts = dict(main_clump=group["closer_than_no_change_main_clump"], other_clumps=group["other_clumps"]["closer_than_no_change"])
        for x, part in enumerate(parts.values()):
            bar(ax, x + offset, part, mark, size=3.4 if name == "random" else 4.0)
        out["planner_test"][name] = parts
    ax.axhline(0.5, color=GREY, lw=0.8, ls=DASH)
    ax.set_ylim(0, 1.0)
    ax.set_xlim(-0.6, 1.6)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["main\nclump", "other\nclumps"])
    ax.set_ylabel("Share closer to the goal\nthan no change")
    ax.legend(handles=[Line2D([], [], marker="o", ls="none", ms=4.0, mfc=BLUE, mec=BLUE, label="planner's knobs"),
                       Line2D([], [], marker="D", ls="none", ms=3.4, mfc="k", mec="k", label="random knobs")],
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, handletextpad=0.3, columnspacing=1.0, borderaxespad=0.2)
    style.letter(ax, "e", dx=-0.3)

    fig.legend(handles=[Line2D([], [], **MAIN_MARK, label="main clump"), Line2D([], [], **OTHER_MARK, label="other clumps given to the model"),
                        Line2D([], [], color=DARK, lw=0.7, label="link in the graph network"),
                        Line2D([], [], color=style.OTHER_COLOUR, lw=0.5, label="clumps not given"), Line2D([], [], color="k", lw=0.5, label="channel wall")],
               loc="upper center", bbox_to_anchor=(0.525, 0.995), ncol=5, handlelength=1.6, columnspacing=1.4, borderaxespad=0.2)
    fig.legend(handles=[Line2D([], [], marker="o", ls="none", ms=4.0, mfc=ORANGE, mec=ORANGE, label="model, own neighbours"),
                        Line2D([], [], marker="o", ls="none", ms=4.0, mfc="white", mec=ORANGE, label="model, neighbours swapped")],
               loc="lower left", bbox_to_anchor=(0.085, 0.4), ncol=1, handletextpad=0.3, borderaxespad=0.2)
    style.save(fig, out_dir, "fig_centre_node")
    plt.close(fig)
    (Path(out_dir) / "CENTRE_NODE.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
