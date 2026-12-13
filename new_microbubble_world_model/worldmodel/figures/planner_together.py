"""同一种模型的几次训练一起给已经算过仿真的几组旋钮打分，挑得会不会更好（不再算仿真的核对）。

用法（在本工程根目录，用仿真器的环境；不需要 PyTorch）：
    python -m worldmodel.figures.planner_together FIRST_DIR TEST_DIR OUT_DIR "名字=TOGETHER_NPZ" ["名字=TOGETHER_NPZ" …]
FIRST_DIR、TEST_DIR 同 worldmodel.figures.planner_main_clump；TOGETHER_NPZ 是 worldmodel.planner.together 写的（一种模型的几次训练一个），
"名字"是这种模型在图上的叫法。写出 OUT_DIR/fig_planner_together（PNG + PDF）和 PLANNER_TOGETHER.json。

每个案例有几组已经交给仿真器算过的旋钮。这里只是换一种挑法在这几组里重新挑一组，再看挑出的那一组仿真器算出来怎样
（只看主要的团，同 planner_main_clump）。挑法：
    一次训练     这次训练打分最好的一组
    mean         几次训练的分取平均，平均最好的一组（几个模型一起打分的通常做法）
    worst        每一组取几次训练里最差的那个分，再挑最好的一组
    hindsight    仿真器算出来真正最近的一组（事先做不到；在这几组里挑能到的上限）
挑出的那一组没算完或起点对不上时，这个案例不算数（hindsight 只在算数的几组里挑）。
在哪几组里挑（PLANNER_TOGETHER.json 的 pools）：
    picks                         几次训练的规划程序各自挑的那一组
    picks_random_first            再加随便抽的一组、第一次测试的规划程序挑的一组
    picks_random_first_original   再加这条样本原来的旋钮
误差线：把测试运行整条有放回重抽 BOOTSTRAPS 次得到的 2.5 %–97.5 % 范围。

fig_planner_together（横轴的 1、2、3 是三次训练）：
    a  每次训练的规划程序挑的那一组旋钮离目标多远（规划程序打分用的那个分，中位数）：挑它的那次训练认为的（橙实心）、
       另外几次训练认为的（橙空心）、仿真器算出来的（蓝）
    b  在几次训练各自挑的几组里重新挑一组（pools 的 picks），主要的团比"猜它不动"更接近目标的案例占几成：
       蓝空心 = 按一次训练的分挑，蓝实心 = 按几次训练的平均分挑，绿 = 仿真器算出来真正最近的一组
    c  同 b 的几种挑法，主要的团算完以后还差多少 ÷ 要挪多少（中位数；1 = 和不动一样）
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
from .performance import DASH, GREEN, GREY, ORANGE
from .planner import BLUE, bar, middle, share
from .planner_main_clump import per_case
from .slope import interval

FIRST_GROUPS = {"random": "random", "first model": "planner", "original": "replay"}  # 这几组旋钮在第一次测试的 JUDGED.npz 里的组名
POOLS = (("picks", ()), ("picks_random_first", ("random", "first model")), ("picks_random_first_original", ("random", "first model", "original")))
OWN, OTHERS, SIMULATOR = dict(marker="o", color=ORANGE, mfc=ORANGE), dict(marker="o", color=ORANGE, mfc="white"), dict(marker="o", color=BLUE, mfc=BLUE)
SINGLE, MEAN, HINDSIGHT = dict(marker="o", color=BLUE, mfc="white"), dict(marker="o", color=BLUE, mfc=BLUE), dict(marker="o", color=GREEN, mfc=GREEN)


def picked(sim, pick, still, seed, rng):
    """每个案例各取 pick 指的那一组旋钮，仿真器算出来的结果数成几个数。sim：组 × 案例的 counted、ratio、score。"""
    cases = np.arange(len(pick))
    counted, ratio, score = sim["counted"][pick, cases], sim["ratio"][pick, cases], sim["score"][pick, cases]
    return dict(closer_than_no_change=share(ratio < 1.0, counted & still["counted"], seed, rng),
                distance_left_over_needed=middle(np.where(counted, ratio, np.nan), seed, rng), score=middle(score, seed, rng),
                picks={name: int((pick == n).sum()) for n, name in enumerate(sim["sets"]) if (pick == n).any()})


def numbers(first, test_dir, together, seed, rng):
    """一种模型的几次训练：a 图的数，和每一种"在哪几组里挑" × 每一种挑法的结果。"""
    names, sets, believed = [str(name) for name in together["models"]], [str(name) for name in together["sets"]], together["believed"]
    still = per_case(first, "still")
    per = [per_case(first, FIRST_GROUPS[name]) if name in FIRST_GROUPS else per_case(np.load(test_dir / name / "JUDGED.npz"), "planner") for name in sets]
    sim = dict(sets=sets, **{key: np.stack([one[key] for one in per]) for key in ("counted", "ratio", "score")})
    cases = np.arange(believed.shape[2])
    own = []
    for m, name in enumerate(names):  # 这次训练的规划程序挑的那一组：自己认为的、另外几次训练认为的、仿真器算出来的
        mine = sets.index(name)
        thought = lambda who: middle(np.where(sim["counted"][mine], believed[who, mine], np.nan), seed, rng)
        own.append(dict(model=name, believed_by_itself=thought(m), believed_by_the_others=[thought(o) for o in range(len(names)) if o != m],
                        simulator=middle(sim["score"][mine], seed, rng)))
    pools = {}
    for pool, extra in POOLS:
        allowed = np.array([sets.index(name) for name in names + list(extra)])
        chosen = lambda scores: allowed[scores[allowed].argmin(axis=0)]  # 每个案例在这几组里挑 scores 最小的一组
        picks = {name: chosen(believed[m]) for m, name in enumerate(names)}
        picks.update(mean=chosen(believed.mean(axis=0)), worst=chosen(believed.max(axis=0)),
                     hindsight=chosen(np.where(sim["counted"], sim["ratio"], np.inf)))
        out = {how: picked(sim, pick, still, seed, rng) for how, pick in picks.items()}
        closer = {how: (sim["ratio"][pick, cases] < 1.0, sim["counted"][pick, cases] & still["counted"]) for how, pick in picks.items()}
        part = lambda how, times: (closer[how][0] * closer[how][1] * times).sum() / (closer[how][1] * times).sum()
        for how in ("mean", "worst"):  # 几次训练一起挑，减去一次训练挑的（几次各算一遍取平均）；重抽时两边用同样的运行
            out[how]["closer_than_no_change_minus_single_trainings"] = interval(
                lambda times: float(part(how, times) - np.mean([part(name, times) for name in names])), seed, rng)
        pools[pool] = out
    return dict(models=names, knob_sets=sets, own_pick=own, pools=pools)


def figure(out, out_dir):
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(style.PAGE_WIDTH_IN, 2.7), gridspec_kw=dict(left=0.075, right=0.99, top=0.80, bottom=0.25, wspace=0.40))
    kinds = list(out["kinds"].items())
    kind_label = lambda ax, x, label: ax.text(x, -0.15, label, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7)
    ticks, labels = [], []
    for k, (label, kind) in enumerate(kinds):
        for m, one in enumerate(kind["own_pick"]):
            x = 4.0 * k + m
            bar(ax_a, x - 0.27, one["believed_by_itself"], OWN, size=3.5)
            for side, other in zip((-0.09, 0.09), one["believed_by_the_others"]):
                bar(ax_a, x + side, other, OTHERS, size=3.5)
            bar(ax_a, x + 0.27, one["simulator"], SIMULATOR, size=3.5)
            ticks.append(x)
            labels.append(str(m + 1))
        kind_label(ax_a, 4.0 * k + (len(kind["own_pick"]) - 1) / 2, label)
    ax_a.set_xticks(ticks, labels)
    ax_a.set_xlim(-0.7, ticks[-1] + 0.7)
    ax_a.set_ylim(0.0, None)
    ax_a.set_xlabel("Training whose planner picked the knobs", labelpad=17)
    ax_a.set_ylabel("Main clump's distance from goal\nwith the picked knobs (score)")
    ax_a.legend(handles=[Line2D([], [], ls="none", ms=3.5, mew=0.9, label=label, **mark) for label, mark in
                         (("believed by the training that picked", OWN), ("believed by the other trainings", OTHERS), ("simulator", SIMULATOR))],
                loc="lower left", bbox_to_anchor=(-0.02, 1.0), handletextpad=0.2, borderaxespad=0.0, labelspacing=0.25)
    for ax, key in ((ax_b, "closer_than_no_change"), (ax_c, "distance_left_over_needed")):
        ticks, labels = [], []
        scale = 100.0 if key == "closer_than_no_change" else 1.0
        for k, (label, kind) in enumerate(kinds):
            pool = kind["pools"]["picks"]
            for n, (how, mark, tick) in enumerate([(name, SINGLE, str(m + 1)) for m, name in enumerate(kind["models"])] + [("mean", MEAN, "all"), ("hindsight", HINDSIGHT, "best")]):
                x = (len(kind["models"]) + 3.0) * k + n
                bar(ax, x, {name: scale * pool[how][key][name] for name in ("value", "low", "high")}, mark)
                ticks.append(x)
                labels.append(tick)
            kind_label(ax, (len(kind["models"]) + 3.0) * k + (len(kind["models"]) + 1) / 2, label)
        ax.set_xticks(ticks, labels)
        ax.set_xlim(-0.7, ticks[-1] + 0.7)
        ax.set_xlabel("Whose score chose among the three picks", labelpad=17)
    ax_b.set_ylim(40, 100)
    ax_b.set_ylabel("Cases with the main clump closer\nto the goal than no change (%)")
    ax_c.axhline(1.0, color=GREY, lw=0.8, ls=DASH)
    ax_c.set_ylim(0.0, 1.1)
    ax_c.set_ylabel("Distance left ÷ needed move\n(median)")
    ax_b.legend(handles=[Line2D([], [], ls="none", ms=4, mew=0.9, label=label, **mark) for label, mark in
                         (("one training's score", SINGLE), ("mean score of the three trainings", MEAN), ("closest in the simulator (hindsight)", HINDSIGHT))],
                loc="lower left", bbox_to_anchor=(-0.02, 1.0), handletextpad=0.2, borderaxespad=0.0, labelspacing=0.25)
    ax_c.legend(handles=[Line2D([], [], color=GREY, lw=0.8, ls=DASH, label="no change")], loc="lower left", bbox_to_anchor=(-0.02, 1.0), borderaxespad=0.0)
    for ax, name in zip((ax_a, ax_b, ax_c), "abc"):
        style.letter(ax, name, dx=-0.16, dy=1.22)
    style.save(fig, out_dir, "fig_planner_together")
    plt.close(fig)


def main(first_dir, test_dir, out_dir, *kinds):
    first_dir, test_dir, out_dir = Path(first_dir), Path(test_dir), Path(out_dir)
    style.use_arial()
    seed, first = np.load(first_dir / "PLANS.npz")["seed"], np.load(test_dir / "first_test" / "JUDGED.npz")
    rng = np.random.default_rng(0)
    out = dict(cases=int(len(seed)), runs=int(len(np.unique(seed))),
               kinds={label: numbers(first, test_dir, np.load(path), seed, rng) for label, path in (kind.split("=", 1) for kind in kinds)})
    figure(out, out_dir)
    (out_dir / "PLANNER_TOGETHER.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print("saved", out_dir / "PLANNER_TOGETHER.json")


if __name__ == "__main__":
    main(*sys.argv[1:])
