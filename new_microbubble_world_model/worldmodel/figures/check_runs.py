"""多算的一批检验运行（2026-12-18，README 第 45 节）：默认模型（带档次头的模型，三个种子合抽）在原来的运行、新运行和两者合起来的
保持段上，档次范围包得住多少、概率偏向"变长"多少、比基础概率好多少。只读 check_batch.sh 写下的检验结果，不跑模型，十几秒。

用法（在本工程根目录，用带 PyTorch 的环境，见 README）：
    python -m worldmodel.figures.check_runs OUT_DIR CHECK_DIR OLD_DIR DATA_DIR FIRST_NEW
CHECK_DIR  合起来的样本上的检验结果：CHECK_LEVELS_SCOPE.npz、.json，和三个种子文件夹（field_no_plates_shape_levels_seed0–2）里的
           CHECK_HOLDS_SCOPE.npz（models/20261218_check_runs）
OLD_DIR    "原来的范围"的阈值从哪里来。第 45 节：只在原来的 512 条运行上的合抽结果（models/20261218_shape_levels），取它
           CHECK_LEVELS_SCOPE.json 里的阈值，就是第 44 节定下的档次范围。写 own：这个模型没有只在原来的运行上检验过（第 47 节 766 条
           训练运行的模型），用 CHECK_DIR 里原来运行的验证段自己定（check_levels.range_threshold，和第 44 节是同样的 52 段）
DATA_DIR   合起来的样本（data/20261218_check_runs_with_512）：验证段是哪条运行的，从这里查
FIRST_NEW  新运行的种子从几开始（512）
写出 OUT_DIR/CHECK_RUNS.json 和 OUT_DIR/fig_check_runs.png、.pdf。

三组：原来的运行（种子 < FIRST_NEW）、新运行、全部。每组的测试段（三个种子都算的，同 check_levels）：
  概率的指标（check_holds.probability_scores）；两个阈值下档次范围的覆盖和平均几档：原来的范围（OLD_DIR 给的：section_44；写 own 时
  是 original_validation_only），和用全部验证段重定的（CHECK_LEVELS_SCOPE.json 的 range_threshold：all_validation）；可靠性表
  （check_levels.reliability）。区间都按运行整条重抽（check.resample）。
概率偏向"变长"（第 44 节的算法）：每个种子在自己答得出的段上"抽样连推那几份的平均 − 真实的整段变化"的平均，测试段、验证段各一组，
  三个种子的平均带区间；连推一次的"答的 − 真实"的平均（测试段）。
阈值随验证段变多少：只用原来的、只用新的验证段各自定一次（check_levels.range_threshold），只报告。
"""
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import style
from .field import DOWN, INK, UP
from ..model import check, check_levels
from ..model.check_holds import probability_scores

SCOPE = "_SCOPE"
STEM = "field_no_plates_shape_levels_seed"
GROUPS = ("original", "new", "all")
COLOURS = dict(original="#9A9A9A", new="#0072B2", all="#E69F00")   # 灰、蓝、橙（Okabe–Ito 的蓝和橙）
MARKERS = dict(original="o", new="s", all="^")
OWN = "own"   # OLD_DIR 写这个词：原来的范围用这个模型自己在原来运行的验证段上定的阈值


def lean(made, draws_key, true_key, keep, runs):
    """概率偏向"变长"。每个种子：在 keep 里、这个种子自己答得出的段（答得出的份数不少于一半）上，抽样连推那几份的平均 − 真实的整段变化，
    取平均（seeds）；三个种子的平均（mean：值和把 keep 里的运行整条重抽的 95 % 区间）。runs：每段是哪条运行的。"""
    own = [(2 * np.isfinite(one[draws_key][keep]).sum(1) >= one[draws_key].shape[1]) for one in made]
    gaps = [np.nanmean(one[draws_key][keep][mine], 1) - one[true_key][keep][mine] for one, mine in zip(made, own)]
    each = lambda times: [np.average(gap, weights=times[mine]) for gap, mine in zip(gaps, own)]
    return dict(seeds=[float(value) for value in each(np.ones(int(keep.sum()), int))],
                **check.resample(lambda times: dict(mean=np.mean(each(times))), runs[keep], np.random.default_rng(0)))


def test_numbers(probabilities, base, true_level, seed, thresholds):
    """一组测试段：概率的指标，每个阈值下的覆盖、平均几档（都带区间），包住的段数，可靠性表。"""
    inside = {name: check_levels.scores(probabilities) <= value for name, value in thresholds.items()}
    hit = np.arange(len(true_level)), true_level

    def statistic(times):
        mean = lambda values: np.average(values, weights=times)
        out = probability_scores(probabilities, base, true_level, times)
        for name, within in inside.items():
            out[f"coverage_{name}"], out[f"levels_{name}"] = mean(within[hit]), mean(within.sum(1))
        return out

    return dict(holds=int(len(true_level)), runs=int(len(np.unique(seed))), covered={name: int(within[hit].sum()) for name, within in inside.items()},
                **check.resample(statistic, seed, np.random.default_rng(0)), reliability=check_levels.reliability(probabilities, true_level))


def main(out_dir, check_dir, old_dir, data_dir, first_new):
    check_dir, first_new = Path(check_dir), int(first_new)
    pooled, record = np.load(check_dir / f"CHECK_LEVELS{SCOPE}.npz"), json.loads((check_dir / f"CHECK_LEVELS{SCOPE}.json").read_text())
    made = [dict(np.load(folder / f"CHECK_HOLDS{SCOPE}.npz")) for folder in sorted(check_dir.glob(STEM + "[0-9]*"))]
    base = np.array(record["base_probabilities"])
    seed, counted, true_level, probabilities = pooled["seed"], pooled["counted"], pooled["true_level"], pooled["probabilities"]
    val_seed = np.load(Path(data_dir) / "dataset_main_clump.npz")["seed"][pooled["val_first_row"]]
    val_counted, val_level, val_probabilities = pooled["val_counted"], pooled["val_true_level"], pooled["val_probabilities"]
    member = lambda seeds: dict(original=seeds < first_new, new=seeds >= first_new, all=np.ones(len(seeds), bool))
    test_of, val_of = member(seed), member(val_seed)

    # 原来运行、新运行的验证段各自定的阈值（只报告；OLD_DIR 写 own 时，前一个就是 a 格里"原来的范围"）
    alone = {f"{name}_validation_only": dict(zip(("value", "rank"), check_levels.range_threshold(
                 val_probabilities[val_counted & val_of[name]], val_level[val_counted & val_of[name]])),
                 validation_holds=int((val_counted & val_of[name]).sum())) for name in ("original", "new")}
    all_validation = dict(value=record["range_threshold"], validation_holds=record["threshold_holds"], rank=record["threshold_rank"])
    if old_dir == OWN:
        first, kept = "original_validation_only", dict(all_validation=all_validation, **alone)
    else:
        old = json.loads((Path(old_dir) / f"CHECK_LEVELS{SCOPE}.json").read_text())
        first = "section_44"
        kept = dict(section_44=dict(value=old["range_threshold"], validation_holds=old["threshold_holds"], rank=old["threshold_rank"]),
                    all_validation=all_validation, **alone)
    thresholds = {first: kept[first]["value"], "all_validation": record["range_threshold"]}
    numbers = dict(
        check_dir=str(check_dir), old_dir=str(old_dir), data_dir=str(data_dir), first_new=first_new, scope=record["scope"], thresholds=kept,
        test={name: test_numbers(probabilities[counted & keep], base, true_level[counted & keep], seed[counted & keep], thresholds)
              for name, keep in test_of.items()},
        validation_holds={name: int((val_counted & keep).sum()) for name, keep in val_of.items()},
        lean=dict(test={name: lean(made, "level_draws", "true_change_ln", keep, seed) for name, keep in test_of.items()},
                  validation={name: lean(made, "val_level_draws", "val_true_change_ln", keep, val_seed) for name, keep in val_of.items()},
                  one_rollout_test={name: [float(np.mean((one["model_change_ln"] - one["true_change_ln"])[one["answered"] & keep])) for one in made]
                                    for name, keep in test_of.items()}))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "CHECK_RUNS.json").write_text(json.dumps(numbers, indent=1, ensure_ascii=False) + "\n")
    figure(numbers, first, int(max(seed.max(), val_seed.max())), out_dir)


def figure(numbers, first, last_seed, out_dir):
    """六格：a 档次范围的覆盖（两个阈值：first 是原来的范围，section_44 或 original_validation_only；再是 all_validation），
    b 概率偏向"变长"（测试段、验证段），c 可靠性，d、e 对数损失、Brier 分数减基础概率的，f 最可能的一档答对的比例。
    每格里三组（原来的、新的、全部）一种颜色。"""
    test, first_new = numbers["test"], numbers["first_new"]
    style.use_arial()
    matplotlib.rcParams.update({"xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.labelsize": 7})
    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 4.7))
    grid = fig.add_gridspec(2, 3, left=0.075, right=0.99, top=0.835, bottom=0.1, wspace=0.42, hspace=0.75)
    a, b, c, d, e, f = (fig.add_subplot(grid[row, column]) for row in range(2) for column in range(3))
    dash, dot = dict(color=INK, lw=0.7, ls=(0, (3, 2)), zorder=5), dict(color=INK, lw=0.7, ls=(0, (1, 1.5)), zorder=5)
    width = 0.27

    def bars(ax, centre, take, scale=1.0, seeds=None):
        """横轴 centre 处三根柱子（原来的、新的、全部）：take(组名) → {value, low, high}，柱高是 value，竖线是 95 % 区间；
        seeds(组名) 给了时，每个种子再画一个白圆点。"""
        for k, name in enumerate(GROUPS):
            x = centre + (k - 1) * width
            value = take(name)
            ax.bar(x, scale * value["value"], width=0.88 * width, color=COLOURS[name], lw=0, zorder=2)
            ax.plot([x, x], [scale * value["low"], scale * value["high"]], color=INK, lw=0.6, solid_capstyle="butt", zorder=3)
            if seeds is not None:
                ax.plot(x + np.array([-0.07, 0.0, 0.07]), scale * np.array(seeds(name)), "o", ms=2.4, mfc="white", mec=INK, mew=0.45, lw=0, zorder=4)

    # a：两个阈值下的覆盖
    for centre, name in enumerate((first, "all_validation")):
        bars(a, centre, lambda group: test[group][f"coverage_{name}"], 100.0)
    a.axhline(90, **dash)
    a.axhline(80, **dot)
    a.set_ylim(50, 100)
    a.set_ylabel(f"Coverage (%) {UP}")
    a.set_xticks([0, 1], ["Original\nrange", "Recalibrated\nrange"])   # 各用了多少验证段写在图注里

    # b：概率偏向"变长"
    for centre, kind in enumerate(("test", "validation")):
        bars(b, centre, lambda group: numbers["lean"][kind][group]["mean"], seeds=lambda group: numbers["lean"][kind][group]["seeds"])
    b.axhline(0, **dash)
    b.set_ylabel("Sampled mean − true\nchange of ln(L/W)")
    b.set_xticks([0, 1], ["Test holds", "Validation holds"])

    # c：可靠性（"至少变长"的概率，三段）
    c.plot([0, 1], [0, 1], color="#BDBDBD", lw=0.8, zorder=1)
    for name in GROUPS:
        rows = [row for row in test[name]["reliability"] if row["holds"]]
        c.plot([row["said"] for row in rows], [row["actual"] for row in rows], "-", marker=MARKERS[name], color=COLOURS[name], ms=3.6, lw=0.9,
               mec="white", mew=0.4, zorder=3)
    c.set_xlim(0, 1)
    c.set_ylim(0, 1)
    c.set_aspect("equal", adjustable="box")
    c.set_xlabel("Predicted P(at least longer)")
    c.set_ylabel("Observed fraction")

    # d、e：减基础概率的；f：最可能的一档答对
    for ax, key, word in ((d, "log_loss_minus_base", f"Log loss − base rates {DOWN}"), (e, "brier_minus_base", f"Brier score − base rates {DOWN}")):
        bars(ax, 0, lambda group: test[group][key])
        ax.axhline(0, **dash)
        ax.set_ylabel(word)
    bars(f, 0, lambda group: test[group]["most_likely_accuracy"], 100.0)
    for k, name in enumerate(GROUPS):
        f.plot([(k - 1) * width - 0.44 * width, (k - 1) * width + 0.44 * width], [100 * test[name]["unchanged_accuracy"]["value"]] * 2, **dash)
    f.set_ylim(0, 100)
    f.set_ylabel(f"Most likely level correct (%) {UP}")
    for ax in (d, e, f):
        ax.set_xlim(-0.6, 0.6)
        ax.set_xticks([])
        ax.set_xlabel("Test holds")
    for ax in (a, b):
        ax.set_xlim(-0.55, 1.55)

    titles = ("Coverage of the 90% level range", "Lean toward “longer”", "Reliability, test holds", "Log loss, test holds",
              "Brier score, test holds", "Most likely level, test holds")
    for ax, letter, title in zip((a, b, c, d, e, f), "abcdef", titles):
        box = ax.get_position()
        fig.text(box.x0 - 0.062, box.y1 + 0.03, letter, fontsize=8, fontweight="bold", ha="left", va="bottom")
        fig.text(box.x0 - 0.062 + 0.022, box.y1 + 0.03, title, fontsize=7, ha="left", va="bottom")
    # 最上面两行图例：三组的颜色；各格里的线和点（格子里不放图例）
    rows = ([Patch(color=COLOURS["original"], label=f"Original runs (seeds 0–{first_new - 1})"),
             Patch(color=COLOURS["new"], label=f"New runs (seeds {first_new}–{last_seed})"), Patch(color=COLOURS["all"], label="All runs")],
            [Line2D([], [], color=INK, lw=0.6, label="95% CI"),
             Line2D([], [], marker="o", ms=2.4, mfc="white", mec=INK, mew=0.45, lw=0, label="Seed (b)"),
             Line2D([], [], label="Target 90% (a)", **dash), Line2D([], [], label="Criterion 80% (a)", **dot),
             Line2D([], [], label="Always “unchanged” (f)", **dash)])
    for handles, height in zip(rows, (1.0, 0.962)):
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, height), ncol=len(handles), borderaxespad=0.3,
                   handlelength=1.6, handleheight=0.9, handletextpad=0.4, columnspacing=1.4, frameon=False)
    style.save(fig, out_dir, "fig_check_runs")
    plt.close(fig)


if __name__ == "__main__":
    main(*sys.argv[1:])
