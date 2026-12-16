"""正式一批预训练数据上训练的响应模型，在测试运行上的检验结果：一张图。

用法（在本工程根目录，用仿真器的环境，见 README）：
    python -m worldmodel.figures.pretrain MODEL_DIR FIG_DIR
MODEL_DIR 要先跑过 model.check（CHECK.json）和 model.check_by_tag（CHECK_BY_TAG.json、CHECK_BY_TAG.npz）。
写出 FIG_DIR/fig_pretrain_check（PNG + PDF）和 FIG_DIR/PRETRAIN_CHECK.json（图上的数）。

图（蓝 = 模型，灰 = "猜它不动"；点 = 整批测试样本的值，竖线 = 把测试运行整条重抽得到的 95 % 区间）：
    a  一对泡泡团"差多少"（model.clumps.difference 的七项相加，越小越好）：全部测试样本、随机步、设计步
    b  位置差的中位数（微米，对数纵轴）：主要的团一步挪了 150 微米以上或者找不到了的样本，和其余的样本
       （找不到了的样本没有可比的团，位置差只来自挪得远的那些）
    c  高音调的设计段里声阱对着主要的团的样本：一步里长宽比变成原来的几倍，横轴 = 真实的，纵轴 = 模型答的（对数轴，
       虚线 = 两者相等）；颜色 = 声阱的种类
    d  随机步按总音量分四档："差多少"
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

MODEL_COLOUR, STILL_COLOUR = "#0072B2", "#7A7A7A"                     # 模型、"猜它不动"
KIND_COLOURS = ("#0072B2", "#E69F00", "#009E73")                      # 线形、换方向的线形、点形（Okabe–Ito）
KIND_WORDS = ("Line trap", "Turned line trap", "Point trap")
ANSWERS = (("model", "Model", MODEL_COLOUR), ("still", "No change", STILL_COLOUR))
LOUDNESS_WORDS = ("1", "0.46-1", "0.22-0.46", "0.1-0.22")             # model.check_by_tag 的四档
APART = 0.14                                                          # 同一组里模型和"猜它不动"两个点左右错开多少


def side_by_side(ax, groups, words, apart=APART):
    """每一组并排画几个点和它们的区间。groups：每一组是 [(颜色, {"value": …, "low": …, "high": …}), …]；words：各组在横轴上的字；
    apart：一组里相邻两个点隔多远的一半。"""
    for k, group in enumerate(groups):
        for j, (colour, number) in enumerate(group):
            x = k + (2 * j - (len(group) - 1)) * apart
            ax.plot([x] * 2, [number["low"], number["high"]], color=colour, lw=0.8, solid_capstyle="butt")
            ax.plot(x, number["value"], "o", ms=3.2, color=colour, mec="none")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(words)
    ax.set_xlim(-0.55, len(groups) - 0.45)


def paired(ax, groups, key, words):
    """每一组画两个点（模型、"猜它不动"）和它们的区间。groups：每一组的 {"model": {...}, "still": {...}}；key：取哪个数。返回画出来的数。"""
    side_by_side(ax, [[(colour, group[answer][key]) for answer, _, colour in ANSWERS] for group in groups], words)
    return [dict(group=words[k].replace("\n", " "), answer=answer, **group[answer][key]) for k, group in enumerate(groups) for answer, _, _ in ANSWERS]


def main(model_dir, fig_dir):
    model_dir = Path(model_dir)
    check = json.loads((model_dir / "CHECK.json").read_text())
    tagged = json.loads((model_dir / "CHECK_BY_TAG.json").read_text())
    points = np.load(model_dir / "CHECK_BY_TAG.npz")
    style.use_arial()
    fig, (a, b, c, d) = plt.subplots(1, 4, figsize=(style.PAGE_WIDTH_IN, 2.2), gridspec_kw=dict(width_ratios=(1.0, 0.9, 1.0, 1.45)))
    fig.subplots_adjust(left=0.065, right=0.995, bottom=0.19, top=0.86, wspace=0.5)
    numbers = dict(model_dir=str(model_dir.resolve()), samples=check["samples"], runs=check["runs"])

    # a 全部、随机步、设计步
    by_action = check["one_step_by_action"]
    numbers["a_pair_difference"] = paired(a, [check["one_step"], by_action["random"], by_action["designed"]], "pair_difference",
                                          ("All\nsteps", "Random\nsteps", "Designed\nsteps"))
    a.set_ylabel("Difference from the true cluster")
    a.set_ylim(0, None)
    a.legend(handles=[Line2D([], [], marker="o", ls="", ms=3.2, color=colour, mec="none", label=word) for _, word, colour in ANSWERS],
             loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, borderaxespad=0.0, handletextpad=0.2, columnspacing=1.0)   # 放在图框上方，不压数据

    # b 挪得远或找不到了的样本，和其余的
    moved = tagged["moved"]
    numbers["b_position_error_um"] = paired(b, [moved["far_or_lost"], moved["rest"]], "position_error_um",
                                            (f"Moved ≥ {moved['far_um']:g} µm\nor lost", "Other\nsamples"))
    numbers["b_samples"] = dict(far_or_lost=moved["far_or_lost"]["samples"], lost=moved["lost_samples"], far=moved["far_samples"],
                                rest=moved["rest"]["samples"], model_also_says_gone=moved["model_also_says_gone"])
    b.set_yscale("log")
    b.set_ylabel("Median position error (µm)")
    low, high = b.get_ylim()
    ticks = [t for t in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000) if low <= t <= high]     # 对数轴上写成普通的数，不写成 2 × 10²
    b.yaxis.set_ticks(ticks)
    b.yaxis.set_ticklabels([f"{t:g}" for t in ticks])
    b.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())

    # c 声阱对着主要的团：长宽比的变化
    true, model, kind = points["aimed_true_change"], points["aimed_model_change"], points["aimed_trap_kind"]
    reach = float(np.exp(np.percentile(np.abs(np.log(np.concatenate([true, model]))), 99.5))) * 1.05
    for k, (word, colour) in enumerate(zip(KIND_WORDS, KIND_COLOURS)):
        c.plot(true[kind == k], model[kind == k], "o", ms=1.6, color=colour, mec="none", alpha=0.55, label=word, rasterized=True)
    c.plot([1 / reach, reach], [1 / reach, reach], color="k", lw=0.5, ls=(0, (4, 3)), zorder=0)
    c.set_xscale("log")
    c.set_yscale("log")
    c.set_xlim(1 / reach, reach)
    c.set_ylim(1 / reach, reach)
    ticks = [t for t in (0.25, 0.5, 1.0, 2.0, 4.0) if 1 / reach <= t <= reach]
    for axis in (c.xaxis, c.yaxis):
        axis.set_ticks(ticks)
        axis.set_ticklabels([f"{t:g}" for t in ticks])
        axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    c.set_aspect("equal")
    c.set_xlabel("True aspect-ratio change per step")
    c.set_ylabel("Model")
    c.legend(loc="upper left", borderaxespad=0.0, handletextpad=0.0, markerscale=2.0)
    aimed = tagged["aimed"]
    numbers["c_aspect_change"] = {name: aimed[name] for name in ("samples", "runs", "true_change_median", "model_change_median", "model_error_ln",
                                                                 "still_error_ln", "rank_correlation", "same_side_of_one", "by_kind")}
    numbers["c_points_outside_the_axes"] = int(((np.abs(np.log(true)) > np.log(reach)) | (np.abs(np.log(model)) > np.log(reach))).sum())

    # d 随机步按总音量分四档
    bands = [word for word in LOUDNESS_WORDS if word in tagged["loudness"]]
    numbers["d_pair_difference"] = paired(d, [tagged["loudness"][word] for word in bands], "pair_difference", [word.replace("-", "–") for word in bands])
    numbers["d_samples"] = {word: tagged["loudness"][word]["samples"] for word in bands}
    d.set_ylabel("Difference from the true cluster")
    d.set_xlabel("Loudness of the random step")
    d.set_ylim(0, None)

    for ax, text in zip((a, b, c, d), "abcd"):
        box = ax.get_position()
        fig.text(box.x0 - 0.052, 0.93, text, fontsize=8, fontweight="bold", ha="left", va="bottom")
    style.save(fig, fig_dir, "fig_pretrain_check")
    plt.close(fig)
    (Path(fig_dir) / "PRETRAIN_CHECK.json").write_text(json.dumps(numbers, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:3])
