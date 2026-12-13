"""几种训练办法训出来的响应模型，在同样的测试运行上放在一起比。

用法（在本工程根目录，PYTHONPATH 同造样本时一样；不需要 PyTorch）：
    python -m worldmodel.figures.variants OUT_DIR "名字=MODEL_DIR[,MODEL_DIR…]" ["名字=…" …]
一个名字是一种训练办法，后面跟它的一个或几个模型文件夹（同一种办法、不同的随机数种子各训一次）；
每个文件夹里要有 worldmodel.model.check 写出的 CHECK.json。名字原样写在图上。
写出 OUT_DIR/fig_variants（PNG + PDF）和 OUT_DIR/VARIANTS.json（图上的数，和没画出来的几项）。
    a–d  只是挪动的团，模型说的方向对了几成（夹角余弦的平均，1 = 全对，0 = 瞎猜）：全部音调、低音、中间、高音三段
    e    模型说的挪动有多远（中位数）；绿线是真实挪动的中位数
    f    泡泡团变多了的那些样本，模型说对了几成（实心）；没有变多的样本里模型说变多了的占几成（空心）
    g    个数答对的样本占几成，比"猜它不动"多多少（百分点）
    h    一对泡泡团差多少，比"猜它不动"多多少（负的 = 比不动好）
每个点是一次训练；误差线是把测试运行整条有放回重抽得到的 95 % 范围（CHECK.json 里的）。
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

GREEN, ORANGE, GREY = "#009E73", "#E69F00", "#7A7A7A"


def numbers(check):
    """一次训练的检验结果里，图上和表里要用的数：{名字: {value, low, high}}。"""
    moves, more, versus = check["moves"], check["more_clumps"], check["one_step"]["model_minus_still"]
    out = dict(direction=moves["direction_cosine"], direction_low=moves["direction_cosine_low"], direction_mid=moves["direction_cosine_mid"],
               direction_high=moves["direction_cosine_high"], model_move_um=moves["model_move_um"], true_move_um=moves["true_move_um"],
               found=more["found"], false_alarm=more["false_alarm"], count_right_minus_still=versus["count_right"],
               pair_difference_minus_still=versus["pair_difference"], position_error_um_minus_still=versus["position_error_um"],
               two_steps_position_error_um_minus_still=check["two_steps"]["own_minus_still_two"]["position_error_um"])
    if "sound" in check:
        out.update({f"practice_{name}": check["sound"][name] for name in check["sound"] if name != "clumps"})
    if "spread" in check:
        out.update(spread_rank_correlation=check["spread"]["rank_correlation"])
    return out


def dots(ax, table, key, scale=1.0, hollow=False, names=True):
    """每种办法一列，每次训练一个点（带误差线）。names 为假时横轴不写名字（和下面一排的顺序相同）。"""
    for column, runs in enumerate(table.values()):
        for run, offset in zip(runs, np.linspace(-0.22, 0.22, len(runs)) if len(runs) > 1 else [0.0]):
            part = run[key]
            ax.errorbar(column + offset, scale * part["value"], yerr=[[scale * (part["value"] - part["low"])], [scale * (part["high"] - part["value"])]],
                        fmt="o", ms=2.6, color=ORANGE, mfc="white" if hollow else ORANGE, mew=0.6, ecolor="k", elinewidth=0.4, zorder=3)
    ax.set_xticks(range(len(table)), list(table) if names else [""] * len(table), rotation=40, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.6, len(table) - 0.4)


def main(out_dir, *groups):
    style.use_arial()
    table = {}
    for group in groups:
        name, folders = group.split("=")
        table[name] = [numbers(json.loads((Path(folder) / "CHECK.json").read_text())) for folder in folders.split(",")]
    fig, axes = plt.subplots(2, 4, figsize=(style.PAGE_WIDTH_IN, 4.4))
    fig.subplots_adjust(left=0.075, right=0.99, top=0.96, bottom=0.29, wspace=0.66, hspace=0.38)
    for ax, key, label in zip(axes[0], ("direction", "direction_low", "direction_mid", "direction_high"),
                              ("all tones", "0.1–0.3 MHz", "0.35–0.95 MHz", "1.0–2.75 MHz")):
        dots(ax, table, key, names=False)
        ax.axhline(0, color=GREY, lw=0.5)
        ax.set_ylim(-0.2, 1)
        ax.set_ylabel(f"Direction right, {label}\n(mean cosine)")
    ax = axes[1, 0]
    dots(ax, table, "model_move_um")
    ax.axhline(next(iter(table.values()))[0]["true_move_um"]["value"], color=GREEN, lw=0.8)
    ax.set_ylim(0, None)
    ax.set_ylabel("Median move (µm)")
    ax.legend(handles=[Line2D([], [], color=GREEN, label="seen by the camera"), Line2D([], [], color=ORANGE, marker="o", ms=2.6, ls="none", label="model")],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.2, columnspacing=1.0, borderaxespad=0.2)
    ax = axes[1, 1]
    dots(ax, table, "found", scale=100)
    dots(ax, table, "false_alarm", scale=100, hollow=True)
    ax.set_ylim(0, None)
    ax.set_ylabel("Samples said to\ngain clumps (%)")
    ax.legend(handles=[Line2D([], [], color=ORANGE, marker="o", ms=2.6, ls="none", label="of those that did"),
                       Line2D([], [], color=ORANGE, marker="o", ms=2.6, mfc="white", ls="none", label="of those that did not")],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, handletextpad=0.3, borderaxespad=0.2, labelspacing=0.2)
    ax = axes[1, 2]
    dots(ax, table, "count_right_minus_still", scale=100)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_ylabel("Count right, model minus\n'no change' (points)")
    ax = axes[1, 3]
    dots(ax, table, "pair_difference_minus_still")
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_ylabel("Pair difference, model\nminus 'no change'")
    for ax, tag in zip(axes.flat, "abcdefgh"):
        style.letter(ax, tag, dx=-0.36, dy=1.04)
    style.save(fig, out_dir, "fig_variants")
    summary = {name: dict(trainings=len(runs), each=runs,
                          mean={key: float(np.mean([run[key]["value"] for run in runs])) for key in runs[0]},
                          lowest={key: float(np.min([run[key]["value"] for run in runs])) for key in runs[0]},
                          highest={key: float(np.max([run[key]["value"] for run in runs])) for key in runs[0]})
               for name, runs in table.items()}
    (Path(out_dir) / "VARIANTS.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    for name, part in summary.items():
        print(name, {key: (round(part["lowest"][key], 3), round(part["highest"][key], 3)) for key in part["mean"]})


if __name__ == "__main__":
    main(*sys.argv[1:])
