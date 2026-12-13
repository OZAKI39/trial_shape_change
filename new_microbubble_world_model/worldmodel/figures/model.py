"""响应模型的检验图。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境；不需要 PyTorch）：
    python -m worldmodel.figures.model SITE_JSON DATA_DIR MODEL_DIR OUT_DIR
读 MODEL_DIR 的 TRAINING.json、CHECK.json、PREDICTIONS.npz（worldmodel.model.train、check 写的）和 DATA_DIR 的样本，写出：
    OUT_DIR/fig_model_check      测试运行（没参加训练、也没用来挑模型）上的统计
    OUT_DIR/fig_model_examples   三条测试样本：相机看到的和模型答的画在同一张画面上
    OUT_DIR/MODEL_FIGURES.json   图上随音调的数，和挑了哪几条样本
颜色：绿 = 相机看到的（真实），橙 = 模型的答案，灰 = "猜它不动"。
fig_model_check：
    a  训练过程：每一遍之后验证运行上的误差（第一步、第二步；细线是训练样本上的），三角 = 留下的那一遍
    b  之后有几个泡泡团：相机数到的（行）对模型答的（列），格子里是样本数
    c  泡泡团变多了（之后比之前多）的样本占几成，随音调
    d  只是挪动的团一步挪多远（中位数），随音调
    e  一对泡泡团"差多少"的七项（同一批真实的团）
    f  只是挪动的团：模型说沿通道挪了多少，对真实挪了多少
    g  位置差了多少微米：差得不超过横轴那么多的团占几成
    h  连着两步：位置差的中位数，一步、两步
带状范围和误差线：把测试运行整条有放回重抽 BOOTSTRAPS 次得到的 2.5 %–97.5 % 范围。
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

from ..datagen import helmet
from . import style
from .batch import draw_window, pick_examples, window
from .compare import BOOTSTRAPS, TONE_EDGES_MHZ, median_by_tone, rate_by_tone
from .runs import Run, walled_stem_um

GREEN, ORANGE, GREY, BLUE = "#009E73", "#E69F00", "#7A7A7A", "#0072B2"
TERMS = ("position", "area", "length", "width", "direction", "waist", "solidity")


def with_range(statistic, seed, rng):
    """statistic(每条样本用几次) → 随音调的一串数。返回（整批的值, 低, 高）：低、高是把运行整条重抽得到的 95 % 范围。"""
    runs, run_of = np.unique(seed, return_inverse=True)
    draws = np.array([statistic(np.bincount(rng.integers(len(runs), size=len(runs)), minlength=len(runs))[run_of].astype(float))
                      for _ in range(BOOTSTRAPS)])
    return statistic(np.ones(len(seed))), np.nanpercentile(draws, 2.5, axis=0), np.nanpercentile(draws, 97.5, axis=0)


def band(ax, centre, value, colour, label):
    """一条随音调的线和它的范围。"""
    ax.fill_between(centre, value[1], value[2], color=colour, alpha=0.25, lw=0)
    ax.plot(centre, value[0], color=colour, marker="o", ms=2.0, label=label)


def figure_check(data, training, check, pred, out_dir):
    rows = pred["rows"]
    seed, tone = data["seed"][rows], data["tone_Hz"][rows] / 1e6
    centre = (TONE_EDGES_MHZ[:-1] + TONE_EDGES_MHZ[1:]) / 2
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 4, figsize=(style.PAGE_WIDTH_IN, 3.9))
    fig.subplots_adjust(left=0.075, right=0.99, top=0.955, bottom=0.115, wspace=0.62, hspace=0.62)

    # a：训练过程
    ax = axes[0, 0]
    epoch = [h["epoch"] for h in training["history"]]
    for key, colour, label in (("first", "k", "step 1"), ("second", BLUE, "step 2")):
        ax.plot(epoch, [h["train"][key] for h in training["history"]], color=colour, lw=0.4, alpha=0.6)
        ax.plot(epoch, [h["validation"][key] for h in training["history"]], color=colour, label=label)
    ax.plot(training["best_epoch"], 0.015, marker="^", ms=3.5, color="k", mec="none", transform=ax.get_xaxis_transform(), clip_on=False)
    ax.set_xlabel("Pass over the training samples")
    ax.set_ylabel("Error")
    ax.legend(handles=[*ax.get_legend_handles_labels()[0], Line2D([], [], color=GREY, lw=0.4, label="training samples")],
              loc="upper right", handlelength=1.2, borderaxespad=0.1, labelspacing=0.25)

    # b：之后有几个泡泡团
    ax = axes[0, 1]
    table = np.array(check["count_table_true_by_model"])
    used_rows, used_cols = np.flatnonzero(table.sum(axis=1)), np.flatnonzero(table.sum(axis=0))
    low, high = min(used_rows[0], used_cols[0]), max(used_rows[-1], used_cols[-1])
    shown = table[low:high + 1, low:high + 1]
    ax.imshow(np.log10(shown + 1.0), cmap="Greys", vmin=0, vmax=1.5 * np.log10(shown.max() + 1.0), extent=(low - 0.5, high + 0.5, high + 0.5, low - 0.5))
    for i in range(low, high + 1):
        for j in range(low, high + 1):
            if table[i, j]:
                ax.text(j, i, str(table[i, j]), ha="center", va="center", fontsize=5)
    ax.set_xticks(range(low, high + 1))
    ax.set_yticks(range(low, high + 1))
    ax.tick_params(length=0)
    ax.set_xlabel("Clumps after, model")
    ax.set_ylabel("Clumps after, camera")
    for side in ax.spines.values():
        side.set_visible(False)

    # c：泡泡团变多了的样本占几成，随音调
    ax = axes[0, 2]
    before = data["before_mask"][rows].sum(axis=1)
    more_camera, more_model = pred["model_truths"] > before, pred["model_answers"] > before
    more = {name: with_range(lambda w, flag=flag: rate_by_tone(flag, tone, w), seed, rng)
            for name, flag in (("camera", more_camera), ("model", more_model))}
    band(ax, centre, more["camera"], GREEN, "camera")
    band(ax, centre, more["model"], ORANGE, "model")
    ax.set_xlabel("Tone (MHz)")
    ax.set_ylabel("Samples with more\nclumps after (%)")
    ax.set_ylim(0, None)
    ax.legend(loc="upper right", handlelength=1.2, borderaxespad=0.1)

    # d：只是挪动的团一步挪多远，随音调
    ax = axes[0, 3]
    sample = pred["move_sample"]
    far = {"camera": np.hypot(*pred["move_true"].T), "model": np.hypot(*pred["move_model"].T)}
    move = {name: with_range(lambda w, value=value: median_by_tone(value, tone[sample], w[sample]), seed, rng) for name, value in far.items()}
    band(ax, centre, move["camera"], GREEN, "camera")
    band(ax, centre, move["model"], ORANGE, "model")
    ax.set_xlabel("Tone (MHz)")
    ax.set_ylabel("Median move\nin one step (µm)")
    ax.set_ylim(0, None)
    ax.legend(loc="upper right", handlelength=1.2, borderaxespad=0.1)

    # e：一对泡泡团差多少的七项
    ax = axes[1, 0]
    for shift, name, colour, label in ((-0.2, "still", GREY, "no change"), (0.2, "model", ORANGE, "model")):
        parts = [check["one_step"][name][f"term_{term}"] for term in TERMS]
        value = np.array([p["value"] for p in parts])
        ax.bar(np.arange(len(TERMS)) + shift, value, width=0.36, color=colour, lw=0, label=label)
        ax.errorbar(np.arange(len(TERMS)) + shift, value, yerr=[value - [p["low"] for p in parts], [p["high"] for p in parts] - value],
                    fmt="none", ecolor="k", elinewidth=0.5)
    ax.set_xticks(range(len(TERMS)), [term.capitalize() for term in TERMS], rotation=40, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Difference from\nthe camera")
    ax.legend(loc="upper right", handlelength=0.8, borderaxespad=0.1)

    # f：模型说沿通道挪了多少，对真实挪了多少
    ax = axes[1, 1]
    reach = 30.0
    ax.plot([-reach, reach], [-reach, reach], color=GREY, lw=0.5, ls=(0, (3, 2)))
    ax.scatter(pred["move_true"][:, 0], pred["move_model"][:, 0], s=2.5, color=ORANGE, alpha=0.35, lw=0, rasterized=True)
    ax.set_xlim(-reach, reach)
    ax.set_ylim(-reach, reach)
    ax.set_aspect("equal")
    ax.set_xlabel("Move along stem, camera (µm)")
    ax.set_ylabel("Move along stem,\nmodel (µm)")

    # g：位置差了多少微米
    ax = axes[1, 2]
    for name, colour, label in (("still", GREY, "no change"), ("model", ORANGE, "model")):
        apart = np.sort(pred[f"{name}_apart_um"][pred[f"{name}_shared"]])
        ax.plot(apart, 100 * np.arange(1, len(apart) + 1) / len(apart), color=colour, label=label)
    ax.set_xscale("log")
    ax.set_xlim(0.1, 300)
    ax.set_xlabel("Position error (µm)")
    ax.set_ylabel("Clumps within\nthis error (%)")
    ax.legend(loc="lower right", handlelength=1.2, borderaxespad=0.1)

    # h：连着两步
    ax = axes[1, 3]
    for shift, names, colour, label in ((-0.2, ("still_one", "still_two"), GREY, "no change"), (0.2, ("fresh", "own"), ORANGE, "model")):
        parts = [check["two_steps"][name]["position_error_um"] for name in names]
        value = np.array([p["value"] for p in parts])
        ax.bar(np.arange(2) + shift, value, width=0.36, color=colour, lw=0, label=label)
        ax.errorbar(np.arange(2) + shift, value, yerr=[value - [p["low"] for p in parts], [p["high"] for p in parts] - value],
                    fmt="none", ecolor="k", elinewidth=0.5)
    ax.set_xticks(range(2), ["1 step", "2 steps"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("Median position\nerror (µm)")
    ax.legend(loc="upper left", handlelength=0.8, borderaxespad=0.1)

    for ax, tag in zip(axes.ravel(), "abcdefgh"):
        style.letter(ax, tag, dx=-0.3, dy=1.03)
    style.save(fig, out_dir, "fig_model_check")
    plt.close(fig)
    as_lists = lambda value: {key: np.round(part, 3).tolist() for key, part in zip(("value", "low", "high"), value)}
    return dict(tone_bin_centres_MHz=np.round(centre, 3).tolist(),
                more_clumps_percent={name: as_lists(value) for name, value in more.items()},
                move_median_um={name: as_lists(value) for name, value in move.items()})


def figure_examples(data_dir, data, pred, stem, discs, out_dir):
    """三条测试样本（挪动、分裂、合并各一条）：之前 → 旋钮 → 之后；之后的画面上绿线是相机看到的轮廓，橙色椭圆是模型答的团。"""
    rows = pred["rows"]
    examples = pick_examples({name: value[rows] for name, value in data.items()})
    fig = plt.figure(figsize=(0.78 * style.PAGE_WIDTH_IN, 1.72 * len(examples) + 0.45))
    grid = fig.add_gridspec(len(examples), 3, width_ratios=[1, 1.15, 1], wspace=0.06, hspace=0.08, left=0.04, right=0.985, top=0.9, bottom=0.015)
    picked = []
    for row, ((name, seed, step), tag) in enumerate(zip(examples, "abc")):
        run = Run(data_dir / "runs" / f"run_{seed:06d}")
        s, per = run.samples, run.frames_per_step
        centre, half = window(s, step, name)
        n = int(np.flatnonzero((data["seed"][rows] == seed) & (data["step"][rows] == step))[0])
        given = {int(i): GREEN for k, i in enumerate(s["before_id"][step]) if s["before_mask"][step, k]}
        seen = {int(s["after_id"][step, j]): GREEN for j in np.flatnonzero(s["after_mask"][step])}
        for column, (frame, colours, title) in enumerate(((step * per, given, "Before"), ((step + 1) * per, seen, "After"))):
            ax = fig.add_subplot(grid[row, 2 * column])
            draw_window(ax, run, frame, stem, colours, centre, half)
            if column == 1:
                for along, across, _, length, width, angle, _, _ in pred["numbers"][n][pred["sure"][n] > 0.5]:
                    ax.add_patch(Ellipse((along, across), length, width, angle=angle, fill=False, edgecolor=ORANGE, lw=0.9))
            if row == 0:
                fig.text(sum(ax.get_position().intervalx) / 2, 0.915, title, ha="center", va="bottom", fontsize=7)
            if column == 0:
                style.letter(ax, tag, dx=-0.02, dy=0.93)
        ax = fig.add_subplot(grid[row, 1])
        k = run.knobs
        style.dial_ring(ax, discs, k["on"][step], k["strength"][step], k["timing_rad"][step], k["tone_Hz"][step], k["stem_peak_Pa"][step],
                        key=row == 0)
        if row == 0:
            fig.text(sum(ax.get_position().intervalx) / 2, 0.915, "Knobs", ha="center", va="bottom", fontsize=7)
        picked.append(dict(kind=name, seed=seed, step=step + 1, clumps_after_camera=int(s["after_mask"][step].sum()),
                           clumps_after_model=int((pred["sure"][n] > 0.5).sum())))
    fig.legend(handles=[Line2D([], [], color=GREEN, lw=1.0, label="camera"), Line2D([], [], color=ORANGE, lw=0.9, label="model")],
               loc="upper right", bbox_to_anchor=(0.99, 1.0), ncol=2, handlelength=1.2, columnspacing=1.0, borderaxespad=0.2)
    style.save(fig, out_dir, "fig_model_examples")
    plt.close(fig)
    return picked


def main(site_json, data_dir, model_dir, out_dir):
    style.use_arial()
    data_dir, model_dir = Path(data_dir), Path(model_dir)
    site = json.loads(Path(site_json).read_text())
    cfg = json.loads(next(iter(sorted(data_dir.glob("runs/run_*/RUN.json")))).read_text())["config"]
    data = dict(np.load(data_dir / "dataset.npz"))
    pred = dict(np.load(model_dir / "PREDICTIONS.npz"))
    training, check = (json.loads((model_dir / name).read_text()) for name in ("TRAINING.json", "CHECK.json"))
    record = figure_check(data, training, check, pred, out_dir)
    discs = helmet.load_discs(Path(__file__).resolve().parents[2] / cfg["helmet"]["file"])
    record["fig_model_examples"] = figure_examples(data_dir, data, pred, walled_stem_um(site, cfg), discs, out_dir)
    (Path(out_dir) / "MODEL_FIGURES.json").write_text(json.dumps(record, indent=1) + "\n")
    print(record["fig_model_examples"])


if __name__ == "__main__":
    main(*sys.argv[1:5])
