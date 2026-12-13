"""几批样本的规律对比：同样的种子（同样的起始状态和旋钮），只有一个设置不同（小步长，或者一组几个泡）。

用法（在本工程根目录，PYTHONPATH 同造样本时一样）：
    python -m worldmodel.figures.compare DATA_A DATA_B [DATA_C …] OUT_DIR
DATA_A、DATA_B…：各批样本的文件夹（各有 runs/、dataset.npz、DATASET.json、batch_*.log）。A 当参照，其余每批和 A 比。
写出 OUT_DIR/fig_compare（PNG + PDF）和 OUT_DIR/COMPARE.json（图上的数）。图上（每批一种颜色）：
    a  有分裂的样本占几成，随音调          b  和 4 个之外的团合并的样本占几成，随音调
    c  泡泡团挪动的快慢（中位数），随音调   d  挪动的快慢随竖通道里最大的声压，分三段音调（每批一种线型）
    e  之后用了几个格子                   f  第一步旋钮（各批起始状态相同）里每个团挪了多远，A 对其余各批
    g  一条跑满的运行用多久，随粒子数       h  每条运行跑完了几步，A 对其余各批
带状范围：把种子有放回地重抽 BOOTSTRAPS 次得到的 2.5 %–97.5 % 范围（各批用同一组重抽的种子）。
"""

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from . import style
from .batch import binned, clump_moves
from .loudness import weighted_percentile

BLUE, ORANGE, GREEN, RED, GREY, PURPLE = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#7A7A7A", "#CC79A7"
COLOURS = {2: (GREY, RED), 3: (GREY, PURPLE, RED)}  # 第一种是 A（参照）
DASHES = ("-", (0, (3, 1.5)), (0, (1, 1)))
DIFFERENCES = (  # 各批之间不同的那个设置：配置里的节、数名、图例标题、标签写法
    ("simulation", "fixed_step_s", "Small step", lambda value: f"{value * 1e6:g} µs"),
    ("start", "bubbles_per_group", "Bubbles per group", lambda value: f"{value:g} per group"),
)
BOOTSTRAPS = 300
TONE_EDGES_MHZ = np.arange(0.075, 2.8, 0.15)
TONE_BANDS_MHZ = ((0.1, 0.65), (0.7, 0.95), (1.0, 1.5), (1.55, 2.45), (2.5, 2.75))
SPEED_BANDS_MHZ = ((0.1, 0.5), (0.5, 1.5), (1.5, 2.8))


def load(data_dir):
    """一批样本：dataset.npz 的各列、DATASET.json、每条运行用的小步长（微秒）、成批跑一共用了多少秒。"""
    data_dir = Path(data_dir)
    data = dict(np.load(data_dir / "dataset.npz"))
    summary = json.loads((data_dir / "DATASET.json").read_text())
    record = json.loads(next(iter(sorted(data_dir.glob("runs/run_*/RUN.json")))).read_text())
    cfg = record["config"]
    wall_s = sum(float(re.findall(r" samples in (\d+) s", log.read_text())[-1]) for log in sorted(data_dir.glob("batch_*.log")))
    return dict(data=data, summary=summary, cfg=cfg, step_us=cfg["simulation"]["fixed_step_s"] * 1e6, wall_s=wall_s,
                tone=data["tone_Hz"] / 1e6)


def name_batches(batches):
    """给每批起标签（batch["label"]）：按它们的配置里不同的那个设置。返回图例的标题。"""
    for section, key, title, text in DIFFERENCES:
        values = [batch["cfg"][section][key] for batch in batches]
        if len(set(values)) > 1:
            for batch, value in zip(batches, values):
                batch["label"] = text(value)
            return title


def rate_by_tone(flag, tone, weight):
    """各音调档里 flag 为真的样本占几成（%），样本按 weight 加权。"""
    out = []
    for a, b in zip(TONE_EDGES_MHZ[:-1], TONE_EDGES_MHZ[1:]):
        inside = (tone >= a) & (tone < b)
        out.append(100 * np.sum(weight[inside] * flag[inside]) / max(np.sum(weight[inside]), 1e-12))
    return np.array(out)


def median_by_tone(value, tone, weight):
    """各音调档里 value 的加权中位数。"""
    out = []
    for a, b in zip(TONE_EDGES_MHZ[:-1], TONE_EDGES_MHZ[1:]):
        inside = (tone >= a) & (tone < b) & (weight > 0)
        out.append(weighted_percentile(value[inside], weight[inside], 50) if inside.sum() >= 3 else np.nan)
    return np.array(out)


def figure_compare(batches, legend_title, out_dir):
    a, others = batches[0], batches[1:]
    colours = COLOURS[len(batches)]
    seeds = np.array(sorted({row["seed"] for batch in batches for row in batch["summary"]["per_run"]}))
    rng = np.random.default_rng(0)
    draws = [np.bincount(rng.integers(0, len(seeds), len(seeds)), minlength=len(seeds)) for _ in range(BOOTSTRAPS)]
    position = {int(seed): k for k, seed in enumerate(seeds)}
    centre = (TONE_EDGES_MHZ[:-1] + TONE_EDGES_MHZ[1:]) / 2
    step_s = a["cfg"]["knobs"]["step_s"]
    for batch in batches:
        d = batch["data"]
        batch["seed_index"] = np.array([position[int(seed)] for seed in d["seed"]])
        move, sample, which = clump_moves(d)
        batch["speed"], batch["move_sample"], batch["move_which"] = move / step_s, sample, which
        # 第一步旋钮里每个团挪了多远：{(种子, 第几个团): 微米}，只有没有分裂合并的
        keep = d["step"][sample] == 0
        batch["first_move"] = {(int(seed), int(i)): float(v) for seed, i, v in zip(d["seed"][sample][keep], which[keep], move[keep])}
        batch["steps_done"] = {row["seed"]: row["steps_done"] for row in batch["summary"]["per_run"]}

    fig, axes = plt.subplots(2, 4, figsize=(style.PAGE_WIDTH_IN, 4.1))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.945, bottom=0.105, wspace=0.5, hspace=0.48)
    numbers = dict(batches=[dict(label=batch["label"], runs=batch["summary"]["runs"], runs_complete=batch["summary"]["runs_complete"],
                                 samples=batch["summary"]["samples"], wall_s=batch["wall_s"],
                                 samples_per_hour=round(3600 * batch["summary"]["samples"] / batch["wall_s"]),
                                 runs_per_hour=round(3600 * batch["summary"]["runs"] / batch["wall_s"])) for batch in batches])

    # a、b：有分裂的、和别的团合并的样本占几成，随音调
    for ax, key, label in ((axes[0, 0], "split", "Samples with a split (%)"), (axes[0, 1], "merge_with_other", "Merged with other clumps (%)")):
        for batch, colour in zip(batches, colours):
            d = batch["data"]
            ones = np.ones(len(d["seed"]))
            spread = np.array([rate_by_tone(d[key], batch["tone"], draw[batch["seed_index"]].astype(float)) for draw in draws])
            ax.fill_between(centre, *np.percentile(spread, [2.5, 97.5], axis=0), color=colour, alpha=0.25, lw=0)
            ax.plot(centre, rate_by_tone(d[key], batch["tone"], ones), color=colour, label=batch["label"])
        ax.set_xlabel("Tone (MHz)")
        ax.set_ylabel(label)
        ax.set_ylim(0, None)
    axes[0, 0].legend(title=legend_title, title_fontsize=6, loc="upper right", handlelength=1.2, borderaxespad=0.0, labelspacing=0.25)

    # c：挪动的快慢（中位数）随音调
    ax = axes[0, 2]
    for batch, colour in zip(batches, colours):
        tone, index = batch["tone"][batch["move_sample"]], batch["seed_index"][batch["move_sample"]]
        spread = np.array([median_by_tone(batch["speed"], tone, draw[index].astype(float)) for draw in draws])
        ax.fill_between(centre, *np.nanpercentile(spread, [2.5, 97.5], axis=0), color=colour, alpha=0.25, lw=0)
        ax.plot(centre, median_by_tone(batch["speed"], tone, np.ones(len(tone))), color=colour)
    ax.set_yscale("log")
    ax.set_yticks([20, 50, 100, 200], ["20", "50", "100", "200"])
    ax.minorticks_off()
    ax.set_xlabel("Tone (MHz)")
    ax.set_ylabel("Median clump speed (µm/s)")

    # d：挪动的快慢随声压，分三段音调（每批一种线型）
    ax = axes[0, 3]
    for batch, dash in zip(batches, DASHES):
        tone = batch["tone"][batch["move_sample"]]
        peak = batch["data"]["stem_peak_Pa"][batch["move_sample"]] / 1e3
        for (low, high), colour in zip(SPEED_BANDS_MHZ, (BLUE, ORANGE, GREEN)):
            inside = (tone >= low) & (tone < high)
            x, mid, _, _ = binned(peak[inside], batch["speed"][inside], np.arange(4, 31, 3.0))
            ax.plot(x, mid, color=colour, ls=dash)
    ax.set_yscale("log")
    ax.set_xlim(4, 31)
    ax.set_xticks([10, 20, 30])
    ax.set_yticks([10, 100], ["10", "100"])
    ax.minorticks_off()
    ax.set_xlabel("Peak pressure in stem (kPa)")
    ax.set_ylabel("Median clump speed (µm/s)")
    ax.set_ylim(None, ax.get_ylim()[1] * 1.5)  # 上面留出放图例的地方
    # 两个图例分开放：颜色（哪段音调）在左上，线型（哪一批）在右下，都不压线
    handles = [Line2D([], [], color=colour, label=f"{low:g}–{high:g} MHz") for (low, high), colour in zip(SPEED_BANDS_MHZ, (BLUE, ORANGE, GREEN))]
    ax.add_artist(ax.legend(handles=handles, loc="upper left", handlelength=1.6, borderaxespad=0.0, labelspacing=0.2, fontsize=5.5))
    handles = [Line2D([], [], color="k", ls=dash, label=batch["label"]) for batch, dash in zip(batches, DASHES)]
    ax.legend(handles=handles, loc="lower right", handlelength=1.6, borderaxespad=0.0, labelspacing=0.2, fontsize=5.5)

    # e：之后用了几个格子
    ax = axes[1, 0]
    width = 0.76 / len(batches)
    for k, (batch, colour) in enumerate(zip(batches, colours)):
        used = batch["data"]["after_mask"].sum(axis=1)
        share = 100 * np.bincount(used, minlength=9)[:9] / len(used)
        ax.bar(np.arange(9) + (k - (len(batches) - 1) / 2) * width, share, width=width - 0.02, color=colour, lw=0)
    ax.set_yscale("log")
    ax.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.minorticks_off()
    ax.set_xticks(range(0, 9, 2))
    ax.set_xlabel("Slots used after")
    ax.set_ylabel("Samples (%)")

    # f：第一步旋钮里每个团挪了多远，A 对其余各批（同一个种子的同一个团，两批都没有分裂合并的）
    ax = axes[1, 1]
    pairs = []
    for other in others:
        shared = sorted(set(a["first_move"]) & set(other["first_move"]))
        pairs.append((np.array([a["first_move"][k] for k in shared]), np.array([other["first_move"][k] for k in shared])))
    low, high = 0.05, max(max(xa.max(), xb.max()) for xa, xb in pairs) * 1.3
    ax.plot([low, high], [low, high], color="k", lw=0.5)
    for (xa, xb), colour in zip(pairs, colours[1:] if len(others) > 1 else (BLUE,)):
        ax.plot(np.maximum(xa, low), np.maximum(xb, low), "o", ms=1.5, color=colour, mec="none", alpha=0.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_xticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.minorticks_off()
    ax.set_aspect("equal")
    other_label = others[0]["label"] if len(others) == 1 else "other batches"
    ax.set_xlabel(f"Move in step 1, {a['label']} (µm)")
    ax.set_ylabel(f"{other_label[0].upper()}{other_label[1:]} (µm)")

    # g：一条跑满的运行用多久，随粒子数
    ax = axes[1, 2]
    for batch, colour in zip(batches, colours):
        rows = [row for row in batch["summary"]["per_run"] if row["steps_done"] == batch["cfg"]["knobs"]["steps_per_run"]]
        ax.plot([row["particles"] for row in rows], [row["seconds"] for row in rows], "o", ms=1.4, color=colour, mec="none", alpha=0.7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([30, 100, 300, 1000], ["30", "100", "300", "1000"])
    ax.set_yticks([10, 100, 1000], ["10", "100", "1000"])
    ax.minorticks_off()
    ax.set_xlabel("Particles in run")
    ax.set_ylabel("Time per full run (s)")

    # h：每条运行跑完了几步，A 对其余各批（点稍微错开，免得全叠在一起）
    ax = axes[1, 3]
    done = []
    for other, colour in zip(others, colours[1:] if len(others) > 1 else (BLUE,)):
        both = sorted(set(a["steps_done"]) & set(other["steps_done"]))
        da, db = np.array([a["steps_done"][s] for s in both]), np.array([other["steps_done"][s] for s in both])
        done.append((da, db))
        jitter = np.random.default_rng(1).uniform(-0.3, 0.3, (2, len(both)))
        ax.plot(da + jitter[0], db + jitter[1], "o", ms=1.5, color=colour, mec="none", alpha=0.5)
    ax.set_xlim(-1, 21)
    ax.set_ylim(-1, 21)
    ax.set_xticks([0, 10, 20])
    ax.set_yticks([0, 10, 20])
    ax.set_aspect("equal")
    ax.set_xlabel(f"Steps completed, {a['label']}")
    ax.set_ylabel(f"{other_label[0].upper()}{other_label[1:]}")

    for ax, tag in zip(axes.ravel(), "abcdefgh"):
        style.letter(ax, tag, dx=-0.3, dy=1.0)
    style.save(fig, out_dir, "fig_compare")
    plt.close(fig)

    # 图上的数：每一批和 A 比。整批和分音调段的比例（B − A 的差带重抽范围）、快慢、第一步的对照、跑完的步数
    def rates(batch, weight, key):
        d = batch["data"]
        flag = d[key] if d[key].ndim == 1 else d[key].any(axis=1)
        out = {"all": 100 * np.sum(weight * flag) / np.sum(weight)}
        for low, high in TONE_BANDS_MHZ:
            inside = (batch["tone"] >= low - 1e-6) & (batch["tone"] <= high + 1e-6)
            out[f"{low:g}-{high:g} MHz"] = 100 * np.sum(weight[inside] * flag[inside]) / np.sum(weight[inside])
        return out

    order = lambda v: np.argsort(np.argsort(v))
    comparisons = []
    for b, (xa, xb), (da, db) in zip(others, pairs, done):
        events = {}
        for key in ("split", "merge", "merge_with_other", "lost"):
            plain = [rates(batch, np.ones(len(batch["data"]["seed"])), key) for batch in (a, b)]
            spread = [[rates(batch, draw[batch["seed_index"]].astype(float), key) for batch in (a, b)] for draw in draws]
            events[key] = {band: dict(a=round(plain[0][band], 2), b=round(plain[1][band], 2),
                                      b_minus_a=round(plain[1][band] - plain[0][band], 2),
                                      b_minus_a_95=[round(float(v), 2) for v in np.percentile([s[1][band] - s[0][band] for s in spread], [2.5, 97.5])])
                           for band in plain[0]}
        speeds = {}
        for low, high in ((0.1, 0.2), (0.55, 0.65), (1.0, 1.1), (1.9, 2.0), (2.65, 2.75)):
            row = []
            for batch in (a, b):
                tone = batch["tone"][batch["move_sample"]]
                inside = (tone >= low - 1e-6) & (tone <= high + 1e-6)
                row.append(float(np.median(batch["speed"][inside])))
            speeds[f"{low:g}-{high:g} MHz"] = dict(a=round(row[0], 1), b=round(row[1], 1), b_over_a=round(row[1] / row[0], 2))
        ratio = xb[(xa > 0.5) & (xb > 0.5)] / xa[(xa > 0.5) & (xb > 0.5)]
        comparisons.append(dict(
            a=a["label"], b=b["label"], events_percent=events, median_speed_um_s=speeds,
            first_step_moves=dict(pairs=len(xa), rank_correlation=round(float(np.corrcoef(order(xa), order(xb))[0, 1]), 3),
                                  pairs_above_half_um=int(len(ratio)),
                                  b_over_a=dict(zip(("p10", "median", "p90"), np.percentile(ratio, [10, 50, 90]).round(2).tolist()))),
            knob_steps_completed=dict(same=int(np.sum(da == db)), b_fewer=int(np.sum(db < da)), b_more=int(np.sum(db > da)), runs=len(da))))
    full = [np.array([row["seconds"] for row in batch["summary"]["per_run"] if row["steps_done"] == batch["cfg"]["knobs"]["steps_per_run"]])
            for batch in batches]
    numbers.update(
        comparisons=comparisons,
        slots_used_percent=[(100 * np.bincount(batch["data"]["after_mask"].sum(axis=1), minlength=9)[:9] / len(batch["data"]["seed"])).round(2).tolist()
                            for batch in batches],
        samples_with_descendants_dropped=[int(batch["data"]["descendants_dropped"].astype(bool).sum()) for batch in batches],
        full_run_seconds=[dict(zip(("p5", "median", "p95"), np.percentile(v, [5, 50, 95]).round(1).tolist())) for v in full],
        stop_reasons=[{reason: sum(str(row["reason"]) == reason for row in batch["summary"]["per_run"])
                       for reason in sorted({str(row["reason"]) for row in batch["summary"]["per_run"]})} for batch in batches],
    )
    return numbers


def main(data_dirs, out_dir):
    style.use_arial()
    batches = [load(data_dir) for data_dir in data_dirs]
    numbers = figure_compare(batches, name_batches(batches), out_dir)
    (Path(out_dir) / "COMPARE.json").write_text(json.dumps(numbers, indent=1, default=float) + "\n")
    print(json.dumps(numbers, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1:-1], sys.argv[-1])
