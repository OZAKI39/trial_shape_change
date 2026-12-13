"""小步长对照的图。

用法（在本工程根目录，PYTHONPATH 同造样本时一样）：
    python data/20261208_step_size/step_size_figure.py DATA_DIR OUT_DIR
DATA_DIR：step_size_check.py 写出的文件夹；OUT_DIR 写 fig_step_size（PNG + PDF）和 SUMMARY.json（图上的数）。图上：
    a–d  同一个起始状态、同一串旋钮，0.306 秒后的相机画面，小步长各不相同（挑法固定：最大的小步和最细的小步相差最多的那个种子）
    e    有粒子在一个小步里挪了超过自身半径三成的小步占几成（每个种子一个点，线是各种子的中位数）
    f    一步旋钮（0.102 秒）后和三步旋钮（0.306 秒）后，粒子的位置和最细小步那次差多少（每个种子一个点：粒子的第 90 百分位；
         线是各种子的中位数；虚线是相机的一个像素）
    g    各种子 × 3 步旋钮的样本里，分裂、合并、格子数和最细小步那次全都一样的有几条
只用三步旋钮在每种小步长下都跑完的种子（第一步里就有粒子走到有壁段尽头的种子不算）。
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from worldmodel.datagen import camera
from worldmodel.figures import style

HERE = Path(__file__).resolve().parents[2]
BLUE, ORANGE, GREY = "#0072B2", "#E69F00", "#7A7A7A"
SHOWN_US = (31.875, 63.75, 255.0, 510.0)  # 画面那一排用的小步长


def main(data_dir, out_dir):
    style.use_arial()
    data_dir = Path(data_dir)
    results = json.loads((data_dir / "RESULTS.json").read_text())
    cfg = json.loads((HERE / "configs" / "generator.json").read_text())
    steps_us = [round(s * 1e6, 3) for s in results["steps_s"]]
    finest, used = min(steps_us), round(cfg["simulation"]["fixed_step_s"] * 1e6, 3)
    runs = {(row["seed"], round(row["step_s"] * 1e6, 3)): row for row in results["runs"]}
    seeds = [seed for seed in results["seeds"] if all(runs[seed, step]["knob_steps_done"] == results["knob_steps"] for step in steps_us)]
    per_knob = round(cfg["knobs"]["step_s"] / results["frame_s"])

    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 3.9))
    top = fig.add_gridspec(1, 4, left=0.02, right=0.98, top=0.94, bottom=0.71, wspace=0.05)
    bottom = fig.add_gridspec(1, 3, left=0.075, right=0.985, top=0.6, bottom=0.115, wspace=0.42)

    # a–d：相差最多的那个种子，结束时的画面（只画有泡泡团的那一块，四张同一块）
    worst = max(seeds, key=lambda seed: runs[seed, max(steps_us)]["apart_from_finest_um"]["p90"][-1])
    stored = np.load(data_dir / f"positions_{worst:03d}.npz")
    radii, centre_y = stored["radii_m"], float(stored["view_centre_y_m"])
    um = cfg["camera"]["um_per_px"]
    rows_px, cols_px = cfg["camera"]["shape_px"]
    last = {step: stored[f"step_{step:.3f}us"][-1].astype(float) for step in SHOWN_US}
    everything = np.vstack(list(last.values()))
    col = (everything[:, 1] - centre_y) * 1e6 / um + cols_px / 2
    row = everything[:, 0] * 1e6 / um + rows_px / 2
    box = [max(int(col.min()) - 25, 0), min(int(col.max()) + 25, cols_px), max(int(row.min()) - 25, 0), min(int(row.max()) + 25, rows_px)]
    for column, (step, tag) in enumerate(zip(SHOWN_US, "abcd")):
        ax = fig.add_subplot(top[column])
        picture = camera.frames(last[step][None], radii, centre_y, cfg["camera"], worst)[0]
        ax.imshow(picture[box[2]:box[3], box[0]:box[1]], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(True)
        ax.set_title(f"{step:g} µs", pad=3)
        if column == 0:
            bar_px = 100 / um
            ax.plot([20, 20 + bar_px], [box[3] - box[2] - 25] * 2, color="k", lw=1.2, solid_capstyle="butt")
            ax.text(30 + bar_px, box[3] - box[2] - 25, "100 µm", ha="left", va="center", fontsize=6)
        style.letter(ax, tag, dx=0.0, dy=1.01)

    # e：一个小步里挪得最远的粒子挪了它半径的几成
    ax = fig.add_subplot(bottom[0])
    key = "percent_of_small_steps_with_a_particle_above_0p3_radius"
    jumps = np.array([[runs[seed, step][key] for step in steps_us] for seed in seeds])
    for line in jumps:
        ax.plot(steps_us, line, "o", ms=2, color=GREY, mec="none")
    ax.plot(steps_us, np.median(jumps, axis=0), color=BLUE)
    ax.set_xscale("log")
    ax.set_xticks(steps_us, [f"{s:g}" for s in steps_us])
    ax.minorticks_off()
    ax.set_ylim(-3, 100)
    ax.set_xlabel("Small step (µs)")
    ax.set_ylabel("Small steps with a move > 0.3 radius (%)")
    style.letter(ax, "e", dx=-0.2, dy=1.0)

    # f：一步旋钮（0.102 秒）之后，粒子的位置和最细小步那次差多少
    ax = fig.add_subplot(bottom[1])
    coarse = [step for step in steps_us if step != finest]
    for frame, colour, label, shift in ((per_knob, BLUE, "after 0.1 s", 0.96), (-1, ORANGE, "after 0.3 s", 1.04)):
        apart = np.array([[runs[seed, step]["apart_from_finest_um"]["p90"][frame] for step in coarse] for seed in seeds])
        for line in apart:
            ax.plot(np.array(coarse) * shift, line, "o", ms=2, color=colour, mec="none", alpha=0.6)
        ax.plot(coarse, np.median(apart, axis=0), color=colour, label=label)
    ax.axhline(um, color="k", lw=0.6, ls=(0, (4, 2)), label="1 camera pixel")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(coarse, [f"{s:g}" for s in coarse])
    ax.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
    ax.minorticks_off()
    ax.set_xlabel("Small step (µs)")
    ax.set_ylabel(f"Apart from the {finest:g} µs run (µm)")
    ax.legend(loc="lower right", handlelength=1.2, borderaxespad=0.1, labelspacing=0.25)
    style.letter(ax, "f", dx=-0.2, dy=1.0)

    # g：样本说的事（有没有分裂、合并，用了几个格子）和最细小步那次全都一样的有几条
    ax = fig.add_subplot(bottom[2])
    same, total = [], 0
    for step in coarse:
        count = total = 0
        for seed in seeds:
            mine, reference = runs[seed, step], runs[seed, finest]
            for k in range(min(mine["knob_steps_done"], reference["knob_steps_done"])):
                total += 1
                count += all(mine[key][k] == reference[key][k] for key in ("split", "merge", "merge_with_other", "slots_used"))
        same.append(count)
    ax.bar(range(len(coarse)), same, width=0.6, color=BLUE, lw=0)
    for x, count in enumerate(same):
        ax.text(x, count + 0.3, str(count), ha="center", va="bottom", fontsize=6)
    ax.axhline(total, color="k", lw=0.6, ls=(0, (4, 2)))
    ax.set_xticks(range(len(coarse)), [f"{s:g}" for s in coarse])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, total + 3)
    ax.set_xlabel("Small step (µs)")
    ax.set_ylabel(f"Samples same as {finest:g} µs run (of {total})")
    style.letter(ax, "g", dx=-0.2, dy=1.0)

    style.save(fig, out_dir, "fig_step_size")
    plt.close(fig)
    summary = dict(
        seeds=seeds, seeds_left_out=[seed for seed in results["seeds"] if seed not in seeds], shown_seed=worst, finest_step_us=finest, used_step_us=used, samples_compared=total,
        by_step_us={f"{step:g}": dict(
            runs_completed=sum(runs[seed, step]["status"] == "PASS" for seed in seeds),
            move_over_radius_p99_median_over_seeds=float(np.median([runs[seed, step]["moved_over_radius"]["p99"] for seed in seeds])),
            move_over_radius_largest_per_seed=[round(runs[seed, step]["moved_over_radius"]["largest"], 3) for seed in seeds],
            percent_small_steps_above_0p3_radius_per_seed=[round(runs[seed, step]["percent_of_small_steps_with_a_particle_above_0p3_radius"], 2)
                                                           for seed in seeds],
            apart_p90_um_after_one_knob_step_per_seed=[runs[seed, step]["apart_from_finest_um"]["p90"][per_knob] for seed in seeds],
            apart_p90_um_at_end_per_seed=[runs[seed, step]["apart_from_finest_um"]["p90"][-1] for seed in seeds],
            seconds_total=round(sum(runs[seed, step]["seconds"] for seed in seeds), 1),
        ) for step in steps_us},
        samples_same_as_finest=dict(zip([f"{s:g}" for s in coarse], same)),
    )
    (Path(out_dir) / "SUMMARY.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
