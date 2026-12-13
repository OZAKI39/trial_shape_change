"""一组几个泡：同样的种子、同样的泡，只有分组的大小不同的几批样本，放在一起看。

用法（在本工程根目录，PYTHONPATH 同造样本时一样）：
    python -m worldmodel.figures.groups DATA_A DATA_B [DATA_C …] OUT_DIR
DATA_A 当参照（一组的泡数最少的那批），其余每批和它比。写出 OUT_DIR/fig_group_size（PNG + PDF）
和 OUT_DIR/GROUP_SIZE.json（图上的数）。分音调的规律对比用 worldmodel.figures.compare（同样的几批）。

图（每批一种颜色，和 fig_compare 相同）：
    a–c  同一个起始状态里同一个大团在相机画面里的样子，每批一张（同一个比例尺）；绿线 = 跟踪程序给的轮廓
    d    同一个起始团在画面里的面积：其余各批对参照（起始时，还没有开声）
    e    交给模型的团在这一步分裂的占几成，按团的面积分档（分裂最多的音调段 1.0–1.5 MHz）
    f    没有分裂合并时挪动的快慢（中位数），按团的面积分档
    g    有分裂的样本占几成，分五段音调
    h    一条跑满的运行用多久，随这条运行里的泡数
e–g 的竖线：把种子有放回地重抽 BOOTSTRAPS 次得到的 2.5 %–97.5 % 范围（各批用同一组重抽的种子）。
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..datagen import camera
from . import style
from .compare import BOOTSTRAPS, COLOURS, TONE_BANDS_MHZ, load, name_batches
from .loudness import weighted_percentile
from .runs import Run
from .sizes import OUTLINE, SPLIT_TONES_HZ, clump_rows, start_clumps

AREA_EDGES_UM2 = (0.0, 300.0, 600.0, 1000.0, 1500.0, 2500.0, np.inf)  # e、f 两格按面积分的几档
SHOWN_BUBBLES = 1500    # a–c 画哪个团：各批都认得清的起始团里，泡数最接近这个数的
SHOWN_HALF_UM = 55.0    # a–c 每张画面画多大一块（中心到边）
SCALE_BAR_UM = 20


def start_areas(data_dir):
    """一批样本里每个认得清的起始团：{(种子, 第几个团): (泡数, 画面里的面积 平方微米)}；以及每条运行里大团切成几块。"""
    areas, pieces, diameters = {}, [], []
    for folder in sorted(Path(data_dir).glob("runs/run_*")):
        if not (folder / "RUN.json").is_file():
            continue
        run = Run(folder)
        for k, bubbles, area in start_clumps(run):
            areas[(run.seed, k)] = (bubbles, area)
        large = run.record["start"]["large_clumps"]
        pieces.extend(np.bincount(run.start["clump"])[:large].tolist())
        diameters.append(2e6 * float(np.median(run.start["radii_m"])))
    return areas, np.array(pieces), np.array(diameters)


def start_picture(data_dir, seed, clump):
    """这条运行起始画面里围着第 clump 个起始团的一块：(灰度小图, 轮廓点列的清单)，坐标是离团中心的微米数。"""
    run = Run(Path(data_dir) / "runs" / f"run_{seed:06d}")
    picture = camera.frames(run.positions_m[:1].astype(float), run.radii_m, run.view_centre_y_m, run.camera, run.seed)[0]
    along, across = run.clump_centre_um(clump, 0)
    left, right, bottom, top = run.extent_um()
    owner = run.owners(0)
    ident = int(np.bincount(owner[run.start["clump"] == clump]).argmax())
    outline = [(x - along, y - across) for number, x, y in run.outlines(0) if number == ident]
    return picture, (left - along, right - along, bottom - across, top - across), outline


def share(flag, weight):
    """flag 为真的占百分之几（按 weight 加权）。"""
    return 100 * float(np.sum(weight * flag) / np.sum(weight)) if np.sum(weight) > 0 else np.nan


def figure_groups(batches, data_dirs, legend_title, out_dir):
    a, others = batches[0], batches[1:]
    colours = COLOURS[len(batches)]
    seeds = np.array(sorted({row["seed"] for batch in batches for row in batch["summary"]["per_run"]}))
    position = {int(seed): k for k, seed in enumerate(seeds)}
    rng = np.random.default_rng(0)
    draws = [np.bincount(rng.integers(0, len(seeds), len(seeds)), minlength=len(seeds)).astype(float) for _ in range(BOOTSTRAPS)]
    for batch, data_dir in zip(batches, data_dirs):
        batch["start_area"], batch["pieces"], batch["diameter_um"] = start_areas(data_dir)
        d = batch["data"]
        batch["seed_index"] = np.array([position[int(seed)] for seed in d["seed"]])
        batch["rows"] = clump_rows(d)

    fig, axes = plt.subplots(2, 4, figsize=(style.PAGE_WIDTH_IN, 4.1))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.945, bottom=0.105, wspace=0.5, hspace=0.48)
    numbers = dict(batches=[dict(label=batch["label"], runs=batch["summary"]["runs"], runs_complete=batch["summary"]["runs_complete"],
                                 samples=batch["summary"]["samples"], wall_s=batch["wall_s"], core_hours=round(batch["summary"]["run_seconds_total"] / 3600, 2),
                                 particles_per_run_p10_p50_p90=np.percentile([row["particles"] for row in batch["summary"]["per_run"]], (10, 50, 90)).round().tolist(),
                                 pieces_per_large_clump_p10_p50_p90=np.percentile(batch["pieces"], (10, 50, 90)).round().tolist(),
                                 particle_diameter_um_median=round(float(np.median(batch["diameter_um"])), 1)) for batch in batches])

    # a–c：同一个起始团在各批画面里的样子
    shared = set.intersection(*[set(batch["start_area"]) for batch in batches])
    shown = min(shared, key=lambda key: abs(a["start_area"][key][0] - SHOWN_BUBBLES))
    for ax, batch, data_dir in zip(axes[0, :3], batches, data_dirs):
        picture, extent, outline = start_picture(data_dir, *shown)
        ax.imshow(picture, cmap="gray", vmin=0, vmax=255, extent=extent, interpolation="nearest")
        for x, y in outline:
            ax.plot(x, y, color=OUTLINE, lw=0.6)
        ax.plot([SHOWN_HALF_UM - 8 - SCALE_BAR_UM, SHOWN_HALF_UM - 8], [SHOWN_HALF_UM - 8, SHOWN_HALF_UM - 8], color="k", lw=1.2, solid_capstyle="butt")
        ax.text(SHOWN_HALF_UM - 8 - SCALE_BAR_UM / 2, SHOWN_HALF_UM - 11, f"{SCALE_BAR_UM} µm", ha="center", va="bottom", fontsize=6)
        ax.text(-SHOWN_HALF_UM + 4, -SHOWN_HALF_UM + 4, batch["label"], ha="left", va="top", fontsize=6)
        ax.set_xlim(-SHOWN_HALF_UM, SHOWN_HALF_UM)
        ax.set_ylim(SHOWN_HALF_UM, -SHOWN_HALF_UM)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
    for ax in axes[0, len(batches):3]:  # 批数不到三批时空着的格子
        ax.axis("off")
    numbers["shown_clump"] = dict(seed=shown[0], clump=shown[1], bubbles=a["start_area"][shown][0],
                                  area_um2=[round(batch["start_area"][shown][1]) for batch in batches])

    # d：同一个起始团的面积，其余各批对参照
    ax = axes[0, 3]
    pairs = []
    for other, colour in zip(others, colours[1:]):
        keys = sorted(set(a["start_area"]) & set(other["start_area"]))
        xa, xb = np.array([a["start_area"][k][1] for k in keys]), np.array([other["start_area"][k][1] for k in keys])
        bubbles = np.array([a["start_area"][k][0] for k in keys])
        ax.plot(xa, xb, "o", ms=1.5, color=colour, mec="none", alpha=0.6, label=other["label"])
        pairs.append(dict(b=other["label"], clumps=len(keys), b_over_a=dict(zip(("p10", "median", "p90"), np.percentile(xb / xa, (10, 50, 90)).round(3).tolist())),
                          b_over_a_median_for_500_bubbles_and_more=round(float(np.median((xb / xa)[bubbles >= 500])), 3)))
    low, high = 30, 6000
    ax.plot([low, high], [low, high], color="k", lw=0.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_xticks([100, 1000], ["100", "1,000"])
    ax.set_yticks([100, 1000], ["100", "1,000"])
    ax.minorticks_off()
    ax.set_aspect("equal")
    ax.set_xlabel(f"Area at start, {a['label']} (µm²)")
    ax.set_ylabel("Larger groups (µm²)")
    ax.legend(loc="upper left", handlelength=0.8, handletextpad=0.3, borderaxespad=0.0, labelspacing=0.25, markerscale=2.5)
    numbers["start_area_same_clump"] = pairs

    # e、f：按团的面积分档——分裂的占几成（1.0–1.5 MHz），挪动的快慢
    bins = list(zip(AREA_EDGES_UM2[:-1], AREA_EDGES_UM2[1:]))
    by_area = []
    for k, (batch, colour) in enumerate(zip(batches, colours)):
        d, rows = batch["data"], batch["rows"]
        in_band = ((d["tone_Hz"] >= SPLIT_TONES_HZ[0]) & (d["tone_Hz"] <= SPLIT_TONES_HZ[1]))[:, None]
        per_clump = np.broadcast_to(batch["seed_index"][:, None], rows["area"].shape)
        moved_seed = batch["seed_index"][rows["moved_sample"]]
        table = []
        for low, high in bins:
            chosen = rows["given"] & in_band & (rows["area"] >= low) & (rows["area"] < high)
            moved = (rows["moved_area"] >= low) & (rows["moved_area"] < high)
            split_spread = [share(rows["split"][chosen], draw[per_clump[chosen]]) for draw in draws]
            speed_spread = [weighted_percentile(rows["speed"][moved], draw[moved_seed[moved]], 50) for draw in draws] if moved.sum() >= 3 else [np.nan]
            table.append(dict(area_um2=[low, high if np.isfinite(high) else None],
                              area_median_um2=round(float(np.median(rows["area"][rows["given"] & (rows["area"] >= low) & (rows["area"] < high)])), 1) if chosen.any() else None,
                              clumps_1p0_to_1p5_MHz=int(chosen.sum()),
                              split_percent_1p0_to_1p5_MHz=round(share(rows["split"][chosen], np.ones(int(chosen.sum()))), 1) if chosen.any() else None,
                              split_percent_95=np.nanpercentile(split_spread, (2.5, 97.5)).round(1).tolist() if chosen.any() else None,
                              clumps_moving=int(moved.sum()),
                              median_speed_um_s=round(float(np.median(rows["speed"][moved])), 1) if moved.sum() >= 3 else None,
                              median_speed_95=np.nanpercentile(speed_spread, (2.5, 97.5)).round(1).tolist() if moved.sum() >= 3 else None))
        by_area.append(dict(label=batch["label"], rows=table))
        nudge = 1.0 + 0.06 * (k - (len(batches) - 1) / 2)  # 各批的点左右稍微错开，竖线不叠在一起
        for ax, value, spread, minimum in ((axes[1, 0], "split_percent_1p0_to_1p5_MHz", "split_percent_95", "clumps_1p0_to_1p5_MHz"),
                                           (axes[1, 1], "median_speed_um_s", "median_speed_95", "clumps_moving")):
            kept = [row for row in table if row[value] is not None and row[minimum] >= 10]
            x = np.array([row["area_median_um2"] for row in kept]) * nudge
            y = np.array([row[value] for row in kept])
            band = np.array([row[spread] for row in kept])
            ax.errorbar(x, y, yerr=[y - band[:, 0], band[:, 1] - y], color=colour, marker="o", ms=2.5, lw=0.8, elinewidth=0.6, label=batch["label"])
    for ax, label in ((axes[1, 0], "Clumps that split, 1.0–1.5 MHz (%)"), (axes[1, 1], "Median clump speed (µm/s)")):
        ax.set_xscale("log")
        ax.set_xticks([100, 300, 1000, 3000], ["100", "300", "1,000", "3,000"])
        ax.minorticks_off()
        ax.set_xlabel("Clump area (µm²)")
        ax.set_ylabel(label)
    axes[1, 0].set_ylim(0, None)
    axes[1, 1].set_yscale("log")
    axes[1, 1].set_yticks([10, 20, 50, 100], ["10", "20", "50", "100"])
    axes[1, 1].minorticks_off()
    axes[1, 1].legend(title=legend_title, title_fontsize=6, loc="upper right", handlelength=1.2, borderaxespad=0.0, labelspacing=0.25)
    numbers["by_clump_area"] = by_area

    # g：有分裂的样本占几成，分五段音调
    ax = axes[1, 2]
    width = 0.76 / len(batches)
    by_band = []
    for k, (batch, colour) in enumerate(zip(batches, colours)):
        d, row = batch["data"], {}
        for n, (low, high) in enumerate(TONE_BANDS_MHZ):
            inside = (batch["tone"] >= low - 1e-6) & (batch["tone"] <= high + 1e-6)
            value = share(d["split"][inside], np.ones(int(inside.sum())))
            spread = np.percentile([share(d["split"][inside], draw[batch["seed_index"][inside]]) for draw in draws], (2.5, 97.5))
            x = n + (k - (len(batches) - 1) / 2) * width
            ax.bar(x, value, width=width - 0.02, color=colour, lw=0)
            ax.plot([x, x], spread, color="k", lw=0.6)
            row[f"{low:g}-{high:g} MHz"] = dict(samples=int(inside.sum()), split_percent=round(value, 1), split_percent_95=spread.round(1).tolist())
        by_band.append(dict(label=batch["label"], bands=row))
    ax.set_xticks(range(len(TONE_BANDS_MHZ)), [f"{low:g}–\n{high:g}" for low, high in TONE_BANDS_MHZ])
    ax.set_xlabel("Tone band (MHz)")
    ax.set_ylabel("Samples with a split (%)")
    numbers["split_by_tone_band"] = by_band

    # 只进数字文件的一张表：交给模型的团里这一步分裂的占几成，按音调段 × 面积档（每批一张）
    table = []
    for batch in batches:
        rows, bands = batch["rows"], {}
        for low, high in TONE_BANDS_MHZ:
            inside = ((batch["tone"] >= low - 1e-6) & (batch["tone"] <= high + 1e-6))[:, None]
            cells = []
            for area_low, area_high in bins:
                chosen = rows["given"] & inside & (rows["area"] >= area_low) & (rows["area"] < area_high)
                cells.append(dict(area_um2=[area_low, area_high if np.isfinite(area_high) else None], clumps=int(chosen.sum()),
                                  split_percent=round(share(rows["split"][chosen], np.ones(int(chosen.sum()))), 1) if chosen.any() else None))
            everything = rows["given"] & inside
            bands[f"{low:g}-{high:g} MHz"] = dict(clumps=int(everything.sum()),
                                                  split_percent=round(share(rows["split"][everything], np.ones(int(everything.sum()))), 1), by_area=cells)
        table.append(dict(label=batch["label"], bands=bands))
    numbers["clumps_that_split_by_tone_band_and_area"] = table

    # h：一条跑满的运行用多久，随这条运行里的泡数
    ax = axes[1, 3]
    for batch, colour in zip(batches, colours):
        rows = [row for row in batch["summary"]["per_run"] if row["steps_done"] == batch["cfg"]["knobs"]["steps_per_run"]]
        ax.plot([row["bubbles"] for row in rows], [row["seconds"] for row in rows], "o", ms=1.5, color=colour, mec="none", alpha=0.7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(150, 15000)
    ax.set_xticks([300, 1000, 3000], ["300", "1,000", "3,000"])
    ax.set_yticks([10, 100, 1000], ["10", "100", "1,000"])
    ax.minorticks_off()
    ax.set_xlabel("Bubbles in run")
    ax.set_ylabel("Time per full run (s)")

    for ax, tag in zip(axes.ravel(), "abcdefgh"):
        style.letter(ax, tag, dx=-0.3 if ax in axes[1] or ax is axes[0, 3] else -0.04, dy=1.0)
    style.save(fig, out_dir, "fig_group_size")
    plt.close(fig)
    return numbers


def main(data_dirs, out_dir):
    style.use_arial()
    batches = [load(data_dir) for data_dir in data_dirs]
    numbers = figure_groups(batches, data_dirs, name_batches(batches), out_dir)
    (Path(out_dir) / "GROUP_SIZE.json").write_text(json.dumps(numbers, indent=1, default=float) + "\n")
    print(json.dumps(numbers, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1:-1], sys.argv[-1])
