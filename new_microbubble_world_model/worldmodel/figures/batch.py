"""一批样本的静态图。

用法（在本工程根目录，PYTHONPATH 同造样本时一样）：
    python -m worldmodel.figures.batch SITE_JSON DATA_DIR OUT_DIR
DATA_DIR：一批样本的文件夹（里面有 runs/、dataset.npz、DATASET.json 和成批跑的记录 batch_*.log）。
OUT_DIR 里写出（每张 PNG + PDF）：
    fig_run       一条运行：开始和结束时的相机画面、两个大团在每一步开始时的样子、每一步的旋钮
    fig_samples   三条样本：之前的泡泡团 → 旋钮 → 之后的泡泡团（平移、分裂、合并各一条）
    fig_lineage   一次"一帧之内的合并"：跟踪程序的编号接不上，按泡的去向才看得出谁并进了谁
    fig_dataset   整批的统计：起始状态、旋钮覆盖、泡泡团的反应、用时
"""

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle

from ..datagen import helmet
from . import style
from .runs import Run, draw_view, walled_stem_um

HERE = Path(__file__).resolve().parents[2]
STRENGTH_MAP = LinearSegmentedColormap.from_list("strength", ["#FFFFFF", "#FDD9B5", "#F28E2B", "#8C2D04"])


def chosen_colours(run, step):
    """这一步交给模型的 4 个泡泡团：{编号: 颜色}。"""
    s = run.samples
    return {int(i): style.CLUMP_COLOURS[k] for k, i in enumerate(s["before_id"][step]) if s["before_mask"][step, k]}


def figure_run(run, stem, discs, out_dir):
    """一条运行的全貌。"""
    steps, per = run.steps, run.frames_per_step
    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 7.0))
    grid = fig.add_gridspec(7, 2, height_ratios=[4.05, 0.62, 0.62, 0.75, 0.6, 1.45, 1.45], hspace=0.42, wspace=0.06,
                            left=0.075, right=0.925, top=0.975, bottom=0.055)
    largest = np.argsort(-np.bincount(run.start["member_clump"]))  # 起始状态里泡最多的团排前面
    # a, b：开始和结束时的画面
    for column, (frame, step, name) in enumerate(((0, 0, "a"), (steps * per, steps - 1, "b"))):
        ax = fig.add_subplot(grid[0, column])
        colours = chosen_colours(run, 0)
        if column == 1:  # 结束时：由开始那 4 个各自的泡现在所在的团，沿用开始时的颜色
            colours = {}
            for k, clump_id in enumerate(run.samples["before_id"][0][run.samples["before_mask"][0]]):
                members = run.owners(0) == clump_id
                for ident in np.unique(run.owners(steps)[members]):
                    if ident > 0:
                        colours.setdefault(int(ident), style.CLUMP_COLOURS[k])
        draw_view(ax, run, frame, stem, colours)
        ax.set_xlabel("Along stem (µm)", labelpad=1)
        if column == 0:
            ax.set_ylabel("Across stem (µm)", labelpad=1)
        else:
            ax.set_yticklabels([])
        ax.text(0.012, 0.965, f"t = {run.times_s[frame]:.2f} s", transform=ax.transAxes, va="top", fontsize=6)
        for clump, tag in zip(largest[:2], "cd"):  # c、d 两条画的是哪两个团
            along, across = run.clump_centre_um(clump, frame)
            ax.text(along + 35, across - 35, tag, fontsize=7, fontweight="bold", ha="left", va="bottom")
        style.letter(ax, name, dx=-0.01)

    # c, d：两个泡泡团在每一步开始时的样子（跟着它的泡走）
    half_um = 45.0
    pictures = run.pictures()
    um = run.camera["um_per_px"]
    half_px = int(round(half_um / um))
    rows, cols = run.camera["shape_px"]
    for row, (clump, name) in enumerate(zip(largest[:2], "cd"), start=1):
        ax = fig.add_subplot(grid[row, :])
        strip = np.full((2 * half_px, (steps + 1) * 2 * half_px), 255, np.uint8)
        for k in range(steps + 1):
            along, across = run.clump_centre_um(clump, k * per)
            col = int(round((along - run.view_centre_y_m * 1e6) / um + cols / 2))
            line = int(round(across / um + rows / 2))
            r0, r1, c0, c1 = line - half_px, line + half_px, col - half_px, col + half_px
            if r0 >= 0 and c0 >= 0 and r1 <= rows and c1 <= cols:
                strip[:, k * 2 * half_px:(k + 1) * 2 * half_px] = pictures[k * per, r0:r1, c0:c1]
        ax.imshow(strip, cmap="gray", vmin=0, vmax=255, extent=(-0.5, steps + 0.5, 1, 0), aspect="auto", interpolation="nearest")
        for k in range(1, steps + 1):
            ax.axvline(k - 0.5, color="white", lw=0.8)
        ax.set_xlim(-0.5, steps + 0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(False)
        ax.text(1.006, 0.5, f"{2 * half_um:.0f} µm", transform=ax.transAxes, fontsize=6, rotation=90, ha="left", va="center")
        style.letter(ax, name, dx=-0.012, dy=0.3)

    knobs = run.knobs
    edges = np.arange(steps + 1)
    # e：音调
    ax_tone = fig.add_subplot(grid[3, :])
    ax_tone.stairs(knobs["tone_Hz"][:steps] / 1e6, edges, color="k", lw=0.9, baseline=None)
    ax_tone.set_ylabel("Tone (MHz)", labelpad=2)
    ax_tone.set_ylim(0, 2.9)
    ax_tone.set_yticks([0, 1, 2])
    style.letter(ax_tone, "e", dx=-0.012)
    # f：这一步竖通道里最大的声压
    ax_peak = fig.add_subplot(grid[4, :])
    ax_peak.bar(edges[:-1] + 0.5, knobs["stem_peak_Pa"][:steps] / 1e3, width=0.6, color="#0072B2", lw=0)
    ax_peak.set_ylim(0, 32)
    ax_peak.set_yticks([0, 30])
    ax_peak.set_ylabel("Peak\n(kPa)", labelpad=2)
    style.letter(ax_peak, "f", dx=-0.012)
    # g：每片的强弱；h：每片的先后
    ax_strength = fig.add_subplot(grid[5, :])
    shown = np.where(knobs["on"][:steps], knobs["strength"][:steps], np.nan).T
    image = ax_strength.imshow(shown, cmap=STRENGTH_MAP, vmin=0, vmax=1, aspect="auto", extent=(0, steps, 16.5, 0.5),
                               interpolation="nearest")
    ax_strength.set_ylabel("Disc", labelpad=2)
    style.letter(ax_strength, "g", dx=-0.012)
    ax_timing = fig.add_subplot(grid[6, :])
    shown = np.where(knobs["on"][:steps], np.degrees(knobs["timing_rad"][:steps]), np.nan).T
    image_timing = ax_timing.imshow(shown, cmap="twilight", vmin=0, vmax=360, aspect="auto", extent=(0, steps, 16.5, 0.5),
                                    interpolation="nearest")
    ax_timing.set_ylabel("Disc", labelpad=2)
    ax_timing.set_xlabel("Knob step", labelpad=1)
    style.letter(ax_timing, "h", dx=-0.012)
    for ax, picture, label, ticks in ((ax_strength, image, "Strength", [0, 0.5, 1]), (ax_timing, image_timing, "Timing (°)", [0, 180, 360])):
        ax.set_facecolor("#EDEDED")  # 关着的那片
        ax.set_yticks([1, 8, 16])
        box = ax.get_position()
        bar = fig.colorbar(picture, cax=fig.add_axes([box.x1 + 0.012, box.y0, 0.01, box.height]), ticks=ticks)
        bar.set_label(label, labelpad=2)
        bar.outline.set_linewidth(0.4)
    for ax in (ax_tone, ax_peak, ax_strength, ax_timing):
        ax.set_xlim(-0.5, steps + 0.5)
        ax.set_xticks(edges[:-1] + 0.5, [str(k + 1) for k in edges[:-1]] if ax is ax_timing else [])
    style.save(fig, out_dir, "fig_run")
    plt.close(fig)


def main_parent(after_from_row):
    """之后的一个团主要由 4 个之中的哪一个变来（序号 0–3）。"""
    return int(np.argmax(after_from_row))


def pick_examples(data):
    """从整批里挑三条样本，各是 (种子, 步)：一条只是挪动，一条分裂，一条合并。挑的规则是固定的，同一批数据挑出同一组。"""
    before, after, share = data["before"], data["after"], data["after_from"]
    quiet = ~(data["split"] | data["merge"] | data["merge_with_other"] | data["lost"].any(axis=1))
    picks = {}
    # 挪动：没有分裂合并，最大的那个团挪得最远（但不超过 150 微米，好让一小块画面装得下）
    best = -1.0
    for n in np.flatnonzero(quiet & data["before_mask"][:, 0] & data["after_mask"][:, 0]):
        slot = int(np.argmax(share[n, :, 0]))
        move = float(np.hypot(*(after[n, slot, :2] - before[n, 0, :2])))
        if best < move < 150.0:
            best, picks["move"] = move, n
    # 分裂：4 个之中的一个变成两个以上的团，第二大的那个越大越好
    best = -1.0
    for n in np.flatnonzero(data["split"] & ~data["merge"] & ~data["merge_with_other"]):
        for i in range(share.shape[2]):
            pieces = np.sort(after[n, share[n, :, i] > 0.5, 2])[::-1]
            if len(pieces) > 1 and pieces[1] > best:
                best, picks["split"] = float(pieces[1]), n
    # 合并：之后的一个团里，来自 4 个之中两个的泡各占两成以上，较小的那一份越大越好
    best = -1.0
    for n in np.flatnonzero(data["merge"] & ~data["split"]):
        second = np.sort(share[n], axis=1)[:, -2].max()
        if second > 0.2 and second > best:
            best, picks["merge"] = float(second), n
    return [(name, int(data["seed"][n]), int(data["step"][n])) for name, n in picks.items()]


def window(s, step, name):
    """一条样本里有事发生的那一块画面：（中心 (沿, 横), 半边长），微米。s：这条运行的样本；name：move、split 或 merge。
    挪动取最大的团，分裂、合并取牵涉到的团。"""
    slots, share = s["after_mask"][step], s["after_from"][step]
    if name == "move":
        involved = [0]
    elif name == "split":
        involved = [int(np.argmax(((share > 0.5) & slots[:, None]).sum(axis=0)))]
    else:
        involved = [int(i) for i in np.flatnonzero(share[int(np.argmax(np.sort(share, axis=1)[:, -2]))] > 0.2)]
    return window_of(s, step, involved)


def window_of(s, step, involved, least=55.0):
    """装得下交给模型的这几个团（involved：序号）和它们这一步之后变成的团的一块画面：（中心 (沿, 横), 半边长），微米。
    least：半边长最小是多少。"""
    slots, share = s["after_mask"][step], s["after_from"][step]
    after_involved = [j for j in np.flatnonzero(slots) if share[j, involved].sum() > 0]
    points = np.vstack([s["before"][step, involved, :2], s["after"][step, after_involved, :2]])
    reach = max(s["before"][step, involved, 3].max(), s["after"][step, after_involved, 3].max(initial=0.0))
    centre = (points.min(axis=0) + points.max(axis=0)) / 2
    half = max(np.ptp(points, axis=0).max() / 2 + 0.75 * reach + 10.0, least)
    return centre, half


def draw_window(ax, run, frame, stem, colours, centre, half, note=None, others=True):
    """把一张相机画面的一小块画到 ax 上：轮廓加粗，带比例尺、边框，左上角写这张画面的时刻（note 给了就改写 note）。
    colours：{编号: 颜色}；others 为假时不在 colours 里的团不描边。"""
    draw_view(ax, run, frame, stem, colours, scale_bar_um=None, others=others)
    for line in ax.lines:
        line.set_linewidth(1.0)
    ax.set_xlim(centre[0] - half, centre[0] + half)
    ax.set_ylim(centre[1] + half, centre[1] - half)
    # 比例尺放右下；通道侧壁正好经过那里时改放右上
    bar = 20 if half < 80 else 50 if half < 150 else 100
    wall_there = any(0.6 * half < across - centre[1] < half for across in (-stem["half_width"], stem["half_width"]))
    bar_across = centre[1] + half * (-0.78 if wall_there else 0.88)
    ax.plot([centre[0] + half * 0.9 - bar, centre[0] + half * 0.9], [bar_across] * 2, color="k", lw=1.2, solid_capstyle="butt")
    ax.text(centre[0] + half * 0.9 - bar / 2, bar_across - half * 0.04, f"{bar} µm", ha="center", va="bottom", fontsize=6)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(True)
        side.set_linewidth(0.5)
    ax.text(0.03, 0.96, note or f"t = {run.times_s[frame]:.3f} s", transform=ax.transAxes, va="top", fontsize=6)


def figure_samples(data_dir, data, stem, discs, out_dir):
    """三条样本：之前 → 旋钮 → 之后，以及"之后的每个团里来自谁的泡占几成"。"""
    examples = pick_examples(data)
    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 2.05 * len(examples) + 0.4))
    grid = fig.add_gridspec(len(examples), 4, width_ratios=[1, 0.82, 1, 0.62], wspace=0.12, hspace=0.12,
                            left=0.035, right=0.985, top=0.9, bottom=0.03)
    for row, ((name, seed, step), tag) in enumerate(zip(examples, "abcdef")):
        run = Run(data_dir / "runs" / f"run_{seed:06d}")
        s, per = run.samples, run.frames_per_step
        used, slots = s["before_mask"][step], s["after_mask"][step]
        share = s["after_from"][step]
        centre, half = window(s, step, name)
        before_colours = {int(i): style.CLUMP_COLOURS[k] for k, i in enumerate(s["before_id"][step]) if used[k]}
        after_colours = {int(s["after_id"][step, j]): style.CLUMP_COLOURS[main_parent(share[j])] for j in np.flatnonzero(slots)}
        for column, (frame, colours, title) in enumerate(((step * per, before_colours, "Before"), ((step + 1) * per, after_colours, "After"))):
            ax = fig.add_subplot(grid[row, 2 * column])
            draw_window(ax, run, frame, stem, colours, centre, half)
            if row == 0:
                fig.text(sum(ax.get_position().intervalx) / 2, 0.972, title, ha="center", va="bottom", fontsize=7)
            if column == 0:
                style.letter(ax, tag, dx=-0.02, dy=0.93)
        ax = fig.add_subplot(grid[row, 1])
        k = run.knobs
        style.dial_ring(ax, discs, k["on"][step], k["strength"][step], k["timing_rad"][step], k["tone_Hz"][step],
                        k["stem_peak_Pa"][step], key=row == 0)
        if row == 0:
            fig.text(sum(ax.get_position().intervalx) / 2, 0.972, "Knobs", ha="center", va="bottom", fontsize=7)
        # 之后的每个团里，来自 4 个之中每一个的泡占几成
        ax = fig.add_subplot(grid[row, 3])
        count, inputs = int(slots.sum()), int(used.sum())
        ax.imshow(share[:count, :inputs], cmap="Greys", vmin=0, vmax=1.6, aspect="equal", extent=(0.5, inputs + 0.5, count + 0.5, 0.5))
        for j in range(count):
            for i in range(inputs):
                if share[j, i] > 0:
                    ax.text(i + 1, j + 1, f"{100 * share[j, i]:.0f}", ha="center", va="center", fontsize=6)
        ax.set_xticks(range(1, inputs + 1))
        ax.set_yticks(range(1, count + 1))
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position("top")
        ax.tick_params(length=0, pad=2)
        ax.tick_params(axis="x", pad=7)
        ax.scatter(range(1, inputs + 1), [0.28] * inputs, marker="s", s=14, c=style.CLUMP_COLOURS[:inputs], lw=0, clip_on=False)
        ax.set_ylabel("Clump after (slot)", labelpad=2)
        ax.set_xlabel("Clump before", labelpad=3)
        ax.set_ylim(8.5, 0.5)
        ax.set_anchor("N")
        for side in ax.spines.values():
            side.set_visible(False)
        if row == 0:
            fig.text(sum(ax.get_position().intervalx) / 2, 0.972, "Share of bubbles (%)", ha="center", va="bottom", fontsize=7)
    style.save(fig, out_dir, "fig_samples")
    plt.close(fig)
    return examples


def pick_fast_merge(data_dir, data, per):
    """挑一条"按泡的去向是合并、跟踪程序却没记成合并"的样本，返回 (种子, 步, 出事的那一帧)；没有就返回 None。

    出事的那一帧 = 这一步里，牵涉到的团当中第一次有编号从画面里消失的那一帧。per：一步旋钮里有几张画面。
    """
    best, found = 0.0, None
    for n in np.flatnonzero(data["merge"]):
        share = data["after_from"][n]
        second = float(np.sort(share, axis=1)[:, -2].max())
        if second <= max(best, 0.2):
            continue
        seed, step = int(data["seed"][n]), int(data["step"][n])
        objects = np.load(data_dir / "runs" / f"run_{seed:06d}" / "objects.npz")
        events = json.loads(str(objects["events"]))
        if any(e["type"] == "merge" and step * per < e["frame"] <= (step + 1) * per for e in events):
            continue
        slot = int(np.argmax(np.sort(share, axis=1)[:, -2]))
        ids = data["before_id"][n][share[slot] > 0.2]
        for frame in range(step * per + 1, (step + 1) * per + 1):
            if not set(ids) <= set(objects["id"][objects["frame"] == frame]):
                best, found = second, (seed, step, frame)
                break
    return found


def figure_lineage(data_dir, data, stem, frames_per_step, out_dir):
    """为什么"谁由谁变来"按泡的去向定：两个团在一帧之内并到一起时，跟踪程序的编号接不上。"""
    found = pick_fast_merge(data_dir, data, frames_per_step)
    if found is None:
        return None
    seed, step, frame = found
    run = Run(data_dir / "runs" / f"run_{seed:06d}")
    s = run.samples
    share = s["after_from"][step]
    slot = int(np.argmax(np.sort(share, axis=1)[:, -2]))
    involved = np.flatnonzero(share[slot] > 0.2)
    colours = {int(s["before_id"][step, i]): style.CLUMP_COLOURS[i] for i in involved}
    owner = run.owners(step)
    mine = np.isin(owner, list(colours))
    points = np.vstack([run.positions_m[f][mine][:, [1, 0]] * 1e6 for f in (frame - 1, frame)])
    centre = (points.min(axis=0) + points.max(axis=0)) / 2
    half = max(np.ptp(points, axis=0).max() / 2 + 25.0, 45.0)
    fig, axes = plt.subplots(1, 3, figsize=(style.PAGE_WIDTH_IN, 2.55))
    fig.subplots_adjust(left=0.03, right=0.99, top=0.9, bottom=0.03, wspace=0.06)
    panels = ((frame - 1, "tracker"), (frame, "tracker"), (frame, "bubbles"))
    for ax, (shown, kind), tag in zip(axes, panels, "abc"):
        draw_view(ax, run, shown, stem, {}, scale_bar_um=None)
        for line in ax.lines:
            line.set_color("k")
            line.set_linewidth(0.7)
        if kind == "tracker":  # 跟踪程序给的编号
            for ident, along, across in run.outlines(shown):
                if abs(along.mean() - centre[0]) < half and abs(across.mean() - centre[1]) < half:
                    ax.text(along.max() + 2, across.min() - 1, str(ident), fontsize=7, ha="left", va="bottom")
        else:  # 每个粒子按它在这一步开始时属于哪个团上色
            for position, radius, was in zip(run.positions_m[shown], run.radii_m, owner):
                ax.add_patch(Circle((position[1] * 1e6, position[0] * 1e6), radius * 1e6, lw=0,
                                    facecolor=colours.get(int(was), style.OTHER_COLOUR), alpha=0.9))
        ax.set_xlim(centre[0] - half, centre[0] + half)
        ax.set_ylim(centre[1] + half, centre[1] - half)
        ax.plot([centre[0] + half * 0.9 - 20, centre[0] + half * 0.9], [centre[1] + half * 0.88] * 2, color="k", lw=1.2,
                solid_capstyle="butt")
        ax.text(centre[0] + half * 0.9 - 10, centre[1] + half * 0.84, "20 µm", ha="center", va="bottom", fontsize=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(True)
        ax.text(0.03, 0.96, f"t = {run.times_s[shown] * 1e3:.1f} ms", transform=ax.transAxes, va="top", fontsize=6)
        ax.set_title("Tracker numbers" if kind == "tracker" else "Bubbles coloured by clump before", pad=3)
        style.letter(ax, tag, dx=0.0, dy=1.01)
    style.save(fig, out_dir, "fig_lineage")
    plt.close(fig)
    return dict(seed=seed, step=step + 1, frame=frame)


def binned(x, y, edges, low=10, high=90):
    """把 y 按 x 分箱，返回（箱中心, 中位数, 低分位, 高分位），不到 3 个数的箱是 nan。"""
    centre, rows = (edges[:-1] + edges[1:]) / 2, []
    for a, b in zip(edges[:-1], edges[1:]):
        inside = y[(x >= a) & (x < b)]
        rows.append(np.percentile(inside, [50, low, high]) if len(inside) >= 3 else [np.nan] * 3)
    return (centre, *np.array(rows).T)


def clump_moves(data):
    """交给模型的每个团这一步挪了多远（微米）：只看没有分裂合并、还找得到的团。
    返回（挪的距离, 它在第几条样本, 它是 4 个之中的第几个）。"""
    quiet = ~(data["split"] | data["merge"] | data["merge_with_other"])
    move, sample, which = [], [], []
    for i in range(data["before"].shape[1]):
        slot = np.argmax(data["after_from"][:, :, i], axis=1)
        rows = np.flatnonzero(quiet & data["before_mask"][:, i] & ~data["lost"][:, i])
        delta = data["after"][rows, slot[rows], :2] - data["before"][rows, i, :2]
        move.append(np.hypot(delta[:, 0], delta[:, 1]))
        sample.append(rows)
        which.append(np.full(len(rows), i))
    return np.concatenate(move), np.concatenate(sample), np.concatenate(which)


def figure_dataset(data_dir, data, summary, cfg, out_dir):
    """整批的统计，三行：起始状态和旋钮；泡泡团的反应；提前结束和用时。"""
    runs = summary["per_run"]
    tones = helmet.tones_Hz(cfg["knobs"])
    tone_edges = np.append(tones - 25e3, tones[-1] + 25e3) / 1e6
    tone_MHz = data["tone_Hz"] / 1e6
    blue, orange, green, red = "#0072B2", "#E69F00", "#009E73", "#D55E00"
    fig, axes = plt.subplots(3, 4, figsize=(style.PAGE_WIDTH_IN, 5.6))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.965, bottom=0.07, wspace=0.48, hspace=0.5)

    # a：起始画面里泡泡团的面积（交给模型的 4 个、其余的）
    first = data["step"] == 0
    ax = axes[0, 0]
    edges = np.logspace(1.3, 3.3, 33)
    chosen = data["before"][first][:, :, 2][data["before_mask"][first]]
    others = []
    for row in runs:
        if row["steps_done"] > 0:
            o = np.load(data_dir / "runs" / f"run_{row['seed']:06d}" / "objects.npz")
            area = np.sort(o["area"][o["frame"] == 0])[::-1] * cfg["camera"]["um_per_px"] ** 2
            others.extend(area[cfg["samples"]["clumps_in"]:])
    ax.hist(others, bins=edges, color=style.OTHER_COLOUR, alpha=0.8, lw=0, label="others")
    ax.hist(chosen, bins=edges, color=blue, alpha=0.8, lw=0, label="4 largest")
    ax.set_xscale("log")
    ax.set_xlabel("Clump area at start (µm²)")
    ax.set_ylabel("Clumps")
    ax.set_ylim(0, 1.3 * ax.get_ylim()[1])
    ax.legend(loc="upper left", handlelength=0.8, borderaxespad=0.1, labelspacing=0.25, ncol=2, columnspacing=0.8)

    # b：起始画面里有几个泡泡团
    ax = axes[0, 1]
    seen = data["objects_in_view"][first]
    ax.hist(seen, bins=np.arange(0.5, seen.max() + 1.5), color=blue, lw=0)
    ax.set_xlabel("Clumps in view at start")
    ax.set_ylabel("Runs")

    # c：每个音调有多少条样本
    ax = axes[0, 2]
    ax.hist(tone_MHz, bins=tone_edges, color=blue, lw=0)
    ax.set_xlabel("Tone (MHz)")
    ax.set_ylabel("Samples")

    # d：每一步竖通道里最大的声压
    ax = axes[0, 3]
    ax.hist(data["stem_peak_Pa"] / 1e3, bins=np.arange(0, 31.5, 1.0), color=blue, lw=0)
    ax.set_xlabel("Peak pressure in stem (kPa)")
    ax.set_ylabel("Samples")
    ax.set_xticks([0, 10, 20, 30])

    # 每个交给模型的团这一步挪了多远：只看没有分裂合并、还找得到的
    move, rows, _ = clump_moves(data)
    move_tone, move_peak = tone_MHz[rows], data["stem_peak_Pa"][rows] / 1e3
    speed = move / cfg["knobs"]["step_s"]  # µm/s

    # e：挪动的快慢随音调
    ax = axes[1, 0]
    coarse = np.arange(0.075, 2.8, 0.15)
    x, mid, low, high = binned(move_tone, speed, coarse)
    ax.fill_between(x, low, high, color=blue, alpha=0.2, lw=0)
    ax.plot(x, mid, color=blue)
    ax.set_yscale("log")
    ax.set_xlabel("Tone (MHz)")
    ax.set_ylabel("Clump speed (µm/s)")

    # f：挪动的快慢随声压，分三段音调
    ax = axes[1, 1]
    for (a, b), colour in zip(((0.1, 0.5), (0.5, 1.5), (1.5, 2.8)), (blue, orange, green)):
        band = (move_tone >= a) & (move_tone < b)
        x, mid, _, _ = binned(move_peak[band], speed[band], np.arange(4, 31, 3.0))
        ax.plot(x, mid, color=colour, label=f"{a:g}–{b:g}")
    ax.set_yscale("log")
    ax.set_xlim(4, 31)
    ax.set_xticks([10, 20, 30])
    ax.set_xlabel("Peak pressure in stem (kPa)")
    ax.set_ylabel("Median speed (µm/s)")
    ax.legend(title="Tone (MHz)", title_fontsize=6, loc="lower right", handlelength=1.2, borderaxespad=0.1, labelspacing=0.25)

    # g：各种事情发生的比例随音调
    ax = axes[1, 2]
    kinds = (("split", data["split"], red), ("merge", data["merge"], blue),
             ("merge + others", data["merge_with_other"], green), ("lost", data["lost"].any(axis=1), style.OTHER_COLOUR))
    centre = (coarse[:-1] + coarse[1:]) / 2
    for label, flag, colour in kinds:
        rate = [flag[(tone_MHz >= a) & (tone_MHz < b)].mean() * 100 for a, b in zip(coarse[:-1], coarse[1:])]
        ax.plot(centre, rate, color=colour, label=label)
    ax.set_xlabel("Tone (MHz)")
    ax.set_ylabel("Samples with event (%)")
    ax.set_ylim(0, 1.45 * ax.get_ylim()[1])
    ax.legend(loc="upper right", handlelength=1.0, borderaxespad=0.0, labelspacing=0.2, ncol=2, columnspacing=0.6,
              fontsize=5.5, handletextpad=0.4)

    # h：之后用了几个格子
    ax = axes[1, 3]
    used = data["after_mask"].sum(axis=1)
    ax.hist(used, bins=np.arange(-0.5, 9.5), color=blue, lw=0)
    ax.set_yscale("log")
    ax.set_xticks(range(0, 9, 2))
    ax.set_xlabel("Slots used after")
    ax.set_ylabel("Samples")

    # i：每条运行跑完了几步，按画面位置
    ax = axes[2, 0]
    centre_mm = np.array([row["view_centre_y_m"] for row in runs]) * 1e3
    done = np.array([row["steps_done"] for row in runs])
    full = done == cfg["knobs"]["steps_per_run"]
    ax.plot(centre_mm[full], done[full], "o", ms=1.6, color=blue, mec="none")
    ax.plot(centre_mm[~full], done[~full], "o", ms=1.6, color=red, mec="none")
    ax.set_xlabel("View centre along stem (mm)")
    ax.set_ylabel("Knob steps completed")
    ax.set_ylim(-1, 21)
    ax.set_yticks([0, 10, 20])

    # j：一条运行用多久，按粒子数
    ax = axes[2, 1]
    particles = np.array([row["particles"] for row in runs])
    seconds = np.array([row["seconds"] for row in runs])
    ax.plot(particles[full], seconds[full], "o", ms=1.6, color=blue, mec="none")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([30, 100, 300], ["30", "100", "300"])
    ax.set_yticks([30, 100, 300, 1000], ["30", "100", "300", "1000"])
    ax.minorticks_off()
    ax.set_xlabel("Particles in run")
    ax.set_ylabel("Time per full run (s)")

    # k：一个仿真小步各部分用多久，按粒子数
    ax = axes[2, 2]
    parts = (("field", "field", blue), ("lookup", "response", orange), ("coupling", "coupling", green), ("contact", "contact", red))
    has = np.array([bool(row["step_ms"]) for row in runs])
    edges = np.logspace(np.log10(max(particles[has].min(), 8)), np.log10(particles[has].max() + 1), 9)
    for label, key, colour in parts:
        ms = np.array([row["step_ms"].get(key, np.nan) if row["step_ms"] else np.nan for row in runs])
        x, mid, _, _ = binned(particles[has], ms[has], edges)
        ax.plot(np.sqrt(edges[:-1] * edges[1:]), mid, color=colour, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([30, 100, 300], ["30", "100", "300"])
    ax.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
    ax.minorticks_off()
    ax.set_xlabel("Particles in run")
    ax.set_ylabel("Time per fixed step (ms)")
    ax.legend(loc="upper left", handlelength=1.2, borderaxespad=0.1, labelspacing=0.25)

    # l：样本数随时间（成批跑的记录）
    ax = axes[2, 3]
    total, offset = [], 0.0
    for log in sorted(data_dir.glob("batch_*.log")):
        rows = re.findall(r"; (\d+) samples in (\d+) s", log.read_text())
        base = total[-1][1] if total else 0
        total.extend((offset + float(sec) / 60, base + int(count)) for count, sec in rows)
        offset = total[-1][0] if total else 0.0
    total = np.array(total)
    ax.plot(total[:, 0], total[:, 1] / 1e3, color=blue)
    ax.set_xlabel("Server time (min)")
    ax.set_ylabel("Samples (thousands)")
    ax.set_xlim(0, None)
    ax.set_ylim(0, None)

    for ax, tag in zip(axes.ravel(), "abcdefghijkl"):
        style.letter(ax, tag, dx=-0.27, dy=1.0)
    style.save(fig, out_dir, "fig_dataset")
    plt.close(fig)


def main(site_json, data_dir, out_dir):
    style.use_arial()
    site = json.loads(Path(site_json).read_text())
    data_dir = Path(data_dir)
    cfg = json.loads((HERE / "configs" / "generator.json").read_text())
    stem = walled_stem_um(site, cfg)
    discs = helmet.load_discs(HERE / cfg["helmet"]["file"])
    summary = json.loads((data_dir / "DATASET.json").read_text())
    data = dict(np.load(data_dir / "dataset.npz"))
    # fig_run 用"跑完 20 步、分裂合并最多"的那条运行
    full = [row for row in summary["per_run"] if row["steps_done"] == cfg["knobs"]["steps_per_run"]]
    busiest = max(full, key=lambda row: (data["split"] | data["merge"])[data["seed"] == row["seed"]].sum())
    figure_run(Run(data_dir / "runs" / f"run_{busiest['seed']:06d}"), stem, discs, out_dir)
    examples = figure_samples(data_dir, data, stem, discs, out_dir)
    sim = cfg["simulation"]
    frames_per_step = round(cfg["knobs"]["step_s"] / sim["fixed_step_s"]) // sim["save_every_steps"]
    lineage = figure_lineage(data_dir, data, stem, frames_per_step, out_dir)
    figure_dataset(data_dir, data, summary, cfg, out_dir)
    picked = dict(fig_run_seed=busiest["seed"], fig_samples=[dict(kind=k, seed=s, step=n + 1) for k, s, n in examples],
                  fig_lineage=lineage)
    (Path(out_dir) / "FIGURES.json").write_text(json.dumps(picked, indent=1) + "\n")
    print(picked)


if __name__ == "__main__":
    main(*sys.argv[1:4])
