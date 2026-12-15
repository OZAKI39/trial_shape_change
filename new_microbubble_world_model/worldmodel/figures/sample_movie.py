"""训练数据长什么样：一条典型的变形运行的动画（mp4），带局部放大。汇报用，图上的字是英文，画法同论文里的图。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境；不需要 PyTorch）：
    python -m worldmodel.figures.sample_movie SITE_JSON DATA_DIR OUT_DIR [SEED]
写出 OUT_DIR/sample_run_XXXXXX.mp4 和 OUT_DIR/SAMPLE_MOVIE.json（挑的是哪条运行、按什么规则、图上那个团的几个数）。

一条运行 = 连着的 steps_per_run 步旋钮 = 这么多条训练样本（一步旋钮 + 之前的团 → 之后的团）；一步里只有 6 张画面，
所以动画放整条运行，不是单独一步。动画一路跟着一个团：起始画面里最大的那个；每一步结束时它变成的团里取面积最大的接着跟
（和"主要的团 + 近邻"的样本里记的一样，从 dataset_main_clump.npz 里读）。

SEED 不给时按规则挑（pick_run）：
    1  运行跑完了，这个团 steps_per_run 步都跟得上
    2  起始画面里团的个数、这个团起始时的面积，都在全部运行的中间一半（第 25 到第 75 百分位之间）：画面不太空也不太挤，团不太大也不太小
    3  这个团正好裂开一次、正好有近邻的泡混进来一次，没有和没交给模型的团合并（模型要学的几种变形各有一次）
    4  装得下它一路上的位置的方框（放大的那一块）不碰通道侧壁，也不出画面
    5  符合的运行里，取"形状明显变了的步数"最多的一条：一步里面积或长宽比变了 CLEAR 以上（对数之差）就算；
       并列时取长宽比最大值大的

版面（图例在 a 的左上角，三行一列，下面垫半透明的白底；时刻在 a 的右上角；a、b 里的字和 d 里坐标轴的名字一样大）：
    a  整幅相机画面。描边：蓝 = 跟着的团（这一步开始时的主要的团，和这一步里由它变来的团），浅蓝 = 这一步交给模型的三个近邻
       （和由它们变来的团），灰 = 别的团；黑实线 = 通道侧壁；黑方框 = 放大的那一块。刚裂出来的小块在跟踪程序认它之前
       （连续看到几张画面以后才认）没有描边，样本里也还没有它
    b  方框里的画面放大（相机画面原样，一个像素一个方块，不做平滑）；两条黑色虚线从方框的两个角连到 b 的两个角
    c  这一步的旋钮：16 片的小表盘（指针长短 = 强弱，方向 = 先后），中间是音调和竖通道里最大的声压
    d  整条运行的三条曲线，竖线 = 现在放到哪里，浅灰竖线 = 每一步的开头：音调（图上写 Frequency；一步里 16 片共用一个音调）；
       跟着的团的面积；它的长宽比
画面每 20.4 毫秒一张，按每秒 FRAMES_PER_SECOND 张放。
"""

import json
import sys
from pathlib import Path

import imageio_ffmpeg
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.animation import FFMpegWriter
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from ..datagen import helmet
from ..datagen.samples import device_units
from . import style
from .architecture import DASH, DIAL_HAND, FRAME, INK, KNOB, MAIN, NEIGHBOUR
from .performance import AREA_CLEAR as CLEAR
from .runs import Run, walled_stem_um

HERE = Path(__file__).resolve().parents[2]
FRAMES_PER_SECOND = 10
WIDTH_IN, HEIGHT_IN, DPI = 7.2, 4.65, 800 / 3  # 183 毫米宽的整版图；每英寸这么多点时正好是 1920 × 1240 个像素
MARGIN_UM = 15.0   # 放大的那一块比装下这个团一路上的位置的最小方框每边多留这么多微米
STEP_LINE = "#DDDDDD"
LEGEND_ALPHA = 0.65  # 图例下面的白底有多不透明（1 = 完全盖住画面）
TEXT_PT = 7.0  # a、b 里的字（图例、时刻、比例尺的长度）的字号：和 d 里纵轴、横轴的名字一样大


def follow(data, seed, steps, again=False):
    """跟着一条运行里起始画面最大的那个团：返回每一步它在 data（dataset_main_clump.npz）里是第几行；跟不满 steps 步时返回 None。
    again 为真时不返回 None：跟不上了（这一步以后它找不到了，或者这一步的样本里没有它）就从那以后改跟当时画面里最大的团；
    它找不到的那一步照样记下（那一行的 after_mask 第 0 个是假），画面里没有团的步记 −1。"""
    rows, ident, track = np.flatnonzero(data["seed"] == seed), None, []
    for step in range(steps):
        here = rows[data["step"][rows] == step]
        mine = here[data["clump"][here] == 0] if ident is None else here[data["before_id"][here, 0] == ident]
        if again and len(mine) == 0:
            mine = here[data["clump"][here] == 0]
        if len(mine) == 0 or not data["after_mask"][mine[0], 0]:
            if not again:
                return None
            track.append(int(mine[0]) if len(mine) else -1)
            ident = None
            continue
        track.append(int(mine[0]))
        ident = data["after_id"][mine[0], 0]
    return np.array(track)


def window(data, track):
    """装得下这个团一路上的位置（每一步开始时的它，每一步结束时由它变来的团）的方框：（中心 (沿, 横), 半边长），微米。"""
    after = data["after"][track][data["after_mask"][track]]
    points = np.vstack([data["before"][track, 0, :2], after[:, :2]])
    reach = max(data["before"][track, 0, 3].max(), after[:, 3].max())
    return (points.min(axis=0) + points.max(axis=0)) / 2, float(np.ptp(points, axis=0).max() / 2 + reach / 2 + MARGIN_UM)


def pick_run(data, summary, stem, camera):
    """按规则挑一条运行（规则见本文件开头）。返回（种子, 记进 SAMPLE_MOVIE.json 的几个数）。"""
    steps = max(run["steps_done"] for run in summary["per_run"])
    view_half = camera["shape_px"][1] * camera["um_per_px"] / 2
    first = (data["step"] == 0) & (data["clump"] == 0)  # 每条运行第一步、最大的那个团
    middle = {name: np.percentile(values[first], [25, 75]) for name, values in (("clumps_in_view", data["objects_in_view"]), ("area_um2", data["before"][:, 0, 2]))}
    inside = lambda name, value: middle[name][0] <= value <= middle[name][1]
    followed, fit = 0, []
    for run in summary["per_run"]:
        track = follow(data, run["seed"], steps) if run["status"] == "PASS" and run["steps_done"] == steps else None
        if track is None:
            continue
        followed += 1
        if not (inside("clumps_in_view", data["objects_in_view"][track[0]]) and inside("area_um2", data["before"][track[0], 0, 2])):
            continue
        if data["split"][track].sum() != 1 or data["merge"][track].sum() != 1 or data["merge_with_other"][track].any():
            continue
        centre, half = window(data, track)
        if abs(centre[1]) + half > stem["half_width"] or abs(centre[0] - run["view_centre_y_m"] * 1e6) + half > view_half:
            continue
        before, after = data["before"][track, 0], data["after"][track, 0]
        ratio = lambda numbers: numbers[:, 3] / numbers[:, 4]
        changed = (np.abs(np.log(after[:, 2] / before[:, 2])) > CLEAR) | (np.abs(np.log(ratio(after) / ratio(before))) > CLEAR)
        fit.append((int(changed.sum()), float(ratio(before).max()), run["seed"]))
    changed, ratio, seed = max(fit)
    return seed, dict(runs_followed_all_steps=followed, middle_half={name: [float(v) for v in ends] for name, ends in middle.items()},
                      runs_meeting_the_rule=len(fit), steps_with_clear_shape_change=changed, largest_length_over_width=ratio)


def colours_of(run, frame, start_owner, main, neighbours):
    """这张画面里每个团描什么颜色：{编号: 颜色}。里面有这一步开始时主要的团的泡 → 蓝；没有、但有这一步交给模型的近邻的泡 → 浅蓝。
    另外返回由主要的团变来的团里面积最大的那个在跟踪表里是第几行（曲线画的就是它）。"""
    owner, o = run.owners_at(frame), run.objects
    colours, largest = {}, None
    for row in np.flatnonzero(o["frame"] == frame):
        came = start_owner[owner == o["id"][row]]
        if (came == main).any():
            colours[int(o["id"][row])] = MAIN
            if largest is None or o["area"][row] > o["area"][largest]:
                largest = row
        elif np.isin(came, neighbours).any():
            colours[int(o["id"][row])] = NEIGHBOUR
    return colours, largest


def draw_picture(ax, run, frame, stem, colours, weight, rim, smooth):
    """一张相机画面，不带坐标轴：灰度画面、通道侧壁、每个团的描边（colours 里有的用它的颜色、线宽 weight、下面垫宽出 rim 的白边，
    其余灰色细线）。smooth 为假时一个像素画成一个方块。"""
    left, right, bottom, top = run.extent_um()
    ax.imshow(run.pictures()[frame], cmap="gray", vmin=0, vmax=255, extent=(left, right, bottom, top), interpolation="antialiased" if smooth else "nearest")
    for across in (-stem["half_width"], stem["half_width"]):
        ax.plot([max(left, stem["along_low"]), min(right, stem["along_high"])], [across, across], color=INK, lw=0.6)
    for ident, along, across in run.outlines(frame):
        if ident in colours:
            ax.plot(along, across, color=colours[ident], lw=weight, path_effects=[patheffects.Stroke(linewidth=weight + rim, foreground="white"), patheffects.Normal()])
        else:
            ax.plot(along, across, color=style.OTHER_COLOUR, lw=0.4 * weight)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(True)
        side.set_linewidth(FRAME)
        side.set_color(INK)


def scale_bar(ax, length_um):
    """画面右下角的比例尺，长度写在它上面。"""
    left, right = ax.get_xlim()
    bottom, top = ax.get_ylim()
    x, y = right - 0.05 * (right - left), bottom - 0.07 * (bottom - top)
    ax.plot([x - length_um, x], [y, y], color=INK, lw=1.4, solid_capstyle="butt")
    ax.text(x - length_um / 2, y - 0.025 * (bottom - top), f"{length_um} µm", ha="center", va="bottom", fontsize=TEXT_PT, color=INK)


def leader(ax, start, end):
    """一条"局部放大"的引线（黑色虚线），两头正好落在两个方框的角上；实的、空的一小段的长短略微伸缩，让两头都以实的一小段收尾。"""
    length, (on, off) = np.hypot(*(np.array(end) - start)) * 72.0 / FRAME, DASH  # 引线有几个线宽那么长（图上 1 个单位 = 1 英寸 = 72 磅）
    fit = length / (round((length - on) / (on + off)) * (on + off) + on)
    ax.plot(*np.array([start, end]).T, color=INK, lw=FRAME, ls=(0, (on * fit, off * fit)), dash_capstyle="butt")


def page(run, stem, discs, data, track, path):
    """画这条运行的动画并存成 path；返回放大的那一块的位置和跟着的团的几个数。"""
    steps, per, knobs = run.steps, run.frames_per_step, run.knobs
    centre, half = window(data, track)
    table = device_units(run.objects, run.view_centre_y_m, run.camera)
    left, right, bottom, top = run.extent_um()

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=DPI)
    place = lambda x, y, w, h: fig.add_axes([x / WIDTH_IN, y / HEIGHT_IN, w / WIDTH_IN, h / HEIGHT_IN])
    wide = 4.35
    tall = wide * (bottom - top) / (right - left)
    high = HEIGHT_IN - 0.20                                   # a、b 的上边；字母在它上面
    ax_view, ax_zoom = place(0.08, high - tall, wide, tall), place(WIDTH_IN - 0.08 - tall, high - tall, tall, tall)
    ax_dial = place(0.02, 0.10, 1.26, 1.26 * 2.8 / 2.6)
    curves = 2.40                                             # 三条曲线的左边；它左边写纵轴的名字
    series = [place(curves, 0.36 + k * 0.44, WIDTH_IN - 0.14 - curves, 0.36) for k in (2, 1, 0)]  # 从上到下：音调、面积、长宽比
    over = fig.add_axes([0, 0, 1, 1])                         # 盖在最上面的一层：图例、字母、方框到 b 的引线
    over.set_xlim(0, WIDTH_IN)
    over.set_ylim(0, HEIGHT_IN)
    over.axis("off")

    # 方框的四边换成这张图上的位置（英寸），引线从它右边的两个角连到 b 左边的两个角
    inch = lambda along, across: (0.08 + (along - left) / (right - left) * wide, high - (across - top) / (bottom - top) * tall)
    for across, level in ((centre[1] - half, high), (centre[1] + half, high - tall)):
        leader(over, inch(centre[0] + half, across), (WIDTH_IN - 0.08 - tall, level))
    key = [Line2D([], [], color=colour, lw=1.2, label=label) for label, colour in (("main clump", MAIN), ("neighbour", NEIGHBOUR), ("other clumps", style.OTHER_COLOUR))]
    over.legend(handles=key, loc="upper left", bbox_to_anchor=(0.08 + 0.05, high - 0.05), bbox_transform=over.transData, ncol=1, frameon=True, fancybox=False,
                facecolor="white", framealpha=LEGEND_ALPHA, edgecolor="none", borderpad=0.55, labelspacing=0.4, handletextpad=0.5, handlelength=1.4,
                borderaxespad=0.0, fontsize=TEXT_PT)  # a 的左上角里面：三行一列，下面垫半透明的白底
    for name, x, y in (("a", 0.08, high + 0.04), ("b", WIDTH_IN - 0.08 - tall, high + 0.04), ("c", 0.08, 1.64), ("d", 1.34, 1.64)):
        over.text(x, y, name, fontsize=8, fontweight="bold", ha="left", va="bottom")

    # 每张画面：每个团描什么颜色，曲线用的那个团的面积和长宽比
    colours, area, ratio = [], np.zeros(steps * per + 1), np.zeros(steps * per + 1)
    for frame in range(steps * per + 1):
        step = min(frame // per, steps - 1)
        given = data["before_id"][track[step]]
        chosen, row = colours_of(run, frame, run.owners_at(step * per), given[0], given[1:][data["before_mask"][track[step], 1:]])
        colours.append(chosen)
        area[frame], ratio[frame] = table["area_um2"][row], table["length_um"][row] / table["width_um"][row]

    times = run.times_s
    ax_tone, ax_area, ax_ratio = series
    ax_tone.stairs(knobs["tone_Hz"][:steps] / 1e6, times[::per], color=KNOB, lw=0.9, baseline=None)
    ax_tone.set_ylim(0, 2.9)
    ax_tone.set_yticks([0, 1, 2])
    ax_area.plot(times, area, color=MAIN, lw=0.9)
    ax_ratio.plot(times, ratio, color=MAIN, lw=0.9)
    cursors = []
    for ax, label in zip(series, ("Frequency (MHz)", "Area (µm²)", "Length / width")):
        for start in times[::per]:
            ax.axvline(start, color=STEP_LINE, lw=0.4, zorder=0)
        ax.set_xlim(times[0], times[-1])
        ax.set_ylabel(label, labelpad=2, rotation=0, ha="right", va="center")
        ax.yaxis.set_label_coords(-0.30 / (WIDTH_IN - 0.14 - curves), 0.5)
        ax.tick_params(labelbottom=ax is ax_ratio)
        cursors.append(ax.axvline(0, color=INK, lw=0.8))
    ax_ratio.set_xlabel("Time (s)", labelpad=1)

    writer = FFMpegWriter(fps=FRAMES_PER_SECOND, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "16"])
    with writer.saving(fig, str(path), dpi=DPI):
        for frame in range(steps * per + 1):
            step = min(frame // per, steps - 1)
            ax_view.clear()
            draw_picture(ax_view, run, frame, stem, colours[frame], 0.8, 0.5, smooth=True)
            ax_view.set_xlim(left, right)
            ax_view.set_ylim(bottom, top)
            ax_view.add_patch(Rectangle((centre[0] - half, centre[1] - half), 2 * half, 2 * half, fill=False, edgecolor=INK, lw=FRAME))
            # 时刻写在右上角、比例尺放在左下角，都在侧壁外面的窄条里
            ax_view.text(right - 30, (top - stem["half_width"]) / 2, f"t = {times[frame]:.2f} s", ha="right", va="center", fontsize=TEXT_PT, color=INK)
            ax_view.plot([left + 30, left + 230], [(bottom + stem["half_width"]) / 2] * 2, color=INK, lw=1.4, solid_capstyle="butt")
            ax_view.text(left + 250, (bottom + stem["half_width"]) / 2, "200 µm", va="center", fontsize=TEXT_PT, color=INK)
            ax_zoom.clear()
            draw_picture(ax_zoom, run, frame, stem, colours[frame], 1.3, 1.0, smooth=False)
            ax_zoom.set_xlim(centre[0] - half, centre[0] + half)
            ax_zoom.set_ylim(centre[1] + half, centre[1] - half)
            scale_bar(ax_zoom, 20)
            ax_dial.clear()
            style.dial_ring(ax_dial, discs, knobs["on"][step], knobs["strength"][step], knobs["timing_rad"][step], knobs["tone_Hz"][step], knobs["stem_peak_Pa"][step])
            for hand in ax_dial.lines:
                if hand.get_color() == DIAL_HAND:
                    hand.set_color(KNOB)
            for cursor in cursors:
                cursor.set_xdata([times[frame], times[frame]])
            writer.grab_frame()
    plt.close(fig)
    print("saved", path)
    return dict(zoom_centre_um=[float(v) for v in centre], zoom_half_width_um=half, main_clump_area_um2=[float(area.min()), float(area.max())],
                main_clump_length_over_width=[float(ratio.min()), float(ratio.max())])


def main(site_json, data_dir, out_dir, seed=None):
    style.use_arial()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    site, data_dir, out_dir = json.loads(Path(site_json).read_text()), Path(data_dir), Path(out_dir)
    data, summary = dict(np.load(data_dir / "dataset_main_clump.npz")), json.loads((data_dir / "DATASET.json").read_text())
    cfg = json.loads((HERE / "configs" / "generator.json").read_text())
    stem = walled_stem_um(site, cfg)
    picked = dict(seed=int(seed), how="given on the command line") if seed else None
    if picked is None:
        seed, numbers = pick_run(data, summary, stem, cfg["camera"])
        picked = dict(seed=seed, how="picked by the rule in sample_movie.py", clear_change=CLEAR, **numbers)
    run = Run(data_dir / "runs" / f"run_{picked['seed']:06d}")
    track = follow(data, picked["seed"], run.steps)
    out_dir.mkdir(parents=True, exist_ok=True)
    shown = page(run, stem, helmet.load_discs(HERE / run.cfg["helmet"]["file"]), data, track, out_dir / f"sample_run_{picked['seed']:06d}.mp4")
    record = dict(data_dir=str(data_dir), run=picked, steps=run.steps, frames=len(run.times_s), frames_per_second=FRAMES_PER_SECOND,
                  splits=int(data["split"][track].sum()), merges_with_a_neighbour=int(data["merge"][track].sum()),
                  tones_MHz=[float(v) for v in run.knobs["tone_Hz"][:run.steps] / 1e6], **shown)
    (out_dir / "SAMPLE_MOVIE.json").write_text(json.dumps(record, indent=1) + "\n")
    print("saved", out_dir / "SAMPLE_MOVIE.json")


if __name__ == "__main__":
    main(*sys.argv[1:5])
