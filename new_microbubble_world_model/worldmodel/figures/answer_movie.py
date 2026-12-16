"""模型的答卷动画（mp4）：一条测试运行一步一步放，每一步开始时模型答的"这一步结束时主要的团"画在相机画面上，看团是不是变成那样。
汇报用，图上的字是英文（泡泡团写 cluster）；版面、配色同训练数据的动画（sample_movie.py），多了模型答的椭圆和曲线上模型的点。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境；不需要 PyTorch）：
    python -m worldmodel.figures.answer_movie SITE_JSON DATA_DIR MODEL_DIR OUT_DIR [SEED ...]
MODEL_DIR 里要有 worldmodel.model.check 写的 PREDICTIONS.npz（"主要的团 + 近邻"、带"混进来"出口的模型）。
每条运行一个文件 OUT_DIR/answer_run_XXXXXX.mp4，另写 OUT_DIR/ANSWER_MOVIE.json（挑的是哪几条、按什么规则、每条运行的几个数）。

模型每一步都从相机看到的真实状态出发，只往后答一步（和检验时一样，答案就是 PREDICTIONS.npz 里存的）；不是让它自己一路接着往下答。
动画一路跟着一个团（起始画面里最大的那个，跟法同 sample_movie.follow）。

SEED 不给时按规则挑两条测试运行（挑的时候不看模型答得好不好）：
    1  训练数据的动画挑运行的那套规则（sample_movie.pick_run），只在测试运行里挑：这个团裂开一次、有近邻的泡混进来一次
    2  这个团 steps_per_run 步都跟得上、一路上没有近邻混进来、没有裂开、没有和没交给模型的团合并，放大的那一块不碰侧壁也不出画面；
       符合的运行里取"形状明显变了的步数"最多的一条（并列时取长宽比最大值大的）：只有挪动和变形

版面（图例在 a 的左上角；时刻在 a 的右上角，上面那条引线穿过那里时往左让开）：
    a  整幅相机画面。描边：蓝 = 跟着的团，浅蓝 = 这一步交给模型的三个近邻，灰 = 别的团；橙色椭圆 = 模型在这一步开始时答的
       "这一步结束时由主要的团变来的团"（把握过半的格子）；黑方框 = 放大的那一块
    b  方框里的画面放大（一个像素一个方块）
    c  这一步的旋钮
    d  四条曲线，竖线 = 现在放到哪里：音调；跟着的团的面积；它的长宽比（蓝线 = 相机看到的，随着放映往前画；
       橙点 = 模型答的这一步结束时的值，这一步一开始就点上，取答的团里面积最大的那个）；
       "有近邻会混进来"的把握（紫，三个近邻里最高的那个；浅绿的竖条 = 这一步真有近邻的泡混进来了，这一步放完才画上；
       整条运行都没有近邻混进来时图例里不列这一项）
每一步里：开头那张画面停 HOLD_START 拍（模型刚答完），中间每张 HOLD_MIDDLE 拍，结尾那张停 HOLD_END 拍（对照椭圆和团）；每秒 FRAMES_PER_SECOND 拍。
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
from matplotlib.patches import Ellipse, Patch, Rectangle

from ..datagen import helmet
from ..datagen.samples import device_units
from . import style
from .architecture import DIAL_HAND, FRAME, INK, KNOB, MAIN, MIX, NEIGHBOUR, SLOT, TRUTH
from .runs import Run, walled_stem_um
from .sample_movie import CLEAR, DPI, FRAMES_PER_SECOND, HEIGHT_IN, LEGEND_ALPHA, STEP_LINE, TEXT_PT, WIDTH_IN, colours_of, draw_picture, follow, leader, pick_run, scale_bar, window

HERE = Path(__file__).resolve().parents[2]
HOLD_START, HOLD_MIDDLE, HOLD_END = 5, 1, 6
JOINED = "#BFDCAC"  # d 图里"这一步真有近邻混进来了"的竖条


def pick_plain_run(data, summary, test, stem, camera):
    """规则 2：只有挪动和变形的一条测试运行。返回（种子, 记进 ANSWER_MOVIE.json 的几个数）。"""
    steps = max(run["steps_done"] for run in summary["per_run"])
    view_half = camera["shape_px"][1] * camera["um_per_px"] / 2
    fit = []
    for run in summary["per_run"]:
        track = follow(data, run["seed"], steps) if run["seed"] in test and run["status"] == "PASS" and run["steps_done"] == steps else None
        if track is None or data["split"][track].any() or data["merge"][track].any() or data["merge_with_other"][track].any():
            continue
        centre, half = window(data, track)
        if abs(centre[1]) + half > stem["half_width"] or abs(centre[0] - run["view_centre_y_m"] * 1e6) + half > view_half:
            continue
        before, after = data["before"][track, 0], data["after"][track, 0]
        ratio = lambda numbers: numbers[:, 3] / numbers[:, 4]
        changed = (np.abs(np.log(after[:, 2] / before[:, 2])) > CLEAR) | (np.abs(np.log(ratio(after) / ratio(before))) > CLEAR)
        fit.append((int(changed.sum()), float(ratio(before).max()), run["seed"]))
    changed, ratio, seed = max(fit)
    return seed, dict(runs_meeting_the_rule=len(fit), steps_with_clear_shape_change=changed, largest_length_over_width=ratio)


def ellipse(ax, numbers, weight, rim, colour=SLOT):
    """模型答的一个团：椭圆（不另说就是橙色），下面垫白边。返回画上去的椭圆。"""
    return ax.add_patch(Ellipse(numbers[:2], numbers[3], numbers[4], angle=numbers[5], fill=False, edgecolor=colour, lw=weight,
                         path_effects=[patheffects.Stroke(linewidth=weight + rim, foreground="white"), patheffects.Normal()]))


def page(run, stem, discs, data, pred, track, path):
    """画这条运行的动画并存成 path；返回放大的那一块的位置和图上的几个数。"""
    steps, per, knobs = run.steps, run.frames_per_step, run.knobs
    centre, half = window(data, track)
    table = device_units(run.objects, run.view_centre_y_m, run.camera)
    left, right, bottom, top = run.extent_um()
    times = run.times_s

    # 模型每一步的答案：把握过半的格子；曲线上点的是其中面积最大的那个；"有近邻会混进来"的把握取三个近邻里最高的
    where = {int(row): k for k, row in enumerate(pred["rows"])}
    at = np.array([where[int(row)] for row in track])
    answers = [pred["numbers"][k][pred["sure"][k] > 0.5] for k in at]
    largest = [numbers[numbers[:, 2].argmax()] if len(numbers) else np.full(8, np.nan) for numbers in answers]
    said_area, said_ratio = np.array([numbers[2] for numbers in largest]), np.array([numbers[3] / numbers[4] for numbers in largest])
    given = data["before_mask"][track][:, 1:]
    sure = np.where(given, pred["mix_sure"][at], 0.0).max(axis=1)
    joined = (given & (pred["mixed_true"][at] > 0.5)).any(axis=1)

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=DPI)
    place = lambda x, y, w, h: fig.add_axes([x / WIDTH_IN, y / HEIGHT_IN, w / WIDTH_IN, h / HEIGHT_IN])
    wide = 4.35
    tall = wide * (bottom - top) / (right - left)
    high = HEIGHT_IN - 0.20                                   # a、b 的上边；字母在它上面
    ax_view, ax_zoom = place(0.08, high - tall, wide, tall), place(WIDTH_IN - 0.08 - tall, high - tall, tall, tall)
    ax_dial = place(0.02, 0.10, 1.26, 1.26 * 2.8 / 2.6)
    curves = 2.40                                             # 四条曲线的左边；它左边写纵轴的名字
    series = [place(curves, 0.34 + k * 0.335, WIDTH_IN - 0.14 - curves, 0.265) for k in (3, 2, 1, 0)]  # 从上到下：音调、面积、长宽比、把握
    over = fig.add_axes([0, 0, 1, 1])                         # 盖在最上面的一层：图例、字母、方框到 b 的引线
    over.set_xlim(0, WIDTH_IN)
    over.set_ylim(0, HEIGHT_IN)
    over.axis("off")

    inch = lambda along, across: (0.08 + (along - left) / (right - left) * wide, high - (across - top) / (bottom - top) * tall)
    for across, level in ((centre[1] - half, high), (centre[1] + half, high - tall)):
        leader(over, inch(centre[0] + half, across), (WIDTH_IN - 0.08 - tall, level))
    # 时刻写在 a 右上角侧壁外面的窄条里；方框离 b 远的时候上面那条引线会穿过窄条的右端，这时把时刻往左让到引线进窄条的地方之前
    corner, wall = inch(centre[0] + half, centre[1] - half), inch(right, -stem["half_width"])[1]
    enters = corner[0] + (wall - corner[1]) / (high - corner[1]) * (WIDTH_IN - 0.08 - tall - corner[0])  # 引线越过侧壁那条线的地方（英寸）
    stamp = min(right - 30, left + (enters - 0.08) / wide * (right - left) - 30)
    key = [Line2D([], [], color=colour, lw=1.2, label=label) for label, colour in (("main cluster", MAIN), ("neighbour", NEIGHBOUR), ("other clusters", style.OTHER_COLOUR), ("prediction", SLOT))]
    if joined.any():
        key.append(Patch(facecolor=JOINED, edgecolor="none", label="neighbour joined"))
    over.legend(handles=key, loc="upper left", bbox_to_anchor=(0.08 + 0.05, high - 0.05), bbox_transform=over.transData, ncol=1, frameon=True, fancybox=False,
                facecolor="white", framealpha=LEGEND_ALPHA, edgecolor="none", borderpad=0.55, labelspacing=0.4, handletextpad=0.5, handlelength=1.4,
                borderaxespad=0.0, fontsize=TEXT_PT)
    for name, x, y in (("a", 0.08, high + 0.04), ("b", WIDTH_IN - 0.08 - tall, high + 0.04), ("c", 0.08, 1.64), ("d", 1.34, 1.64)):
        over.text(x, y, name, fontsize=8, fontweight="bold", ha="left", va="bottom")

    # 每张画面相机看到的：跟着的团的面积和长宽比
    area, ratio = np.zeros(steps * per + 1), np.zeros(steps * per + 1)
    for frame in range(steps * per + 1):
        step = min(frame // per, steps - 1)
        ids = data["before_id"][track[step]]
        _, row = colours_of(run, frame, run.owners_at(step * per), ids[0], ids[1:][data["before_mask"][track[step], 1:]])
        area[frame], ratio[frame] = table["area_um2"][row], table["length_um"][row] / table["width_um"][row]

    ax_tone, ax_area, ax_ratio, ax_sure = series
    ends = times[per::per]                                    # 每一步结束的时刻：模型答的值点在这里
    ax_tone.stairs(knobs["tone_Hz"][:steps] / 1e6, times[::per], color=KNOB, lw=0.9, baseline=None)
    ax_tone.set_ylim(0, 2.9)
    ax_tone.set_yticks([0, 1, 2])
    seen = [ax.plot([], [], color=MAIN, lw=0.9)[0] for ax in (ax_area, ax_ratio)]
    said = [ax.plot([], [], "o", ms=2.6, color=SLOT, mec="none", zorder=3)[0] for ax in (ax_area, ax_ratio)]
    for ax, truth, answer in ((ax_area, area, said_area), (ax_ratio, ratio, said_ratio)):
        low, top_value = np.nanmin(np.append(truth, answer)), np.nanmax(np.append(truth, answer))
        ax.set_ylim(low - 0.12 * (top_value - low), top_value + 0.12 * (top_value - low))
    confidence = ax_sure.stairs([], [times[0]], color=MIX, lw=0.9, baseline=None)
    bands = [ax_sure.axvspan(times[step * per], times[(step + 1) * per], color=JOINED, lw=0, visible=False, zorder=0) for step in range(steps)]
    ax_sure.set_ylim(-0.08, 1.08)
    ax_sure.set_yticks([0, 1])
    cursors = []
    for ax, label in zip(series, ("Frequency (MHz)", "Area (µm²)", "Length / width", "Join confidence")):
        for start in times[::per]:
            ax.axvline(start, color=STEP_LINE, lw=0.4, zorder=0)
        ax.set_xlim(times[0], times[-1])
        ax.set_ylabel(label, labelpad=2, rotation=0, ha="right", va="center")
        ax.yaxis.set_label_coords(-0.30 / (WIDTH_IN - 0.14 - curves), 0.5)
        ax.tick_params(labelbottom=ax is ax_sure)
        cursors.append(ax.axvline(0, color=INK, lw=0.8))
    ax_sure.set_xlabel("Time (s)", labelpad=1)

    shots = [(step * per + offset, step, HOLD_START if offset == 0 else HOLD_END if offset == per else HOLD_MIDDLE) for step in range(steps) for offset in range(per + 1)]
    writer = FFMpegWriter(fps=FRAMES_PER_SECOND, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "16"])
    with writer.saving(fig, str(path), dpi=DPI):
        for frame, step, hold in shots:
            ids = data["before_id"][track[step]]
            colours, _ = colours_of(run, frame, run.owners_at(step * per), ids[0], ids[1:][data["before_mask"][track[step], 1:]])
            ax_view.clear()
            draw_picture(ax_view, run, frame, stem, colours, 0.8, 0.5, smooth=True)
            ax_view.set_xlim(left, right)
            ax_view.set_ylim(bottom, top)
            ax_view.add_patch(Rectangle((centre[0] - half, centre[1] - half), 2 * half, 2 * half, fill=False, edgecolor=INK, lw=FRAME))
            ax_view.text(stamp, (top - stem["half_width"]) / 2, f"t = {times[frame]:.2f} s", ha="right", va="center", fontsize=TEXT_PT, color=INK)
            ax_view.plot([left + 30, left + 230], [(bottom + stem["half_width"]) / 2] * 2, color=INK, lw=1.4, solid_capstyle="butt")
            ax_view.text(left + 250, (bottom + stem["half_width"]) / 2, "200 µm", va="center", fontsize=TEXT_PT, color=INK)
            ax_zoom.clear()
            draw_picture(ax_zoom, run, frame, stem, colours, 1.3, 1.0, smooth=False)
            ax_zoom.set_xlim(centre[0] - half, centre[0] + half)
            ax_zoom.set_ylim(centre[1] + half, centre[1] - half)
            scale_bar(ax_zoom, 20)
            for numbers in answers[step]:
                ellipse(ax_view, numbers, 0.8, 0.5)
                ellipse(ax_zoom, numbers, 1.3, 1.0)
            ax_dial.clear()
            style.dial_ring(ax_dial, discs, knobs["on"][step], knobs["strength"][step], knobs["timing_rad"][step], knobs["tone_Hz"][step], knobs["stem_peak_Pa"][step])
            for hand in ax_dial.lines:
                if hand.get_color() == DIAL_HAND:
                    hand.set_color(KNOB)
            for line, values in zip(seen, (area, ratio)):
                line.set_data(times[:frame + 1], values[:frame + 1])
            for points, values in zip(said, (said_area, said_ratio)):
                points.set_data(ends[:step + 1], values[:step + 1])
            confidence.set_data(sure[:step + 1], times[:(step + 2) * per:per])
            for done, band in enumerate(bands):
                band.set_visible(bool(joined[done]) and frame >= (done + 1) * per)
            for cursor in cursors:
                cursor.set_xdata([times[frame], times[frame]])
            for _ in range(hold):
                writer.grab_frame()
    plt.close(fig)
    print("saved", path)
    return dict(zoom_centre_um=[float(v) for v in centre], zoom_half_width_um=half, steps_with_no_answer=int(sum(len(numbers) == 0 for numbers in answers)),
                steps_a_neighbour_joined=[int(step) + 1 for step in np.flatnonzero(joined)], join_confidence=[float(v) for v in sure],
                area_um2=dict(camera_at_step_end=[float(v) for v in area[per::per]], model=[float(v) for v in said_area]),
                length_over_width=dict(camera_at_step_end=[float(v) for v in ratio[per::per]], model=[float(v) for v in said_ratio]))


def main(site_json, data_dir, model_dir, out_dir, *seeds):
    style.use_arial()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    site, data_dir, out_dir = json.loads(Path(site_json).read_text()), Path(data_dir), Path(out_dir)
    data, summary = dict(np.load(data_dir / "dataset_main_clump.npz")), json.loads((data_dir / "DATASET.json").read_text())
    pred = dict(np.load(Path(model_dir) / "PREDICTIONS.npz"))
    cfg = json.loads((HERE / "configs" / "generator.json").read_text())
    stem = walled_stem_um(site, cfg)
    test = set(np.unique(data["seed"][pred["rows"]]).tolist())
    if seeds:
        picked = [dict(seed=int(seed), how="given on the command line") for seed in seeds]
    else:
        first, numbers = pick_run(data, dict(per_run=[run for run in summary["per_run"] if run["seed"] in test]), stem, cfg["camera"])
        second, plain = pick_plain_run(data, summary, test, stem, cfg["camera"])
        picked = [dict(seed=first, how="rule of sample_movie.py among the test runs: one split, one neighbour joining", **numbers),
                  dict(seed=second, how="rule 2 of answer_movie.py: no split, no neighbour joining", **plain)]
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = []
    for one in picked:
        run = Run(data_dir / "runs" / f"run_{one['seed']:06d}")
        track = follow(data, one["seed"], run.steps)
        shown = page(run, stem, helmet.load_discs(HERE / run.cfg["helmet"]["file"]), data, pred, track, out_dir / f"answer_run_{one['seed']:06d}.mp4")
        runs.append(dict(one, steps=run.steps, tones_MHz=[float(v) for v in run.knobs["tone_Hz"][:run.steps] / 1e6], **shown))
    record = dict(data_dir=str(data_dir), model_dir=str(model_dir), test_runs=len(test), frames_per_second=FRAMES_PER_SECOND,
                  hold_frames=dict(start=HOLD_START, middle=HOLD_MIDDLE, end=HOLD_END), clear_change=CLEAR, runs=runs)
    (out_dir / "ANSWER_MOVIE.json").write_text(json.dumps(record, indent=1) + "\n")
    print("saved", out_dir / "ANSWER_MOVIE.json")


if __name__ == "__main__":
    main(*sys.argv[1:])
