"""模型的答卷动画（mp4）：测试运行一步一步放，每一步把模型事先答的"这一步结束时的泡泡团"画在相机画面上，看泡泡团是不是走到那里。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境；不需要 PyTorch）：
    python -m worldmodel.figures.model_movie SITE_JSON DATA_DIR MODEL_DIR OUT_DIR [SEED ...]
MODEL_DIR 里要有 worldmodel.model.check 写的 PREDICTIONS.npz。SEED：测试运行的种子；不给时按规则挑两条：
    挪得多的一条  真实挪动超过 MOVED_CLEAR_UM 的团（只数没有分裂合并的步）最多的那条
    裂得多的一条  泡泡团变多了的步数最多的那条（并列时取挪得多的）
每条运行一个文件 OUT_DIR/model_run_XXXXXX.mp4（版面由同一个函数画，方便互相对照），另写 OUT_DIR/MODEL_MOVIE.json。

模型每一步都从相机看到的真实状态出发，只往后答一步（和检验时一样）；不是让它自己一路接着往下答。
版面：
    a  整幅相机画面，绿 = 相机此刻描的轮廓；编了号的方框 = 下面四个小窗看的地方
    b  四个小窗，各跟着这一步交给模型的一个泡泡团（同一个团一直留在同一个小窗）：
       深灰虚线 = 这一步开始时相机描的轮廓（"猜它不动"就是它），绿 = 相机此刻描的轮廓，
       橙色椭圆 = 模型在这一步开始时答的"这一步结束时"的团（把握过半是实线；把握在 FAINT 到一半之间是虚线，上方写把握），黑实线 = 通道侧壁
    c  每一步的音调
    d  每一步结束时位置差的中位数：模型（橙）、"猜它不动"（灰）
    e  每一步模型对"泡泡团变多了"的把握（橙）；浅绿的竖条 = 这一步相机数到的泡泡团真的变多了
每一步里：开头那张画面停 HOLD_START 拍，中间每张 HOLD_MIDDLE 拍，结尾那张停 HOLD_END 拍（好对照橙色和绿色）；每秒 FRAMES_PER_SECOND 拍。
"""

import json
import sys
from pathlib import Path

import imageio_ffmpeg
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from . import style
from .batch import draw_window
from .deformation import count_confidence, quiet_clumps
from .performance import DARK, DASH, FAINT, GREEN, GREY, ORANGE, answers_for, draw_answers, window_for
from .runs import Run, draw_view, walled_stem_um

FRAMES_PER_SECOND = 10
HOLD_START, HOLD_MIDDLE, HOLD_END = 4, 2, 12
MOVED_CLEAR_UM = 5.0     # 挑"挪得多的一条"时，挪了这么多以上的团才数
LIGHT_GREEN = "#BFE6DA"  # e 图里"真的变多了"的竖条


def pick_runs(data, pred):
    """按规则挑两条测试运行：[(名字, 种子, 这条运行的几个数)]。"""
    rows = pred["rows"]
    seed = data["seed"][rows]
    quiet, more = quiet_clumps(pred, data), count_confidence(pred, data)["more"]
    far = np.hypot(quiet["seen"]["move along"], quiet["seen"]["move across"])
    runs = np.unique(seed)
    moved = np.array([(far[seed[quiet["sample"]] == run] > MOVED_CLEAR_UM).sum() for run in runs])
    split = np.array([more[seed == run].sum() for run in runs])
    most_moved, most_split = int(np.argmax(moved)), int(np.lexsort((-moved, -split))[0])
    return [(name, int(runs[k]), dict(clumps_moved_clearly=int(moved[k]), steps_with_more_clumps=int(split[k])))
            for name, k in (("most moves", most_moved), ("most splits", most_split))]


def windows_of_clumps(s, steps):
    """每一步交给模型的团各放在哪个小窗：同一个团（跟踪编号相同）留在原来的小窗，新来的补空位。
    返回（步 × 小窗）：这个小窗这一步看的是交给模型的第几个团（−1 = 空着）。"""
    held, place = [None] * s["before_mask"].shape[1], []
    for step in range(steps):
        given = [int(i) for i, there in zip(s["before_id"][step], s["before_mask"][step]) if there]
        held = [ident if ident in given else None for ident in held]
        for ident in given:
            if ident not in held:
                held[held.index(None)] = ident
        order = [int(i) for i in s["before_id"][step]]
        place.append([order.index(ident) if ident is not None else -1 for ident in held])
    return np.array(place)


def page(run, stem, data, pred, path):
    """画一条测试运行的动画并存成 path；返回这条运行每一步的几个数。"""
    rows = pred["rows"]
    steps, per, s, knobs = run.steps, run.frames_per_step, run.samples, run.knobs
    mine = np.flatnonzero(data["seed"][rows] == run.seed)
    sample_of = {int(data["step"][rows[n]]): int(n) for n in mine}  # 第几步 → 第几条测试样本
    count = count_confidence(pred, data)
    each = np.array([sample_of[step] for step in range(steps)])
    error = np.array([[np.median(pred[f"{name}_apart_um"][(pred[f"{name}_sample"] == n) & pred[f"{name}_shared"]]) for name in ("model", "still")] for n in each])
    place = windows_of_clumps(s, steps)

    fig = plt.figure(figsize=(9.6, 6.1), dpi=200)
    upper = fig.add_gridspec(3, 2, width_ratios=[1.62, 1], left=0.065, right=0.985, top=0.925, bottom=0.475, wspace=0.2, hspace=0.32)
    lower = fig.add_gridspec(1, place.shape[1], left=0.065, right=0.985, top=0.405, bottom=0.02, wspace=0.05)
    ax_view = fig.add_subplot(upper[:, 0])
    ax_tone, ax_error, ax_more = (fig.add_subplot(upper[k, 1]) for k in range(3))
    zooms = [fig.add_subplot(lower[0, k]) for k in range(place.shape[1])]

    edges = np.arange(steps + 1)
    ax_tone.stairs(knobs["tone_Hz"][:steps] / 1e6, edges, color="k", lw=0.9, baseline=None)
    ax_tone.set_ylabel("Tone (MHz)", labelpad=2)
    ax_tone.set_ylim(0, 2.9)
    ax_tone.set_yticks([0, 1, 2])
    for column, (colour, label) in enumerate(((ORANGE, "model"), (GREY, "no change"))):
        ax_error.plot(edges[:-1] + 0.5, error[:, column], color=colour, marker="o", ms=2.2, lw=0.8, label=label)
    ax_error.set_ylabel("Position error,\nmedian (µm)", labelpad=2)
    ax_error.set_ylim(0, None)
    ax_error.legend(loc="upper left", ncol=2, handlelength=1.4, columnspacing=1.0, borderaxespad=0.1, bbox_to_anchor=(0.0, 1.32))
    for step in np.flatnonzero(count["more"][each]):
        ax_more.add_patch(Rectangle((step, 0), 1, 100, facecolor=LIGHT_GREEN, edgecolor="none"))
    ax_more.plot(edges[:-1] + 0.5, 100 * count["sure_more"][each], color=ORANGE, marker="o", ms=2.2, lw=0.8)
    ax_more.set_ylabel("Confidence in\nmore clumps (%)", labelpad=2)
    ax_more.set_ylim(0, 100)
    ax_more.set_xlabel("Knob step", labelpad=1)
    ax_more.set_xticks(edges[:-1:2] + 0.5, [str(k + 1) for k in edges[:-1:2]])
    ax_more.legend(handles=[Line2D([], [], color=ORANGE, marker="o", ms=2.2, lw=0.8, label="model"), Patch(facecolor=LIGHT_GREEN, label="more clumps (camera)")],
                   loc="upper left", ncol=2, handlelength=1.4, columnspacing=1.0, borderaxespad=0.1, bbox_to_anchor=(0.0, 1.32))
    cursors = [ax.axvline(0, color="#D55E00", lw=0.9) for ax in (ax_tone, ax_error, ax_more)]
    for ax in (ax_tone, ax_error, ax_more):
        ax.set_xlim(0, steps)
    for ax in (ax_tone, ax_error):
        ax.set_xticks([])
    for ax, tag in ((ax_tone, "c"), (ax_error, "d"), (ax_more, "e")):
        style.letter(ax, tag, dx=-0.13, dy=0.95)
    fig.legend(handles=[Line2D([], [], color=DARK, lw=0.7, ls=DASH, label="camera, start of step"), Line2D([], [], color=GREEN, lw=1.0, label="camera, now"),
                        Line2D([], [], color=ORANGE, lw=0.9, label="model, end of step"),
                        Line2D([], [], color=ORANGE, lw=0.9, ls=DASH, label=f"model, confidence {100 * FAINT:.0f}–50 %"),
                        Line2D([], [], color="k", lw=1.0, label="channel wall")],
               loc="upper left", bbox_to_anchor=(0.06, 1.0), ncol=5, handlelength=1.8, columnspacing=1.4, borderaxespad=0.3)

    writer = FFMpegWriter(fps=FRAMES_PER_SECOND, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "18"])
    with writer.saving(fig, str(path), dpi=200):
        for step in range(steps):
            n = sample_of[step]
            given = {int(i): k for k, (i, there) in enumerate(zip(s["before_id"][step], s["before_mask"][step])) if there}
            started = {given[ident]: (along, across) for ident, along, across in run.outlines(step * per) if ident in given}  # 这一步开始时的轮廓
            windows = {column: window_for(s, step, [int(k)], answers_for(pred, n, [int(k)], True)) for column, k in enumerate(place[step]) if k >= 0}
            for frame in range(step * per, (step + 1) * per + 1):
                seen = {ident: GREEN for ident, _, _ in run.outlines(frame)}
                ax_view.clear()
                draw_view(ax_view, run, frame, stem, seen)
                for column, (centre, half) in windows.items():
                    ax_view.add_patch(Rectangle(centre - half, 2 * half, 2 * half, fill=False, edgecolor="k", lw=0.6))
                    ax_view.text(centre[0] - half, centre[1] - half - 8, str(column + 1), fontsize=7, fontweight="bold", ha="left", va="bottom")
                ax_view.set_xlabel("Along stem (µm)", labelpad=1)
                ax_view.set_ylabel("Across stem (µm)", labelpad=1)
                ax_view.text(0.01, 0.97, f"step {step + 1} of {steps}    t = {run.times_s[frame]:.2f} s", transform=ax_view.transAxes, va="top", fontsize=7)
                style.letter(ax_view, "a", dx=-0.085, dy=1.0)
                for column, ax in enumerate(zooms):
                    ax.clear()
                    if column in windows:
                        centre, half = windows[column]
                        draw_window(ax, run, frame, stem, seen, centre, half, note=str(column + 1))
                        ax.texts[-1].set(fontsize=8, fontweight="bold")
                        if place[step, column] in started:
                            ax.plot(*started[place[step, column]], color=DARK, lw=0.7, ls=DASH)
                        draw_answers(ax, pred, n, True, half)
                    else:
                        ax.axis("off")
                style.letter(zooms[0], "b", dx=-0.04, dy=0.98)
                for cursor in cursors:
                    cursor.set_xdata([frame / per, frame / per])
                hold = HOLD_START if frame == step * per else HOLD_END if frame == (step + 1) * per else HOLD_MIDDLE
                for _ in range(hold):
                    writer.grab_frame()
    plt.close(fig)
    print("saved", path)
    return dict(seed=run.seed, steps=steps, tone_MHz=(knobs["tone_Hz"][:steps] / 1e6).tolist(), position_error_um_model=error[:, 0].tolist(),
                position_error_um_no_change=error[:, 1].tolist(), confidence_in_more_clumps=count["sure_more"][each].tolist(),
                more_clumps_camera=count["more"][each].tolist())


def main(site_json, data_dir, model_dir, out_dir, seeds):
    style.use_arial()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    site = json.loads(Path(site_json).read_text())
    data = dict(np.load(data_dir / "dataset.npz"))
    pred = dict(np.load(Path(model_dir) / "PREDICTIONS.npz"))
    chosen = [("given", seed, {}) for seed in seeds] or pick_runs(data, pred)
    out_dir.mkdir(parents=True, exist_ok=True)
    record = dict(data_dir=str(data_dir.resolve()), model_dir=str(model_dir), moved_clear_um=MOVED_CLEAR_UM, faint=FAINT,
                  frames_per_second=FRAMES_PER_SECOND, hold=dict(start=HOLD_START, middle=HOLD_MIDDLE, end=HOLD_END), runs=[])
    for name, seed, why in chosen:
        run = Run(data_dir / "runs" / f"run_{seed:06d}")
        record["runs"].append(dict(chosen_as=name, **why, **page(run, walled_stem_um(site, run.cfg), data, pred, out_dir / f"model_run_{seed:06d}.mp4")))
    (out_dir / "MODEL_MOVIE.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], [int(seed) for seed in sys.argv[5:]])
