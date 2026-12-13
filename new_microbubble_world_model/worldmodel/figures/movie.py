"""几条运行的动画（mp4）。每条运行一个文件，版面都由同一个函数画，方便互相对照。

用法（在本工程根目录，PYTHONPATH 同造样本时一样）：
    python -m worldmodel.figures.movie SITE_JSON DATA_DIR OUT_DIR SEED [SEED ...]
版面：上半是相机画面（泡泡团描边：这一步交给模型的 4 个用 4 种颜色，其余灰色）；
下半是旋钮：左边是这一步 16 片的小表盘，右边是整条运行的音调和每片的强弱，一条竖线标出现在放到哪里。
画面每 20.4 毫秒一张，按每秒 10 张放（比真实慢约 5 倍）。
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

from ..datagen import helmet
from . import style
from .batch import STRENGTH_MAP, chosen_colours
from .runs import Run, draw_view, walled_stem_um

HERE = Path(__file__).resolve().parents[2]
FRAMES_PER_SECOND = 10


def page(run, stem, discs, path):
    """画一条运行的动画并存成 path。"""
    steps, per = run.steps, run.frames_per_step
    knobs = run.knobs
    fig = plt.figure(figsize=(9.6, 7.9), dpi=200)
    grid = fig.add_gridspec(3, 2, height_ratios=[5.4, 0.9, 1.45], width_ratios=[1, 3.1], hspace=0.3, wspace=0.08,
                            left=0.075, right=0.93, top=0.975, bottom=0.065)
    ax_view = fig.add_subplot(grid[0, :])
    ax_dial = fig.add_subplot(grid[1:, 0])
    ax_tone = fig.add_subplot(grid[1, 1])
    ax_strength = fig.add_subplot(grid[2, 1])

    edges = np.arange(steps + 1)
    ax_tone.stairs(knobs["tone_Hz"][:steps] / 1e6, edges, color="k", lw=0.9, baseline=None)
    ax_tone.set_ylabel("Tone (MHz)", labelpad=2)
    ax_tone.set_ylim(0, 2.9)
    ax_tone.set_yticks([0, 1, 2])
    ax_tone.set_xticks([])
    shown = np.where(knobs["on"][:steps], knobs["strength"][:steps], np.nan).T
    image = ax_strength.imshow(shown, cmap=STRENGTH_MAP, vmin=0, vmax=1, aspect="auto", extent=(0, steps, 16.5, 0.5),
                               interpolation="nearest")
    ax_strength.set_facecolor("#EDEDED")
    ax_strength.set_yticks([1, 8, 16])
    ax_strength.set_ylabel("Disc", labelpad=2)
    ax_strength.set_xlabel("Knob step", labelpad=1)
    ax_strength.set_xticks(edges[:-1] + 0.5, [str(k + 1) for k in edges[:-1]])
    box = ax_strength.get_position()
    bar = fig.colorbar(image, cax=fig.add_axes([box.x1 + 0.012, box.y0, 0.01, box.height]), ticks=[0, 0.5, 1])
    bar.set_label("Strength", labelpad=2)
    bar.outline.set_linewidth(0.4)
    cursors = [ax.axvline(0, color="#D55E00", lw=0.9) for ax in (ax_tone, ax_strength)]
    for ax in (ax_tone, ax_strength):
        ax.set_xlim(0, steps)
    for ax, tag in ((ax_view, "a"), (ax_dial, "b"), (ax_tone, "c"), (ax_strength, "d")):
        style.letter(ax, tag, dx=-0.01 if ax is ax_view else -0.03, dy=1.0 if ax is not ax_dial else 0.9)

    writer = FFMpegWriter(fps=FRAMES_PER_SECOND, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "18"])
    with writer.saving(fig, str(path), dpi=200):
        for frame in range(steps * per + 1):
            step = min(frame // per, steps - 1)
            ax_view.clear()
            draw_view(ax_view, run, frame, stem, chosen_colours(run, step))
            ax_view.set_xlabel("Along stem (µm)", labelpad=1)
            ax_view.set_ylabel("Across stem (µm)", labelpad=1)
            ax_view.text(0.01, 0.97, f"t = {run.times_s[frame]:.2f} s", transform=ax_view.transAxes, va="top", fontsize=7)
            style.letter(ax_view, "a", dx=-0.01)
            ax_dial.clear()
            style.dial_ring(ax_dial, discs, knobs["on"][step], knobs["strength"][step], knobs["timing_rad"][step],
                            knobs["tone_Hz"][step], knobs["stem_peak_Pa"][step], key=True)
            style.letter(ax_dial, "b", dx=-0.03, dy=0.9)
            for cursor in cursors:
                cursor.set_xdata([frame / per, frame / per])
            writer.grab_frame()
    plt.close(fig)
    print("saved", path)


def main(site_json, data_dir, out_dir, seeds):
    style.use_arial()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    site = json.loads(Path(site_json).read_text())
    cfg = json.loads((HERE / "configs" / "generator.json").read_text())
    stem = walled_stem_um(site, cfg)
    discs = helmet.load_discs(HERE / cfg["helmet"]["file"])
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        page(Run(Path(data_dir) / "runs" / f"run_{seed:06d}"), stem, discs, Path(out_dir) / f"run_{seed:06d}.mp4")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], [int(s) for s in sys.argv[4:]])
