"""“加快预训练数据生成的改动清单（12-15）”各处改动的对照结果：一张图、两段动画。

用法（在本工程根目录，用仿真器的环境，见 README）：
    python -m worldmodel.figures.accel CHECKS_DIR FIG_DIR [CASE]
CHECKS_DIR = data/20261215_accel_checks，里面四个文件夹分别由 data/20261215_run_scripts 里的程序写出：
counts/（accel_counts.py）、flow_sum/（accel_flow_sum.py）、resume/（accel_resume.sh）、candidates/（accel_candidates.py）。
CASE = d 图和第二段动画用哪一个低音调的步，形如 seed36_step04（不写 = 这一个）。写出：
    FIG_DIR/fig_accel_checks（PNG + PDF）和 FIG_DIR/ACCEL_CHECKS.json（图上的数）
        a  改动 1：464 条运行各有多少个泡（从多到少排），小团的个数是 2–64（以前）和 2–24（现在）时
        b  改动 2：同一条运行不打断算、中途杀掉两次再接着算，全部粒子离起点的平均距离随时间（两条线重合；灰带 = 被杀掉的那一步）
        c  改动 4：算一次粒子间水流的用时，以前和现在
        d  改动 5：一个低音调的步里，每个小步交给接触求解器多少对（不开、开），开的那一遍真正顶着的有多少对
        e  改动 5：三个步各算一遍的用时（不开、开；两个低音调的步另有“声源幅值乘 1.000001”的对照）
        f  改动 5：每个团一步里挪了多远，横轴 = 不开，纵轴 = 开（蓝）或对照（灰）；空心 = 步末找不到这个团；灰带 = 相差 10 % 以内
    FIG_DIR/accel_resume_seed<种子>.mp4      改动 2：两遍并排的粒子动画，下面是 b 图的曲线和走动的时间线
    FIG_DIR/accel_candidates_<CASE>.mp4     改动 5：这个步的三遍（不开、开、对照）并排，下面是 d 图的曲线和走动的时间线
两段动画各另存最后一张画面（PNG + PDF）。动画里粒子的颜色 = 开始那张画面里面积最大的 4 个团（同 designed.pick_target 的分割）。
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
from matplotlib.collections import EllipseCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..datagen import camera
from . import style
from .adjust import BEFORE_COLOUR, lettered
from .architecture import INK, MAIN
from .flow import framed, legend_box
from .hold_modes import DPI, FRAMES_PER_SECOND, HEIGHT_IN, HOLD_FRAMES, WIDTH_IN
from .pairs import GREY, LEGEND_ALPHA, TEXT_PT

ACTIVE_COLOUR = "#009E73"                                            # 真正顶着的对（Okabe–Ito 的绿）
BAND = "#E4E4E4"                                                     # 灰带
WITHIN = 0.10                                                        # f 图：团挪动的距离相差不超过这么多算一样（同第三轮 3a）
ARMS = (("off", "Switch off", BEFORE_COLOUR), ("on", "Switch on", MAIN), ("off_repeat", "Switch off, amplitude × 1.000001", "#C9C9C9"))
STILL_FRAMES = 5                                                     # 第二段动画：每张存下来的画面停几帧


def mean_displacement_um(positions_m):
    """每张画面那一刻，还在场的粒子离各自起点的平均距离（微米）。"""
    return 1e6 * np.nanmean(np.linalg.norm(positions_m - positions_m[0], axis=2), axis=1)


def cluster_colours(picture, positions_m, view_centre_y_m, cam):
    """每个粒子的颜色：开始那张画面里面积最大的 4 个团各一种颜色，其余灰色。"""
    labels, largest = camera.largest_blobs(picture, cam["background_grey"], 4)
    first = camera.labelled(positions_m, view_centre_y_m, cam, labels)
    colours = np.full(len(first), GREY, dtype=object)
    for label, colour in zip(largest, style.CLUMP_COLOURS):
        colours[first == label] = colour
    return list(colours)


def particle_panel(ax, positions_m, radii_m, colours, view_centre_y_m, cam):
    """动画里的一格：相机看到的那一段通道，粒子画成圆。格子比相机的画面高出来的一条加在上边：那里和画面最下面的一条
    一样在通道壁以外，粒子到不了，图例、时间、比例尺都放在这两条里。返回 (圆的集合, 每张画面的圆心)。"""
    rows, cols = cam["shape_px"]
    half_along, half_across = cols * cam["um_per_px"] / 2, rows * cam["um_per_px"] / 2
    box, (page_wide, page_tall) = ax.get_position(), ax.figure.get_size_inches()
    tall_um = 2 * half_along * (box.height * page_tall) / (box.width * page_wide)
    spots = np.where(np.isfinite(positions_m[:, :, :1]), positions_m[:, :, [1, 0]] * 1e6, 1e9)   # 离了场的粒子挪到画面外
    dots = EllipseCollection(2e6 * radii_m, 2e6 * radii_m, 0.0, units="xy", offsets=spots[0], offset_transform=ax.transData,
                             facecolors=colours, edgecolors="white", linewidths=0.12, zorder=6)
    ax.add_collection(dots)
    ax.set_facecolor("#F4F4F4")
    ax.set_xlim(view_centre_y_m * 1e6 - half_along, view_centre_y_m * 1e6 + half_along)
    ax.set_ylim(half_across, half_across - tall_um)
    framed(ax)
    return dots, spots


def scale_bar(ax, length_um=200):
    """画面右下角的比例尺，长度写在它左边，都在通道壁以外的那一条里（纵轴朝下：ylim 的第一个数是画面的下边）。"""
    right, bottom = ax.get_xlim()[1], ax.get_ylim()[0]
    ax.plot([right - 60 - length_um, right - 60], [bottom - 58] * 2, color=INK, lw=1.4, solid_capstyle="butt", zorder=7)
    ax.text(right - 85 - length_um, bottom - 58, f"{length_um} µm", ha="right", va="center_baseline", fontsize=TEXT_PT, color=INK, zorder=7)


def clock_text(ax):
    """画面右上角的时间。"""
    return ax.text(0.985, 0.97, "", transform=ax.transAxes, ha="right", va="top", fontsize=TEXT_PT, color=INK, zorder=7,
                   bbox=dict(facecolor="white", edgecolor="none", alpha=LEGEND_ALPHA, pad=1.5))


def load_resume(checks_dir):
    """改动 2 的两遍：比的结果，和每一遍的粒子位置、时间、这条运行的记录。"""
    result = json.loads((checks_dir / "resume" / "RESUME.json").read_text())
    runs = {}
    for label in ("whole", "cut"):
        folder = checks_dir / "resume" / label / "runs" / f"run_{result[label]['seed']:06d}"
        track = np.load(folder / "trajectory.npz")
        runs[label] = dict(record=json.loads((folder / "RUN.json").read_text()), times_s=track["times_s"],
                           positions_m=track["positions_m"].astype(float), radii_m=track["radii_m"])
    return result, runs


def draw_resume_curves(ax, result, runs, step_s):
    """b 图（动画下半也用它）：两遍的“粒子离起点的平均距离”，被杀掉的那两步画灰带。"""
    for step in result["killed_in_steps"]:
        ax.axvspan(step * step_s, (step + 1) * step_s, color=BAND, lw=0, zorder=1)
    ax.plot(runs["whole"]["times_s"], mean_displacement_um(runs["whole"]["positions_m"]), color=BEFORE_COLOUR, lw=2.2, zorder=2)
    ax.plot(runs["cut"]["times_s"], mean_displacement_um(runs["cut"]["positions_m"]), color=MAIN, lw=0.8, ls=(0, (3, 2)), zorder=3)
    ax.set_xlim(0, runs["whole"]["times_s"][-1])
    ax.set_ylim(0, None)
    ax.set_xlabel("Time in the run (s)")
    ax.set_ylabel("Mean particle distance\nfrom the start (µm)")


RESUME_KEYS = [Line2D([], [], color=BEFORE_COLOUR, lw=2.2, label="Not interrupted"),
               Line2D([], [], color=MAIN, lw=0.8, ls=(0, (3, 2)), label="Killed twice, resumed"),
               Patch(facecolor=BAND, edgecolor="none", label="Step being computed at a kill")]


def draw_solver_rows(ax, arms, step_s):
    """d 图（动画下半也用它）：每个小步交给接触求解器的对数（不开、开）和开的那一遍真正顶着的对数。横轴 = 这一步里的时间（毫秒）。"""
    for arm, key, colour, width in (("off", "solver_candidate_count", BEFORE_COLOUR, 1.0), ("on", "solver_candidate_count", MAIN, 1.0),
                                    ("on", "active_count", ACTIVE_COLOUR, 0.7)):
        values = np.array(arms[arm]["substeps"][key], float)
        # 记录比小步多几行时（有粒子离场，一步分几次算），按行均匀摊在这一步的时间上
        ax.plot(np.linspace(0, 1e3 * step_s, len(values)), np.maximum(values, 1.0), color=colour, lw=width, zorder=3)
    ax.set_yscale("log")
    ax.set_xlim(0, 1e3 * step_s)
    ax.set_xlabel("Time in the step (ms)")
    ax.set_ylabel("Pairs per substep")


ROW_KEYS = [Line2D([], [], color=BEFORE_COLOUR, lw=1.0, label="Handed to the solver, switch off"),
            Line2D([], [], color=MAIN, lw=1.0, label="Handed to the solver, switch on"),
            Line2D([], [], color=ACTIVE_COLOUR, lw=0.7, label="Pressing on each other, switch on")]


def figure(checks_dir, fig_dir, case):
    counts = np.load(checks_dir / "counts" / "counts.npz")
    drawn = json.loads((checks_dir / "counts" / "COUNTS.json").read_text())
    flow = json.loads((checks_dir / "flow_sum" / "FLOW_SUM.json").read_text())
    resume, runs = load_resume(checks_dir)
    cases = json.loads((checks_dir / "candidates" / "runs" / "CANDIDATES.json").read_text())
    knob_step_s = runs["whole"]["record"]["config"]["knobs"]["step_s"]
    numbers = dict(counts=drawn, flow_sum=flow, resume=resume, candidates=[])

    fig, axes = plt.subplots(2, 3, figsize=(style.PAGE_WIDTH_IN, 4.90))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.088, top=0.895, wspace=0.42, hspace=0.66)
    (a, b, c), (d, e, f) = axes

    # a：每条运行多少个泡
    rank = np.arange(1, len(counts["seed"]) + 1)
    for key, colour, word in (("bubbles_before", BEFORE_COLOUR, "2–64 small clusters"), ("bubbles_now", MAIN, "2–24 small clusters")):
        a.plot(rank, np.sort(counts[key])[::-1], color=colour, lw=1.1, label=word)
        a.text(1.15, counts[key].max() * 1.12, f"{counts[key].max():,}", ha="left", va="bottom", fontsize=TEXT_PT - 1, color=colour)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(1, len(rank))
    a.set_ylim(None, 1.2e5)
    a.set_xlabel("Runs, largest first")
    a.set_ylabel("Bubbles in the run")
    a.legend(loc="lower left", fontsize=TEXT_PT - 1, handlelength=1.2)

    # b：断了接着算
    draw_resume_curves(b, resume, runs, knob_step_s)
    b.legend(handles=RESUME_KEYS, loc="upper left", fontsize=TEXT_PT - 1, handlelength=1.4, bbox_to_anchor=(0.0, 1.30), borderaxespad=0.0)

    # c：粒子间水流的用时
    times = [flow["before_ms"]["median"], flow["after_ms"]["median"]]
    c.bar([0, 1], times, width=0.55, color=[BEFORE_COLOUR, MAIN], zorder=3)
    for x, value in enumerate(times):
        c.text(x, value + 2, f"{value:.1f}", ha="center", va="bottom", fontsize=TEXT_PT - 1, color=INK)
    c.set_xticks([0, 1])
    c.set_xticklabels(["Dense arrays", "Compiled\npair loop"])
    c.set_xlim(-0.6, 1.6)
    c.set_ylim(0, 1.18 * max(times))
    c.set_ylabel(f"Time for one flow-coupling call,\n{flow['particles']} particles (ms)")

    # d：交给求解器的对数
    chosen = next(one for one in cases if one["case"] == case)
    step_s = chosen["arms"]["off"]["fixed_step_s"] * chosen["arms"]["off"]["accepted_steps"]
    draw_solver_rows(d, chosen["arms"], step_s)
    d.legend(handles=ROW_KEYS, loc="upper left", fontsize=TEXT_PT - 1, handlelength=1.2, bbox_to_anchor=(0.0, 1.30), borderaxespad=0.0)

    # e：一步的用时；f：每个团挪了多远
    span = np.array([2.0, 3000.0])
    f.fill_between(span, span * (1 - WITHIN), span * (1 + WITHIN), color=BAND, lw=0, zorder=1)
    f.plot(span, span, color=GREY, lw=0.6, zorder=2)
    words = []
    for k, one in enumerate(cases):
        present = [(arm, word, colour) for arm, word, colour in ARMS if arm in one["arms"]]
        words.append(f"{one['tone_Hz'] / 1e6:g} MHz\n{one['particles_at_start']}")
        entry = dict(case=one["case"], tone_MHz=one["tone_Hz"] / 1e6, particles=one["particles_at_start"], arms={})
        for n, (arm, _, colour) in enumerate(present):
            got = one["arms"][arm]
            x = k + (n - (len(present) - 1) / 2) * 0.27
            e.bar(x, got["simulator_s"], width=0.24, color=colour, zorder=3)
            e.text(x, got["simulator_s"] + 1.5, f"{got['simulator_s']:.0f}", ha="center", va="bottom", fontsize=TEXT_PT - 2, color=INK)
            rows = got["substeps"]
            entry["arms"][arm] = dict(
                step_seconds=got["simulator_s"], contact_ms_per_substep=1e3 * float(np.mean(rows["contact_s"])),
                pairs_to_solver_mean=float(np.mean(rows["solver_candidate_count"])), wide_list_mean=float(np.mean(rows["candidate_count"])),
                pressing_pairs_mean=float(np.mean(rows["active_count"])), refill_rounds=int(np.sum(rows["candidate_refill_rounds"])),
                substeps_with_refill=int(np.sum(np.array(rows["candidate_refill_rounds"]) > 0)),
                gates_failing=got["steps_failing_gates"], cluster_move_um=[cluster.get("move_um") for cluster in got["clusters"]],
                clusters_lost=[cluster["lost"] for cluster in got["clusters"]],
                **{key: got[key] for key in ("clusters_within", "clusters_compared", "cluster_move_difference") if key in got},
                **({"particle_difference_end_um": dict(median=got["position_difference_median_um"][-1], largest=got["position_difference_max_um"][-1])}
                   if "position_difference_median_um" in got else {}))
            if arm != "off":
                for first, other in zip(one["arms"]["off"]["clusters"], got["clusters"]):
                    if "move_um" in first and "move_um" in other:
                        f.plot(first["move_um"], other["move_um"], ls="none", marker="o", ms=3.4, mfc="white" if other["lost"] else colour,
                               mec=MAIN if arm == "on" else GREY, mew=0.8, zorder=4 if arm == "on" else 3)
        numbers["candidates"].append(entry)
    e.set_xticks(range(len(cases)))
    e.set_xticklabels(words)
    e.set_xlim(-0.6, len(cases) - 0.4)
    e.set_ylim(0, 1.15 * max(got["simulator_s"] for one in cases for got in one["arms"].values()))
    e.set_xlabel("Frequency of the step, particles at its start")
    e.set_ylabel("Time for one step (s)")
    e.legend(handles=[Patch(facecolor=colour, edgecolor="none", label=word) for _, word, colour in ARMS],
             loc="upper left", fontsize=TEXT_PT - 1, handlelength=1.0, bbox_to_anchor=(0.0, 1.30), borderaxespad=0.0)
    f.set_xscale("log")
    f.set_yscale("log")
    f.set_xlim(*span)
    f.set_ylim(*span)
    f.set_xlabel("Cluster displacement in one step,\nswitch off (µm)")
    f.set_ylabel("Same cluster, other computation (µm)")
    f.legend(handles=[Line2D([], [], ls="none", marker="o", ms=3.4, mfc=MAIN, mec=MAIN, mew=0.8, label="Switch on"),
                      Line2D([], [], ls="none", marker="o", ms=3.4, mfc="#C9C9C9", mec=GREY, mew=0.8, label="Switch off, amplitude × 1.000001"),
                      Line2D([], [], ls="none", marker="o", ms=3.4, mfc="white", mec=GREY, mew=0.8, label="Cluster not found after the step")],
             loc="upper left", fontsize=TEXT_PT - 1, handlelength=1.0, handletextpad=0.3, bbox_to_anchor=(0.0, 1.30), borderaxespad=0.0)
    lettered(fig, (a, b, c, d, e, f), dx=0.062)
    style.save(fig, fig_dir, "fig_accel_checks")
    plt.close(fig)
    (fig_dir / "ACCEL_CHECKS.json").write_text(json.dumps(numbers, indent=1) + "\n")


def movie_page(panels, above_data_in, head_in):
    """动画的一页：上面一排 panels 个相机画面（16 : 9，排满页宽；每格上边再多出 head_in 高的一条，见 particle_panel），
    下面一格数据曲线，占剩下的高度。
    above_data_in：画面和曲线之间留多高（曲线的图例放在它上面时要留得多一些）。返回 (fig, 画面的各格, 数据那一格)。"""
    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=DPI)
    place = lambda x, y, w, h: fig.add_axes([x / WIDTH_IN, y / HEIGHT_IN, w / WIDTH_IN, h / HEIGHT_IN])
    gap, side, below = 0.04, 0.06, 0.42                              # 画面之间、页的左右两边、曲线下面坐标轴的名字
    wide = (WIDTH_IN - 2 * side - (panels - 1) * gap) / panels
    tall = wide * 9 / 16 + head_in
    floor = HEIGHT_IN - 0.05 - tall                                  # 画面的下边
    views = [place(side + k * (wide + gap), floor, wide, tall) for k in range(panels)]
    data = place(side + 0.62, below, WIDTH_IN - 2 * side - 0.62, floor - below - above_data_in)
    return fig, views, data


def write_movie(fig, path, frames, show):
    writer = FFMpegWriter(fps=FRAMES_PER_SECOND, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "16"])
    with writer.saving(fig, str(path), dpi=DPI):
        for frame in frames:
            show(frame)
            writer.grab_frame()
    style.save(fig, path.parent, path.stem)
    plt.close(fig)
    print("saved", path)


def resume_movie(checks_dir, fig_dir):
    result, runs = load_resume(checks_dir)
    record = runs["whole"]["record"]
    view, cam, seed = record["view_centre_y_m"], record["config"]["camera"], record["seed"]
    knob_step_s = record["config"]["knobs"]["step_s"]
    first = runs["whole"]["positions_m"][:1]
    colours = cluster_colours(camera.frames(first, runs["whole"]["radii_m"], view, cam, seed)[0], first[0], view, cam)
    fig, views, data = movie_page(2, 0.22, 0.08)
    dots, spots = {}, {}
    for ax, label, word, colour, line in zip(views, ("whole", "cut"), ("Not interrupted", "Killed twice, resumed from the checkpoint"),
                                             (BEFORE_COLOUR, MAIN), (dict(lw=2.2), dict(lw=0.8, ls=(0, (3, 2))))):
        dots[label], spots[label] = particle_panel(ax, runs[label]["positions_m"], runs[label]["radii_m"], colours, view, cam)
        legend_box(ax, [Line2D([], [], color=colour, label=word, **line)])
    scale_bar(views[0])
    clock = clock_text(views[1])
    note = views[1].text(0.5, 0.012, "", transform=views[1].transAxes, ha="center", va="bottom", fontsize=TEXT_PT, color=INK, zorder=7,
                         bbox=dict(facecolor="white", edgecolor="none", alpha=LEGEND_ALPHA, pad=1.5))
    draw_resume_curves(data, result, runs, knob_step_s)
    data.legend(handles=RESUME_KEYS[2:], loc="lower right", fontsize=TEXT_PT, handlelength=1.2)
    cursor = data.axvline(0.0, color=INK, lw=0.7, zorder=5)
    times_s = runs["whole"]["times_s"]

    def show(frame):
        for label in ("whole", "cut"):
            dots[label].set_offsets(spots[label][frame])
        clock.set_text(f"t = {times_s[frame]:.2f} s")
        cursor.set_xdata([times_s[frame]] * 2)
        inside = [step for step in result["killed_in_steps"] if step * knob_step_s <= times_s[frame] < (step + 1) * knob_step_s]
        note.set_text(f"Process killed during step {inside[0] + 1}; restarted from the state stored after step {inside[0]}" if inside else "")

    write_movie(fig, fig_dir / f"accel_resume_seed{seed}.mp4", list(range(len(times_s))) + [len(times_s) - 1] * HOLD_FRAMES, show)


def candidates_movie(checks_dir, fig_dir, case):
    cases = json.loads((checks_dir / "candidates" / "runs" / "CANDIDATES.json").read_text())
    chosen = next(one for one in cases if one["case"] == case)
    folder = checks_dir / "candidates" / "runs" / case
    result = json.loads((folder / "off" / "RESULT.json").read_text())
    loaded = {arm: np.load(folder / arm / "result.npz") for arm, _, _ in ARMS}
    view, cam = result["view_centre_y_m"], result["camera"]
    colours = cluster_colours(loaded["off"]["pictures"][0], loaded["off"]["positions_m"][0], view, cam)
    fig, views, data = movie_page(3, 0.40, 0.14)
    dots, spots = {}, {}
    for ax, (arm, word, colour) in zip(views, ARMS):
        dots[arm], spots[arm] = particle_panel(ax, loaded[arm]["positions_m"], loaded[arm]["radii_m"], colours, view, cam)
        legend_box(ax, [Patch(facecolor=colour, edgecolor="none", label=word)])
    scale_bar(views[0])
    clock = clock_text(views[2])
    step_s = chosen["arms"]["off"]["fixed_step_s"] * chosen["arms"]["off"]["accepted_steps"]
    draw_solver_rows(data, chosen["arms"], step_s)
    data.legend(handles=ROW_KEYS, loc="upper left", fontsize=TEXT_PT, handlelength=1.2, ncol=3, bbox_to_anchor=(0.0, 1.04), borderaxespad=0.0, columnspacing=1.4)
    cursor = data.axvline(0.0, color=INK, lw=0.7, zorder=5)
    times_s = loaded["off"]["times_s"]

    def show(frame):
        for arm, _, _ in ARMS:
            dots[arm].set_offsets(spots[arm][frame])
        clock.set_text(f"t = {1e3 * times_s[frame]:.0f} ms")
        cursor.set_xdata([1e3 * times_s[frame]] * 2)

    frames = [frame for frame in range(len(times_s)) for _ in range(STILL_FRAMES)] + [len(times_s) - 1] * HOLD_FRAMES
    write_movie(fig, fig_dir / f"accel_candidates_{case}.mp4", frames, show)


def main(checks_dir, fig_dir, case="seed36_step04"):
    checks_dir, fig_dir = Path(checks_dir), Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    style.use_arial()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    figure(checks_dir, fig_dir, case)
    resume_movie(checks_dir, fig_dir)
    candidates_movie(checks_dir, fig_dir, case)


if __name__ == "__main__":
    main(*sys.argv[1:])
