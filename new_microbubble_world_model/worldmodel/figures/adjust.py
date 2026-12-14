"""“预训练数据生成前的调整清单”（2026-12-14）各项核对的图和动画（英文）。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境）：
    python -m worldmodel.figures.adjust d1    SITE_JSON OUT_DIR [MOVIES]
    python -m worldmodel.figures.adjust turn  SITE_JSON OUT_DIR [MOVIES]
    python -m worldmodel.figures.adjust batch SITE_JSON BATCH_DIR OUT_DIR [SEEDS]
MOVIES：不写 = 图和动画都做；no = 只画图、算数。SEEDS：动画做哪几条运行（逗号隔开）；不写 = 自动挑两条；no = 不做动画。
d1、turn 读哪些文件夹写在本文件开头的几个表里（都在本工程的 data/ 下）。

d1（清单 D1：粘力设为 0、换成新算法以后的三项核对），写出：
    ADJUST_D1.json        图上用到的全部数
    fig_adjust_d1         a 不出声放一步（0.102 秒）：每个粒子挨着的邻居变了多少，6 个压实的起点，带粘力、不带粘力各一个点；
                          b 压实的团（原样的那一组）在线形 → 点形 → 线形声阱里：长宽比 ÷ 起点时的长宽比随时间，带粘力、不带粘力，
                            中等的团和大的团各一条线（各次的中位数，色带 = 上下四分位）；
                          c 生成器试算（种子 0–11，全是随机步）：每条运行走完了 20 步里的几步，三种算法
    d1_trap_<档>.mp4       动画（另存最后一刻的 .png、.pdf）：同一个压实的起点，左 = 带粘力，右 = 不带粘力；
                          下面是长宽比 ÷ 起点时的长宽比、每个粒子挨着几个邻居随时间
turn（清单 A3：粘成的一块的转动也按整块算），写出：
    ADJUST_TURN.json      图上用到的全部数（另有不出声的对照）
    fig_adjust_turn       a 不走时间步：绕竖直轴的转动 ÷ 按不变形的一块严格算的转动，27 个压实起点里最大的一块，两种算法；
                          b“声阱转向”测试：团的长轴方向随时间，黑线 = 声阱那条线的方向（先不转压 10 步，再每 5 步转 22.5°）；
                          c 同一测试：声阱开始转以后，团里的粒子整体转了多少
    turn_<档>.mp4          动画：同一个起点，左 = 转动不按整块算，右 = 按整块算；下面是上面 b、c 两条曲线
batch（清单 D2：改完生成器以后的小批试算），写出：
    ADJUST_BATCH.json     图上用到的全部数和验收的几项（提前停下的、团找不到的、各类动作各多少条、团一步走多远、用时）
    fig_adjust_batch      a 每条运行走完了几步，按这条运行里设计步占几成分开；b 各类动作各得到多少条样本；
                          c 各类动作的样本里“有团一步以后找不到”的占几成、设计步对着的团一步以后还看得见的占几成；
                          d 每条运行平均一步旋钮用多少秒，和这条运行有多少个粒子
    fig_adjust_batch_cause  每一步按音调分成五档。a 整条运行停在这一步的占试过的步的几成、有团一步以后找不到的占样本的几成；
                          b 粒子一步走了多远（每一步取全部粒子的中位数；点 = 这一档各步的中位数，竖线 = 上下四分位）
    batch_run_<编号>.mp4   动画：一条有设计步的运行。上 = 粒子在这一步的声压幅值底色上怎么动，十字 = 这一步声阱对着的地方，
                          蓝色 = 这一步对着的团；下 = 这条运行每一步是哪一类动作
量法：
    长宽比、挨着几个邻居   同 figures/trap.py
    长轴方向             主要的团（起点那一刻在它里面的那些粒子）水平位置的协方差里最长的方向，相对声阱一开始那条线
    粒子整体转了多少     相邻两个存下来的时刻之间，团里的粒子绕团的中心的最佳整体转角（按每个粒子代表几个泡加权），一路加起来
    找不到的团去了哪里   一步结束时它的泡不到一半还在画面范围里 = 走出了画面；一半以上还在画面范围里、却不在任何一个
                         跟踪程序编了号的团的轮廓里 = 留在画面里没有被跟踪上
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

from ..datagen import camera, chip, designed, helmet
from ..planner import pairs
from . import pairs as pair_figures
from . import style
from . import trap as trap_figures
from .architecture import INK, MAIN
from .flow import framed, legend_box, trap_tables
from .hold_modes import DPI, FRAMES_PER_SECOND, HEIGHT_IN, HOLD_FRAMES, WIDTH_IN
from .objective import FIELD_MAP
from .pairs import GREY, LEGEND_ALPHA, PRESSURE_TOP_KPA, TEXT_PT
from .runs import Run

HERE = Path(__file__).resolve().parents[2]
DATA = HERE / "data/20261208_group_16_clumps_2000"              # d1、turn 的起点都取自这批运行
SILENT = dict(with_adhesion="data/20261214_loosen_node/contact_rpyb", no_adhesion="data/20261214_adjust_silent/contact_rpyb_adh0",
              turn="data/20261214_adjust_silent/contact_rpybt_adh0")
SILENT_GROUP = "g0002"                                          # 这几个文件夹里不出声的那一组
TRAP = dict(with_adhesion="data/20261214_trap_rpy/contact_rpyb", no_adhesion="data/20261214_adjust_trap/contact_rpyb_adh0")
TRIAL = dict(own="data/20261208_group_16_clumps_2000", body="data/20261213_body_drag_trial", new="data/20261214_adjust_trial")
TURN = dict(no_turn="data/20261214_adjust_turn/contact_rpyb_adh0", turn="data/20261214_adjust_turn/contact_rpybt_adh0")
TURN_STATIC = "data/20261214_adjust_turn_static"
WORDS = dict(with_adhesion="Adhesion 6 pN", no_adhesion="No adhesion", no_turn="Blocks translate as one", turn="Blocks translate and turn as one",
             own="Own drag, adhesion 6 pN", body="Whole-cluster drag, adhesion 6 pN", new="Flow coupling, no adhesion")
COLOURS = dict(with_adhesion="#D55E00", no_adhesion="#0072B2", no_turn="#D55E00", turn="#0072B2", own="#8C8C8C", body="#E69F00", new="#0072B2")
SIZE_LINES = dict(medium=(0, (3, 1.6)), large="-")
BAND = "#F1F1F1"
MOVIE_EVERY = 5                    # 动画每隔几个存下来的时刻画一张
TURN_PER_PAIR_DEG = 22.5           # 相邻两对喇叭的连线差多少度
ACTIONS = ("random", "line", "cross", "point", "rescue")
ACTION_WORDS = dict(random="Random", line="Line trap", cross="Turned line trap", point="Point trap", rescue="Rescue point trap")
ACTION_COLOURS = dict(random="#8C8C8C", line="#0072B2", cross="#56B4E9", point="#009E73", rescue="#D55E00")
STOPPED = "#D55E00"                # 提前停下的运行
MASS_RUNS = 512                    # 估算大批用时的时候按多少条运行算（2026-12-08 那一批的条数）
FREQUENCY_EDGES_MHZ = (0.0, 0.5, 1.0, 1.5, 2.0, 2.75)   # batch 里按音调分档的边（每一档含上边）


def segments(step_trap, step_turn):
    """把各步按“哪种声阱、转了几对”分段：[(第一步, 最后一步的下一步, 声阱, 转了几对), ...]。"""
    key = np.column_stack([step_trap, step_turn])
    edges = np.concatenate([[0], np.flatnonzero((np.diff(key, axis=0) != 0).any(axis=1)) + 1, [len(key)]])
    return [(int(b), int(e), int(step_trap[b]), int(step_turn[b])) for b, e in zip(edges[:-1], edges[1:])]


def bands(ax, parts, edges_s, turning, since_s=0.0):
    """按段画底色（隔一段一块浅灰），上沿写每一段是哪种声阱（turning：写声阱那条线转到了多少度）。since_s 以前就结束的段不画。"""
    for b, e, kind, turn in parts:
        if edges_s[e] <= since_s:
            continue
        if (turn if turning else kind) % 2:
            ax.axvspan(edges_s[b], edges_s[e], color=BAND, lw=0, zorder=0)
        angle = f"{TURN_PER_PAIR_DEG * turn:g}°"
        word = (f"Trap line at {angle}" if e - b > 6 else angle) if turning else trap_figures.TRAP_WORDS[kind]
        ax.text((edges_s[b] + edges_s[e]) / 2, 1.02, word, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=TEXT_PT, color=INK)


def quartiles(ax, x, values, **look):
    """各次的中位数画一条线，上下四分位画色带。"""
    low, mid, high = np.percentile(values, [25, 50, 75], axis=0)
    ax.fill_between(x, low, high, color=look["color"], alpha=0.16, lw=0, zorder=2)
    return ax.plot(x, mid, zorder=3, **look)[0]


def trap_fields(site, cfg, plans, record, trapped, case, along_um, across_um):
    """这个起点每一种“声阱、转了几对”的声压幅值底色（kPa，横 × 沿）：{(声阱, 转了几对): 网格}。旋钮照 planner/trap.py 的算法重算。"""
    discs = helmet.load_discs(HERE / cfg["helmet"]["file"])
    stem = chip.walled_stem(chip.load_cavity(Path(site["simulator_root"]), cfg["chip"]["apparatus"]))
    pair_list, _ = pairs.pair_axes(discs)
    command, tone = record["settings"]["commands"], float(trapped["tone_Hz"])
    unit = helmet.unit_sound(discs, tone, stem, cfg["helmet"], "cpu", None)
    centre_m = plans["centre_m"][case]
    every = [pairs.pair_commands(discs, pair_list, tone, centre_m[None], stem, cfg["helmet"], command["strength"], unit, point=point,
                                 fan=command.get("fan", 0)) for point in (0.0, command["point"])]
    step_turn = plans["step_turn"] if "step_turn" in plans.files else np.zeros(len(plans["step_trap"]), int)
    out = {}
    for kind, turn in {(int(k), int(t)) for k, t in zip(plans["step_trap"], step_turn)}:
        which = (int(plans["group_pair"][0]) + turn) % len(pair_list)
        _, _, _, timing_rad, amplitude, _, _ = next(c for c in every[kind] if c[:2] == (which, 1))
        out[kind, turn] = pair_figures.pressure_map(discs, np.flatnonzero(amplitude[0] > 0), tone, amplitude[0], timing_rad[0], along_um, across_um,
                                                    centre_m[2]) / 1e3
    return out, step_turn


def trap_movie(site, folders, case, g, curves, turning, path):
    """同一个起点、同一组，folders 里每种设置一格；下面两张曲线。
    curves：[(纵轴的名字, {设置: 每个存下来的时刻一个数}, 黑色参考线（每个存下来的时刻一个数）或 None), 两项]。"""
    first = next(iter(folders.values()))
    plans, record, trapped = np.load(first / "PLANS.npz"), json.loads((first / "PLANS.json").read_text()), np.load(first / "TRAPPED.npz")
    run = Run(DATA / "runs" / f"run_{plans['seed'][case]:06d}")
    first_frame = int(plans["step"][case]) * run.frames_per_step
    _, inside, _ = pairs.main_members(run.folder, int(plans["step"][case]), plans["main_id"][case])
    _, outline_along, outline_across = next(o for o in run.outlines(first_frame) if o[0] == plans["main_id"][case])
    centre, radii_um = plans["centre_m"][case, [1, 0]] * 1e6, run.radii_m * 1e6
    moved = {name: np.load(folder / "executions" / f"case_{case:03d}_{record['groups'][g]}" / "outcome.npz") for name, folder in folders.items()}
    times_s = next(iter(moved.values()))["dense_times_s"]
    half = 1.25 * max(np.percentile(np.abs(m["dense_positions_m"][:, inside][:, :, [1, 0]] * 1e6 - centre), 99.5) for m in moved.values()) + 2 * radii_um.max()
    close = np.linspace(-half, half, 81)
    fields, step_turn = trap_fields(site, run.cfg, plans, record, trapped, case, centre[0] + close, centre[1] + close)
    steps = plans["step_trap"]
    step_of = np.minimum(np.searchsorted(trapped["moments"], np.arange(len(times_s)), side="right") - 1, len(steps) - 1)
    parts = segments(steps, step_turn)

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=DPI)
    place = lambda x, y, w, h: fig.add_axes([x / WIDTH_IN, y / HEIGHT_IN, w / WIDTH_IN, h / HEIGHT_IN])
    tile, pitch = 1.72, 1.76
    shows = []
    for a, (name, m) in enumerate(moved.items()):
        ax = place(0.06 + a * pitch, HEIGHT_IN - 0.04 - tile, tile, tile)
        image = ax.imshow(fields[int(steps[0]), int(step_turn[0])], cmap=FIELD_MAP, vmin=0, vmax=PRESSURE_TOP_KPA, interpolation="bilinear", zorder=0,
                          extent=(centre[0] - half, centre[0] + half, centre[1] + half, centre[1] - half))
        ax.plot(outline_along, outline_across, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=4)
        legend_box(ax, [Line2D([], [], color=COLOURS[name], lw=1.6, label=WORDS[name].replace(" as one", "\nas one"))])
        dot = EllipseCollection(2 * radii_um, 2 * radii_um, 0.0, units="xy", offsets=np.zeros((len(radii_um), 2)), offset_transform=ax.transData,
                                facecolors=np.where(inside, MAIN, GREY), edgecolors="white", linewidths=0.25, zorder=6)
        ax.add_collection(dot)
        ax.set_xlim(centre[0] - half, centre[0] + half)
        ax.set_ylim(centre[1] + half, centre[1] - half)
        framed(ax)
        shows.append((dot, m["dense_positions_m"], image))
    stamp = fig.text(1 - 0.08 / WIDTH_IN, 1 - 0.08 / HEIGHT_IN, "", ha="right", va="top", fontsize=TEXT_PT, color=INK)   # 时刻写在整张画面的右上角
    bar = next(length for length in (20, 50, 100, 200) if length > 0.3 * half)
    side = 0.06 + len(moved) * pitch + 0.14                      # 画面右边空着的地方：比例尺、图例、色条
    top = HEIGHT_IN - 0.24
    fig.add_artist(Line2D([side / WIDTH_IN, (side + bar * tile / (2 * half)) / WIDTH_IN], [top / HEIGHT_IN] * 2, transform=fig.transFigure, color=INK,
                          lw=1.4, solid_capstyle="butt"))
    fig.text((side + bar * tile / (2 * half) + 0.06) / WIDTH_IN, top / HEIGHT_IN, f"{bar} µm", ha="left", va="center", fontsize=TEXT_PT, color=INK)
    fig.legend(handles=[Line2D([], [], color=MAIN, marker="o", ms=3.5, lw=0, label="Main cluster"),
                        Line2D([], [], color=GREY, marker="o", ms=3.5, lw=0, label="Other particles"),
                        Line2D([], [], color=INK, lw=0.7, ls=(0, (3, 2)), label="Start outline")]
               + ([Line2D([], [], color=INK, lw=0.9, label="Direction of the trap line")] if turning else []),
               loc="upper left", bbox_to_anchor=(side / WIDTH_IN, (top - 0.16) / HEIGHT_IN), fontsize=TEXT_PT, handlelength=1.3, labelspacing=0.3,
               borderaxespad=0.0)
    bar_ax = place(side, HEIGHT_IN - 0.04 - tile + 0.30, 1.30, 0.09)
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, PRESSURE_TOP_KPA), cmap=FIELD_MAP), cax=bar_ax, orientation="horizontal",
                 ticks=[0, 6, 12], extend="max").set_label("Pressure amplitude (kPa)", labelpad=2)
    bar_ax.tick_params(length=2)

    cursors = []
    for column, (name, each, reference) in enumerate(curves):
        ax = place(0.52 + column * 3.52, 0.40, 2.86, 1.36)
        bands(ax, parts, trapped["times_s"], turning)
        if reference is not None:
            ax.plot(times_s, reference, color=INK, lw=0.9, zorder=2)
        for a, (law, curve) in enumerate(each.items()):
            ax.plot(times_s[:len(curve)], curve, color=COLOURS[law], lw=1.3, zorder=3 + a)
        cursors.append(ax.axvline(0, color=INK, lw=0.8, zorder=8))
        ax.set_xlim(times_s[0], times_s[-1])
        ax.set_xlabel("Time (s)", labelpad=1)
        ax.set_ylabel(name, labelpad=3)

    def show(frame):
        kind, turn = int(steps[step_of[frame]]), int(step_turn[step_of[frame]])
        for dot, positions_m, image in shows:
            dot.set_offsets(positions_m[min(frame, len(positions_m) - 1)][:, [1, 0]] * 1e6)
            image.set_data(fields[kind, turn])
        word = f"Line trap at {TURN_PER_PAIR_DEG * turn:g}°" if turning else trap_figures.TRAP_WORDS[kind]
        stamp.set_text(f"{word}\nt = {times_s[frame]:.2f} s")
        for cursor in cursors:
            cursor.set_xdata([times_s[frame], times_s[frame]])

    writer = FFMpegWriter(fps=FRAMES_PER_SECOND, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "16"])
    with writer.saving(fig, str(path), dpi=DPI):
        for frame in list(range(0, len(times_s), MOVIE_EVERY)) + [len(times_s) - 1] * HOLD_FRAMES:
            show(frame)
            writer.grab_frame()
    style.save(fig, path.parent, path.stem)
    plt.close(fig)
    print("saved", path)


def lettered(fig, axes, dx=0.055, y=None):
    """各子图左上角的粗体小写字母。"""
    for ax, letter in zip(axes, "abcdefgh"):
        box = ax.get_position()
        fig.text(box.x0 - dx, box.y1 + 0.012 if y is None else y, letter, fontsize=8, fontweight="bold", ha="left", va="bottom", color=INK)


def silent_numbers(folder):
    """不出声那一组每个起点的几个数。"""
    z = np.load(HERE / folder / "CYCLED.npz")
    g = list(z["groups"]).index(SILENT_GROUP)
    frame = lambda key: z["frame_" + key][:, g]
    return dict(finished=int(z["done"][:, g].sum()), starts=int(len(z["done"])), diameter_um=frame("diameter_um")[:, 0].tolist(),
                touching_before=frame("touching")[:, 0].tolist(), touching_change=(frame("touching")[:, -1] - frame("touching")[:, 0]).tolist(),
                moved_um=frame("moved_um")[:, -1].tolist(), diameter_change_um=(frame("diameter_um")[:, -1] - frame("diameter_um")[:, 0]).tolist(),
                camera_share=frame("camera_share")[:, -1].tolist(), camera_pieces=frame("camera_pieces")[:, -1].tolist())


def trial_numbers(folder, seeds):
    """生成器试算里这几条运行的总数和每条走完几步。"""
    per_run = {r["seed"]: r for r in json.loads((HERE / folder / "DATASET.json").read_text())["per_run"]}
    data = np.load(HERE / folder / "dataset.npz")
    rows = np.isin(data["seed"], seeds)
    return dict(particles=[per_run[s]["particles"] for s in seeds], steps_done=[per_run[s]["steps_done"] for s in seeds],
                runs_complete=sum(per_run[s]["reason"] is None for s in seeds), samples=int(rows.sum()),
                samples_with_a_lost_clump=int(data["lost"][rows].any(axis=1).sum()),
                run_seconds=float(sum(per_run[s]["seconds"] for s in seeds)))


def d1(site_json, out_dir, movies="yes"):
    site, out_dir = json.loads(Path(site_json).read_text()), Path(out_dir)
    style.use_arial()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    silent = {name: silent_numbers(SILENT[name]) for name in ("with_adhesion", "no_adhesion")}
    folders = {name: HERE / folder for name, folder in TRAP.items()}
    tables = trap_tables(DATA, folders)
    plans, record, trapped, measured, _ = tables["no_adhesion"]
    sizes, asis = record["settings"]["starts"]["sizes"], int(np.flatnonzero(plans["group_spread"] == 0)[0])
    spread = int(np.flatnonzero(plans["group_spread"] == 1)[0])
    moments, times = trapped["moments"], measured["times_s"]
    ends = [e for _, e, _, _ in segments(trapped["step_trap"], np.zeros(len(trapped["step_trap"]), int))]      # 每一段结束是第几步结束
    seeds = list(range(12))
    trial = {name: trial_numbers(folder, seeds) for name, folder in TRIAL.items()}

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(style.PAGE_WIDTH_IN, 2.55))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.165, top=0.80, wspace=0.38)
    for name, s in silent.items():
        a.plot(s["diameter_um"], s["touching_change"], ls="none", marker="o" if name == "with_adhesion" else "D", ms=4.2, mfc=COLOURS[name], mec="white",
               mew=0.4, label=WORDS[name], zorder=3)
    a.axhline(0, color=GREY, lw=0.5, zorder=1)
    a.set_ylim(-0.6, 0.6)
    a.set_xlabel("Cluster diameter (µm)")
    a.set_ylabel("Change in touching\nneighbours per particle")
    a.text(0.97, 0.05, "0.102 s without sound", transform=a.transAxes, ha="right", va="bottom", fontsize=TEXT_PT, color=INK)
    a.legend(loc="upper left", fontsize=TEXT_PT, frameon=False, handletextpad=0.3, borderaxespad=0.2)
    shape = {}
    for name, (p, rec, _, _, r) in tables.items():
        for _, size, arm, where in trap_figures.arms(p, rec):         # 四种起点；每种里两个方向的各次放在一起
            ok = where & r["done"]
            relative = r["aspect"][ok] / r["aspect"][ok][:, :1]
            if arm == 0:
                quartiles(b, times, relative, color=COLOURS[name], ls=SIZE_LINES[size], lw=1.3)
            low, mid, high = np.percentile(relative[:, moments[ends]], [25, 50, 75], axis=0)
            shape.setdefault(name, {})[f"{size}_{'spread' if arm else 'as_is'}"] = dict(
                runs=int(where.sum()), finished=int(ok.sum()), aspect_over_start_at_phase_ends=dict(median=mid.tolist(), p25=low.tolist(), p75=high.tolist()),
                touching_at_start=float(np.median(r["touching"][ok][:, 0])), touching_at_end=float(np.median(r["touching"][ok][:, -1])),
                centre_moved_um_at_end=float(np.median(r["drift"][ok][:, -1])))
    b.axhline(1, color=GREY, lw=0.5, zorder=1)
    bands(b, segments(trapped["step_trap"], np.zeros(len(trapped["step_trap"]), int)), trapped["times_s"], False)
    b.set_xlim(times[0], times[-1])
    b.set_xlabel("Time (s)")
    b.set_ylabel("Length ÷ width, relative to the start")
    b.legend(handles=[Line2D([], [], color=COLOURS[name], lw=1.3, label=WORDS[name]) for name in tables]
             + [Line2D([], [], color=INK, lw=1.0, ls=SIZE_LINES[size], label=f"{size.capitalize()} clusters") for size in sizes],
             loc="upper left", fontsize=TEXT_PT, frameon=True, framealpha=LEGEND_ALPHA, edgecolor="none", handlelength=2.2, labelspacing=0.25, borderaxespad=0.3)
    for k, (name, t) in enumerate(trial.items()):
        c.plot(t["particles"], np.array(t["steps_done"]) + 0.28 * (k - 1), ls="none", marker="osD"[k], ms=4.0, mfc=COLOURS[name], mec="white", mew=0.4,
               label=WORDS[name].replace(", ", ",\n"), zorder=3 + k)
    c.set_xscale("log")
    c.set_xticks([10, 30, 100, 300])
    c.set_xticklabels(["10", "30", "100", "300"])
    c.set_xticks([], minor=True)
    c.set_ylim(-1.5, 21.5)
    c.set_yticks([0, 5, 10, 15, 20])
    c.set_xlabel("Particles in the run")
    c.set_ylabel("Steps completed (of 20)")
    c.legend(loc="center left", bbox_to_anchor=(0.0, 0.50), fontsize=TEXT_PT, frameon=False, handletextpad=0.2, labelspacing=0.45, borderaxespad=0.2)
    lettered(fig, (a, b, c), y=0.90)
    style.save(fig, out_dir, "fig_adjust_d1")
    plt.close(fig)

    chosen = {}
    if movies != "no":
        for size in sizes:   # 这一档里，不带粘力、原样的那一次走完第一段线形声阱时的长宽比最接近这一档中位数的那个起点
            r = tables["no_adhesion"][4]
            final = np.where((plans["size"] == record["sizes"].index(size)) & r["done"][:, asis], r["aspect"][:, asis, moments[ends[0]]] / r["aspect"][:, asis, 0], np.nan)
            case = int(np.nanargmin(np.abs(final - np.nanmedian(final))))
            run = Run(DATA / "runs" / f"run_{plans['seed'][case]:06d}")
            _, inside, bubbles = pairs.main_members(run.folder, int(plans["step"][case]), plans["main_id"][case])
            dense = {name: np.load(folder / "executions" / f"case_{case:03d}_{record['groups'][asis]}" / "outcome.npz")["dense_positions_m"]
                     for name, folder in folders.items()}
            touching = {name: np.array([trap_figures.packing(x.astype(float) * 1e6, run.radii_m * 1e6, inside, bubbles)[0] for x in d]) for name, d in dense.items()}
            aspect = {name: tables[name][4]["aspect"][case, asis] / tables[name][4]["aspect"][case, asis, 0] for name in folders}
            trap_movie(site, folders, case, asis, [("Length ÷ width, relative to the start", aspect, None),
                                                   ("Touching neighbours per particle", touching, None)], False, out_dir / f"d1_trap_{size}.mp4")
            chosen[size] = dict(case=case, seed=int(plans["seed"][case]), particles_in_cluster=int(inside.sum()),
                                aspect_over_start_at_end={name: float(v[-1]) for name, v in aspect.items()},
                                touching_at_start_and_end={name: [float(v[0]), float(v[-1])] for name, v in touching.items()})
    (out_dir / "ADJUST_D1.json").write_text(json.dumps(dict(
        silent=silent, trap=dict(phase_end_steps=ends, **shape), trial=dict(seeds=seeds, **trial), movies=chosen), indent=1) + "\n")
    print(json.dumps(dict(trap=shape, trial={k: {n: v for n, v in t.items() if n not in ("particles",)} for k, t in trial.items()}), indent=1))


def turning(folder):
    """“声阱转向”测试里每个算完的（起点, 组）：长轴方向（相对声阱一开始那条线，度）、粒子整体转了多少（度）、长宽比，都是每个存下来的时刻一个数。
    返回 (各项的 dict, 声阱那条线每一步转到了多少度, 存下来的时刻, 每一步开始是第几个时刻)。"""
    plans, record = np.load(folder / "PLANS.npz"), json.loads((folder / "PLANS.json").read_text())
    trapped, measured = np.load(folder / "TRAPPED.npz"), np.load(folder / "MEASURED.npz")
    axes = plans["pair_axis"]
    line_deg = np.degrees(np.arctan2(axes[:, 0], -axes[:, 1]))                       # 每一对的声阱那条线的方向
    first = int(plans["group_pair"][0])
    rows = dict(case=[], group=[], size=[], long_deg=[], rigid_deg=[], aspect=[])
    for case in range(len(plans["seed"])):
        _, inside, bubbles = pairs.main_members(DATA / "runs" / f"run_{plans['seed'][case]:06d}", int(plans["step"][case]), plans["main_id"][case])
        weights = bubbles[inside] / bubbles[inside].sum()
        for g, group in enumerate(record["groups"]):
            if not measured["done"][case, g]:
                continue
            x = np.load(folder / "executions" / f"case_{case:03d}_{group}" / "outcome.npz")["dense_positions_m"][:, inside, :2].astype(float)
            x = x - np.einsum("p,tpc->tc", weights, x)[:, None]
            before, after = x[:-1], x[1:]
            step = np.arctan2(np.einsum("p,tp->t", weights, before[..., 0] * after[..., 1] - before[..., 1] * after[..., 0]),
                              np.einsum("p,tpc,tpc->t", weights, before, after))
            values, vectors = np.linalg.eigh(measured["spread_um2"][case, g])
            relative = (np.degrees(np.arctan2(vectors[:, 1, 1], vectors[:, 0, 1])) - line_deg[first] + 90) % 180 - 90
            for key, value in (("case", case), ("group", g), ("size", int(plans["size"][case])), ("rigid_deg", np.degrees(np.concatenate([[0], np.cumsum(step)]))),
                               ("long_deg", np.degrees(np.unwrap(2 * np.radians(relative)) / 2)), ("aspect", np.sqrt(values[:, 1] / values[:, 0]))):
                rows[key].append(value)
    trap_deg = (line_deg[(first + plans["step_turn"]) % len(axes)] - line_deg[first]) % 180
    return {key: np.array(value) for key, value in rows.items()}, trap_deg, measured["times_s"], trapped["moments"]


def turn(site_json, out_dir, movies="yes"):
    site, out_dir = json.loads(Path(site_json).read_text()), Path(out_dir)
    style.use_arial()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    folders = {name: HERE / folder for name, folder in TURN.items()}
    static = np.load(HERE / TURN_STATIC / "TURN.npz")
    first = folders["turn"]
    plans, record = np.load(first / "PLANS.npz"), json.loads((first / "PLANS.json").read_text())
    trapped = np.load(first / "TRAPPED.npz")
    measured = {name: turning(folder) for name, folder in folders.items()}
    _, trap_deg, times, moments = measured["turn"]
    parts = segments(plans["step_trap"], plans["step_turn"])
    began = moments[parts[0][1]]                                                   # 声阱开始转的那个时刻
    step_of = np.minimum(np.searchsorted(moments, np.arange(len(times)), side="right") - 1, len(trap_deg) - 1)
    line = trap_deg[step_of]                                                       # 每个存下来的时刻声阱那条线的方向
    ends = [moments[e] for _, e, _, _ in parts]

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(style.PAGE_WIDTH_IN, 2.55))
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.165, top=0.80, wspace=0.34)
    for k, name in enumerate(folders):
        a.plot(static["block_particles"], static["turn_over_rigid"][:, k], ls="none", marker="oD"[k], ms=4.0, mfc=COLOURS[name], mec="white", mew=0.4,
               label=WORDS[name], zorder=3)
    a.axhline(1, color=GREY, lw=0.5, zorder=1)
    a.set_ylim(0, 1.6)
    a.set_xlabel("Particles in the bonded block")
    a.set_ylabel("Turning rate ÷ exact rigid-body rate")
    numbers = {}
    for ax, key, since in ((b, "long_deg", 0), (c, "rigid_deg", began)):
        bands(ax, parts, trapped["times_s"], True, times[since])
        ax.plot(times[since:], line[since:], color=INK, lw=0.9, zorder=4, label="Direction of the trap line")
        for name, (rows, _, _, _) in measured.items():
            values = rows[key] - rows[key][:, since:since + 1] * (since > 0)
            quartiles(ax, times[since:], values[:, since:], color=COLOURS[name], lw=1.3)
            numbers.setdefault(name, {})[key + ("_since_the_trap_began_to_turn" if since else "")] = dict(
                at_phase_ends_median=np.median(values[:, ends], axis=0).tolist(), at_phase_ends_min=values[:, ends].min(axis=0).tolist(),
                at_phase_ends_max=values[:, ends].max(axis=0).tolist())
            numbers[name]["runs"] = int(len(values))
            numbers[name]["aspect_at_phase_ends_median"] = np.median(rows["aspect"][:, ends], axis=0).tolist()
        ax.set_xlim(times[since], times[-1])
        ax.set_ylim(-12, 112)
        ax.set_yticks([0, 22.5, 45, 67.5, 90])
        ax.set_yticklabels(["0", "22.5", "45", "67.5", "90"])
        ax.set_xlabel("Time (s)")
    b.set_ylabel("Direction of the cluster's long axis (°)")
    c.set_ylabel("Rotation of the particles since\nthe trap began to turn (°)")
    fig.legend(handles=[Line2D([], [], color=COLOURS[name], lw=1.3, marker="oD"[k], ms=3.6, mec="white", mew=0.4, label=WORDS[name]) for k, name in enumerate(folders)]
               + [Line2D([], [], color=INK, lw=0.9, label="Direction of the trap line")], loc="upper center", bbox_to_anchor=(0.53, 1.0), ncol=3,
               fontsize=TEXT_PT, frameon=False, columnspacing=1.8)
    lettered(fig, (a, b, c), y=0.855)
    style.save(fig, out_dir, "fig_adjust_turn")
    plt.close(fig)

    chosen = {}
    if movies != "no":
        rows = measured["turn"][0]
        for size in sorted(set(rows["size"])):   # 这一档里原样的那一组、两种算法都算完的起点中，转动不按整块算时长轴落后得最接近这一档中位数的那个
            other = measured["no_turn"][0]
            keep = (other["size"] == size) & (other["group"] == 0) & np.isin(other["case"], rows["case"][rows["group"] == 0])
            lag = line[-1] - other["long_deg"][keep, -1]
            case = int(other["case"][keep][np.abs(lag - np.median(lag)).argmin()])
            name = record["sizes"][size]
            pick = lambda key, law: measured[law][0][key][(measured[law][0]["case"] == case) & (measured[law][0]["group"] == 0)][0]
            rigid = {law: np.where(np.arange(len(times)) >= began, pick("rigid_deg", law) - pick("rigid_deg", law)[began], np.nan) for law in folders}
            trap_movie(site, folders, case, 0, [("Direction of the long axis (°)", {law: pick("long_deg", law) for law in folders}, line),
                                               ("Rotation of the particles since\nthe trap began to turn (°)", rigid, np.where(np.arange(len(times)) >= began, line, np.nan))],
                       True, out_dir / f"turn_{name}.mp4")
            chosen[name] = dict(case=case, seed=int(plans["seed"][case]), long_axis_deg_at_end={law: float(pick("long_deg", law)[-1]) for law in folders},
                                rotation_deg_at_end={law: float(rigid[law][-1]) for law in folders})
    record_out = dict(
        static=dict(starts=int(len(static["case"])), block_particles=[int(static["block_particles"].min()), int(static["block_particles"].max())],
                    turn_over_rigid={name: dict(min=float(static["turn_over_rigid"][:, k].min()), median=float(np.median(static["turn_over_rigid"][:, k])),
                                                max=float(static["turn_over_rigid"][:, k].max())) for k, name in enumerate(folders)},
                    uniform_pull_difference_max=float(np.abs(static["uniform_difference"]).max()),
                    paired_forces_extra_over_force_max=float(np.abs(static["paired_extra_over_force"]).max()),
                    ceiling_turn_over_free=[float(static["ceiling_turn_over_free"].min()), float(static["ceiling_turn_over_free"].max())],
                    ceiling_tilt_extra_over_force_max=float(np.abs(static["ceiling_tilt_extra_over_force"]).max())),
        silent={name: silent_numbers(SILENT[name]) for name in ("no_adhesion", "turn")},
        trap_line_deg_at_phase_ends=[float(trap_deg[e - 1]) for _, e, _, _ in parts], phase_end_steps=[e for _, e, _, _ in parts],
        turning_trap=numbers, movies=chosen)
    (out_dir / "ADJUST_TURN.json").write_text(json.dumps(record_out, indent=1) + "\n")
    print(json.dumps(dict(static=record_out["static"], turning_trap=numbers), indent=1))


def run_movie(site, run, path):
    """一条有设计步的运行：上 = 粒子在这一步的声压底色上怎么动；下 = 每一步是哪一类动作。"""
    cfg, knobs = run.cfg, run.knobs
    discs = helmet.load_discs(HERE / cfg["helmet"]["file"])
    stem = chip.walled_stem(chip.load_cavity(Path(site["simulator_root"]), cfg["chip"]["apparatus"]))
    left, right, bottom, top = run.extent_um()
    along, across = np.linspace(left, right, 161), np.linspace(top, bottom, 91)
    height_m = float(np.median(run.positions_m[0, :, 2]))
    steps = run.steps
    fields = [pair_figures.pressure_map(discs, np.flatnonzero(knobs["amplitude_Pa_eq"][n] > 0), float(knobs["tone_Hz"][n]), knobs["amplitude_Pa_eq"][n],
                                        knobs["timing_rad"][n], along, across, height_m) / 1e3 for n in range(steps)]
    actions = [action_of(knobs["step_class"][n], knobs["trap_kind"][n]) for n in range(len(knobs["step_class"]))]
    radii_um = run.radii_m * 1e6

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=DPI)
    place = lambda x, y, w, h: fig.add_axes([x / WIDTH_IN, y / HEIGHT_IN, w / WIDTH_IN, h / HEIGHT_IN])
    width = 5.55
    tall = width * (bottom - top) / (right - left)
    ax = place(0.06, HEIGHT_IN - 0.04 - tall, width, tall)
    image = ax.imshow(fields[0], cmap=FIELD_MAP, vmin=0, vmax=PRESSURE_TOP_KPA, interpolation="bilinear", zorder=0, extent=(left, right, bottom, top))
    for wall in (-1, 1):
        ax.axhline(wall * stem["half_width_m"] * 1e6, color=INK, lw=0.6, zorder=2)
    dot = EllipseCollection(2 * radii_um, 2 * radii_um, 0.0, units="xy", offsets=np.zeros((len(radii_um), 2)), offset_transform=ax.transData,
                            facecolors=GREY, edgecolors="white", linewidths=0.15, zorder=6)
    ax.add_collection(dot)
    aim, = ax.plot([], [], ls="none", marker="+", ms=9, mew=1.1, color=INK, zorder=8)
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)
    framed(ax)
    legend_box(ax, [Line2D([], [], color=MAIN, marker="o", ms=3.5, lw=0, label="Cluster the trap is aimed at"),
                    Line2D([], [], color=GREY, marker="o", ms=3.5, lw=0, label="Other particles"),
                    Line2D([], [], color=INK, marker="+", ms=6, mew=1.0, lw=0, label="Where the trap is aimed"),
                    Line2D([], [], color=INK, lw=0.6, label="Channel wall")])
    stamp = ax.text(0.985, 0.97, "", transform=ax.transAxes, ha="right", va="top", fontsize=TEXT_PT, color=INK, zorder=7,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=LEGEND_ALPHA, pad=1.5))
    bar_um = 200
    ax.plot([right - 60 - bar_um, right - 60], [bottom - 50] * 2, color=INK, lw=1.4, solid_capstyle="butt", zorder=7)
    ax.text(right - 60 - bar_um / 2, bottom - 70, f"{bar_um} µm", ha="center", va="bottom", fontsize=TEXT_PT, color=INK, zorder=7)

    strip = place(0.06, 0.36, width, 0.22)
    for n, action in enumerate(actions):
        strip.add_patch(plt.Rectangle((n, 0), 1, 1, facecolor=ACTION_COLOURS[action], edgecolor="white", lw=0.6, alpha=1.0 if n < steps else 0.3))
    cursor = strip.axvline(0, color=INK, lw=1.0, zorder=5)
    strip.set_xlim(0, len(actions))
    strip.set_ylim(0, 1)
    strip.set_yticks([])
    strip.set_xticks(np.arange(0, len(actions) + 1, 5))
    strip.set_xlabel("Step", labelpad=1)
    for side in ("left", "right", "top"):
        strip.spines[side].set_visible(False)
    side = 0.06 + width + 0.16
    fig.legend(handles=[Patch(facecolor=ACTION_COLOURS[a], edgecolor="none", label=ACTION_WORDS[a]) for a in ACTIONS], title="Action of each step",
               title_fontsize=TEXT_PT, alignment="left", loc="upper left", bbox_to_anchor=(side / WIDTH_IN, 1.55 / HEIGHT_IN), fontsize=TEXT_PT,
               handlelength=1.0, labelspacing=0.3, borderaxespad=0.0, frameon=False)
    bar_ax = place(side, HEIGHT_IN - 0.75, 1.20, 0.09)
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, PRESSURE_TOP_KPA), cmap=FIELD_MAP), cax=bar_ax, orientation="horizontal",
                 ticks=[0, 6, 12], extend="max").set_label("Pressure amplitude (kPa)", labelpad=2)
    bar_ax.tick_params(length=2)

    frames = steps * run.frames_per_step + 1

    def show(frame):
        n = min(frame // run.frames_per_step, steps - 1)
        dot.set_offsets(run.positions_m[frame][:, [1, 0]] * 1e6)
        aimed = knobs["step_class"][n] != designed.RANDOM
        dot.set_facecolors(np.where(knobs["target_particles"][n] & aimed, MAIN, GREY))
        aim.set_data(*([[knobs["aim_m"][n, 1] * 1e6], [knobs["aim_m"][n, 0] * 1e6]] if aimed else [[], []]))
        image.set_data(fields[n])
        tone = knobs["tone_Hz"][n] / 1e6
        stamp.set_text(f"Step {n + 1}: {ACTION_WORDS[actions[n]].lower()}, {tone:g} MHz\nt = {run.times_s[frame]:.2f} s")
        cursor.set_xdata([frame / run.frames_per_step] * 2)

    writer = FFMpegWriter(fps=FRAMES_PER_SECOND, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "16"])
    with writer.saving(fig, str(path), dpi=DPI):
        for frame in list(range(frames)) + [frames - 1] * HOLD_FRAMES:
            show(frame)
            writer.grab_frame()
    style.save(fig, path.parent, path.stem)
    plt.close(fig)
    print("saved", path)


def action_of(step_class, trap_kind):
    """这一步算哪一类动作（ACTIONS 里的名字）。"""
    return "random" if step_class == designed.RANDOM else "rescue" if step_class == designed.RESCUE else designed.KINDS[trap_kind]


def by_frequency(batch_dir, runs):
    """小批试算的每一步按音调分档：试了几步、整条运行停在这一步的有几次、得到几条样本、有团找不到的有几条、
    粒子一步走了多远（每一步取全部粒子的中位数，微米）。另数找不到的团去了哪里（量法见本文件开头）。"""
    steps, rows = [], []                                                # 步：(音调, 停在这一步, 走了多远)；样本：(音调, 有团找不到)
    kinds = dict(left_the_view=0, in_view_not_tracked=0, no_particle_matched=0)
    for r in runs:
        folder, done = batch_dir / "runs" / f"run_{r['seed']:06d}", r["steps_done"]
        tone = np.load(folder / "knobs.npz")["tone_Hz"] / 1e6
        if r["reason"] is not None:
            steps.append((tone[done], True, np.nan))
        if done == 0:
            continue
        run = Run(folder)
        at = run.positions_m[::run.frames_per_step][:done + 1].astype(float)
        moved = np.median(np.linalg.norm(np.diff(at[:, :, :2], axis=0), axis=2), axis=1) * 1e6
        gone = run.samples["lost"][:done] & run.samples["before_mask"][:done]
        steps += [(tone[k], False, moved[k]) for k in range(done)]
        rows += [(tone[k], gone[k].any()) for k in range(done)]
        bubbles = np.bincount(run.start["member_group"], minlength=len(run.radii_m))
        half_across, half_along = (0.5e-6 * run.camera["um_per_px"] * count for count in run.camera["shape_px"])
        for k in np.flatnonzero(gone.any(axis=1)):
            before = camera.owners(at[k], run.view_centre_y_m, run.camera, camera.stored_outlines(run.objects, k * run.frames_per_step))
            inside = (np.abs(at[k + 1][:, 1] - run.view_centre_y_m) <= half_along) & (np.abs(at[k + 1][:, 0]) <= half_across)
            for slot in np.flatnonzero(gone[k]):
                mine = before == run.samples["before_id"][k, slot]
                if not mine.any():
                    kinds["no_particle_matched"] += 1
                elif (bubbles[mine] * inside[mine]).sum() < 0.5 * bubbles[mine].sum():
                    kinds["left_the_view"] += 1
                else:
                    kinds["in_view_not_tracked"] += 1
    tone, stopped, moved = (np.array(column) for column in zip(*steps))
    stopped = stopped.astype(bool)
    sample_tone, sample_lost = (np.array(column) for column in zip(*rows))
    bands = []
    for low, high in zip(FREQUENCY_EDGES_MHZ[:-1], FREQUENCY_EDGES_MHZ[1:]):
        here, there = (tone > low) & (tone <= high), (sample_tone > low) & (sample_tone <= high)
        bands.append(dict(above_MHz=low, up_to_MHz=high, steps_tried=int(here.sum()), run_stopped_in_the_step=int(stopped[here].sum()),
                          samples=int(there.sum()), samples_with_a_lost_cluster=int(sample_lost[there].sum()),
                          particle_travel_um=dict(zip(("p25", "median", "p75", "p90"), map(float, np.percentile(moved[here & ~stopped], [25, 50, 75, 90]))))))
    return dict(bands=bands, lost_clusters=kinds)


def batch(site_json, batch_dir, out_dir, seeds=None):
    site, batch_dir, out_dir = json.loads(Path(site_json).read_text()), Path(batch_dir), Path(out_dir)
    style.use_arial()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    summary, data = json.loads((batch_dir / "DATASET.json").read_text()), np.load(batch_dir / "dataset.npz")
    runs = summary["per_run"]
    wanted = runs[0]["steps_requested"] if "steps_requested" in runs[0] else int(max(r["steps_done"] for r in runs))
    share = np.array([r["designed_share"] for r in runs])
    done = np.array([r["steps_done"] for r in runs])
    complete = np.array([r["reason"] is None for r in runs])
    particles = np.array([r["particles"] for r in runs])
    seconds = np.array([r["seconds"] for r in runs])
    stopped_in = {}                                                     # 提前停下的运行停在哪一类动作的那一步里
    for r in (r for r in runs if r["reason"] is not None):
        knobs = np.load(batch_dir / "runs" / f"run_{r['seed']:06d}" / "knobs.npz")
        action = action_of(knobs["step_class"][r["steps_done"]], knobs["trap_kind"][r["steps_done"]])
        stopped_in[action] = stopped_in.get(action, 0) + 1
    action = np.array([action_of(c, k) for c, k in zip(data["step_class"], data["trap_kind"])])
    lost = data["lost"].any(axis=1)
    by_action = {}
    for name in ACTIONS:
        rows = action == name
        aimed = rows & (data["target_slot"] >= 0)
        by_action[name] = dict(samples=int(rows.sum()), with_a_lost_cluster=int(lost[rows].sum()),
                               lost_share=float(lost[rows].mean()) if rows.any() else None,
                               aimed_at_one_of_the_clusters=int(aimed.sum()),
                               target_seen_share=float(data["target_seen"][rows].mean()) if rows.any() and name != "random" else None,
                               target_seen_over_half=int((data["target_seen"][rows] > 0.5).sum()) if name != "random" else None)
    quiet = ~(data["split"] | data["merge"] | data["merge_with_other"])
    travel = {}
    for name in ACTIONS:                                                # 没有分裂合并的样本里，每个团一步走了多远（微米）
        moves = [np.linalg.norm(data["after"][i, t, :2] - data["before"][i, data["after_from"][i, t].argmax(), :2])
                 for i in np.flatnonzero((action == name) & quiet) for t in np.flatnonzero(data["after_mask"][i])
                 if data["before_mask"][i, data["after_from"][i, t].argmax()]]
        if moves:
            travel[name] = dict(clusters=len(moves), median=float(np.median(moves)), p90=float(np.percentile(moves, 90)))
    calls = [p for r in runs for p in r.get("parts", [])]
    per_share = {f"{value:g}": dict(runs=int((share == value).sum()), runs_stopped_early=int(((share == value) & ~complete).sum()),
                                    steps_done=int(done[share == value].sum())) for value in np.unique(share)}

    fig, axes = plt.subplots(2, 2, figsize=(style.PAGE_WIDTH_IN, 4.6))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.10, top=0.93, wspace=0.26, hspace=0.42)
    (a, b), (c, d) = axes
    rng = np.random.default_rng(0)
    jitter = rng.uniform(-0.045, 0.045, len(runs))
    for flag, colour, word in ((True, MAIN, "Ran all steps"), (False, STOPPED, "Stopped early")):
        a.plot(share[complete == flag] + jitter[complete == flag], done[complete == flag], ls="none", marker="o", ms=4.0, mfc=colour, mec="white", mew=0.4,
               label=word, zorder=3, clip_on=False)
    a.set_xticks(np.unique(share))
    a.set_ylim(-0.8, wanted + 0.8)
    a.set_yticks(np.arange(0, wanted + 1, 5))
    a.set_xlabel("Share of designed steps in the run")
    a.set_ylabel(f"Steps completed (of {wanted})")
    a.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=TEXT_PT, frameon=False, handletextpad=0.3, columnspacing=1.4, borderaxespad=0.2)
    x = np.arange(len(ACTIONS))
    counts = [by_action[name]["samples"] for name in ACTIONS]
    b.bar(x, counts, width=0.62, color=[ACTION_COLOURS[name] for name in ACTIONS], zorder=3)
    for k, count in enumerate(counts):
        b.text(k, count, f"{count}", ha="center", va="bottom", fontsize=TEXT_PT, color=INK)
    b.set_ylabel("Samples")
    b.set_ylim(0, 1.12 * max(counts))
    kept = [name for name in ACTIONS if by_action[name]["samples"]]
    xk = np.arange(len(kept))
    c.bar(xk - 0.19, [100 * by_action[name]["lost_share"] for name in kept], width=0.36, color="#7A7A7A", label="A cluster not found after the step", zorder=3)
    seen = [100 * by_action[name]["target_seen_share"] if name != "random" else 0 for name in kept]
    c.bar(xk + 0.19, seen, width=0.36, color=MAIN, label="Bubbles of the aimed-at cluster still tracked after the step", zorder=3)
    for k, name in enumerate(kept):
        c.text(k - 0.19, 100 * by_action[name]["lost_share"] + 1.5, f"{100 * by_action[name]['lost_share']:.0f}", ha="center", va="bottom", fontsize=TEXT_PT, color=INK)
        if name != "random":
            c.text(k + 0.19, seen[k] + 1.5, f"{seen[k]:.0f}", ha="center", va="bottom", fontsize=TEXT_PT, color=INK)
    c.set_ylim(0, 150)
    c.set_yticks([0, 25, 50, 75, 100])
    c.set_ylabel("Share (%)")
    c.legend(loc="upper left", fontsize=TEXT_PT, frameon=False, labelspacing=0.25, borderaxespad=0.2, handlelength=1.2)
    for ax, names in ((b, ACTIONS), (c, kept)):
        ax.set_xticks(np.arange(len(names)))
        ax.set_xticklabels([ACTION_WORDS[name].replace(" trap", "\ntrap").replace("Rescue point", "Rescue\npoint").replace("Turned line", "Turned\nline") for name in names])
    ran = done > 0
    for flag, colour, word in ((True, MAIN, "Ran all steps"), (False, STOPPED, "Stopped early")):
        keep = ran & (complete == flag)
        d.plot(particles[keep], seconds[keep] / done[keep], ls="none", marker="o", ms=4.0, mfc=colour, mec="white", mew=0.4, label=word, zorder=3)
    d.set_xscale("log")
    d.set_yscale("log")
    d.set_xlabel("Particles in the run")
    d.set_ylabel("Core-seconds per completed step")
    lettered(fig, (a, b, c, d), dx=0.07)
    style.save(fig, out_dir, "fig_adjust_batch")
    plt.close(fig)

    cause = by_frequency(batch_dir, runs)
    bands = cause["bands"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(style.PAGE_WIDTH_IN, 2.45))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.19, top=0.92, wspace=0.26)
    xb = np.arange(len(bands))
    shares = (("run_stopped_in_the_step", "steps_tried", STOPPED, "Steps in which the run stopped"),
              ("samples_with_a_lost_cluster", "samples", "#7A7A7A", "Samples with a cluster not found after the step"))
    for side, (count, of, colour, word) in zip((-0.19, 0.19), shares):
        values = [100 * band[count] / band[of] for band in bands]
        a.bar(xb + side, values, width=0.36, color=colour, label=word, zorder=3)
        for k, value in enumerate(values):
            a.text(k + side, value + 0.6, f"{value:.1f}" if value < 10 else f"{value:.0f}", ha="center", va="bottom", fontsize=TEXT_PT, color=INK)
    a.set_ylabel("Share (%)")
    a.set_ylim(0, 1.5 * max(100 * band["samples_with_a_lost_cluster"] / band["samples"] for band in bands))
    a.set_yticks(np.arange(0, 31, 10))
    a.legend(loc="upper right", fontsize=TEXT_PT, frameon=False, handlelength=1.2, labelspacing=0.25, borderaxespad=0.2)
    mid, low, high = (np.array([band["particle_travel_um"][name] for band in bands]) for name in ("median", "p25", "p75"))
    b.errorbar(xb, mid, yerr=[mid - low, high - mid], ls="none", marker="o", ms=4.0, mfc=MAIN, mec="white", mew=0.4, ecolor=MAIN, elinewidth=0.9, zorder=3)
    b.set_yscale("log")
    b.set_yticks([10, 30, 100, 300, 1000])
    b.set_yticklabels(["10", "30", "100", "300", "1000"])
    b.minorticks_off()
    b.set_ylabel("Particle travel in one step (µm)")
    for ax in (a, b):
        ax.set_xlim(-0.6, len(bands) - 0.4)
        ax.set_xticks(xb)
        ax.set_xticklabels([f"{band['above_MHz']:g}–{band['up_to_MHz']:g}" if band["above_MHz"] else f"≤ {band['up_to_MHz']:g}" for band in bands])
        ax.set_xlabel("Frequency of the step (MHz)")
    lettered(fig, (a, b), dx=0.07)
    style.save(fig, out_dir, "fig_adjust_batch_cause")
    plt.close(fig)

    if seeds is None:   # 自动挑两条：跑完了、设计步占一半的运行里，粒子最多的；跑完了、全是设计步的运行里，粒子最多的
        seeds = [max((r for r in runs if r["reason"] is None and r["designed_share"] == value), key=lambda r: r["particles"])["seed"] for value in (0.5, 1.0)]
    elif seeds == "no":
        seeds = []
    else:
        seeds = [int(s) for s in seeds.split(",")]
    for seed in seeds:
        run_movie(site, Run(batch_dir / "runs" / f"run_{seed:06d}"), out_dir / f"batch_run_{seed:06d}.mp4")
    record = dict(
        runs=len(runs), steps_per_run=wanted, runs_stopped_early=int((~complete).sum()), stopped_early_share=float((~complete).mean()),
        runs_by_designed_share=per_share, stopped_in_a_step_of_action=stopped_in,
        samples=int(len(lost)), samples_with_a_lost_cluster=int(lost.sum()), lost_share=float(lost.mean()), samples_by_action=by_action,
        cluster_travel_um_per_step=travel, steps_by_frequency=cause["bands"], lost_clusters=cause["lost_clusters"],
        particles_per_run=dict(min=int(particles.min()), median=float(np.median(particles)), max=int(particles.max())),
        core_hours_total=float(seconds.sum() / 3600), core_hours_per_run=float(seconds.mean() / 3600),
        core_seconds_per_run=dict(median=float(np.median(seconds)), max=float(seconds.max())),
        core_hours_for_a_mass_batch={"runs": MASS_RUNS, "core_hours": float(MASS_RUNS * seconds.mean() / 3600)},
        simulator_calls=dict(calls=len(calls), per_run_mean=len(calls) / len(runs),
                             overhead_s_per_call_median=float(np.median([p["call_s"] - p["wall_s"] for p in calls])) if calls else None,
                             overhead_share_of_simulation=float(sum(p["call_s"] - p["wall_s"] for p in calls) / sum(p["call_s"] for p in calls)) if calls else None),
        movies=seeds)
    (out_dir / "ADJUST_BATCH.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    {"d1": d1, "turn": turn, "batch": batch}[sys.argv[1]](*sys.argv[2:])
