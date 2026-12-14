"""“预训练数据生成前的调整清单”和它后面的“小批试算之后的改动清单”（都是 2026-12-14）各项核对的图和动画（英文）。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境）：
    python -m worldmodel.figures.adjust d1     SITE_JSON OUT_DIR [MOVIES]
    python -m worldmodel.figures.adjust turn   SITE_JSON OUT_DIR [MOVIES]
    python -m worldmodel.figures.adjust batch  SITE_JSON BATCH_DIR OUT_DIR [SEEDS]
    python -m worldmodel.figures.adjust wall   SITE_JSON DATA_DIR STATIC_DIR DRAG_DIR OUT_DIR [START] [OFFSET]
    python -m worldmodel.figures.adjust accept SITE_JSON BATCH_DIR BEFORE_DIR OUT_DIR [SEEDS] [CLEAN_DIR ...]
    python -m worldmodel.figures.adjust movie  SITE_JSON RUN_DIR OUT_MP4
    python -m worldmodel.figures.adjust hold   SITE_JSON OUT_MP4 RUN_DIR [RUN_DIR ...]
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
wall（改动清单的改动 2：通道壁的修正。STATIC_DIR = planner/flow.py 的 wall 写出的文件夹，DRAG_DIR = planner/drag.py 用
configs/drag_wall.json 算的“声阱挪一下”，DATA_DIR = 起点取自的那批运行），写出：
    ROUND2_WALL.json      图上用到的全部数
    fig_round2_wall       a 一块的整体速度被除以多少（1 + 强弱 ×（圆管公式的倍数 − 1）），对块的直径：线 = 公式，点 = 27 个压实起点里
                            最大的一块（仿真器实际用的数；均匀拉力下块的平均速度正好慢这么多倍）；
                          b 声阱挪开以后团走了声阱挪开距离的几成，对时间：START 这个起点、挪开 OFFSET 微米，四个强弱各一条线；
                          c 团走完 63 % 用的时间 ÷ 没有修正时的，对按起点时最大的一块估的倍数：6 个起点 × 挪开 20、40、80 微米 × 三个强弱
    round2_wall_follow.mp4  动画：START 这个起点、挪开 OFFSET 微米，四个强弱各一格；下面是 b 那几条线
accept（改动清单的改动 4：改完以后重跑的 48 条小批按新的验收项统计。BEFORE_DIR = 改动前的那一批，用来对照；CLEAN_DIR = 另算的
“全是不加扰动的长段”的几批，只用来看“干净的长段压不压得动”），写出：
    ROUND2_ACCEPT.json    验收表的全部数（两批各一份）、每一段长的设计步量到的长宽比、2000 个种子的动作表统计
    fig_round2_accept     a 运行怎么结束的（走完、按“画面里连着 3 步没有团”结束、粒子全部离场、被仿真器的保护停下、没有算完），两批；
                          b 找不到的团按原因分三类，每 100 条样本有几个，两批；c 按壁的强弱分三档，“有团还在画面里却跟丢”的样本占几成；
                          d 30 µm 以上的团里一步开始时长宽比超过 1.5 的占几成，按这条运行设计步占几成分开，两批；
                          e 不加扰动的线形段（对着 30 µm 以上的团、连着 10 步）：10 步以后的长宽比 ÷ 这一段开始时的，一段一个点
                            （对数纵轴；实心 = 这条运行的头一段，空心 = 后面的段，横线 = 中位数，贴边的三角 = 超出纵轴范围）；
                            一列 = 一组（CLEAN_DIR 的几批按音调怎么取、壁的强弱分开，最右是 BATCH_DIR 自己的）；
                          f 各类动作各得到多少条样本，两批
    fig_round2_plan       a 2000 个种子的动作表里设计步实际占几成，对这条运行抽到的成数（另画按“运行很长”的换算式会得到的）；
                          b 这 48 条运行每一步是哪一类动作（一行一条运行，白点 = 不加扰动的段，没算的步空着）
    round2_run_<编号>.mp4  动画：同 batch 的 batch_run_<编号>.mp4，另在右上角写已经有几个粒子从尽头离场
movie（任意一条跑完的运行的动画，画法同上；RUN_DIR = 这条运行的文件夹，OUT_MP4 = 写到哪里），写出 OUT_MP4 和最后一刻的 .png、.pdf
hold（几条运行并排的近景动画，看设计步对着的团被压成什么样），写出 OUT_MP4 和最后一刻的 .png、.pdf：一条运行一格，画面跟着这一步
    声阱对着的团（每一步开始时把画面中心挪到它那里），底色 = 这一步的声压幅值；下面是对着的团沿声阱那条线的长 ÷ 横着的宽随时间
    （对数纵轴，竖虚线 = 换了一段声阱）。几条运行要有一样的动作表（同一个种子的几种设置）
量法：
    找不到的团为什么找不到（accept）   用样本里的两个标记：这个团的泡一步以后不到一半还在画面里时，从尽头离场的比还在场、
                         但在画面外面的多 = 从尽头离场，否则 = 走出画面；一半以上还在画面里 = 还在画面里却跟丢。
                         改动前的那一批没有这两个标记，用 by_frequency 的量法（没有粒子离场时两种量法是同一个）
    压长的团             交给模型的团里等效直径 30 µm 以上的；长宽比 = 跟踪程序量的长 ÷ 宽
    一段设计步的长宽比   同 figures/trap.py：对着的团的粒子沿声阱那条线的方向的位置的标准差 ÷ 沿往线上压的方向（这一段用的那一对喇叭
                         的连线）的，按每个粒子代表几个泡加权；只用这一段开头在团里、那一刻还在场的粒子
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

from microbubble.hydrodynamics import TUBE_FACTOR_TOP, TUBE_RATIO_TOP, tube_factor

from ..datagen import camera, chip, designed, helmet, samples
from ..planner import drag, loosen, pairs
from . import pairs as pair_figures
from . import style
from . import trap as trap_figures
from .architecture import FRAME, INK, MAIN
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
# ---- 以下是“小批试算之后的改动清单”（wall、accept）用的 ----
# 一条运行怎么结束的：前三种是 generate.py 的 ended，后面是仿真器把整条运行停下的几种原因（STOPS：仿真器报的名字 → 这里的名字），
# 最后一种是开始算了、没有算完的运行（文件夹里没有 RUN.json）
ENDINGS = ("all_steps", "no_cluster_in_view", "all_particles_left", "stopped_particle_at_an_end", "stopped_particles_overlap", "stopped_other",
           "not_finished")
STOPS = dict(PRETRAIN_WALL_GUARD="stopped_particle_at_an_end", PRETRAIN_OVERLAP="stopped_particles_overlap")
ENDING_WORDS = dict(all_steps="Ran\nall\nsteps", no_cluster_in_view="Ended:\nview empty\nfor 3 steps", all_particles_left="Ended: all\nparticles\nleft",
                    stopped_particle_at_an_end="Stopped:\nparticle\nat an end", stopped_particles_overlap="Stopped:\nparticles\noverlap",
                    stopped_other="Stopped:\nother", not_finished="Not\nfinished")
CAUSES = ("left_the_view", "left_at_an_end", "in_view_not_tracked")                # 找不到的团为什么找不到
CAUSE_WORDS = dict(left_the_view="Left the\nview", left_at_an_end="Left at a\nchannel end", in_view_not_tracked="In view,\nnot tracked")
WALL_EDGES = (0.0, 0.5, 1.0, 1.5)  # 按壁的强弱分三档的边（每一档含下边）
BIG_UM, LONG_ASPECT = 30.0, 1.5    # “压长的团”：等效直径不小于这么多微米的团里，长宽比超过这个数的
LOW_TONE_HZ = 2.0e6                # 设计步的音调低于它的算“2 MHz 以下”
LONG_HOLD = 10                     # 一段设计步连着保持不少于这么多步才算“长段”
COSTLY_PARTICLES = 400             # 粒子超过这么多个的运行另算它们占用时的多少
PLAN_SEEDS = 2000                  # 动作表的统计用多少个种子
BEFORE_COLOUR = "#8C8C8C"          # 改动前的那一批（这一批用 MAIN）
WALL_COLOURS = ("#8C8C8C", "#56B4E9", "#0072B2", "#D55E00")    # 壁的强弱从小到大（Okabe–Ito）
TONE_COLOURS = dict(fixed="#0072B2", drawn="#E69F00")          # 一段设计步的音调：每步都是 2.75 MHz、每步各抽各的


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

    here = np.isfinite(run.positions_m[:, :, 0])                         # 帧 × 粒子：还在场没有（到了尽头离场的粒子之后是空值）
    spots = np.where(here[:, :, None], run.positions_m[:, :, [1, 0]] * 1e6, right + 1e4)   # 离了场的挪到画面外面，不画

    def show(frame):
        n = min(frame // run.frames_per_step, steps - 1)
        dot.set_offsets(spots[frame])
        aimed = knobs["step_class"][n] != designed.RANDOM
        dot.set_facecolors(np.where(knobs["target_particles"][n] & aimed, MAIN, GREY))
        aim.set_data(*([[knobs["aim_m"][n, 1] * 1e6], [knobs["aim_m"][n, 0] * 1e6]] if aimed else [[], []]))
        image.set_data(fields[n])
        tone = knobs["tone_Hz"][n] / 1e6
        left = int((~here[frame]).sum())
        quiet = f", loudness {knobs['loudness'][n]:.2f}" if "loudness" in knobs and knobs["loudness"][n] < 1 else ""   # 随机步的总音量（小于 1 时写出来）
        stamp.set_text(f"Step {n + 1}: {ACTION_WORDS[actions[n]].lower()}, {tone:g} MHz{quiet}\nt = {run.times_s[frame]:.2f} s"
                       + (f"\n{left} particle{'s' if left > 1 else ''} left at a channel end" if left else ""))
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

def wall_movie(site, data_dir, drag_dir, table, record, strengths, start, offset, path):
    """同一个起点、声阱挪开 offset 微米：壁的强弱从小到大各一格；下面是团走了声阱挪开距离的几成随时间。"""
    names, step_s = record["jobs"], record["step_s"]
    scene = drag.Scene(site, data_dir, table, start, record["settings"]["trap"])
    run = Run(scene.folder)
    radii_um = run.radii_m * 1e6
    axis = scene.axis[[1, 0]]                                                 # 画面里的方向：（沿, 横）
    across = np.array([-axis[1], axis[0]])
    middle = scene.centre_m[[1, 0]] * 1e6 + offset / 2 * axis - np.array([0.0, 12.0])
    half = offset / 2 + 0.5 * float(table["diameter_at_start_um"][start]) + 42.0
    close = np.linspace(-half, half, 81)
    one = scene.knobs([offset])[0]
    field = pair_figures.pressure_map(scene.discs, np.flatnonzero(one["amplitude_Pa_eq"] > 0), one["tone_Hz"], one["amplitude_Pa_eq"], one["timing_rad"],
                                      middle[0] + close, middle[1] + close, scene.centre_m[2]) / 1e3
    first_frame = int(table["step"][start]) * run.frames_per_step
    _, outline_along, outline_across = next(o for o in run.outlines(first_frame) if o[0] == table["main_id"][start])
    trap_at = scene.centre_m[[1, 0]] * 1e6 + offset * axis
    ends = np.array([trap_at - 3 * half * across, trap_at + 3 * half * across])

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=DPI)
    place = lambda x, y, w, h: fig.add_axes([x / WIDTH_IN, y / HEIGHT_IN, w / WIDTH_IN, h / HEIGHT_IN])
    tile = (WIDTH_IN - 0.08) / len(strengths) - 0.04
    curve = place(0.52, 0.40, 4.93, 1.36)
    shows = []
    for k, strength in enumerate(strengths):
        j = int(np.flatnonzero((table["job_start"] == start) & (table["job_law"] == k) & (table["job_kind"] == 0) & (table["job_value"] == offset))[0])
        outcome = np.load(drag_dir / "executions" / names[j] / "outcome.npz")
        ax = place(0.06 + k * (tile + 0.04), HEIGHT_IN - 0.04 - tile, tile, tile)
        ax.imshow(field, cmap=FIELD_MAP, vmin=0, vmax=PRESSURE_TOP_KPA, interpolation="bilinear", zorder=0,
                  extent=(middle[0] - half, middle[0] + half, middle[1] + half, middle[1] - half))
        ax.plot(outline_along, outline_across, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=4)
        ax.plot(ends[:, 0], ends[:, 1], color=INK, lw=0.9, zorder=5)
        legend_box(ax, [Line2D([], [], color=WALL_COLOURS[k], lw=1.6, label=f"Wall strength {strength:g}" if strength else "No wall factor")])
        dot = EllipseCollection(2 * radii_um, 2 * radii_um, 0.0, units="xy", offsets=np.zeros((len(radii_um), 2)), offset_transform=ax.transData,
                                facecolors=np.where(scene.inside, MAIN, GREY), edgecolors="white", linewidths=0.25, zorder=6)
        ax.add_collection(dot)
        if k == 0:
            bar, low = 50, middle[1] + 0.90 * half
            ax.plot([middle[0] - 0.92 * half, middle[0] - 0.92 * half + bar], [low, low], color=INK, lw=1.4, solid_capstyle="butt", zorder=7)
            ax.text(middle[0] - 0.92 * half + bar / 2, low - 0.03 * half, f"{bar} µm", ha="center", va="bottom", fontsize=TEXT_PT, color=INK, zorder=7,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=LEGEND_ALPHA, pad=1.0))
        ax.set_xlim(middle[0] - half, middle[0] + half)
        ax.set_ylim(middle[1] + half, middle[1] - half)
        framed(ax)
        if k == len(strengths) - 1:    # 时刻写在最右一格的右上角
            stamp = ax.text(0.97, 0.97, "", transform=ax.transAxes, ha="right", va="top", fontsize=TEXT_PT, color=INK, zorder=7,
                            bbox=dict(facecolor="white", edgecolor="none", alpha=LEGEND_ALPHA, pad=1.5))
        n = int(np.isfinite(table["times_s"][j]).sum())
        curve.plot(table["times_s"][j, :n], table["along_um"][j, :n] / offset, color=WALL_COLOURS[k], lw=1.3, zorder=3 + k)
        shows.append(dict(dot=dot, moved=outcome["dense_positions_m"], times_s=outcome["dense_times_s"]))
    last_s = float(1.25 * np.nanmax(table["reach_s"][(table["job_start"] == start) & (table["job_value"] == offset)]) / (1 - np.exp(-1)))
    keep = np.flatnonzero(shows[0]["times_s"] <= last_s)
    curve.axhline(drag.REACH, color=GREY, lw=0.6, ls=(0, (3, 2)), zorder=1)
    cursor = curve.axvline(0, color=INK, lw=0.8, zorder=8)
    curve.set_xlim(0, shows[0]["times_s"][keep[-1]])
    curve.set_ylim(-0.05, 1.12)
    curve.set_xlabel("Time (s)", labelpad=1)
    curve.set_ylabel("Cluster travel ÷ trap shift", labelpad=3)
    fig.legend(handles=[Line2D([], [], color=MAIN, marker="o", ms=3.5, lw=0, label="Main cluster"),
                        Line2D([], [], color=INK, lw=0.7, ls=(0, (3, 2)), label="Start outline"),
                        Line2D([], [], color=INK, lw=0.9, label="Zero-pressure line"),
                        Line2D([], [], color=GREY, lw=0.6, ls=(0, (3, 2)), label="63 % of the shift")],
               loc="upper left", bbox_to_anchor=(5.74 / WIDTH_IN, 2.20 / HEIGHT_IN), frameon=False, borderpad=0.0, labelspacing=0.3, handletextpad=0.5,
               handlelength=1.3, borderaxespad=0.0, fontsize=TEXT_PT)
    fig.text(5.78 / WIDTH_IN, 1.38 / HEIGHT_IN, f"Line trap placed {offset:.0f} µm\nfrom the cluster at t = 0.",
             ha="left", va="top", fontsize=TEXT_PT, color=INK, linespacing=1.35)
    bar_ax = place(5.78, 0.52, 1.00, 0.09)
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, PRESSURE_TOP_KPA), cmap=FIELD_MAP), cax=bar_ax, orientation="horizontal",
                 ticks=[0, 6, 12], extend="max").set_label("Pressure amplitude (kPa)", labelpad=2)
    bar_ax.tick_params(length=2)

    def show(m):
        for each in shows:
            each["dot"].set_offsets(each["moved"][m][:, [1, 0]] * 1e6)
        now_s = shows[0]["times_s"][m]
        stamp.set_text(f"t = {1e3 * now_s:.0f} ms")
        cursor.set_xdata([now_s, now_s])

    writer = FFMpegWriter(fps=FRAMES_PER_SECOND, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "16"])
    with writer.saving(fig, str(path), dpi=DPI):
        for m in list(keep) + [keep[-1]] * HOLD_FRAMES:
            show(m)
            writer.grab_frame()
    style.save(fig, path.parent, path.stem)
    plt.close(fig)
    print("saved", path)


def wall(site_json, data_dir, static_dir, drag_dir, out_dir, start=None, offset=40.0):
    site, data_dir, static_dir, drag_dir, out_dir = json.loads(Path(site_json).read_text()), Path(data_dir), Path(static_dir), Path(drag_dir), Path(out_dir)
    style.use_arial()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    static, checked = np.load(static_dir / "WALL.npz"), json.loads((static_dir / "WALL.json").read_text())
    table, record = np.load(drag_dir / "FOLLOWED.npz"), json.loads((drag_dir / "FOLLOWED.json").read_text())
    strengths = [record["settings"]["laws"][law].get("wall_strength", 0.0) for law in record["laws"]]
    height_um = 1e6 * checked["channel_height_m"]
    factor, diameter = static["tube_factor"], static["block_diameter_um"]       # 27 个起点里最大的一块：圆管公式的倍数、直径
    chosen = np.array(record["chosen_starts"])
    start = int(chosen[np.argsort(diameter[chosen])[len(chosen) // 2]]) if start is None else int(start)
    offset = float(offset)
    law, value, job_start = table["job_law"], table["job_value"], table["job_start"]
    reach = lambda s, k, o: float(table["reach_s"][(job_start == s) & (law == k) & (value == o)][0])

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(style.PAGE_WIDTH_IN, 2.45))
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.18, top=0.91, wspace=0.40)
    wide = np.linspace(0.0, 1.0 * height_um, 400)
    for k, strength in enumerate(strengths):
        if strength:
            slow = lambda d: 1 + strength * (np.minimum(tube_factor(d / height_um), TUBE_FACTOR_TOP) - 1)
            a.plot(wide, slow(wide), color=WALL_COLOURS[k], lw=1.2, label=f"Wall strength {strength:g}", zorder=2)
            a.plot(diameter, 1 + strength * (factor - 1), ls="none", marker="o", ms=2.8, mfc="white", mec=WALL_COLOURS[k], mew=0.7, zorder=3)
    a.plot([], [], ls="none", marker="o", ms=2.8, mfc="white", mec=INK, mew=0.7, label="Blocks of the 27\npacked clusters")
    highest = 1 + max(strengths) * (TUBE_FACTOR_TOP - 1)
    a.plot([TUBE_RATIO_TOP * height_um] * 2, [0, highest], color=GREY, lw=0.6, ls=(0, (3, 2)), zorder=1)
    a.text(TUBE_RATIO_TOP * height_um - 3, 1.5, "formula valid\nup to here", ha="right", va="center", fontsize=TEXT_PT, color=INK)
    a.set_xlim(0, height_um)
    a.set_ylim(0, 1.36 * highest)                                              # 上面空出来放图例
    a.set_yticks(np.arange(0, highest + 1, 2))
    a.set_xlabel("Block diameter (µm)")
    a.set_ylabel("Rigid motion of the block divided by")
    a.legend(loc="upper left", ncol=2, fontsize=TEXT_PT, frameon=False, handlelength=1.3, labelspacing=0.3, columnspacing=0.9, borderaxespad=0.2)
    for k, strength in enumerate(strengths):
        j = int(np.flatnonzero((job_start == start) & (law == k) & (value == offset))[0])
        n = int(np.isfinite(table["times_s"][j]).sum())
        b.plot(1e3 * table["times_s"][j, :n], table["along_um"][j, :n] / offset, color=WALL_COLOURS[k], lw=1.2,
               label=f"Wall strength {strength:g}" if strength else "No wall factor", zorder=3)
    b.axhline(drag.REACH, color=GREY, lw=0.6, ls=(0, (3, 2)), zorder=1)
    b.set_xlim(0, 1e3 * 2.2 * reach(start, len(strengths) - 1, offset))
    b.set_ylim(-0.03, 1.1)
    b.set_xlabel("Time after the trap is placed (ms)")
    b.set_ylabel("Cluster travel ÷ trap shift")
    b.legend(loc="lower right", fontsize=TEXT_PT, frameon=False, handlelength=1.3, labelspacing=0.3, borderaxespad=0.3)
    rows = []
    top = 1.1 * (1 + max(strengths) * (factor[chosen].max() - 1))
    c.plot([1, top], [1, top], color=GREY, lw=0.6, zorder=1)
    for s in chosen:
        for o in np.unique(value):
            for k, strength in enumerate(strengths):
                if strength:
                    rows.append(dict(start=int(s), size=("medium", "large")[int(table["size"][s]) - 1], cluster_diameter_um=float(table["diameter_at_start_um"][s]),
                                     largest_block_diameter_um=float(diameter[s]), offset_um=float(o), wall_strength=strength, reach_ms_without=1e3 * reach(s, 0, o),
                                     reach_ms=1e3 * reach(s, k, o), measured=reach(s, k, o) / reach(s, 0, o), predicted=float(1 + strength * (factor[s] - 1))))
                    c.plot(rows[-1]["predicted"], rows[-1]["measured"], ls="none", marker="o" if rows[-1]["size"] == "medium" else "s", ms=3.4,
                           mfc="white", mec=WALL_COLOURS[k], mew=0.8, zorder=3)
    c.set_xlim(1, top)
    c.set_ylim(1, top)
    c.set_xlabel("Factor of the largest block at the start")
    c.set_ylabel("Time to cover 63 % of the shift\n÷ time without the wall factor")
    c.legend(handles=[Line2D([], [], ls="none", marker="o", ms=3.4, mfc="white", mec=INK, mew=0.8, label="Medium clusters"),
                      Line2D([], [], ls="none", marker="s", ms=3.4, mfc="white", mec=INK, mew=0.8, label="Large clusters")],
             loc="upper left", fontsize=TEXT_PT, frameon=False, handletextpad=0.3, labelspacing=0.3, borderaxespad=0.2)
    lettered(fig, (a, b, c), dx=0.055)
    style.save(fig, out_dir, "fig_round2_wall")
    plt.close(fig)

    wall_movie(site, data_dir, drag_dir, table, record, strengths, start, offset, out_dir / "round2_wall_follow.mp4")
    ratio = np.array([row["measured"] / row["predicted"] for row in rows])
    of_size = lambda size: [row["measured"] / row["predicted"] for row in rows if row["size"] == size]
    estimate = [row for row in rows if row["wall_strength"] == 1.0]            # 强弱 1 = 圆管公式的估计
    made = dict(
        channel_height_um=height_um, strengths=strengths,
        without_time_stepping=dict(
            starts=int(len(factor)), block_diameter_um=[float(diameter.min()), float(np.median(diameter)), float(diameter.max())],
            tube_factor=[float(factor.min()), float(np.median(factor)), float(factor.max())],
            identical_when_strength_is_zero=f"{int(static['identical'].sum())} of {static['identical'].size}",
            uniform_pull_largest_error=float(np.abs(static["uniform_error"]).max()), under_a_ceiling_largest_error=float(np.abs(static["ceiling_error"]).max()),
            relative_motion_largest_change=float(np.abs(static["relative_error"]).max())),
        trap_moved=dict(jobs=int(table["done"].size), done=int(table["done"].sum()), rows=rows,
                        measured_over_predicted=dict(min=float(ratio.min()), median=float(np.median(ratio)), max=float(ratio.max())),
                        measured_over_predicted_by_size={size: [float(np.min(of_size(size))), float(np.median(of_size(size))), float(np.max(of_size(size)))]
                                                         for size in ("medium", "large")},
                        at_strength_1={name: [float(min(row[name] for row in estimate)), float(max(row[name] for row in estimate))]
                                       for name in ("measured", "predicted")}),
        movie=dict(start=start, offset_um=offset, seed=int(table["seed"][start]), cluster_diameter_um=float(table["diameter_at_start_um"][start]),
                   largest_block_diameter_um=float(diameter[start]), tube_factor=float(factor[start])))
    (out_dir / "ROUND2_WALL.json").write_text(json.dumps(made, indent=1) + "\n")
    print(json.dumps({key: value for key, value in made.items() if key != "trap_moved"}, indent=1), json.dumps(made["trap_moved"]["measured_over_predicted_by_size"]))


def batch_numbers(batch_dir):
    """一批小批试算的验收项里只用 DATASET.json、dataset.npz 就能算的那些（改动前后的两批都能算）。返回 (数, 每条样本的几个数组)。"""
    summary, data = json.loads((batch_dir / "DATASET.json").read_text()), np.load(batch_dir / "dataset.npz")
    runs = summary["per_run"]
    # 这条运行怎么结束的。被仿真器停下的按原因分；改动 1 之前的一批没有 ended 这一项，没被停下的就是走完了
    ended = [r.get("ended", "all_steps") if r["reason"] is None else next((kind for name, kind in STOPS.items() if name in r["reason"]), "stopped_other")
             for r in runs]
    unfinished = sorted(int(folder.name[4:]) for folder in (batch_dir / "runs").glob("run_*") if not (folder / "RUN.json").is_file())
    seconds, particles = (np.array([r[name] for r in runs], float) for name in ("seconds", "particles"))
    share = data["designed_share"]
    size = data["before_extra"][..., samples.EXTRAS.index("eq_diam_um")]
    length, width = (data["before"][..., samples.NUMBERS.index(name)] for name in ("length_um", "width_um"))
    big = data["before_mask"] & (size >= BIG_UM)
    long = big & (length > LONG_ASPECT * width)
    count = lambda rows: dict(clusters=int(big[rows].sum()), stretched=int(long[rows].sum()), share=float(long[rows].sum() / big[rows].sum()))
    stretched = {f"{value:g}": count(share == value) for value in np.unique(share)}
    stretched["all"] = count(slice(None))
    action = np.array([action_of(c, k) for c, k in zip(data["step_class"], data["trap_kind"])])
    aimed = data["step_class"] == designed.DESIGNED
    lost = data["lost"] & data["before_mask"]
    costly = particles > COSTLY_PARTICLES
    made = dict(
        runs=len(runs), runs_started=len(runs) + len(unfinished), runs_not_finished=unfinished,
        runs_by_end={kind: len(unfinished) if kind == "not_finished" else ended.count(kind) for kind in ENDINGS},
        runs_that_ran_all_steps_or_ended_by_rule=sum(ended.count(kind) for kind in ENDINGS[:3]),
        samples=int(len(share)), samples_per_run=len(share) / len(runs),
        samples_with_a_lost_cluster=int(lost.any(axis=1).sum()), lost_clusters=int(lost.sum()),
        stretched_clusters_by_designed_share=stretched,
        samples_by_action={name: int((action == name).sum()) for name in ACTIONS},
        designed_steps=int(aimed.sum()), designed_steps_below_2MHz=int((aimed & (data["tone_Hz"] < LOW_TONE_HZ)).sum()),
        designed_steps_below_2MHz_share=float((aimed & (data["tone_Hz"] < LOW_TONE_HZ)).sum() / aimed.sum()),
        core_hours_total=float(seconds.sum() / 3600), runs_over_400_particles=int(costly.sum()),
        core_hours_in_runs_over_400_particles=float(seconds[costly].sum() / 3600), share_of_time_in_runs_over_400_particles=float(seconds[costly].sum() / seconds.sum()),
        core_seconds_per_run=dict(median=float(np.median(seconds)), max=float(seconds.max())),
        core_hours_for_a_mass_batch={"runs": MASS_RUNS, "core_hours": float(MASS_RUNS * seconds.mean() / 3600)})
    each = dict(share=share, lost=lost)
    if "left_fraction" in data.files:    # 改动 1 以后的一批：找不到的团按原因分三类；再按这条运行壁的强弱分档
        in_view = 1 - data["left_fraction"] - data["outside_fraction"]
        kept = lost & (in_view >= 0.5)
        at_end = lost & ~kept & (data["left_fraction"] >= data["outside_fraction"])
        causes = dict(left_the_view=lost & ~kept & ~at_end, left_at_an_end=at_end, in_view_not_tracked=kept)
        strength, of_run = data["wall_strength"], np.array([r["wall_strength"] for r in runs])
        bands = []
        for low, high in zip(WALL_EDGES[:-1], WALL_EDGES[1:]):
            rows = (strength >= low) & (strength < high)
            bands.append(dict(from_strength=low, below_strength=high, runs=int(((of_run >= low) & (of_run < high)).sum()), samples=int(rows.sum()),
                              samples_with_a_cluster_lost_in_view=int(kept[rows].any(axis=1).sum()),
                              share=float(kept[rows].any(axis=1).mean()), clusters_lost_in_view=int(kept[rows].sum()),
                              samples_with_a_lost_cluster=int(lost[rows].any(axis=1).sum()), clusters_lost=int(lost[rows].sum())))
        calls = [part for r in runs for part in r["parts"]]
        made.update(
            lost_clusters_by_cause={name: int(flags.sum()) for name, flags in causes.items()}, lost_in_view_by_wall_strength=bands,
            samples_with_bubbles_leaving_at_an_end=int((data["left_bubbles"] > 0).sum()),
            runs_with_particles_leaving_at_an_end=sum(r["particles_left"] > 0 for r in runs), particles_that_left_at_an_end=sum(r["particles_left"] for r in runs),
            particles_at_the_start=int(particles.sum()),
            simulator_calls=dict(calls=len(calls), ended_by_a_particle_at_an_end=sum(part["status"] == "PARTICLES_AT_END" for part in calls),
                                 overhead_share_of_simulation=float(sum(part["call_s"] - part["wall_s"] for part in calls) / sum(part["call_s"] for part in calls))))
        each.update(causes)
    return made, each


def line_aspect(at_m, target, bubbles, axis):
    """对着的团沿声阱那条线的长 ÷ 往线上压的方向的宽，和它的直径（微米）；量法见本文件开头“一段设计步的长宽比”。
    at_m：粒子 × 2 的位置（离了场的是空值）；target：哪些粒子算这个团的；axis：这一段用的那一对喇叭的连线方向。
    还在场的不到 3 个粒子时量不出来，两个数都是空值。"""
    here = target & np.isfinite(at_m[:, 0])
    if here.sum() < 3:
        return np.nan, np.nan
    weights = bubbles[here] / bubbles[here].sum()
    away = at_m[here] - weights @ at_m[here]
    along, across = weights @ (away @ np.array([-axis[1], axis[0]])) ** 2, weights @ (away @ axis) ** 2
    return float(np.sqrt(along / across)), float(loosen.DIAMETER * np.sqrt((along + across) / 2) * 1e6)


def holds(batch_dir, discs):
    """一批运行里每一段设计步（同一种声阱连着保持、实际算完的那几步）对着的团被压成什么样。量法见本文件开头“一段设计步的长宽比”；
    点形声阱没有“那条线”，按头一对喇叭的连线量。返回每一段一个 dict（aspect：这一段每一步开始时和最后一步结束时的长宽比；
    high_tone：这一段是不是高音调的那一类，2026-12-14 第三轮以前造的运行没有这个标记，记 None）。"""
    axes = pairs.pair_axes(discs)[1]
    rows = []
    for r in json.loads((batch_dir / "DATASET.json").read_text())["per_run"]:
        if not r["steps_done"]:
            continue
        run = Run(batch_dir / "runs" / f"run_{r['seed']:06d}")
        k, steps = run.knobs, run.steps
        bubbles = np.bincount(run.start["member_group"], minlength=len(run.radii_m))
        at = run.positions_m[::run.frames_per_step, :, :2].astype(float)       # 每一步开始（上一步结束）那一刻
        aimed = k["step_class"][:steps] == designed.DESIGNED
        for n in np.flatnonzero(aimed & (k["hold_step"][:steps] == 0)):
            last = n
            while last + 1 < steps and aimed[last + 1] and k["hold_step"][last + 1] == k["hold_step"][last] + 1:
                last += 1
            measured = [line_aspect(at[m], k["target_particles"][n], bubbles, axes[k["trap_pair"][n]]) for m in range(n, last + 2)]
            aspect, wide = [value for value, _ in measured], measured[0][1]
            tones = k["tone_Hz"][n:last + 1]
            rows.append(dict(folder=batch_dir.name, seed=r["seed"], kind=designed.KINDS[k["trap_kind"][n]], first_step=int(n), steps=int(last - n + 1),
                             drawn_steps=int(k["hold_length"][n]), perturbation=float(k["perturbation"][n]), wall_strength=r["wall_strength"],
                             tone="fixed" if np.all(tones == run.cfg["designed"]["rescue_tone_Hz"]) else "drawn", tones_MHz=(tones / 1e6).tolist(),
                             high_tone=bool(k["high_tone_hold"][n]) if "high_tone_hold" in k else None,
                             particles=int(k["target_particles"][n].sum()), diameter_um=wide, aspect=aspect))
    return rows


def plan_numbers(cfg, plates):
    """改动 3a 的统计：PLAN_SEEDS 个种子的动作表里设计步实际占几成（按这条运行抽到的成数分开），和按“运行很长”的换算式会得到的。"""
    d, steps = cfg["designed"], cfg["knobs"]["steps_per_run"]
    plans = [designed.draw_plan(seed, cfg, plates) for seed in range(PLAN_SEEDS)]
    share = np.array([plan["designed_share"] for plan in plans])
    kinds = np.array([np.bincount(plan["step_class"], minlength=3) for plan in plans]) / steps      # 种子 × (随机, 设计, 捞回来)
    mean_hold = (1 - d["long_hold_probability"]) * np.mean(d["hold_steps"]) + d["long_hold_probability"] * np.mean(d["hold_steps_long"])
    rows = []
    for value in d["share_choices"]:
        here = share == value
        plain = value / (mean_hold - (mean_hold - 1) * value)                   # 运行很长时的换算
        rows.append(dict(share_drawn=value, seeds=int(here.sum()), chance_per_draw=float(designed.start_chance(value, d, steps)),
                         designed_share_mean=float(kinds[here, designed.DESIGNED].mean()),
                         designed_share_standard_error=float(kinds[here, designed.DESIGNED].std(ddof=1) / np.sqrt(here.sum())),
                         rescue_share_mean=float(kinds[here, designed.RESCUE].mean()),
                         designed_share_with_long_run_formula=float(designed.expected_designed(plain, d, steps) / steps)))
    first = [(plan["hold_length"][n], plan["perturbation"][n]) for plan in plans
             for n in np.flatnonzero((plan["step_class"] == designed.DESIGNED) & (plan["hold_step"] == 0))]
    drawn_steps, size = (np.array(column) for column in zip(*first))
    aimed = np.concatenate([plan["step_class"] == designed.DESIGNED for plan in plans])
    tone = np.concatenate([plan["trap_tone_Hz"] for plan in plans])
    return dict(seeds=PLAN_SEEDS, steps_per_run=steps, mean_hold_steps=float(mean_hold), by_share=rows,
                steps_by_class=dict(zip(("random", "designed", "rescue"), kinds.mean(axis=0).tolist())),
                holds=int(len(size)), holds_drawn_long_share=float((drawn_steps >= d["hold_steps_long"][0]).mean()), holds_clean_share=float((size == 0).mean()),
                designed_steps_below_2MHz_share=float((tone[aimed] < LOW_TONE_HZ).mean()))


def accept(site_json, batch_dir, before_dir, out_dir, seeds=None, *clean_dirs):
    site, batch_dir, before_dir, out_dir = json.loads(Path(site_json).read_text()), Path(batch_dir), Path(before_dir), Path(out_dir)
    style.use_arial()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    now, each = batch_numbers(batch_dir)
    before, _ = batch_numbers(before_dir)
    # 改动前的那一批找不到的团去了哪里：没有粒子离场，用 by_frequency 的量法（“没有粒子对上”的那一个单列）
    old = by_frequency(before_dir, json.loads((before_dir / "DATASET.json").read_text())["per_run"])["lost_clusters"]
    before["lost_clusters_by_cause"] = dict(left_the_view=old["left_the_view"], left_at_an_end=0, in_view_not_tracked=old["in_view_not_tracked"],
                                            no_particle_matched=old["no_particle_matched"])
    runs = json.loads((batch_dir / "DATASET.json").read_text())["per_run"]
    cfg = json.loads((batch_dir / "runs" / f"run_{runs[0]['seed']:06d}" / "RUN.json").read_text())["config"]
    discs = helmet.load_discs(HERE / cfg["helmet"]["file"])
    plans = plan_numbers(cfg, len(discs))
    held = [row for folder in (batch_dir, *map(Path, clean_dirs)) for row in holds(folder, discs)]
    # 干净的长段：不加扰动、线形（含转过去的线形）、对着 30 µm 以上的团、连着算完了至少 LONG_HOLD 步
    clean = [row for row in held if row["perturbation"] == 0 and row["kind"] != "point" and row["steps"] >= LONG_HOLD and row["diameter_um"] >= BIG_UM
             and np.isfinite(row["aspect"][LONG_HOLD])]
    groups = {}                                                         # (文件夹, 音调怎么取, 壁的强弱) → 这一组的各段
    for row in clean:
        groups.setdefault((row["folder"], row["tone"], round(row["wall_strength"], 3) if row["folder"] != batch_dir.name else "as drawn"), []).append(row)
    spread = lambda values: dict(holds=len(values), min=float(np.min(values)), p25=float(np.percentile(values, 25)), median=float(np.median(values)),
                                 p75=float(np.percentile(values, 75)), max=float(np.max(values))) if len(values) else dict(holds=0)
    after = lambda rows, steps: [row["aspect"][steps] / row["aspect"][0] for row in rows if np.isfinite(row["aspect"][steps])]
    clean_numbers = [dict(
        folder=folder, tone=tone, wall_strength=strength, holds=len(rows), aspect_after_10_steps_over_start=spread(after(rows, LONG_HOLD)),
        holds_over_1p2=int(np.sum(np.array(after(rows, LONG_HOLD)) > 1.2)), holds_over_1p5=int(np.sum(np.array(after(rows, LONG_HOLD)) > 1.5)),
        aspect_at_the_start=spread([row["aspect"][0] for row in rows]), aspect_after_10_steps=spread([row["aspect"][LONG_HOLD] for row in rows]),
        aspect_after_1_step_over_start=spread(after(rows, 1)), aspect_after_5_steps_over_start=spread(after(rows, 5)),
        first_hold_of_the_run=spread(after([row for row in rows if row["first_step"] == 0], LONG_HOLD)),
        later_holds=spread(after([row for row in rows if row["first_step"] > 0], LONG_HOLD)),
        later_holds_aspect_at_the_start=spread([row["aspect"][0] for row in rows if row["first_step"] > 0])) for (folder, tone, strength), rows in groups.items()]

    fig, axes = plt.subplots(2, 3, figsize=(style.PAGE_WIDTH_IN, 4.7))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.10, top=0.91, wspace=0.38, hspace=0.52)
    (a, b, c), (d, e, f) = axes
    pair = ((before, BEFORE_COLOUR, "Batch before the changes", -0.19), (now, MAIN, "Batch after the changes", 0.19))

    def bars(ax, names, value, label, words, apart=False):
        """两批并排的柱子：value(这一批的数, 名字) → 柱高，label → 柱顶上写什么。apart：柱子窄、数字比柱子宽时，两批的数各往外侧靠，免得压在一起。"""
        for numbers, colour, word, side in pair:
            heights = [value(numbers, name) for name in names]
            ax.bar(np.arange(len(names)) + side, heights, width=0.36, color=colour, label=word, zorder=3)
            for k, name in enumerate(names):
                ax.text(k + (np.sign(side) * 0.03 if apart else side), heights[k], label(numbers, name),
                        ha=("right" if side < 0 else "left") if apart else "center", va="bottom", fontsize=TEXT_PT, color=INK)
        ax.set_xticks(np.arange(len(names)))
        ax.set_xticklabels([words[name] for name in names])
        ax.set_xlim(-0.6, len(names) - 0.4)

    happened = [kind for kind in ENDINGS if before["runs_by_end"][kind] or now["runs_by_end"][kind]]
    bars(a, happened, lambda numbers, name: numbers["runs_by_end"][name], lambda numbers, name: f"{numbers['runs_by_end'][name]}", ENDING_WORDS)
    a.set_ylabel("Runs")
    a.set_ylim(0, 1.18 * max(before["runs_started"], now["runs_started"]))
    fig.legend(handles=[Patch(facecolor=colour, edgecolor="none", label=word) for _, colour, word, _ in pair], loc="upper center", bbox_to_anchor=(0.5, 1.0),
               ncol=2, fontsize=TEXT_PT, frameon=False, handlelength=1.2, columnspacing=2.0, borderaxespad=0.3)
    per_100 = lambda numbers, name: 100 * numbers["lost_clusters_by_cause"][name] / numbers["samples"]
    bars(b, CAUSES, per_100, lambda numbers, name: f"{numbers['lost_clusters_by_cause'][name]}", CAUSE_WORDS)
    b.set_ylabel("Clusters not found per 100 samples")
    b.set_ylim(0, 1.22 * max(per_100(numbers, name) for numbers in (before, now) for name in CAUSES))
    bands = now["lost_in_view_by_wall_strength"]
    c.bar(np.arange(len(bands)), [100 * band["share"] for band in bands], width=0.55, color=MAIN, zorder=3)
    for k, band in enumerate(bands):
        c.text(k, 100 * band["share"], f"{band['samples_with_a_cluster_lost_in_view']} of {band['samples']}", ha="center", va="bottom", fontsize=TEXT_PT, color=INK)
    c.set_xticks(np.arange(len(bands)))
    c.set_xticklabels([f"{band['from_strength']:g}–{band['below_strength']:g}" for band in bands])
    c.set_xlim(-0.6, len(bands) - 0.4)
    c.set_ylim(0, 1.22 * max(100 * band["share"] for band in bands))
    c.set_xlabel("Wall strength of the run")
    c.set_ylabel("Samples with a cluster in view\nbut not tracked (%)")
    for numbers, colour, word, _ in pair:
        rows = numbers["stretched_clusters_by_designed_share"]
        values = sorted(float(key) for key in rows if key != "all")
        d.plot(values, [100 * rows[f"{value:g}"]["share"] for value in values], color=colour, lw=1.2, marker="o", ms=4.0, mfc=colour, mec="white", mew=0.4, zorder=3)
    d.set_xticks(sorted(float(key) for key in now["stretched_clusters_by_designed_share"] if key != "all"))
    d.set_ylim(0, None)
    d.set_xlabel("Share of designed steps in the run")
    d.set_ylabel(f"Clusters ≥ {BIG_UM:g} µm with length ÷ width\nabove {LONG_ASPECT:g} at the start of a step (%)")
    # e：一段一个点（结束时的长宽比 ÷ 开始时的）。一组一列：补充的几组按音调怎么取、壁的强弱排，小批自己的放最右；实心 = 这条运行的头一段，
    # 空心 = 后面的段；横线 = 这一组的中位数；超出纵轴范围的点画成贴边的三角
    low, high = 0.125, 8.0
    heads = {}                                                          # 列上方写的字 → 这几列的横坐标
    for (folder, tone, strength), rows in groups.items():
        own = folder == batch_dir.name
        centre = 4.8 if own else (0.0 if tone == "fixed" else 2.2) + (1.0 if strength else 0.0)
        heads.setdefault("48-run\nbatch" if own else "2.75 MHz\nevery step" if tone == "fixed" else "Frequency drawn\nevery step", []).append(centre)
        colour = INK if own else TONE_COLOURS[tone]
        values = np.array(after(rows, LONG_HOLD))
        offsets = (np.argsort(np.argsort(values)) % 5 - 2) * 0.11
        for value, offset, row in zip(values, offsets, rows):
            e.plot(centre + offset, np.clip(value, low / 1.12, high * 1.12), ls="none", marker="v" if value < low else "^" if value > high else "o", ms=3.2,
                   mfc=colour if row["first_step"] == 0 else "white", mec=colour, mew=0.8, zorder=3)
        e.plot([centre - 0.38, centre + 0.38], [np.median(values)] * 2, color=INK, lw=1.2, zorder=4)
    e.axhline(1.0, color=GREY, lw=0.6, zorder=1)
    for words, centres in heads.items():
        e.text(np.mean(centres), 1.03, words, transform=e.get_xaxis_transform(), ha="center", va="bottom", fontsize=TEXT_PT, color=INK, linespacing=1.1)
    e.set_yscale("log")
    e.set_ylim(low / 1.3, high * 1.3)
    e.set_yticks([0.125, 0.25, 0.5, 1, 2, 4, 8])
    e.set_yticklabels(["0.125", "0.25", "0.5", "1", "2", "4", "8"])
    e.minorticks_off()
    e.set_xlim(-0.6, 5.4)
    e.set_xticks([0.0, 1.0, 2.2, 3.2, 4.8])
    e.set_xticklabels(["0", "1", "0", "1", f"{WALL_EDGES[0]:g}–{WALL_EDGES[-1]:g}"])
    e.set_xlabel("Wall strength of the run")
    e.set_ylabel("Cluster length ÷ width after\n10 steps, relative to the start")
    e.legend(handles=[Line2D([], [], ls="none", marker="o", ms=3.2, mfc=GREY, mec=GREY, mew=0.8, label="First hold"),
                      Line2D([], [], ls="none", marker="o", ms=3.2, mfc="white", mec=GREY, mew=0.8, label="Later hold")],
             loc="lower left", fontsize=TEXT_PT, frameon=False, handletextpad=0.2, labelspacing=0.25, borderaxespad=0.2)
    bars(f, ACTIONS, lambda numbers, name: numbers["samples_by_action"][name], lambda numbers, name: f"{numbers['samples_by_action'][name]}",
         {name: ACTION_WORDS[name].replace(" trap", "\ntrap").replace("Rescue point", "Rescue\npoint").replace("Turned line", "Turned\nline") for name in ACTIONS},
         apart=True)
    f.set_ylabel("Samples")
    f.set_ylim(0, 1.15 * max(numbers["samples_by_action"][name] for numbers in (before, now) for name in ACTIONS))
    lettered(fig, (a, b, c, d, e, f), dx=0.065)
    style.save(fig, out_dir, "fig_round2_accept")
    plt.close(fig)

    fig, (a, b) = plt.subplots(1, 2, figsize=(style.PAGE_WIDTH_IN, 3.6), gridspec_kw=dict(width_ratios=(1.0, 1.75)))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.13, top=0.87, wspace=0.36)
    rows = plans["by_share"]
    a.plot([0, 1], [0, 1], color=GREY, lw=0.6, zorder=1)
    a.plot([row["share_drawn"] for row in rows], [row["designed_share_with_long_run_formula"] for row in rows], ls="none", marker="s", ms=4.2, mfc="white",
           mec=BEFORE_COLOUR, mew=0.9, label="Conversion valid for long runs", zorder=2)
    a.errorbar([row["share_drawn"] for row in rows], [row["designed_share_mean"] for row in rows], yerr=[2 * row["designed_share_standard_error"] for row in rows],
               ls="none", marker="o", ms=4.0, mfc=MAIN, mec="white", mew=0.4, ecolor=MAIN, elinewidth=0.9, label=f"Conversion in use, {PLAN_SEEDS} seeds", zorder=3)
    a.set_xticks([row["share_drawn"] for row in rows])
    a.set_xlabel("Share of designed steps drawn for the run")
    a.set_ylabel(f"Mean share of designed steps in {plans['steps_per_run']} steps")
    a.legend(loc="upper left", fontsize=TEXT_PT, frameon=False, handletextpad=0.3, labelspacing=0.3, borderaxespad=0.2)
    order = sorted(runs, key=lambda r: (r["designed_share"], r["seed"]))
    for row, r in enumerate(order):
        k = np.load(batch_dir / "runs" / f"run_{r['seed']:06d}" / "knobs.npz")
        for n in range(r["steps_done"]):
            b.add_patch(plt.Rectangle((n, row), 1, 1, facecolor=ACTION_COLOURS[action_of(k["step_class"][n], k["trap_kind"][n])], edgecolor="white", lw=0.3))
        clear = np.flatnonzero((k["step_class"][:r["steps_done"]] == designed.DESIGNED) & (k["perturbation"][:r["steps_done"]] == 0))
        b.plot(clear + 0.5, np.full(len(clear), row + 0.5), ls="none", marker="o", ms=1.5, mfc="white", mec="none", zorder=3)
    shares = np.array([r["designed_share"] for r in order])
    for value in np.unique(shares):
        rows_here = np.flatnonzero(shares == value)
        b.plot([-0.3, -0.3], [rows_here[0] + 0.15, rows_here[-1] + 0.85], color=INK, lw=0.8, clip_on=False)
        b.text(-0.55, rows_here.mean() + 0.5, f"{value:g}", ha="right", va="center", fontsize=TEXT_PT, color=INK)
    b.set_xlim(0, plans["steps_per_run"])
    b.set_ylim(len(order), 0)
    b.set_yticks([])
    b.set_xticks(np.arange(0, plans["steps_per_run"] + 1, 5))
    b.set_xlabel("Step")
    b.set_ylabel("Runs, grouped by the share of designed steps drawn", labelpad=24)
    for side in ("left", "right", "top"):
        b.spines[side].set_visible(False)
    b.legend(handles=[Patch(facecolor=ACTION_COLOURS[name], edgecolor="none", label=ACTION_WORDS[name]) for name in ACTIONS]
             + [Line2D([], [], ls="none", marker="o", ms=2.4, mfc="white", mec=INK, mew=0.4, label="Hold without perturbation")],
             loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, fontsize=TEXT_PT, frameon=False, handlelength=1.0, handletextpad=0.4, columnspacing=1.6,
             labelspacing=0.3, borderaxespad=0.2)
    lettered(fig, (a, b), dx=0.065)
    style.save(fig, out_dir, "fig_round2_plan")
    plt.close(fig)

    if seeds is None:   # 自动挑两条：有粒子从尽头离场、又走完了的运行里离场最多的；设计步占 0.75 以上、走完了的运行里粒子最多的
        ran = [r for r in runs if r["ended"] == "all_steps"]
        seeds = [max(ran, key=lambda r: r["particles_left"])["seed"], max((r for r in ran if r["designed_share"] >= 0.75), key=lambda r: r["particles"])["seed"]]
    elif seeds == "no":
        seeds = []
    else:
        seeds = [int(seed) for seed in seeds.split(",")]
    for seed in seeds:
        run_movie(site, Run(batch_dir / "runs" / f"run_{seed:06d}"), out_dir / f"round2_run_{seed:06d}.mp4")
    stopped = []                                                        # 被仿真器停下的运行：停在哪一步、那一步是什么动作、什么音调
    for r in (r for r in runs if r["reason"] is not None):
        k = np.load(batch_dir / "runs" / f"run_{r['seed']:06d}" / "knobs.npz")
        n = r["steps_done"]
        stopped.append(dict(seed=r["seed"], particles=r["particles"], wall_strength=r["wall_strength"], reason=r["reason"], in_step=n,
                            action=action_of(k["step_class"][n], k["trap_kind"][n]), tone_MHz=float(k["tone_Hz"][n] / 1e6),
                            stem_peak_kPa=float(k["stem_peak_Pa"][n] / 1e3)))
    record = dict(batch=str(batch_dir), batch_before=str(before_dir), after_the_changes=now, before_the_changes=before, runs_stopped_by_the_simulator=stopped,
                  runs=[{key: r[key] for key in ("seed", "particles", "designed_share", "wall_strength", "steps_done", "ended", "particles_left", "seconds")} for r in runs],
                  clean_long_line_holds=dict(rule=f"designed holds with perturbation 0, line or turned line trap, aimed at a cluster of at least {BIG_UM:g} um, at least "
                                                  f"{LONG_HOLD} consecutive steps computed", groups=clean_numbers, holds=clean),
                  all_holds=held, plan_statistics=plans, movies=seeds)
    (out_dir / "ROUND2_ACCEPT.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({key: value for key, value in record.items() if key not in ("all_holds", "runs", "clean_long_line_holds")}, indent=1))
    print(json.dumps(clean_numbers, indent=1))


def movie(site_json, run_dir, path):
    style.use_arial()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    run_movie(json.loads(Path(site_json).read_text()), Run(Path(run_dir)), Path(path))


def hold_movie(site, runs, path, half_um=75.0):
    """几条运行并排，每条一格，画面跟着这一步声阱对着的团（每一步开始时把画面中心挪到它那里，一格宽 2 × half_um 微米）；
    下面是对着的团沿声阱那条线的长 ÷ 横着的宽随时间（每张画面量一次，量法同 holds；随机步里不量，曲线在那里断开）。几条运行要一样长。
    不到三条时一格和三条时一样大，几格居中。"""
    discs = helmet.load_discs(HERE / runs[0].cfg["helmet"]["file"])
    axes = pairs.pair_axes(discs)[1]
    steps, per = min(run.steps for run in runs), runs[0].frames_per_step
    close = np.linspace(-half_um, half_um, 61)
    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=DPI)
    place = lambda x, y, w, h: fig.add_axes([x / WIDTH_IN, y / HEIGHT_IN, w / WIDTH_IN, h / HEIGHT_IN])
    tile = (WIDTH_IN - 0.08) / max(len(runs), 3) - 0.04
    left = (WIDTH_IN - len(runs) * (tile + 0.04) + 0.04) / 2
    curve = place(0.52, 0.38, 4.93, HEIGHT_IN - 0.04 - tile - 0.38 - 0.22)
    shows, used = [], {}
    for k, run in enumerate(runs):
        knobs, bubbles = run.knobs, np.bincount(run.start["member_group"], minlength=len(run.radii_m))
        aimed = knobs["step_class"][:steps] != designed.RANDOM
        tones = knobs["tone_Hz"][:steps][aimed]
        fixed = bool(np.all(tones == run.cfg["designed"]["rescue_tone_Hz"]))
        words = ("2.75 MHz" if fixed else "Frequency ≥ 2 MHz drawn" if np.all(tones >= LOW_TONE_HZ) else "Frequency drawn") + f"\nevery step, wall strength {run.record['wall_strength']:.2g}"
        colour, dashes = TONE_COLOURS["fixed" if fixed else "drawn"], (0, (3, 1.6)) if used.get(fixed) else "-"
        used[fixed] = True
        first = np.arange(steps) - knobs["hold_step"][:steps]                 # 每一步所在的那一段是从第几步开始的
        centres, fields = [], []
        for n in range(steps):                                             # 这一步画面的中心：对着的团这一步开始时的中心；没有对着的团时不动
            centres.append(knobs["target_centre_m"][n, [1, 0]] * 1e6 if aimed[n] and knobs["target_particles"][n].any() else
                           centres[-1] if centres else run.positions_m[0, :, [1, 0]].mean(axis=1) * 1e6)
            fields.append(pair_figures.pressure_map(discs, np.flatnonzero(knobs["amplitude_Pa_eq"][n] > 0), float(knobs["tone_Hz"][n]), knobs["amplitude_Pa_eq"][n],
                                                    knobs["timing_rad"][n], centres[n][0] + close, centres[n][1] + close,
                                                    float(np.nanmedian(run.positions_m[0, :, 2]))) / 1e3)
        frames = steps * per + 1
        step_of = np.minimum(np.arange(frames) // per, steps - 1)
        aspect = np.array([line_aspect(run.positions_m[f, :, :2].astype(float), knobs["target_particles"][first[n]], bubbles, axes[knobs["trap_pair"][first[n]]])[0]
                           if aimed[n] else np.nan for f, n in enumerate(step_of)])
        ax = place(left + k * (tile + 0.04), HEIGHT_IN - 0.04 - tile, tile, tile)
        image = ax.imshow(fields[0], cmap=FIELD_MAP, vmin=0, vmax=PRESSURE_TOP_KPA, interpolation="bilinear", zorder=0)
        radii_um = run.radii_m * 1e6
        dot = EllipseCollection(2 * radii_um, 2 * radii_um, 0.0, units="xy", offsets=np.zeros((len(radii_um), 2)), offset_transform=ax.transData,
                                facecolors=GREY, edgecolors="white", linewidths=0.25, zorder=6)
        ax.add_collection(dot)
        framed(ax)
        legend_box(ax, [Line2D([], [], color=colour, lw=1.6, ls=dashes, label=words)])
        stamp = ax.text(0.97, 0.03, "", transform=ax.transAxes, ha="right", va="bottom", fontsize=TEXT_PT, color=INK, zorder=7,
                        bbox=dict(facecolor="white", edgecolor="none", alpha=LEGEND_ALPHA, pad=1.5))      # 这一步是哪种声阱、什么音调
        if k == len(runs) - 1:                                             # 时刻写在最右一格的右上角
            clock = ax.text(0.97, 0.97, "", transform=ax.transAxes, ha="right", va="top", fontsize=TEXT_PT, color=INK, zorder=7,
                            bbox=dict(facecolor="white", edgecolor="none", alpha=LEGEND_ALPHA, pad=1.5))
        scale = ax.plot([], [], color=INK, lw=1.4, solid_capstyle="butt", zorder=7)[0] if k == 0 else None
        note = ax.text(0, 0, "50 µm", ha="center", va="bottom", fontsize=TEXT_PT, color=INK, zorder=7,
                       bbox=dict(facecolor="white", edgecolor="none", alpha=LEGEND_ALPHA, pad=1.0)) if k == 0 else None
        here = np.isfinite(run.positions_m[:, :, 0])
        spots = np.where(here[:, :, None], run.positions_m[:, :, [1, 0]] * 1e6, 1e9)
        curve.plot(run.times_s[:frames], aspect, color=colour, lw=1.3, ls=dashes, zorder=3 + k)
        shows.append(dict(run=run, ax=ax, image=image, dot=dot, stamp=stamp, scale=scale, note=note, centres=centres, fields=fields, spots=spots,
                          aimed=aimed, first=first, step_of=step_of))
    plan = shows[0]["run"].knobs                                            # 换成下一段声阱的时刻（按第一条运行的动作表；随机步不算）
    for n in np.flatnonzero((plan["hold_step"][1:steps] == 0) & (plan["step_class"][1:steps] != designed.RANDOM)) + 1:
        curve.axvline(runs[0].times_s[n * per], color=GREY, lw=0.6, ls=(0, (3, 2)), zorder=1)
    curve.axhline(1.0, color=GREY, lw=0.6, zorder=1)
    cursor = curve.axvline(0, color=INK, lw=0.8, zorder=8)
    curve.set_yscale("log")
    curve.set_ylim(0.2, 8)
    curve.set_yticks([0.25, 0.5, 1, 2, 4, 8])
    curve.set_yticklabels(["0.25", "0.5", "1", "2", "4", "8"])
    curve.minorticks_off()
    curve.set_xlim(0, runs[0].times_s[steps * per])
    curve.set_xlabel("Time (s)", labelpad=1)
    curve.set_ylabel("Length along the trap line\n÷ width across it", labelpad=3)
    fig.legend(handles=[Line2D([], [], color=MAIN, marker="o", ms=3.5, lw=0, label="Cluster the trap is aimed at"),
                        Line2D([], [], color=GREY, marker="o", ms=3.5, lw=0, label="Other particles"),
                        Line2D([], [], color=GREY, lw=0.6, ls=(0, (3, 2)), label="Next trap begins")],
               loc="upper left", bbox_to_anchor=(5.74 / WIDTH_IN, (HEIGHT_IN - tile - 0.30) / HEIGHT_IN), frameon=False, borderpad=0.0, labelspacing=0.3,
               handletextpad=0.5, handlelength=1.3, borderaxespad=0.0, fontsize=TEXT_PT)
    bar_ax = place(5.78, 0.52, 1.00, 0.09)
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, PRESSURE_TOP_KPA), cmap=FIELD_MAP), cax=bar_ax, orientation="horizontal",
                 ticks=[0, 6, 12], extend="max").set_label("Pressure amplitude (kPa)", labelpad=2)
    bar_ax.tick_params(length=2)

    def show(frame):
        for each in shows:
            run, n = each["run"], each["step_of"][frame]
            along, across = each["centres"][n]
            each["image"].set_data(each["fields"][n])
            each["image"].set_extent((along - half_um, along + half_um, across + half_um, across - half_um))
            each["ax"].set_xlim(along - half_um, along + half_um)
            each["ax"].set_ylim(across + half_um, across - half_um)
            each["dot"].set_offsets(each["spots"][frame])
            each["dot"].set_facecolors(np.where(run.knobs["target_particles"][each["first"][n]] & each["aimed"][n], MAIN, GREY))
            action = ACTION_WORDS[action_of(run.knobs["step_class"][n], run.knobs["trap_kind"][n])].lower()
            each["stamp"].set_text(f"{action[0].upper()}{action[1:]}, {run.knobs['tone_Hz'][n] / 1e6:g} MHz")
            if each["scale"] is not None:
                each["scale"].set_data([along - 0.90 * half_um, along - 0.90 * half_um + 50], [across + 0.90 * half_um] * 2)
                each["note"].set_position((along - 0.90 * half_um + 25, across + 0.86 * half_um))
        clock.set_text(f"t = {runs[0].times_s[frame]:.2f} s")
        cursor.set_xdata([runs[0].times_s[frame]] * 2)

    frames = steps * per + 1
    writer = FFMpegWriter(fps=FRAMES_PER_SECOND, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "16"])
    with writer.saving(fig, str(path), dpi=DPI):
        for frame in list(range(frames)) + [frames - 1] * HOLD_FRAMES:
            show(frame)
            writer.grab_frame()
    style.save(fig, path.parent, path.stem)
    plt.close(fig)
    print("saved", path)


def hold(site_json, path, *run_dirs):
    style.use_arial()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    hold_movie(json.loads(Path(site_json).read_text()), [Run(Path(run_dir)) for run_dir in run_dirs], Path(path))


if __name__ == "__main__":
    {"d1": d1, "turn": turn, "batch": batch, "wall": wall, "accept": accept, "movie": movie, "hold": hold}[sys.argv[1]](*sys.argv[2:])
