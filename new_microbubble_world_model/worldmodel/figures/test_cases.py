"""模型在测试运行上的几个例子的动画（mp4）：粒子怎么动、这一步的声压底色、这一步 16 片喇叭的旋钮、模型答的和相机看到的。
汇报用，图上的字是英文（泡泡团写 cluster，音调写 Frequency）。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境；不需要 PyTorch）：
    python -m worldmodel.figures.test_cases SITE_JSON DATA_DIR MODEL_DIR OUT_DIR [SEED ...]
MODEL_DIR 里要有 worldmodel.model.check 写的 PREDICTIONS.npz（"主要的团 + 近邻"的模型）；SEED 要是测试运行。
每条运行写 OUT_DIR/test_case_run_XXXXXX.mp4 和最后一刻的 .png、.pdf，另写 OUT_DIR/TEST_CASES.json
（挑的是哪几条、按什么规则、每条运行每一步的数）。只给一部分 SEED 重做时，TEST_CASES.json 里别的运行的记录留着不动。

模型每一步都从相机看到的真实状态出发，只往后答一步（和检验时一样，答案就是 PREDICTIONS.npz 里存的）；不是让它自己一路接着往下答。
动画一路跟着一个团：起始画面里最大的那个；它跟不上了（这一步以后找不到了，或者不在这一步交给模型的团里）就改跟当时画面里
最大的团（sample_movie.follow 的 again）。

SEED 不给时在测试运行里按规则挑六条（pick_cases；挑的时候不看模型答得好不好，一条运行只挑一次）：
    1  全是随机步、跟着的团 30 步都跟得上的运行里，它每步挪得最远的一条（各步挪动距离的中位数最大）
    2  同样这些运行里，它裂开、有近邻混进来的次数最多的一条
    3  高音调的线形声阱对着跟着的团的步数最多的一条
    4  高音调的转过去的线形声阱对着跟着的团的步数最多的一条
    5  高音调的点形声阱对着跟着的团的步数最多的一条
    6  团挪得最远的一条：这条运行全部测试样本里"猜它不动"的位置差（PREDICTIONS.npz 的 still_apart_um）的中位数最大
    （"高音调的……对着跟着的团"：这一步是设计步、在高音调的段里、声阱对着的就是这一步跟着的团）

版面：
    a  整幅相机画面的范围。底色 = 这一步的声压幅值（粒子起始那一层高度上，只画通道里面；和生成器用的是同一个算法），
       圆点 = 仿真器里的粒子（一个粒子 = 一组 16 个泡，画成它的接触半径那么大；蓝 = 这一步开始时在跟着的团里的，
       浅蓝 = 在这一步交给模型的三个近邻里的，灰 = 别的），细实线 = 相机画面里跟踪程序描出的每个团的轮廓，
       虚线 = 跟着的团这一步开始时的轮廓（"猜它不动"的答案），橙色椭圆 = 模型在这一步开始时答的"这一步结束时这个团变成的团"
       （算答案的格子：把握过半的，带“还在不在”出口的模型按 model.check 的新读法；粗 = 跟着的团的，细 = 这一步交给模型的别的团各自的答案），十字 = 设计步的声阱对着的地方，
       黑方框 = b 画的那一块。图例、比例尺、时刻都在通道侧壁外面的两条空白里；模型答的椭圆伸到侧壁外面的部分在 a 里不画
       （b 里照画；哪几步有、伸出去多远记在 TEST_CASES.json 的 labels 里）
    b  方框里的画面放大。方框每一步开始时挪到跟着的团那里，装得下它这一步开始时和结束时的样子；平时一样大
       （各步需要的半边长的第 USUAL_PERCENTILE 百分位），团走得远的步按这一步需要的放大；比例尺在 b 的下面，跟着变。
       方框伸到通道外面、相机画面外面的部分没有底色
    c  这一步的旋钮：16 片的小表盘（指针长短 = 强弱，方向 = 先后），中间是音调和竖通道里最大的声压；上面是底色的色标，
       下面写第几步、这一步是哪一类动作（随机步的总音量小于 1 时写出来）
    d  四条曲线，竖线 = 现在放到哪里，浅灰竖线 = 每一步的开头：
       音调，上沿的色条 = 每一步是哪一类动作；
       位置差（对数纵轴）：这一步结束时，模型答的团（面积最大的那个）的中心、"猜它不动"（这一步开始时的中心）各自离
       相机看到的团（样本里的第 0 个，一般是面积最大的那个）的中心多远；这一步放完才点上；
       面积、长宽比：蓝线 = 相机看到的（由跟着的团变来的团里面积最大的那个，随着放映往前画），橙点 = 模型答的这一步结束时的值，
       这一步一开始就点上
每一步里：开头那张画面停 HOLD_START 拍（模型刚答完），中间每张 HOLD_MIDDLE 拍，结尾那张停 HOLD_END 拍（对照椭圆和团）；
每秒 FRAMES_PER_SECOND 拍。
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
from matplotlib.patches import Patch, Rectangle

from ..datagen import designed, helmet
from ..datagen.samples import device_units
from . import style
from .adjust import ACTION_COLOURS, ACTION_WORDS, ACTIONS, action_of
from .answer_movie import ellipse
from .architecture import DIAL_HAND, FRAME, INK, KNOB, MAIN, NEIGHBOUR, SLOT
from .objective import FIELD_MAP
from .pairs import GREY, pressure_map
from .runs import Run, walled_stem_um
from .sample_movie import DPI, FRAMES_PER_SECOND, STEP_LINE, TEXT_PT, WIDTH_IN, colours_of, follow, window

HERE = Path(__file__).resolve().parents[2]
HEIGHT_IN = 5.25                 # 每英寸 DPI 个点时正好是 1920 × 1400 个像素
HOLD_START, HOLD_MIDDLE, HOLD_END = 4, 1, 5
PRESSURE_TOP_KPA = 30.0          # 声压底色的上端：生成器里竖通道最大声压的上限
FIELD_GRID = (321, 181)          # 声压底色算在多少个点上（沿 × 横）
USUAL_PERCENTILE = 75            # b 平时的半边长取各步需要的半边长的第几百分位
VIEW_BAR_UM = 200                # a 的比例尺
ZOOM_BARS_UM = (200, 100, 50, 20)  # b 的比例尺：取不超过半边长一半的最长的一个
STEP_WORDS = dict(ACTION_WORDS, random="Random step")  # c 下面写的这一步是哪一类动作


def pick_cases(data, pred):
    """按本文件开头的规则挑六条测试运行。返回 [dict(seed, how, 这条规则用的数), ...]。"""
    steps = int(data["step"].max()) + 1
    table = {}
    for seed in np.unique(data["seed"][pred["rows"]]).tolist():
        track = follow(data, seed, steps, again=True)
        rows = track[track >= 0]
        there = rows[data["after_mask"][rows, 0]]
        aimed = (data["step_class"][rows] == designed.DESIGNED) & (data["high_tone_hold"][rows] > 0) & (data["target_slot"][rows] == 0)
        mine = np.isin(pred["still_sample"], np.flatnonzero(data["seed"][pred["rows"]] == seed))
        table[seed] = dict(
            whole=follow(data, seed, steps) is not None, random_only=bool((data["step_class"][data["seed"] == seed] == designed.RANDOM).all()),
            median_move_um=float(np.median(np.linalg.norm(data["after"][there, 0, :2] - data["before"][there, 0, :2], axis=1))),
            splits_and_joins=int(data["split"][rows].sum() + data["merge"][rows].sum()),
            median_no_change_error_um=float(np.median(pred["still_apart_um"][mine])),
            **{f"{kind}_trap_steps": int((aimed & (data["trap_kind"][rows] == k)).sum()) for k, kind in enumerate(designed.KINDS)})
    plain = lambda numbers: numbers["random_only"] and numbers["whole"]
    rules = (("random steps only, followed cluster moves farthest per step", plain, "median_move_um"),
             ("random steps only, followed cluster splits and takes in neighbours most often", plain, "splits_and_joins"),
             ("most steps of a high-frequency line trap aimed at the followed cluster", None, "line_trap_steps"),
             ("most steps of a high-frequency turned line trap aimed at the followed cluster", None, "cross_trap_steps"),
             ("most steps of a high-frequency point trap aimed at the followed cluster", None, "point_trap_steps"),
             ("clusters move farthest: largest median position error of the no-change guess over all test samples of the run", None,
              "median_no_change_error_um"))
    picked = []
    for how, allowed, score in rules:
        left = [seed for seed, numbers in table.items() if seed not in [one["seed"] for one in picked] and (allowed is None or allowed(numbers))]
        seed = max(left, key=lambda seed: table[seed][score])
        picked.append(dict(seed=seed, how=how, runs_to_choose_from=len(left), **{score: table[seed][score]}))
    return picked


def windows(data, track, view_centre_um):
    """每一步放大的那一块：（各步的中心 (沿, 横), 各步的半边长, 平时的半边长），微米。
    一步的方框装得下这一步开始时跟着的团和它这一步结束时变成的团（sample_movie.window 只给这一步）；半边长平时取各步需要的
    第 USUAL_PERCENTILE 百分位（往上凑到 10 微米的整数倍），需要得更多的步按这一步自己的。
    这一步以后团找不到了：方框放在它开始时的位置；画面里没有团的步：沿用上一步的方框（头一步就没有团时放在画面中间）。"""
    own = {n: window(data, track[n:n + 1]) for n, row in enumerate(track) if row >= 0 and data["after_mask"][row].any()}
    usual = float(np.ceil(np.percentile([half for _, half in own.values()], USUAL_PERCENTILE) / 10) * 10)
    centre, centres, halves = np.array([view_centre_um, 0.0]), [], []
    for n, row in enumerate(track):
        if n in own:
            centre = own[n][0]
        elif row >= 0:
            centre = data["before"][row, 0, :2]
        centres.append(centre)
        halves.append(max(usual, own[n][1]) if n in own else usual)
    return np.array(centres), np.array(halves), usual


def beyond_wall(numbers, wall_um):
    """模型答的一个团（椭圆）伸到侧壁外面多远，微米；负的 = 还差多少才到侧壁。numbers：答案的八个数（沿、横、面积、长、宽、长轴的方向……）。"""
    turn = np.deg2rad(numbers[5])
    return float(abs(numbers[1]) + np.hypot(numbers[3] / 2 * np.sin(turn), numbers[4] / 2 * np.cos(turn)) - wall_um)


def page(run, stem, discs, data, pred, track, path):
    """画这条运行的动画并存成 path；返回记进 TEST_CASES.json 的数。"""
    steps, per, knobs, times = run.steps, run.frames_per_step, run.knobs, run.times_s
    left, right, bottom, top = run.extent_um()
    wall = stem["half_width"]
    table = device_units(run.objects, run.view_centre_y_m, run.camera)
    centres, halves, usual = windows(data, track, run.view_centre_y_m * 1e6)
    actions = [action_of(knobs["step_class"][n], knobs["trap_kind"][n]) for n in range(steps)]

    # 每一步的声压底色（千帕）：算在每个小格的中心，通道外面不画
    along = left + (np.arange(FIELD_GRID[0]) + 0.5) * (right - left) / FIELD_GRID[0]
    across = top + (np.arange(FIELD_GRID[1]) + 0.5) * (bottom - top) / FIELD_GRID[1]
    inside = (np.abs(across)[:, None] <= wall) & ((along >= stem["along_low"]) & (along <= stem["along_high"]))[None]
    height_m = float(np.nanmedian(run.positions_m[0, :, 2]))
    fields = [np.where(inside, pressure_map(discs, np.flatnonzero(knobs["amplitude_Pa_eq"][n] > 0), float(knobs["tone_Hz"][n]), knobs["amplitude_Pa_eq"][n],
                                             knobs["timing_rad"][n], along, across, height_m) / 1e3, np.nan) for n in range(steps)]

    # 粒子：每张画面的位置（离了场的挪到画面外面，不画），每一步的颜色
    here = np.isfinite(run.positions_m[:, :, 0])
    spots = np.where(here[:, :, None], run.positions_m[:, :, [1, 0]] * 1e6, right + 1e4)
    radii_um = run.radii_m * 1e6
    paint, outline_then = [], []
    for step, row in enumerate(track):
        owner = run.owners_at(step * per)
        main, near = (data["before_id"][row, 0], data["before_id"][row, 1:][data["before_mask"][row, 1:]]) if row >= 0 else (-1, [])
        paint.append(np.where(owner == main, MAIN, np.where(np.isin(owner, near), NEIGHBOUR, GREY)))
        outline_then.append(next(((a, b) for ident, a, b in run.outlines(step * per) if ident == main), ([], [])))

    # 模型每一步的答案（算答案的格子）：跟着的团的，和这一步交给模型的别的团各自的
    where = {int(row): k for k, row in enumerate(pred["rows"])}
    counted = pred["answered"] if "answered" in pred else pred["sure"] > 0.5      # 哪些格子算答案（带"还在不在"出口的模型按新读法，model.check 存的）
    said = lambda row: pred["numbers"][where[int(row)]][counted[where[int(row)]]]
    answers = [said(row) if row >= 0 else np.zeros((0, 8)) for row in track]
    others = [[said(row) for row in np.flatnonzero((data["seed"] == run.seed) & (data["step"] == step)) if row != track[step]] for step in range(steps)]
    largest = [numbers[numbers[:, 2].argmax()] if len(numbers) else np.full(8, np.nan) for numbers in answers]
    said_area, said_ratio = np.array([numbers[2] for numbers in largest]), np.array([numbers[3] / numbers[4] for numbers in largest])
    seen = np.array([row >= 0 and bool(data["after_mask"][row, 0]) for row in track])        # 这一步结束时相机还看得到由它变来的团
    truth = np.array([data["after"][row, 0, :2] if ok else (np.nan, np.nan) for row, ok in zip(track, seen)])
    start = np.array([data["before"][row, 0, :2] if row >= 0 else (np.nan, np.nan) for row in track])
    error_model = np.linalg.norm(np.array([numbers[:2] for numbers in largest]) - truth, axis=1)
    error_still = np.linalg.norm(start - truth, axis=1)

    # 相机看到的：每一步里每张画面，由跟着的团变来的团里面积最大的那个的面积和长宽比（步 ×（per + 1）张）
    area, ratio = np.full((steps, per + 1), np.nan), np.full((steps, per + 1), np.nan)
    for step, row in enumerate(track):
        if row < 0:
            continue
        owner, ids = run.owners_at(step * per), data["before_id"][row]
        for offset in range(per + 1):
            blob = colours_of(run, step * per + offset, owner, ids[0], ids[1:][data["before_mask"][row, 1:]])[1]
            if blob is not None:
                area[step, offset], ratio[step, offset] = table["area_um2"][blob], table["length_um"][blob] / table["width_um"][blob]
    # 曲线一步一段，段和段之间隔一个空值（换了跟着的团的地方线就断开）
    gapped = lambda values: np.column_stack([values, np.full(steps, np.nan)]).ravel()
    line_times = gapped(np.array([times[step * per:(step + 1) * per + 1] for step in range(steps)]))

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=DPI)
    place = lambda x, y, w, h: fig.add_axes([x / WIDTH_IN, y / HEIGHT_IN, w / WIDTH_IN, h / HEIGHT_IN])
    wide = 4.35
    tall = wide * (bottom - top) / (right - left)
    high = HEIGHT_IN - 0.20                                   # a、b 的上边；字母在它上面
    zoom_left = WIDTH_IN - 0.08 - tall
    ax_view, ax_zoom = place(0.08, high - tall, wide, tall), place(zoom_left, high - tall, tall, tall)
    ax_bar = place(0.22, 1.90, 1.05, 0.065)
    ax_dial = place(0.16, 0.40, 1.12, 1.12 * 2.8 / 2.6)
    curves, type_level, key_level = 2.45, 2.31, 2.11          # 四条曲线的左边（它左边写纵轴的名字）；曲线上面两行图例的高度：动作的类别、曲线
    series = [place(curves, 0.36 + k * 0.43, WIDTH_IN - 0.14 - curves, 0.34) for k in (3, 2, 1, 0)]  # 从上到下：音调、位置差、面积、长宽比
    over = fig.add_axes([0, 0, 1, 1])                         # 盖在最上面的一层：字母、b 的比例尺、c 下面的字、曲线的图例
    over.set_xlim(0, WIDTH_IN)
    over.set_ylim(0, HEIGHT_IN)
    over.axis("off")
    for name, x, y in (("a", 0.08, high + 0.04), ("b", zoom_left, high + 0.04), ("c", 0.08, 2.02), ("d", 1.50, 2.02)):
        over.text(x, y, name, fontsize=8, fontweight="bold", ha="left", va="bottom")

    # a、b 里一直在的东西：底色、侧壁、粒子、跟着的团这一步开始时的轮廓、声阱对着的地方
    drawn = {}
    for ax, weight in ((ax_view, 1.0), (ax_zoom, 1.8)):
        image = ax.imshow(fields[0], cmap=FIELD_MAP, vmin=0, vmax=PRESSURE_TOP_KPA, interpolation="bilinear", extent=(left, right, bottom, top), zorder=0)
        for side in (-wall, wall):
            ax.plot([max(left, stem["along_low"]), min(right, stem["along_high"])], [side, side], color=INK, lw=0.6, zorder=2)
        dots = EllipseCollection(2 * radii_um, 2 * radii_um, 0.0, units="xy", offsets=spots[0], offset_transform=ax.transData, facecolors=GREY,
                                 edgecolors="white", linewidths=0.15 * weight, zorder=4)
        ax.add_collection(dots)
        then, = ax.plot([], [], color=INK, lw=0.5 * weight, ls=(0, (3, 2)), zorder=5)
        aim, = ax.plot([], [], ls="none", marker="+", ms=5 * weight, mew=0.7 * weight, color=INK, zorder=7)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(True)
            side.set_linewidth(FRAME)
            side.set_color(INK)
        drawn[ax] = dict(image=image, dots=dots, then=then, aim=aim, weight=weight, now=[], said=[])
    ax_view.set_xlim(left, right)
    ax_view.set_ylim(bottom, top)
    channel = Rectangle((left, -wall), right - left, 2 * wall, transform=ax_view.transData)   # a 里通道里面的那一块：方框和模型答的椭圆只画这里面的部分
    box = ax_view.add_patch(Rectangle((0, 0), 1, 1, fill=False, edgecolor=INK, lw=FRAME, zorder=8))
    box.set_clip_path(channel)

    # a 的图例、比例尺、时刻：都在侧壁外面的两条空白里（上面一条、下面一条）
    upper, lower = (top - wall) / 2, (bottom + wall) / 2
    row = dict(bbox_transform=ax_view.transData, frameon=False, borderpad=0.0, borderaxespad=0.0, handletextpad=0.4, columnspacing=1.1, fontsize=TEXT_PT)
    dot = lambda colour, label: Line2D([], [], ls="none", marker="o", ms=3.6, mfc=colour, mec="none", label=label)
    ax_view.add_artist(ax_view.legend(handles=[dot(MAIN, "Main cluster"), dot(NEIGHBOUR, "Neighbours"), dot(GREY, "Other particles")], loc="center left",
                                      bbox_to_anchor=(left + 30, upper), ncol=3, handlelength=0.8, **row))
    ax_view.legend(handles=[Line2D([], [], color=INK, lw=0.6, label="Outline"), Line2D([], [], color=INK, lw=0.6, ls=(0, (3, 2)), label="Outline, step start"),
                            Line2D([], [], color=SLOT, lw=1.3, label="Prediction"),
                            Line2D([], [], ls="none", marker="+", ms=5, mew=0.7, color=INK, label="Trap aim"),
                            Line2D([], [], ls="none", marker="s", ms=4.5, mfc="none", mec=INK, mew=FRAME, label="Shown in b")],
                   loc="center left", bbox_to_anchor=(left + 30, lower), ncol=5, handlelength=1.5, **row)
    stamp = ax_view.text(right - 30, upper, "", ha="right", va="center", fontsize=TEXT_PT, color=INK)
    ax_view.plot([right - 740, right - 740 + VIEW_BAR_UM], [upper, upper], color=INK, lw=1.4, solid_capstyle="butt")
    ax_view.text(right - 740 + VIEW_BAR_UM + 20, upper, f"{VIEW_BAR_UM} µm", va="center", fontsize=TEXT_PT, color=INK)
    zoom_bar, = over.plot([], [], color=INK, lw=1.4, solid_capstyle="butt")
    zoom_text = over.text(0, high - tall - 0.10, "", va="center", fontsize=TEXT_PT, color=INK)

    # c：色标，表盘下面的两行字
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, PRESSURE_TOP_KPA), cmap=FIELD_MAP), cax=ax_bar, orientation="horizontal",
                 ticks=[0, 10, 20, 30]).set_label("Pressure amplitude (kPa)", labelpad=2)
    ax_bar.tick_params(length=2)
    step_text = over.text(0.72, 0.30, "", ha="center", va="center", fontsize=TEXT_PT, color=INK)
    action_text = over.text(0.72, 0.16, "", ha="center", va="center", fontsize=TEXT_PT, color=INK)

    # d：四条曲线
    ax_tone, ax_error, ax_area, ax_ratio = series
    ends = times[per::per]                                    # 每一步结束的时刻：模型答的值点在这里
    ax_tone.stairs(knobs["tone_Hz"][:steps] / 1e6, times[::per], color=KNOB, lw=0.9, baseline=None)
    for step, action in enumerate(actions):
        ax_tone.add_patch(Rectangle((times[step * per], 3.0), times[(step + 1) * per] - times[step * per], 0.4, facecolor=ACTION_COLOURS[action],
                                    edgecolor="white", lw=0.3))
    ax_tone.set_ylim(0, 3.4)
    ax_tone.set_yticks([0, 1, 2])
    marks = dict(ms=2.6, mec="none", zorder=3)
    still_line, = ax_error.plot([], [], "-o", color=GREY, lw=0.5, **marks)
    model_line, = ax_error.plot([], [], "-o", color=SLOT, lw=0.5, **marks)
    both = np.concatenate([error_model, error_still])
    ax_error.set_yscale("log")
    ax_error.set_ylim(np.nanmin(both[both > 0]) / 1.6, np.nanmax(both) * 1.6)
    low, top_value = ax_error.get_ylim()
    ticks = [value for value in (0.1, 1, 10, 100, 1000) if low <= value <= top_value]
    ax_error.set_yticks(ticks, [f"{value:g}" for value in ticks])
    ax_error.minorticks_off()
    camera_lines = [ax.plot([], [], color=MAIN, lw=0.9)[0] for ax in (ax_area, ax_ratio)]
    model_points = [ax.plot([], [], "o", color=SLOT, **marks)[0] for ax in (ax_area, ax_ratio)]
    for ax, values, answer in ((ax_area, area, said_area), (ax_ratio, ratio, said_ratio)):
        low, top_value = np.nanmin(np.append(values, answer)), np.nanmax(np.append(values, answer))
        ax.set_ylim(low - 0.12 * (top_value - low), top_value + 0.12 * (top_value - low))
    cursors = []
    for ax, label in zip(series, ("Frequency\n(MHz)", "Centre error\n(µm)", "Area\n(µm²)", "Length /\nwidth")):
        for begin in times[::per]:
            ax.axvline(begin, color=STEP_LINE, lw=0.4, zorder=0)
        ax.set_xlim(times[0], times[-1])
        ax.set_ylabel(label, labelpad=2, rotation=0, ha="right", va="center", linespacing=1.1)
        ax.yaxis.set_label_coords(-0.36 / (WIDTH_IN - 0.14 - curves), 0.5)
        ax.tick_params(labelbottom=ax is ax_ratio)
        cursors.append(ax.axvline(0, color=INK, lw=0.8))
    ax_ratio.set_xlabel("Time (s)", labelpad=1)
    key = dict(bbox_transform=over.transData, frameon=False, borderpad=0.0, borderaxespad=0.0, handletextpad=0.4, columnspacing=1.1, fontsize=TEXT_PT)
    over.text(curves, type_level, "Step type", ha="left", va="center", fontsize=TEXT_PT, color=INK)
    over.add_artist(over.legend(handles=[Patch(facecolor=ACTION_COLOURS[a], edgecolor="none", label=ACTION_WORDS[a]) for a in ACTIONS if a in actions],
                                loc="center left", bbox_to_anchor=(curves + 0.55, type_level), ncol=len(ACTIONS), handlelength=0.9, **key))
    over.legend(handles=[Line2D([], [], color=MAIN, lw=0.9, label="Camera"), Line2D([], [], ls="none", marker="o", ms=3, mfc=SLOT, mec="none", label="Model"),
                         Line2D([], [], ls="none", marker="o", ms=3, mfc=GREY, mec="none", label="No change")],
                loc="center right", bbox_to_anchor=(WIDTH_IN - 0.14, key_level), ncol=3, handlelength=1.2, **key)

    def show(frame, step, offset):
        for ax, parts in drawn.items():
            for old in parts["now"]:
                old.remove()
            parts["now"] = [ax.plot(a, b, color=INK, lw=0.5 * parts["weight"], zorder=5)[0] for _, a, b in run.outlines(frame)]
            parts["dots"].set_offsets(spots[frame])
            if offset > 0:
                continue                                        # 下面的只在一步开头换
            for old in parts["said"]:
                old.remove()
            parts["said"] = [ellipse(ax, numbers, 0.5 * parts["weight"], 0.4 * parts["weight"]) for answer in others[step] for numbers in answer]
            parts["said"] += [ellipse(ax, numbers, 1.0 * parts["weight"], 0.5 * parts["weight"]) for numbers in answers[step]]
            for patch in parts["said"]:
                patch.set_zorder(6)
                if ax is ax_view:
                    patch.set_clip_path(channel)
            parts["image"].set_data(fields[step])
            parts["dots"].set_facecolors(paint[step])
            parts["then"].set_data(*outline_then[step])
            aimed = knobs["step_class"][step] != designed.RANDOM
            parts["aim"].set_data(*([[knobs["aim_m"][step, 1] * 1e6], [knobs["aim_m"][step, 0] * 1e6]] if aimed else [[], []]))
        stamp.set_text(f"t = {times[frame]:.2f} s")
        shown = step * (per + 2) + offset + 1
        for line, values in zip(camera_lines, (area, ratio)):
            line.set_data(line_times[:shown], gapped(values)[:shown])
        for line, values in ((still_line, error_still), (model_line, error_model)):
            line.set_data(ends[:step + (offset == per)], values[:step + (offset == per)])
        for cursor in cursors:
            cursor.set_xdata([times[frame], times[frame]])
        if offset > 0:
            return
        centre, half = centres[step], halves[step]
        box.set_bounds(centre[0] - half, centre[1] - half, 2 * half, 2 * half)
        ax_zoom.set_xlim(centre[0] - half, centre[0] + half)
        ax_zoom.set_ylim(centre[1] + half, centre[1] - half)
        length = next(bar for bar in ZOOM_BARS_UM if bar <= half / 2)
        zoom_bar.set_data([zoom_left, zoom_left + length * tall / (2 * half)], [high - tall - 0.10] * 2)
        zoom_text.set_x(zoom_left + length * tall / (2 * half) + 0.06)
        zoom_text.set_text(f"{length} µm")
        ax_dial.clear()
        style.dial_ring(ax_dial, discs, knobs["on"][step], knobs["strength"][step], knobs["timing_rad"][step], knobs["tone_Hz"][step], knobs["stem_peak_Pa"][step])
        for hand in ax_dial.lines:
            if hand.get_color() == DIAL_HAND:
                hand.set_color(KNOB)
        quiet = actions[step] == "random" and knobs["loudness"][step] < 1
        step_text.set_text(f"Step {step + 1} of {steps}")
        action_text.set_text(STEP_WORDS[actions[step]] + (f", loudness {knobs['loudness'][step]:.2f}" if quiet else ""))
        for points, values in zip(model_points, (said_area, said_ratio)):
            points.set_data(ends[:step + 1], values[:step + 1])

    shots = [(step * per + offset, step, offset, HOLD_START if offset == 0 else HOLD_END if offset == per else HOLD_MIDDLE)
             for step in range(steps) for offset in range(per + 1)]
    writer = FFMpegWriter(fps=FRAMES_PER_SECOND, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "16"])
    with writer.saving(fig, str(path), dpi=DPI):
        for frame, step, offset, hold in shots:
            show(frame, step, offset)
            for _ in range(hold):
                writer.grab_frame()
    style.save(fig, path.parent, path.stem)
    plt.close(fig)
    print("saved", path)

    both = np.isfinite(error_model) & np.isfinite(error_still)
    # 模型答的椭圆伸到侧壁外面多远（负的 = 还差多少才到侧壁），每一步取最远的一个；没有答案的步是空值
    reach = np.array([max((beyond_wall(numbers, wall) for answer in [answers[step]] + others[step] for numbers in answer), default=np.nan) for step in range(steps)])
    listed = lambda values: [None if np.isnan(v) else float(v) for v in values]
    return dict(
        particles=len(radii_um), steps=steps, steps_by_type={ACTION_WORDS[a]: actions.count(a) for a in ACTIONS if a in actions},
        tones_MHz=[float(v) for v in knobs["tone_Hz"][:steps] / 1e6], step_types=[ACTION_WORDS[a] for a in actions],
        zoom=dict(usual_half_width_um=usual, steps_with_a_larger_area=[int(n) + 1 for n in np.flatnonzero(halves > usual)], largest_half_width_um=float(halves.max())),
        followed_cluster=dict(
            steps_with_no_cluster_in_view=[int(n) + 1 for n in np.flatnonzero(track < 0)],
            steps_after_which_it_is_not_found=[int(n) + 1 for n in np.flatnonzero((track >= 0) & ~seen)],
            steps_where_another_cluster_is_picked=[n + 1 for n in range(1, steps) if track[n] >= 0 and track[n - 1] >= 0
                                                   and data["before_id"][track[n], 0] != data["after_id"][track[n - 1], 0]],
            steps_with_no_prediction=[int(n) + 1 for n in np.flatnonzero([row >= 0 and len(answer) == 0 for row, answer in zip(track, answers)])]),
        centre_error_um=dict(model=listed(error_model), no_change=listed(error_still), steps_compared=int(both.sum()),
                             median_model=float(np.median(error_model[both])), median_no_change=float(np.median(error_still[both])),
                             steps_model_closer=int((error_model[both] < error_still[both]).sum())),
        area_um2=dict(camera_at_step_end=listed(area[:, per]), model=listed(said_area)),
        length_over_width=dict(camera_at_step_end=listed(ratio[:, per]), model=listed(said_ratio)),
        labels=dict(largest_distance_of_a_particle_from_the_channel_axis_um=float(np.abs(run.positions_m[:, :, 0][here]).max() * 1e6),
                    channel_half_width_um=wall, farthest_reach_of_a_prediction_beyond_a_side_wall_um=float(np.nanmax(reach)),
                    steps_with_a_prediction_cut_at_a_side_wall_in_a=[int(n) + 1 for n in np.flatnonzero(reach > 0)]))


def whole_run(data, pred, seed):
    """这条运行全部测试样本上的位置差（同检验：两种答法都配上了的那些团，中位数，微米）。"""
    mine = np.flatnonzero(data["seed"][pred["rows"]] == seed)
    of = lambda name: pred[f"{name}_apart_um"][np.isin(pred[f"{name}_sample"], mine) & pred[f"{name}_shared"]]
    return dict(test_samples=len(mine), median_position_error_um=dict(model=float(np.median(of("model"))), no_change=float(np.median(of("still")))))


def main(site_json, data_dir, model_dir, out_dir, *seeds):
    style.use_arial()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    site, data_dir, out_dir = json.loads(Path(site_json).read_text()), Path(data_dir), Path(out_dir)
    data, pred = dict(np.load(data_dir / "dataset_main_clump.npz")), dict(np.load(Path(model_dir) / "PREDICTIONS.npz"))
    stem = walled_stem_um(site, json.loads((HERE / "configs" / "generator.json").read_text()))
    picked = [dict(seed=int(seed), how="given on the command line") for seed in seeds] or pick_cases(data, pred)
    out_dir.mkdir(parents=True, exist_ok=True)
    record_path = out_dir / "TEST_CASES.json"
    runs = {one["seed"]: one for one in json.loads(record_path.read_text())["runs"]} if seeds and record_path.exists() else {}
    for one in picked:
        run = Run(data_dir / "runs" / f"run_{one['seed']:06d}")
        track = follow(data, one["seed"], run.steps, again=True)
        shown = page(run, stem, helmet.load_discs(HERE / run.cfg["helmet"]["file"]), data, pred, track, out_dir / f"test_case_run_{one['seed']:06d}.mp4")
        runs[one["seed"]] = dict(runs.get(one["seed"], one), movie=f"test_case_run_{one['seed']:06d}.mp4",   # 重做的运行：当初是怎么挑的照旧记着
                                 all_test_samples_of_the_run=whole_run(data, pred, one["seed"]), **shown)
    record = dict(data_dir=str(data_dir), model_dir=str(model_dir), test_runs=len(np.unique(data["seed"][pred["rows"]])), frames_per_second=FRAMES_PER_SECOND,
                  hold_frames=dict(start=HOLD_START, middle=HOLD_MIDDLE, end=HOLD_END), pressure_colour_top_kPa=PRESSURE_TOP_KPA,
                  zoom_usual_percentile=USUAL_PERCENTILE, runs=list(runs.values()))
    record_path.write_text(json.dumps(record, indent=1) + "\n")
    print("saved", record_path)


if __name__ == "__main__":
    main(*sys.argv[1:])
