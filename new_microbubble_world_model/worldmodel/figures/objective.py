"""训练的目标（损失函数）画成图：两步怎么连着算、每一项比的是什么、几次训练里各项有多大。汇报用，图上的字是英文，画法同架构图。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境；不需要 PyTorch）：
    python -m worldmodel.figures.objective SITE_JSON DATA_DIR OUT_DIR MODEL_DIR [MODEL_DIR …]
MODEL_DIR：同一种配置的几次训练（各有 TRAINING.json）。第一个另外要有 worldmodel.model.check 写的 PREDICTIONS.npz：
图上那条样本的答案、把握、配对、各项的差都取自它。写出 OUT_DIR/fig_training_objective（PNG + PDF）和
TRAINING_OBJECTIVE.json（图上的数）。

训练的总误差（worldmodel.model.train.rollout，当时只连着算两步；各个权重在配置里，现在都是 1）：
    L = L(1) + L(2) + L_field
    L(τ) = L_pair + L_move + L_pres + L_mix          τ = 1：从真实的起点答一步；τ = 2：从模型自己第一步的答案再答一步
    L_pair   格子的答案和真实的团一一配对以后，配上的各对"差多少"（七项相加）的平均
    L_move   配上的各对：位置差 ÷（这个团真实挪了多远 + move_floor_um）
    L_pres   每个格子"有没有团"的把握和标准答案（配上的格子 1，其余 0）比，交叉熵
    L_mix    每个近邻"泡会不会混进来"的把握和标准答案比，交叉熵
    L_field  练习题：团所在的位置（和另外抽的位置）声音朝哪边变大（方向差的平方）、变大得多快（差多少）

图上的画面、旋钮、答案都来自架构图用的那条测试样本（architecture.pick_example）和它连着的下一步。

    a      连着算两步。上排 = 仿真器给的真实结果（绿 = 主要的团变成的团），下排 = 模型的答案（橙色椭圆 = 把握过半的格子）；
           每一步结束时上下比一次（L(1)、L(2)）。第二步的起点 = 模型自己答的主要的团 + 那时真实的近邻（浅蓝）。
           模型 1 下面的虚线框 = 练习题的出口（L_field）。最下面一行是总误差的式子，色块 = 各项，颜色全图通用
    b–f    每一项在这条样本的第一步上比的是什么。
           b  L_pair：左边四个格子，把握过半的那个和真实的团配成一对；中间是这一对叠在一起（绿 = 真实的轮廓，橙 = 答的椭圆，
              黑线连着两个中心）；右边是七项各差多少
           c  L_move：从主要的团原来的位置出发，绿箭头 = 真实的挪动，橙箭头 = 模型说的挪动，虚线 = 位置差（放大画，两条线各写着长度）
           d  L_pres：四个格子的把握（橙条），绿色短竖线 = 标准答案
           e  L_mix：三个近邻的把握（紫条），绿色短竖线 = 标准答案
           f  L_field：底色 = 这一步旋钮的 |p|²（声场公式算的），四个团的位置上，绿箭头 = 标准答案的方向，橙箭头 = 模型答的方向
              （箭头只表示方向，长短粗细不同只是为了重合时都看得见）
    g      几次训练里各项的大小（训练样本上；线 = 几次训练的平均，色带 = 最小到最大）。左：正式训练前只做练习题的那一段；
           右：正式训练的每一遍。黑色虚线 = 挑模型用的数（验证运行上的 L_pair + L_pres + L_mix，两步），黑点 = 每次训练留下的那一遍
    h      留下的那一遍里总误差由哪几项组成（几次训练的平均；上 = 验证运行，下 = 训练样本），百分数 = 占总误差的几成；
           上面的括号 = 挑模型用的数包括的几项
挪动项在 TRAINING.json 里没有单独记，用总误差减去其余各项得到（两步合在一起）。
图上那条样本第二步的答案是检验程序算的（不告诉它哪个近邻真的混进来了，按它自己的把握过半算）；训练时是告诉它真实的。
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch

from ..datagen import helmet
from ..datagen.practice import sound_at
from . import style
from .architecture import (DASH, DIAL_HAND, EDGE_GREY, INK, KNOB, MAIN, MATH_BIGGER, MIX, NEIGHBOUR, NODES, SLOT, TINT, TRUTH, arrow, box, halo,
                           meters, mixed_colour, neighbour_mark, number_clumps, panel, pick_example, slot_mark, squares)
from .batch import draw_window
from .runs import Run, walled_stem_um

HERE = Path(__file__).resolve().parents[2]
WIDTH_IN, HEIGHT_IN = 7.2, 6.70
MARGIN_UM = 30.0                            # a 图的画面比装下两步里所有团的最小方框每边多留这么多微米
PAIR_HALF_UM = 58.0                         # b 图里叠在一起的那一对，画真实的团周围这么大的一块（半边长）
CROP = 0.90                                 # a 图里一张画面的边长（英寸）
COLUMNS = (0.55, 2.05, 3.50, 4.95, 6.40)    # a 图五列的中心：起点的画面，第一步的两个框，一步以后，第二步的两个框，两步以后
UPPER, LOWER = 5.92, 4.70                   # a 图两排的高度：上 = 仿真器，下 = 模型
BOX = (0.66, 0.30)                          # a 图里"仿真器""模型"两种框的宽、高
FORMULA = 3.93                              # 总误差那一行式子的高度
ROW = (2.06, 3.76)                          # b–f 一排小图的下边、上边
PANELS = (0.04, 2.54, 2.60, 3.70, 3.76, 4.82, 4.88, 5.94, 6.00, 7.16)  # b–f 各自的左边、右边
CHIP = (0.40, 0.17)                         # 一项误差的色块的宽、高
SIMULATOR_TINT, PRESENCE = "#BFDCAC", ("#E4E4E4", "#8C8C8C")
TERMS = dict(pair=(TINT["slot"], SLOT), move=(TINT["graph"], MAIN), pres=PRESENCE, mix=(TINT["mix"], MIX), field=(TINT["knob"], KNOB))  # 每一项：（浅色, 深色）
SYMBOL = {name: rf"$L_{{\mathrm{{{name}}}}}$" for name in TERMS}
SEVEN = ("position", "area", "length", "width", "orientation", "waist", "solidity")  # 一对团的七项差别，顺序同 model.clumps.TERMS
PARTS = ("pair_1", "pair_2", "pres", "mix", "move", "field")  # g、h 图里各项的顺序：前四项加起来是挑模型用的数
FIELD_MAP = LinearSegmentedColormap.from_list("field", ["#FFFFFF", TINT["knob"], KNOB])
GRID = 121


def place(fig, x, y, w, h):
    """图上的一小块坐标系，位置和大小以英寸计。"""
    return fig.add_axes([x / WIDTH_IN, y / HEIGHT_IN, w / WIDTH_IN, h / HEIGHT_IN])


def math(ax, x, y, text, size=6.5, **options):
    """一个公式或变量（Times New Roman，比同样字号的 Arial 加大 MATH_BIGGER 磅）。"""
    return ax.text(x, y, text, fontsize=size + MATH_BIGGER, color=INK, **options)


def chip(ax, x, y, name, text=None, width=CHIP[0]):
    """一项误差的色块，(x, y) 是中心。"""
    tint, strong = TERMS[name]
    ax.add_patch(FancyBboxPatch((x - width / 2, y - CHIP[1] / 2), width, CHIP[1], boxstyle="round,pad=0,rounding_size=0.035", facecolor=tint, edgecolor=strong,
                                lw=0.6, zorder=4))
    math(ax, x, y - 0.005, text or SYMBOL[name], ha="center", va="center", zorder=5)


def formula(fig, ax, x, y, parts, gap=0.04):
    """一行式子，整行以 x 为中心：parts 里是 TERMS 的名字就画成那一项的色块，是数就空出这么多英寸，其余的字照原样写。"""
    renderer, made, at = fig.canvas.get_renderer(), [], 0.0
    for part in parts:
        if isinstance(part, float):
            at += part
            continue
        text = None if part in TERMS else math(ax, 0.0, y, part, 7, ha="left", va="center")
        width = CHIP[0] if text is None else text.get_window_extent(renderer).width / fig.dpi
        made.append((text, part, at, width))
        at += width + gap
    shift = x - (at - gap) / 2
    for text, part, left, width in made:
        if text is None:
            chip(ax, shift + left + width / 2, y, part)
        else:
            text.set_x(shift + left)


def example_of(site, data_dir, model_dir, cfg):
    """图上那条样本的全部内容：架构图用的那条测试样本，和它连着的下一步。"""
    data, predictions = np.load(data_dir / cfg["data"]["file"]), np.load(model_dir / "PREDICTIONS.npz")
    k, _ = pick_example(data, predictions)
    n = int(predictions["rows"][k])
    link = int(np.flatnonzero(predictions["two_first"] == n)[0])  # 它在检验程序"连着两步"的样本里是第几条
    n2 = int(predictions["two_second"][link])
    run = Run(data_dir / "runs" / f"run_{data['seed'][n]:06d}")
    start = data["before"][n, 0, :8]
    pair = int(np.flatnonzero(predictions["model_sample"] == k)[0])       # 第一步里配上的那一对（这条样本只有一个真实的团）
    slot, which = int(predictions["model_answer"][pair]), int(predictions["model_truth"][pair])
    answer, truth = predictions["numbers"][k, slot], data["after"][n, which]
    own = int(np.flatnonzero(predictions["own_sample"] == link)[0])       # 第二步里配上的那一对
    own_slot = int(predictions["own_answer"][own])
    own_answer, own_truth = predictions["own_numbers"][link, own_slot], data["after"][n2, int(predictions["own_truth"][own])]
    floor = cfg["loss"]["move_floor_um"]
    # 练习题：标准答案是 |p|² 的斜率的方向和大小（大小取以 10 为底的对数，减去 size_centre_log10；同 model.data.sound_answer）
    slope = np.load(HERE / cfg["practice"]["file"])["sample_slope"][n].astype(float)
    size = np.hypot(slope[:, 0], slope[:, 1])
    target = np.column_stack([slope / size[:, None], np.log10(size) - cfg["practice"]["size_centre_log10"]])
    said = predictions["sound"][k].astype(float)
    # a 图的画面：装得下两步里交给模型的团和它们变成的团
    points = np.vstack([data["before"][n, :, :2], data["after"][n][data["after_mask"][n], :2], data["before"][n2][data["before_mask"][n2], :2],
                        data["after"][n2][data["after_mask"][n2], :2]])
    centre, half = (points.min(axis=0) + points.max(axis=0)) / 2, np.ptp(points, axis=0).max() / 2 + MARGIN_UM
    discs = helmet.load_discs(HERE / run.cfg["helmet"]["file"])
    along, across = np.meshgrid(np.linspace(centre[0] - half, centre[0] + half, GRID), np.linspace(centre[1] - half, centre[1] + half, GRID))
    squared, _ = sound_at(data["tone_Hz"][[n]], data["strength"][[n]], data["timing_rad"][[n]], np.column_stack([along.ravel(), across.ravel()])[None], run.cfg, discs)
    sure, mix, mixed = predictions["sure"][k].astype(float), predictions["mix_sure"][k].astype(float), predictions["mixed_true"][k].astype(float)
    there = (np.arange(len(sure)) == slot).astype(float)
    entropy = lambda p, y: float(-(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)).mean())
    return dict(
        run=run, stem=walled_stem_um(site, run.cfg), discs=discs, data=data, row=n, next_row=n2, centre=centre, half=float(half),
        sure=sure, slot=slot, answer=answer, truth=truth, truth_id=int(data["after_id"][n, which]), terms=predictions["model_terms"][pair].astype(float),
        true_move=truth[:2] - start[:2], model_move=answer[:2] - start[:2], apart_um=float(predictions["model_apart_um"][pair]), move_floor_um=floor,
        mix=mix, mixed=mixed, field=squared[0].reshape(GRID, GRID), sound_target=target, sound_said=said,
        numbers=predictions["numbers"][k][sure > 0.5], own_numbers=predictions["own_numbers"][link][predictions["own_sure"][link] > 0.5],
        own_sure=predictions["own_sure"][link].astype(float), own_slot=own_slot,
        values=dict(
            step_1=dict(pair=float(predictions["model_total"][pair]), move=float(predictions["model_apart_um"][pair] / (np.hypot(*(truth[:2] - start[:2])) + floor)),
                        pres=entropy(sure, there), mix=entropy(mix, mixed),
                        field=float((((said[:, :2] - target[:, :2]) ** 2).sum(axis=1) + np.abs(said[:, 2] - target[:, 2])).mean())),
            step_2=dict(pair=float(predictions["own_total"][own]),
                        move=float(predictions["own_apart_um"][own] / (np.hypot(*(own_truth[:2] - answer[:2])) + floor)),
                        pres=entropy(np.clip(predictions["own_sure"][link].astype(float), 1e-6, 1 - 1e-6), (np.arange(len(sure)) == own_slot).astype(float)))))


def keep_bar_label_inside(view):
    """draw_window 把比例尺的长度写在比例尺正中的上面；画面小的时候字会顶到边框，改成和比例尺的右端对齐。"""
    bar = next(line for line in view.lines if line.get_linewidth() == 1.2)
    for text in view.texts:
        if text.get_text().endswith("µm"):
            text.set_x(max(bar.get_xdata()))
            text.set_ha("right")


def crop(fig, x, y, ex, frame, colours, bar):
    """a 图里的一张相机画面，(x, y) 是中心；bar 为假时不带比例尺。"""
    view = place(fig, x - CROP / 2, y - CROP / 2, CROP, CROP)
    draw_window(view, ex["run"], frame, ex["stem"], colours, ex["centre"], ex["half"], note=" ", others=False)
    if bar:
        keep_bar_label_inside(view)
    else:
        for artist in [t for t in view.texts if t.get_text().endswith("µm")] + [line for line in view.lines if line.get_linewidth() == 1.2]:
            artist.remove()
    for line in view.lines:
        if line.get_color() in colours.values():
            halo(line)
    return view


def tile(fig, x, y, ex):
    """a 图下排的一块白底（模型的答案画在上面），和相机画面同样大小、同样的范围。"""
    view = place(fig, x - CROP / 2, y - CROP / 2, CROP, CROP)
    view.set_xlim(ex["centre"][0] - ex["half"], ex["centre"][0] + ex["half"])
    view.set_ylim(ex["centre"][1] + ex["half"], ex["centre"][1] - ex["half"])
    view.set_aspect("equal")
    view.set_xticks([])
    view.set_yticks([])
    for side in view.spines.values():
        side.set_visible(True)
        side.set_linewidth(0.5)
    return view


def answered(view, numbers):
    """模型答的一个团：橙色椭圆（长、宽、方向照答的数）。"""
    view.add_patch(Ellipse(numbers[:2], numbers[3], numbers[4], angle=numbers[5], facecolor=TERMS["pair"][0], edgecolor=SLOT, lw=1.0))


def ring(fig, x, y, size, ex, n):
    """一步旋钮的一圈小表盘，圈的正中在 (x, y)。"""
    d = ex["data"]
    axes = place(fig, x - size / 2, y - 1.5 * size / 2.6, size, size * 2.8 / 2.6)
    style.dial_ring(axes, ex["discs"], d["strength"][n] > 0, d["strength"][n], d["timing_rad"][n], d["tone_Hz"][n], d["stem_peak_Pa"][n])
    for text in list(axes.texts):
        text.remove()
    for hand in axes.lines:
        if hand.get_color() == DIAL_HAND:
            hand.set_color(KNOB)


def pipeline(fig, ax, ex):
    """a 图：连着算两步，上排仿真器、下排模型，每一步结束时上下比一次；最下面一行是总误差的式子。"""
    run, d, n, n2 = (ex[key] for key in ("run", "data", "row", "next_row"))
    per, step = run.frames_per_step, int(d["step"][n])
    x_in, x_one, x_mid, x_two, x_end = COLUMNS
    middle, reach = (UPPER + LOWER) / 2, CROP / 2 + 0.03

    view = crop(fig, x_in, middle, ex, step * per, {int(i): colour for i, colour in zip(d["before_id"][n], NODES)}, bar=True)
    number_clumps(view, d["before"][n])
    math(ax, x_in, middle + reach, "$s^{t}$", 7, ha="center", va="bottom")
    fork = x_in + CROP / 2 + 0.22  # 起点的画面在这里分给仿真器和模型
    ax.plot([x_in + reach, fork], [middle, middle], color=INK, lw=0.7, solid_capstyle="butt", zorder=2)
    ax.add_patch(Circle((fork, middle), 0.017, color=INK, zorder=5))
    for level in (UPPER, LOWER):
        arrow(ax, (fork, middle), (fork, level), (x_one - BOX[0] / 2, level))

    for x, row, name in ((x_one, n, "$a^{t}$"), (x_two, n2, "$a^{t+1}$")):
        box(ax, x, UPPER, *BOX, "Simulator", fill=SIMULATOR_TINT)
        box(ax, x, LOWER, *BOX, r"$f_\theta$", fill=TERMS["pair"][0], size=7 + MATH_BIGGER)
        ring(fig, x, middle, 0.56, ex, row)
        math(ax, x - 0.31, middle, name, 7, ha="right", va="center")
        ax.text(x + 0.31, middle, f"{d['tone_Hz'][row] / 1e6:.2f} MHz", ha="left", va="center", fontsize=5.5, color=INK)
        arrow(ax, (x, middle + 0.275), (x, UPPER - BOX[1] / 2), colour=KNOB)
        arrow(ax, (x, middle - 0.275), (x, LOWER + BOX[1] / 2), colour=KNOB)
    for x_from, x_to in ((x_one, x_mid), (x_two, x_end)):
        for level in (UPPER, LOWER):
            arrow(ax, (x_from + BOX[0] / 2, level), (x_to - reach, level))
    for level in (UPPER, LOWER):
        arrow(ax, (x_mid + reach, level), (x_two - BOX[0] / 2, level))

    # 上排：一步以后、两步以后的真实画面（绿 = 主要的团变成的团）
    for x, row, frame, name in ((x_mid, n, (step + 1) * per, "$s^{t+1}$"), (x_end, n2, (step + 2) * per, "$s^{t+2}$")):
        crop(fig, x, UPPER, ex, frame, {int(i): TRUTH for i in d["after_id"][row][d["after_mask"][row]]}, bar=False)
        math(ax, x, UPPER + reach, name, 7, ha="center", va="bottom")
    # 下排：模型的答案（把握过半的格子）；一步以后那一块上另有第二步真实的近邻，合起来就是第二步的起点
    view = tile(fig, x_mid, LOWER, ex)
    near = set(int(i) for i in d["before_id"][n2, 1:][d["before_mask"][n2, 1:]])
    for ident, along, across in run.outlines((step + 1) * per):
        if ident in near:
            view.fill(along, across, facecolor=mixed_colour(NEIGHBOUR, 0.45), edgecolor=NEIGHBOUR, lw=0.8)
    for numbers in ex["numbers"]:
        answered(view, numbers)
    view = tile(fig, x_end, LOWER, ex)
    for numbers in ex["own_numbers"]:
        answered(view, numbers)
    for x, name, tag in ((x_mid, r"$\hat{s}^{t+1}$", "$L^{(1)}$"), (x_end, r"$\hat{s}^{t+2}$", "$L^{(2)}$")):
        math(ax, x, LOWER - reach, name, 7, ha="center", va="top")
        arrow(ax, (x, UPPER - reach), (x, LOWER + reach), both=True)
        math(ax, x + 0.07, middle, tag, 7, ha="left", va="center")

    # 练习题的出口，只在训练时用
    arrow(ax, (x_one, LOWER - BOX[1] / 2), (x_one, LOWER - 0.31), dashed=True)
    box(ax, x_one, LOWER - 0.41, 0.40, 0.20, dashed=True)
    ax.text(x_one - 0.085, LOWER - 0.41, "Δ", rotation=180, family="Times New Roman", ha="center", va="center", fontsize=6.5 + MATH_BIGGER, zorder=4)  # 这个字体里没有 ∇
    math(ax, x_one - 0.04, LOWER - 0.41, "$|p|^{2}$", ha="left", va="center", zorder=4)
    chip(ax, x_one + 0.20 + 0.06 + CHIP[0] / 2, LOWER - 0.41, "field")

    formula(fig, ax, WIDTH_IN / 2, FORMULA, ["$L=L^{(1)}+L^{(2)}+$", "field", 0.45, r"$L^{(\tau)}=$", "pair", "$+$", "move", "$+$", "pres", "$+$", "mix"])


def head(ax, left, name, letter):
    """b–f 一张小图的框、左上角的字母和这一项的色块。返回（下边, 上边）。"""
    low, high = ROW
    panel(ax, left, PANELS[PANELS.index(left) + 1], low, high)
    ax.text(left + 0.07, high - 0.14, letter, fontsize=8, fontweight="bold", ha="left", va="center")
    chip(ax, left + 0.22 + CHIP[0] / 2, high - 0.14, name)
    return low, high


def pair_panel(fig, ax, left, right, ex):
    """b 图：格子和真实的团配对，配上的那一对叠在一起，七项各差多少。"""
    low, high = head(ax, left, "pair", "b")
    rows = high - 0.62 - 0.19 * np.arange(len(ex["sure"]))
    x_slot, x_truth, level = left + 0.20, left + 0.56, rows[ex["slot"]]
    for k, y in enumerate(rows):
        squares(ax, x_slot, y, [SLOT], fills=[SLOT if k == ex["slot"] else "white"])
    squares(ax, x_truth, level, [TRUTH])
    arrow(ax, (x_slot + 0.075, level), (x_truth - 0.075, level), both=True)
    for x, name in ((x_slot, "slots"), (x_truth, "target")):
        ax.text(x, rows[0] + 0.12, name, ha="center", va="bottom", fontsize=5.5, color=INK)

    run, d, n = ex["run"], ex["data"], ex["row"]
    view = place(fig, left + 0.76, low + 0.40, 0.82, 0.82)
    draw_window(view, run, (int(d["step"][n]) + 1) * run.frames_per_step, ex["stem"], {ex["truth_id"]: TRUTH}, ex["truth"][:2], PAIR_HALF_UM, note=" ", others=False)
    keep_bar_label_inside(view)
    for line in view.lines:
        if line.get_color() == TRUTH:
            halo(line)
    answer = ex["answer"]
    halo(view.add_patch(Ellipse(answer[:2], answer[3], answer[4], angle=answer[5], fill=False, edgecolor=SLOT, lw=1.1)))
    view.plot(*np.array([ex["truth"][:2], answer[:2]]).T, color=INK, lw=0.7, zorder=5)
    for spot, colour in ((ex["truth"], TRUTH), (answer, SLOT)):
        view.plot(spot[0], spot[1], "o", ms=2.6, mfc=colour, mec="white", mew=0.4, zorder=6)

    x_bar, per_unit = left + 2.06, 1.15  # 横条从这里起；差 1 画这么多英寸
    for k, (name, value) in enumerate(zip(SEVEN, ex["terms"])):
        y = high - 0.50 - 0.125 * k
        ax.text(x_bar - 0.04, y, name, ha="right", va="center_baseline", fontsize=5.5, color=INK)
        ax.add_patch(plt.Rectangle((x_bar, y - 0.035), per_unit * value, 0.07, facecolor=SLOT, edgecolor="none", zorder=3))
        ax.text(x_bar + per_unit * value + 0.025, y, f"{value:.2f}", ha="left", va="center_baseline", fontsize=5.5, color=INK)
    ax.plot([x_bar, x_bar], [high - 0.50 + 0.06, high - 0.50 - 0.125 * 6 - 0.06], color=INK, lw=0.5)
    math(ax, (left + right) / 2, low + 0.16, r"$\delta_1+\delta_2+\ldots+\delta_7$", ha="center", va="center")


def move_panel(ax, left, right, ex):
    """c 图：真实的挪动、模型说的挪动、两者的差，从主要的团原来的位置画起（放大）。"""
    low, high = head(ax, left, "move", "c")
    per_um = 0.072
    points = np.array([[0.0, 0.0], ex["true_move"], ex["model_move"]]) * [per_um, -per_um]  # 相机画面里"横跨通道"朝下
    points += [(left + right) / 2, (low + 0.42 + high - 0.30) / 2] - (points.min(axis=0) + points.max(axis=0)) / 2
    start, true, said = points
    ax.plot(*np.array([said, true]).T, color=INK, lw=0.6, ls=(0, DASH), zorder=2)
    arrow(ax, start, true, colour=TRUTH, lw=1.0)
    arrow(ax, start, said, colour=SLOT, lw=1.0)
    ax.add_patch(Circle(start, 0.024, facecolor=MAIN, edgecolor="white", lw=0.4, zorder=5))
    middle = points.mean(axis=0)
    for spot, name in ((start, "$x_0$"), (true, "$x$"), (said, r"$\hat{x}$")):
        away = (spot - middle) / np.hypot(*(spot - middle))
        math(ax, *(spot + 0.085 * away), name, ha="center", va="center")
    for a, b, length in ((start, true, np.hypot(*ex["true_move"])), (said, true, ex["apart_um"])):  # 两条线各有多长，沿着线写在三角形的外侧
        along = (b - a) / np.hypot(*(b - a))
        out = np.array([-along[1], along[0]])
        out = out if out @ ((a + b) / 2 - middle) > 0 else -out
        ax.text(*((a + b) / 2 + 0.065 * out), f"{length:.1f} µm", ha="center", va="center", fontsize=5.5, color=INK, rotation_mode="anchor",
                rotation=(np.degrees(np.arctan2(along[1], along[0])) + 90.0) % 180.0 - 90.0)
    math(ax, (left + right) / 2, low + 0.19, rf"$\frac{{|\hat{{x}}-x|}}{{|x-x_0|+{ex['move_floor_um']:g}\,\mathrm{{\mu m}}}}$", 9.5, ha="center", va="center")


def presence_panel(ax, left, right, ex):
    """d 图：四个格子"有没有团"的把握和标准答案。"""
    low, high = head(ax, left, "pres", "d")
    meters(ax, (left + right) / 2, high - 0.36, ex["sure"], SLOT, slot_mark, 0.19, targets=(np.arange(len(ex["sure"])) == ex["slot"]).astype(float))
    math(ax, (left + right) / 2, low + 0.16, r"$\mathrm{BCE}(\hat{o}_k,\,o_k)$", ha="center", va="center")


def mix_panel(ax, left, right, ex):
    """e 图：三个近邻"泡会不会混进来"的把握和标准答案。"""
    low, high = head(ax, left, "mix", "e")
    meters(ax, (left + right) / 2, high - 0.42, ex["mix"], MIX, neighbour_mark, 0.21, targets=ex["mixed"])
    math(ax, (left + right) / 2, low + 0.16, r"$\mathrm{BCE}(p_j,\,y_j)$", ha="center", va="center")


def field_panel(fig, ax, left, right, ex):
    """f 图：练习题。底色 = 这一步旋钮的 |p|²，四个团的位置上标准答案的方向（绿）和模型答的方向（橙）。"""
    low, high = head(ax, left, "field", "f")
    run, d, n, centre, half = (ex[key] for key in ("run", "data", "row", "centre", "half"))
    side, middle = 0.82, (left + right) / 2
    view = place(fig, middle - side / 2, low + 0.47, side, side)
    squared = ex["field"] / 1e6  # kPa²
    view.imshow(squared, cmap=FIELD_MAP, extent=(centre[0] - half, centre[0] + half, centre[1] + half, centre[1] - half), interpolation="bilinear")
    colours = {int(i): colour for i, colour in zip(d["before_id"][n], NODES)}
    for ident, along, across in run.outlines(int(d["step"][n]) * run.frames_per_step):
        if ident in colours:
            view.plot(along, across, color=colours[ident], lw=0.7)
    for spot, target, said in zip(d["before"][n, :, :2], ex["sound_target"], ex["sound_said"]):
        for toward, colour, length, weight in ((target[:2], TRUTH, 0.36 * half, 1.5), (said[:2] / np.hypot(*said[:2]), SLOT, 0.27 * half, 0.8)):
            halo(view.add_patch(FancyArrowPatch(spot, spot + length * toward, arrowstyle="-|>", mutation_scale=4.5, color=colour, lw=weight, shrinkA=0, shrinkB=0,
                                                zorder=5)))
    view.set_xticks([])
    view.set_yticks([])
    for line in view.spines.values():
        line.set_visible(True)
        line.set_linewidth(0.5)
    scale = place(fig, middle - side / 2 + 0.28, low + 0.37, side - 0.28, 0.045)
    scale.imshow(np.linspace(0.0, 1.0, 64)[None], cmap=FIELD_MAP, aspect="auto", extent=(0, 1, 0, 1))
    scale.set_xticks([])
    scale.set_yticks([])
    for line in scale.spines.values():
        line.set_visible(True)
        line.set_linewidth(0.4)
    math(ax, middle - side / 2 + 0.25, low + 0.39, "$|p|^{2}$", 6, ha="right", va="center")
    for x, value, align in ((middle - side / 2 + 0.28, squared.min(), "left"), (middle + side / 2, squared.max(), "right")):
        ax.text(x, low + 0.35, f"{value:.0f}" + (" kPa²" if align == "right" else ""), ha=align, va="top", fontsize=5, color=INK)
    math(ax, middle, low + 0.14, r"$|\hat{g}-g|^{2}+|\hat{\sigma}-\sigma|$", ha="center", va="center")


def parts_of(entry, cfg):
    """TRAINING.json 里一遍的一份记录（训练样本上的或验证运行上的）→ 各项在总误差里占的数，顺序同 PARTS。
    挪动项没有单独记：总误差减去其余各项就是它（两步合在一起）。"""
    second, mix, practice = cfg["training"]["second_step_weight"], cfg["mix_in"]["weight"], cfg["practice"]["weight"]
    parts = dict(pair_1=entry["first_pairs"], pair_2=second * entry["second_pairs"], pres=entry["first_presence"] + second * entry["second_presence"],
                 mix=mix * (entry["first_mix"] + second * entry["second_mix"]), field=practice * (entry["sound_own"] + entry["sound_extra"]))
    parts["move"] = entry["objective"] - sum(parts.values())
    return np.array([parts[name] for name in PARTS])


def spread(wanted, gap):
    """一列标签的位置：尽量待在 wanted，上下相邻的至少隔开 gap。"""
    order = np.argsort(wanted)
    placed = np.array(wanted, float)[order]
    for _ in range(200):
        for k in range(1, len(placed)):
            short = gap - (placed[k] - placed[k - 1])
            if short > 0:
                placed[k - 1] -= short / 2
                placed[k] += short / 2
    out = np.empty(len(placed))
    out[order] = placed
    return out


def curves(fig, ax, records):
    """g 图：两段训练里各项的大小（训练样本上），和挑模型用的数（验证运行上）。"""
    cfg = records[0]["config"]
    bottom, tall, low, high = 0.42, 1.20, 0.008, 5.0
    first, joint = place(fig, 0.52, bottom, 0.78, tall), place(fig, 1.42, bottom, 2.70, tall)
    updates = np.array([entry["update"] for entry in records[0]["practice"]]) / 1e3
    warm = np.array([[entry["error"] for entry in record["practice"]] for record in records])
    first.fill_between(updates, warm.min(axis=0), warm.max(axis=0), color=KNOB, alpha=0.25, lw=0)
    first.plot(updates, warm.mean(axis=0), color=KNOB, lw=1.0)
    first.set_xlim(0, updates[-1])
    first.set_xticks([0, updates[-1] / 2, updates[-1]])
    first.set_xlabel("Updates (×10³)", labelpad=1)
    first.set_ylabel("Loss", labelpad=1)
    first.set_title("Field pre-training", fontsize=6.5, pad=3)

    epochs = np.arange(1, len(records[0]["history"]) + 1)
    train = np.array([[parts_of(entry["train"], cfg) for entry in record["history"]] for record in records])  # 训练 × 遍 × 项
    select = np.array([[entry["validation"]["select"] for entry in record["history"]] for record in records])
    look = dict(pair_1=("pair", "-"), pair_2=("pair", (0, (3.2, 1.6))), pres=("pres", "-"), mix=("mix", "-"), move=("move", "-"), field=("field", "-"))
    for k, name in enumerate(PARTS):
        colour = TERMS[look[name][0]][1]
        joint.fill_between(epochs, train[:, :, k].min(axis=0), train[:, :, k].max(axis=0), color=colour, alpha=0.25, lw=0)
        joint.plot(epochs, train[:, :, k].mean(axis=0), color=colour, lw=1.0, ls=look[name][1])
    joint.plot(epochs, select.mean(axis=0), color=INK, lw=0.8, ls=(0, (1.2, 1.2)))
    for record, line in zip(records, select):
        joint.plot(record["best_epoch"], line[record["best_epoch"] - 1], "o", ms=2.6, mfc=INK, mec="white", mew=0.4, zorder=5)
    joint.set_xlim(1, epochs[-1])
    joint.set_xticks([1, 20, 40, 60])
    joint.set_xlabel("Epoch", labelpad=1)
    joint.set_title("Joint training", fontsize=6.5, pad=3)
    joint.tick_params(labelleft=False)
    for axes in (first, joint):
        axes.set_yscale("log")
        axes.set_ylim(low, high)

    # 每条线的名字写在右边（色块），挤在一起的错开，用细线连到线的末端
    right = 1.42 + 2.70
    inch = lambda value: bottom + tall * (np.log10(value) - np.log10(low)) / (np.log10(high) - np.log10(low))
    ends = np.array([inch(train[:, -1, k].mean()) for k in range(len(PARTS))])
    spots = spread(ends, CHIP[1] + 0.025)
    for name, end, spot in zip(PARTS, ends, spots):
        term = look[name][0]
        ax.plot([right + 0.02, right + 0.14], [end, spot], color=TERMS[term][1], lw=0.5, solid_capstyle="butt")
        chip(ax, right + 0.14 + CHIP[0] / 2, spot, term)
        if "_" in name:
            math(ax, right + 0.14 + CHIP[0] + 0.04, spot, rf"$\tau={name[-1]}$", 6, ha="left", va="center")
    joint.text(40, 1.22 * select.mean(axis=0)[39], "selection (validation)", ha="center", va="bottom", fontsize=5.5, color=INK)


def composition(fig, ax, records):
    """h 图：留下的那一遍里总误差由哪几项组成（上 = 验证运行，下 = 训练样本）。"""
    cfg = records[0]["config"]
    axes = place(fig, 5.52, 0.42, 1.50, 1.20)
    look = dict(pair_1=("pair", None), pair_2=("pair", "/////"), pres=("pres", None), mix=("mix", None), move=("move", None), field=("field", None))
    matplotlib.rcParams["hatch.linewidth"] = 0.5
    for level, name in ((1.0, "validation"), (0.0, "train")):
        kept = np.mean([parts_of(record["best"][name], cfg) for record in records], axis=0)
        at = 0.0
        for part, value in zip(PARTS, kept):
            tint, strong = TERMS[look[part][0]]
            axes.barh(level, value, left=at, height=0.46, facecolor=tint, edgecolor=strong, lw=0.6, hatch=look[part][1])
            if value / kept.sum() > 0.10:
                axes.text(at + value / 2, level, f"{100 * value / kept.sum():.0f}%", ha="center", va="center", fontsize=5.5, color=INK,
                          bbox=dict(boxstyle="round,pad=0.08", facecolor=tint, edgecolor="none") if look[part][1] else None)
            at += value
        axes.text(at + 0.08, level, f"{at:.2f}", ha="left", va="center", fontsize=6, color=INK)
        if name == "train":
            for k in (0, 1):
                math(axes, kept[:k].sum() + kept[k] / 2, level - 0.30, rf"$\tau={k + 1}$", 5.5, ha="center", va="top")
        if name == "validation":
            chosen = kept[:4].sum()
            axes.plot([0.0, 0.0, chosen, chosen], [level + 0.30, level + 0.38, level + 0.38, level + 0.30], color=INK, lw=0.6, solid_joinstyle="miter")
            axes.text(chosen / 2, level + 0.43, "selection", ha="center", va="bottom", fontsize=5.5, color=INK)
    axes.set_ylim(-0.62, 1.75)
    axes.set_yticks([0.0, 1.0], ["train", "validation"])
    axes.tick_params(axis="y", length=0)
    axes.spines["left"].set_visible(False)
    axes.set_xlim(0, 5.2)
    axes.set_xlabel("Objective at the kept epoch", labelpad=1)


def figure(ex, records, out_dir):
    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH_IN)
    ax.set_ylim(0, HEIGHT_IN)
    ax.axis("off")
    key = [Line2D([], [], ls="none", marker="s", ms=4.2, mfc=colour, mec=colour, label=label) for label, colour in
           (("main clump", MAIN), ("neighbour", NEIGHBOUR), ("actuation", KNOB))]
    key += [Line2D([], [], color=SLOT, lw=1.1, label="prediction"), Line2D([], [], color=TRUTH, lw=1.0, label="target")]
    ax.legend(handles=key, loc="center", bbox_to_anchor=(WIDTH_IN / 2, HEIGHT_IN - 0.10), bbox_transform=ax.transData, ncol=len(key), handletextpad=0.35, handlelength=1.2,
              columnspacing=1.5, borderaxespad=0.0, fontsize=6)
    pipeline(fig, ax, ex)
    pair_panel(fig, ax, PANELS[0], PANELS[1], ex)
    move_panel(ax, PANELS[2], PANELS[3], ex)
    presence_panel(ax, PANELS[4], PANELS[5], ex)
    mix_panel(ax, PANELS[6], PANELS[7], ex)
    field_panel(fig, ax, PANELS[8], PANELS[9], ex)
    curves(fig, ax, records)
    composition(fig, ax, records)
    for name, x, y in (("a", 0.06, HEIGHT_IN - 0.28), ("g", 0.06, 1.84), ("h", 4.86, 1.84)):
        ax.text(x, y, name, fontsize=8, fontweight="bold", ha="left", va="center")
    style.save(fig, out_dir, "fig_training_objective")
    plt.close(fig)


def main(site_json, data_dir, out_dir, *model_dirs):
    style.use_arial()
    style.times_for_math()
    site, data_dir, out_dir = json.loads(Path(site_json).read_text()), Path(data_dir), Path(out_dir)
    records = [json.loads((Path(folder) / "TRAINING.json").read_text()) for folder in model_dirs]
    cfg = records[0]["config"]
    ex = example_of(site, data_dir, Path(model_dirs[0]), cfg)
    figure(ex, records, out_dir)
    d, n, n2 = ex["data"], ex["row"], ex["next_row"]
    kept = {name: np.mean([parts_of(record["best"][name], cfg) for record in records], axis=0) for name in ("train", "validation")}
    shown = dict(
        model_dirs=[str(folder) for folder in model_dirs],
        weights=dict(second_step=cfg["training"]["second_step_weight"], mix_in=cfg["mix_in"]["weight"], practice=cfg["practice"]["weight"],
                     seven_terms={name: cfg["difference"][key] for name, key in zip(SEVEN, ("position", "area", "length", "width", "direction", "waist", "solidity"))},
                     move_floor_um=cfg["loss"]["move_floor_um"]),
        schedule=dict(practice_only_updates=cfg["practice"]["warm_updates"], practice_batch=cfg["practice"]["batch"], epochs=cfg["training"]["epochs"],
                      batch=cfg["training"]["batch"], updates_per_epoch=records[0]["samples"]["train"] // cfg["training"]["batch"],
                      kept_epochs=[record["best_epoch"] for record in records]),
        example=dict(dataset_rows=[n, n2], seed=int(d["seed"][n]), steps=[int(d["step"][n]) + 1, int(d["step"][n2]) + 1], tones_MHz=[float(d["tone_Hz"][n] / 1e6), float(d["tone_Hz"][n2] / 1e6)],
                     slot_confidence=[float(v) for v in ex["sure"]], matched_slot=ex["slot"] + 1, seven_terms={name: float(v) for name, v in zip(SEVEN, ex["terms"])},
                     true_move_um=float(np.hypot(*ex["true_move"])), model_move_um=float(np.hypot(*ex["model_move"])), position_error_um=ex["apart_um"],
                     mix_in_confidence=[float(v) for v in ex["mix"]], mixed_in_simulator=[bool(v) for v in ex["mixed"]],
                     field_direction_target=[[float(v) for v in row[:2]] for row in ex["sound_target"]], field_direction_model=[[float(v) for v in row[:2]] for row in ex["sound_said"]],
                     field_size_target=[float(v) for v in ex["sound_target"][:, 2]], field_size_model=[float(v) for v in ex["sound_said"][:, 2]],
                     p_squared_kPa2=[float(ex["field"].min() / 1e6), float(ex["field"].max() / 1e6)], terms=ex["values"]),
        kept_epoch_parts={name: dict(zip(PARTS, (float(v) for v in values)), objective=float(values.sum()), selection=float(values[:4].sum())) for name, values in kept.items()})
    (out_dir / "TRAINING_OBJECTIVE.json").write_text(json.dumps(shown, indent=1) + "\n")
    print("saved", out_dir / "TRAINING_OBJECTIVE.json")


if __name__ == "__main__":
    main(*sys.argv[1:])
