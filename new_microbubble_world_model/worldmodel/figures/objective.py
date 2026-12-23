"""训练的目标（损失函数）画成图：两步怎么连着算、每一项比的是什么、几段训练里各项有多大。汇报用，图上的字是英文，画法同架构图。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用带 PyTorch 的环境，见 README）：
    python -m worldmodel.figures.objective SITE_JSON DATA_DIR OUT_DIR UNIT_DIR
UNIT_DIR：一套模型的文件夹（现在的默认是 models/20261222_unit_tolerance），同架构图。每个种子的 base（响应模型）、shape_net
（形状小网络）、combined（档次头）各有 TRAINING.json；响应模型是接着训出来的，顺着它存的配置里的 training.start_from 一段一段
往回找，就是它的各段训练（chain）。DATA_DIR：一批带相机数据的样本（检验用的那一批）。
图上那条样本的各个数，是种子 0 的模型照训练时的算法现算的（model_example.training_terms），不读 PREDICTIONS.npz。读模型、取样本、
算这些数都在 model_example.py 里（只在 main 里才读进来：别的画图程序在没有 PyTorch 的仿真器环境里读本文件的常量和小工具）。
写出 OUT_DIR/fig_training_objective（PNG + PDF）和 TRAINING_OBJECTIVE.json（图上的数）。

三块是分开训练的，各有各的误差（各个权重在配置里，现在都是 1）：
    响应模型（worldmodel.model.train.rollout，连着算两步）：
        L = L(1) + L(2)
        L(τ) = L_pair + L_move + L_pres + L_mix + L_view + L_fail    τ = 1：从真实的起点答一步；τ = 2：从模型自己第一步的答案再答一步
        L_pair   格子的答案和真实的团一一配对以后，配上的各对"差多少"（七项相加）的平均
        L_move   配上的各对：位置差 ÷（这个团真实挪了多远 + move_floor_um）
        L_pres   每个格子"有没有团"的把握和标准答案（配上的格子 1，其余 0）比，交叉熵
        L_mix    每个近邻"泡会不会混进来"的把握和标准答案比，交叉熵
        L_view   主要的团一步以后"还在不在画面里"的把握和标准答案比，交叉熵
        L_fail   "这一步会不会失败"的把握和标准答案比，交叉熵；配置里有 failure.size_weight 时是按团的大小加权的平均
    形状小网络（worldmodel.model.shape_net）：
        L_shape  主要的团一步的 5 个形状变化，各除以训练样本上的标准差以后，答的和真实的相差多少（绝对值），5 个取平均
    档次头（worldmodel.model.level_head；形状小网络冻住）：
        L_level  这一步长宽比的变化落在各箱的概率，和软标签（以真实的变化为中心的高斯落在各箱里的面积）比，交叉熵

图上的画面、旋钮、答案都来自架构图用的那条测试样本（model_example.pick_example）和它连着的下一步。

    a      响应模型连着算两步。上排 = 仿真器给的真实结果（绿 = 主要的团变成的团），下排 = 模型的答案（橙色椭圆 = 模型答的格子）；
           每一步结束时上下比一次（L(1)、L(2)）。第二步的起点 = 模型自己答的主要的团 + 那时真实的近邻（浅蓝）。
           下面两行式子：响应模型的总误差，形状小网络和档次头各自的误差；色块 = 各项，颜色全图通用
    b–f    响应模型的每一项在这条样本的第一步上比的是什么。
           b  L_pair：左边四个格子，配上的那个和真实的团配成一对；中间是这一对叠在一起（绿 = 真实的轮廓，橙 = 答的椭圆，
              黑线连着两个中心）；右边是七项各差多少
           c  L_move：从主要的团原来的位置出发，绿箭头 = 真实的挪动，橙箭头 = 模型说的挪动，虚线 = 位置差（放大画，两条线各写着长度）
           d  L_pres：四个格子的把握，绿色短竖线 = 标准答案
           e  L_mix：三个近邻的把握，绿色短竖线 = 标准答案
           f  L_view、L_fail：两个把握各一条，绿色短竖线 = 标准答案；下面写着失败这一项按团的大小加的权重
    g      L_shape：5 个形状变化各除以标准差以后，绿条 = 真实的，橙条 = 形状小网络答的，右边的数 = 两者相差多少；
           右边的小图 = 这个小网络几个种子的训练曲线（实线 = 训练样本，虚线 = 验证样本，色带 = 最小到最大，黑点 = 每个种子留下的那一遍）
    h      L_level：这一步长宽比变化的各箱，橙条 = 档次头给的概率，绿线 = 软标签，竖的灰虚线 = 五档的界线；右边的小图 = 档次头的训练曲线
    i      响应模型各段训练里各项的大小（训练样本上；线 = 几个种子的平均，色带 = 最小到最大），各段接在一条横轴上，
           竖的灰线 = 两段之间，上面的数字 = 第几段，图下面一行字说明每一段训练的是什么、留下的是哪一遍。
           按验证误差挑模型的那一段另有黑色虚线 = 挑模型用的数（验证运行上，总误差去掉挪动项），黑点 = 每个种子留下的那一遍；
           下一段是从留下的那一遍接着训的，所以两段之间的线可以不连着
    j      最后一段留下的那一遍里总误差由哪几项组成（几个种子的平均；上 = 验证运行，下 = 训练样本），百分数 = 占总误差的几成
挪动项在 TRAINING.json 里没有单独记，用总误差减去其余各项得到（两步合在一起）。失败这一项各段的算法不全一样（后面几段按团的大小加权，
最后一段的标准答案带分裂的容差），所以它的线在两段之间不能直接比。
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
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch

from . import style
from .architecture import (DASH, DIAL_HAND, EDGE_GREY, FIELD, HEAD, INK, KNOB, MAIN, MATH_BIGGER, NEIGHBOUR, NODES, SHAPE, SLOT, TINT, TRUTH, arrow, box,
                           halo, main_mark, meters, mixed_colour, neighbour_mark, number_clumps, panel, slot_mark, squares)
from .batch import draw_window

HERE = Path(__file__).resolve().parents[2]
WIDTH_IN, HEIGHT_IN = 7.2, 8.36
MARGIN_UM = 60.0                            # a 图的画面比装下两步里所有团的最小方框每边多留这么多微米
PAIR_HALF_UM = 58.0                         # b 图里叠在一起的那一对，画真实的团周围这么大的一块（半边长）
CROP = 0.84                                 # a 图里一张画面的边长（英寸）
COLUMNS = (0.55, 2.05, 3.50, 4.95, 6.40)    # a 图五列的中心：起点的画面，第一步的两个框，一步以后，第二步的两个框，两步以后
UPPER, LOWER = 7.54, 6.40                   # a 图两排的高度：上 = 仿真器，下 = 模型
BOX = (0.66, 0.30)                          # a 图里"仿真器""模型"两种框的宽、高
FORMULA = (5.66, 5.43)                      # 两行式子的高度：响应模型的总误差；形状小网络和档次头各自的误差
ROW = (3.55, 5.25)                          # b–f 一排小图的下边、上边
PANELS = (0.04, 2.44, 2.50, 3.60, 3.66, 4.72, 4.78, 5.84, 5.90, 7.16)  # b–f 各自的左边、右边
SHAPE_ROW = (2.02, 3.47)                    # g、h 一排小图的下边、上边
SHAPE_PANELS = (0.04, 3.57, 3.63, 7.16)     # g、h 各自的左边、右边
CHIP = (0.40, 0.17)                         # 一项误差的色块的宽、高
VIEW = "#6E4B2A"                            # "还在不在"这一项的颜色（和别的各项分得最开的一个，色盲的两种看法下也是）
SIMULATOR_TINT, PRESENCE = "#BFDCAC", ("#E4E4E4", "#8C8C8C")
TERMS = dict(pair=(TINT["slot"], SLOT), move=(TINT["graph"], MAIN), pres=PRESENCE, mix=(mixed_colour(HEAD, 0.2), HEAD), view=(mixed_colour(VIEW, 0.2), VIEW),
             fail=(TINT["knob"], KNOB), shape=(TINT["mix"], SHAPE), level=(mixed_colour(FIELD, 0.3), FIELD))  # 每一项：（浅色, 深色）
SYMBOL = {name: rf"$L_{{\mathrm{{{name}}}}}$" for name in TERMS}
SEVEN = ("position", "area", "length", "width", "orientation", "waist", "solidity")  # 一对团的七项差别，顺序同 model.clumps.TERMS
SEVEN_KEYS = ("position", "area", "length", "width", "direction", "waist", "solidity")  # 这七项在配置的 difference 里各叫什么
CHANGES = (r"$\Delta\ln L$", r"$\Delta\ln W$", r"$\Delta q_{\parallel}$", r"$\Delta q_{\perp}$", r"$\Delta\ln A$")  # 形状的 5 个变化，顺序同 model.shape_net.OUTPUTS
PARTS = ("pair_1", "pair_2", "pres", "mix", "view", "fail", "move")  # i、j 图里各项的顺序：前六项加起来是挑模型用的数
LOOK = dict(pair_1=("pair", "-", None), pair_2=("pair", (0, (3.2, 1.6)), "/////"), pres=("pres", "-", None), mix=("mix", "-", None),
            view=("view", "-", None), fail=("fail", "-", None), move=("move", "-", None))  # 每一项：（哪种色块, 线型, 横条上的斜纹）
BLOCKS = dict(failure="failure head", alive="in-view head", mix="mix-in head")  # training.only 里的小块在图上叫什么
FIELD_MAP = LinearSegmentedColormap.from_list("field", ["#FFFFFF", TINT["knob"], KNOB])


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
    """一行式子，整行以 x 为中心：parts 里是 TERMS 的名字就画成那一项的色块，是数就空出这么多英寸，写在 $…$ 里的是公式，
    其余的是普通的字（Arial）。"""
    renderer, made, at = fig.canvas.get_renderer(), [], 0.0
    for part in parts:
        if isinstance(part, float):
            at += part
            continue
        text = None
        if part not in TERMS:
            text = math(ax, 0.0, y, part, 7, ha="left", va="center") if part.startswith("$") else ax.text(0.0, y, part, fontsize=6.5, color=INK, ha="left", va="center")
        width = CHIP[0] if text is None else text.get_window_extent(renderer).width / fig.dpi
        made.append((text, part, at, width))
        at += width + gap
    shift = x - (at - gap) / 2
    for text, part, left, width in made:
        if text is None:
            chip(ax, shift + left + width / 2, y, part)
        else:
            text.set_x(shift + left)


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
    """a 图：响应模型连着算两步，上排仿真器、下排模型，每一步结束时上下比一次；下面两行式子是三块各自的误差。"""
    run, d, n, n2 = (ex[key] for key in ("run", "data", "row", "next_row"))
    per, step = run.frames_per_step, int(d["step"][n])
    x_in, x_one, x_mid, x_two, x_end = COLUMNS
    middle, reach = (UPPER + LOWER) / 2, CROP / 2 + 0.03

    view = crop(fig, x_in, middle, ex, step * per, {int(i): colour for i, colour in zip(d["before_id"][n], NODES)}, bar=True)
    number_clumps(view, d["before"][n])
    math(ax, x_in, middle + reach, "$s^{t}$", 7, ha="center", va="bottom")
    fork = x_in + CROP / 2 + 0.25  # 起点的画面在这里分给仿真器和模型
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
    # 下排：模型答的格子；一步以后那一块上另有第二步真实的近邻，合起来就是第二步的起点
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

    formula(fig, ax, WIDTH_IN / 2, FORMULA[0], ["Response model:", 0.04, "$L=L^{(1)}+L^{(2)},$", 0.10, r"$L^{(\tau)}=$", "pair", "$+$", "move", "$+$", "pres", "$+$",
                                                "mix", "$+$", "view", "$+$", "fail"])
    formula(fig, ax, WIDTH_IN / 2, FORMULA[1], ["Shape network:", 0.02, "shape", 0.40, "Level head (shape network frozen):", 0.02, "level"])


def head(ax, left, right, row, names, letter):
    """b–h 一张小图的框、左上角的字母和这一项（或几项）的色块。row：这一排小图的（下边, 上边），原样返回。"""
    low, high = row
    panel(ax, left, right, low, high)
    ax.text(left + 0.07, high - 0.14, letter, fontsize=8, fontweight="bold", ha="left", va="center")
    for k, name in enumerate(names):
        chip(ax, left + 0.22 + CHIP[0] / 2 + k * (CHIP[0] + 0.05), high - 0.14, name)
    return low, high


def pair_panel(fig, ax, left, right, ex):
    """b 图：格子和真实的团配对，配上的那一对叠在一起，七项各差多少。"""
    low, high = head(ax, left, right, ROW, ("pair",), "b")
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

    x_bar = left + 2.02                               # 横条从这里起
    per_unit = 0.16 / max(ex["terms"].max(), 0.14)    # 差 1 画这么多英寸：最长的一条画 0.16 英寸，差得都很小时不再放大
    for k, (name, value) in enumerate(zip(SEVEN, ex["terms"])):
        y = high - 0.50 - 0.125 * k
        ax.text(x_bar - 0.04, y, name, ha="right", va="center_baseline", fontsize=5.5, color=INK)
        ax.add_patch(plt.Rectangle((x_bar, y - 0.035), per_unit * value, 0.07, facecolor=SLOT, edgecolor="none", zorder=3))
        ax.text(x_bar + per_unit * value + 0.025, y, f"{value:.2f}", ha="left", va="center_baseline", fontsize=5.5, color=INK)
    ax.plot([x_bar, x_bar], [high - 0.50 + 0.06, high - 0.50 - 0.125 * 6 - 0.06], color=INK, lw=0.5)
    math(ax, (left + right) / 2, low + 0.16, r"$\delta_1+\delta_2+\ldots+\delta_7$", ha="center", va="center")


def move_panel(ax, left, right, ex):
    """c 图：真实的挪动、模型说的挪动、两者的差，从主要的团原来的位置画起（放大）。"""
    low, high = head(ax, left, right, ROW, ("move",), "c")
    points = np.array([[0.0, 0.0], ex["true_move"], ex["model_move"]]) * [1.0, -1.0]  # 相机画面里"横跨通道"朝下
    points *= min(0.072, 0.62 / np.ptp(points, axis=0).max())                          # 每微米画这么多英寸：最多 0.072，三角形太大时缩到装得下
    points += [(left + right) / 2, (low + 0.42 + high - 0.30) / 2] - (points.min(axis=0) + points.max(axis=0)) / 2
    start, true, said = points
    ax.plot(*np.array([said, true]).T, color=INK, lw=0.6, ls=(0, DASH), zorder=2)
    arrow(ax, start, true, colour=TRUTH, lw=1.0)
    arrow(ax, start, said, colour=SLOT, lw=1.0)
    ax.add_patch(Circle(start, 0.024, facecolor=MAIN, edgecolor="white", lw=0.4, zorder=5))
    unit = lambda v: v / np.hypot(*v)
    tips = (true + said) / 2
    beyond = unit(tips - start)                           # 从起点指向两个箭头尖的方向
    for spot, name, away in ((start, "$x_0$", -beyond), (true, "$x$", unit(true - said)), (said, r"$\hat{x}$", unit(said - true))):  # 三个点的名字写在三角形的外侧
        math(ax, *(spot + 0.085 * away), name, ha="center", va="center")
    along = unit(true - start)                            # 真实的挪动有多长：沿着绿箭头写在三角形的外侧
    out = np.array([-along[1], along[0]])
    out = out if out @ (true - said) > 0 else -out
    ax.text(*((start + true) / 2 + 0.065 * out), f"{np.hypot(*ex['true_move']):.1f} µm", ha="center", va="center", fontsize=5.5, color=INK, rotation_mode="anchor",
            rotation=(np.degrees(np.arctan2(along[1], along[0])) + 90.0) % 180.0 - 90.0)
    across = np.array([-(true - said)[1], (true - said)[0]])  # 位置差：虚线短，长度横着写在虚线正中的外侧
    across = unit(across if across @ beyond > 0 else -across)
    ax.text(*(tips + 0.05 * across), f"{ex['apart_um']:.1f} µm", ha="left" if across[0] > 0 else "right", va="center", fontsize=5.5, color=INK)
    math(ax, (left + right) / 2, low + 0.19, rf"$\frac{{|\hat{{x}}-x|}}{{|x-x_0|+{ex['move_floor_um']:g}\,\mathrm{{\mu m}}}}$", 9.5, ha="center", va="center")


def presence_panel(ax, left, right, ex):
    """d 图：四个格子"有没有团"的把握和标准答案。"""
    low, high = head(ax, left, right, ROW, ("pres",), "d")
    meters(ax, (left + right) / 2, high - 0.36, ex["sure"], SLOT, slot_mark, 0.19, targets=(np.arange(len(ex["sure"])) == ex["slot"]).astype(float))
    math(ax, (left + right) / 2, low + 0.16, r"$\mathrm{BCE}(\hat{o}_k,\,o_k)$", ha="center", va="center")


def mix_panel(ax, left, right, ex):
    """e 图：三个近邻"泡会不会混进来"的把握和标准答案。"""
    low, high = head(ax, left, right, ROW, ("mix",), "e")
    meters(ax, (left + right) / 2, high - 0.42, ex["mix"], TERMS["mix"][1], neighbour_mark, 0.21, targets=ex["mixed"])
    math(ax, (left + right) / 2, low + 0.16, r"$\mathrm{BCE}(p_j,\,y_j)$", ha="center", va="center")


def heads_panel(ax, left, right, ex, weight):
    """f 图：主要的团"还在不在画面里""这一步会不会失败"的把握和标准答案。weight：配置的 failure.size_weight
    （失败这一项按团的大小加的权重；没有就是 None，不写那几行字）。"""
    low, high = head(ax, left, right, ROW, ("view", "fail"), "f")
    middle = (left + right) / 2
    for top, name, sure, target in ((high - 0.42, "view", ex["view"], ex["view_true"]), (high - 0.84, "fail", ex["fail"], ex["fail_true"])):
        math(ax, left + 0.11, top - 0.13, rf"$p_{{\mathrm{{{name}}}}}$", 6, ha="center", va="center")
        meters(ax, middle + 0.10, top, [sure], TERMS[name][1], main_mark, 0.19, targets=[target])
    math(ax, middle, low + 0.42, r"$\mathrm{BCE}(p,\,y)$", ha="center", va="center")
    if weight:
        for k, line in enumerate(("fail: size-weighted mean,", f"weight 1 below {weight['below_um']:g} µm,", f"{weight['factor']:g} above {weight['above_um']:g} µm")):
            ax.text(middle, low + 0.27 - 0.085 * k, line, ha="center", va="center", fontsize=5, color=INK)


def small_curves(fig, x, y, records, name):
    """一个小网络几个种子的训练曲线，画在 (x, y) 起的一小块坐标系里：训练样本上（实线）和验证样本上（虚线）的误差，
    线 = 几个种子的平均，色带 = 最小到最大，黑点 = 每个种子留下的那一遍。records：每个种子的 TRAINING.json；name：TERMS 里的名字。"""
    axes, colour = place(fig, x, y, 0.70, 0.66), TERMS[name][1]
    epochs = np.arange(1, len(records[0]["history"]) + 1)
    ends = {}
    for part, line in (("train", "-"), ("validation", (0, (3.2, 1.6)))):
        values = np.array([[entry[part] for entry in record["history"]] for record in records])
        axes.fill_between(epochs, values.min(axis=0), values.max(axis=0), color=colour, alpha=0.25, lw=0)
        axes.plot(epochs, values.mean(axis=0), color=colour, lw=1.0, ls=line)
        ends[part] = values.mean(axis=0)[-1]
    for record in records:
        axes.plot(record["best_epoch"], record["best"]["validation"], "o", ms=2.4, mfc=INK, mec="white", mew=0.4, zorder=5)
    low, high = axes.get_ylim()
    axes.set_ylim(low, high + 0.12 * (high - low))
    for part, value in ends.items():
        axes.text(epochs[-1], value + 0.05 * (high - low), part, ha="right", va="bottom", fontsize=5, color=INK)
    axes.set_xlim(1, epochs[-1])
    axes.set_xticks([1, epochs[-1] // 2, epochs[-1]])
    axes.set_xlabel("Epoch", labelpad=1, fontsize=6)
    axes.set_ylabel(SYMBOL[name], labelpad=1, fontsize=6.5 + MATH_BIGGER)
    axes.tick_params(labelsize=5.5, pad=1.5)


def shape_panel(fig, ax, left, right, ex, records):
    """g 图：形状小网络这一步答的 5 个变化和真实的（各除以训练样本上的标准差），和这个小网络的训练曲线。"""
    low, high = head(ax, left, right, SHAPE_ROW, ("shape",), "g")
    zero, top = left + 1.42, high - 0.50
    per_unit = 0.60 / max(np.abs(ex["shape_said"]).max(), np.abs(ex["shape_target"]).max())   # 最长的一条画 0.60 英寸
    math(ax, zero, top + 0.11, r"$\Delta_m/\sigma_m$", 5.5, ha="center", va="bottom")
    math(ax, left + 2.27, top + 0.11, r"$|\hat{\Delta}_m-\Delta_m|/\sigma_m$", 5.5, ha="center", va="bottom")
    for m, (name, said, wanted) in enumerate(zip(CHANGES, ex["shape_said"], ex["shape_target"])):
        y = top - 0.155 * m
        math(ax, left + 0.70, y, name, 6, ha="right", va="center")
        for value, colour, shift in ((wanted, TRUTH, 0.027), (said, SLOT, -0.027)):
            ax.add_patch(plt.Rectangle((zero, y + shift - 0.022), per_unit * value, 0.044, facecolor=colour, edgecolor="none", zorder=3))
        ax.text(left + 2.27, y, f"{abs(said - wanted):.2f}", ha="center", va="center_baseline", fontsize=5.5, color=INK)
    ax.plot([zero, zero], [top + 0.08, top - 0.155 * 4 - 0.08], color=INK, lw=0.5, zorder=4)
    math(ax, left + 1.42, low + 0.17, r"$\frac{1}{5}\sum_{m}|\hat{\Delta}_m-\Delta_m|/\sigma_m$", 7.5, ha="center", va="center")
    small_curves(fig, right - 0.82, low + 0.36, records, "shape")


def level_panel(fig, ax, left, right, ex, records):
    """h 图：档次头给的各箱的概率和软标签，和档次头的训练曲线。"""
    low, high = head(ax, left, right, SHAPE_ROW, ("level",), "h")
    chart, edges = place(fig, left + 0.20, low + 0.52, 2.05, 0.60), ex["level_edges"]
    chart.bar((edges[:-1] + edges[1:]) / 2, ex["level_said"], width=np.diff(edges), color=SLOT, edgecolor="none")
    chart.stairs(ex["level_target"], edges, color=TRUTH, lw=1.0)
    for edge in ex["levels"]:
        for sign in (-1.0, 1.0):
            chart.axvline(sign * edge, color=EDGE_GREY, lw=0.5, ls=(0, DASH), zorder=0)
    chart.set_xlim(edges[0], edges[-1])
    chart.set_ylim(0.0, 1.12 * max(ex["level_said"].max(), ex["level_target"].max()))
    chart.set_xticks([sign * edge for edge in ex["levels"] for sign in (-1.0, 1.0)])
    chart.set_xticklabels([f"{sign * edge:+.1f}".replace("-", "−") for edge in ex["levels"] for sign in (-1.0, 1.0)], fontsize=5.5)
    chart.tick_params(axis="x", length=1.5, pad=1.0)
    chart.set_yticks([])
    chart.spines["left"].set_visible(False)
    said, wanted = edges[ex["level_said"].argmax()], edges[ex["level_target"].argmax()]   # 两个峰各在哪：名字写在峰的外侧
    side = 1.0 if said > wanted else -1.0
    chart.text(said + side * 0.09, 0.80 * ex["level_said"].max(), r"$\hat{p}_b$", ha="left" if side > 0 else "right", va="center", fontsize=6 + MATH_BIGGER, color=INK)
    chart.text(wanted - side * 0.09, 0.80 * ex["level_target"].max(), "$y_b$", ha="right" if side > 0 else "left", va="center", fontsize=6 + MATH_BIGGER, color=INK)
    math(ax, left + 2.28, low + 0.52, r"$\Delta a$", 6, ha="left", va="center")
    math(ax, left + 1.22, low + 0.17, r"$-\sum_{b}y_b\log\hat{p}_b$", 7.5, ha="center", va="center")
    small_curves(fig, right - 0.82, low + 0.36, records, "level")


def parts_of(entry, cfg):
    """TRAINING.json 里一遍的一份记录（训练样本上的或验证运行上的）→ 各项在总误差里占的数，顺序同 PARTS。
    挪动项没有单独记：总误差减去其余各项就是它（两步合在一起）。"""
    t = cfg["training"]
    second = t["later_step_weight"] if "later_step_weight" in t else t["second_step_weight"]
    both = lambda name, weight=1.0: weight * (entry[f"first_{name}"] + second * entry[f"second_{name}"])
    parts = dict(pair_1=entry["first_pairs"], pair_2=second * entry["second_pairs"], pres=both("presence"), mix=both("mix", cfg["mix_in"]["weight"]),
                 view=both("alive", cfg["alive"]["weight"]), fail=both("failure", cfg["failure"]["weight"]))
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


def chain(folder):
    """一个响应模型的各段训练：从它的文件夹起，顺着存的配置里的 training.start_from 往回找，返回 [(文件夹, TRAINING.json), …]，
    最早的一段在前。"""
    stages = []
    while folder:
        record = json.loads((Path(folder) / "TRAINING.json").read_text())
        stages.insert(0, (str(folder), record))
        start = record["config"]["training"].get("start_from")
        folder = HERE / start if start else None
    return stages


def kept_epoch(record):
    """一段训练留下的是第几遍：training.keep = "last" 时记在 kept_epoch 里，否则是验证误差最小的那一遍。"""
    return record.get("kept_epoch", record["best_epoch"])


def stage_words(record):
    """一段训练用几个词说明：训练的是哪些参数、留下的是哪一遍。"""
    t = record["config"]["training"]
    what = "from scratch" if not t.get("start_from") else ", ".join(BLOCKS.get(name, name) for name in t["only"]) + " only" if t.get("only") else "all weights continued"
    return what + (", last epoch kept" if t.get("keep") == "last" else ", best validation epoch kept")


def curves(fig, ax, stages):
    """i 图：响应模型各段训练里各项的大小（训练样本上），各段接在一条横轴上。stages：每一段里每个种子的 TRAINING.json。"""
    left, bottom, wide, tall = 0.52, 0.52, 2.80, 1.13
    axes = place(fig, left, bottom, wide, tall)
    total, start, lines = sum(len(stage[0]["history"]) for stage in stages), 0, []
    inch = lambda epoch: left + wide * (epoch - 1) / (total - 1)      # 横轴上第几遍在图上的位置（英寸）
    for number, stage in enumerate(stages, 1):
        cfg, count = stage[0]["config"], len(stage[0]["history"])
        epochs = start + np.arange(1, count + 1)
        train_parts = np.array([[parts_of(entry["train"], cfg) for entry in record["history"]] for record in stage])  # 种子 × 遍 × 项
        lines.append(train_parts)
        for k, name in enumerate(PARTS):
            colour = TERMS[LOOK[name][0]][1]
            axes.fill_between(epochs, train_parts[:, :, k].min(axis=0), train_parts[:, :, k].max(axis=0), color=colour, alpha=0.25, lw=0)
            axes.plot(epochs, train_parts[:, :, k].mean(axis=0), color=colour, lw=1.0, ls=LOOK[name][1])
        if cfg["training"].get("keep") != "last":       # 这一段按验证误差挑：挑模型用的数，和每个种子留下的那一遍
            select = np.array([[entry["validation"]["select"] for entry in record["history"]] for record in stage])
            axes.plot(epochs, select.mean(axis=0), color=INK, lw=0.8, ls=(0, (1.2, 1.2)))
            for record, line in zip(stage, select):
                axes.plot(start + record["best_epoch"], line[record["best_epoch"] - 1], "o", ms=2.6, mfc=INK, mec="white", mew=0.4, zorder=5)
            lines.append(select[:, :, None])
            axes.text(epochs[2 * count // 3], 1.25 * select.mean(axis=0)[2 * count // 3], "selection (validation)", ha="center", va="bottom", fontsize=5.5, color=INK)
        if start:
            axes.axvline(start + 0.5, color=EDGE_GREY, lw=0.5, zorder=0)
        ax.text(inch(start + (count + 1) / 2), bottom + tall + 0.03, str(number), ha="center", va="bottom", fontsize=6, fontweight="bold", color=INK)
        start += count
    low, high = 0.6 * min(part.min() for part in lines), 1.5 * max(part.max() for part in lines)
    axes.set_yscale("log")
    axes.set_ylim(low, high)
    axes.set_xlim(1, total)
    axes.set_xticks([1] + list(np.cumsum([len(stage[0]["history"]) for stage in stages])))
    axes.set_xlabel("Epoch (training stages in a row)", labelpad=1)
    axes.set_ylabel("Loss", labelpad=1)

    # 每条线的名字写在右边（色块），挤在一起的错开，用细线连到线的末端
    right = left + wide
    height = lambda value: bottom + tall * (np.log10(value) - np.log10(low)) / (np.log10(high) - np.log10(low))
    ends = np.array([height(train_parts[:, -1, k].mean()) for k in range(len(PARTS))])
    for name, end, spot in zip(PARTS, ends, spread(ends, CHIP[1] + 0.012)):
        term = LOOK[name][0]
        ax.plot([right + 0.02, right + 0.14], [end, spot], color=TERMS[term][1], lw=0.5, solid_capstyle="butt")
        chip(ax, right + 0.14 + CHIP[0] / 2, spot, term)
        if "_" in name:
            math(ax, right + 0.14 + CHIP[0] + 0.04, spot, rf"$\tau={name[-1]}$", 6, ha="left", va="center")

    # 图下面一行字：每一段训练的是什么、留下的是哪一遍（说法相同的几段写在一起）
    words, numbers = [], []
    for number, stage in enumerate(stages, 1):
        said = stage_words(stage[0])
        if words and words[-1] == said:
            numbers[-1].append(number)
        else:
            words.append(said)
            numbers.append([number])
    ax.text(0.10, 0.09, "Stages:  " + ";   ".join(", ".join(str(k) for k in which) + "  " + said for which, said in zip(numbers, words)), ha="left", va="center",
            fontsize=5.5, color=INK)


def composition(fig, ax, stage):
    """j 图：最后一段留下的那一遍里总误差由哪几项组成（上 = 验证运行，下 = 训练样本）。stage：这一段里每个种子的 TRAINING.json。"""
    cfg = stage[0]["config"]
    axes = place(fig, 5.10, 0.52, 1.72, 1.13)
    matplotlib.rcParams["hatch.linewidth"] = 0.5
    kept = {name: np.mean([parts_of(record["history"][kept_epoch(record) - 1][name], cfg) for record in stage], axis=0) for name in ("validation", "train")}
    for level, name in ((1.0, "validation"), (0.0, "train")):
        at = 0.0
        for part, value in zip(PARTS, kept[name]):
            tint, strong = TERMS[LOOK[part][0]]
            axes.barh(level, value, left=at, height=0.46, facecolor=tint, edgecolor=strong, lw=0.6, hatch=LOOK[part][2])
            if value / (1.16 * kept["validation"].sum()) * 1.72 > 0.19:       # 这一段横条比百分数的字宽才写
                axes.text(at + value / 2, level, f"{100 * value / kept[name].sum():.0f}%", ha="center", va="center", fontsize=5.5, color=INK,
                          bbox=dict(boxstyle="round,pad=0.08", facecolor=tint, edgecolor="none") if LOOK[part][2] else None)
            at += value
        axes.text(at + 0.02 * kept["validation"].sum(), level, f"{at:.2f}", ha="left", va="center", fontsize=6, color=INK)
        if name == "train":
            for k in (0, 1):
                math(axes, kept[name][:k].sum() + kept[name][k] / 2, level - 0.30, rf"$\tau={k + 1}$", 5.5, ha="center", va="top")
    axes.set_ylim(-0.62, 1.45)
    axes.set_yticks([0.0, 1.0], ["train", "validation"])
    axes.tick_params(axis="y", length=0)
    axes.spines["left"].set_visible(False)
    axes.set_xlim(0, 1.16 * kept["validation"].sum())
    axes.set_xlabel("Objective at the kept epoch (last stage)", labelpad=1)
    return kept


def figure(ex, stages, shape_records, level_records, out_dir):
    """整张图。返回 j 图上的数（composition 给的）。"""
    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH_IN)
    ax.set_ylim(0, HEIGHT_IN)
    ax.axis("off")
    key = [Line2D([], [], ls="none", marker="s", ms=4.2, mfc=colour, mec=colour, label=label) for label, colour in
           (("main cluster", MAIN), ("neighbour", NEIGHBOUR), ("actuation", KNOB))]
    key += [Line2D([], [], color=SLOT, lw=1.1, label="prediction"), Line2D([], [], color=TRUTH, lw=1.0, label="target")]
    ax.legend(handles=key, loc="center", bbox_to_anchor=(WIDTH_IN / 2, HEIGHT_IN - 0.10), bbox_transform=ax.transData, ncol=len(key), handletextpad=0.35, handlelength=1.2,
              columnspacing=1.5, borderaxespad=0.0, fontsize=6)
    pipeline(fig, ax, ex)
    pair_panel(fig, ax, PANELS[0], PANELS[1], ex)
    move_panel(ax, PANELS[2], PANELS[3], ex)
    presence_panel(ax, PANELS[4], PANELS[5], ex)
    mix_panel(ax, PANELS[6], PANELS[7], ex)
    heads_panel(ax, PANELS[8], PANELS[9], ex, stages[-1][0]["config"]["failure"].get("size_weight"))
    shape_panel(fig, ax, SHAPE_PANELS[0], SHAPE_PANELS[1], ex, shape_records)
    level_panel(fig, ax, SHAPE_PANELS[2], SHAPE_PANELS[3], ex, level_records)
    curves(fig, ax, stages)
    kept = composition(fig, ax, stages[-1])
    for name, x, y in (("a", 0.06, HEIGHT_IN - 0.28), ("i", 0.06, 1.86), ("j", 4.46, 1.86)):
        ax.text(x, y, name, fontsize=8, fontweight="bold", ha="left", va="center")
    style.save(fig, out_dir, "fig_training_objective")
    plt.close(fig)
    return kept


def main(site_json, data_dir, out_dir, unit_dir):
    style.use_arial()
    style.times_for_math()
    from . import model_example     # 要 PyTorch；见本文件开头
    site, out_dir, unit_dir = json.loads(Path(site_json).read_text()), Path(out_dir), Path(unit_dir)
    models, cfg, shape_cfg, loaded, n, candidates = model_example.prepare(data_dir, unit_dir)
    ex = model_example.training_terms(site, data_dir, loaded, models[0], cfg, shape_cfg, n, MARGIN_UM)
    seeds = sorted(unit_dir.glob("seed*"))
    chains = [chain(seed / "base") for seed in seeds]                         # 种子 × 段
    stages = [[one[k][1] for one in chains] for k in range(len(chains[0]))]   # 段 × 种子
    shape_records, level_records = ([json.loads((seed / name / "TRAINING.json").read_text()) for seed in seeds] for name in ("shape_net", "combined"))
    kept = figure(ex, stages, shape_records, level_records, out_dir)
    d, n2, last = ex["data"], ex["next_row"], stages[-1][0]["config"]
    shown = dict(
        unit_dir=str(unit_dir), seeds=len(seeds),
        weights=dict(later_step=last["training"]["later_step_weight"] if "later_step_weight" in last["training"] else last["training"]["second_step_weight"],
                     mix_in=last["mix_in"]["weight"], in_view=last["alive"]["weight"], failure=last["failure"]["weight"],
                     failure_size_weight=last["failure"].get("size_weight"),
                     seven_terms={name: last["difference"][key] for name, key in zip(SEVEN, SEVEN_KEYS)}, move_floor_um=last["loss"]["move_floor_um"]),
        stages=[dict(folders=[one[k][0] for one in chains], trained=stage_words(stage[0]), epochs=len(stage[0]["history"]),
                     learning_rate=stage[0]["config"]["training"]["learning_rate"], train_samples=stage[0]["samples"]["train"],
                     trained_parameters=stage[0].get("trained_parameters", stage[0]["parameters"]), kept_epochs=[kept_epoch(record) for record in stage])
                for k, stage in enumerate(stages)],
        example=dict(dataset_rows=[n, n2], candidates=candidates, seed=int(d["seed"][n]), steps=[int(d["step"][n]) + 1, int(d["step"][n2]) + 1],
                     tones_MHz=[float(d["tone_Hz"][n] / 1e6), float(d["tone_Hz"][n2] / 1e6)],
                     slot_confidence=[float(v) for v in ex["sure"]], matched_slot=ex["slot"] + 1, seven_terms={name: float(v) for name, v in zip(SEVEN, ex["terms"])},
                     true_move_um=float(np.hypot(*ex["true_move"])), model_move_um=float(np.hypot(*ex["model_move"])), position_error_um=ex["apart_um"],
                     mix_in_confidence=[float(v) for v in ex["mix"]], mixed_in_simulator=[bool(v) for v in ex["mixed"]],
                     in_view_confidence=ex["view"], in_view_simulator=bool(ex["view_true"]), failure_confidence=ex["fail"], failed_simulator=bool(ex["fail_true"]),
                     failure_weight=ex["fail_weight"],
                     shape_changes=dict(order=["ln_length", "ln_width", "along_loose", "across_loose", "ln_area"], shape_network=[float(v) for v in ex["shape_said"]],
                                        simulator=[float(v) for v in ex["shape_target"]], unit="each divided by its standard deviation over the training samples"),
                     aspect_change=dict(simulator=ex["true_aspect"], first_bin=float(ex["level_edges"][0]), bin_width=float(ex["level_edges"][1] - ex["level_edges"][0]),
                                        level_head=[float(v) for v in ex["level_said"]], soft_label=[float(v) for v in ex["level_target"]]),
                     terms=ex["values"]),
        kept_epoch_parts={name: dict(zip(PARTS, (float(v) for v in values)), objective=float(values.sum()), selection=float(values[:-1].sum()))
                          for name, values in kept.items()},
        shape_network=dict(kept_epochs=[record["best_epoch"] for record in shape_records], validation=[record["best"]["validation"] for record in shape_records],
                           train_samples=shape_records[0]["samples"]["train"]),
        level_head=dict(kept_epochs=[record["best_epoch"] for record in level_records], validation=[record["best"]["validation"] for record in level_records],
                        train_samples=level_records[0]["samples"]["train"]))
    (out_dir / "TRAINING_OBJECTIVE.json").write_text(json.dumps(shown, indent=1) + "\n")
    print("saved", out_dir / "TRAINING_OBJECTIVE.json")


if __name__ == "__main__":
    main(*sys.argv[1:5])
