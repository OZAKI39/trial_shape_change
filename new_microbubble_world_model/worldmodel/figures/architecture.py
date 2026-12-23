"""现在这个模型的架构图（三个种子合起来用的一套；每个种子 = 响应模型 + 形状小网络 + 档次头），论文里流程图的画法。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用带 PyTorch 的环境，见 README）：
    python -m worldmodel.figures.architecture SITE_JSON DATA_DIR UNIT_DIR OUT_DIR
UNIT_DIR：一套模型的文件夹（现在的默认是 models/20261222_unit_tolerance），里面 seed0、seed1、seed2 各有 combined
（形状小网络 + 档次头；BASE.json 指着同一个种子的 base = 响应模型）。DATA_DIR：一批带相机数据的样本（检验用的那一批）。
图上的把握、答的团、长宽比变化的分布，都是这几个种子在图上那条样本上现算一步得到的，不读 PREDICTIONS.npz。读模型、取样本、
算这一步都在 model_example.py 里（只在 main 里才读进来：别的画图程序在没有 PyTorch 的仿真器环境里读本文件的常量和小工具）。
写出 OUT_DIR/fig_model_architecture（PNG + PDF）和 MODEL_ARCHITECTURE.json（图上用的是哪条样本、哪些数）。

图上的画面、旋钮、把握、答的团都来自同一条测试样本，按规则取（规则见 model_example.py 的开头）。

    a  一个种子的模型从左到右（图上的数是种子 0 的）。
       下半边是响应模型，主线在最下面：这一步开始时的相机画面（蓝 = 主要的团 0，浅蓝 = 近邻 1–3）→ 每个团的一串数 →
       每个团的笔记 → 图网络（只有主要的团和每个近邻之间有连线，传 message_rounds 轮；框里四个点的方位是这条样本里真实的方位，
       远近压缩过）→ 格子读笔记（readout_layers 遍）→ 改动量加上主要的团原样 → 一步以后的画面（绿 = 仿真器，橙色椭圆 =
       模型答的格子）。主线上面：旋钮（这一步的整套旋钮进声场公式层，由公式算出每个团所在位置的声场数；"读旋钮"那一小块只读
       这一步和上一步的音调、时长、驱动强度，和通道壁修正的强弱）；一条连线上带的数用到的东西；三个出口和它们的把握
       （近邻会不会混进来：三条横条；主要的团一步以后还在不在画面里、这一步会不会失败：各一条，读的都是主要的团的笔记）；
       每个格子"有没有团"的把握（四条横条）。
       上面一条是形状这一支：形状小网络读主要的团的形状数、音调和驱动强度、通道壁修正的强弱、主要的团所在位置的声场数，
       答这一步形状的 5 个变化；加到现在的形状上（两个朝向数的变化顺着声场"松"的方向和垂直于它的方向给）；响应模型正好答了
       一个格子时，这个格子的形状换成它。档次头读小网络第二层的数，给出这一步长宽比变化的分布（图上是这条样本的，
       竖的灰虚线 = 五档的界线，绿线 = 仿真器里真实的变化）。
    b  三个种子各自在这条样本上答的：一步以后的画面放大（绿 = 仿真器，三个橙色椭圆 = 三个种子各自答的团），和三个种子
       "这一步会不会失败"的把握；控制器用的是三个种子的平均。没有引线
    c  图网络传一轮消息：a 里"Message passing"那个框的局部放大
    d  格子读一遍笔记：a 里"Attention block"那个框的局部放大
图例在最上面，a 在它下面；b、c、d 排在 a 的下面，白底，黑色实线的框。c、d 各有两条黑色虚线的引线，从 a 里那个框的两个下角连到
小图的框的两个上角，两头都接在框线上（见 zoom）；c 正对着 a 里它那个框的下面。
图上没画的：每个团的一串数进网络前减去多少、除以多少；"有没有上一步"的标记；笔记上加的"第几个团"的一串数（rank）；
格子读完笔记以后的 LayerNorm；一个格子的把握都没过半、而"还在不在"的出口过半时，把握最高的格子也算答案（net.answered）。
各部分的名字用 Arial，公式和变量用 Times New Roman；颜色取自用户给的参考配色（声场的金色同形状小网络的结构图，
出口的深蓝是和其余颜色分得最开的一个，色盲的两种看法下也是）。
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

from . import style
from .batch import draw_window

MARGIN_UM = 45.0    # 画面比装下这几个团的最小方框每边多留这么多微米
SEEDS_MARGIN_UM = 22.0  # b 图的画面比主要的团变成的那个团的长轴每边多留这么多微米
WIDTH_IN, HEIGHT_IN = 7.2, 6.52
LANE = 2.44         # a 图主线的高度（英寸）；主线在 a 图的最下面，挨着下面一排小图
ROW = (0.06, 1.51)  # 下面一排小图（b、c、d）的下边、上边
MAIN, NEIGHBOUR, KNOB, SLOT, MIX, TRUTH = "#4489CA", "#89AFD6", "#DB5F5F", "#F2AB7D", "#A38CC0", "#35A483"
FIELD, HEAD, SHAPE = "#E3B23C", "#3B4F7A", MIX  # 声场公式层给的数；三个出口；形状这一支（和形状小网络的结构图同色）
INK, PANEL, EDGE_GREY, NORM = "#2B2B2B", "#FDF4F1", "#9A9A9A", "#D6D6D6"
TINT = dict(plain="#FFFFFF", knob="#FBD5D4", graph="#CAE0EE", mix="#E3DBEC", slot="#F9D6AE")
DIAL_HAND = "#D55E00"  # style.dial_ring 画指针用的颜色；这张图上换成 KNOB
MATH_BIGGER = 1.0      # 公式和变量用 Times New Roman，同样的字号看着比 Arial 小，统一加大这么多磅
NODES = (MAIN, NEIGHBOUR, NEIGHBOUR, NEIGHBOUR)
ROUND, CORNER = 0.045, 0.07  # 圆角的大小（英寸）：a 图里的方框，下面一排小图的框
DASH = (2.2, 1.6)            # 虚线：实的一小段、空的一小段各有几个线宽那么长
FRAME = 0.7                  # 下面一排小图的框线和引线的粗细（磅）
MERGE = 2.5                  # 引线贴着圆角接进小图框线的最后一小段（画成实的）有几个线宽那么长


def mixed_colour(colour, amount):
    """colour 和白色按 amount 掺在一起（1 = 原色，0 = 白）。"""
    return tuple(1.0 - amount * (1.0 - np.array(to_rgb(colour))))


def box(ax, x, y, w, h, text="", fill="#FFFFFF", dashed=False, size=6.5, **text_options):
    """圆角方框，(x, y) 是中心。"""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={ROUND}", facecolor=fill, edgecolor=INK,
                                lw=0.6, ls=(0, DASH) if dashed else "-", zorder=3))
    if text:
        ax.text(x, y, text, ha="center", va="center", fontsize=size, color=INK, zorder=4, linespacing=1.05, **text_options)


def arrow(ax, *points, colour=INK, dashed=False, head=True, lw=0.7, both=False):
    """沿 points 的折线，末端带箭头（both 为真时两头都带）。"""
    points = np.array(points, float)
    if len(points) > 2:
        ax.plot(points[:-1, 0], points[:-1, 1], color=colour, lw=lw, ls=(0, DASH) if dashed else "-", solid_capstyle="butt",
                solid_joinstyle="miter", zorder=2)
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle=("<|-|>" if both else "-|>") if head else "-", mutation_scale=5.5, color=colour, lw=lw,
                                 ls=(0, DASH) if dashed else "-", shrinkA=0, shrinkB=0, zorder=2))


def squares(ax, x, y, colours, side=0.11, gap=0.022, fills=None):
    """一排小方块（每个 = 一串数），(x, y) 是整排的中心。fills 给了就用它填色（边仍用 colours）。返回每个方块中心的横坐标。"""
    count = len(colours)
    lefts = x - (count * side + (count - 1) * gap) / 2 + np.arange(count) * (side + gap)
    for n, (left, colour) in enumerate(zip(lefts, colours)):
        ax.add_patch(FancyBboxPatch((left, y - side / 2), side, side, boxstyle="round,pad=0,rounding_size=0.016", lw=0.7, edgecolor=colour,
                                    facecolor=colour if fills is None else fills[n], zorder=4))
    return lefts + side / 2


def plus(ax, x, y, radius=0.062):
    """相加的记号。"""
    ax.add_patch(Circle((x, y), radius, facecolor="white", edgecolor=INK, lw=0.6, zorder=4))
    ax.plot([x - 0.6 * radius, x + 0.6 * radius], [y, y], color=INK, lw=0.6, zorder=5)
    ax.plot([x, x], [y - 0.6 * radius, y + 0.6 * radius], color=INK, lw=0.6, zorder=5)


def badge(ax, x, y, text):
    """"重复几遍"的小牌子。"""
    ax.text(x, y, text, ha="center", va="center", fontsize=5.5, color="white", fontweight="bold", zorder=6,
            bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.6", facecolor=INK, edgecolor="none"))


def stage(ax, left, right, bottom, top, title):
    """a 图里一段的浅色底，上面写这一段的名字。"""
    ax.add_patch(FancyBboxPatch((left, bottom), right - left, top - bottom, boxstyle=f"round,pad=0,rounding_size={CORNER}", facecolor=PANEL, edgecolor="none",
                                zorder=0))
    ax.text((left + right) / 2, top + 0.045, title, ha="center", va="bottom", fontsize=7, fontweight="bold", color=INK)


def panel(ax, left, right, bottom, top, dashed=False):
    """下面一排的一张小图的框：白底，黑色框线。"""
    ax.add_patch(FancyBboxPatch((left, bottom), right - left, top - bottom, boxstyle=f"round,pad=0,rounding_size={CORNER}", facecolor="white", edgecolor=INK,
                                lw=FRAME, ls=(0, DASH) if dashed else "-", zorder=0))


def rounded_corner(x, y, size, inward):
    """圆角方框一个角上那段弯线上的一串点（和 FancyBboxPatch 画的是同一条线）。(x, y) 是不带圆角时的那个角，size 是圆角的大小，
    inward 的两个数各是 +1 或 -1，指向框里。"""
    t = np.linspace(0.0, 1.0, 2001)[:, None]
    return np.array([x, y]) + size * np.array(inward) * np.hstack([(1.0 - t) ** 2, t ** 2])


def zoom(ax, source, target):
    """"局部放大"的两条引线（黑色虚线）：从 a 里那个框的两个下角连到下面小图的框的两个上角。source = a 里那个框的（左, 右, 下），
    target = 小图的框的（左, 右, 上）。两个框都是圆角，引线的两头都落在框线上：a 里那个框这一头，引线正对着圆角出来（往回延长
    正好过圆角里面的 inside 那一点）；小图这一头，引线贴着圆角的弯线接进框线（从 inside 看下去，取弯线上最靠外的一点），
    贴上去的最后 MERGE 个线宽画成实的（这一小段和框线叠在一起，要是空着，引线看上去就差一点没接上）。
    其余部分是虚线，实的、空的一小段的长短略微伸缩，让两头都以实的一小段收尾。画在内容的下面。"""
    for side, near, far in ((1.0, source[0], target[0]), (-1.0, source[1], target[1])):  # 左边一条、右边一条；side 指向框里
        inside = np.array([near + side * ROUND, source[2] + ROUND])
        bend = rounded_corner(far, target[2], CORNER, (side, -1.0))
        end = bend[(side * (inside[0] - bend[:, 0]) / (inside[1] - bend[:, 1])).argmax()]
        bend, toward = rounded_corner(near, source[2], ROUND, (side, 1.0)), end - inside
        start = bend[np.abs((bend - inside) @ np.array([-toward[1], toward[0]])).argmin()]
        length, (on, off) = np.hypot(*(end - start)) * 72.0 / FRAME - MERGE, DASH  # 虚线那一段有几个线宽那么长（图上 1 个单位 = 1 英寸 = 72 磅）
        fit = length / (round((length - on) / (on + off)) * (on + off) + on)
        width, along = FRAME / 72.0, toward / np.hypot(*toward)
        merge = end - MERGE * width * along
        ax.plot(*np.array([start, merge]).T, color=INK, lw=FRAME, ls=(0, (on * fit, off * fit)), dash_capstyle="butt", zorder=1)
        ax.plot(*np.array([merge - on * fit * width * along, end]).T, color=INK, lw=FRAME, solid_capstyle="butt", zorder=1)  # 连虚线的最后一小段一起盖住，不留接缝


def halo(artist):
    """相机画面上的彩色线下面垫一圈白边：这套颜色偏浅，直接画在灰底上看不清。"""
    artist.set_path_effects([patheffects.Stroke(linewidth=artist.get_linewidth() + 1.0, foreground="white"), patheffects.Normal()])


def inset(fig, x, y, w, h):
    """图上的一小块坐标系，位置和大小以英寸计。"""
    return fig.add_axes([x / WIDTH_IN, y / HEIGHT_IN, w / WIDTH_IN, h / HEIGHT_IN])


def number_clumps(view, before):
    """相机画面上交给模型的几个团：描边下面垫白边，主要的团里面写 0，近邻的编号（1 起）写在各自描边的下面。"""
    lowest = np.full(len(before), -np.inf)  # 每个团的描边在画面上最靠下的地方；近邻的编号写在它下面（主要的团够大，写在里面）
    for line in view.lines:
        if line.get_color() in NODES:
            halo(line)
            along, across = line.get_data()
            k = np.hypot(before[:, 0] - np.mean(along), before[:, 1] - np.mean(across)).argmin()
            lowest[k] = max(lowest[k], np.max(across))
    view.text(*before[0, :2], "0", ha="center", va="center_baseline", fontsize=6, fontweight="bold", color="white")
    for k in range(1, len(before)):
        view.text(before[k, 0], lowest[k] + 5.0, str(k), ha="center", va="top", fontsize=6, fontweight="bold", color=INK)


def star(ax, x, y, before, reach=(0.28, 0.36)):
    """主要的团在中间、三个近邻在四周的小图：方位照这条样本，远近压缩到 reach 之间；四个点合起来的正中放在 (x, y)。"""
    offset = before[1:, :2] - before[0, :2]
    far = np.hypot(*offset.T)
    radius = reach[0] + (reach[1] - reach[0]) * (far - far.min()) / np.ptp(far)
    spots = np.vstack([[0.0, 0.0], (offset / far[:, None] * radius[:, None]) * [1.0, -1.0]])  # 相机画面里"横跨通道"朝下
    sizes = np.array([0.088, 0.062, 0.062, 0.062])
    spots += [x, y] - ((spots - sizes[:, None]).min(axis=0) + (spots + sizes[:, None]).max(axis=0)) / 2
    for spot in spots[1:]:
        toward = (spot - spots[0]) / np.hypot(*(spot - spots[0]))
        ax.add_patch(FancyArrowPatch(spots[0] + 0.10 * toward, spot - 0.072 * toward, arrowstyle="<|-|>", mutation_scale=4.0, color=INK, lw=0.6,
                                     shrinkA=0, shrinkB=0, zorder=4))
    for n, (spot, colour, size) in enumerate(zip(spots, NODES, sizes)):
        ax.add_patch(Circle(spot, size, facecolor=colour, edgecolor="white", lw=0.6, zorder=5))
        ax.text(*spot, str(n), ha="center", va="center_baseline", fontsize=6, fontweight="bold", color="white", zorder=6)


def link_glyph(ax, x, y, before, per_um=0.0062):
    """一条连线上带的数画成的小图：主要的团和最近的近邻（位置、大小照这条样本，每微米画 per_um 英寸），
    从主要的团的中心指到近邻中心的箭头，和各自的等效半径（面积相同的圆的半径）。两个圆合起来的正中放在 (x, y)。"""
    spots = (before[:2, :2] - before[0, :2]) * [per_um, -per_um]
    sizes = np.sqrt(before[:2, 2] / np.pi) * per_um
    spots += [x, y] - ((spots - sizes[:, None]).min(axis=0) + (spots + sizes[:, None]).max(axis=0)) / 2
    for spot, size, colour, tint in zip(spots, sizes, NODES, (0.22, 0.35)):
        ax.add_patch(Circle(spot, size, facecolor=mixed_colour(colour, tint), edgecolor=colour, lw=0.8, zorder=3))
    for spot, size, angle, name in ((spots[0], sizes[0], 150.0, "$R_0$"), (spots[1], sizes[1], 200.0, "$R_j$")):
        toward = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
        ax.plot(*np.array([spot, spot + size * toward]).T, color=INK, lw=0.5, zorder=4)
        ax.text(*(spot + (size + 0.035) * toward), name, ha="left" if toward[0] > 0 else "right", va="center", fontsize=6, zorder=5)
    ax.add_patch(FancyArrowPatch(spots[0], spots[1], arrowstyle="-|>", mutation_scale=5.5, color=INK, lw=0.7, shrinkA=0, shrinkB=0, zorder=5))
    ax.add_patch(Circle(spots[0], 0.014, color=INK, zorder=5))
    middle = spots.mean(axis=0)
    ax.text(middle[0] + 0.09, middle[1] - 0.09, "$x_j - x_0$", ha="left", va="top", fontsize=6, zorder=5)


def neighbour_mark(ax, x, y, row):
    """一组横条里一行开头的记号：第 row + 1 个近邻。"""
    ax.add_patch(Circle((x, y), 0.055, facecolor=NEIGHBOUR, edgecolor="none", zorder=4))
    ax.text(x, y, str(row + 1), ha="center", va="center_baseline", fontsize=5, fontweight="bold", color="white", zorder=5)


def slot_mark(ax, x, y, row):
    """一组横条里一行开头的记号：一个格子。"""
    squares(ax, x, y, [SLOT], side=0.085, fills=["white"])


def main_mark(ax, x, y, row):
    """一组横条里一行开头的记号：主要的团。"""
    ax.add_patch(Circle((x, y), 0.055, facecolor=MAIN, edgecolor="none", zorder=4))
    ax.text(x, y, "0", ha="center", va="center_baseline", fontsize=5, fontweight="bold", color="white", zorder=5)


def seed_mark(ax, x, y, row):
    """一组横条里一行开头的记号：第几个种子（0 起）。"""
    ax.text(x, y, str(row), ha="center", va="center_baseline", fontsize=6, fontweight="bold", color=INK, zorder=5)


def meters(ax, x, y, sure, colour, marks, pitch, targets=None):
    """一组横条（每条 = 一个把握，旁边写数），外面套一个框；(x, y) 是框上边的正中。marks(ax, x, y, row) 画每一行开头的记号。
    targets 给了（每条的标准答案，0 或 1）就在横条的那一头画一道绿色的短竖线。返回框的（左, 右, 下, 上）。"""
    left, right, bottom = x - 0.41, x + 0.41, y - 0.07 - pitch * len(sure)
    ax.add_patch(FancyBboxPatch((left, bottom), right - left, y - bottom, boxstyle=f"round,pad=0,rounding_size={ROUND}", facecolor="white", edgecolor=EDGE_GREY,
                                lw=0.5, zorder=3))
    for row, value in enumerate(sure):
        level = y - 0.035 - pitch * (row + 0.5)
        marks(ax, left + 0.10, level, row)
        for face, edge, order in (("white", "none", 4), ("none", EDGE_GREY, 6)):
            rim = ax.add_patch(FancyBboxPatch((left + 0.20, level - 0.04), 0.36, 0.08, boxstyle="round,pad=0,rounding_size=0.02", facecolor=face, edgecolor=edge,
                                              lw=0.4, zorder=order))
        ax.add_patch(Rectangle((left + 0.20, level - 0.04), 0.36 * value, 0.08, facecolor=colour, edgecolor="none", zorder=5)).set_clip_path(rim)
        ax.text(left + 0.60, level, f"{value:.2f}", ha="left", va="center_baseline", fontsize=5.5, color=INK, zorder=5)
        if targets is not None:
            ax.plot([left + 0.20 + 0.36 * targets[row]] * 2, [level - 0.07, level + 0.07], color=TRUTH, lw=1.4, solid_capstyle="butt", zorder=7)
    return left, right, bottom, y


def overview(fig, ax, example, network):
    """a 图的下半边：响应模型。example：这条样本的全部内容（model_example.answers 给的）。主线（画面 → 团的数 → 笔记 → 格子 → 画面）在最下面，
    旋钮、声场公式层、三个出口和各自的把握在它上面。返回几个位置：message = 传消息那个框的（左, 右, 下），attention = 格子读笔记
    那个框的（左, 右, 下），给"局部放大"的引线用；replace = "正好答了一个格子时换形状"那个框上边的正中，形状那一支的线接到这里。"""
    run, stem, discs, d, n = (example[key] for key in ("run", "stem", "discs", "data", "row"))
    before, after, step = d["before"][n], d["after"][n], int(d["step"][n])
    points = np.vstack([before[:, :2], after[d["after_mask"][n], :2]])
    centre, half = (points.min(axis=0) + points.max(axis=0)) / 2, np.ptp(points, axis=0).max() / 2 + MARGIN_UM
    crop, bottom, top, field, act = 0.94, 1.96, 4.78, 2.98, 3.86
    left = WIDTH_IN - 0.06 - crop
    head_tint = mixed_colour(HEAD, 0.2)

    # 输入：这一步开始时的画面（在主线上），上一步和这一步的旋钮（在它上面）
    view = inset(fig, 0.06, LANE - crop / 2, crop, crop)
    draw_window(view, run, step * run.frames_per_step, stem, {int(i): colour for i, colour in zip(d["before_id"][n], NODES)}, centre, half, note=" ",
                others=False)
    number_clumps(view, before)
    ax.text(0.06 + crop / 2, LANE - crop / 2 - 0.04, "$t$", ha="center", va="top", fontsize=7)
    ax.text(left + crop / 2, LANE - crop / 2 - 0.04, "$t+1$", ha="center", va="top", fontsize=7)
    for name, y, size, shrink in (("last_", act + 0.08, 0.34, None), ("", 3.32, 0.64, 1.5)):  # 这一步的大、在下，上一步的小、在上
        ring = inset(fig, 0.66 - size / 2, y - 1.5 * size / 2.6, size, size * 2.8 / 2.6)  # 圈的正中在 (0.66, y)
        style.dial_ring(ring, discs, d[f"{name}strength"][n] > 0, d[f"{name}strength"][n], d[f"{name}timing_rad"][n], d[f"{name}tone_Hz"][n],
                        d[f"{name}stem_peak_Pa"][n])
        for text in list(ring.texts):
            text.set_fontsize(text.get_fontsize() - shrink) if shrink else text.remove()
        for hand in ring.lines:
            if hand.get_color() == DIAL_HAND:
                hand.set_color(KNOB)
    ax.text(0.47, act + 0.08, "$a^{t-1}$", ha="right", va="center", fontsize=7)
    ax.text(0.33, 3.32, "$a^{t}$", ha="right", va="center", fontsize=7)

    # 编码：声场公式层读这一步的整套旋钮和每个团的位置、朝向；"读旋钮"只读两步的音调、时长、驱动强度，和通道壁修正的强弱
    stage(ax, 1.12, 2.78, bottom, top, "Encoder")
    arrow(ax, (0.06 + crop + 0.03, LANE), (1.38, LANE))
    squares(ax, 1.66, LANE, NODES)
    ax.text(1.66, LANE - 0.10, "$s_i^{t}$", ha="center", va="top", fontsize=7)
    arrow(ax, (1.94, LANE), (2.11, LANE))
    box(ax, 2.42, LANE, 0.62, 0.42, "Node\nMLP")
    arrow(ax, (1.66, LANE + 0.075), (1.66, field - 0.17))
    ax.text(1.71, 2.66, r"$x_i,\ q_i$", ha="left", va="center", fontsize=6.5)
    box(ax, 1.66, field, 0.66, 0.34, "Analytic\nfield layer", fill=mixed_colour(FIELD, 0.3))
    box(ax, 1.66, act, 0.66, 0.34, "Actuation\nencoder", fill=TINT["knob"])
    arrow(ax, (0.84, act + 0.08), (1.33, act + 0.08), colour=KNOB)                        # 上一步的旋钮：只进"读旋钮"
    ax.text(1.085, act + 0.11, r"$\nu,\ \tau,\ D$", ha="center", va="bottom", fontsize=6.5)
    arrow(ax, (0.98, 3.32), (1.22, 3.32), (1.22, field), (1.33, field), colour=KNOB)      # 这一步的旋钮：整套进声场公式层
    ax.text(1.27, 3.245, r"$\nu,\ A_n e^{i\varphi_n}$", ha="left", va="center", fontsize=6.5)
    arrow(ax, (1.22, 3.32), (1.22, act - 0.08), (1.33, act - 0.08), colour=KNOB)          # 也进"读旋钮"（音调、时长、驱动强度）
    ax.text(1.27, 3.55, r"$\nu,\ \tau,\ D=\log_{10}\Sigma_n A_n^{2}$", ha="left", va="center", fontsize=6.5)
    ax.add_patch(Circle((1.22, 3.32), 0.017, color=KNOB, zorder=5))
    squares(ax, 1.66, act + 0.42, [EDGE_GREY])                                            # 通道壁修正的强弱
    ax.text(1.75, act + 0.42, r"$\kappa$", ha="left", va="center", fontsize=6.5)
    arrow(ax, (1.66, act + 0.365), (1.66, act + 0.17))
    arrow(ax, (1.99, field), (2.31, field), (2.31, LANE + 0.21))
    ax.text(2.27, field - 0.04, "$f_i$", ha="right", va="top", fontsize=6.5)
    arrow(ax, (1.99, act), (2.54, act), (2.54, LANE + 0.21))
    ax.text(2.48, act + 0.03, "$u$", ha="right", va="bottom", fontsize=6.5)

    # 图网络和三个出口（近邻会不会混进来；主要的团还在不在画面里、这一步会不会失败：读主要的团的笔记）
    stage(ax, 2.86, 4.76, bottom, top, "Star-graph processor")
    arrow(ax, (2.73, LANE), (2.92, LANE))
    box(ax, 3.34, 2.505, 0.84, 0.89, fill=TINT["graph"])
    ax.text(3.34, 2.86, "Message passing", ha="center", va="center", fontsize=6.5)
    badge(ax, 3.74, 2.95, f"×{network['message_rounds']}")
    star(ax, 3.34, 2.42, before)
    link_glyph(ax, 3.34, 3.60, before)
    arrow(ax, (3.34, 3.25), (3.34, 2.95))
    ax.text(3.39, 3.11, "$r_{0j}$", ha="left", va="center", fontsize=6.5)
    arrow(ax, (3.76, LANE), (3.85, LANE))
    squares(ax, 4.12, LANE, NODES)
    ax.text(4.12, LANE - 0.10, "$h_i$", ha="center", va="top", fontsize=7)
    arrow(ax, (4.39, LANE), (4.488, LANE))
    plus(ax, 4.55, LANE)
    arrow(ax, (4.12, LANE + 0.075), (4.12, field - 0.17))
    box(ax, 4.12, field, 0.62, 0.34, "Mix-in\nhead", fill=head_tint)
    arrow(ax, (4.43, field), (4.55, field), (4.55, LANE + 0.062), colour=HEAD)
    ax.text(4.51, 2.71, "$z_j m$", ha="right", va="center", fontsize=6.5)
    arrow(ax, (4.12, field + 0.17), (4.12, 3.34), colour=HEAD)
    ax.text(4.17, 3.245, "$p_j$", ha="left", va="center", fontsize=6.5)
    meters(ax, 4.21, 3.92, example["mix_sure"], HEAD, neighbour_mark, 0.17)  # 三个近邻各自"会不会混进来"的把握
    ax.add_patch(Circle((4.70, LANE), 0.017, color=INK, zorder=5))
    arrow(ax, (4.70, LANE), (4.70, 4.54), (4.56, 4.54))                      # 主要的团的笔记：进两个出口
    arrow(ax, (4.70, 4.16), (4.56, 4.16))
    ax.add_patch(Circle((4.70, 4.16), 0.017, color=INK, zorder=5))
    ax.text(4.63, 4.57, r"$\tilde{h}_0$", ha="center", va="bottom", fontsize=6.5)
    for y, name, symbol, sure in ((4.54, "Failure\nhead", r"$p_{\mathrm{fail}}$", example["fail"][0]), (4.16, "In-view\nhead", r"$p_{\mathrm{view}}$", example["view"][0])):
        box(ax, 4.33, y, 0.46, 0.32, name, fill=head_tint)
        arrow(ax, (4.10, y), (3.80, y), colour=HEAD)
        ax.text(3.95, y + 0.03, symbol, ha="center", va="bottom", fontsize=6.5)
        meters(ax, 3.39, y + 0.12, [sure], HEAD, main_mark, 0.17)

    # 格子读笔记，作答
    stage(ax, 4.82, 6.10, bottom, top, "Slot decoder")
    arrow(ax, (4.612, LANE), (4.86, LANE))
    ax.text(4.78, LANE - 0.05, r"$\tilde{h}_i$", ha="center", va="top", fontsize=6.5)
    box(ax, 5.15, LANE, 0.58, 0.56, "Attention\nblock", fill=TINT["slot"])
    badge(ax, 5.44, LANE + 0.28, f"×{network['readout_layers']}")
    squares(ax, 5.12, 2.94, [SLOT] * example["slots"], side=0.095, gap=0.02, fills=["white"] * example["slots"])
    ax.text(5.38, 2.94, "$q_k$", ha="left", va="center", fontsize=6.5)
    arrow(ax, (5.12, 2.89), (5.12, LANE + 0.28))
    arrow(ax, (5.44, LANE), (5.51, LANE))
    box(ax, 5.66, LANE, 0.30, 0.30, "Linear", size=6)
    arrow(ax, (5.81, LANE), (5.908, LANE))
    plus(ax, 5.97, LANE)
    ax.text(5.89, LANE - 0.16, r"$\Delta s_k$", ha="center", va="top", fontsize=6.5)
    squares(ax, 5.97, 2.88, [MAIN])
    ax.text(5.89, 2.88, "$s_0^{t}$", ha="right", va="center", fontsize=6.5)
    arrow(ax, (5.97, 2.825), (5.97, LANE + 0.062))
    arrow(ax, (5.66, LANE + 0.15), (5.66, 3.30))
    ax.text(5.61, 3.15, r"$\hat{o}_k$", ha="right", va="center", fontsize=6.5)
    _, right, low, high = meters(ax, 5.60, 3.97, example["sure"], SLOT, slot_mark, 0.15)  # 四个格子各自"有没有团"的把握

    # 正好答了一个格子时，这个格子的形状换成形状那一支的；输出：一步以后的画面，模型答的团
    middle, level = left + crop / 2, (low + high) / 2
    box(ax, middle, level, 0.90, 0.30, "If one slot answers,\nreplace its shape", size=6)
    arrow(ax, (right, level), (middle - 0.45, level))
    arrow(ax, (middle, level - 0.15), (middle, LANE + crop / 2 + 0.03))
    ax.text(middle - 0.05, 3.21, r"$\hat{o}_k>0.5$", ha="right", va="center", fontsize=6.5)
    arrow(ax, (6.032, LANE), (left - 0.03, LANE))
    view = inset(fig, left, LANE - crop / 2, crop, crop)
    draw_window(view, run, (step + 1) * run.frames_per_step, stem, {int(i): TRUTH for i in d["after_id"][n][d["after_mask"][n]]}, centre, half, note=" ",
                others=False)
    for line in view.lines:
        if line.get_color() == TRUTH:
            halo(line)
    for answer in example["numbers"][example["present"]]:
        halo(view.add_patch(Ellipse(answer[:2], answer[3], answer[4], angle=answer[5], fill=False, edgecolor=SLOT, lw=1.1)))
    return dict(message=(2.92, 3.76, 2.06), attention=(4.86, 5.44, LANE - 0.28), replace=(middle, level + 0.15))


def shape_branch(fig, ax, example, replace):
    """a 图上面那一条：形状这一支（形状小网络、档次头、把变化加到现在的形状上）。replace：响应模型那边"换形状"的框上边的正中，
    这一支的输出接到那里。档次头给的分布画成一小张直方图（这条样本的；灰虚线 = 五档的界线，绿线 = 仿真器里真实的变化）。"""
    bottom, top, row, upper = 5.06, 6.12, 5.42, 5.88
    stage(ax, 0.06, WIDTH_IN - 0.06, bottom, top, "Shape branch")
    spots = squares(ax, 0.75, row, [MAIN, KNOB, EDGE_GREY, FIELD])        # 小网络的输入：主要的团的形状数、音调和驱动强度、通道壁、声场数
    for spot, name, above in zip(spots, ("$s_0^{t}$", r"$D,\ \nu$", r"$\kappa$", "$f_0$"), (True, False, True, False)):
        ax.text(spot, row + (0.085 if above else -0.085), name, ha="center", va="bottom" if above else "top", fontsize=6.5)
    arrow(ax, (1.03, row), (1.30, row))
    box(ax, 1.74, row, 0.88, 0.36, "Shape network", fill=TINT["mix"])
    arrow(ax, (2.18, row), (3.74, row))
    squares(ax, 3.83, row, [SHAPE])
    ax.text(3.83, row - 0.085, r"$\Delta\ln L,\ \Delta\ln W,\ \Delta\ln A,\ \Delta q_{\parallel},\ \Delta q_{\perp}$", ha="center", va="top", fontsize=6.5)
    arrow(ax, (3.92, row), (4.95, row))
    box(ax, 5.30, row, 0.70, 0.36, "Shape\nupdate")
    for x, colour, name in ((5.16, MAIN, "$s_0^{t}$"), (5.44, FIELD, "$n$")):  # 现在的形状；声场"松"的方向
        squares(ax, x, row + 0.38, [colour])
        ax.text(x, row + 0.465, name, ha="center", va="bottom", fontsize=6.5)
        arrow(ax, (x, row + 0.325), (x, row + 0.18))
    arrow(ax, (5.65, row), (replace[0], row), replace, colour=SHAPE)
    ax.text((5.65 + replace[0]) / 2, row + 0.04, r"$\ln L',\ \ln W',\ \ln A',\ q'$", ha="center", va="bottom", fontsize=6.5)

    # 档次头：读小网络第二层的数，给出这一步长宽比变化的分布
    arrow(ax, (1.74, row + 0.18), (1.74, upper - 0.13))
    ax.text(1.79, (row + 0.18 + upper - 0.13) / 2, "hidden layer", ha="left", va="center", fontsize=5.5)
    box(ax, 1.74, upper, 0.70, 0.26, "Level head", fill=TINT["mix"])
    arrow(ax, (2.09, upper), (2.50, upper), colour=SHAPE)
    ax.text(2.295, upper + 0.03, r"$P(\Delta a)$", ha="center", va="bottom", fontsize=6.5)
    chart = inset(fig, 2.62, upper - 0.12, 1.40, 0.30)
    edges = example["edges"]
    chart.bar((edges[:-1] + edges[1:]) / 2, example["bins"], width=np.diff(edges), color=SHAPE, edgecolor="none")
    for edge in example["levels"]:
        for sign in (-1.0, 1.0):
            chart.axvline(sign * edge, color=EDGE_GREY, lw=0.5, ls=(0, DASH))
    chart.axvline(example["true_aspect"], color=TRUTH, lw=1.0)
    chart.set_xlim(edges[0], edges[-1])
    chart.set_ylim(0.0, 1.15 * example["bins"].max())
    chart.set_xticks([sign * edge for edge in example["levels"] for sign in (-1.0, 1.0)])
    chart.set_xticklabels([f"{sign * edge:+.1f}".replace("-", "−") for edge in example["levels"] for sign in (-1.0, 1.0)], fontsize=5)
    chart.tick_params(axis="x", length=1.5, pad=1.0)
    chart.set_yticks([])
    chart.spines["left"].set_visible(False)
    chart.patch.set_alpha(0.0)
    ax.text(4.06, upper - 0.12, r"$\Delta a$", ha="left", va="center", fontsize=6.5)
    ax.text(4.06, upper + 0.10, r"$a=\ln(L/W)$", ha="left", va="center", fontsize=6.5)


def seeds_panel(fig, ax, left, right, bottom, top, example):
    """b 图：三个种子各自在这条样本上答的。左：一步以后的画面放大到主要的团变成的那个团（绿 = 仿真器，橙色椭圆 = 每个种子答的团）；
    右：每个种子"这一步会不会失败"的把握（一个种子一条横条）和它们的平均。"""
    panel(ax, left, right, bottom, top)
    run, stem, d, n = (example[key] for key in ("run", "stem", "data", "row"))
    grown, side = d["after"][n, 0], top - bottom - 0.42                   # 主要的团变成的最大的那个团；画面的边长（英寸）
    view = inset(fig, left + 0.08, bottom + 0.08, side, side)
    draw_window(view, run, (int(d["step"][n]) + 1) * run.frames_per_step, stem, {int(i): TRUTH for i in d["after_id"][n][d["after_mask"][n]]}, grown[:2],
                grown[3] / 2 + SEEDS_MARGIN_UM, note=" ", others=False)
    for line in view.lines:
        if line.get_color() == TRUTH:
            halo(line)
    for numbers in example["seed_numbers"]:
        for answer in numbers:
            halo(view.add_patch(Ellipse(answer[:2], answer[3], answer[4], angle=answer[5], fill=False, edgecolor=SLOT, lw=0.9)))
    x = (left + 0.08 + side + right) / 2                                  # 右半边的正中
    ax.text(x, bottom + side + 0.03, r"$p_{\mathrm{fail}}$", ha="center", va="bottom", fontsize=6.5)
    ax.text(x - 0.31, bottom + side - 0.06, "seed", ha="center", va="bottom", fontsize=5.5)
    meters(ax, x, bottom + side - 0.07, example["fail"], HEAD, seed_mark, 0.17)
    ax.text(x, bottom + 0.27, f"mean {np.mean(example['fail']):.3f}", ha="center", va="center", fontsize=6)
    ax.text(x, bottom + 0.13, "the controller uses the mean", ha="center", va="center", fontsize=5.5)


def message_layer(ax, left, right, bottom, top):
    """c 图：图网络传一轮消息。"""
    panel(ax, left, right, bottom, top)
    y, x = bottom + 0.65, left
    for label, colour, height in (("$h_i$", MAIN, y + 0.30), ("$h_j$", NEIGHBOUR, y), ("$r_{ij}$", EDGE_GREY, y - 0.30)):
        squares(ax, x + 0.36, height, [colour])
        ax.text(x + 0.27, height, label, ha="right", va="center", fontsize=6.5)
    arrow(ax, (x + 0.43, y), (x + 0.66, y))
    arrow(ax, (x + 0.43, y + 0.30), (x + 0.53, y + 0.30), (x + 0.53, y + 0.08), (x + 0.66, y + 0.08), head=False)
    arrow(ax, (x + 0.43, y - 0.30), (x + 0.53, y - 0.30), (x + 0.53, y - 0.08), (x + 0.66, y - 0.08), head=False)
    box(ax, x + 0.84, y, 0.36, 0.32, "MLP", fill=TINT["graph"])
    arrow(ax, (x + 1.02, y), (x + 1.11, y))
    ax.add_patch(Circle((x + 1.19, y), 0.08, facecolor="white", edgecolor=INK, lw=0.6, zorder=4))
    ax.text(x + 1.19, y, r"$\Sigma$", ha="center", va="center_baseline", fontsize=7, zorder=5)
    ax.text(x + 1.19, y - 0.11, "$j$", ha="center", va="top", fontsize=6)
    arrow(ax, (x + 1.27, y), (x + 1.36, y))
    box(ax, x + 1.54, y, 0.36, 0.32, "MLP", fill=TINT["graph"])
    arrow(ax, (x + 0.53, y + 0.30), (x + 0.53, y + 0.46), (x + 1.86, y + 0.46), (x + 1.86, y + 0.062))  # 自己原来的笔记：进第二个小网络，也加回去
    arrow(ax, (x + 1.45, y + 0.46), (x + 1.45, y + 0.16))
    ax.add_patch(Circle((x + 1.45, y + 0.46), 0.017, color=INK, zorder=5))
    arrow(ax, (x + 1.72, y), (x + 1.798, y), head=False)
    plus(ax, x + 1.86, y)
    arrow(ax, (x + 1.922, y), (x + 2.04, y))
    ax.text(x + 1.99, y - 0.06, "$h_i'$", ha="center", va="top", fontsize=6.5)


def decoder_layer(ax, left, right, bottom, top, slots):
    """d 图：格子读一遍笔记。每一小块前面的灰条是 LayerNorm。"""
    panel(ax, left, right, bottom, top)
    y, x = bottom + 0.77, left
    small = dict(side=0.075, gap=0.016)
    squares(ax, x + 0.25, y, [SLOT] * slots, fills=["white"] * slots, **small)
    ax.text(x + 0.25, y + 0.07, "$q_k$", ha="center", va="bottom", fontsize=6.5)
    at = x + 0.44
    for name, width in (("Self-\nattention", 0.40), ("Cross-\nattention", 0.40), ("MLP", 0.28)):
        arrow(ax, (at, y), (at + 0.13, y))
        box(ax, at + 0.165, y, 0.07, 0.34, fill=NORM)
        box(ax, at + 0.20 + width / 2, y, width, 0.34, name, fill=TINT["slot"], size=6)
        add = at + 0.20 + width + 0.08
        arrow(ax, (at + 0.045, y), (at + 0.045, y + 0.27), (add, y + 0.27), (add, y + 0.062))  # 绕过这一小块、再加回去的那条线
        ax.add_patch(Circle((at + 0.045, y), 0.017, color=INK, zorder=5))
        arrow(ax, (at + 0.20 + width, y), (add - 0.062, y), head=False)
        plus(ax, add, y)
        if name.startswith("Cross"):
            middle = at + 0.20 + width / 2
            squares(ax, middle, y - 0.48, NODES, **small)
            arrow(ax, (middle, y - 0.435), (middle, y - 0.17))
            ax.text(middle + 0.21, y - 0.48, r"$\tilde{h}_i$", ha="left", va="center", fontsize=6.5)
        at = add + 0.062
    arrow(ax, (at, y), (at + 0.11, y))
    ax.text(at + 0.06, y - 0.06, "$q_k'$", ha="center", va="top", fontsize=6.5)
    box(ax, left + 0.12, bottom + 0.14, 0.07, 0.12, fill=NORM)
    ax.text(left + 0.19, bottom + 0.14, "LayerNorm", ha="left", va="center", fontsize=6)


def figure(example, network, out_dir):
    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH_IN)
    ax.set_ylim(0, HEIGHT_IN)
    ax.axis("off")
    boxes = overview(fig, ax, example, network)
    shape_branch(fig, ax, example, boxes["replace"])
    key = [Line2D([], [], ls="none", marker="s", ms=4.2, mfc=colour, mec=colour, label=label) for label, colour in
           (("main cluster", MAIN), ("neighbour", NEIGHBOUR), ("actuation", KNOB), ("analytic field", FIELD), ("head", HEAD), ("slot", SLOT),
            ("shape branch", SHAPE))]
    key += [Line2D([], [], color=SLOT, lw=1.1, label="prediction"), Line2D([], [], color=TRUTH, lw=1.0, label="simulator")]
    ax.legend(handles=key, loc="center", bbox_to_anchor=(WIDTH_IN / 2, HEIGHT_IN - 0.10), bbox_transform=ax.transData, ncol=len(key), handletextpad=0.35, handlelength=1.2,
              columnspacing=1.5, borderaxespad=0.0, fontsize=6)
    # 下面一排：b 是三个种子（没有引线）；c、d 各是 a 里一个框的"局部放大"，c 正对着它那个框的下面
    low, high = ROW
    lefts = (0.04, 2.29, 4.45)
    seeds_panel(fig, ax, lefts[0], 2.23, low, high, example)
    message_layer(ax, lefts[1], 4.39, low, high)
    decoder_layer(ax, lefts[2], WIDTH_IN - 0.04, low, high, example["slots"])
    zoom(ax, boxes["message"], (lefts[1], 4.39, high))
    zoom(ax, boxes["attention"], (lefts[2], WIDTH_IN - 0.04, high))
    for name, title, left in zip("bcd", ("Three seeds", "Message-passing layer", "Attention block"), lefts):
        ax.text(left + 0.07, high - 0.14, name, fontsize=8, fontweight="bold", ha="left", va="center")
        ax.text(left + 0.25, high - 0.14, title, fontsize=7, fontweight="bold", ha="left", va="center")
    ax.text(0.06, HEIGHT_IN - 0.31, "a", fontsize=8, fontweight="bold", ha="left", va="center")
    for text in ax.texts:
        if text.get_text().startswith("$"):
            text.set_fontsize(text.get_fontsize() + MATH_BIGGER)
    style.save(fig, out_dir, "fig_model_architecture")
    plt.close(fig)


def main(site_json, data_dir, unit_dir, out_dir):
    style.use_arial()
    style.times_for_math()
    from . import model_example     # 要 PyTorch；见本文件开头
    site, out_dir = json.loads(Path(site_json).read_text()), Path(out_dir)
    models, cfg, _, loaded, n, candidates = model_example.prepare(data_dir, unit_dir)
    example = model_example.answers(site, data_dir, loaded, models, cfg, n)
    figure(example, cfg["network"], out_dir)
    raw = loaded["data"]
    shown = dict(unit_dir=str(unit_dir), seeds=len(models), parameters=model_example.parameters(models[0]),
                 network={key: value for key, value in cfg["network"].items() if key != "use"},
                 example=dict(dataset_row=n, seed=int(raw["seed"][n]), step=int(raw["step"][n]) + 1, candidates=candidates, tone_MHz=float(raw["tone_Hz"][n] / 1e6),
                              last_tone_MHz=float(raw["last_tone_Hz"][n] / 1e6), stem_peak_kPa=float(raw["stem_peak_Pa"][n] / 1e3),
                              wall_strength=float(raw["wall_strength"][n]), trap_held_steps=int(loaded["x"]["held_steps"][n]),
                              neighbour_gap_um=[float(v) for v in raw["before_gap_um"][n, 1:]],
                              main_cluster_area_um2=float(raw["before"][n, 0, 2]), simulator_area_um2=float(raw["after"][n, 0, 2]),
                              mixed_in_simulator=[bool(v) for v in loaded["x"]["mixed_true"][n]]),
                 seed_0=dict(mix_in_confidence=[float(v) for v in example["mix_sure"]], slot_confidence=[float(v) for v in example["sure"]],
                             answered_area_um2=[float(v) for v in example["numbers"][example["present"]][:, 2]],
                             aspect_change_shape_network=example["said_aspect"], aspect_change_simulator=example["true_aspect"],
                             aspect_change_probability=dict(first=float(example["edges"][0]), width=float(example["edges"][1] - example["edges"][0]),
                                                            bins=[float(v) for v in example["bins"]])),
                 each_seed=dict(failure_confidence=example["fail"], in_view_confidence=example["view"],
                                answered_area_um2=[[float(v) for v in numbers[:, 2]] for numbers in example["seed_numbers"]]),
                 mean_failure_confidence=float(np.mean(example["fail"])))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "MODEL_ARCHITECTURE.json").write_text(json.dumps(shown, indent=1) + "\n")
    print("saved", out_dir / "MODEL_ARCHITECTURE.json")


if __name__ == "__main__":
    main(*sys.argv[1:5])
