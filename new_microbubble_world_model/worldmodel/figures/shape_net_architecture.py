"""形状小网络（第 43 节）和组合模型的结构图，论文里流程图的画法；方框、箭头、配色和 architecture.py 的响应模型结构图是同一套。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境；不需要 PyTorch）：
    python -m worldmodel.figures.shape_net_architecture MODEL_DIR OUT_DIR
MODEL_DIR：一个组合模型的文件夹（worldmodel.model.shape_net 写的，里面有 TRAINING.json 和 BASE.json）。图上的数（输入、输出各是哪几个、
每层多宽、参数个数、训练和验证样本数、训练的遍数）从它的 TRAINING.json 读；配的大模型（模型 B）的参数个数从 BASE.json 指的文件夹的
TRAINING.json 读。写出 OUT_DIR/fig_shape_net_architecture（a–d 四张小图，PNG + PDF）、OUT_DIR/fig_shape_net_overview（a 单独一张、
排得窄一些，PNG + PDF）和 SHAPE_NET_ARCHITECTURE.json（图上用到的数）。

图上不写"模型 B"这种只在本工程里有意义的叫法：模型 B 写作 response model（响应模型；它拿到的声场是解析公式算的），
声场公式层写作 analytic field layer（和 fig_field_seeds 里 "Analytic field only" 的叫法一致）。
    a  组合模型走一步。上面一道是响应模型（不再训练）：解析声场层（没有要训练的数）用这一步的旋钮 a^t（音调、时长、16 片各自的
       强弱和先后）算出每个团所在位置的声场 f_i。响应模型拿到 4 个团的数 s_i^t（9 个数，连同这个团上一步挪了多少）和 f_i；从旋钮里
       只读上一步、这一步各自的频率 ν、时长 τ、驱动强度 D（16 片各自的强弱和先后只经过解析声场层进来），连同通道壁修正的强弱 κ；
       答出 4 个格子（ŝ_k 和"有没有团"的把握 ô_k）。下面一道是
       形状小网络：主要的团的数 s_0^t、它所在位置的声场 f_0、驱动强度 D、频率 ν、κ → 5 个变化 Δ → 加到主要的团现在的形状上
       （要用声场"松"的方向 n）。响应模型正好答了一个格子时，这个格子的 5 个形状数换成小网络的结果（答案里第一个格子：橙 = 响应模型
       答的，紫 = 换上的形状），其余照响应模型。连着往后推时这一步的答案就是下一步的输入
    b  形状小网络：15 个输入按来源分四组（每个小方块 = 一个数）→ 减均值、除以标准差 → 两层（Linear + GELU，各 width 个单元）
       → Linear 出 5 个数 → 乘输出的标准差 σ → 5 个变化
    c  5 个变化怎样加到现在的形状上（shape_net.apply）：左边是示意（蓝 = 现在的团，紫 = 加上变化以后，金色的线 = 声场"松"的方向 n），
       右边是算法（L、W、A = 长、宽、面积，q = 团的朝向两个数；q 和 n 都是两倍角的记法，轴转 θ、向量转 2θ，
       所以 n⊥ = 这个记法里 n 转 90°，指的是和"松"的方向成 45° 的轴）
    d  训练（虚线框 = 只在训练时用）：输入 → 小网络 → 答的变化 Δ̂，和仿真器给的真实变化 Δ* 比；误差 = 每个数的差除以它在训练样本上的
       标准差 σ，取绝对值，5 个数平均
符号避开重名：长度 L、宽度 W、面积 A 用在 c 里，所以驱动强度写 D，通道壁修正写 κ，误差写成 Loss。
各部分的名字用 Arial，公式和变量用 Times New Roman（同样的字号加大 MATH_BIGGER 磅）；图上的字最小 7 磅。
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch, Rectangle

from . import style
from .architecture import (DASH, EDGE_GREY, INK, KNOB, MAIN, MATH_BIGGER, MIX, NODES, NORM, SLOT, TINT, TRUTH, arrow, box, mixed_colour, panel,
                           squares)

HERE = Path(__file__).resolve().parents[2]
WIDTH_IN, HEIGHT_IN = 7.2, 5.0              # 四张小图的那一张
NARROW_IN, NARROW_HEIGHT_IN = 4.70, 2.42    # a 单独的那一张
SIZE = 7                        # 图上的字都用这个字号（磅）；公式和变量另加 MATH_BIGGER
FIELD, SHAPE, WALL = "#E3B23C", MIX, EDGE_GREY   # 解析声场层算的数、形状小网络、通道壁修正的颜色
FROZEN = "#F1F1F1"              # 响应模型（组合模型里不再训练）的底色
# a 的两种排法（英寸）：四张小图的那一张里横跨整页（WIDE），单独的那一张窄一些（NARROW）。
#   yc、yt、ys：旋钮那一排、上面一道（响应模型）、下面一道（形状小网络）的高度；inputs：左边一列（4 个团、旋钮）的正中；loop：最左边那条线；
#   field：解析声场层的（中心, 宽, 高, 字）；drops：从它底下出来的两条线（f_0、n）的横坐标；bend：n 那条线横着走的高度；
#   model：响应模型的（左, 右, 下, 上），parts：里面画不画三小块；into：旋钮进响应模型的那条线的横坐标；slots：格子的正中；
#   net：形状小网络的（左, 右）；cells：5 个变化的正中；update：更新形状那一块的（左, 右）；replace：换形状那一块的（左, 右）；
#   output：答案画在换形状那一块的右边（right）还是下面（below）；named：更新形状那一块的出口上写不写 4 样形状数的名字
WIDE = dict(yc=4.52, yt=4.03, ys=3.40, inputs=0.52, loop=0.13, field=(1.38, 0.78, 0.40, "Analytic field\nlayer"), drops=(1.25, 1.60), bend=3.74,
            model=(2.14, 4.46, 3.84, 4.38), parts=True, into=2.42, slots=4.88, net=(2.14, 2.92), cells=3.265, update=(3.62, 4.14), replace=(5.28, 6.14),
            output="right", named=True)
NARROW = dict(yc=1.83, yt=1.35, ys=0.70, inputs=0.40, loop=0.06, field=(1.12, 0.64, 0.42, "Analytic\nfield layer"), drops=(0.95, 1.29), bend=1.035,
              model=(1.80, 2.98, 1.12, 1.58), parts=False, into=2.08, slots=3.36, net=(1.80, 2.46), cells=2.76, update=(3.06, 3.54), replace=(3.72, 4.50),
              output="below", named=False)
# 小网络的 15 个输入（shape_net.INPUTS 的名字）→（哪一组, 图上这一行写什么）；挨着的、写法相同的几个输入画在同一行，每个输入一个小方块
ROWS = dict(relative_pressure=("field", "Relative pressure"), slope_along=("field", "Slope"), slope_across=("field", "Slope"),
            mean_curvature=("field", "Mean curvature"), curvature_lean_1=("field", "Curvature anisotropy"),
            curvature_lean_2=("field", "Curvature anisotropy"), heading_along_loose=("field", "Orientation along, across $n$"),
            heading_across_loose=("field", "Orientation along, across $n$"), drive_level=("drive", "Drive level $D$"),
            tone_MHz=("drive", r"Frequency $\nu$"), ln_area=("shape", r"Log area $\ln A$"), flatness=("shape", "Flatness $|q|$"), waist=("shape", "Waist"),
            solidity=("shape", "Solidity"), wall=("wall", r"Correction strength $\kappa$"))
GROUPS = dict(field=("Local field at\nthe main cluster", FIELD), drive=("Drive", KNOB), shape=("Shape of the\nmain cluster", MAIN),
              wall=("Channel wall", WALL))
# 小网络的 5 个输出（shape_net.OUTPUTS 的名字）→（符号, 说明）
CHANGES = dict(ln_length=(r"$\Delta\ln L$", "length"), ln_width=(r"$\Delta\ln W$", "width"),
               heading_along_loose=(r"$\Delta q_\parallel$", "orientation along $n$"),
               heading_across_loose=(r"$\Delta q_\perp$", "orientation across $n$"), ln_area=(r"$\Delta\ln A$", "area"))
KEY = (("main cluster", MAIN, MAIN), ("neighbour", NODES[1], NODES[1]), ("actuation", KNOB, KNOB), ("analytic field", FIELD, FIELD),
       ("shape network", SHAPE, SHAPE), ("slot", "white", SLOT))   # 图例里的小方块：（字, 填充, 边）


def note(ax, x, y, text, **options):
    """图上的一小段字（默认 SIZE 磅、INK 色）。"""
    ax.text(x, y, text, **dict(dict(fontsize=SIZE, color=INK), **options))


def junction(ax, x, y):
    """一条线分成两条的地方画的小圆点。"""
    ax.add_patch(Ellipse((x, y), 0.034, 0.034, color=INK, zorder=5))


def slab(ax, x, y, w, h, text, fill):
    """竖着的一层（字转 90°），(x, y) 是中心。"""
    box(ax, x, y, w, h, fill=fill)
    note(ax, x, y, text, rotation=90, ha="center", va="center", zorder=4)


def split_square(ax, x, y, side=0.11):
    """组合模型答的那个格子：左半橙（响应模型答的位置等），右半紫（换上的形状），(x, y) 是中心。"""
    for left, colour in ((x - side / 2, SLOT), (x, SHAPE)):
        ax.add_patch(Rectangle((left, y - side / 2), side / 2, side, facecolor=colour, edgecolor="none", zorder=4))
    ax.add_patch(Rectangle((x - side / 2, y - side / 2), side, side, facecolor="none", edgecolor=SLOT, lw=0.7, zorder=5))


def overview(ax, base_parameters, at):
    """a 图：组合模型走一步。上面一道是响应模型，下面一道是形状小网络，右边按"正好答了一个格子"换形状。at = WIDE 或 NARROW。"""
    yc, yt, ys = at["yc"], at["yt"], at["ys"]
    # 输入：4 个团（主要的团 + 3 个近邻），上一步、这一步的旋钮和通道壁修正的强弱
    centres = squares(ax, at["inputs"], yt, NODES)
    note(ax, at["inputs"], yt - 0.075, "$s_i^t$", ha="center", va="top")
    knobs = squares(ax, at["inputs"], yc, [KNOB, KNOB, WALL])
    note(ax, at["inputs"], yc + 0.075, r"$a^{t-1},\ a^t,\ \kappa$", ha="center", va="bottom")

    # 解析声场层：每个团的位置上的声场（f_i），主要的团的（f_0），声场"松"的方向（n）
    x, w, h, name = at["field"]
    box(ax, x, yt, w, h, name, fill=mixed_colour(FIELD, 0.3), size=SIZE)
    arrow(ax, (centres[-1] + 0.082, yt), (x - w / 2, yt))
    arrow(ax, (knobs[-1] + 0.075, yc), (at["into"], yc), (at["into"], at["model"][3]))   # 旋钮里的几样和 κ 进响应模型
    junction(ax, x, yc)
    arrow(ax, (x, yc), (x, yt + h / 2))                                                  # 这一步的旋钮（全部 50 个数）进解析声场层
    note(ax, x + 0.04, (yc + yt + h / 2) / 2, "$a^t$", ha="left", va="center")
    # 响应模型从旋钮里只读两步各自的频率、时长、驱动强度（16 片各自的强弱和先后只经过解析声场层），连同 κ
    note(ax, (x + at["into"]) / 2, yc + 0.03, r"$\nu,\ \tau,\ D\ (t-1,\ t),\ \kappa$", ha="center", va="bottom")

    # 响应模型（不再训练）
    left, right, low, high = at["model"]
    box(ax, (left + right) / 2, (low + high) / 2, right - left, high - low, fill=FROZEN)
    arrow(ax, (x + w / 2, yt), (left, yt))
    note(ax, (x + w / 2 + left) / 2, yt + 0.03, r"$s_i^t,\ f_i$", ha="center", va="bottom")
    if at["parts"]:
        note(ax, (left + right) / 2, high - 0.115, f"Response model (frozen, {base_parameters:,} parameters)", ha="center", va="center")
        start = left + 0.06
        for k, (name, width) in enumerate((("Encoder", 0.54), ("Star graph", 0.66), ("Slot decoder", 0.76))):
            if k:
                arrow(ax, (start, yt), (start + 0.12, yt))
                start += 0.12
            box(ax, start + width / 2, yt, width, 0.24, name, size=SIZE)
            start += width
    else:
        note(ax, (left + right) / 2, (low + high) / 2, f"Response model\n(frozen)\n{base_parameters:,} parameters", ha="center", va="center",
             linespacing=1.15)
    arrow(ax, (right, yt), (at["slots"] - 0.23, yt))
    squares(ax, at["slots"], yt, [SLOT] * 4, side=0.095, gap=0.02, fills=["white"] * 4)
    note(ax, at["slots"], yt + 0.065, r"$\hat{s}_k,\ \hat{o}_k$", ha="center", va="bottom")

    # 形状小网络：三路输入从左边进
    net_left, net_right = at["net"]
    box(ax, (net_left + net_right) / 2, ys, net_right - net_left, 0.50, "Shape\nnetwork", fill=TINT["mix"], size=SIZE)
    f0, nx = at["drops"]
    arrow(ax, (f0, yt - h / 2), (f0, ys + 0.15), (net_left, ys + 0.15))                  # 主要的团所在位置的声场
    note(ax, (x + w / 2 + net_left) / 2, ys + 0.17, "$f_0$", ha="center", va="bottom")
    arrow(ax, (centres[0], yt - 0.055), (centres[0], ys), (net_left, ys))                # 主要的团的数
    note(ax, at["inputs"] + 0.18, ys + 0.02, "$s_0^t$", ha="center", va="bottom")
    arrow(ax, (knobs[0] - 0.075, yc), (at["loop"], yc), (at["loop"], ys - 0.15), (net_left, ys - 0.15))   # 驱动强度、频率、κ
    note(ax, at["inputs"] + 0.18, ys - 0.17, r"$D,\ \nu,\ \kappa$", ha="center", va="top")
    arrow(ax, (net_right, ys), (at["cells"] - 0.185, ys))
    squares(ax, at["cells"], ys, [SHAPE] * 5, side=0.06, gap=0.012)
    note(ax, at["cells"], ys - 0.05, r"$\Delta$", ha="center", va="top")
    up_left, up_right = at["update"]
    up = (up_left + up_right) / 2
    arrow(ax, (at["cells"] + 0.185, ys), (up_left, ys))
    box(ax, up, ys, up_right - up_left, 0.40, "Shape\nupdate", size=SIZE)
    arrow(ax, (nx, yt - h / 2), (nx, at["bend"]), (up, at["bend"]), (up, ys + 0.20))    # 声场"松"的方向
    note(ax, up + 0.04, at["bend"] - 0.07, "$n$", ha="left", va="center")

    # 换形状，作答
    r_left, r_right = at["replace"]
    arrow(ax, (up_right, ys), (r_left, ys))
    if at["named"]:
        note(ax, (up_right + r_left) / 2, ys + 0.03, r"$\ln L',\ \ln W',\ \ln A',\ q'$", ha="center", va="bottom")
    box(ax, (r_left + r_right) / 2, (yt + ys) / 2, r_right - r_left, yt - ys + 0.42, "Replace shape\nif exactly one\nslot answered", size=SIZE)
    arrow(ax, (at["slots"] + 0.23, yt), (r_left, yt))
    if at["output"] == "right":
        y = (yt + ys) / 2
        arrow(ax, (r_right, y), (r_right + 0.22, y))
        x = r_right + 0.56
        squares(ax, x, y, [SLOT] * 4, side=0.11, fills=["white"] * 4)
        note(ax, x, y + 0.075, r"$\hat{s}^{t+1}$", ha="center", va="bottom")
        note(ax, x, y - 0.09, "Input of the\nnext step\nin rollout", ha="center", va="top", linespacing=1.1)
    else:
        x, y = (r_left + r_right) / 2, ys - 0.49
        arrow(ax, (x, ys - 0.21), (x, y + 0.055))
        squares(ax, x, y, [SLOT] * 4, side=0.11, fills=["white"] * 4)
        note(ax, x + 0.29, y, r"$\hat{s}^{t+1}$", ha="left", va="center")
        note(ax, x - 0.31, y, "Input of the next\nstep in rollout", ha="right", va="center", linespacing=1.1)
    split_square(ax, x - 1.5 * 0.132, y)


def network(ax, left, right, bottom, top, record):
    """b 图：形状小网络本身。"""
    panel(ax, left, right, bottom, top)
    pitch, gap, y = 0.112, 0.05, top - 0.36
    rows, last = [], None
    for name in record["inputs"]:            # 挨着的、写法相同的输入并成一行
        group, word = ROWS[name]
        if rows and [group, word] == rows[-1][:2]:
            rows[-1][2] += 1
        else:
            if rows and group != last:
                y -= gap
            rows.append([group, word, 1, y])
            y -= pitch
            last = group
    side, cell_gap, cells_right = 0.085, 0.018, 2.80
    for group, word, count, height in rows:
        note(ax, 1.14, height, word, ha="left", va="center")
        centre = cells_right - (count * side + (count - 1) * cell_gap) / 2
        squares(ax, centre, height, [GROUPS[group][1]] * count, side=side, gap=cell_gap)
    for group, (title, colour) in GROUPS.items():
        heights = [height for g, _, _, height in rows if g == group]
        ax.plot([1.06, 1.06], [max(heights) + 0.045, min(heights) - 0.045], color=colour, lw=1.6, solid_capstyle="butt")
        note(ax, 0.16, np.mean(heights), title, ha="left", va="center", linespacing=1.1)
    high, low = rows[0][3], rows[-1][3]
    middle = (high + low) / 2
    ax.plot([2.86, 2.90, 2.90, 2.86], [high + 0.05, high + 0.05, low - 0.05, low - 0.05], color=INK, lw=0.6)   # 15 个数合成一串
    arrow(ax, (2.90, middle), (3.16, middle))

    width = record["config"]["network"]["width"]
    tall = 1.25
    layers = ((3.29, 0.26, 0.95, "Standardize", NORM, len(record["inputs"])), (3.77, 0.28, tall, "Linear + GELU", TINT["mix"], width),
              (4.25, 0.28, tall, "Linear + GELU", TINT["mix"], width), (4.73, 0.28, 0.60, "Linear", TINT["mix"], len(record["outputs"])))
    for k, (x, w, h, name, fill, size) in enumerate(layers):
        if k:
            arrow(ax, (layers[k - 1][0] + layers[k - 1][1] / 2, middle), (x - w / 2, middle))
        slab(ax, x, middle, w, h, name, fill)
        note(ax, x, middle - tall / 2 - 0.04, f"{size}", ha="center", va="top")
    note(ax, 4.01, middle + tall / 2 + 0.05, f"{record['parameters']:,} parameters", ha="center", va="bottom")
    arrow(ax, (4.87, middle), (5.025, middle))
    ax.add_patch(Ellipse((5.11, middle), 0.17, 0.17, facecolor="white", edgecolor=INK, lw=0.6, zorder=4))
    note(ax, 5.11, middle, r"$\times\sigma$", ha="center", va="center_baseline", zorder=5)
    arrow(ax, (5.195, middle), (5.35, middle))

    pitch = 0.13
    heights = middle + pitch * ((len(record["outputs"]) - 1) / 2 - np.arange(len(record["outputs"])))
    ax.plot([5.41, 5.37, 5.37, 5.41], [heights[0] + 0.06, heights[0] + 0.06, heights[-1] - 0.06, heights[-1] - 0.06], color=INK, lw=0.6)
    for name, height in zip(record["outputs"], heights):
        symbol, word = CHANGES[name]
        squares(ax, 5.50, height, [SHAPE], side=side)
        note(ax, 5.59, height, symbol, ha="left", va="center")
        note(ax, 6.05, height, word, ha="left", va="center")


def update(ax, left, right, bottom, top):
    """c 图：5 个变化怎样加到主要的团现在的形状上（shape_net.apply）。左边：现在的团（蓝）→ 加上变化以后（紫），
    金色的线 = 声场"松"的方向 n（两边是同一个方向）；右边：算法。"""
    panel(ax, left, right, bottom, top)
    y, turn = bottom + 0.44, np.radians(12.0)
    reach = 0.26 * np.array([np.cos(turn), np.sin(turn)])
    for x, width, height, angle, colour, name in ((left + 0.36, 0.44, 0.26, 40.0, MAIN, "$s_0^t$"),
                                                  (left + 1.12, 0.56, 0.21, 20.0, SHAPE, r"$\hat{s}_0^{t+1}$")):
        ax.add_patch(Ellipse((x, y), width, height, angle=angle, facecolor=mixed_colour(colour, 0.2), edgecolor=colour, lw=0.9, zorder=3))
        ax.plot(*np.array([(x, y) - reach, (x, y) + reach]).T, color=FIELD, lw=1.0, solid_capstyle="butt", zorder=4)
        note(ax, x, bottom + 0.15, name, ha="center", va="center")
    note(ax, left + 1.12 + reach[0] + 0.03, y + reach[1], "$n$", ha="left", va="center")
    arrow(ax, (left + 0.66, y), (left + 0.82, y))
    lines = (r"$\ln L'=\ln L+\Delta\ln L$", r"$\ln W'=\ln W+\Delta\ln W$", r"$\ln A'=\ln A+\Delta\ln A$",
             r"Direction of $q'$:  $q+\Delta q_\parallel n+\Delta q_\perp n_\perp$", r"Size of $q'$:  $\tanh[\max(\ln L'-\ln W',\,0)/2]$")
    for k, line in enumerate(lines):
        note(ax, left + 1.58, top - 0.30 - 0.135 * k, line, ha="left", va="center")


def training(ax, left, right, bottom, top, record):
    """d 图：训练（虚线框 = 只在训练时用）。左边是一条样本怎样算误差，右边是训练用的样本和设置。"""
    panel(ax, left, right, bottom, top, dashed=True)
    y = bottom + 0.42
    squares(ax, left + 0.27, y, [FIELD, KNOB, MAIN, WALL], side=0.08, gap=0.016)
    note(ax, left + 0.27, y - 0.06, "$x$", ha="center", va="top")
    arrow(ax, (left + 0.47, y), (left + 0.62, y))
    box(ax, left + 0.93, y, 0.62, 0.32, "Shape\nnetwork", fill=TINT["mix"], size=SIZE)
    arrow(ax, (left + 1.24, y), (left + 1.39, y))
    spots = squares(ax, left + 1.62, y, [SHAPE] * 5, side=0.07, gap=0.014)
    note(ax, left + 1.62, y - 0.06, r"$\hat{\Delta}$", ha="center", va="top")
    squares(ax, left + 1.62, y + 0.36, [TRUTH] * 5, side=0.07, gap=0.014)
    note(ax, spots[0] - 0.07, y + 0.36, r"Simulator $\Delta^{*}$", ha="right", va="center")
    arrow(ax, (spots[2], y + 0.315), (spots[2], y + 0.045), colour=TRUTH, both=True)
    note(ax, spots[2] + 0.05, y + 0.18, "Loss", ha="left", va="center")
    note(ax, left + 1.00, bottom + 0.12, r"Loss $=\ \mathrm{mean}_m\,|\hat{\Delta}_m-\Delta^{*}_m|\,/\,\sigma_m$", ha="center", va="center")
    samples, t = record["samples"], record["config"]["training"]
    lines = (f"{samples['train']:,} training samples", f"{samples['validation']:,} validation samples", f"AdamW, {t['epochs']} epochs",
             "Response model not retrained")
    for k, line in enumerate(lines):
        note(ax, left + 2.00, top - 0.32 - 0.155 * k, line, ha="left", va="center")


def canvas(width, height):
    """一张图和铺满它的一个坐标系（以英寸计）。"""
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    return fig, ax


def legend(ax, x, y, ncol, extra=()):
    """图例：KEY 里的小方块，再加 extra；(x, y) 是图例的正中。"""
    handles = [Line2D([], [], ls="none", marker="s", ms=4.2, mfc=face, mec=edge, label=word) for word, face, edge in KEY] + list(extra)
    ax.legend(handles=handles, loc="center", bbox_to_anchor=(x, y), bbox_transform=ax.transData, ncol=ncol, handletextpad=0.35, handlelength=1.2,
              columnspacing=1.2, borderaxespad=0.0, fontsize=SIZE, frameon=False)


def finish(fig, ax, out_dir, name):
    """公式和变量加大 MATH_BIGGER 磅，存 PNG + PDF。"""
    for text in ax.texts:
        if text.get_text().startswith("$"):
            text.set_fontsize(text.get_fontsize() + MATH_BIGGER)
    style.save(fig, out_dir, name)
    plt.close(fig)


def figure(record, base_parameters, out_dir):
    """四张小图的那一张。"""
    fig, ax = canvas(WIDTH_IN, HEIGHT_IN)
    overview(ax, base_parameters, WIDE)
    network(ax, 0.04, WIDTH_IN - 0.04, 1.14, 3.04, record)
    update(ax, 0.04, 3.30, 0.04, 1.04)
    training(ax, 3.40, WIDTH_IN - 0.04, 0.04, 1.04, record)
    for letter, title, x, y in (("a", None, 0.06, 4.70), ("b", "Shape network", 0.11, 2.90), ("c", "Shape update", 0.11, 0.90),
                                ("d", "Training", 3.47, 0.90)):
        ax.text(x, y, letter, fontsize=8, fontweight="bold", ha="left", va="center", color=INK)
        if title:
            ax.text(x + 0.18, y, title, fontsize=SIZE, fontweight="bold", ha="left", va="center", color=INK)
    legend(ax, WIDTH_IN / 2, HEIGHT_IN - 0.11, len(KEY) + 2, (Line2D([], [], ls="none", marker="s", ms=4.2, mfc=TRUTH, mec=TRUTH, label="simulator"),
                                                              Patch(facecolor="white", edgecolor=INK, lw=0.6, ls=(0, DASH), label="training only")))
    finish(fig, ax, out_dir, "fig_shape_net_architecture")


def overview_figure(base_parameters, out_dir):
    """a 单独的那一张：排得窄一些（NARROW），图例两行放在上面。"""
    fig, ax = canvas(NARROW_IN, NARROW_HEIGHT_IN)
    overview(ax, base_parameters, NARROW)
    legend(ax, NARROW_IN / 2, NARROW_HEIGHT_IN - 0.16, 3)
    finish(fig, ax, out_dir, "fig_shape_net_overview")


def main(model_dir, out_dir):
    style.use_arial()
    style.times_for_math()
    model_dir, out_dir = Path(model_dir), Path(out_dir)
    record = json.loads((model_dir / "TRAINING.json").read_text())
    base_dir = HERE / json.loads((model_dir / "BASE.json").read_text())["base_dir"]
    base = json.loads((base_dir / "TRAINING.json").read_text())
    figure(record, base["parameters"], out_dir)
    overview_figure(base["parameters"], out_dir)
    t = record["config"]["training"]
    shown = dict(model_dir=str(model_dir), base_dir=str(base_dir.relative_to(HERE)), base_parameters=base["parameters"], inputs=record["inputs"],
                 outputs=record["outputs"], width=record["config"]["network"]["width"], parameters=record["parameters"], samples=record["samples"],
                 best_epoch=record["best_epoch"], training={key: t[key] for key in ("epochs", "batch", "learning_rate", "weight_decay", "seed")},
                 largest_fraction_min=record["config"]["data"]["scope"]["largest_fraction_min"])
    (out_dir / "SHAPE_NET_ARCHITECTURE.json").write_text(json.dumps(shown, indent=1) + "\n")
    print("saved", out_dir / "SHAPE_NET_ARCHITECTURE.json")


if __name__ == "__main__":
    main(*sys.argv[1:3])
