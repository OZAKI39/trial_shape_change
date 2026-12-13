"""图的统一样式：真正的 Arial 字体，7 号字，细线，色盲也分得清的颜色；每张图同时存 PNG（600 dpi）和 PDF。"""

import shutil
import tempfile
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Circle

ARIAL_SOURCE = Path("/mnt/c/Windows/Fonts")  # 直接从这里读字体画图很慢，所以先拷到本机临时目录
CLUMP_COLOURS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7")  # 4 个交给模型的泡泡团（Okabe–Ito 配色）
OTHER_COLOUR = "#7A7A7A"   # 4 个之外的泡泡团
EVENT_COLOURS = dict(split="#D55E00", merge="#0072B2", merge_with_other="#56B4E9", lost="#7A7A7A")
PAGE_WIDTH_IN = 183 / 25.4  # 期刊整版宽 183 mm


def use_arial():
    """登记 Arial 并设好全局样式。"""
    local = Path(tempfile.mkdtemp(prefix="arial_"))
    for name in ("arial.ttf", "arialbd.ttf", "ariali.ttf"):
        shutil.copy(ARIAL_SOURCE / name, local / name)
        font_manager.fontManager.addfont(str(local / name))
    matplotlib.rcParams.update({
        "font.family": "Arial", "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6,
        "ytick.labelsize": 6, "legend.fontsize": 6, "axes.linewidth": 0.5, "xtick.major.width": 0.5,
        "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42,
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
        "mathtext.cal": "Arial", "mathtext.sf": "Arial", "mathtext.tt": "Arial",
    })


def times_for_math():
    """公式和变量（写在 $…$ 里的字）改用 Times New Roman，其余的字不变。在 use_arial() 之后调。"""
    local = Path(tempfile.mkdtemp(prefix="times_"))
    for name in ("times.ttf", "timesbd.ttf", "timesi.ttf"):
        shutil.copy(ARIAL_SOURCE / name, local / name)
        font_manager.fontManager.addfont(str(local / name))
    matplotlib.rcParams.update({"mathtext.rm": "Times New Roman", "mathtext.it": "Times New Roman:italic", "mathtext.bf": "Times New Roman:bold"})


def letter(ax, text, dx=-0.02, dy=1.02):
    """子图左上角的粗体小写字母。"""
    ax.text(dx, dy, text, transform=ax.transAxes, fontsize=8, fontweight="bold", ha="right", va="bottom")


def save(fig, out_dir, name):
    """存成 name.png（600 dpi）和 name.pdf。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.png", dpi=600)
    fig.savefig(out_dir / f"{name}.pdf")
    print("saved", out_dir / f"{name}.png")


def dial_ring(ax, discs, on, strength, timing_rad, tone_Hz, peak_Pa, key=False):
    """一步旋钮画成一圈 16 个小表盘，位置按相机看到的方向摆（横 = 沿竖通道，纵 = 横跨通道，和画面一致）。

    指针长短 = 强弱（指到圈边 = 1），指针方向 = 先后（相位，朝右 = 0°，逆时针增加）；关着的那片是空心灰圈。
    中间写音调和这一步竖通道里最大的声压。key 为真时在圈外加一个说明指针含义的小表盘。
    """
    ring, size = 1.0, 0.185
    for disc, is_on, amount, angle in zip(discs, on, strength, timing_rad):
        centre = np.array(disc["center_local_m"][:2])
        h, v = ring * centre[1] / np.hypot(*centre), ring * centre[0] / np.hypot(*centre)
        ax.add_patch(Circle((h, v), size, facecolor="white" if is_on else "none", edgecolor="k" if is_on else "#B0B0B0", lw=0.4))
        if is_on:
            ax.plot([h, h + size * amount * np.cos(angle)], [v, v - size * amount * np.sin(angle)], color="#D55E00", lw=1.1,
                    solid_capstyle="round")
            ax.plot(h, v, "o", ms=1.0, color="k", mec="none")
    ax.text(0, -0.12, f"{tone_Hz / 1e6:.2f} MHz", ha="center", va="center", fontsize=7)
    ax.text(0, 0.18, f"{peak_Pa / 1e3:.0f} kPa", ha="center", va="center", fontsize=6, color="#555555")
    if key:
        ax.text(0, 1.36, "hand length: strength   hand angle: timing   grey: off", ha="center", va="top", fontsize=5)
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(1.5, -1.3)
    ax.set_aspect("equal")
    ax.axis("off")
