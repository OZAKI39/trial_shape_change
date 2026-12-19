"""读一条运行，并按造样本时的做法重画相机画面。

画面没有存盘（一条运行 101 张），需要时用同一个种子、按存盘的粒子位置重画（存盘的位置是单精度，
所以和造样本时的画面只在个别像素上可能差一个灰度）。
图上的坐标都用设备上的单位：横轴 = 沿竖通道（微米，从 helmet 的对准点量起），纵轴 = 横跨通道（微米），
方向和相机画面一致（画面第一行在上）。
"""

import json
from pathlib import Path

import numpy as np

from ..datagen import camera, chip
from . import style


class Run:
    """一条运行文件夹里的全部内容。"""

    def __init__(self, folder):
        folder = Path(folder)
        self.folder = folder
        self.record = json.loads((folder / "RUN.json").read_text())
        self.seed = self.record["seed"]
        # 这条运行在样本文件的 seed 一列里记的编号：读档分叉的运行是分叉的编号（datagen/generate.py），别的就是种子
        self.ident = self.record["fork"]["id"] if "fork" in self.record else self.seed
        self.cfg = self.record["config"]
        self.camera = self.cfg["camera"]
        self.view_centre_y_m = self.record["view_centre_y_m"]
        self.steps = self.record["steps_done"]
        self.knobs = dict(np.load(folder / "knobs.npz"))
        self.samples = dict(np.load(folder / "samples.npz"))
        self.start = dict(np.load(folder / "start.npz"))
        trajectory = np.load(folder / "trajectory.npz")
        self.times_s, self.positions_m, self.radii_m = (trajectory[k] for k in ("times_s", "positions_m", "radii_m"))
        objects = np.load(folder / "objects.npz")
        self.objects = {key: objects[key] for key in objects.files}
        sim = self.cfg["simulation"]
        self.frames_per_step = round(self.cfg["knobs"]["step_s"] / sim["fixed_step_s"]) // sim["save_every_steps"]
        self._pictures = None

    def pictures(self):
        """全部相机画面（帧 × 行 × 列）。"""
        if self._pictures is None:
            self._pictures = camera.frames(self.positions_m.astype(float), self.radii_m, self.view_centre_y_m,
                                           self.camera, self.seed)
        return self._pictures

    def to_um(self, col_px, row_px):
        """画面里的像素位置 → （沿竖通道, 横跨通道），微米。"""
        rows, cols = self.camera["shape_px"]
        um = self.camera["um_per_px"]
        return (np.asarray(col_px) + 0.5 - cols / 2) * um + self.view_centre_y_m * 1e6, (np.asarray(row_px) + 0.5 - rows / 2) * um

    def extent_um(self):
        """imshow 用的画面四边（左, 右, 下, 上），微米。"""
        rows, cols = self.camera["shape_px"]
        (left, right), (top, bottom) = self.to_um([-0.5, cols - 0.5], [-0.5, rows - 0.5])
        return left, right, bottom, top

    def outlines(self, frame):
        """这张画面里每个泡泡团的轮廓：[(编号, 沿竖通道, 横跨通道), ...]，微米，首尾相接。"""
        o, out = self.objects, []
        for k in np.flatnonzero(o["contour_frame"] == frame):
            xy = o["contour_xy"][o["contour_offset"][k]:o["contour_offset"][k + 1]]
            along, across = self.to_um(xy[:, 0], xy[:, 1])
            out.append((int(o["contour_id"][k]), np.append(along, along[0]), np.append(across, across[0])))
        return out

    def outlines_at(self, positions_m):
        """粒子在这些位置（粒子 × 3；可以是相邻两张存下来的画面之间补出来的位置）时，画面里每个暗区的轮廓：
        [(沿竖通道, 横跨通道), ...]，微米，首尾相接。画面不加噪声，只做跟踪程序的分割这一步，不经过跟踪：
        没有编号，刚出现、跟踪程序还没认的小块也有。只用来画图。"""
        picture = camera.clean_picture(positions_m.astype(float), self.radii_m, self.view_centre_y_m, self.camera)
        out = []
        for contour in camera.segmented(picture, self.camera["background_grey"])[1]:
            along, across = self.to_um(contour[:, 0, 0], contour[:, 0, 1])
            out.append((np.append(along, along[0]), np.append(across, across[0])))
        return out

    def owners(self, step):
        """第 step 步开始那张画面里，每个粒子属于哪个泡泡团（编号；0 = 不属于任何一个）。"""
        return self.owners_at(step * self.frames_per_step)

    def owners_at(self, frame):
        """第 frame 张画面里，每个粒子属于哪个泡泡团（编号；0 = 不属于任何一个）。"""
        return camera.owners(self.positions_m[frame].astype(float), self.view_centre_y_m, self.camera, camera.stored_outlines(self.objects, frame))

    def clump_centre_um(self, clump, frame):
        """起始状态里第 clump 个泡泡团的那些粒子，在这张画面那一刻的平均位置（沿, 横），微米。"""
        x = self.positions_m[frame][self.start["clump"] == clump]
        return x[:, 1].mean() * 1e6, x[:, 0].mean() * 1e6


def walled_stem_um(site, cfg):
    """竖通道有壁那一段（微米）：沿通道的两端 along_low、along_high，和侧壁的位置 half_width。"""
    stem = chip.walled_stem(chip.load_cavity(Path(site["simulator_root"]), cfg["chip"]["apparatus"]))
    return dict(along_low=stem["y_low_m"] * 1e6, along_high=stem["y_high_m"] * 1e6, half_width=stem["half_width_m"] * 1e6)


def draw_view(ax, run, frame, stem, chosen=(), scale_bar_um=200, others=True):
    """把一张相机画面画到 ax 上：灰度画面、通道侧壁和有壁段的两端（细线）、泡泡团的轮廓、比例尺。

    chosen：{编号: 颜色}，这些泡泡团用各自的颜色描边，其余用灰色（others 为假时其余的不描）。
    scale_bar_um 为 None 时不画比例尺。
    """
    left, right, bottom, top = run.extent_um()
    ax.imshow(run.pictures()[frame], cmap="gray", vmin=0, vmax=255, extent=(left, right, bottom, top), interpolation="nearest")
    for across in (-stem["half_width"], stem["half_width"]):
        ax.plot([max(left, stem["along_low"]), min(right, stem["along_high"])], [across, across], color="k", lw=0.5)
    for along in (stem["along_low"], stem["along_high"]):
        if left < along < right:
            ax.plot([along, along], [-stem["half_width"], stem["half_width"]], color="k", lw=0.5, ls=(0, (3, 2)))
    chosen = dict(chosen)
    for ident, along, across in run.outlines(frame):
        if others or ident in chosen:
            ax.plot(along, across, color=chosen.get(ident, style.OTHER_COLOUR), lw=0.6 if ident in chosen else 0.4)
    if scale_bar_um:
        ax.plot([right - 50 - scale_bar_um, right - 50], [bottom - 55, bottom - 55], color="k", lw=1.2, solid_capstyle="butt")
        ax.text(right - 70 - scale_bar_um, bottom - 55, f"{scale_bar_um} µm", ha="right", va="center", fontsize=6)
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)
    ax.set_aspect("equal")
