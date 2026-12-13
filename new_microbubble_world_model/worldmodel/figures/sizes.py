"""仿真样本里的泡泡团和真实录像里的泡泡团一样大吗。

用法（在本工程根目录，PYTHONPATH 同造样本时一样）：
    python -m worldmodel.figures.sizes DATA_DIR REAL_NPZ OUT_DIR
DATA_DIR：一批样本的文件夹。REAL_NPZ：实验工程 experiment/validation/20261208_clump_sizes_tracker/REAL_SIZES.npz，
里面是真实录像的画面用设备上那个跟踪程序（同样的参数）找出的泡泡团。仿真样本里的泡泡团也是这个程序找的，
所以两边用的是同一把尺子。写出 OUT_DIR/fig_sizes（PNG + PDF）和 OUT_DIR/SIZES.json（图上的数，
另有仿真样本里"团的大小和它的反应"按面积分档的一张表）。

真实录像分三组（都是现用芯片、4 倍物镜、每像素 1.74 微米，和仿真画面相同）：
    first filling   2026-11-30 第一次充液，从散开的泡开始，2.75 MHz 响着的 10 秒里每 0.5 秒一张
    three runs      2026-11-30 连响三次（共 30 秒），同样每 0.5 秒一张
    formed clumps   2026-12-01 十次按计划的运行，开声前 0.1 秒那一张（泡泡团已经聚好、停着）

图：
    a–c  真实画面：连响三次开声 2 秒、开声 30 秒、12-01 开声前；d 仿真的一个起始状态。
         四张同一个比例尺、同样大的一块；绿线圈出面积最大的 4 个（交给模型的就是这 4 个）
    e    面积最大的 4 个，每个的面积：累积分布（仿真 = 全部样本里交给模型的团）
    f    4 个之外的泡泡团的面积：累积分布
    g    仿真起始状态里一个团有多少泡、在画面里占多大面积（点），拟合的幂律（实线），往大处延伸（虚线）；
         圆点 = 各组"最大 4 个"面积的中位数，摆在线上；底下的横条 = 10 %–90 % 的面积按这条线换成的泡数
"""

import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from ..datagen import camera
from . import style
from .batch import clump_moves
from .runs import Run

SIM = "simulated samples"
REAL_GROUPS = (("first filling", "single", True), ("three runs", "three", True), ("formed clumps", "plan", False))  # 名字, 录像, 是否开着声
LABELS = {SIM: "Simulated samples", "first filling": "Recording, first filling",
          "three runs": "Recording, three runs", "formed clumps": "Recording, formed clumps"}
COLOURS = {SIM: "#4D4D4D", "first filling": "#0072B2", "three runs": "#E69F00", "formed clumps": "#D55E00"}
OUTLINE = "#009E73"
SHOWN_SEED = 12       # d 格画哪一条仿真运行的起始状态
AREA = 2              # 样本里每个泡泡团的数的第 3 个是面积（samples.NUMBERS）
SCALE_BAR_UM = 200
SIZE_EDGES_UM2 = (0.0, 300.0, 600.0, 900.0, np.inf)  # 按面积分的几档
SPLIT_TONES_HZ = (1.0e6, 1.5e6)                      # 分裂最多的音调段


def clump_rows(data):
    """样本里交给模型的每个团：面积、有没有给（given）、这一步是不是分裂了（样本 × 4）；
    以及没有分裂合并的那些团的挪动速度（微米/秒）、它们的面积、各自在第几条样本。"""
    area, given = data["before"][..., AREA], data["before_mask"]
    split = (data["after_from"] > 0).sum(axis=1) >= 2  # 样本 × 4：这个团变成了不止一个
    move_um, sample, which = clump_moves(data)
    return dict(area=area, given=given, split=split, speed=move_um / data["duration_s"][sample], moved_area=area[sample, which],
                moved_sample=sample)


def by_size(data):
    """仿真样本里团的大小和它的反应，按面积分档：这一档有多少个团、其中分裂的占百分之几（全部音调、
    分裂最多的音调段），以及没有分裂合并时挪动速度的中位数（微米/秒）。"""
    rows_of = clump_rows(data)
    area, given, split, speed, moved_area = (rows_of[key] for key in ("area", "given", "split", "speed", "moved_area"))
    in_band = ((data["tone_Hz"] >= SPLIT_TONES_HZ[0]) & (data["tone_Hz"] <= SPLIT_TONES_HZ[1]))[:, None]
    rows = []
    for low, high in zip(SIZE_EDGES_UM2[:-1], SIZE_EDGES_UM2[1:]):
        chosen = given & (area >= low) & (area < high)
        rows.append(dict(area_um2=[low, high if np.isfinite(high) else None], clumps=int(chosen.sum()),
                         split_percent=round(100 * float(split[chosen].mean()), 1),
                         split_percent_1p0_to_1p5_MHz=round(100 * float(split[chosen & in_band].mean()), 1),
                         median_speed_um_s=round(float(np.median(speed[(moved_area >= low) & (moved_area < high)])), 1)))
    return rows


def start_clumps(run):
    """起始画面里认得清的起始团：[(第几个团, 泡数, 画面里的面积 平方微米), ...]。
    一个起始团的粒子全在同一个轮廓里、这个轮廓里也没有别的团，才算"这个团的面积"。"""
    um2, o = run.camera["um_per_px"] ** 2, run.objects
    owner, clump, count = run.owners(0), run.start["clump"], np.bincount(run.start["member_clump"])
    area_of = dict(zip(o["id"][o["frame"] == 0].tolist(), (o["area"][o["frame"] == 0] * um2).tolist()))
    out = []
    for k in range(len(count)):
        ids = np.unique(owner[clump == k])
        if len(ids) == 1 and ids[0] > 0 and np.all(clump[owner == ids[0]] == k):
            out.append((k, int(count[k]), area_of[int(ids[0])]))
    return out


def simulated(data_dir):
    """一批仿真样本里的面积（平方微米）：交给模型的团、4 个之外的团；以及起始状态里每个团的泡数和面积。"""
    data = dict(np.load(data_dir / "dataset.npz"))
    four = data["before"][..., AREA][data["before_mask"]]
    others, bubbles, area = [], [], []
    for folder in sorted((data_dir / "runs").glob("run_*")):
        run = Run(folder)
        um2, o = run.camera["um_per_px"] ** 2, run.objects
        for step in range(run.steps):
            others.append(np.sort(o["area"][o["frame"] == step * run.frames_per_step])[::-1][4:] * um2)
        for _, count, seen_um2 in start_clumps(run):
            bubbles.append(count)
            area.append(seen_um2)
    return dict(four=four, others=np.concatenate(others), samples=len(data["step"]), by_size=by_size(data),
                clump_bubbles=np.array(bubbles), clump_area=np.array(area))


def recorded(real):
    """真实录像三组的面积（平方微米）：每张画面最大的 4 个、4 个之外的。"""
    um2, out = float(real["um_per_px"]) ** 2, {}
    for name, source, sound_on in REAL_GROUPS:
        frames = np.nonzero((real["frame_source"] == source) & ((real["frame_sound_s"] > 0) == sound_on))[0]
        areas = [np.sort(real["object_area_px"][real["object_frame"] == index])[::-1] * um2 for index in frames]
        out[name] = dict(frames=len(frames), four=np.concatenate([a[:4] for a in areas]), others=np.concatenate([a[4:] for a in areas]))
    return out


def four_outlines(labels):
    """标号图里面积最大的 4 个泡泡团的轮廓（像素坐标的点列）。"""
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    outlines = []
    for number in np.argsort(-sizes)[:4]:
        found, _ = cv2.findContours((labels == number).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        outlines.append(max(found, key=len)[:, 0, :])
    return outlines


def draw_picture(ax, picture, outlines, um_per_px):
    """一张画面（灰度）、最大 4 个的轮廓、比例尺；坐标是微米，四张画面的范围相同。"""
    rows, cols = picture.shape
    ax.imshow(picture, cmap="gray", vmin=0, vmax=255, extent=(0, cols * um_per_px, rows * um_per_px, 0), interpolation="nearest")
    for xy in outlines:
        closed = np.vstack([xy, xy[:1]]) + 0.5
        ax.plot(closed[:, 0] * um_per_px, closed[:, 1] * um_per_px, color=OUTLINE, lw=0.5)
    right, bottom = cols * um_per_px - 60, rows * um_per_px - 70
    ax.plot([right - SCALE_BAR_UM, right], [bottom, bottom], color="k", lw=1.2, solid_capstyle="butt")
    ax.text(right - SCALE_BAR_UM / 2, bottom - 25, f"{SCALE_BAR_UM} µm", ha="center", va="bottom", fontsize=6)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)


def cumulative(ax, values, colour):
    """累积分布：横轴面积，纵轴"不超过这个面积的占百分之几"。"""
    ordered = np.sort(values)
    ax.step(ordered, 100 * np.arange(1, len(ordered) + 1) / len(ordered), where="post", color=colour)


def figure_sizes(sim, real_groups, real, shown_run, out_dir):
    """七格的对比图；返回图上的数。"""
    um = float(real["um_per_px"])
    width, height = style.PAGE_WIDTH_IN, 6.55
    fig = plt.figure(figsize=(width, height))

    def place(left, bottom, w, h):
        return fig.add_axes([left / width, bottom / height, w / width, h / height])

    # a–d：四张画面，同一个比例尺。真实画面取以通道为中心的 720 行，和仿真画面一样大
    picture_w = 3.33
    picture_h = picture_w * 720 / 1280
    spots = ((0.22, height - 0.12 - picture_h), (0.22 + picture_w + 0.30, height - 0.12 - picture_h),
             (0.22, height - 0.30 - 2 * picture_h), (0.22 + picture_w + 0.30, height - 0.30 - 2 * picture_h))
    for k in range(3):
        rows = np.nonzero(real["shown_channel_rows"][k])[0]
        top = int(np.clip(round(rows.mean()) - 360, 0, real["shown_pictures"].shape[1] - 720))
        ax = place(*spots[k], picture_w, picture_h)
        draw_picture(ax, real["shown_pictures"][k][top:top + 720], four_outlines(real["shown_labels"][k][top:top + 720]), um)
        style.letter(ax, "abc"[k], dx=-0.01, dy=0.93)
    picture = camera.frames(shown_run.positions_m[:1].astype(float), shown_run.radii_m, shown_run.view_centre_y_m,
                            shown_run.camera, shown_run.seed)[0]
    o = shown_run.objects
    first = np.nonzero(o["contour_frame"] == 0)[0]
    largest = first[np.argsort(-o["area"][o["frame"] == 0])[:4]]  # 轮廓和表的行一一对应、顺序相同
    outlines = [o["contour_xy"][o["contour_offset"][k]:o["contour_offset"][k + 1]] for k in largest]
    ax = place(*spots[3], picture_w, picture_h)
    draw_picture(ax, picture, outlines, shown_run.camera["um_per_px"])
    style.letter(ax, "d", dx=-0.01, dy=0.93)

    plot_w, plot_h, plot_bottom = 1.72, 1.55, 0.40
    groups = {SIM: sim, **real_groups}

    # e：最大的 4 个，每个的面积
    ax = place(0.58, plot_bottom, plot_w, plot_h)
    for name, group in groups.items():
        cumulative(ax, group["four"], COLOURS[name])
    ax.set_xscale("log")
    ax.set_xlim(80, 25000)
    ax.set_xticks([100, 1000, 10000], ["100", "1,000", "10,000"])
    ax.set_ylim(0, 100)
    ax.set_xlabel("Area of each of the four largest (µm²)")
    ax.set_ylabel("Cumulative share (%)")
    fig.legend(handles=[Line2D([], [], color=COLOURS[name], label=LABELS[name]) for name in groups], loc="center",
               bbox_to_anchor=(0.5, (plot_bottom + plot_h + 0.30) / height), ncol=4, handlelength=1.4, columnspacing=2.0)
    style.letter(ax, "e", dx=-0.25, dy=1.0)

    # f：4 个之外的
    ax = place(3.02, plot_bottom, plot_w, plot_h)
    for name, group in groups.items():
        cumulative(ax, group["others"], COLOURS[name])
    ax.set_xscale("log")
    ax.set_xlim(25, 5000)
    ax.set_xticks([100, 1000], ["100", "1,000"])
    ax.set_ylim(0, 100)
    ax.set_xlabel("Area of each other clump (µm²)")
    ax.set_ylabel("Cumulative share (%)")
    style.letter(ax, "f", dx=-0.25, dy=1.0)

    # g：泡数 ↔ 画面里的面积（仿真起始状态），幂律拟合，真实录像的面积落在延伸线上的位置
    ax = place(5.42, plot_bottom, plot_w, plot_h)
    bubbles, area = sim["clump_bubbles"], sim["clump_area"]
    p, log_c = np.polyfit(np.log(bubbles), np.log(area), 1)
    c = float(np.exp(log_c))
    to_bubbles = lambda area_um2: (np.asarray(area_um2) / c) ** (1 / p)
    ax.plot(bubbles, area, ".", color="#9A9A9A", ms=1.5, mew=0, alpha=0.5, rasterized=True)
    inside = np.array([bubbles.min(), bubbles.max()])
    beyond = np.array([bubbles.max(), 30000])
    ax.plot(inside, c * inside**p, color="k", lw=0.8)
    ax.plot(beyond, c * beyond**p, color="k", lw=0.8, ls=(0, (3, 2)))
    for (name, group), bar_um2 in zip(groups.items(), (17.0, 24.0, 34.0, 48.0)):  # 横条摆在图的底部，一组一层
        low, mid, high = np.percentile(group["four"], (10, 50, 90))
        ax.plot(to_bubbles([low, high]), [bar_um2, bar_um2], color=COLOURS[name], lw=2.0, solid_capstyle="butt")
        ax.plot([to_bubbles(mid)] * 2, [bar_um2, mid], color=COLOURS[name], lw=0.4)
        ax.plot(to_bubbles(mid), mid, "o", color=COLOURS[name], ms=3.2, mec="white", mew=0.4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.5, 30000)
    ax.set_ylim(12, 25000)
    ax.set_xticks([10, 100, 1000, 10000], ["10", "100", "1,000", "10,000"])
    ax.set_yticks([100, 1000, 10000], ["100", "1,000", "10,000"])
    ax.minorticks_off()
    ax.set_xlabel("Bubbles in clump")
    ax.set_ylabel("Clump area in picture (µm²)")
    ax.legend(handles=[Line2D([], [], color="k", label="fit to simulated starts"), Line2D([], [], color="k", ls=(0, (3, 2)), label="extended")],
              loc="upper left", handlelength=1.6, borderaxespad=0.2, labelspacing=0.25)
    style.letter(ax, "g", dx=-0.27, dy=1.0)

    style.save(fig, out_dir, "fig_sizes")
    plt.close(fig)

    spread = lambda values: np.percentile(values, (10, 50, 90)).round(1).tolist()
    diameter = lambda values: (2 * np.sqrt(np.percentile(values, (10, 50, 90)) / np.pi)).round(1).tolist()
    sim_median, sim_top = float(np.median(sim["four"])), float(np.percentile(sim["four"], 99))
    numbers = {SIM: dict(samples=sim["samples"], four_largest_area_um2_p10_p50_p90=spread(sim["four"]),
                         four_largest_diameter_um_p10_p50_p90=diameter(sim["four"]), four_largest_area_um2_p99=round(sim_top, 1),
                         other_clumps_area_um2_p10_p50_p90=spread(sim["others"]), response_by_area=sim["by_size"])}
    for name, group in real_groups.items():
        numbers[name] = dict(
            frames=group["frames"], four_largest_area_um2_p10_p50_p90=spread(group["four"]),
            four_largest_diameter_um_p10_p50_p90=diameter(group["four"]),
            median_area_over_simulated=round(float(np.median(group["four"])) / sim_median, 2),
            percent_of_four_largest_below_simulated_p99=round(100 * float(np.mean(group["four"] <= sim_top)), 1),
            other_clumps_area_um2_p10_p50_p90=spread(group["others"]),
            bubbles_for_the_four_largest_p10_p50_p90_by_extended_fit=to_bubbles(np.percentile(group["four"], (10, 50, 90))).round().tolist())
    numbers["area_seen_um2 = c * bubbles^p, fitted on the simulated starts"] = dict(
        c=round(c, 3), p=round(float(p), 4), clumps=len(bubbles), bubbles_range=[int(bubbles.min()), int(bubbles.max())])
    return numbers


def main(data_dir, real_npz, out_dir):
    style.use_arial()
    data_dir = Path(data_dir)
    real = np.load(real_npz)
    numbers = figure_sizes(simulated(data_dir), recorded(real), real, Run(data_dir / "runs" / f"run_{SHOWN_SEED:06d}"), out_dir)
    (Path(out_dir) / "SIZES.json").write_text(json.dumps(numbers, indent=1) + "\n")
    print(json.dumps(numbers, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
