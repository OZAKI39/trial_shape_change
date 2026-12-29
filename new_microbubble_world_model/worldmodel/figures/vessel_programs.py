"""进血管的程序这一轮的图（README 第 69 节）：声压上限的点换成球以后的离线扫描、斜着的芯片上“连着走”的短试走、血管里 W1 处的短试走。
图上的字是英文（泡泡团写 cluster）。

用法（在本工程根目录；只要 numpy 和 matplotlib）：
    python -m worldmodel.figures.vessel_programs OUT_DIR CAP_JSON CHIP_TRIAL_DIR VESSEL_TRIAL_DIR
CAP_JSON：data/20261228_run_scripts/vessel_programs/cap_points_scan.py 写的 CAP_POINTS_SCAN.json；
CHIP_TRIAL_DIR：斜着的芯片上两条短任务的结果文件夹（data/20261228_vessel_programs/route_trial）；
VESSEL_TRIAL_DIR：血管里一条短任务的结果文件夹（data/20261228_vessel_programs/w1_trial）。两个文件夹里各有 planner/legs.py 的
report 写的 ROUTE_REPORT.json 和每条任务的 TASK.json、RESULT.json、SAMPLES.npz。

OUT_DIR/fig_vessel_programs（PNG + PDF；183 毫米宽）。查上限的点的三种取法：灰 = 现在的竖通道点网，蓝 = 对准点周围的整个球，
橙 = 只取对准平面以下的半个球；两条芯片上的任务：蓝 = 顺着推力，红 = 逆着推力；血管里的那一条：绿。
    a    带 swirl_max 时能做到的最大陡度（纵）对零线的方向（横），helmet 跟着团走时的 9 处坑底里最低的，三种取法各一条线
    b    带 swirl_max 时漩涡数最大多少（纵，对数），helmet 不动、跟着团走两套位置 × 三种取法；点线 = 过关线
    c    同一个坑上的最大陡度 ÷ 竖通道点网的：中位数（点）和最低到最高（竖线），两套位置 × 两种球；点线 = “低 10 % 就停下”的线
    d    芯片上的短试走：团心沿路线走了多远（纵）对第几步（横），两条任务；灰带 = 每个路标前后 20 微米，三角 = 换到下一段的那一步
    e    同两条任务：漂移量沿通道的分量（实线）和积分控制的偏移量沿通道的分量（虚线）对第几步
    f    同两条任务：每个动作“实际的位移 − 模型说的”有多长，从小到大排开（横 = 差，纵 = 不超过这个差的动作占几成）；
         细线 = 只用模型，粗线 = 加上漂移量（d–j 共用的图例在两行之间）
    g    血管里的短试走：俯视的团心轨迹（横 = x，纵 = y，都相对开始处），圆 = 每个路标 20 微米的圈，三角 = 换到下一段的那一步
    h    同一条任务：管顶比团心高多少（纵）对第几步（横）
    i    同一条任务：漂移量的两个分量（实线 x、点划线 y）和积分控制的偏移量的长度（虚线）对第几步
    j    同一条任务：每个动作预测和实际的差，排法同 f
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from . import style

MM = 1 / 25.4
CAPS = (("stem", "Chip channel grid (as before)", "#7A7A7A"), ("sphere", "Sphere around the aim point", "#0072B2"),
        ("lower_half_sphere", "Lower half of that sphere", "#E69F00"))
SETS = (("chip", "Helmet fixed"), ("follows", "Helmet following"))
WITH, AGAINST, VESSEL = "#0072B2", "#D55E00", "#009E73"


def use_style():
    """Arial，全部的字不小于 7 号。"""
    style.use_arial()
    plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def task_record(folder):
    """一条连着走的任务：路线、每次决策的记录、每一步走完时团心在哪（沿、横，微米）。"""
    task, result = json.loads((folder / "TASK.json").read_text()), json.loads((folder / "RESULT.json").read_text())
    history, first = result["history"], result["history"][0]
    with np.load(folder / "SAMPLES.npz") as samples:
        main = (samples["clump"] == 0) & samples["after_mask"][:, 0] & (samples["step"] >= first["step"])
        steps, places = samples["step"][main].astype(int), samples["after"][main, 0, :2].astype(float)
    order = np.argsort(steps)
    start = np.array([first["state"]["along_um"], first["state"]["across_um"]])
    gaps = np.array([np.array(one["seen"]["move_um"]) - np.array(one["said"]["move_um"]) for one in history if "seen" in one and "said" in one])
    drifts = np.array([one["steps"] * np.array(one["drift_um"]) for one in history if "seen" in one and "said" in one])
    return dict(task=task, result=result, history=history, first_step=first["step"], start=start,
                steps=np.concatenate([[0], steps[order] - first["step"] + 1]), places=np.vstack([start, places[order]]),
                switches=[one["step"] - first["step"] for one in history if one["route"]["leg"] != one["route"]["from_leg"]],
                gap=np.hypot(*gaps.T), gap_with_drift=np.hypot(*(gaps - drifts).T))


def sorted_share(ax, values, **look):
    """一组数从小到大排开的阶梯线：横 = 数，纵 = 不超过它的占几成。"""
    values = np.sort(values)
    ax.step(np.concatenate([[0.0], values]), np.arange(len(values) + 1) / len(values), where="post", **look)


def figure(out_dir, cap_json, chip_dir, vessel_dir):
    """画 fig_vessel_programs（见本文件开头）。"""
    use_style()
    cap = json.loads(Path(cap_json).read_text())
    chip_dir, vessel_dir = Path(chip_dir), Path(vessel_dir)
    chip_tasks = [task_record(chip_dir / "tasks" / name) for name in json.loads((chip_dir / "TASKS.json").read_text())]
    vessel = task_record(vessel_dir / "tasks" / json.loads((vessel_dir / "TASKS.json").read_text())[0])
    fig = plt.figure(figsize=(183 * MM, 172 * MM))
    top = fig.add_gridspec(1, 3, left=0.075, right=0.985, top=0.955, bottom=0.735, wspace=0.42)
    middle = fig.add_gridspec(1, 3, left=0.075, right=0.985, top=0.622, bottom=0.418, wspace=0.42)
    bottom = fig.add_gridspec(1, 4, left=0.075, right=0.985, top=0.285, bottom=0.065, wspace=0.5, width_ratios=[1.75, 1, 1, 1])

    # a：最大陡度对零线的方向
    ax = fig.add_subplot(top[0])
    directions = 5.0 * np.arange(len(cap["slopes"]["follows"]["stem"]["by_direction"]))
    for key, label, colour in CAPS:
        ax.plot(directions, cap["slopes"]["follows"][key]["by_direction"], color=colour, lw=1.0, ls="--" if key == "lower_half_sphere" else "-")
    ax.set_xlabel("Zero-line direction (deg)")
    ax.set_ylabel("Largest pit steepness")
    ax.set_xticks([0, 45, 90, 135, 180])
    ax.set_title("Steepness the array can make,\nhelmet following the cluster", pad=3)
    style.letter(ax, "a", dx=-0.16)

    # b：漩涡数最大多少
    ax = fig.add_subplot(top[1])
    width = 0.24
    for k, (key, label, colour) in enumerate(CAPS):
        heights = [cap["lines"][group][key]["swirl_largest"] for group, _ in SETS]
        ax.bar(np.arange(len(SETS)) + (k - 1) * (width + 0.02), heights, width, color=colour)
    ax.axhline(cap["lines_asked"]["swirl_max"], color="k", lw=0.6, ls=":")
    ax.text(1.42, cap["lines_asked"]["swirl_max"] * 1.12, "Line: 0.03", ha="right", va="bottom")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 0.2)
    ax.set_xticks(np.arange(len(SETS)), [label for _, label in SETS])
    ax.set_ylabel("Largest swirl number at the pit")
    ax.set_title("Swirl with the solver's bound", pad=3)
    style.letter(ax, "b", dx=-0.2)

    # c：最大陡度和竖通道点网的比
    ax = fig.add_subplot(top[2])
    place = 0
    ticks = []
    for group, group_label in SETS:
        for key, label, colour in CAPS[1:]:
            one = cap["against_stem"][group][key]
            ax.plot([place, place], [one["lowest"], one["highest"]], color=colour, lw=1.2)
            ax.plot(place, one["median"], "o", color=colour, ms=4, mec="white", mew=0.6)
            place += 1
        ticks.append((place - 1.5, group_label))
        place += 0.8
    ax.axhline(1.0, color="#B0B0B0", lw=0.6)
    ax.axhline(0.9, color="k", lw=0.6, ls=":")
    ax.text(place - 0.9, 0.903, "Stop line: 10 % lower", ha="right", va="bottom")
    ax.set_ylim(0.88, 1.09)
    ax.set_xlim(-0.6, place - 0.6)
    ax.set_xticks([at for at, _ in ticks], [label for _, label in ticks])
    ax.set_ylabel("Largest steepness,\nrelative to the channel grid")
    ax.set_title("Same pit, new cap points", pad=3)
    style.letter(ax, "c", dx=-0.2)
    fig.legend(handles=[Line2D([], [], color=colour, lw=1.4, ls="--" if key == "lower_half_sphere" else "-", label=label) for key, label, colour in CAPS],
               loc="upper center", bbox_to_anchor=(0.53, 0.705), ncol=3, columnspacing=2.0, handlelength=2.2,
               title="Points where the pressure cap is checked", title_fontsize=7)

    # d–f：芯片上的短试走
    looks = ((WITH, "With the push"), (AGAINST, "Against the push"))
    ax = fig.add_subplot(middle[0])
    points = np.array(chip_tasks[0]["task"]["route"]["points_um"])
    for distance in np.abs(points[:, 0] - points[0, 0]):
        ax.axhspan(distance - 20.0, distance + 20.0, color="#E6E6E6", lw=0)
    for one, (colour, label) in zip(chip_tasks, looks):
        heading = np.sign(one["task"]["route"]["points_um"][-1][0] - one["start"][0])
        walked = heading * (one["places"][:, 0] - one["start"][0])
        ax.plot(one["steps"], walked, color=colour, lw=1.0)
        ax.plot(one["switches"], np.interp(one["switches"], one["steps"], walked), "v", color=colour, ms=4, mec="white", mew=0.5)
    ax.set_xlabel("Control step")
    ax.set_ylabel("Distance along the route (µm)")
    ax.set_title("Tilted chip (10°): hold, two waypoints, hold", pad=3)
    style.letter(ax, "d", dx=-0.16)

    ax = fig.add_subplot(middle[1])
    for one, (colour, label) in zip(chip_tasks, looks):
        at = [row["step"] - one["first_step"] for row in one["history"]]
        ax.plot(at, [row["drift_um"][0] for row in one["history"]], color=colour, lw=1.0)
        ax.plot(at, [row["integral_um"][0] for row in one["history"]], color=colour, lw=1.0, ls="--")
    ax.axhline(0.0, color="#B0B0B0", lw=0.5)
    ax.set_xlabel("Control step")
    ax.set_ylabel("Along-channel component (µm)")
    ax.set_title("Drift term and integral offset", pad=3)
    ax.legend(handles=[Line2D([], [], color="k", lw=1.0, label="Drift term"), Line2D([], [], color="k", lw=1.0, ls="--", label="Integral offset")],
              loc="upper left", bbox_to_anchor=(0.0, 1.0), handlelength=2.0, borderaxespad=0.1)
    ax.set_ylim(-3, 34)
    style.letter(ax, "e", dx=-0.16)

    ax = fig.add_subplot(middle[2])
    for one, (colour, label) in zip(chip_tasks, looks):
        sorted_share(ax, one["gap"], color=colour, lw=0.7, alpha=0.55)
        sorted_share(ax, one["gap_with_drift"], color=colour, lw=1.5)
    ax.set_xlabel("Seen move − predicted move (µm)")
    ax.set_ylabel("Share of actions within this gap")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(0, None)
    ax.set_title("Prediction gap per action", pad=3)
    style.letter(ax, "f", dx=-0.16)
    fig.legend(handles=[Line2D([], [], color=colour, lw=1.4, label=f"Chip, {label[0].lower()}{label[1:]}") for colour, label in looks]
               + [Line2D([], [], color=VESSEL, lw=1.4, label="Vessel"), Line2D([], [], color="k", marker="v", ls="none", ms=4, label="Switch to the next leg"),
                  Line2D([], [], color="k", lw=0.7, alpha=0.55, label="Prediction gap, model alone"),
                  Line2D([], [], color="k", lw=1.5, label="Prediction gap, model + drift term")],
               loc="upper center", bbox_to_anchor=(0.53, 0.378), ncol=3, columnspacing=2.0, handlelength=2.2)

    # g–j：血管里的短试走
    ax = fig.add_subplot(bottom[0])
    route = np.array(vessel["task"]["route"]["points_um"]) - vessel["start"]
    path = vessel["places"] - vessel["start"]
    for point in route:
        ax.add_patch(Circle((point[1], point[0]), vessel["task"]["route"]["tolerance_um"], facecolor="#E6E6E6", edgecolor="#9A9A9A", lw=0.5))
    ax.plot(path[:, 1], path[:, 0], color=VESSEL, lw=1.0)
    ax.plot(path[0, 1], path[0, 0], "o", color=VESSEL, ms=3.5)
    switch_at = np.array(vessel["switches"], float)
    ax.plot(np.interp(switch_at, vessel["steps"], path[:, 1]), np.interp(switch_at, vessel["steps"], path[:, 0]), "v", color=VESSEL, ms=4, mec="white", mew=0.5)
    ax.set_aspect("equal")
    ax.set_xlim(-70, 470)
    ax.set_ylim(-110, 200)
    ax.set_xlabel("x from the start (µm)")
    ax.set_ylabel("y from the start (µm)")
    ax.set_title("Vessel, near the first work point: top view", pad=3)
    ax.legend(handles=[Line2D([], [], color=VESSEL, lw=1.0, label="Cluster centre"),
                       Line2D([], [], color="#9A9A9A", marker="o", ls="none", ms=6, mfc="#E6E6E6", mew=0.5, label="Route point, 20 µm circle")],
              loc="upper left", handlelength=1.6, borderaxespad=0.1)
    style.letter(ax, "g", dx=-0.2)

    ax = fig.add_subplot(bottom[1])
    at = [row["step"] - vessel["first_step"] for row in vessel["history"]]
    ax.plot(at, [row["lumen_top_above_um"] for row in vessel["history"]], color=VESSEL, lw=1.0)
    ax.set_ylim(0, None)
    ax.set_xlabel("Control step")
    ax.set_ylabel("Lumen top above\ncluster centre (µm)")
    ax.set_title("Height under the wall", pad=3)
    style.letter(ax, "h", dx=-0.32)

    ax = fig.add_subplot(bottom[2])
    drift = np.array([row["drift_um"] for row in vessel["history"]])
    ax.plot(at, drift[:, 1], color=VESSEL, lw=1.0)
    ax.plot(at, drift[:, 0], color=VESSEL, lw=1.0, ls="-.")
    ax.plot(at, np.hypot(*np.array([row["integral_um"] for row in vessel["history"]]).T), color="k", lw=0.8, ls="--")
    ax.axhline(0.0, color="#B0B0B0", lw=0.5)
    ax.set_ylim(-29, 34)
    ax.set_xlabel("Control step")
    ax.set_ylabel("Offset (µm)")
    ax.set_title("Drift term and integral offset", pad=3)
    ax.legend(handles=[Line2D([], [], color=VESSEL, lw=1.0, label="Drift term, x"), Line2D([], [], color=VESSEL, lw=1.0, ls="-.", label="Drift term, y"),
                       Line2D([], [], color="k", lw=0.8, ls="--", label="Integral offset")],
              loc="upper left", handlelength=1.8, borderaxespad=0.1)
    style.letter(ax, "i", dx=-0.3)

    ax = fig.add_subplot(bottom[3])
    sorted_share(ax, vessel["gap"], color=VESSEL, lw=0.7, alpha=0.55)
    sorted_share(ax, vessel["gap_with_drift"], color=VESSEL, lw=1.5)
    ax.set_xlabel("Seen − predicted (µm)")
    ax.set_ylabel("Share of actions within this gap")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(0, None)
    ax.set_title("Prediction gap per action", pad=3)
    style.letter(ax, "j", dx=-0.3)
    style.save(fig, out_dir, "fig_vessel_programs")


if __name__ == "__main__":
    figure(*sys.argv[1:])
