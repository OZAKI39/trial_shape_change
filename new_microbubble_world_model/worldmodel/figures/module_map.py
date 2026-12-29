"""本工程的模块和调用关系图：造样本、响应模型、规划和控制三个阶段，血管环境，工程外面的仿真器和跟踪程序，谁调用谁、谁把文件交给谁。
图上的字是英文（泡泡团写 cluster）。

用法（在本工程根目录；只要 numpy 和 matplotlib）：
    python -m worldmodel.figures.module_map OUT_DIR
写出 OUT_DIR/fig_module_map（PNG + PDF；183 毫米宽）。

这张图不读数据。框里列的文件、每个文件管的事、箭头画的调用关系，都是照 2026-12-28 的源码（每个文件开头的 import 和命令行入口）
写在本文件的常量里的；源码改了，这里要跟着改。

    大框 = 一个包（worldmodel 下的一个文件夹）或者工程外面的一个程序；框里一行 = 一个文件和它管的事。
    实线箭头 = 调用，从调用的一方指向被调用的一方；两头都有箭头 = 互相调用。虚线箭头 = 交文件，从写文件的一方指向读文件的一方。
    文件名前的小三角 = 从命令行启动的入口。灰色的框 = 不在本工程里的程序。
    第一行：仿真器和跟踪程序（工程外面）、造样本、响应模型；第二行：血管环境、规划和控制（闭环的两半各一个小框，
    两半之间只交文件）。最上面一条 = 设置文件，最下面一条 = 画图程序、工具、结果文件夹。
    造样本的框左边那条竖线把调用仿真器的几个文件接到同一个箭头上。
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Polygon

from . import style

MM = 1 / 25.4
WIDTH_MM, HEIGHT_MM = 183.0, 170.0
INK, GREY, LINE = "#222222", "#6E6E6E", "#333333"
LOOKS = dict(datagen=("#EAF2F8", "#0072B2"), model=("#FDF3E1", "#E69F00"), planner=("#E8F5EF", "#009E73"), vessel=("#F4ECF1", "#CC79A7"),
             outside=("#F0F0F0", "#7A7A7A"), strip=("#FFFFFF", "#7A7A7A"))
PAD_LEFT, PAD_RIGHT = 3.5, 1.5     # 框边到字的距离，毫米；左边多留一点放入口的小三角
TEXT_LINE = 3.2                    # 同一个文件的说明换行时两行的间距，毫米
HEAD_LONG, HEAD_HALF = 2.0, 0.8    # 箭头的长和半宽，毫米

# 每个框里的文件：(文件名, 它管的事, 是不是命令行入口)；说明里的换行就是图上的换行
SIMULATOR = (("acoustics.py", "sound field", False), ("bubble_response.py", "vibration", False), ("forces.py", "pair forces", False),
             ("hydrodynamics.py", "drag", False), ("contact.py", "collisions", False), ("integration.py", "time steps", False),
             ("geometry.py", "walls", False))
DATAGEN = (("generate.py", "lists the runs, runs them,\ncollects the samples", True), ("starts.py", "starting clusters", False),
           ("designed.py", "designed trap actions", False), ("helmet.py", "discs and their commands", False),
           ("simulate.py", "runs the simulator", False), ("vibration.py", "bubble vibration table", False),
           ("chip.py", "walled part of the channel", False), ("camera.py", "camera frame and clusters", False),
           ("samples.py", "samples, one per step", False))
MODEL = (("tools/retrain_unit.sh", "\nruns the steps below in turn", True), ("unit.py", "data split, criteria", False),
         ("train.py", "trains the model", False), ("data.py", "samples to tensors", False), ("net.py", "response model", False),
         ("field.py", "sound-field formulas", False), ("shape_net.py", "small shape network", False),
         ("level_head.py", "shape-level head", False), ("check_holds.py", "multi-step test", False),
         ("check_levels.py", "three seeds pooled", False), ("compare_holds.py", "new against default", False))
VESSEL = (("scene.py", "artery segment from the vessel\nmodel, in scene coordinates"),
          ("lumen.py", "vessel wall for the simulator;\ncalled for tasks inside a vessel"),
          ("helmet_design.py", "sound field of 16-disc layouts"),
          ("force_account.py", "force needed against force the\ntraps give, along the route"))
SIMULATE_HALF = ("advances the cluster one step", "takes the camera sample", "lists the 18 candidate actions",
                 "pits.py solves the disc commands")
CONTROL_HALF = ("checks events, goal, step limit", "predicts every candidate", "picks the one nearest the goal",
                "keeps drift and integral terms")
PLANNER_LEFT = (("pits.py", "disc commands that give a wanted trap", False), ("pairs.py", "opposite disc pairs, one-pair tests", False),
                ("legs.py", "route of a task: hold, move, waypoints", False))
PLANNER_RIGHT = (("fork_states.py", "start states for fork runs", False), ("fork_test.py", "action ranking on fork runs", False),
                 ("error_range.py", "measured error of predictions", False))


def use_style():
    """Arial，全部的字不小于 7 号。"""
    style.use_arial()
    plt.rcParams.update({"font.size": 7})


def put(ax, x, y, text, bold=False, colour=INK, size=7, ha="left", middle=False, rotation=0):
    """在 (x, y)（毫米）写一段字。一行的字：字的底边放在 y 以下 0.3 个字高处，这样同一个 y 上粗体和细体的底边对齐、
    小写字母的中间大致在 y 上。middle = True（几行的说明、转了方向的字、圆里的数字）：整段字的外框以 y 为中心。"""
    if middle:
        return ax.text(x, y, text, fontsize=size, fontweight="bold" if bold else "normal", color=colour, ha=ha, va="center",
                       rotation=rotation, linespacing=1.25, zorder=6)
    return ax.text(x, y - 0.3 * size / 72 / MM, text, fontsize=size, fontweight="bold" if bold else "normal", color=colour, ha=ha,
                   va="baseline", zorder=6)


def width_mm(ax, text, bold=False, size=7):
    """这段字画出来有多宽，毫米（画一下、量、再擦掉）。"""
    probe = put(ax, 0, 0, text, bold=bold, size=size)
    width = probe.get_window_extent(ax.figure.canvas.get_renderer()).width / ax.figure.dpi / MM
    probe.remove()
    return width


def box(ax, x0, y0, x1, y1, look, line_width=0.9, corner=1.5):
    """圆角的框，四个数是左、下、右、上（毫米）；look 是 LOOKS 里的名字或者 (底色, 边的颜色)。"""
    face, edge = LOOKS[look] if isinstance(look, str) else look
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=f"round,pad=0,rounding_size={corner}", fc=face, ec=edge,
                                lw=line_width, zorder=1))


def heading(ax, x0, y1, title, path, number=None):
    """大框左上角的标题（粗体）和它下面一行的路径（灰）；number 是阶段的编号，画成标题前的小圆。"""
    x = x0 + PAD_LEFT
    if number is not None:
        ax.add_patch(Circle((x + 1.6, y1 - 3.7), 1.9, fc=INK, ec="none", zorder=5))
        put(ax, x + 1.6, y1 - 3.75, str(number), bold=True, colour="white", ha="center", middle=True)
        x += 5.0
    put(ax, x, y1 - 3.7, title, bold=True, size=8)
    put(ax, x0 + PAD_LEFT, y1 - 7.4, path, colour=GREY)


def file_rows(ax, x0, y, entries, pitch):
    """一列“文件名（粗体） + 它管的事”，说明都从同一个横坐标开始；从 y 往下排，每个文件隔 pitch 毫米。返回 {文件名: 那一行的 y}。"""
    x = x0 + PAD_LEFT
    name_width = max(width_mm(ax, name, bold=True) for name, role, entry in entries if not role.startswith("\n")) + 1.8
    where = {}
    for name, role, entry in entries:
        where[name] = y
        put(ax, x, y, name, bold=True)
        if entry:
            ax.plot([x - 1.5], [y - 0.1], marker=">", ms=3.0, color=INK, mew=0, zorder=6)
        # 说明以换行开头的（文件名太长的那一行）：说明另起一行，和文件名左对齐
        lines = role.split("\n")
        for k, line in enumerate(lines):
            if line:
                put(ax, x if role.startswith("\n") else x + name_width, y - k * TEXT_LINE, line)
        y -= pitch + (len(lines) - 1) * TEXT_LINE
    return where


def stacked_rows(ax, x0, y, entries, gap):
    """窄框里的写法：文件名（粗体）一行，说明在它下面；两个文件之间多空 gap 毫米。返回 {文件名: 文件名那一行的 y}。"""
    where = {}
    for name, role in entries:
        where[name] = y
        put(ax, x0 + PAD_LEFT, y, name, bold=True)
        lines = role.split("\n")
        for k, line in enumerate(lines):
            put(ax, x0 + PAD_LEFT, y - (k + 1) * TEXT_LINE, line)
        y -= (len(lines) + 1) * TEXT_LINE + gap
    return where


def arrow(ax, points, dashed=False, both=False):
    """折线箭头：points 是一串拐点（毫米），箭头在最后一点；both 时第一点也有箭头。实线 = 调用，dashed = 交文件。"""
    points = [np.array(point, float) for point in points]
    ends = [(-1, -2)] + ([(0, 1)] if both else [])
    for tip, before in ends:
        along = points[tip] - points[before]
        along = along / np.linalg.norm(along)
        across = np.array([-along[1], along[0]])
        base = points[tip] - HEAD_LONG * along
        ax.add_patch(Polygon([points[tip], base + HEAD_HALF * across, base - HEAD_HALF * across], closed=True, fc=LINE, ec="none", zorder=5))
        points[tip] = base + 0.2 * along   # 线只画到箭头的底边里面一点，不从箭头尖上露出来
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=LINE, lw=0.8, ls=(0, (3.2, 2.0)) if dashed else "-", solid_capstyle="butt", solid_joinstyle="miter",
            dash_capstyle="butt", zorder=4)


def half_box(ax, x0, y0, x1, y1, command, environment, lines):
    """闭环的一半：白底小框，第一行 = 命令，第二行 = 在哪个环境里跑，下面一条一行它做的事。"""
    box(ax, x0, y0, x1, y1, ("#FFFFFF", LOOKS["planner"][1]), line_width=0.7, corner=1.0)
    put(ax, x0 + 2.2, y1 - 3.3, command, bold=True)
    put(ax, x0 + 2.2, y1 - 6.6, environment, colour=GREY)
    for k, line in enumerate(lines):
        put(ax, x0 + 2.2, y1 - 10.6 - 3.3 * k, "\u2022 " + line)


def legend(ax, y):
    """最下面一行的图例：实线、虚线、入口的小三角、工程外面的框。"""
    x = 2.0
    arrow(ax, [(x, y), (x + 9, y)])
    x += 10.5
    text = "calls (uses the other file's code)"
    put(ax, x, y, text)
    x += width_mm(ax, text) + 6.0
    arrow(ax, [(x, y), (x + 9, y)], dashed=True)
    x += 10.5
    text = "passes files"
    put(ax, x, y, text)
    x += width_mm(ax, text) + 6.0
    ax.plot([x + 1.0], [y - 0.1], marker=">", ms=3.0, color=INK, mew=0, zorder=6)
    x += 3.2
    text = "started from the command line"
    put(ax, x, y, text)
    x += width_mm(ax, text) + 6.0
    box(ax, x, y - 1.5, x + 5.0, y + 1.5, "outside", line_width=0.7, corner=0.6)
    put(ax, x + 6.5, y, "outside this project")


def figure(out_dir):
    """画模块和调用关系图，存成 OUT_DIR/fig_module_map（PNG + PDF）。"""
    use_style()
    fig = plt.figure(figsize=(WIDTH_MM * MM, HEIGHT_MM * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH_MM)
    ax.set_ylim(0, HEIGHT_MM)
    ax.axis("off")

    # 各个大框的左、右（毫米）和上、下
    left_x0, left_x1 = 1.5, 45.5
    main_x0, datagen_x1, model_x0, right_x1 = 57.0, 112.0, 126.0, 181.5
    upper_y0, upper_y1 = 101.5, 157.5
    lower_y0, lower_y1 = 23.5, 81.5
    simulator_y0, tracker_x0, tracker_y1 = 120.5, 15.0, 115.5

    # 最上面一条：设置文件
    box(ax, left_x0, 161.5, right_x1, 168.5, "strip", line_width=0.7)
    put(ax, left_x0 + PAD_LEFT, 165.0, "Settings", bold=True, size=8)
    put(ax, left_x0 + PAD_LEFT + width_mm(ax, "Settings", bold=True, size=8) + 2.5, 165.0,
        "configs/*.json: every command is started with one of these files (chip, discs, simulator, model and planner settings)")

    # 第一行左：工程外面的仿真器和跟踪程序
    box(ax, left_x0, simulator_y0, left_x1, upper_y1, "outside")
    heading(ax, left_x0, upper_y1, "Simulator", "microbubble/, a separate project")
    file_rows(ax, left_x0, upper_y1 - 12.2, SIMULATOR, 3.6)
    box(ax, tracker_x0, upper_y0, left_x1, tracker_y1, "outside")
    heading(ax, tracker_x0, tracker_y1, "Cluster tracker", "experiment project")
    put(ax, tracker_x0 + PAD_LEFT, tracker_y1 - 11.1, "bubble_tracker.py", bold=True)

    # 第一行中：造样本
    box(ax, main_x0, upper_y0, datagen_x1, upper_y1, "datagen")
    heading(ax, main_x0, upper_y1, "Sample generation", "worldmodel/datagen", number=1)
    datagen = file_rows(ax, main_x0, upper_y1 - 12.2, DATAGEN, 4.6)

    # 第一行右：响应模型
    box(ax, model_x0, upper_y0, right_x1, upper_y1, "model")
    heading(ax, model_x0, upper_y1, "Response model", "worldmodel/model", number=2)
    model = file_rows(ax, model_x0, upper_y1 - 12.2, MODEL, 3.8)

    # 第二行左：血管环境
    box(ax, left_x0, lower_y0, left_x1, lower_y1, "vessel")
    heading(ax, left_x0, lower_y1, "Vessel environment", "worldmodel/vessel")
    vessel = stacked_rows(ax, left_x0, lower_y1 - 12.2, VESSEL, 3.4)

    # 第二行右：规划和控制
    box(ax, main_x0, lower_y0, right_x1, lower_y1, "planner")
    heading(ax, main_x0, lower_y1, "Planning and control", "worldmodel/planner", number=3)
    file_rows(ax, main_x0, lower_y1 - 12.2,
              (("closed_loop.py", "closed-loop task: the two commands below take turns, one control step each", True),), 4.0)
    half_y0, half_y1 = 42.0, 65.5
    simulate_x0, simulate_x1, control_x0, control_x1 = main_x0 + 3.5, main_x0 + 51.0, right_x1 - 50.5, right_x1 - 3.0
    half_box(ax, simulate_x0, half_y0, simulate_x1, half_y1, "closed_loop.py simulate", "simulator Python environment", SIMULATE_HALF)
    half_box(ax, control_x0, half_y0, control_x1, half_y1, "closed_loop.py control", "PyTorch environment", CONTROL_HALF)
    middle = (simulate_x1 + control_x0) / 2
    arrow(ax, [(simulate_x1, 57.5), (control_x0, 57.5)], dashed=True)
    put(ax, middle, 59.6, "candidates", ha="center")
    arrow(ax, [(control_x0, 48.5), (simulate_x1, 48.5)], dashed=True)
    put(ax, middle, 50.6, "chosen action", ha="center")
    file_rows(ax, main_x0, 37.6, PLANNER_LEFT, 3.8)
    file_rows(ax, main_x0 + 65.0, 37.6, PLANNER_RIGHT, 3.8)
    put(ax, main_x0 + PAD_LEFT, 26.0, "Tests and studies of earlier rounds, not on this path: trap.py, transport.py, loosen.py, search.py "
        "and 13 more", colour=GREY)

    # 最下面一条：画图程序、工具、结果文件夹
    for x0, x1, title, text in ((left_x0, 65.0, "Figures", "worldmodel/figures: about 70 scripts, shared style.py"),
                                (68.0, 120.0, "Tools", "tools/: retrain_unit.sh, sync_to_github.py"),
                                (123.0, right_x1, "Results", "data/, models/, figures/ (dated folders)")):
        box(ax, x0, 9.0, x1, 19.0, "strip", line_width=0.7)
        put(ax, x0 + PAD_LEFT, 16.1, title, bold=True, size=8)
        put(ax, x0 + PAD_LEFT, 12.2, text)

    # 造样本 → 仿真器：调用仿真器的几个文件接到同一条竖线上，再一个箭头进仿真器的框
    bus_x, callers = 52.0, ("starts.py", "helmet.py", "simulate.py", "vibration.py", "chip.py")
    for name in callers:
        ax.plot([main_x0, bus_x], [datagen[name]] * 2, color=LINE, lw=0.8, solid_capstyle="butt", zorder=4)
    ax.plot([bus_x] * 2, [datagen[callers[0]], datagen[callers[-1]]], color=LINE, lw=0.8, solid_capstyle="projecting", zorder=4)
    arrow(ax, [(bus_x, datagen["simulate.py"]), (left_x1, datagen["simulate.py"])])
    # camera.py → 跟踪程序
    arrow(ax, [(main_x0, datagen["camera.py"]), (left_x1, datagen["camera.py"])])

    # 造样本和响应模型之间：样本文件（虚线）交给 data.py；data.py 调用 samples.py（实线）
    arrow(ax, [(datagen_x1, datagen["samples.py"] - 0.8), (121.3, datagen["samples.py"] - 0.8), (121.3, model["data.py"] - 0.8),
               (model_x0, model["data.py"] - 0.8)], dashed=True)
    arrow(ax, [(model_x0, model["data.py"] + 0.8), (117.7, model["data.py"] + 0.8), (117.7, datagen["samples.py"] + 0.8),
               (datagen_x1, datagen["samples.py"] + 0.8)])
    put(ax, 123.7, (datagen["samples.py"] + model["data.py"]) / 2 - 0.8, "samples", ha="center", middle=True, rotation=90)

    # 两行之间的竖箭头，说明写在箭头右边
    centre_y = (lower_y1 + upper_y0) / 2
    arrow(ax, [(8.0, lower_y1), (8.0, simulator_y0)])
    arrow(ax, [(34.0, lower_y1), (34.0, centre_y), (62.0, centre_y), (62.0, upper_y0)], both=True)
    put(ax, 39.5, centre_y + 3.6, "generate.py and lumen.py\ncall each other", ha="center", middle=True)
    arrow(ax, [(69.0, lower_y1), (69.0, upper_y0)])
    put(ax, 70.5, centre_y, "simulate calls\ngenerate.py, designed.py,\nhelmet.py, chip.py", middle=True)
    arrow(ax, [(104.5, upper_y0), (104.5, lower_y1)])
    put(ax, 106.0, centre_y, "designed.py and\ngenerate.py call\npits.py, pairs.py", middle=True)
    arrow(ax, [(132.0, lower_y1), (132.0, upper_y0)])
    put(ax, 133.5, centre_y, "control calls\nnet.py, shape_net.py,\ndata.py", middle=True)
    arrow(ax, [(163.0, upper_y0), (163.0, lower_y1)], dashed=True)
    put(ax, 164.5, centre_y, "trained\nmodel\n(3 seeds)", middle=True)

    # 血管环境和规划、控制之间：闭环调用 lumen.py；force_account.py 调用规划和造样本的程序
    arrow(ax, [(main_x0, vessel["lumen.py"]), (left_x1, vessel["lumen.py"])])
    arrow(ax, [(left_x1, vessel["force_account.py"]), (main_x0, vessel["force_account.py"])])

    legend(ax, 4.0)
    style.save(fig, out_dir, "fig_module_map")
    plt.close(fig)


if __name__ == "__main__":
    figure(*sys.argv[1:])
