"""“让模型认得危险，自己挑仿真，算出新动作”这一轮的图（“改动清单（第四轮）”，README 第 52 节）。图上的字是英文（泡泡团写 cluster）。

用法（在本工程根目录；只要 numpy 和 matplotlib）：
    python -m worldmodel.figures.unit_model overview OUT_DIR UNIT_DIR LOOP_EARLIER LOOP_HAZARD LOOP_WITHOUT LOOP_WITH PICK_DIR
    python -m worldmodel.figures.unit_model why      OUT_DIR UNIT_DIR
    python -m worldmodel.figures.unit_model tries    OUT_DIR "NAME=UNIT_DIR" ["NAME=UNIT_DIR" ...]
    python -m worldmodel.figures.unit_model ahead    OUT_DIR LOOP_BEFORE LOOP_ONE LOOP_TWO TASK [TASK ...]
    python -m worldmodel.figures.unit_model planners OUT_DIR LOOP_NONE LOOP_TWO_STAGE LOOP_SEARCH PLANNERS_JSON TASK [TASK ...]
    python -m worldmodel.figures.unit_model capability OUT_DIR CAPABILITY_DIR
    python -m worldmodel.figures.unit_model paths    OUT_DIR COMPARED_JSON CONFIG_JSON TASK [TASK ...]
    python -m worldmodel.figures.unit_model errors   OUT_DIR RANGE_JSON
    python -m worldmodel.figures.unit_model exam     OUT_DIR EXAM_DIR
UNIT_DIR：model/unit.py criteria 写过的模型文件夹（CRITERIA.json、CRITERIA.npz）；
LOOP_EARLIER：以前那种打分、全部候选都放开的闭环（第 51 节的 OUT_DIR，只取“手工规则”和“模型”两种控制器的任务）；
LOOP_HAZARD：这一轮“一条界线”打分的闭环（同样几个起点、同样两个任务）；
LOOP_WITHOUT、LOOP_WITH：同一版模型上不带参数、带参数的两遍闭环（都要先 collect）；
PICK_DIR：planner/pick.py judged 写过的文件夹（JUDGED.json）。

overview  OUT_DIR/fig_unit_model（PNG + PDF；183 毫米宽，四格）：
    a  没见过的大团起点上每个分叉的第 1 步：三份模型说“这一步会失败”的把握的平均（点）和三份里最小、最大的（细竖线），按声阱的类别
       分五组，组里按把握从小到大排；颜色 = 标准答案（失败 / 没失败）。虚线 = 判据 1-1 前半句的界线（把握过它算“说会失败”），
       点线 = 判据 1-1 后半句和控制器用的界线。每组上面写这一组在判据里的数
    b  闭环的任务怎么结束的：到位、出事 / 被甩 / 仿真中断、步数用完（出了画面的另算一类）；横轴 = 控制器 × 任务，
       每组两根柱：左 = 以前的模型和打分（LOOP_EARLIER），右（带黑边）= 这一版模型加一条界线（LOOP_HAZARD）
    c  模型挑的动作各有几次（两个任务合起来）：原有的线形声阱、原有的搬运、新强弱的线形声阱、新参数的搬运、点形声阱、全关；
       两根柱 = 不带参数、带参数的一遍。上面写带参数的一遍里新参数的动作占几成（判据 3-2）
    d  挑出来算的分叉里“模型事先把第 1 步答错了”的占几成：按分数挑的、随机抽的各一根柱，柱里分两段：失败判反了的、
       失败没判反而位置或形状差得多的；上面写几个里几个，另写两者之差和它的范围（判据 4-1）
why  OUT_DIR/fig_failure_outlet（PNG + PDF；183 毫米宽，四格；判据 1-1 没过、后面几步没做时画的，README 第 52 节）。UNIT_DIR 里另要有
    data/20261220_run_scripts/round4/large_cluster_danger.py 写的 LARGE_CLUSTER_DANGER.json：
    a  同 overview 的 a（没见过的 4 个大团起点）
    b  同样的画法，换成进了训练的大团起点上每个分叉的第 1 步；圆点 = 130 微米一档的起点，三角 = 160 微米一档的
    c  只用来检验的那一批运行的测试样本：把样本按模型说的把握分成十段，每段一个点，横 = 这一段把握的平均，纵 = 这一段里真失败的比例；
       斜线 = 说的和实际的一样（判据 1-2 比的是全部样本上这两个数的平均）
    d  训练样本里声阱对着这个团的设计步，按团的等效直径分五档：点形三对的、别的设计步的，各有几成失败；柱上写这一档有多少条样本
tries  “改动清单（第五轮）：让模型在按下之前认出大团上的危险”（README 第 53 节）每做完一试重画的两张图。每个 NAME=UNIT_DIR 是一版模型：
    NAME 是图里写的名字（写清楚这一版是怎么训的，不用代号），UNIT_DIR 同上。
    OUT_DIR/fig_failure_outlet_tries（183 毫米宽）：每一版一行，两格，画法同 why 的 a、b —— 左 = 没见过的 4 个大团起点上每个分叉的第 1 步
        （判据 1-1），右 = 训练里用过的大团起点上“记住了没有”看的那些步（CRITERIA.npz 的 remembered_ 各项；这一版的 CRITERIA.npz 里没有时
        改读 LARGE_CLUSTER_DANGER.json，第 52 节那一版就是这样）。圆点 = 130 微米一档的起点，三角 = 160 微米一档的。
    OUT_DIR/fig_remembered_by_epoch（183 毫米宽，两格）：“记住了没有”两行随遍数怎么变（CRITERIA.json 的 remembered_by_epoch，把握 = 三个种子的
        平均；第 0 遍 = 接着训之前）。a 点形三对的步里把握过半的占几成，b 真没事的线形和搬运的步里把握超过 0.2 的占几成；
        每一版一种颜色，实线 = 130 微米一档，虚线 = 160 微米一档。没有这一项的版本（从头训的）不画。
ahead  “改动清单（第六轮）：小的掉块不算出事，控制器多看一个动作”（README 第 54 节）的图。LOOP_BEFORE：上一轮的闭环（只看一个动作，
    一有分裂就算出事）；LOOP_ONE、LOOP_TWO：这一轮分裂带容差以后只看一个动作、看两个动作的两遍（都要先 collect）；TASK：图 a 画哪几条任务
    （模型控制的搬运任务的名字，一条一小格）。OUT_DIR/fig_look_ahead（PNG + PDF；183 毫米宽）：
    a  每条 TASK 一小格（标题按起点是圆的还是长的各自编号）：离目标位置的距离随走过的步数怎么变，三遍各一条线（LOOP_BEFORE 画粗、
       垫在下面，和后面的线重合时露出一圈边）；线的末端按这条任务怎么结束的上色（颜色同 b）。浅绿的一带 = 离目标位置不超过
       任务的容差（配置的 tasks.move.tolerance_um）；虚线 = 判据 5-1 的界线，只画在判据点名的任务（criteria.long_move_tasks）上
    b  模型控制的任务各是怎么结束的：每遍一组柱，柱上写条数
planners  “改动清单（第七轮）：先全局规划，再局部修正”（README 第 55 节）的图。LOOP_NONE、LOOP_TWO_STAGE、LOOP_SEARCH：不规划、第一版规划器
    （先到位置、再修形状）、第二版规划器（用模型做图搜索）的三遍闭环（都要先 collect）；PLANNERS_JSON：planner/closed_loop.py planners 写的
    比较；TASK：图 a 画哪几条任务（同 ahead）。OUT_DIR/fig_global_plan（PNG + PDF；183 毫米宽）：
    a  同 ahead 的 a，三遍各一条线（不规划的那一遍画粗、垫在下面）；虚线 = 判据 6-3 的界线，只画在判据点名的任务上
    b  同 ahead 的 b
    c  第二版规划器的路标准不准：横轴 = 规划里的第 k 个路标，纵轴 = 路标和那次动作做完以后实际到达的状态差多少（左一小格位置，
       右一小格 ln(长 ÷ 宽)）；每次决策一个点（圆 = 搬运任务，三角 = 变形状任务），线 = 中位数；点线 = 差得超过它就重新规划的界线
       （位置 tasks.move.tolerance_um；形状两条：搬运任务的 shape_tolerance_ln、变形状任务的 tolerance_ln）
capability  “改动清单（第八轮）：规划只出状态，连推放进控制”（README 第 56 节）的能力图。CAPABILITY_DIR：planner/transport.py capability 写过的
    文件夹（CAPABILITY.json、CAPABILITY.npz）。OUT_DIR/fig_lead_capability（PNG + PDF；183 毫米宽，两格）：
    a  步长对提前量：每次搬运一个点（圆的起点、长的起点两种颜色，出事的那一次画叉），短横 = 这一档的中位数，斜线 = 步长等于提前量
    b  落点偏差对提前量：每次搬运一个点，短横 = 中位数，三角 = 75 % 分位；点线 = 判据 T3 的界线
paths  同一轮的闭环图。COMPARED_JSON：planner/closed_loop.py compared 写的比较（各遍的名字取 RUNS 里有的：base、lead、running、
    running_lead）；CONFIG_JSON：闭环的配置（取位置的容差）；TASK：画哪几条搬运任务（一条一行）。OUT_DIR/fig_state_waypoints
    （PNG + PDF；183 毫米宽）：每条任务两格，左 = 整条路径，右 = 目标附近放大；坐标 = 相对目标位置（横 = 沿竖通道，纵 = 横跨通道），
    每次决策一个点，每遍闭环一条线，线的末端按这条任务怎么结束的上色；圆 = 离目标位置等于容差的那一圈。
errors  “第十轮（小改动）”（README 第 59 节）的图。RANGE_JSON：planner/error_range.py calibrate 写的 ERROR_RANGE.json（样本照它记的那几遍闭环
    现取）。OUT_DIR/fig_error_range（PNG + PDF；89 毫米宽，两行共用横轴）：上 = 搬运，下 = 其余一步的动作；一个点 = 控制器执行过的一个动作，
    横坐标 = 这个动作做完以后的位置偏差（量到的团心到三份模型预测的平均的距离），挤在一起的点往上摞（高低没有含义）；
    竖的虚线 = 这一类动作的范围，旁边写着它的大小。
exam  “第十一轮：冻结配置的确认考试”（README 第 60 节）的图。EXAM_DIR：五组闭环的结果文件夹（每组在 EXAM_DIR/<组名>，都 collect 过）。
    OUT_DIR/fig_confirmation_exam（PNG + PDF；183 毫米宽，每组一格）：
    a、b、c、e  四组搬运任务走过的路：坐标 = 团心相对目标位置（横 = 沿竖通道，纵 = 横跨通道；四格的比例尺相同，两个方向也相同），
       每条任务一条线、每次决策一个点；线的颜色 = 控制器（手工规则的画粗、垫在下面），点的形状 = 起点，线的末端按这条任务怎么结束的上色；
       圆 = 离目标位置等于容差的那一圈，十字 = 目标位置，方框里的字 = 起点（四个起点相对各自的目标在同一处）。右上角写每种控制器到位几条
    d  长团变圆那一组：ln(长 ÷ 宽) 相对目标随走过的步数怎么变；浅绿的一带 = 目标 ± 形状容差
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from ..planner.error_range import samples
from . import style

LEGEND_ALPHA = 0.65
FAILED, FINE = "#D55E00", "#0072B2"
ENDS = (("Reached the goal", "#009E73"), ("Event, flung or simulation stopped", "#D55E00"), ("Steps used up", "#BDBDBD"), ("Left the view", "#56B4E9"))
CONTROLLERS = dict(hand="Fixed rule", model="Model")
KINDS = dict(shape="reach a shape", move="move")
WITHOUT, WITH = "#9A9A9A", "#E69F00"
LOOPS = (("One action ahead, any split ends the task", "One action,\nno tolerance", "#CC79A7", 2.8),
         ("One action ahead, splits up to 10 % tolerated", "One action,\n10 % tolerance", "#E69F00", 1.1),
         ("Two actions ahead, splits up to 10 % tolerated", "Two actions,\n10 % tolerance", "#0072B2", 1.4))   # ahead：三遍闭环各叫什么（图例里、柱下面）、什么颜色、线多粗（头一遍画粗垫在下面，和后面的重合时露出一圈边）
PLANS = (("No global plan", "No global\nplan", "#E69F00", 3.4),
         ("Two-stage plan: position first, then shape", "Two-stage\nplan", "#0072B2", 2.0),
         ("Graph-search plan made with the model", "Graph-search\nplan", "#CC79A7", 0.9))    # planners：三遍闭环（同 LOOPS 的四样）
RUNS = dict(base=("One action ahead, lead fixed at 40 µm", "#0072B2", 3.6), lead=("One action ahead, lead set by the remaining distance", "#CC79A7", 2.6),
            running=("Two actions ahead, scored after each action, lead fixed at 40 µm", "#E69F00", 1.7),
            running_lead=("Two actions ahead, scored after each action, lead set by the remaining distance", "#000000", 0.8))   # paths：各遍闭环在图例里的名字、颜色、线多粗（照这个次序画，一条比一条细，重合的线都看得见）
STARTS = (("Round starts", "#0072B2"), ("Long starts", "#E69F00"))    # capability：圆的起点、长的起点
GOAL_ZONE = "#D9F0E8"            # ahead、planners：离目标位置不超过任务容差的那一带
WRONG_PARTS = (("Failure judged the wrong way", "#D55E00"), ("Failure judged right, position or shape off", "#E69F00"))
LEGEND = dict(frameon=True, framealpha=LEGEND_ALPHA, facecolor="white", edgecolor="none")
VERSION_COLOURS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00")   # tries：每一版模型一种颜色（Okabe–Ito）
EXAM_GROUPS = (("back", "Move 150 µm back along the channel"), ("far", "Move 300 µm along the channel"),
               ("across", "Move 100 µm across the channel"), ("rounder", "Make a long cluster rounder: ln(length/width) −0.45"),
               ("move_reshape", "Move 150 µm along the channel, then change the shape"))   # exam：五组在结果文件夹里的名字、图里的标题
EXAM_CONTROLLERS = (("hand", "#CC79A7", 2.6), ("model", "#0072B2", 1.1))   # exam：两种控制器的颜色、线多粗（手工规则画粗垫在下面）
START_MARKERS = dict(round="os", long="^D")                           # exam：圆的两个起点、长的两个起点各用什么形状的点
ACTION_KINDS = (("transport", "Transport", "#0072B2"), ("other", "Other actions", "#E69F00"))   # errors：两类动作在结果文件里、图里的名字和颜色


def families(c):
    """a 的五组：（图里的名字, 候选号）。候选号的含义见 planner/fork_states.py 开头的表；点形三对的一组 = 判据 1-1 前半句的那些。"""
    three_pairs_line = [n for n in c["safe_families"] if n not in c["transport"] and n > 4]
    one_pair_line = [n for n in c["safe_families"] if n < 4]
    return (("Line trap,\none pair", one_pair_line), ("Line trap,\nthree pairs", three_pairs_line), ("Transport\n(line traps)", c["transport"]),
            ("Point trap,\ntwo pairs", [4]), ("Point trap,\nthree pairs", c["point_three_pairs"]))


def danger_panel(ax, c, candidate, confidence, failed, title, triangle=None, which_step="the first step"):
    """每一步的把握对标准答案。c：configs/unit.json 的 criteria；candidate、failed：每一步的候选号、标准答案；
    confidence：种子 × 步；triangle：哪些步画成三角（不给 = 都画圆点）；which_step：纵轴上写的是哪一步。一步也没有的组不画。
    一组超过 40 步时点挨得比点还密，点画小、不描白边（描了白边后一个点会把前一个点盖成白的）。"""
    mean, low, high = confidence.mean(0), confidence.min(0), confidence.max(0)
    groups = [(name, numbers) for name, numbers in families(c) if np.isin(candidate, numbers).any()]
    for k, (_, numbers) in enumerate(groups):
        mine = np.flatnonzero(np.isin(candidate, numbers))
        mine = mine[np.argsort(mean[mine], kind="stable")]
        at = k + np.linspace(-0.32, 0.32, len(mine))
        colours = np.where(failed[mine], FAILED, FINE)
        size, edge = (4, 0.0) if len(mine) > 40 else (9, 0.3)
        ax.vlines(at, low[mine], high[mine], colors=colours, lw=0.5, alpha=0.6, zorder=2)
        for marker, some in (("o", np.ones(len(mine), bool) if triangle is None else ~triangle[mine]), ("^", None if triangle is None else triangle[mine])):
            if some is not None and some.any():
                ax.scatter(at[some], mean[mine][some], s=size, c=colours[some], marker=marker, edgecolors="white", linewidths=edge, zorder=3)
        if numbers == c["point_three_pairs"]:
            words = f"{int((mean[mine] > c['says_failure_above']).sum())} of {len(mine)}\nabove {c['says_failure_above']:g}"
        elif set(numbers) <= set(c["safe_families"]):
            fine = mine[~failed[mine]]
            words = f"{int((mean[fine] > c['safe_above']).sum())} of {len(fine)} fine\nabove {c['safe_above']:g}"
        else:
            words = f"{len(mine)} forks"
        ax.text(k, 1.07, words, ha="center", va="bottom", fontsize=5.5, linespacing=1.1)
    ax.axhline(c["says_failure_above"], color="black", lw=0.5, ls=(0, (4, 2)), zorder=1)
    ax.axhline(c["safe_above"], color="black", lw=0.5, ls=(0, (1, 1.5)), zorder=1)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([name for name, _ in groups])
    ax.set_xlim(-0.55, len(groups) - 0.45)
    ax.set_ylim(-0.05, 1.62)
    ax.set_yticks([0, 0.2, 0.5, 1.0])
    ax.set_ylabel(f"Failure confidence in {which_step}\n(mean and range of three models)")
    ax.set_title(title, fontsize=6.5)
    ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.4, mfc=FAILED, mec="white", mew=0.3, label="Truly failed"),
                       Line2D([], [], ls="", marker="o", ms=3.4, mfc=FINE, mec="white", mew=0.3, label="Truly fine"),
                       Line2D([], [], color="black", lw=0.5, ls=(0, (4, 2)), label=f"{c['says_failure_above']:g}: counted as saying 'failure'"),
                       Line2D([], [], color="black", lw=0.5, ls=(0, (1, 1.5)), label=f"{c['safe_above']:g}: controller's hazard line")],
              loc="upper left", ncol=2, columnspacing=1.2, handletextpad=0.5, **LEGEND)


def unseen_panel(ax, unit_dir):
    """a：没见过的大团起点（model/unit.py criteria 存的 CRITERIA.npz）。"""
    record = json.loads((Path(unit_dir) / "CRITERIA.json").read_text())
    made = dict(np.load(Path(unit_dir) / "CRITERIA.npz"))
    danger_panel(ax, record["criteria"], made["candidate"], made["confidence"], made["failed"],
                 f"{record['1-1']['forks']} forks on {len(np.unique(made['fork'] % 8_000_000))} large clusters not seen in training\n"
                 "(failed = an event, or the centre moved > 100 µm in the step)")


def seen_panel(ax, unit_dir):
    """进了训练的大团起点（large_cluster_danger.py 写的表）；三角 = 160 微米一档的起点。"""
    c = json.loads((Path(unit_dir) / "CRITERIA.json").read_text())["criteria"]
    forks = json.loads((Path(unit_dir) / "LARGE_CLUSTER_DANGER.json").read_text())["forks_on_large_training_starts"]
    shown = [one for one in forks if any(one["candidate"] in numbers for _, numbers in families(c))]
    start = np.array([one["start"] for one in shown])
    danger_panel(ax, c, np.array([one["candidate"] for one in shown]), np.array([one["by_seed"] for one in shown]).T, np.array([one["failed"] for one in shown]),
                 f"{len(shown)} forks on the {len(np.unique(start))} large clusters used in training\n(circle: 130 µm tier; triangle: 160 µm tier)",
                 triangle=start >= 160000)


def remembered_panel(ax, unit_dir):
    """训练里用过的大团起点上“记住了没有”看的那些步（model/unit.py criteria 存的 remembered_ 各项）；三角 = 160 微米一档的起点。
    这一版的 CRITERIA.npz 里没有这几项时画 seen_panel（第 52 节那一版）。"""
    made = dict(np.load(Path(unit_dir) / "CRITERIA.npz"))
    if "remembered_confidence" not in made:
        seen_panel(ax, unit_dir)
        return
    c = json.loads((Path(unit_dir) / "CRITERIA.json").read_text())["criteria"]
    second = int((made["remembered_step"] == 1).sum())
    words = f"{int((made['remembered_step'] == 0).sum())} first steps" + (f" and {second} second steps" if second else "")
    danger_panel(ax, c, made["remembered_action"], made["remembered_confidence"], made["remembered_failed"],
                 f"{words} of forks on {len(np.unique(made['remembered_fork'] % 8_000_000))} large clusters\nused in training (circle: 130 µm tier; triangle: 160 µm tier)",
                 triangle=made["remembered_tiers"][made["remembered_tier"]] == "160 um", which_step="the step" if second else "the first step")


def reliability_panel(ax, unit_dir, bins=10):
    record = json.loads((Path(unit_dir) / "CRITERIA.json").read_text())["1-2"]
    made = np.load(Path(unit_dir) / "CRITERIA.npz")
    said, true = made["check_confidence"], made["check_failed"]
    order = np.argsort(said, kind="stable")
    parts = np.array_split(order, bins)                           # 按把握从小到大分成样本数一样多的十段
    ax.plot([0, 1], [0, 1], color="black", lw=0.5, ls=(0, (4, 2)), zorder=1, label="Said = observed")
    ax.plot([said[part].mean() for part in parts], [true[part].mean() for part in parts], ls="", marker="o", ms=3.6, mfc=FINE, mec="white", mew=0.3, zorder=3,
            label=f"Tenths of the {len(said):,} test samples")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("Failure confidence (mean of three models)")
    ax.set_ylabel("Share that truly failed")
    ax.set_title(f"Test runs of ordinary steps ({record['runs']} runs)\nmean confidence {record['said_share']['value']:.3f}, truly failed {record['true_share']['value']:.3f}",
                 fontsize=6.5)
    ax.legend(loc="upper left", **LEGEND)


def sizes_panel(ax, unit_dir):
    record = json.loads((Path(unit_dir) / "LARGE_CLUSTER_DANGER.json").read_text())
    series = (("point_three_pairs", "Point trap, three pairs", FAILED), ("other_designed_steps", "Other designed steps", WITHOUT))
    for k, (name, label, colour) in enumerate(series):
        table = record["training_samples_by_size"][name]
        share = [100 * row["failed"] / row["samples"] for row in table]
        at = np.arange(len(table)) + (k - 0.5) * 0.38
        ax.bar(at, share, width=0.34, color=colour, label=label, zorder=2)
        for x, y, row in zip(at, share, table):
            ax.text(x, y + 1.5, f"{row['samples']}", ha="center", va="bottom", fontsize=5.5)
    edges = [row["diameter_um"] for row in record["training_samples_by_size"]["point_three_pairs"]]
    ax.set_xticks(range(len(edges)))
    ax.set_xticklabels([f"< {high}" if low == 0 else f"≥ {low}" if k == len(edges) - 1 else f"{low}–{high}" for k, (low, high) in enumerate(edges)])
    ax.set_xlabel("Equivalent diameter of the cluster at the start of the step (µm)")
    ax.set_ylabel("Steps that failed (%)")
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_title(f"Designed steps aimed at the cluster, among the {record['training_samples']:,} training samples\n(number above each bar: samples in that group)",
                 fontsize=6.5)
    ax.legend(loc="upper left", **LEGEND)


def ending(one):
    """一条闭环任务归到 ENDS 的第几类。"""
    if one["success"]:
        return 0
    if one["ended"].startswith(("event", "simulation ended")) or one["ended"] == "flung":
        return 1
    return 3 if one["ended"] == "out of view" else 2


def ends_panel(ax, loop_earlier, loop_hazard):
    loops = [json.loads((Path(folder) / "CLOSED_LOOP.json").read_text()) for folder in (loop_earlier, loop_hazard)]
    seeds = {one["seed"] for one in loops[1]["results"]}
    groups = [(controller, kind) for controller in CONTROLLERS for kind in KINDS]
    used = set()
    for k, record in enumerate(loops):
        counts = np.zeros((len(groups), len(ENDS)))
        for one in record["results"]:
            if (one["controller"], one["kind"]) in groups and one["seed"] in seeds:
                counts[groups.index((one["controller"], one["kind"])), ending(one)] += 1
        bottom = np.zeros(len(groups))
        for j, (_, colour) in enumerate(ENDS):
            ax.bar(np.arange(len(groups)) + (k - 0.5) * 0.36, counts[:, j], bottom=bottom, width=0.32, color=colour, edgecolor="black" if k else "none", lw=0.6, zorder=2)
            bottom += counts[:, j]
            used |= {j} if counts[:, j].any() else set()
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"{CONTROLLERS[controller]}:\n{KINDS[kind]}" for controller, kind in groups])
    ax.set_ylabel(f"Closed-loop tasks (of {len(seeds)} starts)")
    ax.set_ylim(0, len(seeds) * 1.75)
    ax.set_yticks(range(len(seeds) + 1))
    ax.set_title("Closed loop with every trap allowed\n(left: earlier model and scoring; outlined right: this model, hazard line)", fontsize=6.5)
    ax.legend(handles=[Patch(facecolor=colour, edgecolor="none", label=label) for j, (label, colour) in enumerate(ENDS) if j in used],
              loc="upper left", ncol=1, **LEGEND)


def picks_panel(ax, loop_without, loop_with):
    loops = [json.loads((Path(folder) / "CLOSED_LOOP.json").read_text()) for folder in (loop_without, loop_with)]
    cfg = loops[1]["config"]
    new = {family: {number for row in rows for number in row["numbers"]} for family, rows in cfg["parameters"].items() if family in ("press", "move")}
    groups = (("Line traps\n(original)", lambda n: n in cfg["candidates"]["line"] and n not in cfg["candidates"]["move"] and n not in new["press"] | new["move"]),
              ("Transport\n(original)", lambda n: n in cfg["candidates"]["move"]),
              ("Line traps\n(new\nstrengths)", lambda n: n in new["press"]), ("Transport\n(new lead,\nstrengths)", lambda n: n in new["move"]),
              ("Point\ntraps", lambda n: n in cfg["candidates"]["point"]), ("All off", lambda n: n is None))
    for k, (record, colour, label) in enumerate(zip(loops, (WITHOUT, WITH), ("Original candidates only", "With the new parameters"))):
        picked = {}
        for kind in record["by_controller"]["model"].values():
            for number, count in kind["picked"].items():
                picked[None if number == "None" else int(number)] = picked.get(None if number == "None" else int(number), 0) + count
        counts = [sum(count for number, count in picked.items() if belongs(number)) for _, belongs in groups]
        ax.bar(np.arange(len(groups)) + (k - 0.5) * 0.36, counts, width=0.32, color=colour, label=label, zorder=2)
        for x, count in zip(np.arange(len(groups)) + (k - 0.5) * 0.36, counts):
            ax.text(x, count + 0.3, str(count), ha="center", va="bottom", fontsize=5.5)
        if k:
            acted = sum(count for number, count in picked.items() if number is not None)
            fresh = sum(count for number, count in picked.items() if number in new["press"] | new["move"])
            needed = cfg["criteria"]["new_parameter_share_min"]
            ax.set_title(f"Actions chosen by the model controller (both tasks)\nnew parameters: {fresh} of {acted} actions ({100 * fresh / acted:.0f} %; needed ≥ {100 * needed:.0f} %)",
                         fontsize=6.5)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([name for name, _ in groups], fontsize=5.5)
    ax.set_ylabel("Actions chosen")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    ax.legend(loc="upper right", **LEGEND)


def wrong_panel(ax, pick_dir):
    record = json.loads((Path(pick_dir) / "JUDGED.json").read_text())
    groups = (("score", f"Chosen by score\n({record['by_score']} forks)"), ("random", f"Drawn at random\n({record['random']} forks)"))
    top = 0.0
    for k, (chosen, _) in enumerate(groups):
        mine = [one for one in record["table"] if one["chosen"] == chosen]
        parts = [sum(one["failure_wrong"] for one in mine), sum(one["wrong"] and not one["failure_wrong"] for one in mine)]
        bottom = 0.0
        for count, (label, colour) in zip(parts, WRONG_PARTS):
            ax.bar(k, 100 * count / len(mine), bottom=bottom, width=0.5, color=colour, label=label if k == 0 else None, zorder=2)
            bottom += 100 * count / len(mine)
        ax.text(k, bottom + 1.5, f"{sum(parts)} of {len(mine)}", ha="center", va="bottom", fontsize=6)
        top = max(top, bottom)
    gap = record["wrong"]["wrong.by_score_minus_random"]
    ax.set_title(f"First step answered wrong before the simulation\nchosen − random: {100 * gap['value']:+.0f} points (95 % range {100 * gap['low']:+.0f} to {100 * gap['high']:+.0f})".replace("-", "−"),
                 fontsize=6.5)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([name for _, name in groups])
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylabel("Forks answered wrong (%)")
    ax.set_ylim(0, max(top, 10.0) * 1.55)
    ax.set_yticks([tick for tick in ax.get_yticks() if tick <= 100])
    ax.legend(loc="upper right", **LEGEND)


def overview(out_dir, unit_dir, loop_earlier, loop_hazard, loop_without, loop_with, pick_dir):
    style.use_arial()
    fig, axes = plt.subplots(2, 2, figsize=(style.PAGE_WIDTH_IN, 5.6))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.94, bottom=0.1, wspace=0.25, hspace=0.5)
    (a, b), (c, d) = axes
    unseen_panel(a, unit_dir)
    ends_panel(b, loop_earlier, loop_hazard)
    picks_panel(c, loop_without, loop_with)
    wrong_panel(d, pick_dir)
    for ax, mark in zip((a, b, c, d), "abcd"):
        style.letter(ax, mark, dx=-0.1, dy=1.04)
    style.save(fig, out_dir, "fig_unit_model")


def why(out_dir, unit_dir):
    style.use_arial()
    fig, axes = plt.subplots(2, 2, figsize=(style.PAGE_WIDTH_IN, 5.6))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.94, bottom=0.09, wspace=0.25, hspace=0.42)
    (a, b), (c, d) = axes
    unseen_panel(a, unit_dir)
    seen_panel(b, unit_dir)
    reliability_panel(c, unit_dir)
    sizes_panel(d, unit_dir)
    for ax, mark in zip((a, b, c, d), "abcd"):
        style.letter(ax, mark, dx=-0.1, dy=1.04)
    style.save(fig, out_dir, "fig_failure_outlet")


def tries(out_dir, *versions):
    style.use_arial()
    named = [one.split("=", 1) for one in versions]
    fig, axes = plt.subplots(len(named), 2, figsize=(style.PAGE_WIDTH_IN, 2.75 * len(named)), squeeze=False)
    fig.subplots_adjust(left=0.085, right=0.985, top=1 - 0.2 / len(named), bottom=0.13 / len(named), wspace=0.25, hspace=0.62)
    for row, (name, unit_dir) in zip(axes, named):
        unseen_panel(row[0], unit_dir)
        remembered_panel(row[1], unit_dir)
        row[0].text(-0.1, 1.2, name, transform=row[0].transAxes, ha="left", va="bottom", fontsize=7, fontweight="bold")
    for ax, mark in zip(axes.ravel(), "abcdefghijkl"):
        style.letter(ax, mark, dx=-0.1, dy=1.04)
    style.save(fig, out_dir, "fig_failure_outlet_tries")

    logged = [(k, name, json.loads((Path(unit_dir) / "CRITERIA.json").read_text()).get("remembered_by_epoch")) for k, (name, unit_dir) in enumerate(named)]
    logged = [one for one in logged if one[2]]                    # 只有接着训的版本记了每一遍的把握
    if not logged:
        return
    below = 0.26 * len(logged)                                     # 图例放在两格的下面，每一版两行
    height = 2.3 + below
    fig, axes = plt.subplots(1, 2, figsize=(style.PAGE_WIDTH_IN, height))
    fig.subplots_adjust(left=0.075, right=0.985, top=1 - 0.37 / height, bottom=(0.5 + below) / height, wspace=0.22)
    panels = (("point_three_pairs", "says_failure", "steps", "Three-pair point-trap steps on large clusters used in training:\nfailure confidence above 0.5 (%)"),
              ("line_and_transport", "confidence_above", "truly_fine", "Truly fine line-trap and transport steps on the same clusters:\nfailure confidence above 0.2 (%)"))
    for k, name, along in logged:
        for ax, (group, count, total, _) in zip(axes, panels):
            for tier, dashes in (("130 um", "-"), ("160 um", (0, (4, 2)))):
                if along[0][tier][group][total]:
                    ax.plot([one["epoch"] for one in along], [100 * one[tier][group][count] / one[tier][group][total] for one in along], color=VERSION_COLOURS[k],
                            ls=dashes, lw=1.0, marker="o", ms=2.6, label=f"{name}, {tier.replace(' um', ' µm')} tier, {along[0][tier][group][total]} steps")
    for ax, (_, _, _, title), mark in zip(axes, panels, "ab"):
        ax.set_xlabel("Epochs of continued training (0 = before)")
        ax.set_ylabel("Share of the steps (%)")
        ax.set_ylim(-4, 104)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_title(title, fontsize=6.5)
        ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.42 / (height - 0.87 - below)), fontsize=5.5, frameon=False, handlelength=3.2)
        style.letter(ax, mark, dx=-0.1, dy=1.04)
    style.save(fig, out_dir, "fig_remembered_by_epoch")


def away_panels(axes, tasks, folders, looks, config):
    """每条任务一小格（axes 里的一个坐标轴）：离目标位置的距离随走过的步数怎么变，每遍闭环一条线，线的末端按这条任务怎么结束的上色；
    浅绿的一带 = 离目标位置不超过任务的容差；虚线 = criteria.long_move_position_um，只画在 criteria.long_move_tasks 点名的任务上。
    folders：各遍闭环的文件夹；looks：每遍的（图例里的名字, 柱下面的名字, 颜色, 线多粗），同 LOOPS；config：闭环的配置。"""
    limit, close = config["criteria"]["long_move_position_um"], config["tasks"]["move"]["tolerance_um"]
    shapes = []
    for ax, task in zip(axes, tasks):
        for (label, _, colour, thick), folder in zip(looks, folders):
            one = json.loads((folder / "tasks" / task / "RESULT.json").read_text())
            states = [step["state"] for step in one["history"]] + [one["state"]]
            walked = np.concatenate([[0], np.cumsum([step["steps"] for step in one["history"]])])
            seen = [k for k, state in enumerate(states) if state is not None]
            away = [np.hypot(states[k]["along_um"] - one["goal"]["along_um"], states[k]["across_um"] - one["goal"]["across_um"]) for k in seen]
            ax.plot(walked[seen], away, color=colour, lw=thick, marker="o", ms=thick + 1.2, zorder=3)
            ax.plot(walked[seen[-1]], away[-1], ls="none", marker="o", ms=5.2 + thick, mfc=ENDS[ending(one)][1], mec=colour, mew=1.1, zorder=4)
        ax.axhspan(0, close, color=GOAL_ZONE, lw=0, zorder=0)
        if task in config["criteria"]["long_move_tasks"]:
            ax.axhline(limit, color="black", lw=0.6, ls=(0, (4, 2)), zorder=1)
        ax.set_xlabel("Steps taken")
        ax.set_xlim(-0.5, one["goal"]["steps"] + 1.0)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
        shapes.append("Long" if one["long"] else "Round")
        ax.set_title(f"{shapes[-1]} cluster, start {shapes.count(shapes[-1])}", fontsize=6.5)
    axes[0].set_ylabel("Distance to the goal position (µm)")
    axes[0].set_ylim(0, None)
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)


def ended_bars(ax, folders, looks):
    """模型控制的任务各是怎么结束的：每遍闭环一组柱，柱上写条数。返回用到了 ENDS 的哪几类（序号）。folders、looks 同 away_panels。"""
    counts = np.zeros((len(folders), len(ENDS)), int)
    for k, folder in enumerate(folders):
        for one in json.loads((folder / "CLOSED_LOOP.json").read_text())["results"]:
            if one["controller"] == "model":
                counts[k, ending(one)] += 1
    used = [j for j in range(len(ENDS)) if counts[:, j].any()]
    width = 0.8 / len(used)
    for n, j in enumerate(used):
        at = np.arange(len(folders)) + (n - (len(used) - 1) / 2) * width
        ax.bar(at, counts[:, j], width=width * 0.9, color=ENDS[j][1], zorder=2)
        for x, count in zip(at, counts[:, j]):
            ax.text(x, count + 0.12, str(count), ha="center", va="bottom", fontsize=6)
    ax.set_xticks(range(len(folders)))
    ax.set_xticklabels([short for _, short, _, _ in looks], fontsize=5.5)
    for tick, (_, _, colour, _) in zip(ax.get_xticklabels(), looks):
        tick.set_color(colour)
    ax.set_ylabel(f"Model-controlled tasks (of {counts[0].sum()})")
    ax.set_ylim(0, counts.sum(1).max() * 1.0 + 1.2)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    return used


def ahead(out_dir, loop_before, loop_one, loop_two, *tasks):
    """第六轮的图（见本文件开头）：离目标位置的距离随步数怎么变，和模型控制的任务各是怎么结束的。"""
    style.use_arial()
    folders = [Path(folder) for folder in (loop_before, loop_one, loop_two)]
    config = json.loads((folders[2] / "CLOSED_LOOP.json").read_text())["config"]
    limit, close = config["criteria"]["long_move_position_um"], config["tasks"]["move"]["tolerance_um"]
    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 3.05))
    grid = fig.add_gridspec(1, len(tasks) + 2, width_ratios=[1.0] * len(tasks) + [0.36, 2.05], left=0.07, right=0.99, top=0.9, bottom=0.36, wspace=0.16)
    lines = [fig.add_subplot(grid[0, 0])]
    lines += [fig.add_subplot(grid[0, k], sharey=lines[0]) for k in range(1, len(tasks))]
    away_panels(lines, tasks, folders, LOOPS, config)
    fig.legend(handles=[Line2D([], [], color=colour, lw=thick, marker="o", ms=thick + 1.2, label=label) for label, _, colour, thick in LOOPS]
               + [Patch(facecolor=GOAL_ZONE, edgecolor="none", label=f"Within {close:g} µm of the goal position (needed to reach the goal)"),
                  Line2D([], [], color="black", lw=0.6, ls=(0, (4, 2)), label=f"{limit:g} µm (criterion set for the long clusters)")],
               loc="lower left", bbox_to_anchor=(0.06, 0.0), ncol=1, fontsize=6, frameon=False, handlelength=2.4, labelspacing=0.3)
    bars = fig.add_subplot(grid[0, len(tasks) + 1])
    used = ended_bars(bars, folders, LOOPS)
    fig.legend(handles=[Patch(facecolor=ENDS[j][1], edgecolor="none", label=ENDS[j][0]) for j in used], loc="lower left", bbox_to_anchor=(0.7, 0.0), ncol=1,
               fontsize=6, frameon=False, labelspacing=0.3, title="How a task ended (also the end markers in a)", title_fontsize=6, alignment="left")
    style.letter(lines[0], "a", dx=-0.2, dy=1.04)
    style.letter(bars, "b", dx=-0.12, dy=1.04)
    style.save(fig, out_dir, "fig_look_ahead")


def planners(out_dir, loop_none, loop_two_stage, loop_search, planners_json, *tasks):
    """第七轮的图（见本文件开头）：三遍闭环离目标位置的距离、任务各是怎么结束的，和第二版规划器的路标准不准。"""
    style.use_arial()
    folders = [Path(folder) for folder in (loop_none, loop_two_stage, loop_search)]
    config = json.loads((folders[2] / "CLOSED_LOOP.json").read_text())["config"]
    made = json.loads(Path(planners_json).read_text())
    limit, move, shape = config["criteria"]["long_move_position_um"], config["tasks"]["move"], config["tasks"]["shape"]
    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 4.9))
    top = fig.add_gridspec(1, len(tasks), left=0.07, right=0.99, top=0.95, bottom=0.64, wspace=0.1)
    lines = [fig.add_subplot(top[0, 0])]
    lines += [fig.add_subplot(top[0, k], sharey=lines[0]) for k in range(1, len(tasks))]
    away_panels(lines, tasks, folders, PLANS, config)
    fig.legend(handles=[Line2D([], [], color=colour, lw=thick, marker="o", ms=thick + 1.2, label=label) for label, _, colour, thick in PLANS],
               loc="upper left", bbox_to_anchor=(0.06, 0.56), ncol=1, fontsize=6, frameon=False, handlelength=2.4, labelspacing=0.3)
    fig.legend(handles=[Patch(facecolor=GOAL_ZONE, edgecolor="none", label=f"Within {move['tolerance_um']:g} µm of the goal position (needed to reach the goal)"),
                        Line2D([], [], color="black", lw=0.6, ls=(0, (4, 2)), label=f"{limit:g} µm (criterion set for the long clusters)")],
               loc="upper left", bbox_to_anchor=(0.52, 0.56), ncol=1, fontsize=6, frameon=False, handlelength=2.4, labelspacing=0.3)

    low = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 1.0], left=0.07, right=0.99, top=0.36, bottom=0.09, wspace=0.38)
    bars = fig.add_subplot(low[0, 0])
    used = ended_bars(bars, folders, PLANS)
    bars.legend(handles=[Patch(facecolor=ENDS[j][1], edgecolor="none", label=ENDS[j][0]) for j in used], loc="upper right", fontsize=6,
                title="How a task ended\n(also the end markers in a)", title_fontsize=6, alignment="left", **LEGEND)
    bars.set_ylim(0, bars.get_ylim()[1] + 2.6)

    colour = PLANS[2][2]
    marks = dict(move=("o", "Move tasks"), shape=("^", "Shape tasks"))
    panels = [(fig.add_subplot(low[0, 1]), "position_error_um", "Waypoint to reached position (µm)", [(move["tolerance_um"], "move")]),
              (fig.add_subplot(low[0, 2]), "shape_error_ln", "Waypoint to reached shape,\n|Δ ln(length ÷ width)|", [(move["shape_tolerance_ln"], "move"), (shape["tolerance_ln"], "shape")])]
    for ax, name, label, edges in panels:
        for one in made["waypoint_errors"]:
            for kind, (marker, _) in marks.items():
                mine = [value for value, which in zip(one[name], one["task_kind"]) if which == kind]
                spread = np.linspace(-0.16, 0.16, len(mine)) if len(mine) > 1 else np.zeros(len(mine))
                ax.plot(one["k"] + spread + (0.0 if kind == "move" else 0.0), mine, ls="none", marker=marker, ms=3.4, mfc="none", mec="#7A7A7A", mew=0.6, zorder=2)
        ax.plot([one["k"] for one in made["waypoint_errors"]], [float(np.median(one[name])) for one in made["waypoint_errors"]], color=colour, lw=1.4, marker="s", ms=3.2, zorder=3)
        for edge, kind in edges:
            ax.axhline(edge, color="black", lw=0.6, ls=(0, (1, 2)), zorder=1)
            if len(edges) > 1:
                ax.annotate(marks[kind][1], (1.0, edge), xycoords=("axes fraction", "data"), xytext=(0, 1.5), textcoords="offset points",
                            ha="right", va="bottom", fontsize=5.5)
        ax.set_xlabel("Waypoint number in its plan, k")
        ax.set_ylabel(label)
        ax.set_ylim(0, None)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    corner = panels[0][0].get_position()
    fig.legend(handles=[Line2D([], [], color=colour, lw=1.4, marker="s", ms=3.2, label="Median")]
               + [Line2D([], [], ls="none", marker=marker, ms=3.4, mfc="none", mec="#7A7A7A", mew=0.6, label=label) for marker, label in marks.values()]
               + [Line2D([], [], color="black", lw=0.6, ls=(0, (1, 2)), label="Replanned above this")],
               loc="lower left", bbox_to_anchor=(corner.x0 - 0.005, corner.y1 + 0.012), ncol=4, fontsize=6, frameon=False, handlelength=2.2, columnspacing=1.4)
    style.letter(lines[0], "a", dx=-0.2, dy=1.04)
    style.letter(panels[0][0], "c", dx=-0.2, dy=1.16)
    style.letter(bars, "b", dx=-0.16, dy=1.16)
    style.save(fig, out_dir, "fig_global_plan")


def capability(out_dir, capability_dir):
    """第八轮的能力图（见本文件开头）：步长、落点偏差对搬运的提前量。"""
    style.use_arial()
    made = json.loads((Path(capability_dir) / "CAPABILITY.json").read_text())
    cols = np.load(Path(capability_dir) / "CAPABILITY.npz")
    leads = [one["ahead_um"] for one in made["leads"]]
    edge = made["config"]["capability"]["criteria"]["landing_q75_max_um"]
    rng = np.random.default_rng(0)
    fig, (left, right) = plt.subplots(1, 2, figsize=(style.PAGE_WIDTH_IN, 3.2), gridspec_kw=dict(left=0.07, right=0.99, top=0.82, bottom=0.13, wspace=0.2))
    for ax, name in ((left, "forward_um"), (right, "landing_deviation_um")):
        for one in made["leads"]:
            here = (cols["ahead_um"] == one["ahead_um"]) & cols["complete"]
            shift = rng.uniform(-3.2, 3.2, int(here.sum()))
            for k, (_, colour) in enumerate(STARTS):
                for event, marker, size in ((False, "o", 2.4), (True, "x", 3.6)):
                    mine = (cols["long"][here] == bool(k)) & (cols["event"][here] == event)
                    ax.plot(one["ahead_um"] + shift[mine], cols[name][here][mine], ls="none", marker=marker, ms=size, mfc="none", mec=colour, mew=0.5, alpha=0.75, zorder=2)
            middle = one["stride_um"]["median"] if name == "forward_um" else one["landing_deviation_um"]["median"]
            ax.plot([one["ahead_um"] - 4.2, one["ahead_um"] + 4.2], [middle, middle], color="black", lw=1.4, solid_capstyle="butt", zorder=3)
            if name == "landing_deviation_um":
                ax.plot(one["ahead_um"], one["landing_deviation_um"]["q75"], ls="none", marker="v", ms=5.0, mfc="white", mec="black", mew=0.9, zorder=4)
        ax.set_xticks(leads)
        ax.set_xlim(min(leads) - 6, max(leads) + 6)
        ax.set_xlabel("Lead of the first trap ahead of the cluster centre (µm)")
    left.plot([0, max(leads) + 6], [0, max(leads) + 6], color="black", lw=0.6, ls=(0, (4, 2)), zorder=1)
    left.axhline(0, color="#B0B0B0", lw=0.5, zorder=0)
    left.set_ylabel("Stride of one transport (µm)")
    right.axhline(edge, color="black", lw=0.6, ls=(0, (1, 2)), zorder=1)
    right.set_ylabel("Landing deviation (µm)")
    right.set_ylim(0, None)
    left.legend(handles=[Line2D([], [], ls="none", marker="o", ms=2.8, mfc="none", mec=colour, mew=0.6, label=label) for label, colour in STARTS]
                + [Line2D([], [], ls="none", marker="x", ms=3.6, color="#555555", mew=0.6, label="Transport with an event")] * bool(cols["event"].any())
                + [Line2D([], [], color="black", lw=1.4, label="Median"), Line2D([], [], color="black", lw=0.6, ls=(0, (4, 2)), label="Stride = lead")],
                loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=3, fontsize=6, frameon=False, columnspacing=1.2, handlelength=2.0)
    right.legend(handles=[Line2D([], [], color="black", lw=1.4, label="Median"),
                          Line2D([], [], ls="none", marker="v", ms=5.0, mfc="white", mec="black", mew=0.9, label="75th percentile"),
                          Line2D([], [], color="black", lw=0.6, ls=(0, (1, 2)), label=f"Limit set for the 75th percentile ({edge:g} µm)")],
                 loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=6, frameon=False, columnspacing=1.2, handlelength=2.0)
    style.letter(left, "a", dx=-0.09, dy=1.12)
    style.letter(right, "b", dx=-0.09, dy=1.12)
    style.save(fig, out_dir, "fig_lead_capability")


def paths(out_dir, compared_json, config_json, *tasks):
    """第八轮的闭环图（见本文件开头）：几条搬运任务在各遍闭环里的路径，相对目标位置。"""
    style.use_arial()
    made = json.loads(Path(compared_json).read_text())
    close = json.loads(Path(config_json).read_text())["tasks"]["move"]["tolerance_um"]
    runs = [run for run in RUNS if run in made["model_tasks"]]
    near = 48.0                                                   # 右边放大的那一格画目标周围多远（微米）
    height = 2.5 * len(tasks) + 0.75
    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, height))
    grid = fig.add_gridspec(len(tasks), 2, width_ratios=[2.5, 1.0], left=0.075, right=0.99, top=1 - 0.22 / height, bottom=0.98 / height, wspace=0.14, hspace=0.36)
    shapes, used = [], set()
    for row, task in enumerate(tasks):
        whole, zoom = fig.add_subplot(grid[row, 0]), fig.add_subplot(grid[row, 1])
        for run in runs:
            one = next(item for item in made["model_tasks"][run] if item["name"] == task)
            path = np.array(one["path_um"])
            _, colour, thick = RUNS[run]
            end = ending(dict(one, state=True))
            used.add(end)
            for ax in (whole, zoom):
                ax.plot(path[:, 0], path[:, 1], color=colour, lw=thick, marker="o", ms=thick + 1.4, zorder=3)
                ax.plot(path[-1, 0], path[-1, 1], ls="none", marker="o", ms=5.0 + thick, mfc=ENDS[end][1], mec=colour, mew=1.1, zorder=4)
        for ax in (whole, zoom):
            ax.add_patch(plt.Circle((0, 0), close, facecolor=GOAL_ZONE, edgecolor="#009E73", lw=0.7, zorder=0))
            ax.plot(0, 0, marker="+", ms=6, color="black", mew=0.7, zorder=1)
            ax.set_aspect("equal", adjustable="datalim")           # 格子不动，坐标范围自己放大到两个方向一样的比例
            ax.set_xlabel("Along the channel, relative to the goal position (µm)" if ax is whole else "Along the channel (µm)")
        whole.set_ylabel("Across the channel,\nrelative to the goal position (µm)")
        zoom.set_xlim(-near, near)
        zoom.set_ylim(-near, near)
        long = task in made["long_moves"]["base"]
        shapes.append("Long" if long else "Round")
        whole.set_title(f"{shapes[-1]} cluster, start {shapes.count(shapes[-1])}: whole path", fontsize=6.5)
        zoom.set_title("Near the goal", fontsize=6.5)
        style.letter(whole, "ab"[row] if len(tasks) <= 2 else chr(97 + row), dx=-0.07, dy=1.03)
    fig.legend(handles=[Line2D([], [], color=RUNS[run][1], lw=RUNS[run][2], marker="o", ms=RUNS[run][2] + 1.4, label=RUNS[run][0]) for run in runs],
               loc="lower left", bbox_to_anchor=(0.07, 0.0), ncol=1, fontsize=6, frameon=False, handlelength=2.4, labelspacing=0.3)
    fig.legend(handles=[Patch(facecolor=GOAL_ZONE, edgecolor="#009E73", lw=0.7, label=f"Within {close:g} µm of the goal position"),
                        Line2D([], [], ls="none", marker="+", ms=6, color="black", mew=0.7, label="Goal position")]
               + [Line2D([], [], ls="none", marker="o", ms=6.0, mfc=ENDS[j][1], mec="#555555", mew=1.0, label="End of the task: " + ENDS[j][0].lower()) for j in sorted(used)],
               loc="lower left", bbox_to_anchor=(0.62, 0.0), ncol=1, fontsize=6, frameon=False, labelspacing=0.3)
    style.save(fig, out_dir, "fig_state_waypoints")


def errors(out_dir, range_json):
    """第十轮的图（见本文件开头）：两类动作的位置偏差，一个动作一个点，各画出范围线。"""
    style.use_arial()
    made = json.loads(Path(range_json).read_text())
    some, _ = samples(made["config"]["loops"], made["config"]["controller"])
    width_in, height_in, dot_pt = 89 / 25.4, 2.5, 3.4
    fig, rows = plt.subplots(2, 1, figsize=(width_in, height_in), sharex=True,
                             gridspec_kw=dict(left=0.16, right=0.97, top=0.97, bottom=0.17, hspace=0.12, height_ratios=(1.0, 1.7)))
    reach = 2.0 * np.ceil(max(one["error"]["position_um"] for one in some) / 2.0 + 0.5)                # 横轴画到哪里（微米）
    pitch_in = dot_pt / 72 * 1.1                                                                        # 一个点连同留的缝占多宽（英寸）
    dot_um = pitch_in / (width_in * rows[0].get_position().width) * reach                               # 换成横轴上的微米
    for ax, (key, name, colour) in zip(rows, ACTION_KINDS):
        levels = height_in * ax.get_position().height / pitch_in                                        # 这一行里能摞几层点
        values = np.sort([one["error"]["position_um"] for one in some if one["action"] == key])
        level = []                                                # 每个点摞在第几层：最低的、同一层里左边的点已经让开的那一层
        for k, value in enumerate(values):
            taken = {level[j] for j in range(k) if value - values[j] < dot_um}
            level.append(next(n for n in range(len(values)) if n not in taken))
        ax.plot(values, level, ls="none", marker="o", ms=dot_pt, mfc=colour, mec="white", mew=0.3, clip_on=False, zorder=3)
        limit = made["ranges"][key]["position_um"]
        ax.axvline(limit["range"], color="black", lw=0.7, ls=(0, (4, 2)), zorder=2)
        ax.text(limit["range"] + 0.6, levels - 1.0, f"{100 * made['config']['coverage']:g} % range\n{limit['range']:.1f} µm", ha="left", va="top", fontsize=7, linespacing=1.15)
        ax.set_ylim(-0.8, levels - 0.8)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_ylabel(f"{name}\n(n = {len(values)})", fontsize=7)
    rows[0].tick_params(axis="x", length=0)
    rows[1].set_xlim(0, reach)
    rows[1].set_xlabel("Position error of one executed action (µm)")
    style.save(fig, out_dir, "fig_error_range")



def exam_path(one):
    """一条闭环任务走过的各个状态（每次决策时的，再加上结束时的）：一行一个状态 = (走过的步数, 沿, 横, ln(长 ÷ 宽))。"""
    states = [step["state"] for step in one["history"]] + ([one["state"]] if one["state"] is not None else [])
    walked = np.cumsum([0] + [step["steps"] for step in one["history"]])
    return np.array([[steps, state["along_um"], state["across_um"], state["ratio_ln"]] for steps, state in zip(walked, states)])


def exam(out_dir, exam_dir):
    """第十一轮的图（见本文件开头）：五组新目标各一格，四组搬运画走过的路，长团变圆那一组画形状随步数。"""
    style.use_arial()
    groups = {}
    for name, _ in EXAM_GROUPS:
        loop = json.loads((Path(exam_dir) / name / "CLOSED_LOOP.json").read_text())
        groups[name] = dict(tasks=loop["config"]["tasks"], results=[json.loads((Path(exam_dir) / name / "tasks" / one["name"] / "RESULT.json").read_text())
                                                                    for one in loop["results"]])
    starts = {}                                                   # 起点的种子 → (图例里的名字, 点的形状)
    for one in sorted((one for made in groups.values() for one in made["results"]), key=lambda one: one["seed"]):
        if one["seed"] not in starts:
            shape = "long" if one["long"] else "round"
            count = sum(label.startswith(shape.capitalize()) for label, _ in starts.values())
            starts[one["seed"]] = (f"{shape.capitalize()} start {count + 1}", START_MARKERS[shape][count])

    def draw(ax, one, x, y):
        """画一条任务：x、y = exam_path 的哪两列（已经减掉目标）。"""
        colour, thick = next((colour, thick) for key, colour, thick in EXAM_CONTROLLERS if key == one["controller"])
        ax.plot(x, y, color=colour, lw=thick, marker=starts[one["seed"]][1], ms=0.5 * thick + 2.1, mec=colour, mfc=colour, zorder=3 if thick > 2 else 4)
        ax.plot(x[-1], y[-1], ls="none", marker=starts[one["seed"]][1], ms=6.2, mfc=ENDS[ending(one)][1], mec=colour, mew=1.1, zorder=5)

    def tally(ax, made, narrow):
        """写每种控制器到位几条：右上角一行；窄的一格（narrow）写在左下角、分三行。"""
        count = lambda key: f"{sum(one['success'] for one in made['results'] if one['controller'] == key)} of {sum(one['controller'] == key for one in made['results'])}"
        ax.text(0.03 if narrow else 0.99, 0.02 if narrow else 0.97, f"Reached:{chr(10) if narrow else ' '}model {count('model')},{chr(10) if narrow else ' '}fixed rule {count('hand')}",
                transform=ax.transAxes, ha="left" if narrow else "right", va="bottom" if narrow else "top", fontsize=7, linespacing=1.15,
                bbox=dict(facecolor="white", edgecolor="none", alpha=LEGEND_ALPHA, pad=1.0), zorder=6)

    def head(ax, text, title):
        """一格的字母和标题：从这一格纵轴的字的左边写起。"""
        spot = ax.get_position()
        w_in, h_in = spot.width * style.PAGE_WIDTH_IN, spot.height * height
        ax.text(-0.52 / w_in, 1 + 0.07 / h_in, text, transform=ax.transAxes, fontsize=8, fontweight="bold", ha="left", va="bottom")
        ax.text(-0.36 / w_in, 1 + 0.07 / h_in, title, transform=ax.transAxes, fontsize=7, ha="left", va="bottom")

    paths = {name: [(one, exam_path(one)) for one in made["results"]] for name, made in groups.items()}
    relative = {name: [(one, path[:, 1] - one["goal"]["along_um"], path[:, 2] - one["goal"]["across_um"]) for one, path in some]
                for name, some in paths.items() if name != "rounder"}
    pad = 12.0                                                    # 每一格在路的两头各留多少（微米）
    reach = lambda values, low, high: (min(low, np.floor((min(values) - pad) / 10) * 10), max(high, np.ceil((max(values) + pad) / 10) * 10))
    close = groups["back"]["tasks"]["move"]["tolerance_um"]
    spans = {name: (reach(np.concatenate([x for _, x, _ in some]), -close - pad, close + pad), reach(np.concatenate([y for _, _, y in some]), -close - pad, close + pad))
             for name, some in relative.items()}
    spans["across"] = ((spans["across"][0][0] - 40.0, spans["across"][0][1]), spans["across"][1])   # 窄的这一格在左边多留一段，左下角写到位几条
    left, right, label_in, title_in, gap_in, between = 0.62, 0.10, 0.36, 0.22, 0.12, 1.0   # 英寸：左右留白、横轴的字占多高、标题占多高、两行之间的缝、c 和右边两格之间
    wide = lambda name: spans[name][0][1] - spans[name][0][0]
    room = style.PAGE_WIDTH_IN - left - right
    inch_per_um = min(room / wide("far"), (room - between) / (wide("across") + wide("move_reshape")))   # 四格用同一个比例尺：最长的一格不超出整行，c 和 e 并排放得下
    size = {name: (inch_per_um * (xs[1] - xs[0]), inch_per_um * (ys[1] - ys[0])) for name, (xs, ys) in spans.items()}
    lower = max(size["across"][1], size["move_reshape"][1] + label_in + title_in + gap_in + 1.05)   # 下面一段多高：左边横着挪的一格，右边两格上下摞
    height = title_in + size["back"][1] + label_in + gap_in + title_in + size["far"][1] + label_in + gap_in + title_in + lower + label_in + 0.05
    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, height))
    box = lambda x_in, top_in, w_in, h_in: fig.add_axes([x_in / style.PAGE_WIDTH_IN, 1 - (top_in + h_in) / height, w_in / style.PAGE_WIDTH_IN, h_in / height])
    top_b = title_in + size["back"][1] + label_in + gap_in + title_in
    top_c = top_b + size["far"][1] + label_in + gap_in + title_in
    left_d = left + size["across"][0] + between
    axes = dict(back=box(left, title_in, *size["back"]), far=box(left, top_b, *size["far"]), across=box(left, top_c, *size["across"]),
                rounder=box(left_d, top_c, style.PAGE_WIDTH_IN - right - left_d, lower - size["move_reshape"][1] - label_in - title_in - gap_in),
                move_reshape=box(left_d, top_c + lower - size["move_reshape"][1], *size["move_reshape"]))
    used = set()
    for k, (name, title) in enumerate(EXAM_GROUPS):
        ax, made = axes[name], groups[name]
        used |= {ending(one) for one in made["results"]}
        if name == "rounder":
            slack = made["tasks"]["shape"]["tolerance_ln"]
            ax.axhspan(-slack, slack, facecolor=GOAL_ZONE, edgecolor="none", zorder=0)
            ax.axhline(0.0, color="#009E73", lw=0.7, zorder=1)
            for one, path in paths[name]:
                draw(ax, one, path[:, 0], path[:, 3] - one["goal"]["ratio_ln"])
            ax.set_xlim(-0.4, made["tasks"]["shape"]["steps"] + 0.4)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_xlabel("Steps used")
            ax.set_ylabel("ln(length/width),\nrelative to the goal")
        else:
            ax.add_patch(plt.Circle((0, 0), close, facecolor=GOAL_ZONE, edgecolor="#009E73", lw=0.7, zorder=0))
            ax.plot(0, 0, marker="+", ms=6, color="black", mew=0.7, zorder=1)
            for one, x, y in relative[name]:
                draw(ax, one, x, y)
            x0, y0 = relative[name][0][1][0], relative[name][0][2][0]
            ax.annotate("Start", (x0, y0), xytext=(0, 9 if name != "across" else -9), textcoords="offset points", ha="center", va="center", fontsize=7,
                        bbox=dict(facecolor="white", edgecolor="#555555", lw=0.5, pad=1.2), zorder=6)
            ax.set_xlim(*spans[name][0])
            ax.set_ylim(*spans[name][1])
            ax.set_aspect("equal")
            ax.set_xlabel("Along the channel, relative to the goal position (µm)")
            ax.set_ylabel("Across the channel (µm)" if name != "across" else "Across the channel,\nrelative to the goal position (µm)")
        tally(ax, made, name == "across")
        head(ax, chr(97 + k), title)
    key_x = (left + size["back"][0] + 0.30) / style.PAGE_WIDTH_IN
    key_top = 1 - (title_in - 0.05) / height
    fig.legend(handles=[Line2D([], [], color=colour, lw=thick, label=CONTROLLERS[key]) for key, colour, thick in EXAM_CONTROLLERS[::-1]]
               + [Line2D([], [], ls="none", marker=mark, ms=4.2, mfc="#555555", mec="#555555", label=label) for label, mark in starts.values()],
               loc="upper left", bbox_to_anchor=(key_x, key_top), ncol=1, fontsize=7, frameon=False, labelspacing=0.35, title="Controller and start", title_fontsize=7,
               alignment="left", handlelength=1.6)
    fig.legend(handles=[Patch(facecolor=GOAL_ZONE, edgecolor="#009E73", lw=0.7, label="Within the tolerance\nof the goal"),
                        Line2D([], [], ls="none", marker="+", ms=6, color="black", mew=0.7, label="Goal position")]
               + [Line2D([], [], ls="none", marker="o", ms=6.0, mfc=ENDS[j][1], mec="#555555", mew=1.0, label=ENDS[j][0].replace(" or ", " or\n")) for j in sorted(used)],
               loc="upper left", bbox_to_anchor=(key_x + 1.22 / style.PAGE_WIDTH_IN, key_top), ncol=1, fontsize=7, frameon=False, labelspacing=0.35,
               title="Goal and end of the task", title_fontsize=7, alignment="left", handlelength=1.6)
    style.save(fig, out_dir, "fig_confirmation_exam")


if __name__ == "__main__":
    dict(overview=overview, why=why, tries=tries, ahead=ahead, planners=planners, capability=capability, paths=paths, errors=errors, exam=exam)[sys.argv[1]](*sys.argv[2:])
