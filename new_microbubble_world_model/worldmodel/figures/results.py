"""现在这个模型（主要的团 + 近邻，带"混进来"出口）答得怎样、拿来挑旋钮有什么用：两张汇报用的图，第一行的画面是会动的（mp4），
另存一张停在这一步结束时的静止图（PNG + PDF）。英文，画法和配色同架构图；泡泡团在图上写 cluster。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境；不需要 PyTorch）：
    python -m worldmodel.figures.results SITE_JSON DATA_DIR OUT_DIR PLANNER_JSON TOGETHER_JSON PLANNER_TEST_DIR MODEL_DIR [MODEL_DIR ...]
PLANNER_JSON       worldmodel.figures.planner_main_clump 写的记录（规划程序在同样的案例上：随便拧、第一版模型、这个模型的几次训练）
TOGETHER_JSON      worldmodel.figures.planner_together 写的记录（几次训练一起打分时挑得怎样）
PLANNER_TEST_DIR   规划程序那次测试的文件夹；里面以 MODEL_DIR 的名字命名的子文件夹放着它挑的旋钮和仿真器照着算出来的结果
MODEL_DIR          同一种办法的几次训练，各有 worldmodel.model.check 写的 CHECK.json；第一个是"这个模型"：例子画的是它，要有 PREDICTIONS.npz
写出 OUT_DIR/fig_prediction_results、fig_planning_results（各有 mp4、PNG、PDF）和 RESULTS.json（图上的数，例子是哪几条）。
数据图每张图只留一张（最能说明结果的那一项），数都来自上面几份记录，这里不重新算。

颜色：蓝虚线 = 这一步开始时主要的团，浅蓝虚线 = 这一步开始时的近邻，绿 = 仿真器（相机画面上描的轮廓；规划图里是目标），
橙 = 模型答的，红 = 旋钮，灰 = 随便拧的旋钮。一次训练一个点，短竖线 = 几次的平均，横线 = 把测试运行整条有放回重抽得到的 95 % 范围（各记录里的）。

会动的画面：一步旋钮里相机拍的 6 张画面（隔 20.4 毫秒一张，左上角写这一步开始以后过了多久）。开头那张停 HOLD_START 拍，
中间每张 HOLD_MIDDLE 拍，结尾那张停 HOLD_END 拍，整段放 LOOPS 遍，每秒 FRAMES_PER_SECOND 拍。虚线的轮廓、橙色椭圆（模型在这一步开始时答的）
从头到尾都在；实线的轮廓跟着画面走。

fig_prediction_results（测试运行，模型没见过）：
    a  四类样本各一个例子。每一类里"看得清"的样本按"模型差多少"排，取正中间的那一条（第 50 百分位）：
           Move             主要的团变成一个团、没有近邻混进来，真实挪了 MOVE_CLEAR_UM 之间；差多少 = 答的中心离真实中心多远。
                            箭头从原来的中心出发：橙 = 模型说的挪动，绿 = 真实的挪动（放到这一步结束时才画）
           Deformation      同样的样本里长宽比变了 SHAPE_CLEAR 以上（对数之差）；差多少 = 答的长宽比和真实的差（对数）
           Neighbour joins  有近邻的泡混进来、主要的团变成一个团；差多少 = 答的面积和真实的差（对数）；混进来的近邻开始时的轮廓也画出来
           Split            主要的团裂成了几块，第二大的那块的面积至少是最大那块的 SPLIT_CLEAR 倍；差多少 = 配上的那一对的七项差别之和。
                            模型几乎不答"变多了"，这一列如实画出来
       绿色轮廓 = 画面此刻由主要的团变来的团；橙色椭圆 = 模型答的"这一步结束时"的团（把握过半的格子）
    b  只是挪动的团，模型说的挪动方向和真实方向的夹角余弦的平均（1 = 全对，0 = 瞎猜），按音调分三段和全部
fig_planning_results（规划程序那次测试：只走一步、不看反馈，目标 = 测试运行里真出现过的状态；主要的团要朝目标挪）：
    a  三个案例（主要的团要挪 EXAMPLE_MOVE_UM 之间的案例，按"这个模型挑的旋钮算完以后还差多少 ÷ 要挪多少"排，取第 25、50、75 百分位）：
       画面 = 仿真器照挑出来的旋钮算这一步时的相机画面；蓝虚线 = 开始时主要的团，绿 = 目标，橙色椭圆 = 模型以为会到的，
       蓝实线 = 实际到达的（放到这一步结束时才画）；箭头从原来的中心出发：绿 = 该挪的，蓝 = 实际挪的。右边 = 挑出来的旋钮
    b  算完这一步以后，主要的团比这一步开始时离目标更近的案例占几成（也就是比"猜它不动"更近；只看中心的位置）：随便拧的旋钮、第一版模型（四个团一起答）挑的、这个模型挑的（几次训练各一个点）、
       几次训练一起给它们各自挑的旋钮打分再选一组（事后在已经算过仿真的旋钮里选）
"""

import json
import sys
from pathlib import Path

import imageio_ffmpeg
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse

from ..datagen import helmet
from . import style
from .architecture import DIAL_HAND, KNOB, MAIN, NEIGHBOUR, SLOT, TRUTH, halo
from .batch import draw_window
from .objective import keep_bar_label_inside
from .performance import MOVE_CLEAR_UM, pick
from .planner import EXAMPLE_MOVE_UM, WINDOW_LEAST_UM, executed_run
from .planner_main_clump import per_case
from .runs import Run, walled_stem_um
from .sample_movie import DPI, FRAMES_PER_SECOND, colours_of

HERE = Path(__file__).resolve().parents[2]
WIDTH_IN, HEIGHT_IN = 7.2, 3.75  # 每英寸 DPI 个点时是 1920 × 1000 个像素
HOLD_START, HOLD_MIDDLE, HOLD_END, LOOPS = 8, 3, 12, 3
GREY = "#8C8C8C"
START_DASH = (0, (3.0, 1.6))  # 这一步开始时的轮廓画成虚线
SHAPE_CLEAR = 0.15            # 长宽比的对数变了这么多以上才当变形的例子
SPLIT_CLEAR = 0.2             # 裂出来的第二大的那块的面积至少是最大那块的这么多倍才当裂开的例子（掉下一两个泡的不算）
KINDS = (("move", "Move"), ("shape", "Deformation"), ("join", "Neighbour joins"), ("split", "Split"))
BANDS = (("direction_cosine_low", "0.1–0.3 MHz"), ("direction_cosine_mid", "0.35–0.95 MHz"), ("direction_cosine_high", "1.0–2.75 MHz"),
         ("direction_cosine", "all frequencies"))  # 音调的三段同 model.check.BANDS_MHZ
PLANNER_CASES = (25, 50, 75)  # 规划图的三个例子：按"还差多少 ÷ 要挪多少"排在第几百分位


def place(fig, x, y, w, h):
    """图上的一块坐标系，位置和大小以英寸计。"""
    return fig.add_axes([x / WIDTH_IN, y / HEIGHT_IN, w / WIDTH_IN, h / HEIGHT_IN])


def sheet(fig, key):
    """盖在整张图上的一层（单位是英寸）：图例放在最上面正中；返回这一层，用来写小图的字母。"""
    over = fig.add_axes([0, 0, 1, 1])
    over.set_xlim(0, WIDTH_IN)
    over.set_ylim(0, HEIGHT_IN)
    over.axis("off")
    over.legend(handles=key, loc="upper center", bbox_to_anchor=(WIDTH_IN / 2, HEIGHT_IN - 0.02), bbox_transform=over.transData, ncol=len(key), fontsize=7,
                handlelength=2.2, columnspacing=1.8, handletextpad=0.6, borderaxespad=0.0)
    return over


def letters(over, marks):
    for name, x, y in marks:
        over.text(x, y, name, fontsize=8, fontweight="bold", ha="left", va="bottom")


def dots(ax, row, parts, colour, side=0.17, hollow=False, marker="o", scale=1.0):
    """横着的一行：几次训练各一个点（上下错开），各带 95 % 范围；多于一次时另画一条短竖线 = 几次的平均。"""
    for dy, part in zip(np.linspace(-side, side, len(parts)) if len(parts) > 1 else [0.0], parts):
        ax.errorbar(scale * part["value"], row + dy, xerr=[[scale * (part["value"] - part["low"])], [scale * (part["high"] - part["value"])]], fmt=marker, ms=3.2,
                    color=colour, mfc="white" if hollow else colour, mew=0.7, elinewidth=0.6, zorder=3)
    if len(parts) > 1:
        ax.plot([scale * np.mean([part["value"] for part in parts])] * 2, [row - 1.9 * side, row + 1.9 * side], color=colour, lw=1.0, zorder=2)


def rows_panel(ax, names, label, limit):
    """b 图的坐标轴：一行一组，横轴是数。"""
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - 0.4, -0.6)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, limit)
    ax.set_xlabel(label, labelpad=2)


def outline_of(run, frame, ident):
    """这张画面里编号是 ident 的团的轮廓（沿, 横）。"""
    return next((along, across) for i, along, across in run.outlines(frame) if i == ident)


def window(points, reach):
    """装得下这些点、每边再留出团身那么宽的方框：（中心, 半边长），微米。"""
    return (points.min(axis=0) + points.max(axis=0)) / 2, max(np.ptp(points, axis=0).max() / 2 + 0.75 * reach + 8.0, WINDOW_LEAST_UM)


def picture(ax, run, frame, first_frame, stem, colours, centre, half):
    """一小块相机画面：colours 里的团描边（下面垫白边），左上角写这一步开始以后过了多久，字和坐标轴的名字一样大。"""
    draw_window(ax, run, frame, stem, colours, centre, half, note=f"{1e3 * (run.times_s[frame] - run.times_s[first_frame]):.0f} ms", others=False)
    keep_bar_label_inside(ax)
    for text in ax.texts:
        text.set_fontsize(7)
    for line in ax.lines:
        if line.get_color() in colours.values():
            halo(line)


def answered(ax, numbers):
    """模型答的一个团：橙色椭圆（长、宽、方向照答的数）。"""
    halo(ax.add_patch(Ellipse(numbers[:2], numbers[3], numbers[4], angle=numbers[5], fill=False, edgecolor=SLOT, lw=1.1)))


def move_arrow(ax, start, to, colour):
    ax.annotate("", xy=to, xytext=start, arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.0, mutation_scale=6, shrinkA=0, shrinkB=0))


def candidates(data, pred):
    """每一类里"看得清"的测试样本（在 PREDICTIONS.npz 里是第几条）和各自"模型差多少"：{类: (序号, 差多少)}。"""
    rows = pred["rows"]
    before, after, mask = data["before"][rows, 0], data["after"][rows], data["after_mask"][rows]
    pieces, joined, first = mask.sum(axis=1), pred["mixed_true"].sum(axis=1) > 0, mask.argmax(axis=1)
    truth = after[np.arange(len(rows)), first]  # 主要的团变成的团里排在最前面的那个（只有一个时就是它）
    slot, apart, total = np.full(len(rows), -1), np.zeros(len(rows)), np.zeros(len(rows))
    paired = pred["model_truth"] == first[pred["model_sample"]]
    slot[pred["model_sample"][paired]] = pred["model_answer"][paired]
    apart[pred["model_sample"][paired]], total[pred["model_sample"][paired]] = pred["model_apart_um"][paired], pred["model_total"][paired]
    answer = pred["numbers"][np.arange(len(rows)), np.maximum(slot, 0)]
    usable = (slot >= 0) & ~data["merge_with_other"][rows]
    ratio = lambda numbers: np.log(numbers[:, 3] / numbers[:, 4])
    moved = np.hypot(*(truth[:, :2] - before[:, :2]).T)
    areas = np.sort(np.where(mask, after[:, :, 2], 0.0), axis=1)  # 每条样本里主要的团变成的各块的面积，从小到大
    one = usable & (pieces == 1) & ~joined
    with np.errstate(divide="ignore", invalid="ignore"):  # 主要的团没留下任何团的样本这里得到没有意义的数，它们不在任何一类里
        sets = dict(move=(one & (moved > MOVE_CLEAR_UM[0]) & (moved < MOVE_CLEAR_UM[1]), apart),
                    shape=(one & (np.abs(ratio(truth) - ratio(before)) > SHAPE_CLEAR), np.abs(ratio(answer) - ratio(truth))),
                    join=(usable & (pieces == 1) & joined, np.abs(np.log(answer[:, 2] / truth[:, 2]))),
                    split=(usable & (areas[:, -2] > SPLIT_CLEAR * areas[:, -1]) & ~joined, total))
    return {kind: (np.flatnonzero(flag), miss[flag]) for kind, (flag, miss) in sets.items()}


def prediction_example(data_dir, stem, data, pred, k, kind):
    """a 图的一格。返回（draw(ax, 这一步里的第几张画面), 这条样本的几个数）。"""
    n = int(pred["rows"][k])
    run = Run(data_dir / "runs" / f"run_{data['seed'][n]:06d}")
    per, first_frame = run.frames_per_step, int(data["step"][n]) * run.frames_per_step
    answers, truths = pred["numbers"][k][pred["sure"][k] > 0.5], data["after"][n][data["after_mask"][n]]
    shown = [0] + [j for j in (1, 2, 3) if pred["mixed_true"][k, j - 1] > 0.5]  # 起点画出来的团：主要的团，和真的混进来的近邻
    start = data["before"][n, shown]
    centre, half = window(np.vstack([start[:, :2], truths[:, :2], answers[:, :2]]), max(start[:, 3].max(), truths[:, 3].max(), answers[:, 3].max()))
    begun = [(outline_of(run, first_frame, int(data["before_id"][n, j])), MAIN if j == 0 else NEIGHBOUR) for j in shown]
    start_owner, ended = run.owners_at(first_frame), {int(i): TRUTH for i in data["after_id"][n][data["after_mask"][n]]}

    def draw(ax, offset):
        # 实线的轮廓：开头那张不画（就是虚线那个），中间 = 画面此刻含有主要的团的泡的团，结尾 = 样本里记的由主要的团变来的团
        live = ended if offset == per else {} if offset == 0 else dict.fromkeys(colours_of(run, first_frame + offset, start_owner, int(data["before_id"][n, 0]), ())[0], TRUTH)
        picture(ax, run, first_frame + offset, first_frame, stem, live, centre, half)
        for outline, colour in begun:
            halo(ax.plot(*outline, color=colour, lw=0.9, ls=START_DASH)[0])
        for numbers in answers:
            answered(ax, numbers)
        if kind == "move":
            if offset == per:
                move_arrow(ax, start[0, :2], truths[0, :2], TRUTH)
            move_arrow(ax, start[0, :2], answers[0, :2], SLOT)  # 模型说的挪动多半比真实的短，画在上面两条都看得见

    return draw, dict(kind=kind, dataset_row=n, seed=int(data["seed"][n]), step=int(data["step"][n]) + 1, tone_MHz=float(data["tone_Hz"][n] / 1e6),
                      true_clusters_after=int(len(truths)), answered_clusters=int(len(answers)), window_half_um=float(half))


def planner_example(data_dir, stem, folder, plans, judged, executed, k):
    """规划图 a 的一个案例。返回（draw(ax, 这一步里的第几张画面), 这个案例的几个数）。"""
    seed, step, slot, clump = int(plans["seed"][k]), int(plans["step"][k]), int(judged["main"][k]), int(judged["clump"][k])
    run = Run(data_dir / "runs" / f"run_{seed:06d}")
    s, per, first_frame = run.samples, run.frames_per_step, step * run.frames_per_step
    start, goal = s["before"][step, clump], s["after"][step, slot]
    done, outcome = executed_run(run, folder / "executions" / f"case_{k:03d}_planner")  # 仿真器照挑出来的旋钮算的这一步
    mine = executed["planner_after_mask"][k] & (executed["planner_after_from"][k][:, clump] > 0)
    got = executed["planner_after"][k, judged["planner_main_pair"][k, slot]]
    pair = judged["planner_believed_main_pair"][k, slot]
    believed = plans["planner_answer"][k][plans["planner_weight"][k].argmax()][pair] if pair >= 0 else None  # 模型最看好的那种假设里配给目标的那个格子
    centre, half = window(np.array([start[:2], goal[:2], got[:2]] + ([believed[:2]] if believed is not None else [])), max(start[3], goal[3], got[3]))
    begun, wanted = outline_of(run, first_frame, int(s["before_id"][step, clump])), outline_of(run, first_frame + per, int(s["after_id"][step, slot]))
    reached = {int(i): MAIN for i in outcome["after_id"][mine]}

    def draw(ax, offset):
        picture(ax, done, first_frame + offset, first_frame, stem, reached if offset == per else {}, centre, half)
        halo(ax.plot(*begun, color=MAIN, lw=0.9, ls=START_DASH)[0])
        halo(ax.plot(*wanted, color=TRUTH, lw=1.0)[0])
        if believed is not None:
            answered(ax, believed)
        move_arrow(ax, start[:2], goal[:2], TRUTH)
        if offset == per:
            move_arrow(ax, start[:2], got[:2], MAIN)

    return draw, dict(case=int(k), dataset_row=int(plans["row"][k]), seed=seed, step=step + 1, chosen_tone_MHz=float(plans["planner_tone_Hz"][k] / 1e6))


def play(fig, crops, per, out_dir, name):
    """把图存成动画 name.mp4：每一格从这一步开始放到结束，放 LOOPS 遍；放完以后图停在这一步结束的样子，接着存成 name.png、name.pdf。"""
    shots = [(offset, HOLD_START if offset == 0 else HOLD_END if offset == per else HOLD_MIDDLE) for offset in range(per + 1)]
    writer = FFMpegWriter(fps=FRAMES_PER_SECOND, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "16"])
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with writer.saving(fig, str(Path(out_dir) / f"{name}.mp4"), dpi=DPI):
        for _ in range(LOOPS):
            for offset, hold in shots:
                for ax, draw in crops:
                    ax.clear()
                    draw(ax, offset)
                for _ in range(hold):
                    writer.grab_frame()
    print("saved", Path(out_dir) / f"{name}.mp4")
    style.save(fig, out_dir, name)
    plt.close(fig)


def figure_prediction(data_dir, stem, data, pred, checks, out_dir):
    """fig_prediction_results。返回图上的数。"""
    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=DPI)
    over = sheet(fig, [Line2D([], [], color=MAIN, lw=1.1, ls=START_DASH, label="main cluster, start"), Line2D([], [], color=NEIGHBOUR, lw=1.1, ls=START_DASH, label="neighbour, start"),
                       Line2D([], [], color=TRUTH, lw=1.2, label="simulator"), Line2D([], [], color=SLOT, lw=1.2, label="prediction")])

    # a：四类样本各一个例子
    side, gap, top = 1.66, 0.12, HEIGHT_IN - 0.46
    left = (WIDTH_IN - 4 * side - 3 * gap) / 2
    found, cases, crops = candidates(data, pred), [], []
    for column, (kind, name) in enumerate(KINDS):
        which, miss = found[kind]
        draw, case = prediction_example(data_dir, stem, data, pred, int(which[pick(miss, 50)]), kind)
        crops.append((place(fig, left + column * (side + gap), top - side, side, side), draw))
        cases.append(dict(case, clear_samples=int(len(which)), model_miss=float(np.sort(miss)[round(0.5 * (len(miss) - 1))])))
        over.text(left + column * (side + gap) + side / 2, top + 0.035, name, fontsize=7, ha="center", va="bottom")
    bottom, tall = 0.42, 0.85
    letters(over, [("a", 0.0, top + 0.03), ("b", 0.0, bottom + tall + 0.07)])

    # b：挪动方向
    ax = place(fig, 1.20, bottom, 5.70, tall)
    for row, (name, _) in enumerate(BANDS):
        dots(ax, row, [check["moves"][name] for check in checks], SLOT)
    rows_panel(ax, [label for _, label in BANDS], "Move-direction cosine (prediction vs. simulator)", 1.0)

    play(fig, crops, 5, out_dir, "fig_prediction_results")
    return dict(a=dict(move_clear_um=list(MOVE_CLEAR_UM), shape_clear=SHAPE_CLEAR, split_clear=SPLIT_CLEAR, percentile=50, cases=cases),
                b={name: [check["moves"][name]["value"] for check in checks] for name, _ in BANDS})


def figure_planning(data_dir, stem, discs, test_dir, model_names, planner, together, out_dir):
    """fig_planning_results。返回图上的数。"""
    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=DPI)
    over = sheet(fig, [Line2D([], [], color=MAIN, lw=1.1, ls=START_DASH, label="main cluster, start"), Line2D([], [], color=TRUTH, lw=1.2, label="goal"),
                       Line2D([], [], color=MAIN, lw=1.2, label="reached (simulator)"), Line2D([], [], color=SLOT, lw=1.2, label="prediction"),
                       Line2D([], [], color=KNOB, lw=1.2, label="chosen actuation")])

    # a：三个案例
    folder = Path(test_dir) / model_names[0]
    plans, judged, executed = (np.load(folder / f"{name}.npz") for name in ("PLANS", "JUDGED", "EXECUTED"))
    mine, needed = per_case(judged, "planner"), per_case(judged, "still")["needed"]
    clear = np.flatnonzero(mine["counted"] & np.isfinite(mine["left_um"]) & (needed > EXAMPLE_MOVE_UM[0]) & (needed < EXAMPLE_MOVE_UM[1]))
    side, top, cases, crops = 1.50, HEIGHT_IN - 0.36, [], []
    for column, percent in enumerate(PLANNER_CASES):
        k = int(clear[pick(mine["ratio"][clear], percent)])
        x = 0.10 + column * 2.38
        draw, case = planner_example(data_dir, stem, folder, plans, judged, executed, k)
        crops.append((place(fig, x, top - side, side, side), draw))
        ring = place(fig, x + side, top - side / 2 - 0.46, 0.86, 0.86 * 2.8 / 2.6)
        style.dial_ring(ring, discs, plans["planner_strength"][k] > 0, plans["planner_strength"][k], plans["planner_timing_rad"][k], plans["planner_tone_Hz"][k],
                        plans["planner_stem_peak_Pa"][k])
        for hand in ring.lines:
            if hand.get_color() == DIAL_HAND:
                hand.set_color(KNOB)
        cases.append(dict(case, percentile=percent, clear_cases=int(len(clear)), needed_um=float(needed[k]), left_um=float(mine["left_um"][k])))
    bottom, tall = 0.42, 1.05
    letters(over, [("a", 0.0, top + 0.03), ("b", 0.0, bottom + tall + 0.07)])

    # b：算完这一步以后比开始时离目标更近的案例占几成
    ax = place(fig, 1.35, bottom, 5.55, tall)
    groups, mean, name = planner["groups"], together["kinds"]["with outlet"]["pools"]["picks"]["mean"], "closer_than_no_change"
    dots(ax, 0, [groups["random"][name]], GREY, scale=100.0)
    dots(ax, 1, [groups["first"][name]], SLOT, hollow=True, scale=100.0)
    dots(ax, 2, [groups[model][name] for model in model_names], SLOT, scale=100.0)
    dots(ax, 3, [mean[name]], SLOT, marker="D", scale=100.0)
    rows_panel(ax, ["random actuation", "4-cluster model", "this model", "3 trainings together"], "Cases ending closer to the goal than at the start (%)", 100.0)

    play(fig, crops, 5, out_dir, "fig_planning_results")
    return dict(a=dict(model=model_names[0], needed_move_um=list(EXAMPLE_MOVE_UM), percentiles=list(PLANNER_CASES), cases=cases),
                b=dict(random=groups["random"][name]["value"], four_cluster_model=groups["first"][name]["value"],
                       this_model=[groups[model][name]["value"] for model in model_names], trainings_together=mean[name]["value"]))


def main(site_json, data_dir, out_dir, planner_json, together_json, test_dir, *model_dirs):
    style.use_arial()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    site, data_dir, out_dir = json.loads(Path(site_json).read_text()), Path(data_dir), Path(out_dir)
    model_dirs = [Path(model_dir) for model_dir in model_dirs]
    cfg = json.loads((HERE / "configs" / "generator.json").read_text())
    stem = walled_stem_um(site, cfg)
    data, pred = np.load(data_dir / "dataset_main_clump.npz"), np.load(model_dirs[0] / "PREDICTIONS.npz")
    checks = [json.loads((model_dir / "CHECK.json").read_text()) for model_dir in model_dirs]
    record = dict(data_dir=str(data_dir.resolve()), models=[str(model_dir) for model_dir in model_dirs], test_samples=checks[0]["samples"], test_runs=checks[0]["runs"],
                  frames_per_second=FRAMES_PER_SECOND, hold_frames=dict(start=HOLD_START, middle=HOLD_MIDDLE, end=HOLD_END), loops=LOOPS)
    record["fig_prediction_results"] = figure_prediction(data_dir, stem, data, pred, checks, out_dir)
    record["fig_planning_results"] = figure_planning(data_dir, stem, helmet.load_discs(HERE / cfg["helmet"]["file"]), test_dir, [model_dir.name for model_dir in model_dirs],
                                                     json.loads(Path(planner_json).read_text()), json.loads(Path(together_json).read_text()), out_dir)
    (out_dir / "RESULTS.json").write_text(json.dumps(record, indent=1) + "\n")
    print("saved", out_dir / "RESULTS.json")


if __name__ == "__main__":
    main(*sys.argv[1:])
