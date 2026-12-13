"""现在这个响应模型的各种表现：一张总览图，和一张用测试样本的真实画面摆出来的例子图。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境；不需要 PyTorch）：
    python -m worldmodel.figures.performance SITE_JSON DATA_DIR OUT_DIR DEFORMATION_JSON FIRST_DEFORMATION_JSON SLOPE_JSON
DEFORMATION_JSON        worldmodel.figures.deformation 给现在这种训练办法写的记录；里面列着这种办法的几次训练的文件夹，
                        第一个文件夹就是"这个模型"：例子图画的是它，它里面要有 worldmodel.model.speed 写的 SPEED.json。
FIRST_DEFORMATION_JSON  同样的记录，给第一版的训练办法（总览图上的空心点）。
SLOPE_JSON              worldmodel.figures.slope 写的记录（"顺着声压斜率走"这条简单规则方向对了几成）。
每个训练文件夹里要有 worldmodel.model.check 写的 CHECK.json，"这个模型"还要有 PREDICTIONS.npz。
写出 OUT_DIR/fig_performance_overview、fig_performance_examples（PNG + PDF）和 PERFORMANCE.json（图上的数，例子是哪几条）。

颜色：绿 = 相机看到的（真实），橙 = 模型（实心 = 现在的办法，空心 = 第一版；每次训练一个点），灰 = "猜它不动"，
黑菱形 = 简单规则（a 图：顺着声压斜率走；e、f 图：只查一张"这个音调下平均怎样"的表），黑方块 = 仿真器。
误差线：把测试运行整条有放回重抽得到的 95 % 范围（各记录里的）。

fig_performance_overview（数都来自上面几份记录，这里不重新算）：
    a  只是挪动的团，模型说的挪动方向对了几成（夹角余弦的平均：1 = 全对，0 = 瞎猜）
    b  位置差的中位数：从真实的起点答一步；拿自己的答案当起点再答一步
    c  一步里挪了多远（中位数）：相机看到的，模型说的
    d  泡泡团的个数答对的样本占几成
    e  裂开（之后比之前多）、合并（之后比之前少）：按模型的把握排序的本事（1 = 真发生的全排在前面，0.5 = 瞎猜）
    f  没有分裂合并的团，每个量：模型说的变化和相机看到的变化的排序相关
    g  算一步旋钮要多久：仿真器（这批样本每条运行的 仿真用时 ÷ 步数，方块 = 中位数，线 = 第 10–90 百分位；在服务器上），
       模型（一次答一条、一次答 1024 条时平均每条；笔记本一个线程）
fig_performance_examples（"这个模型"在测试样本上；每一格是这一步结束时相机画面的一小块）：
    列  a 挪动  b 大小变化  c 裂开  d 合并  e 转向
    行  每一类里"看得清"的例子按"模型差多少"从小到大排，取排在第 10、50、90 百分位的那一条（ROWS）
    深灰虚线 = 这一步开始时相机描的轮廓（"猜它不动"就是它），绿 = 这一步结束时相机描的轮廓，
    橙色椭圆 = 模型答的团（把握过半）；c、d 两列里把握在 FAINT 到一半之间的格子也画出来（虚线，旁边写把握）。
    黑实线 = 通道侧壁。每一格的画面取得刚好装下牵涉到的团之前、之后的样子和模型给它们的答案
    （a、b、e 列：配给这个团的那个答案；c、d 列：照着这几个团答的全部；答案离得太远时画面最多放大到 WINDOW_GROWTH 倍）。
    a 列的箭头：从团原来的中心出发，绿 = 真实的挪动，橙 = 模型说的挪动。e 列的直线：团的长轴（深灰虚线 = 之前，绿 = 之后，橙 = 模型说的）。
    "看得清"和"差多少"：
        挪动      没有分裂合并的团，真实挪了 MOVE_CLEAR_UM 之间；差多少 = 模型答的中心离真实中心多远
        大小变化  同样的团，面积变了 AREA_CLEAR 以上（对数之差）；差多少 = 模型说的面积变化和真实的差
        裂开      之后比之前多的样本；差多少 = 1 − 模型对"变多了"的把握
        合并      之后比之前少、且记着"合并"的样本；差多少 = 1 − 模型对"变少了"的把握
        转向      之前扁的程度超过 ELONGATED 的团，长轴转了 TURN_CLEAR_DEG 以上；差多少 = 模型说的转角和真实的差
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse

from . import style
from .batch import draw_window, window_of
from .deformation import ELONGATED, QUANTITIES, count_confidence, quiet_clumps, turn
from .runs import Run, walled_stem_um

GREEN, ORANGE, GREY, DARK = "#009E73", "#E69F00", "#7A7A7A", "#333333"
DASH = (0, (2.5, 1.5))
KINDS = (("move", "Move"), ("size", "Size change"), ("split", "Split"), ("merge", "Merge"), ("turn", "Turn"))
ROWS = (("model close", 10), ("typical", 50), ("model far", 90))  # 每一行：按"模型差多少"排在第几百分位的例子
MOVE_CLEAR_UM = (10.0, 40.0)  # 挪了这么多的团才当挪动的例子（太小看不出来，太大一小块画面装不下）
AREA_CLEAR = 0.08             # 面积的对数变了这么多以上才当大小变化的例子（约 8 %）
TURN_CLEAR_DEG = 5.0          # 长轴转了这么多度以上才当转向的例子
FAINT = 0.15                  # c、d 两列：把握在这个数到一半之间的格子画成虚线
WINDOW_LEAST_UM = 35.0        # 一格的画面半边长最小这么多微米
WINDOW_GROWTH = 2.0           # 为了装下模型的答案，一格的画面最多放大到这么多倍


def spot(ax, x, part, scale=1.0, colour=ORANGE, hollow=False, marker="o"):
    """一个带误差线的点；part：{value, low, high}。"""
    ax.errorbar(x, scale * part["value"], yerr=[[scale * (part["value"] - part["low"])], [scale * (part["high"] - part["value"])]],
                fmt=marker, ms=2.6, color=colour, mfc="white" if hollow else colour, mew=0.6, ecolor="k", elinewidth=0.4, zorder=3)


def side_by_side(ax, x, parts, width=0.14, **how):
    """同一种办法的几次训练并排画。"""
    for part, offset in zip(parts, np.linspace(-width, width, len(parts)) if len(parts) > 1 else [0.0]):
        spot(ax, x + offset, part, **how)


def trainings(deformation_json):
    """一种训练办法的几次训练：deformation 记录里的每一项，加上那次训练的 CHECK.json。"""
    return [dict(model, check=json.loads((Path(model["model_dir"]) / "CHECK.json").read_text()))
            for model in json.loads(Path(deformation_json).read_text())["models"]]


def dig(record, keys):
    """record[keys[0]][keys[1]]…"""
    for key in keys:
        record = record[key]
    return record


def figure_overview(current, first, slope, speed, step_seconds, out_dir):
    """总览图；返回图上的数。"""
    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 4.3))
    upper = fig.add_gridspec(1, 4, left=0.075, right=0.99, top=0.89, bottom=0.62, wspace=0.62)
    lower = fig.add_gridspec(1, 3, left=0.075, right=0.99, top=0.46, bottom=0.17, wspace=0.36, width_ratios=(1, 2.45, 1.1))
    slanted = dict(rotation=40, ha="right", rotation_mode="anchor")
    of = lambda group, *keys: [dig(model, keys) for model in group]
    record = {}

    # a：方向
    ax_a = ax = fig.add_subplot(upper[0, 0])
    ax.axhline(0, color="k", lw=0.4, ls=DASH)
    record["direction_cosine"] = dict(first=of(first, "check", "moves", "direction_cosine"), current=of(current, "check", "moves", "direction_cosine"),
                                      slope_rule=slope["test"]["slope_rule"]["direction_cosine"])
    side_by_side(ax, 0, record["direction_cosine"]["first"], hollow=True)
    side_by_side(ax, 1, record["direction_cosine"]["current"])
    spot(ax, 2, record["direction_cosine"]["slope_rule"], colour="k", hollow=True, marker="D")
    ax.set_xticks(range(3), ["first version", "current", "slope rule"], **slanted)
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylim(-0.1, 1.0)
    ax.set_ylabel("Direction of the move\n(mean cosine)")

    # b：位置差，一步、两步
    ax = fig.add_subplot(upper[0, 1])
    record["position_error_um"] = {}
    for x, (name, section, model_key, still_key) in enumerate((("one_step", "one_step", "model", "still"), ("two_steps", "two_steps", "own", "still_two"))):
        part = dict(no_change=of(current, "check", section, still_key, "position_error_um"), first=of(first, "check", section, model_key, "position_error_um"),
                    current=of(current, "check", section, model_key, "position_error_um"))
        side_by_side(ax, x - 0.27, part["no_change"], width=0.07, colour=GREY)
        side_by_side(ax, x, part["first"], width=0.07, hollow=True)
        side_by_side(ax, x + 0.27, part["current"], width=0.07)
        record["position_error_um"][name] = part
    ax.set_xticks([0, 1], ["one step", "two steps"], **slanted)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, None)
    ax.set_ylabel("Position error,\nmedian (µm)")

    # c：挪了多远
    ax = fig.add_subplot(upper[0, 2])
    record["move_um"] = dict(camera=current[0]["check"]["moves"]["true_move_um"], first=of(first, "check", "moves", "model_move_um"),
                             current=of(current, "check", "moves", "model_move_um"))
    spot(ax, 0, record["move_um"]["camera"], colour=GREEN)
    side_by_side(ax, 1, record["move_um"]["first"], hollow=True)
    side_by_side(ax, 2, record["move_um"]["current"])
    ax.set_xticks(range(3), ["camera", "first version", "current"], **slanted)
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylim(0, None)
    ax.set_ylabel("Move in one step,\nmedian (µm)")

    # d：个数答对
    ax = fig.add_subplot(upper[0, 3])
    record["count_right"] = dict(no_change=current[0]["check"]["one_step"]["still"]["count_right"], first=of(first, "check", "one_step", "model", "count_right"),
                                 current=of(current, "check", "one_step", "model", "count_right"))
    spot(ax, 0, record["count_right"]["no_change"], scale=100.0, colour=GREY)
    side_by_side(ax, 1, record["count_right"]["first"], scale=100.0, hollow=True)
    side_by_side(ax, 2, record["count_right"]["current"], scale=100.0)
    ax.set_xticks(range(3), ["no change", "first version", "current"], **slanted)
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylabel("Samples with the number\nof clumps right (%)")

    # e：裂开、合并的排序本事
    ax = fig.add_subplot(lower[0, 0])
    ax.axhline(0.5, color="k", lw=0.4, ls=DASH)
    record["ranking"] = {}
    for x, key in enumerate(("more", "fewer")):
        part = dict(average_per_tone=current[0]["events"][key]["ranking_average_per_tone"], first=of(first, "events", key, "ranking"),
                    current=of(current, "events", key, "ranking"), samples=current[0]["events"][key]["samples"])
        spot(ax, x - 0.27, part["average_per_tone"], colour="k", hollow=True, marker="D")
        side_by_side(ax, x, part["first"], width=0.07, hollow=True)
        side_by_side(ax, x + 0.27, part["current"], width=0.07)
        record["ranking"][key] = part
    ax.set_xticks([0, 1], ["more clumps", "fewer clumps"], **slanted)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0.45, 1.0)
    ax.set_ylabel("Ranking by confidence\n(1 = perfect, 0.5 = chance)")

    # f：每个量的排序相关
    ax = fig.add_subplot(lower[0, 1])
    ax.axhline(0, color="k", lw=0.4, ls=DASH)
    record["rank_correlation"] = {}
    for x, name in enumerate(QUANTITIES):
        part = dict(average_per_tone=current[0]["clumps"][name]["rank_correlation_average_per_tone"], first=of(first, "clumps", name, "rank_correlation"),
                    current=of(current, "clumps", name, "rank_correlation"), clumps=current[0]["clumps"][name]["clumps"])
        ax.plot(x - 0.3, part["average_per_tone"], marker="D", ms=2.6, mfc="white", mec="k", mew=0.6, ls="none", zorder=2)
        side_by_side(ax, x - 0.03, part["first"], width=0.08, hollow=True)
        side_by_side(ax, x + 0.27, part["current"], width=0.08)
        record["rank_correlation"][name] = part
    ax.set_xticks(range(len(QUANTITIES)), QUANTITIES, **slanted)
    ax.set_xlim(-0.6, len(QUANTITIES) - 0.4)
    ax.set_ylim(-0.15, 1.0)
    ax.set_ylabel("Rank correlation of the\nchange, model vs camera")

    # g：算一步旋钮要多久
    ax = fig.add_subplot(lower[0, 2])
    alone, many = ([t for t in speed["timings"] if t["threads"] == 1 and t["samples"] == n][0] for n in (1, max(t["samples"] for t in speed["timings"])))
    low, middle, high = np.percentile(step_seconds, [10, 50, 90])
    record["seconds_per_knob_step"] = dict(simulator=dict(runs=int(len(step_seconds)), median=float(middle), percentile_10=float(low), percentile_90=float(high)),
                                           model_one_sample=alone["seconds_per_sample"], model_many=dict(samples=many["samples"], per_sample=many["seconds_per_sample"]))
    ax.errorbar(0, middle, yerr=[[middle - low], [high - middle]], fmt="s", ms=2.8, color="k", ecolor="k", elinewidth=0.4)
    ax.plot([1, 2], [alone["seconds_per_sample"], many["seconds_per_sample"]], "o", ms=2.6, color=ORANGE)
    ax.set_yscale("log")
    ax.set_ylim(5e-5, 5e1)
    ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1e0, 1e1], ["0.1 ms", "1 ms", "10 ms", "0.1 s", "1 s", "10 s"])
    ax.minorticks_off()
    ax.set_xticks(range(3), ["simulator", "model, one sample", f"model, {many['samples']} at once"], **slanted)
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylabel("Time per knob step")

    for ax, text in zip(fig.axes, "abcdefg"):
        style.letter(ax, text, dx=-0.3 * ax_a.get_position().width / ax.get_position().width)
    dot = lambda **how: Line2D([], [], marker="o", ms=2.6, mew=0.6, ls="none", **how)
    fig.legend(handles=[dot(color=GREEN, label="camera"), dot(color=ORANGE, label="model, current"), dot(color=ORANGE, mfc="white", label="model, first version"),
                        dot(color=GREY, label="no change"), Line2D([], [], marker="D", ms=2.6, mfc="white", mec="k", mew=0.6, ls="none", label="simple rule"),
                        Line2D([], [], marker="s", ms=2.8, color="k", ls="none", label="simulator")],
               loc="upper center", bbox_to_anchor=(0.53, 1.0), ncol=6, handletextpad=0.2, columnspacing=1.4, borderaxespad=0.3)
    style.save(fig, out_dir, "fig_performance_overview")
    plt.close(fig)
    return record


def answers_for(pred, n, involved, faint):
    """这条测试样本里，模型照着交给它的这几个团（involved：序号）答的、要画出来的团：（个, 8 个数）。
    一个答案照着谁：它的格子指得最多的那个团。faint 为真时把握超过 FAINT 的也算，否则只算把握过半的。"""
    return pred["numbers"][n][(pred["sure"][n] > (FAINT if faint else 0.5)) & np.isin(pred["points"][n].argmax(axis=1), involved)]


def window_for(s, step, involved, answers):
    """装得下交给模型的这几个团（involved：序号）之前、之后的样子，和模型的这几个答案（answers：个 × 8 个数）的一块画面：
    （中心 (沿, 横), 半边长），微米。为了装下答案最多把画面放大到 WINDOW_GROWTH 倍，再远的答案就落在画面外。s：这条运行的样本。"""
    centre, half = window_of(s, step, involved, least=WINDOW_LEAST_UM)
    if len(answers):
        half = min(max(half, np.abs(answers[:, :2] - centre).max() + 0.6 * answers[:, 3].max() + 5.0), WINDOW_GROWTH * half)
    return centre, half


def signed(value):
    """带正负号的整数；0 不带号。"""
    return f"{round(float(value)):+d}".replace("-", "−") if round(float(value)) else "0"


def draw_answers(ax, pred, n, faint, half):
    """模型答的团画成橙色椭圆：把握过半的实线；faint 为真时把握在 FAINT 到一半之间的也画（虚线，上方写把握）。half：画面的半边长。"""
    for sure, (along, across, _, length, width, angle, _, _) in zip(pred["sure"][n], pred["numbers"][n]):
        if sure > 0.5 or (faint and sure > FAINT):
            ax.add_patch(Ellipse((along, across), length, width, angle=angle, fill=False, edgecolor=ORANGE, lw=0.9, ls="-" if sure > 0.5 else DASH))
            if sure <= 0.5:
                ax.text(along, across - 0.5 * max(length, width) - 0.04 * half, f"{100 * sure:.0f} %", ha="center", va="bottom", fontsize=5, clip_on=True,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.6))


def pick(miss, percent):
    """按 miss 从小到大排，排在第 percent 百分位的那一个的序号。"""
    return int(np.argsort(miss, kind="stable")[round(percent / 100 * (len(miss) - 1))])


def figure_examples(data_dir, data, pred, stem, out_dir):
    """例子图；返回每一格是哪条样本、几个数。"""
    rows = pred["rows"]
    quiet, count = quiet_clumps(pred, data), count_confidence(pred, data)
    seen, said, before = quiet["seen"], quiet["said"], quiet["before"]
    far = np.hypot(seen["move along"], seen["move across"])
    flat = (before[:, 3] - before[:, 4]) / (before[:, 3] + before[:, 4])
    # 每一类：看得清的例子（挪动、大小、转向是团的序号，裂开、合并是测试样本的序号），和每个例子"模型差多少"
    clear = dict(move=np.flatnonzero((far > MOVE_CLEAR_UM[0]) & (far < MOVE_CLEAR_UM[1])), size=np.flatnonzero(np.abs(seen["area"]) > AREA_CLEAR),
                 split=np.flatnonzero(count["more"]), merge=np.flatnonzero(count["fewer"] & data["merge"][rows]),
                 turn=np.flatnonzero((flat > ELONGATED) & (np.abs(seen["long axis"]) > TURN_CLEAR_DEG)))
    miss = dict(move=quiet["apart_um"], size=np.abs(said["area"] - seen["area"]), split=1.0 - count["sure_more"], merge=1.0 - count["sure_fewer"],
                turn=np.abs(turn(said["long axis"] - seen["long axis"])))

    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 4.95))
    grid = fig.add_gridspec(len(ROWS), len(KINDS), left=0.04, right=0.995, top=0.9, bottom=0.035, wspace=0.05, hspace=0.16)
    runs, picked = {}, []
    for column, ((kind, head), tag) in enumerate(zip(KINDS, "abcde")):
        for row, (row_name, percent) in enumerate(ROWS):
            k = int(clear[kind][pick(miss[kind][clear[kind]], percent)])
            n = int(quiet["sample"][k]) if kind in ("move", "size", "turn") else k
            seed, step = int(data["seed"][rows[n]]), int(data["step"][rows[n]])
            run = runs.setdefault(seed, Run(data_dir / "runs" / f"run_{seed:06d}"))
            s, per = run.samples, run.frames_per_step
            share = s["after_from"][step]
            if kind in ("move", "size", "turn"):
                involved = [int(quiet["parent"][k])]
            elif kind == "split":  # 变成的团最多的那一个
                involved = [int(np.argmax(((share > 0.5) & s["after_mask"][step][:, None]).sum(axis=0)))]
            else:                  # 之后的团里第二大的那一份最大的那个，是由哪几个并成的
                involved = [int(i) for i in np.flatnonzero(share[int(np.argmax(np.sort(share, axis=1)[:, -2]))] > 0)]
            fit = pred["numbers"][n, [quiet["answer"][k]]] if kind in ("move", "size", "turn") else answers_for(pred, n, involved, True)
            centre, half = window_for(s, step, involved, fit)
            ax = fig.add_subplot(grid[row, column])
            after = {int(s["after_id"][step, j]): GREEN for j in np.flatnonzero(s["after_mask"][step])}
            draw_window(ax, run, (step + 1) * per, stem, after, centre, half, note=f"{data['tone_Hz'][rows[n]] / 1e6:.2f} MHz", others=False)
            given = {int(i) for i in s["before_id"][step][s["before_mask"][step]]}
            for ident, along, across in run.outlines(step * per):
                if ident in given:
                    ax.plot(along, across, color=DARK, lw=0.7, ls=DASH)
            draw_answers(ax, pred, n, kind in ("split", "merge"), half)
            case = dict(kind=kind, row=row_name, percentile=percent, seed=seed, step=step + 1, tone_MHz=float(data["tone_Hz"][rows[n]] / 1e6),
                        clear_cases=int(len(clear[kind])), miss=float(miss[kind][k]))
            if kind in ("move", "size", "turn"):
                start, end, answer = before[k, :2], data["after"][rows[n], quiet["truth"][k]], pred["numbers"][n, quiet["answer"][k]]
            if kind == "move":
                for to, colour in ((end[:2], GREEN), (answer[:2], ORANGE)):
                    ax.annotate("", xy=to, xytext=start, arrowprops=dict(arrowstyle="-|>", color=colour, lw=0.9, mutation_scale=5, shrinkA=0, shrinkB=0))
                ax.plot(*start, "o", ms=1.6, color="k", mec="none")
                case.update(true_move_um=float(far[k]), model_move_um=float(np.hypot(said["move along"][k], said["move across"][k])), error_um=float(quiet["apart_um"][k]))
                text = f"moved {far[k]:.0f} µm, off by {quiet['apart_um'][k]:.0f} µm"
            elif kind == "size":
                case.update(camera_percent=float(100 * np.expm1(seen["area"][k])), model_percent=float(100 * np.expm1(said["area"][k])))
                text = f"camera {signed(case['camera_percent'])} %, model {signed(case['model_percent'])} %"
            elif kind == "turn":
                for (along, across, _, length, _, angle), colour, dashes in ((before[k, :6], DARK, DASH), (end[:6], GREEN, "-"), (answer[:6], ORANGE, "-")):
                    reach = 0.7 * length * np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
                    ax.plot([along - reach[0], along + reach[0]], [across - reach[1], across + reach[1]], color=colour, lw=0.9, ls=dashes)
                case.update(camera_turn_deg=float(seen["long axis"][k]), model_turn_deg=float(said["long axis"][k]))
                text = f"camera {signed(seen['long axis'][k])}°, model {signed(said['long axis'][k])}°"
            else:
                sure = count["sure_more" if kind == "split" else "sure_fewer"][n]
                case.update(confidence=float(sure), clumps_before=int(s["before_mask"][step].sum()), clumps_after=int(s["after_mask"][step].sum()))
                text = f"model's confidence {100 * sure:.0f} %"
            ax.set_xlabel(text, fontsize=6, labelpad=1.5)
            if row == 0:
                ax.set_title(head, fontsize=7, pad=3)
                style.letter(ax, tag, dx=0.0, dy=1.03)
            if column == 0:
                ax.set_ylabel(row_name, fontsize=7, labelpad=2)
            picked.append(case)
    fig.legend(handles=[Line2D([], [], color=DARK, lw=0.7, ls=DASH, label="camera, start of step"), Line2D([], [], color=GREEN, lw=1.0, label="camera, end of step"),
                        Line2D([], [], color=ORANGE, lw=0.9, label="model, end of step"),
                        Line2D([], [], color=ORANGE, lw=0.9, ls=DASH, label=f"model, confidence {100 * FAINT:.0f}–50 %"),
                        Line2D([], [], color="k", lw=1.0, label="channel wall")],
               loc="upper center", bbox_to_anchor=(0.52, 1.0), ncol=5, handlelength=1.8, columnspacing=1.4, borderaxespad=0.3)
    style.save(fig, out_dir, "fig_performance_examples")
    plt.close(fig)
    return picked


def main(site_json, data_dir, out_dir, deformation_json, first_deformation_json, slope_json):
    style.use_arial()
    data_dir = Path(data_dir)
    site = json.loads(Path(site_json).read_text())
    current, first = trainings(deformation_json), trainings(first_deformation_json)
    model_dir = Path(current[0]["model_dir"])
    records = [json.loads(path.read_text()) for path in sorted(data_dir.glob("runs/run_*/RUN.json"))]
    step_seconds = np.array([r["seconds"]["simulate"] / r["steps_done"] for r in records if r["steps_done"]])  # 一步都没走完的运行不算
    record = dict(data_dir=str(data_dir.resolve()), model_dir=str(model_dir), current=[t["model_dir"] for t in current], first=[t["model_dir"] for t in first],
                  test_samples=current[0]["check"]["samples"], test_runs=current[0]["check"]["runs"])
    record["fig_performance_overview"] = figure_overview(current, first, json.loads(Path(slope_json).read_text()),
                                                         json.loads((model_dir / "SPEED.json").read_text()), step_seconds, out_dir)
    data = dict(np.load(data_dir / "dataset.npz"))
    pred = dict(np.load(model_dir / "PREDICTIONS.npz"))
    record["fig_performance_examples"] = dict(
        rows=[dict(name=name, percentile=percent) for name, percent in ROWS], move_clear_um=list(MOVE_CLEAR_UM), area_clear=AREA_CLEAR,
        turn_clear_deg=TURN_CLEAR_DEG, elongated=ELONGATED, faint=FAINT,
        cases=figure_examples(data_dir, data, pred, walled_stem_um(site, records[0]["config"]), out_dir))
    (Path(out_dir) / "PERFORMANCE.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    for case in record["fig_performance_examples"]["cases"]:
        print(case)


if __name__ == "__main__":
    main(*sys.argv[1:7])
