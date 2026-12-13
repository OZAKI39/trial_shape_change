"""规划程序第一次测试的图：挑出来的旋钮交给仿真器算一步，离目标多远。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境；不需要 PyTorch）：
    python -m worldmodel.figures.planner SITE_JSON DATA_DIR TEST_DIR OUT_DIR
TEST_DIR：worldmodel.planner 的 plan、execute、judge 依次写过的那个文件夹。
写出 OUT_DIR/fig_planner_test、fig_planner_case（PNG + PDF）和 PLANNER_TEST.json（图上的数，例子是哪几个案例）。

五组旋钮（每个案例各算一步；"猜它不动"不用算）和它们的记号：
    no change   灰        什么都不做：泡泡团留在起点
    random      黑菱形    随便抽的一组旋钮（照造样本的抽法）
    round 1     蓝空心    只抽一批候选，交出模型打分最好的一组
    planner     蓝实心    规划程序（交叉熵方法几轮以后模型打分最好的一组）
    original    绿        这条样本原来的旋钮（重算一遍应当回到目标：能做到的最好结果，也检验"重算"本身）
"主要的团" = 这个案例里要挪得最远的那个目标团。误差线：把测试运行整条有放回重抽 BOOTSTRAPS 次得到的 2.5 %–97.5 % 范围。
没算完的（粒子走到有壁那一段外面，仿真器停下）和起点对不上的不算数，各有几个记在 PLANNER_TEST.json 里。
PLANNER_TEST.json 里另有图上没画的数：按主要的团要挪多远分三档（by_needed_move）、主要的团之外的团（other_clumps）、
挑出的音调离原来的音调多远、两组旋钮在同一个案例上之差（planner_minus_round_1、score_minus_no_change）、每一轮最好的分、
仿真器多了团的时候模型事先的把握（break_up_foreseen）、主要的团之外的团模型认为还差多少（other_clumps_believed）。

fig_planner_test：
    a  三个案例（主要的团要挪 EXAMPLE_MOVE_UM 之间的案例，按"规划程序的旋钮算完以后还差多少 ÷ 要挪多少"从小到大排，
       取排在第 10、50、90 百分位的）。每个案例上面两格是这一步结束时相机画面的一小块：左 = 原来的旋钮（目标就是这样来的），
       右 = 规划程序的旋钮交给仿真器算出来的。深灰虚线 = 这一步开始时相机描的轮廓，绿 = 目标的轮廓，蓝 = 仿真器照规划程序的
       旋钮算出来的团，橙色椭圆 = 模型认为照这组旋钮会得到的团；箭头从团原来的中心出发（绿 = 该挪的，蓝 = 实际挪的）。
       下面两格是这两组旋钮（一圈 16 个小表盘：指针长短 = 强弱，方向 = 先后，灰圈 = 关着；中间写音调和竖通道里最大的声压）。
    b  主要的团算完以后离目标还差多少 ÷ 要挪多少（1 = 和不动一样，0 = 正好到）：记号 = 中位数，
       浅灰粗条 = 中间一半的案例（第 25–75 百分位），浅灰细线 = 第 10–90 百分位
    c  比"猜它不动"更接近目标的案例占几成：实心 = 只看主要的团的位置，空心方块 = 所有的团一起按打分算（多出来或少掉一个团要扣分）
    d  算完以后团的个数和目标不一样的案例占几成：朝上三角 = 比目标多（多半是裂开了），朝下三角 = 比目标少
    e  规划程序的旋钮：模型认为主要的团还差多少（横），仿真器算出来还差多少（纵）；斜线 = 两边一样
    f  规划程序的旋钮：主要的团在该挪的方向上走了该挪的几成（1 = 正好，0 = 没动，负 = 走反了），按要挪多远排开
    g  原来的旋钮按模型的打分，在第一轮那 512 组随便抽的候选里排在前百分之几（横），排到这么靠前的案例占几成（纵）；
       斜线 = 打分完全不认得原来的旋钮时的样子

fig_planner_case（拿一个真实的案例把上面那些量摆出来看）：
    a  fig_planner_test 里 typical 那个案例。四行 = 四组旋钮，四列 = 这个案例的四个目标团（第一列是主要的团）。
       每一格是仿真器照这一行的旋钮算完这一步时相机画面的一小块：深灰虚线 = 这一步开始时的轮廓，绿 = 目标的轮廓，
       蓝 = 这组旋钮算出来的团；箭头从团原来的中心出发（绿 = 该挪的，蓝 = 实际挪的）。每格下面写算完以后离目标还差多少，
       每列上面写这个团要挪多少（也就是"猜它不动"时差多少）。
    b  规划程序的旋钮把团打散的一个案例（规划程序的旋钮算出来比目标多了团的那些案例，按模型 8 个格子的把握加起来
       从小到大排，取正中间的一个）。上：裂开的那个团（蓝 = 仿真器算出来的每一块）。下：模型对这组旋钮 8 个格子的把握，
       从大到小排；实心 = 把握过半，打分时算一个团；空心 = 不过半，打分时不算。
"""

import copy
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch
from matplotlib.ticker import FuncFormatter

from ..datagen import camera, helmet
from . import style
from .batch import draw_window
from .compare import BOOTSTRAPS
from .performance import DARK, DASH, GREEN, GREY, ORANGE, pick
from .runs import Run, walled_stem_um
from .slope import interval

HERE = Path(__file__).resolve().parents[2]
BLUE, FAINT = "#0072B2", "#C4C4C4"
GROUPS = (("still", "no\nchange"), ("random", "random"), ("first", "round 1"), ("planner", "planner"), ("replay", "original"))
MARKS = dict(still=dict(marker="o", color=GREY, mfc=GREY), random=dict(marker="D", color="k", mfc="k"), first=dict(marker="o", color=BLUE, mfc="white"),
             planner=dict(marker="o", color=BLUE, mfc=BLUE), replay=dict(marker="o", color=GREEN, mfc=GREEN))
EXAMPLE_MOVE_UM = (10.0, 40.0)  # 主要的团要挪这么多的案例才拿来当例子（太小看不出来，太大一小块画面装不下）
EXAMPLES = (("planner close", 10), ("typical", 50), ("planner far", 90))
WINDOW_LEAST_UM = 35.0          # 一格画面的半边长最小这么多微米
SPREAD = (10, 25, 75, 90)       # b 图的粗条、细线用的百分位
NEEDED_EDGES_UM = (10.0, 30.0)  # 按主要的团要挪多远把案例分三档（PLANNER_TEST.json 的 by_needed_move）
TONE_NEAR_HZ = 100e3            # 挑出的音调和原来的音调差这么多以内算"挨着"（两格音调）


def executed_run(run, folder):
    """原来那条运行，把其中一步换成 folder/outcome.npz 里照另一组旋钮算出来的：返回的对象在那一步结束那张画面上，
    画面和轮廓都是新算出来的（噪声和 execute.py 交给跟踪程序的那张相同）。另返回 outcome.npz 的内容。"""
    outcome = np.load(Path(folder) / "outcome.npz")
    first_frame = int(outcome["first_frame"])
    shown_m = np.concatenate([run.positions_m[:first_frame], outcome["positions_m"]]).astype(float)
    new = copy.copy(run)
    new._pictures = camera.frames(shown_m, run.radii_m, run.view_centre_y_m, run.camera, run.seed)
    new.objects = dict(contour_frame=np.full(len(outcome["contour_id"]), len(shown_m) - 1), contour_id=outcome["contour_id"],
                       contour_offset=outcome["contour_offset"], contour_xy=outcome["contour_xy"])
    return new, outcome


def middle(values, seed, rng):
    """中位数和它的 95 % 范围；nan（不算数的案例）不参加，无穷大（主要的团没配上）参加。另记下算数的有几个。"""
    counted = ~np.isnan(values)
    kept = values[counted]
    return dict(interval(lambda times: float(np.median(np.repeat(kept, times))), seed[counted], rng), cases=int(counted.sum()))


def share(flags, counted, seed, rng):
    """counted 的案例里 flags 为真的占几成，和它的 95 % 范围。"""
    kept = flags[counted].astype(float)
    return dict(interval(lambda times: float((kept * times).sum() / times.sum()), seed[counted], rng), cases=int(counted.sum()))


def numbers(plans, judged, record, rng):
    """图上和回答里用到的全部数。返回（dict，画图要用的每个案例的量）。"""
    seed, cases = plans["seed"], np.arange(len(plans["row"]))
    main = judged["main"]
    needed = judged["needed_um"][cases, main]
    goal_count = judged["goal_mask"].sum(axis=1)
    per, out = {}, dict(cases=int(len(cases)), runs=int(len(np.unique(seed))), needed_move_um=middle(needed, seed, rng), groups={})
    for name, _ in GROUPS:
        left = judged[f"{name}_apart_um"][cases, main]
        counted = np.isfinite(judged[f"{name}_score"])
        ratio = left / needed
        ratio[counted & ~np.isfinite(left)] = np.inf  # 算数、但主要的团没有配上（找不到由它变来的团）：当作差得无穷远
        per[name] = dict(left_um=left, ratio=ratio, progress=judged[f"{name}_progress"][cases, main], score=judged[f"{name}_score"], counted=counted)
        group = dict(counted=int(counted.sum()), main_clump_unpaired=int((counted & ~np.isfinite(left)).sum()),
                     distance_left_um=middle(np.where(counted, np.nan_to_num(left, nan=np.inf), np.nan), seed, rng),
                     distance_left_over_needed=middle(np.where(counted, ratio, np.nan), seed, rng),
                     distance_left_over_needed_percentiles={str(q): float(np.percentile(ratio[counted], q)) for q in SPREAD},
                     progress=middle(per[name]["progress"], seed, rng), score=middle(per[name]["score"], seed, rng),
                     more_clumps_than_goal=share(judged[f"{name}_count"] > goal_count, counted, seed, rng),
                     fewer_clumps_than_goal=share(judged[f"{name}_count"] < goal_count, counted, seed, rng))
        if name != "still":
            both = counted & per["still"]["counted"]
            others = judged["goal_mask"] & (np.arange(judged["goal_mask"].shape[1]) != main[:, None]) & counted[:, None] & np.isfinite(judged[f"{name}_apart_um"])
            of_case = np.nonzero(others)[0]
            other_left, other_needed = judged[f"{name}_apart_um"][others], judged["needed_um"][others]
            group.update(not_finished=int((~judged[f"{name}_done"]).sum()), start_differs=int((judged[f"{name}_done"] & ~judged[f"{name}_same_start"]).sum()),
                         closer_than_no_change_main_clump=share(ratio < 1.0, both, seed, rng),
                         closer_than_no_change_all_clumps=share(per[name]["score"] < per["still"]["score"], both, seed, rng),
                         # 个数和目标一样的那些案例里，所有的团一起比不动更近的占几成
                         closer_than_no_change_all_clumps_when_count_as_goal=share(per[name]["score"] < per["still"]["score"],
                                                                                   both & (judged[f"{name}_count"] == goal_count), seed, rng),
                         # 主要的团之外的目标团（配上了的）：要挪多远、算完还差多少、比不动更近的占几成
                         other_clumps=dict(needed_um=middle(other_needed, seed[of_case], rng), distance_left_um=middle(other_left, seed[of_case], rng),
                                           closer_than_no_change=share(other_left < other_needed, np.ones(len(of_case), bool), seed[of_case], rng)),
                         tone_same_as_original=share(plans[f"{name}_tone_Hz"] == plans["replay_tone_Hz"], np.ones(len(cases), bool), seed, rng),
                         tone_near_original=share(np.abs(plans[f"{name}_tone_Hz"] - plans["replay_tone_Hz"]) <= TONE_NEAR_HZ + 1.0, np.ones(len(cases), bool), seed, rng),
                         model_believed_distance_left_um=middle(judged[f"{name}_believed_apart_um"][cases, main], seed, rng),
                         model_believed_score=middle(judged[f"{name}_believed_score"], seed, rng))
        out["groups"][name] = group
    out["groups"]["replay"]["within_1_um"] = share(per["replay"]["left_um"] < 1.0, per["replay"]["counted"], seed, rng)
    out["groups"]["replay"]["same_count_as_goal"] = share(judged["replay_count"] == goal_count, per["replay"]["counted"], seed, rng)
    # 两组旋钮在同一个案例上谁更近（主要的团）
    for a, b in (("planner", "random"), ("planner", "first"), ("first", "random")):
        both = per[a]["counted"] & per[b]["counted"]
        out[f"{a}_closer_than_{b}"] = share(per[a]["ratio"] < per[b]["ratio"], both, seed, rng)
        out[f"{a}_closer_than_{b}_all_clumps"] = share(per[a]["score"] < per[b]["score"], both, seed, rng)
    believed, got = judged["planner_believed_apart_um"][cases, main], per["planner"]["left_um"]
    both = np.isfinite(believed) & np.isfinite(got)
    rank = lambda v: np.argsort(np.argsort(v))
    out["planner_believed_vs_simulated"] = dict(cases=int(both.sum()), rank_correlation=float(np.corrcoef(rank(believed[both]), rank(got[both]))[0, 1]),
                                                simulated_over_believed=middle(np.where(both, got / np.maximum(believed, 1e-9), np.nan), seed, rng))
    candidates = record["settings"]["search"]["candidates"]
    percent = 100.0 * (plans["replay_rank"] + 1) / (candidates + 1)
    out["original_knobs_rank_percent"] = dict(middle(percent, seed, rng), in_top_10_percent=share(percent <= 10.0, np.ones(len(cases), bool), seed, rng))
    out["round_best_score_over_round_1"] = [middle(plans["round_best"][:, k] / plans["round_best"][:, 0], seed, rng) for k in range(plans["round_best"].shape[1])]
    out["planner_round"] = np.bincount(plans["planner_round"], minlength=plans["round_best"].shape[1]).tolist()
    out["by_needed_move"] = []
    for low, high in zip((0.0, *NEEDED_EDGES_UM), (*NEEDED_EDGES_UM, np.inf)):
        band = (needed >= low) & (needed < high)
        row = dict(from_um=low, to_um=high if np.isfinite(high) else None, cases=int(band.sum()))
        for name, _ in GROUPS[1:]:
            both = band & per[name]["counted"]
            row[name] = dict(distance_left_over_needed=middle(np.where(both, per[name]["ratio"], np.nan), seed, rng),
                             closer_than_no_change=share(per[name]["ratio"] < 1.0, both, seed, rng),
                             progress=middle(np.where(both, per[name]["progress"], np.nan), seed, rng))
        out["by_needed_move"].append(row)
    # 同一个案例上两边之差（前者 − 后者）的中位数；有一边不算数的案例不参加
    with np.errstate(invalid="ignore"):  # 两边都是无穷大（主要的团都没配上）时差是 nan，不参加
        out["planner_minus_round_1"] = {key: middle(per["planner"][key] - per["first"][key], seed, rng) for key in ("ratio", "progress", "score")}
    out["score_minus_no_change"] = {name: middle(per[name]["score"] - per["still"]["score"], seed, rng) for name, _ in GROUPS[1:]}
    out["model_scores_planner_knobs_better_than_original_knobs"] = share(judged["planner_believed_score"] < judged["replay_believed_score"],
                                                                         np.ones(len(cases), bool), seed, rng)
    # 仿真器算出来比目标多了团的时候，模型事先知不知道：模型数出来（把握过半的格子）也比目标多的占几成；
    # 8 个格子的把握加起来比目标的个数多多少（仿真器多了团的案例、个数和目标一样的案例各一个中位数）
    out["break_up_foreseen"], soft_all, more_all = {}, [], []
    for name in ("random", "first", "planner"):
        sure, counted = plans[f"{name}_sure"], per[name]["counted"]
        soft, more = sure.sum(axis=1) - goal_count, counted & (judged[f"{name}_count"] > goal_count)
        out["break_up_foreseen"][name] = dict(
            model_counted_more_too=share((sure > 0.5).sum(axis=1) > goal_count, more, seed, rng),
            confidence_sum_minus_goal_count_when_more=middle(np.where(more, soft, np.nan), seed, rng),
            confidence_sum_minus_goal_count_when_same=middle(np.where(counted & (judged[f"{name}_count"] == goal_count), soft, np.nan), seed, rng))
        soft_all.append(soft[counted])
        more_all.append(more[counted])
    soft_all, more_all = np.concatenate(soft_all), np.concatenate(more_all)
    # 三组旋钮放在一起：按"把握加起来"排序，把仿真器多了团的排在前面的本事（1 = 全排在前面，0.5 = 瞎猜）
    out["break_up_foreseen"]["ranking_by_confidence_sum"] = dict(
        value=float((rank(soft_all)[more_all].mean() - (more_all.sum() - 1) / 2) / (~more_all).sum()), cases=int(len(soft_all)), with_more_clumps=int(more_all.sum()))
    # 主要的团之外的团：模型认为照这组旋钮算完还差多少，仿真器算出来还差多少（两边都配上了的团）
    out["other_clumps_believed"] = {}
    for name, _ in GROUPS[1:]:
        got, thought = judged[f"{name}_apart_um"], judged[f"{name}_believed_apart_um"]
        others = (judged["goal_mask"] & (np.arange(got.shape[1]) != main[:, None]) & per[name]["counted"][:, None] & np.isfinite(got) & np.isfinite(thought))
        of_case = np.nonzero(others)[0]
        out["other_clumps_believed"][name] = dict(model_believed_left_um=middle(thought[others], seed[of_case], rng),
                                                  simulator_left_um=middle(got[others], seed[of_case], rng),
                                                  needed_um=middle(judged["needed_um"][others], seed[of_case], rng))
    per.update(needed=needed, believed=believed, rank_percent=percent)
    return out, per


def draw_examples(fig, grid, data_dir, plans, judged, per, stem, discs, test_dir):
    """a 图。返回每个例子是哪个案例、几个数。"""
    clear = np.flatnonzero(per["planner"]["counted"] & np.isfinite(per["planner"]["left_um"]) & (per["needed"] > EXAMPLE_MOVE_UM[0]) & (per["needed"] < EXAMPLE_MOVE_UM[1]))
    picked = []
    for column, (name, percent) in enumerate(EXAMPLES):
        k = int(clear[pick(per["planner"]["ratio"][clear], percent)])
        row, seed, step, slot = int(plans["row"][k]), int(plans["seed"][k]), int(plans["step"][k]), int(judged["main"][k])
        run = Run(data_dir / "runs" / f"run_{seed:06d}")
        s, first_frame, last_frame = run.samples, step * run.frames_per_step, (step + 1) * run.frames_per_step
        parent = int(s["after_from"][step, slot].argmax())
        start, goal = s["before"][step, parent], s["after"][step, slot]
        planner_run, outcome = executed_run(run, test_dir / "executions" / f"case_{k:03d}_planner")
        got = np.load(test_dir / "EXECUTED.npz")["planner_after"][k, judged["planner_pair"][k, slot]]
        believed = plans["planner_answer"][k, judged["planner_believed_pair"][k, slot]] if judged["planner_believed_pair"][k, slot] >= 0 else None
        points = np.array([start[:2], goal[:2], got[:2]] + ([believed[:2]] if believed is not None else []))
        centre = (points.min(axis=0) + points.max(axis=0)) / 2
        half = max(np.ptp(points, axis=0).max() / 2 + 0.75 * max(start[3], goal[3], got[3]) + 8.0, WINDOW_LEAST_UM)
        outline = lambda which, frame, ident: next((along, across) for i, along, across in which.outlines(frame) if i == ident)
        before_outline = outline(run, first_frame, int(s["before_id"][step, parent]))
        goal_id, got_id = int(s["after_id"][step, slot]), int(outcome["after_id"][judged["planner_pair"][k, slot]])
        for half_column, (which, colours, note) in enumerate(((run, {goal_id: GREEN}, "original knobs"), (planner_run, {got_id: BLUE}, "planner's knobs"))):
            ax = fig.add_subplot(grid[0, 2 * column + half_column])
            draw_window(ax, which, last_frame, stem, colours, centre, half, note=note, others=False)
            ax.plot(*before_outline, color=DARK, lw=0.7, ls=DASH)
            if half_column:
                ax.plot(*outline(run, last_frame, goal_id), color=GREEN, lw=1.0)
                if believed is not None:
                    ax.add_patch(Ellipse(believed[:2], believed[3], believed[4], angle=believed[5], fill=False, edgecolor=ORANGE, lw=0.9))
            for to, colour in ((goal[:2], GREEN),) + (((got[:2], BLUE),) if half_column else ()):
                ax.annotate("", xy=to, xytext=start[:2], arrowprops=dict(arrowstyle="-|>", color=colour, lw=0.9, mutation_scale=5, shrinkA=0, shrinkB=0))
            ax.plot(*start[:2], "o", ms=1.6, color="k", mec="none")
            if half_column == 0:
                ax.set_title(name, fontsize=7, pad=3, x=1.03)
                ax.set_xlabel(f"needs {per['needed'][k]:.0f} µm", fontsize=6, labelpad=1.5)
                if column == 0:
                    style.letter(ax, "a", dx=0.0, dy=1.03)
            else:
                ax.set_xlabel(f"{per['planner']['left_um'][k]:.0f} µm left", fontsize=6, labelpad=1.5)
            group = "planner" if half_column else "replay"
            dial = fig.add_subplot(grid[1, 2 * column + half_column])
            style.dial_ring(dial, discs, plans[f"{group}_strength"][k] > 0, plans[f"{group}_strength"][k], plans[f"{group}_timing_rad"][k],
                            plans[f"{group}_tone_Hz"][k], plans[f"{group}_stem_peak_Pa"][k])
        picked.append(dict(example=name, percentile=percent, case=k, dataset_row=row, seed=seed, step=step + 1, clear_cases=int(len(clear)),
                           needed_um=float(per["needed"][k]), planner_left_um=float(per["planner"]["left_um"][k]),
                           model_believed_left_um=float(per["believed"][k]), original_tone_MHz=float(plans["replay_tone_Hz"][k] / 1e6),
                           planner_tone_MHz=float(plans["planner_tone_Hz"][k] / 1e6)))
    return picked


def figure_case(data_dir, test_dir, plans, judged, per, stem, typical, out_dir):
    """fig_planner_case；返回图上两个案例是哪两个、几个数。typical：fig_planner_test 里 typical 那个案例的序号。"""
    executed = np.load(test_dir / "EXECUTED.npz")
    shown = [(name, label.replace("\n", " ")) for name, label in GROUPS if name != "still"]
    outline = lambda which, frame, ident: next((along, across) for i, along, across in which.outlines(frame) if i == ident)

    def opened(k):
        """案例 k：原来那条运行、这一步的头尾两张画面是第几张、每组旋钮算出来的那条运行和 outcome.npz。"""
        run = Run(data_dir / "runs" / f"run_{plans['seed'][k]:06d}")
        step = int(plans["step"][k])
        return run, step * run.frames_per_step, (step + 1) * run.frames_per_step, step

    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 5.6))
    grid = fig.add_gridspec(len(shown), 4, left=0.045, right=0.69, top=0.9, bottom=0.04, wspace=0.06, hspace=0.2)
    k = typical
    run, first_frame, last_frame, step = opened(k)
    s, main = run.samples, int(judged["main"][k])
    slots = [main] + [int(t) for t in np.flatnonzero(judged["goal_mask"][k]) if t != main]
    results = {name: executed_run(run, test_dir / "executions" / f"case_{k:03d}_{name}") for name, _ in shown}
    cells = []
    for column, slot in enumerate(slots):
        parent = int(s["after_from"][step, slot].argmax())
        start, goal = s["before"][step, parent], s["after"][step, slot]
        got = {name: executed[f"{name}_after"][k, judged[f"{name}_pair"][k, slot]] for name, _ in shown if judged[f"{name}_pair"][k, slot] >= 0}
        points = np.array([start[:2], goal[:2]] + [value[:2] for value in got.values()])
        centre = (points.min(axis=0) + points.max(axis=0)) / 2
        half = max(np.ptp(points, axis=0).max() / 2 + 0.75 * max(start[3], goal[3]) + 8.0, WINDOW_LEAST_UM)
        for row, (name, label) in enumerate(shown):
            ax = fig.add_subplot(grid[row, column])
            which, outcome = results[name]
            got_id = int(outcome["after_id"][judged[f"{name}_pair"][k, slot]]) if name in got else -1
            draw_window(ax, which, last_frame, stem, {got_id: BLUE}, centre, half, note=" ", others=False)
            ax.plot(*outline(run, last_frame, int(s["after_id"][step, slot])), color=GREEN, lw=2.2, zorder=1.9)
            ax.plot(*outline(run, first_frame, int(s["before_id"][step, parent])), color=DARK, lw=0.7, ls=DASH)
            for to, colour in ((goal[:2], GREEN),) + (((got[name][:2], BLUE),) if name in got else ()):
                ax.annotate("", xy=to, xytext=start[:2], arrowprops=dict(arrowstyle="-|>", color=colour, lw=0.9, mutation_scale=5, shrinkA=0, shrinkB=0))
            ax.plot(*start[:2], "o", ms=1.6, color="k", mec="none")
            left = float(judged[f"{name}_apart_um"][k, slot])
            ax.set_xlabel(f"{left:.1f} µm left" if name in got else "no clump paired", fontsize=6, labelpad=1.5)
            if row == 0:
                ax.set_title(("main clump: " if column == 0 else "") + f"needs {judged['needed_um'][k, slot]:.1f} µm", fontsize=7, pad=3)
            if column == 0:
                ax.set_ylabel(label, fontsize=7, labelpad=2)
                if row == 0:
                    style.letter(ax, "a", dx=-0.08, dy=1.03)
            cells.append(dict(knobs=name, goal_slot=slot, needed_um=float(judged["needed_um"][k, slot]), left_um=left))
    fig.legend(handles=[Line2D([], [], color=DARK, lw=0.7, ls=DASH, label="camera, start of step"), Line2D([], [], color=GREEN, lw=2.2, label="goal"),
                        Line2D([], [], color=BLUE, lw=1.0, label="simulator, this row's knobs"), Line2D([], [], color="k", lw=1.0, label="channel wall")],
               loc="upper left", bbox_to_anchor=(0.04, 1.0), ncol=4, handlelength=1.8, columnspacing=1.4, borderaxespad=0.3)
    case = dict(case=int(k), seed=int(plans["seed"][k]), step=step + 1, cells=cells,
                score={name: float(judged[f"{name}_score"][k]) for name in ("still", *(name for name, _ in shown))},
                clumps={name: int(judged[f"{name}_count"][k]) for name, _ in shown}, goal_clumps=int(judged["goal_mask"][k].sum()))

    # b：规划程序的旋钮把团打散的一个案例
    goal_count = judged["goal_mask"].sum(axis=1)
    more = np.flatnonzero(per["planner"]["counted"] & (judged["planner_count"] > goal_count))
    k = int(more[pick(plans["planner_sure"][more].sum(axis=1), 50)])
    run, first_frame, last_frame, step = opened(k)
    s = run.samples
    which, outcome = executed_run(run, test_dir / "executions" / f"case_{k:03d}_planner")
    count = int(judged["planner_count"][k])
    comes_from = executed["planner_after_from"][k, :count].argmax(axis=1)
    parent = int(np.bincount(comes_from, minlength=s["before"].shape[1]).argmax())  # 变成的团最多的那个
    pieces = np.flatnonzero(comes_from == parent)
    slot = int(np.flatnonzero(s["after_mask"][step] & (s["after_from"][step].argmax(axis=1) == parent))[0])
    points = np.vstack([s["before"][step, [parent], :2], s["after"][step, [slot], :2], executed["planner_after"][k, pieces, :2]])
    centre = (points.min(axis=0) + points.max(axis=0)) / 2
    half = max(np.ptp(points, axis=0).max() / 2 + 0.75 * s["before"][step, parent, 3] + 8.0, WINDOW_LEAST_UM)
    side = fig.add_gridspec(2, 1, left=0.775, right=0.985, top=0.9, bottom=0.09, hspace=0.42, height_ratios=[1.0, 0.8])
    ax = fig.add_subplot(side[0])
    draw_window(ax, which, last_frame, stem, {int(outcome["after_id"][piece]): BLUE for piece in pieces}, centre, half, note=" ", others=False)
    ax.plot(*outline(run, last_frame, int(s["after_id"][step, slot])), color=GREEN, lw=2.2, zorder=1.9)
    ax.plot(*outline(run, first_frame, int(s["before_id"][step, parent])), color=DARK, lw=0.7, ls=DASH)
    ax.set_xlabel(f"goal {goal_count[k]} clumps, simulator {count}", fontsize=6, labelpad=1.5)
    ax.set_title("planner's knobs", fontsize=7, pad=3)
    style.letter(ax, "b", dx=-0.08, dy=1.03)
    ax = fig.add_subplot(side[1])
    sure = np.sort(plans["planner_sure"][k])[::-1]
    ax.bar(np.arange(1, len(sure) + 1), sure, width=0.62, color=[ORANGE if value > 0.5 else "white" for value in sure], edgecolor=ORANGE, linewidth=0.9)
    ax.axhline(0.5, color=GREY, lw=0.8, ls=DASH)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(range(1, len(sure) + 1))
    ax.set_xlabel("Model's slots, most confident first")
    ax.set_ylabel("Model's confidence\nthat a clump is there")
    ax.legend(handles=[Patch(facecolor=ORANGE, edgecolor=ORANGE, label="counted in the score"), Patch(facecolor="white", edgecolor=ORANGE, label="not counted")],
              loc="upper right", bbox_to_anchor=(1.03, 1.3), handlelength=1.2)
    style.save(fig, out_dir, "fig_planner_case")
    plt.close(fig)
    return dict(table_case=case, break_up_case=dict(case=k, seed=int(plans["seed"][k]), step=step + 1, cases_with_more_clumps=int(len(more)),
                                                    goal_clumps=int(goal_count[k]), simulator_clumps=count, confidences=sure.tolist(),
                                                    original_tone_MHz=float(plans["replay_tone_Hz"][k] / 1e6), planner_tone_MHz=float(plans["planner_tone_Hz"][k] / 1e6)))


def bar(ax, x, part, mark, size=4.0):
    """一个数和它的 95 % 范围。"""
    ax.errorbar(x, part["value"], yerr=[[part["value"] - part["low"]], [part["high"] - part["value"]]], fmt="none", ecolor=DARK, elinewidth=0.6, capsize=1.5,
                capthick=0.6, zorder=3)
    ax.plot(x, part["value"], ls="none", ms=size, mew=0.9, zorder=4, clip_on=False, **mark)


def figure(site, data_dir, test_dir, out_dir):
    plans, judged = np.load(test_dir / "PLANS.npz"), np.load(test_dir / "JUDGED.npz")
    record = json.loads((test_dir / "PLANS.json").read_text())
    rng = np.random.default_rng(0)
    out, per = numbers(plans, judged, record, rng)
    generator_cfg = json.loads((data_dir / "runs" / f"run_{plans['seed'][0]:06d}" / "RUN.json").read_text())["config"]
    stem, discs = walled_stem_um(site, generator_cfg), helmet.load_discs(HERE / generator_cfg["helmet"]["file"])

    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 6.5))
    top = fig.add_gridspec(2, 6, left=0.012, right=0.988, top=0.94, bottom=0.6, wspace=0.06, hspace=0.2, height_ratios=[1.0, 0.86])
    out["examples"] = draw_examples(fig, top, data_dir, plans, judged, per, stem, discs, test_dir)
    fig.legend(handles=[Line2D([], [], color=DARK, lw=0.7, ls=DASH, label="camera, start of step"), Line2D([], [], color=GREEN, lw=1.0, label="goal"),
                        Line2D([], [], color=BLUE, lw=1.0, label="simulator, planner's knobs"), Line2D([], [], color=ORANGE, lw=0.9, label="model's belief, planner's knobs"),
                        Line2D([], [], color="k", lw=1.0, label="channel wall")],
               loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=5, handlelength=1.8, columnspacing=1.4, borderaxespad=0.3)
    low = fig.add_gridspec(2, 3, left=0.075, right=0.985, top=0.55, bottom=0.085, wspace=0.42, hspace=0.6)
    tried = [(name, label) for name, label in GROUPS if name != "still"]
    names = lambda ax, which: (ax.set_xticks(range(len(which))), ax.set_xticklabels([label for _, label in which]), ax.set_xlim(-0.6, len(which) - 0.4))

    ax = fig.add_subplot(low[0, 0])  # b：主要的团还差多少 ÷ 要挪多少
    for x, (name, _) in enumerate(tried):
        spread = out["groups"][name]["distance_left_over_needed_percentiles"]
        ax.plot([x, x], [spread["10"], spread["90"]], color=FAINT, lw=0.9, solid_capstyle="butt", zorder=1)
        ax.plot([x, x], [spread["25"], spread["75"]], color=FAINT, lw=5.0, solid_capstyle="butt", zorder=1)
        bar(ax, x, out["groups"][name]["distance_left_over_needed"], MARKS[name])
    ax.axhline(1.0, color=GREY, lw=0.8, ls=DASH, zorder=2)
    ax.set_ylim(0, 3.0)
    ax.set_ylabel("Distance left / needed move")
    names(ax, tried)
    ax.legend(handles=[Line2D([], [], color=GREY, lw=0.8, ls=DASH, label="no change"), Line2D([], [], color=FAINT, lw=5.0, label="middle half of cases"),
                       Line2D([], [], color=FAINT, lw=0.9, label="10th–90th percentile")], loc="upper right", bbox_to_anchor=(1.04, 1.06), handlelength=1.8)
    style.letter(ax, "b", dx=-0.2)

    ax = fig.add_subplot(low[0, 1])  # c：比不动更接近目标的占几成
    for x, (name, _) in enumerate(tried):
        bar(ax, x - 0.14, out["groups"][name]["closer_than_no_change_main_clump"], MARKS[name])
        bar(ax, x + 0.14, out["groups"][name]["closer_than_no_change_all_clumps"], dict(marker="s", color=MARKS[name]["color"], mfc="white"), size=3.6)
    ax.axhline(0.5, color=GREY, lw=0.5, ls=DASH, zorder=1)
    ax.set_ylim(0, 1.04)
    ax.set_ylabel("Share of cases closer\nto the goal than no change")
    names(ax, tried)
    ax.legend(handles=[Line2D([], [], ls="none", marker="o", ms=4, color=DARK, mfc=DARK, label="main clump"),
                       Line2D([], [], ls="none", marker="s", ms=3.6, color=DARK, mfc="white", label="all clumps")],
              loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2, handletextpad=0.2, columnspacing=1.0)
    style.letter(ax, "c", dx=-0.2)

    ax = fig.add_subplot(low[0, 2])  # d：个数和目标不一样的占几成
    for x, (name, _) in enumerate(GROUPS):
        bar(ax, x - 0.14, out["groups"][name]["more_clumps_than_goal"], dict(marker="^", color=MARKS[name]["color"], mfc=MARKS[name]["mfc"]))
        bar(ax, x + 0.14, out["groups"][name]["fewer_clumps_than_goal"], dict(marker="v", color=MARKS[name]["color"], mfc=MARKS[name]["mfc"]))
    ax.set_ylim(0, None)
    ax.set_ylabel("Share of cases with a\nclump count unlike the goal")
    names(ax, GROUPS)
    ax.legend(handles=[Line2D([], [], ls="none", marker="^", ms=4, color=DARK, mfc=DARK, label="more clumps"),
                       Line2D([], [], ls="none", marker="v", ms=4, color=DARK, mfc=DARK, label="fewer clumps")],
              loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2, handletextpad=0.2, columnspacing=1.0)
    style.letter(ax, "d", dx=-0.2)

    ax = fig.add_subplot(low[1, 0])  # e：模型认为的，仿真器算出来的
    both = np.isfinite(per["believed"]) & np.isfinite(per["planner"]["left_um"])
    span = (0.3, 1.5 * max(per["believed"][both].max(), per["planner"]["left_um"][both].max()))
    ax.plot(span, span, color=GREY, lw=0.6, ls=DASH, zorder=1)
    ax.plot(np.maximum(per["believed"][both], span[0]), np.maximum(per["planner"]["left_um"][both], span[0]), ls="none", ms=2.4, mew=0.5, zorder=2, **MARKS["planner"])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*span)
    ax.set_ylim(*span)
    ax.set_aspect("equal")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.set_xlabel("Distance left, model's belief (µm)")
    ax.set_ylabel("Distance left, simulator (µm)")
    style.letter(ax, "e", dx=-0.2)

    ax = fig.add_subplot(low[1, 1])  # f：走了该挪的几成
    counted = np.isfinite(per["planner"]["progress"])
    ax.axhline(1.0, color=GREEN, lw=0.8, zorder=1)
    ax.axhline(0.0, color=GREY, lw=0.8, ls=DASH, zorder=1)
    ax.plot(per["needed"][counted], np.clip(per["planner"]["progress"][counted], -2.0, 4.0), ls="none", ms=2.4, mew=0.5, zorder=2, **MARKS["planner"])
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.set_ylim(-2.15, 4.15)
    ax.set_xlabel("Needed move of the main clump (µm)")
    ax.set_ylabel("Fraction of the needed move made")
    ax.legend(handles=[Line2D([], [], color=GREEN, lw=0.8, label="goal reached"), Line2D([], [], color=GREY, lw=0.8, ls=DASH, label="no change")],
              loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2, handlelength=1.8, columnspacing=1.0)
    style.letter(ax, "f", dx=-0.2)

    ax = fig.add_subplot(low[1, 2])  # g：原来的旋钮排在前百分之几
    ordered = np.sort(per["rank_percent"])
    ax.plot([0, 100], [0, 1], color=GREY, lw=0.6, ls=DASH, zorder=1)
    ax.step(np.concatenate([[0.0], ordered, [100.0]]), np.concatenate([[0.0], np.arange(1, len(ordered) + 1) / len(ordered), [1.0]]), where="post", color=ORANGE, lw=1.0)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Original knobs: rank among\nrandom candidates (top %)")
    ax.set_ylabel("Share of cases")
    ax.legend(handles=[Line2D([], [], color=ORANGE, lw=1.0, label="model's scoring"), Line2D([], [], color=GREY, lw=0.6, ls=DASH, label="uninformed")],
              loc="lower right", handlelength=1.8)
    style.letter(ax, "g", dx=-0.2)

    style.save(fig, out_dir, "fig_planner_test")
    plt.close(fig)
    out.update(figure_case(data_dir, test_dir, plans, judged, per, stem, out["examples"][1]["case"], out_dir))
    return out


def main(site_json, data_dir, test_dir, out_dir):
    style.use_arial()
    site = json.loads(Path(site_json).read_text())
    out = figure(site, Path(data_dir), Path(test_dir), Path(out_dir))
    out.update(test_dir=str(Path(test_dir).resolve()), bootstraps=BOOTSTRAPS)
    (Path(out_dir) / "PLANNER_TEST.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:5])
