"""规划程序接上"主要的团 + 近邻"的模型以后，和第一次测试在同样的案例上对比的图。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境；不需要 PyTorch）：
    python -m worldmodel.figures.planner_main_clump SITE_JSON DATA_DIR FIRST_DIR TEST_DIR OUT_DIR PLAIN[,PLAIN…] MIX[,MIX…]
FIRST_DIR：第一次测试的文件夹（PLANS.npz、EXECUTED.npz、executions/）。TEST_DIR：这一次的文件夹，里面有
    first_test/JUDGED.npz    第一次测试的结果用现在的 planner.judge 重比一遍（多出"只看主要的团"的几项）
    <PLAIN>/、<MIX>/         每个模型一个文件夹（planner.plan、execute（只算 planner 一组）、judge 依次写过的）；
                             PLAIN = 没有出口的"主要的团 + 近邻"模型的几次训练，MIX = 带"会不会混进来"出口的模型的几次训练
写出 OUT_DIR/fig_planner_main_clump（PNG + PDF）和 PLANNER_MAIN_CLUMP.json（图上的数，例子是哪几个案例）。

案例、主要的团都和第一次测试相同；随便抽的旋钮、原来的旋钮和第一次测试是同一批，用的是第一次测试里仿真器算过的结果。
全部按"只看主要的团"的比法（planner.judge 的 main_ 几项）：目标 = 主要的团该变成的团，这边 = 仿真器算出来由主要的团变来的团。
PLANNER_MAIN_CLUMP.json 里每一组另记了第一次测试原来的比法（所有的团一起配对，再看主要的团；first_test_yardstick），
还记了规划程序挑的旋钮减去随便抽的旋钮，主要的团裂开、混进别处的泡的案例各差几成（planner_minus_random）。
几组旋钮和它们的记号（蓝 = 仿真器照规划程序挑的旋钮算出来的）：
    random          黑菱形        随便抽的一组旋钮
    first model     蓝空心圆      第一次测试的规划程序（答 4 个团的模型，所有的团一起打分）
    no outlet       蓝空心方块    规划程序 + 没有出口的"主要的团 + 近邻"模型，只给主要的团打分（每次训练一个记号）
    with outlet     蓝实心圆      规划程序 + 带出口的模型，只给主要的团打分，按把握加权（每次训练一个记号）
    original        绿            这条样本原来的旋钮
误差线：把测试运行整条有放回重抽 BOOTSTRAPS 次得到的 2.5 %–97.5 % 范围。没算完的、起点对不上的不算数。

fig_planner_main_clump：
    a  三个案例（主要的团要挪 EXAMPLE_MOVE_UM 之间的案例，按"带出口的模型（第一次训练）的规划程序算完以后还差多少 ÷ 要挪多少"
       减去"第一次测试的规划程序的同一个数"从小到大排，取排在第 10、50、90 百分位的）。每个案例上面三格是这一步结束时
       相机画面的一小块：原来的旋钮（目标就是这样来的）、第一次测试的规划程序的旋钮、带出口的模型的规划程序的旋钮。
       深灰虚线 = 这一步开始时相机描的主要的团的轮廓，绿 = 目标的轮廓，蓝 = 仿真器算出来由主要的团变来的团，
       橙色椭圆 = 模型认为照这组旋钮会得到的团（带出口的模型取最可能的那种假设）；箭头从主要的团原来的中心出发
       （绿 = 该挪的，蓝 = 实际挪的）。下面三格是这三组旋钮（一圈 16 个小表盘，同 fig_planner_test）。
    b  主要的团算完以后离目标还差多少 ÷ 要挪多少（1 = 和不动一样，0 = 正好到）：记号 = 中位数，浅灰粗条 = 中间一半的案例
    c  主要的团比"猜它不动"更接近目标的案例占几成（只看位置；按规划程序打分用的那个分算的在 PLANNER_MAIN_CLUMP.json 的
       closer_than_no_change_by_score）
    d  主要的团在该挪的方向上走了该挪的几成（1 = 正好，0 = 没动，大于 1 = 挪过头）：记号 = 中位数，浅灰粗条 = 中间一半的案例
    e  仿真器算出来主要的团裂成了比目标多的团的案例占几成
    f  仿真器算出来主要的团变成的团里混进了比目标多的别处的泡的案例占几成（别处 = 不是这一步开始时主要的团里的泡）
    g  主要的团挪了多远（不管方向）：模型认为的（横），仿真器算出来的（纵）；带出口的模型的几次训练放在一起，
       蓝实心 = 规划程序挑的旋钮，黑空心菱形 = 随便抽的旋钮；斜线 = 两边一样
    h  带出口的模型的规划程序挑的旋钮：模型认为主要的团还差多少（横），仿真器算出来还差多少（纵）；几次训练放在一起
    i  出口事先的把握（"至少有一个近邻的泡会混进来"）：仿真器算出来真混进了别处的泡的案例（实心）和没有的案例（空心）
       各自的平均把握，分开看随便抽的旋钮、规划程序挑的旋钮；几次训练放在一起
    j  按主要的团要挪多远把案例分三档，每档里比"猜它不动"更接近目标的占几成（同一种模型的几次训练放在一起算）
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
from matplotlib.ticker import FuncFormatter

from ..datagen import helmet
from . import style
from .batch import draw_window
from .compare import BOOTSTRAPS
from .deformation import ranking
from .performance import DARK, DASH, GREEN, GREY, ORANGE, pick
from .planner import BLUE, EXAMPLE_MOVE_UM, FAINT, NEEDED_EDGES_UM, TONE_NEAR_HZ, WINDOW_LEAST_UM, bar, executed_run, middle, share
from .runs import Run, walled_stem_um
from .slope import BANDS_MHZ, interval

HERE = Path(__file__).resolve().parents[2]
EXAMPLES = (("outlet model closer", 10), ("typical difference", 50), ("first model closer", 90))
MARKS = dict(random=dict(marker="D", color="k", mfc="k"), first=dict(marker="o", color=BLUE, mfc="white"), plain=dict(marker="s", color=BLUE, mfc="white"),
             mix=dict(marker="o", color=BLUE, mfc=BLUE), replay=dict(marker="o", color=GREEN, mfc=GREEN))
LABELS = dict(random="random", first="first\nmodel", plain="no\noutlet", mix="with\noutlet", replay="original")
SIDE = 0.24  # 同一种模型的几次训练在横轴上左右错开这么多


def moved_um(needed, progress, left):
    """主要的团挪了多远（微米，不管方向）：沿该挪的方向走的，和横着偏出去的，合起来。"""
    along = progress * needed
    return np.hypot(along, np.sqrt(np.maximum(left ** 2 - (needed - along) ** 2, 0.0)))


def per_case(judged, group):
    """一组旋钮在每个案例上的量，只看主要的团（ratio = 还差多少 ÷ 要挪多少；*_all = 第一次测试原来的比法）。"""
    cases, slot = np.arange(len(judged["main"])), judged["main"]
    needed, counted = judged["needed_um"][cases, slot], np.isfinite(judged[f"{group}_main_score"])
    out = dict(counted=counted, needed=needed, score=judged[f"{group}_main_score"], progress=judged[f"{group}_main_progress"][cases, slot],
               split=judged[f"{group}_main_count"] > judged["main_goal_mask"].sum(axis=1), score_all=judged[f"{group}_score"],
               took_in=judged[f"{group}_main_others"] > judged["goal_main_others"] if f"{group}_main_others" in judged else np.zeros(len(cases), bool))
    for name, key in (("", f"{group}_main_apart_um"), ("_all", f"{group}_apart_um")):
        left = judged[key][cases, slot]
        ratio = left / needed
        ratio[counted & ~np.isfinite(left)] = np.inf  # 算数、但主要的团没有配上（找不到由它变来的团）：当作差得无穷远
        out["left_um" + name], out["ratio" + name] = left, ratio
    out["moved_um"] = moved_um(needed, out["progress"], out["left_um"])
    # 还差的那一段拆成两头：沿该挪的方向差多少（走少了或走过了），横着偏出去多少
    out["along_miss_um"] = np.abs(1.0 - out["progress"]) * needed
    out["sideways_miss_um"] = np.sqrt(np.maximum(out["left_um"] ** 2 - out["along_miss_um"] ** 2, 0.0))
    return out


def summary(per, still, seed, rng):
    """一组旋钮的几个数。"""
    counted, both = per["counted"], per["counted"] & still["counted"]
    return dict(counted=int(counted.sum()), main_clump_unpaired=int((counted & ~np.isfinite(per["left_um"])).sum()),
                distance_left_over_needed=middle(np.where(counted, per["ratio"], np.nan), seed, rng),
                distance_left_over_needed_percentiles={str(q): float(np.percentile(per["ratio"][counted], q)) for q in (25, 75)},
                distance_left_um=middle(np.where(counted, np.nan_to_num(per["left_um"], nan=np.inf), np.nan), seed, rng),
                progress=middle(per["progress"], seed, rng), score=middle(per["score"], seed, rng),
                progress_percentiles={str(q): float(np.nanpercentile(per["progress"], q)) for q in (25, 75)},
                moved_um=middle(per["moved_um"], seed, rng), moved_over_needed=middle(per["moved_um"] / per["needed"], seed, rng),
                along_miss_um=middle(per["along_miss_um"], seed, rng), sideways_miss_um=middle(per["sideways_miss_um"], seed, rng),
                closer_than_no_change=share(per["ratio"] < 1.0, both, seed, rng),
                closer_than_no_change_by_score=share(per["score"] < still["score"], both, seed, rng),
                main_clump_split=share(per["split"], counted, seed, rng), main_clump_took_in_others=share(per["took_in"], counted, seed, rng),
                first_test_yardstick=dict(distance_left_over_needed=middle(np.where(counted, per["ratio_all"], np.nan), seed, rng),
                                          closer_than_no_change=share(per["ratio_all"] < 1.0, both, seed, rng),
                                          closer_than_no_change_all_clumps=share(per["score_all"] < still["score_all"], both, seed, rng)))


def together(flags, counted, seed, rng):
    """几次训练放在一起：算数的（训练 × 案例）里 flags 为真的占几成，和它的 95 % 范围。"""
    flags, counted = np.asarray(flags, float) * counted, np.asarray(counted, float)
    return dict(interval(lambda times: float((flags * times).sum() / (counted * times).sum()), seed, rng), cases=int(counted.sum()))


def gap(flags_a, counted_a, flags_b, counted_b, seed, rng):
    """两种模型各自几次训练放在一起，flags 为真的占几成之差（a − b），重抽时两边用同样的运行。"""
    part = lambda flags, counted, times: (np.asarray(flags, float) * counted * times).sum() / (np.asarray(counted, float) * times).sum()
    return interval(lambda times: float(part(flags_a, counted_a, times) - part(flags_b, counted_b, times)), seed, rng)


def compared(a, b, seed, rng):
    """同一个案例上 a 和 b 两组旋钮（per_case 给出的）：a 更近的占几成，两边之差（a − b）的中位数。"""
    both = a["counted"] & b["counted"]
    with np.errstate(invalid="ignore"):  # 两边都是无穷大（主要的团都没配上）时差是 nan，不参加
        return dict(closer=share(a["ratio"] < b["ratio"], both, seed, rng), better_score=share(a["score"] < b["score"], both, seed, rng),
                    distance_left_over_needed=middle(np.where(both, a["ratio"] - b["ratio"], np.nan), seed, rng),
                    score=middle(np.where(both, a["score"] - b["score"], np.nan), seed, rng))


def picked(plans, group, seed, rng):
    """一组旋钮长什么样：竖通道里最大的声压、开着几片、音调落在低、中、高三段（slope.BANDS_MHZ）的各占几成。"""
    tone, everyone = plans[f"{group}_tone_Hz"] / 1e6, np.ones(len(seed), bool)
    return dict(stem_peak_kPa=middle(plans[f"{group}_stem_peak_Pa"] / 1e3, seed, rng),
                discs_on=middle((plans[f"{group}_strength"] > 0).sum(axis=1).astype(float), seed, rng),
                tone_share={f"{low:g}-{high:g} MHz": share((tone > low - 0.01) & (tone < high + 0.01), everyone, seed, rng) for low, high, _ in BANDS_MHZ})


def numbers(first_plans, first, models, kinds, rng):
    """图上和回答里用到的全部数。返回（dict，每一组旋钮在每个案例上的量）。
    first：第一次测试重比的结果；models：{名字: (PLANS, JUDGED, PLANS.json)}；kinds：{"plain": [名字…], "mix": [名字…]}。"""
    seed, cases = first_plans["seed"], np.arange(len(first_plans["row"]))
    per = dict(still=per_case(first, "still"), random=per_case(first, "random"), first=per_case(first, "planner"), replay=per_case(first, "replay"))
    per.update({name: per_case(judged, "planner") for name, (_, judged, _) in models.items()})
    needed = per["still"]["needed"]
    out = dict(cases=int(len(cases)), runs=int(len(np.unique(seed))), needed_move_um=middle(needed, seed, rng),
               goal_took_in_others=int((first["goal_main_others"] > 0).sum()),
               groups={name: summary(per[name], per["still"], seed, rng) for name in per}, versus_first_model={}, believed={}, outlet={},
               move_size={})
    everyone = np.ones(len(cases), bool)
    out["picked_knobs"] = dict(replay=picked(first_plans, "replay", seed, rng), random=picked(first_plans, "random", seed, rng),
                               first=picked(first_plans, "planner", seed, rng), **{name: picked(plans, "planner", seed, rng) for name, (plans, _, _) in models.items()})
    for name, (plans, judged, record) in models.items():
        group = out["groups"][name]
        group.update(not_finished=int((~judged["planner_done"]).sum()), start_differs=int((judged["planner_done"] & ~judged["planner_same_start"]).sum()),
                     planning_seconds=record["seconds"], model_dir=record["model_dir"],
                     same_candidates_as_first_test=bool(all(np.array_equal(plans[f"random_{key}"], first_plans[f"random_{key}"])
                                                            for key in ("tone_Hz", "strength", "timing_rad", "amplitude_Pa_eq"))),
                     tone_same_as_original=share(plans["planner_tone_Hz"] == plans["replay_tone_Hz"], everyone, seed, rng),
                     tone_near_original=share(np.abs(plans["planner_tone_Hz"] - plans["replay_tone_Hz"]) <= TONE_NEAR_HZ + 1.0, everyone, seed, rng),
                     same_tone_as_first_model=share(plans["planner_tone_Hz"] == first_plans["planner_tone_Hz"], everyone, seed, rng),
                     original_knobs_rank_percent=middle(100.0 * (plans["replay_rank"] + 1) / (record["settings"]["search"]["candidates"] + 1), seed, rng),
                     planner_round=np.bincount(plans["planner_round"], minlength=plans["round_best"].shape[1]).tolist(),
                     model_scores_planner_knobs_better_than_original_knobs=share(plans["planner_score"] < plans["replay_score"], everyone, seed, rng))
        out["versus_first_model"][name] = compared(per[name], per["first"], seed, rng)
        thought = judged["planner_believed_main_apart_um"][cases, judged["main"]]
        both = np.isfinite(thought) & np.isfinite(per[name]["left_um"])
        per[name].update(believed=thought, tone_Hz=plans["planner_tone_Hz"],
                         believed_moved=moved_um(needed, judged["planner_believed_main_progress"][cases, judged["main"]], thought),
                         random_believed_moved=moved_um(needed, judged["random_believed_main_progress"][cases, judged["main"]],
                                                        judged["random_believed_main_apart_um"][cases, judged["main"]]))
        out["believed"][name] = dict(cases=int(both.sum()), model_believed_left_um=middle(np.where(both, thought, np.nan), seed, rng),
                                     simulator_left_um=middle(np.where(both, per[name]["left_um"], np.nan), seed, rng),
                                     model_believed_score=middle(plans["planner_score"], seed, rng), simulator_score=middle(per[name]["score"], seed, rng),
                                     simulated_over_believed=middle(np.where(both, per[name]["left_um"] / np.maximum(thought, 1e-9), np.nan), seed, rng))
    out["groups"]["first"].update(tone_same_as_original=share(first_plans["planner_tone_Hz"] == first_plans["replay_tone_Hz"], everyone, seed, rng))
    per["first"]["tone_Hz"], per["replay"]["tone_Hz"], per["random"]["tone_Hz"] = (first_plans[f"{g}_tone_Hz"] for g in ("planner", "replay", "random"))

    # 同一种模型的几次训练放在一起；两种模型之差
    stack = lambda kind, key: np.stack([per[name][key] for name in kinds[kind]])
    flags = dict(closer_than_no_change=lambda kind: stack(kind, "ratio") < 1.0,
                 closer_than_no_change_by_score=lambda kind: stack(kind, "score") < per["still"]["score"],
                 closer_than_first_model=lambda kind: stack(kind, "ratio") < per["first"]["ratio"],
                 main_clump_split=lambda kind: stack(kind, "split"), main_clump_took_in_others=lambda kind: stack(kind, "took_in"))
    out["trainings_together"] = {kind: {key: together(make(kind), stack(kind, "counted") & (per["first"]["counted"] if "first" in key else True), seed, rng)
                                        for key, make in flags.items()} for kind in kinds}
    out["with_outlet_minus_no_outlet"] = {key: gap(make("mix"), stack("mix", "counted"), make("plain"), stack("plain", "counted"), seed, rng)
                                          for key, make in flags.items()}
    out["by_needed_move"] = []
    for low, high in zip((0.0, *NEEDED_EDGES_UM), (*NEEDED_EDGES_UM, np.inf)):
        band = (needed >= low) & (needed < high)
        row = dict(from_um=low, to_um=high if np.isfinite(high) else None, cases=int(band.sum()))
        for name in ("random", "first"):
            row[name] = share(per[name]["ratio"] < 1.0, band & per[name]["counted"], seed, rng)
        for kind in kinds:
            row[kind] = together(stack(kind, "ratio") < 1.0, stack(kind, "counted") & band, seed, rng)
        out["by_needed_move"].append(row)

    # 主要的团挪了多远：仿真器算出来的 ÷ 模型认为的（同一种模型的几次训练放在一起；随便抽的旋钮、规划程序挑的旋钮分开）。
    # 第一次测试的模型认为的那一头，用的是它原来的比法（所有的团一起配对）里配给主要的团的那个答案。
    old_believed = lambda group: moved_um(needed, first[f"{group}_believed_progress"][cases, first["main"]], first[f"{group}_believed_apart_um"][cases, first["main"]])
    sides = dict(first=(seed, old_believed("random"), per["random"]["moved_um"], old_believed("planner"), per["first"]["moved_um"]))
    for kind, names in kinds.items():
        sides[kind] = (np.tile(seed, len(names)), np.concatenate([per[name]["random_believed_moved"] for name in names]), np.tile(per["random"]["moved_um"], len(names)),
                       *(np.concatenate([per[name][key] for name in names]) for key in ("believed_moved", "moved_um")))
    for kind, (seeds, *pairs) in sides.items():
        out["move_size"][kind] = {}
        for group, thought, got in zip(("random", "planner"), pairs[::2], pairs[1::2]):
            both = np.isfinite(thought) & np.isfinite(got)
            out["move_size"][kind][group] = dict(cases=int(both.sum()), model_believed_um=middle(np.where(both, thought, np.nan), seeds, rng),
                                                 simulator_um=middle(np.where(both, got, np.nan), seeds, rng),
                                                 model_believed_over_needed=middle(np.where(both, thought, np.nan) / np.tile(needed, len(seeds) // len(needed)), seeds, rng),
                                                 simulator_over_believed=middle(np.where(both, got / np.maximum(thought, 1e-9), np.nan), seeds, rng),
                                                 simulator_over_believed_percentiles={str(q): float(np.percentile((got / np.maximum(thought, 1e-9))[both], q))
                                                                                      for q in (25, 75)})
    # 出口事先的把握（至少有一个近邻的泡会混进来 = 1 − "谁也没混进来"那种假设的可能），和仿真器算出来有没有混进别处的泡
    sure, took, counted = {}, {}, {}
    for group, truth in (("random", per["random"]), ("planner", None)):
        sure[group] = np.stack([1.0 - models[name][0][f"{group}_weight"][:, 0] for name in kinds["mix"]])
        took[group] = np.stack([(truth or per[name])["took_in"] for name in kinds["mix"]])
        counted[group] = np.stack([(truth or per[name])["counted"] for name in kinds["mix"]])
        mean = lambda which: interval(lambda times: float((sure[group] * which * times).sum() / np.maximum((which * times).sum(), 1e-12)), seed, rng)
        out["outlet"][group] = dict(counted=int(counted[group].sum()), took_in_others=int((took[group] & counted[group]).sum()),
                                    took_in_others_each_training=[int((t & c).sum()) for t, c in zip(took[group], counted[group])],
                                    ranking_each_training=[float(ranking(s[c], t[c])) if t[c].any() else None  # 一个混进来的都没有时排不了
                                                           for s, t, c in zip(sure[group], took[group], counted[group])],
                                    confidence_when_took_in=mean(took[group] & counted[group]), confidence_when_not=mean(~took[group] & counted[group]))
    # 规划程序挑的旋钮减去随便抽的旋钮（同一批案例上；同一种模型的几次训练放在一起）：主要的团裂开、混进别处的泡的案例各差几成
    sides = dict(first=[per["first"]], **{kind: [per[name] for name in names] for kind, names in kinds.items()})
    out["planner_minus_random"] = {kind: {name: gap(np.stack([one[key] for one in ones]), np.stack([one["counted"] for one in ones]),
                                                    np.stack([per["random"][key]] * len(ones)), np.stack([per["random"]["counted"]] * len(ones)), seed, rng)
                                          for name, key in (("main_clump_split", "split"), ("main_clump_took_in_others", "took_in"))}
                                   for kind, ones in sides.items()}
    per.update(sure=sure, took=took, sure_counted=counted)
    return out, per


def draw_examples(fig, grid, data_dir, first_dir, first_plans, first, new_dir, plans, judged, per, new_name, stem, discs):
    """a 图。返回每个例子是哪个案例、几个数。"""
    old, new, needed = per["first"], per[new_name], per["still"]["needed"]
    clear = np.flatnonzero(old["counted"] & new["counted"] & np.isfinite(old["left_um"]) & np.isfinite(new["left_um"])
                           & (needed > EXAMPLE_MOVE_UM[0]) & (needed < EXAMPLE_MOVE_UM[1]))
    sides = (("planner", first_dir, first_plans, first, np.load(first_dir / "EXECUTED.npz"), old, "first model"),
             ("planner", new_dir, plans, judged, np.load(new_dir / "EXECUTED.npz"), new, "with outlet"))
    picked = []
    for column, (name, percent) in enumerate(EXAMPLES):
        k = int(clear[pick(new["ratio"][clear] - old["ratio"][clear], percent)])
        seed, step, slot, clump = int(first_plans["seed"][k]), int(first_plans["step"][k]), int(first["main"][k]), int(first["clump"][k])
        run = Run(data_dir / "runs" / f"run_{seed:06d}")
        s, first_frame, last_frame = run.samples, step * run.frames_per_step, (step + 1) * run.frames_per_step
        start, goal = s["before"][step, clump], s["after"][step, slot]
        shown = []  # 每一格：（运行, {编号: 颜色}, 主要的团算出来的样子, 模型认为的样子, 这一组的旋钮, 说明）
        for group, folder, side_plans, side_judged, executed, side, note in sides:
            side_run, outcome = executed_run(run, folder / "executions" / f"case_{k:03d}_{group}")
            mine = executed[f"{group}_after_mask"][k] & (executed[f"{group}_after_from"][k][:, clump] > 0)
            got = executed[f"{group}_after"][k, side_judged[f"{group}_main_pair"][k, slot]]
            answer = side_plans[f"{group}_answer"][k]
            if f"{group}_weight" in side_plans:  # 带出口的模型：最可能的那种假设；配给目标的是这种假设里的第几个格子
                answer, pair = answer[side_plans[f"{group}_weight"][k].argmax()], side_judged[f"{group}_believed_main_pair"][k, slot]
            else:
                pair = side_judged[f"{group}_believed_pair"][k, slot]
            believed = answer[pair] if pair >= 0 else None  # 模型的答案里没有团配给这个目标团时不画
            shown.append((side_run, {int(i): BLUE for i in outcome["after_id"][mine]}, got, believed, side_plans, note))
        points = np.array([start[:2], goal[:2]] + [point[:2] for _, _, got, believed, _, _ in shown for point in (got, believed) if point is not None])
        centre = (points.min(axis=0) + points.max(axis=0)) / 2
        half = max(np.ptp(points, axis=0).max() / 2 + 0.75 * max(start[3], goal[3], *(got[3] for _, _, got, _, _, _ in shown)) + 8.0, WINDOW_LEAST_UM)
        outline = lambda which, frame, ident: next((along, across) for i, along, across in which.outlines(frame) if i == ident)
        before_outline, goal_id = outline(run, first_frame, int(s["before_id"][step, clump])), int(s["after_id"][step, slot])
        for part, (which, colours, got, believed, side_plans, note) in enumerate([(run, {goal_id: GREEN}, None, None, first_plans, "original knobs")] + shown):
            ax = fig.add_subplot(grid[0, 3 * column + part])
            draw_window(ax, which, last_frame, stem, colours, centre, half, note=note, others=False)
            ax.plot(*before_outline, color=DARK, lw=0.7, ls=DASH)
            if part:
                ax.plot(*outline(run, last_frame, goal_id), color=GREEN, lw=1.0)
                if believed is not None:
                    ax.add_patch(Ellipse(believed[:2], believed[3], believed[4], angle=believed[5], fill=False, edgecolor=ORANGE, lw=0.9))
            for to, colour in ((goal[:2], GREEN),) + (((got[:2], BLUE),) if part else ()):
                ax.annotate("", xy=to, xytext=start[:2], arrowprops=dict(arrowstyle="-|>", color=colour, lw=0.9, mutation_scale=5, shrinkA=0, shrinkB=0))
            ax.plot(*start[:2], "o", ms=1.6, color="k", mec="none")
            ax.set_xlabel(f"needs {needed[k]:.0f} µm" if part == 0 else f"{(old, new)[part - 1]['left_um'][k]:.0f} µm left", fontsize=6, labelpad=1.5)
            if part == 1:
                ax.set_title(name, fontsize=7, pad=3)
            if column == 0 and part == 0:
                style.letter(ax, "a", dx=0.0, dy=1.03)
            group = "planner" if part else "replay"
            style.dial_ring(fig.add_subplot(grid[1, 3 * column + part]), discs, side_plans[f"{group}_strength"][k] > 0, side_plans[f"{group}_strength"][k],
                            side_plans[f"{group}_timing_rad"][k], side_plans[f"{group}_tone_Hz"][k], side_plans[f"{group}_stem_peak_Pa"][k])
        picked.append(dict(example=name, percentile=percent, case=k, dataset_row=int(first_plans["row"][k]), seed=seed, step=step + 1, clear_cases=int(len(clear)),
                           needed_um=float(needed[k]), first_model_left_um=float(old["left_um"][k]), with_outlet_left_um=float(new["left_um"][k]),
                           original_tone_MHz=float(first_plans["replay_tone_Hz"][k] / 1e6), first_model_tone_MHz=float(first_plans["planner_tone_Hz"][k] / 1e6),
                           with_outlet_tone_MHz=float(plans["planner_tone_Hz"][k] / 1e6),
                           outlet_confidence_some_neighbour_mixes_in=float(1.0 - plans["planner_weight"][k, 0])))
    return picked


def figure(site, data_dir, first_dir, test_dir, out_dir, kinds):
    first_plans, first = np.load(first_dir / "PLANS.npz"), np.load(test_dir / "first_test" / "JUDGED.npz")
    models = {name: (np.load(test_dir / name / "PLANS.npz"), np.load(test_dir / name / "JUDGED.npz"), json.loads((test_dir / name / "PLANS.json").read_text()))
              for names in kinds.values() for name in names}
    rng = np.random.default_rng(0)
    out, per = numbers(first_plans, first, models, kinds, rng)
    generator_cfg = json.loads((data_dir / "runs" / f"run_{first_plans['seed'][0]:06d}" / "RUN.json").read_text())["config"]
    stem, discs = walled_stem_um(site, generator_cfg), helmet.load_discs(HERE / generator_cfg["helmet"]["file"])
    shown_model = kinds["mix"][0]

    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 8.6))
    top = fig.add_gridspec(2, 9, left=0.012, right=0.988, top=0.948, bottom=0.735, wspace=0.07, hspace=0.2, height_ratios=[1.0, 0.86])
    out["examples"] = dict(model=shown_model, cases=draw_examples(fig, top, data_dir, first_dir, first_plans, first, test_dir / shown_model, *models[shown_model][:2],
                                                                  per, shown_model, stem, discs))
    fig.legend(handles=[Line2D([], [], color=DARK, lw=0.7, ls=DASH, label="main clump, start of step"), Line2D([], [], color=GREEN, lw=1.0, label="goal"),
                        Line2D([], [], color=BLUE, lw=1.0, label="simulator, planner's knobs"), Line2D([], [], color=ORANGE, lw=0.9, label="model's belief, planner's knobs"),
                        Line2D([], [], color="k", lw=1.0, label="channel wall")],
               loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=5, handlelength=1.8, columnspacing=1.4, borderaxespad=0.3)
    key = [Line2D([], [], ls="none", ms=4, mew=0.9, label=label, **MARKS[name]) for name, label in
           (("random", "random knobs"), ("first", "planner, first model (4 clumps, all scored)"), ("plain", "planner, main clump + neighbours"),
            ("mix", "planner, main clump + neighbours + mix-in outlet"), ("replay", "original knobs"))]
    fig.legend(handles=key[:3], loc="upper center", bbox_to_anchor=(0.5, 0.708), ncol=3, handletextpad=0.3, columnspacing=1.6, borderaxespad=0.0)
    fig.legend(handles=key[3:] + [Line2D([], [], color=GREY, lw=0.8, ls=DASH, label="no change")], loc="upper center", bbox_to_anchor=(0.5, 0.69), ncol=3,
               handletextpad=0.3, columnspacing=1.6, borderaxespad=0.0)
    low = fig.add_gridspec(3, 3, left=0.075, right=0.985, top=0.645, bottom=0.05, wspace=0.42, hspace=0.52)
    order = ("random", "first", "plain", "mix", "replay")
    members = lambda name: kinds.get(name, [name])
    spots = lambda name: [order.index(name) + SIDE * (n - (len(members(name)) - 1) / 2) for n in range(len(members(name)))]

    def across(ax, key):
        """每一组旋钮一个数（同一种模型的几次训练并排）。"""
        for name in order:
            for x, member in zip(spots(name), members(name)):
                bar(ax, x, out["groups"][member][key], MARKS[name], size=3.6)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([LABELS[name] for name in order])
        ax.set_xlim(-0.6, len(order) - 0.4)

    ax = fig.add_subplot(low[0, 0])  # b：还差多少 ÷ 要挪多少
    for name in order:
        for x, member in zip(spots(name), members(name)):
            spread = out["groups"][member]["distance_left_over_needed_percentiles"]
            ax.plot([x, x], [spread["25"], spread["75"]], color=FAINT, lw=3.2, solid_capstyle="butt", zorder=1)
    across(ax, "distance_left_over_needed")
    ax.axhline(1.0, color=GREY, lw=0.8, ls=DASH, zorder=2)
    ax.set_ylim(0, 2.0)
    ax.set_ylabel("Distance left / needed move")
    ax.legend(handles=[Line2D([], [], color=FAINT, lw=3.2, label="middle half of cases")], loc="upper right", bbox_to_anchor=(1.04, 1.06), handlelength=1.4)
    style.letter(ax, "b", dx=-0.2)

    ax = fig.add_subplot(low[0, 1])  # c：比不动更接近目标的占几成
    across(ax, "closer_than_no_change")
    ax.axhline(0.5, color=GREY, lw=0.5, ls=DASH, zorder=1)
    ax.set_ylim(0, 1.04)
    ax.set_ylabel("Share of cases closer\nto the goal than no change")
    style.letter(ax, "c", dx=-0.2)

    ax = fig.add_subplot(low[0, 2])  # d：走了该挪的几成
    for name in order:
        for x, member in zip(spots(name), members(name)):
            spread = out["groups"][member]["progress_percentiles"]
            ax.plot([x, x], [spread["25"], spread["75"]], color=FAINT, lw=3.2, solid_capstyle="butt", zorder=1)
    across(ax, "progress")
    ax.axhline(1.0, color=GREEN, lw=0.8, zorder=2)
    ax.axhline(0.0, color=GREY, lw=0.8, ls=DASH, zorder=2)
    ax.set_ylim(-0.6, 2.6)
    ax.set_ylabel("Fraction of the\nneeded move made")
    ax.legend(handles=[Line2D([], [], color=GREEN, lw=0.8, label="goal reached")], loc="upper right", bbox_to_anchor=(1.04, 1.06), handlelength=1.4)
    style.letter(ax, "d", dx=-0.2)

    for column, (letter, key, label) in enumerate((("e", "main_clump_split", "Share of cases in which\nthe main clump split"),
                                                   ("f", "main_clump_took_in_others", "Share of cases in which the main\nclump took in other bubbles"))):
        ax = fig.add_subplot(low[1, column])  # e：裂开了；f：混进了别处的泡
        across(ax, key)
        ax.set_ylim(0, None)
        ax.set_ylabel(label)
        style.letter(ax, letter, dx=-0.2)

    plain_number = FuncFormatter(lambda value, _: f"{value:g}")
    ax = fig.add_subplot(low[1, 2])  # g：挪了多远，模型认为的和仿真器算出来的
    span = (0.3, 300.0)
    ax.plot(span, span, color=GREY, lw=0.6, ls=DASH, zorder=1)
    for thought, got, mark in ((np.concatenate([per[name]["random_believed_moved"] for name in kinds["mix"]]), np.tile(per["random"]["moved_um"], len(kinds["mix"])),
                                dict(MARKS["random"], mfc="white")),
                               (*(np.concatenate([per[name][key] for name in kinds["mix"]]) for key in ("believed_moved", "moved_um")), MARKS["mix"])):
        both = np.isfinite(thought) & np.isfinite(got)
        ax.plot(np.clip(thought[both], *span), np.clip(got[both], *span), ls="none", ms=2.2, mew=0.4, zorder=2, **mark)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*span)
    ax.set_ylim(*span)
    ax.set_aspect("equal")
    ax.xaxis.set_major_formatter(plain_number)
    ax.yaxis.set_major_formatter(plain_number)
    ax.set_xlabel("Move made, model's belief (µm)")
    ax.set_ylabel("Move made, simulator (µm)")
    ax.legend(handles=[Line2D([], [], ls="none", ms=3, mew=0.5, label="random knobs", **dict(MARKS["random"], mfc="white")),
                       Line2D([], [], ls="none", ms=3, mew=0.5, label="planner's knobs", **MARKS["mix"])],
              loc="lower right", bbox_to_anchor=(1.04, -0.02), handletextpad=0.2, borderaxespad=0.2)
    style.letter(ax, "g", dx=-0.2)

    ax = fig.add_subplot(low[2, 0])  # h：模型认为的，仿真器算出来的
    thought, got = (np.concatenate([per[name][key] for name in kinds["mix"]]) for key in ("believed", "left_um"))
    both = np.isfinite(thought) & np.isfinite(got)
    span = (0.3, 1.5 * max(thought[both].max(), got[both].max()))
    ax.plot(span, span, color=GREY, lw=0.6, ls=DASH, zorder=1)
    ax.plot(np.maximum(thought[both], span[0]), np.maximum(got[both], span[0]), ls="none", ms=2.2, mew=0.4, zorder=2, **MARKS["mix"])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*span)
    ax.set_ylim(*span)
    ax.set_aspect("equal")
    ax.xaxis.set_major_formatter(plain_number)
    ax.yaxis.set_major_formatter(plain_number)
    ax.set_xlabel("Distance left, model's belief (µm)")
    ax.set_ylabel("Distance left, simulator (µm)")
    style.letter(ax, "h", dx=-0.2)

    ax = fig.add_subplot(low[2, 1])  # i：出口事先的把握
    for x, group in enumerate(("random", "planner")):
        bar(ax, x - 0.14, out["outlet"][group]["confidence_when_took_in"], dict(marker="o", color=ORANGE, mfc=ORANGE))
        bar(ax, x + 0.14, out["outlet"][group]["confidence_when_not"], dict(marker="o", color=ORANGE, mfc="white"))
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["random\nknobs", "planner's\nknobs"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Outlet's confidence that\na neighbour mixes in")
    ax.legend(handles=[Line2D([], [], ls="none", marker="o", ms=4, color=ORANGE, mfc=ORANGE, label="simulator: took in other bubbles"),
                       Line2D([], [], ls="none", marker="o", ms=4, color=ORANGE, mfc="white", label="simulator: did not")],
              loc="upper right", bbox_to_anchor=(1.04, 1.06), handletextpad=0.2)
    style.letter(ax, "i", dx=-0.2)

    ax = fig.add_subplot(low[2, 2])  # j：按要挪多远分三档
    bands = out["by_needed_move"]
    for n, name in enumerate(("random", "first", "plain", "mix")):
        for x, band in enumerate(bands):
            bar(ax, x + 0.2 * (n - 1.5), band[name], MARKS[name], size=3.6)
    ax.axhline(0.5, color=GREY, lw=0.5, ls=DASH, zorder=1)
    ax.set_xticks(range(len(bands)))
    ax.set_xticklabels([f"< {band['to_um']:g}" if band["from_um"] == 0 else f"≥ {band['from_um']:g}" if band["to_um"] is None
                        else f"{band['from_um']:g}–{band['to_um']:g}" for band in bands])
    ax.set_xlim(-0.6, len(bands) - 0.4)
    ax.set_ylim(0, 1.04)
    ax.set_xlabel("Needed move of the main clump (µm)")
    ax.set_ylabel("Share of cases closer to the\ngoal than no change (position)")
    style.letter(ax, "j", dx=-0.2)

    style.save(fig, out_dir, "fig_planner_main_clump")
    plt.close(fig)
    return out


def main(site_json, data_dir, first_dir, test_dir, out_dir, plain, mix):
    style.use_arial()
    site = json.loads(Path(site_json).read_text())
    out = figure(site, Path(data_dir), Path(first_dir), Path(test_dir), Path(out_dir), dict(plain=plain.split(","), mix=mix.split(",")))
    out.update(first_dir=str(Path(first_dir).resolve()), test_dir=str(Path(test_dir).resolve()), bootstraps=BOOTSTRAPS)
    (Path(out_dir) / "PLANNER_MAIN_CLUMP.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:8])
