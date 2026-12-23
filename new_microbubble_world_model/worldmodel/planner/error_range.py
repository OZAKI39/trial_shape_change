"""给模型的预测标一个“实测的误差范围”：从已有的闭环记录里量出预测和实际差多少，按动作的类别各取一个分位数。

用法（在本工程根目录；只要 numpy，两个环境都行）：
    python -m worldmodel.planner.error_range calibrate CONFIG_JSON                     # 定范围，写 <model_dir>/ERROR_RANGE.json
    python -m worldmodel.planner.error_range inside RANGE_JSON LOOP_DIR [LOOP_DIR …]   # 一批闭环记录里落在范围内的占多少（只打印）
CONFIG_JSON：configs/error_range.json（用哪几遍闭环、哪种控制器、范围要盖住的比例）。RANGE_JSON：calibrate 写的 ERROR_RANGE.json。
LOOP_DIR：planner/closed_loop.py collect 写过的闭环文件夹（CLOSED_LOOP.json 里是配置和任务的清单，每条任务的决策记录在
tasks/<任务名>/RESULT.json 的 history 里）。

为什么要它：模型每次只说“团会落在这里”，不说“可能差多少”；三份模型之间的分歧又远小于实际的偏差，不能当误差估计。这里只做统计，
不跑仿真、不跑闭环、不训练，控制器不用这个范围。思路借自 Marques & Berenson 2024（arXiv:2409.08249）；用的只是最简单的形式：
按动作的类别分组，各取实测偏差的一个分位数，不是他们的整套方法。

一条样本（samples）= 指定的那种控制器实际执行的一个动作，并且
    挑的不是“全关”；
    三份模型对挑中的候选都答得出团；
    动作正常做完，之后有量到的状态：下一个决策点的 state；任务的最后一个动作用任务结束时的 state，任务不是照 NORMAL_ENDS 里的
    方式结束的（出事、被甩、出了画面、仿真提前结束、仿真器那一侧没有再给候选），最后那个动作不算。
几遍闭环之间有很多重复的决策：起点、任务种类、动作前的状态、挑的候选、提前量（只有搬运有）都相同的算同一条，只留头一条。

偏差：
    位置偏差（微米）= 动作做完后量到的团心，到三份模型预测的团心的平均值的距离
    形状偏差        = 动作做完后量到的 ln(长 ÷ 宽) 减三份模型预测的平均值，取绝对值
三份模型的分歧（只报告，不进范围）= 三份预测在每个方向上的标准差（除以 3，不是除以 2）；位置取沿、横两个方向合成的长度，形状直接用。

动作分两类（ACTIONS）：transport = 搬运（那一遍闭环的配置 transport.numbers 里的候选，两步的动作）；other = 其余一步的候选。

范围（range_of）：一类动作、一个量的 n 个偏差从小到大排好，取第 ceil((n + 1) × coverage) 个；这个序号超过 n 就不出范围（样本不够）。
用法：一个新的动作做完以后，偏差不超过它那一类的范围就算“在范围内”；一批记录里在范围内的比例（inside）应当在 coverage 上下，
低得多就说明模型在这批记录的条件下不如标范围时准。

留一个起点的检查（leave_one_start_out）：起点轮流留出，用其余起点的样本定范围，数留出的那个起点有多少条落在范围内，几次的条数相加。
它就是 inside 这个问法的头一次使用。

ERROR_RANGE.json：config = 用的设置（用了哪几遍闭环在 loops 里）；samples = 样本是怎么数出来的；ranges = 每类、每个量的范围
（samples 条里的第 rank 个）；report = 顺带报告的几样（留一个起点的检查、偏差和分歧的中位数、不分类合成一个位置范围、
搬运的位置偏差不超过几微米的条数）。
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

NORMAL_ENDS = ("reached", "steps used up")   # 任务照这两种方式结束时，最后一个动作是正常做完的
ACTIONS = ("transport", "other")             # 动作的两类
QUANTITIES = ("position_um", "shape_ln")     # 两个量：位置偏差（微米）、形状偏差（ln(长 ÷ 宽) 之差）


def samples(loop_dirs, controller):
    """几遍闭环里 controller 这种控制器执行过的动作 → (样本, 怎么数出来的)。
    样本：一个动作一个 dict —— loop、task、start（起点的编号）、kind（任务种类）、step、candidate、action（ACTIONS 里的一个）、
    lead_um（搬运的提前量，别的动作是 None）、error（两个量的偏差）、spread（三份模型在两个量上的分歧）、
    predicted（三份模型预测的沿、横、ln(长 ÷ 宽)；模型 × 3）、measured（动作做完后量到的这三个数）。重复的决策只留头一条。
    怎么数出来的：decisions（这种控制器的全部决策）、left_out（三种不算的各几次）、counted、repeats（重复的条数）、
    largest_difference_between_repeats（重复的和留下的那一条比，预测、结果各差多少）、kept 和每一类、每个起点各几条、
    model_dirs（各遍闭环用的模型，不同的各列一次）。"""
    kept, model_dirs = {}, []
    left_out = dict(all_off=0, not_every_model_answered=0, last_action_of_a_task_not_ended_normally=0)
    decisions, repeats, differences = 0, 0, dict(predicted=0.0, measured=0.0)
    for loop_dir in loop_dirs:
        loop = json.loads((Path(loop_dir) / "CLOSED_LOOP.json").read_text())
        transport = loop["config"]["transport"]
        if loop["config"]["model_dirs"] not in model_dirs:
            model_dirs.append(loop["config"]["model_dirs"])
        for listed in loop["results"]:
            if listed["controller"] != controller:
                continue
            one = json.loads((Path(loop_dir) / "tasks" / listed["name"] / "RESULT.json").read_text())
            # 每个动作做完以后量到的状态：下一个决策点的；最后一个动作用任务结束时的，任务不是正常结束的就没有
            after = [step["state"] for step in one["history"][1:]] + [one["state"] if one["ended"] in NORMAL_ENDS else None]
            for step, state in zip(one["history"], after):
                decisions += 1
                if step["candidate"] is None:
                    left_out["all_off"] += 1
                    continue
                pick = step["numbers"].index(step["candidate"])
                if not all(answered[pick] for answered in step["models"]["answered"]):
                    left_out["not_every_model_answered"] += 1
                    continue
                if state is None:
                    left_out["last_action_of_a_task_not_ended_normally"] += 1
                    continue
                moving = step["candidate"] in transport["numbers"]
                lead = None
                if moving:                                        # 没有自动调提前量的闭环里记录里没有这一项，用的是配置里固定的那个
                    lead = step["ahead_um"][transport["numbers"].index(step["candidate"])] if "ahead_um" in step else transport["ahead_um"]
                place = np.array(step["models"]["place_um"])[:, pick]           # 模型 × 2（沿、横）
                ratio = np.array(step["models"]["ratio_ln"])[:, pick]           # 模型
                predicted = np.column_stack([place, ratio])
                measured = np.array([state["along_um"], state["across_um"], state["ratio_ln"]])
                key = (one["seed"], one["kind"], json.dumps(step["state"], sort_keys=True), step["candidate"], lead)
                if key in kept:
                    repeats += 1
                    differences = {name: max(differences[name], float(np.abs(value - kept[key][name]).max()))
                                   for name, value in (("predicted", predicted), ("measured", measured))}
                    continue
                kept[key] = dict(loop=str(loop_dir), task=one["name"], start=one["seed"], kind=one["kind"], step=step["step"],
                                 candidate=step["candidate"], action="transport" if moving else "other", lead_um=lead,
                                 error=dict(position_um=float(np.hypot(*(place.mean(0) - measured[:2]))),
                                            shape_ln=float(abs(measured[2] - ratio.mean()))),
                                 spread=dict(position_um=float(np.hypot(*place.std(0))), shape_ln=float(ratio.std())),
                                 predicted=predicted, measured=measured)
    some = list(kept.values())
    starts = sorted({one["start"] for one in some})
    counts = dict(decisions=decisions, left_out=left_out, counted=decisions - sum(left_out.values()), repeats=repeats,
                  largest_difference_between_repeats=dict(predictions=differences["predicted"], results=differences["measured"]), kept=len(some),
                  **{action: sum(one["action"] == action for one in some) for action in ACTIONS},
                  by_start={str(start): {action: sum(one["start"] == start and one["action"] == action for one in some) for action in ACTIONS}
                            for start in starts},
                  model_dirs=model_dirs)
    return some, counts


def rank_of(n, coverage):
    """n 个偏差里取第几个（从 1 数起）当范围：ceil((n + 1) × coverage)。"""
    return math.ceil((n + 1) * coverage - 1e-9)   # 减一点：乘积本该是整数时浮点数会略大（110 × 0.9 = 99.00000000000001），不减就多取一个


def range_of(errors, coverage):
    """一组偏差的范围 → dict(samples, rank, range)：从小到大第 rank 个。rank 超过条数时 range 是 None（样本不够）。"""
    rank = rank_of(len(errors), coverage)
    return dict(samples=len(errors), rank=rank, range=float(np.sort(errors)[rank - 1]) if rank <= len(errors) else None)


def ranges_of(some, coverage):
    """每一类动作、每个量各一个范围 → {类: {量: range_of 的结果}}。"""
    return {action: {quantity: range_of([one["error"][quantity] for one in some if one["action"] == action], coverage) for quantity in QUANTITIES}
            for action in ACTIONS}


def within(errors, limit):
    """errors 里不超过 limit 的有几个 → dict(samples, inside, share)。没有范围（limit 是 None）或者一个偏差也没有时 inside、share 是 None。"""
    count = None if limit is None or not errors else sum(error <= limit for error in errors)
    return dict(samples=len(errors), inside=count, share=None if count is None else count / len(errors))


def inside(some, ranges):
    """一批样本里落在范围内（偏差不超过它那一类的范围）的有几条 → {类: {量: within 的结果}}。ranges：{类: {量: 带 range 的 dict}}。"""
    return {action: {quantity: within([one["error"][quantity] for one in some if one["action"] == action], ranges[action][quantity]["range"])
                     for quantity in QUANTITIES} for action in ACTIONS}


def leave_one_start_out(some, coverage):
    """留一个起点的检查（见本文件开头）→ dict：by_start = 每次留出的起点上 inside 的结果，total = 几次的条数相加。
    哪一次留出的起点上有样本、其余起点却定不出范围，那一类、那个量的 total 的 inside 就是 None。"""
    starts = sorted({one["start"] for one in some})
    folds = {start: inside([one for one in some if one["start"] == start], ranges_of([one for one in some if one["start"] != start], coverage))
             for start in starts}
    total = {}
    for action in ACTIONS:
        total[action] = {}
        for quantity in QUANTITIES:
            each = [fold[action][quantity] for fold in folds.values() if fold[action][quantity]["samples"]]
            count = sum(one["samples"] for one in each)
            held = None if not each or any(one["inside"] is None for one in each) else sum(one["inside"] for one in each)
            total[action][quantity] = dict(samples=count, inside=held, share=None if held is None else held / count)
    return dict(total=total, by_start={str(start): fold for start, fold in folds.items()})


def calibrate(config_json):
    """定范围：读配置里那几遍闭环，写 <model_dir>/ERROR_RANGE.json（内容见本文件开头），并打印。"""
    cfg = json.loads(Path(config_json).read_text())
    some, counts = samples(cfg["loops"], cfg["controller"])
    strangers = [one for used in counts["model_dirs"] for one in used if Path(cfg["model_dir"]) not in Path(one).parents]
    if strangers:
        raise ValueError(f"这几遍闭环里有不是 {cfg['model_dir']} 的模型：{strangers}；范围是一版模型的属性，不能混着标")
    ranges = ranges_of(some, cfg["coverage"])
    of = lambda action, group, quantity: [one[group][quantity] for one in some if one["action"] == action]
    medians = {action: {quantity: dict(error=float(np.median(of(action, "error", quantity))),
                                       spread_between_models=float(np.median(of(action, "spread", quantity)))) for quantity in QUANTITIES}
               for action in ACTIONS}
    one_range = range_of([one["error"]["position_um"] for one in some], cfg["coverage"])    # 不分类，合成一个位置范围
    moved = np.array(of("transport", "error", "position_um"))
    record = dict(what="模型预测的实测误差范围（planner/error_range.py，README 第 59 节）。ranges：每一类动作（transport 搬运、other 其余一步的动作）、"
                       "每个量（position_um 位置偏差，微米；shape_ln 形状偏差，ln(长 ÷ 宽) 之差）的范围 = samples 个偏差从小到大第 rank 个。"
                       "一个动作做完以后偏差不超过它那一类的范围算“在范围内”。范围是 config.model_dir 这一版模型的属性，换了模型要重标；"
                       "用了哪几遍闭环的记录在 config.loops。",
                  config=cfg, samples=counts, ranges=ranges,
                  report=dict(leave_one_start_out=leave_one_start_out(some, cfg["coverage"]), medians=medians,
                              one_position_range_for_both_kinds=dict(
                                  **one_range, inside={action: within(of(action, "error", "position_um"), one_range["range"]) for action in ACTIONS}),
                              transport_position_error_within=dict(
                                  samples=len(moved), within_um={f"{limit:g}": int((moved <= limit).sum()) for limit in cfg["position_within_um"]})))
    out = Path(cfg["model_dir"]) / "ERROR_RANGE.json"
    out.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({name: value for name, value in record.items() if name != "config"}, indent=1, ensure_ascii=False))
    print("写了", out)


def inside_of(range_json, *loop_dirs):
    """一批闭环记录里落在范围内的占多少：用 RANGE_JSON 里的范围和它记的那种控制器，照同样的规矩取样本，打印每一类、每个量的条数和比例。"""
    record = json.loads(Path(range_json).read_text())
    some, counts = samples(loop_dirs, record["config"]["controller"])
    print(json.dumps(dict(range_json=str(range_json), ranges=record["ranges"], loops=[str(one) for one in loop_dirs], samples=counts,
                          inside=inside(some, record["ranges"])), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    dict(calibrate=calibrate, inside=inside_of)[sys.argv[1]](*sys.argv[2:])
