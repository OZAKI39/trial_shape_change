"""README 第 62 节（“第 12 轮改动清单：补偏离中心的闭环数据（固定显卡开关，成绩只看总数）”）要报的数。只读记录，不跑仿真、不跑模型。

用法（在本工程根目录）：python data/20261225_run_scripts/round12/report.py OUT_JSON

读的东西（都是这一轮写的，除了注明的）：
    data/20261225_closed_loop_off_centre             480 条收数据的闭环任务（collect_data.sh）
    models/20261225_unit_off_centre                  接着训出来的新模型：CRITERIA.json（四条判据）、ERROR_RANGE.json（重标的误差范围）
    data/20261225_off_centre_checks                  retold_<模型>_<组名>.json：确认考试里执行过的动作，新模型、默认模型各重答一遍（train.sh）
    data/20261225_closed_loop_off_centre_model       新模型的 26 条模型任务（closed_loop_new_model.sh）；inside_default_range.json
    data/20261225_run_logs/round12                   四个阶段的日志（pilot.log、rest.log、train.log、new_model.log）
    以前的：data/20261223_closed_loop_exam、data/20261224_closed_loop_exam_group_gpu（确认考试的两遍）、
            data/20261222_closed_loop_lead_20_steps_lengthened（默认模型在原来 8 道题上的一遍）、models/20261222_unit_tolerance/ERROR_RANGE.json

OUT_JSON 的内容（规矩 B：成绩只按总数读，不从单条任务下结论）：
    collected   480 条按控制器分（各 160 条）：到位几条、到位率和它的 95 % Wilson 区间、出事几条（因为出事、被甩或仿真提前结束而结束，
                同 closed_loop.py collect 的判据 2-1）、出了画面几条、步数用完几条、总步数；圆的起点、长的起点各一行；
                hand_and_model_intervals_overlap = 手工规则和模型两个区间有没有重叠（重叠 = 分不清）；探索控制器另记随机挑的占多少
    drift       强线形声阱（候选 5–8）的每一步：沿通道漂了多少（做完以后的沿通道位置减之前的）对之前离芯片中心的沿通道位置的直线拟合，
                斜率（带截距的和过原点的）、几步；new_data = 480 条里三种控制器的步合起来（各有几步另记），exam_two_runs_model = 确认考试
                两遍里 model 的步用同一段程序再算一次（清单里的 0.020 就是它）
    line_12_1   新模型的四条原有判据
    line_12_2   13 个离开中心的强拉长步（第 60 节确认考试里 model 执行的候选 5–8、执行时团在起点前方至少 100 微米）上，新模型预测的
                沿通道漂移 = 三个种子预测的沿通道位置的平均减当时的沿通道位置；13 步的平均不小于 2.5 微米算过。默认模型和实测的同列
    line_12_3   新模型重标的误差范围（只报告）：两类动作、两个量的范围，留一个起点的检查里盖住的比例；默认模型原来的范围、它盖住新模型
                这 26 条记录里的多少
    line_12_4   新模型的 26 条模型任务：到位几条、出事几条、总步数；出事 0 条并且到位不少于 24 条算过。默认模型在同样 26 道题上的
                记录同列（原来 8 道题那一遍没有开显卡开关）
    stages      四个机器阶段各自的开始、结束时刻（UTC）和用了多少分钟（日志里头一个和最后一个时刻）"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

LOOP = Path("data/20261225_closed_loop_off_centre")
MODEL = Path("models/20261225_unit_off_centre")
DEFAULT = Path("models/20261222_unit_tolerance")
CHECKS = Path("data/20261225_off_centre_checks")
NEW_LOOPS = Path("data/20261225_closed_loop_off_centre_model")
LOGS = Path("data/20261225_run_logs/round12")
EXAMS = (Path("data/20261223_closed_loop_exam"), Path("data/20261224_closed_loop_exam_group_gpu"))
EXPECTED_BEFORE = Path("data/20261222_closed_loop_lead_20_steps_lengthened")
GROUPS = ("back", "far", "across", "rounder", "move_reshape")
STRONG_LINES = (5, 6, 7, 8)                                           # 强的线形声阱的候选号
AHEAD_UM = 100.0                                                      # 12-2：执行时团在起点前方至少这么远
DRIFT_MIN_UM = 2.5                                                    # 12-2 的线
REACHED_MIN, EVENTS_MAX = 24, 0                                       # 12-4 的线


def badly(ended):
    """一条任务是不是因为出事、被甩或仿真提前结束而结束的（同 closed_loop.py collect 的判据 2-1）。"""
    return ended.startswith(("event", "simulation ended")) or ended == "flung"


def wilson(count, total, z=1.959964):
    """比例 count ÷ total 的 95 % Wilson 区间 [低, 高]。"""
    share, more = count / total, z * z / total
    half = z * math.sqrt(share * (1 - share) / total + more / (4 * total))
    return [(share + more / 2 - half) / (1 + more), (share + more / 2 + half) / (1 + more)]


def results_of(loop_dir):
    """一遍闭环里做完的任务的 RESULT.json（按 TASKS.json 的次序）。"""
    names = json.loads((loop_dir / "TASKS.json").read_text())
    return [json.loads((loop_dir / "tasks" / name / "RESULT.json").read_text()) for name in names if (loop_dir / "tasks" / name / "RESULT.json").is_file()]


def totals(some):
    """一批任务的总数（规矩 B 的三个数和它们的零头）。"""
    reached = sum(one["success"] for one in some)
    return dict(tasks=len(some), reached=reached, reached_share=reached / len(some), interval_95=wilson(reached, len(some)),
                events=sum(badly(one["ended"]) for one in some), out_of_view=sum(one["ended"] == "out of view" for one in some),
                steps_used_up=sum(one["ended"] == "steps used up" for one in some), total_steps=sum(one["steps"] for one in some))


def strong_line_steps(some):
    """一批任务里执行过的强线形声阱的步（做完以后量得到状态的）：(之前的沿通道位置, 沿通道漂了多少)，各一列。"""
    place, drift = [], []
    for one in some:
        after = [step["state"] for step in one["history"][1:]] + [one["state"]]
        for step, state in zip(one["history"], after):
            if step["candidate"] in STRONG_LINES and state is not None:
                place.append(step["state"]["along_um"])
                drift.append(state["along_um"] - step["state"]["along_um"])
    return np.array(place), np.array(drift)


def fitted(place, drift):
    """沿通道漂移对沿通道位置的直线拟合：斜率（带截距）、截距、过原点的斜率、几步、漂移的平均。"""
    slope, intercept = np.polyfit(place, drift, 1)
    return dict(steps=len(place), slope=float(slope), intercept_um=float(intercept), slope_through_origin=float((place * drift).sum() / (place * place).sum()),
                mean_drift_um=float(drift.mean()), place_low_high_um=[float(place.min()), float(place.max())])


def stage(log):
    """一个阶段的日志里头一个和最后一个时刻（UTC）和相隔多少分钟。"""
    stamps = re.findall(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", (LOGS / log).read_text())
    seconds = lambda stamp: (np.datetime64(stamp[:-1]) - np.datetime64("2026-12-25T00:00:00")) / np.timedelta64(1, "s")
    return dict(start=stamps[0], end=stamps[-1], minutes=float(seconds(stamps[-1]) - seconds(stamps[0])) / 60)


# 480 条收数据的任务
everything = results_of(LOOP)
collected = {}
for controller in ("hand", "model", "model_explore"):
    mine = [one for one in everything if one["controller"] == controller]
    collected[controller] = dict(totals(mine), round_starts=totals([one for one in mine if not one["long"]]), long_starts=totals([one for one in mine if one["long"]]))
entries = [step for one in everything if one["controller"] == "model_explore" for step in one["history"]]
collected["model_explore"].update(decisions=len(entries), random=sum(step["explored"] for step in entries),
                                  random_share=sum(step["explored"] for step in entries) / len(entries))
(low_a, high_a), (low_b, high_b) = collected["hand"]["interval_95"], collected["model"]["interval_95"]
collected["hand_and_model_intervals_overlap"] = bool(low_a <= high_b and low_b <= high_a)
collected["all"] = dict(tasks=len(json.loads((LOOP / "TASKS.json").read_text())), finished=len(everything), total_steps=sum(one["steps"] for one in everything))

# 强线形声阱的漂移对离中心的位置
exam = [one for folder in EXAMS for group in GROUPS for one in results_of(folder / group) if one["controller"] == "model"]
drift = dict(new_data=dict(fitted(*strong_line_steps(everything)),
                           steps_by_controller={controller: len(strong_line_steps([one for one in everything if one["controller"] == controller])[0])
                                                for controller in ("hand", "model", "model_explore")}),
             exam_two_runs_model=fitted(*strong_line_steps(exam)))

# 12-1
criteria = json.loads((MODEL / "CRITERIA.json").read_text())
line_12_1 = dict(criteria={name: bool(criteria[name]["passed"]) for name in ("1-1", "1-2", "1-3", "1-4")}, passed=bool(criteria["all_passed"]))

# 12-2
steps = []
for group in GROUPS:
    told = {name: json.loads((CHECKS / f"retold_{name}_{group}.json").read_text())["tasks"] for name in ("off_centre", "default")}
    for new, old in zip(told["off_centre"], told["default"]):
        if new["controller"] != "model" or "along_um" not in new["goal"]:
            continue
        start = json.loads((EXAMS[0] / group / "tasks" / new["name"] / "TASK.json").read_text())["start"]["along_um"]
        for a, b in zip(new["actions"], old["actions"]):
            if a["candidate"] in STRONG_LINES and a["state"]["along_um"] - start >= AHEAD_UM:
                steps.append(dict(group=group, task=new["name"], step=a["step"], candidate=a["candidate"], along_um=a["state"]["along_um"],
                                  new_model_um=float(np.mean(a["told"]["along_um"])) - a["state"]["along_um"],
                                  default_model_um=float(np.mean(b["told"]["along_um"])) - b["state"]["along_um"],
                                  measured_um=None if a["measured"] is None else a["measured"]["along_um"] - a["state"]["along_um"]))
mean = lambda name: float(np.mean([one[name] for one in steps if one[name] is not None]))
line_12_2 = dict(steps=len(steps), new_model_mean_um=mean("new_model_um"), default_model_mean_um=mean("default_model_um"), measured_mean_um=mean("measured_um"),
                 needed_um=DRIFT_MIN_UM, passed=bool(len(steps) == 13 and mean("new_model_um") >= DRIFT_MIN_UM), each=steps)

# 12-3
new_range, old_range = json.loads((MODEL / "ERROR_RANGE.json").read_text()), json.loads((DEFAULT / "ERROR_RANGE.json").read_text())
line_12_3 = dict(new_model=dict(samples=new_range["samples"]["kept"], ranges=new_range["ranges"], leave_one_start_out=new_range["report"]["leave_one_start_out"]["total"]),
                 default_model=dict(samples=old_range["samples"]["kept"], ranges=old_range["ranges"], leave_one_start_out=old_range["report"]["leave_one_start_out"]["total"]),
                 default_range_on_the_new_model_records=json.loads((NEW_LOOPS / "inside_default_range.json").read_text())["inside"])

# 12-4
rows = []
before = {("expected", one["name"]): one for one in results_of(EXPECTED_BEFORE)}
for k, folder in enumerate(EXAMS):
    for group in GROUPS:
        before.update({(group, one["name"], k): one for one in results_of(folder / group)})
for group in ("expected",) + GROUPS:
    for one in results_of(NEW_LOOPS / group):
        earlier = [before[(group, one["name"])]] if group == "expected" else [before[(group, one["name"], k)] for k in range(len(EXAMS))]
        rows.append(dict(group=group, name=one["name"], reached=one["success"], steps=one["steps"], ended=one["ended"],
                         default_model=[dict(reached=old["success"], steps=old["steps"], ended=old["ended"]) for old in earlier]))
new_totals = totals([one for group in ("expected",) + GROUPS for one in results_of(NEW_LOOPS / group)])
line_12_4 = dict(new_model=new_totals,
                 default_model=dict(expected=totals([one for one in results_of(EXPECTED_BEFORE) if one["controller"] == "model"]),
                                    exam_runs=[totals([one for group in GROUPS for one in results_of(folder / group) if one["controller"] == "model"]) for folder in EXAMS]),
                 needed=dict(reached_min=REACHED_MIN, events_max=EVENTS_MAX),
                 passed=bool(new_totals["tasks"] == 26 and new_totals["events"] <= EVENTS_MAX and new_totals["reached"] >= REACHED_MIN), each=rows)

record = dict(collected=collected, drift=drift, line_12_1=line_12_1, line_12_2=line_12_2, line_12_3=line_12_3, line_12_4=line_12_4,
              stages={name: stage(name + ".log") for name in ("pilot", "rest", "train", "new_model")})
Path(sys.argv[1]).write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
print(json.dumps({name: ({key: value for key, value in part.items() if key != "each"} if isinstance(part, dict) else part) for name, part in record.items()},
                 indent=1, ensure_ascii=False))
