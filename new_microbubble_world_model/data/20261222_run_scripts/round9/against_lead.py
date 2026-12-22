"""README 第 57 节的核对和要报的数：用新的默认配置跑的一遍闭环（搬运任务的步数上限 20）和第 56 节提前量自动调的那一遍（上限 12）比。

用法（在本工程根目录）：python data/20261222_run_scripts/round9/against_lead.py NEW_DIR OLD_DIR OUT_JSON

核对（不花仿真时间；只看 model 的 8 条任务）：
    除 LONGER 以外的 7 条：每一次决策（在第几步、相机看到的状态、挑的候选、四个搬运候选的提前量、做完以后相机看到的变化、累计掉块）和
    OLD_DIR 的相同，仿真留下的 run/trajectory.npz、run/samples.npz 逐字节相同，run/knobs.npz（整张动作表和旋钮表）里每个数组在 OLD_DIR
    有的那一段相同（搬运任务的表从起点分出来时加长过，datagen/generate.py 的 lengthen，所以这一份不逐字节比）；
    LONGER（旧上限下步数用完的那一条）：前 12 步和 OLD_DIR 的相同——OLD_DIR 有的几次决策相同，三份文件里每个数组在 OLD_DIR 有的那一段相同。
    有一条不同，退出码是 1。
要报的数写进 OUT_JSON：每条任务怎么结束、用了几步、结束时离目标位置多远、形状差多少、累计掉块；到位的条数按 20 步以内、12 步以内各数
一遍（同一遍的记录，不另跑）；出事的条数（因为出事、被甩或仿真提前结束而结束的，同 closed_loop.py 的判据 2-1、8-1）；LONGER 第 12 步以后每次决策
挑的候选和提前量、第几步到位。"""
import json
import sys
from pathlib import Path

import numpy as np

from worldmodel.planner import closed_loop

LONGER = "move_130071_model"
OLD_STEPS = 12                                                        # 第 56 节那一遍搬运任务的步数上限
DECIDED = ("step", "state", "candidate", "ahead_um", "seen", "split_cumulative")
RUN_FILES = ("trajectory.npz", "samples.npz", "knobs.npz")
TABLES = "knobs.npz"                                                  # 整张动作表和旋钮表：行数跟着任务的步数上限走


def decisions(result):
    """一条任务每一次决策里拿来比的几项。"""
    return [{name: one.get(name) for name in DECIDED} for one in result["history"]]


def same_start(new_file, old_file):
    """两份 npz：每个数组在旧文件有的那一段是不是相同（按第一维截到旧文件的长度；不分步的量直接比）。"""
    new, old = np.load(new_file), np.load(old_file)
    return sorted(new.files) == sorted(old.files) and all(
        np.array_equal(new[name][:len(old[name])] if old[name].ndim else new[name], old[name], equal_nan=old[name].dtype.kind == "f") for name in old.files)


new_dir, old_dir, out_json = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
results = [json.loads(path.read_text()) for path in sorted((new_dir / "tasks").glob("*/RESULT.json"))]
checks, passed = {}, True
for one in results:
    if one["controller"] != "model":
        continue
    task = one["name"]
    old = json.loads((old_dir / "tasks" / task / "RESULT.json").read_text())
    mine, theirs = decisions(one), decisions(old)
    files = {name: (new_dir / "tasks" / task / "run" / name, old_dir / "tasks" / task / "run" / name) for name in RUN_FILES}
    if task == LONGER:
        made = dict(compared="the first 12 steps", decisions_compared=len(theirs), same_decisions=mine[:len(theirs)] == theirs,
                    same_run_files={name: bool(same_start(a, b)) for name, (a, b) in files.items()})
    else:
        made = dict(compared="the whole task", decisions_compared=len(theirs), same_decisions=mine == theirs,
                    same_run_files={name: bool(same_start(a, b)) if name == TABLES else a.read_bytes() == b.read_bytes() for name, (a, b) in files.items()})
    made["passed"] = bool(made["same_decisions"] and all(made["same_run_files"].values()))
    checks[task] = made
    passed &= made["passed"]
    print(f"{task}: {made['compared']}, decisions compared {made['decisions_compared']}, same {made['same_decisions']}, run files {made['same_run_files']}")

rows = [dict(name=one["name"], kind=one["kind"], controller=one["controller"], ended=one["ended"], success=one["success"], steps=one["steps"],
             steps_allowed=one["goal"]["steps"], position_error_um=closed_loop.away(one),
             ratio_error_ln=None if one["state"] is None else one["state"]["ratio_ln"] - one["goal"]["ratio_ln"],
             split_cumulative=one["split_cumulative"], picked=[step["candidate"] for step in one["history"]]) for one in results]
counts = {}
for controller in ("model", "hand"):
    some = [one for one in results if one["controller"] == controller]
    counts[controller] = dict(tasks=len(some), reached_within_allowed_steps=sum(one["success"] for one in some),
                              reached_within_12_steps=sum(one["success"] and one["steps"] <= OLD_STEPS for one in some),
                              steps_used_up=sum(one["ended"] == "steps used up" for one in some),
                              ended_by_event_flung_or_simulation_end=[one["name"] for one in some
                                                                      if one["ended"].startswith(("event", "simulation ended")) or one["ended"] == "flung"])
longer = next(one for one in results if one["name"] == LONGER)
walked, after = 0, []
for step in longer["history"]:
    if walked >= OLD_STEPS:
        after.append(dict(steps_before=walked, candidate=step["candidate"], steps=step["steps"], ahead_um=step.get("ahead_um"), state=step["state"], seen=step.get("seen")))
    walked += step["steps"]
out_json.write_text(json.dumps(dict(new=str(new_dir), old=str(old_dir), same_as_old=dict(passed=bool(passed), tasks=checks), tasks=rows, counts=counts,
                                    longer=dict(name=LONGER, ended=longer["ended"], success=longer["success"], steps=longer["steps"],
                                                position_error_um=closed_loop.away(longer), decisions_after_step_12=after)), indent=1, ensure_ascii=False) + "\n")
print("same as the old run where it should be:", passed, "| model:", counts["model"], "| hand:", counts["hand"])
sys.exit(0 if passed else 1)
