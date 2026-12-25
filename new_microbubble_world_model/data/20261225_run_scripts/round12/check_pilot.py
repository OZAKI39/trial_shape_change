"""README 第 62 节：先试跑的 24 条任务（collect_data.sh pilot）跑完以后的五项核对，清单定的“有一件不对就停下报告”。只读记录。

用法（在本工程根目录）：python data/20261225_run_scripts/round12/check_pilot.py LOOP_DIR OUT_JSON
    LOOP_DIR = data/20261225_closed_loop_off_centre

五项（OUT_JSON 里各一项，ok = 这一项对不对；all_ok = 五项都对）：
    1. gpu_switch    每条试跑任务的运行记录（run/RUN.json 的 site）里都有 "group_solve": "gpu"。一步都没走就到位的任务没有运行记录，另数。
    2. step_seconds  一步仿真用多少秒 = 全部试跑任务调用 simulate 的秒数之和 ÷ 走的步数之和。清单说的是“每步约 12 秒”（第 61 节量到
                     11.6 秒）；这里在跑之前定的界线是 SECONDS_BAND（我定的，清单没有给数）。
    3. goals         480 条任务的 TASK.json 里的目标 = 起点的位置 + 配置里目标清单的偏移，目标形状 = 清单里的数，步数上限 = 配置的。
    4. explore       探索控制器的试跑任务里，随机挑的决策占多少：它的 95 % Wilson 区间要含配置的概率（0.2）；随机挑中的候选都没有
                     被界线挡掉；另两种控制器的记录里没有 explored 这一项。
    5. logs          24 条都写出了 RESULT.json；batch_pilot.log 里没有 ERROR，各条任务的 log.txt 里没有 Traceback。"""
import json
import math
import sys
from pathlib import Path

SECONDS_BAND = (9.0, 16.0)                                            # 一步仿真的秒数落在这里算“约 12 秒”


def wilson(count, total, z=1.959964):
    """比例 count ÷ total 的 95 % Wilson 区间（低, 高）。"""
    share, more = count / total, z * z / total
    half = z * math.sqrt(share * (1 - share) / total + more / (4 * total))
    return (share + more / 2 - half) / (1 + more), (share + more / 2 + half) / (1 + more)


loop_dir, out_json = Path(sys.argv[1]), Path(sys.argv[2])
cfg = json.loads((loop_dir / "config.json").read_text())
names, pilot = json.loads((loop_dir / "TASKS.json").read_text()), json.loads((loop_dir / "PILOT.json").read_text())
read = lambda name, file: json.loads((loop_dir / "tasks" / name / file).read_text())
done = [name for name in pilot if (loop_dir / "tasks" / name / "RESULT.json").is_file()]

# 1. 显卡开关
with_run = [name for name in done if (loop_dir / "tasks" / name / "run" / "RUN.json").is_file()]
switched = [name for name in with_run if read(name, "run/RUN.json")["site"].get("group_solve") == "gpu"]
gpu_switch = dict(tasks_with_a_run=len(with_run), recorded_gpu=len(switched), tasks_without_a_step=sorted(set(done) - set(with_run)),
                  ok=len(switched) == len(with_run) > 0)

# 2. 一步仿真的秒数
seconds = {name: sum(one["seconds"] for one in read(name, "TIMES.json") if one["call"] == "simulate") for name in with_run}
steps = {name: read(name, "RESULT.json")["steps"] for name in with_run}
each = sum(seconds.values()) / sum(steps.values())
step_seconds = dict(simulate_seconds=sum(seconds.values()), steps=sum(steps.values()), seconds_per_step=each,
                    per_task_low_high=[min(seconds[name] / steps[name] for name in with_run if steps[name]),
                                       max(seconds[name] / steps[name] for name in with_run if steps[name])],
                    band=SECONDS_BAND, ok=SECONDS_BAND[0] <= each <= SECONDS_BAND[1])

# 3. 目标和配置一致
wrong = []
for name in names:
    task = read(name, "TASK.json")
    aim, goal, start = cfg["tasks"]["goals"]["by_start"][str(task["seed"])][task["goal_index"]], task["goal"], task["start"]
    same = (abs(goal["along_um"] - start["along_um"] - aim["along_um"]) < 1e-9 and abs(goal["across_um"] - start["across_um"] - aim["across_um"]) < 1e-9
            and goal["ratio_ln"] == aim["ratio_ln"] and goal["steps"] == cfg["tasks"]["move"]["steps"] and task["kind"] == "move")
    if not same:
        wrong.append(name)
goals = dict(tasks=len(names), not_equal_to_the_config=wrong, ok=len(names) == 480 and not wrong)

# 4. 探索控制器随机挑的占多少
decisions, random_picks, blocked_picks, strangers = 0, 0, [], []
for name in done:
    task, history = read(name, "TASK.json"), read(name, "RESULT.json")["history"]
    for entry in history:
        if task["controller"] != "model_explore":
            if "explored" in entry:
                strangers.append(name)
            continue
        decisions += 1
        if entry["explored"]:
            random_picks += 1
            if entry["blocked"][entry["numbers"].index(entry["candidate"])]:
                blocked_picks.append([name, entry["step"]])
low, high = wilson(random_picks, decisions)
wanted = cfg["explore"]["probability"]
explore = dict(decisions=decisions, random=random_picks, share=random_picks / decisions, interval_95=[low, high], probability=wanted,
               random_picks_that_were_blocked=blocked_picks, other_controllers_with_the_explored_item=sorted(set(strangers)),
               ok=low <= wanted <= high and not blocked_picks and not strangers)

# 5. 日志
errors = [line for line in (loop_dir / "batch_pilot.log").read_text().splitlines() if "ERROR" in line]
tracebacks = [name for name in pilot if (loop_dir / "tasks" / name / "log.txt").is_file() and "Traceback" in (loop_dir / "tasks" / name / "log.txt").read_text()]
logs = dict(pilot_tasks=len(pilot), finished=len(done), error_lines_in_the_batch_log=errors, tasks_with_a_traceback=tracebacks,
            ok=len(done) == len(pilot) == 24 and not errors and not tracebacks)

results = [read(name, "RESULT.json") for name in done]
record = dict(gpu_switch=gpu_switch, step_seconds=step_seconds, goals=goals, explore=explore, logs=logs,
              all_ok=all(one["ok"] for one in (gpu_switch, step_seconds, goals, explore, logs)),
              pilot_results={one["name"]: dict(ended=one["ended"], reached=one["success"], steps=one["steps"]) for one in results})
out_json.write_text(json.dumps(record, indent=1) + "\n")
print(json.dumps(record, indent=1))
