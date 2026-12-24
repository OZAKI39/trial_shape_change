"""README 第 61 节的后一半：第 60 节确认考试的 36 条闭环任务打开“组内联立放到显卡上算”以后重跑的一遍，和原来的一遍逐条比。

用法（在本工程根目录；只读记录，不跑仿真、不跑模型）：
    python -B data/20261224_run_scripts/gpu_small_test/compare_exam.py OLD_DIR NEW_DIR OUT_JSON
    OLD_DIR = data/20261223_closed_loop_exam（原来的一遍），NEW_DIR = data/20261224_closed_loop_exam_group_gpu（打开开关的一遍）。
两个文件夹里都要先有 EXAM.json（data/20261223_run_scripts/round11/report.py 写的）：到位没有、几步、位置差、形状差、出事的数法
只有那一份，这里只拿两份的结果来比。

OUT_JSON 的内容：
    tasks    每条任务一行：两遍各自到位没有、怎么结束的、几步、位置差（微米）、形状差、挑的候选；两遍挑的候选是不是全相同，
             不同的话是从第几次决策起不同（从 0 数；一遍比另一遍多出来的决策也算不同）
    counts   每种控制器：两遍各到位几条、出事几条（因为出事、被甩或仿真提前结束而结束）；到位没有两遍相同的几条、
             步数相同的几条、挑的候选全相同的几条
    seconds  每一遍：五组各自成批做用了多久（batch.log 最后一行的秒数）和合计；仿真的调用一共多少秒、走了多少步旋钮、
             每步旋钮多少秒（TIMES.json 里 simulate 的秒数：含启动进程、读存档、相机画面、取样本、出候选；没有选择的头一次调用不算进
             “每步旋钮”）；仿真器里每个小步多少毫秒（各条运行 RUN.json 的 simulation.parts 里起点以后的那些次：call_s 之和 ÷ 小步数之和）；
             模型加控制器的调用一共多少秒
             faster 是原来的 ÷ 打开开关的
"""
import json
import sys
from pathlib import Path

RUNS = ("default", "group_gpu")                                       # 原来的一遍、打开开关的一遍


def seconds_of(exam_dir, groups):
    """一遍闭环（五组）用的时间：见本文件开头 seconds。"""
    batch, simulate, steps, control, inside_s, substeps = {}, 0.0, 0, 0.0, 0.0, 0
    for group in groups:
        batch[group] = float((exam_dir / group / "batch.log").read_text().strip().splitlines()[-1].rsplit(";", 1)[1].split()[0])
        for folder in sorted((exam_dir / group / "tasks").iterdir()):
            task = json.loads((folder / "TASK.json").read_text())
            for call in json.loads((folder / "TIMES.json").read_text()):
                if call["call"] == "simulate" and call["step"] > task["fork_step"]:   # 照一个选择走了几步
                    simulate += call["seconds"]
                elif call["call"] != "simulate":
                    control += call["seconds"]
            steps += json.loads((folder / "RESULT.json").read_text())["steps"]
            for part in json.loads((folder / "run" / "RUN.json").read_text())["simulation"]["parts"]:
                if part["step"] >= task["fork_step"]:
                    inside_s += part["call_s"]
                    substeps += part["accepted_steps"]
    return dict(batch_s=batch, batch_total_s=sum(batch.values()), simulate_s=simulate, knob_steps=steps, simulate_s_per_knob_step=simulate / steps,
                inside_simulator_ms_per_substep=1e3 * inside_s / substeps, control_s=control)


old_dir, new_dir, out_json = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
exams = dict(zip(RUNS, (json.loads((folder / "EXAM.json").read_text()) for folder in (old_dir, new_dir))))
groups = exams["default"]["groups_in_order"]
listed = {run: {(one["group"], one["name"]): one for one in exam["tasks"]} for run, exam in exams.items()}
rows = []
for key, old in listed["default"].items():
    new = listed["group_gpu"][key]
    different = [k for k in range(max(len(old["picked"]), len(new["picked"]))) if old["picked"][k:k + 1] != new["picked"][k:k + 1]]
    rows.append(dict(group=key[0], name=key[1], controller=old["controller"],
                     **{run: {item: one[item] for item in ("reached", "ended", "steps", "position_error_um", "shape_error_ln", "picked")}
                        for run, one in zip(RUNS, (old, new))},
                     same_picks=not different, first_different_decision=different[0] if different else None))

counts = {}
for controller in sorted({one["controller"] for one in rows}):
    mine = [one for one in rows if one["controller"] == controller]
    counts[controller] = dict(
        tasks=len(mine),
        reached={run: sum(one[run]["reached"] for one in mine) for run in RUNS},
        ended_by_event_flung_or_simulation_end={run: sum(len(both[controller]["ended_by_event_flung_or_simulation_end"])
                                                         for both in exams[run]["groups"].values()) for run in RUNS},
        same_reached=sum(one["default"]["reached"] == one["group_gpu"]["reached"] for one in mine),
        same_steps=sum(one["default"]["steps"] == one["group_gpu"]["steps"] for one in mine),
        same_picks=sum(one["same_picks"] for one in mine))

seconds = dict(zip(RUNS, (seconds_of(old_dir, groups), seconds_of(new_dir, groups))))
seconds["faster"] = {item: seconds["default"][item] / seconds["group_gpu"][item]
                     for item in ("batch_total_s", "simulate_s_per_knob_step", "inside_simulator_ms_per_substep")}
record = dict(what="确认考试的 36 条闭环任务：原来的一遍和打开“组内联立放到显卡上算”的一遍（compare_exam.py 写的；README 第 61 节）",
              default_dir=str(old_dir), group_gpu_dir=str(new_dir), tasks=rows, counts=counts, seconds=seconds)
out_json.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")

number = lambda value, digits: "–" if value is None else f"{value:.{digits}f}"
for one in rows:
    old, new = one["default"], one["group_gpu"]
    print(f"{one['group']:13s}{one['name']:19s}{'reached' if old['reached'] else old['ended']:14s}→ {'reached' if new['reached'] else new['ended']:14s}"
          f"steps {old['steps']:2d} → {new['steps']:2d}  position {number(old['position_error_um'], 1):>5s} → {number(new['position_error_um'], 1):>5s}  "
          f"shape {number(old['shape_error_ln'], 3):>7s} → {number(new['shape_error_ln'], 3):>7s}  "
          f"{'same picks' if one['same_picks'] else 'picks differ from decision ' + str(one['first_different_decision'])}")
print(json.dumps(dict(counts=counts, seconds=seconds), indent=1, ensure_ascii=False))
