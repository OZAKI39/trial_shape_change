"""README 第 68 节两个闭环试验的配置（用户 2026-12-28 “对第 67 节的答复，和下一步”第二、四部分；数在 configs/vessel_rig.json 的
swirl_tests 和 traps.swirl_max）。都是从已有的配置复制、只换下面写明的几项；模型、候选、界线、打分的除数、提前量的限制、路标表、
mix、Ki、求解的轮数、漩涡的检查线原样不动，只跑 model 这一种控制器。这一轮新加的两项：
    run_changes.designed.solve.swirl_max   求解里长条的坑的“漩涡数的要求”（planner/pits.py 开头）；新阵列用 traps.swirl_max.new_array
    candidates.swirl_blocks                闭环的漩涡检查只挡掉过线的候选，不再让整条任务报错停下（planner/closed_loop.py 末尾）

用法（在本工程根目录）：python data/20261228_run_scripts/swirl_bound/make_configs.py

试验一“排练，重跑”（从 configs/closed_loop_drift_integral_rehearsal.json 复制：新阵列 + 按需要求解 + 斜 10° + 丁，第 67.4 节试验三的 12 条任务）：
    configs/closed_loop_swirl_bound_rehearsal.json
试验二“新阵列上平放的考试”（从 configs/closed_loop_array_solved_<组名>.json 复制：第 65.6 节的 18 条考试任务，新阵列 + 按需要求解、平放；
加上丁的 drift 一节）：
    configs/closed_loop_swirl_bound_exam_<组名>.json           五组
试验二不过时才跑的那一遍（同上，不加 drift 一节：不带 b、不带积分控制，只换成新的求解和只挡候选）：
    configs/closed_loop_swirl_bound_plain_exam_<组名>.json     五组
"""
import copy
import json
from pathlib import Path

RIG = json.loads(Path("configs/vessel_rig.json").read_text())
GROUPS = ("back", "far", "across", "rounder", "move_reshape")
FROZEN = "模型、候选、界线、打分的除数、提前量的限制、路标表、mix、Ki 都和被复制的那一份配置逐项相同；跑完以后不针对这批任务调任何东西。"
tests = RIG["swirl_tests"]
SWIRL = (f"这一轮新加的两项（README 第 68 节）。run_changes.designed.solve.swirl_max = {RIG['traps']['swirl_max']['new_array']}：求解长条的坑时另要求"
         "对准平面（闭环量漩涡数的那个平面）上坑底正对处和它周围半径 20、40 微米的两圈共 17 个点上，沿零线方向的声压斜率不超过坑的陡度的"
         "这么多成（planner/pits.py 开头“漩涡数的要求”）；求解的轮数仍是 50。candidates.swirl_blocks = true：挑候选之前照旧核漩涡数，线照旧是 "
         "candidates.swirl_max；过线的候选这一步不参加挑选（和被 hazard_max 挡掉的同样对待），任务继续，HISTORY.json 的每一项另记 "
         "swirl_blocked（被挡掉的候选号和漩涡数；planner/closed_loop.py 末尾“漩涡检查只挡候选”）。")


def write(name, cfg):
    out = Path(f"configs/closed_loop_{name}.json")
    out.write_text(json.dumps(cfg, indent=1, ensure_ascii=False) + "\n")
    print(out)


def with_both(cfg):
    """加上这一轮的两项。"""
    cfg["run_changes"]["designed"]["solve"]["swirl_max"] = RIG["traps"]["swirl_max"]["new_array"]
    cfg["candidates"]["swirl_blocks"] = True
    cfg["swirl_use"] = SWIRL


rehearsal, exam = tests["rehearsal"], tests["exam"]
# 试验一：排练，重跑
cfg = json.loads(Path("configs/closed_loop_drift_integral_rehearsal.json").read_text())
with_both(cfg)
cfg["purpose"] = (f"试验一“排练，重跑”：新阵列 + 按需要求解（带 swirl_max）+ 斜 {rehearsal['tilt_deg']:g}° + 丁（三对的长条坑稳住时照积分控制摆在"
                  "“路标 − c”）+ 漩涡检查只挡候选，任务是第 67.4 节试验三的那 12 条（README 第 68 节；"
                  "data/20261228_run_scripts/swirl_bound/make_configs.py 写的）。从 configs/closed_loop_drift_integral_rehearsal.json 复制，只多 "
                  f"run_changes.designed.solve.swirl_max、candidates.swirl_blocks 两项，换 criteria。{FROZEN}")
cfg["criteria"] = dict(
    model_ended_badly_max=0, model_move_successes_min=0, reached_within_um=rehearsal["reach_tolerance_um"], reached_min=rehearsal["reached_min"],
    counted_steps=rehearsal["counted_steps"], stopped_by_error_max=rehearsal["stopped_by_error"],
    use=f"试验一的过关线（跑之前定，同第 67.4 节的试验三）：{rehearsal['tasks']} 条里到位（团心离目标位置不超过 reached_within_um；步数上限超过 "
        "counted_steps 的任务按第 counted_steps 步以后的位置数）不少于 reached_min 条，没有出事；另要求 12 条都跑到底，没有报错停下的"
        "（stopped_by_error_max）。数由 data/20261228_run_scripts/swirl_bound/report.py 读各条任务的记录数；model_ended_badly_max、"
        "model_move_successes_min 只是 planner/closed_loop.py 的 collect 要读的两项。没过线时不换做法、不调数。")
write("swirl_bound_rehearsal", cfg)

# 试验二：新阵列上平放的考试；和它不过时才跑的那一遍
for group in GROUPS:
    for name, method in (("exam", RIG["hold_tests"]["methods"]["integral"]), ("plain_exam", None)):
        cfg = json.loads(Path(f"configs/closed_loop_array_solved_{group}.json").read_text())
        with_both(cfg)
        if method is not None:                                        # 丁的 drift 一节；它的说明照第 67 节平放考试的那一份
            cfg["drift"] = copy.deepcopy(method)
            cfg["drift_use"] = json.loads(Path(f"configs/closed_loop_drift_integral_exam_{group}.json").read_text())["drift_use"]
        said = ("丁（三对的长条坑稳住时照积分控制摆在“路标 − c”）" if method is not None else "第 65.6 节原样的做法（不带 b、不带积分控制）")
        cfg["purpose"] = ((f"试验二“新阵列上平放的考试”" if method is not None else "试验二不过时才跑的那一遍") +
                          f"，第 65.6 节考试的“{group}”一组：新阵列 + 按需要求解（带 swirl_max）+ {said} + 漩涡检查只挡候选，平放"
                          "（README 第 68 节；data/20261228_run_scripts/swirl_bound/make_configs.py 写的）。从 "
                          f"configs/closed_loop_array_solved_{group}.json 复制，只多 run_changes.designed.solve.swirl_max、candidates.swirl_blocks 两项"
                          + ("和 drift 一节" if method is not None else "") + f"，换 criteria。{FROZEN}")
        cfg["criteria"] = dict(
            model_ended_badly_max=0, model_move_successes_min=0, total_model_tasks=exam["tasks"], total_model_reached_min=exam["reached_min"],
            total_model_ended_badly_max=exam["events"],
            use=(f"试验二的过关线（跑之前定）：五组合起来 {exam['tasks']} 条里，到位（RESULT.json 的 success，定义同第 60 节）不少于 "
                 "total_model_reached_min 条，没有出事。" if method is not None else
                 "这一遍不设线：试验二不过时用它分清是求解的事还是做法的事（和试验二比只差 drift 一节；和第 65.6 节的记录比只差求解）。") +
                "合起来的数由 data/20261228_run_scripts/swirl_bound/report.py 加出来；model_ended_badly_max、model_move_successes_min 只是 collect 要读的两项。")
        write(f"swirl_bound_{name}_{group}", cfg)
