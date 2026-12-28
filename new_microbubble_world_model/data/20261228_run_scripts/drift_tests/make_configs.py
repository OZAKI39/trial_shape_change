"""README 第 66 节三个闭环试验的配置（用户 2026-12-28 “对第 65 节的答复，和下一步”第四部分；数在 configs/vessel_rig.json 的 drift_tests）。
都是从已有的配置复制、只换下面写明的几项；模型、候选、界线、打分的除数、提前量的限制、路标表原样不动，只跑 model 这一种控制器。
多出来的只有 drift 一节（漂移量 b；planner/closed_loop.py 末尾“漂移量”）。

用法（在本工程根目录）：python data/20261228_run_scripts/drift_tests/make_configs.py

试验一“只加坡，重做”（芯片的 helmet、配方；从第 65 节的 configs/closed_loop_slope_<度数>deg.json 复制，任务还是那 36 条）：
    configs/closed_loop_drift_slope_<度数>deg.json           甲：b 的初值（0, 0），只靠反馈；0°、5°、10° 各一份
    configs/closed_loop_drift_slope_<度数>deg_planned.json   乙：b 的初值 =（planned_um_per_step_at_sine_1 × sin 坡度, 0）微米/步，规划给初值、
                                                           再加反馈；5°、10° 各一份（0° 时和甲相同，不另写）
试验二“平放的考试”（从 configs/closed_loop_exam_<组名>.json 复制，第 60 节的 18 条任务，五组）：
    configs/closed_loop_drift_exam_<组名>.json               b 的初值（0, 0）
试验三“排练”（新阵列 + 按需要求解 + 斜 10° + 漂移量；任务是试验一 10° 的那 12 条）：
    configs/closed_loop_drift_rehearsal.json、configs/closed_loop_drift_rehearsal_planned.json   初值照甲、照乙各一份；试验一里过线的
                                                           那一种才跑（都过用甲）
"""
import copy
import json
from pathlib import Path

import numpy as np

RIG = json.loads(Path("configs/vessel_rig.json").read_text())
GROUPS = ("back", "far", "across", "rounder", "move_reshape")
FROZEN = "模型、候选、界线、打分的除数、提前量的限制、路标表都和被复制的那一份配置逐项相同；跑完以后不针对这批任务调任何东西。"
DRIFT = ("drift：漂移量 b（planner/closed_loop.py 末尾“漂移量”）——控制器记住“模型每一步没算到的那一截”（沿、横两个数，微米/步），"
         "打分时加到每个候选的预测位置上（b × 候选的步数），出候选时声阱瞄“当前路标的位置 − b × 候选的步数”。mix：每个动作做完以后 "
         "b ← b + mix ×（（相机看到的位移 − 模型原本说的位移）÷ 这个动作的步数 − b）里的比例。expected_um：规划给的“预计的漂移”，任务开始时 b 的初值；"
         "不写 = （0, 0），只靠反馈。")
tests = RIG["drift_tests"]


def write(name, cfg):
    out = Path(f"configs/closed_loop_{name}.json")
    out.write_text(json.dumps(cfg, indent=1, ensure_ascii=False) + "\n")
    print(out)


def planned_um(tilt_deg):
    """乙的初值：沿通道每步多少微米（保留一位小数：5° 是 5.2，10° 是 10.4），横跨通道 0。"""
    return [round(tests["planned_um_per_step_at_sine_1"] * float(np.sin(np.radians(tilt_deg))), 1), 0.0]


def with_drift(cfg, tilt_deg, planned):
    cfg["drift"] = dict(tests["drift"], **(dict(expected_um=planned_um(tilt_deg)) if planned else {}))
    cfg["drift_use"] = DRIFT


# 试验一：只加坡，重做
slope = tests["slope"]
for tilt in slope["tilt_deg"]:
    base = json.loads(Path(f"configs/closed_loop_slope_{tilt:g}deg.json").read_text())
    for planned in ((False, True) if tilt > 0 else (False,)):
        cfg = copy.deepcopy(base)
        with_drift(cfg, tilt, planned)
        start = f"规划给初值（{cfg['drift']['expected_um'][0]:g}, 0）微米/步、再加反馈（乙）" if planned else "初值（0, 0）、只靠反馈（甲）"
        cfg["purpose"] = (f"试验一“只加坡，重做”，坡度 {tilt:g}°，漂移量 b {start}（README 第 66 节；"
                          f"data/20261228_run_scripts/drift_tests/make_configs.py 写的）。从 configs/closed_loop_slope_{tilt:g}deg.json 复制，"
                          f"只多 drift 一节、换 criteria。{FROZEN}")
        cfg["criteria"] = dict(
            model_ended_badly_max=0, model_move_successes_min=0, reached_within_um=slope["reach_tolerance_um"], reached_min=slope["reached_min"],
            use=f"试验一的过关线（跑之前定）：甲、乙各自看，0°、5°、10° 各 {slope['tasks_per_tilt']} 条里，到位不少于 reached_min 条，没有出事。"
                "到位 = 任务结束时团心离目标位置不超过 reached_within_um（只看位置；RESULT.json 的 success 另要求形状在容差里，并排报）。"
                "出事 = 因为出事、被甩或仿真提前结束而结束。数由 data/20261228_run_scripts/drift_tests/report.py 读各条任务的 RESULT.json 数；"
                "model_ended_badly_max、model_move_successes_min 只是 planner/closed_loop.py 的 collect 要读的两项。没过线时不换做法、不调数。")
        write(f"drift_slope_{tilt:g}deg" + ("_planned" if planned else ""), cfg)

# 试验二：平放的考试
exam = tests["exam"]
for group in GROUPS:
    cfg = json.loads(Path(f"configs/closed_loop_exam_{group}.json").read_text())
    with_drift(cfg, 0.0, False)
    cfg["controllers"] = ["model"]
    cfg["purpose"] = (f"试验二“平放的考试”，第 60 节确认考试的“{group}”一组，漂移量 b 初值（0, 0）（README 第 66 节；"
                      f"data/20261228_run_scripts/drift_tests/make_configs.py 写的）。从 configs/closed_loop_exam_{group}.json 复制，只多 drift 一节、"
                      f"换 controllers、criteria。保持用的候选现在会朝路标瞄，这一遍确认变形的任务没被带坏。{FROZEN}")
    cfg["criteria"] = dict(
        model_ended_badly_max=0, model_move_successes_min=0, total_model_tasks=exam["tasks"], total_model_reached_min=exam["reached_min"],
        total_model_ended_badly_max=exam["events"],
        use=f"试验二的过关线（跑之前定）：五组合起来 {exam['tasks']} 条里，到位（RESULT.json 的 success，定义同第 60 节）不少于 "
            f"total_model_reached_min 条，没有出事。参照是 {exam['reference']}（第 61 节打开显卡开关的那一遍，18 条到位 17 条）。合起来的数由 "
            "data/20261228_run_scripts/drift_tests/report.py 加出来；model_ended_badly_max、model_move_successes_min 只是 collect 要读的两项。")
    write(f"drift_exam_{group}", cfg)

# 试验三：排练
rehearsal = tests["rehearsal"]
base = json.loads(Path(f"configs/closed_loop_slope_{rehearsal['tilt_deg']:g}deg.json").read_text())
for planned in (False, True):
    cfg = copy.deepcopy(base)
    with_drift(cfg, rehearsal["tilt_deg"], planned)
    cfg["run_changes"] = dict(simulation=dict(tilt_deg=rehearsal["tilt_deg"]), helmet=dict(file=RIG["helmet"]["file"]),
                              designed=dict(setting="solved", solve=RIG["traps"]["solve"]))
    cfg["run_changes_use"] = ("run_changes：这一遍闭环的每条任务从起点分出来以后，运行的配置 = 起点那条运行自己的配置盖上这些改动"
                              "（planner/closed_loop.py 末尾“任务自带的改动、稳住的任务”）。simulation.tilt_deg：芯片斜过来多少度；helmet.file："
                              "圆片清单换成新阵列（上下两圈各 8 片），模型的声场公式层也换成这份清单，权重不动；designed.setting = solved："
                              "按需要求解（planner/pits.py），designed.solve 是 configs/vessel_rig.json 的 traps.solve（两圈的阵列，竖直斜率严格为 0）。")
    cfg["purpose"] = (f"试验三“排练”：新阵列 + 按需要求解 + 斜 {rehearsal['tilt_deg']:g}° + 漂移量 b"
                      f"（初值{'照乙：规划给' if planned else '照甲：（0, 0）'}），任务是试验一 {rehearsal['tilt_deg']:g}° 的那 12 条（README 第 66 节；"
                      f"data/20261228_run_scripts/drift_tests/make_configs.py 写的）。进血管前最接近血管的一遍；试验一里甲或乙过线、并且试验二过线才跑。{FROZEN}")
    cfg["criteria"] = dict(
        model_ended_badly_max=0, model_move_successes_min=0, reached_within_um=slope["reach_tolerance_um"], reached_min=rehearsal["reached_min"],
        use=f"试验三的过关线（跑之前定）：{rehearsal['tasks']} 条里到位（结束时团心离目标位置不超过 reached_within_um）不少于 reached_min 条，没有出事。")
    write("drift_rehearsal" + ("_planned" if planned else ""), cfg)
