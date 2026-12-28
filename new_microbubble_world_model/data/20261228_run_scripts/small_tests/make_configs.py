"""README 第 65 节两个小试验的闭环配置（用户 2026-12-28 定的；数在 configs/vessel_rig.json 的 small_tests、traps）。
都是从已有的配置复制、只换下面写明的几项；模型、候选、界线、打分、提前量、路标表原样不动，只跑 model 这一种控制器。

用法（在本工程根目录）：python data/20261228_run_scripts/small_tests/make_configs.py

小试验一“只加坡”（芯片的 helmet、配方原样；从 configs/closed_loop_expected.json 复制）：
    configs/closed_loop_slope_<度数>deg.json   每个坡度一份：run_changes = {simulation: {tilt_deg: 度数}}；tasks.goals.by_start 给 4 个考试起点
                                              各列三条搬运任务——稳住（目标 = 起点，stay）、顺着推力的方向搬（沿竖通道 +200 微米）、
                                              逆着推力的方向搬（−200 微米），目标形状都是起点的 ln(长 ÷ 宽)；步数上限 20
    configs/closed_loop_slope_regression.json 0° 的回归：configs/closed_loop_exam_back.json 的一条任务（起点 130055，model）原样，只多
                                              run_changes = {simulation: {tilt_deg: 0}}；和第 61 节打开显卡开关那一遍里的同一条任务
                                              （同一台机器）逐步比
小试验二“只换阵列”（平放；从 configs/closed_loop_exam_<组名>.json 复制，五组）：
    configs/closed_loop_array_<开法>_<组名>.json   run_changes = {helmet: {file: 新阵列}, designed: {setting: 开法}}；开法是 copied_below
                                              （配方 + 下圈照抄上圈，对照）和 solved（按需要求解，另带 traps.solve）
"""
import copy
import json
from pathlib import Path

RIG = json.loads(Path("configs/vessel_rig.json").read_text())
STARTS = json.loads(Path("data/20261220_large_test_starts/FORK_STATES.json").read_text())["states"]
GROUPS = ("back", "far", "across", "rounder", "move_reshape")
RUN_CHANGES = ("run_changes：这一遍闭环的每条任务从起点分出来以后，运行的配置 = 起点那条运行自己的配置盖上这些改动"
               "（planner/closed_loop.py 末尾“任务自带的改动、稳住的任务”）。")
FROZEN = "模型、候选、界线、打分、提前量、路标表都和被复制的那一份配置逐项相同；跑完以后不针对这批任务调任何东西。"
slope, array = RIG["small_tests"]["slope_only"], RIG["small_tests"]["array_only"]


def write(name, cfg):
    out = Path(f"configs/closed_loop_{name}.json")
    out.write_text(json.dumps(cfg, indent=1, ensure_ascii=False) + "\n")
    print(out)


# 小试验一：只加坡
base = json.loads(Path("configs/closed_loop_expected.json").read_text())
for tilt in slope["tilt_deg"]:
    cfg = copy.deepcopy(base)
    cfg["purpose"] = (f"小试验一“只加坡”，坡度 {tilt:g}°（README 第 65 节；data/20261228_run_scripts/small_tests/make_configs.py 写的）。"
                      f"从 configs/closed_loop_expected.json 复制，只换 controllers、run_changes、tasks.goals、criteria。{FROZEN}")
    cfg["controllers"] = ["model"]
    cfg["run_changes"] = dict(simulation=dict(tilt_deg=tilt))
    cfg["run_changes_use"] = (f"{RUN_CHANGES}simulation.tilt_deg：芯片绕横跨通道的那条轴斜过来多少度（datagen/simulate.py），浮力因此有一个沿竖通道"
                              "正方向的分量（推力）；0 = 平放。")
    goals = {}
    for one in STARTS:
        seen = json.loads((Path(one["run_folder"]) / "PREFIX.json").read_text())["state"]
        goals[str(one["seed"])] = [dict(along_um=0.0, across_um=0.0, ratio_ln=seen["ratio_ln"], stay=True),
                                   dict(along_um=slope["move_um"], across_um=0.0, ratio_ln=seen["ratio_ln"]),
                                   dict(along_um=-slope["move_um"], across_um=0.0, ratio_ln=seen["ratio_ln"])]
    cfg["tasks"]["goals"] = dict(
        by_start=goals,
        use="每个起点三条任务，依次是：稳住（目标位置和形状 = 起点的；stay = 到了目标不结束，做满步数上限）、顺着推力的方向搬（沿竖通道 "
            f"+{slope['move_um']:g} 微米）、逆着推力的方向搬（−{slope['move_um']:g} 微米）；目标形状都是起点的 ln(长 ÷ 宽)。步数上限和容差是 "
            "tasks.move 的（20 步；位置 20 微米、形状 0.15）。")
    cfg["criteria"] = dict(
        model_ended_badly_max=0, model_move_successes_min=0, reached_within_um=slope["reach_tolerance_um"],
        reached_min=slope["reached_min_at_each_tilted_setting"],
        use=f"小试验一的过关线（跑之前定）：5° 和 10° 各 {slope['tasks_per_tilt']} 条里，到位不少于 reached_min 条，没有出事。到位 = 任务结束时团心离目标"
            "位置不超过 reached_within_um（只看位置；RESULT.json 的 success 另要求形状在容差里，并排报）。出事 = 因为出事、被甩或仿真提前结束而结束。"
            "0° 是参照，不设线。数由 data/20261228_run_scripts/small_tests/report.py 读各条任务的 RESULT.json 数；model_ended_badly_max、"
            "model_move_successes_min 只是 planner/closed_loop.py 的 collect 要读的两项。不过线时不动手改。")
    write(f"slope_{tilt:g}deg", cfg)

# 0° 的回归：确认考试“往回搬”一组里的一条任务
cfg = json.loads(Path("configs/closed_loop_exam_back.json").read_text())
cfg["purpose"] = ("小试验一开始前的回归（README 第 65 节）：configs/closed_loop_exam_back.json 的一条任务（起点 130055，model）原样重跑，只多 "
                  "run_changes = {simulation: {tilt_deg: 0}}，应当和第 61 节打开显卡开关那一遍（data/20261224_closed_loop_exam_group_gpu/back）里的"
                  "同一条任务每一步相同（同一台机器上比）。")
cfg["controllers"], cfg["tasks"]["seeds"] = ["model"], [130055]
cfg["run_changes"] = dict(simulation=dict(tilt_deg=0.0))
cfg["run_changes_use"] = f"{RUN_CHANGES}simulation.tilt_deg = 0：平放，重力方向和不写这一项时逐位相同。"
write("slope_regression", cfg)

# 小试验二：只换阵列
for setting in array["settings"]:
    designed = dict(setting=setting, **(dict(solve=RIG["traps"]["solve"]) if setting == "solved" else {}))
    for group in GROUPS:
        cfg = json.loads(Path(f"configs/closed_loop_exam_{group}.json").read_text())
        cfg["purpose"] = (f"小试验二“只换阵列”，开法 {setting}，第 60 节确认考试的“{group}”一组（README 第 65 节；"
                          f"data/20261228_run_scripts/small_tests/make_configs.py 写的）。从 configs/closed_loop_exam_{group}.json 复制，只换 "
                          f"controllers、run_changes、criteria。{FROZEN}")
        cfg["controllers"] = ["model"]
        cfg["run_changes"] = dict(helmet=dict(file=RIG["helmet"]["file"]), designed=designed)
        cfg["run_changes_use"] = (f"{RUN_CHANGES}helmet.file：圆片清单换成新阵列（上下两圈各 8 片），对准点仍在芯片中心；模型的声场公式层也换成这份清单，"
                                  "权重不动。designed.setting：声阱的旋钮照哪一种开法出（datagen/designed.py 开头）——copied_below = 配方 + 下圈照抄上圈"
                                  "（对照）；solved = 按需要求解（planner/pits.py），designed.solve 是 configs/vessel_rig.json 的 traps.solve。")
        cfg["criteria"] = dict(
            model_ended_badly_max=0, model_move_successes_min=0, total_model_tasks=array["tasks_per_setting"],
            total_model_reached_min=array["reached_min_at_each_setting"], total_model_ended_badly_max=array["events"],
            use=f"小试验二的过关线（跑之前定）：每种开法五组合起来 {array['tasks_per_setting']} 条里，到位（RESULT.json 的 success，定义同第 60 节）"
                "不少于 total_model_reached_min 条，没有出事（因为出事、被甩或仿真提前结束而结束的不多于 total_model_ended_badly_max 条）。"
                f"参照是 {array['reference']}（第 61 节打开显卡开关的那一遍，18 条到位 17 条）。合起来的数由 "
                "data/20261228_run_scripts/small_tests/report.py 加出来；model_ended_badly_max、model_move_successes_min 只是 collect 要读的两项。")
        write(f"array_{setting}_{group}", cfg)
