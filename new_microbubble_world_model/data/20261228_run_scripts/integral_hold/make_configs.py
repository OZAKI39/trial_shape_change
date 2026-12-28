"""README 第 67 节三个闭环试验的配置（用户 2026-12-28 “对第 66 节的答复，和下一步”第二、四部分；数在 configs/vessel_rig.json 的 hold_tests）。
都是从第 66 节的配置复制、只换下面写明的几项；模型、候选、界线、打分的除数、提前量的限制、路标表、mix 原样不动，只跑 model 这一种
控制器。两种做法（planner/closed_loop.py 末尾“漂移量”“积分控制”）：
    lines     清单里的“丙”：drift 一节多 held = [5, 6, 7, 8]——保持用的候选里只有三对的长条坑可以偏开团心，一对的坑和两种圆坑过团心；
              其余同第 66 节的甲（b 初值 0）
    integral  清单里的“丁”：再多 integral——三对的长条坑稳住时摆在“路标 − 偏移量 c”，c 按“团心离路标多远”累加（积分控制）

用法（在本工程根目录）：python data/20261228_run_scripts/integral_hold/make_configs.py

试验一“只加坡，再做一遍”（从 configs/closed_loop_drift_slope_<度数>deg.json 复制；任务还是那 36 条，逆着推力搬的那一条步数上限放到 40）：
    configs/closed_loop_drift_<做法>_slope_<度数>deg.json     0°、5°、10° × 两种做法，共 6 份
试验二“平放的考试”（从 configs/closed_loop_drift_exam_<组名>.json 复制，第 60 节的 18 条任务，五组）：
    configs/closed_loop_drift_<做法>_exam_<组名>.json         五组 × 两种做法，共 10 份
试验三“排练”（从 configs/closed_loop_drift_rehearsal.json 复制：新阵列 + 按需要求解 + 斜 10°；任务同试验一 10° 的那 12 条）：
    configs/closed_loop_drift_<做法>_rehearsal.json           两种做法各一份；条件满足了才跑其中一份
"""
import copy
import json
from pathlib import Path

RIG = json.loads(Path("configs/vessel_rig.json").read_text())
GROUPS = ("back", "far", "across", "rounder", "move_reshape")
NAMES = dict(lines="丙：一对的坑和圆坑过团心，只有三对的长条坑照“路标 − b”偏开", integral="丁：丙 + 三对的长条坑稳住时照积分控制摆在“路标 − c”")
FROZEN = "模型、候选、界线、打分的除数、提前量的限制、路标表、mix 都和被复制的那一份配置逐项相同；跑完以后不针对这批任务调任何东西。"
DRIFT = ("drift：漂移量 b（planner/closed_loop.py 末尾“漂移量”）——控制器记住“模型每一步没算到的那一截”（沿、横两个数，微米/步），"
         "打分时加到每个候选的预测位置上（b × 候选的步数），出候选时搬运的提前量按“当前路标的位置 − b × 候选的步数”定。mix：每个动作做完以后 "
         "b ← b + mix ×（（相机看到的位移 − 模型原本说的位移）÷ 这个动作的步数 − b）里的比例；b 的初值（0, 0）。"
         "held：保持用的候选里哪几个号的零线可以偏开团心，这里是三对的长条坑 5–8；候选 0–4（一对的坑）和 9（三对的圆坑）一律过团心。"
         "没有 integral 时这几个候选的零线过“路标 − b”（离团心超过 transport.ahead_um 时过团心）。"
         "integral（写了才有；planner/closed_loop.py 末尾“积分控制”）：这几个候选的零线改过“路标 − 偏移量 c”（离团心超过 transport.ahead_um 时"
         "放在从团心朝它 transport.ahead_um 处）。c 每条任务从（0, 0）开始；每次决策开始时，刚做完的动作是这几个候选之一、当前路标管位置、"
         "团心离当前路标不超过 transport.ahead_um，就 c ← c + gain ×（（团心 − 路标的位置）· n）× n（n = 那个坑零线的法向），"
         "c 的长度不超过 transport.ahead_um；其余情况不变。")
tests = RIG["hold_tests"]


def write(name, cfg):
    out = Path(f"configs/closed_loop_{name}.json")
    out.write_text(json.dumps(cfg, indent=1, ensure_ascii=False) + "\n")
    print(out)


def against_longer(cfg, steps):
    """逆着推力搬的任务（目标在沿通道的反方向；推力沿通道的正方向）步数上限写成 steps，别的目标不动。"""
    for goals in cfg["tasks"]["goals"]["by_start"].values():
        for goal in goals:
            if goal["along_um"] < 0:
                goal["steps"] = steps


slope, exam, rehearsal = tests["slope"], tests["exam"], tests["rehearsal"]
SLOPE_USE = (f"逆着推力搬的任务（tasks.goals 里 along_um 小于 0 的那一条）步数上限写成 {slope['against_steps']}（goal 里的 steps；别的任务仍是 "
             f"tasks.move.steps），过关线按第 {slope['counted_steps']} 步时到没到位来数，另报走完的读数。")
for method, drift in tests["methods"].items():
    # 试验一：只加坡，再做一遍
    for tilt in slope["tilt_deg"]:
        cfg = json.loads(Path(f"configs/closed_loop_drift_slope_{tilt:g}deg.json").read_text())
        cfg["drift"], cfg["drift_use"] = copy.deepcopy(drift), DRIFT
        against_longer(cfg, slope["against_steps"])
        cfg["purpose"] = (f"试验一“只加坡，再做一遍”，坡度 {tilt:g}°，做法 {method}（{NAMES[method]}；README 第 67 节；"
                          f"data/20261228_run_scripts/integral_hold/make_configs.py 写的）。从 configs/closed_loop_drift_slope_{tilt:g}deg.json 复制，"
                          f"只换 drift 一节、criteria，{SLOPE_USE}{FROZEN}")
        cfg["criteria"] = dict(
            model_ended_badly_max=0, model_move_successes_min=0, reached_within_um=slope["reach_tolerance_um"], reached_min=slope["reached_min"],
            counted_steps=slope["counted_steps"],
            use=f"试验一的过关线（跑之前定）：两种做法各自看，0°、5°、10° 各 {slope['tasks_per_tilt']} 条里，到位不少于 reached_min 条，没有出事。"
                "到位 = 团心离目标位置不超过 reached_within_um（只看位置；RESULT.json 的 success 另要求形状在容差里，并排报）；步数上限超过 "
                "counted_steps 的任务按第 counted_steps 步以后的位置数（不到这一步就结束的按结束时数），其余按结束时数。"
                "出事 = 因为出事、被甩或仿真提前结束而结束。数由 data/20261228_run_scripts/integral_hold/report.py 读各条任务的记录数；"
                "model_ended_badly_max、model_move_successes_min 只是 planner/closed_loop.py 的 collect 要读的两项。没过线时不换做法、不调数。")
        write(f"drift_{method}_slope_{tilt:g}deg", cfg)

    # 试验二：平放的考试
    for group in GROUPS:
        cfg = json.loads(Path(f"configs/closed_loop_drift_exam_{group}.json").read_text())
        cfg["drift"], cfg["drift_use"] = copy.deepcopy(drift), DRIFT
        cfg["purpose"] = (f"试验二“平放的考试”，第 60 节确认考试的“{group}”一组，做法 {method}（{NAMES[method]}；README 第 67 节；"
                          f"data/20261228_run_scripts/integral_hold/make_configs.py 写的）。从 configs/closed_loop_drift_exam_{group}.json 复制，"
                          f"只换 drift 一节、criteria。{FROZEN}")
        cfg["criteria"] = dict(
            model_ended_badly_max=0, model_move_successes_min=0, total_model_tasks=exam["tasks"], total_model_reached_min=exam["reached_min"],
            total_model_ended_badly_max=exam["events"],
            use=f"试验二的过关线（跑之前定）：五组合起来 {exam['tasks']} 条里，到位（RESULT.json 的 success，定义同第 60 节）不少于 "
                f"total_model_reached_min 条，没有出事；不过的那种做法出局。参照是 {exam['reference']}（第 61 节打开显卡开关的那一遍，18 条到位 17 条）。"
                "合起来的数由 data/20261228_run_scripts/integral_hold/report.py 加出来；model_ended_badly_max、model_move_successes_min 只是 collect 要读的两项。")
        write(f"drift_{method}_exam_{group}", cfg)

    # 试验三：排练
    cfg = json.loads(Path("configs/closed_loop_drift_rehearsal.json").read_text())
    cfg["drift"], cfg["drift_use"] = copy.deepcopy(drift), DRIFT
    against_longer(cfg, slope["against_steps"])
    cfg["purpose"] = (f"试验三“排练”：新阵列 + 按需要求解 + 斜 {rehearsal['tilt_deg']:g}° + 做法 {method}（{NAMES[method]}），任务是试验一 "
                      f"{rehearsal['tilt_deg']:g}° 的那 12 条（README 第 67 节；data/20261228_run_scripts/integral_hold/make_configs.py 写的）。"
                      f"从 configs/closed_loop_drift_rehearsal.json 复制，只换 drift 一节、criteria，{SLOPE_USE}"
                      f"某一种做法在试验一的 5°、10° 都过线、并且它的试验二也过线才跑。{FROZEN}")
    cfg["criteria"] = dict(
        model_ended_badly_max=0, model_move_successes_min=0, reached_within_um=slope["reach_tolerance_um"], reached_min=rehearsal["reached_min"],
        counted_steps=slope["counted_steps"],
        use=f"试验三的过关线（跑之前定）：{rehearsal['tasks']} 条里到位（团心离目标位置不超过 reached_within_um；步数上限超过 counted_steps 的任务按"
            "第 counted_steps 步以后的位置数）不少于 reached_min 条，没有出事。")
    write(f"drift_{method}_rehearsal", cfg)
