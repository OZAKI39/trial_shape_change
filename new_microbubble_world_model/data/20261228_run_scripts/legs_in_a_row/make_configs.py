"""README 第 69 节“连着走”试验的配置（用户 2026-12-28 “对第 68 节末尾五件待定事项的答复”第四部分；数在 configs/vessel_rig.json 的
route_tests）。从 configs/closed_loop_swirl_bound_rehearsal.json 复制（新阵列 + 按需要求解带 swirl_max + 斜 10° + 丁 + 漩涡检查只挡
候选），只换下面写明的几项；模型、候选、界线、打分的除数、提前量的限制、路标表、mix、Ki、求解的轮数、漩涡的检查线原样不动，只跑
model 这一种控制器。换的几项：
    tasks.routes                 每个起点两条连着走的路线（顺着推力 = 沿通道往前，逆着推力 = 往回）：稳住 → 连着搬几个路标 → 稳住
                                 （planner/legs.py）；原来的 tasks.goals 去掉
    run_changes.helmet           follows（helmet 跟着团平移）、cap_points、cap_sphere_radius_m（声压上限查对准点周围的一个球）
    run_changes.camera.follows   画面跟着团走
    criteria                     只留 route 的两条过关线（planner/legs.py 的 report 读）

用法（在本工程根目录）：python data/20261228_run_scripts/legs_in_a_row/make_configs.py

    configs/closed_loop_route_10deg.json         试验本身：4 个考试起点 × 两个方向 = 8 条，默认模型
    configs/closed_loop_route_trial.json         笔记本上试走的两条（一个起点，往前、往回各一条，稳住和路标都少）：看程序走不走得通、记录全不全，不算成绩
"""
import json
from pathlib import Path

RIG = json.loads(Path("configs/vessel_rig.json").read_text())
tests = RIG["route_tests"]
FROZEN = "模型、候选、界线、打分的除数、提前量的限制、路标表、mix、Ki、求解的轮数、漩涡的检查线都和被复制的那一份配置逐项相同；跑完以后不针对这批任务调任何东西。"


def routes(seeds, ways, waypoints, hold_steps):
    """每个起点的各条路线：沿通道每 waypoint_step_mm 一个路标，一共 waypoints 个；在出发的那一点和最后一个路标各稳住 hold_steps 步。"""
    step_um = 1000.0 * tests["waypoint_step_mm"]
    return {str(seed): [dict(points_um=[[way * step_um * k + 0.0, 0.0] for k in range(waypoints + 1)], hold_at=[0, waypoints], hold_steps=hold_steps,
                             steps_per_waypoint=tests["steps_per_waypoint"]) for way in ways] for seed in seeds}


def made(name, purpose, seeds, ways, waypoints, hold_steps):
    cfg = json.loads(Path("configs/closed_loop_swirl_bound_rehearsal.json").read_text())
    del cfg["tasks"]["goals"]
    cfg["tasks"]["seeds"] = seeds
    cfg["tasks"]["routes"] = dict(
        by_start=routes(seeds, ways, waypoints, hold_steps),
        use="连着走的任务（planner/legs.py）：by_start[起点的编号] 是这个起点的各条路线。points_um = 路线上的各个点相对起点的位置（沿、横，微米），"
            "第 0 个是出发的那一点；hold_at = 在第几个点稳住；hold_steps = 每次稳住几步；steps_per_waypoint = 每个路标最多几步"
            "（搬的各段合起来算总数）。沿通道往前（+）是顺着推力（芯片斜放时浮力沿通道的分量朝这边），往回（−）是逆着推力。")
    cfg["run_changes"]["helmet"].update(tests["helmet"])
    cfg["run_changes"]["camera"] = dict(tests["camera"])
    cfg["route_use"] = ("这一轮新加的几项（README 第 69 节）。run_changes.helmet.follows：helmet 每个控制步开始时整体平移到团的中心（datagen/helmet.py "
                        "开头）；cap_points、cap_sphere_radius_m：声压上限查 helmet 对准点周围这个半径的球里的方格点（用户 2026-12-28 定的默认取法）。"
                        "run_changes.camera.follows：画面每个控制步开始时平移到团的中心在画面正中（datagen/generate.py 的 in_parts）。漂移量 b 整条任务"
                        "连着记，偏移量 c 每换一个点清零，搬的步数按整段路算总数（planner/legs.py 开头）。")
    cfg["criteria"] = dict(route=dict(
        tests["pass"],
        use="过关线（跑之前定，用户 2026-12-28）：① 全部跑到底，没有出事（ended_badly_max：没有走完各段、又不是步数用完的任务最多几条）；"
            "② 最后一个路标在步数上限内进 20 微米的圈（last_waypoint_missed_max：没有做到的任务最多几条）。planner/legs.py 的 report 数。"
            "没过线时不换做法、不调数。"))
    cfg["purpose"] = purpose + f"从 configs/closed_loop_swirl_bound_rehearsal.json 复制（data/20261228_run_scripts/legs_in_a_row/make_configs.py 写的）。{FROZEN}"
    out = Path(f"configs/closed_loop_{name}.json")
    out.write_text(json.dumps(cfg, indent=1, ensure_ascii=False) + "\n")
    print(out)


made("route_10deg", f"“连着走”试验（README 第 69 节）：薄片芯片、新阵列、helmet 和画面跟着团平移、按需要求解（带 swirl_max）、漩涡检查只挡候选、丁"
     f"（b + 积分控制），斜 {tests['tilt_deg']:g}°；4 个考试起点各两条（顺着推力、逆着推力），每条稳住 {tests['hold_steps']} 步 → 连着搬 "
     f"{tests['waypoints']} 个路标（每 {tests['waypoint_step_mm']:g} 毫米一个）→ 稳住 {tests['hold_steps']} 步。",
     tests["starts"], [1.0, -1.0], tests["waypoints"], tests["hold_steps"])
trial = tests["trial"]
made("route_trial", f"笔记本上试走的两条（README 第 69 节；不算成绩）：设置同 configs/closed_loop_route_10deg.json，只是一个起点（往前、往回各一条）、"
     f"稳住 {trial['hold_steps']} 步 → 连着搬 {trial['waypoints']} 个路标 → 稳住 {trial['hold_steps']} 步，看程序走不走得通、记录全不全。",
     trial["starts"], trial["ways"], trial["waypoints"], trial["hold_steps"])
