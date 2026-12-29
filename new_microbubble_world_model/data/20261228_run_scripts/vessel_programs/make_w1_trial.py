"""进血管的程序写完以后在 W1 处试走的一条任务的配置（README 第 69 节；用户 2026-12-28 “对第 68 节末尾五件待定事项的答复”第三部分，
第 68.7 节表里第 4 项的回归：“另在 W1 处试走几步看记录全不全”）。不是 B：一个起点、稳住和路标都少，只看程序走不走得通，不算成绩。

从 configs/closed_loop_swirl_bound_rehearsal.json 复制（新阵列 + 按需要求解带 swirl_max + 丁 + 漩涡检查只挡候选），换下面几项；
模型、候选、界线、打分的除数、提前量的限制、路标表、mix、Ki、求解的轮数、漩涡的检查线原样不动，只跑 model 这一种控制器：
    run_changes.simulation.tilt_deg   去掉：血管里浮力沿 +z，坡度由血管自己的形状来
    run_changes.chip.vessel           通道换成这一段血管（worldmodel/vessel/lumen.py）：rig = configs/vessel_rig.json，
                                      start_point_mm = 路线的第一个点（W1 处的团心：管顶下 route.cluster_below_lumen_top_um）
    run_changes.helmet、camera        helmet 和画面跟着团走，声压上限查对准点周围的球（同 configs/closed_loop_route_10deg.json）
    tasks.routes                      在 W1 稳住 → 沿管顶的线连着搬几个路标 → 稳住；路标 = 力的账的路线（vessel/force_account.py 的 route）
                                      换成每 closed_loop.waypoint_step_mm 一个点以后的头几个，写成相对起点的（沿 = 场景的 y，横 = 场景的 x）
    criteria                          只留 route 的两条（planner/legs.py 的 report 读；这里不当过关线用）

用法（在本工程根目录，仿真器的环境）：python -B data/20261228_run_scripts/vessel_programs/make_w1_trial.py
    写 configs/closed_loop_route_w1_trial.json
"""
import json
from pathlib import Path

from worldmodel.vessel import force_account

RIG_JSON = "configs/vessel_rig.json"
rig = json.loads(Path(RIG_JSON).read_text())
tests, trial = rig["route_tests"], rig["route_tests"]["vessel_trial"]
line = force_account.route(dict(rig, route=dict(rig["route"], step_mm=rig["closed_loop"]["waypoint_step_mm"])))
points_mm = line["cluster_mm"][:trial["waypoints"] + 1]
cfg = json.loads(Path("configs/closed_loop_swirl_bound_rehearsal.json").read_text())
del cfg["tasks"]["goals"], cfg["run_changes"]["simulation"]["tilt_deg"]
cfg["tasks"]["seeds"] = [trial["start"]]
cfg["tasks"]["routes"] = dict(
    by_start={str(trial["start"]): [dict(points_um=[[1e3 * (y - points_mm[0, 1]), 1e3 * (x - points_mm[0, 0])] for x, y, _ in points_mm],
                                         hold_at=[0, trial["waypoints"]], hold_steps=trial["hold_steps"], steps_per_waypoint=tests["steps_per_waypoint"])]},
    use="连着走的任务（planner/legs.py）。points_um = 路线上的各个点相对起点的位置（沿 = 场景的 y，横 = 场景的 x，微米）：W1 处的团心，和"
        "沿管顶的线往 W2 每隔 closed_loop.waypoint_step_mm 的头几个点（vessel/force_account.py 的 route）。")
cfg["run_changes"]["chip"] = dict(vessel=dict(rig=RIG_JSON, start_point_mm=points_mm[0].tolist()))
cfg["run_changes"]["helmet"].update(tests["helmet"])
cfg["run_changes"]["camera"] = dict(tests["camera"])
cfg["criteria"] = dict(route=dict(tests["pass"], use="planner/legs.py 的 report 读的两条；这一条试走不算成绩。"))
cfg["route_use"] = ("进血管的任务（README 第 69 节）。run_changes.chip.vessel：通道换成一段血管，每条任务把血管平移到 start_point_mm 正好落在起点的团心上"
                    "（worldmodel/vessel/lumen.py）。helmet、画面跟着团走；漂移量 b 整条任务连着记，偏移量 c 每换一个点清零，搬的步数按整段路算总数。")
cfg["purpose"] = (f"进血管的程序在 W1 处的试走（README 第 69 节；不是 B，不算成绩）：起点 {trial['start']}，在 W1 稳住 {trial['hold_steps']} 步 → 沿管顶的线"
                  f"连着搬 {trial['waypoints']} 个路标（每 {rig['closed_loop']['waypoint_step_mm']:g} 毫米一个）→ 稳住 {trial['hold_steps']} 步。从 "
                  "configs/closed_loop_swirl_bound_rehearsal.json 复制（data/20261228_run_scripts/vessel_programs/make_w1_trial.py 写的），模型、候选和"
                  "控制器的各个数原样不动。")
out = Path("configs/closed_loop_route_w1_trial.json")
out.write_text(json.dumps(cfg, indent=1, ensure_ascii=False) + "\n")
print(out, "start point mm", points_mm[0].round(4).tolist(), "points um", [[round(v, 1) for v in p] for p in cfg["tasks"]["routes"]["by_start"][str(trial["start"])][0]["points_um"]])
