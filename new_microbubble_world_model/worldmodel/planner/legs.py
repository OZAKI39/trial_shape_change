"""连着走：一条闭环任务里先稳住、再连着搬过几个路标、再稳住（2026-12-28，“对第 68 节末尾五件待定事项的答复”第三、四部分；
README 第 68.7、69 节）。

以前的闭环任务只有一个目标：搬到了就结束，或者在一处稳住若干步（planner/closed_loop.py）。血管里要沿路线连着走：在 W1 稳住 →
每 0.2 毫米一个路标搬到 W2 → 稳住 → …。这里把这样一条任务写成路线上的一列点和按次序的各段；closed_loop 每次决策问一句
“此刻在哪一段”（now），把这一段当成以前的一条任务来做（as_task）：稳住的一段 = 一条“稳住若干步”的任务，搬的一段 = 一条“搬到这个
路标”的任务。挑动作的办法、漂移量 b、积分控制、漩涡检查都是 closed_loop 原来的，这里只管走到哪一段。只有 model 这种控制器、
照路标表走（plan.global = two_stage）、提前量自动调（transport.ahead_min_um）时用。

用法（在本工程根目录）：
    python -m worldmodel.planner.legs report CONFIG_JSON OUT_DIR OUT_JSON      一遍连着走的闭环（closed_loop batch 做完的）的两条过关线和读数

任务里的 route（closed_loop.tasks 照配置的 tasks.routes 写进 TASK.json，of）：
    points_um     路线上的各个点（沿、横，微米；俯视的固定坐标，和样本里团心的位置同一个坐标）：第 0 个是出发的那一点，后面每个是一个路标
    legs          按次序的各段，每段是 {point: 第几个点, hold_steps: 步数}（在这个点稳住这么多步）或者 {point: 第几个点}（搬到这个点）；
                  至少要有一段是搬的
    move_steps    搬的各段合起来最多走几步（按整段路算总数，不按单个路标算）
    tolerance_um  路标的圈有多大（配置的 tasks.move.tolerance_um）
配置的 tasks.routes.by_start[起点的编号] 是这个起点的各条路线，每条 {points_um: 各个点相对起点的位置, hold_at: 在第几个点稳住（一列）,
    hold_steps: 每次稳住几步, steps_per_waypoint: 每个路标最多几步}；move_steps = steps_per_waypoint × 路标的个数。

换段的规则（now）：
    稳住的一段  在这一段里走满 hold_steps 步就换下一段。
    搬的一段    团心进了这个路标 tolerance_um 的圈就换；后面紧接着还是搬的一段时（中间的路标），团心沿前进方向过了这个路标也换
                （（团心 − 路标）· 前进方向 ≥ 0），不要求进圈。后面是稳住、或者没有下一段的（一程的最后一个路标）只认进圈。
    为什么      中间的路标只是给路线定步子的：顺着推力时团会冲过去，要它退回来进圈是逆着推力白走，下一个路标本来就把它带回线上；
                一程的最后一个路标是要停住的地方，过了头必须回来，所以只认进圈。换段只看位置、不看形状：搬的时候当前路标只管位置
                （同以前搬运任务到位之前），形状由后面稳住的那一段照“稳住”任务原来的做法管（它的代价里带形状）。
    一次决策里可以连着换几段（团一个动作过了两个路标时）。
各样量在换段时怎么办（closed_loop 的 simulate、control）：
    漂移量 b    不清零，整条任务连着记。
    偏移量 c    当前的点换了就清零（搬到下一个路标；从稳住换成搬）。搬到一程的最后一个路标以后接着在同一个点稳住，点没有换，c 留着。
    路标表的指针  每一段从头走（as_task 只把这一段自己的各次决策交给 closed_loop.waypoint_at）。
    步数        稳住的段各数各的；搬的各段合起来数，用完 move_steps 还没走完各段，任务结束（steps used up，不成功）。
                一个动作两步的搬运在这一段剩一步时装不下，照 closed_loop 原来的规矩不参加挑选。
    通道的方向  候选里的“沿通道”= 这一段的前进方向（heading）：搬的一段是“上一段的点 → 这一段的点”，稳住的一段取它后面那一程的，
                后面没有就取前面那一程的。没有 route 的任务照旧是芯片的竖通道。
任务的结束：各段都走完 = 成功（ended = route finished）；出事、被甩、出画面、仿真提前结束照旧。
记录：HISTORY.json 的每一项多一项 route = {leg: 这一次决策对着第几段, point: 这一段的点是第几个, steps_in_leg: 这一段里已经走了几步,
    move_steps: 搬的各段合起来已经走了几步, from_leg: 上一次决策对着第几段, beyond_um: 团心沿上一次那一段的前进方向超过它的点多少
    （负 = 还没到）, away_um: 团心离上一次那一段的点多远}（都从 0 数）。RESULT.json 另记结束时的这一项。

report（OUT_JSON）：
    过关线（配置的 criteria.route）  ① ended_badly_max：没有走完各段、又不是步数用完的任务（出事、被甩、出画面、仿真提前结束）不超过
                这么多条；② last_waypoint_missed_max：最后一个路标没有在步数上限内进圈的任务（没有走到它后面的那一段，也没有走完
                各段）不超过这么多条。
    只报        每条任务每次稳住：这一段走了几步、其中几步走完时团心在圈里、最后一步走完时团心离要稳住的那一点多远（每一步走完时
                团心在哪取 SAMPLES.npz 里主要的团）；每个路标用了几步；每个动作做完时团心沿前进方向超过它对着的那个点最多多少
                （对着路标的、对着稳住的点的分开报）；每次换段时 b、c 的值（c 列换之前、换之后两个）；每个动作预测和实际的位移差多少
                （不带 b、带 b 两种）；每次决策交给模型的自由漂移是多少步以前量的，最久的一次；进血管的任务另报每次决策时团心
                离管顶多远（lumen_top_above_um：头一次、最后一次、最小、最大）。
"""

import json
import sys
from pathlib import Path

import numpy as np


def of(start, plan, tolerance_um):
    """一个起点的一条路线（配置的 tasks.routes.by_start 里的一条，见本文件开头）写成任务的 route。start：起点的状态（along_um、across_um）。"""
    points = [[start["along_um"] + along, start["across_um"] + across] for along, across in plan["points_um"]]
    made = []
    for k in range(len(points)):
        if k:
            made.append(dict(point=k))
        if k in plan["hold_at"]:
            made.append(dict(point=k, hold_steps=plan["hold_steps"]))
    return dict(points_um=points, legs=made, move_steps=plan["steps_per_waypoint"] * (len(points) - 1), tolerance_um=tolerance_um)


def heading(route, k):
    """第 k 段的前进方向（单位向量：沿、横）。见本文件开头“通道的方向”。"""
    points, legs = np.array(route["points_um"], float), route["legs"]
    if "hold_steps" in legs[k]:                                   # 稳住的一段：后面那一程的方向，后面没有就是前面那一程的
        k = k + 1 if k + 1 < len(legs) and "hold_steps" not in legs[k + 1] else k - 1
    way = points[legs[k]["point"]] - points[legs[k - 1]["point"] if k else 0]
    return way / np.hypot(*way)


def now(task, history, place_um):
    """连着走的任务此刻在哪一段（换段的规则见本文件开头）。history：已经做过的各次决策（HISTORY.json 的各项，每一项的 route 是那一次
    的记录）；place_um：团心此刻的位置（沿、横）。返回 dict：
        leg, finished     此刻对着第几段；各段是不是都走完了（走完时 leg 留在最后一段上）
        goal, walked      这一段当成一条任务时的目标（同 TASK.json 的 goal：ratio_ln、along_um、across_um、steps，稳住的段另有 stay）
                          和算在它的步数上限里已经走了的步数（稳住 = 这一段里的；搬 = 搬的各段合起来的）
        channel_rad       这一段的前进方向（水平面里从 +x 起逆时针的角度；x 横、y 沿）
        same_point        这一段的点是不是上一次决策对着的那个点（不是 = 偏移量 c 清零）
        record            记进 HISTORY.json 的那一项 route
    """
    route = task["route"]
    points, legs, place = np.array(route["points_um"], float), route["legs"], np.asarray(place_um, float)
    spent = [0] * len(legs)                                       # 每一段里已经走了几步
    for one in history:
        spent[one["route"]["leg"]] += one["steps"]
    moved = sum(steps for leg, steps in zip(legs, spent) if "hold_steps" not in leg)
    was = history[-1]["route"]["leg"] if history else 0

    def over(k):
        if "hold_steps" in legs[k]:
            return spent[k] >= legs[k]["hold_steps"]
        gap = place - points[legs[k]["point"]]
        passing = k + 1 < len(legs) and "hold_steps" not in legs[k + 1]      # 中间的路标：过了也算
        return bool(np.hypot(*gap) <= route["tolerance_um"] or (passing and gap @ heading(route, k) >= 0))

    leg = was
    while leg < len(legs) and over(leg):
        leg += 1
    finished, leg = leg == len(legs), min(leg, len(legs) - 1)
    holding, point = "hold_steps" in legs[leg], legs[leg]["point"]
    goal = dict(ratio_ln=task["goal"]["ratio_ln"], along_um=float(points[point, 0]), across_um=float(points[point, 1]),
                steps=legs[leg]["hold_steps"] if holding else route["move_steps"], **({"stay": True} if holding else {}))
    way, off = heading(route, leg), place - points[legs[was]["point"]]
    return dict(leg=leg, finished=finished, goal=goal, walked=spent[leg] if holding else moved, channel_rad=float(np.arctan2(way[0], way[1])),
                same_point=bool(history) and point == legs[was]["point"],
                record=dict(leg=leg, point=point, steps_in_leg=spent[leg], move_steps=moved, from_leg=was,
                            beyond_um=float(off @ heading(route, was)), away_um=float(np.hypot(*off))))


def as_task(task, history, at):
    """这一段当成一条任务：（任务的一份拷贝，目标换成这一段的；history 里这一段自己的各次决策）。at：now 的结果。"""
    return dict(task, goal=at["goal"]), [one for one in history if one["route"]["leg"] == at["leg"]]


def report(config_json, out_dir, out_json):
    """一遍连着走的闭环的两条过关线和读数（见本文件开头），写 OUT_JSON。"""
    cfg, out_dir = json.loads(Path(config_json).read_text()), Path(out_dir)
    lines, rows = cfg["criteria"]["route"], []
    for name in json.loads((out_dir / "TASKS.json").read_text()):
        folder = out_dir / "tasks" / name
        if not (folder / "RESULT.json").is_file():
            continue
        task, result = json.loads((folder / "TASK.json").read_text()), json.loads((folder / "RESULT.json").read_text())
        route, history = task["route"], result["history"]
        points, legs = np.array(route["points_um"], float), route["legs"]
        with np.load(folder / "SAMPLES.npz") as samples:          # 每一步走完时主要的团在哪
            main = (samples["clump"] == 0) & samples["after_mask"][:, 0]
            after = {int(step): place for step, place in zip(samples["step"][main], samples["after"][main, 0, :2].astype(float))}
        walked = [(one["route"]["leg"], one["step"] + k) for one in history for k in range(one["steps"])]   # 走过的每一步：算在第几段、步号
        away = lambda k, step: float(np.hypot(*(after[step] - points[legs[k]["point"]]))) if step in after else None
        holds, waypoints = [], []
        for k, leg in enumerate(legs):
            mine = [step for at, step in walked if at == k]
            if "hold_steps" in leg:
                far = [away(k, step) for step in mine]
                holds.append(dict(leg=k, point=leg["point"], steps=len(mine), steps_inside=sum(one is not None and one <= route["tolerance_um"] for one in far),
                                  away_at_the_end_um=far[-1] if far else None))
            else:
                waypoints.append(dict(leg=k, point=leg["point"], steps=len(mine)))
        arrived = [one["route"] for one in history[1:]] + ([result["route"]] if "route" in result else [])   # 每个动作做完以后的那一次记录
        beyond = lambda holding: max((one["beyond_um"] for one in arrived if ("hold_steps" in legs[one["from_leg"]]) == holding), default=None)
        switches = [dict(step=one["step"], from_leg=one["route"]["from_leg"], leg=one["route"]["leg"], beyond_um=one["route"]["beyond_um"],
                         away_um=one["route"]["away_um"], drift_um=one.get("drift_um"), integral_before_um=before.get("integral_um"),
                         integral_um=one.get("integral_um"))
                    for before, one in zip(history, history[1:]) if one["route"]["leg"] != one["route"]["from_leg"]]
        gaps, gaps_with_drift = [], []                            # 每个动作：实际的位移 − 模型说的（不带 b；带 b）
        for one in history:
            if "seen" in one and "said" in one:
                gap = np.array(one["seen"]["move_um"]) - np.array(one["said"]["move_um"])
                gaps.append(float(np.hypot(*gap)))
                if "drift_um" in one:
                    gaps_with_drift.append(float(np.hypot(*(gap - one["steps"] * np.array(one["drift_um"])))))
        ages = [one["free_drift"]["age_steps"] for one in history if one.get("free_drift", {}).get("age_steps") is not None]
        below = [one["lumen_top_above_um"] for one in history if "lumen_top_above_um" in one]
        last_move = max(k for k, leg in enumerate(legs) if "hold_steps" not in leg)
        rows.append(dict(
            name=name, seed=task["seed"], ended=result["ended"], success=result["success"], steps=result["steps"],
            move_steps=sum(one["steps"] for one in waypoints), move_steps_max=route["move_steps"],
            last_waypoint_entered=bool(result["ended"] == "route finished" or any(one["route"]["leg"] > last_move for one in history)),
            holds=holds, waypoints=waypoints, switches=switches,
            beyond_waypoint_largest_um=beyond(False), beyond_hold_point_largest_um=beyond(True),
            prediction_gap_um=dict(actions=len(gaps), median=float(np.median(gaps)) if gaps else None, largest=max(gaps, default=None),
                                   median_with_drift=float(np.median(gaps_with_drift)) if gaps_with_drift else None,
                                   largest_with_drift=max(gaps_with_drift, default=None)),
            free_drift_oldest_steps=max(ages, default=None),
            **({"lumen_top_above_um": dict(first=below[0], last=below[-1], smallest=min(below), largest=max(below))} if below else {})))
    badly = [row["name"] for row in rows if row["ended"] not in ("route finished", "steps used up")]
    missed = [row["name"] for row in rows if not row["last_waypoint_entered"]]
    record = dict(tasks=len(rows), criteria=dict(
        ran_to_the_end=dict(ended_badly=badly, allowed=lines["ended_badly_max"], passed=bool(len(badly) <= lines["ended_badly_max"])),
        last_waypoint=dict(missed=missed, allowed=lines["last_waypoint_missed_max"], passed=bool(len(missed) <= lines["last_waypoint_missed_max"]))),
        rows=rows)
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(dict(tasks=record["tasks"], criteria=record["criteria"]), indent=1))


if __name__ == "__main__":
    dict(report=report)[sys.argv[1]](*sys.argv[2:])
