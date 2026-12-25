"""离线学一个“还差几步”的函数：给出团现在的状态和目标，估计还要走几步才到位。只在已有的闭环记录上检查它准不准，不接进控制器。

用法（在本工程根目录；要 scikit-learn，仿真器的环境里有；不跑仿真、不跑模型）：
    python -m worldmodel.planner.steps_to_go CONFIG_JSON OUT_JSON
CONFIG_JSON：configs/steps_to_go.json（用哪几遍闭环学、哪几遍检验、树的设置；每个数的来历写在那里）。
来历：“第 12 轮改动清单：补偏离中心的闭环数据（固定显卡开关，成绩只看总数）”改动点 4，README 第 62 节。

为什么要它：控制器现在的打分非黑即白 —— 团在 20 微米的圈外只算位置，在圈内几乎只算形状；团被拉长的动作推出圈一两微米，控制器
就改用搬运去修位置，把已经拉长的形状压回去。“还差几步”从数据里学，位置和形状一起算。这里只回答“它在没见过的记录上准不准”。

轨迹（trajectories）：一条闭环任务 = 一串决策点的状态（沿、横，微米；ln(长 ÷ 宽)）加任务结束时的状态；每个动作占几步（搬运 2 步，
别的 1 步，全关 1 步）。步数都按仿真的步算，和任务的步数上限同一种数法。结束时量不到团的任务（出事等）只用到最后一个量得到的状态。

学的样本（事后重标，relabelled）：一条轨迹上任取两个状态 i ≤ j，把后来真到过的状态 j 当目标，答案 = 从 i 起到“第一次落进这个目标的
到位标准”为止走了几步（i 自己就在标准以内时是 0）。到位标准 = 位置相距不超过 tolerance_um 并且 ln(长 ÷ 宽) 相差不超过 tolerance_ln；
配置的 standards 里每一组标准各标一遍（标准不同，答案不同）。

输入（FEATURES，9 个数）：目标减状态的沿、横两个差和它们合成的距离，目标减状态的 ln(长 ÷ 宽)，状态的 ln(长 ÷ 宽)，到位标准的两个数，
目标的沿、横位置。只管形状的任务（没有目标位置）在检验时把目标位置当成团此刻的位置（两个差和距离都是 0），位置的标准取 standards
里头一组的。

模型：scikit-learn 的 ExtraTreesRegressor，树的棵数、叶子最少几条样本、随机数种子都在配置里。

检验（OUT_JSON 的 four_numbers；检验的轨迹一条都不进学的样本）：
    1. mean_abs_error       检验轨迹里到位了的那些，每个决策点上估计的步数和真实剩余步数（到任务结束还走了几步）相差的绝对值的平均。
    2. rank_correlation     同一批决策点上，估计的步数和真实剩余步数的排序相关（Spearman）；hand_score 是控制器现在手写的打分 D
                            （closed_loop.cost_of，对着任务的目标）和真实剩余步数的排序相关。with_final_state 是把任务结束时的状态
                            （真实剩余 0 步）也算进去的同样两个数。
    3. first_decisions      配置的 first_decisions.loops 里 model 的搬运任务的第一次决策：用记录里三份模型对各个候选的预测（取平均）
                            当“做完这个候选以后的状态”，在没有被界线挡掉的候选里挑“还差几步”最小的，数挑中搬运的有几道。
                            plus_own_steps 是把候选自己占的步数加上再挑的同一个数。
    事先定的读法（reading）：first_decisions.transport 不少于 read.first_decisions_transport_min 并且 rank_correlation 不低于
    read.rank_correlation_min，both_met 才是真。
    4. stretch_steps        配置的 stretch.loops 里 model 的任务执行过的强拉长步（候选 stretch.strong），执行前团在位置的圈内的那些：
                            强拉长 = 记录里真实的下一个状态的“还差几步”，弱拉长 = 当时三份模型对候选 stretch.weak 的预测（取平均）的
                            “还差几步”。把团推出圈的步（做完以后在圈外）里弱拉长更小的有几个；没推出圈的步里强拉长更小的有几个。
"""

import json
import sys
from pathlib import Path

import numpy as np

from . import closed_loop

FEATURES = ("along_gap_um", "across_gap_um", "distance_um", "ratio_gap_ln", "ratio_ln", "tolerance_um", "tolerance_ln", "goal_along_um", "goal_across_um")


def settings_of(loop_dir):
    """一遍闭环用的配置：collect 过的在 CLOSED_LOOP.json 里，没有 collect 的（照目标清单列的一遍）是文件夹里的 config.json。"""
    loop_dir = Path(loop_dir)
    if (loop_dir / "CLOSED_LOOP.json").is_file():
        return json.loads((loop_dir / "CLOSED_LOOP.json").read_text())["config"]
    return json.loads((loop_dir / "config.json").read_text())


def trajectories(loop_dirs):
    """几遍闭环里做完的任务 → 一列轨迹。一条 = dict：loop、name、kind、controller、seed、goal、reached、ended、tolerance（这条任务的
    到位标准：tolerance_um（只管形状的任务是 None）、tolerance_ln）、states（决策点的状态加结束时的状态，量不到的不要；每个是
    沿、横、ln(长 ÷ 宽)）、walked（走到每个状态时已经走了几步）、history（RESULT.json 的各次决策）、config（这一遍的配置）。"""
    made = []
    for loop_dir in loop_dirs:
        cfg = settings_of(loop_dir)
        for name in json.loads((Path(loop_dir) / "TASKS.json").read_text()):
            file = Path(loop_dir) / "tasks" / name / "RESULT.json"
            if not file.is_file():
                continue
            one = json.loads(file.read_text())
            kinds = cfg["tasks"][one["kind"]]
            tolerance = dict(tolerance_um=None, tolerance_ln=kinds["tolerance_ln"]) if one["kind"] == "shape" else \
                dict(tolerance_um=kinds["tolerance_um"], tolerance_ln=kinds["shape_tolerance_ln"])
            states = [step["state"] for step in one["history"]] + [one["state"]]
            walked = np.concatenate([[0], np.cumsum([step["steps"] for step in one["history"]])]).astype(int)
            seen = [k for k, state in enumerate(states) if state is not None]
            made.append(dict(loop=str(loop_dir), name=name, kind=one["kind"], controller=one["controller"], seed=one["seed"], goal=one["goal"],
                             reached=one["success"], ended=one["ended"], tolerance=tolerance,
                             states=np.array([[states[k]["along_um"], states[k]["across_um"], states[k]["ratio_ln"]] for k in seen]).reshape(-1, 3),
                             walked=walked[seen], history=one["history"], config=cfg))
    return made


def inputs_of(states, goal, tolerance_um, tolerance_ln):
    """FEATURES 的那几个数。states：状态 × 3（沿、横、ln(长 ÷ 宽)）；goal：目标的这三个数（状态 × 3 或者一组）。"""
    states, goal = np.atleast_2d(states), np.broadcast_to(goal, np.atleast_2d(states).shape)
    gap = goal - states
    return np.column_stack([gap[:, 0], gap[:, 1], np.hypot(gap[:, 0], gap[:, 1]), gap[:, 2], states[:, 2],
                            np.full(len(states), tolerance_um), np.full(len(states), tolerance_ln), goal[:, 0], goal[:, 1]])


def relabelled(some, standards):
    """事后重标（见本文件开头）：(输入, 答案, 每条样本是第几条轨迹的)。"""
    x, y, owner = [], [], []
    for index, one in enumerate(some):
        states, walked = one["states"], one["walked"]
        away = np.hypot(states[:, None, 0] - states[None, :, 0], states[:, None, 1] - states[None, :, 1])
        for standard in standards:
            inside = (away <= standard["tolerance_um"]) & (np.abs(states[:, None, 2] - states[None, :, 2]) <= standard["tolerance_ln"])   # [k, j]：状态 k 在目标 j 的标准以内
            for j in range(len(states)):
                hit = np.flatnonzero(inside[:j + 1, j])                       # 目标 j 以前落在它的标准以内的状态（j 自己总在里面）
                first = hit[np.searchsorted(hit, np.arange(j + 1))]           # 每个 i ≤ j 以后第一次落进去的那个状态
                x.append(inputs_of(states[:j + 1], states[j], standard["tolerance_um"], standard["tolerance_ln"]))
                y.append(walked[first] - walked[:j + 1])
                owner.append(np.full(j + 1, index))
    return np.concatenate(x), np.concatenate(y).astype(float), np.concatenate(owner)


def to_the_goal(one, states, position_um):
    """一条任务上，几个状态对着任务的目标的输入。只管形状的任务把目标位置当成团此刻的位置，位置的标准取 position_um。"""
    states, goal = np.atleast_2d(states), one["goal"]
    target = np.column_stack([states[:, 0], states[:, 1], np.full(len(states), goal["ratio_ln"])])
    if "along_um" in goal:
        target = np.array([goal["along_um"], goal["across_um"], goal["ratio_ln"]])
    return inputs_of(states, target, one["tolerance"]["tolerance_um"] or position_um, one["tolerance"]["tolerance_ln"])


def told_states(entry):
    """一次决策的记录里，三份模型对每个候选预测的“做完以后的状态”（取答得出团的那几份的平均）：候选 × 3；一份都答不出的是 nan。"""
    answered = np.array(entry["models"]["answered"], bool)
    each = np.concatenate([np.array(entry["models"]["place_um"], float), np.array(entry["models"]["ratio_ln"], float)[:, :, None]], axis=2)
    count = answered.sum(0)[:, None]
    return np.where(count > 0, np.where(answered[:, :, None], each, 0.0).sum(0) / np.maximum(count, 1), np.nan)


def main(config_json, out_json):
    from scipy.stats import spearmanr
    from sklearn.ensemble import ExtraTreesRegressor

    cfg = json.loads(Path(config_json).read_text())
    learn, test = trajectories(cfg["train_loops"]), trajectories(cfg["test_loops"])
    x, y, owner = relabelled(learn, cfg["standards"])
    trees = cfg["trees"]
    model = ExtraTreesRegressor(n_estimators=trees["n_estimators"], min_samples_leaf=trees["min_samples_leaf"], random_state=trees["seed"], n_jobs=trees["jobs"])
    model.fit(x, y)
    position_um = cfg["standards"][0]["tolerance_um"]
    steps_to_go = lambda one, states: model.predict(to_the_goal(one, states, position_um))

    # 1、2：到位了的检验轨迹，每个决策点
    points = dict(estimate=[], true=[], hand=[], final=[], task=[])
    for index, one in enumerate(test):
        if not one["reached"]:
            continue
        left = one["walked"][-1] - one["walked"]
        points["estimate"] += steps_to_go(one, one["states"]).tolist()
        points["true"] += left.tolist()
        points["hand"] += [closed_loop.cost_of(state[2], state[:2], one["goal"], one["config"]["cost"]) for state in one["states"]]
        points["final"] += [False] * (len(left) - 1) + [True]
        points["task"] += [index] * len(left)
    points = {name: np.array(values) for name, values in points.items()}
    deciding = ~points["final"]
    rank = lambda name, keep: float(spearmanr(points[name][keep], points["true"][keep])[0])
    everything = np.ones(len(deciding), bool)
    accuracy = dict(trajectories=len(test), reached=int(sum(one["reached"] for one in test)), decision_points=int(deciding.sum()),
                    mean_abs_error=float(np.abs(points["estimate"] - points["true"])[deciding].mean()),
                    rank_correlation=rank("estimate", deciding), hand_score_rank_correlation=rank("hand", deciding),
                    with_final_state=dict(points=int(len(deciding)), mean_abs_error=float(np.abs(points["estimate"] - points["true"]).mean()),
                                          rank_correlation=rank("estimate", everything), hand_score_rank_correlation=rank("hand", everything)))

    # 3：搬运任务的第一次决策
    firsts = []
    for one in trajectories(cfg["first_decisions"]["loops"]):
        if one["controller"] != "model" or one["kind"] != "move":
            continue
        entry, moving = one["history"][0], one["config"]["transport"]["numbers"]
        told, numbers = told_states(entry), entry["numbers"]
        allowed = [c for c in range(len(numbers)) if not entry["blocked"][c] and not np.isnan(told[c]).any()]
        ahead = steps_to_go(one, told[allowed])
        own = np.array([2 if numbers[c] in moving else 1 for c in allowed])
        pick, pick_plus = numbers[allowed[int(ahead.argmin())]], numbers[allowed[int((ahead + own).argmin())]]
        firsts.append(dict(loop=one["loop"], task=one["name"], controller_picked=entry["candidate"], picked=pick, transport=pick in moving,
                           picked_plus_own_steps=pick_plus, transport_plus_own_steps=pick_plus in moving,
                           steps_to_go={str(numbers[c]): float(value) for c, value in zip(allowed, ahead)}))
    first_decisions = dict(tasks=len(firsts), transport=int(sum(one["transport"] for one in firsts)),
                           plus_own_steps=int(sum(one["transport_plus_own_steps"] for one in firsts)), each=firsts)

    # 4：强拉长的步
    stretch, rows = cfg["stretch"], []
    for one in trajectories(stretch["loops"]):
        if one["controller"] != "model" or one["kind"] != "move":
            continue
        goal, circle = one["goal"], one["tolerance"]["tolerance_um"]
        away = np.hypot(one["states"][:, 0] - goal["along_um"], one["states"][:, 1] - goal["across_um"])
        for k, entry in enumerate(one["history"][:len(one["states"]) - 1]):   # 做完以后量得到状态的那些动作
            if entry["candidate"] not in stretch["strong"] or away[k] > circle:
                continue
            weak = told_states(entry)[entry["numbers"].index(stretch["weak"])]
            strong_left, weak_left = float(steps_to_go(one, one["states"][k + 1])[0]), float(steps_to_go(one, weak)[0])
            rows.append(dict(loop=one["loop"], task=one["name"], step=entry["step"], distance_before_um=float(away[k]), distance_after_um=float(away[k + 1]),
                             pushed_out=bool(away[k + 1] > circle), strong_steps_to_go=strong_left, weak_steps_to_go=weak_left,
                             prefers="weak" if weak_left < strong_left else "strong" if strong_left < weak_left else "neither"))
    out = [one for one in rows if one["pushed_out"]]
    stay = [one for one in rows if not one["pushed_out"]]
    stretch_steps = dict(steps=len(rows), pushed_out=len(out), pushed_out_preferring_weak=sum(one["prefers"] == "weak" for one in out),
                         not_pushed_out=len(stay), not_pushed_out_preferring_strong=sum(one["prefers"] == "strong" for one in stay),
                         by_loop={loop: dict(pushed_out=sum(one["loop"] == loop for one in out),
                                             pushed_out_preferring_weak=sum(one["loop"] == loop and one["prefers"] == "weak" for one in out),
                                             not_pushed_out=sum(one["loop"] == loop for one in stay),
                                             not_pushed_out_preferring_strong=sum(one["loop"] == loop and one["prefers"] == "strong" for one in stay))
                                  for loop in stretch["loops"]}, each=rows)

    read = cfg["read"]                                            # 事先定的读法：两条都够才考虑下一轮放进闭环试
    reading = dict(first_decisions_transport=first_decisions["transport"], first_decisions_transport_min=read["first_decisions_transport_min"],
                   rank_correlation=accuracy["rank_correlation"], rank_correlation_min=read["rank_correlation_min"],
                   both_met=bool(first_decisions["transport"] >= read["first_decisions_transport_min"] and accuracy["rank_correlation"] >= read["rank_correlation_min"]))
    record = dict(config=cfg, features=FEATURES, reading=reading,
                  training=dict(trajectories=len(learn), starts=sorted({one["seed"] for one in learn}), samples=int(len(y)), states=int(sum(len(one["states"]) for one in learn)),
                                by_controller={name: sum(one["controller"] == name for one in learn) for name in sorted({one["controller"] for one in learn})},
                                largest_answer=float(y.max()), importance=dict(zip(FEATURES, model.feature_importances_.tolist()))),
                  test=dict(trajectories=len(test), starts=sorted({one["seed"] for one in test})),
                  four_numbers=dict(accuracy=accuracy, first_decisions=first_decisions, stretch_steps=stretch_steps),
                  points=dict(estimate=points["estimate"].tolist(), true=points["true"].tolist(), hand=points["hand"].tolist(), final=points["final"].tolist(),
                              task=points["task"].tolist(), tasks=[f"{one['loop']}/{one['name']}" for one in test]))
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    show = lambda part: {name: value for name, value in part.items() if name != "each"}
    print(json.dumps(dict(training=record["training"], accuracy=accuracy, first_decisions=show(first_decisions), stretch_steps=show(stretch_steps), reading=reading), indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
