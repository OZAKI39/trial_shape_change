"""大团上的最小闭环（2026-12-19，“改动清单（第二轮）：把模型和控制搬到 130 微米以上的大团”改动 4；README 第 49 节）。

分叉检验说明模型的排序基本可靠、幅度不可靠。闭环每一步都从相机看到的真实状态出发重新挑声阱，误差不会一步一步攒起来；再把“模型说的”
和“实际看到的”每步比一次，实时修正幅度。真机上也只能这样用模型。

用法（在本工程根目录；PYTHONPATH 里要有本工程、仿真器工程根目录、跟踪程序所在目录）：
    python -m worldmodel.planner.closed_loop tasks    CONFIG_JSON STATES_JSON OUT_DIR       列任务（仿真器的环境或带 PyTorch 的环境都行）
    python -m worldmodel.planner.closed_loop batch    SITE_JSON CONFIG_JSON OUT_DIR WORKERS  把没做完的任务做完，同时做 WORKERS 条
    python -m worldmodel.planner.closed_loop run      SITE_JSON CONFIG_JSON TASK_DIR         做一条任务（batch 调它）
    python -m worldmodel.planner.closed_loop simulate SITE_JSON TASK_DIR                     仿真器的环境：走一步，出下一步的候选
    python -m worldmodel.planner.closed_loop control  CONFIG_JSON TASK_DIR                   带 PyTorch 的环境：看结果，挑下一步
    python -m worldmodel.planner.closed_loop collect  CONFIG_JSON OUT_DIR                    汇总、判据（带 PyTorch 的环境）
CONFIG_JSON = configs/closed_loop.json（每个数的来历写在那里）；STATES_JSON = planner/fork_states.py targets 写的大团靶子的清单；
SITE_JSON 里另要有 python（simulator、torch 两个解释器的路径）：run 轮流用它们启动 simulate 和 control，两个环境之间只用文件交接。

一条任务 = 一个起点（大团靶子留着存档的那个文件夹）× 一个任务 × 一种控制器，写在 OUT_DIR/tasks/<名字>/：
    TASK.json        任务的说明：起点、目标、最多几步、用哪种控制器
    run/             仿真的运行文件夹（同读档分叉的一个分叉：从起点的存档分出来，每走完一步照 finish_run 收尾一次，存档留着）
    SAMPLES.npz      到此刻为止每一步的“主要的团 + 近邻”样本（generate.retake_run 的各列，一行一条）
    OFFER.npz、OFFER.json   下一步的候选：14 种声阱按团此刻的位置和长轴算出来的旋钮（强弱、先后、音调）
    steps/choice_XX.json    控制器为第 XX 步挑的候选（candidate = 候选号；null = 全关）
    HISTORY.json     每一步：挑了什么、模型说的变化、实际看到的变化、那时的幅度系数
    RESULT.json      这条任务怎么结束的（做完才有）
一步怎么走：simulate 把上一个选择写进存档里的动作表（designed.clean_hold，一步一段，对准那一刻画面里最大的团；全关 = 16 片全关的
    一步），仿真器从存档接着走一步，照分叉结尾的做法跟踪、取样本；再按团此刻的位置和长轴（样本里主要的团一步以后的朝向）出下一步
    14 个候选的旋钮（候选号的含义同分叉检验，planner/fork_states.py 的 candidates）。control 读样本：
    1. 上一步出没出事（planner/fork_test.py 的 step_flags，新定义：分裂、丢泡、散开）、团出没出画面：出了就结束，不成功；
       上一步没算完仿真的运行就结束了（团被甩到有壁那一段的尽头、粒子离了场）也结束，不成功（ended = simulation ended: …）；
    2. 更新幅度系数（见下）；主要的团进了目标范围就结束，成功；步数用完也结束，不成功；
    3. 挑下一步：手工规则，或者让模型（几个种子平均）对每个候选推一步，取代价最小的。
代价 = (位置差 ÷ cost.position_um)² + (长宽比之差 ÷ cost.ratio_ln)²；只管形状的任务没有位置那一项。“全关”不问模型，按不变算。有一个
    种子认为团会没了（答不出团）的候选不参加。
幅度系数（只有 model_gain 这种控制器用）：三个数，每条任务开始时都是 gain.start：线形声阱的形状变化一个、点形声阱的形状变化一个、位移
    一个。每走完一步，模型说的变化够大时（形状不小于 gain.shape_min_ln，位移不小于 gain.move_min_um）把对应的系数更新为
    (1 − gain.mix) × 原来的 + gain.mix ×（看到的 ÷ 模型说的），限制在 gain.min 到 gain.max 之间；位移的“看到的 ÷ 模型说的”取看到的位移
    在模型说的方向上的分量 ÷ 模型说的长度。打分时模型说的变化先乘上系数。
两个任务（数在配置的 tasks）：shape = 变到指定的形状（圆的起点 ln(长 ÷ 宽) 加 round_change_ln，长的起点加 long_change_ln；进到
    ± tolerance_ln 算成功，位置不要求）；move = 沿竖通道搬 along_um，到了以后长宽比和起点相差不超过 shape_tolerance_ln（位置进到
    ± tolerance_um 并且形状合格算成功）。
手工规则（配置的 hand）：形状离目标还差 strong_gap_ln 以上用三对的那一种（变长 longer[0]，变圆 rounder[0]），不到用弱的（longer[1]、
    rounder[1]）；过头了就是反方向的弱的。搬运：没到位时用对准点偏向目标的那一个搬运候选，到位以后照形状的规则把形状修回来。
汇总（collect；CLOSED_LOOP.json）：每条任务的结果；每种控制器成功几条、用了几步、结束时的位置差和形状差、出事和出画面的条数、结束时的
    幅度系数。判据（范围 = 按起点成对有放回地重抽 bootstraps 次的中间 95 %，随机数种子 0）：
    able     带幅度系数的模型成功的条数不少于手工规则：成功率之差（model_gain − hand）的范围不整个在 0 以下
    gain     幅度系数有用：结束时离目标的代价，带系数 − 不带系数，范围不整个在 0 以上（结束时团已经没了的任务，代价按全部任务里
             最大的那个算）
"""

import copy
import json
import os
import pickle
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[2]
AIMS = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, -1.0], [-1.0, 0.0]])    # 搬运的四个候选的对准方向（沿、横），同 planner/fork_test.py
SILENT = ("on", "strength", "timing_rad", "amplitude_Pa_eq", "stem_peak_Pa")   # 全关的一步里清零的几样旋钮


def tasks(config_json, states_json, out_dir):
    """列任务：清单里 cfg.tiers_um 那几档的每个起点 × 两个任务 × 每种控制器，各建一个文件夹、写 TASK.json；全部任务的名字写进
    OUT_DIR/TASKS.json。已经有的文件夹不动。"""
    cfg, listed = json.loads(Path(config_json).read_text()), json.loads(Path(states_json).read_text())
    out_dir, names = Path(out_dir), []
    for one in listed["states"]:
        if one["tier_um"] not in cfg["tiers_um"]:
            continue
        seen = json.loads((Path(one["run_folder"]) / "PREFIX.json").read_text())["state"]
        start = dict(ratio_ln=seen["ratio_ln"], along_um=seen["along_um"], across_um=seen["across_um"], diameter_um=seen["diameter_um"])
        shape, move = cfg["tasks"]["shape"], cfg["tasks"]["move"]
        goals = dict(shape=dict(ratio_ln=start["ratio_ln"] + (shape["long_change_ln"] if one["long"] else shape["round_change_ln"]), steps=shape["steps"]),
                     move=dict(ratio_ln=start["ratio_ln"], along_um=start["along_um"] + move["along_um"], across_um=start["across_um"], steps=move["steps"]))
        for kind, goal in goals.items():
            for controller in cfg["controllers"]:
                name = f"{kind}_{one['seed']}_{controller}"
                names.append(name)
                folder = out_dir / "tasks" / name
                if not (folder / "TASK.json").is_file():
                    (folder / "steps").mkdir(parents=True)
                    task = dict(name=name, kind=kind, controller=controller, seed=one["seed"], tier_um=one["tier_um"], long=one["long"],
                                run_folder=one["run_folder"], fork_step=one["step"], tone_Hz=listed["hold"]["tone_Hz"],
                                aim_offset_um=listed["config"]["hold"]["aim_offset_um"], start=start, goal=goal)
                    (folder / "TASK.json").write_text(json.dumps(task, indent=1) + "\n")
    (out_dir / "TASKS.json").write_text(json.dumps(names, indent=1) + "\n")
    print(len(names), "tasks")


def simulate(site_json, task_dir):
    """仿真器的环境：有新的选择就照它走一步（见本文件开头），然后写 SAMPLES.npz 和下一步的候选 OFFER.npz、OFFER.json。"""
    from ..datagen import chip, designed, generate, helmet
    from . import fork_states, pairs

    begin = time.perf_counter()
    task_dir, site = Path(task_dir), json.loads(Path(site_json).read_text())
    task = json.loads((task_dir / "TASK.json").read_text())
    source, folder = Path(task["run_folder"]), task_dir / "run"
    record = json.loads((source / "RUN.json").read_text())
    cfg, seed = record["config"], record["seed"]
    choices = sorted((task_dir / "steps").glob("choice_*.json"))
    step = task["fork_step"] + len(choices)                       # 下一步的步号；有选择时先把第 step − 1 步走完
    cavity, discs = generate.apparatus(site, cfg)
    stem = chip.walled_stem(cavity)
    start = dict(np.load(source / "start.npz"))
    run = source
    if choices:
        run = folder
        if (folder / generate.CHECKPOINT).is_file():
            with open(folder / generate.CHECKPOINT, "rb") as handle:
                saved = pickle.load(handle)
        else:                                                     # 第一步：从起点的存档分出来
            saved = generate.branch(source, folder)
        choice = json.loads(choices[-1].read_text())
        if choice["candidate"] is None:                           # 全关的一步
            designed.unaimed(saved["plan"], step - 1)
            for name in SILENT:
                saved["knobs"][name][step - 1] = 0
        else:
            designed.clean_hold(saved["plan"], step - 1, 1, tone_Hz=task["tone_Hz"], **choice["trap"])
        generate.write_whole(folder / generate.CHECKPOINT, lambda handle: pickle.dump(saved, handle))
        made = generate.finish_run(site, cfg, cavity, discs, folder, seed, record["view_centre_y_m"], start, record["start"], saved["knobs"], begin,
                                   saved["plan"], until=step, keep=True)
        run_ended = made["simulation"]["ended"] if made["steps_done"] < step else None    # 这一步没算完运行就结束了（粒子走到尽头离了场等）
    how = json.loads((HERE / "configs" / "generator.json").read_text())["main_clump_samples"]
    rows = generate.retake_run((run, how))
    np.savez_compressed(task_dir / "SAMPLES.npz", **rows)
    if choices and run_ended is not None:                         # 没有下一步了：只告诉控制器这条运行是怎么结束的
        np.savez_compressed(task_dir / "OFFER.npz", tone_Hz=np.zeros(0))
        (task_dir / "OFFER.json").write_text(json.dumps(dict(step=step, offers=[], zero_pair=None, run_ended=run_ended), indent=1) + "\n")
        return

    # 下一步的候选：按团此刻的位置和长轴出 14 种声阱的旋钮
    with open(run / generate.CHECKPOINT, "rb") as handle:
        saved = pickle.load(handle)
    with np.load(run / generate.CHECKPOINT_FRAMES / f"step_{step - 1:02d}.npz") as frames:
        picture = frames["pictures"][-1]
    target = designed.pick_target(picture, saved["now_m"], record["view_centre_y_m"], cfg, 0.0) & saved["here"]
    last = np.flatnonzero((rows["step"] == step - 1) & (rows["clump"] == 0))
    offer = dict(step=step, offers=[], zero_pair=None)
    made = dict(strength=np.zeros((0, len(discs))), timing_rad=np.zeros((0, len(discs))), tone_Hz=np.zeros(0), duration_s=np.zeros(0))
    if target.any() and len(last) and rows["after_mask"][last[0], 0] and step < len(saved["plan"]["step_class"]):   # 动作表里还有位置
        bubbles = np.bincount(start["member_group"], minlength=len(start["radii_m"]))
        centre_m = np.average(saved["now_m"][target], axis=0, weights=bubbles[target])
        axes = pairs.pair_axes(discs)[1]
        angle = np.radians(float(rows["after"][last[0], 0, 5]))
        zero_pair = int(np.abs(axes @ np.array([np.sin(angle), np.cos(angle)])).argmin())
        sounds = {}

        def unit(tone_Hz):
            if tone_Hz not in sounds:
                sounds[tone_Hz] = helmet.unit_sound(discs, tone_Hz, stem, cfg["helmet"], site["field"], site["device"])
            return sounds[tone_Hz]

        offers = fork_states.candidates(zero_pair, len(axes), task["aim_offset_um"])
        knobs = []
        for trap in offers:
            table = copy.deepcopy(saved["plan"])
            designed.clean_hold(table, step, 1, tone_Hz=task["tone_Hz"], **trap)
            knobs.append(designed.command(table, step, centre_m, discs, stem, cfg, unit)[0])
        made = dict(strength=np.array([one["strength"] for one in knobs]), timing_rad=np.array([one["timing_rad"] for one in knobs]),
                    tone_Hz=np.array([one["tone_Hz"] for one in knobs]), duration_s=np.full(len(knobs), cfg["knobs"]["step_s"]))
        offer.update(offers=[{name: (int(value) if name.startswith("trap") else float(value)) for name, value in trap.items()} for trap in offers],
                     zero_pair=zero_pair)
    np.savez_compressed(task_dir / "OFFER.npz", **made)
    (task_dir / "OFFER.json").write_text(json.dumps(offer, indent=1) + "\n")


def ratio_of(numbers):
    """样本里一个团的 8 个数 → ln(长 ÷ 宽)。"""
    return float(np.log(numbers[3] / numbers[4]))


def gains_after(history, gain, used):
    """把走过的各步重放一遍，得到此刻的三个幅度系数 {line, point, move}（见本文件开头）。used 为假（不带幅度系数的控制器）时一直是
    gain.start。history：HISTORY.json 的各项，只用已经有结果（seen）、挑的不是全关的那几步。"""
    now = dict(line=gain["start"], point=gain["start"], move=gain["start"])
    for one in history if used else []:
        if "seen" not in one or one["candidate"] is None:
            continue
        said, seen = one["said"], one["seen"]
        if abs(said["shape_ln"]) >= gain["shape_min_ln"]:
            now[one["trap_family"]] = float(np.clip((1 - gain["mix"]) * now[one["trap_family"]] + gain["mix"] * seen["shape_ln"] / said["shape_ln"],
                                                    gain["min"], gain["max"]))
        length = float(np.hypot(*said["move_um"]))
        if length >= gain["move_min_um"]:
            along = float(np.dot(seen["move_um"], said["move_um"])) / length**2
            now["move"] = float(np.clip((1 - gain["mix"]) * now["move"] + gain["mix"] * along, gain["min"], gain["max"]))
    return now


def cost_of(ratio_ln, place_um, goal, cost):
    """离目标的代价（见本文件开头）：goal 里有位置时带位置那一项。"""
    total = ((ratio_ln - goal["ratio_ln"]) / cost["ratio_ln"]) ** 2
    if "along_um" in goal:
        total += (np.hypot(place_um[0] - goal["along_um"], place_um[1] - goal["across_um"]) / cost["position_um"]) ** 2
    return float(total)


def predicted(cfg, rows, last, made, now):
    """模型对每个候选推一步（几个种子平均）：返回（每个候选的形状变化 Δln(长 ÷ 宽)（候选）, 位移（候选 × 2：沿、横，微米）,
    每个种子都答得出团的候选（真假））。rows：SAMPLES.npz；last：上一步的那条样本的行号；made：OFFER.npz；now：主要的团此刻的 8 个数。"""
    import torch

    from ..model import clumps, data
    from ..model.net import answered
    from ..model.shape_net import load_model

    count = len(made["tone_Hz"])
    shape, move, good = [], [], np.ones(count, bool)
    for model_dir in cfg["model_dirs"]:
        model, model_cfg, tones_Hz = load_model(HERE / model_dir)
        torch.set_num_threads(model_cfg["training"]["threads"])
        tones_Hz = np.asarray(tones_Hz, float)
        before = np.zeros((count, rows["before"].shape[1], 8), np.float32)
        before[:, 0] = now
        mask = np.zeros(before.shape[:2], bool)
        mask[:, 0] = True
        gone = np.zeros((count, rows["before"].shape[1], 2), np.float32)
        gone[:, 0] = now[:2] - rows["before"][last, 0, :2]            # 上一步挪了多少
        repeat = lambda values: np.repeat(np.asarray(values)[None], count, axis=0)
        x = dict(
            before_inside=clumps.to_inside(torch.as_tensor(before)), before_move=torch.as_tensor(gone), before_has_move=torch.as_tensor(mask),
            before_mask=torch.as_tensor(mask), tone=torch.as_tensor(data.tone_index(made["tone_Hz"], tones_Hz)),
            knobs=torch.as_tensor(data.knob_numbers(made["tone_Hz"], made["duration_s"], made["strength"], made["timing_rad"], model_cfg)),
            last_tone=torch.as_tensor(data.tone_index(repeat(rows["tone_Hz"][last]), tones_Hz)),
            last_knobs=torch.as_tensor(data.knob_numbers(repeat(rows["tone_Hz"][last]), repeat(rows["duration_s"][last]), repeat(rows["strength"][last]),
                                                         repeat(rows["timing_rad"][last]), model_cfg)),
            has_history=torch.ones(count, dtype=torch.bool), wall=torch.full((count,), float(rows["wall_strength"][last])),
            held_steps=torch.zeros(count))
        with torch.no_grad():
            out = model(x)
        present, _ = answered(out)
        best = out["inside"][..., 2].masked_fill(~present, -torch.inf).argmax(dim=1)
        said = out["inside"][torch.arange(count), best].numpy()
        good &= present.any(1).numpy()
        shape.append(said[:, 3] - said[:, 4] - ratio_of(now))
        move.append(said[:, :2] - now[:2])
    return np.mean(shape, axis=0), np.mean(move, axis=0), good


def by_hand(cfg, task, ratio_ln, place_um):
    """手工规则挑的候选号（见本文件开头）。"""
    hand, goal = cfg["hand"], task["goal"]

    def shape_rule():
        gap = goal["ratio_ln"] - ratio_ln
        weak = abs(gap) < hand["strong_gap_ln"]
        return (hand["longer"] if gap > 0 else hand["rounder"])[int(weak)]

    if task["kind"] == "shape":
        return shape_rule()
    away = np.array([goal["along_um"] - place_um[0], goal["across_um"] - place_um[1]])
    if np.hypot(*away) > cfg["tasks"]["move"]["tolerance_um"]:
        return cfg["candidates"]["move"][int((AIMS @ away).argmax())]
    return shape_rule()


def control(config_json, task_dir):
    """带 PyTorch 的环境：读样本，看上一步的结果，结束这条任务（写 RESULT.json）或者挑下一步（写 steps/choice_XX.json）。"""
    from .fork_test import step_flags

    cfg, task_dir = json.loads(Path(config_json).read_text()), Path(task_dir)
    task, offer = json.loads((task_dir / "TASK.json").read_text()), json.loads((task_dir / "OFFER.json").read_text())
    rows, made = dict(np.load(task_dir / "SAMPLES.npz")), dict(np.load(task_dir / "OFFER.npz"))
    history = json.loads((task_dir / "HISTORY.json").read_text()) if (task_dir / "HISTORY.json").is_file() else []
    step, goal, kinds = offer["step"], task["goal"], cfg["tasks"][task["kind"]]
    if history and history[-1]["step"] == step:                   # 上一次在这一步挑完还没写下选择就断了：重挑
        history.pop()
    if offer.get("run_ended"):                                    # 上一步没算完仿真的运行就结束了（团被甩到有壁那一段的尽头、粒子离了场等）
        result = dict(name=task["name"], kind=task["kind"], controller=task["controller"], seed=task["seed"], tier_um=task["tier_um"], long=task["long"],
                      success=False, ended="simulation ended: " + offer["run_ended"], steps=len(history), state=None, goal=goal,
                      gains=gains_after(history, cfg["gain"], task["controller"] == "model_gain"), cost=None, history=history)
        (task_dir / "RESULT.json").write_text(json.dumps(result, indent=1) + "\n")
        return
    last = int(np.flatnonzero((rows["step"] == step - 1) & (rows["clump"] == 0))[0])   # 上一步的声阱对着的团（那一步开始时画面里最大的）
    if not history:                                               # 还没走过一步：取此刻画面里最大的团（下一步的声阱对着的就是它；
        mine = np.flatnonzero(rows["step"] == step - 1)           # 画面里有碎块时，它不一定是上一步开始时最大的那个团变来的）
        last = int(mine[np.where(rows["after_mask"][mine, 0], rows["after"][mine, 0, 2], 0.0).argmax()])
    flags = {name: bool(values[last]) for name, values in step_flags(rows, cfg["unseen_max"]).items()}
    now = rows["after"][last, 0]
    ended = None
    if history:                                                   # 上一步的结果
        event = [name for name in ("split", "bubbles", "scattered") if flags[name]]
        if event:
            ended = "event: " + ", ".join(event)
        elif flags["out"]:
            ended = "out of view"
        if flags["still_there"]:
            history[-1]["seen"] = dict(shape_ln=ratio_of(now) - ratio_of(rows["before"][last, 0]),
                                       move_um=(now[:2] - rows["before"][last, 0, :2]).tolist(), area_ratio=float(now[2] / rows["before"][last, 0, 2]))
    state = dict(ratio_ln=ratio_of(now), along_um=float(now[0]), across_um=float(now[1]), area_um2=float(now[2])) if flags["still_there"] else None
    place = None if state is None else (state["along_um"], state["across_um"])
    gains = gains_after(history, cfg["gain"], task["controller"] == "model_gain")
    reached = False
    if ended is None:
        apart = dict(ratio_ln=state["ratio_ln"] - goal["ratio_ln"])
        if task["kind"] == "shape":
            reached = abs(apart["ratio_ln"]) <= kinds["tolerance_ln"]
        else:
            apart["position_um"] = float(np.hypot(place[0] - goal["along_um"], place[1] - goal["across_um"]))
            reached = apart["position_um"] <= kinds["tolerance_um"] and abs(apart["ratio_ln"]) <= kinds["shape_tolerance_ln"]
        if reached:
            ended = "reached"
        elif len(history) >= goal["steps"]:
            ended = "steps used up"
        elif not offer["offers"]:
            ended = "no cluster to aim at"
    if ended is not None:
        result = dict(name=task["name"], kind=task["kind"], controller=task["controller"], seed=task["seed"], tier_um=task["tier_um"], long=task["long"],
                      success=reached, ended=ended, steps=len(history), state=state, goal=goal, gains=gains,
                      cost=None if state is None else cost_of(state["ratio_ln"], place, goal, cfg["cost"]), history=history)
        (task_dir / "HISTORY.json").write_text(json.dumps(history, indent=1) + "\n")
        (task_dir / "RESULT.json").write_text(json.dumps(result, indent=1) + "\n")
        return
    family = lambda candidate: "line" if candidate in cfg["candidates"]["line"] else "point"
    entry = dict(step=step, state=state, gains=gains)
    if task["controller"] == "hand":
        candidate = by_hand(cfg, task, state["ratio_ln"], place)
    else:
        shape, move, good = predicted(cfg, rows, last, made, now)
        scaled = [gains[family(c)] * shape[c] for c in range(len(shape))]
        costs = [cost_of(state["ratio_ln"] + scaled[c], (place[0] + gains["move"] * move[c, 0], place[1] + gains["move"] * move[c, 1]), goal, cfg["cost"])
                 if good[c] else None for c in range(len(shape))]
        stay = cost_of(state["ratio_ln"], place, goal, cfg["cost"])
        best = min((c for c in range(len(shape)) if good[c]), key=lambda c: costs[c], default=None)
        candidate = best if best is not None and costs[best] < stay else None
        entry.update(model_shape_ln=shape.tolist(), model_move_um=move.tolist(), answered=good.tolist(), costs=costs, cost_of_staying=stay)
        if candidate is not None:
            entry["said"] = dict(shape_ln=float(shape[candidate]), move_um=move[candidate].tolist())
    entry.update(candidate=candidate, trap_family=None if candidate is None else family(candidate))
    history.append(entry)
    (task_dir / "HISTORY.json").write_text(json.dumps(history, indent=1) + "\n")
    choice = dict(step=step, candidate=candidate, trap=None if candidate is None else offer["offers"][candidate])
    (task_dir / "steps" / f"choice_{step:02d}.json").write_text(json.dumps(choice, indent=1) + "\n")


def run(site_json, config_json, task_dir):
    """做一条任务：轮流启动 simulate（仿真器的解释器）和 control（带 PyTorch 的解释器），到写出 RESULT.json 为止。被打断以后再跑一遍
    就从断的地方接着做（走到哪一步看文件夹里的文件）。子进程出错时报错停下。"""
    task_dir, python = Path(task_dir), json.loads(Path(site_json).read_text())["python"]
    task = json.loads((task_dir / "TASK.json").read_text())
    env = dict(os.environ, PYTHONFAULTHANDLER="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
    with open(task_dir / "log.txt", "ab") as log:
        while not (task_dir / "RESULT.json").is_file():
            chosen = len(list((task_dir / "steps").glob("choice_*.json")))
            offered = json.loads((task_dir / "OFFER.json").read_text())["step"] if (task_dir / "OFFER.json").is_file() else -1
            if offered < task["fork_step"] + chosen:              # 最新的选择还没走，或者还没有第一份候选
                words = [python["simulator"], "-B", "-m", "worldmodel.planner.closed_loop", "simulate", site_json, str(task_dir)]
            else:
                words = [python["torch"], "-B", "-m", "worldmodel.planner.closed_loop", "control", config_json, str(task_dir)]
            subprocess.run(words, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
    return task["name"]


def batch(site_json, config_json, out_dir, workers):
    """把 OUT_DIR/TASKS.json 里没做完的任务做完，同时做 workers 条；每条做完打印一行。"""
    out_dir = Path(out_dir)
    names = [name for name in json.loads((out_dir / "TASKS.json").read_text()) if not (out_dir / "tasks" / name / "RESULT.json").is_file()]
    print(len(names), "tasks to do,", workers, "at a time", flush=True)
    begin = time.perf_counter()

    def one(name):
        try:
            run(site_json, config_json, out_dir / "tasks" / name)
            made = json.loads((out_dir / "tasks" / name / "RESULT.json").read_text())
            return f"{name}: {'success' if made['success'] else 'not reached'} ({made['ended']}), {made['steps']} steps"
        except subprocess.CalledProcessError as error:
            return f"{name}: ERROR, exit code {error.returncode}, see its log.txt"

    with ThreadPoolExecutor(int(workers)) as pool:
        for count, words in enumerate(pool.map(one, names), start=1):
            print(f"{count}/{len(names)} {words}; {time.perf_counter() - begin:.0f} s", flush=True)


def collect(config_json, out_dir):
    """汇总全部做完的任务、算两条判据（见本文件开头），写 OUT_DIR/CLOSED_LOOP.json。"""
    from ..model import check

    cfg, out_dir = json.loads(Path(config_json).read_text()), Path(out_dir)
    names = json.loads((out_dir / "TASKS.json").read_text())
    results = [json.loads((out_dir / "tasks" / name / "RESULT.json").read_text()) for name in names if (out_dir / "tasks" / name / "RESULT.json").is_file()]
    slim = [{key: value for key, value in one.items() if key != "history"} for one in results]
    table = {(one["kind"], one["seed"], one["controller"]): one for one in results}
    pairs = sorted({(kind, seed) for kind, seed, _ in table})       # 一个起点上的一个任务
    seeds = np.array([seed for _, seed in pairs])
    worst = max((one["cost"] for one in results if one["cost"] is not None), default=0.0)
    value = lambda key, controller, name: np.array([float(table[(kind, seed, controller)][name] if table[(kind, seed, controller)][name] is not None else worst)
                                                    for kind, seed in pairs])
    by_controller = {}
    for controller in cfg["controllers"]:
        mine = [one for one in results if one["controller"] == controller]
        by_kind = {}
        for kind in ("shape", "move"):
            some = [one for one in mine if one["kind"] == kind]
            done = [one for one in some if one["state"] is not None]
            by_kind[kind] = dict(
                tasks=len(some), successes=sum(one["success"] for one in some), steps_of_successes=[one["steps"] for one in some if one["success"]],
                events=sum(one["ended"].startswith("event") for one in some), out_of_view=sum(one["ended"] == "out of view" for one in some),
                simulation_ended=sum(one["ended"].startswith("simulation ended") for one in some),
                steps_used_up=sum(one["ended"] == "steps used up" for one in some),
                end_ratio_error_ln_median=float(np.median([abs(one["state"]["ratio_ln"] - one["goal"]["ratio_ln"]) for one in done])) if done else None,
                end_position_error_um_median=float(np.median([np.hypot(one["state"]["along_um"] - one["goal"]["along_um"],
                                                                        one["state"]["across_um"] - one["goal"]["across_um"]) for one in done]))
                if done and kind == "move" else None,
                gains_at_the_end={name: [one["gains"][name] for one in some] for name in ("line", "point", "move")})
        by_controller[controller] = by_kind

    def statistic(times):
        mean = lambda values: float(np.average(values, weights=times))
        success = {controller: mean(value(None, controller, "success")) for controller in cfg["controllers"]}
        cost = {controller: mean(value(None, controller, "cost")) for controller in cfg["controllers"]}
        return {**{f"success.{name}": number for name, number in success.items()}, **{f"cost.{name}": number for name, number in cost.items()},
                "success.model_gain_minus_hand": success["model_gain"] - success["hand"], "cost.model_gain_minus_model": cost["model_gain"] - cost["model"],
                "success.model_minus_hand": success["model"] - success["hand"]}

    complete = all((kind, seed, controller) in table for kind, seed in pairs for controller in cfg["controllers"])
    record = dict(config=cfg, tasks=len(names), finished=len(results), by_controller=by_controller, results=slim)
    if complete and pairs:
        made = check.resample(statistic, seeds, np.random.default_rng(0), cfg["bootstraps"])
        record.update(compared=made, cost_when_the_cluster_is_gone=worst, criteria=dict(
            able=dict(model_gain_minus_hand=made["success.model_gain_minus_hand"], passed=bool(made["success.model_gain_minus_hand"]["high"] >= 0)),
            gain=dict(model_gain_minus_model=made["cost.model_gain_minus_model"], passed=bool(made["cost.model_gain_minus_model"]["low"] <= 0))))
    (out_dir / "CLOSED_LOOP.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({key: value for key, value in record.items() if key not in ("config", "results")}, indent=1))


if __name__ == "__main__":
    dict(tasks=tasks, simulate=simulate, control=control, run=run, batch=batch, collect=collect)[sys.argv[1]](*sys.argv[2:])
