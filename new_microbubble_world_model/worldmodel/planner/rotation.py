"""量每一步里团转了多少（“改动清单（第三轮）：找一种不带漩涡的办法搬动大团”改动 1；README 第 50 节）。不算仿真，只读已经存下的粒子位置。

点形声阱是两条垂直的线形声阱错开四分之一拍合成的，声音的节拍绕着中心依次推进，多出一股推着团绕中心转的力；单独一条线形声阱没有。
这里把“转了多少”从粒子位置里量出来，变成每个分叉、每一步都有的一个数，再和声场的漩涡数（model/field.py 的 swirl）对照。

用法（在本工程根目录，用带 PyTorch 的环境；PYTHONPATH 同画图的程序）：
    python -m worldmodel.planner.rotation measure CONFIG_JSON OUT_DIR
CONFIG_JSON = configs/rotation.json（读哪几批、界线、要核对的几个数，每个数的来历写在那里）。
写 OUT_DIR/ROTATION.npz（每一步一行，列见 measure）和 OUT_DIR/ROTATION.json（表、方向的对照、核对的数）。

一步里怎么量（step_numbers）：对象是这一步声阱对准的那个团的粒子（knobs.npz 的 target_particles；这一步从头到尾都在场的那些），每个
粒子按它代表的泡数加权。仿真器每 20.4 毫秒存一次粒子位置，一步 0.102 秒 = 5 个间隔。只看通道平面里的两个坐标（横、沿）。
    turn_deg         这一步的转角 = 5 个间隔的转角之和。一个间隔的转角（turned）：前后两张各自减去团心，求最贴合的整体转动
                     （二维最小二乘的刚体转动）。正 = 从横的正方向转向沿的正方向（从通道顶上往下看是逆时针）
    first_turn_deg   头一个间隔（20.4 毫秒）的转角。团被甩散以后整步的转角没有意义，所以另记这一个
    move_um          团心这一步挪了多少（横、沿，微米）
    spread_ratio     团的均方根半径（粒子到团心的距离，按泡数加权的 √平均平方）一步以后是开始时的几倍
另记这一步开始时团心那里声场的漩涡数 swirl（−1 到 1；单独一条线形声阱是 0，点形声阱是 ±1）。

声阱分五类（CLASSES；从动作表里这一步的种类、开几对、对准点偏没偏认出来）：线形一对、线形三对、点形两对、点形三对、对准点偏开的点形三对。
表（ROTATION.json 的 table；每类 × 每个大小组）：steps 几步、forks 几个分叉、starts 几个起点；turn_abs_median_deg 每步转角绝对值的
中位数；first_turn_abs_median_deg 头 20 毫秒的；same_direction_share 同一个起点上方向一致的比例（每个起点上这一类的各步，转向占多数的
那一边有几步，各起点加起来 ÷ 总步数；0.5 = 两边一样多，1 = 全朝一边）；flung_forks 被甩的分叉数（有一步团心挪动超过 flung_um）。
方向（direction）：每一类里声场漩涡数绝对值的中位数；点形的三类里，头 20 毫秒的转角乘上漩涡数的正负号（“顺着漩涡数的转向”，
正 = 团转的方向和声压的相位增加的方向相同）的中位数、它是正的步占几成，另有只看每个分叉头一步的同样两个数（opening_step_…；
团被甩散以后的步里转角没有意义），整个一类和每个大小组各一份（by_group）；
每一对喇叭当头一对时漩涡数的正负（by_trap_pair）。
每个分叉一行的几列（ROTATION.npz 里 fork_ 开头的；闭环的一条任务也算一个分叉）：这个分叉头一步的声阱是哪一类、头一步时团里的泡数、
头一步头 20 毫秒顺着漩涡数的转角、有没有被甩。flung_by_bubbles：点形两对、点形三对各自被甩的分叉里泡数最少的、没被甩的里泡数最多的。
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from ..datagen import designed
from ..model.field import LocalField

HERE = Path(__file__).resolve().parents[2]
CLASSES = ("line, one pair", "line, three pairs", "point, two pairs", "point, three pairs", "point, three pairs, aimed off-centre")
POINT_CLASSES = (2, 3, 4)


def turned(before, after, weights):
    """两张之间团整体转了多少度：before、after（粒子 × 2：横、沿）各自减去按 weights 加权的团心以后，使 Σ w |R(θ) x − y|² 最小的
    θ = atan2(Σ w (x × y), Σ w (x · y))。正 = 从横的正方向转向沿的正方向。"""
    a = before - np.average(before, axis=0, weights=weights)
    b = after - np.average(after, axis=0, weights=weights)
    return float(np.degrees(np.arctan2((weights * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])).sum(), (weights * (a * b).sum(1)).sum())))


def step_numbers(frames_m, weights):
    """一步里一个团的四个数（见本文件开头）。frames_m（张 × 粒子 × 2：横、沿，米）这一步开头那一张和后面的各张；weights（粒子）每个粒子
    代表几个泡。返回 dict：turn_deg、first_turn_deg、move_um（横、沿）、spread_ratio。"""
    turns = [turned(frames_m[k], frames_m[k + 1], weights) for k in range(len(frames_m) - 1)]
    centre = [np.average(frame, axis=0, weights=weights) for frame in (frames_m[0], frames_m[-1])]
    spread = [np.sqrt(np.average(((frame - middle) ** 2).sum(1), weights=weights)) for frame, middle in zip((frames_m[0], frames_m[-1]), centre)]
    return dict(turn_deg=float(np.sum(turns)), first_turn_deg=turns[0], move_um=(centre[1] - centre[0]) * 1e6, spread_ratio=float(spread[1] / spread[0]))


def trap_class(kind, fan, offset_um):
    """这一步的声阱是 CLASSES 里的第几类。kind：designed.KINDS 里的序号；fan：三对合成没有；offset_um：对准点离团心多远。"""
    if designed.KINDS[kind] != "point":
        return int(fan)
    return 2 if not fan else 3 + int(offset_um > 0)


def run_rows(folder, first):
    """一条运行里第 first 步起、声阱对准了团的每一步：[dict, ...]（step、hold_step = 从 first 数起第几步、声阱的几样、团的泡数和粒子数、
    step_numbers 的四个数，另有这一步的音调、每片的强弱和先后、团心的位置，算漩涡数用）。团里从头到尾在场的粒子不到 3 个的步不算。"""
    record = json.loads((folder / "RUN.json").read_text())
    cfg = record["config"]
    frames_per_step = round(cfg["knobs"]["step_s"] / cfg["simulation"]["fixed_step_s"]) // cfg["simulation"]["save_every_steps"]
    knobs, positions_m = np.load(folder / "knobs.npz"), np.load(folder / "trajectory.npz")["positions_m"]
    bubbles = np.bincount(np.load(folder / "start.npz")["member_group"], minlength=positions_m.shape[1])
    rows = []
    for step in range(first, record["steps_done"]):
        members = knobs["target_particles"][step]
        if knobs["step_class"][step] == designed.RANDOM or not members.any():
            continue
        frames_m = positions_m[step * frames_per_step:(step + 1) * frames_per_step + 1][:, members, :2].astype(float)
        here = ~np.isnan(frames_m).any(axis=(0, 2))               # 这一步从头到尾都在场的粒子
        if here.sum() < 3:
            continue
        weights = bubbles[members][here]
        rows.append(dict(
            step_numbers(frames_m[:, here], weights), step=step, hold_step=step - first, trap_kind=int(knobs["trap_kind"][step]),
            trap_fan=int(knobs["trap_fan"][step]), trap_pair=int(knobs["trap_pair"][step]), aim_offset_um=float(knobs["aim_offset_um"][step]),
            trap_level=float(knobs["trap_level"][step]), bubbles=int(weights.sum()), particles=int(here.sum()),
            bubbles_per_particle=int(cfg["start"]["bubbles_per_group"]), tone_Hz=float(knobs["tone_Hz"][step]),
            drive=knobs["strength"][step] * np.exp(1j * knobs["timing_rad"][step]), centre_m=knobs["target_centre_m"][step]))
    return rows


def size_labels(edges_um):
    """按直径分的各组的名字，从小到大（界线 edges_um）。"""
    return [f"< {edges_um[0]:g} µm"] + [f"{low:g}–{high:g} µm" for low, high in zip(edges_um, edges_um[1:])] + [f"≥ {edges_um[-1]:g} µm"]


def batch_runs(batch, edges_um):
    """一批里要量的运行：[(名字, 文件夹, 从第几步量起, 起点的编号, 候选号（没有 = −1）, 大小组的名字), ...]（见配置的 batches_use）。"""
    data_dir, runs = HERE / batch["data_dir"], []
    tier_group = lambda tier, per: f"{tier:g} µm tier, {per} per particle"
    grouping = lambda folder: json.loads((folder / "RUN.json").read_text())["config"]["start"]["bubbles_per_group"]
    if batch["kind"] == "forks":
        states = {one["seed"]: one for one in json.loads((HERE / batch["states_json"]).read_text())["states"]}
        if "diameters_npz" in batch:
            made = np.load(HERE / batch["diameters_npz"])
            labels = size_labels(edges_um)
            group = {int(seed): labels[int(np.searchsorted(edges_um, size, side="right"))] for seed, size in zip(made["seed"], made["start_diameter_um"])}
        for folder in sorted((data_dir / "runs").iterdir()):
            if not (folder / "RUN.json").is_file():
                continue
            fork = json.loads((folder / "RUN.json").read_text())["fork"]
            if states[fork["seed"]]["candidates"][fork["candidate"]] is None:      # “原样”的分叉：动作表没换
                continue
            name = group[fork["seed"]] if "diameters_npz" in batch else tier_group(states[fork["seed"]]["tier_um"], grouping(folder))
            runs.append((folder.name, folder, fork["step"], fork["seed"], fork["candidate"], name))
    elif batch["kind"] == "loop":
        for folder in sorted((data_dir / "tasks").iterdir()):
            task = json.loads((folder / "TASK.json").read_text())
            if (folder / "run" / "RUN.json").is_file():
                runs.append((folder.name, folder / "run", task["fork_step"], task["seed"], -1, tier_group(task["tier_um"], grouping(folder / "run"))))
    else:
        tiers = {one["seed"]: one["diameter_um"] for one in json.loads((HERE / batch["targets_json"]).read_text())["targets"]}
        for folder in sorted((data_dir / "prefix").iterdir()):
            if (folder / "PREFIX.json").is_file():
                seed = json.loads((folder / "PREFIX.json").read_text())["seed"]
                runs.append((folder.name, folder, 0, seed, -1, tier_group(tiers[seed], grouping(folder))))
    return runs


def measure(config_json, out_dir):
    cfg = json.loads(Path(config_json).read_text())
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, where = [], []                                          # 每一步一行；它是哪一批、哪条运行、哪个起点、候选号、大小组
    for number, batch in enumerate(cfg["batches"]):
        runs = batch_runs(batch, cfg["diameter_edges_um"])
        for name, folder, first, seed, candidate, group in runs:
            mine = run_rows(folder, first)
            rows += mine
            where += [(number, name, seed, candidate, group)] * len(mine)
        print(batch["name"], len(runs), "runs", flush=True)
    column = lambda name: np.array([row[name] for row in rows])
    field = LocalField(json.loads((HERE / cfg["local_field_from"]).read_text())["features"]["local_field"])
    centre_m = column("centre_m")
    swirl = field.swirl(torch.as_tensor(column("tone_Hz")), torch.as_tensor(column("drive")),
                        torch.as_tensor(centre_m[:, [1, 0]] * 1e6)).numpy()
    kinds = np.array([trap_class(row["trap_kind"], row["trap_fan"], row["aim_offset_um"]) for row in rows])
    batch_of, run, seed, candidate, group = (np.array(values) for values in zip(*where))
    made = dict(batch=batch_of, run=run, start_seed=seed, candidate=candidate, group=group, trap_class=kinds, swirl=swirl,
                **{name: column(name) for name in ("step", "hold_step", "trap_kind", "trap_fan", "trap_pair", "aim_offset_um", "trap_level", "bubbles",
                                                   "particles", "bubbles_per_particle", "turn_deg", "first_turn_deg", "move_um", "spread_ratio")})

    moved = np.hypot(*made["move_um"].T)
    starts = np.array([batch["kind"] == "starts" for batch in cfg["batches"]])[batch_of]
    by_size = size_labels(cfg["diameter_edges_um"])
    groups = [name for name in by_size if name in group[~starts]] + sorted(set(group[~starts]) - set(by_size))   # 大小组，从小到大；大团靶子的档在后
    in_sense = made["first_turn_deg"] * np.sign(swirl)            # 头 20 毫秒顺着漩涡数的转角
    fork = np.char.add(np.char.add(batch_of.astype(str), "/"), run)
    firsts = np.flatnonzero((made["hold_step"] == 0) & ~starts)   # 每个分叉的头一步
    flung = np.array([(moved[fork == fork[row]] > cfg["flung_um"]).any() for row in firsts])
    np.savez_compressed(out_dir / "ROTATION.npz", **made, batches=np.array([batch["name"] for batch in cfg["batches"]]), classes=np.array(CLASSES),
                        fork_name=fork[firsts], fork_class=kinds[firsts], fork_group=group[firsts], fork_bubbles=made["bubbles"][firsts],
                        fork_bubbles_per_particle=made["bubbles_per_particle"][firsts], fork_first_turn_in_swirl_sense_deg=in_sense[firsts],
                        fork_flung=flung)
    table = {}
    for kind, label in enumerate(CLASSES):
        table[label] = {}
        for name in groups:
            rows_here = np.flatnonzero((kinds == kind) & (group == name) & ~starts)
            if not len(rows_here):
                continue
            turn, origin = made["turn_deg"][rows_here], seed[rows_here]
            majority = sum(max((turn[origin == one] > 0).sum(), (turn[origin == one] < 0).sum()) for one in np.unique(origin))
            table[label][name] = dict(
                steps=len(rows_here), forks=len(np.unique(fork[rows_here])), starts=len(np.unique(origin)),
                turn_abs_median_deg=float(np.median(np.abs(made["turn_deg"][rows_here]))),
                first_turn_abs_median_deg=float(np.median(np.abs(made["first_turn_deg"][rows_here]))),
                same_direction_share=float(majority / len(rows_here)), move_median_um=float(np.median(moved[rows_here])),
                flung_forks=len(np.unique(fork[rows_here][moved[rows_here] > cfg["flung_um"]])))
    direction = {}
    for kind, label in enumerate(CLASSES):
        rows_here = (kinds == kind) & ~starts
        direction[label] = dict(steps=int(rows_here.sum()), swirl_abs_median=float(np.median(np.abs(swirl[rows_here]))))
        if kind in POINT_CLASSES:
            opening = made["hold_step"] == 0                       # 每个分叉的头一步（团被甩散以前）
            sense = lambda rows: dict(steps=int(rows.sum()), first_turn_in_swirl_sense_median_deg=float(np.median(in_sense[rows])),
                                      in_swirl_sense_share=float((in_sense[rows] > 0).mean()), bubbles_median=float(np.median(made["bubbles"][rows])),
                                      forks=int((rows & opening).sum()),
                                      opening_step_in_swirl_sense_median_deg=float(np.median(in_sense[rows & opening])),
                                      opening_step_in_swirl_sense_share=float((in_sense[rows & opening] > 0).mean()))
            direction[label].update(sense(rows_here), by_group={name: sense(rows_here & (group == name)) for name in groups
                                                                if (rows_here & (group == name)).any()})
    point = np.isin(kinds, POINT_CLASSES) & ~starts
    direction["by_trap_pair"] = {str(pair): dict(steps=int((point & (made["trap_pair"] == pair)).sum()),
                                                 swirl_mean=float(swirl[point & (made["trap_pair"] == pair)].mean()))
                                 for pair in np.unique(made["trap_pair"][point])}
    flung_by_bubbles = {}
    for kind in (2, 3):
        mine = kinds[firsts] == kind
        count, thrown = made["bubbles"][firsts][mine], flung[mine]
        flung_by_bubbles[CLASSES[kind]] = dict(forks=int(mine.sum()), flung=int(thrown.sum()), fewest_bubbles_flung=int(count[thrown].min()),
                                               most_bubbles_not_flung=int(count[~thrown].max()),
                                               fewest_bubbles_turning_in_swirl_sense=int(count[in_sense[firsts][mine] > 0].min()),
                                               most_bubbles_turning_against=int(count[in_sense[firsts][mine] < 0].max()))
    checks = []
    names = [batch["name"] for batch in cfg["batches"]]
    for one in cfg["checks"]:
        rows_here = np.flatnonzero((batch_of == names.index(one["batch"])) & (run == one["run"]) & np.isin(made["step"], one["steps"]))
        checks.append(dict(one, measured=dict(
            steps=made["step"][rows_here].tolist(), turn_deg=made["turn_deg"][rows_here].tolist(), turn_sum_deg=float(made["turn_deg"][rows_here].sum()),
            first_turn_deg=made["first_turn_deg"][rows_here].tolist(), moved_um=moved[rows_here].tolist(),
            moved_over_these_steps_um=float(np.hypot(*made["move_um"][rows_here].sum(0))), spread_ratio=made["spread_ratio"][rows_here].tolist(),
            bubbles=made["bubbles"][rows_here].tolist(), swirl=swirl[rows_here].tolist())))
    record = dict(what="每一步里团转了多少（planner/rotation.py 写的；README 第 50 节）", config=cfg, steps=len(rows), classes=list(CLASSES), groups=groups,
                  table=table, direction=direction, flung_by_bubbles=flung_by_bubbles, checks=checks)
    (out_dir / "ROTATION.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(dict(steps=len(rows), table=table, direction=direction, flung_by_bubbles=flung_by_bubbles), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    dict(measure=measure)[sys.argv[1]](*sys.argv[2:])
