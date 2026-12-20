"""不带漩涡的搬运声阱：每个分叉量了什么、哪种做法“能用”、哪种胜出（“改动清单（第三轮）：找一种不带漩涡的办法搬动大团”改动 2；README 第 50 节）。

上一轮能搬运的候选只有对准点偏开的点形三对，它在 130 微米以上的团上每个分叉都把团甩出去；线形声阱在同样的团上不转、不甩。
这里看几种用线形声阱搬运的做法（configs/transport_forks.json 的 protocols）在大团靶子的起点上各走几步的结果。

用法（在本工程根目录，用带 PyTorch 的环境；PYTHONPATH 同画图的程序）：
    python -m worldmodel.planner.transport score MOVES_JSON STATES_JSON DATA_DIR OUT_DIR [MODEL_DIR ...]
    python -m worldmodel.planner.transport first_step OUT_JSON DATA_DIR NAME=MODEL_DIR,MODEL_DIR,…[@SHAPE_NET_CONFIG] [NAME=…]
        几组模型在一批分叉的第 1 步上并排比（README 第 51 节）：见最后一段
MOVES_JSON = configs/transport_forks.json（判据的数在它的 criteria）；STATES_JSON = planner/fork_states.py moves 写的清单；DATA_DIR = 分叉的
那一批（generate forks 算的 runs/，和 collect、retake 写的 dataset_main_clump.npz）。写 OUT_DIR/TRANSPORT.json（每种做法的数、判据、
胜出的做法）和 OUT_DIR/TRANSPORT.npz（每个起点 × 每种做法 × 每一步的数，画图用）。给了 MODEL_DIR（一个种子一个文件夹）时另算
“模型说的第 1 步位移和真实的比”（model_first_step）。

每个分叉的每一步（一步对准的团 = 那一步开始时画面里最大的团，样本里 clump = 0 的那一条）：
    event_split、event_bubbles、event_scattered   这一步出没出事（planner/fork_test.py 的 step_flags，2026-12-19 起的定义）
    out              这一步以后团出了画面（不算出事）
    place_um         这一步开始时相机看到的团心（沿、横，微米）；最后另有一项 = 最后一步以后的
    ratio_ln、area_um2   同样各时刻的 ln(长 ÷ 宽)、面积
    turn_deg、first_turn_deg、moved_um、spread_ratio、swirl   从粒子位置量的这一步的转角、头 20.4 毫秒的转角、团心挪了多少（长度）、
                     均方根半径之比，和声场的漩涡数（planner/rotation.py）
每个分叉：steps_done 走完了几步；event 有没有哪一步出事；flung 被甩（有一步粒子的团心挪动超过 criteria.flung_um）；smooth 平稳 = 走满
    hold.steps 步、没出事、没出画面、没被甩；net_along_um、sideways_um 沿搬运方向（沿竖通道的正方向）的净位移和横向偏移（最后一步以后的
    团心 − 分叉那一刻的，走满的才有）；path_um 各步团心挪动的长度加起来；change_ln、area_ratio 整段 ln(长 ÷ 宽) 的变化和面积之比。
每种做法（protocols）：4 个起点上述各数，中位数，和判据（见配置的 criteria.use）：smooth_all、moved_enough、not_sideways → usable；
    B0（指令是 0 的那一种）另算 holds_still。胜出的做法 winner：usable 的里面每步净位移最大的；和它相差不到 close_share 的取形状变化小的。
model_first_step（给了模型才有）：每种做法在每个起点的第 1 步，模型（几个种子平均）答的位移和真实位移的夹角余弦、长度之比；每种做法各取
    中位数。清单定的规则：胜出的做法余弦的中位数不低于 0.8、长度之比的中位数在 0.5 到 2 之间，闭环里就照常用模型给它打分。

first_step（2026-12-20，README 第 51 节）：DATA_DIR 里每个分叉的第 1 步（分叉那一步、clump = 0 的那条样本，一步以后团还在的），每组模型
    （NAME；几个种子平均）答的位移和真实的位移比。@SHAPE_NET_CONFIG 给了时，这组模型训练时见过的分叉（配置的 data.fork_training 点到的
    起点和候选）不拿来比；只在每一组都没见过的分叉上比，各组用的是同一批分叉。按声阱的类别（CLASSES）各报：forks 几个分叉，
    true_um、said_um 真实的、模型说的位移长度的中位数，cosine 夹角余弦的中位数，length_ratio 长度之比（说的 ÷ 真实的）的中位数；
    另把真实位移超过 FLUNG_UM 的分叉（被甩的）单列：flung_forks、flung_said_um（模型说的长度的中位数）、
    flung_said_at_least_half（模型说的长度不少于 FLUNG_UM 的一半的占几成）。
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from ..datagen.generate import FORK_STRIDE
from ..model import data
from ..model.field import LocalField
from ..model.net import answered
from ..model.shape_net import load_model
from . import rotation
from .fork_test import step_flags

HERE = Path(__file__).resolve().parents[2]
EVENTS = ("split", "bubbles", "scattered")
COSINE_MIN, LENGTH_RATIO = 0.8, (0.5, 2.0)                    # 清单定的：模型的位移照常用的条件
FLUNG_UM = 100.0                                              # first_step：真实的第 1 步位移超过它算被甩
CLASSES = (("line trap, centred", (0, 1, 2, 3, 5, 6, 7, 8)), ("point trap, two pairs", (4,)), ("point trap, three pairs", (9,)),
           ("point trap, three pairs, aimed off-centre", (10, 11, 12, 13)), ("transport with line traps", (23, 24, 25, 26)))   # 候选号分的几类


def ratio_of(numbers):
    """样本里团的 8 个数（…, 8）→ ln(长 ÷ 宽)。"""
    return np.log(numbers[..., 3] / numbers[..., 4])


def fork_steps(raw, flags, ident, first, steps):
    """一个分叉每一步的数（见本文件开头，从样本里取的那几样）：dict，各项第一维是步（没走到的步是空值或假）。
    raw：样本文件；flags：step_flags(raw)；ident：分叉的编号；first：分叉那一步；steps：一共几步。"""
    made = dict(place_um=np.full((steps + 1, 2), np.nan), ratio_ln=np.full(steps + 1, np.nan), area_um2=np.full(steps + 1, np.nan),
                out=np.zeros(steps, bool), still_there=np.zeros(steps, bool), row=np.full(steps, -1),
                **{f"event_{name}": np.zeros(steps, bool) for name in EVENTS})
    for k in range(steps):
        rows = np.flatnonzero((raw["seed"] == ident) & (raw["step"] == first + k) & (raw["clump"] == 0))
        if not len(rows):
            break
        row = rows[0]
        made["row"][k] = row
        made["place_um"][k], made["ratio_ln"][k], made["area_um2"][k] = raw["before"][row, 0, :2], ratio_of(raw["before"][row, 0]), raw["before"][row, 0, 2]
        for name in EVENTS:
            made[f"event_{name}"][k] = flags[name][row]
        made["out"][k], made["still_there"][k] = flags["out"][row], flags["still_there"][row]
        if flags["still_there"][row]:
            made["place_um"][k + 1], made["ratio_ln"][k + 1], made["area_um2"][k + 1] = (
                raw["after"][row, 0, :2], ratio_of(raw["after"][row, 0]), raw["after"][row, 0, 2])
    return made


def model_moves(model_dirs, data_dir, rows):
    """模型对 rows 这几条样本各答一步的位移（样本 × 2：沿、横，微米；几个种子平均），和每个种子都答得出团的样本（真假）。"""
    moved, good = [], np.ones(len(rows), bool)
    for model_dir in model_dirs:
        model, model_cfg, _ = load_model(Path(model_dir))
        torch.set_num_threads(model_cfg["training"]["threads"])
        x = data.load(data_dir, model_cfg)["x"]
        pick = torch.as_tensor(rows)
        with torch.no_grad():
            out = model(data.take(x, pick))
        present, _ = answered(out)
        best = out["inside"][..., 2].masked_fill(~present, -torch.inf).argmax(dim=1)
        said = out["inside"][torch.arange(len(rows)), best]
        moved.append((said[:, :2] - x["before_inside"][pick, 0, :2]).numpy())
        good &= present.any(1).numpy()
    return np.mean(moved, axis=0), good


def score(moves_json, states_json, data_dir, out_dir, *model_dirs):
    cfg, listed = json.loads(Path(moves_json).read_text()), json.loads(Path(states_json).read_text())
    c, steps, states = cfg["criteria"], listed["hold"]["steps"], listed["states"]
    protocols = [next(one for one in cfg["protocols"] if one["number"] == number) for number in listed["candidate_numbers"]]
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = dict(np.load(data_dir / "dataset_main_clump.npz"))
    flags = step_flags(raw, c["unseen_max"])
    field = LocalField(json.loads((HERE / cfg["local_field_from"]).read_text())["features"]["local_field"])
    shape = (len(states), len(protocols))
    per_step = dict(place_um=np.full((*shape, steps + 1, 2), np.nan), ratio_ln=np.full((*shape, steps + 1), np.nan), area_um2=np.full((*shape, steps + 1), np.nan),
                    out=np.zeros((*shape, steps), bool), still_there=np.zeros((*shape, steps), bool), row=np.full((*shape, steps), -1),
                    **{f"event_{name}": np.zeros((*shape, steps), bool) for name in EVENTS},
                    **{name: np.full((*shape, steps), np.nan) for name in ("turn_deg", "first_turn_deg", "moved_um", "spread_ratio", "swirl")})
    steps_done = np.zeros(shape, int)
    for s, one in enumerate(states):
        for p, protocol in enumerate(protocols):
            ident = one["seed"] + FORK_STRIDE * (protocol["number"] + 1)
            folder = data_dir / "runs" / f"run_{ident:06d}"
            if not (folder / "RUN.json").is_file():
                continue
            for name, values in fork_steps(raw, flags, ident, one["step"], steps).items():
                per_step[name][s, p] = values
            turned = rotation.run_rows(folder, one["step"])
            steps_done[s, p] = json.loads((folder / "RUN.json").read_text())["steps_done"] - one["step"]
            if turned:
                swirl = field.swirl(torch.as_tensor([row["tone_Hz"] for row in turned]), torch.as_tensor(np.array([row["drive"] for row in turned])),
                                    torch.as_tensor(np.array([row["centre_m"] for row in turned])[:, [1, 0]] * 1e6)).numpy()
            for row, whirl in zip(turned, swirl if turned else ()):
                k = row["hold_step"]
                per_step["turn_deg"][s, p, k], per_step["first_turn_deg"][s, p, k] = row["turn_deg"], row["first_turn_deg"]
                per_step["moved_um"][s, p, k], per_step["spread_ratio"][s, p, k], per_step["swirl"][s, p, k] = np.hypot(*row["move_um"]), row["spread_ratio"], whirl

    event = np.any([per_step[f"event_{name}"] for name in EVENTS], axis=0).any(-1)
    flung = (np.nan_to_num(per_step["moved_um"]) > c["flung_um"]).any(-1)
    kept = (steps_done == steps) & per_step["still_there"][..., -1] & ~per_step["out"].any(-1)       # 走满了、最后团还在、没出画面
    smooth = kept & ~event & ~flung
    net = np.where(kept[..., None], per_step["place_um"][..., -1, :] - per_step["place_um"][..., 0, :], np.nan)   # 沿、横
    change = np.where(kept, per_step["ratio_ln"][..., -1] - per_step["ratio_ln"][..., 0], np.nan)
    area = np.where(kept, per_step["area_um2"][..., -1] / per_step["area_um2"][..., 0], np.nan)
    path = np.nansum(per_step["moved_um"], axis=-1)
    fork = dict(steps_done=steps_done, event=event, flung=flung, smooth=smooth, net_along_um=net[..., 0], sideways_um=net[..., 1], path_um=path,
                change_ln=change, area_ratio=area)

    median = lambda values: None if np.isnan(values).all() else float(np.nanmedian(values))
    record = {}
    for p, protocol in enumerate(protocols):
        mine = dict(code=protocol["code"], number=protocol["number"], commanded_um=protocol["commanded_um"],
                    seeds=[one["seed"] for one in states], steps_done=steps_done[:, p].tolist(), event=event[:, p].tolist(), flung=flung[:, p].tolist(),
                    smooth=smooth[:, p].tolist(), net_along_um=net[:, p, 0].tolist(), sideways_um=net[:, p, 1].tolist(), path_um=path[:, p].tolist(),
                    change_ln=change[:, p].tolist(), area_ratio=area[:, p].tolist(),
                    turn_abs_median_deg=median(np.abs(per_step["turn_deg"][:, p])), first_turn_abs_median_deg=median(np.abs(per_step["first_turn_deg"][:, p])),
                    swirl_abs_median=median(np.abs(per_step["swirl"][:, p])), step_move_median_um=median(per_step["moved_um"][:, p]),
                    step_move_max_um=float(np.nanmax(per_step["moved_um"][:, p])) if not np.isnan(per_step["moved_um"][:, p]).all() else None,
                    net_along_median_um=median(net[:, p, 0]), sideways_abs_median_um=median(np.abs(net[:, p, 1])),
                    change_abs_median_ln=median(np.abs(change[:, p])), area_ratio_median=median(area[:, p]))
        mine["net_along_per_step_um"] = None if mine["net_along_median_um"] is None else mine["net_along_median_um"] / steps
        if protocol["commanded_um"] > 0:
            moved_enough = mine["net_along_median_um"] is not None and mine["net_along_median_um"] >= c["moved_share_min"] * protocol["commanded_um"]
            not_sideways = mine["sideways_abs_median_um"] is not None and mine["sideways_abs_median_um"] <= c["sideways_max_um"]
            mine["criteria"] = dict(smooth_all=bool(smooth[:, p].all()), moved_enough=bool(moved_enough), not_sideways=bool(not_sideways))
            mine["usable"] = all(mine["criteria"].values())
        else:
            off = np.hypot(net[:, p, 0], net[:, p, 1])
            mine["off_the_start_um"] = off.tolist()
            mine["criteria"] = dict(no_event_all=bool(not event[:, p].any() and (steps_done[:, p] == steps).all()),
                                    stays_within=bool(np.all(off <= c["hold_still_move_max_um"])),
                                    shape_within=bool(np.all(np.abs(change[:, p]) <= c["hold_still_ratio_max_ln"])),
                                    off_the_start_median_um=median(off))
            mine["holds_still"] = all(mine["criteria"][name] for name in ("no_event_all", "stays_within", "shape_within"))
        record[protocol["code"]] = mine
    usable = [one for one in record.values() if one.get("usable")]
    winner = None
    if usable:
        best = max(one["net_along_per_step_um"] for one in usable)
        close = [one for one in usable if one["net_along_per_step_um"] >= (1 - c["close_share"]) * best]
        winner = min(close, key=lambda one: one["change_abs_median_ln"])["code"]
    made = dict(what="不带漩涡的搬运声阱的分叉（planner/transport.py 写的；README 第 50 节）", config=cfg, states_json=str(states_json), data_dir=str(data_dir),
                start_set=listed["check"]["start_set"], states=len(states), protocols=record, usable=[one["code"] for one in usable], winner=winner)

    if model_dirs:                                                # 模型说的第 1 步位移和真实的比
        rows = per_step["row"][..., 0]
        have = (rows >= 0) & per_step["still_there"][..., 0]
        said, good = model_moves(model_dirs, data_dir, rows[have])
        true = (per_step["place_um"][..., 1, :] - per_step["place_um"][..., 0, :])[have]
        cosine = (said * true).sum(1) / (np.hypot(*said.T) * np.hypot(*true.T))
        length = np.hypot(*said.T) / np.hypot(*true.T)
        tables = {name: np.full(shape, np.nan) for name in ("cosine", "length_ratio", "said_along_um", "said_across_um", "true_along_um", "true_across_um")}
        for name, values in (("cosine", cosine), ("length_ratio", length), ("said_along_um", said[:, 0]), ("said_across_um", said[:, 1]),
                             ("true_along_um", true[:, 0]), ("true_across_um", true[:, 1])):
            tables[name][have] = np.where(good, values, np.nan)
        made["model_first_step"] = dict(model_dirs=list(model_dirs), rule=dict(cosine_median_min=COSINE_MIN, length_ratio_median=list(LENGTH_RATIO)))
        for p, protocol in enumerate(protocols):
            one = {name: values[:, p].tolist() for name, values in tables.items()}
            one.update(cosine_median=median(tables["cosine"][:, p]), length_ratio_median=median(tables["length_ratio"][:, p]))
            one["use_the_model"] = bool(one["cosine_median"] is not None and one["cosine_median"] >= COSINE_MIN
                                        and LENGTH_RATIO[0] <= one["length_ratio_median"] <= LENGTH_RATIO[1])
            made["model_first_step"][protocol["code"]] = one
        per_step.update({f"model_{name}": values for name, values in tables.items()})
    (out_dir / "TRANSPORT.json").write_text(json.dumps(made, indent=1, ensure_ascii=False) + "\n")
    np.savez_compressed(out_dir / "TRANSPORT.npz", codes=np.array([one["code"] for one in protocols]), seeds=np.array([one["seed"] for one in states]),
                        long=np.array([one["long"] for one in states]), commanded_um=np.array([one["commanded_um"] for one in protocols]),
                        **per_step, **fork)
    for code, one in record.items():
        print(code, {name: one[name] for name in ("smooth", "net_along_median_um", "sideways_abs_median_um", "change_abs_median_ln", "turn_abs_median_deg",
                                                  "step_move_max_um", "criteria")})
    print("usable", made["usable"], "winner", winner)
    if model_dirs:
        print({code: (made["model_first_step"][code]["cosine_median"], made["model_first_step"][code]["length_ratio_median"]) for code in record})


def first_step(out_json, data_dir, *named):
    """几组模型在一批分叉的第 1 步上并排比（见本文件开头）。"""
    raw = dict(np.load(Path(data_dir) / "dataset_main_clump.npz"))
    forked = np.flatnonzero((raw["fork_state"] >= 0) & (raw["clump"] == 0))
    opening = {}                                                  # 分叉的编号 → 它第 1 步的那条样本
    for row in forked:
        ident = int(raw["seed"][row])
        if ident not in opening or raw["step"][row] < raw["step"][opening[ident]]:
            opening[ident] = int(row)
    rows = np.array(sorted(opening.values()))
    rows = rows[step_flags(raw, 1.0)["still_there"][rows]]
    origin, candidate = raw["seed"][rows] % FORK_STRIDE, raw["fork_candidate"][rows]
    sets, unseen = {}, np.ones(len(rows), bool)
    for word in named:
        name, rest = word.split("=")
        folders, _, config = rest.partition("@")
        sets[name] = folders.split(",")
        if config:
            seen = json.loads(Path(config).read_text())["data"]["fork_training"]
            unseen &= ~(np.isin(origin, seen["seeds"]) & np.isin(candidate, seen["candidates"]))
    rows, origin, candidate = rows[unseen], origin[unseen], candidate[unseen]
    true = raw["after"][rows, 0, :2] - raw["before"][rows, 0, :2]
    true_um = np.hypot(*true.T)
    median = lambda values: None if not len(values) else float(np.median(values))
    made = dict(what="几组模型说的第 1 步位移和真实的比（planner/transport.py 的 first_step；README 第 51 节）", data_dir=str(data_dir), flung_um=FLUNG_UM,
                forks=len(rows), start_states=len(np.unique(origin)), models={})
    for name, folders in sets.items():
        said, good = model_moves(folders, data_dir, rows)
        said_um = np.hypot(*said.T)
        table = {}
        for label, numbers in CLASSES:
            mine = np.isin(candidate, numbers) & good
            thrown = mine & (true_um > FLUNG_UM)
            table[label] = dict(forks=int(mine.sum()), true_um=median(true_um[mine]), said_um=median(said_um[mine]),
                                cosine=median(((said * true).sum(1) / (said_um * true_um))[mine]), length_ratio=median((said_um / true_um)[mine]),
                                flung_forks=int(thrown.sum()), flung_said_um=median(said_um[thrown]),
                                flung_said_at_least_half=float((said_um[thrown] >= FLUNG_UM / 2).mean()) if thrown.any() else None)
        made["models"][name] = dict(model_dirs=folders, classes=table)
        print(name, {label: (one["forks"], one["cosine"], one["length_ratio"], one["flung_forks"], one["flung_said_um"]) for label, one in table.items()})
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(made, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    dict(score=score, first_step=first_step)[sys.argv[1]](*sys.argv[2:])
