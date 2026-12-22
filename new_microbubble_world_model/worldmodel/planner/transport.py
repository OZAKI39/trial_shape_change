"""不带漩涡的搬运声阱：每个分叉量了什么、哪种做法“能用”、哪种胜出（“改动清单（第三轮）：找一种不带漩涡的办法搬动大团”改动 2；README 第 50 节）。

上一轮能搬运的候选只有对准点偏开的点形三对，它在 130 微米以上的团上每个分叉都把团甩出去；线形声阱在同样的团上不转、不甩。
这里看几种用线形声阱搬运的做法（configs/transport_forks.json 的 protocols）在大团靶子的起点上各走几步的结果。

用法（在本工程根目录，用带 PyTorch 的环境；PYTHONPATH 同画图的程序）：
    python -m worldmodel.planner.transport score MOVES_JSON STATES_JSON DATA_DIR OUT_DIR [MODEL_DIR ...]
    python -m worldmodel.planner.transport first_step OUT_JSON DATA_DIR NAME=MODEL_DIR,MODEL_DIR,…[@SHAPE_NET_CONFIG] [NAME=…]
        几组模型在一批分叉的第 1 步上并排比（README 第 51 节）：见 first_step 那一段
    python -m worldmodel.planner.transport capability LEADS_JSON OUT_DIR
        搬运的提前量从 40 微米往下调时各档的能力表（README 第 56 节）：见最后一段
MOVES_JSON = configs/transport_forks.json（判据的数在它的 criteria）；STATES_JSON = planner/fork_states.py moves 写的清单；DATA_DIR = 分叉的
那一批（generate forks 算的 runs/，和 collect、retake 写的 dataset_main_clump.npz）。写 OUT_DIR/TRANSPORT.json（每种做法的数、判据、
胜出的做法）和 OUT_DIR/TRANSPORT.npz（每个起点 × 每种做法 × 每一步的数，画图用）。给了 MODEL_DIR（一个种子一个文件夹）时另算
“模型说的第 1 步位移和真实的比”（model_first_step）。

每个分叉的每一步（一步对准的团 = 那一步开始时画面里最大的团，样本里 clump = 0 的那一条）：
    event_split、event_bubbles、event_scattered   这一步出没出事（model/data.py 的 step_flags，2026-12-19 起的定义）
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

capability（2026-12-22，“改动清单（第八轮）：规划只出状态，连推放进控制”改动 3；README 第 56 节）：LEADS_JSON = configs/lead_forks.json。
    闭环里搬运的提前量（头一步的零线放在团心前方多远）一直固定是 40 微米，一次搬运挪 28–62 微米，最后一段就补不进 20 微米的容差。这里量
    提前量 10、20、30 微米的搬运在 12 个进训练的 130 微米起点上、四个方向各连做三次（每个分叉 6 步）的结果，和同样 12 个起点上已有的
    提前量 40 微米的分叉并排。一次搬运（两步）一个样本，只算头一步真的走了的；位移 = 第二步以后的团心 − 头一步开始时的团心
    （相机看到的），两步以后团都还在才有。每档提前量一行（写 OUT_DIR/CAPABILITY.json 的 leads，每次搬运各自的数在 CAPABILITY.npz）：
        transports、complete      几次搬运、其中两步以后团都还在的
        events                    出事的次数（两步里有一步出事；model/data.py 的 step_flags，分裂带闭环配置的容差 split_max）；
                                  flung、out_of_view 另报：有一步相机看到的团心挪动超过闭环配置的 flung_um、有一步以后出了画面
        stride_um                 步长 = 位移在指令方向上的分量：median、q25、q75，share = 中位数 ÷ 提前量
        sideways_abs_median_um    横向偏 = 位移垂直于指令方向的分量的绝对值的中位数
        landing_deviation_um      落点偏差 = 这一次的位移（指令方向、垂直方向两个分量）离这一档全部搬运的中位位移多远：median、q75
        shape_change_ln_median    Δ ln(长 ÷ 宽) 的中位数，圆的起点（round）、长的起点（long）分开
        model                     默认模型（闭环配置的 model_dirs，三份）从搬运前的状态出发把两步连着推完，和闭环里给搬运候选打分的做法
                                  相同（transport_answers）：position_error_um_median = 三份平均的落点和实际落点相距的中位数；
                                  uneventful、blocked、blocked_share = 没出事的搬运里失败把握 p 超过闭环配置的 hazard_max 的占几成
        by_turn                   三连搬的第 1、2、3 次分开的同样几样数
        criteria、usable          这一档“可用”要过的四条（界线在 LEADS_JSON 的 capability.criteria，清单在跑之前定的；基线那一档不判）：
                                  T1 出事的次数不多于基线那一档（提前量 40）；T2 步长的中位数在提前量的 stride_share 倍之间；
                                  T3 落点偏差的 75 % 分位不超过 landing_q75_max_um；T4 模型位置误差的中位数不超过 model_error_max_um，
                                  并且没出事的搬运里被界线挡掉的不超过 blocked_share_max。
    另写 ahead_min_um = 提前量的下限：从检验过的最大一档（30 微米）往下数，连续可用的各档里最小的那一个，最大一档不可用时是 None；
    auto_lead = 清单定的结论：holds 自动调成立（最大一档可用）、needs training 最大一档只差 T4（下一轮把这批分叉加进训练再说）、
    does not hold 最大一档 T1、T2、T3 里有不过的。
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from ..datagen.generate import FORK_STRIDE
from ..model import data
from ..model.data import step_flags
from ..model.field import LocalField
from ..model.unit import main_answers
from ..model.shape_net import load_model
from . import closed_loop, rotation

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
    each = [main_answers(model_dir, data_dir, rows) for model_dir in model_dirs]
    return np.mean([one["move_um"] for one in each], axis=0), np.logical_and.reduce([one["answered"] for one in each])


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
    rows = data.fork_first_rows(raw)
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


def transport_answers(model_dirs, raw, first, second):
    """几份模型各自从每次搬运头一步开始时的状态出发，把它的两步连着推完，做法同闭环里控制器给搬运候选打分（planner/closed_loop.py 的
    first_inputs、rolled_on）：只有主要的团、没有近邻，“上一步”的旋钮和位移取样本里记的，头一步以后模型从自己的答案接着推；两步的旋钮
    是分叉里实际用的。raw：样本文件的内容；first、second：每次搬运两步的样本序号。返回 closed_loop.rolled 那样的 dict
    （ratio_ln、place_um、failure、answered；第一维是模型，第二维是搬运）。"""
    earlier = dict(before=raw["before"][:, :, :8].copy(), tone_Hz=raw["last_tone_Hz"], duration_s=raw["last_duration_s"], strength=raw["last_strength"],
                   timing_rad=raw["last_timing_rad"], wall_strength=raw["wall_strength"])
    earlier["before"][:, 0, :2] -= raw["before"][:, 0, 8:]         # 上一步开始时的位置 = 这一步开始时的位置 − 上一步挪了多少
    names = ("tone_Hz", "duration_s", "strength", "timing_rad")
    later = {"follow_" + name: raw[name][second][:, None] for name in names}
    made_all = dict(ratio_ln=[], place_um=[], failure=[], answered=[])
    for model_dir in model_dirs:
        model, model_cfg, tones_Hz = load_model(HERE / model_dir)
        torch.set_num_threads(model_cfg["training"]["threads"])
        tones_Hz = np.asarray(tones_Hz, float)
        each = [closed_loop.first_inputs(model_cfg, tones_Hz, earlier, row, {name: raw[name][[row]] for name in names}, raw["before"][row, 0, :8])
                for row in first]
        x = {name: torch.cat([one[name] for one in each]) for name in each[0]}
        one = closed_loop.rolled_on(model, model_cfg, tones_Hz, x, later, np.full(len(first), 2))
        for name, value in zip(made_all, one):
            made_all[name].append(value)
    return {name: np.array(value) for name, value in made_all.items()}


def capability(leads_json, out_dir):
    """各档提前量的能力表（见本文件开头最后一段）：写 OUT_DIR/CAPABILITY.json、CAPABILITY.npz。"""
    cfg, out_dir = json.loads(Path(leads_json).read_text()), Path(out_dir)
    cap = cfg["capability"]
    c, loop = cap["criteria"], json.loads((HERE / cap["loop_config"]).read_text())
    long = {one["seed"]: one["long"] for one in json.loads((HERE / cfg["targets_json"]).read_text())["targets"]}
    cols = {name: [] for name in ("ahead_um", "direction", "seed", "long", "turn", "complete", "event", "flung", "out", "forward_um", "lateral_um",
                                  "shape_change_ln", "model_error_um", "model_failure")}
    for group in cap["leads"]:
        for data_dir in group["data_dirs"]:
            raw = dict(np.load(HERE / data_dir / "dataset_main_clump.npz"))
            flags = step_flags(raw, loop["unseen_max"], loop["split_max"])
            first, second, at = [], [], []                        # 两步的样本都在的搬运：两步的样本序号、它在 cols 里的位置
            for seed in cap["starts"]:
                for direction, number in enumerate(group["numbers"]):
                    mine = np.flatnonzero((raw["seed"] == seed + FORK_STRIDE * (number + 1)) & (raw["clump"] == 0))
                    row_at = {int(raw["step"][row]): int(row) for row in mine}
                    for turn in range(len(mine) and cfg["hold"]["steps"] // 2):
                        a, b = (row_at.get(min(row_at) + 2 * turn + k) for k in (0, 1))
                        if a is None:                             # 头一步没走：这次搬运没做
                            continue
                        steps = [a] if b is None else [a, b]
                        done = b is not None and bool(flags["still_there"][a] and flags["still_there"][b])
                        move = raw["after"][b, 0, :2] - raw["before"][a, 0, :2] if done else np.full(2, np.nan)
                        jump = max(float(np.hypot(*(raw["after"][row, 0, :2] - raw["before"][row, 0, :2]))) for row in steps if flags["still_there"][row]) \
                            if any(flags["still_there"][row] for row in steps) else 0.0
                        for name, value in (("ahead_um", group["ahead_um"]), ("direction", direction), ("seed", seed), ("long", long[seed]), ("turn", turn),
                                            ("complete", done), ("event", any(flags[name][row] for name in EVENTS for row in steps)),
                                            ("flung", jump > loop["flung_um"]), ("out", any(flags["out"][row] for row in steps)),
                                            ("forward_um", float(closed_loop.AIMS[direction] @ move)),
                                            ("lateral_um", float(closed_loop.AIMS[(direction + 1) % 4] @ move)),
                                            ("shape_change_ln", float(ratio_of(raw["after"][b, 0]) - ratio_of(raw["before"][a, 0])) if done else np.nan),
                                            ("model_error_um", np.nan), ("model_failure", np.nan)):
                            cols[name].append(value)
                        if b is not None:
                            first.append(a), second.append(b), at.append(len(cols["seed"]) - 1)
            answers = transport_answers(loop["model_dirs"], raw, first, second)
            p = closed_loop.failure_of(answers)[0]
            for k, where in enumerate(at):
                good = answers["answered"][:, k]
                cols["model_failure"][where] = float(p[k])
                if good.any() and flags["still_there"][second[k]]:
                    cols["model_error_um"][where] = float(np.hypot(*(answers["place_um"][good, k].mean(0) - raw["after"][second[k], 0, :2])))
    cols = {name: np.array(values) for name, values in cols.items()}
    centre = {lead: np.nanmedian(np.stack([cols["forward_um"], cols["lateral_um"]], 1)[cols["ahead_um"] == lead], axis=0) for lead in np.unique(cols["ahead_um"])}
    cols["landing_deviation_um"] = np.array([float(np.hypot(f - centre[lead][0], s - centre[lead][1]))
                                             for lead, f, s in zip(cols["ahead_um"], cols["forward_um"], cols["lateral_um"])])
    median = lambda values: None if np.isnan(values).all() else float(np.nanmedian(values))

    def numbers(keep, lead):
        quiet = keep & ~cols["event"] & ~np.isnan(cols["model_failure"])
        blocked = int((cols["model_failure"][quiet] > loop["hazard_max"]).sum())
        low, high = (None, None) if np.isnan(cols["forward_um"][keep]).all() else np.nanpercentile(cols["forward_um"][keep], [25, 75]).tolist()
        return dict(transports=int(keep.sum()), complete=int(cols["complete"][keep].sum()), events=int(cols["event"][keep].sum()),
                    flung=int(cols["flung"][keep].sum()), out_of_view=int(cols["out"][keep].sum()),
                    stride_um=dict(median=median(cols["forward_um"][keep]), q25=low, q75=high,
                                   share=None if median(cols["forward_um"][keep]) is None else median(cols["forward_um"][keep]) / lead),
                    sideways_abs_median_um=median(np.abs(cols["lateral_um"][keep])),
                    landing_deviation_um=dict(median=median(cols["landing_deviation_um"][keep]),
                                              q75=None if np.isnan(cols["landing_deviation_um"][keep]).all() else float(np.nanpercentile(cols["landing_deviation_um"][keep], 75))),
                    shape_change_ln_median=dict(round=median(cols["shape_change_ln"][keep & ~cols["long"]]), long=median(cols["shape_change_ln"][keep & cols["long"]])),
                    model=dict(position_error_um_median=median(cols["model_error_um"][keep]), uneventful=int(quiet.sum()), blocked=blocked,
                               blocked_share=blocked / int(quiet.sum()) if quiet.any() else None))

    leads = []
    for group in cap["leads"]:
        here = cols["ahead_um"] == group["ahead_um"]
        leads.append(dict(ahead_um=group["ahead_um"], numbers=group["numbers"], data_dirs=group["data_dirs"], **numbers(here, group["ahead_um"]),
                          by_turn=[numbers(here & (cols["turn"] == turn), group["ahead_um"]) for turn in range(cfg["hold"]["steps"] // 2)]))
    base = next(one for one in leads if one["ahead_um"] == cap["baseline_um"])
    checked = sorted((one for one in leads if one is not base), key=lambda one: -one["ahead_um"])
    for one in checked:
        m = one["model"]
        one["criteria"] = dict(
            T1=dict(events=one["events"], events_at_the_baseline=base["events"], passed=bool(one["events"] <= base["events"])),
            T2=dict(stride_share=one["stride_um"]["share"], allowed=c["stride_share"], passed=bool(c["stride_share"][0] <= one["stride_um"]["share"] <= c["stride_share"][1])),
            T3=dict(landing_q75_um=one["landing_deviation_um"]["q75"], allowed_um=c["landing_q75_max_um"],
                    passed=bool(one["landing_deviation_um"]["q75"] <= c["landing_q75_max_um"])),
            T4=dict(position_error_um_median=m["position_error_um_median"], allowed_um=c["model_error_max_um"], blocked_share=m["blocked_share"],
                    allowed_share=c["blocked_share_max"],
                    passed=bool(m["position_error_um_median"] <= c["model_error_max_um"] and m["blocked_share"] <= c["blocked_share_max"])))
        one["usable"] = bool(all(test["passed"] for test in one["criteria"].values()))
    low = None                                                    # 从最大一档往下，连续可用的各档里最小的
    for one in checked:
        if not one["usable"]:
            break
        low = one["ahead_um"]
    top = checked[0]
    physical = all(top["criteria"][name]["passed"] for name in ("T1", "T2", "T3"))
    made = dict(what="搬运的提前量各档的能力表（planner/transport.py 的 capability；README 第 56 节）", config=cfg, loop_config=cap["loop_config"],
                model_dirs=loop["model_dirs"], hazard_max=loop["hazard_max"], split_max=loop["split_max"], starts=cap["starts"], leads=leads,
                usable=[one["ahead_um"] for one in checked if one["usable"]], ahead_min_um=low,
                auto_lead="holds" if top["usable"] else "needs training" if physical else "does not hold")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "CAPABILITY.json").write_text(json.dumps(made, indent=1, ensure_ascii=False) + "\n")
    np.savez_compressed(out_dir / "CAPABILITY.npz", **cols)
    for one in leads:
        print(one["ahead_um"], {name: one[name] for name in ("transports", "complete", "events", "flung", "stride_um", "sideways_abs_median_um",
                                                             "landing_deviation_um", "shape_change_ln_median", "model")}, one.get("criteria"), one.get("usable"))
    print("usable", made["usable"], "ahead_min_um", low, "auto_lead", made["auto_lead"])


if __name__ == "__main__":
    dict(score=score, first_step=first_step, capability=capability)[sys.argv[1]](*sys.argv[2:])
