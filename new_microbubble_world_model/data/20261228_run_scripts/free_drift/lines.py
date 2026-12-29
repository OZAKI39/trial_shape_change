"""README 第 69 节，补数据的四条线里只读样本就能算的两条（第 68.8 节定的线，跑之前把算法写死在这里）。不算仿真。

用法（在本工程根目录，用带 PyTorch 的环境）：
    python data/20261228_run_scripts/free_drift/lines.py MODEL_DIR DATA_DIR PART OUT_JSON [RANGE_JSON]
MODEL_DIR  一版模型的文件夹（用它的 seed0、seed1、seed2 的 combined 三份，答案取三份的平均）
DATA_DIR   带坡的分叉所在的样本文件夹（dataset_main_clump.npz；自由漂移照 model/data.py 的 free_drift 从“全关”的那条分叉量）
PART       train = 只用进了训练的行（第一条线：训练过的带坡样本），all = 全部行（第二条线：DATA_DIR 是 4 个考试起点的分叉，一行都没进训练）
RANGE_JSON 可以不给；给了（这一版模型重标的误差范围 ERROR_RANGE.json）就另算“位置预测落在范围里的比例”

用哪些样本：带坡的分叉（候选号 183–655，坡度不是 0）里对着最大的团的那条样本（clump = 0），一步以后团还在，三份模型都答得出团。
每条样本 = 分叉里的一步：模型拿到这一步开始时真实的状态、这一步的旋钮、自由漂移，答一步。

斜率（第一、二条线）：x = 这一步团心实际沿通道挪了多少，y = 模型说的（三份平均），最小二乘直线 y = slope × x + intercept 的 slope。
五种各算各的，线是每一种不低于 0.8：
    one_pair_long     一对的长条坑（候选 0–3；过团心的和偏开的合在一起）
    three_pair_long   三对的长条坑（候选 5–8；同上）
    one_pair_round    一对的圆坑（候选 4；过团心、沿通道偏开、横着偏开）
    three_pair_round  三对的圆坑（候选 9）
    all_off           全关（模型自己答的，不是直接拿自由漂移当答案）。量自由漂移的那一步（全关的分叉的头一步）不算：那一步
                      交给模型的自由漂移就是它自己的答案，闭环里那一步也不让模型答；只算后面 5 步（自由漂移是前面量的）。
                      量的那一步另报 all_off_measuring_step，不设线
搬运的分叉（两步一个动作）不在这五种里，另报 transport_steps（每一步单独答）的同一个斜率，不设线。
另报每一种的：几条样本、实际位移的平均和标准差、截距、相关系数、差（模型说的 − 实际）的中位数绝对值；all_off 另报“直接拿自由漂移
当答案”的斜率（free_drift_as_answer）。by_tilt 把五种合起来按坡度分开报同样几个数。

落在范围里的比例（第二条线的后一半；只在给了 RANGE_JSON 时算）：照第 59 节的两类动作——
    other      保持用的候选的一步：位置偏差 = 模型说的位置和实际位置相距多远，不超过 ranges.other.position_um 算在范围内
    transport  搬运的一个动作（两步）：模型从动作开始时真实的状态连着推两步（第二步从自己第一步的答案出发，check.own_main_start），
               和两步以后实际的位置比，不超过 ranges.transport.position_um 算在范围内；每条搬运的分叉 3 个动作
全关的步不算（第 59 节标范围时也不算）。比例 = 两类合起来在范围内的 ÷ 总数，5°、10° 各算各的，线是都不低于 80 %。不带 b。
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from worldmodel.model import check, data
from worldmodel.model.net import answered
from worldmodel.model.shape_net import load_model

FIRST_NUMBER = 183                                   # 带坡的分叉的候选号从它起（configs/slope_forks.json）
TURNS, HELD, FORK_KINDS = 4, 10, 43                  # 同 planner/fork_states.py 的 TURNS、HELD、len(SLOPE_KINDS)（那个文件要仿真器的环境，这里不引入）
SLOPE_MIN, SHARE_MIN = 0.8, 0.8
FIVE = ("one_pair_long", "three_pair_long", "one_pair_round", "three_pair_round", "all_off")


def kind_of(fork_kind):
    """第几种分叉（SLOPE_KINDS 的次序）→ 五种里的哪一种；搬运的是 transport_steps。"""
    if fork_kind == 0:
        return "all_off"
    if fork_kind > 3 * HELD + 4:
        return "transport_steps"
    number = TURNS if fork_kind > 3 * HELD else (fork_kind - 1) % HELD      # 这一步是哪个保持用的候选
    return ("one_pair_" if number <= TURNS else "three_pair_") + ("round" if number % (TURNS + 1) == TURNS else "long")


def said_place(model, batch):
    """一份模型对这一批各答一步：(答的位置（批 × 2）, 答不答得出团（批）, 模型的输出, 哪些格子算答案)。"""
    with torch.no_grad():
        out = model(batch)
    present, _ = answered(out)
    best = out["inside"][..., 2].masked_fill(~present, -torch.inf).argmax(dim=1)
    return out["inside"][torch.arange(len(best)), best, :2].numpy(), present.any(1).numpy(), out, present


def fitted(x, y):
    """模型说的 y 对实际的 x：几条、斜率、截距、相关系数、差的中位数绝对值，和 x 的平均、标准差。"""
    if len(x) < 3 or np.ptp(x) == 0:
        return dict(samples=int(len(x)), slope=None)
    slope, intercept = np.polyfit(x, y, 1)
    return dict(samples=int(len(x)), slope=float(slope), intercept_um=float(intercept), correlation=float(np.corrcoef(x, y)[0, 1]),
                median_abs_difference_um=float(np.median(np.abs(y - x))), true_mean_um=float(x.mean()), true_std_um=float(x.std()))


model_dir, data_dir, part, out_json = sys.argv[1:5]
ranges = json.loads(Path(sys.argv[5]).read_text())["ranges"] if len(sys.argv) > 5 else None
slopes_cfg = json.loads(Path("configs/slope_forks.json").read_text())
models = [load_model(Path(model_dir) / f"seed{k}" / "combined") for k in range(3)]
torch.set_num_threads(models[0][1]["training"]["threads"])
loaded = data.load(data_dir, models[0][1])
raw, x = loaded["data"], loaded["x"]
behind = raw["fork_candidate"] - FIRST_NUMBER
tilt = np.where(behind >= 0, np.array(slopes_cfg["tilts_deg"])[np.clip(behind, 0, None) // FORK_KINDS], 0.0)
fork_kind = np.where(behind >= 0, behind % FORK_KINDS, -1)
wanted = (behind >= 0) & (tilt != 0) & (raw["clump"] == 0)
if part == "train":
    wanted &= np.isin(np.arange(len(tilt)), loaded["rows"]["train"])
rows = np.flatnonzero(wanted)
batch = data.take(x, torch.as_tensor(rows))
answers = [said_place(model, batch) for model, _, _ in models]
good = raw["after_mask"][rows, 0] & np.logical_and.reduce([one[1] for one in answers])
start = raw["before"][rows, 0, :2]
true = raw["after"][rows, 0, :2] - start
said = np.mean([one[0] for one in answers], axis=0) - start
free = data.free_drift(raw)[rows]
kinds = np.array([kind_of(k) for k in fork_kind[rows]], dtype="U32")
opening = {}                                         # 全关的分叉的编号 → 它头一步的步号（量自由漂移的那一步）
for seed, step in zip(raw["seed"][rows[kinds == "all_off"]], raw["step"][rows[kinds == "all_off"]]):
    opening[int(seed)] = min(int(step), opening.get(int(seed), int(step)))
kinds[[n for n in np.flatnonzero(kinds == "all_off") if raw["step"][rows[n]] == opening[int(raw["seed"][rows[n]])]]] = "all_off_measuring_step"

record = dict(model_dir=model_dir, data_dir=data_dir, part=part, rows=int(len(rows)), used=int(good.sum()),
              left_out=dict(cluster_gone_after_the_step=int((~raw["after_mask"][rows, 0]).sum()), not_every_model_answered=int((raw["after_mask"][rows, 0] & ~good).sum())),
              slope_min=SLOPE_MIN, by_kind={}, by_tilt={})
for name in (*FIVE, "transport_steps", "all_off_measuring_step"):
    keep = good & (kinds == name)
    record["by_kind"][name] = dict(fitted(true[keep, 0], said[keep, 0]), across=fitted(true[keep, 1], said[keep, 1]))
record["by_kind"]["all_off"]["free_drift_as_answer"] = fitted(true[good & (kinds == "all_off"), 0], free[good & (kinds == "all_off"), 0])
five = good & np.isin(kinds, FIVE)
for value in slopes_cfg["tilts_deg"]:
    keep = five & (tilt[rows] == value)
    if keep.any():
        record["by_tilt"][f"{value:g}"] = dict(samples=int(keep.sum()), true_mean_um=float(true[keep, 0].mean()), said_mean_um=float(said[keep, 0].mean()),
                                               median_abs_difference_um=float(np.median(np.abs(said[keep, 0] - true[keep, 0]))),
                                               median_distance_um=float(np.median(np.hypot(*(said[keep] - true[keep]).T))))
record["slopes"] = {name: record["by_kind"][name]["slope"] for name in FIVE}
record["slope_line_passed"] = bool(all(value is not None and value >= SLOPE_MIN for value in record["slopes"].values()))

if ranges is not None:                               # 位置预测落在范围里的比例
    apart = np.hypot(*(said - true).T)
    held = good & np.isin(kinds, FIVE[:4])
    pairs = []                                       # 搬运的一个动作：(头一步的行, 第二步的行)；rows 里的序号
    where = {(int(s), int(k)): n for n, (s, k) in enumerate(zip(raw["seed"][rows], raw["step"][rows]))}
    first_step = {}                                  # 分叉的编号 → 它头一步的步号
    for seed, step in where:
        first_step[seed] = min(step, first_step.get(seed, step))
    for n in np.flatnonzero(kinds == "transport_steps"):
        seed, step = int(raw["seed"][rows[n]]), int(raw["step"][rows[n]])
        if (step - first_step[seed]) % 2 == 0 and (seed, step + 1) in where:
            pairs.append((n, where[(seed, step + 1)]))
    one, two = (np.array([pair[k] for pair in pairs]) for k in (0, 1))
    ends, fine = [], np.ones(len(pairs), bool)
    for (model, _, _), answer in zip(models, answers):
        out, present = ({name: values[one] for name, values in answer[2].items()}, answer[3][one])
        second = data.take(x, torch.as_tensor(rows[two]))
        place, there, _, _ = said_place(model, dict(second, **check.own_main_start(out, present, second, data.take(x, torch.as_tensor(rows[one])))))
        ends.append(place)
        fine &= answer[1][one] & there
    fine &= raw["after_mask"][rows[two], 0]
    moved_apart = np.hypot(*(np.mean(ends, axis=0) - raw["after"][rows[two], 0, :2]).T)
    limit = {name: ranges[name]["position_um"]["range"] for name in ("other", "transport")}
    record["inside_range"] = dict(ranges_um=limit, share_min=SHARE_MIN, by_tilt={})
    for value in slopes_cfg["tilts_deg"]:
        keep, moves = held & (tilt[rows] == value), fine & (tilt[rows[one]] == value)
        if keep.any():
            inside, total = int((apart[keep] <= limit["other"]).sum() + (moved_apart[moves] <= limit["transport"]).sum()), int(keep.sum() + moves.sum())
            record["inside_range"]["by_tilt"][f"{value:g}"] = dict(
                other=dict(steps=int(keep.sum()), inside=int((apart[keep] <= limit["other"]).sum()), median_um=float(np.median(apart[keep]))),
                transport=dict(actions=int(moves.sum()), inside=int((moved_apart[moves] <= limit["transport"]).sum()), median_um=float(np.median(moved_apart[moves]))),
                inside=inside, total=total, share=inside / total)
    record["share_line_passed"] = bool(all(one_tilt["share"] >= SHARE_MIN for one_tilt in record["inside_range"]["by_tilt"].values()))

np.savez_compressed(Path(out_json).with_suffix(".npz"), row=rows, seed=raw["seed"][rows], step=raw["step"][rows], fork_candidate=raw["fork_candidate"][rows],
                    tilt_deg=tilt[rows], kind=kinds, used=good, true_move_um=true, said_move_um=said, free_drift_um=free,
                    said_by_model_um=np.stack([one[0] for one in answers]) - start)
Path(out_json).write_text(json.dumps(record, indent=1) + "\n")
print(json.dumps({key: value for key, value in record.items() if key not in ("by_tilt",)}, indent=1))
