"""README 第 71 节，只读样本就能算的线和几样只报的数（用户 2026-12-29 “对第 70 节的答复”第三、四、五部分；跑之前把算法写死在这里）。
不算仿真。第 70 节的算法在 data/20261229_run_scripts/thrust/lines.py，留着不动；这里和它差三处（下面的 ①②③）。

用法（在本工程根目录，用带 PyTorch 的环境）：
    python data/20261229_run_scripts/drift_share/lines.py MODEL_DIR DATA_DIR PART COMBOS_JSON OUT_JSON [RANGE_JSON]
MODEL_DIR    一版模型的文件夹（用它的 seed0、seed1、seed2 的 combined 三份，答案取三份的平均）
DATA_DIR     带推力的分叉所在的样本文件夹（dataset_main_clump.npz；自由漂移照 model/data.py 的 free_drift 从“全关”的那条分叉量）
PART         train = 只用进了训练的行（第一条线：进训练的大团新样本），all = 全部行（第二条线：DATA_DIR 是 4 个考试起点的分叉，
             一行都没进训练）；all_failure_only = 全部行，但只报失败出口那一张表（failure_outlet），斜率一个都不算、不写
             （第一条线没过时第二条线不跑，而失败出口在 860 条检验分叉上的表是另外要报的）
COMBOS_JSON  planner/thrust.py 的 combos 写的各个组合（推力比、方向、减慢倍数）；一条分叉是哪个组合 = 它的起点和候选号
             （候选号 = first_number + 43 × 第几个组合 + 第几种分叉）
RANGE_JSON   可以不给；给了（这一版模型重标的误差范围 ERROR_RANGE.json）就另算“位置预测落在范围里的比例”（第二条线的后一半，
             算法同第 70 节，没有改）

样本（同第 70.6 节）：带推力的分叉（候选号 183 起）里大团的起点（种子 130000 以上）的、对着最大的团的那条样本（clump = 0），
一步以后团还在，三份模型都答得出团。每条样本 = 分叉里的一步：模型拿到这一步开始时真实的状态、这一步的旋钮、这个组合的
wall_strength 和自由漂移，答一步。小一些的团的分叉不在线里，另报（small_starts）。

位移取哪个分量（没有改）：推力的方向上的（推力朝 toward_deg：芯片平面里从“横跨往右”起逆时针，单位向量在（沿, 横）里是
（sin, cos）；清单里指定坡度、没写方向的组合是沿通道）。推力比小于 0.1 的组合取沿通道的分量。

线（按这个组合的减慢倍数小于 2、不小于 2 分两组）：
    ① 长条的坑四格（one_pair_long 候选 0–3、three_pair_long 候选 5–8；过团心的和偏开的合在一起）：只算这一步真实没有失败的样本
       （data.failure_labels，设置取这一版模型的配置的 failure：没出事，团心一步挪动不超过 flung_um）。x = 这一步团心实际挪的
       那个分量，y = 模型说的（三份平均），最小二乘直线 y = slope × x + intercept 的 slope，每格不低于 0.8。
       为什么筛：模型分两层回答，位置这一层答的是“没失败的话走到哪”；闭环里失败的把握过线的候选，位置根本不用。
    ② 全关两格（all_off）：x = 交进去的自由漂移的那个分量，y = 模型说的位移的那个分量，slope 在 0.8–1.25 之间。量自由漂移的那一步
       （全关的分叉的头一步）和后面 5 步都算，不筛失败。考的是“模型把交进去的数原样交回来没有”；量到的数会过期（by_fork_step），
       那不是模型的事，所以不拿实际位移当 x。
    ③ 圆的坑四格（one_pair_round、three_pair_round）：不设线（斜率主要量的是“被甩往哪边”，第 70.6 节）。斜率照报，另报失败出口。
只报、不设线：
    每一格另报三个种子各自的斜率（by_seed）、相关系数、反过来的斜率（inverse_slope：x = 模型说的，y = 实际的）、差的中位数；
    长条的坑不筛失败时的斜率（unfiltered）；全关的格子另报拿实际位移当 x 的斜率（against_true）；
    搬运的步（transport_steps，每一步单独答）、小团（small_starts）；长条的坑（没失败的）按“推力比 5 档 × 减慢倍数 5 档”的 25 格
    （grid；哪一档取组合自己记的 ratio_bin、slow_bin，只有抽出来的大团组合有，指定坡度的考试组合不报这张表）；
    by_fork_step：长条的坑和全关的误差按“分叉里的第几步”分开（第 1 步的起点就是量自由漂移的那个状态，第 k 步 = 量完以后过了 k − 1 步）；
    drift_share：这一版模型有“自由漂移的份额”时，每一格里 e1（最陡的方向漏过去几成）、e2（最平的方向）的平均（三份模型、答案那一格）；
    failure_outlet：失败出口在带推力的样本上（大团的起点、clump = 0 的全部行，不要求团还在、不要求答得出），按动作 × 减慢倍数分格：
        failed_share                    真实失败的占几成
        far_share_of_failed             其中“团还在而挪得远”的占几成
        drift_over_flung_share_of_far   这里面自由漂移自己就超过 flung_um 的占几成
        found_above_0.2 / found_above_0.5   真实失败的步里，把握超过 hazard_max（0.2）、超过 0.5 的占几成
        wary_share_of_fine              真实没失败的步里，把握超过 0.2 的占几成
        calibration_ratio               把握的平均 ÷ 真实失败的比例
      把握 = 三份模型的 failure 出口过 sigmoid 以后的平均（同 model/unit.py 的判据）。0.5、85 %、10 %、0.67–1.5 是判据 1-1、1-2 的数，
      这里只并排列出，不当线。failure 的定义和 flung_um 不改。
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from worldmodel.model import check, data
from worldmodel.model.net import answered
from worldmodel.model.shape_net import load_model

FIRST_NUMBER = 183                                   # 带推力的分叉的候选号从它起（configs/slope_forks.json）
TURNS, HELD, FORK_KINDS = 4, 10, 43                  # 同 planner/fork_states.py 的 TURNS、HELD、len(SLOPE_KINDS)（那个文件要仿真器的环境，这里不引入）
FORK_STRIDE = 8_000_000                              # 分叉的编号 = 起点的种子 + FORK_STRIDE ×（候选号 + 1）（datagen/generate.py）
LARGE_FROM = 130000                                  # 大团的起点的种子从它起
RATIO_ALONG_BELOW, SLOW_SPLIT = 0.1, 2.0             # 推力比小于它的组合取沿通道的分量；减慢倍数按它分两组
SLOPE_MIN, RETURNED = 0.8, (0.8, 1.25)               # ① 的线；② 的线（斜率落在这两个数之间）
SHARE_MIN = 0.8                                      # 第二条线后一半：落在范围里的比例
HAZARD_MAX, SAYS_FAILURE = 0.2, 0.5                  # 失败出口的两条对照用的界线（闭环的 hazard_max、判据 1-1 的 says_failure_above）
LONG, ROUND = ("one_pair_long", "three_pair_long"), ("one_pair_round", "three_pair_round")
SLOW = ("slow_below_2", "slow_2_or_more")


def kind_of(fork_kind):
    """第几种分叉（SLOPE_KINDS 的次序）→ 哪一种动作；搬运的是 transport_steps。"""
    if fork_kind == 0:
        return "all_off"
    if fork_kind > 3 * HELD + 4:
        return "transport_steps"
    number = TURNS if fork_kind > 3 * HELD else (fork_kind - 1) % HELD      # 这一步是哪个保持用的候选
    return ("one_pair_" if number <= TURNS else "three_pair_") + ("round" if number % (TURNS + 1) == TURNS else "long")


def said_place(model, batch):
    """一份模型对这一批各答一步：(答的位置（批 × 2）, 答不答得出团（批）, 模型的输出, 哪些格子算答案, 答案那一格的序号)。"""
    with torch.no_grad():
        out = model(batch)
    present, _ = answered(out)
    best = out["inside"][..., 2].masked_fill(~present, -torch.inf).argmax(dim=1)
    return out["inside"][torch.arange(len(best)), best, :2].numpy(), present.any(1).numpy(), out, present, best


def fitted(x, y):
    """y 对 x：几条、斜率、截距、相关系数、反过来的斜率（x 对 y）、差的中位数绝对值，和 x 的平均、标准差。"""
    if len(x) < 3 or np.ptp(x) == 0:
        return dict(samples=int(len(x)), slope=None)
    slope, intercept = np.polyfit(x, y, 1)
    return dict(samples=int(len(x)), slope=float(slope), intercept_um=float(intercept), correlation=float(np.corrcoef(x, y)[0, 1]),
                inverse_slope=float(np.polyfit(y, x, 1)[0]) if np.ptp(y) > 0 else None,
                median_abs_difference_um=float(np.median(np.abs(y - x))), x_mean_um=float(x.mean()), x_std_um=float(x.std()))


def share(part, whole):
    """part 里为真的 ÷ whole 里为真的；whole 一条都没有时是 None。"""
    return float(part.sum() / whole.sum()) if whole.any() else None


model_dir, data_dir, part, combos_json, out_json = sys.argv[1:6]
failure_only = part.endswith("_failure_only")
part = part.removesuffix("_failure_only")
ranges = json.loads(Path(sys.argv[6]).read_text())["ranges"] if len(sys.argv) > 6 else None
combos = {(int(seed), combo["slot"]): combo for mine in json.loads(Path(combos_json).read_text()).values() for seed, some in mine.items() for combo in some}
models = [load_model(Path(model_dir) / f"seed{k}" / "combined") for k in range(3)]
cfg = models[0][1]
torch.set_num_threads(cfg["training"]["threads"])
loaded = data.load(data_dir, cfg)
raw, x = loaded["data"], loaded["x"]
behind = raw["fork_candidate"] - FIRST_NUMBER
wanted = (behind >= 0) & (raw["clump"] == 0)
if part == "train":
    wanted &= np.isin(np.arange(len(behind)), loaded["rows"]["train"])
rows = np.flatnonzero(wanted)
start_seed = raw["seed"][rows] - FORK_STRIDE * (raw["fork_candidate"][rows] + 1)
slot, fork_kind = behind[rows] // FORK_KINDS, behind[rows] % FORK_KINDS
mine = [combos[(int(seed), int(k))] for seed, k in zip(start_seed, slot)]
ratio, slow = (np.array([combo[name] for combo in mine]) for name in ("thrust_ratio", "slow_factor"))
toward = np.radians([90.0 if combo["thrust_ratio"] < RATIO_ALONG_BELOW else combo.get("toward_deg", 90.0) for combo in mine])
way = np.stack([np.sin(toward), np.cos(toward)], axis=1)        # 取位移的哪个分量：（沿, 横）里的单位向量
large = start_seed >= LARGE_FROM
first_step = {}                                      # 分叉的编号 → 它头一步的步号
for seed, step in zip(raw["seed"][rows], raw["step"][rows]):
    first_step[int(seed)] = min(int(step), first_step.get(int(seed), int(step)))
fork_step = raw["step"][rows] - np.array([first_step[int(seed)] for seed in raw["seed"][rows]])      # 分叉里的第几步，0 = 头一步

batch = data.take(x, torch.as_tensor(rows))
answers = [said_place(model, batch) for model, _, _ in models]
good = raw["after_mask"][rows, 0] & np.logical_and.reduce([one[1] for one in answers])
start = raw["before"][rows, 0, :2]
true = raw["after"][rows, 0, :2] - start
said_each = np.stack([one[0] for one in answers]) - start
said = said_each.mean(axis=0)
free = data.free_drift(raw)[rows]
true_way, said_way, free_way = ((values * way).sum(axis=1) for values in (true, said, free))
said_way_each = (said_each * way).sum(axis=2)
kinds = np.array([kind_of(k) for k in fork_kind], dtype="U32")
slow_group = np.where(slow < SLOW_SPLIT, SLOW[0], SLOW[1])
failed, event, far = (labels[rows] for labels in data.failure_labels(raw, cfg["failure"]))
confidence = np.mean([one[2]["failure"].sigmoid().numpy() for one in answers], axis=0)
shares = None                                        # 答案那一格的 e1、e2（三份模型的平均）；没有这一项的模型是 None
if "drift_share" in answers[0][2]:
    shares = np.mean([one[2]["drift_share"][torch.arange(len(rows)), one[4]].numpy() for one in answers], axis=0)


def cell(keep, x_values, y_each):
    """一格：y（三份平均）对 x 的各个数，和三个种子各自的斜率；有份额时另报 e1、e2 的平均。"""
    made = fitted(x_values[keep], y_each[:, keep].mean(axis=0))
    made["by_seed"] = [fitted(x_values[keep], one[keep])["slope"] for one in y_each]
    made["distance_median_um"] = float(np.median(np.hypot(*(said[keep] - true[keep]).T))) if keep.any() else None
    if shares is not None and keep.any():
        made["drift_share"] = dict(steepest=float(shares[keep, 0].mean()), flattest=float(shares[keep, 1].mean()))
    return made


record = dict(model_dir=model_dir, data_dir=data_dir, part=part, rows=int(len(rows)), rows_of_large_starts=int(large.sum()), used=int((good & large).sum()),
              left_out=dict(cluster_gone_after_the_step=int((large & ~raw["after_mask"][rows, 0]).sum()),
                            not_every_model_answered=int((large & raw["after_mask"][rows, 0] & ~good).sum())),
              failure_settings={key: value for key, value in cfg["failure"].items() if key in ("flung_um", "unseen_max", "split_max")},
              slope_min=SLOPE_MIN, returned_between=list(RETURNED), ratio_along_below=RATIO_ALONG_BELOW, slow_split=SLOW_SPLIT,
              long_pits={}, all_off={}, round_pits={}, other={}, small_starts={}, by_fork_step={}, failure_outlet={})
flung_um = cfg["failure"]["flung_um"]
for name in LONG + ROUND + ("all_off", "transport_steps"):       # 失败出口：大团的起点、clump = 0 的全部行
    for group in SLOW:
        keep = large & (kinds == name) & (slow_group == group)
        record["failure_outlet"][f"{name}/{group}"] = dict(
            steps=int(keep.sum()), failed=int((keep & failed).sum()), failed_share=share(keep & failed, keep),
            far_share_of_failed=share(keep & far, keep & failed),
            drift_over_flung_share_of_far=share(keep & far & (np.hypot(*free.T) > flung_um), keep & far),
            **{f"found_above_{line}": share(keep & failed & (confidence > line), keep & failed) for line in (HAZARD_MAX, SAYS_FAILURE)},
            wary_share_of_fine=share(keep & ~failed & (confidence > HAZARD_MAX), keep & ~failed),
            confidence_mean=float(confidence[keep].mean()) if keep.any() else None,
            calibration_ratio=float(confidence[keep].mean() / failed[keep].mean()) if (keep & failed).any() else None)

failure_arrays = dict(row=rows, seed=raw["seed"][rows], step=raw["step"][rows], fork_step=fork_step, fork_candidate=raw["fork_candidate"][rows],
                      start_seed=start_seed, slot=slot, kind=kinds, slow_factor=slow, thrust_ratio=ratio, failed=failed, event=event, far=far,
                      confidence=confidence, free_drift_um=free)
if failure_only:                                     # 只报失败出口：到此为止
    record = {key: record[key] for key in ("model_dir", "data_dir", "part", "rows", "rows_of_large_starts", "failure_settings", "failure_outlet")}
    np.savez_compressed(Path(out_json).with_suffix(".npz"), **failure_arrays)
    Path(out_json).write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record["failure_outlet"], indent=1))
    raise SystemExit

for group in SLOW:
    here = good & large & (slow_group == group)
    for name in LONG:                                # ① 长条的坑：只算真实没有失败的
        keep = here & (kinds == name)
        record["long_pits"][f"{name}/{group}"] = dict(cell(keep & ~failed, true_way, said_way_each), unfiltered=fitted(true_way[keep], said_way[keep]),
                                                      truly_failed=int((keep & failed).sum()))
    keep = here & (kinds == "all_off")               # ② 全关：模型说的对交进去的自由漂移；量的那一步也算
    record["all_off"][group] = dict(cell(keep, free_way, said_way_each), against_true=fitted(true_way[keep], said_way[keep]),
                                    free_drift_against_true=fitted(true_way[keep], free_way[keep]))
    for name in ROUND:                               # ③ 圆的坑：不设线，照报
        keep = here & (kinds == name)
        record["round_pits"][f"{name}/{group}"] = dict(cell(keep & ~failed, true_way, said_way_each), unfiltered=fitted(true_way[keep], said_way[keep]),
                                                       truly_failed=int((keep & failed).sum()))
    keep = here & (kinds == "transport_steps")
    record["other"][f"transport_steps/{group}"] = dict(fitted(true_way[keep], said_way[keep]), not_failed=fitted(true_way[keep & ~failed], said_way[keep & ~failed]))
for name in LONG + ROUND + ("all_off", "transport_steps"):
    keep = good & ~large & (kinds == name)
    record["small_starts"][name] = fitted(free_way[keep] if name == "all_off" else true_way[keep], said_way[keep])

for group in SLOW:                                   # 按分叉里的第几步分开：长条的坑（没失败的）和全关
    here = good & large & (slow_group == group)
    for name, keep in (("long_pits", here & np.isin(kinds, LONG) & ~failed), ("all_off", here & (kinds == "all_off"))):
        steps = []
        for k in range(int(fork_step.max()) + 1):
            now = keep & (fork_step == k)
            apart = np.hypot(*(said[now] - true[now]).T)
            steps.append(dict(fork_step=k + 1, samples=int(now.sum()), slope=fitted(true_way[now], said_way[now])["slope"],
                              distance_median_um=float(np.median(apart)) if now.any() else None,
                              distance_90th_um=float(np.percentile(apart, 90)) if now.any() else None,
                              free_drift_minus_true_median_um=float(np.median(np.hypot(*(free[now] - true[now]).T))) if now.any() else None,
                              free_drift_minus_true_90th_um=float(np.percentile(np.hypot(*(free[now] - true[now]).T), 90)) if now.any() else None))
        record["by_fork_step"][f"{name}/{group}"] = steps

ratio_bin, slow_bin = (np.array([combo.get(name, -1) for combo in mine]) for name in ("ratio_bin", "slow_bin"))     # −1 = 这个组合不是按档抽的
if (ratio_bin[large] >= 0).any():                    # 25 格：长条的坑（没失败的），推力比的档 × 减慢倍数的档
    record["grid"] = []
    for a in range(int(ratio_bin.max()) + 1):
        for b in range(int(slow_bin.max()) + 1):
            keep = good & large & np.isin(kinds, LONG) & ~failed & (ratio_bin == a) & (slow_bin == b)
            record["grid"].append(dict(ratio_bin=a, slow_bin=b, **{key: value for key, value in fitted(true_way[keep], said_way[keep]).items()
                                                                  if key in ("samples", "slope", "correlation", "median_abs_difference_um")}))

record["slopes"] = dict({name: one["slope"] for name, one in record["long_pits"].items()}, **{f"all_off/{group}": one["slope"] for group, one in record["all_off"].items()})
record["long_pits_passed"] = bool(all(one["slope"] is not None and one["slope"] >= SLOPE_MIN for one in record["long_pits"].values()))
record["all_off_passed"] = bool(all(one["slope"] is not None and RETURNED[0] <= one["slope"] <= RETURNED[1] for one in record["all_off"].values()))
record["slope_line_passed"] = record["long_pits_passed"] and record["all_off_passed"]

if ranges is not None:                               # 位置预测落在范围里的比例（算法同第 70 节的 lines.py）
    apart = np.hypot(*(said - true).T)
    held = good & large & np.isin(kinds, LONG + ROUND)
    pairs = []                                       # 搬运的一个动作：(头一步的行, 第二步的行)；rows 里的序号
    where = {(int(s), int(k)): n for n, (s, k) in enumerate(zip(raw["seed"][rows], raw["step"][rows]))}
    for n in np.flatnonzero(large & (kinds == "transport_steps")):
        seed, step = int(raw["seed"][rows[n]]), int(raw["step"][rows[n]])
        if fork_step[n] % 2 == 0 and (seed, step + 1) in where:
            pairs.append((n, where[(seed, step + 1)]))
    one, two = (np.array([pair[k] for pair in pairs]) for k in (0, 1))
    ends, fine = [], np.ones(len(pairs), bool)
    for (model, _, _), answer in zip(models, answers):
        out, present = ({name: values[one] for name, values in answer[2].items()}, answer[3][one])
        second = data.take(x, torch.as_tensor(rows[two]))
        place, there, _, _, _ = said_place(model, dict(second, **check.own_main_start(out, present, second, data.take(x, torch.as_tensor(rows[one])))))
        ends.append(place)
        fine &= answer[1][one] & there
    fine &= raw["after_mask"][rows[two], 0]
    moved_apart = np.hypot(*(np.mean(ends, axis=0) - raw["after"][rows[two], 0, :2]).T)
    limit = {name: ranges[name]["position_um"]["range"] for name in ("other", "transport")}
    record["inside_range"] = dict(ranges_um=limit, share_min=SHARE_MIN, by_slot={})
    for value in sorted(set(slot[large].tolist())):
        keep, moves = held & (slot == value), fine & (slot[one] == value)
        inside, total = int((apart[keep] <= limit["other"]).sum() + (moved_apart[moves] <= limit["transport"]).sum()), int(keep.sum() + moves.sum())
        record["inside_range"]["by_slot"][str(value)] = dict(
            other=dict(steps=int(keep.sum()), inside=int((apart[keep] <= limit["other"]).sum()), median_um=float(np.median(apart[keep]))),
            transport=dict(actions=int(moves.sum()), inside=int((moved_apart[moves] <= limit["transport"]).sum()), median_um=float(np.median(moved_apart[moves]))),
            inside=inside, total=total, share=inside / total)
    record["share_line_passed"] = bool(all(one_slot["share"] >= SHARE_MIN for one_slot in record["inside_range"]["by_slot"].values()))

np.savez_compressed(Path(out_json).with_suffix(".npz"), **failure_arrays, way=way, used=good, true_move_um=true, said_move_um=said,
                    said_by_model_um=said_each, **({} if shares is None else dict(drift_share=shares)))
Path(out_json).write_text(json.dumps(record, indent=1) + "\n")
print(json.dumps({key: record[key] for key in ("rows", "used", "left_out", "slopes", "long_pits_passed", "all_off_passed", "slope_line_passed")}, indent=1))
