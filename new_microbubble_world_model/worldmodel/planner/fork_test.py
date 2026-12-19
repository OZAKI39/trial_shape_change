"""分叉检验（“控制器的改动清单（第一轮）”改动 4）：同一个状态下换动作，模型排得对不对。

每个起点上仿真器分别试过几种声阱、各保持几步（datagen/generate.py 的 forks），这里让模型对同样的几种各往后推，再看模型挑的那一种在
仿真器里是不是真的好。现有的检验量的都是“换一个状态，模型答得准不准”；控制器要的是“同一个状态下换动作，模型排得对不对”。

用法（在本工程根目录，用带 PyTorch 的环境，见 README）：
    python -m worldmodel.planner.fork_test same  CONFIG_JSON STATES_JSON DATA_DIR OUT_JSON    判据 1：分叉的仿真靠不靠得住（见最后一段）
    python -m worldmodel.planner.fork_test score CONFIG_JSON STATES_JSON DATA_DIR OUT_DIR     模型打分、四种挑法、判据 2–4
CONFIG_JSON = configs/fork_test.json；STATES_JSON = planner/fork_states.py 写的清单；DATA_DIR = 分叉的那一批（generate forks 算的 runs/，
和 collect、retake 写的 dataset_main_clump.npz，带 fork_state、fork_candidate 两列）。
score 写 OUT_DIR/FORK_TEST.json（判据和各项只报告的数）、OUT_DIR/FORK_TEST.npz（每个起点 × 每个候选的数，画图用）、
OUT_DIR/FORK_PATHS.npz（每个分叉每一步以后的数，例子动画用：rows 各步的样本序号，没有真实样本的步是 −1；true_path 真实的 ln(长 ÷ 宽)
从分叉那一刻起变了多少；model_path 每个种子连推一次的；draw_path 每个种子抽样连推的各份，单精度；seeds 各模型档次头的随机数种子）。

每个分叉的保持段（fork_chains）：第一条样本 = 分叉那一步、主要的团是画面里最大的团（clump = 0）、声阱对着它的那条；往后怎么接用
    check_holds.followed（和第 44–47 节的整段检验同一个接法）。“原样”的候选不在这里用。
真实的数（truth；“以后的团”取主要的团变成的最大的那个）：
    survived     撑到了最后一步：保持段接满 hold.steps 步，最后一步以后主要的团还在
    change_ln    整段 ln(长 ÷ 宽) 的变化（没撑到的是空值）；level = 它的档（clumps.elongation_level）
    move_first_um、move_all_um   第 1 步以后、最后一步以后主要的团挪了多少（沿、横，微米；那时团不在了的是空值）
    event、event_first   这一段里、第 1 步里出没出事：主要的团分裂了、找不到了，或者一步以后的面积不到这一步之前的 test.area_kept_min
                 （三种各自有没有：event_split、event_lost、event_shrank）
    failed       没撑到最后一步，或者出了事
模型的数（三个种子；连推、抽样、合抽都调用 check_holds 的 roll、sampled 和 check_levels 的 pool、scores）：
    每一步模型读的旋钮和近邻，是这个分叉里仿真器真实走过的那一步的（同第 44–47 节）。真实的保持段没接满 hold.steps 步的分叉
    （主要的团中途没了，或者声阱对着的团换了），后面的步没有真实的样本：用最后一条真实样本的近邻和旋钮补满（padded；上一步的旋钮也换成
    这一步的），这样模型对每个候选都有 hold.steps 步的预测，挑的时候不会因为“真实里没撑到”就看不到这个候选。
    said_ln      每个种子连推一次的整段变化（种子 × 起点 × 候选），model_change_ln = 三个种子的平均；有一个种子中途答不出团
                 （它认为团没了），这个候选就不参加挑（answered 为假）
    probabilities、in_range   三个种子合抽的五档概率、档次范围（阈值用 test.levels_json 里现成的，不重定）；counted = 每个种子答得出的份数
                 都不少于一半
    model_move_first_um   第 1 步答的位移（三个种子平均）
    risk_pieces、risk_gone   风险的两个分（三个种子平均）：第 1 步“各格的把握加起来 − 1”（主要的团会多出几个团），和“1 − 还在的把握”
目标和四种挑法（数在 configs/fork_test.json 的 test）：
    变长   全部起点，在 shape_candidates 里挑；成功 = 撑到最后一步，并且真实的整段变化 ≥ +LEVEL_EDGES[0]
    变圆   长的起点，在 shape_candidates 里挑；成功 = 撑到最后一步，并且真实的整段变化 ≤ −LEVEL_EDGES[0]
    搬运   全部起点、四个目标方向各算一次，在 move_candidates 里挑；不分成败，量第 1 步真实位移在目标方向上走了几微米
    模型挑   变长取模型说的整段变化最大的候选，变圆取最小的，搬运取模型说的第 1 步位移在目标方向上最大的
    手工规则 变长 hand_longer，变圆 hand_rounder，搬运用对准点偏向目标方向的那一个
    随便挑   这个起点上各候选的结果取平均（没撑到的算不成功）；事后最好 = 真实结果最好的那个候选（上限）
判据（FORK_TEST.json 的 criteria；范围 = 按起点整个有放回地重抽 test.bootstraps 次的中间 95 %，check.resample，随机数种子 0）：
    2 变形   成功率，模型挑 − 随便挑，变长、变圆各一个差：两个差的范围都整个在 0 以上
    3 搬运   模型挑的候选，第 1 步朝目标方向走的距离的平均：范围整个在 0 以上
    4 安全   failed 的比例，模型挑（变长、变圆合起来）− 随便挑：范围不整个在 0 以上
    （判据 1“分叉的仿真靠得住”是另一项核对，不在这里算。）
只报告的（reported）：每种候选真实做到了什么（per_candidate）；模型挑 − 手工规则、事后最好 − 模型挑（在 goals、move 里）；
    ranking 同一个起点的变形候选，模型的排序和真实的排序相关（每个起点一个 Spearman，取平均），真实结果差 pair_gap_ln 以上的两个候选
            模型排对的比例；
    optimism 模型说的 − 真实的整段变化，挑中的候选和全部候选各一个平均；
    range_coverage 真实的档落在档次范围里的比例（标称 90 %），全部分叉段上、模型挑中的段上；
    cautious 保守的挑法：只在“档次范围整个落在目标那一边”的候选里挑，多少起点挑得出来、挑出来的成功率；
    move_prediction 搬运的候选上，模型答的第 1 步位移和真实位移的方向一致程度（夹角余弦）、长度之比；
    risk 两个风险分把出事的分叉排在前面的本事（0.5 = 瞎猜，1 = 全排对）。

判据 1（same）：头几个起点各有一个“原样”的分叉（动作表不改，只是从存档接着走 hold.steps 步），它应当和原来那条运行走出同样的结果。
    每个这样的起点比三样，写进 OUT_JSON：
    粒子位置     分叉存的 trajectory.npz 和原来那条运行存的，从头到分叉的最后一步逐位相同吗（都是单精度）；不同时记从第几张画面开始
                 不同、分叉的那几步里最大差多少微米
    主要的团     分叉那一步画面里最大的团，按“它变成的最大的团”一步一步跟到最后（main_path），两边最后的位置差多少微米、整段
                 ln(长 ÷ 宽) 的变化差多少；位置差不到 POSITION_UM、变化差不到 CHANGE_LN 算对得上（两边的主团都在末尾没了时变化的差记 0）
    样本         分叉的每一步，两边的样本（各个主要的团的之前、之后的数）是不是逐个相同；最后一步的后面接的是停住的画面，
                 个别团认得可能不一样，单独数（只报告）
    判据：粒子位置全部逐位相同；或者只在末位上有差（换了一种核时会这样），而主要的团对得上的起点不少于 SHARE。
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata, spearmanr

from ..datagen.generate import FORK_STRIDE
from ..model import check, clumps, data
from ..model.check_holds import COPIES, DRAW_SEEDS, followed, ratio_ln, roll, sampled
from ..model.check_levels import pool, scores
from ..model.shape_net import load_model

AIMS = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, -1.0], [-1.0, 0.0]])    # 搬运的四个目标方向（沿、横）：横 +、沿 +、横 −、沿 −，同清单的候选
POSITION_UM, CHANGE_LN, SHARE = 1.0, 0.02, 0.9                        # 判据 1：主要的团最后的位置、整段变化差多少以内算对得上；这样的起点至少占几成
SAMPLE_COLUMNS = ("clump", "before", "before_mask", "after", "after_mask", "lost", "split")   # 判据 1 比样本时看哪几列


def fork_chains(raw, rows, states, column):
    """每个分叉的保持段：{(起点, 第几列): 一串样本序号}。第一条 = 分叉那一步、clump = 0、声阱对着它的那条样本；没有这样一条的分叉不在里面。
    column：{候选号: 它在（起点 × 候选）的表里是第几列}，不在里面的候选（“原样”）不用。"""
    chains = {}
    for chain in followed(raw, rows):
        first = chain[0]
        state, candidate = int(raw["fork_state"][first]), int(raw["fork_candidate"][first])
        if candidate in column and raw["step"][first] == states[state]["step"] and raw["clump"][first] == 0:
            chains[state, column[candidate]] = chain
    return chains


def truth(x, raw, chains, shape, steps, area_kept_min):
    """每个分叉真实的数（见本文件开头）：dict，各项的头两维是（起点, 候选）。shape = (起点数, 候选数)；没有保持段的分叉都按没撑到算。"""
    still_there = raw["after_mask"][:, 0] & ~raw["lost"]
    shrank = raw["after"][:, 0, 2] < area_kept_min * raw["before"][:, 0, 2]
    kinds = dict(event_split=raw["split"], event_lost=~still_there, event_shrank=still_there & shrank)
    bad = raw["split"] | ~still_there | shrank                         # 这一步出了事
    out = dict(survived=np.zeros(shape, bool), change_ln=np.full(shape, np.nan), move_first_um=np.full((*shape, 2), np.nan),
               move_all_um=np.full((*shape, 2), np.nan), event=np.zeros(shape, bool), event_first=np.zeros(shape, bool), steps=np.zeros(shape, int),
               rows=np.full((*shape, steps), -1), path=np.full((*shape, steps), np.nan), **{name: np.zeros(shape, bool) for name in kinds})
    inside_before, inside_after = x["before_inside"][:, 0].numpy(), x["after_inside"][:, 0].numpy()
    for where, chain in chains.items():
        first, last = chain[0], chain[-1]
        out["steps"][where] = len(chain)
        out["rows"][where][:len(chain)] = chain
        out["path"][where][:len(chain)] = np.where(still_there[chain], ratio_ln(inside_after[chain]) - ratio_ln(inside_before[first]), np.nan)
        out["survived"][where] = len(chain) == steps and still_there[last]
        out["event"][where], out["event_first"][where] = bad[chain].any(), bad[first]
        for name, flags in kinds.items():
            out[name][where] = flags[chain].any()
        if still_there[first]:
            out["move_first_um"][where] = inside_after[first, :2] - inside_before[first, :2]
        if out["survived"][where]:
            out["change_ln"][where] = ratio_ln(inside_after[last]) - ratio_ln(inside_before[first])
            out["move_all_um"][where] = inside_after[last, :2] - inside_before[first, :2]
    out["failed"] = ~out["survived"] | out["event"]
    return out


def padded(x, chains, steps):
    """让每个保持段都正好 steps 步：真实的保持段不够长的，后面用它最后一条样本补（近邻和旋钮不变，上一步的旋钮也换成这一步的，
    声阱已开几步接着数）。返回（后面接上了这些补的样本的 x, 每段 steps 个样本序号的列表（顺序同 chains））。"""
    source, held, rows = [], [], []
    count = len(x["tone"])
    for chain in chains:
        short = steps - len(chain)
        rows.append(list(chain) + list(range(count + len(source), count + len(source) + short)))
        source += [chain[-1]] * short
        held += list(range(len(chain), steps))
    pick = torch.as_tensor(source, dtype=torch.long)
    extra = {name: values[pick].clone() for name, values in x.items()}
    extra["last_tone"], extra["last_knobs"] = extra["tone"].clone(), extra["knobs"].clone()
    extra["has_history"][:] = True
    extra["held_steps"] = torch.as_tensor(held, dtype=x["held_steps"].dtype)
    return {name: torch.cat([values, extra[name]]) for name, values in x.items()}, rows


def choose(score, allowed):
    """每个起点在 allowed（起点 × 候选）的候选里取 score（起点 × 候选；空值的不参加）最大的：候选号（起点）；没有可取的起点是 −1。"""
    masked = np.where(allowed & ~np.isnan(score), score, -np.inf)
    return np.where(np.isfinite(masked.max(1)), masked.argmax(1), -1)


def taken(values, pick, missing):
    """每个起点挑中的那个候选的数：values（起点 × 候选）、pick（起点；−1 = 没有挑）→（起点）；没有挑的填 missing。"""
    return np.where(pick >= 0, values[np.arange(len(pick)), np.maximum(pick, 0)], missing)


def weighted(values, times):
    """按起点加权的平均（values 的第一维是起点，可以有空值，空值不算）。"""
    weight = np.broadcast_to(np.reshape(times, (-1,) + (1,) * (values.ndim - 1)), values.shape) * ~np.isnan(values)
    return np.nansum(values * weight) / weight.sum()


def ranked_first(score, bad):
    """一个分数把出事的排在前面的本事：随便取一个出事的、一个没出事的，出事的那个分数更高的概率（一样高算一半）。"""
    rank = rankdata(score)
    return float((rank[bad].sum() - bad.sum() * (bad.sum() + 1) / 2) / (bad.sum() * (~bad).sum()))


def main(config_json, states_json, data_dir, out_dir):
    cfg = json.loads(Path(config_json).read_text())
    t, steps = cfg["test"], cfg["hold"]["steps"]
    states = json.loads(Path(states_json).read_text())["states"]
    candidates = sorted(t["shape_candidates"] + t["move_candidates"])
    column = {candidate: k for k, candidate in enumerate(candidates)}
    shape = (len(states), len(candidates))
    threshold = json.loads(Path(t["levels_json"]).read_text())["range_threshold"]
    edge = clumps.LEVEL_EDGES[0]

    # 模型的数：三个种子各连推一次、各抽样连推，再合抽
    said, moved, draws, pieces, gone, paths, draw_paths, seeds = [], [], [], [], [], [], [], []
    for model_dir in t["model_dirs"]:
        model, model_cfg, _ = load_model(Path(model_dir))
        model_cfg, _ = check.scoped(model_cfg, t["largest_fraction_min"])
        torch.set_num_threads(model_cfg["training"]["threads"])
        loaded = data.load(data_dir, model_cfg)
        x, raw = loaded["x"], loaded["data"]
        chains = fork_chains(raw, loaded["rows"]["test"], states, column)
        where = tuple(np.array(list(chains)).T)                          # 有保持段的分叉在（起点 × 候选）的表里的位置
        first = np.array([chain[0] for chain in chains.values()])
        start = ratio_ln(x["before_inside"][first, 0]).numpy()
        x_all, rows = padded(x, list(chains.values()), steps)
        with torch.no_grad():
            end, complete, path = roll(model, x_all, rows)
            out = model(data.take(x_all, torch.as_tensor(first)))
        k = model.levels.config["training"]["seed"]
        one = dict(said=np.full(shape, np.nan), moved=np.full((*shape, 2), np.nan), draws=np.full((*shape, COPIES), np.nan),
                   pieces=np.full(shape, np.nan), gone=np.full(shape, np.nan))
        one["said"][where] = np.where(complete, ratio_ln(end) - start, np.nan)
        one["moved"][where] = path[:, 0, :2] - x["before_inside"][first, 0, :2].numpy()
        one["draws"][where], drawn = sampled(model, x_all, rows, start, DRAW_SEEDS["test"] + k)
        one_path, one_drawn = np.full((*shape, steps), np.nan), np.full((*shape, COPIES, steps), np.nan, np.float32)
        one_path[where], one_drawn[where] = ratio_ln(path) - start[:, None], drawn
        paths.append(one_path)
        draw_paths.append(one_drawn)
        seeds.append(k)
        one["pieces"][where] = out["presence"].sigmoid().sum(1).numpy() - 1.0
        one["gone"][where] = 1.0 - out["alive"].sigmoid().numpy()
        for kept, name in ((said, "said"), (moved, "moved"), (draws, "draws"), (pieces, "pieces"), (gone, "gone")):
            kept.append(one[name])
        print("model", model_dir, "holds", len(chains), "padded", sum(len(chain) < steps for chain in chains.values()), flush=True)
    true = truth(x, raw, chains, shape, steps, t["area_kept_min"])
    said = np.stack(said)
    answered = ~np.isnan(said).any(0)
    model_change = np.where(answered, said.mean(0), np.nan)
    model_move = np.stack(moved).mean(0)
    flat = [dict(level_draws=one.reshape(-1, one.shape[-1])) for one in draws]
    probabilities, counted = (values.reshape(*shape, *values.shape[1:]) for values in pool(flat, "level_draws"))   # 没有保持段的分叉不算
    in_range = (scores(probabilities.reshape(-1, clumps.LEVELS)) <= threshold).reshape(*shape, clumps.LEVELS) & counted[..., None]
    level = clumps.elongation_level(np.where(true["survived"], true["change_ln"], 0.0))

    # 四种挑法
    shape_set = np.isin(candidates, t["shape_candidates"])[None].repeat(shape[0], 0)
    move_columns = [column[candidate] for candidate in t["move_candidates"]]
    long = np.array([one["long"] for one in states])
    every = np.arange(shape[0])
    success = dict(longer=true["survived"] & (true["change_ln"] >= edge), rounder=true["survived"] & (true["change_ln"] <= -edge))
    sign, hand, used = dict(longer=1.0, rounder=-1.0), dict(longer=column[t["hand_longer"]], rounder=column[t["hand_rounder"]]), dict(longer=np.ones(shape[0], bool), rounder=long)
    resample = lambda statistic, keep: check.resample(statistic, every[keep], np.random.default_rng(0), t["bootstraps"])
    goals, picks = {}, {}
    for goal in ("longer", "rounder"):
        keep = used[goal]
        pick = choose(sign[goal] * model_change, shape_set & answered)
        picks[goal] = pick
        got = dict(model=taken(success[goal], pick, False)[keep].astype(float), hand=success[goal][keep, hand[goal]].astype(float),
                   random=success[goal][keep][:, shape_set[0]].mean(1), best=success[goal][keep][:, shape_set[0]].any(1).astype(float))

        def statistic(times, got=got):
            mean = {name: np.average(values, weights=times) for name, values in got.items()}
            return dict(mean, model_minus_random=mean["model"] - mean["random"], model_minus_hand=mean["model"] - mean["hand"],
                        best_minus_model=mean["best"] - mean["model"])

        goals[goal] = dict(states=int(keep.sum()), states_without_a_pick=int((pick[keep] < 0).sum()),
                           picked=np.bincount(np.array(candidates)[pick[keep][pick[keep] >= 0]], minlength=max(candidates) + 1).tolist(),
                           **resample(statistic, keep))

    # 搬运：四个目标方向各算一次，量第 1 步真实位移在目标方向上走了几微米
    along_true = np.stack([true["move_first_um"][:, move_columns] @ aim for aim in AIMS], axis=1)       # 起点 × 目标方向 × 搬运的候选
    along_model = np.stack([model_move[:, move_columns] @ aim for aim in AIMS], axis=1)
    move_pick = np.stack([choose(along_model[:, d], answered[:, move_columns]) for d in range(len(AIMS))], axis=1)
    picks["move"] = np.where(move_pick >= 0, np.array(t["move_candidates"])[np.maximum(move_pick, 0)], -1)
    reach = dict(model=np.stack([taken(along_true[:, d], move_pick[:, d], np.nan) for d in range(len(AIMS))], axis=1),
                 hand=np.stack([along_true[:, d, d] for d in range(len(AIMS))], axis=1), random=np.nanmean(along_true, axis=2),
                 best=np.nanmax(along_true, axis=2))

    def reached(times):
        mean = {name: weighted(values, times) for name, values in reach.items()}
        return dict(mean, model_minus_random=mean["model"] - mean["random"], model_minus_hand=mean["model"] - mean["hand"],
                    best_minus_model=mean["best"] - mean["model"])

    move = dict(states=shape[0], directions=len(AIMS), picks_without_a_true_move=int(np.isnan(reach["model"]).sum()),
                picked_the_candidate_aimed_that_way=float(np.mean(move_pick == np.arange(len(AIMS)))), **resample(reached, np.ones(shape[0], bool)))

    # 安全：没撑到最后一步或出了事的比例，模型挑（变长、变圆合起来）− 随便挑
    failed = true["failed"].astype(float)
    fail_random = failed[:, shape_set[0]].mean(1)
    fail_pick = {goal: taken(failed, picks[goal], 1.0) for goal in ("longer", "rounder")}

    def safety(times):
        weight = np.concatenate([times, times * long])
        mean = lambda values: np.average(values, weights=weight)
        model_rate, random_rate = mean(np.concatenate([fail_pick["longer"], fail_pick["rounder"]])), mean(np.concatenate([fail_random, fail_random]))
        return dict(model=model_rate, random=random_rate, model_minus_random=model_rate - random_rate)

    safe = resample(safety, np.ones(shape[0], bool))
    criteria = {
        "2_shape": dict(longer=goals["longer"]["model_minus_random"], rounder=goals["rounder"]["model_minus_random"],
                        passed=bool(goals["longer"]["model_minus_random"]["low"] > 0 and goals["rounder"]["model_minus_random"]["low"] > 0)),
        "3_move": dict(model_um=move["model"], passed=bool(move["model"]["low"] > 0)),
        "4_safety": dict(model_minus_random=safe["model_minus_random"], passed=bool(safe["model_minus_random"]["low"] <= 0))}

    # 只报告的
    median = lambda values: float(np.nanmedian(values)) if (~np.isnan(values)).any() else None
    per_candidate = []
    for candidate, k in column.items():
        row = dict(candidate=candidate, holds=int((true["steps"][:, k] > 0).sum()), survived=float(true["survived"][:, k].mean()),
                   event=float(true["event"][:, k].mean()), failed=float(true["failed"][:, k].mean()),
                   events_by_kind=dict(split=float(true["event_split"][:, k].mean()), lost=float(true["event_lost"][:, k].mean()),
                                       shrank=float(true["event_shrank"][:, k].mean())),
                   ended_early_with_the_cluster_still_there=float(((true["steps"][:, k] > 0) & (true["steps"][:, k] < steps) & ~true["event_lost"][:, k]).mean()),
                   change_ln_median=dict(long=median(true["change_ln"][long, k]), round=median(true["change_ln"][~long, k])),
                   longer_success=float(success["longer"][:, k].mean()), rounder_success_long_states=float(success["rounder"][long, k].mean()),
                   model_change_ln_median=dict(long=median(model_change[long, k]), round=median(model_change[~long, k])))
        if candidate in t["move_candidates"]:
            aim = AIMS[t["move_candidates"].index(candidate)]
            row.update(toward_aim_first_step_um=median(true["move_first_um"][:, k] @ aim), toward_aim_all_steps_um=median(true["move_all_um"][:, k] @ aim),
                       toward_aim_first_step_share=float(np.nanmean(true["move_first_um"][:, k] @ aim > 0)))
        per_candidate.append(row)

    both = shape_set & answered & true["survived"]                       # 模型有答案、真实里也撑到了的变形候选
    orders, pairs_right, pairs_all = [], 0, 0
    for s in range(shape[0]):
        k = np.flatnonzero(both[s])
        if len(k) >= 3:
            orders.append(spearmanr(model_change[s, k], true["change_ln"][s, k])[0])
        a, b = np.meshgrid(k, k, indexing="ij")
        apart = (true["change_ln"][s, a] - true["change_ln"][s, b]) >= t["pair_gap_ln"]
        pairs_all += int(apart.sum())
        pairs_right += int((apart & (model_change[s, a] > model_change[s, b])).sum())
    picked = lambda values, goal: taken(values, picks[goal], np.nan)[used[goal]]
    over = model_change - true["change_ln"]
    covered = np.where(true["survived"] & counted, np.take_along_axis(in_range, level[..., None], -1)[..., 0].astype(float), np.nan)
    cautious = {}
    for goal, side in (("longer", slice(3, None)), ("rounder", slice(0, 2))):
        other = np.ones(clumps.LEVELS, bool)
        other[side] = False
        sure = shape_set & answered & in_range[..., side].any(-1) & ~in_range[..., other].any(-1)
        pick = choose(sign[goal] * model_change, sure)[used[goal]]
        won = taken(success[goal][used[goal]], pick, False)
        cautious[goal] = dict(states=int(used[goal].sum()), states_with_a_pick=int((pick >= 0).sum()), successes=int(won[pick >= 0].sum()),
                              success_rate_of_picks=float(won[pick >= 0].mean()) if (pick >= 0).any() else None)
    m, r = model_move[:, move_columns].reshape(-1, 2), true["move_first_um"][:, move_columns].reshape(-1, 2)
    clear = np.hypot(*r.T) > check.MOVED_UM
    cosine = (m[clear] * r[clear]).sum(1) / (np.hypot(*m[clear].T) * np.hypot(*r[clear].T) + 1e-12)
    scored = (true["steps"] > 0) & ~np.isnan(np.stack(pieces)).any(0)
    risk = {}
    for name, values in (("pieces", np.stack(pieces).mean(0)), ("gone", np.stack(gone).mean(0))):
        risk[name] = dict(event_first_step=ranked_first(values[scored], true["event_first"][scored]), failed=ranked_first(values[scored], true["failed"][scored]))
    reported = dict(
        per_candidate=per_candidate,
        ranking=dict(states=len(orders), rank_correlation_mean=float(np.mean(orders)), pairs=pairs_all, pairs_right=float(pairs_right / pairs_all)),
        optimism=dict(all_candidates=float(np.nanmean(over[shape_set])), picked_longer=float(np.nanmean(picked(over, "longer"))),
                      picked_rounder=float(np.nanmean(picked(over, "rounder")))),
        range_coverage=dict(all_holds=float(np.nanmean(covered)), holds=int((~np.isnan(covered)).sum()),
                            picked=float(np.nanmean(np.concatenate([picked(covered, "longer"), picked(covered, "rounder")]))),
                            picked_holds=int((~np.isnan(np.concatenate([picked(covered, "longer"), picked(covered, "rounder")]))).sum())),
        cautious=cautious,
        move_prediction=dict(holds=int(clear.sum()), moved_um=check.MOVED_UM, direction_cosine_mean=float(cosine.mean()),
                             length_ratio_median=float(np.median(np.hypot(*m[clear].T) / np.hypot(*r[clear].T)))),
        risk=dict(holds=int(scored.sum()), with_an_event_first_step=int(true["event_first"][scored].sum()), failed=int(true["failed"][scored].sum()), **risk))

    record = dict(config=cfg, states_json=str(states_json), data_dir=str(data_dir), range_threshold=threshold, level_edges=list(clumps.LEVEL_EDGES),
                  states=shape[0], long_states=int(long.sum()),
                  candidates=candidates, forks=int(shape[0] * shape[1]), holds=int((true["steps"] > 0).sum()), holds_padded=int(((true["steps"] > 0) & (true["steps"] < steps)).sum()),
                  survived=int(true["survived"].sum()), model_answered=int(answered.sum()), criteria=criteria, goals=goals, move=move, safety=safe, reported=reported)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "FORK_TEST.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    np.savez_compressed(
        out_dir / "FORK_TEST.npz", candidates=np.array(candidates), long=long, seed=np.array([one["seed"] for one in states]),
        step=np.array([one["step"] for one in states]), hold_steps=true["steps"], survived=true["survived"], true_change_ln=true["change_ln"], true_level=level,
        true_move_first_um=true["move_first_um"], true_move_all_um=true["move_all_um"], event=true["event"], event_first=true["event_first"], failed=true["failed"],
        event_split=true["event_split"], event_lost=true["event_lost"], event_shrank=true["event_shrank"],
        said_ln=said, answered=answered, model_change_ln=model_change, model_move_first_um=model_move, probabilities=probabilities, counted=counted,
        in_range=in_range, risk_pieces=np.stack(pieces).mean(0), risk_gone=np.stack(gone).mean(0), pick_longer=np.where(picks["longer"] >= 0, np.array(candidates)[np.maximum(picks["longer"], 0)], -1),
        pick_rounder=np.where(picks["rounder"] >= 0, np.array(candidates)[np.maximum(picks["rounder"], 0)], -1), pick_move=picks["move"])
    np.savez_compressed(out_dir / "FORK_PATHS.npz", candidates=np.array(candidates), rows=true["rows"], true_path=true["path"], model_path=np.stack(paths),
                        draw_path=np.stack(draw_paths), seeds=np.array(seeds))
    print(json.dumps(dict(criteria=criteria, goals=goals, move=move, safety=safe), indent=1, ensure_ascii=False))


def main_path(raw, seed, step, steps):
    """样本文件 raw 里，运行 seed 第 step 步画面里最大的团（clump = 0）按“它变成的最大的团”一步一步往后跟，最多 steps 步：
    一串样本序号（主要的团没了、或者它变成的团不在下一步面积最大的几个里，就停）。"""
    mine = np.flatnonzero(raw["seed"] == seed)
    where = {(int(raw["step"][i]), int(raw["before_id"][i, 0])): int(i) for i in mine}
    rows = [int(i) for i in mine if raw["step"][i] == step and raw["clump"][i] == 0]
    while rows and len(rows) < steps and raw["after_mask"][rows[-1], 0] and not raw["lost"][rows[-1]]:
        following = where.get((int(raw["step"][rows[-1]]) + 1, int(raw["after_id"][rows[-1], 0])))
        if following is None:
            break
        rows.append(following)
    return rows


def same(config_json, states_json, data_dir, out_json):
    """判据 1（见本文件开头）：“原样”的分叉和原来那条运行走出同样的结果吗。"""
    cfg = json.loads(Path(config_json).read_text())
    steps, data_dir = cfg["hold"]["steps"], Path(data_dir)
    old = dict(np.load(Path(cfg["states"]["data_dir"]) / cfg["states"]["sample_file"]))
    new = dict(np.load(data_dir / cfg["states"]["sample_file"]))
    ratio = lambda numbers: np.log(numbers[3] / numbers[4])
    rows = []
    for state, one in enumerate(json.loads(Path(states_json).read_text())["states"]):
        if one["candidates"][-1] is not None:
            continue
        ident, step = one["seed"] + FORK_STRIDE * len(one["candidates"]), one["step"]
        config = json.loads((Path(one["run_folder"]) / "RUN.json").read_text())["config"]
        per_step = round(config["knobs"]["step_s"] / config["simulation"]["fixed_step_s"]) // config["simulation"]["save_every_steps"]
        frames = (step + steps) * per_step + 1
        was = np.load(Path(one["run_folder"]) / "trajectory.npz")["positions_m"][:frames]
        now = np.load(data_dir / "runs" / f"run_{ident:06d}" / "trajectory.npz")["positions_m"][:frames]
        row = dict(state=state, seed=one["seed"], step=step, frames=[len(was), len(now)], identical=bool(len(was) == len(now) and np.array_equal(was, now, equal_nan=True)))
        if not row["identical"] and len(was) == len(now):
            differs = np.flatnonzero([not np.array_equal(a, b, equal_nan=True) for a, b in zip(was, now)])
            apart = np.linalg.norm(now[step * per_step:] - was[step * per_step:], axis=-1)
            row.update(first_frame_differing=int(differs[0]), fork_starts_at_frame=step * per_step,
                       largest_difference_um=float(np.nanmax(apart) * 1e6) if np.isfinite(apart).any() else None)
        a, b = main_path(old, one["seed"], step, steps), main_path(new, ident, step, steps)
        row["main_steps"] = [len(a), len(b)]
        if len(a) == len(b) and a:
            end_a, end_b = old["after"][a[-1], 0], new["after"][b[-1], 0]
            change_a, change_b = ratio(end_a) - ratio(old["before"][a[0], 0]), ratio(end_b) - ratio(new["before"][b[0], 0])
            # 两边的主团都在这一段的末尾没了（没有长宽可算）时，两边一样，差记 0
            row.update(main_end_apart_um=float(np.hypot(*(end_a[:2] - end_b[:2]))),
                       main_change_apart_ln=0.0 if np.isnan(change_a) and np.isnan(change_b) else float(abs(change_a - change_b)))
        row["main_agrees"] = bool(row.get("main_end_apart_um", np.inf) < POSITION_UM and row.get("main_change_apart_ln", np.inf) < CHANGE_LN)
        different = []
        for k in range(step, step + steps):
            was_rows, now_rows = np.flatnonzero((old["seed"] == one["seed"]) & (old["step"] == k)), np.flatnonzero((new["seed"] == ident) & (new["step"] == k))
            different.append(not (len(was_rows) == len(now_rows) and all(np.array_equal(old[name][was_rows], new[name][now_rows]) for name in SAMPLE_COLUMNS)))
        row.update(steps_with_different_samples=int(sum(different[:-1])), last_step_samples_differ=bool(different[-1]))
        rows.append(row)
    identical, agree = sum(row["identical"] for row in rows), sum(row["main_agrees"] for row in rows)
    largest = [row["largest_difference_um"] for row in rows if row.get("largest_difference_um") is not None]
    record = dict(states=len(rows), positions_identical=identical, largest_difference_um=max(largest) if largest else 0.0,
                  main_agrees=agree, main_agrees_share=agree / len(rows), tolerance=dict(position_um=POSITION_UM, change_ln=CHANGE_LN, share=SHARE),
                  states_with_different_samples_before_the_last_step=sum(row["steps_with_different_samples"] > 0 for row in rows),
                  states_with_different_samples_at_the_last_step=sum(row["last_step_samples_differ"] for row in rows),
                  passed=bool(identical == len(rows) or agree / len(rows) >= SHARE), per_state=rows)
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({name: value for name, value in record.items() if name != "per_state"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    dict(same=same, score=main)[sys.argv[1]](*sys.argv[2:6])
