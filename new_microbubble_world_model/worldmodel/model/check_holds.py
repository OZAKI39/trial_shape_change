"""整段往后推的检验：在测试运行的声阱保持段上，让模型从真实的起点出发、踩着自己的答案连着往后推，
看它说的"这一段里长宽比变了多少"和真实的像不像。只用于"主要的团 + 近邻"的模型。

用法（在本工程根目录，用带 PyTorch 的环境，见 README）：
    python -m worldmodel.model.check_holds MODEL_DIR DATA_DIR [--largest-fraction-min 数]
写出 MODEL_DIR/CHECK_HOLDS.json（各项总数）和 MODEL_DIR/CHECK_HOLDS.npz（每个保持段的数，画图和模型之间配对比较用）。
模型按 shape_net.load_model 读（组合模型也一样往后推）。给了 --largest-fraction-min 时（2026-12-17 起）只用这个范围里的测试样本
（check.scoped），写 CHECK_HOLDS_SCOPE.json、CHECK_HOLDS_SCOPE.npz，不覆盖原来的；不给就按模型自己存的配置。

为什么要有这一项：一步里长宽比只变百分之一二，和画面跟踪的误差一样大，一步的"变长还是变圆"答对率很大一部分在量噪声；
一个保持段里声阱不变，变化一步一步累积，噪声不累积。规划器用模型时也是连着往后推好几步。

保持段怎样取（holds；只用测试运行）：
    起点 = 设计步（step_class = 1）、高音调的保持段（high_tone_hold = 1）、声阱对着主要的团（target_slot = 0）、
           保持段的第 0 步（hold_step = 0）的样本。
    往后接：同一条运行里下一步、同样是"高音调的设计步、声阱对着主要的团"、主要的团就是这一步以后主要的团（下一条的 before_id[0]
           = 这一条的 after_id[0]）的那条样本，hold_step 要正好加 1。主要的团没了（一步以后找不到，或者 lost 为真）、或者接不上，就停。
           一步里可以有几条样本都算"声阱对着主要的团"（声阱对准的粒子分在几个团里，每条样本只在自己的四个团里比），
           按团的编号接，一段就一直跟着同一个团（2026-12-18 起；之前按（运行, 第几步）接、同一步只留最后一条，有的段半路换了团）。
    起点和往后接的每一步都只从这次检验用的测试样本里取：带范围检验时，从"已经分散"的状态开始的样本不在里面，保持段在那里断开。
    只留接上 MIN_STEPS 步以上、最后一步以后主要的团还在的保持段。
    真实的整段变化 = ln（最后一步以后的长 ÷ 宽）− ln（第一步之前的长 ÷ 宽）；"以后的"取主要的团变成的最大的那个团。

模型怎样往后推（roll）：
    第一步的起点用真实的。之后每一步：旋钮、近邻和声阱已开几步（held_steps，动作的一部分，见 data.py）取这一步样本里真实的；
    主要的团换成模型上一步的答案
    （算答案的格子里面积最大的那个；哪些格子算答案按 net.answered）；"上一步挪了多少"= 答的位置 − 原样的位置；
    模型带形状历史时，形状历史 = 答的形状 − 原样的形状（check.own_main_start）；声场在模型说的位置上现算（net.py）；
    "混进来了没有"按模型自己的把握。
    某一步模型一个答案都没有：这个保持段记成"没有答案"，单独数，不进下面的统计。
    模型的整段变化 = ln（最后一步答的长 ÷ 宽）− ln（第一步之前的长 ÷ 宽）。

记下的数（带区间的：把有保持段的测试运行整条整条地有放回重抽，取中间 95 %，同 check.resample）：
    rank_correlation       模型的整段变化和真实的整段变化的排序相关（Spearman）。形状的主要指标
    error_ln、no_change_error_ln   整段变化差多少（对数）的中位数：模型的、"猜它不动"的（猜它不动 = 变化是 0）
    same_side、truly_longer、says_longer   变长还是变圆说对的占几成，真实变长的占几成，模型说变长的占几成（只报告，分不出好坏）
    end_position_error_um  保持段结束时的位置误差（2026-12-17 起）：模型往后推到最后一步答的位置和真实位置（最后一步以后主要的团
                           变成的最大的那个团）相距多少微米，取中位数。形状换了以后连推时位置会不会跟着变，看这个数
    by_kind                三种声阱（线形、转过去的线形、点形）各有几段，真实的、模型的整段变化各自的中位数

按档次（2026-12-18 起，CHECK_HOLDS*.json 的 levels；原有的各项不变）。档 = clumps.elongation_level（整段长宽比的变化分五档）：
    edges、holds_by_level        五档的界线；训练、验证、测试运行的保持段（取法同上）真实的档各有几段
    base_probabilities           基础概率 = 训练运行的保持段里各档的比例（概率比不比它准，见下面和 check_levels）
    level_accuracy、level_difference、reversed（带区间）   测试段上真实的档对模型连推一次得到的档：同档的比例、档号之差的绝对值的平均、
                                 弄反的比例（真实是第 0、1 档而模型说第 3、4 档，或者反过来）
    unchanged_accuracy、unchanged_difference              对照：永远答"基本不变"（第 2 档）的同样两个数（弄反的比例是 0）
  有档次头的模型（shape_net.load_model 接上了 level_head.pt）另做抽样连推：每个保持段复制 COPIES 份，打开 draw_aspect，按上面的 roll
  连推到段尾，每份每一步各抽一次；随机数的种子 = DRAW_SEEDS（测试段、验证段）+ 档次头的随机数种子 k。连推中途答不出团的那份不算；
  一段里一半以上的份答不出，这一段就不算。这个种子的档次概率 = (n_j + 0.5) ÷ (N + 2.5)（level_probabilities；n_j = 落在第 j 档的份数，
  N = 答得出的份数）。
    probabilities（带区间）      测试段上的五档对数损失、"至少变长"（第 3、4 档）的 Brier 分数，基础概率的同样两个数，两者之差，
                                 "最可能的一档"的答对率（probability_scores；只报告，判据看 check_levels 的合抽）
    validation                   验证运行的保持段（取法同上，只是起点和往后接的每一步从验证样本里取）有几段，一次连推有答案的、
                                 抽样以后算的各几段；验证段只给 check_levels 定档次范围用，原有的各项指标仍只用测试段
  CHECK_HOLDS*.npz 另存（只有有档次头的模型）：level_probabilities（测试段 × 5，不算的段是空值）、level_draws（测试段 × COPIES，每份的整段
  变化，答不出的是空值）、level_base_probabilities；验证段的 val_level_draws。
验证段连推一次的结果（2026-12-19 起，有没有档次头都存进 CHECK_HOLDS*.npz；compare_holds 拿它在验证段上再比一遍）：val_first_row
  （每段第一条样本的序号）、val_seed（每段在哪条运行）、val_true_change_ln、val_model_change_ln（真实的、模型连推一次的整段变化）、
  val_answered（是不是每一步都有答案）。JSON 里的各项不变。
"""

import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from . import check, clumps, data
from .check_by_tag import KINDS
from .data import DESIGNED
from .net import answered
from .shape_net import load_model

MIN_STEPS = 4                # 接上这么多步以上的保持段才算
LN_LENGTH, LN_WIDTH = 3, 4   # 网络里一个团的 9 个数（clumps.INSIDE）里 ln 长、ln 宽是第几个
COPIES = 100                 # 抽样连推时每个保持段复制几份
DRAW_SEEDS = dict(test=100, validation=200)   # 抽样的随机数种子 = 这个数 + 档次头的随机数种子 k


def followed(raw, rows):
    """每个起点（见本文件开头"保持段怎样取"）往后接到接不上为止：每一段是一串样本序号（一步一条，从保持段的第 0 步起），
    不管接上了几步、最后一步以后主要的团还在不在。holds 从里面留够长、最后还在的；分叉检验（planner/fork_test.py）要全部的。
    raw：样本文件的内容；rows：用哪些样本的序号（起点和往后接的每一步都只从这里面取）。"""
    aimed = (raw["step_class"] == DESIGNED) & (raw["high_tone_hold"] == 1) & (raw["target_slot"] == 0)
    still_there = raw["after_mask"][:, 0] & ~raw["lost"]
    # （运行, 第几步, 主要的团的编号）→ 声阱对着主要的团的那条样本
    where = {(int(raw["seed"][i]), int(raw["step"][i]), int(raw["before_id"][i, 0])): int(i) for i in rows[aimed[rows]]}
    found = []
    for first in rows[aimed[rows] & (raw["hold_step"][rows] == 0)]:
        steps = [int(first)]
        while still_there[steps[-1]]:
            now = steps[-1]
            following = where.get((int(raw["seed"][now]), int(raw["step"][now]) + 1, int(raw["after_id"][now, 0])))
            if following is None or raw["hold_step"][following] != raw["hold_step"][now] + 1:
                break
            steps.append(following)
        found.append(np.array(steps))
    return found


def holds(raw, rows):
    """测试运行里的保持段：每一段是一串样本序号（一步一条，从保持段的第 0 步起）。raw：样本文件的内容；
    rows：这次检验用的测试样本的序号（起点和往后接的每一步都只从这里面取）。"""
    still_there = raw["after_mask"][:, 0] & ~raw["lost"]
    return [chain for chain in followed(raw, rows) if len(chain) >= MIN_STEPS and still_there[chain[-1]]]


def ratio_ln(inside):
    """ln（长 ÷ 宽）；inside：（…, 9）网络里一个团的数。"""
    return inside[..., LN_LENGTH] - inside[..., LN_WIDTH]


def ends(x, chains):
    """保持段的两头 →（第一条样本的序号, 最后一条的序号, 第一步之前的 ln(长/宽), 最后一步以后主要的团变成的最大的那个团（段 × 9）,
    真实的整段变化）。"""
    first, last = np.array([chain[0] for chain in chains]), np.array([chain[-1] for chain in chains])
    start = ratio_ln(x["before_inside"][first, 0]).numpy()
    end = x["after_inside"][last, 0].numpy()
    return first, last, start, end, ratio_ln(end) - start


def level_numbers(true, said):
    """真实的、模型的整段变化（各一串）→ 按档次的三个指标，和"永远答基本不变"的对照（见本文件开头）。"""
    t, s = clumps.elongation_level(true), clumps.elongation_level(said)
    return dict(level_accuracy=np.mean(t == s), level_difference=np.mean(np.abs(t - s)),
                reversed=np.mean(((t <= 1) & (s >= 3)) | ((t >= 3) & (s <= 1))),
                unchanged_accuracy=np.mean(t == 2), unchanged_difference=np.mean(np.abs(t - 2)))


def level_record(true, said, seed):
    """每一步都有答案的保持段：真实的、模型的整段变化，每段在哪条运行 → level_numbers 的各项，带区间（把运行整条重抽，同 check.resample，
    随机数从 0 开始）。画图的程序（figures.field seeds）也用它，从别的模型存着的 CHECK_HOLDS*.npz 算。"""
    return check.resample(lambda times: level_numbers(np.repeat(true, times), np.repeat(said, times)), seed, np.random.default_rng(0))


def level_probabilities(draws):
    """抽样连推的整段变化（段 × 份，答不出的是空值）→（五档的概率（段 × 5）= (n_j + 0.5) ÷ (N + 2.5), 答得出的份数 N（段））。
    几个种子合抽时把它们的份接在一起传进来（check_levels）。"""
    there = ~np.isnan(draws)
    level = clumps.elongation_level(np.where(there, draws, 0.0))
    counts = np.stack([((level == j) & there).sum(1) for j in range(clumps.LEVELS)], axis=1)
    return (counts + 0.5) / (there.sum(1) + 2.5)[:, None], there.sum(1)


def probability_scores(probabilities, base, true_level, times):
    """五档的概率（段 × 5）对真实的档（段）的几个数，times = 每段用几次（check.resample 给的）：
    log_loss       五档的对数损失：−ln（给真实那一档的概率）的平均
    brier          "至少变长"的 Brier 分数：（给第 3、4 档的概率之和 − 是否真的至少变长）² 的平均
    base_*、*_minus_base   基础概率 base（5 个数，每段都一样）的同样两个数，和"概率的 − 基础概率的"
    most_likely_accuracy   概率最大的那一档就是真实那一档的比例；unchanged_accuracy = 永远答"基本不变"的同一个比例"""
    hit, longer = probabilities[np.arange(len(true_level)), true_level], (true_level >= 3).astype(float)
    mean = lambda values: np.average(values, weights=times)
    log_loss, base_log_loss = mean(-np.log(hit)), mean(-np.log(base[true_level]))
    brier, base_brier = mean((probabilities[:, 3:].sum(1) - longer) ** 2), mean((base[3:].sum() - longer) ** 2)
    return dict(log_loss=log_loss, base_log_loss=base_log_loss, log_loss_minus_base=log_loss - base_log_loss,
                brier=brier, base_brier=base_brier, brier_minus_base=brier - base_brier,
                most_likely_accuracy=mean(probabilities.argmax(1) == true_level), unchanged_accuracy=mean(true_level == 2))


def roll(model, x, chains):
    """每个保持段让模型连着往后推。返回（模型说的最后一步以后的主要的团（段 × 9，网络里的 9 个数；没有答案的是空值）,
    每一段是不是每一步都有答案, 每一步以后模型答的主要的团（段 × 最多几步 × 9；没有答案的那一步和它以后的、段已经结束的是空值））。"""
    lengths = np.array([len(chain) for chain in chains])
    every = np.ones(len(chains), bool)
    said = np.full((len(chains), x["before_inside"].shape[-1]), np.nan)
    path = np.full((len(chains), lengths.max(), x["before_inside"].shape[-1]), np.nan)
    for k in range(lengths.max()):
        going = np.flatnonzero(every & (lengths > k))
        batch = data.take(x, torch.as_tensor(np.array([chains[h][k] for h in going])))
        if k:   # 主要的团换成模型上一步的答案
            keep = torch.as_tensor(np.searchsorted(before_going, going))
            batch.update(check.own_main_start(data.take(out, keep), present[keep], batch, data.take(before, keep)))
        out = model(batch)
        present, _ = answered(out)
        some = present.any(1).numpy()
        every[going[~some]] = False
        best = out["inside"][..., 2].masked_fill(~present, -torch.inf).argmax(dim=1)
        chosen = out["inside"][torch.arange(len(going)), best].numpy()
        path[going[some], k] = chosen[some]
        last = some & (lengths[going] == k + 1)
        said[going[last]] = chosen[last]
        before_going, before = going, batch
    return said, every, path


def sampled(model, x, chains, start, seed):
    """有档次头的组合模型抽样连推：每个保持段复制 COPIES 份，打开 draw_aspect（随机数取自种子为 seed 的 torch.Generator），按 roll 连推到段尾。
    start：每段第一步之前的 ln(长/宽)。返回（每份的整段变化（段 × COPIES；答不出的是空值）,
    每份每一步以后的变化（段 × COPIES × 最多几步；例子动画用，见 hold_paths））。"""
    model.draw_aspect = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        said_end, _, path = roll(model, x, [chain for chain in chains for _ in range(COPIES)])
    model.draw_aspect = None
    return (ratio_ln(said_end).reshape(len(chains), COPIES) - start[:, None],
            ratio_ln(path).reshape(len(chains), COPIES, -1) - start[:, None, None])


def main(model_dir, data_dir, largest_fraction_min=None):
    model_dir = Path(model_dir)
    model, cfg, _ = load_model(model_dir)
    cfg, suffix = check.scoped(cfg, largest_fraction_min)
    torch.set_num_threads(cfg["training"]["threads"])
    loaded = data.load(data_dir, cfg)
    x, raw = loaded["x"], loaded["data"]
    chains = holds(raw, loaded["rows"]["test"])
    first, last, start, end, true = ends(x, chains)
    with torch.no_grad():
        said_end, complete, _ = roll(model, x, chains)
    said = ratio_ln(said_end) - start
    apart_um = np.hypot(*(said_end[:, :2] - end[:, :2]).T)          # 保持段结束时模型答的位置离真实位置多远
    seed, kind = raw["seed"][first], raw["trap_kind"][first]

    def numbers(times):
        pairs = np.repeat(np.flatnonzero(complete), times)
        return dict(rank_correlation=spearmanr(said[pairs], true[pairs])[0], error_ln=np.median(np.abs(said[pairs] - true[pairs])),
                    no_change_error_ln=np.median(np.abs(true[pairs])), same_side=np.mean((said[pairs] > 0) == (true[pairs] > 0)),
                    truly_longer=np.mean(true[pairs] > 0), says_longer=np.mean(said[pairs] > 0),
                    end_position_error_um=np.median(apart_um[pairs]))

    record = dict(
        data_dir=str(Path(data_dir).resolve()), scope=cfg["data"].get("scope"), min_steps=MIN_STEPS, holds=len(chains), runs=int(len(np.unique(seed))),
        without_an_answer=int((~complete).sum()), steps_per_hold=dict(least=int(min(map(len, chains))), most=int(max(map(len, chains)))),
        all_holds=dict(truly_longer=float(np.mean(true > 0)), no_change_error_ln=float(np.median(np.abs(true)))),
        bootstraps=check.BOOTSTRAPS, **check.resample(numbers, seed[complete], np.random.default_rng(0)),
        by_kind={name: dict(holds=int((kind == k).sum()), with_an_answer=int((complete & (kind == k)).sum()),
                            true_change_ln_median=float(np.median(true[complete & (kind == k)])),
                            model_change_ln_median=float(np.median(said[complete & (kind == k)])))
                 for k, name in enumerate(KINDS) if (complete & (kind == k)).any()})

    # 按档次：基础概率取训练运行的保持段；测试段上模型连推一次得到的档
    val_chains = holds(raw, loaded["rows"]["validation"])
    by_level = lambda changes: np.bincount(clumps.elongation_level(changes), minlength=clumps.LEVELS).tolist()
    train_true = ends(x, holds(raw, loaded["rows"]["train"]))[-1]
    val_first, _, val_start, _, val_true = ends(x, val_chains)
    with torch.no_grad():
        val_said_end, val_complete, _ = roll(model, x, val_chains)
    base = np.bincount(clumps.elongation_level(train_true), minlength=clumps.LEVELS) / len(train_true)
    levels = dict(edges=list(clumps.LEVEL_EDGES), holds_by_level=dict(train=by_level(train_true), validation=by_level(val_true), test=by_level(true)),
                  base_probabilities=base.tolist(), **level_record(true[complete], said[complete], seed[complete]))
    extra = {}
    if getattr(model, "levels", None) is not None:   # 有档次头：测试段、验证段抽样连推，这个种子的档次概率
        k = model.levels.config["training"]["seed"]
        draws, _ = sampled(model, x, chains, start, DRAW_SEEDS["test"] + k)
        val_draws, _ = sampled(model, x, val_chains, val_start, DRAW_SEEDS["validation"] + k)
        probabilities, there = level_probabilities(draws)
        counted = np.flatnonzero(2 * there >= COPIES)
        true_level = clumps.elongation_level(true)
        levels["probabilities"] = dict(
            copies=COPIES, draw_seed=DRAW_SEEDS["test"] + k, holds_counted=int(len(counted)),
            **check.resample(lambda times: probability_scores(probabilities[counted], base, true_level[counted], times), seed[counted],
                             np.random.default_rng(0)))
        levels["validation"] = dict(holds=len(val_chains), with_an_answer=int(val_complete.sum()), draw_seed=DRAW_SEEDS["validation"] + k,
                                    holds_counted=int((2 * level_probabilities(val_draws)[1] >= COPIES).sum()))
        extra = dict(level_probabilities=np.where((2 * there >= COPIES)[:, None], probabilities, np.nan), level_draws=draws,
                     level_base_probabilities=base, val_level_draws=val_draws)
    record["levels"] = levels
    (model_dir / f"CHECK_HOLDS{suffix}.json").write_text(json.dumps(record, indent=1, ensure_ascii=False))
    np.savez_compressed(model_dir / f"CHECK_HOLDS{suffix}.npz", seed=seed, kind=kind, steps=np.array([len(chain) for chain in chains]), first_row=first,
                        last_row=last, start_ratio_ln=start, true_change_ln=true, model_change_ln=said, answered=complete,
                        end_position_error_um=apart_um, val_first_row=val_first, val_seed=raw["seed"][val_first], val_true_change_ln=val_true,
                        val_model_change_ln=ratio_ln(val_said_end) - val_start, val_answered=val_complete, **extra)
    print(json.dumps(record, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(*check.arguments())
