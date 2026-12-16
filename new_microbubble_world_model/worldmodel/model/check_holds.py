"""整段往后推的检验：在测试运行的声阱保持段上，让模型从真实的起点出发、踩着自己的答案连着往后推，
看它说的"这一段里长宽比变了多少"和真实的像不像。只用于"主要的团 + 近邻"的模型。

用法（在本工程根目录，用带 PyTorch 的环境，见 README）：
    python -m worldmodel.model.check_holds MODEL_DIR DATA_DIR
写出 MODEL_DIR/CHECK_HOLDS.json（各项总数）和 MODEL_DIR/CHECK_HOLDS.npz（每个保持段的数，画图和模型之间配对比较用）。

为什么要有这一项：一步里长宽比只变百分之一二，和画面跟踪的误差一样大，一步的"变长还是变圆"答对率很大一部分在量噪声；
一个保持段里声阱不变，变化一步一步累积，噪声不累积。规划器用模型时也是连着往后推好几步。

保持段怎样取（holds；只用测试运行）：
    起点 = 设计步（step_class = 1）、高音调的保持段（high_tone_hold = 1）、声阱对着主要的团（target_slot = 0）、
           保持段的第 0 步（hold_step = 0）的样本。
    往后接：同一条运行里下一步、同样是"高音调的设计步、声阱对着主要的团"的那条样本（一步里声阱只对着一个团，所以最多一条），
           hold_step 要正好加 1。主要的团没了（一步以后找不到，或者 lost 为真）、或者接不上，就停。
    只留接上 MIN_STEPS 步以上、最后一步以后主要的团还在的保持段。
    真实的整段变化 = ln（最后一步以后的长 ÷ 宽）− ln（第一步之前的长 ÷ 宽）；"以后的"取主要的团变成的最大的那个团。

模型怎样往后推（roll）：
    第一步的起点用真实的。之后每一步：旋钮和近邻取这一步样本里真实的；主要的团换成模型上一步的答案
    （算答案的格子里面积最大的那个；哪些格子算答案按 check.answered）；"上一步挪了多少"= 答的位置 − 原样的位置；
    模型带形状历史时，形状历史 = 答的形状 − 原样的形状（check.own_main_start）；声场在模型说的位置上现算（net.py）；
    "混进来了没有"按模型自己的把握。
    某一步模型一个答案都没有：这个保持段记成"没有答案"，单独数，不进下面的统计。
    模型的整段变化 = ln（最后一步答的长 ÷ 宽）− ln（第一步之前的长 ÷ 宽）。

记下的数（带区间的：把有保持段的测试运行整条整条地有放回重抽，取中间 95 %，同 check.resample）：
    rank_correlation       模型的整段变化和真实的整段变化的排序相关（Spearman）。形状的主要指标
    error_ln、no_change_error_ln   整段变化差多少（对数）的中位数：模型的、"猜它不动"的（猜它不动 = 变化是 0）
    same_side、truly_longer、says_longer   变长还是变圆说对的占几成，真实变长的占几成，模型说变长的占几成（只报告，分不出好坏）
    by_kind                三种声阱（线形、转过去的线形、点形）各有几段，真实的、模型的整段变化各自的中位数
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from . import check, data
from .check_by_tag import DESIGNED, KINDS
from .net import ResponseModel

MIN_STEPS = 4                # 接上这么多步以上的保持段才算
LN_LENGTH, LN_WIDTH = 3, 4   # 网络里一个团的 9 个数（clumps.INSIDE）里 ln 长、ln 宽是第几个


def holds(raw, rows):
    """测试运行里的保持段：每一段是一串样本序号（一步一条，从保持段的第 0 步起）。raw：样本文件的内容；rows：测试样本的序号。"""
    aimed = (raw["step_class"] == DESIGNED) & (raw["high_tone_hold"] == 1) & (raw["target_slot"] == 0)
    still_there = raw["after_mask"][:, 0] & ~raw["lost"]
    where = {(int(raw["seed"][i]), int(raw["step"][i])): int(i) for i in np.flatnonzero(aimed)}   # （运行, 第几步）→ 声阱对着主要的团的那条样本
    found = []
    for first in rows[aimed[rows] & (raw["hold_step"][rows] == 0)]:
        steps = [int(first)]
        while still_there[steps[-1]]:
            following = where.get((int(raw["seed"][steps[-1]]), int(raw["step"][steps[-1]]) + 1))
            if following is None or raw["hold_step"][following] != raw["hold_step"][steps[-1]] + 1:
                break
            steps.append(following)
        if len(steps) >= MIN_STEPS and still_there[steps[-1]]:
            found.append(np.array(steps))
    return found


def ratio_ln(inside):
    """ln（长 ÷ 宽）；inside：（…, 9）网络里一个团的数。"""
    return inside[..., LN_LENGTH] - inside[..., LN_WIDTH]


def roll(model, x, chains):
    """每个保持段让模型连着往后推。返回（模型说的最后一步以后的 ln（长 ÷ 宽）（段；没有答案的是空值）, 每一段是不是每一步都有答案）。"""
    lengths = np.array([len(chain) for chain in chains])
    answered = np.ones(len(chains), bool)
    said = np.full(len(chains), np.nan)
    for k in range(lengths.max()):
        going = np.flatnonzero(answered & (lengths > k))
        batch = data.take(x, torch.as_tensor(np.array([chains[h][k] for h in going])))
        if k:   # 主要的团换成模型上一步的答案
            keep = torch.as_tensor(np.searchsorted(before_going, going))
            batch.update(check.own_main_start(data.take(out, keep), present[keep], batch, data.take(before, keep)))
        out = model(batch)
        present, _ = check.answered(out)
        some = present.any(1).numpy()
        answered[going[~some]] = False
        best = out["inside"][..., 2].masked_fill(~present, -torch.inf).argmax(dim=1)
        ratio = ratio_ln(out["inside"][torch.arange(len(going)), best]).numpy()
        last = some & (lengths[going] == k + 1)
        said[going[last]] = ratio[last]
        before_going, before = going, batch
    return said, answered


def main(model_dir, data_dir):
    model_dir = Path(model_dir)
    saved = torch.load(model_dir / "model.pt", weights_only=True)
    cfg = saved["config"]
    torch.set_num_threads(cfg["training"]["threads"])
    loaded = data.load(data_dir, cfg)
    x, raw = loaded["x"], loaded["data"]
    model = ResponseModel(cfg, len(saved["tones_Hz"]))
    model.load_state_dict(saved["state"])
    model.eval()
    chains = holds(raw, loaded["rows"]["test"])
    first, last = np.array([chain[0] for chain in chains]), np.array([chain[-1] for chain in chains])
    start = ratio_ln(x["before_inside"][first, 0]).numpy()
    true = ratio_ln(x["after_inside"][last, 0]).numpy() - start
    with torch.no_grad():
        said, answered = roll(model, x, chains)
    said = said - start
    seed, kind = raw["seed"][first], raw["trap_kind"][first]

    def numbers(times):
        pairs = np.repeat(np.flatnonzero(answered), times)
        return dict(rank_correlation=spearmanr(said[pairs], true[pairs])[0], error_ln=np.median(np.abs(said[pairs] - true[pairs])),
                    no_change_error_ln=np.median(np.abs(true[pairs])), same_side=np.mean((said[pairs] > 0) == (true[pairs] > 0)),
                    truly_longer=np.mean(true[pairs] > 0), says_longer=np.mean(said[pairs] > 0))

    record = dict(
        data_dir=str(Path(data_dir).resolve()), min_steps=MIN_STEPS, holds=len(chains), runs=int(len(np.unique(seed))),
        without_an_answer=int((~answered).sum()), steps_per_hold=dict(least=int(min(map(len, chains))), most=int(max(map(len, chains)))),
        all_holds=dict(truly_longer=float(np.mean(true > 0)), no_change_error_ln=float(np.median(np.abs(true)))),
        bootstraps=check.BOOTSTRAPS, **check.resample(numbers, seed[answered], np.random.default_rng(0)),
        by_kind={name: dict(holds=int((kind == k).sum()), with_an_answer=int((answered & (kind == k)).sum()),
                            true_change_ln_median=float(np.median(true[answered & (kind == k)])),
                            model_change_ln_median=float(np.median(said[answered & (kind == k)])))
                 for k, name in enumerate(KINDS) if (answered & (kind == k)).any()})
    (model_dir / "CHECK_HOLDS.json").write_text(json.dumps(record, indent=1, ensure_ascii=False))
    np.savez_compressed(model_dir / "CHECK_HOLDS.npz", seed=seed, kind=kind, steps=np.array([len(chain) for chain in chains]), first_row=first,
                        last_row=last, start_ratio_ln=start, true_change_ln=true, model_change_ln=said, answered=answered)
    print(json.dumps(record, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:3])
