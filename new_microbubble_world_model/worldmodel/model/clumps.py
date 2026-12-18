"""泡泡团的数怎样进网络、两个泡泡团怎样比、一组答案和一组真实的泡泡团怎样配对。

训练算误差、检验、以后规划程序给候选打分，用的都是这里的同一个"一对泡泡团差多少"（difference）和同一种配对（pair）。

样本里每个泡泡团是 8 个数（datagen.samples.NUMBERS）：沿竖通道、横跨通道的位置（微米），面积（平方微米），长、宽（微米），
长轴方向（0–180°），腰，实心度。其中两样不能直接相减：
  - 面积、长、宽：大团和小团差的绝对数没有可比性，所以取对数，比"差了几倍"；
  - 方向：179° 和 1° 其实只差 2°，圆的团方向没有意义。按通常的做法换成两个数
    （扁的程度 × cos 2θ，扁的程度 × sin 2θ），扁的程度 = (长 − 宽) / (长 + 宽)；圆的团这两个数自动接近 0。
换完以后每个泡泡团是 9 个数（INSIDE），网络里面、误差里面用的都是这 9 个数；要给人看时再换回那 8 个数。

形状变化的"幅度"（2026-12-18 起）：一整段（保持段）里长宽比的变化分五档（elongation_level），界线是 LEVEL_EDGES。
整段的检验、合抽的档次概率和图都调用这一个函数。
"""

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

INSIDE = ("along_um", "across_um", "ln_area_um2", "ln_length_um", "ln_width_um", "flat_cos", "flat_sin", "waist", "solidity")
TERMS = ("position", "area", "length", "width", "direction", "waist", "solidity")  # 一对泡泡团的差别分成这七项
SHAPE = slice(2, 7)  # INSIDE 里说形状的 5 个数（ln 面积、ln 长、ln 宽、两个朝向数）：形状历史用这 5 个
LEVEL_EDGES = (0.10, 0.40)  # 五档的界线（ln(长/宽) 的变化）：±0.10 ≈ 1.1 倍（超出不加声时的晃动），±0.40 ≈ 1.5 倍（一眼看得出来）
LEVELS = 5                  # 档号 0–4：明显变圆、变圆、基本不变、变长、明显变长


def elongation_level(delta):
    """一整段 ln(长/宽) 的变化（数组，Δa = 最后一步结束时的 ln(长/宽) − 第一步开始时的）→ 档号（同形状的整数数组）：
    0 明显变圆 Δa ≤ −0.40；1 变圆 −0.40 < Δa ≤ −0.10；2 基本不变 −0.10 < Δa < 0.10；3 变长 0.10 ≤ Δa < 0.40；4 明显变长 Δa ≥ 0.40。
    空值（没有答案）的档号没有意义，由调用的一方挡掉。"""
    delta = np.asarray(delta)
    small, large = LEVEL_EDGES
    return 2 + (delta >= small).astype(int) + (delta >= large) - (delta <= -small) - (delta <= -large)


def to_inside(numbers):
    """（…, 8）样本里的 8 个数 → （…, 9）网络里用的 9 个数。空位置（全 0）得到的数没有意义，由调用的一方用掩码挡掉。"""
    along, across, area, length, width, angle, waist, solidity = numbers.unbind(-1)
    length, width, area = length.clamp_min(1e-3), width.clamp_min(1e-3), area.clamp_min(1e-3)
    flat = (length - width) / (length + width)
    twice = torch.deg2rad(2.0 * angle)
    return torch.stack([along, across, area.log(), length.log(), width.log(), flat * twice.cos(), flat * twice.sin(),
                        waist, solidity], dim=-1)


def to_numbers(inside):
    """（…, 9）网络里用的 9 个数 → （…, 8）样本里的 8 个数。方向从那两个数读回来（0–180°）。"""
    along, across, ln_area, ln_length, ln_width, flat_cos, flat_sin, waist, solidity = inside.unbind(-1)
    angle = torch.rad2deg(torch.atan2(flat_sin, flat_cos)) / 2.0 % 180.0
    return torch.stack([along, across, ln_area.exp(), ln_length.exp(), ln_width.exp(), angle, waist, solidity], dim=-1)


def diameter_um(inside):
    """等效直径（和这个团面积相同的圆的直径），微米。"""
    return 2.0 / np.sqrt(np.pi) * (0.5 * inside[..., 2]).exp()


def difference(answer, truth):
    """一对泡泡团差多少，分七项（…, 7），顺序同 TERMS；answer、truth 是能互相广播的（…, 9）。

    position：中心相距 ÷ truth 那个团的等效直径（差了几个团身）；area、length、width：对数之差的绝对值（差了几倍）；
    direction：那两个方向数相差多少；waist、solidity：各差多少。七项都是没有单位的数。
    """
    delta = answer - truth
    apart = (delta[..., 0] ** 2 + delta[..., 1] ** 2 + 1e-12).sqrt()
    turn = (delta[..., 5] ** 2 + delta[..., 6] ** 2 + 1e-12).sqrt()
    return torch.stack([apart / diameter_um(truth), delta[..., 2].abs(), delta[..., 3].abs(), delta[..., 4].abs(), turn,
                        delta[..., 7].abs(), delta[..., 8].abs()], dim=-1)


def weights(cfg, like):
    """配置里七项各自的权重，顺序同 TERMS。"""
    return torch.tensor([cfg["difference"][name] for name in TERMS], dtype=like.dtype, device=like.device)


def pair(cost, answer_mask, truth_mask):
    """一一配对：让配上的各对 cost 加起来最小。

    cost：（批, 答案个数, 真实个数）；answer_mask、truth_mask：哪些答案、哪些真实的泡泡团参加配对。
    返回三个等长的序号数组（第几条样本, 第几个答案, 第几个真实的团），每条样本配上 min(参加的答案数, 真实数) 对。
    """
    cost = cost.detach().cpu().numpy()
    answer_mask, truth_mask = answer_mask.cpu().numpy(), truth_mask.cpu().numpy()
    samples, answers, truths = [], [], []
    for b in range(len(cost)):
        rows, cols = np.flatnonzero(answer_mask[b]), np.flatnonzero(truth_mask[b])
        if len(rows) and len(cols):
            i, j = linear_sum_assignment(cost[b][np.ix_(rows, cols)])
            samples.append(np.full(len(i), b))
            answers.append(rows[i])
            truths.append(cols[j])
    if not samples:
        return (np.zeros(0, np.int64),) * 3
    return np.concatenate(samples), np.concatenate(answers), np.concatenate(truths)


def match(cfg, answer, truth, truth_mask, answer_mask, sure=None):
    """一组答案和一组真实的泡泡团一一配对，返回（第几条样本, 第几个答案, 第几个真实的团, 配上的各对的七项差别）。

    answer（批, 答案个数, 9），truth（批, 真实个数, 9）。配对让"各对差多少（七项乘权重相加）"加起来最小；
    sure（批, 答案个数）是每个答案"有泡泡团"的把握（0–1），给了就让有把握的答案优先配上
    （每一对的代价里减去 presence_in_pairing × 把握）。训练、检验、给候选打分都用这一个配对。
    """
    terms = difference(answer[:, :, None], truth[:, None])
    cost = terms @ weights(cfg, terms)
    if sure is not None:
        cost = cost - cfg["difference"]["presence_in_pairing"] * sure[:, :, None]
    sample, a, t = pair(cost, answer_mask, truth_mask)
    return sample, a, t, terms[sample, a, t]
