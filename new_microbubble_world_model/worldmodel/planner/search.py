"""规划程序的核心：候选旋钮怎么抽、一组泡泡团离目标多远、交叉熵方法（CEM）。

    一轮：照现在的抽法抽一批候选旋钮 → 每组先按上限调小（和造样本时同一个算法，所以模型看到的就是真正会发出去的旋钮）
          → 模型给每组候选答出"一步以后的泡泡团"（answers）→ 和目标比，打分（believed_distance）→ 留下分最好的一小部分
          → 照它们的样子改抽法（refit）
    第一轮的抽法就是造样本时的抽法；几轮以后交出所有轮里分最好的一组。

模型是哪一种，目标就是哪一种：答 4 个团的模型，目标是那 4 个团一步以后变成的全部的团；"主要的团 + 近邻"的模型只答主要的团，
目标就是主要的团该变成的团，打分只看它。带"会不会混进来"出口的模型按把握加权：把"哪几个近邻混进来了"的每一种假设
（3 个近邻 8 种）各答一遍，每一种离目标多远，按模型认为这种假设有几成可能加权平均。
"""

import numpy as np
import torch

from ..datagen import helmet
from ..model import clumps, data


class Cap:
    """"不超过上限"：每个音调下 16 片圆片每单位幅值的声压，用到哪个音调才算哪个（在 CPU 上一个音调约 1–4 秒，算过就记着）。"""

    def __init__(self, generator_cfg, discs, stem):
        self.helmet_cfg, self.discs, self.stem, self.per_tone = generator_cfg["helmet"], discs, stem, {}

    def __call__(self, tone_Hz, strength, timing_rad):
        """几组旋钮（音调（N），强弱、先后（N × 片））→（按上限调小后的强弱, 交给仿真器的声源幅值, 竖通道里声压最大处的值）。"""
        capped, amplitude, peak = np.empty_like(strength), np.empty_like(strength), np.empty(len(tone_Hz))
        for tone in np.unique(tone_Hz):
            if tone not in self.per_tone:
                self.per_tone[tone] = helmet.unit_sound(self.discs, tone, self.stem, self.helmet_cfg, "cpu", None)
            rows = tone_Hz == tone
            capped[rows], amplitude[rows], peak[rows], _ = helmet.within_cap(strength[rows], timing_rad[rows], *self.per_tone[tone], self.helmet_cfg)
        return capped, amplitude, peak


def first_proposal(tones, discs, on_probability):
    """第一轮的抽法 = 造样本时的抽法。一种抽法是一个 dict：
    tone（每个音调占几成）、on（每片打开的概率）、strength_mean、strength_var（开着的那片强弱的平均和方差）、
    timing（片 × 2：先后的平均方向，长度 0 = 0–360° 均匀，长度 1 = 完全集中在一个方向）、uniform（强弱、先后是否照均匀分布抽）。"""
    return dict(tone=np.full(tones, 1.0 / tones), on=np.full(discs, on_probability), strength_mean=np.full(discs, 0.5),
                strength_var=np.full(discs, 1.0 / 12.0), timing=np.zeros((discs, 2)), uniform=True)


def draw(proposal, count, rng):
    """照一种抽法抽 count 组旋钮：（音调的序号（N）, 开关, 强弱, 先后（N × 片））。关着的那片强弱、先后都是 0。"""
    discs = len(proposal["on"])
    tone = rng.choice(len(proposal["tone"]), size=count, p=proposal["tone"])
    on = rng.random((count, discs)) < proposal["on"]
    if proposal["uniform"]:
        strength, timing = rng.random((count, discs)), rng.uniform(0.0, 2 * np.pi, (count, discs))
    else:
        strength = np.clip(proposal["strength_mean"] + np.sqrt(proposal["strength_var"]) * rng.standard_normal((count, discs)), 0.0, 1.0)
        length = np.clip(np.hypot(*proposal["timing"].T), 1e-6, 1.0 - 1e-9)
        spread = np.sqrt(-2.0 * np.log(length))  # 平均方向的长度 → 角度散开多少（弧度）
        timing = (np.arctan2(proposal["timing"][:, 1], proposal["timing"][:, 0]) + spread * rng.standard_normal((count, discs))) % (2 * np.pi)
    return tone, on, on * strength, on * timing


def refit(proposal, tone, on, strength, timing_rad, keep_old):
    """照留下的那几组旋钮改抽法；每个数 = keep_old × 原来的 + (1 − keep_old) × 留下的那几组的。
    强弱、先后只看开着的那片；某一片在留下的几组里全关着时，它的强弱、先后的抽法不变。"""
    mix = lambda old, new: keep_old * old + (1.0 - keep_old) * new
    opened = on.sum(axis=0)
    some = opened > 0
    share = on / np.maximum(opened, 1)
    mean = (share * strength).sum(axis=0)
    var = (share * (strength - mean) ** 2).sum(axis=0)
    direction = np.stack([(share * np.cos(timing_rad)).sum(axis=0), (share * np.sin(timing_rad)).sum(axis=0)], axis=1)
    return dict(tone=mix(proposal["tone"], np.bincount(tone, minlength=len(proposal["tone"])) / len(tone)), on=mix(proposal["on"], on.mean(axis=0)),
                strength_mean=np.where(some, mix(proposal["strength_mean"], mean), proposal["strength_mean"]),
                strength_var=np.where(some, mix(proposal["strength_var"], var), proposal["strength_var"]),
                timing=np.where(some[:, None], mix(proposal["timing"], direction), proposal["timing"]), uniform=False)


def goal_distance(model_cfg, unpaired, answer, answer_mask, goal, goal_mask, sure=None):
    """几组泡泡团各自离各自的目标多远。answer（批, 个数, 9）、goal（批, 个数, 9）：网络里用的 9 个数；*_mask：哪些位置真有团。

    一一配对（clumps.match，训练用的同一个配对；sure 给了就让有把握的答案优先配上），配上的各对"差多少"（七项乘权重相加）
    加起来，没配上的（目标里有而这边没有的、这边有而目标里没有的）每个算 unpaired。
    返回（分（批）, 配上的各对：第几组、这边的第几个、目标的第几个、中心相距几微米）。
    """
    sample, a, t, terms = clumps.match(model_cfg, answer, goal, goal_mask, answer_mask, sure)
    which = torch.as_tensor(sample, dtype=torch.long)
    paired = torch.zeros(len(answer), dtype=terms.dtype).index_add_(0, which, terms @ clumps.weights(model_cfg, terms))
    count = torch.bincount(which, minlength=len(answer))
    score = paired + unpaired * (goal_mask.sum(1) + answer_mask.sum(1) - 2 * count)
    return score, (sample, a, t, (terms[:, 0] * clumps.diameter_um(goal[sample, t])).numpy())


def answers(model, model_cfg, case, tones_Hz, tone, strength, timing_rad):
    """模型对几组候选旋钮的答案。case：这条样本给网络的输入（data.take 取出的一条，第一维是 1）；旋钮换成候选的。

    返回 dict（N = 候选的组数）：
        inside（假设, N, 格子, 9）   每一种假设下一步以后的泡泡团
        sure（假设, N, 格子）        每个格子"有泡泡团"的把握
        weight（假设, N）            模型认为这种假设有几成可能（每组候选的各种假设加起来是 1）
        mix（N, 近邻）               每个近邻"泡会混进来"的把握（不在场的近邻是 0）
    带出口的模型：假设 = 哪几个近邻混进来了，第 k 种假设里第 j 个近邻混进来 = k 的第 j 个二进制位是 1
    （和 model.check 的 if_flags 同一个顺序）。没有出口的模型只有一种假设（weight 全是 1），mix 没有列。
    """
    count = len(tone)
    batch = {name: value.expand(count, *value.shape[1:]) for name, value in case.items()}
    duration = np.full(count, model_cfg["features"]["duration_scale_s"]) * case["knobs"][0, 1].item()
    batch.update(tone=torch.as_tensor(tone, dtype=torch.long),
                 knobs=torch.as_tensor(data.knob_numbers(tones_Hz[tone], duration, strength, timing_rad, model_cfg)))
    with torch.no_grad():
        if not model_cfg.get("mix_in"):
            out = model(batch)
            return dict(inside=out["inside"][None], sure=out["presence"].sigmoid()[None], weight=torch.ones(1, count), mix=torch.zeros(count, 0))
        there = batch["before_mask"][:, 1:].float()
        near = there.shape[1]
        flags = torch.tensor([[(k >> j) & 1 for j in range(near)] for k in range(2 ** near)], dtype=torch.float32)
        each = [model(dict(batch, mixed=flag * there)) for flag in flags]
    mix = each[0]["mix"].sigmoid() * there  # 出口的把握不随"告诉它谁混进来了"变，取哪一遍的都一样
    weight = torch.stack([(mix * flag + (1.0 - mix) * (1.0 - flag)).prod(dim=1) for flag in flags])
    return dict(inside=torch.stack([out["inside"] for out in each]), sure=torch.stack([out["presence"].sigmoid() for out in each]),
                weight=weight, mix=mix)


def believed_distance(model_cfg, unpaired, answer, goal, goal_mask):
    """模型认为几组候选旋钮各自离目标多远（N）：每一种假设的答案（把握过半的格子算一个团）离目标多远，
    按这种假设有几成可能加权平均。answer：answers 给出的 dict；goal（1, 个数, 9）、goal_mask（1, 个数）：目标的泡泡团。"""
    count = answer["weight"].shape[1]
    goal, goal_mask = goal.expand(count, -1, -1), goal_mask.expand(count, -1)
    return sum(weight * goal_distance(model_cfg, unpaired, inside, sure > 0.5, goal, goal_mask, sure)[0]
               for inside, sure, weight in zip(answer["inside"], answer["sure"], answer["weight"]))


def search(model, model_cfg, case, goal, goal_mask, tones_Hz, cap, on_probability, settings, unpaired, rng):
    """给一个案例挑旋钮。case：此刻（data.take 取出的一条）；goal（1, 个数, 9）、goal_mask（1, 个数）：目标的泡泡团。

    返回 dict：
        rounds        每一轮候选里最好的分（轮数）
        first         第一轮的全部候选：tone（序号）、strength、timing_rad、amplitude、peak、score
        best          所有轮里分最好的一组：tone、strength、timing_rad、amplitude、peak、score、round（出自第几轮），
                      以及模型对这一组的答案 inside（假设, 格子, 9）、sure（假设, 格子）、weight（假设）、mix（近邻）
        first_best    只看第一轮时分最好的一组（同样的几项）
    """
    proposal = first_proposal(len(tones_Hz), case["knobs"].shape[1] // 3, on_probability)
    out, best = dict(rounds=[]), None
    for k in range(settings["rounds"]):
        tone, on, strength, timing = draw(proposal, settings["candidates"], rng)
        strength, amplitude, peak = cap(tones_Hz[tone], strength, timing)
        answer = answers(model, model_cfg, case, tones_Hz, tone, strength, timing)
        score = believed_distance(model_cfg, unpaired, answer, goal, goal_mask).numpy()
        order = np.argsort(score, kind="stable")
        top = int(order[0])
        this = dict(tone=int(tone[top]), strength=strength[top], timing_rad=timing[top], amplitude=amplitude[top], peak=float(peak[top]),
                    score=float(score[top]), inside=answer["inside"][:, top].numpy(), sure=answer["sure"][:, top].numpy(),
                    weight=answer["weight"][:, top].numpy(), mix=answer["mix"][top].numpy(), round=k)
        if k == 0:
            out["first"] = dict(tone=tone, strength=strength, timing_rad=timing, amplitude=amplitude, peak=peak, score=score)
            out["first_best"] = this
        if best is None or this["score"] < best["score"]:
            best = this
        out["rounds"].append(float(score[top]))
        elites = order[:settings["elites"]]
        proposal = refit(proposal, tone[elites], on[elites], strength[elites], timing[elites], settings["keep_old"])
    out["best"] = best
    return out
