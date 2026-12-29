"""训练响应模型。

用法（在本工程根目录，用带 PyTorch 的环境，见 README）：
    python -m worldmodel.model.train CONFIG_JSON DATA_DIR OUT_DIR
读 DATA_DIR 里的样本文件（配置的 data.file，没写就是 dataset.npz），写出 OUT_DIR/model.pt（验证误差最小的那一遍的网络、所用的配置、音调表；
配置的 training.keep 是 "last" 时留的是最后一遍的）
和 OUT_DIR/TRAINING.json（每一遍的误差、用时、样本数；linked_samples = 每一类运行里第 2 步、第 3 步 … 各还连着多少条样本，
带形状历史时另有 shape_history_samples = 往回每一步有历史的样本各多少条）。OUT_DIR 必须是新的文件夹，不覆盖已有结果。

一步的误差：
    8 个格子的答案和真实的泡泡团一一配对（clumps.match）；
    误差 = 配上的各对"差多少"的平均 + 每个格子"有没有泡泡团"答得对不对（配上的格子该答有，其余该答没有）。
训练时连着往后推 training.rollout_steps 步（不写 = 2 步）：能连上的样本（data.chain），把模型上一步的答案当作下一步的起点再答一步，
和那一步的真实结果比；近邻、"混进来了没有"和旋钮每一步都取对应样本里真实的。链不够长的样本算到断开的那一步为止
（主要的团没了，或者下一条样本连不上），每一步的误差是这一步还连着的样本的平均；梯度穿过整条链，不截断。
总误差 = 第 1 步的误差 + later_step_weight ×（第 2 步 + … + 最后一步的误差）；later_step_weight 以前叫 second_step_weight，旧名字照样认。
后面各步起点里的"上一步挪了多少"= 模型自己答的位置 − 原样的位置；模型带形状历史时（features.shape_history），
主要的团的形状历史 = 模型自己答的形状 − 原样的形状，原来的各组依次后移一位。

配置的 loss 一块可以把训练用的误差换几项（配对不变）：
    presence = "focal"   "有没有泡泡团"改用 focal loss：答对了而且有把握的格子少算，答错的多算；
    move_term            再加一项只管挪动："位置差 ÷（这个团真实挪了多远 + move_floor_um）"，也就是挪动答错了几成。
                         "位置"那一项除的是团的大小，大团挪一点点几乎不算数；这一项里每个团的挪动一样重要；
    spread               每个格子多答一个位置的把握范围 s，"位置"这一项从 d 改成 d / s + 2 ln s（d = 差了几个团身），
                         再乘上 s 的 spread_beta 次方（当常数，不往回传），免得没把握的团学不动。
    shape_terms          {"terms": [几项的名字], "scale": "no_change", "weight": 数}：训练用的误差里，列出的这几项（clumps.TERMS 里的名字）
                         各先除以自己的"不动值"、再乘 weight。不动值 = 训练运行上把主要的团原样当答案、和真实结果配对以后这一项的平均
                         （"猜它不动"差多少；训练开始前算，打印出来，写进存下来的配置的 loss.shape_terms.no_change）。
                         除了以后每一项都是"相对于猜它不动差了几成"，量纲对齐；配对和检验用的算式不变。挑模型用的数同样这样算。
不管训练用的是哪几项，每一遍都另外按最初的算法（上面"一步的误差"，头两步）在验证运行上算一次（total），用来和别的模型比；
挑模型用的数（select）= 各步的"差多少 + 有没有泡泡团"按上面的权重相加（有 shape_terms 时"差多少"按放大以后的算），
有 mix_in、alive 时再加上它们；不写 shape_terms、只推两步时它和以前一样。每一遍另外记下每一步七项各自的平均
（first_term_position … ；第 3 步起各部分的名字是 step3_…、step4_…）。

配置里有 practice（练习题）时：
    正式训练前先只做练习题 warm_updates 次（只改网络里"听声音"的那一小块）；
    正式训练时总误差里再加 weight ×（这一批样本自己的团所在位置的练习题误差 + 另外抽的 batch 道练习题的误差）。
    练习题的误差 = 方向（和标准答案那两个数差多少的平方）+ 大小（差多少）。

配置里有 mix_in 时（"主要的团 + 近邻"的样本）：
    每个近邻多答一个把握"它的泡会混进主要的团变成的团里"，和样本里的标准答案比（普通的交叉熵）；
    每一步的总误差里各加 weight × 这一项。训练时把真实的"混进来了没有"告诉网络（它据此答主要的团变成什么样）。
    挑模型用的验证误差 = 最初的算法 + 这一项（验证时同样告诉它真实的）；最初的算法那个数照样记着（total）。

配置里有 alive 时（"主要的团 + 近邻"的样本；2026-12-15 起）：
    模型多答一个把握"主要的团一步以后还在不在画面里"，和样本里的标准答案比（普通的交叉熵）；
    每一步的总误差里各加 weight × 这一项，挑模型用的验证误差里也加上，做法同 mix_in。

配置里有 failure 时（"主要的团 + 近邻"的样本；2026-12-20 起，“改动清单（第四轮）”改动 1）：
    模型多答一个把握"这一步会不会失败"（出事，或者团还在而一步挪得太远；标准答案见 data.py），和标准答案比（普通的交叉熵，
    不给正例另外加权：这个把握要直接和控制器的界线比，不能被抬高）；每一步的总误差里各加 weight × 这一项，挑模型用的数里也加上，
    做法同 alive。别的各项不因为它改：一步挪得远的样本照旧进位置和形状的误差，照旧往下连。
    failure 里有 size_weight 时（2026-12-21 起，“改动清单（第五轮）”改动 2）这一项改成加权平均：每条样本的权重只看这一步开始时团的
    大小（data.failure_weights；连着推的第二步用第二步那条样本自己的权重），同样大小的团上失败和没失败的样本权重相同。训练和验证里
    记的 名字_failure 这时也是加权平均。

配置里有 features.local_field 时不做练习题（配置的 practice 是 null）：团所在位置的声场由公式层算（field.py），没有要练的。

配置的 training.start_from 给了一个模型文件夹（从本工程根目录写起）时（2026-12-20 起，同一轮的改动 4）：不从头训练，网络的参数先取
    那个文件夹的 model.pt 里的，再照配置的遍数和学习率接着训；留下哪一遍看 training.keep。
    这一版多了自由漂移这项输入（features.free_drift，net.py）、而上一版没有时：每个团的笔记第一层多出来的那 2 列权重从 0 开始，
    其余参数照取。这样接着训之前，不管自由漂移是多少，网络的答案和上一版逐位相同。
    这一版把自由漂移直接加进位置的答案（features.free_drift_share，net.py）、而上一版没有时：写份额的那一层（share）用这一版
    起点的值（权重 0，偏置让两个份额都是 free_drift_share.start）。这样接着训之前，自由漂移是 0 的样本上答案和上一版逐位相同，
    别的样本上位置多出“起点的份额 × 自由漂移”。

配置的 training 里另有三个开关（2026-12-21 起，“改动清单（第五轮）”改动 1、2；都不写 = 和以前一样）：
    keep    "last" = 留最后一遍的网络，不按验证误差挑（接着训用：验证样本里大团只有十几条，按它挑会挑中普通运行上最好的那一遍，
            看不到大团）。TRAINING.json 的 kept_epoch 是留下的那一遍；best_epoch、best 照旧记验证误差最小的那一遍，只供对照。
    only    一列网络里小块的名字（ResponseModel 的属性名，比如 ["failure"] = 失败出口的两层）：只更新这几块的参数，其余冻住。
            冻住的参数一位都不变，所以别的出口的答案逐位不变。
    watch   一个文件（worldmodel/model/unit.py 的 prepare 写的 WATCH.npz）：rows = 训练样本里要盯着看的几条（进了训练的大团起点上各分叉
            的第 1 步等），point、safe = 其中哪些是点形三对的、哪些是真没事的线形和搬运的，says_failure_above、safe_above = 两条界线。
            训练前和每一遍结束时把模型对这几条样本的失败把握算一遍（只读模型，照用的时候的算法，不告诉它真实的“混进来了没有”），
            记进每一遍的 watch（点形三对里把握过 says_failure_above 的几条、真没事的里把握过 safe_above 的几条），
            全部把握另存在 OUT_DIR/WATCH.npz（confidence：遍数 + 1 行，第 0 行是训练之前）。

样本带"随机步 / 设计步"的标签（step_class，见 datagen/designed.py）时：每一遍的验证误差另外按这两类分开算一遍
    （validation.by_action.random、validation.by_action.designed；设计步含"捞回来的一步"）。标签只用来分开看，不喂给模型，也不参加挑模型。
"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from . import clumps, data
from .check import to_answer
from .net import ResponseModel


def sound_error(answer, truth):
    """练习题的误差：方向（两个数各差多少的平方和）+ 大小（差多少），各题平均。"""
    return (((answer[..., :2] - truth[..., :2]) ** 2).sum(-1) + (answer[..., 2] - truth[..., 2]).abs()).mean()


def extra_error(model, examples, count):
    """随机抽 count 道另外出的练习题，返回误差。"""
    pick = torch.randint(len(examples["tone"]), (count,))
    answer = model.sound_answer(model.listen(examples["tone"][pick], examples["knobs"][pick], examples["place"][pick][:, None]))
    return sound_error(answer[:, 0], examples["sound"][pick])


def mix_error(out, batch):
    """每个近邻"泡会不会混进来"的把握答得对不对（交叉熵）；只算有这个近邻、也有主要的团的。"""
    valid = batch["before_mask"][:, 1:] & batch["before_mask"][:, :1]
    return functional.binary_cross_entropy_with_logits(out["mix"][valid], batch["mixed_true"][valid])


def alive_error(out, batch):
    """主要的团一步以后"还在不在"的把握答得对不对（交叉熵）；只算起点里有主要的团的样本。"""
    valid = batch["before_mask"][:, 0]
    return functional.binary_cross_entropy_with_logits(out["alive"][valid], batch["alive_true"][valid])


def failure_error(out, batch):
    """主要的团这一步"会不会失败"的把握答得对不对（交叉熵）；只算起点里有主要的团的样本。这一批里有 failure_weight 时
    （配置的 failure.size_weight）是按它加权的平均，没有就是普通的平均。"""
    valid = batch["before_mask"][:, 0]
    if "failure_weight" not in batch:
        return functional.binary_cross_entropy_with_logits(out["failure"][valid], batch["failure_true"][valid])
    each = functional.binary_cross_entropy_with_logits(out["failure"][valid], batch["failure_true"][valid], reduction="none")
    weight = batch["failure_weight"][valid]
    return (weight * each).sum() / weight.sum()


def watched(model, loaded, watch):
    """模型对盯着看的那几条样本的失败把握（见本文件开头的 watch）。返回（把握（样本，0–1）, 这一遍要记的几个数）。"""
    with torch.no_grad():
        confidence = model(data.take(loaded["x"], torch.as_tensor(watch["rows"])))["failure"].sigmoid().numpy()
    counts = dict(point_three_pairs=int(watch["point"].sum()), says_failure=int((confidence[watch["point"]] > watch["says_failure_above"]).sum()),
                  truly_fine_line_and_transport=int(watch["safe"].sum()), confidence_above=int((confidence[watch["safe"]] > watch["safe_above"]).sum()))
    return confidence, counts


def no_change_terms(cfg, x, rows):
    """"猜它不动"的七项各是多少：这些样本里把主要的团原样当答案，和真实结果配对（同 check 的 still），配上的各对七项各取平均。
    返回（{clumps.TERMS 里的名字: 平均}, 配上了几对）。"""
    batch = data.take(x, rows)
    sample, _, _, terms = clumps.match(cfg, batch["before_inside"], batch["after_inside"], batch["after_mask"], to_answer(cfg, batch["before_mask"]))
    return dict(zip(clumps.TERMS, terms.mean(0).tolist())), len(sample)


def shape_scale(cfg, like):
    """训练时七项各再乘几（顺序同 clumps.TERMS）：loss.shape_terms 列出的几项 = weight ÷ 这一项的不动值，其余是 1。"""
    shape = cfg["loss"]["shape_terms"]
    return torch.tensor([shape["weight"] / shape["no_change"][name] if name in shape["terms"] else 1.0 for name in clumps.TERMS], dtype=like.dtype)


def one_step(cfg, out, truth, truth_mask):
    """一步的误差。返回（训练用的误差, 配对 = (第几条样本, 第几个格子, 第几个真实的团), {"pairs", "presence", "scaled", "terms"}）。
    pairs、presence 是最初的算法（各对差多少的平均、普通的交叉熵），不管训练用的是哪几项；scaled：有 loss.shape_terms 时
    各对差多少按放大以后的权重算的平均（没有时就是 pairs）；terms：配上的各对七项各自的平均（顺序同 clumps.TERMS）。"""
    options = cfg.get("loss", {})
    sample, slot, which, terms = clumps.match(cfg, out["inside"], truth, truth_mask, torch.ones_like(out["presence"], dtype=torch.bool),
                                              sure=out["presence"].sigmoid())
    there = torch.zeros_like(out["presence"])
    there[sample, slot] = 1.0
    pairs = (terms @ clumps.weights(cfg, terms)).mean()
    presence = functional.binary_cross_entropy_with_logits(out["presence"], there)
    loss = scaled = pairs
    if options.get("shape_terms"):
        loss = scaled = (terms @ (clumps.weights(cfg, terms) * shape_scale(cfg, terms))).mean()
    if options.get("spread"):
        spread = out["spread"][sample, slot]
        likelihood = (terms[:, 0] / spread + 2.0 * spread.log()) * spread.detach() ** options["spread_beta"]
        loss = loss + cfg["difference"]["position"] * (likelihood - terms[:, 0]).mean()
    if options.get("move_term"):
        apart = terms[:, 0] * clumps.diameter_um(truth[sample, which])  # 答的位置和真实位置相距多少微米
        moved = (truth[sample, which, :2] - out["reference"][sample, slot, :2].detach()).norm(dim=-1)  # 真实的团离原样的位置多远
        loss = loss + (apart / (moved + options["move_floor_um"])).mean()
    if options.get("presence") == "focal":
        right = torch.where(there > 0, out["presence"].sigmoid(), 1.0 - out["presence"].sigmoid())  # 答对的那一边有几成把握
        side = torch.where(there > 0, options["focal_alpha"], 1.0 - options["focal_alpha"])
        each = functional.binary_cross_entropy_with_logits(out["presence"], there, reduction="none")
        loss = loss + (side * (1.0 - right) ** options["focal_gamma"] * each).sum() / len(sample)
    else:
        loss = loss + presence
    return loss, (sample, slot, which), dict(pairs=float(pairs), presence=float(presence), scaled=float(scaled), terms=terms.detach().mean(0).tolist())


def next_start(loaded, rows, out, pairing, before):
    """下一步的一批输入：起点是模型这一步的答案里，配上了"下一步交给模型的那几个团"的格子，旋钮和真实结果取下一条样本的。
    rows：这一步是哪几条样本；out、pairing：模型这一步的答案和配对；before：模型作出这个答案时的那一批输入。
    返回（下一步的一批输入, 它们是哪几条样本）：只有连得上下一条的样本。
    格子比真实的团少时，没有格子配上的团不在起点里。下一步交给模型的团里不是第一步要答的团变来的
    （next_from 是 −1："主要的团 + 近邻"样本里的近邻），照下一条样本里真实的用。
    模型带形状历史时，主要的团的形状历史换成"模型这一步答的形状 − 这一步的起点"，before 里原来的各组依次后移一位，最早的一组丢掉。"""
    sample, slot, which = (torch.as_tensor(v) for v in pairing)
    truths = loaded["x"]["after_mask"].shape[1]
    slot_of = torch.zeros(len(rows), truths, dtype=torch.long)  # 真实的第几个团配的是第几个格子
    slot_of[sample, which] = slot
    paired = torch.zeros(len(rows), truths, dtype=torch.bool)
    paired[sample, which] = True
    following = loaded["next"][rows]
    linked = torch.nonzero(following >= 0)[:, 0]
    source = loaded["next_from"][rows][linked]
    answered = source >= 0
    paired_there = paired[linked].gather(1, source.clamp_min(0))
    chosen = slot_of[linked].gather(1, source.clamp_min(0))[..., None].expand(-1, -1, out["inside"].shape[-1])
    start, origin = out["inside"][linked].gather(1, chosen), out["reference"][linked].gather(1, chosen)
    moved = start[..., :2] - origin[..., :2]
    batch = data.take(loaded["x"], following[linked])
    batch.update(before_inside=torch.where(answered[..., None], start, batch["before_inside"]),
                 before_mask=torch.where(answered, paired_there, batch["before_mask"]),
                 before_move=torch.where(answered[..., None], moved, batch["before_move"]),
                 before_has_move=torch.where(answered, paired_there, batch["before_has_move"]))
    if "before_shape_move" in batch:
        shape_move, known = batch["before_shape_move"].clone(), batch["before_has_shape_move"].clone()
        shape_move[:, 0] = torch.cat([(start[:, 0] - origin[:, 0])[:, None, clumps.SHAPE], before["before_shape_move"][linked][:, 0, :-1]], dim=1)
        known[:, 0] = torch.cat([paired_there[:, :1], before["before_has_shape_move"][linked][:, 0, :-1]], dim=1)
        batch.update(before_shape_move=shape_move, before_has_shape_move=known)
    return batch, following[linked]


def step_name(k):
    """第 k 步（从 0 数）在各部分的数里叫什么：头两步沿用 first、second，之后是 step3、step4 …"""
    return ("first", "second")[k] if k < 2 else f"step{k + 1}"


def rollout(cfg, model, loaded, rows):
    """这几条样本连着往后推 training.rollout_steps 步（不写 = 2）。返回（训练用的总误差, 各部分的数）。
    各部分里每一步有 名字、名字_pairs、名字_presence（最初的算法）和 名字_term_七项的名字（这一步配上的各对七项各自的平均），
    名字见 step_name；total 是头两步按最初的算法（和以前的模型比用）；select 是挑模型用的数：各步的"差多少 + 有没有泡泡团"
    按步的权重相加（有 loss.shape_terms 时"差多少"按放大以后的算），有 mix_in、alive、failure 时再加上它们；
    objective 是训练用的总误差；有练习题时另有 sound_own、sound_extra；有 mix_in 时另有 名字_mix；有 alive 时另有 名字_alive；
    有 failure 时另有 名字_failure。"""
    t = cfg["training"]
    weight = t["later_step_weight"] if "later_step_weight" in t else t["second_step_weight"]
    chained = lambda values: values[0] + weight * sum(values[1:])   # 第 1 步 + 权重 ×（后面各步相加）
    mix_in, alive, failure = cfg.get("mix_in"), cfg.get("alive"), cfg.get("failure")
    batch = data.take(loaded["x"], rows)
    first_batch, losses, each, mixes, alives, failures = batch, [], [], [], [], []
    for k in range(t.get("rollout_steps", 2)):
        if k:
            batch, rows = next_start(loaded, rows, out, pairing, batch)
        if mix_in:
            batch["mixed"] = batch["mixed_true"]
        out = model(batch)
        if not k:
            first_out = out
        loss, pairing, one = one_step(cfg, out, batch["after_inside"], batch["after_mask"])
        losses.append(loss)
        each.append(one)
        if mix_in:
            mixes.append(mix_error(out, batch))
        if alive:
            alives.append(alive_error(out, batch))
        if failure:
            failures.append(failure_error(out, batch))
    objective = chained(losses)
    parts = {}
    for k, one in enumerate(each):
        name = step_name(k)
        parts.update({name: one["pairs"] + one["presence"], f"{name}_pairs": one["pairs"], f"{name}_presence": one["presence"]})
        parts.update({f"{name}_term_{term}": value for term, value in zip(clumps.TERMS, one["terms"])})
    parts["total"] = parts["first"] + weight * parts["second"]
    parts["select"] = chained([one["scaled"] + one["presence"] for one in each])
    if mix_in:
        objective = objective + mix_in["weight"] * chained(mixes)
        parts.update({f"{step_name(k)}_mix": float(value) for k, value in enumerate(mixes)})
        parts["select"] = parts["select"] + mix_in["weight"] * chained([float(value) for value in mixes])
    if alive:
        objective = objective + alive["weight"] * chained(alives)
        parts.update({f"{step_name(k)}_alive": float(value) for k, value in enumerate(alives)})
        parts["select"] = parts["select"] + alive["weight"] * chained([float(value) for value in alives])
    if failure:
        objective = objective + failure["weight"] * chained(failures)
        parts.update({f"{step_name(k)}_failure": float(value) for k, value in enumerate(failures)})
        parts["select"] = parts["select"] + failure["weight"] * chained([float(value) for value in failures])
    if cfg.get("practice"):
        own = sound_error(first_out["sound"][first_batch["sound_known"]], first_batch["sound"][first_batch["sound_known"]])
        extra = extra_error(model, loaded["practice"], cfg["practice"]["batch"])
        objective = objective + cfg["practice"]["weight"] * (own + extra)
        parts.update(sound_own=float(own), sound_extra=float(extra))
    return objective, dict(parts, objective=float(objective))


def linked_by_step(following, rows, steps):
    """从这几条样本出发，第 2 步、第 3 步 … 第 steps 步各还连着多少条。following：data.chain 的 next（numpy）。"""
    counts = []
    for _ in range(steps - 1):
        rows = following[rows]
        rows = rows[rows >= 0]
        counts.append(int(len(rows)))
    return counts


def practise(cfg, model, examples):
    """正式训练前只做练习题：只改"听声音"的那一小块（和音调表）。返回每 1000 次的平均误差。"""
    p = cfg["practice"]
    optimiser = torch.optim.AdamW([*model.sound.parameters(), *model.sound_answer.parameters(), *model.tone.parameters()],
                                  lr=p["warm_learning_rate"], weight_decay=cfg["training"]["weight_decay"])
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=p["warm_learning_rate"], total_steps=p["warm_updates"], pct_start=0.05)
    history, seen, started = [], [], time.time()
    for k in range(1, p["warm_updates"] + 1):
        loss = extra_error(model, examples, p["batch"])
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()
        seen.append(float(loss))
        if k % 1000 == 0 or k == p["warm_updates"]:
            history.append(dict(update=k, error=float(np.mean(seen)), seconds=time.time() - started))
            seen = []
            print(f"practice {k:6d}/{p['warm_updates']}  error {history[-1]['error']:.4f}  {history[-1]['seconds']:.0f} s", flush=True)
    return history


def earlier_state(model, folder):
    """接着训的起点（见本文件开头 training.start_from）：上一版模型（folder/model.pt）的参数，补成这一版网络 model 的样子。
    上一版没有自由漂移这项输入时，每个团的笔记第一层多出来的那 2 列权重是 0；上一版没有写份额的那一层（share）时用这一版起点的值。"""
    state = torch.load(Path(folder) / "model.pt", weights_only=True)["state"]
    first = state["note.0.weight"]
    if first.shape[1] < model.note[0].in_features:
        state["note.0.weight"] = torch.cat([first, torch.zeros(len(first), model.note[0].in_features - first.shape[1])], dim=1)
    if model.drift_share and "share.weight" not in state:
        state.update({f"share.{name}": value for name, value in model.share.state_dict().items()})
    return state


def main(config_json, data_dir, out_dir):
    cfg = json.loads(Path(config_json).read_text())
    t = cfg["training"]
    torch.set_num_threads(t["threads"])
    torch.manual_seed(t["seed"])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True)
    loaded = data.load(data_dir, cfg)
    rows = {name: torch.as_tensor(r) for name, r in loaded["rows"].items()}
    by_action = {}
    if "step_class" in loaded["data"]:
        designed = loaded["data"]["step_class"][loaded["rows"]["validation"]] > 0
        by_action = {name: rows["validation"][torch.as_tensor(keep)] for name, keep in (("random", ~designed), ("designed", designed)) if keep.any()}
    if cfg.get("loss", {}).get("shape_terms"):   # 形状那几项除以多少：训练运行上"猜它不动"差多少
        still, pairs = no_change_terms(cfg, loaded["x"], rows["train"])
        cfg["loss"]["shape_terms"].update(no_change=still, no_change_pairs=pairs)
        print("no-change terms on the training runs:", ", ".join(f"{name} {value:.3f}" for name, value in still.items()), f"({pairs} pairs)", flush=True)
    model = ResponseModel(cfg, len(loaded["tones_Hz"]))
    if t.get("start_from"):                      # 接着训：参数先取上一版的
        model.load_state_dict(earlier_state(model, t["start_from"]))
    if t.get("only"):                            # 只更新点到的几块，其余冻住
        model.requires_grad_(False)
        for name in t["only"]:
            getattr(model, name).requires_grad_(True)
    trained = [p for p in model.parameters() if p.requires_grad]
    watch = dict(np.load(t["watch"])) if t.get("watch") else None
    seen_watch = []                              # 每一遍结束时盯着看的那几条样本的失败把握；第 0 行是训练之前
    started = time.time()
    practice = practise(cfg, model, loaded["practice"]) if cfg.get("practice") else None
    optimiser = torch.optim.AdamW(trained, lr=t["learning_rate"], weight_decay=t["weight_decay"])
    batches = len(rows["train"]) // t["batch"]  # 每一遍凑不满一批的零头留到下一遍（每遍重新打乱）
    updates, warm = t["epochs"] * batches, t["warmup_epochs"] * batches
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda k: (k + 1) / warm if k < warm else 0.5 * (1.0 + math.cos(math.pi * (k - warm) / (updates - warm))))
    history, best = [], None
    if watch is not None:
        model.eval()
        confidence, counts = watched(model, loaded, watch)
        seen_watch.append(confidence)
        print("before training  watch", json.dumps(counts), flush=True)
    for epoch in range(1, t["epochs"] + 1):
        model.train()
        order = rows["train"][torch.randperm(len(rows["train"]))]
        seen = []
        for k in range(batches):
            loss, parts = rollout(cfg, model, loaded, order[k * t["batch"]:(k + 1) * t["batch"]])
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trained, t["gradient_clip"])
            optimiser.step()
            schedule.step()
            seen.append(parts)
        model.eval()
        with torch.no_grad():
            validation = rollout(cfg, model, loaded, rows["validation"])[1]
            if by_action:
                validation["by_action"] = {name: rollout(cfg, model, loaded, r)[1] for name, r in by_action.items()}
        history.append(dict(epoch=epoch, train={name: float(np.mean([p[name] for p in seen])) for name in seen[0]},
                            validation=validation, seconds=time.time() - started))
        if best is None or validation["select"] < best["validation"]["select"]:
            best = history[-1]
            state = {name: value.clone() for name, value in model.state_dict().items()}
        if watch is not None:
            confidence, history[-1]["watch"] = watched(model, loaded, watch)
            seen_watch.append(confidence)
        print(f"epoch {epoch:4d}  train {history[-1]['train']['total']:.4f}  validation {validation['total']:.4f} "
              f"(first {validation['first']:.4f}, second {validation['second']:.4f})  best {best['epoch']}  "
              f"{history[-1]['seconds']:.0f} s" + (f"  watch {json.dumps(history[-1]['watch'])}" if watch is not None else ""), flush=True)
    kept = best
    if t.get("keep") == "last":                  # 定长：留最后一遍，不按验证误差挑
        kept, state = history[-1], model.state_dict()
    torch.save(dict(state=state, config=cfg, tones_Hz=loaded["tones_Hz"].tolist()), out_dir / "model.pt")
    if watch is not None:
        np.savez_compressed(out_dir / "WATCH.npz", rows=watch["rows"], confidence=np.stack(seen_watch))
    following = loaded["next"].numpy()
    record = dict(
        data_dir=str(Path(data_dir).resolve()), config=cfg, torch=torch.__version__, seconds=time.time() - started,
        parameters=sum(p.numel() for p in model.parameters()), trained_parameters=sum(p.numel() for p in trained),
        best_epoch=best["epoch"], best=best, kept_epoch=kept["epoch"],
        samples={name: int(len(r)) for name, r in loaded["rows"].items()},
        runs={name: int(len(np.unique(loaded["data"]["seed"][r]))) for name, r in loaded["rows"].items()},
        linked_samples={name: linked_by_step(following, r, t.get("rollout_steps", 2)) for name, r in loaded["rows"].items()},
        shape_history_samples={name: loaded["x"]["before_has_shape_move"][r, 0].sum(0).tolist() for name, r in loaded["rows"].items()}
        if cfg["features"].get("shape_history") else None,
        practice=practice, history=history)
    (out_dir / "TRAINING.json").write_text(json.dumps(record, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:4])
