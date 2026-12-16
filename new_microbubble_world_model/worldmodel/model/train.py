"""训练响应模型。

用法（在本工程根目录，用带 PyTorch 的环境，见 README）：
    python -m worldmodel.model.train CONFIG_JSON DATA_DIR OUT_DIR
读 DATA_DIR 里的样本文件（配置的 data.file，没写就是 dataset.npz），写出 OUT_DIR/model.pt（验证误差最小的那一遍的网络、所用的配置、音调表）
和 OUT_DIR/TRAINING.json（每一遍的误差、用时、样本数）。OUT_DIR 必须是新的文件夹，不覆盖已有结果。

一步的误差：
    8 个格子的答案和真实的泡泡团一一配对（clumps.match）；
    误差 = 配上的各对"差多少"的平均 + 每个格子"有没有泡泡团"答得对不对（配上的格子该答有，其余该答没有）。
训练时连着算两步：能连上的样本（data.chain），把模型第一步的答案当作第二步的起点再答一步，
和真实的第二步结果比；总误差 = 第一步的误差 + second_step_weight × 第二步的误差。
第二步起点里的"上一步挪了多少"= 模型自己答的位置 − 原样的位置。

配置的 loss 一块可以把训练用的误差换几项（配对不变）：
    presence = "focal"   "有没有泡泡团"改用 focal loss：答对了而且有把握的格子少算，答错的多算；
    move_term            再加一项只管挪动："位置差 ÷（这个团真实挪了多远 + move_floor_um）"，也就是挪动答错了几成。
                         "位置"那一项除的是团的大小，大团挪一点点几乎不算数；这一项里每个团的挪动一样重要；
    spread               每个格子多答一个位置的把握范围 s，"位置"这一项从 d 改成 d / s + 2 ln s（d = 差了几个团身），
                         再乘上 s 的 spread_beta 次方（当常数，不往回传），免得没把握的团学不动。
不管训练用的是哪几项，每一遍都另外按最初的算法（上面"一步的误差"）在验证运行上算一次，用它挑模型、和别的模型比。

配置里有 practice（练习题）时：
    正式训练前先只做练习题 warm_updates 次（只改网络里"听声音"的那一小块）；
    正式训练时总误差里再加 weight ×（这一批样本自己的团所在位置的练习题误差 + 另外抽的 batch 道练习题的误差）。
    练习题的误差 = 方向（和标准答案那两个数差多少的平方）+ 大小（差多少）。

配置里有 mix_in 时（"主要的团 + 近邻"的样本）：
    每个近邻多答一个把握"它的泡会混进主要的团变成的团里"，和样本里的标准答案比（普通的交叉熵）；
    两步的总误差里各加 weight × 这一项。训练时把真实的"混进来了没有"告诉网络（它据此答主要的团变成什么样）。
    挑模型用的验证误差 = 最初的算法 + 这一项（验证时同样告诉它真实的）；最初的算法那个数照样记着（total）。

配置里有 alive 时（"主要的团 + 近邻"的样本；2026-12-15 起）：
    模型多答一个把握"主要的团一步以后还在不在画面里"，和样本里的标准答案比（普通的交叉熵）；
    两步的总误差里各加 weight × 这一项，挑模型用的验证误差里也加上，做法同 mix_in。

配置里有 features.local_field 时不做练习题（配置的 practice 是 null）：团所在位置的声场由公式层算（field.py），没有要练的。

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


def one_step(cfg, out, truth, truth_mask):
    """一步的误差。返回（训练用的误差, 配对 = (第几条样本, 第几个格子, 第几个真实的团), {"pairs": …, "presence": …}）。
    pairs、presence 是最初的算法（各对差多少的平均、普通的交叉熵），不管训练用的是哪几项。"""
    options = cfg.get("loss", {})
    sample, slot, which, terms = clumps.match(cfg, out["inside"], truth, truth_mask, torch.ones_like(out["presence"], dtype=torch.bool),
                                              sure=out["presence"].sigmoid())
    there = torch.zeros_like(out["presence"])
    there[sample, slot] = 1.0
    pairs = (terms @ clumps.weights(cfg, terms)).mean()
    presence = functional.binary_cross_entropy_with_logits(out["presence"], there)
    loss = pairs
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
    return loss, (sample, slot, which), dict(pairs=float(pairs), presence=float(presence))


def next_start(loaded, rows, out, pairing):
    """第二步的一批输入：起点是模型第一步的答案里，配上了"下一步交给模型的那几个团"的格子，旋钮和真实结果取下一条样本的。
    格子比真实的团少时，没有格子配上的团不在起点里。下一步交给模型的团里不是第一步要答的团变来的
    （next_from 是 −1："主要的团 + 近邻"样本里的近邻），照下一条样本里真实的用。"""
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
    start = out["inside"][linked].gather(1, chosen)
    moved = start[..., :2] - out["reference"][linked].gather(1, chosen)[..., :2]
    batch = data.take(loaded["x"], following[linked])
    batch.update(before_inside=torch.where(answered[..., None], start, batch["before_inside"]),
                 before_mask=torch.where(answered, paired_there, batch["before_mask"]),
                 before_move=torch.where(answered[..., None], moved, batch["before_move"]),
                 before_has_move=torch.where(answered, paired_there, batch["before_has_move"]))
    return batch


def two_steps(cfg, model, loaded, rows):
    """这几条样本连着算两步。返回（训练用的总误差, 各部分的数）。
    各部分里 total、first、second 按最初的算法（比较用）；select 是挑模型用的数（没有 mix_in 时就是 total）；
    objective 是训练用的总误差；有练习题时另有 sound_own、sound_extra；有 mix_in 时另有 first_mix、second_mix；
    有 alive 时另有 first_alive、second_alive。"""
    mix_in = cfg.get("mix_in")
    batch = data.take(loaded["x"], rows)
    if mix_in:
        batch["mixed"] = batch["mixed_true"]
    out = model(batch)
    first, pairing, first_parts = one_step(cfg, out, batch["after_inside"], batch["after_mask"])
    following = next_start(loaded, rows, out, pairing)
    if mix_in:
        following["mixed"] = following["mixed_true"]
    out_second = model(following)
    second, _, second_parts = one_step(cfg, out_second, following["after_inside"], following["after_mask"])
    weight = cfg["training"]["second_step_weight"]
    objective = first + weight * second
    parts = dict(first=first_parts["pairs"] + first_parts["presence"], second=second_parts["pairs"] + second_parts["presence"],
                 first_pairs=first_parts["pairs"], first_presence=first_parts["presence"], second_pairs=second_parts["pairs"],
                 second_presence=second_parts["presence"])
    parts["total"] = parts["select"] = parts["first"] + weight * parts["second"]
    if mix_in:
        mix_first, mix_second = mix_error(out, batch), mix_error(out_second, following)
        objective = objective + mix_in["weight"] * (mix_first + weight * mix_second)
        parts.update(first_mix=float(mix_first), second_mix=float(mix_second))
        parts["select"] = parts["total"] + mix_in["weight"] * (parts["first_mix"] + weight * parts["second_mix"])
    if cfg.get("alive"):
        alive_first, alive_second = alive_error(out, batch), alive_error(out_second, following)
        objective = objective + cfg["alive"]["weight"] * (alive_first + weight * alive_second)
        parts.update(first_alive=float(alive_first), second_alive=float(alive_second))
        parts["select"] = parts["select"] + cfg["alive"]["weight"] * (parts["first_alive"] + weight * parts["second_alive"])
    if cfg.get("practice"):
        own = sound_error(out["sound"][batch["sound_known"]], batch["sound"][batch["sound_known"]])
        extra = extra_error(model, loaded["practice"], cfg["practice"]["batch"])
        objective = objective + cfg["practice"]["weight"] * (own + extra)
        parts.update(sound_own=float(own), sound_extra=float(extra))
    return objective, dict(parts, objective=float(objective))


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
    model = ResponseModel(cfg, len(loaded["tones_Hz"]))
    started = time.time()
    practice = practise(cfg, model, loaded["practice"]) if cfg.get("practice") else None
    optimiser = torch.optim.AdamW(model.parameters(), lr=t["learning_rate"], weight_decay=t["weight_decay"])
    batches = len(rows["train"]) // t["batch"]  # 每一遍凑不满一批的零头留到下一遍（每遍重新打乱）
    updates, warm = t["epochs"] * batches, t["warmup_epochs"] * batches
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda k: (k + 1) / warm if k < warm else 0.5 * (1.0 + math.cos(math.pi * (k - warm) / (updates - warm))))
    history, best = [], None
    for epoch in range(1, t["epochs"] + 1):
        model.train()
        order = rows["train"][torch.randperm(len(rows["train"]))]
        seen = []
        for k in range(batches):
            loss, parts = two_steps(cfg, model, loaded, order[k * t["batch"]:(k + 1) * t["batch"]])
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["gradient_clip"])
            optimiser.step()
            schedule.step()
            seen.append(parts)
        model.eval()
        with torch.no_grad():
            validation = two_steps(cfg, model, loaded, rows["validation"])[1]
            if by_action:
                validation["by_action"] = {name: two_steps(cfg, model, loaded, r)[1] for name, r in by_action.items()}
        history.append(dict(epoch=epoch, train={name: float(np.mean([p[name] for p in seen])) for name in seen[0]},
                            validation=validation, seconds=time.time() - started))
        if best is None or validation["select"] < best["validation"]["select"]:
            best = history[-1]
            state = {name: value.clone() for name, value in model.state_dict().items()}
        print(f"epoch {epoch:4d}  train {history[-1]['train']['total']:.4f}  validation {validation['total']:.4f} "
              f"(first {validation['first']:.4f}, second {validation['second']:.4f})  best {best['epoch']}  "
              f"{history[-1]['seconds']:.0f} s", flush=True)
    torch.save(dict(state=state, config=cfg, tones_Hz=loaded["tones_Hz"].tolist()), out_dir / "model.pt")
    linked = (loaded["next"] >= 0).numpy()
    record = dict(
        data_dir=str(Path(data_dir).resolve()), config=cfg, torch=torch.__version__, seconds=time.time() - started,
        parameters=sum(p.numel() for p in model.parameters()), best_epoch=best["epoch"], best=best,
        samples={name: int(len(r)) for name, r in loaded["rows"].items()},
        runs={name: int(len(np.unique(loaded["data"]["seed"][r]))) for name, r in loaded["rows"].items()},
        linked_samples={name: int(linked[r].sum()) for name, r in loaded["rows"].items()},
        practice=practice, history=history)
    (out_dir / "TRAINING.json").write_text(json.dumps(record, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:4])
