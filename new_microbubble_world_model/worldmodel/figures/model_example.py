"""架构图（architecture.py）和训练目标的图（objective.py）共用的那条测试样本，和模型在它上面现算的各个数。

这两张图要读模型、算一步，要带 PyTorch 的环境；别的画图程序在没有 PyTorch 的仿真器环境里读那两个文件的常量和小工具，
所以用到模型的几步单放在这个文件里，那两个文件只在各自的 main 里才把它读进来。

样本按规则取（pick_example）：主要的团是画面里最大的团，三个近邻都在而且都在 NEAR_UM 以内，只有最近的近邻混进来，
主要的团一步以后还是一个团；这一步没有失败，在形状小网络的范围之内，这一步的声阱正对着主要的团（已经开了至少一步），
样本文件里有它的下一步（训练目标的图要连着算两步）。这样的样本里取"最远的近邻最近"的一条。
"""

from pathlib import Path

import numpy as np
import torch

from ..datagen import helmet
from ..model import clumps, data, net, train
from ..model.level_head import soft_labels
from ..model.shape_net import load_model, training_samples
from .runs import Run, walled_stem_um

HERE = Path(__file__).resolve().parents[2]
NEAR_UM = 150.0  # 例子里三个近邻和主要的团边到边都在这么多微米以内（一小块画面装得下）


def load_unit(unit_dir):
    """一套模型的文件夹 →（每个种子的组合模型（按种子号排）, 种子 0 的响应模型存的配置, 种子 0 的形状小网络存的配置）。"""
    folders = sorted(Path(unit_dir).glob("seed*/combined"))
    loaded = [load_model(folder) for folder in folders]
    return [model for model, _, _ in loaded], loaded[0][1], torch.load(folders[0] / "shape_net.pt", weights_only=True)["config"]


def pick_example(loaded, scope):
    """按规则取一条测试样本（规则见本文件开头）。loaded：data.load 给出的那一批；scope：形状小网络的范围（largest_fraction_min）。
    返回（它在样本文件里是第几条, 这样的样本有几条）。"""
    x, raw, rows = loaded["x"], loaded["data"], np.asarray(loaded["rows"]["test"])
    gap, mixed = raw["before_gap_um"][rows], x["mixed_true"][rows].numpy()
    fit = np.flatnonzero(raw["before_mask"][rows].all(axis=1) & (raw["clump"][rows] == 0) & (gap[:, 1:].max(axis=1) < NEAR_UM)
                         & (mixed[:, 0] == 1) & (mixed[:, 1:].sum(axis=1) == 0) & (raw["after_mask"][rows].sum(axis=1) == 1)
                         & (x["failure_true"][rows].numpy() == 0) & (data.largest_fraction(raw)[rows] >= scope)
                         & (x["held_steps"][rows].numpy() >= 1) & (loaded["next"][rows].numpy() >= 0))
    return int(rows[fit[gap[fit, 1:].max(axis=1).argmin()]]), int(len(fit))


def prepare(data_dir, unit_dir):
    """两张图开头共用的几步：读一套模型、读样本、按规则取那条样本。
    返回（每个种子的组合模型, 响应模型的配置, 形状小网络的配置, data.load 给出的那一批, 样本是第几条, 这样的样本有几条）。"""
    models, cfg, shape_cfg = load_unit(unit_dir)
    torch.set_num_threads(cfg["training"]["threads"])
    loaded = data.load(data_dir, cfg)
    n, candidates = pick_example(loaded, shape_cfg["data"]["scope"]["largest_fraction_min"])
    return models, cfg, shape_cfg, loaded, n, candidates


def answers(site, data_dir, loaded, models, cfg, n):
    """样本文件里的第 n 条和每个种子在它上面答的一步（照用的时候的算法：不告诉它哪个近邻真的混进来了）→ dict。
    run、stem、discs、data、row：这条样本所在的运行、竖通道、16 片的位置、样本文件的内容、n；slots：格子数；levels：五档的界线。
    mix_sure、sure、present、numbers、bins、said_aspect 是第一个种子的；fail、view、seed_numbers 每个种子一份；
    edges：档次头的箱边；true_aspect：仿真器里这一步长宽比真实的变化。"""
    raw = loaded["data"]
    batch = data.take(loaded["x"], torch.as_tensor([n]))
    with torch.no_grad():
        outs = [model(batch) for model in models]
    present, sure = net.answered(outs[0])
    before, after = batch["before_inside"][0, 0], batch["after_inside"][0, 0]
    aspect = lambda numbers: float(numbers[3] - numbers[4])      # ln(长 ÷ 宽)
    run = Run(Path(data_dir) / "runs" / f"run_{raw['seed'][n]:06d}")
    return dict(run=run, stem=walled_stem_um(site, run.cfg), discs=helmet.load_discs(HERE / run.cfg["helmet"]["file"]), data=raw, row=n,
                slots=cfg["data"]["slots_out"], levels=clumps.LEVEL_EDGES, mix_sure=outs[0]["mix"].sigmoid()[0].numpy(), sure=sure[0].numpy(),
                present=present[0].numpy(), numbers=clumps.to_numbers(outs[0]["inside"])[0].numpy(),
                fail=[float(out["failure"].sigmoid()) for out in outs], view=[float(out["alive"].sigmoid()) for out in outs],
                seed_numbers=[clumps.to_numbers(out["inside"])[0][net.answered(out)[0][0]].numpy() for out in outs],
                bins=outs[0]["aspect_bins"][0].numpy(), edges=models[0].levels.edges.numpy(),
                true_aspect=aspect(after) - aspect(before), said_aspect=aspect(outs[0]["inside"][0, present[0].float().argmax()]) - aspect(before))


def training_terms(site, data_dir, loaded, model, cfg, shape_cfg, n, margin_um):
    """训练目标的图上那条样本的全部内容：answers 给的各项，加上它连着的下一步，和一个种子的模型 model 照训练时的算法连着算两步
    （train.rollout 的做法：告诉它哪个近邻真的混进来了，第二步从它自己的答案出发）得到的答案、配对、各项的数；
    形状小网络和档次头在这条样本上答的、标准答案和各自的误差。margin_um：画面比装下两步里所有团的最小方框每边多留多少微米。"""
    ex = answers(site, data_dir, loaded, [model], cfg, n)
    raw, rows = loaded["data"], torch.as_tensor([n])
    terms = lambda loss, one, out, batch: dict(pair=one["pairs"], move=float(loss) - one["pairs"] - one["presence"], pres=one["presence"],
                                               mix=float(train.mix_error(out, batch)), view=float(train.alive_error(out, batch)),
                                               fail=float(train.failure_error(out, batch)))
    with torch.no_grad():
        batch = dict(data.take(loaded["x"], rows))
        batch["mixed"] = batch["mixed_true"]
        out = model.base(batch)
        loss, pairing, one = train.one_step(cfg, out, batch["after_inside"], batch["after_mask"])
        again, rows_2 = train.next_start(loaded, rows, out, pairing, batch)
        again["mixed"] = again["mixed_true"]
        out_2 = model.base(again)
        loss_2, _, two = train.one_step(cfg, out_2, again["after_inside"], again["after_mask"])
        made = training_samples(data_dir, cfg, shape_cfg)
        hidden = model.shape.features(made["inputs"][n:n + 1])
        shape_said, level_said = model.shape.net[-1](hidden)[0], model.levels(hidden).softmax(-1)[0]
    n2, slot, which = int(rows_2[0]), int(pairing[1][0]), int(pairing[2][0])
    start, answer, truth = raw["before"][n, 0, :8], clumps.to_numbers(out["inside"])[0, slot].numpy(), raw["after"][n, which, :8]
    shape_target = made["target"][n] / model.shape.out_std
    bins = model.levels.config["bins"]
    aspect = float(made["target"][n, 0] - made["target"][n, 1])        # 这一步真实的 Δa = Δln 长 − Δln 宽
    level_target = soft_labels(torch.tensor([aspect]), model.levels.edges, bins["sigma_in_widths"] * bins["width"])[0]
    points = np.vstack([raw["before"][n, :, :2], raw["after"][n][raw["after_mask"][n], :2], raw["before"][n2][raw["before_mask"][n2], :2],
                        raw["after"][n2][raw["after_mask"][n2], :2]])
    centre, half = (points.min(axis=0) + points.max(axis=0)) / 2, np.ptp(points, axis=0).max() / 2 + margin_um
    ex.update(
        next_row=n2, centre=centre, half=float(half), sure=out["presence"].sigmoid()[0].numpy(), slot=slot, answer=answer, truth=truth,
        truth_id=int(raw["after_id"][n, which]), terms=np.array(one["terms"]), true_move=truth[:2] - start[:2], model_move=answer[:2] - start[:2],
        apart_um=float(np.hypot(*(answer[:2] - truth[:2]))), move_floor_um=cfg["loss"]["move_floor_um"],
        mix=out["mix"].sigmoid()[0].numpy(), mixed=batch["mixed_true"][0].numpy(),
        view=float(out["alive"].sigmoid()[0]), view_true=float(batch["alive_true"][0]), fail=float(out["failure"].sigmoid()[0]),
        fail_true=float(batch["failure_true"][0]), fail_weight=float(batch["failure_weight"][0]) if "failure_weight" in batch else 1.0,
        numbers=clumps.to_numbers(out["inside"])[0].numpy()[net.answered(out)[0][0].numpy()],
        own_numbers=clumps.to_numbers(out_2["inside"])[0].numpy()[net.answered(out_2)[0][0].numpy()],
        shape_said=shape_said.numpy(), shape_target=shape_target.numpy(), level_said=level_said.numpy(), level_target=level_target.numpy(),
        level_edges=model.levels.edges.numpy(), true_aspect=aspect,
        values=dict(step_1=terms(loss, one, out, batch), step_2=terms(loss_2, two, out_2, again),
                    shape=float((shape_said - shape_target).abs().mean()), level=float(-(level_target * level_said.log()).sum())))
    return ex


def parameters(model):
    """一个种子的组合模型三块各有多少个参数。"""
    count = lambda part: sum(p.numel() for p in part.parameters())
    return dict(response_model=count(model.base), shape_network=count(model.shape), level_head=count(model.levels))
