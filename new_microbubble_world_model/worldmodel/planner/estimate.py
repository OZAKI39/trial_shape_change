"""从最近几步估两样输入：通道壁修正的强弱 wall_strength（一个数）和自由漂移（沿、横两个数，微米/步）
（2026-12-29，“这一轮换一个做法”的清单第二部分（三）；README 第 70 节）。

为什么要估：这两样是模型的输入。换一个环境（血管里通道壁减慢得少、坡也不一样）它们就变，到真机上没有“真值”可抄。
办法：最近几次决策里，每一步都有“模型说团挪多少”和“实际挪了多少”。把这两样输入换一组值，模型说的就跟着变；找让这几步的
预测误差（位移的差的平方和）最小的那一组，交给下一次决策。怎么找（fit）：
    wall_strength   取格点（configs/estimate.json 的 wall_grid：减慢倍数从小到大按等比取 count 个，换成
                    wall_strength =（倍数 − 1）÷（tube_factor − 1））
    自由漂移        在每个格点上从 0 出发、用高斯–牛顿法（非线性最小二乘的标准做法）迭代 rounds 轮：模型说的位移对自由漂移的
                    导数用差分求（两个分量各加 epsilon_um 再问一遍），解 2 × 2 的方程（对角线加 damping）更新
    选哪个格点      迭代完以后预测误差最小的那个；一样小时取前面的（减慢倍数小的）
只有 1 步时是 2 个方程定 3 个数，定不出来（各个格点的误差都能到 0 附近）；全关的步上团挪的就是自由漂移，和 wall_strength 无关，
所以全是全关的步也定不出 wall_strength。这些情形照实算、照实报。

这一轮只做离线检验（offline），不接进闭环。

用法（在本工程根目录，用带 PyTorch 的环境）：
    python -m worldmodel.planner.estimate offline ESTIMATE_JSON MODEL_DIR DATA_DIR COMBOS_JSON OUT_JSON
        MODEL_DIR    一版模型的文件夹（用它的 seed0、seed1、seed2 的 combined 三份，答案取三份的平均）
        DATA_DIR     带推力的分叉所在的样本文件夹（4 个考试起点的那一批）
        COMBOS_JSON  planner/thrust.py 的 combos 写的各个组合（真值：这个组合的 wall_strength；自由漂移的真值 = 它的“全关”分叉的头一步）
        每条分叉当成一段“最近几步”：用它的前 offline.steps 步各估一遍，和真值比。写 OUT_JSON 和同名的 .npz（每条分叉一行）。
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from ..model import data
from ..model.net import answered
from ..model.shape_net import load_model

FIRST_NUMBER, FORK_KINDS, TURNS, HELD = 183, 43, 4, 10          # 带推力的分叉的候选号（同 planner/fork_states.py；那个文件要仿真器的环境）
FORK_STRIDE = 8_000_000                                         # 分叉的编号 = 起点的种子 + FORK_STRIDE ×（候选号 + 1）
LARGE_FROM = 130000                                             # 大团的起点的种子从它起


def wall_grid(cfg):
    """格点上的各个 wall_strength（见本文件开头）。"""
    low, high, count = cfg["wall_grid"]["slow_factor"]
    return (np.geomspace(low, high, int(count)) - 1) / (cfg["wall_grid"]["tube_factor"] - 1)


def said_moves(models, batch, start_um):
    """几份模型对这一批各答一步，答的位移（批 × 2：沿、横，微米）取平均。"""
    places = []
    for model in models:
        with torch.no_grad():
            out = model(batch)
        present, _ = answered(out)
        best = out["inside"][..., 2].masked_fill(~present, -torch.inf).argmax(dim=1)
        places.append(out["inside"][torch.arange(len(best)), best, :2].numpy())
    return np.mean(places, axis=0) - start_um


def fit(models, batch, start_um, seen_um, used, cfg):
    """估（见本文件开头）。一次估很多段，每一段是同一个团连着的几步：
    batch      这些步的输入（data.take 给的那种；(段 × 步) 摊平成一维，一步一行）；wall、free_drift 两项由这里换掉
    start_um   （段 × 步 × 2）每一步开始时团的位置
    seen_um    （段 × 步 × 2）每一步实际挪了多少
    used       （段 × 步）这一步用不用
    返回 dict：wall（段）、free_um（段 × 2）、error_um（段：用上的各步预测误差的均方根）、by_wall_error_um（段 × 格点）、
    by_wall_free_um（段 × 格点 × 2）、walls（格点）。"""
    walls, (cases, steps) = wall_grid(cfg), used.shape
    eps, weight = cfg["epsilon_um"], used[..., None].astype(float)
    clumps_in = batch["free_drift"].shape[1]
    start = start_um.reshape(-1, 2)

    def said(free_um):
        """自由漂移取 free_um（段 × 2）时模型说的位移（段 × 步 × 2）。"""
        each = torch.as_tensor(np.repeat(free_um, steps, axis=0), dtype=torch.float32)
        batch["free_drift"] = each[:, None].expand(-1, clumps_in, -1).contiguous()
        return said_moves(models, batch, start).reshape(cases, steps, 2)

    errors, frees = np.zeros((cases, len(walls))), np.zeros((cases, len(walls), 2))
    for w, wall in enumerate(walls):
        batch["wall"] = torch.full((cases * steps,), float(wall))
        free_um = np.zeros((cases, 2))
        for _ in range(cfg["rounds"]):
            now = said(free_um)
            slope = np.stack([(said(free_um + eps * np.eye(2)[j]) - now) / eps for j in range(2)], axis=-1) * weight[..., None]   # 段 × 步 × 2 × 2
            normal = np.einsum("csij,csik->cjk", slope, slope) + cfg["damping"] * np.eye(2)
            free_um = free_um + np.linalg.solve(normal, np.einsum("csij,csi->cj", slope, (seen_um - now) * weight)[..., None])[..., 0]
        left = ((seen_um - said(free_um)) ** 2).sum(axis=-1) * used
        errors[:, w], frees[:, w] = np.sqrt(left.sum(axis=1) / np.maximum(used.sum(axis=1), 1)), free_um
    best = errors.argmin(axis=1)
    pick = np.arange(cases)
    return dict(wall=walls[best], free_um=frees[pick, best], error_um=errors[pick, best], by_wall_error_um=errors, by_wall_free_um=frees, walls=walls)


def kind_of(fork_kind):
    """第几种分叉（planner/fork_states.py 的 SLOPE_KINDS 的次序）→ 全关、四种坑、搬运里的哪一种。"""
    if fork_kind == 0:
        return "all_off"
    if fork_kind > 3 * HELD + 4:
        return "transport"
    number = TURNS if fork_kind > 3 * HELD else (fork_kind - 1) % HELD
    return ("one_pair_" if number <= TURNS else "three_pair_") + ("round" if number % (TURNS + 1) == TURNS else "long")


def offline(estimate_json, model_dir, data_dir, combos_json, out_json):
    """离线检验（见本文件开头）。真值：wall_strength = 这条分叉的组合的；自由漂移 = 这个组合的“全关”分叉的头一步（data.free_drift）。
    每条分叉、每个“用前几步”一个估计，OUT_JSON 里按“用前几步 × 哪一种分叉”和“用前几步 × 第几个组合”各报：
        forks                        几条分叉
        wall_abs_error_median        |估的 − 真的| 的中位数
        slow_factor_ratio_median、slow_factor_within_1p5   估的减慢倍数 ÷ 真的：中位数；落在 1 ÷ 1.5 到 1.5 之间的占几成
        free_error_um_median、free_true_um_median、free_within_20_percent   自由漂移：估的和真的相距多远的中位数、真值大小的中位数、
                                     相距不超过真值大小的 20 %（真值小于 10 微米时按 2 微米）的占几成
    with_pits = 全关的分叉以外的合在一起（不关声、只用带坑的步）。"""
    cfg = json.loads(Path(estimate_json).read_text())
    combos = {(int(seed), combo["slot"]): combo for mine in json.loads(Path(combos_json).read_text()).values() for seed, some in mine.items() for combo in some}
    loaded = [load_model(Path(model_dir) / f"seed{k}" / "combined") for k in range(3)]
    torch.set_num_threads(loaded[0][1]["training"]["threads"])
    models = [one[0] for one in loaded]
    read = data.load(data_dir, loaded[0][1])
    raw, x = read["data"], read["x"]
    behind = raw["fork_candidate"] - FIRST_NUMBER
    start_seed = raw["seed"] - FORK_STRIDE * (raw["fork_candidate"] + 1)
    rows = np.flatnonzero((behind >= 0) & (raw["clump"] == 0) & (start_seed >= LARGE_FROM))
    forks = np.unique(raw["seed"][rows])
    steps = max(cfg["offline"]["steps"])
    which = np.searchsorted(forks, raw["seed"][rows])
    first = np.full(len(forks), np.iinfo(np.int64).max)
    np.minimum.at(first, which, raw["step"][rows])
    order = raw["step"][rows] - first[which]                       # 这条样本是它那条分叉的第几步
    sorted_rows = np.argsort(which, kind="stable")
    table = np.repeat(rows[sorted_rows[np.searchsorted(which[sorted_rows], np.arange(len(forks)))]][:, None], steps, axis=1)   # 没有的步先填这条分叉的一行，used 是假
    there = np.zeros((len(forks), steps), bool)
    table[which[order < steps], order[order < steps]] = rows[order < steps]
    there[which[order < steps], order[order < steps]] = raw["after_mask"][rows[order < steps], 0]
    head = table[:, 0]
    slot, fork_kind = behind[head] // FORK_KINDS, behind[head] % FORK_KINDS
    mine = [combos[(int(seed), int(k))] for seed, k in zip(start_seed[head], slot)]
    wall_true = np.array([combo["wall_strength"] for combo in mine])
    free_true = data.free_drift(raw)[head]
    kinds = np.array([kind_of(k) for k in fork_kind])
    factor = lambda wall: 1 + wall * (cfg["wall_grid"]["tube_factor"] - 1)
    batch = data.take(x, torch.as_tensor(table.reshape(-1)))
    start_um = raw["before"][table, 0, :2].astype(float)
    seen_um = raw["after"][table, 0, :2] - start_um
    record = dict(estimate_json=str(estimate_json), model_dir=str(model_dir), data_dir=str(data_dir), forks=int(len(forks)),
                  walls=wall_grid(cfg).tolist(), slow_factors=factor(wall_grid(cfg)).tolist(), by_steps={})
    kept = dict(fork=forks, start_seed=start_seed[head], slot=slot, kind=kinds, wall_true=wall_true, free_true_um=free_true, steps_there=there)
    for count in cfg["offline"]["steps"]:
        used = there & (np.arange(steps) < count)
        made = fit(models, batch, start_um, seen_um, used, cfg)
        ratio = factor(made["wall"]) / factor(wall_true)
        apart, size = np.linalg.norm(made["free_um"] - free_true, axis=1), np.linalg.norm(free_true, axis=1)
        close = apart <= np.where(size < 10, 2.0, 0.2 * size)

        def told(keep):
            keep = keep & used.any(axis=1)
            return dict(forks=int(keep.sum()), wall_abs_error_median=float(np.median(np.abs(made["wall"] - wall_true)[keep])),
                        slow_factor_ratio_median=float(np.median(ratio[keep])), slow_factor_within_1p5=float(((ratio > 1 / 1.5) & (ratio < 1.5))[keep].mean()),
                        free_error_um_median=float(np.median(apart[keep])), free_true_um_median=float(np.median(size[keep])),
                        free_within_20_percent=float(close[keep].mean()), fit_error_um_median=float(np.median(made["error_um"][keep])))

        record["by_steps"][str(count)] = dict(
            by_kind={name: told(kinds == name) for name in ("all_off", "one_pair_long", "one_pair_round", "three_pair_long", "three_pair_round", "transport")},
            with_pits=told(kinds != "all_off"), every=told(np.ones(len(forks), bool)),
            by_slot={str(value): dict(told((slot == value) & (kinds != "all_off")), slow_factor_true_median=float(np.median(factor(wall_true)[slot == value])))
                     for value in sorted(set(slot.tolist()))})
        kept.update({f"wall_{count}": made["wall"], f"free_um_{count}": made["free_um"], f"error_um_{count}": made["error_um"],
                     f"by_wall_error_um_{count}": made["by_wall_error_um"]})
        print(count, "steps:", json.dumps(record["by_steps"][str(count)]["with_pits"]), flush=True)
    np.savez_compressed(Path(out_json).with_suffix(".npz"), **kept)
    Path(out_json).write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    dict(offline=offline)[sys.argv[1]](*sys.argv[2:])
