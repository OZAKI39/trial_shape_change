"""规划程序第一次测试的第三步：把仿真器算出的结果和目标比。

用法（在本工程根目录，用带 PyTorch 的环境）：
    python -m worldmodel.planner.judge MODEL_DIR DATA_DIR TEST_DIR [OUT_DIR]
TEST_DIR：已经有 PLANS.npz、EXECUTED.npz 的那个文件夹。写出 OUT_DIR/JUDGED.npz（OUT_DIR 不写就是 TEST_DIR）。

仿真器算出来的结果有两种比法，和挑旋钮的模型是哪一种无关，两种都算：
    所有的团        目标 = 那 4 个团一步以后变成的全部的团；这边 = 仿真器算出来由那 4 个团变来的全部的团
    只看主要的团    目标 = 主要的团该变成的团；这边 = 仿真器算出来由主要的团变来的团（名字里带 main_）
主要的团 = 要挪得最远的那个目标团由之变来的那个团（plan.main_clumps）。

JUDGED.npz（第一维都是案例；"格子" = dataset.npz 里目标的 8 个格子）：
    goal_mask（案例 × 格子）        目标里哪些格子有团
    needed_um（案例 × 格子）        每个目标团要挪多远（目标团的位置 − 它由之变来的那个团此刻的位置）
    main                           要挪得最远的那个目标团在第几个格子
    clump                          主要的团是此刻的第几个团（面积从大到小，从 0 数）
    main_goal_mask（案例 × 格子）   目标里哪些格子是主要的团变成的
    goal_main_others               目标里主要的团变成的团，不是从主要的团来的泡最多占几成（0 = 没有别处的泡混进来）
    每一种"这边的团"各有下面几项，名字前面是：still（猜它不动：起点的团原样）、EXECUTED.npz 里有的各组（replay、planner、
    first、random：仿真器照这一组旋钮算出来的团）：
        _score                     离目标多远（search.goal_distance：配上的各对差多少相加，没配上的每个算 unpaired）
        _apart_um（案例 × 格子）    每个目标团和配给它的那个团中心相距几微米；没配上是 nan
        _progress（案例 × 格子）    配给它的那个团，在"该挪的方向"上走了该挪的几成（1 = 正好到，0 = 没动，负 = 走反了）；没配上是 nan
        _pair（案例 × 格子）        配给每个目标团的是这边的第几个团；没配上是 -1
        _count                     这边一共有几个团
        _main_score、_main_apart_um、_main_progress、_main_pair、_main_count    同样五项，只看主要的团的比法
        _main_others               由主要的团变来的团里，不是从主要的团来的泡最多占几成（仿真器算出来的各组才有）
    <组>_done                      仿真器这一步有没有算完
    <组>_same_start                重画以后量出来的起点（4 个团的 8 个数）和原来的样本是不是一样
                                   没算完的、起点不一样的不算数：_score、_apart_um、_progress、_count、_main_others 是 nan
    模型认为照这一组旋钮会得到的团（PLANS.npz 里的每一组都有），按模型是哪一种只有一种比法：
        答 4 个团的模型                <组>_believed_score、_apart_um、_progress、_pair、_count（所有的团）
        "主要的团 + 近邻"的模型        <组>_believed_main_score、…（只看主要的团）
    带出口的模型这几项是各种假设（哪几个近邻混进来了）按模型认为各有几成可能加权的平均；_pair 取最可能的那种假设的。
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from ..model import clumps
from . import plan, search

SAME_START = 1e-3  # 重画的起点和原来样本的起点，8 个数里最多差这么多才算同一个起点（同一批画面、同一个跟踪程序，应当一模一样）


def compare(model_cfg, unpaired, numbers, mask, goal, goal_mask, origin, sure=None):
    """一批"这边的团"（numbers：案例 × 个数 × 8 个数）和各自的目标比。origin（案例 × 格子 × 2）：每个目标团由之变来的那个团此刻的位置。
    返回 dict：score、apart_um、progress、pair、count（见本文件开头）。"""
    number = lambda v: torch.as_tensor(np.asarray(v), dtype=torch.float32)
    inside, goal_inside = clumps.to_inside(number(numbers)), clumps.to_inside(number(goal))
    score, (sample, a, t, apart) = search.goal_distance(model_cfg, unpaired, inside, torch.as_tensor(mask), goal_inside, torch.as_tensor(goal_mask),
                                                        None if sure is None else number(sure))
    apart_um, progress, pair = np.full(goal_mask.shape, np.nan), np.full(goal_mask.shape, np.nan), np.full(goal_mask.shape, -1)
    apart_um[sample, t], pair[sample, t] = apart, a
    needed, went = goal[sample, t, :2] - origin[sample, t], numbers[sample, a, :2] - origin[sample, t]
    progress[sample, t] = (needed * went).sum(axis=1) / np.maximum((needed ** 2).sum(axis=1), 1e-12)
    return dict(score=score.numpy(), apart_um=apart_um, progress=progress, pair=pair, count=mask.sum(axis=1))


def weighted(each, weight):
    """几种假设各自的比较结果（compare 给出的 dict）按各假设有几成可能（weight：案例 × 假设）加权平均。
    某种假设下没配上的目标团不参加 apart_um、progress 的平均；pair 取最可能的那种假设的。"""
    out = {key: sum(share * one[key] for one, share in zip(each, weight.T)) for key in ("score", "count")}
    for key in ("apart_um", "progress"):
        values = np.stack([one[key] for one in each])
        share = weight.T[:, :, None] * np.isfinite(values)
        total = share.sum(axis=0)
        out[key] = np.where(total > 0, (share * np.nan_to_num(values)).sum(axis=0) / np.maximum(total, 1e-12), np.nan)
    out["pair"] = np.stack([one["pair"] for one in each])[weight.argmax(axis=1), np.arange(len(weight))]
    return out


def others_share(after_from, mine, clump):
    """由主要的团变来的团（mine：案例 × 格子）里，不是从主要的团来的泡最多占几成（案例）；一个由它变来的团都没有时是 nan。"""
    share = np.where(mine, 1.0 - after_from[np.arange(len(clump)), :, clump], 0.0).max(axis=1)
    return np.where(mine.any(axis=1), share, np.nan)


def main(model_dir, data_dir, test_dir, out_dir=None):
    test_dir = Path(test_dir)
    record = json.loads((test_dir / "PLANS.json").read_text())
    unpaired = record["settings"]["score"]["unpaired"]
    model_cfg = torch.load(Path(model_dir) / "model.pt", weights_only=True)["config"]
    raw, plans, executed = (np.load(path) for path in (Path(data_dir) / "dataset.npz", test_dir / "PLANS.npz", test_dir / "EXECUTED.npz"))
    raw = {name: raw[name] for name in ("before", "before_mask", "after", "after_mask", "after_from")}
    rows = plans["row"]
    cases = np.arange(len(rows))
    goal, goal_mask = raw["after"][rows], raw["after_mask"][rows]
    before, before_mask = raw["before"][rows][:, :, :8], raw["before_mask"][rows]
    origin = np.take_along_axis(before[:, :, :2], raw["after_from"][rows].argmax(axis=2)[:, :, None], axis=1)
    main_slot, clump = plan.main_clumps(raw, rows)
    main_goal_mask = goal_mask & (raw["after_from"][rows][cases, :, clump] > 0)
    out = dict(goal_mask=goal_mask, needed_um=plan.needed_moves(raw, rows), main=main_slot, clump=clump, main_goal_mask=main_goal_mask,
               goal_main_others=others_share(raw["after_from"][rows], main_goal_mask, clump))

    def keep(name, result, counted=None):
        for key, value in result.items():
            if key != "pair":
                value = value.astype(float)
                if counted is not None:
                    value[~counted] = np.nan
            out[f"{name}_{key}"] = value

    keep("still", compare(model_cfg, unpaired, before, before_mask, goal, goal_mask, origin))
    keep("still_main", compare(model_cfg, unpaired, before, np.arange(before.shape[1]) == clump[:, None], goal, main_goal_mask, origin))
    shown = ["still"]
    for group in record["groups"]:
        if f"{group}_done" in executed:
            shown.append(group)
            done = executed[f"{group}_done"]
            same = done & (np.abs(executed[f"{group}_before"][:, :, :8] - before).max(axis=(1, 2)) < SAME_START)
            out[f"{group}_done"], out[f"{group}_same_start"] = done, same
            after, after_mask, after_from = (executed[f"{group}_{name}"] for name in ("after", "after_mask", "after_from"))
            mine = after_mask & (after_from[cases, :, clump] > 0)
            keep(group, compare(model_cfg, unpaired, after, after_mask, goal, goal_mask, origin), same)
            keep(f"{group}_main", compare(model_cfg, unpaired, after, mine, goal, main_goal_mask, origin), same)
            out[f"{group}_main_others"] = np.where(same, others_share(after_from, mine, clump), np.nan)
        weight = plans[f"{group}_weight"] if f"{group}_weight" in plans else np.ones((len(rows), 1))
        answer = plans[f"{group}_answer"].reshape(len(rows), weight.shape[1], -1, 8)
        sure = plans[f"{group}_sure"].reshape(len(rows), weight.shape[1], -1)
        mask, name = (main_goal_mask, f"{group}_believed_main") if record.get("main_clump") else (goal_mask, f"{group}_believed")
        keep(name, weighted([compare(model_cfg, unpaired, answer[:, k], sure[:, k] > 0.5, goal, mask, origin, sure[:, k])
                             for k in range(weight.shape[1])], weight))
    out_dir = Path(out_dir or test_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "JUDGED.npz", **out)
    main_clump = (cases, main_slot)
    print("cases", len(rows))
    for name in shown:
        print(f"{name:8s} counted {int(np.isfinite(out[name + '_score']).sum()):3d}  score median {np.nanmedian(out[name + '_score']):6.2f}  "
              f"main clump apart median {np.nanmedian(out[name + '_apart_um'][main_clump]):6.2f} um  progress median {np.nanmedian(out[name + '_progress'][main_clump]):5.2f}"
              f"  | main clump only: score median {np.nanmedian(out[name + '_main_score']):6.2f}  apart median {np.nanmedian(out[name + '_main_apart_um'][main_clump]):6.2f} um")


if __name__ == "__main__":
    main(*sys.argv[1:5])
