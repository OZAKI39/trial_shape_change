"""模型答一个团的时候用不用别的团：把交给它的另外三个团换成别的测试样本里的三个团，看它给这个团的答案变多少。

用法（在本工程根目录，用带 PyTorch 的环境）：
    python -m worldmodel.model.neighbours MODEL_DIR DATA_DIR
只用 4 个团都在的测试样本。每条样本、每个团各做 SWAPS 次：留下这个团和这一步的旋钮不动，另外三个位置换成随机另一条
测试样本里那三个位置上的团。换来的团离留下的团不到 CLEAR_UM 的不算（免得压在它身上）；原样时、换了以后，
模型给这个团的答案（指着它的格子里把握最高的那个）把握都要过半才算。
写出 MODEL_DIR/NEIGHBOURS.npz（一行 = 一次"留一个、换三个"）：
    row, clump        dataset.npz 的第几行、留下的是交给模型的第几个团
    stated_move_um    原样时模型说这个团一步挪多远
    change_um         换了另外三个团以后，模型给这个团的答案的位置变了多少
    place_um, swapped_place_um   原样时、换了以后，模型给这个团的答案的位置（沿、横）
"""

import sys
from pathlib import Path

import numpy as np
import torch

from . import clumps, data
from .net import ResponseModel

SWAPS = 3         # 每个团换几次
CLEAR_UM = 100.0  # 换来的团离留下的团至少这么远
SEED = 0


def places(model, batch):
    """每条样本里每个团：模型给它的答案的位置（样本 × 团 × 2，微米），和这个答案的把握（样本 × 团）。
    一个团的答案 = 指着它的格子里把握最高的那个；没有格子指着它时把握是 -1。"""
    with torch.no_grad():
        out = model(batch)
    sure, numbers, points = out["presence"].sigmoid(), clumps.to_numbers(out["inside"]), out["points"].argmax(dim=2)
    every = torch.arange(len(sure))
    place, confidence = [], []
    for clump in range(batch["before_mask"].shape[1]):
        mine = torch.where(points == clump, sure, torch.full_like(sure, -1.0))
        best = mine.argmax(dim=1)
        place.append(numbers[every, best, :2])
        confidence.append(mine[every, best])
    return torch.stack(place, dim=1).numpy(), torch.stack(confidence, dim=1).numpy()


def main(model_dir, data_dir):
    model_dir = Path(model_dir)
    saved = torch.load(model_dir / "model.pt", weights_only=True)
    cfg = saved["config"]
    loaded = data.load(Path(data_dir), cfg)
    x, raw = loaded["x"], loaded["data"]
    model = ResponseModel(cfg, len(loaded["tones_Hz"]))
    model.load_state_dict(saved["state"])
    model.eval()
    rows = loaded["rows"]["test"]
    rows = rows[raw["before_mask"][rows].all(axis=1)]
    batch = data.take(x, torch.as_tensor(rows))
    before = raw["before"][rows][:, :, :2]
    place, confidence = places(model, batch)
    rng = np.random.default_rng(SEED)
    out = dict(row=[], clump=[], stated_move_um=[], change_um=[], place_um=[], swapped_place_um=[])
    for _ in range(SWAPS):
        other = rng.permutation(len(rows))
        for clump in range(before.shape[1]):
            swapped = dict(batch)
            for name in ("before_inside", "before_move", "before_has_move"):
                swapped[name] = batch[name][other].clone()
                swapped[name][:, clump] = batch[name][:, clump]
            apart = np.hypot(*(before[other] - before[:, [clump]]).transpose(2, 0, 1))
            apart[:, clump] = np.inf
            new_place, new_confidence = places(model, swapped)
            fine = (apart.min(axis=1) > CLEAR_UM) & (confidence[:, clump] > 0.5) & (new_confidence[:, clump] > 0.5)
            out["row"].append(rows[fine])
            out["clump"].append(np.full(int(fine.sum()), clump))
            out["stated_move_um"].append(np.hypot(*(place[:, clump] - before[:, clump]).T)[fine])
            out["change_um"].append(np.hypot(*(new_place[:, clump] - place[:, clump]).T)[fine])
            out["place_um"].append(place[fine, clump])
            out["swapped_place_um"].append(new_place[fine, clump])
    out = {name: np.concatenate(values) for name, values in out.items()}
    np.savez_compressed(model_dir / "NEIGHBOURS.npz", **out)
    middle = lambda values: np.round(np.percentile(values, [25, 50, 75]), 2)
    print(len(out["row"]), "swaps on", len(rows), "samples; stated move um (25/50/75 %)", middle(out["stated_move_um"]),
          "change when the other three are swapped", middle(out["change_um"]))


if __name__ == "__main__":
    main(*sys.argv[1:3])
