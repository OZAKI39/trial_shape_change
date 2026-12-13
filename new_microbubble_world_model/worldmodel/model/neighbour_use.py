""""主要的团 + 近邻"的模型答主要的团的时候，用不用近邻：不重新训练，只改交给它的近邻，看答案变不变。

用法（在本工程根目录，用带 PyTorch 的环境；模型的配置里 data.main_clump 要为真）：
    python -m worldmodel.model.neighbour_use MODEL_DIR DATA_DIR
只用 4 个团都在的测试样本。主要的团、旋钮都不动，做两件事：
    换掉  三个近邻换成另一条测试样本里的三个近邻，摆在主要的团周围同样的相对位置上（那条样本里它们相对自己主要的团在哪，
          这里就相对这个主要的团在哪）。换来的近邻有一个落在样本里的团到过的范围之外的，另找一条（最多找 TRIES 次）。
    挪动  最近的那个近邻沿着它原来的方向挪近或挪远，让它和主要的团边到边隔 PLACED_GAPS_UM 里的每一个距离；
          另外两个近邻不动。挪完以后三个近邻按远近重新排好（交给模型的近邻本来就是从近到远排的）。
模型给主要的团的答案 = 4 个格子里把握最高的那个。
写出 MODEL_DIR/NEIGHBOUR_USE.npz（N = 用到的测试样本数，G = PLACED_GAPS_UM 的个数）：
    row                         dataset_main_clump.npz 的第几行（N）
    real, real_pieces           近邻原样时：答的 8 个数（N × 8）、4 个格子的把握之和（N）
    swapped, swapped_pieces     换掉以后的；swapped_ok（N）：找到了能换的那一条
    toward                      从主要的团指向最近的近邻的单位方向（N × 2，沿、横）
    placed_gaps_um              G 个距离
    placed, placed_pieces       最近的近邻挪到每个距离以后的（G × N × 8、G × N）；placed_ok（G × N）：挪到的位置在范围之内
带"近邻的泡会不会混进来"出口的模型（配置里有 mix_in）另有（上面的答案都是不告诉它真实情况、按它自己的把握过半算的）：
    real_mix, swapped_mix       三个近邻各自"会混进来"的把握（N × 3，从近到远）
    real_if, swapped_if         假设最近的那个近邻混进来了，给主要的团的答案（N × 8）
    real_near, swapped_near     最近的那个近邻的面积（平方微米）和它离主要的团边到边隔多远（微米）（N × 2）
    placed_mix, placed_if       被挪动的那个近邻"会混进来"的把握（G × N），和假设它混进来了的答案（G × N × 8）
    blank_mix, blank_if         近邻原样，但连线上传的话换成全部样本、全部连线上的话的平均（wiring.py 的办法：消息里不再有任何
                                "近邻是谁、在哪"的内容；格子仍然能直接读到近邻的笔记）：三个近邻各自的把握（N × 3）、假设最近的近邻混进来了的答案（N × 8）
"""

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import clumps, data
from .net import ResponseModel
from .wiring import Blank

PLACED_GAPS_UM = (5.0, 15.0, 30.0, 60.0, 120.0, 320.0)  # 各落在 figures.nearby 的六档（<10、10–20、20–40、40–80、80–160、>160 微米）里
TRIES = 20
SEED = 0


def answers(model, batch):
    """模型给主要的团的答案：把握最高的那个格子的 8 个数（样本 × 8），和 4 个格子的把握之和（样本）。"""
    with torch.no_grad():
        out = model(batch)
    sure = out["presence"].sigmoid()
    return clumps.to_numbers(out["inside"])[torch.arange(len(sure)), sure.argmax(dim=1)].numpy(), sure.sum(dim=1).numpy()


def mixing(model, batch, which):
    """带"混进来"出口的模型：每个近邻的把握（样本 × 近邻），和假设排在第 which 位（1 = 最近）的那个近邻混进来了时给主要的团的答案（样本 × 8）。"""
    flags = torch.zeros(len(which), batch["before_inside"].shape[1] - 1)
    flags[torch.arange(len(which)), which - 1] = 1.0
    with torch.no_grad():
        out = model(dict(batch, mixed=flags))
    sure = out["presence"].sigmoid()
    return out["mix"].sigmoid().numpy(), clumps.to_numbers(out["inside"])[torch.arange(len(sure)), sure.argmax(dim=1)].numpy()


def nearest(batch):
    """最近的那个近邻的面积（平方微米）和它离主要的团边到边隔多远（微米）（样本 × 2）。"""
    inside = batch["before_inside"]
    radius = clumps.diameter_um(inside) / 2
    gap = (inside[:, 1, :2] - inside[:, 0, :2]).norm(dim=-1) - radius[:, 1] - radius[:, 0]
    return torch.stack([clumps.to_numbers(inside)[:, 1, 2], gap], dim=1).numpy()


def with_neighbours(batch, inside, move, has_move):
    """这一批样本换上给的这些团（第 0 个是主要的团），近邻按离主要的团边到边的远近重新排好。
    返回（新的一批, 原来排第 1 的那个近邻现在排第几）。"""
    radius = clumps.diameter_um(inside) / 2
    gap = (inside[:, 1:, :2] - inside[:, :1, :2]).norm(dim=-1) - radius[:, 1:] - radius[:, :1]
    order = torch.cat([torch.zeros(len(gap), 1, dtype=torch.long), 1 + gap.argsort(dim=1)], dim=1)
    pick = lambda values: values.gather(1, order.reshape(order.shape + (1,) * (values.dim() - 2)).expand(-1, -1, *values.shape[2:]))
    return dict(batch, before_inside=pick(inside), before_move=pick(move), before_has_move=pick(has_move)), (order == 1).float().argmax(dim=1)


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
    inside, move, has_move = batch["before_inside"], batch["before_move"], batch["before_has_move"]
    seen = torch.as_tensor(raw["before"][..., :2][raw["before_mask"]])
    low, high = seen.min(dim=0).values, seen.max(dim=0).values  # 样本里的团到过的范围（沿、横）
    within = lambda place: ((place >= low) & (place <= high)).all(dim=-1)
    rng = np.random.default_rng(SEED)
    real, real_pieces = answers(model, batch)
    first = torch.ones(len(rows), dtype=torch.long)
    more = {}
    if cfg.get("mix_in"):
        more["real_mix"], more["real_if"] = mixing(model, batch, first)
        more["real_near"] = nearest(batch)
        # 连线上传的话换成平均：这里 4 个团都在，连线就是主要的团（第 0 个）和每个近邻之间来回的 6 条
        centre = torch.arange(inside.shape[1]) == 0
        linked = (centre[:, None] ^ centre[None, :])[None, :, :, None].expand(len(rows), -1, -1, -1)
        messages = model.message
        model.message = nn.ModuleList(Blank(message, linked) for message in messages)
        more["blank_mix"], more["blank_if"] = mixing(model, batch, first)
        model.message = messages

    # 换掉
    partner = torch.full((len(rows),), -1)
    for _ in range(TRIES):
        other = torch.as_tensor(rng.permutation(len(rows)))
        shifted = inside[other][:, 1:, :2] - inside[other][:, :1, :2] + inside[:, :1, :2]
        fits = within(shifted).all(dim=1) & (other != torch.arange(len(rows))) & (partner < 0)
        partner[fits] = other[fits]
    found = partner >= 0
    partner = partner.clamp_min(0)
    changed = inside.clone()
    changed[:, 1:] = inside[partner][:, 1:]
    changed[:, 1:, :2] += inside[:, :1, :2] - inside[partner][:, :1, :2]
    other_move, other_has_move = move.clone(), has_move.clone()
    other_move[:, 1:], other_has_move[:, 1:] = move[partner][:, 1:], has_move[partner][:, 1:]
    other_batch, _ = with_neighbours(batch, changed, other_move, other_has_move)
    swapped, swapped_pieces = answers(model, other_batch)
    if cfg.get("mix_in"):
        more["swapped_mix"], more["swapped_if"] = mixing(model, other_batch, first)
        more["swapped_near"] = nearest(other_batch)

    # 挪动最近的近邻
    radius = clumps.diameter_um(inside) / 2
    toward = inside[:, 1, :2] - inside[:, 0, :2]
    toward = toward / toward.norm(dim=-1, keepdim=True)
    placed, placed_pieces, placed_ok, placed_mix, placed_if = [], [], [], [], []
    for gap in PLACED_GAPS_UM:
        changed = inside.clone()
        changed[:, 1, :2] = inside[:, 0, :2] + toward * (gap + radius[:, 0] + radius[:, 1])[:, None]
        moved_batch, where = with_neighbours(batch, changed, move, has_move)
        numbers, pieces = answers(model, moved_batch)
        if cfg.get("mix_in"):
            sure, if_mixed = mixing(model, moved_batch, where)
            placed_mix.append(sure[np.arange(len(rows)), where.numpy() - 1])
            placed_if.append(if_mixed)
        placed.append(numbers)
        placed_pieces.append(pieces)
        placed_ok.append(within(changed[:, 1, :2]).numpy())
    if cfg.get("mix_in"):
        more.update(placed_mix=np.array(placed_mix), placed_if=np.array(placed_if))
    np.savez_compressed(model_dir / "NEIGHBOUR_USE.npz", row=rows, real=real, real_pieces=real_pieces, swapped=swapped, swapped_pieces=swapped_pieces,
                        swapped_ok=found.numpy(), toward=toward.numpy(), placed_gaps_um=np.array(PLACED_GAPS_UM), placed=np.array(placed),
                        placed_pieces=np.array(placed_pieces), placed_ok=np.array(placed_ok), **more)
    start = raw["before"][rows, 0]
    middle = lambda values: np.round(np.percentile(values, [25, 50, 75]), 3)
    ok = found.numpy()
    print(len(rows), "test examples; neighbours swapped in", int(ok.sum()))
    print("stated move um (25/50/75 %)", middle(np.hypot(*(real[:, :2] - start[:, :2]).T)),
          "| answer shifts when the neighbours are swapped", middle(np.hypot(*(swapped[ok, :2] - real[ok, :2]).T)),
          "| answered area changes (|ln ratio|)", middle(np.abs(np.log(swapped[ok, 2] / real[ok, 2]))))
    for gap, numbers, fine in zip(PLACED_GAPS_UM, placed, placed_ok):
        print(f"nearest neighbour placed at {gap:5.0f} um ({int(fine.sum())} examples): answered growth of the area (mean ln ratio) "
              f"{np.log(numbers[fine, 2] / start[fine, 2]).mean():+.4f}, move toward the neighbour {((numbers[fine, :2] - start[fine, :2]) * toward.numpy()[fine]).sum(1).mean():+.3f} um")


if __name__ == "__main__":
    main(*sys.argv[1:3])
