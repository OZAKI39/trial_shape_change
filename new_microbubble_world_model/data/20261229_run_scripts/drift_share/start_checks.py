"""README 第 71 节，开训前的两件核对（用户 2026-12-29 “对第 70 节的答复”第二部分）。不训练，不算仿真。

新结构 = 默认模型的权重 + 自由漂移这项输入（多出来的 2 列是 0）+ 自由漂移直接加进位置的答案（份额从 start 起；model/net.py）。
    ① 平放的样本（自由漂移是 0）上，新结构的答案和默认模型逐位相同。
    ② 全关、自由漂移不是 0 的样本上，新结构的位置 − 默认模型的位置 = 起点的份额 × 交进去的自由漂移；别的数逐位相同。
另报：开着声、自由漂移不是 0 的样本上同一个差（起点时两个份额相等，S = 份额 × I，所以也应当是 份额 × 自由漂移）。

用法（在本工程根目录，用带 PyTorch 的环境）：
    python data/20261229_run_scripts/drift_share/start_checks.py MODEL_JSON PREVIOUS_DIR DATA_DIR OUT_JSON
MODEL_JSON    新结构的配置（configs/model_field_unit_drift_share.json）
PREVIOUS_DIR  默认模型的文件夹（用它的 seed0、seed1、seed2 的 base）
DATA_DIR      训练用的样本文件夹（dataset_main_clump.npz）
三个种子各核一遍。平放的样本每 EVERY 条取一条，自由漂移不是 0 的全关样本全取，开着声的每 EVERY 条取一条。
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from worldmodel.model import data
from worldmodel.model.net import ResponseModel
from worldmodel.model.train import earlier_state

EVERY, BATCH = 10, 2048
SAME = ("presence", "reference", "points", "mix", "alive", "failure")        # 这几项输出两边都应当逐位相同


def answers(model, x, rows):
    """一份模型对这些样本的输出（各项接起来）。"""
    made = {}
    with torch.no_grad():
        for start in range(0, len(rows), BATCH):
            for name, values in model(data.take(x, torch.as_tensor(rows[start:start + BATCH]))).items():
                made.setdefault(name, []).append(values)
    return {name: torch.cat(parts) for name, parts in made.items()}


model_json, previous_dir, data_dir, out_json = sys.argv[1:]
cfg = json.loads(Path(model_json).read_text())
loaded = data.load(data_dir, cfg)
x, raw = loaded["x"], loaded["data"]
torch.set_num_threads(cfg["training"]["threads"])
drifting = (x["free_drift"] != 0).any(-1).any(-1).numpy()
silent = (raw["strength"] == 0).all(1)
groups = dict(flat=np.flatnonzero(~drifting)[::EVERY], all_off_with_drift=np.flatnonzero(drifting & silent),
              sound_on_with_drift=np.flatnonzero(drifting & ~silent)[::EVERY])
record = dict(model_json=model_json, previous_dir=previous_dir, data_dir=data_dir, rows=int(len(drifting)), every=EVERY,
              start_share=cfg["features"]["free_drift_share"]["start"], seeds={})
for k in range(3):
    saved = torch.load(Path(previous_dir) / f"seed{k}" / "base" / "model.pt", weights_only=True)
    old = ResponseModel(saved["config"], len(saved["tones_Hz"]))
    old.load_state_dict(saved["state"])
    new = ResponseModel(cfg, len(loaded["tones_Hz"]))
    new.load_state_dict(earlier_state(new, Path(previous_dir) / f"seed{k}" / "base"))
    old.eval(), new.eval()
    mine = {}
    for name, rows in groups.items():
        a, b = answers(old, x, rows), answers(new, x, rows)
        same = {key: bool(torch.equal(a[key], b[key])) for key in SAME if key in a}
        same["inside_other_seven"] = bool(torch.equal(a["inside"][..., 2:], b["inside"][..., 2:]))
        same["inside_place"] = bool(torch.equal(a["inside"][..., :2], b["inside"][..., :2]))
        expected = b["drift_share"].mean(-1, keepdim=True) * x["free_drift"][torch.as_tensor(rows)][:, :1]      # 份额 × 自由漂移（批 × 格子 × 2）
        off = (b["inside"][..., :2] - a["inside"][..., :2] - expected).abs()
        mine[name] = dict(samples=int(len(rows)), bitwise_same=same, share_min=float(b["drift_share"].min()), share_max=float(b["drift_share"].max()),
                          free_drift_largest_um=float(x["free_drift"][torch.as_tensor(rows)].abs().max()),
                          place_difference_minus_share_times_drift_largest_um=float(off.max()))
        print(k, name, json.dumps(mine[name]), flush=True)
    record["seeds"][str(k)] = mine
record["check_1_flat_bitwise_same"] = bool(all(all(one["flat"]["bitwise_same"].values()) for one in record["seeds"].values()))
record["check_2_all_off_largest_um"] = max(one["all_off_with_drift"]["place_difference_minus_share_times_drift_largest_um"] for one in record["seeds"].values())
record["check_2_other_outputs_bitwise_same"] = bool(all(all(value for key, value in one["all_off_with_drift"]["bitwise_same"].items() if key != "inside_place")
                                                        for one in record["seeds"].values()))
Path(out_json).write_text(json.dumps(record, indent=1) + "\n")
print(json.dumps({key: value for key, value in record.items() if key != "seeds"}, indent=1))
