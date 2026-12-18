"""核对（2026-12-18 之二的改动清单，改动 1）：形状小网络改成按存的输入名单读以后，旧模型（shape_net.pt 里没存名单，按原来的 15 个输入读）
在第 45 节合起来的数据上一次连推的整段结果，和第 45 节存下的 CHECK_HOLDS_SCOPE.npz 逐位相同。只做一次连推，不抽样。

用法（在本工程根目录，用带 PyTorch 的环境）：
    PYTHONPATH=. python models/20261218_held_steps/same_old_rollout.py MODEL_DIR DATA_DIR
MODEL_DIR 里要有第 45 节 check_holds --largest-fraction-min 0.5 写的 CHECK_HOLDS_SCOPE.npz。每一项打印是不是逐位相同。
"""

import sys
from pathlib import Path

import numpy as np
import torch

from worldmodel.model import check, data
from worldmodel.model.check_holds import ends, holds, ratio_ln, roll
from worldmodel.model.shape_net import load_model

model_dir, data_dir = Path(sys.argv[1]), sys.argv[2]
model, cfg, _ = load_model(model_dir)
cfg, _ = check.scoped(cfg, 0.5)
torch.set_num_threads(cfg["training"]["threads"])
loaded = data.load(data_dir, cfg)
chains = holds(loaded["data"], loaded["rows"]["test"])
first, _, start, _, true = ends(loaded["x"], chains)
with torch.no_grad():
    said_end, complete, _ = roll(model, loaded["x"], chains)
stored = np.load(model_dir / "CHECK_HOLDS_SCOPE.npz")
now = dict(first_row=first, true_change_ln=true, answered=complete, model_change_ln=ratio_ln(said_end) - start)
print("shape net inputs:", len(model.shape.names), "holds:", len(chains))
for name, values in now.items():
    print(name, "bit-identical" if np.array_equal(values, stored[name], equal_nan=True) else "DIFFERENT")
