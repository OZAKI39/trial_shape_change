"""改动 2 第 7 条（模型的输入加“壁的强弱”这一个数；只改程序，不训练）的核对：
1. 以前训练好的模型（配置里没有 features.wall_strength）用现在的程序读进来，答的和改动前的程序逐位相同；
2. 配置里打开 features.wall_strength 的模型建得起来、能在带 wall_strength 的样本上算一遍，而且改这一个数答的会变（确实接进去了）。
用法：python model_input.py BEFORE_NET_PY MODEL_DIR OLD_DATA_DIR NEW_CONFIG_JSON NEW_DATA_DIR
"""
import importlib.util
import json
import sys
from pathlib import Path

import torch

from worldmodel.model import data, net

before_py, model_dir, old_data, new_config, new_data = sys.argv[1:6]
spec = importlib.util.spec_from_file_location("worldmodel.model.net_before", before_py)
before = importlib.util.module_from_spec(spec)
spec.loader.exec_module(before)

saved = torch.load(Path(model_dir) / "model.pt", weights_only=True)
cfg = saved["config"]
loaded = data.load(old_data, cfg)
batch = data.take(loaded["x"], torch.as_tensor(loaded["rows"]["validation"][:256]))
answers = []
for module in (before, net):
    model = module.ResponseModel(cfg, len(loaded["tones_Hz"]))
    model.load_state_dict(saved["state"])
    model.eval()
    with torch.no_grad():
        answers.append(model(batch))
same = all(torch.equal(answers[0][key], answers[1][key]) for key in answers[0] if torch.is_tensor(answers[0][key]))
print("old model:", model_dir, "wall_strength feature in its config:", cfg["features"].get("wall_strength"),
      "| outputs compared:", sorted(key for key in answers[0] if torch.is_tensor(answers[0][key])), "| identical to the code before:", same)

cfg = json.loads(Path(new_config).read_text())
# 练习题的标准答案是按 12-08 那批样本另算的文件，新的一批没有；这里只核对网络的输入，读样本时先不带练习题
loaded = data.load(new_data, {key: value for key, value in cfg.items() if key != "practice"})
rows = torch.as_tensor(loaded["rows"]["train"][:64])
batch = data.take(loaded["x"], rows)
torch.manual_seed(0)
model = net.ResponseModel(cfg, len(loaded["tones_Hz"]))
# 刚建好的网络里，出答案的最后一层有的是从 0 开始的（答案 = 原样 + 改动量，改动量一开始是 0），那样看不出输入接没接上；
# 所以这里把全部参数换成随机的小数再比（只在这个核对里换，不存盘）
with torch.no_grad():
    for parameter in model.parameters():
        parameter.normal_(0.0, 0.05)
model.eval()
with torch.no_grad():
    first = model(batch)
    other = model(dict(batch, wall=batch["wall"] + 1.0))
changed = {key: float((first[key] - other[key]).abs().max()) for key in first if torch.is_tensor(first[key]) and first[key].is_floating_point()}
print("new config:", new_config, "wall_strength feature:", cfg["features"]["wall_strength"], "| first layer of the knob reader takes", model.knobs[0].in_features,
      "numbers | wall values in the batch:", [round(float(v), 3) for v in batch["wall"][:5]], "| parameters:", sum(p.numel() for p in model.parameters()))
print("largest change of each output when the wall strength is raised by 1:", {key: round(value, 5) for key, value in changed.items()})
