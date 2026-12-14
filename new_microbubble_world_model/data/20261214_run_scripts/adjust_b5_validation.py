"""B5：训练程序里“验证误差按随机步 / 设计步分开算”的那几行，用已有的模型只做推断走一遍（不训练）。"""
import sys
import torch
from worldmodel.model import data, train
from worldmodel.model.net import ResponseModel

saved = torch.load(sys.argv[1] + "/model.pt", weights_only=True)
cfg = saved["config"]
loaded = data.load(sys.argv[2], cfg)
rows = {name: torch.as_tensor(r) for name, r in loaded["rows"].items()}
designed = loaded["data"]["step_class"][loaded["rows"]["validation"]] > 0
by_action = {name: rows["validation"][torch.as_tensor(keep)] for name, keep in (("random", ~designed), ("designed", designed)) if keep.any()}
model = ResponseModel(cfg, len(saved["tones_Hz"]))
model.load_state_dict(saved["state"])
model.eval()
with torch.no_grad():
    validation = train.two_steps(cfg, model, loaded, rows["validation"])[1]
    validation["by_action"] = {name: train.two_steps(cfg, model, loaded, r)[1] for name, r in by_action.items()}
print("validation samples", len(rows["validation"]), {name: len(r) for name, r in by_action.items()})
print("all", {k: round(v, 3) for k, v in validation.items() if k != "by_action"})
for name, parts in validation["by_action"].items():
    print(name, {k: round(v, 3) for k, v in parts.items()})
