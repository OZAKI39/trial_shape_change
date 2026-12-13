"""不再算仿真的核对：同一种模型的几次训练，各给"已经有仿真器结果的几组旋钮"打一遍分。

用法（在本工程根目录，用带 PyTorch 的环境）：
    python -m worldmodel.planner.together PLANNER_JSON DATA_DIR FIRST_DIR TEST_DIR OUT_NPZ MODEL_DIR [MODEL_DIR …]
FIRST_DIR：第一次测试的文件夹（PLANS.npz 里有随便抽的旋钮、第一次测试的规划程序挑的旋钮、原来的旋钮）。
TEST_DIR：每个 MODEL_DIR 在里面有一个同名文件夹（planner.plan 写的 PLANS.npz：这次训练的规划程序挑的旋钮）。
MODEL_DIR：同一种"主要的团 + 近邻"模型的几次训练。

每个案例有这几组旋钮：random、first model、original，再加每次训练的规划程序各自挑的一组。每次训练给每一组打一遍分
（search.believed_distance，和规划程序挑旋钮时打分是同一个算法）。写出 OUT_NPZ：
    models                         几次训练的名字
    sets                           几组旋钮的名字（random、first model、original，然后是各次训练的名字）
    believed（训练 × 组 × 案例）    这次训练认为照这组旋钮算完，主要的团变成的团离目标多远
按这些分重新挑一组（一次训练的分、几次的平均、几次里最差的），再看挑出的那一组仿真器算出来怎样：worldmodel.figures.planner_together。
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from ..model import data
from ..model.net import ResponseModel
from . import search

FIRST_SETS = (("random", "random"), ("first model", "planner"), ("original", "replay"))  # （名字, 第一次测试的 PLANS.npz 里的组名）


def main(planner_json, data_dir, first_dir, test_dir, out_npz, *model_dirs):
    settings = json.loads(Path(planner_json).read_text())
    data_dir, test_dir = Path(data_dir), Path(test_dir)
    torch.set_num_threads(settings["search"]["threads"])
    first_plans = np.load(Path(first_dir) / "PLANS.npz")
    names = [Path(model_dir).name for model_dir in model_dirs]
    sets = [(name, first_plans, group) for name, group in FIRST_SETS] + [(name, np.load(test_dir / name / "PLANS.npz"), "planner") for name in names]
    examples = sets[-1][1]["example"]  # 每个案例是"主要的团 + 近邻"样本里的第几行（几次训练都一样）
    knobs = {name: np.stack([plans[f"{group}_{name}"] for _, plans, group in sets], axis=1) for name in ("tone_Hz", "strength", "timing_rad")}
    believed = np.zeros((len(names), len(sets), len(examples)))
    for m, model_dir in enumerate(model_dirs):
        saved = torch.load(Path(model_dir) / "model.pt", weights_only=True)
        model_cfg = saved["config"]
        loaded = data.load(data_dir, model_cfg)
        x, tones_Hz = loaded["x"], loaded["tones_Hz"]
        model = ResponseModel(model_cfg, len(tones_Hz))
        model.load_state_dict(saved["state"])
        model.eval()
        for k, row in enumerate(examples):
            case = data.take(x, torch.as_tensor([row]))
            answer = search.answers(model, model_cfg, case, tones_Hz, data.tone_index(knobs["tone_Hz"][k], tones_Hz), knobs["strength"][k],
                                    knobs["timing_rad"][k])
            believed[m, :, k] = search.believed_distance(model_cfg, settings["score"]["unpaired"], answer, case["after_inside"],
                                                         case["after_mask"]).numpy()
        print(names[m], "scored", len(sets), "knob sets on", len(examples), "cases", flush=True)
    np.savez_compressed(out_npz, models=names, sets=[name for name, _, _ in sets], believed=believed)


if __name__ == "__main__":
    main(*sys.argv[1:])
