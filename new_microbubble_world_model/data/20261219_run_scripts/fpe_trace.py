"""查 fork_test score 的“浮点异常”（SIGFPE）是哪一步惹出来的：照 score 的顺序把头两个模型一步一步做一遍，每做完一步用 C 库的 fegetenv
读一次这个线程的浮点控制字（x87 的控制字、SSE 的 MXCSR；正常是 0x37f、0x1f80，所有浮点异常都不变成信号）。

用法（在本工程根目录，带 PyTorch 的环境）：
    python data/20261219_run_scripts/fpe_trace.py CONFIG_JSON STATES_JSON DATA_DIR [COPIES]
COPIES：抽样连推每段抽几份（score 用的是 check_holds.COPIES）；写 0 就跳过抽样连推。
"""
import ctypes
import json
import sys
from pathlib import Path

import numpy as np
import torch

from worldmodel.model import check, check_holds, data
from worldmodel.model.check_holds import DRAW_SEEDS, ratio_ln, roll, sampled
from worldmodel.model.shape_net import load_model
from worldmodel.planner.fork_test import fork_chains, padded

libm = ctypes.CDLL("libm.so.6")
config_json, states_json, data_dir = sys.argv[1:4]
copies = int(sys.argv[4]) if len(sys.argv) > 4 else check_holds.COPIES
check_holds.COPIES = copies
cfg = json.loads(Path(config_json).read_text())
t, steps = cfg["test"], cfg["hold"]["steps"]
states = json.loads(Path(states_json).read_text())["states"]
candidates = sorted(t["shape_candidates"] + t["move_candidates"])
column = {candidate: k for k, candidate in enumerate(candidates)}


def seen(stage):
    env = (ctypes.c_uint32 * 8)()                      # x86-64 上 fenv_t 是 32 个字节：前 28 个是 x87 的，最后 4 个是 MXCSR
    libm.fegetenv(env)
    print(f"{stage}: x87 control word = {env[0] & 0xffff:#x}, MXCSR = {env[7]:#x}", flush=True)


seen("start")
for model_dir in t["model_dirs"][:2]:
    model, model_cfg, _ = load_model(Path(model_dir))
    seen(f"{model_dir}: after load_model")
    model_cfg, _ = check.scoped(model_cfg, t["largest_fraction_min"])
    torch.set_num_threads(model_cfg["training"]["threads"])
    seen(f"after set_num_threads({model_cfg['training']['threads']})")
    raw = dict(np.load(Path(data_dir) / model_cfg["data"].get("file", "dataset.npz")))
    seen("after np.load")
    data.knob_numbers(raw["tone_Hz"], raw["duration_s"], raw["strength"], raw["timing_rad"], model_cfg)
    seen("after knob_numbers")
    loaded = data.load(data_dir, model_cfg)
    seen("after data.load")
    x, raw = loaded["x"], loaded["data"]
    chains = fork_chains(raw, loaded["rows"]["test"], states, column)
    first = np.array([chain[0] for chain in chains.values()])
    start = ratio_ln(x["before_inside"][first, 0]).numpy()
    x_all, rows = padded(x, list(chains.values()), steps)
    seen("after padded")
    with torch.no_grad():
        end, complete, path = roll(model, x_all, rows)
        seen("after roll")
        out = model(data.take(x_all, torch.as_tensor(first)))
        seen("after one model call")
    if copies:
        sampled(model, x_all, rows, start, DRAW_SEEDS["test"] + model.levels.config["training"]["seed"])
        seen(f"after sampled ({copies} copies)")
    pieces, gone = out["presence"].sigmoid().sum(1).numpy() - 1.0, 1.0 - out["alive"].sigmoid().numpy()
    seen("after the risk scores")
print("done", flush=True)
