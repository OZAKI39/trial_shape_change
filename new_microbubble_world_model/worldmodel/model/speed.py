"""量响应模型算一次要多久。

用法（在本工程根目录，用带 PyTorch 的环境，见 README）：
    python -m worldmodel.model.speed MODEL_DIR DATA_DIR
写出 MODEL_DIR/SPEED.json：每种（线程数, 一次算几条样本）下，算一次用时的中位数（秒）和平均到每条样本的用时。
样本取测试运行里的前几条；先空算 WARM_UPS 次，再量 REPEATS 次。
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import data
from .net import ResponseModel

THREADS = (1, 4)
BATCHES = (1, 1024)
WARM_UPS = 5
REPEATS = 30


def main(model_dir, data_dir):
    model_dir = Path(model_dir)
    saved = torch.load(model_dir / "model.pt", weights_only=True)
    cfg = saved["config"]
    loaded = data.load(data_dir, cfg)
    model = ResponseModel(cfg, len(saved["tones_Hz"]))
    model.load_state_dict(saved["state"])
    model.eval()
    rows = torch.as_tensor(loaded["rows"]["test"])
    timings = []
    with torch.no_grad():
        for threads in THREADS:
            torch.set_num_threads(threads)
            for size in BATCHES:
                batch = data.take(loaded["x"], rows[:size])
                for _ in range(WARM_UPS):
                    model(batch)
                seconds = []
                for _ in range(REPEATS):
                    started = time.perf_counter()
                    model(batch)
                    seconds.append(time.perf_counter() - started)
                timings.append(dict(threads=threads, samples=size, seconds_per_call=float(np.median(seconds)),
                                    seconds_per_sample=float(np.median(seconds) / size)))
    record = dict(data_dir=str(Path(data_dir).resolve()), torch=torch.__version__, warm_ups=WARM_UPS, repeats=REPEATS, timings=timings)
    (model_dir / "SPEED.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(timings, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
