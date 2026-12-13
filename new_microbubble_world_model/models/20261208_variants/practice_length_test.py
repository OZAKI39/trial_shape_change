"""只做练习题，做多少次才够：把"听声音"那一小块单独拿出来，只做练习题 UPDATES 次，然后在测试样本里的团上看方向答对了几成。

用法（在本工程根目录，用带 PyTorch 的环境，PYTHONPATH=.）：
    python models/20261208_variants/practice_length_test.py CONFIG_JSON DATA_DIR UPDATES OUT_JSON
CONFIG_JSON：带 practice 的配置（warm_updates 换成 UPDATES，其余不变）。和正式训练里"正式训练前只做练习题"那一段是同一段程序
（worldmodel.model.train.practise），只是做完不接着训练模型；所以这里的数只说明练习题本身学得怎样。
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from worldmodel.model import check, data, train
from worldmodel.model.net import ResponseModel


def main(config_json, data_dir, updates, out_json):
    cfg = json.loads(Path(config_json).read_text())
    cfg["practice"]["warm_updates"] = int(updates)
    torch.set_num_threads(cfg["training"]["threads"])
    torch.manual_seed(cfg["training"]["seed"])
    loaded = data.load(data_dir, cfg)
    model = ResponseModel(cfg, len(loaded["tones_Hz"]))
    started = time.time()
    history = train.practise(cfg, model, loaded["practice"])
    seconds = time.time() - started
    rows = loaded["rows"]["test"]
    batch = data.take(loaded["x"], torch.as_tensor(rows))
    model.eval()
    with torch.no_grad():
        place = ((batch["before_inside"] - model.shift) / model.scale)[..., :2]
        said = model.sound_answer(model.listen(batch["tone"], batch["knobs"], place)).numpy()
    known = batch["sound_known"].numpy()
    sample = np.nonzero(known)[0]
    said, true = said[known], batch["sound"].numpy()[known]
    cosine = (said[:, :2] * true[:, :2]).sum(1) / (np.hypot(*said[:, :2].T) + 1e-12)
    tone = loaded["data"]["tone_Hz"][rows[sample]]

    def statistic(times):
        pairs = np.repeat(np.arange(len(sample)), times[sample])
        return dict(direction_cosine=np.mean(cosine[pairs]), size_error_log10=np.median(np.abs(said[pairs, 2] - true[pairs, 2])),
                    **{f"direction_cosine_{band}": np.mean(cosine[pairs[check.in_band(tone[pairs], band)]]) for band in check.BANDS_MHZ})

    record = dict(updates=int(updates), questions=int(len(loaded["practice"]["tone"])), seconds=seconds, clumps=int(len(sample)),
                  **check.resample(statistic, loaded["data"]["seed"][rows], np.random.default_rng(0)), history=history)
    Path(out_json).write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "history"}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
