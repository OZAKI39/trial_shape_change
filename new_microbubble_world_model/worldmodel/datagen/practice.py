"""给响应模型出"练习题"：看到一步旋钮和一个位置，回答这个位置的声音朝哪边变大、变大得多快。

标准答案由造样本时同一个声场公式算（16 片圆片各自的声压，乘上旋钮的强弱和先后再相加）：
位置处（通道中面上）声压的平方 |p|² 的斜率，沿、横两个分量，单位 Pa²/m。不用跑仿真，所以想出多少道都行。
练习题只在训练时用：模型用的时候仍然只吃旋钮和泡泡团。

用法（在本工程根目录，PYTHONPATH 同 README 第 4 节，用仿真器的环境）：
    python -m worldmodel.datagen.practice MODEL_CONFIG_JSON DATA_DIR OUT_DIR
样本读 DATA_DIR 里 MODEL_CONFIG_JSON 的 data.file 那个文件（没写就是 dataset.npz）。
写出 OUT_DIR/practice.npz 和 OUT_DIR/PRACTICE.json（说明）：
    sample_slope                      这个文件里每条样本、交给模型的每个团所在位置的标准答案（样本 × 团 × 2）
    tone, strength, timing_rad        另外出的题：旋钮按造样本的抽法重新抽（音调是音调表里的序号；样本的配置里有 knobs.loudness
                                      时，强弱也按同样的概率和范围乘上总音量，见 helmet.py）
    place_um, slope                   这些题各自的位置（取自训练运行里泡泡团真实出现过的位置）和标准答案
另外出多少道题由 MODEL_CONFIG_JSON 里 practice.settings 定。
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from . import helmet

HERE = Path(__file__).resolve().parents[2]


def sound_at(tone_Hz, strength, timing_rad, place_um, cfg, discs):
    """几步旋钮各自在几个位置（通道中面上）的声音：（|p|²（N × K），Pa²；|p|² 的斜率（N × K × 2：沿、横），Pa²/m）。
    tone_Hz（N），strength、timing_rad（N × 片数），place_um（N × K × 2：沿、横）。"""
    single = cfg["helmet"]["single_disc_pressure_at_aim_Pa"]
    spots = place_um.shape[1]
    squared, slope = np.zeros(place_um.shape[:2]), np.zeros(place_um.shape)
    for tone in np.unique(tone_Hz):
        rows = np.flatnonzero(tone_Hz == tone)
        source = helmet.sound_source(discs, tone, "cpu", None)
        order = source.quadrature_order(tone)
        at_aim = np.abs(source.evaluate(np.zeros((1, 3)), order)[0][:, 0])
        centres = place_um[rows].reshape(-1, 2) * 1e-6
        points = np.column_stack([centres[:, 1], centres[:, 0], np.zeros(len(centres))])  # 仿真器的坐标：x 横，y 沿，z 向上
        each, each_slope = source.evaluate(points, order)                                 # 片 × 点，片 × 点 × 3
        drive = np.repeat(strength[rows] * single / at_aim * np.exp(1j * timing_rad[rows]), spots, axis=0)
        pressure = np.einsum("nk,kn->n", drive, each)
        gradient = np.einsum("nk,knc->nc", drive, each_slope)
        squared[rows] = (np.abs(pressure) ** 2).reshape(len(rows), spots)
        slope[rows] = (2 * np.real(np.conj(pressure)[:, None] * gradient))[:, [1, 0]].reshape(len(rows), spots, 2)
    return squared, slope


def slope_at(tone_Hz, strength, timing_rad, place_um, cfg, discs):
    """|p|² 的斜率（见 sound_at）。"""
    return sound_at(tone_Hz, strength, timing_rad, place_um, cfg, discs)[1]


def main(model_config_json, data_dir, out_dir):
    started = time.time()
    model_cfg = json.loads(Path(model_config_json).read_text())
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True)
    data = np.load(data_dir / model_cfg["data"].get("file", "dataset.npz"))
    cfg = json.loads(next(iter(sorted(data_dir.glob("runs/run_*/RUN.json")))).read_text())["config"]
    discs = helmet.load_discs(HERE / cfg["helmet"]["file"])
    tones = helmet.tones_Hz(cfg["knobs"])
    sample_slope = slope_at(data["tone_Hz"], data["strength"], data["timing_rad"], data["before"][:, :, :2], cfg, discs)
    split = model_cfg["data"]
    remainder = data["seed"] % split["seed_modulus"]
    train = (remainder != split["validation_remainder"]) & (remainder != split["test_remainder"])
    pool = data["before"][train][:, :, :2][data["before_mask"][train]]  # 训练运行里泡泡团真实出现过的位置
    count = model_cfg["practice"]["settings"]
    rng = np.random.default_rng(model_cfg["practice"]["seed"])
    tone = rng.integers(len(tones), size=count)
    on = rng.random((count, len(discs))) < cfg["knobs"]["on_probability"]
    strength, timing = on * rng.random(on.shape), on * rng.uniform(0.0, 2 * np.pi, on.shape)
    place = pool[rng.integers(len(pool), size=count)]
    if "loudness" in cfg["knobs"]:  # 造样本时随机步有总音量：练习题的强弱也乘上（在别的数都抽完以后抽，前面抽到的数不变）
        strength = strength * helmet.loudness(rng, cfg["knobs"]["loudness"], count)[:, None]
    slope = slope_at(tones[tone], strength, timing, place[:, None], cfg, discs)[:, 0]
    np.savez(out_dir / "practice.npz", sample_slope=sample_slope.astype(np.float32), tone=tone.astype(np.int16),
             strength=strength.astype(np.float32), timing_rad=timing.astype(np.float32), place_um=place.astype(np.float32),
             slope=slope.astype(np.float32))
    record = dict(data_dir=str(data_dir.resolve()), data_file=model_cfg["data"].get("file", "dataset.npz"), samples=int(len(sample_slope)), settings=int(count), positions_in_pool=int(len(pool)),
                  seconds=time.time() - started, practice=model_cfg["practice"], split=split)
    (out_dir / "PRACTICE.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    print(record)


if __name__ == "__main__":
    main(*sys.argv[1:4])
