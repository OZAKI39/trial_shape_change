"""声场公式层（field.py）的三项核对，和画图用的一个例子。只读样本，不跑仿真，也不用模型。

用法（在本工程根目录，用带 PyTorch 的环境；第 1 项要调仿真器的声场公式，PYTHONPATH 里要有仿真器工程）：
    python -m worldmodel.model.field_check CONFIG_JSON DATA_DIR OUT_DIR
CONFIG_JSON 是带 features.local_field 的模型配置。写出 OUT_DIR/FIELD_CHECKS.json（各项的数和过没过）和
OUT_DIR/FIELD_CHECKS.npz（画图用：每个位置的差别、朝向的比值、一个例子周围的声场）。

三项核对：
    formula   和出练习题的公式一致：从训练运行的样本里随机取 COUNT 组旋钮和位置，公式层算的 |p|² 和它的斜率，
              与 datagen.practice.sound_at（仿真器的 WaterDiscs，numpy）算的比。旋钮用样本文件里的双精度数；
              另按网络里实际的走法（旋钮先写成单精度的那一串数，data.plate_drive）再比一遍。
              差别 = 最大的差 ÷ 最大的值，过关 = 双精度那一遍两个量都不超过 FORMULA_LIMIT。
    step      差分的步长够小：同样这些位置，h 和 h ÷ 2 各算一遍三个二阶导数，最大的差 ÷ 最大的值不超过 STEP_LIMIT。
    heading   朝向的约定没有弄反：高音调的设计段、声阱对着主要的团、线形或转过去的线形、段内第 HOLD_STEP_FROM + 1 步及以后、
              扁的程度大于 FLAT_ABOVE 的样本，q∥ ÷ 扁的程度的平均值不小于 HEADING_LIMIT
              （压了几步以后变长的团，长轴应当顺着声场“松”的方向）。
例子：heading 那些样本里 q∥ ÷ 扁的程度排在正中间的一条，在主要的团周围 ±EXAMPLE_REACH_UM 的方格上算声场（公式层的前 6 个数）。
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from ..datagen import helmet, practice
from . import data
from .field import RAW, LocalField

COUNT = 1000
FORMULA_LIMIT = 1e-9                    # 两处都是双精度、同一个积分，应当只差在末位
STEP_LIMIT = 1e-2
HEADING_LIMIT = 0.9
DESIGNED, LINE_KINDS = 1, (0, 1)        # 设计步；线形、转过去的线形（同 datagen/designed.py 的 DESIGNED、KINDS）
HOLD_STEP_FROM, FLAT_ABOVE = 4, 0.25    # 段内第 5 步及以后（hold_step 从 0 数）；扁的程度
EXAMPLE_REACH_UM, EXAMPLE_STEP_UM = 240.0, 3.0


def largest_share(a, b):
    """最大的差 ÷ 最大的值。"""
    return float(np.abs(a - b).max() / np.abs(b).max())


def main(config_json, data_dir, out_dir):
    cfg = json.loads(Path(config_json).read_text())
    settings = cfg["features"]["local_field"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True)
    raw = np.load(Path(data_dir) / cfg["data"]["file"])
    layer = LocalField(settings)
    number = lambda values: torch.as_tensor(np.asarray(values, dtype=float))

    # 一、和出练习题的公式一致
    split = cfg["data"]
    remainder = raw["seed"] % split["seed_modulus"]
    train = (remainder != split["validation_remainder"]) & (remainder != split["test_remainder"])
    sample, clump = np.nonzero(raw["before_mask"] & train[:, None])
    pick = np.random.default_rng(0).choice(len(sample), COUNT, replace=False)
    sample, clump = sample[pick], clump[pick]
    place = raw["before"][sample, clump, :2].astype(float)
    tone, strength, timing = raw["tone_Hz"][sample], raw["strength"][sample], raw["timing_rad"][sample]
    generator = json.loads(next(iter(sorted(Path(data_dir).glob("runs/run_*/RUN.json")))).read_text())["config"]
    discs = helmet.load_discs(data.HERE / generator["helmet"]["file"])
    squared, slope = (v[:, 0] for v in practice.sound_at(tone, strength, timing, place[:, None], generator, discs))
    exact = layer.raw(number(tone), torch.as_tensor(strength * np.exp(1j * timing)), number(place)).numpy()
    knobs = torch.as_tensor(data.knob_numbers(tone, raw["duration_s"][sample], strength, timing, cfg))
    as_used = layer.raw(*data.plate_drive(knobs, cfg["features"]["tone_scale_Hz"]), number(place)).numpy()
    formula = dict(positions=COUNT, limit=FORMULA_LIMIT,
                   squared=largest_share(exact[:, 0], squared), slope=largest_share(exact[:, 1:3], slope),
                   squared_as_used=largest_share(as_used[:, 0], squared), slope_as_used=largest_share(as_used[:, 1:3], slope))
    formula["passed"] = bool(max(formula["squared"], formula["slope"]) <= FORMULA_LIMIT)

    # 二、差分的步长够小
    half = layer.raw(number(tone), torch.as_tensor(strength * np.exp(1j * timing)), number(place), h_m=layer.h_m / 2).numpy()
    step = dict(positions=COUNT, h_um=settings["h_um"], limit=STEP_LIMIT, curves=largest_share(exact[:, 3:], half[:, 3:]),
                **{name: largest_share(exact[:, k], half[:, k]) for k, name in enumerate(RAW) if k >= 3})
    step["passed"] = bool(step["curves"] <= STEP_LIMIT)

    # 三、朝向的约定没有弄反
    length, width = raw["before"][:, 0, 3], raw["before"][:, 0, 4]
    flat = (length - width) / (length + width)
    chosen = np.flatnonzero((raw["step_class"] == DESIGNED) & (raw["high_tone_hold"] == 1) & (raw["target_slot"] == 0)
                            & np.isin(raw["trap_kind"], LINE_KINDS) & (raw["hold_step"] >= HOLD_STEP_FROM) & (flat > FLAT_ABOVE)
                            & raw["before_mask"][:, 0])
    twice = np.deg2rad(2.0 * raw["before"][chosen, 0, 5])
    heading = number(np.stack([flat[chosen] * np.cos(twice), flat[chosen] * np.sin(twice)], axis=1))[:, None]
    drive = torch.as_tensor(raw["strength"][chosen] * np.exp(1j * raw["timing_rad"][chosen]))
    spot = layer.raw(number(raw["tone_Hz"][chosen]), drive, number(raw["before"][chosen, 0, :2]))
    eight = layer.numbers(spot[:, None], number(raw["tone_Hz"][chosen]), number((raw["strength"][chosen] ** 2).sum(1)), heading,
                          torch.ones(len(chosen), 1, dtype=torch.bool)).numpy()[:, 0]
    along_loose = eight[:, 6] / flat[chosen]
    heading_check = dict(samples=int(len(chosen)), runs=int(len(np.unique(raw["seed"][chosen]))), limit=HEADING_LIMIT,
                         mean=float(along_loose.mean()), median=float(np.median(along_loose)),
                         share_above_half=float(np.mean(along_loose > 0.5)), across_mean=float((eight[:, 7] / flat[chosen]).mean()))
    heading_check["passed"] = bool(heading_check["mean"] >= HEADING_LIMIT)

    # 例子：比值排在正中间的那条样本，主要的团周围的声场
    middle = np.argsort(along_loose)[len(chosen) // 2]
    one = chosen[middle]
    axis = np.arange(-EXAMPLE_REACH_UM, EXAMPLE_REACH_UM + EXAMPLE_STEP_UM / 2, EXAMPLE_STEP_UM)
    grid = np.stack(np.meshgrid(raw["before"][one, 0, 0] + axis, raw["before"][one, 0, 1] + axis, indexing="ij"), axis=-1).reshape(-1, 2)
    one_drive = torch.as_tensor(raw["strength"][one] * np.exp(1j * raw["timing_rad"][one]))
    tones, power = number(np.full(len(grid), raw["tone_Hz"][one])), number(np.full(len(grid), (raw["strength"][one] ** 2).sum()))
    around = layer.raw(tones, one_drive.expand(len(grid), -1), number(grid))
    around = layer.numbers(around[:, None], tones, power, torch.zeros(len(grid), 1, 2, dtype=torch.float64),
                           torch.ones(len(grid), 1, dtype=torch.bool)).numpy()[:, 0, :6].reshape(len(axis), len(axis), 6)

    record = dict(config=str(Path(config_json).resolve()), data_dir=str(Path(data_dir).resolve()), local_field=settings,
                  formula=formula, step=step, heading=heading_check,
                  example=dict(row=int(one), seed=int(raw["seed"][one]), step=int(raw["step"][one]), clump=int(raw["clump"][one]),
                               tone_Hz=float(raw["tone_Hz"][one]), trap_kind=int(raw["trap_kind"][one]), hold_step=int(raw["hold_step"][one]),
                               along_loose=float(along_loose[middle])))
    (out_dir / "FIELD_CHECKS.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    scale = np.array([np.abs(squared).max(), np.abs(slope).max(), np.abs(slope).max()])
    np.savez_compressed(
        out_dir / "FIELD_CHECKS.npz",
        formula_difference=np.abs(exact[:, :3] - np.column_stack([squared, slope])) / scale,       # 每个位置：|p|²、斜率两个分量各差多少（÷ 最大的值）
        formula_difference_as_used=np.abs(as_used[:, :3] - np.column_stack([squared, slope])) / scale,
        step_difference=np.abs(exact[:, 3:] - half[:, 3:]) / np.abs(half[:, 3:]).max(),           # 每个位置：三个二阶导数各差多少（÷ 最大的值）
        heading_along_loose=along_loose, heading_trap_kind=raw["trap_kind"][chosen], heading_rows=chosen,
        example_axis_um=axis, example_numbers=around, example_before=raw["before"][one, 0], example_eight=eight[middle])
    print(json.dumps(record, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:4])
