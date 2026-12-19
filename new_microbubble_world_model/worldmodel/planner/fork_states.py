"""分叉检验的第一步：定起点和每个起点的候选动作，写成清单（“控制器的改动清单（第一轮）”改动 3）。不算仿真，几秒钟。

用法（在本工程根目录，用带 PyTorch 的环境；PYTHONPATH 里另要有仿真器工程根目录和跟踪程序所在目录，同画图的程序）：
    python -m worldmodel.planner.fork_states CONFIG_JSON OUT_JSON
CONFIG_JSON = configs/fork_test.json（规则和数都在它的 states、hold 两节，每个数的来历也写在那里）。
OUT_JSON = 清单，交给 datagen/generate.py 的 forks（成批算 prefix 和 fork）和 planner/fork_test.py：
    hold        steps（每个候选保持几步）、tone_Hz（音调）
    candidates  每个候选号是哪一种声阱（给人看和画图用的说明：trap 线形 / 点形，pairs 开几对，turn_deg 线形的零线和长轴夹几度，
                aim 对准点偏向哪边）；最后一个是“原样”
    states      每个起点一项：state 第几个，seed、step（原来那条运行的种子、第几步分叉）、run_folder（原来那条运行的文件夹）、
                row（样本文件里的行号）、long（起点是长的团还是圆的团）、fallback（那一类没有合格的步、改在全部合格的步里取的）、
                ratio_ln、angle_deg、area_um2（主要的团的 ln(长 ÷ 宽)、长轴方向、面积）、zero_pair（0° 的那一对喇叭）、
                candidates（按候选号排的一列，每个是交给 designed.clean_hold 的几个数；“原样”是 null，只有头几个起点有）
    check       核对用的几个数：长的、圆的起点各几个，退而求其次的几个，分叉的步号的平均和最大，头五个起点（种子, 步号）
    config、pair_axes   CONFIG_JSON 的内容；8 对喇叭的连线方向（横、沿）

线形的方向怎么定：团的长轴在通道平面里的方向是（横, 沿）=（sin θ, cos θ），θ = 样本里的 angle_deg（0 = 沿竖通道）；线形声阱声压为零的
那条线垂直于这一对喇叭的连线，所以连线和长轴最接近垂直的那一对，零线最顺着长轴，当作 0°；往后每隔两对（45°）一个方向。
"""

import json
import sys
from pathlib import Path

import numpy as np

from ..datagen import designed, helmet
from ..datagen.samples import EXTRAS
from ..model.data import largest_fraction
from . import pairs

HERE = Path(__file__).resolve().parents[2]
TURNS = 4                                                    # 线形试几个方向：一圈 180° 里每隔 45° 一个
AIMS = ("across +", "along +", "across -", "along -")        # 搬运的四个候选，对准点依次偏向哪边（方向 = 第几个 × 90°）


def candidates(zero_pair, half, offset_um):
    """一个起点的 14 个候选，候选号固定（configs/fork_test.json 的 hold）：每个是交给 designed.clean_hold 的几个数。
    zero_pair：0° 的那一对喇叭；half：一共几对；offset_um：搬运的候选对准点离团的中心多远。"""
    line, point = designed.KINDS.index("line"), designed.KINDS.index("point")
    centred = dict(aim_offset_um=0.0, aim_direction_rad=0.0)
    turned = [(zero_pair + turn * half // TURNS) % half for turn in range(TURNS)]
    return ([dict(trap_kind=line, trap_fan=0, trap_pair=pair, **centred) for pair in turned]
            + [dict(trap_kind=point, trap_fan=0, trap_pair=zero_pair, **centred)]
            + [dict(trap_kind=line, trap_fan=1, trap_pair=pair, **centred) for pair in turned]
            + [dict(trap_kind=point, trap_fan=1, trap_pair=zero_pair, **centred)]
            + [dict(trap_kind=point, trap_fan=1, trap_pair=zero_pair, aim_offset_um=offset_um, aim_direction_rad=k * np.pi / 2) for k in range(len(AIMS))])


def described():
    """每个候选号是哪一种声阱（顺序同 candidates，最后一个是“原样”），给人看和画图用。"""
    lines = lambda count: [dict(trap="line", pairs=count, turn_deg=turn * 180 // TURNS) for turn in range(TURNS)]
    return (lines(1) + [dict(trap="point", pairs=2)] + lines(3) + [dict(trap="point", pairs=3)]
            + [dict(trap="point", pairs=3, aim=aim) for aim in AIMS] + [dict(trap="unchanged")])


def main(config_json, out_json):
    cfg = json.loads(Path(config_json).read_text())
    s, hold = cfg["states"], cfg["hold"]
    data_dir = Path(s["data_dir"])
    data = dict(np.load(data_dir / s["sample_file"]))
    main_clump = data["before"][:, 0]
    ratio_ln = np.log(main_clump[:, 3] / main_clump[:, 4])
    in_scope = ~(largest_fraction(data) < s["largest_fraction_min"])            # 算不出这个数的（没有第 0 步）也算在范围里，同 data.load
    off_edge = data["before_extra"][:, 0, EXTRAS.index("at_edge")] == 0
    seeds = np.unique(data["seed"])
    seeds = seeds[(seeds >= s["seed_first"]) & (seeds % s["seed_modulus"] == s["seed_remainder"])]
    chosen = np.random.default_rng(0).permutation(seeds)[:s["count"]]
    first_run = json.loads((data_dir / "runs" / f"run_{chosen[0]:06d}" / "RUN.json").read_text())
    axes = pairs.pair_axes(helmet.load_discs(HERE / first_run["config"]["helmet"]["file"]))[1]

    states = []
    for i, seed in enumerate(chosen):
        mine = data["seed"] == seed
        fits = mine & (data["clump"] == 0) & in_scope & off_edge & (data["step"] + hold["steps"] <= data["step"][mine].max() + 1)
        wanted = fits & ((ratio_ln >= s["long_ratio_ln"]) == (i % 2 == 0))      # 双数取长的团，单数取圆的团
        fallback = not wanted.any()
        row = int(np.random.default_rng([0, int(seed)]).choice(np.flatnonzero(fits if fallback else wanted)))
        angle = np.radians(float(main_clump[row, 5]))
        zero_pair = int(np.abs(axes @ np.array([np.sin(angle), np.cos(angle)])).argmin())
        states.append(dict(
            state=i, seed=int(seed), step=int(data["step"][row]), run_folder=str(data_dir / "runs" / f"run_{seed:06d}"), row=row,
            long=bool(ratio_ln[row] >= s["long_ratio_ln"]), fallback=fallback, ratio_ln=float(ratio_ln[row]), angle_deg=float(main_clump[row, 5]),
            area_um2=float(main_clump[row, 2]), zero_pair=zero_pair,
            candidates=candidates(zero_pair, len(axes), hold["aim_offset_um"]) + [None] * (i < s["unchanged_states"])))
    steps = [one["step"] for one in states]
    check = dict(long=sum(one["long"] for one in states), round=sum(not one["long"] for one in states), fallbacks=sum(one["fallback"] for one in states),
                 fork_step_mean=float(np.mean(steps)), fork_step_max=int(max(steps)), fork_steps_total=int(sum(steps)),
                 states_at_step_0=sum(step == 0 for step in steps), forks=sum(len(one["candidates"]) for one in states),
                 first_five=[[one["seed"], one["step"]] for one in states[:5]])
    made = dict(what="分叉检验的起点和候选动作（planner/fork_states.py 写的；README 第 48 节）", config=cfg,
                hold=dict(steps=hold["steps"], tone_Hz=hold["tone_Hz"]), candidates=described(), pair_axes=axes.tolist(), check=check, states=states)
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(made, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(check, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
