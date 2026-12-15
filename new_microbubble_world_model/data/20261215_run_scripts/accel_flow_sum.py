"""“加快预训练数据生成的改动清单（12-15）”改动 4 的对照：粒子间水流的求和改成编译的逐对循环以后，结果和用时变没变。

同一个存下的状态、同一组随机的力，改之前和改之后的仿真器程序各算一次 hydrodynamics.interaction_force
（分块、连转动、带壁、壁的修正都开着，参数照仿真器在一条运行里的取法）。两遍用同一个脚本：机器上还是旧程序时算一遍、
换成新程序以后再算一遍，各存一个文件，再比。

用法（在本工程根目录，PYTHONPATH 同造样本时一样；线程数同成批跑时一样设成 1）：
    python data/20261215_run_scripts/accel_flow_sum.py compute SITE_JSON RUN_DIR OUT_NPZ
        RUN_DIR：一条算完的运行的文件夹，取它的起始状态（start.npz 的粒子位置和接触半径）和它的 RUN.json 里记的配置
        （芯片、这条运行的壁的强弱）。力是按固定的种子抽的随机数（每个分量是标准差 1e-10 牛的正态数）。
        存：算出来的附加力、每次调用的用时（头一次单独记，它可能含编译；之后 REPEATS 次）。
    python data/20261215_run_scripts/accel_flow_sum.py compare BEFORE_NPZ AFTER_NPZ OUT_JSON
        比两遍的附加力：最大的差 ÷ 最大的值（清单的标准：不超过 1e-12），和两遍各自的用时。
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

REPEATS = 20                                                # 头一次之后再算几次，取用时的中位数
FORCE_SCALE_N = 1.0e-10                                     # 随机力每个分量的标准差


def compute(site_json, run_dir, out_npz):
    import workflows.f10ag as f10ag
    from microbubble.hydrodynamics import interaction_force

    from worldmodel.datagen import chip

    site, run_dir = json.loads(Path(site_json).read_text()), Path(run_dir)
    record, start = json.loads((run_dir / "RUN.json").read_text()), np.load(run_dir / "start.npz")
    root = Path(site["simulator_root"])
    cavity = chip.load_cavity(root, record["config"]["chip"]["apparatus"])
    walls = cavity.lumen.trunk_walls()
    channel_height_m = next(s for s in cavity.lumen.segments if s["id"] == "trunk")["depth_m"]
    bond_gap_m = f10ag.load_pretrain_policy(root)["adhesion"]["range_m"]
    x, radii_m = np.array(start["positions_m"], float), np.array(start["radii_m"], float)
    force = np.random.default_rng(20261215).normal(0.0, FORCE_SCALE_N, x.shape)

    seconds = []
    for _ in range(1 + REPEATS):
        began = time.perf_counter()
        extra = interaction_force(x, force, radii_m, radii_m, walls, bond_gap_m, True, record["wall_strength"], channel_height_m)
        seconds.append(time.perf_counter() - began)
    np.savez_compressed(out_npz, extra_N=extra, force_N=force, first_call_s=seconds[0], call_s=np.array(seconds[1:]),
                        particles=len(x), seed=record["seed"], wall_strength=record["wall_strength"])
    print(f"{len(x)} particles; first call {seconds[0] * 1e3:.1f} ms, then median {np.median(seconds[1:]) * 1e3:.2f} ms of {REPEATS}")


def compare(before_npz, after_npz, out_json):
    before, after = np.load(before_npz), np.load(after_npz)
    gap = np.abs(after["extra_N"] - before["extra_N"])
    size = np.linalg.norm(before["extra_N"], axis=1)
    result = dict(
        particles=int(before["particles"]), seed=int(before["seed"]), wall_strength=float(before["wall_strength"]),
        largest_difference_over_largest_value=float(gap.max() / np.abs(before["extra_N"]).max()),
        # 每个粒子自己的相对差（附加力不是 0 的粒子；贴壁的块里有的分量按规则正好是 0）
        largest_difference_per_particle=float((np.linalg.norm(after["extra_N"] - before["extra_N"], axis=1)[size > 0] / size[size > 0]).max()),
        before_ms=dict(first_call=float(before["first_call_s"]) * 1e3, median=float(np.median(before["call_s"])) * 1e3,
                       fastest=float(before["call_s"].min()) * 1e3),
        after_ms=dict(first_call=float(after["first_call_s"]) * 1e3, median=float(np.median(after["call_s"])) * 1e3,
                      fastest=float(after["call_s"].min()) * 1e3),
    )
    result["times_faster"] = result["before_ms"]["median"] / result["after_ms"]["median"]
    Path(out_json).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "compute":
        compute(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        compare(sys.argv[2], sys.argv[3], sys.argv[4])
