"""三个种子合抽（2026-12-18 起）：把带档次头的组合模型几个种子的抽样连推（check_holds 存的 level_draws）合起来，给出一整段落在五档里的
概率，检查它比基础概率准；再用验证段定出交给控制器的"档次范围"（共形预测）。不用重训，也不再连推，几秒钟。

用法（在本工程根目录，用带 PyTorch 的环境，见 README）：
    python -m worldmodel.model.check_levels OUT_DIR SEED_DIR [SEED_DIR ...] [--largest-fraction-min 数]
读每个 SEED_DIR 里 check_holds 写的 CHECK_HOLDS.npz；给了 --largest-fraction-min 时读 CHECK_HOLDS_SCOPE.npz、写 CHECK_LEVELS_SCOPE.*
（和 check_holds 的规矩一样）。写出 OUT_DIR/CHECK_LEVELS.json（各项指标、阈值）和 OUT_DIR/CHECK_LEVELS.npz（每段合抽的五档概率和范围）。

合抽：几个种子的保持段是同一批，按序号对齐（测试段、验证段的起点样本序号要相同，不同就报错）；一段在每个种子里都算（答得出的份数不少于
    一半），合抽才算它。合抽的概率 = (n_j + 0.5) ÷ (N + 2.5)，n_j、N 都是几个种子加起来的份数（check_holds.level_probabilities）。
    每条连推固定用一个种子的模型，种子之间的分歧也进了概率。
概率的指标（测试段，check_holds.probability_scores，带区间）：五档的对数损失、"至少变长"（第 3、4 档）的 Brier 分数，基础概率（训练保持段里
    各档的比例）在同一批段上的同样两个数和两者之差；"最可能的一档"的答对率，"永远答基本不变"的答对率。
档次范围（90 %：ALPHA = 0.1）：合抽概率的累积分布 F，每一档的分数 = max(F(上一档), 1 − F(本档))（scores；分数小的档在分布中间）。
    在 n 个验证段上取真实那一档的分数，第 ⌈(n + 1)(1 − ALPHA)⌉ 小的就是阈值 range_threshold；一段的范围 = 分数不超过阈值的那几档，
    总是相邻的几档。测试段上：覆盖（真实那一档在范围里的比例）、范围平均几档（带区间），范围全在"变长、明显变长"里的段数和其中真的
    至少变长的段数（range_only_longer）。控制器以后只在范围全落在第 3、4 档里时，才把这一段当作会变长。
只报告：可靠性表 reliability（"至少变长"的概率按 THIRDS 分三段，测试段、验证段各一张：段数、平均给的概率、实际至少变长的比例）；
    不校准的 90 % 范围（阈值 UNCALIBRATED = 0.95，即两头各去掉 5 %）在两组段上的覆盖和平均几档。
区间：都按测试运行整条重抽 check.BOOTSTRAPS 次（check.resample）。
CHECK_LEVELS*.npz：probabilities（测试段 × 5，不算的段是空值）、range（测试段 × 5，真假）、counted、true_level、seed、first_row，
    验证段的同样几样加前缀 val_（没有 seed）。
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from . import check, clumps
from .check_holds import level_probabilities, probability_scores

ALPHA = 0.1                  # 档次范围要包住真实那一档的比例 = 1 − ALPHA
UNCALIBRATED = 0.95          # 不校准的 90 % 范围用的阈值（两头各去掉 5 %）
THIRDS = (0.0, 1.0 / 3, 2.0 / 3, 1.0)   # 可靠性表："至少变长"的概率分成的三段


def scores(probabilities):
    """五档的概率（段 × 5）→ 每一档的分数（段 × 5）= max(F(上一档), 1 − F(本档))，F 是累积分布（第 0 档的"上一档"算 0）。"""
    cumulative = np.cumsum(probabilities, axis=1)
    below = np.concatenate([np.zeros((len(probabilities), 1)), cumulative[:, :-1]], axis=1)
    return np.maximum(below, 1.0 - cumulative)


def range_threshold(probabilities, true_level):
    """档次范围的阈值（共形）：这些段（验证段）上真实那一档的分数，第 ⌈(n + 1)(1 − ALPHA)⌉ 小的。返回（阈值, 名次）。"""
    true_scores = scores(probabilities)[np.arange(len(true_level)), true_level]
    rank = math.ceil((len(true_scores) + 1) * (1.0 - ALPHA))
    return float(np.sort(true_scores)[rank - 1]), rank


def pool(made, key):
    """几个种子的抽样连推接在一起。made：每个种子的 CHECK_HOLDS*.npz 的内容；key：level_draws（测试段）或 val_level_draws（验证段）。
    返回（合抽的五档概率（段 × 5）, 这一段在每个种子里都算（答得出的份数不少于一半））。compare_holds 比两组的合抽时也用它。"""
    counted = np.all([2 * level_probabilities(one[key])[1] >= one[key].shape[1] for one in made], axis=0)
    return level_probabilities(np.concatenate([one[key] for one in made], axis=1))[0], counted


def reliability(probabilities, true_level):
    """可靠性表：把"至少变长"的概率（第 3、4 档之和）分成 THIRDS 的三段，每段的段数、平均给的概率、实际至少变长的比例（没有段的格子是空）。"""
    said, longer = probabilities[:, 3:].sum(1), true_level >= 3
    rows = []
    for low, high in zip(THIRDS[:-1], THIRDS[1:]):
        keep = (said >= low) & ((said < high) | (high == THIRDS[-1]))
        rows.append(dict(low=low, high=high, holds=int(keep.sum()), said=float(said[keep].mean()) if keep.any() else None,
                         actual=float(longer[keep].mean()) if keep.any() else None))
    return rows


def main(out_dir, seed_dirs, largest_fraction_min=None):
    suffix = "" if largest_fraction_min is None else "_SCOPE"
    made = [dict(np.load(Path(folder) / f"CHECK_HOLDS{suffix}.npz")) for folder in seed_dirs]
    for one, folder in zip(made[1:], seed_dirs[1:]):
        for key in ("first_row", "val_first_row"):
            if not np.array_equal(one[key], made[0][key]):
                raise ValueError(f"{folder} 的保持段（{key}）和 {seed_dirs[0]} 的不是同一批")

    base = made[0]["level_base_probabilities"]
    probabilities, counted = pool(made, "level_draws")
    val_probabilities, val_counted = pool(made, "val_level_draws")
    true_level, val_level = clumps.elongation_level(made[0]["true_change_ln"]), clumps.elongation_level(made[0]["val_true_change_ln"])
    seed, c = made[0]["seed"], np.flatnonzero(counted)

    # 档次范围：在验证段上定阈值
    threshold, rank = range_threshold(val_probabilities[val_counted], val_level[val_counted])
    within, loose = scores(probabilities) <= threshold, scores(probabilities) <= UNCALIBRATED
    val_loose = scores(val_probabilities) <= UNCALIBRATED

    def statistic(times):
        mean = lambda values: np.average(values, weights=times)
        return dict(**probability_scores(probabilities[c], base, true_level[c], times),
                    range_coverage=mean(within[c, true_level[c]]), range_levels=mean(within[c].sum(1)),
                    uncalibrated_coverage=mean(loose[c, true_level[c]]), uncalibrated_levels=mean(loose[c].sum(1)))

    longer_only = lambda band: counted & band[:, 3:].any(1) & ~band[:, :3].any(1)         # 范围全在第 3、4 档里的段
    only_longer = lambda band: dict(holds=int(longer_only(band).sum()), truly_longer=int((longer_only(band) & (true_level >= 3)).sum()))
    v = np.flatnonzero(val_counted)
    record = dict(
        seed_dirs=[str(folder) for folder in seed_dirs], scope=json.loads((Path(seed_dirs[0]) / f"CHECK_HOLDS{suffix}.json").read_text())["scope"],
        copies_per_seed=int(made[0]["level_draws"].shape[1]), alpha=ALPHA, base_probabilities=base.tolist(),
        test_holds=int(len(counted)), test_holds_counted=int(len(c)), validation_holds=int(len(val_counted)), threshold_holds=int(len(v)),
        threshold_rank=rank, range_threshold=threshold, range_covered_holds=int(within[c, true_level[c]].sum()),
        bootstraps=check.BOOTSTRAPS, **check.resample(statistic, seed[c], np.random.default_rng(0)),
        range_only_longer=only_longer(within),
        reliability=dict(test=reliability(probabilities[c], true_level[c]), validation=reliability(val_probabilities[v], val_level[v])),
        uncalibrated=dict(threshold=UNCALIBRATED, test_covered_holds=int(loose[c, true_level[c]].sum()), only_longer=only_longer(loose),
                          validation_coverage=float(val_loose[v, val_level[v]].mean()), validation_covered_holds=int(val_loose[v, val_level[v]].sum()),
                          validation_levels=float(val_loose[v].sum(1).mean())))
    out_dir = Path(out_dir)
    (out_dir / f"CHECK_LEVELS{suffix}.json").write_text(json.dumps(record, indent=1, ensure_ascii=False))
    np.savez_compressed(out_dir / f"CHECK_LEVELS{suffix}.npz", probabilities=np.where(counted[:, None], probabilities, np.nan),
                        range=within & counted[:, None], counted=counted, true_level=true_level, seed=seed, first_row=made[0]["first_row"],
                        val_probabilities=np.where(val_counted[:, None], val_probabilities, np.nan),
                        val_range=(scores(val_probabilities) <= threshold) & val_counted[:, None], val_counted=val_counted, val_true_level=val_level,
                        val_first_row=made[0]["val_first_row"])
    print(json.dumps(record, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir")
    parser.add_argument("seed_dirs", nargs="+")
    parser.add_argument("--largest-fraction-min", type=float)
    given = parser.parse_args()
    main(given.out_dir, given.seed_dirs, given.largest_fraction_min)
