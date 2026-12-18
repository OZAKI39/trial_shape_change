"""新旧两组模型在同一批保持段上成对比较整段的结果（2026-12-18 起）。只读 check_holds 已经写好的 CHECK_HOLDS_SCOPE.npz，不再连推，几秒钟。

用法（在本工程根目录，用带 PyTorch 的环境，见 README）：
    python -m worldmodel.model.compare_holds OUT_JSON --old 文件夹 [文件夹 ...] --new 文件夹 [文件夹 ...]
每组一般是三个随机数种子的模型文件夹，各自跑过 check_holds --largest-fraction-min（一次连推就够，不要档次头）。写 OUT_JSON。

为什么成对：169 段上一个模型的五档答对率自己就有大约 ±7 个百分点的不确定，两个模型各报一个数再相比，小的改进分不出来；
在同一批段上逐段相减，段本身的难易就抵掉了。

读：每个文件夹的 CHECK_HOLDS_SCOPE.npz 里的 seed、first_row、steps、true_change_ln、model_change_ln、answered。所有文件夹的 first_row
    必须逐个相同（同一个数据文件夹、同一批段），不同就报错。只用每个模型都有答案的段。
算：每一段、每个模型三个数：整段误差 |模型 − 真实|（ln(长/宽) 的整段变化）、档次对不对（clumps.elongation_level）、差几档。
    每一段先在一组的几个种子上取平均，再在段上取平均，每组各得一个数（error_ln、level_accuracy、level_difference）；
    排序相关（Spearman，rank_correlation）每个种子各算一次，再取平均。
成对的差：新 − 旧（new_minus_old），四个数都带 95 % 范围：把测试运行整条有放回重抽 BOOTSTRAPS 次（同一条运行的几段一起进出，
    随机数种子 0，check.resample）。每组的值也带同样的范围；seeds 另记每个种子自己的四个数（不带范围）。
分开看（只报告）：按段长（by_length：short = 4–SHORT_STEPS 步，long = 更长的）各给一次整段误差的新、旧和差（同一次重抽）。
    按音调分开不做：check_holds 的保持段全是高音调的段（holds 的起点要 high_tone_hold = 1），"其余的段"一段也没有。
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from . import check, clumps

BOOTSTRAPS = 2000     # 重抽几次
SHORT_STEPS = 6       # 段长分两组：不超过这么多步（check_holds 的段最短 4 步）、更长的
NAMES = ("error_ln", "level_accuracy", "level_difference", "rank_correlation")


def read(folders):
    """几个模型文件夹 → 各自的 CHECK_HOLDS_SCOPE.npz（dict 的列表）。"""
    return [dict(np.load(Path(folder) / "CHECK_HOLDS_SCOPE.npz")) for folder in folders]


def group_numbers(said, true, times):
    """一组模型（said：种子 × 段，整段变化）对真实的整段变化 true（段）→ 四个数；times：每段用几次（check.resample 给的）。"""
    level, true_level = clumps.elongation_level(said), clumps.elongation_level(true)
    mean = lambda per_model: np.average(per_model.mean(0), weights=times)          # 每段先在种子上平均，再在段上平均
    return dict(error_ln=mean(np.abs(said - true)), level_accuracy=mean((level == true_level).astype(float)),
                level_difference=mean(np.abs(level - true_level).astype(float)),
                rank_correlation=np.mean([spearmanr(np.repeat(one, times), np.repeat(true, times))[0] for one in said]))


def main(out_json, old_dirs, new_dirs):
    old, new = read(old_dirs), read(new_dirs)
    first = old[0]["first_row"]
    for folder, made in zip(list(old_dirs) + list(new_dirs), old + new):
        if not np.array_equal(made["first_row"], first):
            raise ValueError(f"{folder} 的保持段和 {old_dirs[0]} 的不是同一批（first_row 不同）")
    keep = np.logical_and.reduce([made["answered"] for made in old + new])
    true, seed, steps = old[0]["true_change_ln"][keep], old[0]["seed"][keep], old[0]["steps"][keep]
    said = {"old": np.stack([made["model_change_ln"][keep] for made in old]), "new": np.stack([made["model_change_ln"][keep] for made in new])}
    lengths = dict(short=steps <= SHORT_STEPS, long=steps > SHORT_STEPS)
    error = {name: np.abs(values - true).mean(0) for name, values in said.items()}   # 每段在种子上平均的整段误差

    def statistic(times):
        out = {}
        for name in said:
            out.update({f"{key}.{name}": value for key, value in group_numbers(said[name], true, times).items()})
            for word, part in lengths.items():
                out[f"by_length.{word}.{name}"] = np.average(error[name][part], weights=times[part])
        for key in [key[:-4] for key in out if key.endswith(".new")]:
            out[f"{key}.new_minus_old"] = out[f"{key}.new"] - out[f"{key}.old"]
        return out

    flat, numbers = check.resample(statistic, seed, np.random.default_rng(0), BOOTSTRAPS), {}
    for key, value in flat.items():
        *where, last = key.split(".")
        place = numbers
        for part in where:
            place = place.setdefault(part, {})
        place[last] = value
    for word, part in lengths.items():
        numbers["by_length"][word].update(steps=[int(steps[part].min()), int(steps[part].max())], holds=int(part.sum()),
                                          runs=int(len(np.unique(seed[part]))))
    ones = lambda values: group_numbers(values[None], true, np.ones(len(true), int))
    record = dict(old_dirs=[str(d) for d in old_dirs], new_dirs=[str(d) for d in new_dirs], holds=int(len(first)), holds_used=int(keep.sum()),
                  runs=int(len(np.unique(seed))), bootstraps=BOOTSTRAPS, level_edges=list(clumps.LEVEL_EDGES), **numbers,
                  seeds={name: [{key: float(value) for key, value in ones(one).items()} for one in values] for name, values in said.items()})
    Path(out_json).write_text(json.dumps(record, indent=1, ensure_ascii=False))
    print(json.dumps({name: record[name] for name in NAMES}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out_json")
    parser.add_argument("--old", nargs="+", required=True)
    parser.add_argument("--new", nargs="+", required=True)
    given = parser.parse_args()
    main(given.out_json, given.old, given.new)
