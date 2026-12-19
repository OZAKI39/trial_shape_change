"""新旧两组模型在同一批保持段上成对比较整段的结果（2026-12-18 起）。只读 check_holds 已经写好的 CHECK_HOLDS_SCOPE.npz，不再连推，几秒钟。

用法（在本工程根目录，用带 PyTorch 的环境，见 README）：
    python -m worldmodel.model.compare_holds OUT_JSON --old 文件夹 [文件夹 ...] --new 文件夹 [文件夹 ...]
每组一般是三个随机数种子的模型文件夹，各自跑过 check_holds --largest-fraction-min（一次连推就够，不必带档次头；两组都带档次头时
另比合抽的档次概率，见最后一段）。写 OUT_JSON。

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
两组都带档次头时（2026-12-19 起；每个文件夹的 npz 里都有抽样连推 level_draws、val_level_draws），另比合抽的档次概率（levels）：
    每组按 check_levels 的算法合抽（check_levels.pool），档次范围的阈值在这一组自己的验证段上定（check_levels.range_threshold；
    两组的验证段要相同，不同就报错）。只用两组都算的测试段（每个种子答得出的份数都不少于一半），每组五个数：五档的对数损失、
    "至少变长"的 Brier 分数、"最可能的一档"答对的比例（check_holds.probability_scores），档次范围的覆盖、范围平均几档。
    每组的值和新 − 旧都带 95 % 范围（同样把测试运行整条重抽 BOOTSTRAPS 次，随机数种子 0）；两组的阈值另记在 range_threshold。
验证段上再比一遍（2026-12-19 起；每个文件夹的 npz 里都有 check_holds 存的 val_model_change_ln 时才做）：测试段已经用来做过几次决定，
    以后每次比较多看一批段，两批方向一致才算变好。多两项 validation（验证段）、both（测试段和验证段接在一起），各有同样的四个数
    （每组的值和新 − 旧，带 95 % 范围：把这一批段所在的运行整条重抽 BOOTSTRAPS 次，随机数种子 0）和 holds、holds_used、runs。
    所有文件夹的 val_first_row 必须逐个相同，不同就报错；只用每个模型都有答案的段。原有的各项不变。
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from . import check, clumps
from .check_holds import probability_scores
from .check_levels import pool, range_threshold, scores

BOOTSTRAPS = 2000     # 重抽几次
SHORT_STEPS = 6       # 段长分两组：不超过这么多步（check_holds 的段最短 4 步）、更长的
NAMES = ("error_ln", "level_accuracy", "level_difference", "rank_correlation")
LEVEL_NAMES = ("log_loss", "brier", "most_likely_accuracy", "range_coverage", "range_levels")


def nest(flat):
    """check.resample 的结果（键是用点隔开的几层名字，如 error_ln.new）→ 一层套一层的 dict。"""
    numbers = {}
    for key, value in flat.items():
        *where, last = key.split(".")
        place = numbers
        for part in where:
            place = place.setdefault(part, {})
        place[last] = value
    return numbers


def pooled(made):
    """一组带档次头的模型（几个种子的 CHECK_HOLDS_SCOPE.npz 的内容）→（测试段合抽的五档概率（段 × 5）, 这一段算不算,
    测试段上每一档在不在档次范围里（段 × 5）, 阈值）。阈值在这一组自己的验证段上定，算法同 check_levels。"""
    probabilities, counted = pool(made, "level_draws")
    val_probabilities, val_counted = pool(made, "val_level_draws")
    val_level = clumps.elongation_level(made[0]["val_true_change_ln"])
    threshold, _ = range_threshold(val_probabilities[val_counted], val_level[val_counted])
    return probabilities, counted, scores(probabilities) <= threshold, threshold


def compare_levels(old, new):
    """两组带档次头的模型在同一批测试段上成对比较合抽的档次概率（见本文件开头）。"""
    for made in old + new:
        if not np.array_equal(made["val_first_row"], old[0]["val_first_row"]):
            raise ValueError("两组的验证段不是同一批（val_first_row 不同），档次范围的阈值没法比")
    groups = dict(old=pooled(old), new=pooled(new))
    both = groups["old"][1] & groups["new"][1]
    true_level, seed = clumps.elongation_level(old[0]["true_change_ln"][both]), old[0]["seed"][both]
    base, hit = old[0]["level_base_probabilities"], (np.arange(int(both.sum())), true_level)

    def statistic(times):
        out = {}
        for name, (probabilities, _, within, _) in groups.items():
            got = probability_scores(probabilities[both], base, true_level, times)
            got.update(range_coverage=np.average(within[both][hit], weights=times), range_levels=np.average(within[both].sum(1), weights=times))
            out.update({f"{key}.{name}": got[key] for key in LEVEL_NAMES})
        out.update({f"{key}.new_minus_old": out[f"{key}.new"] - out[f"{key}.old"] for key in LEVEL_NAMES})
        return out

    return dict(test_holds=int(both.sum()), runs=int(len(np.unique(seed))), range_threshold={name: group[3] for name, group in groups.items()},
                **nest(check.resample(statistic, seed, np.random.default_rng(0), BOOTSTRAPS)))


def versus(said, true, seed):
    """两组模型在同一批段上的四个数和成对的差。said：{"old" / "new": 种子 × 段的整段变化}；true：真实的整段变化（段）；
    seed：每段在哪条运行。返回 {名字: {old / new / new_minus_old: {value, low, high}}}，范围 = 把运行整条重抽 BOOTSTRAPS 次的中间 95 %。"""
    def statistic(times):
        out = {f"{key}.{name}": value for name, values in said.items() for key, value in group_numbers(values, true, times).items()}
        out.update({f"{key}.new_minus_old": out[f"{key}.new"] - out[f"{key}.old"] for key in NAMES})
        return out

    return nest(check.resample(statistic, seed, np.random.default_rng(0), BOOTSTRAPS))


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

    numbers = nest(check.resample(statistic, seed, np.random.default_rng(0), BOOTSTRAPS))
    for word, part in lengths.items():
        numbers["by_length"][word].update(steps=[int(steps[part].min()), int(steps[part].max())], holds=int(part.sum()),
                                          runs=int(len(np.unique(seed[part]))))
    ones = lambda values: group_numbers(values[None], true, np.ones(len(true), int))
    record = dict(old_dirs=[str(d) for d in old_dirs], new_dirs=[str(d) for d in new_dirs], holds=int(len(first)), holds_used=int(keep.sum()),
                  runs=int(len(np.unique(seed))), bootstraps=BOOTSTRAPS, level_edges=list(clumps.LEVEL_EDGES), **numbers,
                  seeds={name: [{key: float(value) for key, value in ones(one).items()} for one in values] for name, values in said.items()})
    if all("level_draws" in made for made in old + new):    # 两组都带档次头：再比合抽的档次概率
        record["levels"] = compare_levels(old, new)
    if all("val_model_change_ln" in made for made in old + new):    # 验证段上再比一遍，再把两批段接在一起比一遍
        for folder, made in zip(list(old_dirs) + list(new_dirs), old + new):
            if not np.array_equal(made["val_first_row"], old[0]["val_first_row"]):
                raise ValueError(f"{folder} 的验证段和 {old_dirs[0]} 的不是同一批（val_first_row 不同）")
        val_keep = np.logical_and.reduce([made["val_answered"] for made in old + new])
        val_true, val_seed = old[0]["val_true_change_ln"][val_keep], old[0]["val_seed"][val_keep]
        val_said = {"old": np.stack([made["val_model_change_ln"][val_keep] for made in old]),
                    "new": np.stack([made["val_model_change_ln"][val_keep] for made in new])}
        record["validation"] = dict(holds=int(len(val_keep)), holds_used=int(val_keep.sum()), runs=int(len(np.unique(val_seed))),
                                    **versus(val_said, val_true, val_seed))
        both_seed = np.concatenate([seed, val_seed])
        record["both"] = dict(holds=int(len(first) + len(val_keep)), holds_used=int(len(both_seed)), runs=int(len(np.unique(both_seed))),
                              **versus({name: np.concatenate([said[name], val_said[name]], axis=1) for name in said},
                                       np.concatenate([true, val_true]), both_seed))
    Path(out_json).write_text(json.dumps(record, indent=1, ensure_ascii=False))
    print(json.dumps({name: record[name] for name in NAMES + ("levels", "validation", "both") if name in record}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out_json")
    parser.add_argument("--old", nargs="+", required=True)
    parser.add_argument("--new", nargs="+", required=True)
    given = parser.parse_args()
    main(given.out_json, given.old, given.new)
