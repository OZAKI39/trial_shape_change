"""把测试样本按样本文件里存下的标记分组，各组各报一遍检验结果。只是分组统计：不跑仿真，也不让模型重新答题。

用法（在本工程根目录，用带 PyTorch 的环境，先跑过 model.check）：
    python -m worldmodel.model.check_by_tag MODEL_DIR DATA_DIR [--largest-fraction-min 数]
读 MODEL_DIR/PREDICTIONS.npz（model.check 写的：每条测试样本的答案和配对）、模型的配置（shape_net.load_model 读出的；组合模型
是它的大模型的）和 DATA_DIR 里这个模型的样本文件；写出 MODEL_DIR/CHECK_BY_TAG.json（各组的数）和 MODEL_DIR/CHECK_BY_TAG.npz
（画图用的每条样本的数）。给了 --largest-fraction-min 时（2026-12-17 起）读 model.check 带同一个参数写的 PREDICTIONS_SCOPE.npz
（里面只有这个范围里的测试样本），写 CHECK_BY_TAG_SCOPE.json、CHECK_BY_TAG_SCOPE.npz，不覆盖原来的。
只用于"主要的团 + 近邻"的样本（标记 step_class、high_tone_hold、target_slot、loudness 是 generate retake 存的，只存不喂给模型）。

三种分法：
    moved      主要的团一步挪了 FAR_UM 微米以上、或者一步以后找不到了的样本（far_or_lost），和其余的样本（rest）。
               挪了多远 = 主要的团变成的团里面积最大的那个，中心离主要的团原来的中心多远。
    aimed      高音调的设计段里、声阱对着的团正好是主要的团（target_slot = 0）的样本：模型答的长宽比变化和真实的比。
               长宽比 = 长 ÷ 宽（跟踪程序量的长轴 ÷ 短轴，不小于 1）；变化 = 一步以后的 ÷ 这一步开始时的。
               真实的取主要的团变成的团里面积最大的那个，模型的取和它配上的那个答案；模型没有答案和它配上的样本另外数。
               "猜它不动"的长宽比变化就是 1。
    loudness   随机步按总音量分四档（LOUDNESS_WORDS：满音量，和小于 1 的三档，按倍数等分）。
moved、loudness 两种分法里，每一组报的数和 model.check 的 one_step 一样：模型、"猜它不动"各一份，和两者之差；
每个数带一个区间（把这一组里的测试运行整条整条地有放回重抽，取中间 95 %）。一组里没有可比的团时，那几个数是空的（null）。
"""

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from . import check
from .shape_net import load_model

RANDOM, DESIGNED = 0, 1                                          # 一步的类别，同 datagen/designed.py（那个文件要仿真器的环境，这里不引入）
KINDS = ("line", "cross", "point")                               # 声阱的种类，同 datagen/designed.py
FAR_UM = 150.0                                                   # 主要的团一步挪了这么多微米以上算"挪得远"
LOUDNESS_EDGES = (0.1, 0.1 * 10 ** (1 / 3), 0.1 * 10 ** (2 / 3), 1.0)   # 总音量小于 1 的三档的边（按倍数等分）
LOUDNESS_WORDS = ("1", "0.46-1", "0.22-0.46", "0.1-0.22")        # 四档，从满音量到最弱
LENGTH, WIDTH = 3, 4                                             # 一个团的 8 个数里长、宽是第几个（datagen.samples.NUMBERS）
PAIR_KEYS = ("sample", "answer", "truth", "terms", "total", "apart_um", "answers", "truths", "shared")


def loudness_band(loudness):
    """每一步的总音量落在四档里的第几档（0 = 满音量 … 3 = 最弱）。"""
    return np.where(loudness >= 1.0, 0, np.where(loudness >= LOUDNESS_EDGES[2], 1, np.where(loudness >= LOUDNESS_EDGES[1], 2, 3)))


def one_group(one, keep, seed, rng):
    """keep 为真的那些测试样本：有多少条、来自多少条运行，和 model.check 的 one_step 那几个数。"""
    return dict(samples=int(keep.sum()), runs=int(len(np.unique(seed[keep]))),
                **check.table({answer: check.only(result, keep) for answer, result in one.items()}, seed[keep], [("model", "still")], rng))


def without_nan(value):
    """把结果里的 NaN 换成 None（写成 JSON 的 null）。"""
    if isinstance(value, dict):
        return {name: without_nan(v) for name, v in value.items()}
    return None if isinstance(value, float) and np.isnan(value) else value


def main(model_dir, data_dir, largest_fraction_min=None):
    model_dir = Path(model_dir)
    cfg, suffix = check.scoped(load_model(model_dir)[1], largest_fraction_min)
    made = np.load(model_dir / f"PREDICTIONS{suffix}.npz")
    raw = np.load(Path(data_dir) / cfg["data"]["file"])
    rows = made["rows"]
    one = {answer: {key: made[f"{answer}_{key}"] for key in PAIR_KEYS} for answer in ("model", "still")}
    seed = raw["seed"][rows]
    before, after, after_mask = raw["before"][rows], raw["after"][rows], raw["after_mask"][rows]
    step_class, every = raw["step_class"][rows], np.arange(len(rows))
    rng = np.random.default_rng(0)
    record = dict(model_dir=str(model_dir.resolve()), data_dir=str(Path(data_dir).resolve()), scope=cfg["data"].get("scope"), samples=int(len(rows)),
                  runs=int(len(np.unique(seed))), bootstraps=check.BOOTSTRAPS)

    # 一、主要的团挪得远或者找不到了的样本，和其余的样本
    lost = raw["lost"][rows]
    moved_um = np.hypot(*(after[:, 0, :2] - before[:, 0, :2]).T)
    far = ~lost & after_mask[:, 0] & (moved_um >= FAR_UM)
    record["moved"] = dict(
        far_um=FAR_UM, lost_samples=int(lost.sum()), far_samples=int(far.sum()),
        model_also_says_gone=float(np.mean(one["model"]["answers"][lost] == 0)) if lost.any() else None,
        far_or_lost=one_group(one, far | lost, seed, rng), rest=one_group(one, ~(far | lost), seed, rng))

    # 二、高音调的设计段里声阱对着主要的团：长宽比的变化
    aimed = (step_class == DESIGNED) & (raw["high_tone_hold"][rows] == 1) & (raw["target_slot"][rows] == 0)
    answer_of = np.full(len(rows), -1)                            # 和真实的第 0 个团（面积最大的那个）配上的是模型的第几个答案
    largest = one["model"]["truth"] == 0
    answer_of[one["model"]["sample"][largest]] = one["model"]["answer"][largest]
    use = aimed & after_mask[:, 0] & (answer_of >= 0)
    aspect_before = before[use, 0, LENGTH] / before[use, 0, WIDTH]
    true_change = after[use, 0, LENGTH] / after[use, 0, WIDTH] / aspect_before
    said = made["numbers"][every[use], answer_of[use]]
    model_change = said[:, LENGTH] / said[:, WIDTH] / aspect_before
    kind = raw["trap_kind"][rows][use]

    def changes(times):
        pairs = np.repeat(np.arange(len(true_change)), times)
        true, model = np.log(true_change[pairs]), np.log(model_change[pairs])
        return dict(true_change_median=np.exp(np.median(true)), model_change_median=np.exp(np.median(model)),
                    model_error_ln=np.median(np.abs(model - true)), still_error_ln=np.median(np.abs(true)),
                    rank_correlation=spearmanr(true, model)[0], same_side_of_one=np.mean((true > 0) == (model > 0)))

    record["aimed"] = dict(
        samples_tagged=int(aimed.sum()), main_clump_lost=int((aimed & ~after_mask[:, 0]).sum()),
        without_a_paired_answer=int((aimed & after_mask[:, 0] & (answer_of < 0)).sum()),
        samples=int(use.sum()), runs=int(len(np.unique(seed[use]))), **check.resample(changes, seed[use], rng),
        by_kind={name: dict(samples=int((kind == k).sum()), true_change_median=float(np.median(true_change[kind == k])),
                            model_change_median=float(np.median(model_change[kind == k])))
                 for k, name in enumerate(KINDS) if (kind == k).any()})

    # 三、随机步按总音量分四档
    band = loudness_band(raw["loudness"][rows])
    record["loudness"] = {word: one_group(one, (step_class == RANDOM) & (band == k), seed, rng)
                          for k, word in enumerate(LOUDNESS_WORDS) if ((step_class == RANDOM) & (band == k)).any()}

    (model_dir / f"CHECK_BY_TAG{suffix}.json").write_text(json.dumps(without_nan(record), indent=1, ensure_ascii=False) + "\n")
    np.savez_compressed(model_dir / f"CHECK_BY_TAG{suffix}.npz", aimed_true_change=true_change, aimed_model_change=model_change,
                        aimed_trap_kind=kind, aimed_seed=seed[use], moved_um=moved_um, lost=lost, far=far, loudness_band=band)
    for name in ("moved", "aimed", "loudness"):
        print(name, json.dumps(without_nan(record[name]), indent=1))


if __name__ == "__main__":
    main(*check.arguments())
