"""在没参加训练、也没用来挑模型的运行（测试运行）上检验响应模型。

用法（在本工程根目录，用带 PyTorch 的环境，见 README）：
    python -m worldmodel.model.check MODEL_DIR DATA_DIR [--largest-fraction-min 数]
写出 MODEL_DIR/CHECK.json（各项总数）和 MODEL_DIR/PREDICTIONS.npz（每条测试样本的答案和配对，画图用；答案存两种写法：
numbers = 样本里的 8 个数，inside = 网络里的 9 个数（2026-12-17 起，比形状的一步误差用））。
模型按 shape_net.load_model 读：文件夹里有 shape_net.pt 的是组合模型（模型 B + 形状小网络），别的是一个 ResponseModel。
--largest-fraction-min（2026-12-17 起）：给了就只用这个范围里的测试样本（配置的 data.scope 换成它，见 data.py：从"已经分散"的状态
    开始的样本不用，连着两步时也不连到它们），结果写到 CHECK_SCOPE.json、PREDICTIONS_SCOPE.npz，不覆盖原来的；不给就按模型自己存的配置。
    check_by_tag、check_holds 的这个参数同样用法（scoped）。

怎么比：
    模型的答案 = "有泡泡团"的把握过半的那些格子。它们和真实的泡泡团一一配对（和训练同一个配对），
    配上的各对算"差多少"；没配上的（漏答的、多答的）另外数。
    对照 = "猜它不动"（still）：把之前的那几个团原样当作答案，用同样的配对、同样的"差多少"。
    "差多少"和位置差只在两种答法都配上了的那些真实的团上比（同一批团，才是同样的题）；漏答、多答各数各的。
    连着两步：第一步的答案里把握过半、面积最大的 4 个当作第二步的起点，再答一步（own），和真实的第二步结果比；
    对照是"两步都不动"（still_two）。同样这些样本上，从真实的起点只答一步的结果（fresh）和"一步不动"（still_one）也列出来。
    只用能连上的样本（data.chain）：这时真实的第二步结果，正是第一步结束时最大的几个团的去向。
方向对不对（只是挪动的团，模型说的挪动方向和真实方向的夹角余弦）另外按音调分三段列出（BANDS_MHZ）。
模型带练习题时另有 sound：它对测试样本里每个团所在位置的练习题答得怎样（方向的夹角余弦、大小差了几个数量级）。
模型带位置的把握范围时另有 spread：把握范围的中位数，和它跟实际位置差的排序相关（说没把握的是不是真的差得多）。
每个数带一个区间：把测试运行整条整条地有放回重抽 BOOTSTRAPS 次，取中间 95 %。

"主要的团 + 近邻"的模型（配置的 data.main_clump 为真）：一条样本只答主要的团变成的团，所以
    "猜它不动" = 只把主要的团原样当作答案；"泡泡团变多了" = 主要的团变成了不止一个；
    连着两步时第二步的起点 = 模型答的主要的团（把握过半的格子里面积最大的那个）+ 下一条样本里真实的近邻。

带"近邻的泡会不会混进来"出口的模型（配置里有 mix_in）：上面各项都是不告诉它真实情况时的答案（哪些近邻算混进来了，按它自己的把握过半算）。
    PREDICTIONS.npz 里另有：mix_sure（每个近邻的把握）、mixed_true（真实的）、told_*（告诉它真实的以后的答案）、
    if_flags、if_*（"哪几个近邻混进来了"的每一种假设各自的答案；按把握加权是画图程序的事）。

带"还在不在"出口的模型（配置里有 alive；2026-12-15 起）：哪些格子算答案换一种读法（answered）：把握过半的格子照旧算；
    一个都没有过半、而"主要的团还在"的把握过半时，把握最高的那个格子也算。上面各项都按这种读法算（连着两步时每一步
    各按那一步自己的出口读）。另有 alive：这个出口本身答得怎样（真没了的样本里它说"没了"的占几成，团还在的样本里它说
    "没了"的占几成），"个数答对"按旧读法（只算把握过半的格子）再报一遍，新读法多算了答案的样本有多少条。
    PREDICTIONS.npz 里另有 answered（每个格子算不算答案）、alive_sure（这个出口的把握）。

带“这一步会不会失败”出口的模型（配置里有 failure；2026-12-20 起）：PREDICTIONS.npz 里另有 failure（每条测试样本上这个出口的把握）、
    failure_true（标准答案，model/data.py 的 failure_labels）；例子动画（figures/test_cases.py）把它们画成一条曲线。判据在 model/unit.py 里算。

样本带"随机步 / 设计步"的标签（step_class，见 datagen/designed.py）时：一步的各项按这两类分开再列一遍（one_step_by_action；
    设计步含"捞回来的一步"），区间只在有这一类样本的测试运行里重抽。标签只用来分开看，不喂给模型。
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from . import clumps, data
from .net import answered
from .shape_net import load_model

BOOTSTRAPS = 300
MOVED_UM = 1.0  # 真实挪动超过这么多的团才谈"方向对不对"
BANDS_MHZ = dict(low=(0.1, 0.3), mid=(0.35, 0.95), high=(1.0, 2.75))  # 低音：团往声音大的一边去；中间：过渡；高音：往声音小的一边去


def arguments():
    """三个检验程序的命令行：MODEL_DIR DATA_DIR [--largest-fraction-min 数] → (MODEL_DIR, DATA_DIR, 数或 None)。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir")
    parser.add_argument("data_dir")
    parser.add_argument("--largest-fraction-min", type=float)
    given = parser.parse_args()
    return given.model_dir, given.data_dir, given.largest_fraction_min


def scoped(cfg, largest_fraction_min):
    """检验用哪个范围：给了 largest_fraction_min 时，配置的 data.scope 换成它、结果的文件名加 _SCOPE；没给时配置原样、文件名不加。
    返回（配置, 文件名里加的字）。"""
    if largest_fraction_min is None:
        return cfg, ""
    return dict(cfg, data=dict(cfg["data"], scope=dict(largest_fraction_min=largest_fraction_min))), "_SCOPE"


def in_band(tone_Hz, band):
    """这些音调在不在这一段里。"""
    low, high = BANDS_MHZ[band]
    return (tone_Hz > (low - 0.01) * 1e6) & (tone_Hz < (high + 0.01) * 1e6)


def compare(cfg, answer, answer_mask, truth, truth_mask, sure=None):
    """一批答案和真实的泡泡团配对。返回 dict：
    每一对的 sample（第几条样本）、answer（第几个答案）、truth（第几个真实的团）、terms（七项差别）、
    total（七项乘权重相加）、apart_um（中心相距）；每条样本的 answers（答了几个）、truths（真实有几个）。"""
    sample, a, t, terms = clumps.match(cfg, answer, truth, truth_mask, answer_mask, sure)
    return dict(sample=sample, answer=a, truth=t, terms=terms.numpy(), total=(terms @ clumps.weights(cfg, terms)).numpy(),
                apart_um=(terms[:, 0] * clumps.diameter_um(truth[sample, t])).numpy(),
                answers=answer_mask.sum(1).numpy(), truths=truth_mask.sum(1).numpy())


def mark_shared(a, b):
    """给两种答法的每一对记上 shared：这一对里真实的那个团，另一种答法也配上了。"""
    code_a, code_b = (r["sample"] * r["truths"].max() * 2 + r["truth"] for r in (a, b))
    a["shared"], b["shared"] = np.isin(code_a, code_b), np.isin(code_b, code_a)


def numbers(result, samples, pairs):
    """一种答法的几个总数；samples、pairs：用哪些样本、哪些对（重抽时有重复）。"""
    shared = pairs[result["shared"][pairs]]
    return dict(count_right=np.mean(result["answers"][samples] == result["truths"][samples]),
                pair_difference=np.mean(result["total"][shared]),
                position_error_um=np.median(result["apart_um"][shared]),
                missed_per_sample=(result["truths"][samples].sum() - len(pairs)) / len(samples),
                extra_per_sample=(result["answers"][samples].sum() - len(pairs)) / len(samples),
                **{f"term_{name}": np.mean(result["terms"][shared, k]) for k, name in enumerate(clumps.TERMS)})


def only(result, keep):
    """一种答法里只留 keep（每条样本一个真假）为真的那些样本和它们的各对，样本重新从 0 编号。"""
    pairs = keep[result["sample"]]
    kept = {name: value[keep if name in ("answers", "truths") else pairs] for name, value in result.items()}
    return dict(kept, sample=(np.cumsum(keep) - 1)[result["sample"][pairs]])


def resample(statistic, seed, rng, bootstraps=BOOTSTRAPS):
    """statistic(每条样本用几次) → {名字: 数}。返回 {名字: {value, low, high}}：整批的值，和把运行整条重抽 bootstraps 次后的 95 % 区间。"""
    runs, run_of = np.unique(seed, return_inverse=True)
    exact = statistic(np.ones(len(seed), int))
    draws = [statistic(np.bincount(rng.integers(len(runs), size=len(runs)), minlength=len(runs))[run_of]) for _ in range(bootstraps)]
    return {name: dict(value=float(exact[name]), low=float(np.percentile([d[name] for d in draws], 2.5)),
                       high=float(np.percentile([d[name] for d in draws], 97.5))) for name in exact}


def table(results, seed, versus, rng):
    """几种答法各自的总数，和 versus 里每一对（甲, 乙）的"甲 − 乙"，都带区间。"""
    def statistic(times):
        samples = np.repeat(np.arange(len(seed)), times)
        each = {name: numbers(r, samples, np.repeat(np.arange(len(r["sample"])), times[r["sample"]])) for name, r in results.items()}
        out = {f"{name}.{key}": value for name, r in each.items() for key, value in r.items()}
        for a, b in versus:
            out.update({f"{a}_minus_{b}.{key}": each[a][key] - each[b][key] for key in each[a]})
        return out
    flat, out = resample(statistic, seed, rng), {}
    for name, value in flat.items():
        out.setdefault(name.split(".")[0], {})[name.split(".")[1]] = value
    return out


def own_start(out, present, clumps_in):
    """模型自己的答案当作下一步的起点：把握过半的格子里面积最大的 clumps_in 个；"上一步挪了多少"= 答的位置 − 原样的位置。"""
    order = out["inside"][..., 2].masked_fill(~present, -torch.inf).argsort(dim=1, descending=True)[:, :clumps_in]
    chosen = order[..., None].expand(-1, -1, out["inside"].shape[-1])
    start, there = out["inside"].gather(1, chosen), present.gather(1, order)
    return dict(before_inside=start, before_mask=there, before_move=start[..., :2] - out["reference"].gather(1, chosen)[..., :2],
                before_has_move=there)


def to_answer(cfg, mask):
    """"猜它不动"时拿哪些团当答案：交给模型的团都算；"主要的团 + 近邻"的样本只算主要的团（第 0 个）。"""
    if not cfg["data"].get("main_clump"):
        return mask
    only = torch.zeros_like(mask)
    only[:, 0] = mask[:, 0]
    return only


def own_main_start(out, present, second, before):
    """"主要的团 + 近邻"的样本：模型自己的答案当作下一步的主要的团（把握过半的格子里面积最大的那个），近邻用 second（下一条样本）里真实的。
    "上一步挪了多少"= 答的位置 − 原样的位置。before：模型作出 out 这个答案时的那一批输入。模型带形状历史时（second 里有
    before_shape_move），主要的团的形状历史 = 答的形状 − 原样的形状，标记为真；往回看不止一步时，before 里原来的各组依次后移一位，
    最早的一组丢掉。"""
    best = out["inside"][..., 2].masked_fill(~present, -torch.inf).argmax(dim=1)
    every = torch.arange(len(best))
    start = {name: second[name].clone() for name in ("before_inside", "before_mask", "before_move", "before_has_move")}
    start["before_inside"][:, 0] = out["inside"][every, best]
    start["before_move"][:, 0] = out["inside"][every, best, :2] - out["reference"][every, best, :2]
    start["before_mask"][:, 0] = True
    start["before_has_move"][:, 0] = True
    if "before_shape_move" in second:
        own = (out["inside"][every, best] - out["reference"][every, best])[:, None, clumps.SHAPE]
        start["before_shape_move"], start["before_has_shape_move"] = second["before_shape_move"].clone(), second["before_has_shape_move"].clone()
        start["before_shape_move"][:, 0] = torch.cat([own, before["before_shape_move"][:, 0, :-1]], dim=1)
        start["before_has_shape_move"][:, 0] = torch.cat([torch.ones_like(best, dtype=torch.bool)[:, None], before["before_has_shape_move"][:, 0, :-1]], dim=1)
    return start


def moves(raw, rows, result, answer_numbers):
    """只是挪动的团（这条样本没有分裂合并）：真实挪了多少、模型说挪了多少（微米，沿、横）。
    返回（第几条测试样本, 它是交给模型的第几个团, 真实的挪动, 模型说的挪动）；模型没有配上答案的团不在里面。"""
    quiet = ~(raw["split"] | raw["merge"] | raw["merge_with_other"])[rows]
    keep = quiet[result["sample"]]
    sample, a, t = result["sample"][keep], result["answer"][keep], result["truth"][keep]
    parent = raw["after_from"][rows[sample], t].argmax(axis=1)
    origin = raw["before"][rows[sample], parent, :2]
    return sample, parent, raw["after"][rows[sample], t, :2] - origin, answer_numbers[sample, a, :2] - origin


def main(model_dir, data_dir, largest_fraction_min=None):
    model_dir = Path(model_dir)
    model, cfg, _ = load_model(model_dir)
    cfg, suffix = scoped(cfg, largest_fraction_min)
    torch.set_num_threads(cfg["training"]["threads"])
    loaded = data.load(data_dir, cfg)
    x, raw = loaded["x"], loaded["data"]
    rows = torch.as_tensor(loaded["rows"]["test"])
    rng = np.random.default_rng(0)
    with torch.no_grad():
        # 一步
        batch = data.take(x, rows)
        out = model(batch)
        present, sure = answered(out)
        one = dict(model=compare(cfg, out["inside"], present, batch["after_inside"], batch["after_mask"], sure),
                   still=compare(cfg, batch["before_inside"], to_answer(cfg, batch["before_mask"]), batch["after_inside"], batch["after_mask"]))
        # 连着两步
        linked = (loaded["next"][rows] >= 0) & present.any(1)
        second = data.take(x, loaded["next"][rows][linked])
        first = {name: value[linked] for name, value in out.items()}
        own = model(dict(second, **(own_main_start(first, present[linked], second, data.take(batch, linked)) if cfg["data"].get("main_clump")
                                    else own_start(first, present[linked], cfg["data"]["clumps_in"]))))
        fresh = model(second)
        (present_own, sure_own), (present_fresh, sure_fresh) = answered(own), answered(fresh)
        two = dict(own=compare(cfg, own["inside"], present_own, second["after_inside"], second["after_mask"], sure_own),
                   fresh=compare(cfg, fresh["inside"], present_fresh, second["after_inside"], second["after_mask"], sure_fresh),
                   still_two=compare(cfg, batch["before_inside"][linked], to_answer(cfg, batch["before_mask"])[linked], second["after_inside"], second["after_mask"]),
                   still_one=compare(cfg, second["before_inside"], to_answer(cfg, second["before_mask"]), second["after_inside"], second["after_mask"]))
        mixes = {}
        if cfg.get("mix_in"):
            near = cfg["data"]["clumps_in"] - 1
            told = model(dict(batch, mixed=batch["mixed_true"]))
            flags = torch.tensor([[(k >> j) & 1 for j in range(near)] for k in range(2 ** near)], dtype=torch.float32)
            each = [model(dict(batch, mixed=f.expand(len(rows), -1) * batch["before_mask"][:, 1:])) for f in flags]
            mixes = dict(mix_sure=out["mix"].sigmoid().numpy(), mixed_true=batch["mixed_true"].numpy(), told_sure=told["presence"].sigmoid().numpy(),
                         told_numbers=clumps.to_numbers(told["inside"]).numpy(), if_flags=flags.numpy(),
                         if_sure=np.stack([o["presence"].sigmoid().numpy() for o in each]),
                         if_numbers=np.stack([clumps.to_numbers(o["inside"]).numpy() for o in each]))
    mark_shared(one["model"], one["still"])
    mark_shared(two["own"], two["still_two"])
    mark_shared(two["fresh"], two["still_one"])
    rows, seed = rows.numpy(), raw["seed"][rows.numpy()]
    answer_numbers = clumps.to_numbers(out["inside"]).numpy()
    before = to_answer(cfg, batch["before_mask"]).sum(1).numpy()

    # 泡泡团变多了（之后的个数比之前多）：真实的、模型说的
    more_true, more_model = one["model"]["truths"] > before, one["model"]["answers"] > before

    def more(times):
        return dict(true_share=np.average(more_true, weights=times), model_share=np.average(more_model, weights=times),
                    found=np.average(more_model[more_true], weights=times[more_true]),
                    false_alarm=np.average(more_model[~more_true], weights=times[~more_true]))

    # 只是挪动的团：模型说的挪动和真实的挪动
    move_sample, move_parent, move_true, move_model = moves(raw, rows, one["model"], answer_numbers)

    move_tone = raw["tone_Hz"][rows[move_sample]]
    miss, far, said = ((move_model - move_true) ** 2).sum(1), np.hypot(*move_true.T), np.hypot(*move_model.T)
    cosine = (move_model * move_true).sum(1) / (said * far + 1e-12)  # 模型说的方向和真实方向的夹角余弦

    def moved(times):
        w = times[move_sample]
        pairs = np.repeat(np.arange(len(w)), w)
        clear = pairs[far[pairs] > MOVED_UM]
        return dict(explained_share=1.0 - np.sum(w * miss) / np.sum(w * far**2),
                    error_um=np.median(np.sqrt(miss)[pairs]), true_move_um=np.median(far[pairs]), model_move_um=np.median(said[pairs]),
                    direction_cosine=np.mean(cosine[clear]),
                    **{f"direction_cosine_{band}": np.mean(cosine[clear[in_band(move_tone[clear], band)]]) for band in BANDS_MHZ},
                    along_correlation=np.corrcoef(move_true[pairs, 0], move_model[pairs, 0])[0, 1],
                    across_correlation=np.corrcoef(move_true[pairs, 1], move_model[pairs, 1])[0, 1])

    count_table = np.zeros((cfg["data"]["slots_out"] + 1,) * 2, int)
    np.add.at(count_table, (one["model"]["truths"], one["model"]["answers"]), 1)
    seed_two = seed[linked.numpy()]
    record = dict(
        data_dir=str(Path(data_dir).resolve()), scope=cfg["data"].get("scope"), samples=int(len(rows)), runs=int(len(np.unique(seed))), bootstraps=BOOTSTRAPS,
        one_step=table(one, seed, [("model", "still")], rng), more_clumps=resample(more, seed, rng),
        moves=dict(clumps=int(len(move_sample)), moved_um=MOVED_UM, clumps_moved=int((far > MOVED_UM).sum()), **resample(moved, seed, rng)),
        count_table_true_by_model=count_table.tolist(),
        two_steps=dict(samples=int(len(seed_two)), runs=int(len(np.unique(seed_two))),
                       **table(two, seed_two, [("own", "still_two"), ("fresh", "still_one")], rng)))
    if "step_class" in raw:  # 样本带"随机步 / 设计步"的标签：一步的各项分开再列一遍
        designed = raw["step_class"][rows] > 0
        record["one_step_by_action"] = {
            name: dict(samples=int(keep.sum()), runs=int(len(np.unique(seed[keep]))),
                       **table({answer: only(r, keep) for answer, r in one.items()}, seed[keep], [("model", "still")], rng))
            for name, keep in (("random", ~designed), ("designed", designed)) if keep.any()}
    kept = dict(mixes)
    if "alive" in out:  # "还在不在"的出口本身答得怎样，和"个数答对"按旧读法再报一遍
        gone_true, gone_said = raw["lost"][rows], (out["alive"] <= 0).numpy()
        answers_old, truths = (sure > 0.5).sum(1).numpy(), one["model"]["truths"]

        def alive(times):
            return dict(gone_found=np.average(gone_said[gone_true], weights=times[gone_true]),
                        gone_false_alarm=np.average(gone_said[~gone_true], weights=times[~gone_true]),
                        count_right_old_reading=np.average(answers_old == truths, weights=times))

        record["alive"] = dict(gone_samples=int(gone_true.sum()), still_there_samples=int((~gone_true).sum()),
                               said_gone=int(gone_said.sum()), said_gone_and_gone=int((gone_said & gone_true).sum()),
                               answers_added_by_the_new_reading=int((present.sum(1).numpy() != answers_old).sum()),
                               **resample(alive, seed, rng))
        kept.update(answered=present.numpy(), alive_sure=out["alive"].sigmoid().numpy())
    if "sound" in out:  # 练习题：测试样本里每个团所在位置
        known = batch["sound_known"].numpy()
        sound_sample = np.nonzero(known)[0]
        sound_said, sound_true = out["sound"].numpy()[known], batch["sound"].numpy()[known]
        sound_cosine = (sound_said[:, :2] * sound_true[:, :2]).sum(1) / (np.hypot(*sound_said[:, :2].T) + 1e-12)
        sound_tone = raw["tone_Hz"][rows[sound_sample]]

        def sound(times):
            pairs = np.repeat(np.arange(len(sound_sample)), times[sound_sample])
            return dict(direction_cosine=np.mean(sound_cosine[pairs]), size_error_log10=np.median(np.abs(sound_said[pairs, 2] - sound_true[pairs, 2])),
                        **{f"direction_cosine_{band}": np.mean(sound_cosine[pairs[in_band(sound_tone[pairs], band)]]) for band in BANDS_MHZ})

        record["sound"] = dict(clumps=int(len(sound_sample)), **resample(sound, seed, rng))
        kept.update(sound=out["sound"].numpy())
    if "spread" in out:  # 位置的把握范围：配上的各对
        result = one["model"]
        spread = out["spread"].numpy()[result["sample"], result["answer"]]

        def sure_of_place(times):
            pairs = np.repeat(np.arange(len(spread)), times[result["sample"]])
            return dict(median=np.median(spread[pairs]), rank_correlation=spearmanr(spread[pairs], result["terms"][pairs, 0])[0])

        record["spread"] = resample(sure_of_place, seed, rng)
        kept.update(spread=out["spread"].numpy())
    if "failure" in out:  # “这一步会不会失败”的把握和标准答案
        kept.update(failure=out["failure"].sigmoid().numpy(), failure_true=batch["failure_true"].numpy())
    (model_dir / f"CHECK{suffix}.json").write_text(json.dumps(record, indent=1, ensure_ascii=False))
    for name, result in (*one.items(), *two.items()):
        kept.update({f"{name}_{key}": value for key, value in result.items()})
    np.savez_compressed(
        model_dir / f"PREDICTIONS{suffix}.npz", rows=rows, sure=sure.numpy(), numbers=answer_numbers, inside=out["inside"].numpy(), points=out["points"].numpy(),
        reference=clumps.to_numbers(out["reference"]).numpy(), move_sample=move_sample, move_parent=move_parent, move_true=move_true, move_model=move_model,
        two_first=rows[linked.numpy()], two_second=loaded["next"].numpy()[rows][linked.numpy()],
        own_sure=sure_own.numpy(), own_numbers=clumps.to_numbers(own["inside"]).numpy(),
        fresh_sure=sure_fresh.numpy(), fresh_numbers=clumps.to_numbers(fresh["inside"]).numpy(), **kept)
    for name in ("one_step", "one_step_by_action", "more_clumps", "moves", "two_steps", "alive", "sound", "spread"):
        if name in record:
            print(name, json.dumps(record[name], indent=1))


if __name__ == "__main__":
    main(*arguments())
