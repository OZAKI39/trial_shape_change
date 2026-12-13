"""响应模型把各种变形抓住了多少：裂开、合并，和没有分裂合并的团的挪动、大小、长、宽、扁、长轴方向、腰、实心度。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境；不需要 PyTorch）：
    python -m worldmodel.figures.deformation DATA_DIR OUT_DIR MODEL_DIR [MODEL_DIR …]
MODEL_DIR：同一种训练办法训出来的一个或几个模型（不同的随机数种子各训一次），里面要有 worldmodel.model.check 写出的
PREDICTIONS.npz。写出 OUT_DIR/fig_deformation（PNG + PDF）和 OUT_DIR/DEFORMATION.json（图上的数，和没画出来的几项）。

怎么量：
  裂开、合并  按个数算：之后的泡泡团比之前多 = 裂开，比之前少 = 合并（和 check 相同）。
              模型对"变多了"的把握 = 把握第（之前的个数 + 1）高的那个格子的把握：这个格子的把握过半，模型答的个数才比之前多。
              对"变少了"的把握 = 1 − 把握第（之前的个数）高的那个格子的把握。
              排序本事（ranking）：任取一条真变多的和一条没变多的样本，模型给真变多的那条更高把握的机会（1 = 全对，0.5 = 瞎猜）。
  一个团怎么变  只看没有分裂合并的样本里模型配上了答案的团（和 check 的"只是挪动的团"同一批）。每个量的变化 = 之后 − 之前：
              挪动（沿、横，微米）；面积、长、宽取对数之差（× 100 ≈ 变了百分之几）；扁的程度 (长 − 宽) / (长 + 宽) 之差；
              长轴方向转了几度（只看之前扁的程度超过 ELONGATED 的团，圆的团方向没有意义）；腰、实心度之差。
              相关（rank correlation）：模型说的变化和相机看到的变化的排序相关（1 = 谁变得多、往哪边变都说对，0 = 没有关系）。
              比"猜它不动"：模型的平均误差 ÷ "猜它不动"的平均误差 − 1（负的 = 比不动好）。
  按音调取平均的规则（average per tone）：测试运行以外的样本里，同一个音调下这个量的平均变化（裂开：变多了的样本占几成）。
              它只知道音调，用来看模型是不是比"查一张音调表"知道得多。
图（绿 = 相机看到的，橙 = 模型，每次训练一条线或一个点；灰 = "猜它不动"；菱形 = 按音调取平均的规则）：
    a  变多了的样本占几成，随音调：相机数到的，和模型把握的平均
    b  变少了的样本占几成，随音调
    c  没有分裂合并的团一步里面积平均变了百分之几，随音调
    d  同样这些团，腰平均变了多少（腰 = 中间一半里最窄处的宽 ÷ 最宽处的宽，× 100）
    e  模型说有几成把握变多的那些样本里，真变多了的占几成（落在斜线上 = 把握说得准）
    f  模型说面积变了百分之几的那些团，相机看到平均变了百分之几（落在斜线上 = 说得准）
    g  每个量：模型说的变化和相机看到的变化的排序相关
    h  每个量：模型的平均误差比"猜它不动"多百分之几
带状范围和误差线：把测试运行整条有放回重抽 BOOTSTRAPS 次得到的 2.5 %–97.5 % 范围。
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.stats import rankdata, spearmanr

from . import style
from .compare import TONE_EDGES_MHZ, rate_by_tone
from .model import band, with_range
from .slope import interval

GREEN, ORANGE, GREY = "#009E73", "#E69F00", "#7A7A7A"
ELONGATED = 0.2  # 之前扁的程度超过这么多的团才谈"长轴转了几度"
QUANTITIES = ("move along", "move across", "area", "length", "width", "elongation", "long axis", "waist", "solidity")
SHAPES = QUANTITIES[2:]
CONFIDENCE_EDGES = (0.0, 0.05, 0.15, 0.3, 0.5, 0.7, 1.0)  # e 图里把握分的几档
FALSE_ALARM = 0.1  # "没变多的样本里只许说错这么多"时，真变多的能说中几成
SAID_BINS = 8      # f 图里按模型说的面积变化分几档（每档团数相同）


def turn(angle_deg):
    """长轴方向之差折到 −90°…90°（长轴没有头尾，179° 和 1° 只差 2°）。"""
    return (angle_deg + 90.0) % 180.0 - 90.0


def changes(before, after):
    """（团, 8 个数）之前、之后 → {量的名字: 每个团的变化}，顺序同 QUANTITIES。"""
    flat = lambda numbers: (numbers[:, 3] - numbers[:, 4]) / (numbers[:, 3] + numbers[:, 4])
    return {"move along": after[:, 0] - before[:, 0], "move across": after[:, 1] - before[:, 1],
            "area": np.log(after[:, 2] / before[:, 2]), "length": np.log(after[:, 3] / before[:, 3]),
            "width": np.log(after[:, 4] / before[:, 4]), "elongation": flat(after) - flat(before),
            "long axis": turn(after[:, 5] - before[:, 5]), "waist": after[:, 6] - before[:, 6], "solidity": after[:, 7] - before[:, 7]}


def miss(name, said, seen):
    """说的变化和看到的变化差多少（长轴方向按折过的角度算）。"""
    return np.abs(turn(said - seen)) if name == "long axis" else np.abs(said - seen)


def ranking(score, happened):
    """排序本事：任取一条发生了的和一条没发生的，score 给发生了的那条更高的机会（并列算一半）。"""
    rank = rankdata(score)
    yes, no = happened.sum(), (~happened).sum()
    return (rank[happened].sum() - yes * (yes + 1) / 2) / (yes * no)


def count_confidence(pred, data):
    """每条测试样本：泡泡团真变多了没有（more）、真变少了没有（fewer），和模型对"变多了""变少了"的把握（sure_more、sure_fewer）。"""
    rows = pred["rows"]
    before = data["before_mask"][rows].sum(axis=1)
    sure = np.sort(pred["sure"], axis=1)[:, ::-1]
    index = np.arange(len(rows))
    return dict(more=pred["model_truths"] > before, fewer=pred["model_truths"] < before,
                sure_more=np.where(before < sure.shape[1], sure[index, np.minimum(before, sure.shape[1] - 1)], 0.0),
                sure_fewer=1.0 - sure[index, before - 1])


def events(pred, data, rule_more, rule_fewer, seed, rng):
    """一个模型在测试样本上的裂开、合并：把握、排序本事、把握说得准不准。"""
    event = count_confidence(pred, data)
    more, fewer, sure_more, sure_fewer = (event[name] for name in ("more", "fewer", "sure_more", "sure_fewer"))
    index = np.arange(len(more))

    def found_at(pairs):
        quiet_scores = np.sort(sure_more[pairs][~more[pairs]])[::-1]
        return np.mean(sure_more[pairs][more[pairs]] > quiet_scores[int(FALSE_ALARM * len(quiet_scores))])

    each = lambda statistic: interval(lambda times: statistic(np.repeat(index, times)), seed, rng)
    level = np.digitize(sure_more, CONFIDENCE_EDGES[1:-1])
    record = dict(
        more=dict(samples=int(more.sum()), camera_share=float(more.mean()), model_share_over_half=float((sure_more > 0.5).mean()),
                  model_mean_confidence=float(sure_more.mean()),
                  found_over_half=float((sure_more[more] > 0.5).mean()), false_alarm_over_half=float((sure_more[~more] > 0.5).mean()),
                  ranking=each(lambda pairs: ranking(sure_more[pairs], more[pairs])),
                  ranking_average_per_tone=each(lambda pairs: ranking(rule_more[pairs], more[pairs])),
                  found_at_false_alarm=dict(false_alarm=FALSE_ALARM, **each(found_at)),
                  confidence_edges=list(CONFIDENCE_EDGES),
                  samples_by_confidence=[int((level == k).sum()) for k in range(len(CONFIDENCE_EDGES) - 1)],
                  mean_confidence_by_confidence=[float(sure_more[level == k].mean()) for k in range(len(CONFIDENCE_EDGES) - 1)],
                  camera_share_by_confidence=[float(more[level == k].mean()) for k in range(len(CONFIDENCE_EDGES) - 1)],
                  real_splits_by_confidence=[float((level[more] == k).mean()) for k in range(len(CONFIDENCE_EDGES) - 1)]),
        fewer=dict(samples=int(fewer.sum()), camera_share=float(fewer.mean()), model_mean_confidence=float(sure_fewer.mean()),
                   found_over_half=float((sure_fewer[fewer] > 0.5).mean()), false_alarm_over_half=float((sure_fewer[~fewer] > 0.5).mean()),
                   ranking=each(lambda pairs: ranking(sure_fewer[pairs], fewer[pairs])),
                   ranking_average_per_tone=each(lambda pairs: ranking(rule_fewer[pairs], fewer[pairs]))))
    return record, event


def quiet_clumps(pred, data):
    """没有分裂合并的测试样本里模型配上了答案的团。每个团：第几条测试样本（sample）、模型的第几个答案（answer）、
    真实的第几个团（truth）、它是交给模型的第几个团（parent）、之前的 8 个数（before）、答案和真实的团中心相距（apart_um），
    相机看到的变化（seen）和模型说的变化（said），都是 {量的名字: 每个团的变化}。"""
    rows = pred["rows"]
    quiet = ~(data["split"] | data["merge"] | data["merge_with_other"])[rows]
    keep = quiet[pred["model_sample"]]
    sample, answer, truth = pred["model_sample"][keep], pred["model_answer"][keep], pred["model_truth"][keep]
    parent = data["after_from"][rows[sample], truth].argmax(axis=1)
    before = data["before"][rows[sample], parent, :8]
    return dict(sample=sample, answer=answer, truth=truth, parent=parent, before=before, apart_um=pred["model_apart_um"][keep],
                seen=changes(before, data["after"][rows[sample], truth]), said=changes(before, pred["numbers"][sample, answer]))


def clump_changes(pred, data, rule, tone_index, seed, rng):
    """一个模型在"没有分裂合并、模型配上了答案"的团上：每个量，相机看到的变化、模型说的变化、按音调取平均的规则说的变化。"""
    rows = pred["rows"]
    kept = quiet_clumps(pred, data)
    sample, before, seen, said = (kept[name] for name in ("sample", "before", "seen", "said"))
    elongated = (before[:, 3] - before[:, 4]) / (before[:, 3] + before[:, 4]) > ELONGATED
    record = {}
    for name in QUANTITIES:
        used = np.flatnonzero(elongated) if name == "long axis" else np.arange(len(sample))
        a, b, c = seen[name][used], said[name][used], rule[name][tone_index[rows[sample[used]]]]
        each = lambda statistic: interval(lambda times: statistic(np.repeat(np.arange(len(used)), times)), seed[sample[used]], rng)
        record[name] = dict(
            clumps=int(len(used)), camera_median_size=float(np.median(np.abs(a))), model_median_size=float(np.median(np.abs(b))),
            rank_correlation=each(lambda pairs: spearmanr(a[pairs], b[pairs])[0]),
            error_versus_no_change=each(lambda pairs: miss(name, b[pairs], a[pairs]).mean() / np.abs(a[pairs]).mean() - 1.0),
            rank_correlation_average_per_tone=float(spearmanr(a, c)[0]),
            error_versus_no_change_average_per_tone=float(miss(name, c, a).mean() / np.abs(a).mean() - 1.0),
            rank_correlation_beyond_tone=float(spearmanr(turn(a - c) if name == "long axis" else a - c,
                                                         turn(b - c) if name == "long axis" else b - c)[0]))
    return record, kept


def dots(ax, models, names, key, scale, rule_key=None):
    """每个量一列，每次训练一个点（带误差线）；rule_key 给了就另画按音调取平均的规则（菱形）。"""
    for column, name in enumerate(names):
        for model, offset in zip(models, np.linspace(-0.22, 0.22, len(models)) if len(models) > 1 else [0.0]):
            part = model["clumps"][name][key]
            ax.errorbar(column + offset, scale * part["value"], yerr=[[scale * (part["value"] - part["low"])], [scale * (part["high"] - part["value"])]],
                        fmt="o", ms=2.6, color=ORANGE, mew=0.6, ecolor="k", elinewidth=0.4, zorder=3)
        if rule_key:
            ax.plot(column, scale * models[0]["clumps"][name][rule_key], marker="D", ms=2.6, mfc="white", mec="k", mew=0.6, ls="none", zorder=2)
    ax.set_xticks(range(len(names)), names, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.6, len(names) - 0.4)


def main(data_dir, out_dir, *model_dirs):
    style.use_arial()
    data = dict(np.load(Path(data_dir) / "dataset.npz"))
    preds = [dict(np.load(Path(model_dir) / "PREDICTIONS.npz")) for model_dir in model_dirs]
    rows = preds[0]["rows"]
    seed, tone = data["seed"][rows], data["tone_Hz"][rows] / 1e6
    centre = (TONE_EDGES_MHZ[:-1] + TONE_EDGES_MHZ[1:]) / 2
    rng = np.random.default_rng(0)

    # 按音调取平均的规则：只用测试运行以外的样本
    tones = np.unique(data["tone_Hz"])
    tone_index = np.searchsorted(tones, data["tone_Hz"])
    outside = ~np.isin(data["seed"], np.unique(seed))
    count_before, count_after = data["before_mask"].sum(axis=1), data["after_mask"].sum(axis=1)
    rule_more = np.array([(count_after > count_before)[outside & (tone_index == k)].mean() for k in range(len(tones))])
    rule_fewer = np.array([(count_after < count_before)[outside & (tone_index == k)].mean() for k in range(len(tones))])
    quiet = ~(data["split"] | data["merge"] | data["merge_with_other"])
    sample, slot = np.nonzero(data["after_mask"] & (quiet & outside)[:, None])
    parent = data["after_from"][sample, slot].argmax(axis=1)
    learned = changes(data["before"][sample, parent, :8], data["after"][sample, slot])
    rule = {name: np.array([value[tone_index[sample] == k].mean() for k in range(len(tones))]) for name, value in learned.items()}

    models = []
    for model_dir, pred in zip(model_dirs, preds):
        happened, event = events(pred, data, rule_more[tone_index[rows]], rule_fewer[tone_index[rows]], seed, rng)
        clumps, kept = clump_changes(pred, data, rule, tone_index, seed, rng)
        models.append(dict(model_dir=str(model_dir), events=happened, clumps=clumps, event=event, kept=kept))

    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 4.15))
    upper = fig.add_gridspec(1, 4, left=0.075, right=0.99, top=0.955, bottom=0.63, wspace=0.62)
    lower = fig.add_gridspec(1, 4, left=0.075, right=0.99, top=0.47, bottom=0.17, wspace=0.72, width_ratios=(1, 1, 1.5, 1.05))
    axes = np.array([[fig.add_subplot(grid[0, k]) for k in range(4)] for grid in (upper, lower)])
    by_tone = {}

    # a、b：变多了、变少了的样本占几成，随音调
    for ax, key, sure_key, label in ((axes[0, 0], "more", "sure_more", "Samples with more\nclumps after (%)"),
                                     (axes[0, 1], "fewer", "sure_fewer", "Samples with fewer\nclumps after (%)")):
        flag = models[0]["event"][key]
        camera = with_range(lambda w: rate_by_tone(flag, tone, w), seed, rng)
        band(ax, centre, camera, GREEN, "camera")
        said = [rate_by_tone(model["event"][sure_key], tone, np.ones(len(rows))) for model in models]
        for line in said:
            ax.plot(centre, line, color=ORANGE, lw=0.7)
        by_tone[key] = dict(camera=camera[0].tolist(), camera_low=camera[1].tolist(), camera_high=camera[2].tolist(),
                            model_mean_confidence=[line.tolist() for line in said])
        ax.set_xlabel("Tone (MHz)")
        ax.set_ylabel(label)
        ax.set_ylim(0, 1.3 * camera[2].max())
    axes[0, 0].legend(handles=[Line2D([], [], color=GREEN, marker="o", ms=2.0, label="camera"),
                               Line2D([], [], color=ORANGE, lw=0.7, label="model's confidence")],
                      loc="upper right", handlelength=1.2, borderaxespad=0.1)

    # c、d：没有分裂合并的团，面积、腰平均变了多少，随音调
    for ax, name, label in ((axes[0, 2], "area", "Mean area change\nin one step (%)"), (axes[0, 3], "waist", "Mean waist change\nin one step (× 100)")):
        kept = models[0]["kept"]
        camera = with_range(lambda w: rate_by_tone(kept["seen"][name], tone[kept["sample"]], w[kept["sample"]]), seed, rng)
        ax.axhline(0, color=GREY, lw=0.6)
        band(ax, centre, camera, GREEN, "camera")
        said = [rate_by_tone(model["kept"]["said"][name], tone[model["kept"]["sample"]], np.ones(len(model["kept"]["sample"]))) for model in models]
        for line in said:
            ax.plot(centre, line, color=ORANGE, lw=0.7)
        by_tone[name] = dict(camera=camera[0].tolist(), camera_low=camera[1].tolist(), camera_high=camera[2].tolist(),
                             model=[line.tolist() for line in said])
        ax.set_xlabel("Tone (MHz)")
        ax.set_ylabel(label)
    axes[0, 2].legend(handles=[Line2D([], [], color=GREEN, marker="o", ms=2.0, label="camera"), Line2D([], [], color=ORANGE, lw=0.7, label="model"),
                               Line2D([], [], color=GREY, lw=0.6, label="no change")], loc="upper right", handlelength=1.2, borderaxespad=0.1,
                      labelspacing=0.25)

    # e：把握说得准不准
    ax = axes[1, 0]
    ax.plot([0, 100], [0, 100], color="k", lw=0.4, ls=(0, (4, 3)))
    for model in models:
        part = model["events"]["more"]
        ax.plot(100 * np.array(part["mean_confidence_by_confidence"]), 100 * np.array(part["camera_share_by_confidence"]), color=ORANGE, marker="o", ms=2.2, lw=0.7)
    ax.set_xlabel("Model's confidence in\nmore clumps (%)")
    ax.set_ylabel("Samples where clumps\nbecame more (%)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)

    # f：模型说面积变了多少，相机看到变了多少
    ax = axes[1, 1]
    said_and_seen = []
    for model in models:
        said, seen = 100 * model["kept"]["said"]["area"], 100 * model["kept"]["seen"]["area"]
        level = np.digitize(said, np.percentile(said, np.linspace(0, 100, SAID_BINS + 1)[1:-1]))
        x, y = [float(said[level == k].mean()) for k in range(SAID_BINS)], [float(seen[level == k].mean()) for k in range(SAID_BINS)]
        said_and_seen.append(dict(model=x, camera=y))
        ax.plot(x, y, color=ORANGE, marker="o", ms=2.2, lw=0.7)
    reach = 1.1 * max(abs(v) for line in said_and_seen for v in line["model"] + line["camera"])
    ax.plot([-reach, reach], [-reach, reach], color="k", lw=0.4, ls=(0, (4, 3)))
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xlabel("Area change, model (%)")
    ax.set_ylabel("Area change, camera (%)")
    ax.set_xlim(-reach, reach)
    ax.set_ylim(-reach, reach)

    # g、h：每个量
    ax = axes[1, 2]
    ax.axhline(0, color=GREY, lw=0.6)
    dots(ax, models, QUANTITIES, "rank_correlation", 1.0, "rank_correlation_average_per_tone")
    ax.set_ylabel("Rank correlation,\nmodel vs camera")
    ax.set_ylim(-0.1, 1.0)
    ax.legend(handles=[Line2D([], [], color=ORANGE, marker="o", ms=2.6, ls="none", label="model"),
                       Line2D([], [], marker="D", ms=2.6, mfc="white", mec="k", mew=0.6, ls="none", label="average per tone")],
              loc="upper right", handlelength=1.0, borderaxespad=0.1, labelspacing=0.25)
    ax = axes[1, 3]
    ax.axhline(0, color=GREY, lw=0.6)
    dots(ax, models, SHAPES, "error_versus_no_change", 100.0)
    ax.set_ylabel("Error relative to\n'no change' (%)")

    for ax, text in zip(axes.flat, "abcdefgh"):
        style.letter(ax, text, dx=-0.3 * axes[0, 0].get_position().width / ax.get_position().width)
    style.save(fig, out_dir, "fig_deformation")

    record = dict(data_dir=str(Path(data_dir).resolve()), test_samples=int(len(rows)), test_runs=int(len(np.unique(seed))),
                  elongated=ELONGATED, tone_centres_MHz=centre.tolist(), by_tone=by_tone, area_said_and_seen_percent=said_and_seen,
                  models=[dict(model_dir=model["model_dir"], events=model["events"], clumps=model["clumps"]) for model in models])
    (Path(out_dir) / "DEFORMATION.json").write_text(json.dumps(record, indent=1, ensure_ascii=False))
    for model in models:
        more, fewer = model["events"]["more"], model["events"]["fewer"]
        print(model["model_dir"])
        print(f"  more: ranking {more['ranking']['value']:.3f} ({more['ranking']['low']:.3f}..{more['ranking']['high']:.3f}), average per tone "
              f"{more['ranking_average_per_tone']['value']:.3f} ({more['ranking_average_per_tone']['low']:.3f}..{more['ranking_average_per_tone']['high']:.3f}); found over half {more['found_over_half']:.3f}, at false alarm {FALSE_ALARM}: "
              f"{more['found_at_false_alarm']['value']:.3f} ({more['found_at_false_alarm']['low']:.3f}..{more['found_at_false_alarm']['high']:.3f}); "
              f"real splits by confidence {np.round(more['real_splits_by_confidence'], 2).tolist()}")
        print(f"  fewer: {fewer['samples']} samples, found over half {fewer['found_over_half']:.3f}, ranking {fewer['ranking']['value']:.3f} "
              f"({fewer['ranking']['low']:.3f}..{fewer['ranking']['high']:.3f}), average per tone {fewer['ranking_average_per_tone']['value']:.3f} "
              f"({fewer['ranking_average_per_tone']['low']:.3f}..{fewer['ranking_average_per_tone']['high']:.3f})")
        for name in QUANTITIES:
            part = model["clumps"][name]
            print(f"  {name:12s} n {part['clumps']:5d} rank {part['rank_correlation']['value']:+.2f} ({part['rank_correlation']['low']:+.2f}..{part['rank_correlation']['high']:+.2f}) "
                  f"per tone {part['rank_correlation_average_per_tone']:+.2f} beyond tone {part['rank_correlation_beyond_tone']:+.2f} | error vs no change "
                  f"{100 * part['error_versus_no_change']['value']:+.0f}% ({100 * part['error_versus_no_change']['low']:+.0f}..{100 * part['error_versus_no_change']['high']:+.0f}) "
                  f"| median size camera {part['camera_median_size']:.4f} model {part['model_median_size']:.4f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
