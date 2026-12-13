"""带"近邻的泡会不会混进来"出口的模型，和没有这个出口的"主要的团 + 近邻"模型，在同样的测试样本上对比。

用法（在本工程根目录，用仿真器的环境，见 README）：
    python -m worldmodel.figures.mix_in_model SITE_JSON DATA_DIR OUT_DIR BASE_DIR[,BASE_DIR…] NEW_DIR[,NEW_DIR…]
BASE_DIR：没有出口的模型；NEW_DIR：带出口的模型；一一对应（各是一次训练）。都要先跑过 model.check，NEW_DIR 还要跑过 model.neighbour_use。
写出 OUT_DIR/fig_mix_in_model（PNG + PDF）和 MIX_IN_MODEL.json（图上的数）。

带出口的模型有三种答法：
    自己判断    不告诉它真实情况，哪些近邻算混进来了按它自己的把握过半算（一个答案）
    按把握加权  "哪几个近邻混进来了"的每一种情况各答一份，每份的分量 = 这种情况的把握（各近邻的把握相乘）
    知道真相    告诉它哪些近邻真的混进来了（一个答案；只用来看"前提给对了以后答得怎样"）
面积差 = 答的面积和真实面积的对数之差的绝对值。按把握加权的答案有好几份，它的面积差按评概率预报的标准算法算（CRPS）：
    各份的面积差按分量平均，再减去各份答案两两之间的差按分量平均的一半；只有一份答案时就是普通的面积差。
题 = 一条测试样本（一个主要的团走一步）；讲面积的各项只用主要的团一步以后还是一个团的题。

图：
    a  一条真实的测试样本，这一步开始：主要的团（方框）、近邻（圆圈）和连线；粗圆圈 = 泡真的混进来了的近邻。
       例子取法：主要的团是画面里最大的，只有最近的近邻混进来、它原来隔 EXAMPLE_GAP_UM，主要的团变成一个团；按面积变大了多少排在正中间的一条
    b  同一条样本，这一步结束：绿 = 相机看到的由主要的团变来的团；橙色实线 = 带出口的模型在"最近的近邻混进来了"时的答案，
       橙色虚线 = "没有近邻混进来"时的答案（第一次训练）
    c  每个近邻"会混进来"：相机看到的占几成、模型说的把握的平均值，按近邻隔多远分六档（测试样本）
    d  同上，隔 TONE_GAP_UM 的近邻按三段音调分
    e  排得出来吗（排序的本事）。左：每个近邻会不会混进来（模型的把握、只按隔多远）；右：每道题会不会有近邻混进来
       （没有出口的模型按答的面积变大了多少、带出口的模型按把握、只按最近的近邻隔多远）
    f  面积比原来大了 GREW 以上的题占几成，按最近的近邻隔多远分六档：相机看到的、没有出口的模型、带出口的模型按把握加权
    g  面积差：有近邻混进来的题、其余的题；猜它不动、没有出口的模型、带出口的模型自己判断、按把握加权、知道真相
       左边另有一种：连线上传的话换成平均以后的把握（model.neighbour_use 的 blank_mix；4 个团都在的测试样本）
    h  把最近的近邻挪到几个距离（model.neighbour_use）：模型说它会混进来的把握；绿 = 相机看到的最近的近邻混进来的占几成（整批样本）
    i  把三个近邻换成别的样本里的：假设换来的最近的那个混进来了，模型答的面积是主要的团原来的几倍（中位数），
       按换来的近邻的面积是主要的团的几分之几分档（SIZE_EDGES）；绿 = 相机看到的（整批样本里只有一个近邻混进来、主要的团变成一个团的）
    j  别的有没有变差：挪动的方向（只是挪动的团里两个模型都配上了答案的）、裂开排得出来吗；没有出口的模型、带出口的模型自己判断
MIX_IN_MODEL.json 里另有图上没画的几个数：把握过半的近邻有多少、其中真混进来的有多少（over_half）；自己判断的面积差按
"这道题里有没有把握过半的近邻"分开（own_by_over_half）；近邻换掉以后把握变了多少、
跟着换来的近邻隔多远走还是跟着原来的走、换来的近邻隔不到 CLOSE_UM 的样本换之前换之后的把握（probe.swapped）；
连线上传的话换成平均以后：把握还排不排得出来、最近的近邻的把握按隔多远分六档、"假设它混进来了"时答的面积按它的大小分四档（probe.blank）。
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse

from . import style
from .batch import draw_window
from .main_clump import EXAMPLE_GAP_UM, GREW, GROWTH_GAP_EDGES_UM, MAIN_MARK, NEW_MARK, OLD_MARK, RULE_MARK, STILL_MARK, TRUE_MARK, ranked, ranking
from .mix_in import MIXED_NEAR_RING, NEAR_RING, TONE_EDGES_MHZ, labels, one_mixing
from .neighbour_use import CLOSE_UM, classes
from .performance import DASH, GREEN, GREY, ORANGE, pick
from .planner import BLUE, bar
from .runs import Run, walled_stem_um
from .slope import MOVED_UM, interval

TONE_GAP_UM = (20.0, 160.0)   # d 图：隔这么远的近邻（这几档里音调的影响最大）
SIZE_EDGES = (0.1, 0.3, 1.0)  # i 图：近邻的面积是主要的团的几分之几，分档的分界
WEIGHTED_MARK = dict(marker="D", mfc=ORANGE, mec=ORANGE)  # 带出口的模型，按把握加权
TOLD_MARK = dict(marker="s", mfc=ORANGE, mec=ORANGE)      # 带出口的模型，知道真相
BLANK_MARK = dict(marker="^", mfc="white", mec=ORANGE)    # 带出口的模型，连线上传的话换成平均
TONE_LABELS = ("0.1–0.55", "0.6–1.45", "1.5–2.75")


def chosen(sure, numbers):
    """把握最高的那个格子的 8 个数。"""
    return numbers[np.arange(len(sure)), sure.argmax(axis=1)]


def spread_miss(each, weight, truth):
    """好几份答案（份 × 题）各带分量时和真实值差多少（CRPS）：各份的差按分量平均 − 各份两两之间的差按分量平均的一半。"""
    between = (weight[:, None] * weight[None] * np.abs(each[:, None] - each[None])).sum(axis=(0, 1))
    return (weight * np.abs(each - truth)).sum(axis=0) - 0.5 * between


def ahead(score, other, flags, seed, rng):
    """按 score 排比按 other 排，排序的本事高多少，和它的 95 % 范围（两种排法用同样的重抽）。"""
    return interval(lambda times: ranking(np.repeat(score, times), np.repeat(flags, times)) - ranking(np.repeat(other, times), np.repeat(flags, times)), seed, rng)


def gather(data, base, new):
    """一对训练在测试样本上的答案，摆成一题一行。"""
    rows = new["rows"]
    node = data["before_mask"][rows][:, 1:]
    sure = new["mix_sure"] * node
    flags = new["if_flags"] > 0
    weight = np.prod(np.where(flags[:, None, :], sure[None], 1.0 - sure[None]), axis=2)  # 每一种"哪几个近邻混进来了"的把握（份 × 题）
    return dict(rows=rows, seed=data["seed"][rows], node=node, gap=data["before_gap_um"][rows][:, 1:], mixed=(new["mixed_true"] > 0) & node, sure=sure,
                tone_MHz=data["tone_Hz"][rows] / 1e6, one=data["after_mask"][rows].sum(axis=1) == 1, split=data["split"][rows],
                start=data["before"][rows, 0], true=data["after"][rows, 0], base=chosen(base["sure"], base["numbers"]),
                own=chosen(new["sure"], new["numbers"]), told=chosen(new["told_sure"], new["told_numbers"]),
                each=np.stack([chosen(s, v) for s, v in zip(new["if_sure"], new["if_numbers"])]), weight=weight,
                pieces=dict(base=base["sure"].sum(axis=1), own=new["sure"].sum(axis=1)))


def moved(pred):
    """只是挪动、真实挪动超过 MOVED_UM 的团：{第几条测试样本: 模型说的方向和真实方向的夹角余弦}。"""
    true, said = pred["move_true"], pred["move_model"]
    far = np.hypot(*true.T)
    cosine = (true * said).sum(axis=1) / (far * np.hypot(*said.T) + 1e-12)
    return dict(zip(pred["move_sample"][far > MOVED_UM].tolist(), cosine[far > MOVED_UM].tolist()))


def numbers(g, base, new, rng):
    """一对训练的各项数（见文件开头 c–g、j）。"""
    seed, node, gap, mixed, sure = g["seed"], g["node"], g["gap"], g["mixed"], g["sure"]
    seed_node = np.repeat(seed[:, None], node.shape[1], axis=1)
    band = np.repeat(np.digitize(g["tone_MHz"], TONE_EDGES_MHZ)[:, None], node.shape[1], axis=1)
    mean = lambda values, which, run: dict(interval(lambda times: float((values[which] * times).sum() / times.sum()), run[which], rng), count=int(which.sum()))
    edges = (-np.inf, *GROWTH_GAP_EDGES_UM, np.inf)
    spans = [dict(gap_from_um=None if k == 0 else a, gap_to_um=b if np.isfinite(b) else None) for k, (a, b) in enumerate(zip(edges[:-1], edges[1:]))]
    out = dict(questions=int(len(seed)), neighbours=int(node.sum()), mixed_neighbours=int(mixed.sum()))
    # 每个近邻
    out["neighbour_by_gap"] = [dict(span, true=mean(mixed.astype(float), here, seed_node), model=mean(sure, here, seed_node))
                               for span, (a, b) in zip(spans, zip(edges[:-1], edges[1:])) for here in [node & (gap >= a) & (gap < b)]]
    middle = node & (gap >= TONE_GAP_UM[0]) & (gap < TONE_GAP_UM[1])
    out["neighbour_by_tone"] = [dict(true=mean(mixed.astype(float), middle & (band == t), seed_node), model=mean(sure, middle & (band == t), seed_node))
                                for t in range(len(TONE_EDGES_MHZ) + 1)]
    out["neighbour_foreseen"] = dict(model=ranked(sure[node], mixed[node], seed_node[node], rng), gap_alone=ranked(-gap[node], mixed[node], seed_node[node], rng),
                                     model_minus_gap_alone=ahead(sure[node], -gap[node], mixed[node], seed_node[node], rng))
    over = (sure > 0.5) & node  # "自己判断"时算作混进来了的近邻
    out["over_half"] = dict(neighbours=int(over.sum()), mixed=int((over & mixed).sum()), questions=int(over.any(axis=1).sum()))
    # 每道题（只用主要的团还是一个团的题；团丢了的题真实面积是 0，不能取对数）
    one = g["one"]
    run, joined, near_gap, weight = seed[one], mixed.any(axis=1)[one], gap[one, 0], g["weight"][:, one]
    area = lambda answer: np.log(answer[..., 2][..., one])
    start, truth = area(g["start"]), area(g["true"])
    grown = dict(true=truth - start, base=area(g["base"]) - start, own=area(g["own"]) - start)
    any_sure = (1.0 - np.prod(1.0 - sure, axis=1))[one]
    out["question_foreseen"] = dict(questions=int(one.sum()), joined=int(joined.sum()), base=ranked(grown["base"], joined, run, rng),
                                    model=ranked(any_sure, joined, run, rng), gap_alone=ranked(-near_gap, joined, run, rng),
                                    model_minus_gap_alone=ahead(any_sure, -near_gap, joined, run, rng))
    grew = {name: (value > np.log(1.0 + GREW)).astype(float) for name, value in grown.items()}
    grew["weighted"] = (weight * (area(g["each"]) - start > np.log(1.0 + GREW))).sum(axis=0)
    out["grew_by_gap"] = [dict(span, **{name: mean(value, here, run) for name, value in grew.items()})
                          for span, (a, b) in zip(spans, zip(edges[:-1], edges[1:])) for here in [(near_gap >= a) & (near_gap < b)]]
    miss = dict(still=np.abs(start - truth), base=np.abs(area(g["base"]) - truth), own=np.abs(area(g["own"]) - truth), told=np.abs(area(g["told"]) - truth),
                weighted=spread_miss(area(g["each"]), weight, truth))
    out["area_error"] = {}
    for kind, which in (("joined", joined), ("rest", ~joined), ("all", np.ones(len(run), bool))):
        out["area_error"][kind] = {name: mean(value, which, run) for name, value in miss.items()}
        out["area_error"][kind].update({f"{name}_minus_base": mean(miss[name] - miss["base"], which, run) for name in ("own", "told", "weighted")},
                                       base_minus_still=mean(miss["base"] - miss["still"], which, run))
    # 自己判断的面积差，按"这道题里有没有把握过半的近邻"分开（看误报、漏报各占多少）
    alarm = over.any(axis=1)[one]
    out["own_by_over_half"] = {f"{kind}_{name}": dict(questions=int(which.sum()), own=float(miss["own"][which].mean()), base=float(miss["base"][which].mean()))
                               for kind, part in (("joined", joined), ("rest", ~joined)) for name, which in (("over_half", part & alarm), ("none_over_half", part & ~alarm))}
    # 别的有没有变差
    way = dict(base=moved(base), own=moved(new))
    both = np.array(sorted(set(way["base"]) & set(way["own"])))
    cosine = {name: np.array([values[k] for k in both.tolist()]) for name, values in way.items()}
    everything = np.ones(len(both), bool)
    out["direction"] = dict(clumps=int(len(both)), base=mean(cosine["base"], everything, seed[both]), own=mean(cosine["own"], everything, seed[both]),
                            own_minus_base=mean(cosine["own"] - cosine["base"], everything, seed[both]))
    out["splitting_foreseen"] = dict(examples=int(len(seed)), split=int(g["split"].sum()),
                                     **{name: ranked(g["pieces"][name], g["split"], seed, rng) for name in ("base", "own")},
                                     own_minus_base=ahead(g["pieces"]["own"], g["pieces"]["base"], g["split"], seed, rng))
    return out


def probed(data, mixed, probe, rng):
    """换近邻、挪近邻、连线上的话换成平均以后带出口的模型怎么答（见文件开头 e、h、i）；mixed：labels(data)。"""
    row = probe["row"]
    seed, start = data["seed"][row], data["before"][row, 0, 2]
    mean = lambda values, which: dict(interval(lambda times: float((values[which] * times).sum() / times.sum()), seed[which], rng), count=int(which.sum()))
    middle = lambda values, which, run: dict(interval(lambda times: float(np.median(np.repeat(values[which], times))), run[which], rng), count=int(which.sum()))
    ok = probe["swapped_ok"]
    size = np.digitize(probe["swapped_near"][:, 0] / start, SIZE_EDGES)
    # 换来的最近的近邻：模型给它的把握跟着它隔多远走，还是跟着原来那个近邻隔多远走（排名的相关）
    order = lambda values: np.argsort(np.argsort(values, kind="stable"), kind="stable")
    before, after = probe["real_mix"][ok, 0], probe["swapped_mix"][ok, 0]
    old_gap, new_gap = probe["real_near"][ok, 1], probe["swapped_near"][ok, 1]
    close = new_gap < CLOSE_UM
    # 连线上传的话换成平均
    truth, seeds = mixed[row][:, 1:].ravel(), np.repeat(seed, mixed.shape[1] - 1)
    gap_class, size_real = np.digitize(probe["real_near"][:, 1], GROWTH_GAP_EDGES_UM), np.digitize(probe["real_near"][:, 0] / start, SIZE_EDGES)
    everything = np.ones(len(row), bool)
    blank = dict(neighbours=int(len(truth)), mixed=int(truth.sum()), real=ranked(probe["real_mix"].ravel(), truth, seeds, rng),
                 blank=ranked(probe["blank_mix"].ravel(), truth, seeds, rng), blank_minus_real=ahead(probe["blank_mix"].ravel(), probe["real_mix"].ravel(), truth, seeds, rng),
                 nearest_by_gap=[dict(real=mean(probe["real_mix"][:, 0], gap_class == k), blank=mean(probe["blank_mix"][:, 0], gap_class == k)) for k in range(len(GROWTH_GAP_EDGES_UM) + 1)],
                 if_mixed_by_size=[dict(real=middle(probe["real_if"][:, 2] / start, everything & (size_real == k), seed),
                                        blank=middle(probe["blank_if"][:, 2] / start, everything & (size_real == k), seed)) for k in range(len(SIZE_EDGES) + 1)])
    return dict(examples=int(len(row)), blank=blank, placed=[dict(gap_um=float(gap), **mean(sure, fine)) for gap, sure, fine in zip(probe["placed_gaps_um"], probe["placed_mix"], probe["placed_ok"])],
                swapped=dict(examples=int(ok.sum()), confidence_change=float(np.median(np.abs(after - before))), confidence_change_mean=float(np.abs(after - before).mean()),
                             follows_new_gap=float(np.corrcoef(order(after), order(-new_gap))[0, 1]), follows_old_gap=float(np.corrcoef(order(after), order(-old_gap))[0, 1]),
                             close=dict(within_um=CLOSE_UM, examples=int(close.sum()), before=float(before[close].mean()), after=float(after[close].mean())),
                             if_mixed_by_size=[middle(probe["swapped_if"][:, 2] / start, ok & (size == k), seed) for k in range(len(SIZE_EDGES) + 1)]))


def main(site_json, data_dir, out_dir, base_dirs, new_dirs):
    style.use_arial()
    data_dir = Path(data_dir)
    site = json.loads(Path(site_json).read_text())
    base_dirs, new_dirs = base_dirs.split(","), new_dirs.split(",")
    data = dict(np.load(data_dir / "dataset_main_clump.npz"))
    rng = np.random.default_rng(0)
    gathered, record = [], dict(grew=GREW, tone_gap_um=list(TONE_GAP_UM), size_edges=list(SIZE_EDGES), trainings=[])
    mixed = labels(data)
    for a, b in zip(base_dirs, new_dirs):
        base, new = dict(np.load(Path(a) / "PREDICTIONS.npz")), dict(np.load(Path(b) / "PREDICTIONS.npz"))
        assert np.array_equal(base["rows"], new["rows"])
        gathered.append(gather(data, base, new))
        record["trainings"].append(dict(base_dir=a, new_dir=b, **numbers(gathered[-1], base, new, rng),
                                        probe=probed(data, mixed, dict(np.load(Path(b) / "NEIGHBOUR_USE.npz")), rng)))
    # 相机看到的，整批样本：最近的近邻混进来的占几成（h）；只有一个近邻混进来时面积是原来的几倍（i）
    share = lambda which: dict(interval(lambda times: float((mixed[which, 1] * times).sum() / times.sum()), data["seed"][which], rng), count=int(which.sum()))
    edges = (-np.inf, *GROWTH_GAP_EDGES_UM, np.inf)
    rows, main_area, near_area, after_area = one_mixing(data, mixed)
    size = np.digitize(near_area / main_area, SIZE_EDGES)
    record["camera"] = dict(
        nearest_by_gap=[share(data["before_mask"][:, 1] & (data["before_gap_um"][:, 1] >= a) & (data["before_gap_um"][:, 1] < b)) for a, b in zip(edges[:-1], edges[1:])],
        growth_by_size=[dict(interval(lambda times: float(np.median(np.repeat((after_area / main_area)[size == k], times))), data["seed"][rows][size == k], rng),
                             count=int((size == k).sum())) for k in range(len(SIZE_EDGES) + 1)])
    count = len(gathered)
    spread = lambda k: (k - (count - 1) / 2) * 0.1
    bins = len(GROWTH_GAP_EDGES_UM) + 1

    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 7.6))
    views = fig.add_gridspec(1, 2, left=0.02, right=0.4, top=0.9, bottom=0.715, wspace=0.06)
    top = fig.add_gridspec(1, 2, left=0.5, right=0.985, top=0.895, bottom=0.735, wspace=0.42)
    mid = fig.add_gridspec(1, 3, left=0.09, right=0.985, top=0.595, bottom=0.42, wspace=0.5)
    low = fig.add_gridspec(1, 3, left=0.09, right=0.985, top=0.27, bottom=0.075, wspace=0.5)

    # a、b：一条真实的测试样本（第一对训练）
    g = gathered[0]
    fit = np.flatnonzero(g["one"] & (data["clump"][g["rows"]] == 0) & g["mixed"][:, 0] & (g["mixed"].sum(axis=1) == 1) & ~data["merge_with_other"][g["rows"]]
                         & (g["gap"][:, 0] > EXAMPLE_GAP_UM[0]) & (g["gap"][:, 0] < EXAMPLE_GAP_UM[1]))
    k = int(fit[pick(np.log(g["true"][fit, 2] / g["start"][fit, 2]), 50)])
    n = int(g["rows"][k])
    run = Run(data_dir / "runs" / f"run_{data['seed'][n]:06d}")
    stem, step = walled_stem_um(site, run.cfg), int(data["step"][n])
    given, place = np.flatnonzero(data["before_mask"][n]), data["before"][n, :, :2]
    if_not, if_mixed = g["each"][0, k], g["each"][1, k]  # 假设的顺序见 model.check：第 0 种 = 都没混进来，第 1 种 = 只有最近的混进来
    points = np.array([place[0], place[1], g["true"][k, :2], if_not[:2], if_mixed[:2]])
    centre = (points.min(axis=0) + points.max(axis=0)) / 2
    half = np.ptp(points, axis=0).max() / 2 + 0.75 * max(g["true"][k, 3], if_mixed[3], data["before"][n, 1, 3]) + 12.0
    ax = fig.add_subplot(views[0])
    draw_window(ax, run, step * run.frames_per_step, stem, {int(data["before_id"][n, c]): BLUE for c in given}, centre, half, note="start of step")
    for c in given[1:]:
        ax.plot(*place[[0, c]].T, color=BLUE, lw=0.6, ls=DASH, zorder=3)
        ax.plot(*place[c], **(MIXED_NEAR_RING if g["mixed"][k, c - 1] else NEAR_RING), zorder=4)
    ax.plot(*place[0], **MAIN_MARK, zorder=5)
    style.letter(ax, "a", dx=0.02, dy=1.02)
    ax = fig.add_subplot(views[1])
    draw_window(ax, run, (step + 1) * run.frames_per_step, stem, {int(data["after_id"][n, 0]): GREEN}, centre, half, note="end of step")
    for answer, dashes in ((if_not, DASH), (if_mixed, "-")):
        ax.add_patch(Ellipse(answer[:2], answer[3], answer[4], angle=answer[5], fill=False, edgecolor=ORANGE, lw=1.1, ls=dashes))
    style.letter(ax, "b", dx=0.02, dy=1.02)
    record["example"] = dict(seed=int(data["seed"][n]), step=step, tone_MHz=float(g["tone_MHz"][k]), gap_um=float(g["gap"][k, 0]), candidates=int(len(fit)),
                             confidence=[float(part["sure"][k, 0]) for part in gathered],
                             area_um2=dict(start=float(g["start"][k, 2]), neighbour=float(data["before"][n, 1, 2]), true=float(g["true"][k, 2]),
                                           if_not_mixed=[float(part["each"][0, k, 2]) for part in gathered], if_mixed=[float(part["each"][1, k, 2]) for part in gathered]))

    # c：每个近邻会不会混进来，按隔多远
    ax = fig.add_subplot(top[0])
    first = record["trainings"][0]["neighbour_by_gap"]
    ax.plot(range(bins), [each["true"]["value"] for each in first], color=GREEN, lw=1.0, zorder=2)
    for x, each in enumerate(first):
        bar(ax, x, each["true"], TRUE_MARK, size=3.4)
    for m, part in enumerate(record["trainings"]):
        for x, each in enumerate(part["neighbour_by_gap"]):
            bar(ax, x + 0.22 + spread(m), each["model"], NEW_MARK, size=2.8)
    ax.set_xlim(-0.6, bins - 0.2)
    ax.set_xticks(range(bins))
    ax.set_xticklabels(classes(GROWTH_GAP_EDGES_UM), fontsize=6, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_ylim(0, None)
    ax.set_xlabel("Gap to the main clump (µm)")
    ax.set_ylabel("Share of neighbours\nwhose bubbles mix in")
    style.letter(ax, "c", dx=-0.34)

    # d：隔 TONE_GAP_UM 的近邻，按音调
    ax = fig.add_subplot(top[1])
    first = record["trainings"][0]["neighbour_by_tone"]
    ax.plot(range(len(first)), [each["true"]["value"] for each in first], color=GREEN, lw=1.0, zorder=2)
    for x, each in enumerate(first):
        bar(ax, x, each["true"], TRUE_MARK, size=3.4)
    for m, part in enumerate(record["trainings"]):
        for x, each in enumerate(part["neighbour_by_tone"]):
            bar(ax, x + 0.22 + spread(m), each["model"], NEW_MARK, size=2.8)
    ax.set_xlim(-0.5, len(first) - 0.3)
    ax.set_xticks(range(len(first)))
    ax.set_xticklabels(TONE_LABELS, fontsize=6)
    ax.set_ylim(0, None)
    ax.set_xlabel(f"Tone (MHz), gap {TONE_GAP_UM[0]:g}–{TONE_GAP_UM[1]:g} µm")
    ax.set_ylabel("Share of neighbours\nwhose bubbles mix in")
    style.letter(ax, "d", dx=-0.34)

    # e：排得出来吗
    ax = fig.add_subplot(mid[0])
    bar(ax, 0.3, record["trainings"][0]["neighbour_foreseen"]["gap_alone"], RULE_MARK)
    bar(ax, 1.3, record["trainings"][0]["question_foreseen"]["gap_alone"], RULE_MARK)
    for m, part in enumerate(record["trainings"]):
        bar(ax, 0 + spread(m), part["neighbour_foreseen"]["model"], NEW_MARK)
        bar(ax, -0.3 + spread(m), part["probe"]["blank"]["blank"], BLANK_MARK)
        bar(ax, 1 - 0.3 + spread(m), part["question_foreseen"]["base"], OLD_MARK)
        bar(ax, 1 + spread(m), part["question_foreseen"]["model"], NEW_MARK)
    ax.axhline(0.5, color=GREY, lw=0.8, ls=DASH)
    ax.set_ylim(0.3, 1.0)
    ax.set_xlim(-0.6, 1.6)
    ax.set_xticks([0.0, 1.0])
    ax.set_xticklabels(["a neighbour\nmixes in", "a main clump takes\nin a neighbour"])
    ax.set_ylabel("Ranking score")
    style.letter(ax, "e", dx=-0.3)

    # f：面积变大了的题占几成
    ax = fig.add_subplot(mid[1])
    first = record["trainings"][0]["grew_by_gap"]
    ax.plot(range(bins), [each["true"]["value"] for each in first], color=GREEN, lw=1.0, zorder=2)
    for x, each in enumerate(first):
        bar(ax, x, each["true"], TRUE_MARK, size=3.4)
    for m, part in enumerate(record["trainings"]):
        for x, each in enumerate(part["grew_by_gap"]):
            bar(ax, x - 0.24 + spread(m) * 0.6, each["base"], OLD_MARK, size=2.6)
            bar(ax, x + 0.24 + spread(m) * 0.6, each["weighted"], WEIGHTED_MARK, size=2.6)
    ax.set_xlim(-0.6, bins - 0.4)
    ax.set_xticks(range(bins))
    ax.set_xticklabels(classes(GROWTH_GAP_EDGES_UM), fontsize=6, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_ylim(0, None)
    ax.set_xlabel("Gap to the nearest neighbour (µm)")
    ax.set_ylabel(f"Share with area grown > {GREW:.0%}".replace("%", " %"))
    style.letter(ax, "f", dx=-0.3)

    # g：面积差
    ax = fig.add_subplot(mid[2])
    for x, kind in enumerate(("joined", "rest")):
        bar(ax, x - 0.36, record["trainings"][0]["area_error"][kind]["still"], STILL_MARK, size=3.4)
        for m, part in enumerate(record["trainings"]):
            for offset, name, mark in ((-0.18, "base", OLD_MARK), (0.0, "own", NEW_MARK), (0.18, "weighted", WEIGHTED_MARK), (0.36, "told", TOLD_MARK)):
                bar(ax, x + offset + spread(m) * 0.5, part["area_error"][kind][name], mark, size=2.8)
    ax.set_ylim(0, None)
    ax.set_xlim(-0.6, 1.6)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["took in\na neighbour", "did not"])
    ax.set_ylabel("Area error (|ln ratio|)")
    style.letter(ax, "g", dx=-0.3)

    # h：最近的近邻挪到几个距离，模型说的把握
    ax = fig.add_subplot(low[0])
    ax.plot(range(bins), [each["value"] for each in record["camera"]["nearest_by_gap"]], color=GREEN, lw=1.0, zorder=2)
    for x, each in enumerate(record["camera"]["nearest_by_gap"]):
        bar(ax, x, each, TRUE_MARK, size=3.4)
    for m, part in enumerate(record["trainings"]):
        for x, each in enumerate(part["probe"]["placed"]):
            bar(ax, x + 0.22 + spread(m), each, NEW_MARK, size=2.8)
    ax.set_xlim(-0.6, bins - 0.2)
    ax.set_xticks(range(bins))
    ax.set_xticklabels([f"{each['gap_um']:g}" for each in record["trainings"][0]["probe"]["placed"]])
    ax.set_ylim(0, None)
    ax.set_xlabel("Nearest neighbour placed at this gap (µm)")
    ax.set_ylabel("Share / confidence that\nits bubbles mix in")
    style.letter(ax, "h", dx=-0.3)

    # i：换来的近邻有多大，"它混进来了"时答的面积
    ax = fig.add_subplot(low[1])
    sizes = len(SIZE_EDGES) + 1
    ax.plot(range(sizes), [each["value"] for each in record["camera"]["growth_by_size"]], color=GREEN, lw=1.0, zorder=2)
    for x, each in enumerate(record["camera"]["growth_by_size"]):
        bar(ax, x, each, TRUE_MARK, size=3.4)
    for m, part in enumerate(record["trainings"]):
        for x, each in enumerate(part["probe"]["swapped"]["if_mixed_by_size"]):
            bar(ax, x + 0.22 + spread(m), each, TOLD_MARK, size=2.8)
    ax.axhline(1.0, color=GREY, lw=0.8, ls=DASH)
    ax.set_xlim(-0.5, sizes - 0.3)
    ax.set_xticks(range(sizes))
    ax.set_xticklabels(classes(SIZE_EDGES))
    ax.set_xlabel("Neighbour's area ÷ main clump's area")
    ax.set_ylabel("Area after ÷ main clump's\narea, if it mixes in")
    style.letter(ax, "i", dx=-0.3)

    # j：别的有没有变差
    ax = fig.add_subplot(low[2])
    for m, part in enumerate(record["trainings"]):
        for x, key in enumerate(("direction", "splitting_foreseen")):
            bar(ax, x - 0.15 + spread(m), part[key]["base"], OLD_MARK)
            bar(ax, x + 0.15 + spread(m), part[key]["own"], NEW_MARK)
    ax.set_ylim(0, 1.0)
    ax.set_xlim(-0.6, 1.6)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["direction\nof moves", "ranking\nof splits"])
    ax.set_ylabel("Score")
    style.letter(ax, "j", dx=-0.3)

    fig.legend(handles=[Line2D([], [], **MAIN_MARK, label="main clump"), Line2D([], [], **NEAR_RING, label="neighbour"),
                        Line2D([], [], **MIXED_NEAR_RING, label="neighbour whose bubbles mix in"),
                        Line2D([], [], color=ORANGE, lw=1.1, label="answer if the nearest neighbour mixes in"),
                        Line2D([], [], color=ORANGE, lw=1.1, ls=DASH, label="answer if no neighbour mixes in"),
                        Line2D([], [], color=GREEN, lw=1.0, ms=3.6, **TRUE_MARK, label="camera"),
                        Line2D([], [], ls="none", ms=3.6, **STILL_MARK, label="\"no change\" guess"),
                        Line2D([], [], ls="none", ms=3.6, **RULE_MARK, label="gap alone"),
                        Line2D([], [], ls="none", ms=3.6, **OLD_MARK, label="model without the outlet"),
                        Line2D([], [], ls="none", ms=3.6, **NEW_MARK, label="model with the outlet, own judgement"),
                        Line2D([], [], ls="none", ms=3.6, **WEIGHTED_MARK, label="with the outlet, weighted by confidence"),
                        Line2D([], [], ls="none", ms=3.6, **TOLD_MARK, label="with the outlet, told which neighbours mix in"),
                        Line2D([], [], ls="none", ms=5.0, mew=0.7, **BLANK_MARK, label="with the outlet, link messages blanked")],
               loc="upper center", bbox_to_anchor=(0.5, 0.998), ncol=4, handlelength=2.0, columnspacing=1.2, markerscale=0.6)
    style.save(fig, out_dir, "fig_mix_in_model")
    plt.close(fig)
    Path(out_dir, "MIX_IN_MODEL.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
