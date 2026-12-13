"""泡泡团往哪边挪，和它所在位置的声压有什么关系；模型说的方向又对了几成。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境；不需要 PyTorch）：
    python -m worldmodel.figures.slope DATA_DIR MODEL_DIR OUT_DIR
按造样本时同一个声场公式（16 片圆片各自的声压，乘上旋钮的强弱和先后再相加），算每条样本里交给模型的每个团
中心处（通道中面上）的声压 p，和 |p|² 的斜率：|p|² 朝哪边增大、增大得多快（沿、横两个分量）。
只看只是挪动的团（这条样本没有分裂合并）。写出 OUT_DIR/fig_slope（PNG + PDF）和 OUT_DIR/SLOPE.json（图上的数）。
    a  每个音调：挪动方向和斜率方向的夹角余弦的平均（+1 = 都朝声压大的地方去，−1 = 都朝声压小的地方去，0 = 没关系）
    b  挪了多远，对斜率有多大（三段音调各一种颜色，线是分箱的中位数）
    c  测试运行上方向对了几成（夹角余弦的平均，1 = 全对，0 = 瞎猜）：模型说的方向，对"按斜率定方向"
    d  测试运行上挪动被说中了几成（1 − 说错的平方和 ÷ 挪动的平方和）：模型，对"按斜率定"
"按斜率定"是一条最简单的规则：挪动 = 一个数 × 斜率，这个数每个音调一个（带正负号），只用训练运行定出来。
它只用来说明"知道了所在位置的声压斜率，方向就基本定了"，不是模型的一部分。
c、d 用的是同一批团：MODEL_DIR/PREDICTIONS.npz 里只是挪动、模型也配上了答案的那些；方向只看真实挪动超过 MOVED_UM 的。
误差线：把测试运行整条有放回重抽 BOOTSTRAPS 次得到的 2.5 %–97.5 % 范围。
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..datagen import helmet
from ..datagen.practice import slope_at
from . import style
from .batch import binned, clump_moves
from .compare import BOOTSTRAPS

GREEN, ORANGE, GREY, BLUE, RED, PURPLE = "#009E73", "#E69F00", "#7A7A7A", "#0072B2", "#D55E00", "#CC79A7"
MOVED_UM = 1.0  # 真实挪动超过这么多的团才谈方向（和 worldmodel.model.check 相同）
BANDS_MHZ = ((0.1, 0.3, BLUE), (0.35, 0.95, PURPLE), (1.0, 2.75, RED))


def cosine(a, b):
    return (a * b).sum(axis=1) / (np.hypot(*a.T) * np.hypot(*b.T) + 1e-30)


def interval(statistic, seed, rng):
    """statistic(每个团用几次) 的值，和把运行整条重抽得到的 95 % 范围；seed：每个团属于哪条运行。"""
    runs, run_of = np.unique(seed, return_inverse=True)
    draws = [statistic(np.bincount(rng.integers(len(runs), size=len(runs)), minlength=len(runs))[run_of]) for _ in range(BOOTSTRAPS)]
    return dict(value=float(statistic(np.ones(len(seed), int))), low=float(np.percentile(draws, 2.5)), high=float(np.percentile(draws, 97.5)))


def main(data_dir, model_dir, out_dir):
    style.use_arial()
    data_dir, model_dir = Path(data_dir), Path(model_dir)
    data = dict(np.load(data_dir / "dataset.npz"))
    cfg = json.loads(next(iter(sorted(data_dir.glob("runs/run_*/RUN.json")))).read_text())["config"]
    pred = dict(np.load(model_dir / "PREDICTIONS.npz"))
    split = json.loads((model_dir / "TRAINING.json").read_text())["config"]["data"]
    slope = slope_at(data["tone_Hz"], data["strength"], data["timing_rad"], data["before"][:, :, :2], cfg,
                     helmet.load_discs(Path(__file__).resolve().parents[2] / cfg["helmet"]["file"]))
    tones = np.unique(data["tone_Hz"])
    rng = np.random.default_rng(0)

    # 整批里只是挪动的团
    quiet = ~(data["split"] | data["merge"] | data["merge_with_other"])
    _, sample, which = clump_moves(data)
    after = np.argmax(data["after_from"][sample, :, which], axis=1)
    move = data["after"][sample, after, :2] - data["before"][sample, which, :2]
    at = slope[sample, which]
    far, steep, tone = np.hypot(*move.T), np.hypot(*at.T), data["tone_Hz"][sample]
    agree = cosine(move, at)
    clear = far > MOVED_UM
    remainder = data["seed"][sample] % split["seed_modulus"]
    train = (remainder != split["validation_remainder"]) & (remainder != split["test_remainder"])
    # 每个音调一个数（训练运行上最小二乘）：挪动 = scale × 斜率
    scale = np.array([np.sum(move[train & (tone == f)] * at[train & (tone == f)]) / np.sum(at[train & (tone == f)] ** 2) for f in tones])

    # 测试运行上、模型也答了的那些只是挪动的团
    rows = pred["rows"][pred["move_sample"]]
    assert quiet[rows].all()
    true, said = pred["move_true"], pred["move_model"]
    ruled = scale[np.searchsorted(tones, data["tone_Hz"][rows])][:, None] * slope[rows, pred["move_parent"]]
    seed = data["seed"][rows]
    moved = np.hypot(*true.T) > MOVED_UM
    result = {}
    for name, guess in (("model", said), ("slope_rule", ruled)):
        direction, miss, size = cosine(guess, true), ((guess - true) ** 2).sum(axis=1), (true ** 2).sum(axis=1)
        result[name] = dict(direction_cosine=interval(lambda w: np.average(direction[moved], weights=w[moved]), seed, rng),
                            explained_share=interval(lambda w: 1.0 - np.sum(w * miss) / np.sum(w * size), seed, rng))

    fig, axes = plt.subplots(1, 4, figsize=(style.PAGE_WIDTH_IN, 1.95), gridspec_kw=dict(width_ratios=[1.25, 1.25, 0.7, 0.7]))
    fig.subplots_adjust(left=0.085, right=0.99, top=0.92, bottom=0.2, wspace=0.55)
    # a：每个音调的夹角余弦平均
    ax = axes[0]
    per_tone = np.array([agree[clear & (tone == f)].mean() for f in tones])
    ax.axhline(0, color=GREY, lw=0.5)
    ax.plot(tones / 1e6, per_tone, color=GREEN, marker="o", ms=2.0)
    ax.set_ylim(-1, 1)
    ax.set_xlabel("Tone (MHz)")
    ax.set_ylabel("Move vs slope of |p|²\n(mean cosine)")
    # b：挪了多远，对斜率有多大
    ax = axes[1]
    edges = np.logspace(np.log10(np.percentile(steep, 1)), np.log10(np.percentile(steep, 99)), 13)
    for low, high, colour in BANDS_MHZ:
        inside = (tone >= low * 1e6 - 1) & (tone <= high * 1e6 + 1)
        ax.scatter(steep[inside], far[inside], s=1.5, color=colour, alpha=0.12, lw=0, rasterized=True)
        centre, median, _, _ = binned(steep[inside], far[inside], edges)
        ax.plot(np.sqrt(edges[:-1] * edges[1:]), median, color=colour, label=f"{low:g}–{high:g} MHz")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(0.05, 300)
    ax.set_xlabel("Slope of |p|² at the clump (Pa² m$^{-1}$)")
    ax.set_ylabel("Move in one step (µm)")
    ax.legend(loc="upper left", handlelength=1.0, borderaxespad=0.1, labelspacing=0.25)
    # c、d：测试运行上，模型对"按斜率定"
    for ax, key, label in ((axes[2], "direction_cosine", "Direction right\n(mean cosine)"), (axes[3], "explained_share", "Share of the move\nexplained")):
        for x, (name, colour) in enumerate((("model", ORANGE), ("slope_rule", GREEN))):
            part = result[name][key]
            ax.bar(x, part["value"], width=0.6, color=colour, lw=0)
            ax.errorbar(x, part["value"], yerr=[[part["value"] - part["low"]], [part["high"] - part["value"]]], fmt="none", ecolor="k", elinewidth=0.5)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks(range(2), ["model", "slope\nrule"])
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(min(-0.05, ax.get_ylim()[0]), 1)
        ax.set_ylabel(label)
    for ax, tag in zip(axes, "abcd"):
        style.letter(ax, tag, dx=-0.22, dy=1.03)
    style.save(fig, out_dir, "fig_slope")
    plt.close(fig)
    record = dict(
        clumps=int(len(sample)), clumps_moved=int(clear.sum()), moved_um=MOVED_UM, tones_MHz=(tones / 1e6).round(3).tolist(),
        mean_cosine_by_tone=per_tone.round(3).tolist(), scale_um_per_Pa2_m_by_tone=(scale * 1.0).tolist(),
        mean_cosine_by_band={f"{low:g}-{high:g}": round(float(agree[clear & (tone >= low * 1e6 - 1) & (tone <= high * 1e6 + 1)].mean()), 3)
                             for low, high, _ in BANDS_MHZ},
        test=dict(clumps=int(len(rows)), clumps_moved=int(moved.sum()), runs=int(len(np.unique(seed))), **result))
    (Path(out_dir) / "SLOPE.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k not in ("tones_MHz", "mean_cosine_by_tone", "scale_um_per_Pa2_m_by_tone")}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
