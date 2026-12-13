"""练习题长什么样，带练习题训练的模型把它答得怎样，团往哪边挪又说得怎样。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境；不需要 PyTorch）：
    python -m worldmodel.figures.practice DATA_DIR MODEL_DIR OUT_DIR
MODEL_DIR：带练习题训练的模型，里面有 worldmodel.model.check 写出的 PREDICTIONS.npz（含 sound）。
写出 OUT_DIR/fig_practice（PNG + PDF）和 OUT_DIR/PRACTICE_FIGURE.json（图上的数、挑了哪三条样本）。
    a–c  三条测试样本（低音、中间、高音各一条）里的一个团和它周围：底色是这一步旋钮在竖通道中面上的 |p|²
         （造样本时同一个声场公式算的，越深越大，每张各自从最小到最大），椭圆是这个团。
         黑箭头 = 练习题的标准答案（|p|² 朝哪边变大），橙箭头 = 模型答的，绿箭头 = 相机看到这个团这一步往哪边挪了。
         箭头只表示方向；三个箭头长短、粗细不同，只是为了重合时都看得见。
    d    每个音调：练习题的方向模型答对了几成（夹角余弦的平均，1 = 全对，0 = 瞎猜；测试样本里交给模型的团）
    e    每个音调：只是挪动的团，模型说的挪动方向对了几成（真实挪动超过 MOVED_UM 的团）
样本怎么挑：每段音调里，4 个团都在、没有分裂合并、4 个团都挪了超过 MOVED_UM 的测试样本，看它最大的那个团的两个数：
"模型答的方向和标准答案的夹角余弦"和"真实挪动方向和标准答案的夹角余弦"；取这两个数都最接近这一段中位数的那一条
（两个数各自离中位数多远，平方相加最小）。所以画出来的是这一段里最平常的一条，不是挑好看的。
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

from ..datagen import helmet
from ..datagen.practice import sound_at
from . import style

GREEN, ORANGE, GREY = "#009E73", "#E69F00", "#7A7A7A"
MOVED_UM = 1.0   # 和 worldmodel.model.check 相同
BANDS_MHZ = ((0.1, 0.3), (0.35, 0.95), (1.0, 2.75))
HALF_UM = 75.0   # 每张小图画团周围这么大的一块（半边长）
GRID = 121


def unit(v):
    return v / (np.hypot(v[..., 0], v[..., 1])[..., None] + 1e-30)


def main(data_dir, model_dir, out_dir):
    style.use_arial()
    data_dir, model_dir = Path(data_dir), Path(model_dir)
    data = dict(np.load(data_dir / "dataset.npz"))
    cfg = json.loads(next(iter(sorted(data_dir.glob("runs/run_*/RUN.json")))).read_text())["config"]
    discs = helmet.load_discs(Path(__file__).resolve().parents[2] / cfg["helmet"]["file"])
    pred = dict(np.load(model_dir / "PREDICTIONS.npz"))
    rows = pred["rows"]
    tone = data["tone_Hz"][rows] / 1e6
    there = data["before_mask"][rows]
    _, truth = sound_at(data["tone_Hz"][rows], data["strength"][rows], data["timing_rad"][rows], data["before"][rows][:, :, :2], cfg, discs)
    right = (unit(pred["sound"][..., :2]) * unit(truth)).sum(-1)   # 练习题方向的夹角余弦（测试样本 × 团）
    # 每个团真实的挪动（没有分裂合并的样本）
    quiet = ~(data["split"] | data["merge"] | data["merge_with_other"])[rows]
    child = data["after_from"][rows].argmax(axis=1)                # 每个之前的团主要去了之后的哪一个
    move = np.take_along_axis(data["after"][rows][:, :, :2], child[:, :, None], axis=1) - data["before"][rows][:, :, :2]
    far = np.hypot(move[..., 0], move[..., 1])

    follows = (unit(move) * unit(truth)).sum(-1)                   # 真实挪动方向和标准答案的夹角余弦（测试样本 × 团）

    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 2.3))
    views = fig.add_gridspec(1, 3, left=0.012, right=0.5, top=0.8, bottom=0.2, wspace=0.08)
    curves = fig.add_gridspec(1, 2, left=0.6, right=0.99, top=0.8, bottom=0.2, wspace=0.62)
    chosen = []
    for k, (low, high) in enumerate(BANDS_MHZ):
        fit = np.flatnonzero((tone > low - 0.01) & (tone < high + 0.01) & quiet & there.all(1) & (far > MOVED_UM).all(1))
        i = fit[np.argmin((right[fit, 0] - np.median(right[fit, 0])) ** 2 + (follows[fit, 0] - np.median(follows[fit, 0])) ** 2)]
        row, centre = rows[i], data["before"][rows[i], 0, :2]
        axis = np.linspace(-HALF_UM, HALF_UM, GRID)
        along, across = np.meshgrid(centre[0] + axis, centre[1] + axis)
        squared, _ = sound_at(data["tone_Hz"][[row]], data["strength"][[row]], data["timing_rad"][[row]],
                              np.stack([along.ravel(), across.ravel()], axis=-1)[None], cfg, discs)
        ax = fig.add_subplot(views[k])
        ax.imshow(squared.reshape(GRID, GRID), extent=(along.min(), along.max(), across.max(), across.min()), cmap="Greys", vmin=squared.min(),
                  vmax=squared.max() + 0.6 * np.ptp(squared), interpolation="bilinear")
        _, _, _, length, width, angle = data["before"][row, 0, :6]
        ax.add_patch(Ellipse(centre, length, width, angle=angle, facecolor="none", edgecolor="k", lw=0.6))
        for vector, colour, reach, thick in ((unit(truth[i, 0]), "k", 0.66, 1.7), (unit(move[i, 0]), GREEN, 0.54, 1.2),
                                             (unit(pred["sound"][i, 0, :2]), ORANGE, 0.42, 0.8)):
            ax.annotate("", xy=centre + reach * HALF_UM * vector, xytext=centre,
                        arrowprops=dict(arrowstyle="-|>", color=colour, lw=thick, mutation_scale=5 + 2 * thick, shrinkA=0, shrinkB=0))
        ax.plot([centre[0] + 0.5 * HALF_UM, centre[0] + 0.5 * HALF_UM + 20], [centre[1] + 0.86 * HALF_UM] * 2, color="k", lw=1.2, solid_capstyle="butt")
        ax.text(centre[0] + 0.5 * HALF_UM + 10, centre[1] + 0.82 * HALF_UM, "20 µm", ha="center", va="bottom", fontsize=6)
        ax.set_title(f"{tone[i]:.2f} MHz", pad=3)
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(True)
        style.letter(ax, "abc"[k], dx=0.09, dy=1.03)
        chosen.append(dict(band_MHz=[low, high], candidates=int(len(fit)), seed=int(data["seed"][row]), step=int(data["step"][row]), tone_MHz=float(tone[i]),
                           practice_cosine_this_clump=float(right[i, 0]), practice_cosine_band_median=float(np.median(right[fit, 0])),
                           move_along_slope_cosine_this_clump=float(follows[i, 0]), move_along_slope_cosine_band_median=float(np.median(follows[fit, 0])),
                           move_um=[float(v) for v in move[i, 0]]))
    fig.legend(handles=[Line2D([], [], color="k", label="where the sound grows (formula)"), Line2D([], [], color=ORANGE, label="model's practice answer"),
                        Line2D([], [], color=GREEN, label="where the clump moved (camera)")],
               loc="lower left", bbox_to_anchor=(0.012, 0.9), ncol=3, handlelength=1.3, columnspacing=1.0, borderaxespad=0.0)
    key = fig.add_axes([0.17, 0.1, 0.17, 0.028])
    key.imshow(np.linspace(0, 1, 64)[None], cmap="Greys", vmin=0, vmax=1.6, aspect="auto")
    key.set_xticks([])
    key.set_yticks([])
    for side in key.spines.values():
        side.set_visible(True)
    fig.text(0.165, 0.114, "sound pressure squared:  low", ha="right", va="center", fontsize=6)
    fig.text(0.345, 0.114, "high", ha="left", va="center", fontsize=6)
    # d、e：按音调
    tones = np.unique(tone)
    per_tone = dict(tone_MHz=[float(t) for t in tones], practice=[float(right[there & (tone == t)[:, None]].mean()) for t in tones])
    clear = far[pred["move_sample"], pred["move_parent"]] > MOVED_UM
    cosine = (unit(pred["move_model"]) * unit(pred["move_true"])).sum(-1)
    move_tone = tone[pred["move_sample"]]
    per_tone["move"] = [float(cosine[clear & (move_tone == t)].mean()) if (clear & (move_tone == t)).any() else None for t in tones]
    for k, (key, label) in enumerate((("practice", "Practice answer, direction right\n(mean cosine)"), ("move", "Clump move, direction right\n(mean cosine)"))):
        ax = fig.add_subplot(curves[k])
        ax.plot(tones, [np.nan if v is None else v for v in per_tone[key]], color=ORANGE, marker="o", ms=2.0)
        ax.axhline(0, color=GREY, lw=0.5)
        ax.set_ylim(-0.3, 1)
        ax.set_xlabel("Tone (MHz)")
        ax.set_ylabel(label)
        style.letter(ax, "de"[k], dx=-0.34, dy=1.03)
    style.save(fig, out_dir, "fig_practice")
    record = dict(model_dir=str(model_dir), samples=chosen, per_tone=per_tone,
                  practice_cosine_all=float(right[there].mean()), move_cosine_all=float(cosine[clear].mean()))
    (Path(out_dir) / "PRACTICE_FIGURE.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "per_tone"}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
