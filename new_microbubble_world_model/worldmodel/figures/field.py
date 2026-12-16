"""“声场由公式算好交给模型”这一轮的两张图（汇报用，图上的字是英文；泡泡团写 cluster，音调写 frequency）。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境；不需要 PyTorch）：
    python -m worldmodel.figures.field layer SITE_JSON CHECK_DIR FIG_DIR
        CHECK_DIR 里是 worldmodel.model.field_check 写的 FIELD_CHECKS.json、FIELD_CHECKS.npz。
        写出 FIG_DIR/fig_field_layer（PNG + PDF）和 FIG_DIR/FIELD_LAYER.json（图上的数）：
        a  一个例子（声阱压了几步的团）周围的相对声压（声场公式层 8 个数里的第 1 个；0 = 正好在声压为零的地方），
           黑椭圆 = 这个团（长、宽、朝向照跟踪程序量的），黑线 = 公式层算出的这个位置最“松”的方向，细线 = 通道侧壁
        b  公式层和出练习题的公式（仿真器的算法）差多少：每个位置一个数（差 ÷ 最大的值），画成分布；虚线 = 过关线
        c  差分步长减半以后三个二阶导数差多少，同样的画法
        d  团的长轴顺着“松”的方向有几成（1 = 完全顺着，−1 = 正好垂直）：声阱压了 5 步以上、已经变扁的团
    python -m worldmodel.figures.field models FIG_DIR NOW_DIR A_DIR B_DIR
        三个模型在同一批测试运行上的检验结果并排：NOW_DIR = 现在的模型，A_DIR、B_DIR = 这一轮训练的两个。每个文件夹都要先跑过
        model.check（CHECK.json）和 model.check_by_tag（CHECK_BY_TAG.json、CHECK_BY_TAG.npz），并有 TRAINING.json。
        写出 FIG_DIR/fig_field_models（PNG + PDF）和 FIG_DIR/FIELD_MODELS.json（图上的数、两条过关线过没过、留下哪个）。
        画法同 fig_pretrain_check（点 = 整批测试样本的值，竖线 = 把测试运行整条重抽得到的 95 % 区间；灰 = “猜它不动”，
        在每个模型自己配上了答案的那些团上算，所以每个模型左边各有一个灰点）：
        a  一对泡泡团“差多少”：全部测试样本、随机步、设计步          b  位置差的中位数：挪得远或找不到了的样本，和其余的
        c  随机步按总音量分四档：“差多少”
        d  挪动方向（模型说的方向和真实方向的夹角余弦）按音调分三段；虚线 = 过关线（只管最高的一段）
        e  声阱对着的团变长还是变圆说对的比例；虚线 = 过关线，灰短线 = 每一条都答“变长”能对几成          f  个数答对的样本：空心 = 旧读法，实心 = 新读法，灰带 = “猜它不动”
        g–i  声阱对着的团一步里长宽比变成原来的几倍：横轴 = 真实的，纵轴 = 模型答的（三个模型各一格）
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
from .objective import FIELD_MAP
from .pretrain import LOUDNESS_WORDS, STILL_COLOUR, side_by_side
from .runs import walled_stem_um

HERE = Path(__file__).resolve().parents[2]
INK = "#2B2B2B"
MODELS = (("now", "Current model", "#0072B2"), ("a", "Model A: computed field", "#D55E00"),
          ("b", "Model B: computed field, no plate commands", "#009E73"))
SHORT = ("Current", "A", "B")
ANSWERS = ("Answer of the current model", "Answer of model A", "Answer of model B")
KIND_COLOURS, KIND_WORDS = ("#0072B2", "#E69F00"), ("Line trap", "Turned line trap")
HIGH_BAND_FLOOR, SAME_SIDE_FLOOR = 0.42, 0.52     # 两条过关线：1.0–2.75 MHz 的挪动方向、变长还是变圆说对的比例（95 % 区间整个在它上面才算过）
TINY = 1e-18                                     # 差别正好是 0 的位置在对数轴上画在这里


def log_histogram(ax, columns, colours, low, high, limit):
    """几组正数在对数横轴上的分布（阶梯线），和一条过关线。"""
    edges = np.logspace(np.log10(low), np.log10(high), 41)
    for values, colour in zip(columns, colours):
        ax.stairs(np.histogram(np.clip(values, low, high), edges)[0], edges, color=colour, lw=0.8)
    ax.axvline(limit, color=INK, lw=0.5, ls=(0, (4, 3)))
    ax.set_xscale("log")
    ax.set_xlim(low, high)
    ax.set_ylim(0, None)
    ax.set_ylabel("Positions")


def layer(site_json, check_dir, fig_dir):
    record = json.loads((Path(check_dir) / "FIELD_CHECKS.json").read_text())
    made = np.load(Path(check_dir) / "FIELD_CHECKS.npz")
    stem = walled_stem_um(json.loads(Path(site_json).read_text()), json.loads((HERE / "configs" / "generator.json").read_text()))
    style.use_arial()
    fig, (a, b, c, d) = plt.subplots(1, 4, figsize=(style.PAGE_WIDTH_IN, 2.3))
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.25, top=0.84, wspace=0.5)

    # a 例子：团周围的相对声压，团和“松”的方向
    axis, around, before, eight = made["example_axis_um"], made["example_numbers"], made["example_before"], made["example_eight"]
    along, across = before[0] + axis, before[1] + axis
    inside = np.abs(across) <= stem["half_width"]
    shown = np.where(inside[None, :], around[..., 0], np.nan).T                       # 行 = 横跨通道，列 = 沿通道；侧壁外面不画
    picture = a.imshow(shown, cmap=FIELD_MAP, vmin=0.0, origin="lower", extent=(along[0], along[-1], across[0], across[-1]), interpolation="bilinear")
    for side in (-stem["half_width"], stem["half_width"]):
        if across[0] < side < across[-1]:
            a.plot([along[0], along[-1]], [side, side], color=INK, lw=0.5)
    a.add_patch(Ellipse(before[:2], before[3], before[4], angle=before[5], fill=False, ec="k", lw=0.8))
    lean = np.arctan2(-eight[5], -eight[4]) / 2                                       # −A 的方向（两倍角）→“松”的方向
    reach = 0.9 * before[3]
    a.plot(before[0] + reach * np.cos(lean) * np.array([-1, 1]), before[1] + reach * np.sin(lean) * np.array([-1, 1]), color="k", lw=0.8)
    a.set_xlim(along[0], along[-1])
    edge = stem["half_width"] + 15.0
    a.set_ylim(min(across[-1], edge), max(across[0], -edge))                          # 和相机画面一样，横跨通道的坐标向下增大；侧壁外面只留一条边
    a.set_xlabel("Along the channel (µm)")
    a.set_ylabel("Across the channel (µm)")
    a.set_aspect("equal")
    bar = fig.colorbar(picture, ax=a, orientation="horizontal", location="top", fraction=0.06, pad=0.03, aspect=22)
    bar.set_label("Relative pressure", labelpad=2)
    bar.outline.set_linewidth(0.4)
    bar.ax.tick_params(length=2, width=0.4)

    # b 和出练习题的公式差多少
    difference = made["formula_difference"]
    colours = ("#0072B2", "#D55E00")
    log_histogram(b, (difference[:, 0], difference[:, 1:].max(1)), colours, TINY, 1e-6, record["formula"]["limit"])
    b.set_xlabel("Difference from the\nsimulator's formula")
    b.set_xticks([1e-18, 1e-15, 1e-12, 1e-9, 1e-6])
    b.legend(handles=[Line2D([], [], color=colour, lw=0.8, label=word) for colour, word in zip(colours, ("Pressure squared", "Its slope"))],
             loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, borderaxespad=0.0, handlelength=1.2, columnspacing=1.0)

    # c 差分步长减半
    log_histogram(c, (made["step_difference"].max(1),), ("#0072B2",), 1e-9, 1e-1, record["step"]["limit"])
    c.set_xlabel("Change of the curvature\nwhen the step is halved")
    c.set_xticks([1e-9, 1e-7, 1e-5, 1e-3, 1e-1])

    # d 团的长轴顺着“松”的方向有几成
    share, kind = made["heading_along_loose"], made["heading_trap_kind"]
    edges = np.linspace(-1.0, 1.0, 41)
    d.hist([share[kind == k] for k in range(len(KIND_WORDS))], edges, stacked=True, color=KIND_COLOURS, label=KIND_WORDS, lw=0)
    d.axvline(record["heading"]["limit"], color=INK, lw=0.5, ls=(0, (4, 3)))
    d.set_xlim(-1, 1)
    d.set_xlabel("Long axis along the\nflattest direction")
    d.set_ylabel("Clusters")
    d.legend(loc="upper left", borderaxespad=0.4, handlelength=1.0)

    for ax, text in zip((a, b, c, d), "abcd"):
        fig.text(ax.get_position().x0 - 0.05, 0.92, text, fontsize=8, fontweight="bold", ha="left", va="bottom")
    style.save(fig, fig_dir, "fig_field_layer")
    plt.close(fig)
    numbers = dict(check_dir=str(Path(check_dir).resolve()), formula=record["formula"], step=record["step"], heading=record["heading"],
                   example=dict(record["example"], along_um=float(before[0]), across_um=float(before[1]), length_um=float(before[3]),
                                width_um=float(before[4]), angle_deg=float(before[5]), loose_direction_deg=float(np.degrees(lean) % 180.0),
                                eight_numbers=eight.tolist(), relative_pressure_range=[float(np.nanmin(shown)), float(np.nanmax(shown))]),
                   b_positions_with_zero_difference=int((difference == 0).all(1).sum()),
                   d_by_kind={word: dict(clusters=int((kind == k).sum()), mean=float(share[kind == k].mean())) for k, word in enumerate(KIND_WORDS)})
    (Path(fig_dir) / "FIELD_LAYER.json").write_text(json.dumps(numbers, indent=1, ensure_ascii=False) + "\n")


def models(fig_dir, *model_dirs):
    dirs = [Path(d) for d in model_dirs]
    checks = [json.loads((d / "CHECK.json").read_text()) for d in dirs]
    tags = [json.loads((d / "CHECK_BY_TAG.json").read_text()) for d in dirs]
    points = [np.load(d / "CHECK_BY_TAG.npz") for d in dirs]
    trainings = [json.loads((d / "TRAINING.json").read_text()) for d in dirs]
    colours = [colour for _, _, colour in MODELS]
    style.use_arial()
    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 6.6))
    rows = [fig.add_gridspec(1, 3, left=0.085, right=0.99, bottom=bottom, top=top, wspace=0.3, width_ratios=ratios)
            for bottom, top, ratios in ((0.735, 0.935, (1.25, 0.95, 1.6)), (0.415, 0.615, (1.25, 0.95, 1.6)), (0.06, 0.29, (1.0, 1.0, 1.0)))]
    a, b, c, d, e, f, g, h, i = (fig.add_subplot(row[0, k]) for row in rows for k in range(3))
    both = lambda groups, key: [[pair for group, colour in zip(per_model, colours) for pair in ((STILL_COLOUR, group["still"][key]), (colour, group["model"][key]))]
                                for per_model in groups]          # 每一组：每个模型一个灰点（“猜它不动”）、一个彩点
    drawn = lambda groups, key, words: [dict(group=word.replace("\n", " "), model=name, answer=answer, **group[answer][key])
                                        for per_model, word in zip(groups, words) for (name, _, _), group in zip(MODELS, per_model)
                                        for answer in ("still", "model")]
    numbers = dict(model_dirs={name: str(d.resolve()) for (name, _, _), d in zip(MODELS, dirs)}, samples=checks[0]["samples"], runs=checks[0]["runs"])

    # a 全部、随机步、设计步
    words = ("All\nsteps", "Random\nsteps", "Designed\nsteps")
    groups = [[check["one_step"] for check in checks]] + [[check["one_step_by_action"][name] for check in checks] for name in ("random", "designed")]
    side_by_side(a, both(groups, "pair_difference"), words, apart=0.07)
    numbers["a_pair_difference"] = drawn(groups, "pair_difference", words)
    a.set_ylabel("Difference from the true cluster")
    a.set_ylim(0, None)

    # b 挪得远或找不到了的样本，和其余的
    far_um = tags[0]["moved"]["far_um"]
    words = (f"Moved ≥ {far_um:g} µm\nor lost", "Other\nsamples")
    groups = [[tag["moved"][name] for tag in tags] for name in ("far_or_lost", "rest")]
    side_by_side(b, both(groups, "position_error_um"), words, apart=0.07)
    numbers["b_position_error_um"] = drawn(groups, "position_error_um", words)
    b.set_yscale("log")
    b.set_ylabel("Median position error (µm)")
    bottom, ceiling = b.get_ylim()
    ticks = [t for t in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000) if bottom <= t <= ceiling]
    b.yaxis.set_ticks(ticks)
    b.yaxis.set_ticklabels([f"{t:g}" for t in ticks])
    b.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())

    # c 随机步按总音量分四档
    bands = [word for word in LOUDNESS_WORDS if word in tags[0]["loudness"]]
    groups = [[tag["loudness"][word] for tag in tags] for word in bands]
    words = [word.replace("-", "–") for word in bands]
    side_by_side(c, both(groups, "pair_difference"), words, apart=0.07)
    numbers["c_pair_difference"] = drawn(groups, "pair_difference", words)
    c.set_ylabel("Difference from the true cluster")
    c.set_xlabel("Loudness of the random step")
    c.set_ylim(0, None)

    # d 挪动方向按音调分三段
    bands = (("low", "0.1–0.3"), ("mid", "0.35–0.95"), ("high", "1.0–2.75"))
    side_by_side(d, [[(colour, check["moves"][f"direction_cosine_{band}"]) for check, colour in zip(checks, colours)] for band, _ in bands],
                 [word for _, word in bands], apart=0.11)
    d.plot([1.55, 2.45], [HIGH_BAND_FLOOR] * 2, color=INK, lw=0.5, ls=(0, (4, 3)))
    d.set_xlabel("Frequency (MHz)")
    d.set_ylabel("Cosine between the model's\nmove and the true move")
    numbers["d_direction_cosine"] = {band: {name: check["moves"][f"direction_cosine_{band}"] for (name, _, _), check in zip(MODELS, checks)} for band, _ in bands}
    numbers["d_model_move_um"] = {name: check["moves"]["model_move_um"] for (name, _, _), check in zip(MODELS, checks)}
    numbers["d_true_move_um"] = checks[0]["moves"]["true_move_um"]

    # e 声阱对着的团：变长还是变圆说对的比例
    side_by_side(e, [[(colour, {key: 100 * tag["aimed"]["same_side_of_one"][key] for key in ("value", "low", "high")})] for tag, colour in zip(tags, colours)],
                 SHORT, apart=0.0)
    e.axhline(100 * SAME_SIDE_FLOOR, color=INK, lw=0.5, ls=(0, (4, 3)))
    longer = [float((p["aimed_true_change"] > 1).mean()) for p in points]      # 每一条都答“变长”能对几成（各模型配上答案的样本略有不同）
    for k, share in enumerate(longer):
        e.plot([k - 0.3, k + 0.3], [100 * share] * 2, color=STILL_COLOUR, lw=1.2, solid_capstyle="butt", zorder=0)
    e.set_ylabel("Longer or rounder told right (%)")
    e.legend(handles=[Line2D([], [], color=INK, lw=0.5, ls=(0, (4, 3)), label="Pass line"),
                      Line2D([], [], color=STILL_COLOUR, lw=1.2, label="Always “longer”")],
             loc="lower right", borderaxespad=0.4, handlelength=1.6)
    numbers["e_always_longer_would_be_right"] = {name: share for (name, _, _), share in zip(MODELS, longer)}
    numbers["e_model_says_longer"] = {name: float((p["aimed_model_change"] > 1).mean()) for (name, _, _), p in zip(MODELS, points)}
    numbers["e_aimed"] = {name: {key: tag["aimed"][key] for key in ("samples", "runs", "without_a_paired_answer", "main_clump_lost", "same_side_of_one", "rank_correlation",
                                                                    "true_change_median", "model_change_median", "model_error_ln", "still_error_ln", "by_kind")}
                          for (name, _, _), tag in zip(MODELS, tags)}

    # f 个数答对：旧读法（空心）、新读法（实心），“猜它不动”是一条灰带
    still = checks[0]["one_step"]["still"]["count_right"]
    f.axhspan(100 * still["low"], 100 * still["high"], color=STILL_COLOUR, alpha=0.25, lw=0)
    f.axhline(100 * still["value"], color=STILL_COLOUR, lw=0.8)
    count = {}
    for k, ((name, _, colour), check) in enumerate(zip(MODELS, checks)):
        new = check["one_step"]["model"]["count_right"]
        old = check["alive"]["count_right_old_reading"] if "alive" in check else new        # 没有“还在不在”出口的模型只有旧读法
        for x, number, face in ((k - 0.13, old, "white"),) + (((k + 0.13, new, colour),) if "alive" in check else ()):
            f.plot([x] * 2, [100 * number["low"], 100 * number["high"]], color=colour, lw=0.8, solid_capstyle="butt")
            f.plot(x, 100 * number["value"], "o", ms=3.2, mfc=face, mec=colour, mew=0.7)
        count[name] = dict(old_reading=old, new_reading=new if "alive" in check else None)
    f.set_xticks(range(len(MODELS)))
    f.set_xticklabels(SHORT)
    f.set_xlim(-0.55, len(MODELS) - 0.45)
    f.set_ylabel("Samples with the right count (%)")
    f.legend(handles=[Line2D([], [], marker="o", ls="", ms=3.2, mfc="white", mec=INK, mew=0.7, label="Old reading"),
                      Line2D([], [], marker="o", ls="", ms=3.2, mfc=INK, mec=INK, mew=0.7, label="New reading")],
             loc="lower right", borderaxespad=0.4, handletextpad=0.0)
    numbers["f_count_right"] = dict(no_change=still, **count)
    numbers["alive_outlet"] = {name: check.get("alive") for (name, _, _), check in zip(MODELS, checks)}

    # g–i 声阱对着的团：长宽比的变化，三个模型各一格
    every = np.concatenate([np.concatenate([p["aimed_true_change"], p["aimed_model_change"]]) for p in points])
    reach = float(np.exp(np.percentile(np.abs(np.log(every)), 99.5))) * 1.05
    ticks = [t for t in (0.25, 0.5, 1.0, 2.0, 4.0) if 1 / reach <= t <= reach]
    outside = {}
    for ax, p, (name, _, colour), word in zip((g, h, i), points, MODELS, ANSWERS):
        true, said = p["aimed_true_change"], p["aimed_model_change"]
        ax.plot(true, said, "o", ms=1.6, color=colour, mec="none", alpha=0.55, rasterized=True)
        ax.plot([1 / reach, reach], [1 / reach, reach], color="k", lw=0.5, ls=(0, (4, 3)), zorder=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1 / reach, reach)
        ax.set_ylim(1 / reach, reach)
        for one in (ax.xaxis, ax.yaxis):
            one.set_ticks(ticks)
            one.set_ticklabels([f"{t:g}" for t in ticks])
            one.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_aspect("equal")
        ax.set_xlabel("True aspect-ratio change per step")
        ax.set_ylabel(word)
        outside[name] = int(((np.abs(np.log(true)) > np.log(reach)) | (np.abs(np.log(said)) > np.log(reach))).sum())
    numbers["ghi_points_outside_the_axes"] = outside

    fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=3.2, color=colour, mec="none", label=word)
                        for word, colour in [("No change", STILL_COLOUR)] + [(word, colour) for _, word, colour in MODELS]],
               loc="upper left", bbox_to_anchor=(0.075, 1.0), ncol=4, borderaxespad=0.3, handletextpad=0.2, columnspacing=1.4)
    for ax, text in zip((a, b, c, d, e, f, g, h, i), "abcdefghi"):
        box = ax.get_position()
        fig.text(box.x0 - 0.06, box.y1 + 0.008, text, fontsize=8, fontweight="bold", ha="left", va="bottom")
    style.save(fig, fig_dir, "fig_field_models")
    plt.close(fig)

    # 两条过关线、训练的数、留下哪个
    numbers["overall"] = {name: dict(model={key: check["one_step"]["model"][key] for key in ("pair_difference", "position_error_um", "count_right")},
                                     still={key: check["one_step"]["still"][key] for key in ("pair_difference", "position_error_um", "count_right")})
                          for (name, _, _), check in zip(MODELS, checks)}
    numbers["training"] = {name: dict(parameters=t["parameters"], seconds=t["seconds"], epochs=len(t["history"]), best_epoch=t["best_epoch"],
                                      last_train_first_pairs=t["history"][-1]["train"]["first_pairs"],
                                      last_validation_first_pairs=t["history"][-1]["validation"]["first_pairs"],
                                      best_validation_first_pairs=t["best"]["validation"]["first_pairs"], best_validation_select=t["best"]["validation"]["select"])
                           for (name, _, _), t in zip(MODELS, trainings)}
    verdict = {}
    for (name, _, _), check, tag in zip(MODELS[1:], checks[1:], tags[1:]):
        direction, side = check["moves"]["direction_cosine_high"]["low"] > HIGH_BAND_FLOOR, tag["aimed"]["same_side_of_one"]["low"] > SAME_SIDE_FLOOR
        verdict[name] = dict(direction_high_passed=bool(direction), same_side_passed=bool(side), effective=bool(direction and side))
    effective = [name for name, v in verdict.items() if v["effective"]]
    numbers["verdict"] = dict(high_band_floor=HIGH_BAND_FLOOR, same_side_floor=SAME_SIDE_FLOOR, **verdict,
                              kept=min(effective, key=lambda name: numbers["training"][name]["best_validation_select"]) if effective else None)
    (Path(fig_dir) / "FIELD_MODELS.json").write_text(json.dumps(numbers, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(dict(verdict=numbers["verdict"], training=numbers["training"]), indent=1))


if __name__ == "__main__":
    dict(layer=layer, models=models)[sys.argv[1]](*sys.argv[2:])
