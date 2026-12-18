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
    python -m worldmodel.figures.field seeds FIG_DIR DATA_DIR MODELS_DIR [MODELS_DIR ...]
        各种方法并排的对比图，期刊的写法（2026-12-18 版；这一条要带 PyTorch 的环境，因为重抽的算法、三段频率、团的 9 个数和整段的档次
        用检验程序自己的）。读带范围的检验结果（三个检验程序加 --largest-fraction-min 跑出的 *_SCOPE 文件）。MODELS_DIR 里名字是
        “METHODS 里的开头 + 随机数种子”的文件夹算进图里（第 38 节的旧模型 mix_in_seed、模型 A field_seed、模型 B field_no_plates_seed、
        组合模型 field_no_plates_shape_net_seed），上一版清单的三档（TIERS 里的文件夹名，两种放大倍数各一个）只进对照表；
        名字是 LEVEL_STEM + 种子的文件夹（带档次头的组合模型；加档次头不改组合模型原有的任何一个数，所以图里的柱子不用它）只进档次的表：
        每个种子 CHECK_HOLDS_SCOPE.json 里的档次概率，和这些文件夹上一层里 check_levels 写的 CHECK_LEVELS_SCOPE.json（三个种子合抽）。
        写出 FIG_DIR/fig_field_seeds（PNG 400 dpi + PDF）、FIG_DIR/FIELD_SEEDS.json（每个模型的数，其中 levels = 整段的档次指标；
        position_common = 图里同一批团上的位置误差；table_position_common = 对照表那几个模型的同一批团；paired = 组合模型对它配的模型 B、
        对照表每一行对模型 B 种子 0 的配对差；criteria = 组合模型按 12-17 清单的两条判据怎样，见 criteria；one_step_shape_errors =
        一步的形状误差，见 shape_errors；level_head = 档次头每个种子的和合抽的概率指标、档次范围、可靠性表）
        和 FIG_DIR/TABLE_SHAPE_COMPARISON.md（对照表，见 shape_table；后面接档次的四张表，见 level_tables）。
        柱 = 各种子的平均，白圆点 = 单个种子，竖线 = 这个种子的 95 % 区间（把测试运行整条重抽）；只有一个种子的方法（第 38 节的
        旧模型，浅灰色的柱子）柱子就是这个种子的数。方法用颜色加填充纹理区分，图例在顶上一行；纵轴名字后面朝上的箭头 = 越大越好，
        朝下的 = 越小越好。
        a  挪动方向（模型说的方向和真实方向的夹角余弦），按频率分三段
        b  位置差的中位数，按频率分三段，在同一批团上比（每个模型都和“猜它不动”一样配上了答案的那些真实的团，组合模型也算在里面）；
           虚线 = 同样这些团上“猜它不动”的位置差。组合模型答的位置就是配的模型 B 的，所以 a、b 上它和模型 B 的数相同（检验配对时
           组合模型和模型 B 配上了不同的团的那几条样本，这两个团都不在同一批团里）
        c  声阱对着主要的团的一步样本里，长宽比变大还是变小说对的占几成；每种方法上面的虚线 = 永远答占多数的那一边能对几成
        d  保持段整段长宽比的变化分五档（clumps.elongation_level）：模型连推一次得到的档和真实的档相同的占几成（check_holds.level_record，
           从各模型的 CHECK_HOLDS_SCOPE.npz 算）；每种方法上面的虚线 = 永远答“基本不变”（第 2 档）能对几成，取这种方法各个种子的平均。
           原来这一格的“一步里模型答变长的占几成”挪进了档次的第一张表
        e  保持段整段往后推：模型说的整段长宽比变化和真实的排序相关（model.check_holds）；虚线 = 0
    python -m worldmodel.figures.field seed_bars FIG_DIR NOW_DIR MODELS_DIR
        同样这些模型，画成机器学习论文里常见的柱状图：一个模型一根柱子（柱顶的形状 = 随机数种子，细竖线 = 95 % 区间），
        柱子里的数 = 柱子的高度，模型名下面一行 = 这一类几个种子的平均 ± 种子之间的标准差。写出 FIG_DIR/fig_field_seed_bars
        （PNG + PDF）和 FIG_DIR/FIELD_SEED_BARS.json（每根柱子的数、过没过线、每一类的平均和标准差）。
        a  1.0–2.75 MHz 的挪动方向；虚线 = 过关线，柱子上面写过没过线（pass / fail）
        b  声阱对着的团变长还是变圆说对的比例；虚线 = 过关线，柱子上面同样写过没过线，灰短线 = 每一条都答“变长”能对几成
        c  声阱对着的团里模型答“变长”的占几成；灰短线 = 真变长的占几成（这一格没有区间）
        d  位置差的中位数；灰短线 = 同样这些团上“猜它不动”的位置差
        纵轴名字后面朝上的箭头 = 越大越好，朝下的 = 越小越好（纵轴的字是竖着写的，见 UP、DOWN）。
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch
from scipy.stats import spearmanr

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
SEED_STEMS = ("field_seed", "field_no_plates_seed")   # 模型 A、B 各个随机数种子的文件夹名 = 这个开头 + 种子
SEED_MARKERS = "os^Dv"                           # 第几个种子画成什么形状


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


def passed(check, tag):
    """两条过关线各过没过：(1.0–2.75 MHz 的挪动方向, 变长还是变圆说对的比例)。95 % 区间整个在线上面才算过。"""
    return (bool(check["moves"]["direction_cosine_high"]["low"] > HIGH_BAND_FLOOR),
            bool(tag["aimed"]["same_side_of_one"]["low"] > SAME_SIDE_FLOOR))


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
        direction, side = passed(check, tag)
        verdict[name] = dict(direction_high_passed=direction, same_side_passed=side, effective=direction and side)
    effective = [name for name, v in verdict.items() if v["effective"]]
    numbers["verdict"] = dict(high_band_floor=HIGH_BAND_FLOOR, same_side_floor=SAME_SIDE_FLOOR, **verdict,
                              kept=min(effective, key=lambda name: numbers["training"][name]["best_validation_select"]) if effective else None)
    (Path(fig_dir) / "FIELD_MODELS.json").write_text(json.dumps(numbers, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(dict(verdict=numbers["verdict"], training=numbers["training"]), indent=1))


def seed_numbers(model_dir):
    """一个训练好并检验过的模型的文件夹 → fig_field_seeds 和它的记录要用的数。"""
    check = json.loads((model_dir / "CHECK.json").read_text())
    tag = json.loads((model_dir / "CHECK_BY_TAG.json").read_text())
    points = np.load(model_dir / "CHECK_BY_TAG.npz")
    training = json.loads((model_dir / "TRAINING.json").read_text())
    aimed, one_step, last = tag["aimed"], check["one_step"], training["history"][-1]
    direction, side = passed(check, tag)
    return dict(
        model_dir=str(model_dir.resolve()), seed=training["config"]["training"]["seed"],
        direction_cosine_high=check["moves"]["direction_cosine_high"], direction_high_passed=direction,
        same_side_of_one=aimed["same_side_of_one"], same_side_passed=side, effective=direction and side,
        says_longer=float((points["aimed_model_change"] > 1).mean()), truly_longer=float((points["aimed_true_change"] > 1).mean()),
        rank_correlation=aimed["rank_correlation"], aimed_samples=aimed["samples"],
        model_error_ln=aimed["model_error_ln"], still_error_ln=aimed["still_error_ln"],
        change_median_by_kind={kind: dict(true=group["true_change_median"], model=group["model_change_median"]) for kind, group in aimed["by_kind"].items()},
        pair_difference_model_minus_still=one_step["model_minus_still"]["pair_difference"],
        position_error_um=dict(model=one_step["model"]["position_error_um"], still=one_step["still"]["position_error_um"]),
        model_move_um=check["moves"]["model_move_um"], true_move_um=check["moves"]["true_move_um"],
        count_right=dict(model=one_step["model"]["count_right"], still=one_step["still"]["count_right"]),
        alive_outlet={key: check["alive"][key] for key in ("gone_found", "gone_false_alarm")} if "alive" in check else None,
        training=dict(parameters=training["parameters"], seconds=training["seconds"], epochs=len(training["history"]), best_epoch=training["best_epoch"],
                      best_validation_select=training["best"]["validation"]["select"],
                      last_train_first_pairs=last["train"]["first_pairs"], last_validation_first_pairs=last["validation"]["first_pairs"]))


def seed_models(now_dir, models_dir):
    """现在的模型，和 MODELS_DIR 里模型 A、B 各个随机数种子的模型，各自的数：[[现在的模型], [A，按种子排], [B，按种子排]]。"""
    folders = [[Path(now_dir)]] + [[folder for _, folder in sorted((int(d.name[len(stem):]), d) for d in Path(models_dir).glob(stem + "[0-9]*"))]
                                   for stem in SEED_STEMS]
    return [[seed_numbers(folder) for folder in group] for group in folders]


# ---- 各种方法并排的对比图（seeds）：期刊的写法 ----
# 一种方法 = 模型文件夹名的开头（后面跟随机数种子）、图里的名字、柱子的底色、线和纹理的颜色、填充纹理；画的顺序就是这里的顺序。
METHODS = (("mix_in_seed", "Learned field", "#DADADA", "#7A7A7A", ""),
           ("field_seed", "Analytic field + commands", "#F3CDB0", "#D55E00", "//////"),
           ("field_no_plates_seed", "Analytic field only", "#B7E0D2", "#009E73", "......"),
           ("field_no_plates_shape_net_seed", "Analytic field only + shape network", "#DCCDEE", "#6A3D9A", "xxxxxx"))
COMBINED = "field_no_plates_shape_net_seed"   # 组合模型（模型 B + 形状小网络）：面板 a、b 不画，这两项它和配的模型 B 逐位相同
REFERENCE = "field_no_plates_seed0"            # 对照表里拿来配对比较的模型：模型 B、种子 0
TIERS = (("shape_loss_seed0", "S1, scaled shape loss"), ("shape_rollout_seed0", "S2, + rollout training"),
         ("shape_history_seed0", "S3, + shape history"))   # 上一版清单的三档（各训练了一个种子）：对照表的行
LEVEL_STEM = "field_no_plates_shape_levels_seed"   # 带档次头的组合模型（第 44 节）：只进档次的表
SCOPE = "_SCOPE"                      # 读带范围的检验结果（检验程序加 --largest-fraction-min 跑出的）
BAND_WORDS = dict(low="0.1–0.3", mid="0.35–0.95", high="1.0–2.75")   # 三段频率在图里的写法（MHz）；段的边见 model.check 的 BANDS_MHZ
UP, DOWN = "→", "←"                   # 纵轴的名字是竖着写的（逆时针转 90°），里面的 → 在纸面上朝上（越大越好），← 朝下（越小越好）
CODE = 16                             # 一个真实的团的编号 = 第几条测试样本 × CODE + 它是这条样本的第几个真实的团
ANSWER_KEYS = ("rows", "model_sample", "model_truth", "model_shared", "model_apart_um", "model_answers", "model_truths", "still_sample",
               "still_truth", "still_apart_um", "move_sample", "move_true", "move_model", "answered", "inside")   # PREDICTIONS 里要读的几项
ONE_STEP_ARRAYS = ("model_apart_um", "model_answers", "move_model")   # 判据二（一步）里逐位比的每个团、每条样本的数


def name_of(folder):
    """一个模型在记录里的名字：上一层文件夹名/文件夹名（上一版的六个模型在两个文件夹里同名）。"""
    return f"{Path(folder).parent.name}/{Path(folder).name}"


def method_folders(models_dirs):
    """这些文件夹里找到的各种方法：[(METHODS 里的第几种, [这种方法各个种子的模型文件夹，按种子排])]，顺序同 METHODS。"""
    found = []
    for k, (stem, *_) in enumerate(METHODS):
        folders = sorted((int(d.name[len(stem):]), d) for root in models_dirs for d in Path(root).glob(stem + "[0-9]*") if d.name[len(stem):].isdigit())
        if folders:
            found.append((k, [folder for _, folder in folders]))
    return found


def tier_folders(models_dirs):
    """这些文件夹里上一版清单的模型：[(文件夹, 表里的写法)]，按形状几项的放大倍数（loss.shape_terms.weight）、再按档排。"""
    found = []
    for root in models_dirs:
        for folder_name, word in TIERS:
            folder = Path(root) / folder_name
            if folder.exists():
                weight = json.loads((folder / "TRAINING.json").read_text())["config"]["loss"]["shape_terms"]["weight"]
                found.append((weight, word, folder))
    return [(folder, f"{word}, weight {weight:g}") for weight, word, folder in sorted(found, key=lambda one: one[:2])]


def read_model(folder):
    """一个模型文件夹（三样检验都带范围跑过）→ 画图和配对比较要用的东西。PREDICTIONS 只读 ANSWER_KEYS 里它有的几项。"""
    read = lambda name: json.loads((folder / name).read_text())
    with np.load(folder / f"PREDICTIONS{SCOPE}.npz") as made:
        answers = {key: made[key] for key in ANSWER_KEYS if key in made.files}
    return dict(folder=folder, check=read(f"CHECK{SCOPE}.json"), tag=read(f"CHECK_BY_TAG{SCOPE}.json"), holds=read(f"CHECK_HOLDS{SCOPE}.json"),
                training=read("TRAINING.json"), answers=answers, aimed=dict(np.load(folder / f"CHECK_BY_TAG{SCOPE}.npz")),
                hold=dict(np.load(folder / f"CHECK_HOLDS{SCOPE}.npz")))


def position_common(models, raw, resample, in_band, reference):
    """同一批团上的位置误差（微米，中位数）。models：{名字: read_model 的结果}；reference：拿来相减的那个模型的名字。
    同一批团 = 每个模型都和"猜它不动"一样配上了答案的那些真实的团（各模型 PREDICTIONS 里 model_shared 为真的对，取交集）。
    返回 {"clusters_true": 真实的团共几个, 段的名字（all、low、mid、high）: {"clusters", "no_change", "models": {名字: 数},
    "minus_reference": {名字: 这个模型 − reference，同一次重抽里各算一个中位数再相减}}}，数都带区间。"""
    code = {name: (m["answers"]["model_sample"] * CODE + m["answers"]["model_truth"])[m["answers"]["model_shared"]] for name, m in models.items()}
    common = code[reference]
    for one in code.values():
        common = np.intersect1d(common, one)
    place = lambda codes: np.argsort(codes)[np.searchsorted(np.sort(codes), common)]     # common 里每个团在这一串编号里排第几
    apart = {name: m["answers"]["model_apart_um"][m["answers"]["model_shared"]][place(code[name])] for name, m in models.items()}
    still = models[reference]["answers"]
    no_change = still["still_apart_um"][place(still["still_sample"] * CODE + still["still_truth"])]
    rows = still["rows"][common // CODE]
    bands = dict(all=np.ones(len(common), bool), **{band: in_band(raw["tone_Hz"][rows], band) for band in BAND_WORDS})

    def statistic(times):
        pairs, out = np.repeat(np.arange(len(common)), times), {}
        for band, keep in bands.items():
            chosen = pairs[keep[pairs]]
            medians = {name: np.median(values[chosen]) for name, values in apart.items()}
            out[f"{band}|no_change"] = np.median(no_change[chosen])
            out.update({f"{band}|models|{name}": value for name, value in medians.items()})
            out.update({f"{band}|minus_reference|{name}": value - medians[reference] for name, value in medians.items() if name != reference})
        return out

    made = {band: dict(clusters=int(keep.sum()), models={}, minus_reference={}) for band, keep in bands.items()}
    for key, value in resample(statistic, raw["seed"][rows], np.random.default_rng(0)).items():
        band, *where = key.split("|")
        if where == ["no_change"]:
            made[band]["no_change"] = value
        else:
            made[band][where[0]][where[1]] = value
    return dict(clusters_true=int(still["model_truths"].sum()), **made)


def paired(new, old, raw, resample, in_band, moved_um):
    """两个模型在同一批测试运行上的配对差（new − old，都带区间：同一次重抽里两个模型各算一个数再相减）：
    hold_rank_correlation  保持段整段的排序相关（只用两个模型都每一步有答案的保持段）
    end_position_error_um  保持段结束时的位置误差的中位数（同样这些保持段）
    direction_cosine_段    挪动方向的夹角余弦（各模型在自己配上答案的、只是挪动、真实挪了 moved_um 以上的团上算，同 model.check）
    count_right            团的个数答对的样本占几成"""
    both = new["hold"]["answered"] & old["hold"]["answered"]
    true = new["hold"]["true_change_ln"]

    def hold(times):
        pairs = np.repeat(np.flatnonzero(both), times)
        rank = lambda m: spearmanr(m["hold"]["model_change_ln"][pairs], true[pairs])[0]
        end = lambda m: np.median(m["hold"]["end_position_error_um"][pairs])
        return dict(hold_rank_correlation=rank(new) - rank(old), end_position_error_um=end(new) - end(old))

    rows = new["answers"]["rows"]

    def moves(model):
        a = model["answers"]
        far, said = np.hypot(*a["move_true"].T), np.hypot(*a["move_model"].T)
        return a["move_sample"], far, (a["move_model"] * a["move_true"]).sum(1) / (said * far + 1e-12), raw["tone_Hz"][rows[a["move_sample"]]]

    def one_step(times):
        out = {}
        for sign, model in ((1.0, new), (-1.0, old)):
            sample, far, cosine, tone = moves(model)
            pairs = np.repeat(np.arange(len(sample)), times[sample])
            clear = pairs[far[pairs] > moved_um]
            for band in BAND_WORDS:
                out[f"direction_cosine_{band}"] = out.get(f"direction_cosine_{band}", 0.0) + sign * np.mean(cosine[clear[in_band(tone[clear], band)]])
            out["count_right"] = out.get("count_right", 0.0) + sign * np.average(model["answers"]["model_answers"] == model["answers"]["model_truths"], weights=times)
        return out

    return dict(holds_both_answered=int(both.sum()), **resample(hold, new["hold"]["seed"][both], np.random.default_rng(0)),
                **resample(one_step, raw["seed"][rows], np.random.default_rng(0)))


def says_longer(model, resample):
    """声阱对着主要的团的一步样本里：模型答"变长"的占几成（带区间）、真实变长的占几成。"""
    aimed = model["aimed"]

    def statistic(times):
        return dict(says_longer=np.average(aimed["aimed_model_change"] > 1, weights=times))

    return resample(statistic, aimed["aimed_seed"], np.random.default_rng(0))["says_longer"], float(np.mean(aimed["aimed_true_change"] > 1))


def criteria(new, base, versus):
    """组合模型按清单的两条判据怎样（和它配的模型 B 比，种子对种子；versus = paired(组合, B)）：
    shape_learned           判据一：整段排序相关的配对差（组合 − B）的 95 % 区间整个在 0 以上
    one_step_identical      判据二（一步）：带范围的一步检验里位置误差、个数答对、三段频率的挪动方向（CHECK_SCOPE.json 里的数，连区间），
                            和每个团的位置差、每条样本答了几个团、每个团说的挪动（PREDICTIONS_SCOPE.npz 的 ONE_STEP_ARRAYS）都和 B 逐位相同
    end_position_not_worse  判据二（连推）：保持段结束时的位置误差的配对差，区间下限不在 0 以上（含 0，或者整个偏向更好）"""
    pick = lambda m: (m["check"]["one_step"]["model"]["position_error_um"], m["check"]["one_step"]["model"]["count_right"],
                      [m["check"]["moves"][f"direction_cosine_{band}"] for band in BAND_WORDS])
    identical = pick(new) == pick(base) and all(np.array_equal(new["answers"][key], base["answers"][key]) for key in ONE_STEP_ARRAYS)
    return dict(shape_learned=versus["hold_rank_correlation"]["low"] > 0, one_step_identical=identical,
                end_position_not_worse=versus["end_position_error_um"]["low"] <= 0)


def largest_holds(model, raw, resample):
    """被对准的是画面里最大的团（保持段第一步那条样本的 clump = 0）的保持段：段数，和这些段上的整段排序相关（带区间；只报告）。"""
    h = model["hold"]
    keep = np.flatnonzero(h["answered"] & (raw["clump"][h["first_row"]] == 0))

    def statistic(times):
        pairs = np.repeat(keep, times)
        return dict(rank_correlation=spearmanr(h["model_change_ln"][pairs], h["true_change_ln"][pairs])[0])

    return dict(holds=int(len(keep)), **resample(statistic, h["seed"][keep], np.random.default_rng(0)))


def shape_errors(combined, base, raw, to_inside):
    """一步的形状误差（只报告）：团保持完整（主要的团一步以后还在、没有裂开、lost 为假）、模型 B 正好答一个团的测试样本上，
    组合模型（形状是小网络答的）、模型 B、"猜它不动"各自的平均绝对误差。ln 长、ln 宽、ln 面积 = 差的绝对值；
    朝向 = 两个朝向数（q = 扁的程度 × (cos 2θ, sin 2θ)）之差的模。to_inside：样本里的 8 个数 → 网络里的 9 个数。"""
    rows, present = base["answers"]["rows"], base["answers"]["answered"]
    which = np.flatnonzero((present.sum(1) == 1) & raw["after_mask"][rows, 0] & ~raw["lost"][rows] & ~raw["split"][rows])
    slot = present[which].argmax(1)
    true = to_inside(raw["after"][rows[which], 0, :8])
    answers = dict(shape_network=combined["answers"]["inside"][which, slot], analytic_field_only=base["answers"]["inside"][which, slot],
                   no_change=to_inside(raw["before"][rows[which], 0, :8]))
    errors = lambda said: dict(ln_length=float(np.abs(said[:, 3] - true[:, 3]).mean()), ln_width=float(np.abs(said[:, 4] - true[:, 4]).mean()),
                               orientation=float(np.hypot(*(said[:, 5:7] - true[:, 5:7]).T).mean()), ln_area=float(np.abs(said[:, 2] - true[:, 2]).mean()))
    return dict(samples=int(len(which)), **{name: errors(said) for name, said in answers.items()})


def shape_table(rows, per_model, position, pairs, reference):
    """对照表（README 和补充材料用，英文）：每一行一个模型，每格 = 这个模型的数（对模型 B 种子 0 的配对差；95 % 区间）；
    明显变差的（区间整个在变差的一边）加粗。表头的 ↑ = 越大越好，↓ = 越小越好。rows：[(名字, 表里的写法)]；
    position：这些模型的 position_common；pairs：{(名字, reference): paired 的结果}。返回 Markdown 的表和表下的说明。"""
    def cell(value, change, digits, scale=1.0, worse_up=False):
        text = f"{scale * value:.{digits}f}"
        if change is None:
            return text
        low, high = scale * change["low"], scale * change["high"]
        text += f" ({scale * change['value']:+.{digits}f}; {low:+.{digits}f} to {high:+.{digits}f})".replace("-", "−")
        return f"**{text}**" if (low > 0 if worse_up else high < 0) else text

    head = (["Model", "Whole-hold rank correlation ↑"] + [f"Direction, {word} MHz ↑" for word in BAND_WORDS.values()]
            + [f"Position error, {word} MHz (µm) ↓" for word in BAND_WORDS.values()] + ["Cluster count right (%) ↑"])
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, word in rows:
        one, versus = per_model[name], pairs.get((name, reference))
        get = lambda key: None if versus is None else versus[key]
        cells = [word, cell(one["hold_rank"]["value"], get("hold_rank_correlation"), 2)]
        cells += [cell(one["direction"][band]["value"], get(f"direction_cosine_{band}"), 2) for band in BAND_WORDS]
        cells += [cell(position[band]["models"][name]["value"], None if name == reference else position[band]["minus_reference"][name], 1, worse_up=True)
                  for band in BAND_WORDS]
        cells.append(cell(one["count_right"]["value"], get("count_right"), 1, scale=100.0))
        lines.append("| " + " | ".join(cells) + " |")
    first = per_model[reference]
    lines += ["", f"Each cell: the model's value; in parentheses, the paired difference from {rows[0][1]} and its 95% bootstrap confidence interval "
              f"(test runs resampled). Bold: the interval lies entirely on the worse side. Whole-hold rank correlation over {first['holds']} trap holds "
              f"from {first['hold_runs']} test runs; direction and cluster count over all test samples in scope; position error on the "
              f"{position['all']['clusters']:,} clusters matched by every model in the table and by the no-change prediction. "
              "The six models of the previous list (S1–S3, two loss weights) were each trained with one seed only."]
    return "\n".join(lines) + "\n"


def interval(one, digits, scale=1.0, sign=False):
    """带区间的数 {"value", "low", "high"} → “值 (下 to 上)”，负号写成 −；sign = 正数也写 +。"""
    form = lambda v: f"{scale * v:{'+' if sign else ''}.{digits}f}"
    return f"{form(one['value'])} ({form(one['low'])} to {form(one['high'])})".replace("-", "−")


def level_tables(rows, per_model, seeds_said, pooled):
    """档次的四张表（英文，接在对照表后面）。rows：[(名字, 表里的写法)]，图里四种方法的各个种子；per_model：每个模型的数；
    seeds_said：[(表里的写法, 带档次头的这个种子 CHECK_HOLDS_SCOPE.json 里的 levels.probabilities)]；pooled：check_levels 写的
    CHECK_LEVELS_SCOPE.json。返回 Markdown。"""
    lines = ["", "**Whole-hold aspect-ratio change in five levels.** Level of Δ = ln(L/W) at the end of a trap hold minus at its start: "
             "0, Δ ≤ −0.40 (markedly rounder); 1, −0.40 < Δ ≤ −0.10 (rounder); 2, |Δ| < 0.10 (unchanged); 3, 0.10 ≤ Δ < 0.40 (longer); "
             "4, Δ ≥ 0.40 (markedly longer).", ""]
    head = ["Model", "Holds", "Level accuracy (%) ↑", "Always “unchanged” (%)", "Mean level difference ↓", "Reversed (%) ↓",
            "One step: predicted elongation (%)", "One step: truly elongating (%)"]
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, word in rows:
        one = per_model[name]
        lines.append("| " + " | ".join([word, str(one["level_holds"]), interval(one["levels"]["level_accuracy"], 1, 100.0),
                                        f"{100.0 * one['level_unchanged']:.1f}", interval(one["levels"]["level_difference"], 2),
                                        interval(one["levels"]["reversed"], 1, 100.0), interval(one["says_longer"], 1, 100.0),
                                        f"{100.0 * one['truly_longer']:.1f}"]) + " |")
    lines += ["", "Each model rolled forward once on its own predictions over the trap holds of 4+ steps at 2.0–2.75 MHz in the test runs "
              "(holds in which the model returned no cluster at some step are left out). Level accuracy, share of holds whose predicted level equals "
              "the true level; always “unchanged”, the same share for always predicting level 2; mean level difference, mean absolute difference "
              "of the level numbers; reversed, share of holds predicted rounder (levels 0–1) when truly longer (levels 3–4), or the reverse. "
              "The last two columns are the one-step numbers formerly shown in panel d: share of the one-step test samples with a designed trap "
              "aimed at the main cluster (2.0–2.75 MHz) that the model predicts as elongating, and the true share. "
              "In parentheses: 95% bootstrap confidence intervals (test runs resampled).", ""]

    lines += ["**Level probabilities from the level head** (analytic field only + shape network + level head). "
              f"Each hold is rolled forward {pooled['copies_per_seed']} times per seed with the aspect-ratio change of every step drawn from the "
              "level head; probability of level j = (n_j + 0.5) / (N + 2.5), n_j of the N completed rollouts ending in level j. Base probabilities: "
              "the share of each level among the training holds (" + ", ".join(f"{p:.3f}" for p in pooled["base_probabilities"]) + ").", ""]
    head = ["Model", "Test holds", "Log loss ↓", "Log loss − base ↓", "Brier, at least longer ↓", "Brier − base ↓", "Most-likely-level accuracy (%) ↑"]
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for word, one in seeds_said + [(f"Pooled over the {len(seeds_said)} seeds", dict(pooled, holds_counted=pooled["test_holds_counted"]))]:
        lines.append("| " + " | ".join([word, str(one["holds_counted"]), interval(one["log_loss"], 3), interval(one["log_loss_minus_base"], 3, sign=True),
                                        interval(one["brier"], 3), interval(one["brier_minus_base"], 3, sign=True),
                                        interval(one["most_likely_accuracy"], 1, 100.0)]) + " |")
    lines.append("| " + " | ".join(["Base probabilities", str(pooled["test_holds_counted"]), f"{pooled['base_log_loss']['value']:.3f}", "—",
                                    f"{pooled['base_brier']['value']:.3f}", "—", f"{100.0 * pooled['unchanged_accuracy']['value']:.1f} (always “unchanged”)"]) + " |")
    lines += ["", "Log loss, mean of −ln of the probability given to the true level (five levels); Brier, mean squared difference between the "
              "probability of levels 3–4 and whether the hold truly ended in levels 3–4. A hold counts if at least half of its rollouts were completed; "
              f"the pooled row uses the {pooled['test_holds_counted']} test holds counted for every seed. In parentheses: 95% bootstrap confidence "
              "intervals (test runs resampled).", ""]

    cover = lambda covered, holds, share: f"{covered} of {holds}" + ("" if share is None else f", {interval(share, 1, 100.0)}")
    loose = pooled["uncalibrated"]
    lines += ["**Level range.** Levels j whose score max(F(j−1), 1 − F(j)) is at most the threshold, F = cumulative pooled probability. "
              f"Calibrated: threshold = the {pooled['threshold_rank']}th smallest true-level score of the {pooled['threshold_holds']} validation holds "
              f"(split conformal, 90%). Uncalibrated: threshold {loose['threshold']:g}.", "",
              "| Range | Threshold | Test holds covered (%) | Mean levels per range | Validation holds covered | Range only in levels 3–4: holds (truly longer) |",
              "|---|---|---|---|---|---|",
              "| " + " | ".join(["Calibrated 90%", f"{pooled['range_threshold']:.3f}", cover(pooled["range_covered_holds"], pooled["test_holds_counted"],
                                                                               pooled["range_coverage"]),
                                 interval(pooled["range_levels"], 2), "used for the threshold",
                                 f"{pooled['range_only_longer']['holds']} ({pooled['range_only_longer']['truly_longer']})"]) + " |",
              "| " + " | ".join(["Uncalibrated", f"{loose['threshold']:g}", cover(loose["test_covered_holds"], pooled["test_holds_counted"],
                                                                             pooled["uncalibrated_coverage"]),
                                 interval(pooled["uncalibrated_levels"], 2), f"{loose['validation_covered_holds']} of {pooled['validation_holds']}",
                                 f"{loose['only_longer']['holds']} ({loose['only_longer']['truly_longer']})"]) + " |", ""]

    lines += ["**Reliability of the pooled probability of levels 3–4** (holds grouped by the predicted probability).", "",
              "| Predicted probability | Validation holds | Mean predicted | Observed | Test holds | Mean predicted | Observed |",
              "|---|---|---|---|---|---|---|"]
    for val, test in zip(pooled["reliability"]["validation"], pooled["reliability"]["test"]):
        lines.append(f"| {val['low']:.2f}–{val['high']:.2f} | {val['holds']} | {val['said']:.2f} | {val['actual']:.2f} | "
                     f"{test['holds']} | {test['said']:.2f} | {test['actual']:.2f} |")
    return "\n".join(lines) + "\n"


def seeds(fig_dir, data_dir, *models_dirs):
    import torch

    from ..model import check, check_holds, clumps   # 要 PyTorch 的环境：重抽的算法、三段频率、团的 9 个数、整段的档次都用检验程序自己的
    with np.load(Path(data_dir) / "dataset_main_clump.npz") as made:
        raw = {key: made[key] for key in ("seed", "tone_Hz", "clump", "before", "after", "after_mask", "lost", "split")}
    to_inside = lambda numbers: clumps.to_inside(torch.as_tensor(numbers)).numpy()
    found, tiers = method_folders(models_dirs), tier_folders(models_dirs)
    keys = {k: [name_of(folder) for folder in folders] for k, folders in found}
    models = {name_of(folder): read_model(folder) for folder in [f for _, folders in found for f in folders] + [f for f, _ in tiers]}
    reference = next(name for name in models if name.endswith("/" + REFERENCE))
    combined = [name for k, names in keys.items() if METHODS[k][0] == COMBINED for name in names]
    base_of = {name: name_of(HERE / json.loads((models[name]["folder"] / "BASE.json").read_text())["base_dir"]) for name in combined}
    every = [k for k, _ in found]                                       # 图里画的方法（五个面板都画）
    position = position_common({name: models[name] for k in every for name in keys[k]}, raw, check.resample, check.in_band, reference)
    table_rows = [(reference, "Analytic field only, seed 0")] + [(name_of(folder), word) for folder, word in tiers] + \
        [(combined[0], "Analytic field only + shape network, seed 0")]
    table_position = position_common({name: models[name] for name, _ in table_rows}, raw, check.resample, check.in_band, reference)
    scope = models[reference]["check"]
    numbers = dict(reference=reference, bootstraps=check.BOOTSTRAPS, scope=scope["scope"], test_samples=scope["samples"], test_runs=scope["runs"],
                   methods={}, position_common=position, table_position_common=table_position, paired={}, criteria={})

    # 每个模型在五个面板上的数（带区间的是 {"value", "low", "high"}），和只报告的几样
    per_model = {}
    for name, m in models.items():
        share, truly = says_longer(m, check.resample)
        holds, done = m["holds"], m["hold"]["answered"]
        levels = check_holds.level_record(m["hold"]["true_change_ln"][done], m["hold"]["model_change_ln"][done], m["hold"]["seed"][done])
        per_model[name] = dict(
            levels=levels, level_holds=int(done.sum()), level_unchanged=levels["unchanged_accuracy"]["value"],
            seed=m["training"]["config"]["training"]["seed"],
            direction={band: m["check"]["moves"][f"direction_cosine_{band}"] for band in BAND_WORDS},
            sign=m["tag"]["aimed"]["same_side_of_one"], says_longer=share, truly_longer=truly, majority=max(truly, 1.0 - truly),
            aimed_samples=m["tag"]["aimed"]["samples"], hold_rank=holds["rank_correlation"], holds=holds["holds"], hold_runs=holds["runs"],
            holds_without_an_answer=holds["without_an_answer"], hold_error_ln=holds["error_ln"], hold_no_change_error_ln=holds["no_change_error_ln"],
            hold_same_side=holds["same_side"], hold_truly_longer=holds["truly_longer"], hold_says_longer=holds["says_longer"],
            hold_end_position_error_um=holds["end_position_error_um"], largest_cluster_holds=largest_holds(m, raw, check.resample),
            count_right=m["check"]["one_step"]["model"]["count_right"], position_own_scoring=m["check"]["one_step"]["model"]["position_error_um"],
            best_epoch=m["training"]["best_epoch"], minutes=m["training"]["seconds"] / 60)
        if any(name in keys[k] for k in every):
            per_model[name]["position"] = {band: position[band]["models"][name] for band in BAND_WORDS}
    for k, names in keys.items():
        numbers["methods"][METHODS[k][1]] = {name: per_model[name] for name in names}
    numbers["previous_list"] = {name: dict(label=word, **per_model[name]) for name, word in table_rows[1:-1]}

    # 配对比较：组合模型对它配的模型 B（种子对种子，判据）；对照表的每一行对模型 B 种子 0
    pairs = {}
    for new, old in [(name, base_of[name]) for name in combined] + [(name, reference) for name, _ in table_rows[1:]]:
        if (new, old) not in pairs:
            pairs[new, old] = paired(models[new], models[old], raw, check.resample, check.in_band, check.MOVED_UM)
            numbers["paired"][f"{new} - {old}"] = pairs[new, old]
    for name in combined:
        numbers["criteria"][name] = dict(base=base_of[name], **criteria(models[name], models[base_of[name]], pairs[name, base_of[name]]))
    numbers["one_step_shape_errors"] = {name: shape_errors(models[name], models[base_of[name]], raw, to_inside) for name in combined}
    # 档次头：每个种子自己的概率指标（CHECK_HOLDS_SCOPE.json），三个种子合抽的（上一层文件夹的 CHECK_LEVELS_SCOPE.json）
    heads = sorted((int(d.name[len(LEVEL_STEM):]), d) for root in models_dirs for d in Path(root).glob(LEVEL_STEM + "[0-9]*"))
    seeds_said = [(f"Analytic field only + shape network + level head, seed {k}",
                   json.loads((folder / f"CHECK_HOLDS{SCOPE}.json").read_text())["levels"]["probabilities"]) for k, folder in heads]
    pooled = json.loads((heads[0][1].parent / f"CHECK_LEVELS{SCOPE}.json").read_text())
    numbers["level_head"] = dict(seeds={name_of(folder): said for (_, folder), (_, said) in zip(heads, seeds_said)}, pooled=pooled)
    level_rows = [(name, f"{METHODS[k][1]}, seed {per_model[name]['seed']}") for k in every for name in keys[k]]
    numbers["table"] = shape_table(table_rows, per_model, table_position, pairs, reference) + level_tables(level_rows, per_model, seeds_said, pooled)

    # ---- 画图 ----
    style.use_arial()
    matplotlib.rcParams.update({"xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "hatch.linewidth": 0.5})
    fig = plt.figure(figsize=(7.16, 4.3))
    top, bottom = fig.add_gridspec(1, 2, left=0.07, right=0.995, top=0.855, bottom=0.575, wspace=0.17), \
        fig.add_gridspec(1, 3, left=0.07, right=0.995, top=0.4, bottom=0.075, wspace=0.34)
    a, b = (fig.add_subplot(cell) for cell in top)
    c, d, e = (fig.add_subplot(cell) for cell in bottom)

    def group(ax, centre, take, methods, scale=1.0):
        """在横轴的 centre 这里画一组：methods 里每种方法一个位置，画一根柱子（各种子的平均；只有一个种子的方法就是这个种子的数）
        和每个种子一个白圆点，竖线 = 这个种子的 95 % 区间。返回每种方法在横轴上的位置和一种方法占多宽。"""
        width = 0.84 / len(methods)
        places = centre + width * (np.arange(len(methods)) - (len(methods) - 1) / 2)
        for x, k in zip(places, methods):
            _, _, face, edge, hatch = METHODS[k]
            values = [take(per_model[name]) for name in keys[k]]
            ax.bar(x, scale * np.mean([v["value"] for v in values]), width=0.86 * width, facecolor=face, edgecolor=edge, hatch=hatch, lw=0.5, zorder=2)
            for xx, v in zip(x + 0.5 * width * (np.arange(len(values)) - (len(values) - 1) / 2) / max(len(values), 2), values):
                ax.plot([xx, xx], [scale * v["low"], scale * v["high"]], color=INK, lw=0.6, solid_capstyle="butt", zorder=3)
                ax.plot(xx, scale * v["value"], "o", ms=2.6, mfc="white", mec=INK, mew=0.45, zorder=4)
        return places, width

    dash = dict(color=INK, lw=0.7, ls=(0, (3, 2)), zorder=5)
    for ax, key in ((a, "direction"), (b, "position")):
        for n, band in enumerate(BAND_WORDS):
            group(ax, n, lambda one: one[key][band], every)
            if ax is b:
                ax.plot([n - 0.46, n + 0.46], [position[band]["no_change"]["value"]] * 2, **dash)
        ax.set_xticks(range(len(BAND_WORDS)))
        ax.set_xticklabels(BAND_WORDS.values())
        ax.set_xlim(-0.55, len(BAND_WORDS) - 0.45)
        ax.set_xlabel("Frequency band (MHz)")
    a.set_ylim(0, 1)
    a.set_ylabel(f"Cosine similarity {UP}")
    b.set_ylim(0, 1.3 * max(position[band]["no_change"]["value"] for band in BAND_WORDS))   # 上面留出放图例的地方
    b.set_ylabel(f"Median error (µm) {DOWN}")
    b.legend(handles=[Line2D([], [], label="No-change prediction", **dash)], loc="upper left", borderaxespad=0.2, handlelength=2.2)
    singles = ((c, lambda one: one["sign"], 100.0, f"Accuracy (%) {UP}", "Trap on main cluster, 2.0–2.75 MHz", "majority", "Majority-class prediction"),
               (d, lambda one: one["levels"]["level_accuracy"], 100.0, f"Level accuracy (%) {UP}", "Trap holds of 4+ steps, 2.0–2.75 MHz",
                "level_unchanged", "Always “unchanged”"),
               (e, lambda one: one["hold_rank"], 1.0, f"Rank correlation {UP}", "Trap holds of 4+ steps, 2.0–2.75 MHz", None, None))
    for ax, take, scale, word, below, line, line_word in singles:
        places, width = group(ax, 0.0, take, every, scale)
        if line is not None:   # 每种方法上面一小段虚线：这种方法各个种子的这个数的平均
            for x, k in zip(places, every):
                ax.plot([x - 0.5 * width, x + 0.5 * width], [scale * np.mean([per_model[name][line] for name in keys[k]])] * 2, **dash)
            ax.legend(handles=[Line2D([], [], label=line_word, **dash)], loc="upper left", borderaxespad=0.2, handlelength=2.2)
            ax.set_ylim(0, 100)
        else:
            ax.axhline(0, **dash)
            ax.set_ylim(min(-0.3, ax.get_ylim()[0]), max(0.8, ax.get_ylim()[1]))
        ax.set_xticks([])
        ax.set_xlim(-0.5, 0.5)
        ax.set_xlabel(below)
        ax.set_ylabel(word)
    for ax, letter, title in zip((a, b, c, d, e), "abcde", ("Displacement direction", "Position", "Sign of aspect-ratio change",
                                                               "Whole-hold aspect-ratio change, 5 levels", "Whole-hold shape change")):
        box = ax.get_position()
        fig.text(box.x0 - 0.062, box.y1 + 0.022, letter, fontsize=8, fontweight="bold", ha="left", va="bottom")
        fig.text(box.x0 - 0.062 + 0.022, box.y1 + 0.022, title, fontsize=7, ha="left", va="bottom")
    handles = [Patch(facecolor=METHODS[k][2], edgecolor=METHODS[k][3], hatch=METHODS[k][4], lw=0.5, label=METHODS[k][1]) for k in every]
    handles.append(Line2D([], [], marker="o", ms=2.6, mfc="white", mec=INK, mew=0.45, color=INK, lw=0.6, label="Seed, 95% CI"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=len(handles), borderaxespad=0.3, handlelength=1.5,
               handleheight=0.9, handletextpad=0.4, columnspacing=1.0)
    out = Path(fig_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig_field_seeds.png", dpi=400)
    fig.savefig(out / "fig_field_seeds.pdf")
    plt.close(fig)
    (out / "FIELD_SEEDS.json").write_text(json.dumps(numbers, indent=1, ensure_ascii=False) + "\n")
    (out / "TABLE_SHAPE_COMPARISON.md").write_text(numbers["table"])
    print("saved", out / "fig_field_seeds.png")


def seed_bars(fig_dir, now_dir, models_dir):
    made = seed_models(now_dir, models_dir)
    style.use_arial()
    fig, grid = plt.subplots(2, 2, figsize=(style.PAGE_WIDTH_IN, 4.75))
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.085, top=0.875, wspace=0.26, hspace=0.42)
    # 每格：取哪个数（带区间的是 {"value", "low", "high"}，不带的是一个数）、乘几、纵轴的字、柱子里写几位小数、平均写几位小数、
    #       过关线和“过没过”的键、灰短线取哪个数和它叫什么、纵轴画到多少（None = 画到最高处的 1.25 倍）
    panels = (
        (lambda one: one["direction_cosine_high"], 1, "Cosine between the model's move\nand the true move, 1.0–2.75 MHz " + UP, 2, 3,
         HIGH_BAND_FLOOR, "direction_high_passed", None, None, 1.0),
        (lambda one: one["same_side_of_one"], 100, "Longer or rounder told right (%) " + UP, 1, 1,
         100 * SAME_SIDE_FLOOR, "same_side_passed", lambda one: 100 * one["truly_longer"], "Always “longer”", 100.0),
        (lambda one: one["says_longer"], 100, "Answers saying “longer” (%)", 0, 1,
         None, None, lambda one: 100 * one["truly_longer"], "Truly longer", 100.0),
        (lambda one: one["position_error_um"]["model"], 1, "Median position error (µm) " + DOWN, 1, 1,
         None, None, lambda one: one["position_error_um"]["still"]["value"], "No change", None))
    starts = np.cumsum([0.0] + [len(group) + 0.65 for group in made[:-1]])          # 每一类第一根柱子在横轴上的位置
    numbers = dict(high_band_floor=HIGH_BAND_FLOOR, same_side_floor=SAME_SIDE_FLOOR, panels={})
    for ax, text, (take, scale, word, digits, mean_digits, floor, passed_key, reference, reference_word, ceiling) in zip(grid.ravel(), "abcd", panels):
        ax.grid(axis="y", color="#E4E4E4", lw=0.4)
        ax.set_axisbelow(True)
        tops, centres, names, drawn = [], [], [], {}
        for start, group, (name, _, colour), short in zip(starts, made, MODELS, ("Current model", "Model A", "Model B")):
            where = start + np.arange(len(group))
            values = np.array([scale * (take(one)["value"] if isinstance(take(one), dict) else take(one)) for one in group])
            ax.bar(where, values, width=0.8, color=tuple(0.62 + 0.38 * np.array(to_rgb(colour))), lw=0)
            drawn[name] = []
            for x, value, one in zip(where, values, group):
                number, top = take(one), value
                if isinstance(number, dict):
                    top = scale * number["high"]
                    ax.errorbar(x, value, yerr=[[value - scale * number["low"]], [top - value]], color=INK, lw=0.6, capsize=1.6, capthick=0.6, zorder=3)
                ax.plot(x, value, SEED_MARKERS[one["seed"]], ms=3.6, color=colour, mec="white", mew=0.4, zorder=4)
                ax.annotate(f"{value:.{digits}f}", (x, 0), xytext=(0, 2.5), textcoords="offset points", ha="center", va="bottom", fontsize=7, color=INK)
                if reference is not None:
                    ax.plot([x - 0.4, x + 0.4], [reference(one)] * 2, color=STILL_COLOUR, lw=1.2, solid_capstyle="butt", zorder=2)
                    top = max(top, reference(one))
                if passed_key is not None:
                    ax.annotate("pass" if one[passed_key] else "fail", (x, top), xytext=(0, 2.5), textcoords="offset points", ha="center", va="bottom",
                                fontsize=7, color=INK if one[passed_key] else "#8A8A8A", fontweight="bold" if one[passed_key] else "normal")
                tops.append(top)
                drawn[name].append(dict(seed=one["seed"], value=float(value), reference=None if reference is None else float(reference(one)),
                                        passed=None if passed_key is None else one[passed_key],
                                        **({key: scale * number[key] for key in ("low", "high")} if isinstance(number, dict) else {})))
            centres.append(where.mean())
            if len(group) > 1:                       # 模型名下面一行：这一类几个种子的平均 ± 种子之间的标准差
                names.append(f"{short}\n{values.mean():.{mean_digits}f} ± {values.std(ddof=1):.{mean_digits}f}")
                drawn[name + "_mean"], drawn[name + "_sd"] = float(values.mean()), float(values.std(ddof=1))
            else:
                names.append(short + "\n")
        if floor is not None:
            ax.axhline(floor, color=INK, lw=0.6, ls=(0, (4, 3)), zorder=2.5)
        if reference is not None:
            ax.legend(handles=[Line2D([], [], color=STILL_COLOUR, lw=1.2, label=reference_word)], loc="upper left", borderaxespad=0.2, handlelength=1.6, fontsize=7)
        ax.set_xticks(centres)
        ax.set_xticklabels(names, fontsize=7)
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(starts[0] - 0.65, starts[-1] + len(made[-1]) - 0.35)
        ax.set_ylim(0, 1.25 * max(tops) if ceiling is None else ceiling)
        ax.set_ylabel(word)
        box = ax.get_position()
        fig.text(box.x0 - 0.07, box.y1 + 0.008, text, fontsize=8, fontweight="bold", ha="left", va="bottom")
        numbers["panels"][text] = dict(quantity=word.replace("\n", " "), **drawn)
    used = sorted({one["seed"] for group in made[1:] for one in group})
    fig.legend(handles=[Line2D([], [], marker="s", ls="", ms=5, color=tuple(0.62 + 0.38 * np.array(to_rgb(colour))), mec="none", label=word) for _, word, colour in MODELS]
               + [Line2D([], [], color=INK, lw=0.6, ls=(0, (4, 3)), label="Pass line")],
               loc="upper left", bbox_to_anchor=(0.075, 1.0), ncol=4, borderaxespad=0.3, handletextpad=0.3, columnspacing=1.6, fontsize=7)
    second = fig.legend(handles=[Line2D([], [], marker=SEED_MARKERS[seed], ls="", ms=3.6, color=INK, mec="none", label=f"Random seed {seed}") for seed in used]
                        + [Line2D([], [], marker="|", ls="", ms=7, mew=0.6, color=INK, label="95 % range over test runs")],
                        loc="upper left", bbox_to_anchor=(0.075, 0.962), ncol=len(used) + 1, borderaxespad=0.3, handletextpad=0.3, columnspacing=1.0, fontsize=7)
    fig.canvas.draw()                                # 第二行图例画出来以后才知道它的字在多高，同一行靠右再写一句
    last = second.get_texts()[-1].get_window_extent().transformed(fig.transFigure.inverted())
    fig.text(0.99, (last.y0 + last.y1) / 2, "Below each model: mean ± s.d. over seeds", fontsize=7, ha="right", va="center")
    style.save(fig, fig_dir, "fig_field_seed_bars")
    plt.close(fig)
    (Path(fig_dir) / "FIELD_SEED_BARS.json").write_text(json.dumps(numbers, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    dict(layer=layer, models=models, seeds=seeds, seed_bars=seed_bars)[sys.argv[1]](*sys.argv[2:])
