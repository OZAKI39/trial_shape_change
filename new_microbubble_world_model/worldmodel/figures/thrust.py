"""推力和 wall_strength 一起取的补数据、从最近几步估两样输入：这一轮的图（README 第 70 节）。图上的字是英文（泡泡团写 cluster）。

用法（在本工程根目录；只要 numpy 和 matplotlib）：
    python -m worldmodel.figures.thrust inputs OUT_DIR FORKS_DIR THRUST_JSON
FORKS_DIR：data/20261229_thrust_forks（combos/COMBOS.json、combos/STARTS.json 是 planner/thrust.py 写的，wall_scan/WALL_SCAN.json 是
data/20261229_run_scripts/thrust/wall_scan.py 写的，extras/FACET_ANGLES.json、.npz 是同一个文件夹里 facet_angles.py 写的）。THRUST_JSON：configs/slope_forks.json（只读两样取值分的档）。
OUT_DIR/fig_thrust_inputs（PNG + PDF；183 毫米宽）。蓝 = 进训练的 12 个大团起点，橙 = 只检验的 4 个考试起点：
    a    大团的各个组合：推力比（纵）对减慢倍数（横，对数刻度）；点线 = 取值分的档（各 5 档，25 个格子）
    b    同一批组合的推力朝哪（角度：通道平面里从“横跨往右”起逆时针，90° = 沿通道往前）和推力比（半径）
    c    16 个大团起点各自的浮力，和三对长条坑在沿通道、横跨通道两个方向上最大能给的拉力（只算声场直接给的）
    d    离线扫描，平放的 12 条任务：把交给默认模型的 wall_strength 换成横轴上的值重算预测，位置预测差的中位数（纵）；四个团各一条线、
         黑 = 合起来，空心圈 = 各个团自己的真值
    e    同 d，血管那一段里的 22 步试走；竖的点线 = 运行记录里的值，竖的虚线 = 这个团在血管里的减慢倍数对应的值（线旁直接标字）
    f    沿管顶路线（三个工作点之间）每换一个三角面，管壁平面的法向转了多少度（纵）对沿路线的位置（横）

    python -m worldmodel.figures.thrust lines OUT_DIR NAME LINE_JSON [REFERENCE_JSON]
LINE_JSON：data/20261229_run_scripts/thrust/lines.py 写的第一条或第二条线（同名的 .npz 里是每条样本）；REFERENCE_JSON：默认模型在同一批
样本上的（只把它的斜率写在每格里）。OUT_DIR/fig_thrust_NAME（PNG + PDF；183 毫米宽）：五种动作 × 减慢倍数两组，一共 10 格。每格：
横 = 这一步团心实际挪的（推力方向上的分量；推力比小于 0.1 的组合取沿通道的），纵 = 模型说的；蓝点 = 样本，灰虚线 = 相等，黑线 = 最小二乘
直线（过关线看它的斜率）。每格的范围取这一格样本的 1 %–99 % 再放宽一成，范围外的样本不画、条数写在格里。

    python -m worldmodel.figures.thrust estimate OUT_DIR ESTIMATE_JSON
ESTIMATE_JSON：planner/estimate.py offline 写的离线检验（同名的 .npz 里是每条分叉的估计）。OUT_DIR/fig_thrust_estimate（PNG + PDF；183 毫米宽）：
    a    估出来的减慢倍数 ÷ 真值的中位数（纵，对数刻度）对用了前几步（横），六种分叉各一条线；点线 = 1
    b    减慢倍数估在真值 1.5 倍以内的分叉占多少（纵）对用了前几步（横）
    c    用 6 步时每条带坑的分叉：估的减慢倍数（纵）对真值（横），都是对数刻度；斜线 = 相等
    d    自由漂移估计差的中位数（纵，微米/步，对数刻度）对用了前几步（横）；灰虚线 = 自由漂移真值大小的中位数
    e    自由漂移估在真值上下 20 % 以内的分叉占多少（纵）对用了前几步（横）
    f    用 6 步时每条带坑的分叉：估的自由漂移（纵）对真值（横），沿通道、横跨通道的分量各一种记号；斜线 = 相等
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from . import style
from .integral_hold import MM, use_style

TRAINING, EXAM, ALL = "#0072B2", "#E69F00", "#222222"                 # 进训练的起点、考试起点、合起来
ALONG_DEG, ACROSS_DEG = 90.0, 0.0                                     # 推力的方向：沿通道往前、横跨往右
KINDS = (("one_pair_long", "One-pair long pit", "#0072B2"), ("one_pair_round", "One-pair round pit", "#56B4E9"),
         ("three_pair_long", "Three-pair long pit", "#D55E00"), ("three_pair_round", "Three-pair round pit", "#E69F00"),
         ("all_off", "Sound off", "#7A7A7A"), ("transport", "Transport", "#009E73"))      # 分叉的六种（线里只有前五种）
SLOW = (("slow_below_2", "Wall slow-down factor below 2"), ("slow_2_or_more", "Wall slow-down factor 2 or more"))
LARGE_FROM = 130000                                                   # 大团的起点的种子从它起（同 lines.py）


def inputs(out_dir, forks_dir, thrust_json):
    use_style()
    forks_dir = Path(forks_dir)
    combos = json.loads((forks_dir / "combos" / "COMBOS.json").read_text())
    starts = [one for one in json.loads((forks_dir / "combos" / "STARTS.json").read_text()) if one["set"] != "small"]
    bins = json.loads(Path(thrust_json).read_text())["thrust"]
    scan = json.loads((forks_dir / "wall_scan" / "WALL_SCAN.json").read_text())
    facets = np.load(forks_dir / "extras" / "FACET_ANGLES.npz")
    groups = (("Training starts", TRAINING, "o", [combo for name in ("large_a", "large_b") for some in combos[name].values() for combo in some]),
              ("Test starts", EXAM, "s", [combo for some in combos["exam"].values() for combo in some]))
    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 128.0 * MM))

    # a：推力比对减慢倍数
    ax = fig.add_axes([0.065, 0.585, 0.245, 0.330])
    for edge in sorted({edge for one in bins["slow_bins"] for edge in one}):
        ax.axvline(edge, color="#B0B0B0", lw=0.5, ls=":", zorder=1)
    for edge in sorted({edge for one in bins["ratio_bins"] for edge in one}):
        ax.axhline(edge, color="#B0B0B0", lw=0.5, ls=":", zorder=1)
    for label, colour, marker, some in groups:
        ax.plot([combo["slow_factor"] for combo in some], [combo["thrust_ratio"] for combo in some], marker, ms=3.2, mfc=colour, mec="white", mew=0.3,
                ls="none", label=label, zorder=3)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10])
    ax.set_xticklabels(["1", "2", "5", "10"])
    ax.set_xlim(0.92, 15.5)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("Wall slow-down factor")
    ax.set_ylabel("Push ÷ largest pull of the pit")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.01), ncol=2, handletextpad=0.1, columnspacing=1.0, borderaxespad=0.0)
    style.letter(ax, "a", dx=-0.17)

    # b：推力的方向
    ax = fig.add_axes([0.395, 0.585, 0.215, 0.330], projection="polar")
    for label, colour, marker, some in groups:
        ax.plot(np.radians([combo.get("toward_deg", ALONG_DEG) for combo in some]), [combo["thrust_ratio"] for combo in some], marker, ms=3.2, mfc=colour,
                mec="white", mew=0.3, ls="none", zorder=3)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["", "0.4", "", "0.8", ""])
    ax.set_rlabel_position(45.0)
    for text in ax.get_yticklabels():
        text.set_bbox(dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85))
    ax.set_xticks(np.radians([0, 90, 180, 270]))
    ax.set_xticklabels(["Across,\nright", "Along, forward", "Across,\nleft", "Along, back"])
    ax.tick_params(axis="x", pad=3)
    ax.grid(lw=0.4, color="#C8C8C8")
    ax.spines["polar"].set_linewidth(0.6)
    fig.text(0.372, 0.9216, "b", fontsize=8, fontweight="bold", ha="right", va="bottom")

    # c：浮力和最大拉力
    ax = fig.add_axes([0.725, 0.585, 0.260, 0.330])
    order = [one for one in starts if one["set"] != "exam"] + [one for one in starts if one["set"] == "exam"]
    at = np.arange(1, len(order) + 1)
    pull = lambda one, toward: one["pull_pN"][one["toward_deg"].index(toward)] / 1000
    ax.plot(at, [one["buoyancy_pN"] / 1000 for one in order], "o", ms=3.2, mfc=ALL, mec="none", label="Buoyancy")
    ax.plot(at, [pull(one, ALONG_DEG) for one in order], "^", ms=3.4, mfc="none", mec="#009E73", mew=0.8, label="Largest pull along the channel")
    ax.plot(at, [pull(one, ACROSS_DEG) for one in order], "v", ms=3.4, mfc="none", mec="#CC79A7", mew=0.8, label="Largest pull across the channel")
    ax.axvline(sum(one["set"] != "exam" for one in order) + 0.5, color="#B0B0B0", lw=0.5, ls=":")
    ax.set_xlim(0.3, len(order) + 0.7)
    ax.set_ylim(0, 7.6)
    ax.set_xticks([1, 4, 8, 12, 16])
    ax.set_xlabel("Start (1–12 training, 13–16 test)")
    ax.set_ylabel("Force (nN)")
    ax.legend(loc="upper left", handletextpad=0.2, borderaxespad=0.1, labelspacing=0.25)
    style.letter(ax, "c", dx=-0.13)

    # d：离线扫描，平放的 12 条任务
    ax = fig.add_axes([0.065, 0.095, 0.245, 0.330])
    flat = scan["flat"]
    for colour, seed in zip(style.CLUMP_COLOURS, sorted(name for name in flat if name != "all")):
        one = flat[seed]
        ax.plot(one["wall_given"], one["median_position_error_um"], color=colour, lw=0.9)
        ax.plot([one["own"]], [np.interp(one["own"], one["wall_given"], one["median_position_error_um"])], "o", ms=4.0, mfc="white", mec=colour, mew=0.9, zorder=4)
    ax.plot(flat["all"]["wall_given"], flat["all"]["median_position_error_um"], color=ALL, lw=1.3)
    ax.set_xlim(-0.04, 1.54)
    ax.set_ylim(0, 10.5)
    ax.set_xlabel("Wall-correction strength given to the model")
    ax.set_ylabel("Median position error (µm)")
    ax.legend(handles=[Line2D([], [], color=ALL, lw=1.3, label="12 flat tasks together"), Line2D([], [], color="#7A7A7A", lw=0.9, label="One test cluster each"),
                       Line2D([], [], marker="o", ms=4.0, mfc="white", mec="#7A7A7A", mew=0.9, ls="none", label="Its true strength")],
              loc="upper right", handletextpad=0.4, borderaxespad=0.1, labelspacing=0.25)
    style.letter(ax, "d", dx=-0.17)

    # e：离线扫描，血管里的试走
    ax = fig.add_axes([0.395, 0.095, 0.245, 0.330])
    trial = scan["w1"]
    seed = next(name for name in trial if name != "all")
    ax.plot(trial[seed]["wall_given"], trial[seed]["median_position_error_um"], color=ALL, lw=1.3)
    ax.axvline(trial[seed]["own"], color="#222222", lw=0.6, ls=":")
    ax.axvline(trial[seed]["as_in_vessel"], color="#222222", lw=0.6, ls="--")
    ax.set_xlim(-0.04, 1.54)
    ax.set_ylim(0, 15.5)
    ax.set_xlabel("Wall-correction strength given to the model")
    ax.set_ylabel("Median position error (µm)")
    ax.text(trial[seed]["own"] + 0.025, 0.4, "In the run record", rotation=90, ha="left", va="bottom")
    ax.text(trial[seed]["as_in_vessel"] + 0.025, 0.4, "Matching the vessel", rotation=90, ha="left", va="bottom")
    ax.text(trial[seed]["own"] + 0.06, 15.2, "22-step trial in the vessel", ha="left", va="top")
    style.letter(ax, "e", dx=-0.17)

    # f：相邻三角面法向的夹角
    ax = fig.add_axes([0.725, 0.095, 0.260, 0.330])
    ax.vlines(facets["route_mm"], 0, facets["angle_deg"], color=ALL, lw=0.6)
    ax.plot(facets["route_mm"], facets["angle_deg"], "o", ms=1.8, mfc=ALL, mec="none")
    ax.set_xlim(-0.2, float(facets["route_mm"].max()) + 0.4)
    ax.set_ylim(0, 16.5)
    ax.set_xlabel("Position along the route on the vessel top (mm)")
    ax.set_ylabel("Turn of the wall normal between\nneighbouring facets (°)")
    style.letter(ax, "f", dx=-0.15)
    style.save(fig, out_dir, "fig_thrust_inputs")


def lines(out_dir, name, line_json, reference_json=None):
    use_style()
    made, each = json.loads(Path(line_json).read_text()), np.load(Path(line_json).with_suffix(".npz"))
    reference = json.loads(Path(reference_json).read_text())["slopes"] if reference_json else None
    true, said = ((each[key] * each["way"]).sum(axis=1) for key in ("true_move_um", "said_move_um"))
    large = each["used"] & (each["start_seed"] >= LARGE_FROM)
    slow = np.where(each["slow_factor"] < made["slow_split"], SLOW[0][0], SLOW[1][0])
    height_mm = 116.0
    side = 0.138                                                      # 每格是正方形：宽占整版的这么多
    tall = side * 183.0 / height_mm
    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, height_mm * MM))
    for row, (group, title) in enumerate(SLOW):
        bottom = 0.580 - 0.495 * row
        fig.text(0.072, bottom + tall + 0.132, title, ha="left", va="bottom", fontweight="bold")
        for column, (kind, label, _) in enumerate(KINDS[:5]):
            ax = fig.add_axes([0.072 + 0.188 * column, bottom, side, tall])
            cell, keep = made["cells"][f"{kind}/{group}"], large & (each["kind"] == kind) & (slow == group)
            x, y = true[keep], said[keep]
            if len(x):
                low, high = np.percentile(np.concatenate([x, y]), [1, 99])
                low, high = low - 0.1 * (high - low) - 1.0, high + 0.1 * (high - low) + 1.0
                shown = (x >= low) & (x <= high) & (y >= low) & (y <= high)
                ax.plot(x[shown], y[shown], "o", ms=1.6, mfc=TRAINING, mec="none", alpha=0.35, rasterized=True, zorder=2)
                ax.plot([low, high], [low, high], color="#8C8C8C", lw=0.6, ls="--", zorder=3)
                if cell["slope"] is not None:
                    ax.plot([low, high], [cell["slope"] * low + cell["intercept_um"], cell["slope"] * high + cell["intercept_um"]], color=ALL, lw=0.9, zorder=4)
                ax.set_xlim(low, high)
                ax.set_ylim(low, high)
                note = f"slope {cell['slope']:.2f}" if cell["slope"] is not None else "slope –"
                if reference is not None and reference[f"{kind}/{group}"] is not None:
                    note += f"\nearlier model {reference[f'{kind}/{group}']:.2f}"
                note += f"\nn = {cell['samples']:,}" + (f" ({int((~shown).sum()):,} off scale)" if (~shown).any() else "")
                ax.locator_params(nbins=3)
            else:
                note = "no samples"
                ax.set_xticks([])
                ax.set_yticks([])
            # 这一格的名字和几个数写在格子上方，不压在点上
            ax.text(0.0, 1.04, f"{label}\n{note}", transform=ax.transAxes, ha="left", va="bottom", linespacing=1.2)
            if row == 1:
                ax.set_xlabel("Measured move (µm)")
            if column == 0:
                ax.set_ylabel("Model's move (µm)")
    style.save(fig, out_dir, f"fig_thrust_{name}")


def estimate(out_dir, estimate_json):
    use_style()
    made, each = json.loads(Path(estimate_json).read_text()), np.load(Path(estimate_json).with_suffix(".npz"))
    steps = sorted(int(count) for count in made["by_steps"])
    of = lambda kind, key: [made["by_steps"][str(count)]["by_kind"][kind][key] for count in steps]
    last, pits = steps[-1], each["kind"] != "all_off"
    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 124.0 * MM))
    column = lambda k: 0.075 + 0.332 * k

    # 对用了前几步：a、b 减慢倍数，d、e 自由漂移
    panels = (("a", "slow_factor_ratio_median", "Estimated ÷ true slow-down factor,\nmedian", 0, 0.585),
              ("b", "slow_factor_within_1p5", "Share of forks with the slow-down\nfactor within ×1.5 of the truth", 1, 0.585),
              ("d", "free_error_um_median", "Median free-drift error (µm per step)", 0, 0.090),
              ("e", "free_within_20_percent", "Share of forks with the free drift\nwithin 20 % of the truth", 1, 0.090))
    for letter, key, label, k, bottom in panels:
        ax = fig.add_axes([column(k), bottom, 0.240, 0.330])
        for kind, name, colour in KINDS:
            values = np.array(of(kind, key), float)
            if np.isfinite(values).any():
                ax.plot(steps, values, "-o", color=colour, ms=3.0, lw=0.9, label=name)
        if letter == "a":
            ax.set_yscale("log")
            ax.axhline(1.0, color="#222222", lw=0.6, ls=":")
            ax.set_ylim(0.4, 16.0)
            ax.set_yticks([0.5, 1, 2, 5, 10])
            ax.set_yticklabels(["0.5", "1", "2", "5", "10"])
            ax.set_yticks([], minor=True)
            handles, labels = ax.get_legend_handles_labels()
        elif letter == "d":
            size = [made["by_steps"][str(count)]["every"]["free_true_um_median"] for count in steps]
            mark, = ax.plot(steps, size, color="#8C8C8C", lw=0.8, ls="--")
            ax.set_yscale("log")                                                       # 误差从零点几微米到上万微米，线性的轴上只看得见最大的一条
            ax.set_ylim(0.2, 60000.0)
            ax.set_yticks([1, 10, 100, 1000, 10000])
            ax.set_yticklabels(["1", "10", "100", "1,000", "10,000"])
            ax.set_yticks([], minor=True)
            ax.legend([mark], ["Median size of the true free drift"], loc="upper right", handlelength=1.6, borderaxespad=0.1)
        else:
            ax.set_ylim(-0.03, 1.03)
        ax.set_xticks(steps)
        ax.set_xlim(0.6, steps[-1] + 0.4)
        ax.set_xlabel("Steps used for the estimate")
        ax.set_ylabel(label)
        style.letter(ax, letter, dx=-0.21)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=6, handletextpad=0.4, columnspacing=1.2)

    # c：用 6 步时每条带坑的分叉，减慢倍数
    grid = np.array(made["slow_factors"])
    to_factor = lambda wall: np.interp(wall, made["walls"], grid)
    ax = fig.add_axes([column(2), 0.585, 0.240, 0.330])
    jitter = np.random.default_rng(0).uniform(-0.02, 0.02, int(pits.sum()))        # 估计只取格点上的值：纵向抖开一点才看得出有几条
    for kind, name, colour in KINDS:
        mine = each["kind"][pits] == kind
        ax.plot(to_factor(each["wall_true"][pits][mine]), to_factor(each[f"wall_{last}"][pits][mine]) * np.exp(jitter[mine]), "o", ms=2.0, mfc=colour, mec="none",
                alpha=0.5, rasterized=True)
    ax.plot([grid[0], grid[-1]], [grid[0], grid[-1]], color="#222222", lw=0.6, ls="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_ticks([1, 2, 5, 10])
        axis.set_ticklabels(["1", "2", "5", "10"])
        axis.set_ticks([], minor=True)
    ax.set_xlabel("True wall slow-down factor")
    ax.set_ylabel(f"Estimate from {last} steps")
    style.letter(ax, "c", dx=-0.17)

    # f：用 6 步时每条带坑的分叉，自由漂移
    ax = fig.add_axes([column(2), 0.090, 0.240, 0.330])
    true, said = each["free_true_um"][pits], each[f"free_um_{last}"][pits]
    reach = float(np.percentile(np.abs(true), 99)) * 1.15 + 5.0
    for k, (name, marker, colour) in enumerate((("Along the channel", "o", "#222222"), ("Across the channel", "s", "#CC79A7"))):
        ax.plot(true[:, k], np.clip(said[:, k], -reach, reach), marker, ms=2.0, mfc=colour, mec="none", alpha=0.5, rasterized=True, label=name)
    ax.plot([-reach, reach], [-reach, reach], color="#222222", lw=0.6, ls="--")
    ax.set_xlim(-reach, reach)
    ax.set_ylim(-reach, reach)
    ax.set_xlabel("True free drift (µm per step)")
    ax.set_ylabel(f"Estimate from {last} steps\n(µm per step)")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), handletextpad=0.2, borderaxespad=0.2, labelspacing=0.2, markerscale=1.6)
    style.letter(ax, "f", dx=-0.17)
    style.save(fig, out_dir, "fig_thrust_estimate")


if __name__ == "__main__":
    dict(inputs=inputs, lines=lines, estimate=estimate)[sys.argv[1]](*sys.argv[2:])
