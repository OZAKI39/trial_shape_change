"""分叉检验的图（“控制器的改动清单（第一轮）”，README 第 48 节）。图上的字是英文（泡泡团写 cluster，喇叭写 transducer）。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境；不需要 PyTorch）：
    python -m worldmodel.figures.fork_test results   OUT_DIR TEST_DIR
    python -m worldmodel.figures.fork_test cases     OUT_DIR TEST_DIR STATES_JSON DATA_DIR
    python -m worldmodel.figures.fork_test direction OUT_DIR STATES_JSON DATA_DIR [STATE]
TEST_DIR：planner/fork_test.py score 写了 FORK_TEST.json、FORK_TEST.npz 的文件夹；STATES_JSON：planner/fork_states.py 写的清单；
DATA_DIR：分叉的那一批（runs/ 里是每个分叉的文件夹）。

results   OUT_DIR/fig_fork_test（PNG + PDF；183 毫米宽，四格）：
    a  每种变形的候选保持几步以后真实的整段变化（ln(长 ÷ 宽) 的变化；只画撑到最后一步的分叉），长的、圆的起点分开，
       横线 = 这一组的中位数；虚线 = 算“变长”“变圆”的界线（FORK_TEST.json 的 level_edges 的第一个）
    b  模型说的整段变化对真实的，一个分叉一个点（变形的候选里模型有答案、真实里也撑到了的），模型挑中的标出来
    c  四种挑法的成功率（变长、变圆各一组），竖线 = 95 % 范围
    d  搬运：四种挑法第 1 步朝目标方向走的距离，竖线 = 95 % 范围
cases     OUT_DIR/fig_fork_case（PNG + PDF）和 OUT_DIR/FORK_CASES.json：长的、圆的起点各一个（面积最接近那一类起点的中位数的），
    每个起点两排小格：分叉那一刻的画面，和 14 个候选的画面（不加噪声的相机画面，每格同样大、都以分叉那一刻团的中心为中心，
    十字 = 那个中心）。变形的 10 个候选画保持几步以后的，每格下面写真实的、模型说的整段变化，没撑到最后一步的写出来，模型为“变长”
    “变圆”挑中的加橙色的框；搬运的 4 个候选保持几步以后团已经挪出这一格，画第 1 步以后的（格里注明），下面写第 1 步朝对准的方向
    走了几微米（真实的、模型说的）。
direction OUT_DIR/fig_fork_direction（PNG + PDF）：核对线形声阱的方向。一个明显拉长的起点（不写 STATE 时取长的起点里 ln(长 ÷ 宽)
    最大的那个），底色 = 候选 0 在分叉那一步的声压幅值（这个分叉的 knobs.npz 里那一步的旋钮），圆点 = 粒子，实线 = 团的长轴
    （样本里的 angle_deg），虚线 = 这一对喇叭的零线（垂直于它们的连线）。候选 0 的零线应当顺着团的长轴。
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import EllipseCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..datagen import camera, helmet
from ..datagen.generate import FORK_STRIDE
from . import style
from .objective import FIELD_MAP
from .pairs import LEGEND_ALPHA, pressure_map
from .runs import Run

HERE = Path(__file__).resolve().parents[2]
INK, GREY = "#2B2B2B", "#9A9A9A"
STARTS = dict(long=("#D55E00", "Long start"), round=("#56B4E9", "Round start"))                    # 长的、圆的起点各一种颜色
WAYS = dict(random=("#9A9A9A", "Random candidate"), hand=("#0072B2", "Fixed rule"), model=("#E69F00", "Model's pick"),
            best=("#009E73", "Best in hindsight"))                                                   # 四种挑法
PICK = "#E66100"                                                                                     # 模型挑中的候选（同例子动画里预测的颜色）
GOALS = dict(longer="Make longer", rounder="Make rounder")
AIM_WAYS = {"across +": (0.0, 1.0), "along +": (1.0, 0.0), "across -": (0.0, -1.0), "along -": (-1.0, 0.0)}   # 搬运的候选对准点偏向哪边（沿、横）


def trap_words(one, short=False):
    """一个候选的英文名字（清单的 candidates 里的一项）。short：写成两行、不带 trap 这个词（a 格的横轴用）。"""
    pairs = {1: "one pair", 2: "two pairs", 3: "three pairs"}[one["pairs"]]
    what = f"Line {one['turn_deg']}°" if one["trap"] == "line" else "Point"
    if "aim" in one:
        return f"Point, aimed {one['aim']}"
    return f"{what}\n{pairs}" if short else f"{what}, {pairs}"


def results(out_dir, test_dir):
    style.use_arial()
    record = json.loads((Path(test_dir) / "FORK_TEST.json").read_text())
    made = np.load(Path(test_dir) / "FORK_TEST.npz")
    listed = json.loads((HERE / record["states_json"]).read_text())["candidates"]
    t, long = record["config"]["test"], made["long"]
    column = {int(candidate): k for k, candidate in enumerate(made["candidates"])}
    shape_columns = [column[c] for c in t["shape_candidates"]]
    steps, edge = record["config"]["hold"]["steps"], record["level_edges"][0]

    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 5.3))
    grid = fig.add_gridspec(2, 3, left=0.075, right=0.985, top=0.95, bottom=0.085, hspace=0.62, wspace=0.42, height_ratios=(1.0, 1.0))
    a, b, c, d = fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1]), fig.add_subplot(grid[1, 2])

    # a：每种候选真实的整段变化
    jitter = np.random.default_rng(0)
    for place, k in enumerate(shape_columns):
        for shift, (kind, keep) in zip((-0.19, 0.19), (("long", long), ("round", ~long))):
            values = made["true_change_ln"][keep, k]
            values = values[~np.isnan(values)]
            a.plot(place + shift + jitter.uniform(-0.12, 0.12, len(values)), values, "o", ms=1.9, mec="none", color=STARTS[kind][0], alpha=0.55)
            a.plot([place + shift - 0.16, place + shift + 0.16], [np.median(values)] * 2, color=INK, lw=1.1, solid_capstyle="butt")
    for level in (-edge, edge):
        a.axhline(level, color=GREY, lw=0.5, ls=(0, (4, 3)), zorder=0)
    a.axhline(0.0, color=GREY, lw=0.4, zorder=0)
    a.set_xticks(range(len(shape_columns)), [trap_words(listed[c], short=True) for c in t["shape_candidates"]])
    a.set_xlim(-0.6, len(shape_columns) - 0.4)
    a.set_ylabel(f"Change in ln(length/width)\nafter {steps} steps (simulator)")
    a.legend(handles=[Line2D([], [], marker="o", ls="", ms=3, mec="none", color=colour, label=f"{words} (n = {int(keep.sum())} states)")
                      for (colour, words), keep in zip(STARTS.values(), (long, ~long))]
             + [Line2D([], [], color=INK, lw=1.1, label="Median"), Line2D([], [], color=GREY, lw=0.5, ls=(0, (4, 3)), label=f"±{edge:.2f}: counted as longer / rounder")],
             loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=4, columnspacing=1.6, handletextpad=0.5)
    style.letter(a, "a", dx=-0.045, dy=1.06)

    # b：模型说的对真实的
    said, true = made["model_change_ln"][:, shape_columns], made["true_change_ln"][:, shape_columns]
    both = ~np.isnan(said) & ~np.isnan(true)
    b.plot(said[both], true[both], "o", ms=1.7, mec="none", color=GREY, alpha=0.6, zorder=1)
    span = [float(min(said[both].min(), true[both].min())) - 0.08, float(max(said[both].max(), true[both].max())) + 0.08]
    b.plot(span, span, color=INK, lw=0.5, zorder=0)
    for goal, marker in (("longer", "^"), ("rounder", "v")):
        pick = made[f"pick_{goal}"]
        keep = (pick >= 0) & (long if goal == "rounder" else np.ones(len(long), bool))
        at = np.flatnonzero(keep), np.array([column[int(p)] for p in pick[keep]], int)
        b.plot(made["model_change_ln"][at], made["true_change_ln"][at], marker, ms=3.1, mfc=PICK, mec=INK, mew=0.3, ls="", zorder=2)
    b.set_xlim(span)
    b.set_ylim(span)
    b.set_aspect("equal")
    b.set_xlabel(f"Model: change in ln(length/width), {steps} steps")
    b.set_ylabel("Simulator")
    b.legend(handles=[Line2D([], [], marker="o", ls="", ms=2.6, mec="none", color=GREY, label=f"Every candidate (n = {int(both.sum())})"),
                      Line2D([], [], marker="^", ls="", ms=3.1, mfc=PICK, mec=INK, mew=0.3, label="Picked to make longer"),
                      Line2D([], [], marker="v", ls="", ms=3.1, mfc=PICK, mec=INK, mew=0.3, label="Picked to make rounder")],
             loc="upper center", bbox_to_anchor=(0.5, 1.33), ncol=1, labelspacing=0.3, handletextpad=0.4)
    style.letter(b, "b", dx=-0.2, dy=1.06)

    # c：四种挑法的成功率
    width = 0.19
    for g, goal in enumerate(GOALS):
        for w, (way, (colour, _)) in enumerate(WAYS.items()):
            one = record["goals"][goal][way]
            x = g + (w - 1.5) * width
            c.bar(x, one["value"], width * 0.86, color=colour)
            c.plot([x, x], [one["low"], one["high"]], color=INK, lw=0.6)
            c.text(x, one["high"] + 0.025, f"{100 * one['value']:.0f}", ha="center", va="bottom", fontsize=5.5, color=INK)
    c.set_xticks(range(len(GOALS)), [f"{words}\n(n = {record['goals'][goal]['states']} states)" for goal, words in GOALS.items()])
    c.set_ylim(0, 1.12)
    c.set_yticks(np.arange(0, 1.01, 0.25), [f"{v:.0f}" for v in np.arange(0, 101, 25)])
    c.set_ylabel("Successful states (%)")
    c.legend(handles=[Patch(color=colour, label=words) for colour, words in WAYS.values()], loc="upper center", bbox_to_anchor=(0.5, 1.33), ncol=2,
             columnspacing=1.2, handlelength=1.0, handletextpad=0.4, labelspacing=0.3)
    style.letter(c, "c", dx=-0.2, dy=1.06)

    # d：搬运，第 1 步朝目标方向走的距离
    for w, (way, (colour, _)) in enumerate(WAYS.items()):
        one = record["move"][way]
        d.bar(w, one["value"], 0.62, color=colour)
        d.plot([w, w], [one["low"], one["high"]], color=INK, lw=0.6)
        d.text(w, one["high"] + 0.6, f"{one['value']:.1f}", ha="center", va="bottom", fontsize=5.5, color=INK)
    d.axhline(0.0, color=INK, lw=0.4)
    d.set_xticks(range(len(WAYS)), ["Random", "Fixed\nrule", "Model", "Best in\nhindsight"])
    d.set_ylabel("First step toward the target (µm)")
    d.set_title(f"Move the cluster\n(n = {record['move']['states']} states × {record['move']['directions']} target directions)", fontsize=6, pad=12, linespacing=1.2)
    style.letter(d, "d", dx=-0.2, dy=1.06)
    style.save(fig, out_dir, "fig_fork_test")
    plt.close(fig)


def cropped(run, frame, centre_um, half_um):
    """这条运行第 frame 张画面不加噪声的样子，只留以 centre_um（沿、横，微米）为中心、边长 2 × half_um 的方块（行 × 列的灰度）。"""
    picture = camera.clean_picture(run.positions_m[frame].astype(float), run.radii_m, run.view_centre_y_m, run.camera)
    rows, cols = run.camera["shape_px"]
    um = run.camera["um_per_px"]
    col = int(round((centre_um[0] - run.view_centre_y_m * 1e6) / um + cols / 2))
    row = int(round(centre_um[1] / um + rows / 2))
    half = int(round(half_um / um))
    padded = np.pad(picture, half, constant_values=run.camera["background_grey"])       # 方块伸到画面外面的部分按背景画
    return padded[row:row + 2 * half, col:col + 2 * half]


def cases(out_dir, test_dir, states_json, data_dir):
    style.use_arial()
    record = json.loads((Path(test_dir) / "FORK_TEST.json").read_text())
    made = np.load(Path(test_dir) / "FORK_TEST.npz")
    listed = json.loads(Path(states_json).read_text())
    states, steps = listed["states"], listed["hold"]["steps"]
    column = {int(candidate): k for k, candidate in enumerate(made["candidates"])}
    old = np.load(Path(listed["config"]["states"]["data_dir"]) / listed["config"]["states"]["sample_file"])
    chosen = []
    for kind in (True, False):                                           # 长的、圆的起点各一个：面积最接近这一类的中位数的
        mine = [one for one in states if one["long"] == kind]
        middle = np.median([one["area_um2"] for one in mine])
        chosen.append(min(mine, key=lambda one: abs(one["area_um2"] - middle)))

    columns, cell = 8, style.PAGE_WIDTH_IN / 8
    fig, axes = plt.subplots(4, columns, figsize=(style.PAGE_WIDTH_IN, 4 * cell * 1.4))
    fig.subplots_adjust(left=0.004, right=0.996, top=0.955, bottom=0.06, wspace=0.05, hspace=0.62)
    notes = []
    for block, one in enumerate(chosen):
        state, row = one["state"], one["row"]
        centre = old["before"][row, 0, :2]
        half_um = max(0.75 * float(old["before"][row, 0, 3]), 55.0) + listed["config"]["hold"]["aim_offset_um"] + 25.0
        cells = axes[2 * block:2 * block + 2].ravel()
        picks = {goal: int(made[f"pick_{goal}"][state]) for goal in GOALS}
        note = dict(state=state, seed=one["seed"], step=one["step"], long=one["long"], area_um2=one["area_um2"], half_window_um=half_um, picks=picks, candidates=[])
        for k, ax in enumerate(cells):
            ax.set_xticks([])
            ax.set_yticks([])
            if k == len(cells) - 1:                                       # 最后一格放图例
                ax.axis("off")
                continue
            candidate = max(k - 1, 0)
            aimed = listed["candidates"][candidate].get("aim")           # 搬运的候选：对准点偏向哪边
            run = Run(Path(data_dir) / "runs" / f"run_{one['seed'] + FORK_STRIDE * (candidate + 1):06d}")
            last = min((one["step"] + (1 if aimed else steps)) * run.frames_per_step, len(run.positions_m) - 1)
            frame = one["step"] * run.frames_per_step if k == 0 else last
            ax.imshow(cropped(run, frame, centre, half_um), cmap="gray", vmin=0, vmax=255, extent=(-half_um, half_um, half_um, -half_um), interpolation="bilinear")
            ax.plot(0, 0, "+", ms=3.5, mew=0.4, color="#FFFFFF")
            for side in ax.spines.values():
                side.set_visible(True)
                side.set_linewidth(0.4)
            if k == 0:
                ax.set_title(f"Start: run {one['seed']}, step {one['step'] + 1}", fontsize=5.5, pad=2.5)
                ax.plot([-half_um * 0.86, -half_um * 0.86 + 50], [half_um * 0.84] * 2, color="#FFFFFF", lw=1.2, solid_capstyle="butt")
                ax.text(-half_um * 0.86 + 25, half_um * 0.78, "50 µm", color="#FFFFFF", fontsize=5, ha="center", va="bottom")
                ax.set_xlabel(f"ln(length/width) = {one['ratio_ln']:.2f}", fontsize=5.5, labelpad=2)
                continue
            col = column[candidate]
            true, said, kept = float(made["true_change_ln"][state, col]), float(made["model_change_ln"][state, col]), bool(made["survived"][state, col])
            ax.set_title(trap_words(listed["candidates"][candidate]), fontsize=5.5, pad=2.5)
            if aimed:
                went, told = (float(made[name][state, col] @ np.array(AIM_WAYS[aimed])) for name in ("true_move_first_um", "model_move_first_um"))
                ax.set_xlabel((f"Simulator {went:+.0f} µm" if np.isfinite(went) else "Simulator: cluster gone") + "\n"
                              + (f"Model {told:+.0f} µm" if np.isfinite(told) else "Model: no answer"), fontsize=5.5, labelpad=2, linespacing=1.15)
                ax.text(0.5, 0.96, "after 1 step", transform=ax.transAxes, ha="center", va="top", fontsize=5, color=INK,
                        bbox=dict(boxstyle="square,pad=0.2", facecolor="white", alpha=LEGEND_ALPHA, edgecolor="none"))
                note["candidates"].append(dict(candidate=candidate, aim=aimed, toward_aim_first_step_um=went if np.isfinite(went) else None,
                                               model_toward_aim_first_step_um=told if np.isfinite(told) else None, frame=int(last)))
                continue
            first = f"Simulator {true:+.2f}" if kept else f"Simulator: not kept {steps} steps"
            ax.set_xlabel(first + "\n" + (f"Model {said:+.2f}" if np.isfinite(said) else "Model: no answer"), fontsize=5.5, labelpad=2, linespacing=1.15)
            picked = [goal for goal, pick in picks.items() if pick == candidate and (goal == "longer" or one["long"])]
            if picked:
                for side in ax.spines.values():
                    side.set_color(PICK)
                    side.set_linewidth(1.3)
                ax.text(0.5, 0.96, " and ".join(f"picked: {goal}" for goal in picked), transform=ax.transAxes, ha="center", va="top", fontsize=5, color=INK,
                        bbox=dict(boxstyle="square,pad=0.2", facecolor="white", alpha=LEGEND_ALPHA, edgecolor="none"))
            note["candidates"].append(dict(candidate=candidate, survived=kept, true_change_ln=true if kept else None, model_change_ln=said if np.isfinite(said) else None,
                                           picked=picked, frame=int(last)))
        cells[-1].legend(handles=[Patch(facecolor="none", edgecolor=PICK, lw=1.3, label="Model's pick"),
                                  Line2D([], [], marker="+", ls="", ms=3.5, mew=0.4, color=INK, label="Cluster centre\nat the start")],
                         loc="center", fontsize=5.5, handlelength=1.0, handletextpad=0.5, labelspacing=0.7, borderpad=0.0,
                         title=f"{'Long' if one['long'] else 'Round'} start\n\nShape traps: after\n{steps} steps, change in\nln(length/width)\n\nAimed traps: after\n1 step, move toward\nthe aim", title_fontsize=5.5)
        notes.append(note)
    style.save(fig, out_dir, "fig_fork_case")
    plt.close(fig)
    (Path(out_dir) / "FORK_CASES.json").write_text(json.dumps(dict(rule="长的、圆的起点各一个：面积最接近这一类起点的中位数的", cases=notes), indent=1, ensure_ascii=False) + "\n")


def direction(out_dir, states_json, data_dir, state=None):
    style.use_arial()
    listed = json.loads(Path(states_json).read_text())
    one = listed["states"][int(state)] if state is not None else max((s for s in listed["states"] if s["long"]), key=lambda s: s["ratio_ln"])
    run = Run(Path(data_dir) / "runs" / f"run_{one['seed'] + FORK_STRIDE:06d}")                       # 候选 0 的分叉
    old = np.load(Path(listed["config"]["states"]["data_dir"]) / listed["config"]["states"]["sample_file"])
    centre, length = old["before"][one["row"], 0, :2], float(old["before"][one["row"], 0, 3])
    half = max(0.9 * length, 90.0)
    n, frame = one["step"], one["step"] * run.frames_per_step
    discs = helmet.load_discs(HERE / run.cfg["helmet"]["file"])
    along, across = centre[0] + np.linspace(-half, half, 161), centre[1] + np.linspace(-half, half, 161)
    amplitude = run.knobs["amplitude_Pa_eq"][n]
    field = pressure_map(discs, np.flatnonzero(amplitude > 0), float(run.knobs["tone_Hz"][n]), amplitude, run.knobs["timing_rad"][n], along, across,
                         float(np.nanmedian(run.positions_m[frame, :, 2]))) / 1e3

    fig, ax = plt.subplots(figsize=(3.5, 3.25))
    fig.subplots_adjust(left=0.15, right=0.86, top=0.9, bottom=0.14)
    image = ax.imshow(field, cmap=FIELD_MAP, vmin=0, extent=(along[0], along[-1], across[-1], across[0]), interpolation="bilinear", zorder=0)
    here = np.isfinite(run.positions_m[frame, :, 0])
    ax.add_collection(EllipseCollection(2e6 * run.radii_m[here], 2e6 * run.radii_m[here], 0, units="xy", offsets=1e6 * run.positions_m[frame][here][:, [1, 0]],
                                        transOffset=ax.transData, facecolors="#0072B2", edgecolors="none", alpha=0.85, zorder=2))
    turn = np.radians(one["angle_deg"])
    axis = np.array(listed["pair_axes"][one["candidates"][0]["trap_pair"]])                           # 这一对喇叭的连线（横、沿）
    reach = np.array([-1.0, 1.0]) * 0.6 * half                                                       # 两条线画多长（不伸到图例下面）
    ax.plot(centre[0] + reach * np.cos(turn), centre[1] + reach * np.sin(turn), color=INK, lw=0.9, zorder=3, label="Long axis of the cluster")
    ax.plot(centre[0] + reach * axis[0], centre[1] - reach * axis[1], color=INK, lw=0.9, ls=(0, (4, 3)), zorder=3, label="Zero-pressure line of the pair")
    ax.set_xlim(along[0], along[-1])
    ax.set_ylim(across[-1], across[0])
    ax.set_aspect("equal")
    ax.set_xlabel("Along the channel (µm)")
    ax.set_ylabel("Across the channel (µm)")
    ax.set_title(f"Run {one['seed']}, step {n + 1}: line trap, one pair, 0° ({run.knobs['tone_Hz'][n] / 1e6:.2f} MHz)", fontsize=6.5, pad=4)
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.98), frameon=True, framealpha=LEGEND_ALPHA, facecolor="white", edgecolor="none", fancybox=False,
              handlelength=1.8, borderaxespad=0.0)
    bar = fig.colorbar(image, cax=fig.add_axes([0.885, 0.14, 0.022, 0.76]))
    bar.set_label("Pressure amplitude (kPa)")
    bar.outline.set_linewidth(0.4)
    style.save(fig, out_dir, "fig_fork_direction")
    plt.close(fig)
    gap = float(np.degrees(np.arccos(min(1.0, abs(np.array([np.sin(turn), np.cos(turn)]) @ np.array([-axis[1], axis[0]]))))))
    print(json.dumps(dict(state=one["state"], seed=one["seed"], step=n, ratio_ln=one["ratio_ln"], angle_deg=one["angle_deg"], zero_pair=one["zero_pair"],
                          zero_line_to_long_axis_deg=gap)))


if __name__ == "__main__":
    dict(results=results, cases=cases, direction=direction)[sys.argv[1]](*sys.argv[2:])
