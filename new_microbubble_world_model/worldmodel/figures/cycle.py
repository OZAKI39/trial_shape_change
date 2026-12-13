"""“弄松 → 压”循环测试（planner/cycle.py）和它的参数扫描：图、动画和数。

用法（在本工程根目录，用仿真器的环境，PYTHONPATH 同造样本时一样）：
    python -m worldmodel.figures.cycle case DATA_DIR CYCLE_DIR OUT_DIR [no]    循环测试：fig_cycle_case、cycle_case.mp4、CYCLE_TEST.json
    python -m worldmodel.figures.cycle scan DATA_DIR SCAN_DIR OUT_DIR [no]     参数扫描：fig_cycle_scan、cycle_scan.mp4、CYCLE_SCAN.json
    python -m worldmodel.figures.cycle extend DATA_DIR SCAN_DIR OUT_DIR [no|yes [MOVIE_DIR]]
                                                                              第二轮扫描：fig_cycle_extend、fig_cycle_extend_course、
                                                                              cycle_extend.mp4、CYCLE_EXTEND.json
    python -m worldmodel.figures.cycle gentle DATA_DIR CYCLE_DIR OUT_DIR [no]  大团“多弄松几步、每步轻一点”：fig_cycle_gentle、cycle_gentle.mp4、
                                                                              CYCLE_GENTLE.json
    python -m worldmodel.figures.cycle body DATA_DIR BODY_DIR OUT_DIR no|yes SCAN_DIR [MOVIE_DIR]
                                                                              “整团阻力”下重算的那一行（configs/cycle_body.json）和第二轮扫描
                                                                              SCAN_DIR 里同一行（每个粒子各受各的阻力）对照：fig_cycle_body、
                                                                              cycle_body.mp4、CYCLE_BODY.json。动画里“每个粒子各受各的”那两格
                                                                              从 MOVIE_DIR 取（那里才有每一次的粒子位置；不写 = SCAN_DIR）
写 no = 不做动画（这时不用把每一次的 outcome.npz、measured.npz 取回来，只要 CYCLED.npz、PLANS.json）。
MOVIE_DIR（只有 extend 认）= 另外又算了一遍的那些次所在的文件夹（同一份 PLANS，planner/cycle.py run 的 ONLY；里面要有 CYCLED.npz）。
    动画从它里面挑、用它的数画；JSON 里另记这些次和 SCAN_DIR 里同一次的差别（recomputed）。不写就都用 SCAN_DIR 里的。
第二轮扫描只用“每个起点的每一组都算过了”的那几档大小（CYCLED.npz 的 have）；还没算完的那一档不画、不进表，JSON 里记着它还差几次。

几个量（都从 CYCLED.npz 里每张画面量到的数来，只量相机画面里的主体）：
    长宽比     沿垂直方向的大小 ÷ 沿头一对连线的大小，再除以起点时的值。头一对的线形声阱把团往它的零线上压，这个数该大于 1；
               换成垂直那一对的线形声阱以后该小于 1
    来回的幅度  100 × [ln（头一个线形声阱结束时的长宽比）− ln（最后一个垂直方向的线形声阱结束时的长宽比）]：团先朝一个方向变窄、
               再朝垂直的方向变窄，两次合起来变了百分之几。不动的团是 0
    没散       最后一张画面里，相机画面里装着主要的团最多的那个团还装着它不少于 95 % 的泡（同 planner/loosen.py 的 WHOLE）
    量的时候没散  量长宽比的两个时刻（头一个线形声阱结束、最后一个垂直方向的线形声阱结束）都没散。散着的时候主体只是最大的那一块，
               量到的不是整个团的形状，所以扫描里“两个方向都明显变窄”、扫描图的颜色、挑配法都只认量的时候没散的那些次
    一眼看得出  长宽比变到起点的 OBVIOUS（1.5）倍以上（垂直方向的线形声阱是 1.5 分之一以下），那一刻相机看团又没散。
               第二轮扫描用它（上一轮“明显”的标准是变一成，CLEAR）

fig_cycle_case（循环测试；线 = 中位数，色带 = 上下四分位；蓝 = 弄松的，灰 = 不弄松的对照）：
    a   每个粒子挨着几个邻居随时间；红色的竖条 = 弄松的那一步
    b   长宽比随时间
    c   每一次计算一个点：横 = 头一个线形声阱结束时的长宽比，纵 = 垂直方向的线形声阱结束时的长宽比
fig_cycle_scan（参数扫描；左、中、右 = 小、中、大的团；每一格 = 一种配法在这一档大小的 5 个起点上的结果）：
    颜色 = 来回的幅度（量的时候没散的那几次的中位数；不到 3 次的格子不上色）；纵 = 弄松的“音调 × 直径”和团上的声压，
    横 = 声阱的音调和一对喇叭波峰处的声压；斜线 = 算完的里有量的时候散着的；黑框 = 这一档大小里挑出来、画进动画的那一种配法
fig_cycle_extend（第二轮扫描；一档大小一张热图，只画算过了的那几档；每一格 = 一种配法在这一档大小的全部起点上的结果）：
    颜色和格子里的数 = 算完的那些次里，两个方向都一眼看得出地变了的占百分之几；纵 = 弄松的“音调 × 直径”和团上的声压（最下一行不弄松），
    横 = 声阱：一对喇叭波峰处的声压 12、18、24、30 kPa，最右一列是三对喇叭合成的声阱（每片不超过单片的上限）；
    黑框 = 这一档里挑出来的那一种，虚线框 = 只在“每片不超过单片上限”的那些配法里挑出来的那一种
fig_cycle_extend_course（第二轮扫描；一档大小一格，用的是虚线框的那一种配法）：
    长宽比随时间。细蓝线 = 一个起点一条（相机看团散着的那些时刻断开），粗蓝线 = 它们的中位数（没散的不到一半的时刻不画），
    灰线 = 同一种声阱、不弄松的中位数；
    红色的竖条 = 弄松的那一步；两条虚线 = “一眼看得出”的标准（1.5 倍、1.5 分之一）
fig_cycle_gentle（大团“多弄松几步、每步轻一点”；三张热图，行 = 弄松的取法（“音调 × 直径”、团上的声压、开几片），列 = 每次压之前连着弄松几步；
              每一格 = 一种配法在全部起点上的结果，没有这种配法的格子是灰的）：
    a   头一轮弄松结束时每个粒子挨着几个邻居（算完的那些次的中位数；越小越松）
    b   量长宽比的两个时刻相机看都是一个团的占算完的百分之几
    c   两个方向都一眼看得出地变了的占算完的百分之几；黑框 = 占得最多的那一种
fig_cycle_body（“整团阻力”对照；横 = 弄松的“音调 × 直径”，最右 = 不弄松；蓝 = 每个粒子各受各的阻力，橙 = 整团阻力）：
    a、b   中团、大团：实线 = 两个方向都一眼看得出地变了的占算了的全部起点的百分之几（半路停在通道尽头的算“没变成”）；
           虚线 = 量长宽比的两个时刻相机看都是一个团的占百分之几
    c      头一次弄松的那一步里，主体的中心离开起点多远（算完的那些次的中位数；实线 = 中团，虚线 = 大团；纵轴是对数）
cycle_body.mp4：四格 = 一个中团、一个大团，各自在两种算法下走同一套旋钮（弄松的音调按当时量的直径取，所以两种算法下可能不一样）。
    每档大小用第二轮扫描挑出来的那一种弄松（BODY_MOVIE）；起点 = 整团阻力下算完的那些里，头一次弄松把团挪得不多不少（中位数）的那一个。
    每一格看多大一块按粒子走到过的最远处定，所以各格的比例尺不一样。
CYCLE_BODY.json 另有 whole_cluster_drag_by_shift_in_first_loosening：整团阻力下弄松过、算完的那些次，按头一次弄松把团挪了多远分成三份，
    每一份里头一个方向、垂直方向一眼看得出地变了的各有几次；停在通道尽头的另数。
动画（cycle_case.mp4、cycle_scan.mp4、cycle_extend.mp4、cycle_gentle.mp4）：
    每一格一次计算。上 = 粒子在这一步的声压幅值的底色上怎么动，虚线 = 起点时相机里的轮廓；
    下 = 每个粒子挨着几个邻居、长宽比随时间（长宽比的线在相机看团散着的那些时刻断开）。每一格是哪一次、为什么挑它，写在 JSON 里。
    各格的步数不一样时（cycle_gentle.mp4：连着弄松的步数不同）按段对齐：时间是第一格的；别的格每一段和第一格的同一段一起开始，
    这一段比第一格的短就停在这一段的末尾等着（下面的曲线在等的那一截空着）。
"""

import json
import sys
from pathlib import Path

import imageio_ffmpeg
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.collections import EllipseCollection
from matplotlib.lines import Line2D

from ..datagen import helmet
from ..planner import pairs
from ..planner.cycle import KINDS, PLATES, RULES, TRAPS
from ..planner.loosen import WHOLE
from . import pairs as pair_figures
from . import style
from .architecture import FRAME, INK, KNOB, MAIN
from .hold_modes import DPI, FRAMES_PER_SECOND, HEIGHT_IN, HOLD_FRAMES, WIDTH_IN
from .objective import FIELD_MAP
from .pairs import GREY, LEGEND_ALPHA, PRESSURE_TOP_KPA, TEXT_PT
from .runs import Run

HERE = Path(__file__).resolve().parents[2]
PHASE_WORDS = dict(off="Sound off", loosen="Loosening", line="Line trap", point="Point trap", cross="Line trap, turned 90°")
TILE_COLOURS = ("#E69F00", "#CC79A7", "#009E73", GREY)  # 动画各格的曲线颜色（不用主要的团的蓝色）
SIZE_WORDS = dict(small="Small clusters", medium="Medium clusters", large="Large clusters")
CLEAR = 1.1                        # 长宽比比 1 大（小）这么多倍算“明显朝这个方向变了”
TRAP_EVERY = 5                     # 动画里声阱那些步每隔这么多个存下来的时刻取一张（弄松的步每个时刻都取）
SOUND_MIN = 3                      # 扫描图里一格要有不少于这么多次“量的时候没散”才上色
SURE = 10.0                        # 来回的幅度超过这么多（%）才算朝这个方向变了（正 = 对的方向，负 = 反的方向）
QUARTILES = (25, 50, 75)
OBVIOUS = 1.5                      # 长宽比变到起点的这么多倍以上（或者这么多分之一以下）算“一眼看得出”
STRONG_TOP_KPA = 30.0              # 第二轮扫描的动画里声压底色的上端（竖通道里声压的上限）
LAST_ROUND = ((36.0, 1.0), (36.0, 0.5), (48.0, 0.5), (42.0, 1.0), (0.0, 0.0))   # 上一轮挑出来的三种弄松、循环测试的那一种、不弄松


def read(cycle_dir):
    """CYCLED.npz 的内容，加上：ratio = 长宽比（起点 × 组 × 画面），per_step = 一步几张画面，phases = 每一组依次的几段
    [(做什么, 开始是第几张画面, 结束是第几张画面), ...]。"""
    table = dict(np.load(Path(cycle_dir) / "CYCLED.npz"))
    wide = table["frame_size_a_um"] > 0                      # 主体只剩一个粒子时两个宽度都是 0，长宽比没有定义（NaN）
    shape = np.divide(table["frame_size_b_um"], table["frame_size_a_um"], out=np.full(wide.shape, np.nan, table["frame_size_b_um"].dtype), where=wide)
    table["ratio"] = shape / shape[:, :, :1]
    table["per_step"] = per_step = (table["ratio"].shape[2] - 1) // table["step_kind"].shape[1]
    table["phases"] = []
    for kinds in table["step_kind"]:
        kinds = kinds[kinds >= 0]
        cuts = np.concatenate([[0], np.flatnonzero(np.diff(kinds)) + 1, [len(kinds)]])
        table["phases"].append([(KINDS[kinds[a]], int(a * per_step), int(b * per_step)) for a, b in zip(cuts[:-1], cuts[1:])])
    return table


def outcomes(table):
    """每一次计算的几个数（起点 × 组）：头一个线形声阱、头一个点形声阱、最后一个垂直方向的线形声阱结束时的长宽比（没有这一段的是 NaN），
    来回的幅度，最后没散（whole），量长宽比的两个时刻（头一个线形声阱结束、最后一个垂直方向的线形声阱结束）都没散（sound：
    散着的时候量到的只是最大那一块的形状，不算数；line_whole、cross_whole 是这两个时刻各自没散），每一段结束时都没散（steady），
    两个方向都明显变窄、量的时候又都没散（both），头一个方向、垂直方向、两个方向都一眼看得出地变了（clear_line、clear_cross、clear_both），
    头一次弄松结束时每个粒子挨着几个，最后的直径 ÷ 起点时的。"""
    cases, groups = table["done"].shape
    out = {name: np.full((cases, groups), np.nan) for name in ("line", "point", "cross", "loosened", "growth")}
    for g, phases in enumerate(table["phases"]):
        last = phases[-1][2]
        ends = {kind: [end for name, _, end in phases if name == kind] for kind in KINDS}
        for name, frame in (("line", ends["line"][:1]), ("point", ends["point"][:1]), ("cross", ends["cross"][-1:])):
            if frame:
                out[name][:, g] = table["ratio"][:, g, frame[0]]
        out["loosened"][:, g] = table["frame_touching"][:, g, ends["loosen"][0]]
        out["growth"][:, g] = table["frame_diameter_um"][:, g, last] / table["frame_diameter_um"][:, g, 0]
        out.setdefault("whole", np.zeros((cases, groups), bool))[:, g] = table["frame_camera_share"][:, g, last] >= WHOLE
        for name, marks in (("sound", ends["line"][:1] + ends["cross"][-1:]), ("steady", [end for _, _, end in phases]),
                            ("line_whole", ends["line"][:1]), ("cross_whole", ends["cross"][-1:])):
            out.setdefault(name, np.zeros((cases, groups), bool))[:, g] = (table["frame_camera_share"][:, g, marks] >= WHOLE).all(axis=1)
    out["swing"] = 100 * (np.log(out["line"]) - np.log(out["cross"]))
    out["whole"] &= table["done"]
    out["sound"] &= table["done"]
    out["steady"] &= table["done"]
    out["line_whole"] &= table["done"]
    out["cross_whole"] &= table["done"]
    out["both"] = (out["line"] > CLEAR) & (out["cross"] < 1 / CLEAR) & out["sound"]
    # 一眼看得出：长宽比变到起点的 OBVIOUS 倍以上（垂直方向是 OBVIOUS 分之一以下），那一刻又没散
    out["clear_line"] = (out["line"] >= OBVIOUS) & out["line_whole"]
    out["clear_cross"] = (out["cross"] <= 1 / OBVIOUS) & out["cross_whole"]
    out["clear_both"] = out["clear_line"] & out["clear_cross"]
    return out


def quartiles(values):
    """一组数的个数和上下四分位、中位数（不算 NaN）。"""
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    return dict(n=int(len(values)), quartiles=[float(v) for v in np.percentile(values, QUARTILES)] if len(values) else None)


def shade_loosening(ax, table, g):
    """弄松的那些步画成红色的竖条。"""
    for kind, first, end in table["phases"][g]:
        if kind == "loosen":
            ax.axvspan(table["frame_s"][first], table["frame_s"][end], color=KNOB, alpha=0.22, lw=0, zorder=0)


def case_numbers(table, record):
    """循环测试的数：弄松的组、对照各自在每一段结束时的各项，和每一次的结果。"""
    made = outcomes(table)
    arms = dict(loosened=table["group_product"] > 0, control=table["group_product"] == 0)
    phases = table["phases"][0]
    marks = [0] + [end for _, _, end in phases]
    summary = dict(phases=[dict(does=kind, steps=[first // table["per_step"], end // table["per_step"]]) for kind, first, end in phases],
                   mark_s=[float(table["frame_s"][m]) for m in marks], arms={})
    relative = lambda name: table[f"frame_{name}"] / table[f"frame_{name}"][:, :, :1]
    for arm, mine in arms.items():
        done = table["done"][:, mine]
        row = dict(runs=int(done.size), finished=int(done.sum()), at_marks={})
        for name, values in (("touching", table["frame_touching"]), ("ratio", table["ratio"]), ("size_a", relative("size_a_um")),
                             ("size_b", relative("size_b_um")), ("diameter", relative("diameter_um")), ("largest", table["frame_largest"]),
                             ("moved_um", table["frame_moved_um"])):
            row["at_marks"][name] = [quartiles(values[:, mine][:, :, m])["quartiles"] for m in marks]
        row["whole_at_marks"] = [int((table["frame_camera_share"][:, mine][:, :, m][done] >= WHOLE).sum()) for m in marks]
        line, cross, whole = (made[name][:, mine][done] for name in ("line", "cross", "whole"))
        row.update(narrower_along_first_pair=int((line > CLEAR).sum()), narrower_along_other_pair=int((cross < 1 / CLEAR).sum()),
                   both=int(((line > CLEAR) & (cross < 1 / CLEAR)).sum()), both_and_whole=int(((line > CLEAR) & (cross < 1 / CLEAR) & whole).sum()),
                   whole_at_end=int(whole.sum()), swing_percent=quartiles(made["swing"][:, mine][done]),
                   loosening_tone_MHz=[sorted({round(float(v) / 1e6, 2) for v in table["step_tone_Hz"][:, mine][:, :, first // table["per_step"]][done]})
                                       for kind, first, _ in phases if kind == "loosen"] if arm == "loosened" else None,
                   on_cluster_kPa=[quartiles(table["step_centre_Pa"][:, mine][:, :, first // table["per_step"]][done] / 1e3)["quartiles"]
                                   for kind, first, _ in phases],
                   stem_peak_kPa=[quartiles(table["step_stem_peak_Pa"][:, mine][:, :, first // table["per_step"]][done] / 1e3)["quartiles"]
                                  for kind, first, _ in phases],
                   per_start=[dict(start=int(table["from_case"][c]), seed=int(table["seed"][c]), step=int(table["step"][c]),
                                   diameter_um=float(table["diameter_at_start_um"][c]), finished=int(done[c].sum()),
                                   ratio_after_line_point_cross=[float(np.nanmedian(made[name][c, mine])) for name in ("line", "point", "cross")],
                                   whole_at_end=int(made["whole"][c, mine].sum())) for c in range(len(done))])
        # 压的过程：两个线形声阱那一段里，被压的那个方向上的大小每一步变了百分之几（各次的中位数）
        for name, kind, size in (("line", "line", "size_a_um"), ("cross", "cross", "size_b_um")):
            first, end = next((first, end) for does, first, end in phases if does == kind)
            course = np.nanmedian(table[f"frame_{size}"][:, mine][done][:, first:end + 1:table["per_step"]], axis=0)
            row[f"{name}_percent_per_step"] = [float(v) for v in 100 * np.diff(np.log(course))]
        summary["arms"][arm] = row
    summary["unfinished"] = [dict(start=int(table["from_case"][c]), group=record["groups"][g], pair=int(table["group_pair"][g]),
                                  loosened=bool(table["group_product"][g] > 0)) for c, g in zip(*np.nonzero(~table["done"]))]
    return summary, made, arms


def case_figure(table, made, arms, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(style.PAGE_WIDTH_IN, 2.45), gridspec_kw=dict(width_ratios=(1.25, 1.25, 1.0)))
    looks = dict(loosened=(MAIN, "Loosened first"), control=(GREY, "Not loosened"))
    time_s = table["frame_s"]
    for ax, values, name in ((axes[0], table["frame_touching"], "Touching neighbours per group of 16 bubbles"),
                             (axes[1], table["ratio"], "Size across ÷ size along the first pair,\nrelative to the start")):
        shade_loosening(ax, table, 0)
        for arm, mine in arms.items():
            runs = values[:, mine][table["done"][:, mine]]
            low, middle, high = np.nanpercentile(runs, QUARTILES, axis=0)
            ax.fill_between(time_s, low, high, color=looks[arm][0], alpha=0.25, lw=0, zorder=2)
            ax.plot(time_s, middle, color=looks[arm][0], lw=1.2, zorder=3, label=looks[arm][1])
        ax.set_xlim(0, time_s[-1])
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(name)
    axes[1].axhline(1, color=INK, lw=0.4, zorder=1)
    top = axes[0].get_ylim()[1]
    for kind, first, end in table["phases"][0]:
        if kind != "loosen":
            axes[0].text((time_s[first] + time_s[end]) / 2, top, PHASE_WORDS[kind].replace(", ", ",\n"), ha="center", va="bottom", fontsize=6, color=INK)
    keys = [Line2D([], [], color=colour, lw=1.2, label=label) for colour, label in looks.values()]
    keys.append(plt.Rectangle((0, 0), 1, 1, color=KNOB, alpha=0.22, lw=0, label="Loosening step"))
    axes[1].legend(handles=keys, loc="lower left", handlelength=1.4)

    ax = axes[2]
    ax.axhline(1, color=INK, lw=0.4, zorder=1)
    ax.axvline(1, color=INK, lw=0.4, zorder=1)
    for arm, mine in arms.items():
        done = table["done"][:, mine]
        ax.scatter(made["line"][:, mine][done], made["cross"][:, mine][done], s=9, color=looks[arm][0], edgecolors="white", linewidths=0.3,
                   zorder=3 if arm == "loosened" else 4)
    ax.set_xlabel("After the first line trap")
    ax.set_ylabel("After the turned line trap")
    for k, ax in enumerate(axes):
        style.letter(ax, "abc"[k], dx=-0.20 if k < 2 else -0.26, dy=1.10)
    fig.subplots_adjust(left=0.065, right=0.99, top=0.86, bottom=0.16, wspace=0.42)
    style.save(fig, out_dir, "fig_cycle_case")
    plt.close(fig)


def movie(data_dir, cycle_dir, table, record, tiles, note, path, same_view, top_kPa=PRESSURE_TOP_KPA):
    """几格的动画。tiles：[(第几个起点, 第几组, 这一格的名字, 为什么挑它), ...]（各格的段要一样多、依次做同样的事；时间按第一格算，
    它的每一段不比别的格短）；note：右下角的一句说明；same_view：各格用同一个放大倍数
    （团的大小差不多时用，方便格与格之间比）；top_kPa：声压底色的上端。返回图上用到的数。
    一格也可以多写一项：(…, (另一个文件夹, 它的表, 它的 PLANS.json))，这一格就用另一个文件夹里的那一次（两种算法并排比的时候用）；
    这一项里还可以再写第四样：这一格的起点所在的文件夹（不写 = data_dir；几批起点分组不同、各在各的文件夹时用）。"""
    # 每一格从哪个文件夹取：(文件夹, 表, PLANS.json, PLANS.npz)
    sources = [(one[4] if len(one) > 4 else (cycle_dir, table, record)) for one in tiles]
    sources = [(Path(one[0]), one[1], one[2], np.load(Path(one[0]) / "PLANS.npz"), Path(one[3]) if len(one) > 3 else data_dir) for one in sources]
    tiles = [one[:4] for one in tiles]
    lead_table, lead_g = sources[0][1], tiles[0][1]
    discs = None
    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=DPI)
    place = lambda x, y, w, h: fig.add_axes([x / WIDTH_IN, y / HEIGHT_IN, w / WIDTH_IN, h / HEIGHT_IN])
    tile = min(2.02, (WIDTH_IN - 0.08) / len(tiles) - 0.04)
    pitch = tile + 0.04
    # 每一格要看多大一块：粒子走到过的最远处再留一点边
    reach = []
    for (case, g, _, _), (cycle_dir, table, record, plans, data_dir) in zip(tiles, sources):
        run = Run(data_dir / "runs" / f"run_{plans['seed'][case]:06d}")
        _, inside, _ = pairs.main_members(run.folder, int(plans["step"][case]), plans["main_id"][case])
        outcome = np.load(cycle_dir / "executions" / f"case_{case:03d}_{record['groups'][g]}" / "outcome.npz")
        moved = outcome["dense_positions_m" if "dense_positions_m" in outcome.files else "positions_m"]
        reach.append(1.25 * (np.abs(moved[:, inside][:, :, [1, 0]] * 1e6 - plans["centre_m"][case, [1, 0]] * 1e6).max() + run.radii_m.max() * 1e6))
    if same_view:
        reach = [max(reach)] * len(tiles)
    shows, shown = [], []
    for a, ((case, g, label, why), (cycle_dir, table, record, plans, data_dir)) in enumerate(zip(tiles, sources)):
        run = Run(data_dir / "runs" / f"run_{plans['seed'][case]:06d}")
        if discs is None:
            discs = helmet.load_discs(HERE / run.cfg["helmet"]["file"])
        first_frame = int(plans["step"][case]) * run.frames_per_step
        _, inside, _ = pairs.main_members(run.folder, int(plans["step"][case]), plans["main_id"][case])
        _, outline_along, outline_across = next(o for o in run.outlines(first_frame) if o[0] == plans["main_id"][case])
        folder = cycle_dir / "executions" / f"case_{case:03d}_{record['groups'][g]}"
        outcome, measured = np.load(folder / "outcome.npz"), np.load(folder / "measured.npz")
        dense = "dense_positions_m" in outcome.files
        moved = outcome["dense_positions_m" if dense else "positions_m"]
        steps = int(plans["group_steps"][g])
        per_step = (len(moved) - 1) // steps                                          # 一步里存了几个时刻
        times_s = np.arange(len(moved)) * run.cfg["knobs"]["step_s"] / per_step
        kinds = [KINDS[k] for k in plans["step_kind"][g, :steps]]
        cuts = [0] + [n for n in range(1, steps) if kinds[n] != kinds[n - 1]] + [steps]    # 每一段从第几步开始（最后一项 = 总步数）
        phase_of = np.repeat(np.arange(len(cuts) - 1), np.diff(cuts))                         # 每一步属于第几段
        edges_s = np.array(cuts) * run.cfg["knobs"]["step_s"]                                 # 每一段开始的时刻（最后一项 = 结束的时刻）
        # 每个时刻属于第几步（一步结束那一刻算作这一步的）；弄松的步每个时刻都画，别的步隔几个画一张
        step_of = np.minimum(np.maximum(np.arange(len(moved)) - 1, 0) // per_step, steps - 1)
        keep = [m for m in range(len(moved)) if kinds[step_of[m]] == "loosen" or not dense or m % TRAP_EVERY == 0 or m == len(moved) - 1]
        radii_um = run.radii_m * 1e6
        centre = plans["centre_m"][case, [1, 0]] * 1e6                                  # （沿, 横），微米
        half = reach[a]
        close = np.linspace(-half, half, 81)
        fields = {}
        for n in range(steps):  # 每一种旋钮的声压只算一次
            key = (float(measured["step_tone_Hz"][n]), measured["step_amplitude_Pa_eq"][n].tobytes(), measured["step_timing_rad"][n].tobytes())
            if key not in fields:
                on = np.flatnonzero(measured["step_amplitude_Pa_eq"][n] > 0)
                fields[key] = pair_figures.pressure_map(discs, on, key[0], measured["step_amplitude_Pa_eq"][n], measured["step_timing_rad"][n],
                                                        centre[0] + close, centre[1] + close, plans["centre_m"][case, 2]) / 1e3 if len(on) else np.zeros((81, 81))
            fields[n] = fields[key]

        ax = place(0.06 + a * pitch, HEIGHT_IN - 0.04 - tile, tile, tile)
        image = ax.imshow(fields[0], cmap=FIELD_MAP, vmin=0, vmax=top_kPa, interpolation="bilinear", zorder=0,
                          extent=(centre[0] - half, centre[0] + half, centre[1] + half, centre[1] - half))
        ax.plot(outline_along, outline_across, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=4)
        keys = [Line2D([], [], color=TILE_COLOURS[a], lw=1.6, label=label)]
        keys += [Line2D([], [], color=MAIN, marker="o", ms=3.5, lw=0, label="Main cluster"),
                 Line2D([], [], color=INK, lw=0.7, ls=(0, (3, 2)), label="Start outline")] if a == 0 else []
        options = dict(handles=keys, loc="upper left", bbox_to_anchor=(0.03, 0.97), fancybox=False, facecolor="white", edgecolor="none", borderpad=0.4,
                       labelspacing=0.3, handletextpad=0.5, handlelength=1.3, borderaxespad=0.0, fontsize=TEXT_PT)
        ax.add_artist(ax.legend(frameon=True, framealpha=LEGEND_ALPHA, **options))
        ax.legend(frameon=False, **options).set_zorder(7)
        dot = EllipseCollection(2 * radii_um, 2 * radii_um, 0.0, units="xy", offsets=np.zeros((len(radii_um), 2)), offset_transform=ax.transData,
                                facecolors=np.where(inside, MAIN, GREY), edgecolors="white", linewidths=0.25 if half < 200 else 0.0, zorder=6)
        ax.add_collection(dot)                                                         # 看的范围很大时粒子只有两三个像素，不描白边
        bar = next(length for length in (10, 20, 50, 100, 200, 500, 1000) if length > 0.3 * half)   # 每一格的大小不一样，各画一条比例尺
        low = centre[1] + 0.90 * half
        ax.plot([centre[0] - 0.92 * half, centre[0] - 0.92 * half + bar], [low, low], color=INK, lw=1.4, solid_capstyle="butt", zorder=7)
        ax.text(centre[0] - 0.92 * half + bar / 2, low - 0.03 * half, f"{bar} µm", ha="center", va="bottom", fontsize=TEXT_PT, color=INK, zorder=7,
                bbox=dict(facecolor="white", edgecolor="none", alpha=LEGEND_ALPHA, pad=1.0))
        ax.set_xlim(centre[0] - half, centre[0] + half)
        ax.set_ylim(centre[1] + half, centre[1] - half)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(True)
            side.set_linewidth(FRAME)
            side.set_color(INK)
        if a == len(tiles) - 1:    # 时刻和这一刻在做什么写在最右一格的右上角
            stamp = ax.text(0.97, 0.97, "", transform=ax.transAxes, ha="right", va="top", fontsize=TEXT_PT, color=INK, zorder=7,
                            bbox=dict(facecolor="white", edgecolor="none", alpha=LEGEND_ALPHA, pad=1.5))
        shows.append(dict(image=image, dot=dot, moved=moved, times_s=times_s, keep=keep, step_of=step_of, fields=fields, kinds=kinds,
                          phase_of=phase_of, edges_s=edges_s))
        last = table["phases"][g][-1][2]
        shown.append(dict(start=int(plans["from_case"][case]), seed=int(plans["seed"][case]), step=int(plans["step"][case]), group=record["groups"][g],
                          label=label, chosen_as=why, diameter_at_start_um=float(plans["diameter_at_start_um"][case]), view_half_um=float(half),
                          loosening_tone_MHz=[float(measured["step_tone_Hz"][n]) / 1e6 for n, kind in enumerate(kinds)
                                              if kind == "loosen" and measured["step_amplitude_Pa_eq"][n].max() > 0],
                          touching_at_start_and_end=[float(table["frame_touching"][case, g, 0]), float(table["frame_touching"][case, g, last])],
                          ratio_at_phase_ends=[float(table["ratio"][case, g, end]) for _, _, end in table["phases"][g]],
                          camera_share_at_end=float(table["frame_camera_share"][case, g, last]),
                          camera_pieces_at_end=int(table["frame_camera_pieces"][case, g, last])))

    # 下面：每个粒子挨着几个邻居、长宽比随时间（每一格一条线）；右下：说明和声压的色标
    cursors = []
    for column, (key, name) in enumerate((("frame_touching", "Touching neighbours per group"),
                                          ("ratio", "Size across ÷ along the first pair"))):
        ax = place(0.52 + column * 2.92, 0.40, 2.30, 1.36)
        shade_loosening(ax, lead_table, lead_g)
        if column == 1:
            ax.axhline(1, color=GREY, lw=0.5, zorder=1)
        for a, ((case, g, _, _), (_, table, _, _, _)) in enumerate(zip(tiles, sources)):
            values = table[key]
            # 长宽比只在相机看团没散的那些时刻画：散着的时候主体只是最大的那一块，量到的不是整个团的形状
            shown_values = np.where(table["frame_camera_share"][case, g] >= WHOLE, values[case, g], np.nan) if column == 1 else values[case, g]
            # 横轴是第一格的时间：每一段从第一格的这一段开始的那张画面画起；这一格的这一段比第一格的短的话，后面那一截空着（线断开）
            at_s, drawn, waited = [], [], True
            for (_, first, end), (_, lead_first, lead_end) in zip(table["phases"][g], lead_table["phases"][lead_g]):
                frames = np.arange(first if waited else first + 1, end + 1)               # 接着上一段画的时候，开头那一张已经在上一段里了
                waited = end - first < lead_end - lead_first
                at_s += [lead_table["frame_s"][frames - first + lead_first]] + [[np.nan]] * waited
                drawn += [shown_values[frames]] + [[np.nan]] * waited
            ax.plot(np.concatenate(at_s), np.concatenate(drawn), color=TILE_COLOURS[a], lw=1.3, zorder=3 + a)
        cursors.append(ax.axvline(0, color=INK, lw=0.8, zorder=8))
        ax.set_xlim(0, shows[0]["times_s"][-1])
        ax.set_xlabel("Time (s)", labelpad=1)
        ax.set_ylabel(name, labelpad=3)
    fig.text(6.08 / WIDTH_IN, 1.70 / HEIGHT_IN, note, ha="left", va="top", fontsize=TEXT_PT, color=INK, linespacing=1.35)
    bar_ax = place(6.08, 0.52, 1.00, 0.09)
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, top_kPa), cmap=FIELD_MAP), cax=bar_ax, orientation="horizontal",
                 ticks=[0, top_kPa / 2, top_kPa], extend="max").set_label("Pressure amplitude (kPa)", labelpad=2)
    bar_ax.tick_params(length=2)

    # 各格一起走：按第一格取的那些时刻。别的格取同一段里过了同样长时间的那个时刻；它的这一段比第一格的短，就停在这一段的末尾等着
    lead = shows[0]

    def show(k):
        now_s = lead["times_s"][lead["keep"][k]]
        phase = int(lead["phase_of"][lead["step_of"][lead["keep"][k]]])
        since_s = now_s - lead["edges_s"][phase]
        for one in shows:
            own_s = one["edges_s"][phase] + min(since_s, one["edges_s"][phase + 1] - one["edges_s"][phase])
            m = int(np.abs(one["times_s"] - own_s).argmin())
            one["dot"].set_offsets(one["moved"][m][:, [1, 0]] * 1e6)
            one["image"].set_data(one["fields"][int(one["step_of"][m])])
        doing = PHASE_WORDS[lead['kinds'][int(lead['step_of'][lead['keep'][k]])]]
        stamp.set_text(f"t = {now_s:.2f} s\n{doing.replace(', ', ',' + chr(10)) if len(tiles) > 3 else doing}")   # 四格时每格窄，长的那一句折成两行
        for cursor in cursors:
            cursor.set_xdata([now_s, now_s])

    writer = FFMpegWriter(fps=FRAMES_PER_SECOND, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "16"])
    with writer.saving(fig, str(path), dpi=DPI):
        for k in list(range(len(lead["keep"]))) + [len(lead["keep"]) - 1] * HOLD_FRAMES:
            show(k)
            writer.grab_frame()
    fig.savefig(path.with_suffix(".png"), dpi=600)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    print("saved", path)
    return shown


def case(data_dir, cycle_dir, out_dir, movies="yes"):
    table, record = read(cycle_dir), json.loads((cycle_dir / "PLANS.json").read_text())
    summary, made, arms = case_numbers(table, record)
    case_figure(table, made, arms, out_dir)
    # 动画三格：弄松的组里最后没散的那些次，来回的幅度排在正中的一次、最大的一次；再加第一格同一个起点、同一个方向的对照
    loosened = [(c, g) for c, g in zip(*np.nonzero(made["whole"])) if arms["loosened"][g]]
    order = sorted(loosened, key=lambda at: made["swing"][at])
    middle, most = order[len(order) // 2], order[-1]
    twin = next(g for g in np.flatnonzero(arms["control"]) if table["group_pair"][g] == table["group_pair"][middle[1]])
    tiles = [(*middle, "Loosened, typical", "loosened and still one cluster at the end: the middle one by back-and-forth change"),
             (*most, "Loosened, largest change", "loosened and still one cluster at the end: the largest back-and-forth change"),
             (middle[0], twin, "Not loosened", "the control of the first panel: same start, same pair")]
    summary["movie"] = [dict(start=int(table["from_case"][c]), group=record["groups"][g], chosen_as=why) for c, g, _, why in tiles]
    if movies == "yes":
        summary["movie"] = movie(data_dir, cycle_dir, table, record, tiles,
                                 "Loosening: one pair,\ncrest on the cluster.\nTraps: 2.75 MHz, trough\non the cluster.", out_dir / "cycle_case.mp4", True)
    (out_dir / "CYCLE_TEST.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print("saved", out_dir / "CYCLE_TEST.json")


def scan_numbers(table, record):
    """扫描的数：每一组在每一档大小的起点上的结果。"""
    made = outcomes(table)
    sizes = record["sizes"]
    rows = []
    for g, group in enumerate(record["groups"]):
        row = dict(group=group, pair=int(table["group_pair"][g]), loosen_product_MHz_um=float(table["group_product"][g]),
                   loosen_strength=float(table["group_loosen_strength"][g]), loosen_plates=PLATES[table["group_plates"][g]],
                   loosen_tone=RULES[table["group_tone_rule"][g]], trap_tone_MHz=float(table["group_trap_tone_Hz"][g] / 1e6),
                   trap_strength=float(table["group_trap_strength"][g]), sequence=record["sequences"][table["group_sequence"][g]], by_size={})
        for s, size in enumerate(sizes):
            mine = (table["size"] == s) & table["done"][:, g]
            median = lambda values: float(np.nanmedian(values[mine, g])) if np.isfinite(values[mine, g]).any() else None   # 没有这一段的是 None
            sound = mine & made["sound"][:, g]                           # 量长宽比的两个时刻都没散的那几次
            row["by_size"][size] = dict(starts=int((table["size"] == s).sum()), finished=int(mine.sum()), whole=int(made["whole"][mine, g].sum()),
                                        sound=int(sound.sum()), steady=int(made["steady"][mine, g].sum()), both=int(made["both"][mine, g].sum()),
                                        swing_percent=median(made["swing"]), swing_each=[float(v) for v in made["swing"][mine, g]],
                                        swing_sound_percent=float(np.median(made["swing"][sound, g])) if sound.any() else None,
                                        ratio_after_line=median(made["line"]), ratio_after_point=median(made["point"]),
                                        ratio_after_cross=median(made["cross"]), touching_after_first_loosening=median(made["loosened"]),
                                        diameter_end_over_start=median(made["growth"]))
        rows.append(row)
    return rows, made


def pooled(table, made, starts, columns):
    """几个起点（starts：哪些起点）在几组（columns：第几组）上合在一起的结果：算完几次；来回的幅度的四分位（全部算完的、
    只算量的两个时刻都没散的）；占算完的百分之几：走完时没散、量的两个时刻都没散、每一段结束时都没散、两个方向都明显变窄又没散、
    没散并且来回的幅度朝对的方向超过 SURE、没散并且朝反的方向超过 SURE。"""
    done = table["done"][starts][:, columns]
    take = lambda name: made[name][starts][:, columns][done]
    share = lambda values: float(100 * values.mean()) if done.any() else None
    return dict(finished=int(done.sum()), swing_percent=quartiles(take("swing")), swing_sound_percent=quartiles(take("swing")[take("sound")]),
                whole_percent=share(take("whole")), sound_percent=share(take("sound")), steady_percent=share(take("steady")),
                both_percent=share(take("both")), right_percent=share(take("sound") & (take("swing") > SURE)),
                wrong_percent=share(take("sound") & (take("swing") < -SURE)))


def scan_grid(rows):
    """第一块（弄松的“音调 × 直径”、弄松的强弱、声阱的音调、声阱的强弱互相配）的那些组，和它的两条轴：
    (这些组, 弄松的各种取法 [(音调 × 直径, 强弱), ...]（对照排最后）, 声阱的各种取法 [(音调, 强弱), ...])。"""
    grid = [row for row in rows if row["loosen_plates"] == "pair" and row["loosen_tone"] == "now" and row["sequence"] == "line_point_cross"
            and row["pair"] == rows[0]["pair"] and row["loosen_strength"] <= 1]
    loosenings = sorted({(row["loosen_product_MHz_um"], row["loosen_strength"]) for row in grid}, key=lambda one: (one[0] == 0, one))
    traps = sorted({(row["trap_tone_MHz"], row["trap_strength"]) for row in grid})
    return grid, loosenings, traps


def scan_figure(record, grid, loosenings, traps, best, out_dir):
    """每一档大小一张热图：颜色 = 来回的幅度（量的两个时刻都没散的那几次的中位数，不少于 SOUND_MIN 次才上色）；
    斜线 = 算完的里有量的时候散着的；黑框 = 这一档里挑出来的那一种。"""
    sizes = record["sizes"]
    swing, whole = (np.full((len(sizes), len(loosenings), len(traps)), np.nan) for _ in range(2))
    for row in grid:
        at = (loosenings.index((row["loosen_product_MHz_um"], row["loosen_strength"])), traps.index((row["trap_tone_MHz"], row["trap_strength"])))
        for k, size in enumerate(sizes):
            cell = row["by_size"][size]
            if cell["finished"]:
                whole[(k,) + at] = cell["sound"] / cell["finished"]
                swing[(k,) + at] = cell["swing_sound_percent"] if cell["sound"] >= SOUND_MIN else np.nan
    plt.rcParams["hatch.linewidth"] = 0.5
    fig, axes = plt.subplots(1, len(sizes), figsize=(style.PAGE_WIDTH_IN, 2.9))
    top = float(np.ceil(np.nanmax(swing) / 10) * 10)
    for k, size in enumerate(sizes):
        ax = axes[k]
        image = ax.imshow(swing[k], cmap="Blues", vmin=0, vmax=top, aspect="auto")
        for (r, c), share in np.ndenumerate(whole[k]):
            if share < 1:
                ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, hatch="/////", edgecolor=KNOB, lw=0, zorder=3))
        chosen = best[size]
        r, c = loosenings.index((chosen["loosen_product_MHz_um"], chosen["loosen_strength"])), traps.index((chosen["trap_tone_MHz"], chosen["trap_strength"]))
        ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor=INK, lw=1.2, zorder=4))
        ax.set_xticks(range(len(traps)), [f"{tone:g}\n{12 * strength:g}" for tone, strength in traps])
        ax.set_yticks(range(len(loosenings)), [("No loosening" if not product else f"{product:g}, {12 * strength:g} kPa") for product, strength in loosenings]
                      if k == 0 else [])
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_xticks(np.arange(len(traps)) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(loosenings)) - 0.5, minor=True)
        ax.grid(which="minor", color="white", lw=1.0)
        ax.tick_params(which="minor", length=0)
        ax.text(0.5, 1.03, SIZE_WORDS[size], transform=ax.transAxes, ha="center", va="bottom", fontsize=7, color=INK)
        ax.set_xlabel("Trap frequency (MHz),\ncrest pressure of one pair (kPa)")
    axes[0].set_ylabel("Loosening: frequency × diameter (MHz·µm),\npressure on the cluster")
    fig.subplots_adjust(left=0.20, right=0.90, top=0.86, bottom=0.20, wspace=0.07)
    bar = fig.colorbar(image, cax=fig.add_axes([0.915, 0.20, 0.012, 0.66]))
    bar.set_label("Back-and-forth shape change (%)")
    bar.outline.set_linewidth(0.4)
    keys = [plt.Rectangle((0, 0), 1, 1, fill=False, hatch="/////", edgecolor=KNOB, lw=0, label="Some runs scattered"),
            plt.Rectangle((0, 0), 1, 1, fill=False, edgecolor=INK, lw=1.2, label="Setting shown in the animation")]
    fig.legend(handles=keys, loc="upper right", bbox_to_anchor=(0.90, 1.0), ncol=2, handlelength=1.4, columnspacing=1.6, borderaxespad=0.2)
    style.save(fig, out_dir, "fig_cycle_scan")
    plt.close(fig)


def scan(data_dir, cycle_dir, out_dir, movies="yes"):
    table, record = read(cycle_dir), json.loads((cycle_dir / "PLANS.json").read_text())
    rows, made = scan_numbers(table, record)
    grid, loosenings, traps = scan_grid(rows)
    summary = dict(simulations=int(table["done"].size), finished=int(table["done"].sum()), groups=rows, best={},
                   variants=[row["group"] for row in rows if row not in grid])           # 第一块之外、一次只改一样的那些组
    # 每一档大小：第一块里“算完的不少于 4 次、量的两个时刻都没散”的那些配法里，来回的幅度（中位数）最大的一种
    tiles = []
    for k, size in enumerate(record["sizes"]):
        fine = [row for row in grid if row["by_size"][size]["finished"] >= 4 and row["by_size"][size]["sound"] == row["by_size"][size]["finished"]]
        best = max(fine, key=lambda row: row["by_size"][size]["swing_percent"])
        summary["best"][size] = {name: best[name] for name in best if name != "by_size"} | dict(result=best["by_size"][size])
        g = record["groups"].index(best["group"])
        mine = np.flatnonzero((table["size"] == k) & table["done"][:, g])
        middle = mine[np.argsort(made["swing"][mine, g])[(len(mine) - 1) // 2]]      # 这一种配法里幅度排在正中的那个起点（个数是双数时取靠下的那个）
        tiles.append((int(middle), g, f"{SIZE_WORDS[size].split()[0]}, {table['diameter_at_start_um'][middle]:.0f} µm",
                      f"{size}: the setting with the largest median back-and-forth change among those where every finished run is one cluster at both measuring moments; "
                      "the middle start of that setting (the lower middle one when the count is even)"))
    # 合起来看（一格只有 5 个起点，太少）。columns_of：这些组是表里的第几组
    columns_of = lambda some: [record["groups"].index(row["group"]) for row in some]
    loosened, control = [row for row in grid if row["loosen_product_MHz_um"]], [row for row in grid if not row["loosen_product_MHz_um"]]
    centre = next(row for row in grid if (row["loosen_product_MHz_um"], row["loosen_strength"], row["trap_tone_MHz"], row["trap_strength"]) == (42.0, 1.0, 2.75, 1.0))
    same = lambda row, names: all(row[name] == centre[name] for name in names)
    turned = [row for row in rows if same(row, [name for name in centre if name not in ("group", "pair", "by_size")])]   # 正中那一种配法，四个方向
    summary.update(centre_group=centre["group"], centre_all_directions_groups=[row["group"] for row in turned],
                   direction={}, one_at_a_time={}, pooled_over_trap_tone={}, pooled_over_loosening={}, centre_all_directions={})
    for k, size in enumerate(record["sizes"]):
        mine = table["size"] == k
        # 第一块里弄松的那些次、不弄松的那些次各自合在一起
        summary["direction"][size] = dict(loosened=pooled(table, made, mine, columns_of(loosened)), control=pooled(table, made, mine, columns_of(control)))
        # 每样参数单看：这一样取某个值的那些次合在一起（别的几样各种取法都有）；对照只在“音调 × 直径”这一样里单列
        summary["one_at_a_time"][size] = {
            name: {f"{value:g}": pooled(table, made, mine, columns_of([row for row in some if row[name] == value])) for value in sorted({row[name] for row in some})}
            for name, some in (("loosen_product_MHz_um", grid), ("loosen_strength", loosened), ("trap_tone_MHz", loosened), ("trap_strength", loosened))}
        # 声阱的三种音调合在一起：每一种弄松 × 声阱的每一种强弱
        summary["pooled_over_trap_tone"][size] = [
            dict(loosen_product_MHz_um=product, loosen_strength=strength if product else None, trap_strength=trap,
                 **pooled(table, made, mine, columns_of([row for row in grid if (row["loosen_product_MHz_um"], row["loosen_strength"], row["trap_strength"])
                                                         == (product, strength, trap)])))
            for product, strength in loosenings for trap in sorted({row["trap_strength"] for row in grid})]
        # 弄松的 9 种取法合在一起：声阱的每一种音调 × 强弱
        summary["pooled_over_loosening"][size] = [
            dict(trap_tone_MHz=tone, trap_strength=trap, **pooled(table, made, mine, columns_of([row for row in loosened if (row["trap_tone_MHz"], row["trap_strength"])
                                                                                                 == (tone, trap)])))
            for tone, trap in traps]
        # 正中那一种配法在四个方向上合在一起（看后面那些“各换一样”的组时拿它当尺子）
        summary["centre_all_directions"][size] = pooled(table, made, mine, columns_of(turned))
    scan_figure(record, grid, loosenings, traps, summary["best"], out_dir)
    summary["movie"] = [dict(start=int(table["from_case"][c]), case=int(c), group=record["groups"][g], chosen_as=why) for c, g, _, why in tiles]
    if movies == "yes":
        summary["movie"] = movie(data_dir, cycle_dir, table, record, tiles, "Each panel: the best\nsetting found for this\ncluster size (see text).",
                                 out_dir / "cycle_scan.mp4", False)
    (out_dir / "CYCLE_SCAN.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print("saved", out_dir / "CYCLE_SCAN.json")


def cell(table, made, starts, columns):
    """几个起点（starts：哪些起点）在几组（columns：第几组）上合在一起的结果（第二轮扫描用）：算完几次；占算完的百分之几：
    量的两个时刻都没散、每一段结束时都没散、头一个方向一眼看得出地变了、垂直方向一眼看得出地变了、两个方向都一眼看得出地变了、
    两个方向都变了一成以上（上一轮的标准）；头一个线形声阱、最后一个垂直方向的线形声阱结束时的长宽比（只算那一刻没散的）、
    来回的幅度（只算两个时刻都没散的）的四分位。"""
    done = table["done"][starts][:, columns]
    take = lambda name: made[name][starts][:, columns][done]
    share = lambda values: float(100 * values.mean()) if done.any() else None
    return dict(finished=int(done.sum()), sound_percent=share(take("sound")), steady_percent=share(take("steady")),
                clear_line_percent=share(take("clear_line")), clear_cross_percent=share(take("clear_cross")),
                clear_both_percent=share(take("clear_both")), both_percent=share(take("both")),
                ratio_after_line=quartiles(take("line")[take("line_whole")]), ratio_after_cross=quartiles(take("cross")[take("cross_whole")]),
                swing_sound_percent=quartiles(take("swing")[take("sound")]))


def best_group(table, made, starts, columns):
    """这些起点上“两个方向都一眼看得出地变了”占算完的份额最大的那一组；一样大时取量的时候没散的份额大的，再一样取来回的幅度
    （没散的那些次的中位数）大的。"""
    def score(g):
        done = table["done"][starts, g]
        if not done.any():
            return (-1.0, 0.0, 0.0)
        swing = made["swing"][starts, g][done & made["sound"][starts, g]]
        return (float(made["clear_both"][starts, g][done].mean()), float(made["sound"][starts, g][done].mean()),
                float(np.median(swing)) if len(swing) else -np.inf)
    return max(columns, key=score)


def held_out(table, made, starts, columns):
    """挑配法和量结果不用同一批起点：每次留出一个起点，在剩下的起点上挑（best_group），看留出的那个起点在挑出来的配法上
    两个方向是不是都一眼看得出地变了。返回 (留出的起点里算完的有几个, 其中变了的占百分之几)。"""
    hits = []
    for c in np.flatnonzero(starts):
        others = starts.copy()
        others[c] = False
        g = best_group(table, made, others, columns)
        if table["done"][c, g]:
            hits.append(bool(made["clear_both"][c, g]))
    return len(hits), float(100 * np.mean(hits)) if hits else None


def extend_figure(sizes, rows, best, out_dir):
    """每一档大小（sizes）一张热图：颜色和数 = 两个方向都一眼看得出地变了的占算完的百分之几。"""
    grid = [row for row in rows if row["sequence"] == "line_point_cross" and row["trap_tone_MHz"] == 2.75 and row["loosen_strength"] <= 1]
    loosenings = sorted({(row["loosen_product_MHz_um"], row["loosen_strength"]) for row in grid}, key=lambda one: (one[0] == 0, one[1], one[0]))
    traps = sorted({(row["trap_plates"] != "pair", row["trap_strength"]) for row in grid})
    at = lambda row: (loosenings.index((row["loosen_product_MHz_um"], row["loosen_strength"])), traps.index((row["trap_plates"] != "pair", row["trap_strength"])))
    share = np.full((len(sizes), len(loosenings), len(traps)), np.nan)
    for row in grid:
        for k, size in enumerate(sizes):
            if row["by_size"][size]["all"]["finished"]:
                share[(k,) + at(row)] = row["by_size"][size]["all"]["clear_both_percent"]
    fig, axes = plt.subplots(1, len(sizes), figsize=(style.PAGE_WIDTH_IN, 4.3))
    for k, size in enumerate(sizes):
        ax = axes[k]
        ax.set_facecolor("#EDEDED")
        image = ax.imshow(np.ma.masked_invalid(share[k]), cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for (r, c), value in np.ndenumerate(share[k]):
            if np.isfinite(value):
                ax.text(c, r, f"{value:.0f}", ha="center", va="center", fontsize=TEXT_PT, color="white" if value > 55 else INK)
        for name, look in (("overall", dict(ls="-")), ("within_plate_limit", dict(ls=(0, (2, 1.5))))):
            r, c = at(best[size][name])
            ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor=INK, lw=1.2, zorder=4, **look))
        ax.set_xticks(range(len(traps)), ["3 pairs" if fan else f"{12 * strength:g}" for fan, strength in traps])
        ax.set_yticks(range(len(loosenings)), [("No loosening" if not product else f"{product:g}, {12 * strength:g} kPa") for product, strength in loosenings]
                      if k == 0 else [])
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_xticks(np.arange(len(traps)) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(loosenings)) - 0.5, minor=True)
        ax.grid(which="minor", color="white", lw=1.0)
        ax.tick_params(which="minor", length=0)
        ax.text(0.5, 1.015, SIZE_WORDS[size], transform=ax.transAxes, ha="center", va="bottom", fontsize=7, color=INK)
    axes[0].set_ylabel("Loosening: frequency × diameter (MHz·µm), pressure on the cluster")
    fig.subplots_adjust(left=0.20, right=0.90, top=0.90, bottom=0.13, wspace=0.07)
    fig.text(0.55, 0.045, "Line trap: crest pressure of one pair (kPa), or three pairs within the single-plate limit", ha="center", va="center",
             fontsize=plt.rcParams["axes.labelsize"], color=INK)   # 几张热图共用一句横轴的说明
    bar = fig.colorbar(image, cax=fig.add_axes([0.915, 0.13, 0.012, 0.77]))
    bar.set_label("Runs with an obvious shape change in both directions (%)")
    bar.outline.set_linewidth(0.4)
    keys = [plt.Rectangle((0, 0), 1, 1, fill=False, edgecolor=INK, lw=1.2, label="Chosen setting"),
            plt.Rectangle((0, 0), 1, 1, fill=False, edgecolor=INK, lw=1.2, ls=(0, (2, 1.5)), label="Chosen within the single-plate limit")]
    fig.legend(handles=keys, loc="upper right", bbox_to_anchor=(0.90, 1.0), ncol=2, handlelength=1.4, columnspacing=1.6, borderaxespad=0.2)
    style.save(fig, out_dir, "fig_cycle_extend")
    plt.close(fig)


def middle(values):
    """每张画面上这些次的中位数（不算 NaN）；这一张上有数的不到一半时是 NaN（散着的占多数，剩下几次的中位数说明不了这一组）。"""
    out = np.full(values.shape[1], np.nan)
    some = np.isfinite(values).mean(axis=0) >= 0.5
    out[some] = np.nanmedian(values[:, some], axis=0)
    return out


def extend_course(table, order, picks, out_dir):
    """每一档大小一格：长宽比随时间。picks = {大小: (挑出来的是第几组, 同一种声阱、不弄松的是第几组)}；order = {大小: 它是第几档}。
    相机看团散着的时刻不画（那时量到的只是最大的一块）。"""
    time_s = table["frame_s"]
    seen = np.where(table["frame_camera_share"] >= WHOLE, table["ratio"], np.nan)
    fig, axes = plt.subplots(1, len(order), figsize=(style.PAGE_WIDTH_IN, 2.75), sharey=True, squeeze=False)
    for ax, (size, k) in zip(axes[0], order.items()):
        g, control = picks[size]
        mine = table["size"] == k
        last = table["phases"][g][-1][2]
        shade_loosening(ax, table, g)
        runs = seen[mine & table["done"][:, g], g, :last + 1]
        for one in runs:
            ax.plot(time_s[:last + 1], one, color=MAIN, lw=0.5, alpha=0.45, zorder=2)
        ax.plot(time_s[:last + 1], middle(seen[mine & table["done"][:, control], control, :last + 1]), color=GREY, lw=1.2, zorder=3)
        ax.plot(time_s[:last + 1], middle(runs), color=MAIN, lw=1.5, zorder=4)
        ax.axhline(1, color=INK, lw=0.4, zorder=1)
        for level in (OBVIOUS, 1 / OBVIOUS):
            ax.axhline(level, color=INK, lw=0.5, ls=(0, (3, 2)), zorder=1)
        ax.set_yscale("log")
        ax.set_xlim(0, time_s[last])
        ax.set_xlabel("Time (s)")
        for kind, first, end in table["phases"][g]:
            if kind != "loosen":
                ax.text((time_s[first] + time_s[end]) / 2, 1.01, PHASE_WORDS[kind].replace(", ", ",\n"), transform=ax.get_xaxis_transform(),
                        ha="center", va="bottom", fontsize=6, color=INK)
        ax.text(0.5, 1.16, SIZE_WORDS[size], transform=ax.transAxes, ha="center", va="bottom", fontsize=7, color=INK)
    ticks = (0.25, 0.5, 1, 2, 4)
    axes[0, 0].set_ylim(0.2, 5)
    axes[0, 0].set_yticks(ticks, [f"{v:g}" for v in ticks])
    axes[0, 0].set_yticks([], minor=True)
    axes[0, 0].set_ylabel("Size across ÷ size along the first pair,\nrelative to the start")
    keys = [Line2D([], [], color=MAIN, lw=0.5, alpha=0.45, label="One start, loosened first"), Line2D([], [], color=MAIN, lw=1.5, label="Median"),
            Line2D([], [], color=GREY, lw=1.2, label="Median, not loosened"),
            plt.Rectangle((0, 0), 1, 1, color=KNOB, alpha=0.22, lw=0, label="Loosening step"),
            Line2D([], [], color=INK, lw=0.5, ls=(0, (3, 2)), label=f"{OBVIOUS:g} × and 1/{OBVIOUS:g} ×")]
    fig.legend(handles=keys, loc="upper center", bbox_to_anchor=(0.53, 1.0), ncol=5, handlelength=1.4, columnspacing=1.4, borderaxespad=0.2)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.76, bottom=0.15, wspace=0.06)
    style.save(fig, out_dir, "fig_cycle_extend_course")
    plt.close(fig)


def extend(data_dir, cycle_dir, out_dir, movies="yes", movie_dir=None):
    table, record = read(cycle_dir), json.loads((cycle_dir / "PLANS.json").read_text())
    made = outcomes(table)
    again = read(movie_dir)            # 另外又算了一遍的那些次（没有另外算时就是 table 自己）
    again_made = outcomes(again)
    groups = record["groups"]
    # 只用每个起点的每一组都算过了的那几档大小；order = {大小: 它在 record["sizes"] 里是第几档}
    order = {size: s for s, size in enumerate(record["sizes"]) if table["have"][table["size"] == s].all()}
    sizes = list(order)
    everyone = np.ones(len(table["size"]), bool)
    which = dict(all=everyone, old=~table["fresh"], new=table["fresh"])
    rows = []
    for g, group in enumerate(groups):
        rows.append(dict(group=group, loosen_product_MHz_um=float(table["group_product"][g]), loosen_strength=float(table["group_loosen_strength"][g]),
                         trap_tone_MHz=float(table["group_trap_tone_Hz"][g] / 1e6), trap_strength=float(table["group_trap_strength"][g]),
                         trap_plates=TRAPS[table["group_trap_plates"][g]], sequence=record["sequences"][table["group_sequence"][g]],
                         by_size={size: {who: cell(table, made, (table["size"] == s) & pick, [g]) for who, pick in which.items()}
                                  for size, s in order.items()}))
    setting = lambda row: {name: row[name] for name in row if name not in ("by_size",)}
    column = lambda row: groups.index(row["group"])
    find = lambda **wanted: [row for row in rows if all(row[name] == value for name, value in wanted.items())]
    grid = [row for row in rows if row["sequence"] == "line_point_cross" and row["trap_tone_MHz"] == 2.75 and row["loosen_strength"] <= 1]
    limited = [row for row in grid if row["trap_strength"] <= 1]                 # 每片喇叭不超过单片的上限
    single = [row for row in grid if row["trap_plates"] == "pair"]
    summary = dict(simulations=int(table["done"].size), computed=int(table["have"].sum()), finished=int(table["done"].sum()), obvious_factor=OBVIOUS,
                   sizes_computed=sizes,
                   by_size_runs={size: dict(planned=int((table["size"] == s).sum()) * len(groups), computed=int(table["have"][table["size"] == s].sum()),
                                            finished=int(table["done"][table["size"] == s].sum())) for s, size in enumerate(record["sizes"])},
                   starts={size: dict(old=int(((table["size"] == s) & ~table["fresh"]).sum()), new=int(((table["size"] == s) & table["fresh"]).sum()),
                                      diameter_um=[float(v) for v in table["diameter_at_start_um"][table["size"] == s]],
                                      first_pair=[int(v) for v in table["turn"][table["size"] == s]]) for size, s in order.items()},
                   groups=rows, best={}, by_trap={}, last_round={}, fan_and_pair={}, variants={}, repeat={}, course={}, recomputed_chosen={})
    tiles, picks, typical = [], {}, {}
    for size, s in order.items():
        mine = table["size"] == s
        summary["best"][size] = {}
        for name, some in (("overall", grid), ("within_plate_limit", limited)):
            columns = [column(row) for row in some]
            g = best_group(table, made, mine, columns)
            runs, percent = held_out(table, made, mine, columns)
            summary["best"][size][name] = setting(rows[g]) | dict(result=rows[g]["by_size"][size], held_out_runs=runs, held_out_clear_both_percent=percent)
        # 长宽比随时间的图用的两组：每片不超过单片上限的那些里挑出来的那一种，和同一种声阱、不弄松的
        mild = summary["best"][size]["within_plate_limit"]
        still = find(loosen_product_MHz_um=0.0, trap_plates=mild["trap_plates"], trap_strength=mild["trap_strength"], trap_tone_MHz=mild["trap_tone_MHz"],
                     sequence=mild["sequence"])[0]
        picks[size] = (column(mild), column(still))
        summary["course"][size] = dict(group=mild["group"], not_loosened_group=still["group"])
        # 声阱一档一档看：这一档下弄松的各种取法合在一起、不弄松的、这一档里最好的那一种弄松
        summary["by_trap"][size] = []
        for plates, strength in sorted({(row["trap_plates"], row["trap_strength"]) for row in grid}):
            some = [row for row in grid if (row["trap_plates"], row["trap_strength"]) == (plates, strength)]
            loosened, control = [row for row in some if row["loosen_product_MHz_um"]], [row for row in some if not row["loosen_product_MHz_um"]]
            top = rows[best_group(table, made, mine, [column(row) for row in loosened])]
            summary["by_trap"][size].append(dict(trap_plates=plates, trap_strength=strength, loosened=cell(table, made, mine, [column(row) for row in loosened]),
                                                 control=cell(table, made, mine, [column(row) for row in control]),
                                                 best_loosening=dict(loosen_product_MHz_um=top["loosen_product_MHz_um"], loosen_strength=top["loosen_strength"],
                                                                     group=top["group"], **top["by_size"][size]["all"])))
        # 上一轮挑出来的几种（一对喇叭的声阱、强弱 1）：在以前的起点上、在新挑的起点上
        summary["last_round"][size] = [dict(loosen_product_MHz_um=product, loosen_strength=strength, group=row["group"], **row["by_size"][size])
                                       for product, strength in LAST_ROUND
                                       for row in find(loosen_product_MHz_um=product, loosen_strength=strength, trap_strength=1.0, trap_plates="pair",
                                                       trap_tone_MHz=2.75, sequence="line_point_cross")]
        # 三对喇叭合成的声阱，和一对喇叭开到上限、一对喇叭强弱 1 比（弄松的强弱 1 的那几种“音调 × 直径”，和不弄松）
        fan = find(trap_plates="fan3")
        twin = lambda row, strength: next(one for one in single if (one["loosen_product_MHz_um"], one["loosen_strength"], one["trap_strength"])
                                          == (row["loosen_product_MHz_um"], row["loosen_strength"], strength))
        summary["fan_and_pair"][size] = dict(
            each=[dict(loosen_product_MHz_um=row["loosen_product_MHz_um"], three_pairs=row["by_size"][size]["all"],
                       one_pair_at_the_cap=twin(row, 2.5)["by_size"][size]["all"], one_pair_strength_1=twin(row, 1.0)["by_size"][size]["all"]) for row in fan],
            loosened_pooled={name: cell(table, made, mine, [column(one) for one in some if one["loosen_product_MHz_um"]])
                             for name, some in (("three_pairs", fan), ("one_pair_at_the_cap", [twin(row, 2.5) for row in fan]),
                                                ("one_pair_strength_1", [twin(row, 1.0) for row in fan]))})
        # 各换一样的那些组，每一组旁边放它的参照（同一种“音调 × 直径”、弄松的强弱 1、一对喇叭的声阱 2.75 MHz、强弱 2、line_point_cross）
        reference = lambda row: next(one for one in single if (one["loosen_product_MHz_um"], one["loosen_strength"], one["trap_strength"])
                                     == (row["loosen_product_MHz_um"], 1.0 if row["loosen_product_MHz_um"] else 0.0, 2.0))
        summary["variants"][size] = {
            name: [dict(setting(row), result=row["by_size"][size]["all"], reference_group=reference(row)["group"], reference=reference(row)["by_size"][size]["all"],
                        diameter_end_over_start=float(np.nanmedian(made["growth"][mine & table["done"][:, column(row)], column(row)])))
                   for row in some]
            for name, some in (("loosen_strength_1p5", find(loosen_strength=1.5)), ("trap_tone_1p5_MHz", find(trap_tone_MHz=1.5)),
                               ("no_point_trap", find(sequence="alternate")))}
        # 朝同一个方向连着做几遍：每一遍线形声阱结束时的长宽比（只算那一刻没散的）、那一刻没散的和一眼看得出地变了的各占算完的百分之几
        summary["repeat"][size] = []
        for row in find(sequence="repeat"):
            g = column(row)
            done = mine & table["done"][:, g]
            ends = [end for kind, _, end in table["phases"][g] if kind == "line"]
            whole = table["frame_camera_share"][done][:, g][:, ends] >= WHOLE
            ratio = table["ratio"][done][:, g][:, ends]
            summary["repeat"][size].append(dict(setting(row), finished=int(done.sum()),
                                                ratio_after_each_line=[quartiles(ratio[whole[:, k], k])["quartiles"] for k in range(len(ends))],
                                                whole_percent_after_each_line=[float(100 * whole[:, k].mean()) for k in range(len(ends))],
                                                clear_percent_after_each_line=[float(100 * (whole[:, k] & (ratio[:, k] >= OBVIOUS)).mean()) for k in range(len(ends))]))
        # 动画的一格：每片不超过单片上限的那些里挑出来的配法；算完的起点按“两个方向里变得少的那一个”排
        # （量的时候散着的排在最后），取正中的那一个（个数是双数时取靠下的），所以多数做到的那一档画出来的是做到的，多数没做到的画出来的是没做到的
        g = column(mild)
        weaker = np.where(again_made["sound"][:, g], np.minimum(np.log(again_made["line"][:, g]), -np.log(again_made["cross"][:, g])), -np.inf)
        finished = np.flatnonzero(mine & again["done"][:, g])
        typical[size] = int(finished[np.argsort(weaker[finished], kind="stable")[(len(finished) - 1) // 2]])
        why = (f"{size}: the setting chosen among those within the single-plate limit; of its finished runs, ordered by the smaller of the two "
               "shape changes (runs scattered at a measuring moment last), the middle start (the lower middle one when the count is even)")
        tiles.append((typical[size], g, f"{SIZE_WORDS[size].split()[0]}, {table['diameter_at_start_um'][typical[size]]:.0f} µm", why))
        twice = mine & table["done"][:, g] & again["done"][:, g]      # 这一种配法在两边都算完的起点
        summary["recomputed_chosen"][size] = dict(
            group=groups[g], starts=int(twice.sum()),
            **{f"{name}_percent": [float(100 * made[name][twice, g].mean()), float(100 * again_made[name][twice, g].mean())]
               for name in ("clear_line", "clear_cross", "clear_both", "sound")},
            same_verdict_both_directions=int((made["clear_both"][twice, g] == again_made["clear_both"][twice, g]).sum()))
        if size == "medium":   # 同一个中团、同一种声阱、不弄松
            tiles.append((typical[size], column(still), "Same cluster, not loosened", "the same start with the same trap and no loosening"))
    stopped = table["have"] & ~table["done"]                                       # 算过、被仿真器中途停下的
    summary["unfinished"] = [dict(case=int(c), run=int(table["seed"][c]), size=record["sizes"][table["size"][c]], fresh=bool(table["fresh"][c]),
                                  runs=int(stopped[c].sum()), groups=[groups[g] for g in np.flatnonzero(stopped[c])])
                             for c in np.flatnonzero(stopped.any(axis=1))]
    # 另外又算了一遍的全部那些次，和表里的同一次比：到头一个线形声阱结束、到最后，长宽比差多少；三样结论各有几次一样
    twice = table["done"] & again["done"]
    apart = lambda name: np.abs(made[name][twice] - again_made[name][twice])
    summary["recomputed"] = dict(
        runs=int(twice.sum()), loosened_runs=int((twice & (table["group_product"] > 0)[None, :]).sum()),
        line_ratio_difference=quartiles(apart("line")), line_ratio_largest_difference=float(apart("line").max()),
        cross_ratio_difference=quartiles(apart("cross")), cross_ratio_largest_difference=float(apart("cross").max()),
        **{f"same_{name}": int((made[name][twice] == again_made[name][twice]).sum()) for name in ("clear_line", "clear_cross", "clear_both")})
    extend_figure(sizes, rows, summary["best"], out_dir)
    extend_course(table, order, picks, out_dir)
    summary["movie"] = [dict(case=int(c), run=int(table["seed"][c]), group=groups[g], chosen_as=why) for c, g, _, why in tiles]
    if movies == "yes":   # 动画里的点和曲线都用另外算的那几次自己的数
        summary["movie"] = movie(data_dir, movie_dir, again, record, tiles, "Line trap from three pairs\nof plates, every plate\nwithin its limit.",
                                 out_dir / "cycle_extend.mp4", False, STRONG_TOP_KPA)
    (out_dir / "CYCLE_EXTEND.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print("saved", out_dir / "CYCLE_EXTEND.json")


def gentle_figure(kinds, most, panels, box, out_dir):
    """三张热图并排。kinds：每一行的名字；most：最多连着弄松几步；panels：[(行 × 列的数, 色标的名字, 配色, (下端, 上端), 格子里的数怎么写), ...]；
    box：(第几行, 第几列) 画黑框（在最后一张上）。"""
    fig, axes = plt.subplots(1, len(panels), figsize=(style.PAGE_WIDTH_IN, 3.6))
    for k, (ax, (values, name, colours, (low, high), form)) in enumerate(zip(axes, panels)):
        ax.set_facecolor("#EDEDED")
        image = ax.imshow(np.ma.masked_invalid(values), cmap=colours, vmin=low, vmax=high, aspect="auto")
        for (r, c), value in np.ndenumerate(values):
            if np.isfinite(value):
                depth = (np.clip(value, low, high) - low) / (high - low)                    # 这一格的颜色有多深（配色名字以 _r 结尾的是倒着的）
                dark = depth < 0.45 if colours.endswith("_r") else depth > 0.55
                ax.text(c, r, form.format(value), ha="center", va="center", fontsize=TEXT_PT, color="white" if dark else INK)
        ax.set_xticks(range(most), [str(n + 1) for n in range(most)])
        ax.set_yticks(range(len(kinds)), kinds if k == 0 else [])
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_xticks(np.arange(most) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(kinds)) - 0.5, minor=True)
        ax.grid(which="minor", color="white", lw=1.0)
        ax.tick_params(which="minor", length=0)
        ax.set_xlabel("Loosening steps before each trap")
        bar = fig.colorbar(image, ax=ax, orientation="horizontal", location="top", fraction=0.05, pad=0.03, aspect=22)
        bar.set_label(name)
        bar.outline.set_linewidth(0.4)
        bar.ax.tick_params(length=2)
        style.letter(ax, "abc"[k], dx=-0.04, dy=1.24)
    axes[-1].add_patch(plt.Rectangle((box[1] - 0.5, box[0] - 0.5), 1, 1, fill=False, edgecolor=INK, lw=1.2, zorder=4))
    axes[0].set_ylabel("Loosening: frequency × diameter (MHz·µm), pressure on the cluster")
    fig.subplots_adjust(left=0.24, right=0.99, top=0.82, bottom=0.11, wspace=0.08)
    style.save(fig, out_dir, "fig_cycle_gentle")
    plt.close(fig)


def gentle(data_dir, cycle_dir, out_dir, movies="yes"):
    table, record = read(cycle_dir), json.loads((cycle_dir / "PLANS.json").read_text())
    made = outcomes(table)
    groups, per_step = record["groups"], table["per_step"]
    everyone = np.ones(len(table["size"]), bool)
    which = dict(all=everyone, old=~table["fresh"], new=table["fresh"])
    plate_words = dict(pair="", pairs2=", 4 plates", all16=", 16 plates")
    rows = []
    for g, group in enumerate(groups):
        done = table["done"][:, g]
        loosened_at, last = table["phases"][g][0][2], table["phases"][g][-1][2]              # 头一轮弄松结束、全部结束是第几张画面
        product, strength, plates = float(table["group_product"][g]), float(table["group_loosen_strength"][g]), PLATES[table["group_plates"][g]]
        rows.append(dict(group=group, loosen_product_MHz_um=product, loosen_strength=strength, loosen_plates=plates,
                         loosen_steps=int(loosened_at // per_step),                           # 每次压之前连着弄松几步
                         kind="No loosening" if not product else f"{product:g}, {12 * strength:g} kPa{plate_words[plates]}",
                         **{who: cell(table, made, pick, [g]) for who, pick in which.items()},
                         touching_after_first_loosening=quartiles(made["loosened"][done, g]),
                         whole_after_first_loosening_percent=float(100 * (table["frame_camera_share"][done, g, loosened_at] >= WHOLE).mean())
                         if done.any() else None,
                         touching_at_end=quartiles(table["frame_touching"][done, g, last]),
                         diameter_end_over_start=quartiles(made["growth"][done, g]),
                         ratio_at_phase_ends=[float(np.median(table["ratio"][done, g, end])) if done.any() else None for _, _, end in table["phases"][g]]))
    column = lambda row: groups.index(row["group"])
    loosened = [row for row in rows if row["loosen_product_MHz_um"]]
    order = lambda row: (PLATES.index(row["loosen_plates"]), -row["loosen_strength"], row["loosen_product_MHz_um"])
    kinds = list(dict.fromkeys(row["kind"] for row in sorted(loosened, key=order))) + ["No loosening"]
    most = max(row["loosen_steps"] for row in rows)
    at = lambda row: (kinds.index(row["kind"]), row["loosen_steps"] - 1)
    grids = {name: np.full((len(kinds), most), np.nan) for name in ("touching", "sound", "clear_both")}
    for row in rows:
        if row["all"]["finished"]:
            grids["touching"][at(row)] = row["touching_after_first_loosening"]["quartiles"][1]
            grids["sound"][at(row)] = row["all"]["sound_percent"]
            grids["clear_both"][at(row)] = row["all"]["clear_both_percent"]
    best = rows[best_group(table, made, everyone, [column(row) for row in loosened])]
    runs, percent = held_out(table, made, everyone, [column(row) for row in loosened])
    pooled = lambda some: cell(table, made, everyone, [column(row) for row in some])
    single = [row for row in loosened if row["loosen_plates"] == "pair"]
    summary = dict(simulations=int(table["done"].size), computed=int(table["have"].sum()), finished=int(table["done"].sum()), obvious_factor=OBVIOUS,
                   starts=dict(old=int((~table["fresh"]).sum()), new=int(table["fresh"].sum()),
                               diameter_um=[float(v) for v in table["diameter_at_start_um"]], first_pair=[int(v) for v in table["turn"]]),
                   groups=rows, best=dict(best, held_out_runs=runs, held_out_clear_both_percent=percent),
                   # 合起来看（只开头一对弄松的那些）：按连着弄松几步、按团上的声压
                   by_steps={str(n): pooled([row for row in single if row["loosen_steps"] == n]) for n in range(1, most + 1)},
                   by_pressure={f"{12 * strength:g} kPa": {str(n): pooled([row for row in single if row["loosen_strength"] == strength and row["loosen_steps"] == n])
                                                          for n in range(1, most + 1)}
                                for strength in sorted({row["loosen_strength"] for row in single})},
                   unfinished=[dict(case=int(c), run=int(table["seed"][c]), groups=[groups[g] for g in np.flatnonzero(table["have"][c] & ~table["done"][c])])
                               for c in np.flatnonzero((table["have"] & ~table["done"]).any(axis=1))])
    gentle_figure(kinds, most, [(grids["touching"], "Touching neighbours\nafter the first loosening", "Purples_r", (3.5, 6.5), "{:.1f}"),
                                (grids["sound"], "One cluster at both\nmeasuring moments (%)", "Greens", (0, 100), "{:.0f}"),
                                (grids["clear_both"], "Obvious shape change\nin both directions (%)", "Blues", (0, 100), "{:.0f}")], at(best), out_dir)
    # 动画：占得最多的那一种配法里正中的那个起点（排法同第二轮扫描）；同一个起点、只开头一对、同样的“音调 × 直径”和声压、只弄松一步
    # （挑出来的那一种本来就是它的话不画这一格）；同一个起点不弄松
    g = column(best)
    weaker = np.where(made["sound"][:, g], np.minimum(np.log(made["line"][:, g]), -np.log(made["cross"][:, g])), -np.inf)
    finished = np.flatnonzero(table["done"][:, g])
    typical = int(finished[np.argsort(weaker[finished], kind="stable")[(len(finished) - 1) // 2]])
    once = next(row for row in rows if (row["loosen_product_MHz_um"], row["loosen_strength"], row["loosen_plates"], row["loosen_steps"])
                == (best["loosen_product_MHz_um"], best["loosen_strength"], "pair", 1))
    still = next(row for row in rows if not row["loosen_product_MHz_um"])
    steps_word = lambda row: f"{row['loosen_steps']} loosening step" + ("s" if row["loosen_steps"] > 1 else "")
    tiles = [(typical, g, steps_word(best), "the setting with the largest share of runs with an obvious change in both directions; of its finished runs, "
              "ordered by the smaller of the two shape changes (runs scattered at a measuring moment last), the middle start")]
    if once is not best:
        tiles.append((typical, column(once), steps_word(once), "the same start, the same loosening pressure and frequency rule from the first pair of plates, "
                      "one step before each trap"))
    tiles.append((typical, column(still), "Not loosened", "the same start, no loosening"))
    summary["movie"] = [dict(case=int(c), run=int(table["seed"][c]), group=groups[k], chosen_as=why) for c, k, _, why in tiles]
    if movies == "yes":
        summary["movie"] = movie(data_dir, cycle_dir, table, record, tiles, "Same large cluster, traps\nfrom three pairs of plates.\nPanels with fewer steps\n"
                                 "wait for the first panel.", out_dir / "cycle_gentle.mp4", True, STRONG_TOP_KPA)
    (out_dir / "CYCLE_GENTLE.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print("saved", out_dir / "CYCLE_GENTLE.json")


LAW_COLOURS = dict(each="#0072B2", body="#E69F00")     # 两种阻力的算法在数据图里的颜色（同 figures/drag.py）
LAW_WORDS = dict(each="Each particle its own drag", body="Whole-cluster drag")
BODY_MOVIE = dict(medium=36.0, large=30.0)             # 动画用的：每档大小用哪一种弄松（“音调 × 直径”，第二轮扫描挑出来的那两种）


def body_figure(products, sizes, rows, out_dir):
    """rows[大小][算法] = 每一种弄松一项（cell 的结果，另有占算了的全部起点的份额、moved_in_first_loosening_um）。"""
    fig, axes = plt.subplots(1, 3, figsize=(style.PAGE_WIDTH_IN, 2.45))
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.18, top=0.90, wspace=0.34)
    at = np.arange(len(products))
    names = [f"{product:g}" if product else "None" for product in products]
    for ax, size, letter in zip(axes, sizes, "ab"):
        for law in ("each", "body"):
            # 分母是算了的全部起点：半路停在通道尽头的算“没变成”
            for key, line in (("clear_both_of_computed_percent", "-"), ("sound_of_computed_percent", (0, (3, 2)))):
                ax.plot(at, [np.nan if one[key] is None else one[key] for one in rows[size][law]], color=LAW_COLOURS[law], ls=line, lw=1.3 if line == "-" else 0.9,
                        marker="o" if law == "each" else "s", ms=3.0, mfc="white", zorder=3 if line == "-" else 2)
        ax.set_ylim(-5, 150)                          # 100 以上空出来放图例
        ax.set_yticks(range(0, 101, 20))
        ax.set_xticks(at, names)
        ax.set_xlabel("Loosening: frequency × diameter (MHz·µm)")
        ax.set_ylabel(f"{SIZE_WORDS[size]}: share of starts (%)")
        style.letter(ax, letter, dx=-0.17)
    axes[0].legend(handles=[Line2D([], [], color=LAW_COLOURS[law], lw=1.3, marker=marker, ms=3.0, mfc="white", label=LAW_WORDS[law])
                            for law, marker in (("each", "o"), ("body", "s"))]
                   + [Line2D([], [], color=GREY, lw=1.3, label="Obvious change, both directions"),
                      Line2D([], [], color=GREY, lw=0.9, ls=(0, (3, 2)), label="One cluster at both measuring times")],
                   loc="upper left", handletextpad=0.4, borderaxespad=0.2, labelspacing=0.25)
    ax = axes[2]
    for size, line in zip(sizes, ("-", (0, (3, 2)))):
        for law in ("each", "body"):
            moved = [np.nan if one["moved_in_first_loosening_um"]["quartiles"] is None else one["moved_in_first_loosening_um"]["quartiles"][1] for one in rows[size][law]]
            ax.plot(at[:-1], moved[:-1], color=LAW_COLOURS[law], ls=line, lw=1.3, marker="o" if law == "each" else "s", ms=3.0, mfc="white")
    ax.set_yscale("log")
    ax.set_xticks(at[:-1], names[:-1])
    ax.set_xlabel("Loosening: frequency × diameter (MHz·µm)")
    ax.set_ylabel("Shift in the first loosening step (µm)")
    ax.legend(handles=[Line2D([], [], color=GREY, lw=1.3, label="Medium clusters"), Line2D([], [], color=GREY, lw=1.3, ls=(0, (3, 2)), label="Large clusters")],
              loc="center right", handletextpad=0.4, borderaxespad=0.2)
    style.letter(ax, "c", dx=-0.17)
    style.save(fig, out_dir, "fig_cycle_body")
    plt.close(fig)


def body(data_dir, cycle_dir, out_dir, movies, scan_dir, movie_dir=None):
    """“整团阻力”下重算的那一行（cycle_dir）和第二轮扫描里同一行（scan_dir，每个粒子各受各的阻力）一一对照。"""
    scan_dir, movie_dir = Path(scan_dir), Path(movie_dir or scan_dir)
    new, new_record = read(cycle_dir), json.loads((cycle_dir / "PLANS.json").read_text())
    old, old_record = read(scan_dir), json.loads((scan_dir / "PLANS.json").read_text())
    tables = dict(each=old, body=new)
    made = {law: outcomes(table) for law, table in tables.items()}
    # 同一个起点、同一种配法在第二轮扫描里是第几个起点、第几组
    old_case = np.array([int(np.flatnonzero(old["from_case"] == c)[0]) for c in new["from_case"]])
    keys = [name for name in new if name.startswith("group_")]
    old_group = np.array([next(k for k in range(len(old["groups"])) if all(old[name][k] == new[name][g] for name in keys)) for g in range(len(new["groups"]))])
    order = np.argsort(np.where(new["group_product"] > 0, new["group_product"], np.inf), kind="stable")   # 按“音调 × 直径”从小到大，不弄松的放最后
    products = [float(new["group_product"][g]) for g in order]
    sizes = [size for size in new_record["sizes"] if (new["size"] == new_record["sizes"].index(size)).any()]
    rows = {}
    for size in sizes:
        mine = np.flatnonzero(new["size"] == new_record["sizes"].index(size))
        rows[size] = dict(each=[], body=[])
        for g in order:
            for law, starts, column in (("each", old_case[mine], int(old_group[g])), ("body", mine, int(g))):
                table = tables[law]
                pick = np.zeros(len(table["size"]), bool)
                pick[starts] = True
                done = pick & table["done"][:, column]
                have = pick & table["have"][:, column]                 # 算了的（包括半路停在通道尽头的）
                of_all = lambda name: float(100 * made[law][name][have, column].mean()) if have.any() else None
                first_end, last = table["phases"][column][0][2], table["phases"][column][-1][2]     # 头一次弄松结束、全部结束是第几张画面
                rows[size][law].append(dict(
                    group=str(table["groups"][column]), loosen_product_MHz_um=float(table["group_product"][column]), **cell(table, made[law], pick, [column]),
                    computed=int(have.sum()), clear_line_of_computed_percent=of_all("clear_line"), clear_cross_of_computed_percent=of_all("clear_cross"),
                    clear_both_of_computed_percent=of_all("clear_both"), sound_of_computed_percent=of_all("sound"),
                    moved_in_first_loosening_um=quartiles(table["frame_moved_um"][done, column, first_end]),
                    whole_after_first_loosening_percent=float(100 * (table["frame_camera_share"][done, column, first_end] >= WHOLE).mean()) if done.any() else None,
                    touching_after_first_loosening=quartiles(made[law]["loosened"][done, column]),
                    moved_at_end_um=quartiles(table["frame_moved_um"][done, column, last]),
                    whole_at_end_percent=float(100 * made[law]["whole"][done, column].mean()) if done.any() else None,
                    unfinished=[int(table["seed"][c]) for c in np.flatnonzero(pick & table["have"][:, column] & ~table["done"][:, column])]))
    # 整团阻力下，头一次弄松把团挪得越远，后面还压不压得动：算完的、弄松过的那些次按挪动的远近分成三份（停在通道尽头的没有画面，另数）
    loosened = np.flatnonzero(new["group_product"] > 0)
    first_end = np.array([new["phases"][g][0][2] for g in loosened])
    shift = new["frame_moved_um"][:, loosened, first_end]
    by_shift = {}
    for size in sizes:
        mine = (new["size"] == new_record["sizes"].index(size))[:, None]
        done = mine & new["done"][:, loosened] & np.isfinite(shift)      # 那一刻相机一个团也没看见的（挪了多远是 NaN）另数
        edges = np.percentile(shift[done], [0, 100 / 3, 200 / 3, 100])
        thirds = []
        for low, high in zip(edges[:-1], edges[1:]):
            pick = done & (shift >= low) & ((shift < high) | (high == edges[-1]))
            take = lambda name: made["body"][name][:, loosened][pick]
            thirds.append(dict(shift_um=[float(low), float(high)], runs=int(pick.sum()), whole_at_line_end=int(take("line_whole").sum()),
                               clear_line=int(take("clear_line").sum()), clear_cross=int(take("clear_cross").sum()), clear_both=int(take("clear_both").sum()),
                               ratio_after_line=quartiles(take("line")[take("line_whole")])))
        stopped = mine & new["have"][:, loosened] & ~new["done"][:, loosened]
        by_shift[size] = dict(thirds=thirds, stopped_at_channel_end=int(stopped.sum()), computed=int((mine & new["have"][:, loosened]).sum()),
                              not_seen_after_first_loosening=int((mine & new["done"][:, loosened] & ~np.isfinite(shift)).sum()))
    summary = dict(simulations=int(new["done"].size), computed=int(new["have"].sum()), finished=int(new["done"].sum()), obvious_factor=OBVIOUS,
                   products=products, sizes=sizes, rows=rows, whole_cluster_drag_by_shift_in_first_loosening=by_shift)
    body_figure(products, sizes, rows, out_dir)
    # 动画四格：每档大小一个起点（同第二轮扫描的动画），同一种配法，两种算法各一格
    tiles = []
    again = read(movie_dir)
    again_record = json.loads((movie_dir / "PLANS.json").read_text())
    for size, product in BODY_MOVIE.items():
        g = int(np.flatnonzero(new["group_product"] == product)[0])
        # 起点：整团阻力下算完的那些里，头一次弄松把团挪得不多不少的那一个（中位数；个数是双数时取偏小的）。停在通道尽头的那些次没有画面可画
        moved = new["frame_moved_um"][:, g, new["phases"][g][0][2]]
        mine = np.flatnonzero((new["size"] == new_record["sizes"].index(size)) & new["done"][:, g] & np.isfinite(moved))
        case = int(mine[np.argsort(moved[mine])[(len(mine) - 1) // 2]])
        again_case = int(np.flatnonzero(again["from_case"] == new["from_case"][case])[0])
        again_g = next(k for k in range(len(again["groups"])) if all(again[name][k] == new[name][g] for name in keys))
        word = SIZE_WORDS[size][:-1]
        tiles.append((again_case, again_g, f"{word},\n{LAW_WORDS['each'].lower()}", "the same start and setting, each particle its own drag",
                      (movie_dir, again, again_record)))
        tiles.append((case, g, f"{word},\n{LAW_WORDS['body'].lower().replace(' ', chr(10))}",
                      "of the starts that finished under whole-cluster drag, the one with the median shift in the first loosening step"))
    summary["movie"] = [dict(case=int(one[0]), group=int(one[1]), label=one[2].replace("\n", " ")) for one in tiles]
    if movies == "yes":
        summary["movie"] = movie(data_dir, cycle_dir, new, new_record, tiles, "Same start, same recipe.\nLoosen one step, then\nline, point and turned\nline trap "
                                 "(three pairs).\nEach panel has its own\nscale bar.", out_dir / "cycle_body.mp4", False, STRONG_TOP_KPA)
    (out_dir / "CYCLE_BODY.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print("saved", out_dir / "CYCLE_BODY.json")


def main(what, data_dir, cycle_dir, out_dir, movies="yes", movie_dir=None, more_dir=None):
    style.use_arial()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    commands = dict(case=case, scan=scan, gentle=gentle, extend=lambda *most: extend(*most, Path(movie_dir or cycle_dir)),
                    body=lambda *most: body(*most, movie_dir, more_dir))    # body：第五项 = SCAN_DIR，第六项 = MOVIE_DIR
    commands[what](Path(data_dir), Path(cycle_dir), out_dir, movies)


if __name__ == "__main__":
    main(*sys.argv[1:8])
