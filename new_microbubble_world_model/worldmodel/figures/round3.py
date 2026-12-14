"""“大批生成前的改动清单”（2026-12-14，第三轮）各项核对的图和动画（英文）。画法和量法沿用 figures/adjust.py。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境）：
    python -m worldmodel.figures.round3 substep SUBSTEP_DIR OUT_DIR [CASE]
    python -m worldmodel.figures.round3 accept  SITE_JSON BATCH_DIR BEFORE_DIR CHECKS_JSON BEFORE_ACCEPT_JSON OUT_DIR [SEEDS] [CLEAN_DIR ...]
    python -m worldmodel.figures.round3 clean_hold SITE_JSON OUT.mp4 RUN_DIR [RUN_DIR ...]

substep（改动 3a：低音调的步把仿真小步减半重算。SUBSTEP_DIR = data/20261214_run_scripts/r3_substep.py 写出的文件夹；
CASE = 动画做哪一步，形如 seed43_step01，不写 = 这一个），写出：
    fig_round3_substep     a 面积最大的 4 个团各自一步挪了多远：横轴 = 小步 0.51 毫秒那一遍，纵轴 = 另外几遍（同样小步、声源幅值只乘
                             1.000001 的对照；小步 0.255、0.1275 毫秒）；灰带 = 相差不超过一成；空心 = 这一遍里这个团步末找不到了；
                           b 这些团里“挪动的距离和 0.51 毫秒那一遍相差不超过一成”的占多少，按声压分三组（原样、幅值乘 0.316、乘 0.1），
                             每组里对照和减半的小步各一根柱子；
                           c 全部粒子一步位移的中位数，对声源幅值乘的倍数，一条线一步（0.51 毫秒那一遍）
    round3_substep_<CASE>.mp4  动画：同一步、同样的起始位置，四格各是一遍（0.51 毫秒、对照、0.255、0.1275 毫秒）；颜色 = 开始时面积
                             最大的 4 个团。一步里只有 6 张存下来的画面，每张停半秒
accept（改动 4：改完以后重跑的 48 条小批按修订的验收表统计。BEFORE_DIR = 第二轮那一批，CHECKS_JSON = r3_draw_checks.py 写出的
抽法核对，BEFORE_ACCEPT_JSON = 第二轮的 ROUND2_ACCEPT.json（另算的四组干净长段从这里读），CLEAN_DIR = 这一轮另算的“高音调的
干净长段”的几批），写出：
    ROUND3_ACCEPT.json     验收表的全部数（accept_numbers 的说明），第二轮的数放在旁边
    fig_round3_accept      a 运行怎么结束的，两轮；
                           b 高音调的干净长段：10 步以后的长宽比 ÷ 这一段开始时的，一段一个点（对数纵轴；实心 = 这条运行的头一段，
                             空心 = 后面的段，横线 = 中位数）；一列 = 一组（第二轮另算的四组、这一轮另算的两组、48 条小批自己的）；
                           c 线形段里对着的团一步前后长宽比的比值（中位数和上下四分位）：高音调的段、另一类的段里 2 MHz 及以上的步、
                             另一类的段里 2 MHz 以下的步；
                           d 找不到的团按原因分三类，每 100 条样本有几个，两轮；
                           e 按壁的强弱分三档，“有团还在画面里却跟丢”的样本占几成，两轮；
                           f 各类动作各得到多少条样本，两轮
    fig_round3_loudness    a 随机步竖通道里最大声压的累积分布，两轮（竖线 = 6 kPa）；
                           b 2 MHz 及以上的随机步里 40 µm 以上的团一步挪了多远，按总音量分四档（中位数和上下四分位，对数纵轴）；
                           c 随机步里有团找不到的样本占几成，按总音量分四档，2 MHz 以下和 2 MHz 及以上各一条线；
                           d 交给仿真器的用时按这一步的音调分三档各占多少，两轮
    fig_round3_plan        a 这 48 条运行每一步是哪一类动作（一行一条运行；设计步顶上的黑线 = 高音调的段，白点 = 不加扰动的段，
                             随机步颜色越浅总音量越小，没算的步空着）；
                           b 压满 10 步以上的高音调段有几段：按 2000 个种子的动作表平均到 48 条运行（20 步和 30 步各一根柱子）、
                             这 48 个种子的动作表里抽到的、实际算出来的
    round3_run_<编号>.mp4   动画：同 adjust 的 movie（随机步的总音量小于 1 时写在右上角）
clean_hold（近景动画，同 adjust 的 hold：画面跟着声阱对着的团，下面是它沿声阱那条线的长 ÷ 横着的宽），这一节做了两段：
    round3_clean_hold_<编号>.mp4  这一轮另算的两组里同一个种子的两条运行（壁的强弱 0、1）并排
    round3_hold_<编号>.mp4        48 条小批里的一条运行（随机步里画面不动、曲线断开）
量法（adjust.py 里没有的）：
    团一步挪了多远       交给模型的团（一步以后还找得到的）到由它变来的团里得它的泡最多的那一个，两个中心之间的距离
    压长的团挨了低音调   每一步看“最近一次声阱对着的那个团”（这一步是设计步就是这一步对着的）：它还在场的粒子不少于 5 个、八成以上的泡
                         在同一个跟踪到的团里、直径 30 µm 以上、长宽比（粒子位置的协方差里最长方向 ÷ 最短方向的标准差，不管朝哪边）
                         超过 1.5，而这一步的音调在 2 MHz 以下，就算一步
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
from matplotlib.patches import Patch

from ..datagen import camera, designed, helmet, samples
from ..planner import loosen
from . import adjust, style
from .adjust import (ACTION_COLOURS, ACTION_WORDS, ACTIONS, BEFORE_COLOUR, BIG_UM, CAUSE_WORDS, CAUSES, ENDING_WORDS, ENDINGS, LONG_HOLD, LOW_TONE_HZ,
                     TONE_COLOURS, WALL_EDGES, action_of, lettered)
from .architecture import INK, MAIN
from .flow import framed, legend_box
from .hold_modes import DPI, FRAMES_PER_SECOND, HEIGHT_IN, HOLD_FRAMES, WIDTH_IN
from .pairs import GREY, LEGEND_ALPHA, TEXT_PT
from .runs import Run

HERE = Path(__file__).resolve().parents[2]
LIGHT = "#56B4E9"                                                  # 第二种蓝（Okabe–Ito）
HIGH_COLOUR = "#009E73"                                            # 这一轮另算的“高音调的干净长段”两组
ARM_WORDS = dict(dt510="Substep 0.51 ms", dt510_repeat="Substep 0.51 ms,\namplitude × 1.000001", dt255="Substep 0.255 ms", dt1275="Substep 0.1275 ms")
ARM_COLOURS = dict(dt510=INK, dt510_repeat=BEFORE_COLOUR, dt255=MAIN, dt1275=LIGHT)
QUIET = (("full", 1.0, "1"), ("quiet32", 0.316, "0.316"), ("quiet10", 0.1, "0.1"))     # 3a 的三组声压：名字、声源幅值乘多少、图上的字
WITHIN = 0.10                                                      # 3a：团挪动的距离相差不超过这么多算一样
STILL_FRAMES = 5                                                   # 3a 的动画：每张存下来的画面停几帧
LOUD_EDGES = (0.1, 0.1 * 10 ** (1 / 3), 0.1 * 10 ** (2 / 3), 1.0)  # 总音量小于 1 的三档的边（按倍数等分）
LOUD_WORDS = ("1", "0.46–1", "0.22–0.46", "0.1–0.22")              # 四档，从满音量到最弱
TONE_EDGES_HZ = (0.0, 1.0e6, 2.0e6, 3.0e6)                         # 用时按音调分三档的边（每一档含下边）
TONE_WORDS = ("< 1", "1–2", "≥ 2")
MOVE_UM = 40.0                                                     # “弱的步里团动多少”量多大的团
WEAK_PA = 6000.0                                                   # 竖通道里最大声压低于它的算弱的步
PRESSED = 1.5                                                      # 长宽比超过它算压长的团
ONE_CLUSTER = 0.8                                                  # 对着的团至少这么多的泡在同一个跟踪到的团里，才算还是一个团
CLEAN_COLUMNS = (("round2_fixed", "2.75 MHz\nevery step", TONE_COLOURS["fixed"]), ("round2_drawn", "Any of 54\nevery step", TONE_COLOURS["drawn"]),
                 ("round3_high", "Any ≥ 2 MHz\nevery step", HIGH_COLOUR))   # 干净长段的三种音调取法（另算的各组）：名字、列上方的字、颜色


def loud_band(level):
    """总音量落在四档里的第几档：0 = 满音量（1），1、2、3 = 0.46–1、0.22–0.46、0.1–0.22。"""
    return np.where(level >= 1.0, 0, np.where(level >= LOUD_EDGES[2], 1, np.where(level >= LOUD_EDGES[1], 2, 3)))


def spread(values):
    """一组数的个数、中位数、上下四分位、最小最大；空的只有个数。"""
    values = np.asarray(values, float)
    if not len(values):
        return dict(count=0)
    return dict(count=int(len(values)), median=float(np.median(values)), p25=float(np.percentile(values, 25)), p75=float(np.percentile(values, 75)),
                min=float(values.min()), max=float(values.max()))


def cluster_moves(data, rows, least_um):
    """rows 这些样本里，交给模型的团（等效直径不小于 least_um、一步以后还找得到的）一步挪了多远（微米；量法见本文件开头）。
    返回 (位移, 各是哪条样本)。"""
    along, across, area = (samples.NUMBERS.index(name) for name in ("along_um", "across_um", "area_um2"))
    size = data["before_extra"][..., samples.EXTRAS.index("eq_diam_um")]
    moved, where = [], []
    for s in np.flatnonzero(rows):
        for i in np.flatnonzero(data["before_mask"][s] & (size[s] >= least_um) & ~data["lost"][s]):
            came = data["after_from"][s, :, i] * data["after"][s, :, area] * data["after_mask"][s]
            if came.any():
                j = int(np.argmax(came))
                moved.append(np.hypot(data["after"][s, j, along] - data["before"][s, i, along], data["after"][s, j, across] - data["before"][s, i, across]))
                where.append(s)
    return np.array(moved), np.array(where, int)


def principal_aspect(at_m, members, bubbles):
    """这几个粒子的长宽比（位置的协方差里最长方向 ÷ 最短方向的标准差，按每个粒子代表几个泡加权）和直径（微米）。
    at_m：粒子 × 2 的位置（离了场的是空值）。还在场的不到 5 个时量不出来，两个数都是空值。"""
    here = members & np.isfinite(at_m[:, 0])
    if here.sum() < 5:
        return np.nan, np.nan
    weights = bubbles[here] / bubbles[here].sum()
    away = at_m[here] - weights @ at_m[here]
    short, long = np.linalg.eigvalsh((away * weights[:, None]).T @ away)
    return float(np.sqrt(long / short)), float(loosen.DIAMETER * np.sqrt((long + short) / 2) * 1e6)


def pressed_then_low(batch_dir, runs):
    """“压长的团挨了低音调”的每一步（量法见本文件开头）：是哪条运行的第几步、这一步是另一类的设计段还是随机步、音调、
    这一步前后的长宽比。"""
    rows = []
    for r in runs:
        if not r["steps_done"]:
            continue
        run = Run(batch_dir / "runs" / f"run_{r['seed']:06d}")
        k, bubbles = run.knobs, np.bincount(run.start["member_group"], minlength=len(run.radii_m))
        at = run.positions_m[::run.frames_per_step, :, :2].astype(float)
        last = None                                                 # 最近一次声阱对着的那个团的粒子
        for n in range(run.steps):
            if k["step_class"][n] != designed.RANDOM and k["target_particles"][n].any():
                last = k["target_particles"][n]
            if last is None or k["tone_Hz"][n] >= LOW_TONE_HZ:
                continue
            before, wide = principal_aspect(at[n], last, bubbles)
            if not (before > PRESSED and wide >= BIG_UM):
                continue
            inside = last & np.isfinite(at[n][:, 0])
            owner = run.owners(n)[inside]
            held = max((bubbles[inside][owner == ident].sum() for ident in np.unique(owner[owner > 0])), default=0) / bubbles[inside].sum()
            if held < ONE_CLUSTER:
                continue
            rows.append(dict(seed=r["seed"], step=n, source="other_hold" if k["step_class"][n] == designed.DESIGNED else "random_step",
                             tone_MHz=float(k["tone_Hz"][n] / 1e6), loudness=float(k["loudness"][n]), diameter_um=wide, aspect_before=before,
                             aspect_after=principal_aspect(at[n + 1], last, bubbles)[0]))
    return rows


def step_seconds(runs):
    """交给仿真器的用时按步加起来：{(种子, 第几步): 秒}（含这一步里被丢掉重算的那几次）。"""
    spent = {}
    for r in runs:
        for part in r["parts"]:
            spent[(r["seed"], part["step"])] = spent.get((r["seed"], part["step"]), 0.0) + part["call_s"]
    return spent


def by_tone(batch_dir, runs, data):
    """每一步按音调分三档：样本里有团找不到的、有团还在画面里却跟丢的、有泡从尽头离场的各占多少；交给仿真器的用时各档占多少。"""
    lost = data["lost"] & data["before_mask"]
    kept = lost & (1 - data["left_fraction"] - data["outside_fraction"] >= 0.5)
    spent = step_seconds(runs)
    tone_of = {}
    for r in runs:
        tones = np.load(batch_dir / "runs" / f"run_{r['seed']:06d}" / "knobs.npz")["tone_Hz"]
        tone_of.update({(r["seed"], n): float(tones[n]) for n in range(len(tones))})
    seconds, tone = np.array(list(spent.values())), np.array([tone_of[key] for key in spent])
    rows = []
    for word, low, high in zip(TONE_WORDS, TONE_EDGES_HZ[:-1], TONE_EDGES_HZ[1:]):
        here, timed = (data["tone_Hz"] >= low) & (data["tone_Hz"] < high), (tone >= low) & (tone < high)
        rows.append(dict(band_MHz=word, samples=int(here.sum()), with_a_lost_cluster_share=float(lost[here].any(axis=1).mean()),
                         with_a_cluster_lost_in_view_share=float(kept[here].any(axis=1).mean()),
                         with_bubbles_leaving_share=float((data["left_bubbles"][here] > 0).mean()), steps_computed=int(timed.sum()),
                         simulator_core_hours=float(seconds[timed].sum() / 3600), share_of_simulator_time=float(seconds[timed].sum() / seconds.sum()),
                         median_seconds_per_step=float(np.median(seconds[timed]))))
    return rows


def accept_numbers(batch_dir, discs, checks=None):
    """一批小批试算按第三轮修订的验收表统计（第二轮那一批没有总音量、段的类别这些标记，有关的几项就没有）。
    返回 (数, 每一段设计步量到的长宽比)。checks：r3_draw_checks.py 写出的抽法核对（验收表里“和动作表的平均数对照”用）。"""
    made, _ = adjust.batch_numbers(batch_dir)
    summary, data = json.loads((batch_dir / "DATASET.json").read_text()), np.load(batch_dir / "dataset.npz")
    runs = summary["per_run"]
    held = adjust.holds(batch_dir, discs)
    random = data["step_class"] == designed.RANDOM
    lost = data["lost"] & data["before_mask"]
    made["steps_per_run"] = int(max(r["steps_done"] for r in runs))
    made["by_tone"] = by_tone(batch_dir, runs, data)
    peak = data["stem_peak_Pa"][random]
    made["random_steps"] = dict(samples=int(random.sum()), stem_peak_kPa=dict(median=float(np.median(peak) / 1e3), p5=float(np.percentile(peak, 5) / 1e3),
                                                                             p95=float(np.percentile(peak, 95) / 1e3)),
                                below_6kPa=int((peak < WEAK_PA).sum()), below_6kPa_share=float((peak < WEAK_PA).mean()),
                                below_3kPa_share=float((peak < WEAK_PA / 2).mean()))
    moved, where = cluster_moves(data, random & (data["tone_Hz"] >= LOW_TONE_HZ), MOVE_UM)
    made["random_steps"]["clusters_over_40um_at_2MHz_and_above_move_um"] = spread(moved)
    low = random & (data["tone_Hz"] < LOW_TONE_HZ)
    made["random_steps"]["below_2MHz"] = dict(samples=int(low.sum()), with_a_lost_cluster=int(lost[low].any(axis=1).sum()),
                                              share=float(lost[low].any(axis=1).mean()))
    # 线形段（线形、转过去的线形，对着 30 µm 以上的团）里对着的团一步前后长宽比的比值，按这一步的音调分开
    lines = [row for row in held if row["kind"] != "point" and row["diameter_um"] >= BIG_UM]
    ratio = lambda rows, keep: np.array([row["aspect"][m + 1] / row["aspect"][m] for row in rows for m in range(row["steps"])
                                         if keep(row, m) and np.isfinite(row["aspect"][m + 1] / row["aspect"][m])])
    per_step = lambda values: dict(spread(values), below_0p8=int((values < 0.8).sum()))
    made["line_holds_aspect_per_step"] = dict(
        holds=len(lines), steps_at_2MHz_and_above=per_step(ratio(lines, lambda row, m: row["tones_MHz"][m] >= LOW_TONE_HZ / 1e6)),
        steps_below_2MHz=per_step(ratio(lines, lambda row, m: row["tones_MHz"][m] < LOW_TONE_HZ / 1e6)))
    if "loudness" not in data.files:
        return made, held

    level, band = data["loudness"], loud_band(data["loudness"])
    spent = step_seconds(runs)
    seconds = np.array([spent[(int(seed), int(step))] for seed, step in zip(data["seed"], data["step"])])
    made["random_steps"].update(at_full_loudness=int((level[random] == 1.0).sum()), at_full_loudness_share=float((level[random] == 1.0).mean()))
    bands = []
    for k, word in enumerate(LOUD_WORDS):
        here = random & (band == k)
        far = moved[band[where] == k]
        low_here, high_here = here & (data["tone_Hz"] < LOW_TONE_HZ), here & (data["tone_Hz"] >= LOW_TONE_HZ)
        bands.append(dict(loudness=word, samples=int(here.sum()), share_of_random_steps=float(here.sum() / random.sum()),
                          stem_peak_kPa_median=float(np.median(data["stem_peak_Pa"][here]) / 1e3),
                          clusters_over_40um_at_2MHz_and_above_move_um=spread(far),
                          below_2MHz=dict(samples=int(low_here.sum()), with_a_lost_cluster=int(lost[low_here].any(axis=1).sum()),
                                          share=float(lost[low_here].any(axis=1).mean())),
                          at_2MHz_and_above=dict(samples=int(high_here.sum()), with_a_lost_cluster=int(lost[high_here].any(axis=1).sum()),
                                                 share=float(lost[high_here].any(axis=1).mean())),
                          simulator_seconds_per_step=dict(median=float(np.median(seconds[here])), mean=float(seconds[here].mean()),
                                                          total_core_hours=float(seconds[here].sum() / 3600))))
    made["random_steps_by_loudness"] = bands
    # 设计段：高音调的段占多少、压满的有多少、干净的长段压到几倍
    aimed = data["step_class"] == designed.DESIGNED
    high = [row for row in held if row["high_tone"]]
    full = [row for row in high if row["steps"] >= LONG_HOLD]
    clean = [row for row in full if row["perturbation"] == 0 and row["kind"] != "point" and row["diameter_um"] >= BIG_UM and np.isfinite(row["aspect"][LONG_HOLD])]
    made["holds"] = dict(
        holds_computed=len(held), high_tone_holds=len(high), high_tone_share=len(high) / len(held),
        designed_steps=int(aimed.sum()), designed_steps_in_high_tone_holds_share=float(data["high_tone_hold"][aimed].mean()),
        steps_below_2MHz_in_high_tone_holds=int((aimed & (data["high_tone_hold"] == 1) & (data["tone_Hz"] < LOW_TONE_HZ)).sum()),
        holds_of_10_steps_or_more=sum(row["steps"] >= LONG_HOLD for row in held), high_tone_holds_of_10_steps_or_more=len(full),
        clean_high_tone_line_holds_of_10_steps_or_more=[dict(seed=row["seed"], kind=row["kind"], first_step=row["first_step"], steps=row["steps"],
                                                             wall_strength=row["wall_strength"], diameter_um=row["diameter_um"], aspect_at_start=row["aspect"][0],
                                                             aspect_after_10_steps_over_start=row["aspect"][LONG_HOLD] / row["aspect"][0]) for row in clean])
    if checks is not None:
        plan = checks[f"plans_{made['steps_per_run']}_steps"]
        made["holds"]["high_tone_holds_of_10_steps_or_more_expected"] = dict(
            from_2000_seeds_per_run=plan["per_run"]["high_tone_holds_of_10_steps_or_more"],
            from_2000_seeds_for_these_runs=plan["per_run"]["high_tone_holds_of_10_steps_or_more"] * len(runs),
            drawn_for_seeds_0_to_47=plan["in_seeds_0_to_47"]["high_tone_holds_of_10_steps_or_more"])
    high_lines = [row for row in lines if row["high_tone"]]
    other_lines = [row for row in lines if not row["high_tone"]]
    made["line_holds_aspect_per_step"].update(
        high_tone_holds=dict(holds=len(high_lines), **per_step(ratio(high_lines, lambda row, m: True))),
        other_holds_steps_at_2MHz_and_above=per_step(ratio(other_lines, lambda row, m: row["tones_MHz"][m] >= LOW_TONE_HZ / 1e6)),
        other_holds_steps_below_2MHz=per_step(ratio(other_lines, lambda row, m: row["tones_MHz"][m] < LOW_TONE_HZ / 1e6)))
    hit = pressed_then_low(batch_dir, runs)
    change = lambda rows: spread([row["aspect_after"] / row["aspect_before"] for row in rows if np.isfinite(row["aspect_after"])])
    made["pressed_clusters_hit_by_a_low_tone"] = dict(
        steps=len(hit), in_other_holds=sum(row["source"] == "other_hold" for row in hit), in_random_steps=sum(row["source"] == "random_step" for row in hit),
        runs=len({row["seed"] for row in hit}), aspect_after_over_before=change(hit), each=hit)
    halved = data["substep_halvings"]
    particles = np.array([r["particles"] for r in runs])
    run_seconds = np.array([r["seconds"] for r in runs])
    made["cost"] = dict(
        core_hours_total=float(run_seconds.sum() / 3600), core_hours_per_run_mean=float(run_seconds.mean() / 3600),
        simulator_core_hours=float(sum(spent.values()) / 3600),
        runs_over_400_particles=int((particles > adjust.COSTLY_PARTICLES).sum()),
        share_of_time_in_runs_over_400_particles=float(run_seconds[particles > adjust.COSTLY_PARTICLES].sum() / run_seconds.sum()),
        steps_recomputed_with_a_halved_substep=int((halved > 0).sum()), of_them_halved_twice=int((halved > 1).sum()),
        runs_with_a_recomputed_step=len({int(seed) for seed in data["seed"][halved > 0]}),
        recomputed_steps=[dict(seed=int(data["seed"][s]), step=int(data["step"][s]), halvings=int(halved[s]), tone_MHz=float(data["tone_Hz"][s] / 1e6),
                               loudness=float(level[s]), action=action_of(data["step_class"][s], data["trap_kind"][s])) for s in np.flatnonzero(halved > 0)],
        simulator_seconds_discarded=float(sum(part["call_s"] for r in runs for part in r["parts"] if part["redone"])),
        longest_run=dict(zip(("seed", "particles", "seconds"), max(((r["seed"], r["particles"], r["seconds"]) for r in runs), key=lambda t: t[2]))))
    return made, held


def substep(substep_dir, out_dir, case="seed43_step01"):
    substep_dir, out_dir = Path(substep_dir), Path(out_dir)
    style.use_arial()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    cases = json.loads((substep_dir / "SUBSTEP.json").read_text())
    pairs_of = {}                                                    # (哪一组声压, 哪一遍) → [(基准那一遍的团, 这一遍的同一个团), ...]
    for one in cases:
        for group, arms in one["groups"].items():
            for arm in arms[1:]:
                pairs_of.setdefault((group, arm), []).extend(
                    (a, b) for a, b in zip(one["arms"][arms[0]]["clusters"], one["arms"][arm]["clusters"]) if "move_um" in a and "move_um" in b)
    close = {key: [abs(b["move_um"] - a["move_um"]) <= WITHIN * a["move_um"] for a, b in rows] for key, rows in pairs_of.items()}
    turned = {key: [abs((b["direction_deg"] - a["direction_deg"] + 180) % 360 - 180) for a, b in rows] for key, rows in pairs_of.items()}
    lost = lambda one, arm: [cluster["lost"] for cluster in one["arms"][arm]["clusters"]]
    numbers = dict(
        rule=f"cluster displacement within {WITHIN:.0%} of the first arm of the group; same lost set = the same clusters are not found at the end of the step",
        cases=[dict(case=one["case"], tone_MHz=one["tone_Hz"] / 1e6, stem_peak_kPa=one["stem_peak_Pa"] / 1e3, wall_strength=one["wall_strength"],
                    particles_at_start=one["particles_at_start"], cluster_particles=[c["particles"] for c in one["arms"]["dt510"]["clusters"]]) for one in cases],
        arms={f"{group}/{arm}": dict(
            clusters=len(rows), within_10_percent=int(np.sum(close[(group, arm)])),
            distance_difference_median=float(np.median([abs(b["move_um"] - a["move_um"]) / a["move_um"] for a, b in rows])),
            direction_difference_deg_median=float(np.median(turned[(group, arm)])),
            steps_with_the_same_lost_set=sum(lost(one, one["groups"][group][0]) == lost(one, arm) for one in cases if arm in one["arms"]),
            steps=sum(arm in one["arms"] for one in cases),
            clusters_lost=sum(sum(lost(one, arm)) for one in cases if arm in one["arms"]),
            clusters_lost_in_the_first_arm=sum(sum(lost(one, one["groups"][group][0])) for one in cases if arm in one["arms"]),
            particles_left=sum(one["arms"][arm].get("particles_left", 0) for one in cases if arm in one["arms"]),
            simulator_seconds=sum(one["arms"][arm]["simulator_s"] for one in cases if arm in one["arms"]),
            simulator_seconds_of_the_first_arm=sum(one["arms"][one["groups"][group][0]]["simulator_s"] for one in cases if arm in one["arms"]))
            for (group, arm), rows in pairs_of.items()},
        particle_move_median_um={one["case"]: {arm: got.get("particle_move_median_um") for arm, got in one["arms"].items()} for one in cases},
        runs_stopped=[f"{one['case']}/{arm}" for one in cases for arm, got in one["arms"].items() if not got["complete"]])
    (out_dir / "ROUND3_SUBSTEP.json").parent.mkdir(parents=True, exist_ok=True)
    (out_dir / "ROUND3_SUBSTEP.json").write_text(json.dumps(numbers, indent=1) + "\n")
    print(json.dumps({key: value for key, value in numbers.items() if key != "cases"}, indent=1))

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(style.PAGE_WIDTH_IN, 2.75))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.155, top=0.83, wspace=0.42)
    span = np.array([20.0, 2500.0])
    a.fill_between(span, span * (1 - WITHIN), span * (1 + WITHIN), color="#E4E4E4", lw=0, zorder=1)
    a.plot(span, span, color=GREY, lw=0.6, zorder=2)
    for arm in ("dt510_repeat", "dt255", "dt1275"):
        for first, other in pairs_of.get(("full", arm), []):
            a.plot(first["move_um"], other["move_um"], ls="none", marker="o", ms=3.4, mfc="white" if other["lost"] else ARM_COLOURS[arm], mec=ARM_COLOURS[arm],
                   mew=0.8, zorder=3)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(*span)
    a.set_ylim(*span)
    a.set_xlabel("Cluster displacement in one step,\nsubstep 0.51 ms (µm)")
    a.set_ylabel("Same cluster, other computation (µm)")
    fig.legend(handles=[Patch(facecolor=BEFORE_COLOUR, edgecolor="none", label="Same substep (0.51 ms), source amplitude × 1.000001"),
                        Patch(facecolor=MAIN, edgecolor="none", label="Substep halved (0.255 ms)"),
                        Patch(facecolor=LIGHT, edgecolor="none", label="Substep quartered (0.1275 ms)"),
                        Line2D([], [], ls="none", marker="o", ms=3.4, mfc="white", mec=GREY, mew=0.8, label="a: cluster not found after the step"),
                        Patch(facecolor="#E4E4E4", edgecolor="none", label=f"a: within {WITHIN:.0%} of the 0.51 ms computation")],
               loc="upper left", bbox_to_anchor=(0.07, 0.995), ncol=3, fontsize=TEXT_PT, frameon=False, handlelength=1.0, handletextpad=0.4, labelspacing=0.3,
               columnspacing=1.6, borderaxespad=0.0)
    # b：三组声压各有“对照”“减半”两根柱子（原样的那一组另有“再减半”）
    kinds = (("repeat", BEFORE_COLOUR), ("half", MAIN), ("quarter", LIGHT))
    arm_of = dict(full=dict(repeat="dt510_repeat", half="dt255", quarter="dt1275"), quiet32=dict(repeat="quiet32_repeat", half="quiet32_dt255"),
                  quiet10=dict(repeat="quiet10_repeat", half="quiet10_dt255"))
    rising = QUIET[::-1]                                             # 从最弱到原样，和 c 图的横轴同一个方向
    for g, (group, _, word) in enumerate(rising):
        present = [(kind, colour) for kind, colour in kinds if (group, arm_of[group].get(kind)) in close]
        for k, (kind, colour) in enumerate(present):
            flags = close[(group, arm_of[group][kind])]
            x = g + (k - (len(present) - 1) / 2) * 0.29
            b.bar(x, 100 * np.mean(flags), width=0.26, color=colour, zorder=3)
            b.text(x, 100 * np.mean(flags) + 1.5, f"{int(np.sum(flags))}/{len(flags)}", ha="center", va="bottom", fontsize=TEXT_PT - 2.5, color=INK)
    b.set_xticks(range(len(rising)))
    b.set_xticklabels([word for _, _, word in rising])
    b.set_xlim(-0.6, len(rising) - 0.4)
    b.set_ylim(0, 112)
    b.set_yticks([0, 25, 50, 75, 100])
    b.set_xlabel("Source amplitude ÷ amplitude as drawn")
    b.set_ylabel(f"Clusters displaced within {WITHIN:.0%}\nof the 0.51 ms computation (%)")
    for one in cases:
        points = [(factor, one["arms"][one["groups"][group][0]]["particle_move_median_um"]) for group, factor, _ in QUIET if one["groups"][group]]
        c.plot(*zip(*points), color=MAIN, lw=0.9, marker="o", ms=3.2, mfc=MAIN, mec="white", mew=0.4, zorder=3)
    c.set_xscale("log")
    c.set_yscale("log")
    c.set_xticks([factor for _, factor, _ in QUIET])
    c.set_xticklabels([word for _, _, word in QUIET])
    c.minorticks_off()
    c.set_xlim(0.075, 1.35)
    low, high = c.get_ylim()
    marks = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000)
    low, high = max(tick for tick in marks if tick <= low), min(tick for tick in marks if tick >= high)   # 纵轴的两头落在刻度上
    ticks = [tick for tick in marks if low <= tick <= high]
    c.set_ylim(low, high)
    c.set_yticks(ticks)
    c.set_yticklabels([f"{tick:g}" for tick in ticks])
    c.set_xlabel("Source amplitude ÷ amplitude as drawn")
    c.set_ylabel("Median particle displacement\nin one step (µm)")
    lettered(fig, (a, b, c), dx=0.065)
    style.save(fig, out_dir, "fig_round3_substep")
    plt.close(fig)

    # 动画：一步、四遍并排。四个团的粒子按开始那张画面的分割定（同 r3_substep.py 的 numbers）
    folder, arms = substep_dir / case, ("dt510", "dt510_repeat", "dt255", "dt1275")
    result = json.loads((folder / "dt510" / "RESULT.json").read_text())
    loaded = {arm: np.load(folder / arm / "result.npz") for arm in arms}
    view, cam = result["view_centre_y_m"], result["camera"]
    labels, largest = camera.largest_blobs(loaded["dt510"]["pictures"][0], cam["background_grey"], 4)
    first = camera.labelled(loaded["dt510"]["positions_m"][0], view, cam, labels)
    colours = np.full(len(first), GREY, dtype=object)
    for label, colour in zip(largest, style.CLUMP_COLOURS):
        colours[first == label] = colour
    rows, cols = cam["shape_px"]
    half_along, half_across = cols * cam["um_per_px"] / 2, rows * cam["um_per_px"] / 2
    centre = view * 1e6
    radii_um = loaded["dt510"]["radii_m"] * 1e6
    tall = (HEIGHT_IN - 0.05 - 0.04 - 0.30) / 2                      # 两排格子，下面留一行字
    wide = tall * half_along / half_across
    edge = (WIDTH_IN - 2 * wide - 0.04) / 2
    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=DPI)
    place = lambda x, y, w, h: fig.add_axes([x / WIDTH_IN, y / HEIGHT_IN, w / WIDTH_IN, h / HEIGHT_IN])
    dots, spots = {}, {}
    for k, arm in enumerate(arms):
        ax = place(edge + (k % 2) * (wide + 0.04), HEIGHT_IN - 0.05 - tall - (k // 2) * (tall + 0.04), wide, tall)
        ax.set_facecolor("#F4F4F4")
        x = loaded[arm]["positions_m"]
        spots[arm] = np.where(np.isfinite(x[:, :, :1]), x[:, :, [1, 0]] * 1e6, 1e9)
        dots[arm] = EllipseCollection(2 * radii_um, 2 * radii_um, 0.0, units="xy", offsets=spots[arm][0], offset_transform=ax.transData,
                                      facecolors=list(colours), edgecolors="white", linewidths=0.12, zorder=6)
        ax.add_collection(dots[arm])
        ax.set_xlim(centre - half_along, centre + half_along)
        ax.set_ylim(half_across, -half_across)
        framed(ax)
        legend_box(ax, [Line2D([], [], color=ARM_COLOURS[arm], lw=1.6, label=ARM_WORDS[arm])])
        if k == 0:
            ax.plot([centre + half_along - 260, centre + half_along - 60], [half_across - 70] * 2, color=INK, lw=1.4, solid_capstyle="butt", zorder=7)
            ax.text(centre + half_along - 160, half_across - 95, "200 µm", ha="center", va="bottom", fontsize=TEXT_PT, color=INK, zorder=7)
        if k == 1:
            clock = ax.text(0.985, 0.97, "", transform=ax.transAxes, ha="right", va="top", fontsize=TEXT_PT, color=INK, zorder=7,
                            bbox=dict(facecolor="white", edgecolor="none", alpha=LEGEND_ALPHA, pad=1.5))
    fig.text(edge / WIDTH_IN, 0.10 / HEIGHT_IN, f"One step at {result['tone_Hz'] / 1e6:g} MHz, peak pressure in the channel {result['stem_peak_Pa'] / 1e3:.0f} kPa; "
             "colours: the four largest clusters at the start of the step", ha="left", va="bottom", fontsize=TEXT_PT, color=INK)
    times_s = loaded["dt510"]["times_s"]

    def show(frame):
        for arm in arms:
            dots[arm].set_offsets(spots[arm][frame])
        clock.set_text(f"t = {1e3 * times_s[frame]:.0f} ms")

    path = out_dir / f"round3_substep_{case}.mp4"
    writer = FFMpegWriter(fps=FRAMES_PER_SECOND, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "16"])
    with writer.saving(fig, str(path), dpi=DPI):
        for frame in [f for f in range(len(times_s)) for _ in range(STILL_FRAMES)] + [len(times_s) - 1] * HOLD_FRAMES:
            show(frame)
            writer.grab_frame()
    style.save(fig, out_dir, path.stem)
    plt.close(fig)
    print("saved", path)


def paired_bars(ax, pair, names, value, label, words, apart=False):
    """两轮并排的柱子。pair：((这一轮的数, 颜色, 图例上的字, 往哪边错开), …)；value(数, 名字) → 柱高，label → 柱顶上写什么。
    apart：柱子窄、数字比柱子宽时，两轮的数各往外侧靠，免得压在一起。"""
    for numbers, colour, _, side in pair:
        heights = [value(numbers, name) for name in names]
        ax.bar(np.arange(len(names)) + side, heights, width=0.36, color=colour, zorder=3)
        for k, name in enumerate(names):
            ax.text(k + (np.sign(side) * 0.03 if apart else side), heights[k], label(numbers, name), ha=("right" if side < 0 else "left") if apart else "center",
                    va="bottom", fontsize=TEXT_PT - 1, color=INK)
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels([words[name] for name in names])
    ax.set_xlim(-0.6, len(names) - 0.4)


def quartile_mark(ax, x, numbers, colour, note=None):
    """一个中位数的点，带上下四分位的竖线；note：写在竖线上方的字。一个数都没有的那一档不画。"""
    if not numbers["count"]:
        return
    ax.plot([x, x], [numbers["p25"], numbers["p75"]], color=colour, lw=1.0, zorder=3)
    ax.plot(x, numbers["median"], ls="none", marker="o", ms=4.2, mfc=colour, mec="white", mew=0.4, zorder=4)
    if note is not None:
        ax.annotate(note, (x, numbers["p75"]), xytext=(0, 2.5), textcoords="offset points", ha="center", va="bottom", fontsize=TEXT_PT - 1, color=INK)


def accept(site_json, batch_dir, before_dir, checks_json, before_accept_json, out_dir, seeds=None, *clean_dirs):
    site, batch_dir, before_dir, out_dir = json.loads(Path(site_json).read_text()), Path(batch_dir), Path(before_dir), Path(out_dir)
    style.use_arial()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    checks, old = json.loads(Path(checks_json).read_text()), json.loads(Path(before_accept_json).read_text())
    runs = json.loads((batch_dir / "DATASET.json").read_text())["per_run"]
    cfg = json.loads((batch_dir / "runs" / f"run_{runs[0]['seed']:06d}" / "RUN.json").read_text())["config"]
    discs = helmet.load_discs(HERE / cfg["helmet"]["file"])
    now, held = accept_numbers(batch_dir, discs, checks)
    before, _ = accept_numbers(before_dir, discs)
    data, data_before = np.load(batch_dir / "dataset.npz"), np.load(before_dir / "dataset.npz")

    # 干净的长段（不加扰动、线形或转过去的线形、对着 30 µm 以上的团、连着算完至少 10 步）：10 步以后的长宽比 ÷ 开始时的。
    # 一组 = (音调怎么取, 壁的强弱)；第二轮另算的四组从它的验收记录里读，这一轮另算的几组现算，小批自己的只算高音调的段
    groups = []                                                      # (哪一种取法, 壁的强弱或 None = 小批自己的, [(比值, 是不是头一段), …])
    for name, kind in (("fixed_s0", "round2_fixed"), ("fixed_s1", "round2_fixed"), ("drawn_s0", "round2_drawn"), ("drawn_s1", "round2_drawn")):
        rows = [row for row in old["clean_long_line_holds"]["holds"] if row["folder"] == name]
        groups.append((kind, rows[0]["wall_strength"], [(row["aspect"][LONG_HOLD] / row["aspect"][0], row["first_step"] == 0) for row in rows]))
    for folder in map(Path, clean_dirs):
        rows = [row for row in adjust.holds(folder, discs) if row["perturbation"] == 0 and row["kind"] != "point" and row["steps"] >= LONG_HOLD
                and row["diameter_um"] >= BIG_UM and np.isfinite(row["aspect"][LONG_HOLD])]
        groups.append(("round3_high", rows[0]["wall_strength"], [(row["aspect"][LONG_HOLD] / row["aspect"][0], row["first_step"] == 0) for row in rows]))
    groups.append(("batch", None, [(row["aspect_after_10_steps_over_start"], row["first_step"] == 0)
                                   for row in now["holds"]["clean_high_tone_line_holds_of_10_steps_or_more"]]))
    clean_numbers = [dict(tones=kind, wall_strength=strength, holds=len(rows), aspect_after_10_steps_over_start=spread([value for value, _ in rows]),
                          holds_over_1p5=sum(value > 1.5 for value, _ in rows), holds_over_1p2=sum(value > 1.2 for value, _ in rows),
                          first_hold_of_the_run=spread([value for value, head in rows if head]), later_holds=spread([value for value, head in rows if not head]))
                     for kind, strength, rows in groups]

    pair = ((before, BEFORE_COLOUR, f"Second round ({before['steps_per_run']} steps per run)", -0.19), (now, MAIN, f"Third round ({now['steps_per_run']} steps per run)", 0.19))
    fig = plt.figure(figsize=(style.PAGE_WIDTH_IN, 4.9))
    grid = fig.add_gridspec(2, 1, left=0.075, right=0.985, bottom=0.10, top=0.895, hspace=0.62)
    a, b, c = grid[0].subgridspec(1, 3, width_ratios=(0.72, 1.38, 1.0), wspace=0.46).subplots()
    d, e, f = grid[1].subgridspec(1, 3, wspace=0.40).subplots()
    fig.legend(handles=[Patch(facecolor=colour, edgecolor="none", label=word) for _, colour, word, _ in pair]
               + [Line2D([], [], ls="none", marker="o", ms=3.0, mfc=GREY, mec=GREY, mew=0.8, label="b: first hold of the run"),
                  Line2D([], [], ls="none", marker="o", ms=3.0, mfc="white", mec=GREY, mew=0.8, label="b: later hold")],
               loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=TEXT_PT, frameon=False, handlelength=1.2, columnspacing=1.8, handletextpad=0.4,
               borderaxespad=0.3)
    happened = [kind for kind in ENDINGS if before["runs_by_end"][kind] or now["runs_by_end"][kind]]
    paired_bars(a, pair, happened, lambda numbers, name: numbers["runs_by_end"][name], lambda numbers, name: f"{numbers['runs_by_end'][name]}", ENDING_WORDS)
    a.set_ylabel("Runs")
    a.set_ylim(0, 1.18 * max(before["runs_started"], now["runs_started"]))
    # b：一段一个点；一列 = 一组
    low, high = 0.25, 8.0
    place_of = dict(round2_fixed=0.0, round2_drawn=2.6, round3_high=5.2, batch=8.1)
    colour_of = dict({kind: colour for kind, _, colour in CLEAN_COLUMNS}, batch=INK)
    ticks = []
    for kind, strength, rows in groups:
        centre = place_of[kind] + (1.0 if strength else 0.0)
        ticks.append((centre, f"{WALL_EDGES[0]:g}–{WALL_EDGES[-1]:g}" if strength is None else f"{strength:g}"))
        values = np.array([value for value, _ in rows])
        offsets = (np.argsort(np.argsort(values)) % 5 - 2) * 0.11
        for (value, head), offset in zip(rows, offsets):
            b.plot(centre + offset, np.clip(value, low / 1.12, high * 1.12), ls="none", marker="v" if value < low else "^" if value > high else "o", ms=3.0,
                   mfc=colour_of[kind] if head else "white", mec=colour_of[kind], mew=0.8, zorder=3)
        if len(values):
            b.plot([centre - 0.38, centre + 0.38], [np.median(values)] * 2, color=INK, lw=1.2, zorder=4)
    b.axhline(1.0, color=GREY, lw=0.6, zorder=1)
    b.axhline(1.5, color=GREY, lw=0.6, ls=(0, (3, 2)), zorder=1)
    for kind, words, _ in CLEAN_COLUMNS:
        b.text(place_of[kind] + 0.5, 1.03, words, transform=b.get_xaxis_transform(), ha="center", va="bottom", fontsize=TEXT_PT - 1, color=INK, linespacing=1.1)
    b.text(place_of["batch"], 1.03, f"{len(runs)}-run\nbatch", transform=b.get_xaxis_transform(), ha="center", va="bottom", fontsize=TEXT_PT - 1, color=INK,
           linespacing=1.1)
    b.set_yscale("log")
    b.set_ylim(low / 1.3, high * 1.3)
    b.set_yticks([0.25, 0.5, 1, 1.5, 2, 4, 8])
    b.set_yticklabels(["0.25", "0.5", "1", "1.5", "2", "4", "8"])
    b.minorticks_off()
    b.set_xlim(-0.7, 8.8)
    b.set_xticks([x for x, _ in ticks])
    b.set_xticklabels([word for _, word in ticks])
    b.set_xlabel("Wall strength of the run")
    b.set_ylabel("Cluster length ÷ width after\n10 steps, relative to the start")
    # c：线形段里对着的团一步前后长宽比的比值
    steps_of = now["line_holds_aspect_per_step"]
    marks = ((0.0, before["line_holds_aspect_per_step"]["steps_at_2MHz_and_above"], BEFORE_COLOUR, "≥ 2"),
             (1.0, before["line_holds_aspect_per_step"]["steps_below_2MHz"], BEFORE_COLOUR, "< 2"),
             (2.8, steps_of["high_tone_holds"], MAIN, "≥ 2"),
             (4.6, steps_of["other_holds_steps_at_2MHz_and_above"], MAIN, "≥ 2"),
             (5.6, steps_of["other_holds_steps_below_2MHz"], MAIN, "< 2"))
    for x, numbers, colour, _ in marks:
        quartile_mark(c, x, numbers, colour, f"{numbers['count']}")
    for x, words in ((0.5, "All\nholds"), (2.8, "High-frequency\nholds"), (5.1, "Other\nholds")):
        c.text(x, 1.03, words, transform=c.get_xaxis_transform(), ha="center", va="bottom", fontsize=TEXT_PT - 1, color=INK, linespacing=1.1)
    c.axhline(1.0, color=GREY, lw=0.6, zorder=1)
    c.set_xticks([x for x, _, _, _ in marks])
    c.set_xticklabels([word for _, _, _, word in marks])
    c.set_xlim(-0.6, 6.2)
    low, high = c.get_ylim()
    c.set_ylim(low, high + 0.14 * (high - low))                     # 给竖线上方的个数留地方，不顶到列上方的字
    c.set_xlabel("Frequency of the step (MHz), line traps")
    c.set_ylabel("Aimed cluster length ÷ width,\nafter one step ÷ before")
    per_100 = lambda numbers, name: 100 * numbers["lost_clusters_by_cause"][name] / numbers["samples"]
    paired_bars(d, pair, CAUSES, per_100, lambda numbers, name: f"{numbers['lost_clusters_by_cause'][name]}", CAUSE_WORDS)
    d.set_ylabel("Clusters not found per 100 samples")
    d.set_ylim(0, 1.22 * max(per_100(numbers, name) for numbers in (before, now) for name in CAUSES))
    bands = range(len(now["lost_in_view_by_wall_strength"]))
    paired_bars(e, pair, list(bands), lambda numbers, k: 100 * numbers["lost_in_view_by_wall_strength"][k]["share"],
                lambda numbers, k: f"{numbers['lost_in_view_by_wall_strength'][k]['samples_with_a_cluster_lost_in_view']}",
                [f"{band['from_strength']:g}–{band['below_strength']:g}" for band in now["lost_in_view_by_wall_strength"]])
    e.set_ylim(0, 1.25 * max(100 * band["share"] for numbers in (before, now) for band in numbers["lost_in_view_by_wall_strength"]))
    e.set_xlabel("Wall strength of the run")
    e.set_ylabel("Samples with a cluster in view\nbut not tracked (%)")
    paired_bars(f, pair, ACTIONS, lambda numbers, name: numbers["samples_by_action"][name], lambda numbers, name: f"{numbers['samples_by_action'][name]}",
                {name: ACTION_WORDS[name].replace(" trap", "\ntrap").replace("Rescue point", "Rescue\npoint").replace("Turned line", "Turned\nline") for name in ACTIONS},
                apart=True)
    f.set_ylabel("Samples")
    f.set_ylim(0, 1.15 * max(numbers["samples_by_action"][name] for numbers in (before, now) for name in ACTIONS))
    lettered(fig, (a, b, c, d, e, f), dx=0.065)
    style.save(fig, out_dir, "fig_round3_accept")
    plt.close(fig)

    # 总音量（改动 5）和用时
    fig, axes = plt.subplots(2, 2, figsize=(style.PAGE_WIDTH_IN, 4.9))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.10, top=0.93, wspace=0.30, hspace=0.42)
    (a, b), (c, d) = axes
    for values, colour, word in ((data_before["stem_peak_Pa"][data_before["step_class"] == designed.RANDOM], BEFORE_COLOUR, pair[0][2]),
                                 (data["stem_peak_Pa"][data["step_class"] == designed.RANDOM], MAIN, pair[1][2])):
        ordered = np.sort(values) / 1e3
        a.step(ordered, 100 * np.arange(1, len(ordered) + 1) / len(ordered), where="post", color=colour, lw=1.2,
               label=f"{word.split(' (')[0]} ({len(ordered)} steps)")
    a.axvline(WEAK_PA / 1e3, color=GREY, lw=0.6, ls=(0, (3, 2)), zorder=1)
    a.set_xscale("log")
    a.set_xlim(0.5, 35)
    a.set_xticks([0.5, 1, 2, 6, 10, 30])
    a.set_xticklabels(["0.5", "1", "2", "6", "10", "30"])
    a.minorticks_off()
    a.set_ylim(0, 100)
    a.set_xlabel("Peak pressure amplitude in the channel in a random step (kPa)")
    a.set_ylabel("Random steps at or below this pressure (%)")
    a.legend(loc="upper left", fontsize=TEXT_PT, frameon=False, handlelength=1.4, labelspacing=0.3, borderaxespad=0.3)
    levels = now["random_steps_by_loudness"]
    for k, band in enumerate(levels):
        quartile_mark(b, k, band["clusters_over_40um_at_2MHz_and_above_move_um"], MAIN, f"{band['clusters_over_40um_at_2MHz_and_above_move_um']['count']}")
    quartile_mark(b, -0.28, before["random_steps"]["clusters_over_40um_at_2MHz_and_above_move_um"], BEFORE_COLOUR,
                  f"{before['random_steps']['clusters_over_40um_at_2MHz_and_above_move_um']['count']}")
    b.set_yscale("log")
    low, high = b.get_ylim()
    ticks = [tick for tick in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500) if low <= tick <= high]
    b.set_yticks(ticks)
    b.set_yticklabels([f"{tick:g}" for tick in ticks])
    b.minorticks_off()
    b.set_xticks(range(len(LOUD_WORDS)))
    b.set_xticklabels(LOUD_WORDS)
    b.set_xlim(-0.7, len(LOUD_WORDS) - 0.5)
    b.set_xlabel(f"Loudness of the random step\n(steps at 2 MHz and above, clusters of {MOVE_UM:g} µm or more)")
    b.set_ylabel("Cluster displacement in one step (µm)")
    for key, colour, word, side in (("below_2MHz", "#D55E00", "Random steps below 2 MHz", "left"),
                                    ("at_2MHz_and_above", MAIN, "Random steps at 2 MHz and above", "right")):
        c.plot(range(len(levels)), [100 * band[key]["share"] for band in levels], color=colour, lw=1.2, marker="o", ms=4.0, mfc=colour, mec="white", mew=0.4,
               label=word, zorder=3)
        for k, band in enumerate(levels):      # 2 MHz 以下那条线的数写在点的右上，另一条写在点下面，两个点重在一起时也不压字
            c.annotate(f"{band[key]['with_a_lost_cluster']}/{band[key]['samples']}", (k, 100 * band[key]["share"]),
                       xytext=(3, 3) if side == "left" else (0, -4), textcoords="offset points", ha=side if side == "left" else "center",
                       va="bottom" if side == "left" else "top", fontsize=TEXT_PT - 1, color=INK)
    c.plot(-0.28, 100 * before["random_steps"]["below_2MHz"]["share"], ls="none", marker="o", ms=4.0, mfc=BEFORE_COLOUR, mec="white", mew=0.4, zorder=3,
           label="Second round, below 2 MHz")
    c.set_xticks(range(len(LOUD_WORDS)))
    c.set_xticklabels(LOUD_WORDS)
    c.set_xlim(-0.7, len(LOUD_WORDS) - 0.5)
    top = c.get_ylim()[1]
    c.set_ylim(-0.13 * top, 1.08 * top)                             # 0 下面留一行，写 2 MHz 及以上那条线的数
    c.set_yticks([tick for tick in c.get_yticks() if 0 <= tick <= top])
    c.set_xlabel("Loudness of the random step")
    c.set_ylabel("Samples with a cluster not found\nafter the step (%)")
    c.legend(loc="upper right", fontsize=TEXT_PT, frameon=False, handlelength=1.4, labelspacing=0.3, borderaxespad=0.3)
    paired_bars(d, pair, list(range(len(TONE_WORDS))), lambda numbers, k: 100 * numbers["by_tone"][k]["share_of_simulator_time"],
                lambda numbers, k: f"{numbers['by_tone'][k]['simulator_core_hours']:.1f} h", list(TONE_WORDS))
    d.set_ylim(0, 1.2 * max(100 * band["share_of_simulator_time"] for numbers in (before, now) for band in numbers["by_tone"]))
    d.set_xlabel("Frequency of the step (MHz)")
    d.set_ylabel("Share of the simulator time (%)")
    d.legend(handles=[Patch(facecolor=colour, edgecolor="none", label=word) for _, colour, word, _ in pair], loc="upper right", fontsize=TEXT_PT, frameon=False,
             handlelength=1.2, labelspacing=0.3, borderaxespad=0.3)
    lettered(fig, (a, b, c, d), dx=0.075)
    style.save(fig, out_dir, "fig_round3_loudness")
    plt.close(fig)

    # 动作表：这 48 条运行每一步是哪一类动作；压满的高音调段有几段
    fig, (a, b) = plt.subplots(1, 2, figsize=(style.PAGE_WIDTH_IN, 3.9), gridspec_kw=dict(width_ratios=(2.2, 1.2)))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.135, top=0.86, wspace=0.30)
    order = sorted(runs, key=lambda r: (r["designed_share"], r["seed"]))
    steps_per_run = now["steps_per_run"]
    extra = [Line2D([], [], color=INK, lw=0.9, label="High-frequency hold"),
             Line2D([], [], ls="none", marker="o", ms=2.4, mfc="white", mec=INK, mew=0.4, label="Hold without perturbation")]
    if now["cost"]["steps_recomputed_with_a_halved_substep"]:          # 这一批里没有减半重算的步时，图例里不放这一项
        extra.append(Line2D([], [], ls="none", marker="x", ms=3.0, mew=0.7, color=INK, label="Step recomputed with a halved substep"))
    for row, r in enumerate(order):
        k = np.load(batch_dir / "runs" / f"run_{r['seed']:06d}" / "knobs.npz")
        done = r["steps_done"]
        for n in range(done):
            action = action_of(k["step_class"][n], k["trap_kind"][n])
            shade = 0.25 + 0.75 * (np.log(k["loudness"][n] / LOUD_EDGES[0]) / np.log(1 / LOUD_EDGES[0])) if action == "random" else 1.0
            a.add_patch(plt.Rectangle((n, row), 1, 1, facecolor=ACTION_COLOURS[action], alpha=float(shade), edgecolor="white", lw=0.3))
        high = np.flatnonzero((k["step_class"][:done] == designed.DESIGNED) & (k["high_tone_hold"][:done] == 1))
        for n in high:
            a.plot([n + 0.06, n + 0.94], [row + 0.14] * 2, color=INK, lw=0.9, solid_capstyle="butt", zorder=3)
        clear = np.flatnonzero((k["step_class"][:done] == designed.DESIGNED) & (k["perturbation"][:done] == 0))
        a.plot(clear + 0.5, np.full(len(clear), row + 0.6), ls="none", marker="o", ms=1.4, mfc="white", mec="none", zorder=4)
        halved = np.flatnonzero(k["substep_halvings"][:done] > 0)
        a.plot(halved + 0.5, np.full(len(halved), row + 0.5), ls="none", marker="x", ms=2.6, mew=0.7, color=INK, zorder=5)
    shares = np.array([r["designed_share"] for r in order])
    for value in np.unique(shares):
        rows_here = np.flatnonzero(shares == value)
        a.plot([-0.4, -0.4], [rows_here[0] + 0.15, rows_here[-1] + 0.85], color=INK, lw=0.8, clip_on=False)
        a.text(-0.8, rows_here.mean() + 0.5, f"{value:g}", ha="right", va="center", fontsize=TEXT_PT, color=INK)
    a.set_xlim(0, steps_per_run)
    a.set_ylim(len(order), 0)
    a.set_yticks([])
    a.set_xticks(np.arange(0, steps_per_run + 1, 5))
    a.set_xlabel("Step")
    a.set_ylabel("Runs, grouped by the share of designed steps drawn", labelpad=24)
    for side in ("left", "right", "top"):
        a.spines[side].set_visible(False)
    a.legend(handles=[Patch(facecolor=ACTION_COLOURS[name], edgecolor="none", label=ACTION_WORDS[name] + (" (paler = lower loudness)" if name == "random" else ""))
                      for name in ACTIONS] + extra,
             loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, fontsize=TEXT_PT - 0.5, frameon=False, handlelength=1.0, handletextpad=0.4, columnspacing=1.2,
             labelspacing=0.3, borderaxespad=0.2)
    expected = now["holds"]["high_tone_holds_of_10_steps_or_more_expected"]
    bars = (("Expected,\n20-step\nruns", checks["plans_20_steps"]["per_run"]["high_tone_holds_of_10_steps_or_more"] * len(runs), BEFORE_COLOUR),
            ("Expected,\n30-step\nruns", expected["from_2000_seeds_for_these_runs"], LIGHT),
            ("Drawn for\nseeds\n0–47", expected["drawn_for_seeds_0_to_47"], LIGHT),
            ("Computed\nin the\nbatch", now["holds"]["high_tone_holds_of_10_steps_or_more"], MAIN))
    for x, (word, value, colour) in enumerate(bars):
        b.bar(x, value, width=0.6, color=colour, zorder=3)
        b.text(x, value, f"{value:.1f}" if value != int(value) else f"{int(value)}", ha="center", va="bottom", fontsize=TEXT_PT, color=INK)
    b.set_xticks(range(len(bars)))
    b.set_xticklabels([word for word, _, _ in bars], fontsize=TEXT_PT - 1)
    b.set_xlim(-0.6, len(bars) - 0.4)
    b.set_ylim(0, 1.18 * max(value for _, value, _ in bars))
    b.set_ylabel(f"High-frequency holds of {LONG_HOLD} steps or more in {len(runs)} runs")
    lettered(fig, (a, b), dx=0.065)
    style.save(fig, out_dir, "fig_round3_plan")
    plt.close(fig)

    if seeds is None:   # 自动挑两条走完了的运行：粒子 100–400 个的里面，高音调的段压得最久的；随机步里总音量小于 1 的最多的
        ran = [r for r in runs if r["ended"] == "all_steps" and 100 <= r["particles"] <= 400]
        longest = lambda r: max((row["steps"] for row in held if row["seed"] == r["seed"] and row["high_tone"]), default=0)
        quiet = lambda r: int(((data["seed"] == r["seed"]) & (data["step_class"] == designed.RANDOM) & (data["loudness"] < 1)).sum())
        seeds = list(dict.fromkeys([max(ran, key=longest)["seed"], max(ran, key=quiet)["seed"]]))
    elif seeds == "no":
        seeds = []
    else:
        seeds = [int(seed) for seed in seeds.split(",")]
    for seed in seeds:
        adjust.run_movie(site, Run(batch_dir / "runs" / f"run_{seed:06d}"), out_dir / f"round3_run_{seed:06d}.mp4")
    record = dict(batch=str(batch_dir), batch_before=str(before_dir), third_round=now, second_round=before,
                  runs=[{key: r[key] for key in ("seed", "particles", "designed_share", "wall_strength", "steps_done", "ended", "particles_left", "seconds")} for r in runs],
                  clean_long_line_holds=dict(rule=f"designed holds with perturbation 0, line or turned line trap, aimed at a cluster of at least {BIG_UM:g} um, at least "
                                                  f"{LONG_HOLD} consecutive steps computed; in the batch itself only holds of the high-frequency class",
                                             groups=clean_numbers),
                  all_holds=held, draw_checks=checks, movies=seeds)
    (out_dir / "ROUND3_ACCEPT.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({key: value for key, value in now.items() if key not in ("pressed_clusters_hit_by_a_low_tone",)}, indent=1))
    print(json.dumps(dict(now["pressed_clusters_hit_by_a_low_tone"], each=len(now["pressed_clusters_hit_by_a_low_tone"]["each"])), indent=1))
    print(json.dumps(clean_numbers, indent=1))


def clean_hold(site_json, path, *run_dirs):
    """这一轮另算的“高音调的干净长段”里同一个种子的几条运行并排的近景动画（adjust 的 hold_movie）。"""
    adjust.hold(site_json, path, *run_dirs)


if __name__ == "__main__":
    {"substep": substep, "accept": accept, "clean_hold": clean_hold}[sys.argv[1]](*sys.argv[2:])
