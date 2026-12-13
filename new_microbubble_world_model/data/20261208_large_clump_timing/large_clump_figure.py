"""大团计时测试的图和汇总。

用法（在本工程根目录，PYTHONPATH 同造样本时一样）：
    python data/20261208_large_clump_timing/large_clump_figure.py SITE_JSON TIMING_DIR BATCH_DIR SIZES_JSON OUT_DIR
TIMING_DIR：large_clump_timing.py 写出的 RESULTS.json 所在的文件夹；BATCH_DIR：现在这批样本（用来在图上垫一层
"现在的运行"作对照）；SIZES_JSON：真实录像里泡泡团的面积（figures/20261208_clump_sizes/SIZES.json）。
写出 OUT_DIR/fig_large_clumps（PNG + PDF）和 OUT_DIR/SUMMARY.json。

SUMMARY.json 里另有两张估算表：如果把"大团最多多少个泡"定为某个数，一批 512 条要多久。
    caps                    大团的泡数仍像现在这样在 64 到这个数之间均匀取，其余规则不变
    caps_even_on_log_scale  大团的泡数在 64 到这个数之间按对数均匀取（每翻一倍的那一段抽到的机会一样多），其余规则不变
做法：15 条计时运行的"一个小步的用时"对粒子数拟合成幂律；按规则抽出 512 个种子各有多少粒子（只抽数，不跑）；
每条运行 = 小步用时 × 4000 + 画面和跟踪的用时。这是估算，不是跑出来的；同一处给出它对现在这批样本（上限 255，
实际跑过）的估算和实测，作为对这个做法的检查。第二张表没有改造样本的程序：它把程序按均匀抽出的数换算到对数均匀
（同一个种子里排第几成的位置不变），小团跟着大团的平均面积按同样的规则变。

一条完整运行的用时 = 造起始状态 + 抽旋钮 + 每个小步的用时 × 4000 + 每张画面的用时 × 101。
在限定时间内跑完的运行，这就是量到的数；没跑完的，是用已经算完的那些小步的平均用时推出来的（图上画成空心）。

图：
    a  一个仿真小步的用时对粒子数；灰点是现在这批样本的每条运行
    b  一个小步里各部分的用时对粒子数
    c  一条完整运行的用时对"每个大团多少个泡"；三种起始状态（团少、中等、团多）；实心 = 跑完了，空心 = 推出来的
    d  起始时最大那个团在画面里的面积对"每个大团多少个泡"；横线是真实录像三组"最大 4 个"面积的中位数
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.lines import Line2D

import workflows.f10ag as f10ag
from worldmodel.datagen import starts
from worldmodel.figures import style
from worldmodel.figures.timing import load as load_batch_times

LEVEL_COLOURS = ("#B7D4EA", "#7DB0DD", "#4A8BCB", "#1F5FA6", "#0B2F6B")  # 每个大团的泡数由少到多：同一种蓝由浅到深
PART_COLOURS = {"contact": "#D55E00", "lookup": "#E69F00", "pair forces": "#CC79A7", "coupling": "#009E73", "field": "#0072B2"}
REAL_COLOURS = {"first filling": "#0072B2", "three runs": "#E69F00", "formed clumps": "#D55E00"}
REAL_LABELS = {"first filling": "recording, first filling", "three runs": "recording, three runs", "formed clumps": "recording, formed clumps"}
MARKERS = ("o", "s", "^")  # 团少、中等、团多
MIX_LABELS = ("few clumps", "median", "many clumps")
CAPS = (255, 500, 1000, 2000, 4000)  # 估算表里"大团最多多少个泡"的几个取法
ESTIMATE_SEEDS = 512
PARALLEL_RUNS = 14.5                 # 15 个进程同时跑时平均有几条在算（第一批样本实测）
# 做这次测试时造样本的起始规则（默认值后来改成了 16 个泡一组、大团的泡数范围写在配置里）
START_THEN = dict(large_clump_bubbles=None, large_clump_draw="uniform", bubbles_per_group=8, group_cap_m=6e-06, group_scale_m=6e-06)


def plain_ticks(axis, values):
    """对数轴上用普通数字标刻度（1,000 而不是 10³）。"""
    axis.set_ticks(values, [f"{value:,}" for value in values])
    axis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def full_run(row):
    """一条完整运行的用时（秒）和它是不是量到的。一个小步都没算完的运行返回 (None, False)。"""
    if not row.get("small_steps"):
        return None, False
    per_step_s = row["loop_s"] / row["small_steps"]
    per_picture_s = row["pictures_s"] / row["pictures"]
    seconds = row["start_s"] + row["knobs_s"] + per_step_s * row["small_steps_per_run"] + per_picture_s * row["pictures_per_run"]
    return seconds, row["small_steps"] == row["small_steps_per_run"]


def figure(results, batch_rows, real, out_dir):
    levels, seeds = results["levels"], results["seeds"]
    runs = [row for row in results["runs"] if row.get("small_steps")]
    colour = dict(zip(levels, LEVEL_COLOURS))
    fig, axes = plt.subplots(2, 2, figsize=(style.PAGE_WIDTH_IN, 5.2))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.955, bottom=0.085, wspace=0.30, hspace=0.36)

    # a：一个小步的用时对粒子数
    ax = axes[0, 0]
    ax.plot([row["particles"] for row in batch_rows], [1e3 * row["in_step"] / row["steps"] for row in batch_rows], ".",
            color="#B5B5B5", ms=2, mew=0, rasterized=True)
    for row in runs:
        ax.plot(row["particles"], 1e3 * row["loop_s"] / row["small_steps"], MARKERS[seeds.index(row["seed"])],
                color=colour[row["level"]], ms=4, mec="k", mew=0.3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    plain_ticks(ax.xaxis, [10, 100, 1000])
    plain_ticks(ax.yaxis, [1, 10, 100, 1000, 10000])
    ax.set_xlabel("Particles in run")
    ax.set_ylabel("Time per small step (ms)")
    handles = [Line2D([], [], marker="o", ls="", color=colour[level], mec="k", mew=0.3, ms=4, label=f"{level:,}") for level in levels]
    handles.append(Line2D([], [], marker=".", ls="", color="#B5B5B5", ms=4, label="current batch"))
    ax.legend(handles=handles, title="Bubbles per large clump", loc="upper left", ncol=2, handletextpad=0.2, columnspacing=0.8,
              borderaxespad=0.1, labelspacing=0.25, title_fontsize=6)

    # b：各部分的用时对粒子数
    ax = axes[0, 1]
    ordered = sorted(runs, key=lambda row: row["particles"])
    particles = [row["particles"] for row in ordered]
    parts = {"contact": lambda ms: ms["contact"], "lookup": lambda ms: ms["response"], "pair forces": lambda ms: ms["pair_forces"],
             "coupling": lambda ms: ms["coupling"], "field": lambda ms: ms["field"]}
    labels = {"contact": "contact step", "lookup": "vibration lookup", "pair forces": "pair forces",
              "coupling": "coupling solve + check", "field": "sound field"}
    for name, pick in parts.items():
        ax.plot(particles, [pick(row["step_ms"]) for row in ordered], "o-", color=PART_COLOURS[name], ms=2.5, label=labels[name])
    ax.set_xscale("log")
    ax.set_yscale("log")
    plain_ticks(ax.xaxis, [100, 1000])
    plain_ticks(ax.yaxis, [1, 10, 100, 1000, 10000])
    ax.set_xlabel("Particles in run")
    ax.set_ylabel("Time per small step (ms)")
    ax.legend(loc="upper left", handlelength=1.4, borderaxespad=0.1, labelspacing=0.25)

    # c：一条完整运行的用时
    ax = axes[1, 0]
    for row in runs:
        seconds, measured = full_run(row)
        mix = seeds.index(row["seed"])
        ax.plot(levels.index(row["level"]) + 0.18 * (mix - 1), seconds / 60, MARKERS[mix], color=colour[row["level"]] if measured else "white",
                mec="k" if measured else colour[row["level"]], mew=0.3 if measured else 1.0, ms=4.5)
    ax.set_yscale("log")
    plain_ticks(ax.yaxis, [1, 10, 100, 1000])
    ax.set_xticks(range(len(levels)), [f"{level:,}" for level in levels])
    ax.set_xlabel("Bubbles per large clump")
    ax.set_ylabel("Time per full run (min)")
    handles = [Line2D([], [], marker=marker, ls="", color="#7A7A7A", mec="k", mew=0.3, ms=4, label=label) for marker, label in zip(MARKERS, MIX_LABELS)]
    handles.append(Line2D([], [], marker="D", ls="", color="white", mec="#7A7A7A", mew=1.0, ms=3.5, label="open: projected"))
    ax.legend(handles=handles, loc="upper left", borderaxespad=0.1, labelspacing=0.25, handletextpad=0.2)

    # d：起始时最大那个团在画面里的面积
    ax = axes[1, 1]
    for row in runs:
        if row["four_largest_area_um2_at_start"]:  # 只存下三四张画面的运行，跟踪程序给不出团
            ax.plot(row["level"], row["four_largest_area_um2_at_start"][0], MARKERS[seeds.index(row["seed"])], color=colour[row["level"]],
                    ms=4, mec="k", mew=0.3)
    for name, colour_real in REAL_COLOURS.items():  # 横线旁边直接写是哪一组录像
        median = real[name]["four_largest_area_um2_p10_p50_p90"][1]
        ax.axhline(median, color=colour_real, lw=0.8, ls=(0, (4, 2)))
        ax.text(0.02, median * 1.025, REAL_LABELS[name], transform=ax.get_yaxis_transform(), ha="left", va="bottom", fontsize=6)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(levels, [f"{level:,}" for level in levels])
    ax.minorticks_off()
    plain_ticks(ax.yaxis, [1000, 2000, 5000])
    ax.set_xlabel("Bubbles per large clump")
    ax.set_ylabel("Largest clump at start, area in picture (µm²)")

    for ax, tag in zip(axes.ravel(), "abcd"):
        style.letter(ax, tag, dx=-0.13, dy=1.0)
    style.save(fig, out_dir, "fig_large_clumps")
    plt.close(fig)


def summary(results):
    """每条运行一行，以及每一档的汇总。"""
    seeds, rows = results["seeds"], []
    for row in results["runs"]:
        seconds, measured = full_run(row)
        rows.append(dict(
            bubbles_per_large_clump=row["level"], mix=MIX_LABELS[seeds.index(row["seed"])], seed=row["seed"],
            large_clumps=row.get("large_clumps"), small_clumps=row.get("small_clumps"), bubbles=row.get("bubbles"), particles=row.get("particles"),
            status=row.get("status"), reason=row.get("reason"), error=(row.get("error") or "").strip().splitlines()[-1:] or None,
            small_steps_done=row.get("small_steps"),
            ms_per_small_step=round(1e3 * row["loop_s"] / row["small_steps"], 2) if row.get("small_steps") else None,
            full_run_s=round(seconds, 1) if seconds else None, full_run_measured=measured, start_s=round(row["start_s"], 1) if "start_s" in row else None,
            largest_clump_area_um2_at_start=round(row["four_largest_area_um2_at_start"][0]) if row.get("four_largest_area_um2_at_start") else None,
            peak_memory_GB=round(row["peak_memory_GB"], 2)))
    by_level = {}
    for level in results["levels"]:
        chosen = [r for r in rows if r["bubbles_per_large_clump"] == level]
        by_level[str(level)] = {r["mix"]: dict(particles=r["particles"], ms_per_small_step=r["ms_per_small_step"], full_run_s=r["full_run_s"],
                                               measured=r["full_run_measured"]) for r in chosen}
    return dict(budget_s=results["budget_s"], workers=results["workers"], runs=rows, by_level=by_level)


def estimate_caps(results, batch_rows, site, batch_dir):
    """估算表：上限取 CAPS 里每个数时，一批 ESTIMATE_SEEDS 条运行要多久（见模块说明）。"""
    runs = [row for row in results["runs"] if row.get("small_steps")]
    particles = np.array([row["particles"] for row in runs], float)
    step_ms = np.array([1e3 * row["loop_s"] / row["small_steps"] for row in runs])
    power, log_factor = np.polyfit(np.log(particles), np.log(step_ms), 1)
    off = np.exp(np.abs(np.log(step_ms) - (log_factor + power * np.log(particles))))
    predict_ms = lambda count: np.exp(log_factor) * np.asarray(count, float) ** power
    small_steps = runs[0]["small_steps_per_run"]
    pictures_s = float(np.median([row["pictures_s"] for row in runs if row["pictures"] == row["pictures_per_run"]]))

    cfg = json.loads((Path(__file__).resolve().parents[2] / "configs" / "generator.json").read_text())
    cfg["start"] = dict(cfg["start"], **START_THEN)
    policy = f10ag.load_pretrain_policy(Path(site["simulator_root"]))
    per_group = cfg["start"]["bubbles_per_group"]
    dataset = json.loads((Path(batch_dir) / "DATASET.json").read_text())
    samples_per_run = dataset["samples"] / dataset["runs"]
    p = cfg["start"]["seen_area_law"]["p"]
    low = policy["random_state"]["bubble_count_range"][0]

    def batch(clumps):
        """一批运行的估算。clumps：每条运行一项 (每个大团的泡数, 每个小团的泡数)。"""
        counts = [sum(int(max(1, round(bubbles / per_group))) for bubbles in [*large, *small]) for large, small in clumps]
        run_s = predict_ms(counts) * small_steps / 1e3 + pictures_s
        hours = float(run_s.sum()) / 3600 / PARALLEL_RUNS
        largest = np.array([max(large) for large, _ in clumps])
        return dict(particles_p10_p50_p90=np.percentile(counts, (10, 50, 90)).round().tolist(),
                    run_s_p10_p50_p90=np.percentile(run_s, (10, 50, 90)).round().tolist(), longest_run_hours=round(float(run_s.max()) / 3600, 2),
                    batch_core_hours=round(float(run_s.sum()) / 3600, 1), batch_wall_hours=round(hours, 2),
                    samples_per_hour=round(ESTIMATE_SEEDS * samples_per_run / hours),
                    bubbles_of_the_largest_clump_p10_p50_p90=np.percentile(largest, (10, 50, 90)).round().tolist(),
                    share_of_runs_with_a_clump_over_1000_bubbles=round(float(np.mean(largest > 1000)), 3))

    rows, rows_log = {}, {}
    for cap in CAPS:
        policy["random_state"]["bubble_count_range"] = [low, cap]
        uniform, log_uniform = [], []
        for seed in range(ESTIMATE_SEEDS):
            _, _, large, small = starts.draw_counts(seed, policy, cfg)
            uniform.append((large, small))
            # 同一个种子：大团在 [low, cap] 里排第几成不变，换到对数刻度上；小团的面积跟着大团的平均面积按同样的比例变
            large_log = np.round(low * (cap / low) ** ((large - low) / (cap - low)))
            scale = (np.mean(large_log ** p) / np.mean(large.astype(float) ** p)) ** (1 / p)
            log_uniform.append((large_log, np.maximum(2, np.round(small * scale))))
        rows[str(cap)], rows_log[str(cap)] = batch(uniform), batch(log_uniform)
    # 检查：对现在这批样本里跑满的运行，同样的幂律估出来的仿真用时和实测相比
    full = [row for row in batch_rows if row["full"]]
    check = dict(runs=len(full), measured_core_hours=round(sum(row["in_step"] for row in full) / 3600, 2),
                 estimated_core_hours=round(float(predict_ms([row["particles"] for row in full]).sum()) * small_steps / 1e3 / 3600, 2))
    return dict(fit=dict(ms_per_small_step="factor * particles ** power", factor=float(np.exp(log_factor)), power=round(float(power), 3),
                         runs=len(runs), largest_miss_factor=round(float(off.max()), 2)),
                pictures_s_per_run=round(pictures_s, 1), samples_per_run=round(samples_per_run, 2), parallel_runs=PARALLEL_RUNS,
                check_on_current_batch_simulation_only=check, caps=rows, caps_even_on_log_scale=rows_log)


def main(site_json, timing_dir, batch_dir, sizes_json, out_dir):
    style.use_arial()
    site = json.loads(Path(site_json).read_text())
    results = json.loads((Path(timing_dir) / "RESULTS.json").read_text())
    real = json.loads(Path(sizes_json).read_text())
    batch_rows = load_batch_times(batch_dir)
    figure(results, batch_rows, real, out_dir)
    numbers = summary(results)
    numbers["estimate"] = estimate_caps(results, batch_rows, site, batch_dir)
    (Path(out_dir) / "SUMMARY.json").write_text(json.dumps(numbers, indent=1) + "\n")
    print(json.dumps(dict(by_level=numbers["by_level"], estimate=numbers["estimate"]), indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:6])
