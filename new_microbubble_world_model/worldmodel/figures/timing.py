"""一批样本的计算时间花在哪里。

用法（在本工程根目录，PYTHONPATH 同造样本时一样）：
    python -m worldmodel.figures.timing DATA_DIR OUT_DIR
读 DATA_DIR/runs/run_*/RUN.json 里记的用时，写出 OUT_DIR/fig_time（PNG + PDF）和 OUT_DIR/TIME.json（图上的数）。

一条运行的用时 = 准备（起始状态、旋钮）+ 仿真 + 画相机画面、跟踪、取样本。仿真里每个小步做的事，按仿真器自己的计时分成：
    field        声场：16 片圆片在每个粒子处的声压和梯度（显卡）
    lookup       振动：每个成员泡查表，再合成每个粒子的振动
    coupling     粒子之间互相影响的联立求解（建矩阵、分解、求解）
    check        联立求解的最小奇异值检查（仿真器的一道检查）
    pair forces  粒子两两之间的力
    contact      接触步：由合力算新位置，并保证互不穿透（二次规划）
其余（粘附力、距离、主辐射力、每步记录、启动）合在 other 里。
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import style
from .batch import binned

BLUE, ORANGE, GREEN, RED, PURPLE, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#7A7A7A"
BANDS = ((0, 50), (50, 100), (100, 200), (200, 300), (300, 10**6))  # 按粒子数分的几档


def load(data_dir):
    """每条有记录的运行一行：粒子数、小步数，和各部分用的秒数。"""
    rows = []
    for path in sorted(Path(data_dir).glob("runs/run_*/RUN.json")):
        record = json.loads(path.read_text())
        sim = record["simulation"]
        ms, steps = sim["step_ms"], sim["accepted_steps"]
        if not ms:
            continue
        s = {key: value * steps / 1e3 for key, value in ms.items()}  # 每小步毫秒 → 整条运行的秒
        seconds = record["seconds"]
        in_step = sim["wall_s"]  # 仿真器积分循环从头到尾
        solve = s["coupling"] - s["check"]
        parts = {
            "contact": s["contact"], "lookup": s["response"], "pair forces": s["pair_forces"], "coupling": solve,
            "check": s["check"], "field": s["field"], "camera": seconds["camera_and_samples"],
        }
        total = sum(seconds.values())
        parts["other"] = total - sum(parts.values())
        rows.append(dict(seed=record["seed"], particles=record["start"]["particles"], steps=steps,
                         full=record["steps_done"] == record["steps_requested"], total=total, in_step=in_step, **parts))
    return rows


def figure_time(rows, out_dir):
    """四格：各部分占整批用时的几成；每个小步各部分用多久随粒子数；跑完的运行各用多久；大运行占了多少时间。"""
    names = ("contact", "lookup", "pair forces", "coupling", "check", "field", "camera", "other")
    labels = {"contact": "Contact step", "lookup": "Vibration lookup", "pair forces": "Pair forces", "coupling": "Coupling solve",
              "check": "Coupling check", "field": "Sound field", "camera": "Pictures + tracking", "other": "Other"}
    colours = {"contact": RED, "lookup": ORANGE, "pair forces": PURPLE, "coupling": GREEN, "check": GREEN, "field": BLUE,
               "camera": GREY, "other": GREY}
    column = {name: np.array([row[name] for row in rows]) for name in names + ("total", "particles", "steps", "full")}
    total, particles, steps, full = (column[k] for k in ("total", "particles", "steps", "full"))
    share = {name: 100 * column[name].sum() / total.sum() for name in names}

    fig, axes = plt.subplots(2, 2, figsize=(style.PAGE_WIDTH_IN, 4.6))
    fig.subplots_adjust(left=0.16, right=0.985, top=0.955, bottom=0.085, wspace=0.42, hspace=0.42)

    # a：各部分占整批计算时间的几成，从大到小
    ax = axes[0, 0]
    order = sorted(names[:-1], key=lambda name: -share[name]) + ["other"]
    place = np.arange(len(order))[::-1]
    ax.barh(place, [share[name] for name in order], height=0.72, color=[colours[name] for name in order], lw=0)
    for y, name in zip(place, order):
        ax.text(share[name] + 0.4, y, f"{share[name]:.1f}", va="center", ha="left", fontsize=6)
    ax.set_yticks(place, [labels[name] for name in order])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1.15 * max(share.values()))
    ax.set_xlabel("Share of computing time (%)")

    # b：每个小步各部分用多久，随粒子数（每档的中位数）
    ax = axes[0, 1]
    edges = np.logspace(np.log10(max(particles.min(), 8)), np.log10(particles.max() + 1), 9)
    centre = np.sqrt(edges[:-1] * edges[1:])
    lines = (("contact", column["contact"]), ("lookup", column["lookup"]), ("pair forces", column["pair forces"]),
             ("coupling", column["coupling"] + column["check"]), ("field", column["field"]))
    line_labels = {"contact": "contact step", "lookup": "vibration lookup", "pair forces": "pair forces",
                   "coupling": "coupling solve + check", "field": "sound field"}
    for name, seconds in lines:
        _, mid, _, _ = binned(particles, 1e3 * seconds / steps, edges)
        ax.plot(centre, mid, color=colours[name], label=line_labels[name])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([30, 100, 300], ["30", "100", "300"])
    ax.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
    ax.minorticks_off()
    ax.set_xlabel("Particles in run")
    ax.set_ylabel("Time per small step (ms)")
    ax.legend(loc="upper left", handlelength=1.2, borderaxespad=0.1, labelspacing=0.25)

    # c：跑完 20 步的运行，一条用多少分钟
    ax = axes[1, 0]
    minutes = total[full] / 60
    ax.hist(minutes, bins=np.geomspace(minutes.min() * 0.95, minutes.max() * 1.05, 40), color=GREY, lw=0)  # 用时相差上百倍：横轴用对数
    ax.set_xscale("log")
    ticks = [t for t in (0.3, 1, 3, 10, 30, 100) if minutes.min() * 0.9 <= t <= minutes.max() * 1.1]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Time per full run (min)")
    ax.set_ylabel("Runs")

    # d：按粒子数分档，各档占运行条数的几成、占计算时间的几成
    ax = axes[1, 1]
    in_band = [(particles >= low) & (particles < high) for low, high in BANDS]
    runs_share = [100 * band.mean() for band in in_band]
    time_share = [100 * total[band].sum() / total.sum() for band in in_band]
    x = np.arange(len(BANDS))
    ax.bar(x - 0.2, runs_share, width=0.36, color="#BDBDBD", lw=0, label="runs")
    ax.bar(x + 0.2, time_share, width=0.36, color="#4D4D4D", lw=0, label="computing time")
    ax.set_xticks(x, ["<50", "50–100", "100–200", "200–300", "≥300"])
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Particles in run")
    ax.set_ylabel("Share (%)")
    ax.legend(loc="upper left", handlelength=0.8, borderaxespad=0.1, labelspacing=0.25)

    for ax, tag in zip(axes.ravel(), "abcd"):
        style.letter(ax, tag, dx=-0.42 if tag in "ac" else -0.16, dy=1.0)
    style.save(fig, out_dir, "fig_time")
    plt.close(fig)

    per_step_ms = 1e3 * np.array([row["in_step"] for row in rows]) / steps  # 积分循环从头到尾 ÷ 小步数
    return dict(
        runs=len(rows), computing_hours=float(total.sum() / 3600), share_percent={name: round(share[name], 2) for name in names},
        small_steps_per_full_run=int(steps[full].max()),
        ms_per_small_step=dict(zip(("p5", "median", "p95"), np.percentile(per_step_ms, [5, 50, 95]).round(2).tolist())),
        full_run_minutes=dict(zip(("p5", "p25", "median", "p75", "p95"), np.percentile(minutes, [5, 25, 50, 75, 95]).round(2).tolist())),
        full_runs_share_percent={"under 3 min": round(100 * float(np.mean(minutes < 3)), 1),
                                 "3 to 5 min": round(100 * float(np.mean((minutes >= 3) & (minutes <= 5))), 1),
                                 "over 5 min": round(100 * float(np.mean(minutes > 5)), 1)},
        by_particles=[dict(particles=f"{low}-{high}" if high < 10**6 else f">={low}", runs_percent=round(r, 1), time_percent=round(t, 1))
                      for (low, high), r, t in zip(BANDS, runs_share, time_share)],
    )


def main(data_dir, out_dir):
    style.use_arial()
    numbers = figure_time(load(data_dir), out_dir)
    (Path(out_dir) / "TIME.json").write_text(json.dumps(numbers, indent=1) + "\n")
    print(json.dumps(numbers, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
