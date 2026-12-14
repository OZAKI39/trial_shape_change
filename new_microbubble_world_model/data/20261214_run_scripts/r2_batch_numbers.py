"""第二轮（小批试算之后的改动清单）48 条小批的几项补充统计，README 第 36 节"改动 4"里验收表以外的数从这里来：
每一步按音调分三档，各档的样本里有团找不到的、有团还在画面里却跟丢的、有泡从尽头离场的各多少；交给仿真器的用时各档占多少；
最慢的几步；随机步、设计步分开的同样几项。验收表本身的数在 figures/20261214_round2/ROUND2_ACCEPT.json。
用法（在本工程根目录，PYTHONPATH 同造样本时一样）：python data/20261214_run_scripts/r2_batch_numbers.py BATCH_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np

from worldmodel.datagen import designed

batch_dir = Path(sys.argv[1])
summary, data = json.loads((batch_dir / "DATASET.json").read_text()), np.load(batch_dir / "dataset.npz")
runs = summary["per_run"]
EDGES = (0.0, 1.0e6, 2.0e6, 3.0e6)          # 每一档含下边
NAMES = ("below 1 MHz", "1 to 2 MHz", "2 MHz and above")

lost = data["lost"] & data["before_mask"]
in_view = 1 - data["left_fraction"] - data["outside_fraction"]
kept = lost & (in_view >= 0.5)
tone, aimed = data["tone_Hz"], data["step_class"] != designed.RANDOM
print("samples", len(tone), "with a lost cluster", int(lost.any(axis=1).sum()), "lost clusters", int(lost.sum()), "of them in view", int(kept.sum()))
for label, rows in (("all steps", np.ones(len(tone), bool)), ("random steps", ~aimed), ("designed and rescue steps", aimed)):
    print(label)
    for name, low, high in zip(NAMES, EDGES[:-1], EDGES[1:]):
        here = rows & (tone >= low) & (tone < high)
        print(f"   {name:16s} samples {here.sum():4d}; with a lost cluster {lost[here].any(axis=1).sum():3d} ({100 * lost[here].any(axis=1).mean():4.1f} %); "
              f"with a cluster in view but not tracked {kept[here].any(axis=1).sum():3d} ({100 * kept[here].any(axis=1).mean():4.1f} %); "
              f"with bubbles leaving at an end {(data['left_bubbles'][here] > 0).sum():3d} ({100 * (data['left_bubbles'][here] > 0).mean():4.1f} %)")

# 交给仿真器的用时，按这一步的音调分档；最慢的几步
steps = []
for r in runs:
    knobs = np.load(batch_dir / "runs" / f"run_{r['seed']:06d}" / "knobs.npz")
    spent = {}
    for part in r["parts"]:
        spent[part["step"]] = spent.get(part["step"], 0.0) + part["call_s"]
    steps += [(r["seed"], r["particles"], n, float(knobs["tone_Hz"][n]), int(knobs["step_class"][n]), seconds) for n, seconds in spent.items()]
seed, particles, step, tone_Hz, kind, seconds = (np.array(column) for column in zip(*steps))
print("simulator time", round(seconds.sum() / 3600, 2), "core hours in", len(seconds), "steps")
for name, low, high in zip(NAMES, EDGES[:-1], EDGES[1:]):
    here = (tone_Hz >= low) & (tone_Hz < high)
    print(f"   {name:16s} steps {here.sum():4d} ({100 * here.mean():4.1f} %), time {seconds[here].sum() / 3600:5.2f} core hours ({100 * seconds[here].sum() / seconds.sum():4.1f} %), "
          f"median {np.median(seconds[here]):6.1f} s per step, longest {seconds[here].max():7.0f} s")
big = particles > 400
print("runs over 400 particles:", len(set(seed[big])), "runs,", f"{100 * seconds[big].sum() / seconds.sum():.1f} % of the time; in them, steps below 2 MHz take "
      f"{100 * seconds[big & (tone_Hz < 2e6)].sum() / seconds[big].sum():.1f} % of the time and are {100 * (tone_Hz[big] < 2e6).mean():.1f} % of the steps")
print("slowest steps (seed, particles, step, MHz, class, seconds):")
for k in np.argsort(-seconds)[:8]:
    print("   ", int(seed[k]), int(particles[k]), int(step[k]), round(tone_Hz[k] / 1e6, 2), ("random", "designed", "rescue")[kind[k]], round(seconds[k]))
calls = [part for r in runs for part in r["parts"]]
per_step = np.array([sum(part["step"] == n for part in r["parts"]) for r in runs for n in range(r["steps_done"])])
print("simulator calls", len(calls), "for", len(per_step), "steps; steps with more than one call", int((per_step > 1).sum()), "; most calls in one step", int(per_step.max()))
