"""“加快预训练数据生成的改动清单（12-15）”改动 1 的核对：小团的个数从 2–64 改成 2–24 以后，每条运行有多少个泡。

只抽每个团有多少个泡（starts.draw_counts，和造起始状态时抽的是同一串数），不长团、不跑仿真。种子 FIRST … LAST − 1 各抽两遍：
小团的个数按以前的 2–64、按配置里现在的范围。清单要看的三样：现在的范围下泡最多的一条有多少个泡、有没有超过 20000 个泡的运行、
每个种子的大团泡数和以前是不是逐个相同。
用时按 README 第 38 节的拟合式估（泡数超过 2400 的运行：秒数 ≈ e^(−11.26) × 泡数^2.06；更小的取中位数 55 秒）；
这个式子是照旧服务器上算完的运行拟合的，对最大的几条估得偏低。

用法（在本工程根目录，PYTHONPATH 同造样本时一样）：
    python data/20261215_run_scripts/accel_counts.py SITE_JSON FIRST LAST OUT_DIR
写 OUT_DIR/counts.npz（每个种子一行）和 OUT_DIR/COUNTS.json（汇总）。
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import workflows.f10ag as f10ag

from worldmodel.datagen import generate, starts

BEFORE = [2, 64]                                            # 以前小团个数的范围


def estimated_seconds(bubbles):
    """README 第 38 节的拟合式：一条 30 步的运行在旧服务器的一个核上大约要多少秒。"""
    return np.where(bubbles > 2400, np.exp(-11.26) * bubbles.astype(float) ** 2.06, 55.0)


site, cfg = generate.load(sys.argv[1])
first, last, out = int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
policy = f10ag.load_pretrain_policy(Path(site["simulator_root"]))
old = copy.deepcopy(cfg)
old["start"]["small_clump_count"] = BEFORE
per_group = cfg["start"]["bubbles_per_group"]

rows = dict(seed=[], large_clusters=[], large_bubbles=[], same_large=[],
            small_clusters_before=[], small_clusters_now=[], bubbles_before=[], bubbles_now=[], particles_before=[], particles_now=[])
for seed in range(first, last):
    _, _, large_before, small_before = starts.draw_counts(seed, policy, old)
    _, _, large_now, small_now = starts.draw_counts(seed, policy, cfg)
    rows["seed"].append(seed)
    rows["large_clusters"].append(len(large_now))
    rows["large_bubbles"].append(int(large_now.sum()))
    rows["same_large"].append(np.array_equal(large_before, large_now))
    for name, small, large in (("before", small_before, large_before), ("now", small_now, large_now)):
        rows[f"small_clusters_{name}"].append(len(small))
        rows[f"bubbles_{name}"].append(int(large.sum() + small.sum()))
        # 每个团自己分组：组数 = 泡数 / bubbles_per_group，至少 1（starts.make_start）；一组变成一个粒子
        rows[f"particles_{name}"].append(int(sum(max(1, round(int(n) / per_group)) for n in (*large, *small))))
rows = {name: np.array(values) for name, values in rows.items()}
out.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out / "counts.npz", **rows)

summary = dict(seeds=[first, last], small_cluster_count_before=BEFORE, small_cluster_count_now=cfg["start"]["small_clump_count"],
               large_bubbles_same_in_every_seed=bool(rows["same_large"].all()))
for name in ("before", "now"):
    bubbles, clusters = rows[f"bubbles_{name}"], rows["large_clusters"] + rows[f"small_clusters_{name}"]
    summary[name] = dict(
        largest_run_bubbles=int(bubbles.max()), largest_run_seed=int(rows["seed"][bubbles.argmax()]),
        largest_run_particles=int(rows[f"particles_{name}"].max()), runs_over_20000_bubbles=int((bubbles > 20000).sum()),
        clusters_per_run_median=float(np.median(clusters)), clusters_per_run_p90=float(np.percentile(clusters, 90)),
        runs_with_at_least_4_clusters=int((clusters >= 4).sum()),
        estimated_core_hours=float(estimated_seconds(bubbles).sum() / 3600))
(out / "COUNTS.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
print(json.dumps(summary, indent=1, ensure_ascii=False))
