"""正式一批预训练数据（2026-12-15）的启动顺序：把种子 FIRST … LAST − 1 按起始状态里泡的总数从多到少排好，一行一个"种子 泡数"。

只抽每个团有多少个泡（starts.draw_counts，和造起始状态时抽的是同一串数），不长团、不跑仿真。
粒子多的运行最慢，先启动它们，免得排在最后拖长总用时。
用法（在本工程根目录，PYTHONPATH 同造样本时一样）：
    python data/20261215_run_scripts/pretrain_order.py SITE_JSON FIRST LAST
"""
import sys
from pathlib import Path

import workflows.f10ag as f10ag

from worldmodel.datagen import generate, starts

site, cfg = generate.load(sys.argv[1])
policy = f10ag.load_pretrain_policy(Path(site["simulator_root"]))
bubbles = {}
for seed in range(int(sys.argv[2]), int(sys.argv[3])):
    _, _, large_bubbles, small_bubbles = starts.draw_counts(seed, policy, cfg)
    bubbles[seed] = int(large_bubbles.sum() + small_bubbles.sum())
for seed in sorted(bubbles, key=bubbles.get, reverse=True):
    print(seed, bubbles[seed])
