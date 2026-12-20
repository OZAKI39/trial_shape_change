"""把两档大团靶子的清单接成一份（“改动清单（第二轮）”改动 2）：130 微米一档改用 64 个泡一个粒子以后，它的起点和分叉在
data/20261219_large_targets_coarse_check，160 微米一档的在 data/20261219_large_targets（那里的清单头四个是 130 微米一档 16 个泡一个
粒子的起点，留作两种分组的对照）。接起来的清单：第 0–3 个 = 130 微米（64 个一组），第 4–7 个 = 160 微米，序号和各自分叉的 RUN.json 里
记的 fork.state 相同。用法：python both_tiers.py COARSE_STATES_JSON TARGET_STATES_JSON OUT_JSON"""

import json
import sys
from pathlib import Path

coarse, both = (json.loads(Path(name).read_text()) for name in sys.argv[1:3])
first = coarse["states"]                                                              # 130 微米一档（64 个一组）
second = [one for one in both["states"] if one["tier_um"] != first[0]["tier_um"]]      # 另一份清单里别的档
states = first + second
if [one["state"] for one in states] != list(range(len(states))):
    sys.exit(f"state numbers do not line up: {[one['state'] for one in states]}")
made = dict(coarse, what="大团靶子的起点和候选动作，两档接在一起（data/20261219_run_scripts/round2/both_tiers.py；README 第 49 节）", states=states,
            check=dict(states=len(states), long=sum(one["long"] for one in states), round=sum(not one["long"] for one in states),
                       by_tier={f"{tier:g}": [[one["seed"], round(one["diameter_um"], 1), round(one["ratio_ln"], 3), one["particles"]] for one in states
                                              if one["tier_um"] == tier] for tier in sorted({one["tier_um"] for one in states})},
                       forks=sum(len(one["candidates"]) for one in states)))
Path(sys.argv[3]).write_text(json.dumps(made, indent=1, ensure_ascii=False) + "\n")
print(json.dumps(made["check"], ensure_ascii=False))
