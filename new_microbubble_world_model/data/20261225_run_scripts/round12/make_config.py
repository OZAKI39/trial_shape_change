"""README 第 62 节（“第 12 轮改动清单：补偏离中心的闭环数据”改动点 1、2）收数据用的闭环配置：从 configs/closed_loop_expected.json 抄一份，
改四处，写成 configs/closed_loop_off_centre.json。模型、18 个候选、打分、路标表、危险界线都不动。

用法（在本工程根目录；只要 numpy）：python data/20261225_run_scripts/round12/make_config.py

改的四处：
    tasks.move     到位标准和步数上限照清单：位置差不超过 20 微米（原来就是）、形状差不超过 0.10（原来 0.15）、步数上限 30（原来 20）
    tasks.goals    目标清单（planner/closed_loop.py 的 tasks 照它列任务）：8 个进训练的大团起点各 PER_START 个目标，三个数各自在范围里
                   均匀随机抽 —— 位置相对起点沿通道、横着偏多少，形状 ln(长 ÷ 宽) 是数本身。随机数发生器 numpy.random.default_rng(SEED)，
                   起点照 STARTS 的次序，每个起点一次抽 PER_START × 3 个数；位置留一位小数，形状留三位
    controllers    hand、model 之外加只用来收数据的 model_explore
    explore        model_explore 的两个数：每次决策随机挑的概率、随机数种子
criteria 一节拿掉：这一遍的成绩不设线，只报总数（清单的规矩 B），也不用 collect。
"""

import json
from pathlib import Path

import numpy as np

SOURCE, OUT = Path("configs/closed_loop_expected.json"), Path("configs/closed_loop_off_centre.json")
STARTS = (130087, 130095, 130103, 130111, 130119, 130127, 130135, 130143)   # data/20261220_large_train_starts：前四个圆的，后四个长的
PER_START = 20
SEED = 20261225
ALONG_UM, ACROSS_UM, RATIO_LN = (-300.0, 300.0), (-100.0, 100.0), (0.10, 0.55)

cfg = json.loads(SOURCE.read_text())
rng = np.random.default_rng(SEED)
by_start = {}
for start in STARTS:
    drawn = rng.uniform([ALONG_UM[0], ACROSS_UM[0], RATIO_LN[0]], [ALONG_UM[1], ACROSS_UM[1], RATIO_LN[1]], size=(PER_START, 3))
    by_start[str(start)] = [dict(along_um=round(float(along), 1), across_um=round(float(across), 1), ratio_ln=round(float(ratio), 3))
                            for along, across, ratio in drawn]

cfg["purpose"] = ("收“偏离中心”的闭环数据用的配置（“第 12 轮改动清单：补偏离中心的闭环数据”改动点 1、2，README 第 62 节；"
                  "data/20261225_run_scripts/round12/make_config.py 写的，不要手改）。和 configs/closed_loop_expected.json 只差四处：tasks.move 的"
                  "到位标准和步数上限、tasks.goals（目标清单）、controllers（多一种 model_explore）、explore；criteria 一节拿掉了（成绩不设线，"
                  "只报总数，不用 collect）。模型、18 个候选、打分、路标表、危险界线都相同。起点是 data/20261220_large_train_starts 的 8 个"
                  "进训练的大团起点；4 个考试起点不在这里。")
cfg["tasks"]["move"].update(tolerance_um=20.0, shape_tolerance_ln=0.10, steps=30)
cfg["tasks"]["goals"] = dict(seed=SEED, per_start=PER_START, along_um=list(ALONG_UM), across_um=list(ACROSS_UM), ratio_ln=list(RATIO_LN), by_start=by_start)
cfg["tasks"]["use"] += (" 这一份配置（第 12 轮）照 goals 列任务：by_start 里每个起点一列目标，每个目标是 along_um、across_um（目标位置相对起点沿通道、"
                        "横着偏多少，微米）和 ratio_ln（目标形状 ln(长 ÷ 宽)，是数本身）；一个目标一条搬运任务，位置进到 ± tolerance_um 并且形状进到 "
                        "± shape_tolerance_ln 算到位，最多 steps 步。goals 里别的项是抽这些目标用的设置：三个范围、每个起点几个、随机数种子"
                        "（numpy.random.default_rng(seed)，起点照 by_start 的次序各抽一次）。kinds、move.along_um 等说目标的几项这时不看。")
cfg["controllers"] = ["hand", "model", "model_explore"]
cfg["controllers_use"] = ("hand 手工规则；model 模型照 hazard_max 这一条界线挑；model_explore 只用来收数据（planner/closed_loop.py 末尾）："
                          "每次决策照 model 原样算完，再以 explore.probability 的概率改成从没有被挡掉的候选里均匀随机挑一个。三种控制器用同一批目标；"
                          "model_explore 的成绩单独列，不和另外两种比。")
cfg["explore"] = dict(probability=0.2, seed=SEED,
                      use="model_explore 用：probability = 每次决策改成随机挑的概率（清单定的 0.2）；seed = 随机数种子，每条任务的发生器另加起点的编号、"
                          "这个起点的第几条任务、步号，写在 TASK.json 的 explore.seed。")
del cfg["criteria"]
OUT.write_text(json.dumps(cfg, indent=1, ensure_ascii=False) + "\n")
goals = [one for some in by_start.values() for one in some]
print("wrote", OUT, "starts", len(by_start), "goals", len(goals))
for name in ("along_um", "across_um", "ratio_ln"):
    values = [one[name] for one in goals]
    print(f"  {name}: {min(values)} … {max(values)}, mean {np.mean(values):.3f}")
print("  goals within 20 um of the start:", sum(np.hypot(one["along_um"], one["across_um"]) <= 20.0 for one in goals))
