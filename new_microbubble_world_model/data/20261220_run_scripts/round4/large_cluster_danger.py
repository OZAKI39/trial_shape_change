"""README 第 52 节：判据 1-1 没过以后查原因用的两张表（只读模型和样本，不训练、不算仿真）。

用法（在本工程根目录，带 PyTorch 的环境，机器上跑：训练用的那一批样本的 runs/ 只在机器上）：
    PYTHONPATH=. python data/20261220_run_scripts/round4/large_cluster_danger.py UNIT_DIR TRAIN_DATA OUT_JSON
UNIT_DIR = tools/retrain_unit.sh 写的模型文件夹（三个种子的 seed<k>/combined）；TRAIN_DATA = 训练它用的那一批样本。写 OUT_JSON：
    forks_on_large_training_starts   进了训练的大团起点（编号 13xxxx、16xxxx）上每个分叉的第 1 步：起点、候选号、标准答案（failed、event、far，
                                     model/data.py 的 failure_labels）、三份模型“这一步会失败”的把握（by_seed）和平均（confidence）、
                                     真实的和模型说的位移（微米）。和 CRITERIA.npz 里没见过的 4 个起点上的同样几个数对着看
    training_samples_by_size         训练那一份样本里，设计步、声阱对着的就是这个团（clump = 0）的样本，按这一步开始时团的等效直径分档：
                                     点形三对（trap_kind = 点形、trap_fan = 1）的和别的设计步的，各有多少条、失败多少条、其中挪动超过界线的
                                     多少条、来自分叉的多少条
"""
import json
import sys

import numpy as np

from worldmodel.datagen.samples import EXTRAS
from worldmodel.model import data
from worldmodel.model.unit import main_answers

POINT = 2                                                            # datagen/designed.py 的 KINDS 里点形声阱的序号
DESIGNED = 1                                                         # 同一个文件里设计步的类别号
SIZES_UM = (0, 60, 100, 120, 150, 400)                               # 等效直径的分档（微米）

unit_dir, data_dir, out_json = sys.argv[1:]
raw = dict(np.load(f"{data_dir}/dataset_main_clump.npz"))
rows = data.fork_first_rows(raw)
rows = rows[raw["seed"][rows] % data.FORK_STRIDE >= 130000]          # 大团靶子的起点
each = [main_answers(f"{unit_dir}/seed{k}/combined", data_dir, rows) for k in range(3)]
labels = data.failure_labels(raw, each[0]["cfg"]["failure"])
failed, event, far = (values[rows] for values in labels)
confidence = np.stack([one["failure"] for one in each])
true_um = np.hypot(*(raw["after"][rows, 0, :2] - raw["before"][rows, 0, :2]).T)
said_um = np.hypot(*np.mean([one["move_um"] for one in each], axis=0).T)
forks = [dict(start=int(raw["seed"][row] % data.FORK_STRIDE), candidate=int(raw["fork_candidate"][row]), failed=bool(failed[k]), event=bool(event[k]),
              far=bool(far[k]), confidence=float(confidence[:, k].mean()), by_seed=confidence[:, k].tolist(), true_move_um=float(true_um[k]),
              said_move_um=float(said_um[k])) for k, row in enumerate(rows)]

train = np.zeros(len(raw["seed"]), bool)
train[each[0]["loaded"]["rows"]["train"]] = True
size = raw["before_extra"][:, 0, EXTRAS.index("eq_diam_um")]
aimed = train & (raw["clump"] == 0) & (raw["step_class"] == DESIGNED)
point = aimed & (raw["trap_kind"] == POINT) & (raw["trap_fan"] == 1)
by_size = {}
for name, mine in (("point_three_pairs", point), ("other_designed_steps", aimed & ~point)):
    by_size[name] = []
    for low, high in zip(SIZES_UM[:-1], SIZES_UM[1:]):
        some = mine & (size >= low) & (size < high)
        by_size[name].append(dict(diameter_um=[low, high], samples=int(some.sum()), failed=int(labels[0][some].sum()), moved_far=int(labels[2][some].sum()),
                                  from_forks=int((some & (raw["fork_candidate"] >= 0)).sum()),
                                  from_forks_failed=int((some & (raw["fork_candidate"] >= 0) & labels[0]).sum())))
record = dict(unit_dir=unit_dir, train_data=data_dir, training_samples=int(train.sum()), forks_on_large_training_starts=forks, training_samples_by_size=by_size)
json.dump(record, open(out_json, "w"), indent=1)
print(json.dumps(by_size, indent=1))
