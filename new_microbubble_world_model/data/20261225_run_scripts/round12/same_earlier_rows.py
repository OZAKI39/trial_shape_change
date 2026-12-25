"""核对：把闭环任务的运行并进去以后的样本文件里，原来就有的那些行（候选号小于 FIRST_NUMBER，不是分叉的行是 −1）和原来那一份样本文件
逐个数相同；新并进去的行（候选号不小于 FIRST_NUMBER）按起点各有几条，考试用的四个起点一条都没有。
用法：python same_earlier_rows.py OLD_DIR NEW_DIR FIRST_NUMBER    两个文件夹里的 dataset.npz、dataset_main_clump.npz 各比一遍。"""

import sys
from pathlib import Path

import numpy as np

EXAM_STARTS = (130055, 130063, 130071, 130079)     # data/20261220_large_test_starts 的四个起点
FORK_STRIDE = 8_000_000                            # 同 worldmodel/datagen/generate.py

old_dir, new_dir, first = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
for name in ("dataset.npz", "dataset_main_clump.npz"):
    old, new = np.load(old_dir / name), np.load(new_dir / name)
    earlier = new["fork_candidate"] < first
    different = [key for key in old.files if key != "row" and not np.array_equal(old[key], new[key][earlier], equal_nan=True)]
    added = new["seed"][~earlier] % FORK_STRIDE
    by_start = {int(start): int((added == start).sum()) for start in np.unique(added)}
    from_exam = int(np.isin(new["seed"] % FORK_STRIDE, EXAM_STARTS).sum())
    print(name, "rows", len(old["seed"]), "earlier rows in the new file", int(earlier.sum()), "added rows", int((~earlier).sum()), "by start", by_start,
          "rows from the exam starts", from_exam, "columns", len(old.files), "different", different)
    if different or len(old["seed"]) != earlier.sum() or from_exam:
        sys.exit(1)
