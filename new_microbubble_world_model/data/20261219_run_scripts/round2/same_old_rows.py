"""核对：汇总了分叉的样本文件里不是分叉的那些行（fork_state = −1），和原来那一份样本文件逐个数相同。
用法：python same_old_rows.py OLD_DIR NEW_DIR    两个文件夹里的 dataset.npz、dataset_main_clump.npz 各比一遍。"""

import sys
from pathlib import Path

import numpy as np

old_dir, new_dir = Path(sys.argv[1]), Path(sys.argv[2])
for name in ("dataset.npz", "dataset_main_clump.npz"):
    old, new = np.load(old_dir / name), np.load(new_dir / name)
    plain = new["fork_state"] < 0
    different = [key for key in old.files if key != "row" and not np.array_equal(old[key], new[key][plain], equal_nan=True)]
    print(name, "rows", len(old["seed"]), "plain rows in the new file", int(plain.sum()), "fork rows", int((~plain).sum()),
          "columns", len(old.files), "different", different)
    if different or len(old["seed"]) != plain.sum():
        sys.exit(1)
