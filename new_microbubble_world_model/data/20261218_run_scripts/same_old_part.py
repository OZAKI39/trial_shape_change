"""合起来的一份样本（2026-12-18）里，原来 512 条运行的那一部分是不是和原来的样本文件逐位相同。

合起来的文件夹的 runs 里，原来 512 条和新算的运行都是链接；collect、retake 按文件夹名排序，原来的（种子 0–511）排在前面，
所以合起来的 dataset.npz、dataset_main_clump.npz 的前 N 行（N = 原来文件的行数）应该和原来的两个文件逐列、逐位相同，
后面的行都是新运行的（种子不小于 512）。都对上时打印"相同"并以 0 退出，有一处对不上就列出来并以 1 退出。
用法（在本工程根目录）：
    python data/20261218_run_scripts/same_old_part.py 原来的样本文件夹 合起来的样本文件夹 新种子的起点
"""
import sys
from pathlib import Path

import numpy as np

old_dir, both_dir, first_new = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
wrong = []
for name in ("dataset.npz", "dataset_main_clump.npz"):
    old, both = np.load(old_dir / name), np.load(both_dir / name)
    n = len(old["seed"])
    if sorted(old.files) != sorted(both.files):
        wrong.append(f"{name}：列不同 {sorted(set(old.files) ^ set(both.files))}")
        continue
    wrong += [f"{name}：{key} 的前 {n} 行不同" for key in old.files if not np.array_equal(old[key], both[key][:n])]
    if not (both["seed"][:n] < first_new).all() or not (both["seed"][n:] >= first_new).all():
        wrong.append(f"{name}：前 {n} 行不全是原来的运行，或后面的行不全是新运行")
    print(name, "原来的行数", n, "合起来的行数", len(both["seed"]))
print("\n".join(wrong) if wrong else "相同")
sys.exit(1 if wrong else 0)
