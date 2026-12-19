"""两个文件夹里同一条运行的结果是不是逐位相同（改动 1 的核对用）。

用法：python data/20261219_run_scripts/same_run.py A_DIR B_DIR SEED [SEED ...]
比 A_DIR、B_DIR 下 runs/run_<SEED 六位>/ 里的 samples.npz、knobs.npz、trajectory.npz、objects.npz、start.npz：每个文件里的数组名要相同，
每个数组逐个数相同（空值对空值算相同）。打印每条运行每个文件的结果；有一处不同就以 1 退出。RUN.json 不比（里面有用时和整份配置）。
"""

import sys
from pathlib import Path

import numpy as np

FILES = ("samples.npz", "knobs.npz", "trajectory.npz", "objects.npz", "start.npz")


def same(a, b):
    """两个数组逐个数相同（数的数组里空值对空值算相同）。"""
    return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b, equal_nan=a.dtype.kind in "fc")


def main(a_dir, b_dir, seeds):
    every = True
    for seed in seeds:
        name = f"run_{int(seed):06d}"
        for file in FILES:
            a, b = np.load(Path(a_dir) / "runs" / name / file, allow_pickle=True), np.load(Path(b_dir) / "runs" / name / file, allow_pickle=True)
            different = sorted(set(a.files) ^ set(b.files)) + [key for key in a.files if key in b.files and not same(a[key], b[key])]
            every = every and not different
            print(name, file, "identical" if not different else f"DIFFERENT: {different}", f"({len(a.files)} arrays)")
    print("ALL_IDENTICAL" if every else "SOME_DIFFERENT")
    return 0 if every else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3:]))
