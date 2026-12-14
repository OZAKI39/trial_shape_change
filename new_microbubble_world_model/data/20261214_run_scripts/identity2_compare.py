"""开关关着时和改动前逐位相同的核对（调整清单 A3、A4 改完以后）：比两遍算出来的每张画面的粒子位置。
用法：python identity2_compare.py 文件夹 改动前的名字:改动后的名字:算法 ……（如 old:turn:body ref:turn:rpyb）"""
import sys

import numpy as np

for one in sys.argv[2:]:
    before, after, law = one.split(":")
    old = np.load(f"{sys.argv[1]}/{before}_{law}/executions/case_000_g0000/outcome.npz")["positions_m"]
    new = np.load(f"{sys.argv[1]}/{after}_{law}/executions/case_000_g0000/outcome.npz")["positions_m"]
    print(law, old.shape, "identical" if np.array_equal(old, new) else f"differ, largest {np.abs(old - new).max():.3e} m",
          "moved up to", f"{np.abs(old[-1] - old[0]).max() * 1e6:.2f} um")
