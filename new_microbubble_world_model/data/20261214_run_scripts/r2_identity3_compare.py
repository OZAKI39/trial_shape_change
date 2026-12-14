"""开关不写时和改动前逐位相同的核对（第二轮：仿真器加了 open_ends、wall_strength 以后）：比两遍算出来的每张画面的粒子位置。
用法：python identity3_compare.py 文件夹 算法 ……（如 body each rpyb rpybt；比 before_<算法> 和 after_<算法>）"""
import sys

import numpy as np

for law in sys.argv[2:]:
    old = np.load(f"{sys.argv[1]}/before_{law}/executions/case_000_g0000/outcome.npz")["positions_m"]
    new = np.load(f"{sys.argv[1]}/after_{law}/executions/case_000_g0000/outcome.npz")["positions_m"]
    print(law, old.shape, "identical" if np.array_equal(old, new) else f"differ, largest {np.abs(old - new).max():.3e} m",
          "moved up to", f"{np.abs(old[-1] - old[0]).max() * 1e6:.2f} um")
