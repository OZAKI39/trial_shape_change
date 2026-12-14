"""开关关着时和改动前逐位相同的核对：比两遍算出来的每张画面的粒子位置。"""
import sys
import numpy as np
for law in ("body", "each"):
    old = np.load(f"{sys.argv[1]}/old_{law}/executions/case_000_g0000/outcome.npz")["positions_m"]
    new = np.load(f"{sys.argv[1]}/new_{law}/executions/case_000_g0000/outcome.npz")["positions_m"]
    print(law, old.shape, "identical" if np.array_equal(old, new) else f"differ, largest {np.abs(old - new).max():.3e} m",
          "moved up to", f"{np.abs(old[-1] - old[0]).max() * 1e6:.2f} um")
