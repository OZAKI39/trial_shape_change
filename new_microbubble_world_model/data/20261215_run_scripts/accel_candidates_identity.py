"""“加快预训练数据生成的改动清单（12-15）”改动 5：开关不开时和仿真器的接触步没改时是不是逐位相同。
比 accel_candidates.py 的两遍存下的粒子位置、画面和每个小步的记数。
用法：python accel_candidates_identity.py BEFORE_ARM_DIR AFTER_ARM_DIR"""
import sys
from pathlib import Path

import numpy as np

a, b = (np.load(Path(folder) / "result.npz") for folder in sys.argv[1:3])
ra, rb = (np.load(Path(folder) / "records.npz") for folder in sys.argv[1:3])
print("frames", a["positions_m"].shape, b["positions_m"].shape,
      "positions identical:", np.array_equal(a["positions_m"], b["positions_m"], equal_nan=True),
      "pictures identical:", np.array_equal(a["pictures"], b["pictures"]),
      "substep counts identical:", all(np.array_equal(ra[k], rb[k]) for k in ("candidate_count", "active_count", "qp_iterations", "solver_iterations")),
      "substeps", len(ra["candidate_count"]), len(rb["candidate_count"]))
if not np.array_equal(a["positions_m"], b["positions_m"], equal_nan=True):
    d = np.abs(a["positions_m"] - b["positions_m"])
    print("largest difference (m) per frame:", np.nanmax(d, axis=(1, 2)))
