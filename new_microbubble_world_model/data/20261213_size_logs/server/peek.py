"""看一眼已经算完的那些次：每一次的几个数（不等整批算完）。用法：peek.py TEST_DIR"""
import glob
import sys

import numpy as np

test = sys.argv[1]
plans = np.load(test + "/PLANS.npz")
print("case run  group done | diam  touch0 | ratio_line share touch_line | turned share touch_turn diam_turn | thrown_um end_moved | min")
for path in sorted(glob.glob(test + "/executions/*/measured.npz")):
    name = path.split("/")[-2]
    if name.endswith("interrupted"):
        continue
    case, g = int(name.split("_")[1]), name.split("_")[2]
    m = np.load(path)
    f = m["frames"]
    if not bool(m["done"]):
        print(case, int(plans["seed"][case]), g, "NOT DONE", str(m["status"]), round(float(m["seconds"]) / 60, 1))
        continue
    ratio = f[:, 6] / f[:, 5]
    ratio = ratio / ratio[0]
    print(f"{case:3d} {int(plans['seed'][case]):5d} {g} | {f[0, 3]:5.1f} {f[0, 0]:4.2f} | {ratio[55]:5.2f} {f[55, 10]:4.2f} {f[55, 0]:4.2f} | "
          f"{ratio[115] / ratio[165]:5.2f} {min(f[115, 10], f[165, 10]):4.2f} {f[115, 0]:4.2f} {f[115, 3]:5.1f} | {f[5, 12]:6.1f} {f[165, 12]:6.1f} | {float(m['seconds']) / 60:4.1f}")
