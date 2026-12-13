"""只读：列出一个测试文件夹里每一次计算是算完了、中途停了还是还在算。用法：peek3.py TEST_DIR"""
import pathlib
import sys

import numpy as np

root = pathlib.Path(sys.argv[1])
seeds = np.load(root / "PLANS.npz")["seed"]
out = {}
for folder in sorted((root / "executions").iterdir()):
    case, g = int(folder.name[5:8]), folder.name[9:]
    m = folder / "measured.npz"
    if m.is_file():
        d = np.load(m)
        out.setdefault(case, {})[g] = ("ok" if bool(d["done"]) else "stop") + " %.1f" % (float(d["seconds"]) / 60)
    else:
        steps = sorted(p.name for p in folder.glob("step_*"))
        out.setdefault(case, {})[g] = "running " + (steps[-1] if steps else "-")
for case in sorted(out):
    print(case, int(seeds[case]), out[case])
