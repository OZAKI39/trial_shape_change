"""只读：一个测试文件夹里没算完的每一次停在哪一段、仿真器写的原因是什么；外加全部算完的段里各部分的用时。用法：peek4.py TEST_DIR"""
import json
import pathlib
import sys

import numpy as np

root = pathlib.Path(sys.argv[1])
seeds = np.load(root / "PLANS.npz")["seed"]
reasons = {}
for folder in sorted((root / "executions").iterdir()):
    case, g = int(folder.name[5:8]), folder.name[9:]
    measured = folder / "measured.npz"
    if not measured.is_file() or bool(np.load(measured)["done"]):
        continue
    last = sorted(folder.glob("step_*/sim/SUMMARY.json"))[-1]
    d = json.loads(last.read_text())
    print(int(seeds[case]), g, last.parts[-3], d["status"], d["reason"], "substeps", d["accepted_steps"], "wall", round(d["wall_s"]), "contact", round(d["contact_s"]))
    reasons[d["reason"]] = reasons.get(d["reason"], 0) + 1
print(reasons)
