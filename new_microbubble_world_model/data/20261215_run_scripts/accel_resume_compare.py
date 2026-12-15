"""“加快预训练数据生成的改动清单（12-15）”改动 2 的对照：不打断算的运行和中途杀掉两次再接着算的运行，存下来的数是不是逐个相同。

比四个文件里的每一个数组：samples.npz（样本）、knobs.npz（旋钮和动作表）、trajectory.npz（每张画面那一刻的粒子位置）、
objects.npz（跟踪程序找到的团）。空值（离了场的粒子）对空值算相同。
用法：python data/20261215_run_scripts/accel_resume_compare.py WHOLE_RUN_DIR CUT_RUN_DIR KILL_STEP_1 KILL_STEP_2 OUT_JSON
"""
import json
import sys
from pathlib import Path

import numpy as np

whole, cut = Path(sys.argv[1]), Path(sys.argv[2])
result = dict(killed_in_steps=[int(sys.argv[3]), int(sys.argv[4])], files={})
for name in ("samples.npz", "knobs.npz", "trajectory.npz", "objects.npz"):
    a, b = np.load(whole / name), np.load(cut / name)
    different = [key for key in a.files if not (a[key].shape == b[key].shape and np.array_equal(a[key], b[key], equal_nan=a[key].dtype.kind == "f"))]
    result["files"][name] = dict(arrays=len(a.files), same_names=sorted(a.files) == sorted(b.files), different=different)
for label, folder in (("whole", whole), ("cut", cut)):
    record = json.loads((folder / "RUN.json").read_text())
    simulation = record["simulation"]
    result[label] = dict(seed=record["seed"], particles=record["start"]["particles"], steps_done=record["steps_done"], status=simulation["status"],
                         resumes=simulation["resumes"], checkpoint_s=simulation["checkpoint_s"], seconds=record["seconds"],
                         steps_by_class=record["designed"]["steps_by_class"], leftover_checkpoint=(folder / "resume.pkl").exists())
result["identical"] = all(entry["same_names"] and not entry["different"] for entry in result["files"].values())
Path(sys.argv[5]).write_text(json.dumps(result, indent=1) + "\n")
print(json.dumps(result, indent=1))
