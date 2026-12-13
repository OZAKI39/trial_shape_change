"""不弄松的那些次：团的中心离起点多远、长宽比、挨着几个，隔 2 步印一次。用法：peek2.py TEST_DIR"""
import glob
import sys

import numpy as np

test = sys.argv[1]
plans = np.load(test + "/PLANS.npz")
frames = [0, 5, 15, 25, 35, 45, 55, 60, 70, 90, 110, 115, 125, 145, 165]
print("frames", frames)
for path in sorted(glob.glob(test + "/executions/*_g0000/measured.npz")):
    m = np.load(path)
    if not bool(m["done"]):
        continue
    f = m["frames"]
    ratio = f[:, 6] / f[:, 5]
    ratio = ratio / ratio[0]
    case = int(path.split("/")[-2].split("_")[1])
    print(int(plans["seed"][case]), "moved", " ".join(f"{v:5.0f}" for v in f[frames, 12]))
    print("     ", "ratio", " ".join(f"{v:5.2f}" for v in ratio[frames]))
    print("     ", "touch", " ".join(f"{v:5.2f}" for v in f[frames, 0]))
    print("     ", "diam ", " ".join(f"{v:5.0f}" for v in f[frames, 3]), " tone kHz", (m["step_tone_Hz"][[0, 1, 12, 23]] / 1e3).round(), "centre Pa", m["step_centre_Pa"][[1, 12, 23]].round(), "peak kPa", (m["step_stem_peak_Pa"][[1, 12, 23]] / 1e3).round(1))
