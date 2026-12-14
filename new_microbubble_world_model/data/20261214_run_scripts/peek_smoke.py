import numpy as np, json
from worldmodel.planner import cycle
for g in ("g0003", "g0000"):
    m = np.load(f"/workspace/scratch/rpy_20261214/smoke_loosen/executions/case_000_{g}/measured.npz")
    print(g, "done", bool(m["done"]), str(m["status"]), "seconds", float(m["seconds"]).__round__(1))
    print(" tone", m["step_tone_Hz"], "dipole", m["step_dipole_Hz"], "diameter", m["step_diameter_um"], "centre_Pa", m["step_centre_Pa"], "stem peak", m["step_stem_peak_Pa"])
    f = m["frames"]
    for k, name in enumerate(cycle.FRAME):
        if len(f): print("  ", name, f[:, k].round(2))
s = json.load(open("/workspace/scratch/rpy_20261214/smoke_loosen/executions/case_000_g0000/step_00/sim/SUMMARY.json"))
print({k: s[k] for k in ("status", "reason", "completed_s") if k in s})
