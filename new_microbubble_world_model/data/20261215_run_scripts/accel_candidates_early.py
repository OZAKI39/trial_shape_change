"""“加快预训练数据生成的改动清单（12-15）”改动 5：开关开、不开、对照的那一遍，每张画面的位置差和头几十个小步的记录并排。
只读：OUT_DIR/CANDIDATES.json（accel_candidates.py numbers）和各遍留着的每个小步的记录（parts/*/sim/STEP_RECORDS.json）。
用法：python accel_candidates_early.py OUT_DIR"""
import json
import sys
from pathlib import Path

import numpy as np

runs = Path(sys.argv[1])
cases = json.loads((runs / "CANDIDATES.json").read_text())
for one in cases:
    print(one["case"])
    for arm in ("on", "off_repeat"):
        if arm in one["arms"]:
            g = one["arms"][arm]
            print("  %-10s position difference per frame (um): median" % arm, ["%.3g" % v for v in g["position_difference_median_um"]],
                  "max", ["%.3g" % v for v in g["position_difference_max_um"]])
    rows = {}
    for arm in ("off", "on", "off_repeat"):
        folder = runs / one["case"] / arm / "parts"
        if folder.is_dir():
            rows[arm] = [row for part in sorted(folder.iterdir()) for row in json.loads((part / "sim" / "STEP_RECORDS.json").read_text())]
    for arm, rr in rows.items():
        refills = np.array([row.get("candidate_refill_rounds", 0) for row in rr])
        local = np.array([row["gates"].get("LOCAL_QP_PASS", True) for row in rr])
        print("  %-10s rows %d; refill rounds per substep: %s; LOCAL_QP failing at substeps %s" % (
            arm, len(rr), dict(zip(*[v.tolist() for v in np.unique(refills, return_counts=True)])), np.flatnonzero(~local).tolist()[:30]))
    if "on" in rows:
        print("  substep: active off/on/repeat, candidates off/on, to solver on, refills on, contact ms off/on")
        for k in list(range(0, 12)) + list(range(12, 60, 6)):
            a, b = rows["off"][k], rows["on"][k]
            c = rows["off_repeat"][k] if "off_repeat" in rows else {"active_count": -1}
            print("   %3d: %4d %4d %4d | %6d %6d | %5d | %d | %7.1f %7.1f" % (
                k, a["active_count"], b["active_count"], c["active_count"], a["candidate_count"], b["candidate_count"],
                b["solver_candidate_count"], b["candidate_refill_rounds"], 1e3 * a["contact_s"], 1e3 * b["contact_s"]))
