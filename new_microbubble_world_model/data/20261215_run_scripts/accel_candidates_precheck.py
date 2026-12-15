"""“加快预训练数据生成的改动清单（12-15）”改动 5 动手之前的确认：慢的低音调步里，候选对数是不是远大于顶着的对数，
接触步的用时是不是跟着候选对数涨。只读 accel_candidates.py 存下的 records.npz。
用法：python accel_candidates_precheck.py ARM_DIR [ARM_DIR …]（ARM_DIR 形如 OUT_DIR/seed36_step04/off）"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

for folder in sys.argv[1:]:
    r = np.load(Path(folder) / "records.npz")
    cand, act, contact, solve = r["candidate_count"], r["active_count"], r["contact_s"], r["qp_solve_s"]
    print(folder.split("candidates/")[-1], "substeps", len(cand))
    print("  candidates: median %d, p90 %d, max %d; active: median %d, max %d; candidates / active (median of ratio, active > 0): %.1f"
          % (np.median(cand), np.percentile(cand, 90), cand.max(), np.median(act), act.max(), np.median(cand[act > 0] / act[act > 0])))
    print("  contact step: mean %.1f ms, max %.1f ms; of it solver (build+setup+update+solve) %.1f ms; forces %.1f ms"
          % (1e3 * contact.mean(), 1e3 * contact.max(), 1e3 * (r["qp_build_s"] + r["qp_setup_s"] + r["qp_update_s"] + solve).mean(), 1e3 * r["forces_s"].mean()))
    print("  rank correlation with candidate count: contact_s %.2f, qp_solve_s %.2f" % (spearmanr(cand, contact)[0], spearmanr(cand, solve)[0]))
    order = np.argsort(cand)
    thirds = np.array_split(order, 3)
    for name, part in zip(("fewest", "middle", "most"), thirds):
        print("    third with %s candidates: candidates %.0f, active %.0f, contact %.1f ms, qp solve %.1f ms"
              % (name, cand[part].mean(), act[part].mean(), 1e3 * contact[part].mean(), 1e3 * solve[part].mean()))
