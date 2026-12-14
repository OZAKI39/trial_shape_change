"""调整清单 A4 的核对：任务里的粘力范围是 0 时，写了 rpy_bonded / rpy_bonded_turn 的运行该报错，别的算法照常算。
用法：python a4_error.py SITE_JSON RUN_FOLDER SCRATCH_DIR"""
import json
import sys
from pathlib import Path

import numpy as np

from worldmodel.datagen import chip, generate, helmet, simulate

site_json, folder, scratch = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
site, cfg = generate.load(site_json)
cavity = chip.load_cavity(Path(site["simulator_root"]), cfg["chip"]["apparatus"])
discs = helmet.load_discs(generate.HERE / cfg["helmet"]["file"])
start = dict(np.load(folder / "start.npz"))
plates, substeps = len(discs), 5
silent = dict(tone_Hz=np.array([2.75e6]), duration_s=np.array([substeps * cfg["simulation"]["fixed_step_s"]]), on=np.zeros((1, plates), bool),
              strength=np.zeros((1, plates)), timing_rad=np.zeros((1, plates)), amplitude_Pa_eq=np.zeros((1, plates)))
real = simulate.f10ag.load_pretrain_policy


def without_range(root):
    policy = real(root)
    policy["adhesion"] = dict(policy["adhesion"], range_m=0.0)
    return policy


for policy_name, loader in (("range from the policy file", real), ("range 0", without_range)):
    simulate.f10ag.load_pretrain_policy = loader
    for law in ("rpy_bonded", "rpy_bonded_turn", "rpy", "body"):
        sim = dict(cfg["simulation"], cluster_drag=law, save_every_steps=substeps)
        try:
            summary = simulate.run(site, dict(cfg, simulation=sim), cavity, discs, start, 0.0, silent, scratch / f"{law}_{loader.__name__}", law)[2]
            print(policy_name, "|", law, "| ran:", summary["status"], summary["accepted_steps"], "substeps", flush=True)
        except ValueError as error:
            print(policy_name, "|", law, "| ValueError:", error, flush=True)
