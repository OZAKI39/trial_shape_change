"""QPALM back end of the contact step and the QP export (stage 3 of docs/STAGE3 - GLOBAL.md, 2026-11-14)."""

from pathlib import Path
import os
import shutil

import numpy as np
import pytest

from microbubble.contact import CompiledContactStep, cached_contact_library
from microbubble.forces import adhesion_forces
from microbubble.initial_conditions import load_state, random_start
from workflows.f10ag import load_pretrain_policy, pretrain_context

ROOT = Path(__file__).resolve().parents[1]
OLD_CHIP = "inputs/apparatus_snapshot.json"
DAQP_DIR = os.environ.get("DAQP_DIR")
QPALM_DIR = os.environ.get("QPALM_DIR")
needs_daqp = pytest.mark.skipif(
    not DAQP_DIR or shutil.which("g++") is None,
    reason="compiled contact steps need DAQP_DIR (the DAQP sources) and g++",
)
needs_qpalm = pytest.mark.skipif(
    not QPALM_DIR or not DAQP_DIR or shutil.which("g++") is None,
    reason="the QPALM contact back end needs QPALM_DIR (a QPALM 1.3 installation), DAQP_DIR and g++",
)


def contact_cases():
    """Formed clusters of 32 and 128 equal bubbles and a random start of 21 unequal ones, pressed together by the
    calibrated adhesion (the cases of the OSQP and ProxQP tests in tests/test_pretrain.py)."""
    policy = load_pretrain_policy(ROOT)
    c = pretrain_context(ROOT, 2.5e6, OLD_CHIP)
    R = c.physics.radius_m
    cases = []
    for name in ("FORMED_N32_a1.0_s1", "FORMED_N128_a1.0_s0"):
        x = load_state(ROOT / "inputs/pretrain_formed_states.h5", name)[0]
        cases.append((x, np.full(len(x), R)))
    s = policy["random_state"]
    x, _, start = random_start(21, c.cavity.lumen, s["radius"], s["wall_margin_m"], s["bubble_count_range"],
                               s["aspect_range"], 1.5)
    cases.append((x, np.array(start["radii_m"])))
    adhesion = policy["adhesion"]["calibrated_force_N"]
    for x, radii in cases:
        F = adhesion_forces(x, np.linalg.norm(x[:, None] - x[None], axis=-1), radii, adhesion,
                            policy["adhesion"]["range_m"])
        yield x, radii, F


@needs_qpalm
def test_qpalm_contact_step_matches_daqp():
    # The same contact steps with the QP solved by QPALM and by DAQP: both solve or both find the free step
    # admissible, the same candidates and gate outcomes, positions within 50 pm (against 1 nm for an overlap).
    # CANDIDATE_COVERAGE is evaluated only when some pair touches after the step, so it may be present on one side
    # only, and then must pass. Called again on the same state, QPALM updates in place and starts from its last
    # solution.
    policy = load_pretrain_policy(ROOT)
    c = pretrain_context(ROOT, 2.5e6, OLD_CHIP)
    R = c.physics.radius_m
    zeta = 6 * np.pi * c.physics.viscosity_Pa_s * R
    daqp = CompiledContactStep(cached_contact_library(DAQP_DIR, ROOT / "build" / "contact")["library"], policy)
    library = cached_contact_library(DAQP_DIR, ROOT / "build" / "contact", qpalm_dir=QPALM_DIR)["library"]
    qpalm = CompiledContactStep(library, policy, "qpalm")
    same = {"daqp_solved": "qpalm_solved", "unconstrained_verified": "unconstrained_verified"}
    for x, radii, F in contact_cases():
        for dt in (1e-5, 1e-4):
            a = daqp(x, F, R, radii, zeta, dt)
            b = qpalm(x, F, R, radii, zeta, dt)
            assert same[a["solver_status"]] == b["solver_status"]
            assert a["candidate_count"] == b["candidate_count"]
            common = a["gates"].keys() & b["gates"].keys()
            assert {g: a["gates"][g] for g in common} == {g: b["gates"][g] for g in common}
            assert b["gates"]["TRUE_GEOMETRY_PASS"] and b["gates"].get("CANDIDATE_COVERAGE", True)
            assert np.abs(a["positions_m"] - b["positions_m"]).max() <= 5e-11
    assert b["solver_status"] == "qpalm_solved" and b["qp_rebuilt"] == 1 and b["osqp_status"] == 1
    again = qpalm(x, F, R, radii, zeta, dt)
    assert again["qp_rebuilt"] == 0 and again["solver_iterations"] <= b["solver_iterations"]
    assert np.abs(again["positions_m"] - b["positions_m"]).max() <= 5e-11


@needs_daqp
def test_exported_qp_is_the_step_qp():
    # contact_qp_export hands out the QP the step solves: solved by QPALM's Python package (min 1/2 s'As - b's,
    # B s + offset >= 0), R s moves the bubbles to the positions of the compiled DAQP step within 50 pm.
    qpalm = pytest.importorskip("qpalm")
    policy = load_pretrain_policy(ROOT)
    c = pretrain_context(ROOT, 2.5e6, OLD_CHIP)
    R = c.physics.radius_m
    zeta = 6 * np.pi * c.physics.viscosity_Pa_s * R
    step = CompiledContactStep(cached_contact_library(DAQP_DIR, ROOT / "build" / "contact")["library"], policy)
    x, radii, F = list(contact_cases())[1]
    dt = 1e-4
    reference = step(x, F, R, radii, zeta, dt)
    assert reference["solver_status"] == "daqp_solved"
    qp = step.export_qp(x, F, R, radii, zeta, dt)
    assert qp["B"].shape == (reference["candidate_count"], 3 * len(x))
    data = qpalm.Data(*qp["B"].shape[::-1])
    data.Q = qp["A"]
    data.q = -qp["b"]
    data.A = qp["B"].tocsc()
    data.bmin = -qp["offset"]
    data.bmax = np.full(len(qp["offset"]), 1e20)
    settings = qpalm.Settings()
    settings.verbose = 0
    settings.eps_abs = settings.eps_rel = 1e-9
    solver = qpalm.Solver(data, settings)
    solver.solve()
    assert solver.info.status_val == 1
    moved = x + R * np.asarray(solver.solution.x).reshape(-1, 3)
    assert np.abs(moved - reference["positions_m"]).max() <= 5e-11
