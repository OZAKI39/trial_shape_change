"""Measured local field (2026-11-17): the stripes seen in the T-chip experiment as one-dimensional standing waves
(acoustics.MeasuredStandingWaves, inputs/local_field_tchip_20261117.json), and the stretched rafts used with it
(initial_conditions.raft_under_wall, footprint_axes_m).
"""

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from microbubble.acoustics import MeasuredStandingWaves
from microbubble.geometry import YChannelCavity
from microbubble.initial_conditions import cluster_radii, raft_under_wall
from microbubble.io import read
from workflows.f10ag import pretrain_context, run

ROOT = Path(__file__).resolve().parents[1]
CHIP = "inputs/apparatus_t_channel.json"
LOCAL_FIELD = "inputs/local_field_tchip_20261117.json"
SPACING_M = 205e-6  # measured stripe spacing at 2.75 MHz
needs_apecss = pytest.mark.skipif(
    not os.environ.get("APECSS_DIR") or shutil.which("gcc") is None,
    reason="pretraining runs need APECSS_DIR (the APECSS sources) and gcc",
)
needs_daqp = pytest.mark.skipif(
    not os.environ.get("DAQP_DIR") or shutil.which("g++") is None,
    reason="pretraining contact steps need DAQP_DIR (the DAQP sources) and g++",
)
needs_qpalm = pytest.mark.skipif(
    not os.environ.get("QPALM_DIR"),
    reason="runs with the default contact QP solver need QPALM_DIR (a QPALM 1.3 installation)",
)


def measured_field(frequency_Hz=2.75e6):
    return MeasuredStandingWaves(read(ROOT / LOCAL_FIELD)["modes"], frequency_Hz)


def test_measured_field_has_the_measured_stripes():
    field = measured_field()
    assert [e["label"] for e in field.elements] == ["stem_node", "stem_peak", "across_node", "across_peak"]
    for e in field.elements:
        assert field.stripe_spacing_m(e) == pytest.approx(SPACING_M, rel=1e-12)
    y = np.array([-SPACING_M, -SPACING_M / 2, 0.0, SPACING_M / 2, SPACING_M])
    points = np.column_stack([np.full(5, 3e-4), y, np.full(5, -4e-5)])  # off the axis in x and z on purpose
    p, g = field.evaluate(points)
    np.testing.assert_allclose(p[0].real, [0, -1, 0, 1, 0], atol=1e-12)  # nodes 205 um apart, one at y = 0
    np.testing.assert_allclose(p[1].real, [-1, 0, 1, 0, -1], atol=1e-12)  # the peak at y = 0
    np.testing.assert_allclose(np.abs(g[0][:, [0, 2]]), 0, atol=0)  # stripes straight across the stem
    assert np.abs(p.imag).max() == 0 and np.abs(g.imag).max() == 0
    # the same field anywhere across the channel and at any depth
    shifted = points + np.array([-5e-4, 0.0, 7e-5])
    np.testing.assert_allclose(field.evaluate(shifted)[0][:2], p[:2], atol=1e-15)


def test_measured_field_gradient_matches_finite_differences():
    field = measured_field()
    rng = np.random.default_rng(3)
    points = rng.uniform(-3e-4, 3e-4, size=(20, 3))
    _, g = field.evaluate(points)
    h = 1e-9
    for axis in range(3):
        step = np.zeros(3)
        step[axis] = h
        numeric = (field.evaluate(points + step)[0] - field.evaluate(points - step)[0]) / (2 * h)
        np.testing.assert_allclose(g[..., axis], numeric, rtol=0, atol=1e-6 * 2 * np.pi / (2 * SPACING_M))


def test_spacing_scales_with_frequency_and_coupling_keeps_the_water_wavenumber():
    low = measured_field(1.5e6)
    assert low.stripe_spacing_m(low.elements[0]) == pytest.approx(1127.5 / 3e6, rel=1e-12)  # 376 um, extrapolated
    assert low.k == pytest.approx(2 * np.pi * 1.5e6 / 1500.0, rel=1e-15)  # bubble-bubble delay through water


def test_context_with_the_local_field_keeps_the_t_chip_cavity():
    c = pretrain_context(ROOT, 2.75e6, CHIP, LOCAL_FIELD)
    assert isinstance(c.cavity, YChannelCavity) and isinstance(c.discs, MeasuredStandingWaves)
    assert [s["id"] for s in c.cavity.lumen.segments] == ["trunk", "arm_x_minus", "arm_x_plus"]
    assert c.discs.quadrature_order(2.75e6) == 0
    rebuilt = type(c.discs)(c.discs.elements, 1.5e6, 2 * np.pi * c.discs.frequency / c.discs.k)  # as the integrator
    assert rebuilt.k == pytest.approx(2 * np.pi * 1.5e6 / 1500.0, rel=1e-12)


def test_stretched_raft_follows_its_footprint_and_the_round_raft_is_unchanged():
    radii = cluster_radii(np.random.default_rng(5), 200, 1.78e-6, 1.25, (0.8e-6, 3e-6))
    round_raft, _ = raft_under_wall(200, radii, 30e-6, 75e-6, seed=5)
    same, _ = raft_under_wall(200, radii, 99.0, 75e-6, seed=5, footprint_axes_m=(30e-6, 30e-6))
    np.testing.assert_array_equal(round_raft, same)  # the ellipse with equal axes is the old circle, bit for bit
    long_x, r = raft_under_wall(200, radii, None, 75e-6, seed=5, footprint_axes_m=(90e-6, 20e-6))
    assert np.ptp(long_x[:, 0]) > 3 * np.ptp(long_x[:, 1])
    assert np.abs(long_x[:, 0]).max() <= 90e-6 + 4e-6 and np.abs(long_x[:, 1]).max() <= 20e-6 + 4e-6
    assert np.all(long_x[:, 2] + r <= 75e-6)  # hangs from the ceiling
    stored = ROOT / "results/20261117_t_channel_search/start/T_RAFT_N700/compact.npz"
    if stored.is_file():  # the T-chip raft of 2026-11-17 is reproduced exactly
        z = np.load(stored)
        x, _ = raft_under_wall(700, z["radii_m"], 50e-6, 75e-6, seed=700)
        np.testing.assert_array_equal(x, z["positions_m"][0])


def local_config(**extra):
    # Three random segments of 1 ms with their own frequencies (2-3 MHz): the field is rebuilt at each switch.
    return dict(fidelity="PRETRAIN", coupling="collective", state_seed=11, duration_s=3e-3, save_interval_s=5e-4,
                fixed_step_s=5e-5, action_seed=1, action_segment_s=1e-3, action_kind="random",
                local_field=LOCAL_FIELD, **extra)


@needs_apecss
@needs_daqp
@needs_qpalm
def test_runs_with_the_local_field_switch_frequency_and_record_the_file(tmp_path):
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(local_config(field="direct")))
    r = run(ROOT, path, tmp_path / "out")
    assert r["status"] == "PASS" and r["frequency_switches"] == 2
    task = json.loads((tmp_path / "out/EXECUTION.json").read_text())["task"]
    assert task["local_field"]["file"] == LOCAL_FIELD and len(task["local_field"]["sha256"]) == 64


def test_local_field_needs_the_cpu_field(tmp_path):
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(local_config(field="direct_gpu")))
    with pytest.raises(ValueError, match="local_field needs"):
        run(ROOT, path, tmp_path / "out")
