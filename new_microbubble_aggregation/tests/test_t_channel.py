"""T-channel chip (2026-11-17): rectangular 7 x 8 mm PZT field, the T channel's geometry, its walls and random starts.

The chip file is inputs/apparatus_t_channel.json; it is built by the same code as the Y-channel chip
(geometry.YChannel, acoustics.WaterSquares), whose own tests are in tests/test_y_channel.py. Axes: the T upright
seen from above, crossbar at +y, the stem (segment id "trunk") pointing to -y.

2026-11-24: a second chip, inputs/apparatus_t_channel_low.json, has the same block, plates and channel, but the
channel floor is 1 mm above the bottom face instead of the channel lying at mid-height. Its file keeps the origin on
the channel mid-plane and raises the block and the plates by 2.925 mm; the tests on it are at the end.

2026-11-26: a third chip, inputs/apparatus_t_channel_6mm.json: the block is 6 mm high, the channel floor is 1.3 mm
above the bottom face, and the same plates stand with their lower edge on the bottom face, 1 mm above the block.
Its tests follow those of the second chip.

2026-11-27: a fourth chip, inputs/apparatus_t_channel_16x11x6.json: the block is 16 x 11 x 6 mm, the channel floor
is 1 mm above the bottom face, and the same plates sit on the larger block's side faces, again with their lower edge
on the bottom face and 1 mm above the block. Its tests are at the end.
"""

from pathlib import Path

import numpy as np
import pytest

from microbubble.acoustics import WaterSquares
from microbubble.geometry import YChannel, YChannelCavity
from microbubble.initial_conditions import random_start
from microbubble.io import read
from workflows.f10ag import load_pretrain_policy, pretrain_context

ROOT = Path(__file__).resolve().parents[1]
CHIP = "inputs/apparatus_t_channel.json"
LOW_CHIP = "inputs/apparatus_t_channel_low.json"
PLATE_RISE_M = 2.925e-3  # block and plate centres above the low chip's channel mid-plane: 4 mm - (1 mm + 75 um)
SIX_MM_CHIP = "inputs/apparatus_t_channel_6mm.json"
SIX_MM_PLATE_RISE_M = 2.125e-3  # plate centres above that chip's channel mid-plane: 3.5 mm - (1.3 mm + 75 um)
WIDE_CHIP = "inputs/apparatus_t_channel_16x11x6.json"
HALF_WIDTH_M = 1035e-6 / 2
HALF_DEPTH_M = 150e-6 / 2
CROSSBAR_Y_M = 2.65e-3
STEM_PORT_Y_M = -2.65e-3


def chip():
    return read(ROOT / CHIP)["geometry"]


def channel_points():
    """Points over the T (block centre on the stem, junction, ports, near the floor and ceiling) and two points
    whose projection onto the side plates lies 1 um from a plate's vertical edge line (x = +-4 mm: the plates
    are 8 mm along the face)."""
    return np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, CROSSBAR_Y_M, 0.0],
            [0.0, STEM_PORT_Y_M, 7e-5],
            [-4.625e-3, CROSSBAR_Y_M, -7e-5],
            [0.0, 3.167e-3, 0.0],
            [4.0e-3 + 1e-6, CROSSBAR_Y_M, 0.0],
            [-4.0e-3 + 1e-6, 3.0e-3, 5e-5],
        ]
    )


def test_policy_names_the_t_channel_chip_and_the_context_builds_it():
    assert load_pretrain_policy(ROOT)["apparatus"] == CHIP  # since 2026-11-17
    c = pretrain_context(ROOT, 2.5e6, CHIP)
    assert isinstance(c.cavity, YChannelCavity) and isinstance(c.discs, WaterSquares)
    assert [s["id"] for s in c.cavity.lumen.segments] == ["trunk", "arm_x_minus", "arm_x_plus"]  # trunk = the stem
    assert [e["id"] for e in c.discs.elements] == ["side_y_minus", "side_y_plus", "end_x_minus", "end_x_plus"]
    # user 2026-11-17: PZT1 faces the stem end, PZT2 opposite (AFG B); PZT3 the crossbar's left end, PZT4 opposite (AFG A)
    assert [(e["label"], e["afg_channel"]) for e in c.discs.elements] == [
        ("PZT1", "B CH1"), ("PZT2", "B CH2"), ("PZT3", "A CH1"), ("PZT4", "A CH2")]
    assert all(e["side_m"] == [0.007, 0.008] for e in c.discs.elements)  # 7 mm vertical, 8 mm along the face


def test_rectangle_fnm_matches_the_area_rayleigh_integral():
    plates = WaterSquares(chip()["pzt"], 10e6)
    points = channel_points()
    p, g = plates.evaluate(points, plates.quadrature_order(10e6))
    pr, gr = plates.rayleigh_reference(points, 768)
    assert np.abs(p - pr).max() <= 1e-9 * np.abs(pr).max()
    assert np.abs(g - gr).max() <= 1e-9 * np.abs(gr).max()


def test_gpu_rectangles_match_the_cpu_field():
    warp = pytest.importorskip("warp")
    warp.init()
    if warp.get_cuda_device_count() == 0:
        pytest.skip("CUDA device required")
    from microbubble.gpu import GPUWaterSquares

    plates = WaterSquares(chip()["pzt"], 10e6)
    order = plates.quadrature_order(10e6)
    points = channel_points()
    p, g = plates.evaluate(points, order)
    pg, gg = GPUWaterSquares(plates, order).evaluate(points)
    assert np.abs(pg - p).max() <= 1e-12 * np.abs(p).max()
    assert np.abs(gg - g).max() <= 1e-12 * np.abs(g).max()


def test_channel_gaps_follow_the_shallow_section_and_the_junction():
    lumen = YChannel.from_config(chip())
    gaps = lumen.gaps(
        np.array(
            [
                [0.0, 0.0, 0.0],  # stem centre: limited by the floor and ceiling
                [0.5e-3, 0.0, 0.0],  # 17.5 um from the stem's side wall
                [0.0, 0.0, HALF_DEPTH_M + 1e-6],  # just above the ceiling
                [0.0, STEM_PORT_Y_M + 20e-6, 0.0],  # 20 um before the stem's port plane
                [0.0, 3.1e-3, 0.0],  # crossbar, beyond the stem: 67.5 um from the far wall
                [3.0e-3, 2.0e-3, 0.0],  # beside the stem, below the crossbar: PDMS
            ]
        )
    )
    np.testing.assert_allclose(gaps[:5], [HALF_DEPTH_M, 17.5e-6, -1e-6, 20e-6, 67.5e-6], atol=1e-12)
    assert gaps[5] < -100e-6


def test_stem_walls_are_the_contact_walls_as_for_the_y_chip_trunk():
    # user 2026-11-17: walls as for the Y channel; the stem plays the trunk (walls = "trunk")
    lumen = YChannel.from_config(chip())
    normals, offsets = lumen.trunk_walls()
    # side walls x = +-517.5 um (stem axis -y -> +y), ceiling z = +75 um, floor z = -75 um
    np.testing.assert_allclose(normals, [[-1, 0, 0], [1, 0, 0], [0, 0, 1], [0, 0, -1]], atol=1e-15)
    np.testing.assert_allclose(offsets, [HALF_WIDTH_M, HALF_WIDTH_M, HALF_DEPTH_M, HALF_DEPTH_M], atol=1e-15)
    # walled section: from the stem's port plane to one width before the junction (y = +1.615 mm)
    gaps = lumen.walled_section_gaps(np.array([[0.0, 0.0, 0.0], [0.0, STEM_PORT_Y_M + 30e-6, 0.0],
                                               [0.0, CROSSBAR_Y_M - 1035e-6 - 40e-6, 0.0]]))
    np.testing.assert_allclose(gaps, [1.615e-3, 30e-6, 40e-6], atol=1e-12)


def test_random_starts_fit_inside_the_t_channel_and_follow_the_seed():
    p = load_pretrain_policy(ROOT)["random_state"]
    lumen = YChannel.from_config(chip())
    args = (lumen, p["radius"], p["wall_margin_m"], p["bubble_count_range"], p["aspect_range"])
    np.testing.assert_array_equal(random_start(5, *args)[0], random_start(5, *args)[0])
    for seed in range(20):
        x, _, record = random_start(seed, *args)
        assert lumen.gaps(x, np.array(record["radii_m"])).min() >= p["wall_margin_m"] * (1 - 1e-9)


def low_chip():
    return read(ROOT / LOW_CHIP)["geometry"]


def test_low_chip_has_the_same_channel_with_its_floor_1_mm_above_the_bottom_face():
    old, new = chip(), low_chip()
    for key in ("branch_point_m", "reference_point_m", "segments"):
        assert new["t_channel"][key] == old["t_channel"][key]
    assert new["block_dimensions_m"] == old["block_dimensions_m"]
    bottom_face_z = new["center_m"][2] - new["block_dimensions_m"][2] / 2
    assert -HALF_DEPTH_M - bottom_face_z == pytest.approx(1e-3, abs=1e-12)  # user 2026-11-24
    for a, b in zip(old["pzt"], new["pzt"]):  # the plates stay at the side-face centres of the same block
        np.testing.assert_allclose(np.subtract(b["center_local_m"], a["center_local_m"]), [0, 0, PLATE_RISE_M], atol=1e-15)
        assert {k: v for k, v in a.items() if k != "center_local_m"} == {k: v for k, v in b.items() if k != "center_local_m"}
    c = pretrain_context(ROOT, 2.5e6, LOW_CHIP)
    assert isinstance(c.cavity, YChannelCavity) and isinstance(c.discs, WaterSquares)
    for got, expected in zip(c.cavity.lumen.trunk_walls(), YChannel.from_config(old).trunk_walls()):
        np.testing.assert_array_equal(got, expected)


def test_low_chip_field_is_the_first_chips_field_2p925_mm_below_its_channel():
    points = channel_points()
    new, old = WaterSquares(low_chip()["pzt"], 2.75e6), WaterSquares(chip()["pzt"], 2.75e6)
    order = new.quadrature_order(2.75e6)
    p, g = new.evaluate(points, order)
    p_old, g_old = old.evaluate(points - np.array([0.0, 0.0, PLATE_RISE_M]), order)
    np.testing.assert_allclose(p, p_old, rtol=0, atol=1e-12 * np.abs(p_old).max())
    np.testing.assert_allclose(g, g_old, rtol=0, atol=1e-12 * np.abs(g_old).max())
    # the channel is no longer on the plates' plane of symmetry: a single plate now pushes vertically as well
    assert np.abs(g[:, 0, 2]).max() > 1e-3 * np.abs(g[:, 0, :2]).max()
    p_mid, g_mid = old.evaluate(points[:1], order)
    assert np.abs(g_mid[:, 0, 2]).max() < 1e-9 * np.abs(g_mid[:, 0, :2]).max()


def test_low_chip_fnm_matches_the_area_rayleigh_integral():
    plates = WaterSquares(low_chip()["pzt"], 10e6)
    points = channel_points()
    p, g = plates.evaluate(points, plates.quadrature_order(10e6))
    pr, gr = plates.rayleigh_reference(points, 768)
    assert np.abs(p - pr).max() <= 1e-9 * np.abs(pr).max()
    assert np.abs(g - gr).max() <= 1e-9 * np.abs(gr).max()


def six_mm_chip():
    return read(ROOT / SIX_MM_CHIP)["geometry"]


def test_6mm_chip_has_the_same_channel_1p3_mm_above_the_bottom_face_and_plates_level_with_it():
    old, new = chip(), six_mm_chip()
    for key in ("branch_point_m", "reference_point_m", "segments"):
        assert new["t_channel"][key] == old["t_channel"][key]
    assert new["block_dimensions_m"] == [0.0145, 0.0083, 0.006]  # user 2026-11-26: the block is 6 mm high
    bottom_face_z = new["center_m"][2] - new["block_dimensions_m"][2] / 2
    top_face_z = bottom_face_z + new["block_dimensions_m"][2]
    assert -HALF_DEPTH_M - bottom_face_z == pytest.approx(1.3e-3, abs=1e-12)  # user 2026-11-26
    for a, b in zip(old["pzt"], new["pzt"]):  # the same plates, lower edge on the bottom face, upper edge above the block
        lower_edge_z = b["center_local_m"][2] - b["side_m"][0] / 2
        assert lower_edge_z == pytest.approx(bottom_face_z, abs=1e-12)
        assert lower_edge_z + b["side_m"][0] - top_face_z == pytest.approx(new["pzt_above_top_face_m"], abs=1e-12)
        np.testing.assert_allclose(np.subtract(b["center_local_m"], a["center_local_m"]), [0, 0, SIX_MM_PLATE_RISE_M], atol=1e-15)
        assert {k: v for k, v in a.items() if k != "center_local_m"} == {k: v for k, v in b.items() if k != "center_local_m"}
    c = pretrain_context(ROOT, 2.5e6, SIX_MM_CHIP)
    assert isinstance(c.cavity, YChannelCavity) and isinstance(c.discs, WaterSquares)
    for got, expected in zip(c.cavity.lumen.trunk_walls(), YChannel.from_config(old).trunk_walls()):
        np.testing.assert_array_equal(got, expected)


def test_6mm_chip_field_is_the_first_chips_field_2p125_mm_below_its_channel():
    points = channel_points()
    new, old = WaterSquares(six_mm_chip()["pzt"], 2.75e6), WaterSquares(chip()["pzt"], 2.75e6)
    order = new.quadrature_order(2.75e6)
    p, g = new.evaluate(points, order)
    p_old, g_old = old.evaluate(points - np.array([0.0, 0.0, SIX_MM_PLATE_RISE_M]), order)
    np.testing.assert_allclose(p, p_old, rtol=0, atol=1e-12 * np.abs(p_old).max())
    np.testing.assert_allclose(g, g_old, rtol=0, atol=1e-12 * np.abs(g_old).max())


def wide_chip():
    return read(ROOT / WIDE_CHIP)["geometry"]


def test_16x11x6_chip_has_the_same_channel_1_mm_above_the_bottom_face_and_plates_on_its_side_faces():
    old, new = chip(), wide_chip()
    for key in ("branch_point_m", "reference_point_m", "segments"):
        assert new["t_channel"][key] == old["t_channel"][key]
    length, width, height = new["block_dimensions_m"]
    assert (length, width, height) == (0.016, 0.011, 0.006)  # user 2026-11-27
    bottom_face_z = new["center_m"][2] - height / 2
    assert -HALF_DEPTH_M - bottom_face_z == pytest.approx(1e-3, abs=1e-12)  # user 2026-11-27
    # plate id -> (axis of its normal, coordinate of the side face it sits on)
    side_faces = {"side_y_minus": (1, -width / 2), "side_y_plus": (1, width / 2),
                  "end_x_minus": (0, -length / 2), "end_x_plus": (0, length / 2)}
    for a, b in zip(old["pzt"], new["pzt"]):  # the same plates, centred on the side faces, lower edge on the bottom face
        axis, face = side_faces[b["id"]]
        assert b["center_local_m"][axis] == pytest.approx(face, abs=1e-15) and b["center_local_m"][1 - axis] == 0
        lower_edge_z = b["center_local_m"][2] - b["side_m"][0] / 2
        assert lower_edge_z == pytest.approx(bottom_face_z, abs=1e-12)
        assert lower_edge_z + b["side_m"][0] - (bottom_face_z + height) == pytest.approx(new["pzt_above_top_face_m"], abs=1e-12)
        assert {k: v for k, v in a.items() if k != "center_local_m"} == {k: v for k, v in b.items() if k != "center_local_m"}
    c = pretrain_context(ROOT, 2.5e6, WIDE_CHIP)
    assert isinstance(c.cavity, YChannelCavity) and isinstance(c.discs, WaterSquares)
    for got, expected in zip(c.cavity.lumen.trunk_walls(), YChannel.from_config(old).trunk_walls()):
        np.testing.assert_array_equal(got, expected)


def test_16x11x6_chip_plates_radiate_as_the_first_chips_plates_moved_to_the_new_side_faces():
    points = channel_points()
    old, new = chip(), wide_chip()
    order = WaterSquares(new["pzt"], 2.75e6).quadrature_order(2.75e6)
    for a, b in zip(old["pzt"], new["pzt"]):
        moved_by = np.subtract(b["center_local_m"], a["center_local_m"])  # outwards to the new face and 2.425 mm up
        p, g = WaterSquares([b], 2.75e6).evaluate(points, order)
        p_old, g_old = WaterSquares([a], 2.75e6).evaluate(points - moved_by, order)
        np.testing.assert_allclose(p, p_old, rtol=0, atol=1e-12 * np.abs(p_old).max())
        np.testing.assert_allclose(g, g_old, rtol=0, atol=1e-12 * np.abs(g_old).max())
