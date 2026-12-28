"""排练里被“漩涡数超过线就报错停下”拦停的决策，离线复算是哪一样把漩涡数推过线的（README 第 67 节）。不跑仿真、不跑模型，
不改任何设置：照 worldmodel/vessel/force_account.py 的 pit_table 的同一套调用（planner/pits.py 的 solve、measured）在新阵列上把
长条的坑解出来，在对准平面（模型的声场公式层看的那个平面，闭环的检查就在这个平面上团心处量）上量漩涡数。
长条的坑按比例缩小不改漩涡数，所以一对的和三对的长条坑都用“能做到的最大陡度”的那个解来量。

用法（在本工程根目录，仿真器的环境）：
    python -B data/20261228_run_scripts/integral_hold/swirl_scan.py CONFIG_JSON SITE_JSON EXAM_DIR REHEARSAL_DIR OUT_JSON
    CONFIG_JSON   = configs/vessel_rig.json（新阵列的圆片清单，求解的设置 traps.solve）
    SITE_JSON     = 这台电脑的 site 文件
    EXAM_DIR      = data/20261228_small_tests/array_solved（第 65 节平放的考试：新阵列 + 按需要求解，没有被拦停过）
    REHEARSAL_DIR = data/20261228_integral_hold/integral/rehearsal（这一轮的排练）

OUT_JSON：
    stopped     排练里每个被拦停的决策（没有 RESULT.json、OFFER.json 里记了 swirl 的任务）一项：task、step、centre_um（团心：横跨、沿通道、
                高度）、long_axis_deg，和 rows——长条坑的 8 个候选（0–3 一对的，过团心；5–8 三对的，可以偏开团心）各一行：candidate、
                zero_line_deg、bottom_from_centre_um（坑底离团心多远）、recorded（闭环当时记下的漩涡数的绝对值）、again（这里重算的；
                和 recorded 对得上才说明复算的是同一个坑）、at_map_height（团的高度换成 map 用的那个高度）、nearest_45_deg（零线换成
                最近的 45° 的整数倍——第 65 节定轮数时查的就是这几个方向）、by_rounds（求解迭代的轮数取 ROUNDS 里各个数时的漩涡数）、
                largest_slope_by_rounds（各个轮数下能做到的最大陡度）。
    map         零线方向（zero_line_deg：0°–175°，每 5°）× 坑底的位置（places_across_along_um；高度 height_um = 第 65 节用的团心高度）×
                轮数（MAP_ROUNDS）：below = 坑底正下方的漩涡数，ring = 离坑底 RING_UM 的一圈（8 个方向）上最大的漩涡数（三对的长条坑
                偏开团心时团心就在这一圈上），largest_slope = 能做到的最大陡度。各是 位置 × 方向 的一张表。line = 闭环的检查线。
    directions  两遍闭环里每次决策时长条坑的零线离最近的 45° 整数倍多少度（四个方向的候选彼此差 45°，所以都是同一个数）：
                exam = EXAM_DIR 的各次决策，rehearsal = 排练里记下的各次决策，rehearsal_stopped = 排练里被拦停的那几次。
"""
import json
import sys
from pathlib import Path

import numpy as np

from worldmodel.datagen import chip, helmet
from worldmodel.planner import closed_loop, pits
from worldmodel.vessel import force_account

HERE = Path(force_account.__file__).resolve().parents[2]
ROUNDS = (0, 10, 20, 50, 100)                                         # 被拦停的决策上试的轮数
MAP_ROUNDS = (50, 20)                                                 # 方向 × 位置的表上试的轮数：定下来的 50，和 20
RING_UM = 40.0                                                        # 同第 65 节的 traps.rounds_scan.ring_um，也是三对的长条坑最多偏开团心多远
PLACES = [(0, 0), (0, 100), (0, 200), (0, -200), (0, 300), (-34, 10), (34, 10), (-17, 210)]   # 坑底的位置（横跨、沿通道，微米）
LONG_PITS = (0, 1, 2, 3, 5, 6, 7, 8)


def off_45(long_axis_deg):
    """长条坑的零线（团的长轴 + 45° 的整数倍）离最近的 45° 整数倍多少度（0–22.5）。"""
    return float(abs((long_axis_deg + 22.5) % 45.0 - 22.5))


def decisions(loop_dir):
    """一遍闭环里每次决策时的 off_45：读各条任务的 HISTORY.json 和 SAMPLES.npz（相机看到的朝向，同 closed_loop.exact_of 的算法）。"""
    made = []
    for history in sorted(Path(loop_dir).rglob("HISTORY.json")):
        with np.load(history.parent / "SAMPLES.npz") as rows:
            for entry in json.loads(history.read_text()):
                last = np.flatnonzero((rows["step"] == entry["step"] - 1) & (rows["clump"] == 0))
                if len(last):
                    made.append(off_45(90.0 - float(rows["after"][last[0], 0, 5])))
    return made


def main(config_json, site_json, exam_dir, rehearsal_dir, out_json):
    cfg, site = json.loads(Path(config_json).read_text()), json.loads(Path(site_json).read_text())
    traps, account = cfg["traps"], cfg["account"]
    record, _, _, _, _, cluster_m = force_account.frozen_cluster(cfg, account["starts"][0])
    run_cfg = force_account.with_setting(cfg, record["config"], "solved")
    stem = chip.walled_stem(chip.load_cavity(Path(site["simulator_root"]), run_cfg["chip"]["apparatus"]))
    loop, fork = (json.loads((HERE / account[key]).read_text()) for key in ("closed_loop_json", "fork_json"))
    tone_Hz, single = fork["hold"]["tone_Hz"], run_cfg["helmet"]["single_disc_pressure_at_aim_Pa"]
    discs = helmet.load_discs(HERE / cfg["helmet"]["file"])
    at_aim, in_stem = closed_loop.unit_sounds(discs, stem, run_cfg, site)(tone_Hz)
    around = [1e-6 * RING_UM * np.array([np.cos(turn), np.sin(turn), 0.0]) for turn in np.arange(8) * np.pi / 4]

    def solved(bottom_m, zero_line_rad, rounds):
        """这个长条的坑的解（最大陡度）；rounds = 求解迭代的轮数。"""
        return pits.solve(discs, tone_Hz, dict(bottom_m=np.asarray(bottom_m, float), round=False, zero_line_rad=float(zero_line_rad), slope=np.inf),
                          at_aim, in_stem, run_cfg["helmet"], dict(traps["solve"], rounds=rounds))

    def swirl(made, point_m):
        """这个解在对准平面上 point_m 的正下方的漩涡数（绝对值）。"""
        return pits.measured(discs, tone_Hz, made["strength"] * single / at_aim, made["timing_rad"], np.asarray(point_m, float) * [1.0, 1.0, 0.0], single)["swirl"]

    # 被拦停的决策：复算，再分别换高度、零线方向、轮数
    stopped, stopped_off = [], []
    for task_dir in sorted((Path(rehearsal_dir) / "tasks").iterdir()):
        offer = json.loads((task_dir / "OFFER.json").read_text())
        if (task_dir / "RESULT.json").is_file() or "swirl" not in offer:
            continue
        centre, rows = np.array(offer["centre_m"]), []
        for number, trap, recorded in zip(offer["numbers"], offer["offers"], offer["swirl"]):
            if number not in LONG_PITS:
                continue
            line = trap["zero_line_rad"]
            shift = 1e-6 * trap["aim_offset_um"] * np.array([np.cos(trap["aim_direction_rad"]), np.sin(trap["aim_direction_rad"]), 0.0])
            by_rounds = {rounds: solved(centre + shift, line, rounds) for rounds in ROUNDS}
            flat = np.array([centre[0], centre[1], cluster_m[2]])
            rows.append(dict(candidate=number, zero_line_deg=float(np.degrees(line) % 180.0), bottom_from_centre_um=trap["aim_offset_um"],
                             recorded=abs(recorded[0]), again=swirl(by_rounds[traps["solve"]["rounds"]], centre),
                             at_map_height=swirl(solved(flat + shift, line, traps["solve"]["rounds"]), flat),
                             nearest_45_deg=swirl(solved(centre + shift, np.radians(45.0 * np.round(np.degrees(line) / 45.0)), traps["solve"]["rounds"]), centre),
                             by_rounds={str(rounds): swirl(made, centre) for rounds, made in by_rounds.items()},
                             largest_slope_by_rounds={str(rounds): made["largest_slope"] for rounds, made in by_rounds.items()}))
            print(task_dir.name, number, f"zero line {rows[-1]['zero_line_deg']:.1f} deg, recorded {rows[-1]['recorded']:.4f}, again {rows[-1]['again']:.4f}, "
                  f"nearest 45 deg {rows[-1]['nearest_45_deg']:.4f}, by rounds", {key: round(value, 4) for key, value in rows[-1]["by_rounds"].items()}, flush=True)
        long_axis_deg = float(np.degrees(offer["exact"]["long_axis_rad"]))
        stopped_off.append(off_45(long_axis_deg))
        stopped.append(dict(task=task_dir.name, step=offer["step"], centre_um=(1e6 * centre).tolist(), long_axis_deg=long_axis_deg, rows=rows))

    # 零线方向 × 位置 × 轮数
    angles = np.arange(0.0, 180.0, 5.0)
    table = dict(zero_line_deg=angles.tolist(), places_across_along_um=PLACES, height_um=1e6 * float(cluster_m[2]), ring_um=RING_UM,
                 line=loop["candidates"]["swirl_max"], by_rounds={})
    for rounds in MAP_ROUNDS:
        below, ring, slope = (np.zeros((len(PLACES), len(angles))) for _ in range(3))
        for p, (across, along) in enumerate(PLACES):
            bottom = np.array([1e-6 * across, 1e-6 * along, cluster_m[2]])
            for a, angle in enumerate(angles):
                made = solved(bottom, np.radians(angle), rounds)
                below[p, a], ring[p, a], slope[p, a] = swirl(made, bottom), max(swirl(made, bottom + way) for way in around), made["largest_slope"]
            print("rounds", rounds, "place", PLACES[p], f"below: largest {below[p].max():.4f}, over the line {int((below[p] > table['line']).sum())} of {len(angles)}; "
                  f"ring: largest {ring[p].max():.4f}, over the line {int((ring[p] > table['line']).sum())}; slope {slope[p].min():.3f}-{slope[p].max():.3f}", flush=True)
        table["by_rounds"][str(rounds)] = dict(below=below.tolist(), ring=ring.tolist(), largest_slope=slope.tolist())

    Path(out_json).write_text(json.dumps(dict(
        what="排练里被漩涡数检查拦停的决策的离线复算（README 第 67 节）：stopped = 复算和换高度、零线方向、轮数；map = 零线方向 × 位置 × 轮数的"
             "漩涡数和最大陡度；directions = 两遍闭环里各次决策时零线离最近的 45° 整数倍多少度。",
        solve=traps["solve"], stopped=stopped, map=table,
        directions=dict(exam=decisions(exam_dir), rehearsal=decisions(rehearsal_dir), rehearsal_stopped=stopped_off)), indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
