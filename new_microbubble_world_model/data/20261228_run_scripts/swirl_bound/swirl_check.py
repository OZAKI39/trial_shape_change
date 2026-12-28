"""长条坑“漩涡数的要求”的离线核对（README 第 68 节；用户 2026-12-28 “对第 67 节的答复，和下一步”第三部分）。不跑仿真、不跑模型。
照第 67.6 节的同一套扫描（data/20261228_run_scripts/integral_hold/swirl_scan.py：新阵列，长条的坑解到“能做到的最大陡度”，在对准平面——
闭环量漩涡数的那个平面——上量漩涡数），每个坑解两遍：now = 现在的求解（configs/vessel_rig.json 的 traps.solve），with = 另带
swirl_max（traps.swirl_max.new_array；planner/pits.py 开头“漩涡数的要求”）。过关线在配置的 swirl_tests.offline。

用法（在本工程根目录，仿真器的环境）：
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    python -B data/20261228_run_scripts/swirl_bound/swirl_check.py CONFIG_JSON SITE_JSON REHEARSAL_DIR BEFORE_JSON OUT_JSON WORKERS
    （线性代数库各用一个线程，同闭环里解坑时的设置——closed_loop.run 给子进程设的；不设时几个进程的线程互相抢，慢几倍）
    CONFIG_JSON   = configs/vessel_rig.json
    SITE_JSON     = 这台电脑的 site 文件
    REHEARSAL_DIR = data/20261228_integral_hold/integral/rehearsal（第 67 节的排练：被拦停的三次决策在里面）
    BEFORE_JSON   = data/20261228_integral_hold/SWIRL_SCAN.json（第 67.6 节的扫描：now 的数应当和它的 50 轮逐位相同）
    WORKERS       = 同时用几个进程解（各个坑互不相干）

OUT_JSON：
    lines         过关线和读数：swirl_largest（288 个坑的坑底正对处、40 微米一圈，和 24 个候选的团心处，带 swirl_max 时最大的漩涡数）、
                  slope_loss_largest（能做到的最大陡度比 now 降得最多的那个坑降了几成）、各自过没过、passed（两条都过）。
    map           零线方向（zero_line_deg：0°–175°，每 5°）× 坑底的位置（places_across_along_um；高度 height_um = 第 65 节用的团心高度）。
                  now、with 各有（位置 × 方向 的表）：below = 坑底正对处的漩涡数，ring = 离它 40 微米的一圈（8 个方向）上最大的，
                  ring_20 = 20 微米的一圈上最大的，disc = 40 微米以内间隔 disc_step_um 的各点上最大的（要求只加在 below、ring_20、ring 的
                  17 个点上，disc 的点大多不在其中），largest_slope = 能做到的最大陡度，seconds = 解这一个坑用了几秒；with 另有
                  along_line（17 个点上沿零线的斜率 ÷ 陡度里最大的那个，不超过 swirl_max 才算做到了要求）、unchanged（不管那 17 行时
                  已经在限内，解和 now 逐位相同）。same_as_before = now 的 below、ring、largest_slope 和 BEFORE_JSON 的 50 轮比：identical
                  逐位相同的个数、largest_difference 差得最多的那个差多少（BEFORE_JSON 是线性代数库用多个线程时算的，末位可以不同）。
    stopped       排练里被拦停的三次决策上长条坑的 24 个候选，各一行：task、step、candidate、zero_line_deg、bottom_from_centre_um、
                  recorded（闭环当时记下的漩涡数的绝对值）、asked_slope（这个候选要的陡度：一对的 1.80、三对的 4.30），now、with 各有
                  swirl（团心处，就是闭环检查量的地方）、largest_slope、made_slope（做到的陡度 = 要的和能做到的里小的那个）；with 另有 along_line。
    user_setting  照用户试算的设置在本程序里重算（上限只管坑底周围那一圈、不放竖通道点网；坑底在对准点正上方 bottom_above_aim_um；
                  漩涡数取 disc）：by_rounds[轮数] 的 now、with 各有 36 个方向的 largest_slope 和 swirl；at_aim = 坑底在对准点上、定下来的
                  轮数时 at_aim_zero_line_deg 各方向的最大陡度。single_Pa、cap_Pa、sound_speed_m_s = 本程序用的单片声压、上限、声速。
"""
import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from worldmodel.datagen import chip, helmet
from worldmodel.planner import closed_loop, pits
from worldmodel.vessel import force_account

HERE = Path(force_account.__file__).resolve().parents[2]
RING_UM = 40.0                                                        # 同第 67.6 节：三对的长条坑最多偏开团心这么远
PLACES = [(0, 0), (0, 100), (0, 200), (0, -200), (0, 300), (-34, 10), (34, 10), (-17, 210)]   # 坑底的位置（横跨、沿通道，微米）；同第 67.6 节
LONG_PITS = (0, 1, 2, 3, 5, 6, 7, 8)
SHARED = {}                                                           # 各个进程里都有的一份：圆片清单、音调、单位声音、两份求解的设置


def ready(shared):
    """每个进程开始时把共用的东西放好。"""
    SHARED.update(shared)


def circle(radius_um):
    """对准平面上以原点为中心、这个半径的一圈 8 个点（米）。"""
    turn = np.arange(8) * np.pi / 4
    return 1e-6 * radius_um * np.column_stack([np.cos(turn), np.sin(turn), np.zeros(8)])


def disc(step_um):
    """对准平面上离原点不超过 RING_UM、间隔 step_um 的方格点（米）。"""
    line = np.arange(-RING_UM, RING_UM + step_um / 2, step_um)
    x, y = (values.ravel() for values in np.meshgrid(line, line, indexing="ij"))
    near = np.hypot(x, y) <= RING_UM + 1e-6
    return 1e-6 * np.column_stack([x[near], y[near], np.zeros(near.sum())])


def solved(bottom_m, zero_line_rad, solve_cfg, stem_grid=True):
    """这个长条的坑的解（最大陡度），另记用了几秒。stem_grid = False：上限只管坑底周围那一圈（用户试算的做法）。"""
    begin = time.perf_counter()
    made = pits.solve(SHARED["discs"], SHARED["tone_Hz"], dict(bottom_m=np.asarray(bottom_m, float), round=False, zero_line_rad=float(zero_line_rad),
                                                               slope=np.inf),
                      SHARED["at_aim"], SHARED["in_stem"] if stem_grid else None, SHARED["helmet"], solve_cfg)
    return dict(made, seconds=time.perf_counter() - begin)


def swirl(made, point_m):
    """这个解在对准平面上 point_m 正对处的漩涡数（绝对值）。"""
    single = SHARED["helmet"]["single_disc_pressure_at_aim_Pa"]
    return pits.measured(SHARED["discs"], SHARED["tone_Hz"], made["strength"] * single / SHARED["at_aim"], made["timing_rad"],
                         np.asarray(point_m, float) * [1.0, 1.0, 0.0], single)["swirl"]


def read(made, bottom_m):
    """一个解的各个读数（见本文件开头的 map）。"""
    largest = lambda points: max(swirl(made, bottom_m + way) for way in points)
    return dict(below=swirl(made, bottom_m), ring=largest(circle(RING_UM)), ring_20=largest(circle(RING_UM / 2)),
                disc=largest(disc(SHARED["disc_step_um"])), largest_slope=made["largest_slope"], seconds=made["seconds"])


def both(bottom_m, zero_line_rad, stem_grid=True, rounds=None):
    """一个坑解两遍（now、with），各自的读数；rounds：换一个轮数（不给 = 定下来的）。"""
    change = {} if rounds is None else dict(rounds=rounds)
    now, bounded = (solved(bottom_m, zero_line_rad, dict(cfg, **change), stem_grid) for cfg in (SHARED["solve_now"], SHARED["solve_with"]))
    return dict(now=read(now, bottom_m),
                **{"with": dict(read(bounded, bottom_m), along_line=bounded["along_line"],
                                unchanged=bool(np.array_equal(now["strength"], bounded["strength"]) and np.array_equal(now["timing_rad"], bounded["timing_rad"])))})


def map_pit(job):
    """map 的一个坑：job = (第几个位置, 第几个方向, 坑底, 零线的角度)。"""
    place, direction, bottom_m, zero_line_rad = job
    return place, direction, both(np.array(bottom_m), zero_line_rad)


def stopped_candidate(job):
    """被拦停的决策上的一个候选：job = (团心, 这个候选的声阱, 记录里的几项)。"""
    centre_m, trap, row = job
    centre_m = np.array(centre_m)
    bottom_m = centre_m + 1e-6 * trap["aim_offset_um"] * np.array([np.cos(trap["aim_direction_rad"]), np.sin(trap["aim_direction_rad"]), 0.0])
    asked = SHARED["solve_now"]["slopes"]["line"][trap["trap_fan"]] * trap.get("level", 1.0)
    for name, solve_cfg in (("now", SHARED["solve_now"]), ("with", SHARED["solve_with"])):
        made = solved(bottom_m, trap["zero_line_rad"], solve_cfg)
        row[name] = dict(swirl=swirl(made, centre_m), largest_slope=made["largest_slope"], made_slope=min(asked, made["largest_slope"]))
        if "along_line" in made:
            row[name]["along_line"] = made["along_line"]
    return dict(row, asked_slope=asked)


def user_pit(job):
    """用户试算的设置下的一个坑：job = (轮数, 第几个方向, 坑底, 零线的角度)。"""
    rounds, direction, bottom_m, zero_line_rad = job
    return rounds, direction, both(np.array(bottom_m), zero_line_rad, stem_grid=False, rounds=rounds)


def main(config_json, site_json, rehearsal_dir, before_json, out_json, workers):
    cfg, site = json.loads(Path(config_json).read_text()), json.loads(Path(site_json).read_text())
    traps, account, lines = cfg["traps"], cfg["account"], cfg["swirl_tests"]["offline"]
    record, _, _, _, _, cluster_m = force_account.frozen_cluster(cfg, account["starts"][0])
    run_cfg = force_account.with_setting(cfg, record["config"], "solved")
    stem = chip.walled_stem(chip.load_cavity(Path(site["simulator_root"]), run_cfg["chip"]["apparatus"]))
    tone_Hz = json.loads((HERE / account["fork_json"]).read_text())["hold"]["tone_Hz"]
    discs = helmet.load_discs(HERE / cfg["helmet"]["file"])
    at_aim, in_stem = closed_loop.unit_sounds(discs, stem, run_cfg, site)(tone_Hz)
    shared = dict(discs=discs, tone_Hz=tone_Hz, at_aim=at_aim, in_stem=in_stem, helmet=run_cfg["helmet"], disc_step_um=lines["disc_step_um"],
                  solve_now=traps["solve"], solve_with=dict(traps["solve"], swirl_max=traps["swirl_max"]["new_array"]))
    angles = np.arange(0.0, 180.0, 5.0)

    map_jobs = [(p, a, [1e-6 * across, 1e-6 * along, float(cluster_m[2])], float(np.radians(angle)))
                for p, (across, along) in enumerate(PLACES) for a, angle in enumerate(angles)]
    stopped_jobs = []
    for task_dir in sorted((Path(rehearsal_dir) / "tasks").iterdir()):
        offer = json.loads((task_dir / "OFFER.json").read_text())
        if (task_dir / "RESULT.json").is_file() or "swirl" not in offer:
            continue
        for number, trap, recorded in zip(offer["numbers"], offer["offers"], offer["swirl"]):
            if number in LONG_PITS:
                stopped_jobs.append((offer["centre_m"], trap, dict(task=task_dir.name, step=offer["step"], candidate=number,
                                                                   zero_line_deg=float(np.degrees(trap["zero_line_rad"]) % 180.0),
                                                                   bottom_from_centre_um=trap["aim_offset_um"], recorded=abs(recorded[0]))))
    tried = lines["user_setting"]
    above = [0.0, 0.0, 1e-6 * tried["bottom_above_aim_um"]]
    user_jobs = [(rounds, a, above, float(np.radians(angle))) for rounds in tried["rounds"] for a, angle in enumerate(angles)]
    at_aim_jobs = [(traps["solve"]["rounds"], k, [0.0, 0.0, 0.0], float(np.radians(angle))) for k, angle in enumerate(tried["at_aim_zero_line_deg"])]

    # 另起干净的进程（spawn）：这个进程已经在显卡上算过单位声音，子进程只在处理器上解坑
    with ProcessPoolExecutor(int(workers), mp_context=multiprocessing.get_context("spawn"), initializer=ready, initargs=(shared,)) as pool:
        stopped = list(pool.map(stopped_candidate, stopped_jobs))
        print("stopped decisions:", len(stopped), "candidates", flush=True)
        user = list(pool.map(user_pit, user_jobs))
        aimed = list(pool.map(user_pit, at_aim_jobs))
        print("user setting:", len(user) + len(aimed), "pits", flush=True)
        mapped = list(pool.map(map_pit, map_jobs))
        print("map:", len(mapped), "pits", flush=True)

    def tables(found, count, key):
        """found = [(第几行, 第几个方向, both 的结果)]：now、with 各自每个读数的一张表（行 × 方向）。"""
        made = {}
        for name in ("now", "with"):
            made[name] = {reading: np.zeros((count, len(angles)), dtype=type(found[0][2][name][reading])) for reading in found[0][2][name]}
            for row, direction, one in found:
                for reading, value in one[name].items():
                    made[name][reading][key(row), direction] = value
            made[name] = {reading: values.tolist() for reading, values in made[name].items()}
        return made

    table = dict(zero_line_deg=angles.tolist(), places_across_along_um=PLACES, height_um=1e6 * float(cluster_m[2]), ring_um=RING_UM,
                 **tables(mapped, len(PLACES), lambda row: row))
    before = json.loads(Path(before_json).read_text())["map"]["by_rounds"][str(traps["solve"]["rounds"])]
    table["same_as_before"] = {name: dict(identical=int((np.array(table["now"][name]) == np.array(before[name])).sum()), of=len(map_jobs),
                                          largest_difference=float(np.abs(np.array(table["now"][name]) - np.array(before[name])).max()))
                               for name in ("below", "ring", "largest_slope")}

    by_rounds = {}
    for rounds in tried["rounds"]:
        one = tables([item for item in user if item[0] == rounds], 1, lambda row: 0)
        by_rounds[str(rounds)] = {name: dict(largest_slope=one[name]["largest_slope"][0], swirl=one[name]["disc"][0],
                                             **({"along_line": one[name]["along_line"][0]} if name == "with" else {})) for name in ("now", "with")}
    source = helmet.sound_source(discs, tone_Hz, "cpu", None)
    user_setting = dict(bottom_above_aim_um=tried["bottom_above_aim_um"], zero_line_deg=angles.tolist(), by_rounds=by_rounds,
                        at_aim=dict(zero_line_deg=tried["at_aim_zero_line_deg"], largest_slope=[one[2]["now"]["largest_slope"] for one in aimed]),
                        single_Pa=run_cfg["helmet"]["single_disc_pressure_at_aim_Pa"], cap_Pa=run_cfg["helmet"]["largest_pressure_in_stem_Pa"],
                        sound_speed_m_s=float(2 * np.pi * tone_Hz / source.k), tone_Hz=tone_Hz, discs=len(discs))

    with_map = table["with"]
    swirl_largest = max(np.max(with_map["below"]), np.max(with_map["ring"]), max(row["with"]["swirl"] for row in stopped))
    loss = [1 - np.array(with_map["largest_slope"]) / np.array(table["now"]["largest_slope"])]
    loss.append(np.array([1 - row["with"]["largest_slope"] / row["now"]["largest_slope"] for row in stopped]))
    slope_loss_largest = float(max(part.max() for part in loss))
    read_lines = dict(swirl_max=lines["swirl_max"], swirl_largest=float(swirl_largest), swirl_passed=bool(swirl_largest <= lines["swirl_max"]),
                      slope_loss_max=lines["slope_loss_max"], slope_loss_largest=slope_loss_largest,
                      slope_passed=bool(slope_loss_largest <= lines["slope_loss_max"]))
    read_lines["passed"] = read_lines["swirl_passed"] and read_lines["slope_passed"]
    print("lines:", read_lines, "same as before:", table["same_as_before"], flush=True)
    Path(out_json).write_text(json.dumps(dict(
        what="长条坑“漩涡数的要求”的离线核对（README 第 68 节）：lines = 过关线和读数；map = 零线方向 × 位置的 288 个坑，现在的求解（now）和带 "
             "swirl_max 的（with）；stopped = 排练里被拦停的三次决策上长条坑的 24 个候选；user_setting = 照用户试算的设置重算。",
        solve_now=shared["solve_now"], solve_with=shared["solve_with"], lines=read_lines, map=table, stopped=stopped, user_setting=user_setting),
        indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
