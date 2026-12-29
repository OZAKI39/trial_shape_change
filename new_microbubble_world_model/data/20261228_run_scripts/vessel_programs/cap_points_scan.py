"""声压上限的点换到“helmet 的对准点周围的一个球”以后，长条坑的离线扫描（README 第 69 节；用户 2026-12-28 的答复第一部分第 3 条）。
不跑仿真、不跑模型。做法同第 68.3 节的扫描（data/20261228_run_scripts/swirl_bound/swirl_check.py）：新阵列，长条的坑解到“能做到的
最大陡度”，在对准平面（闭环量漩涡数的那个平面）上量漩涡数；每个坑解两遍：now = 不带 swirl_max，with = 带 swirl_max
（configs/vessel_rig.json 的 traps.swirl_max.new_array）。两条线照旧（配置的 swirl_tests.offline：漩涡数不超过 swirl_max 的线、
陡度最多降 slope_loss_max）。

查上限的点有三种取法（datagen/helmet.py 的 cap_points；三种都另有坑底周围 400 微米的水平圆面，planner/pits.py 的 cap_points）：
    stem                现在的：薄片芯片的竖通道点网（在芯片的坐标里）
    sphere              helmet 的对准点周围半径 cap_sphere_radius_m 的一个球（默认先用这一种）
    lower_half_sphere   只取这个球在对准平面以下的一半（管顶以上是块体，没有泡）
坑底的位置有两套：
    chip      第 68.3 节的 8 处（helmet 不动：坑底比对准平面高出团心的高度、离对准点 0–300 微米），和第 68.3 节的数直接并排
    follows   helmet 跟着团走时的情形：坑底在对准平面上——对准点 1 处，和离它 FOLLOW_UM（40 微米 = 闭环里坑最多偏开团心这么远）的
              一圈 8 处；这时团心就在对准点上
每一套位置 × 36 个零线方向（0°–175°，每 5°）× 三种取法，各解 now、with 两遍。

用法（在本工程根目录，仿真器的环境；线性代数库各用一个线程，同 swirl_check.py）：
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    python -B data/20261228_run_scripts/vessel_programs/cap_points_scan.py CONFIG_JSON SITE_JSON BEFORE_JSON OUT_JSON WORKERS
    CONFIG_JSON = configs/vessel_rig.json；SITE_JSON = 这台电脑的 site 文件；
    BEFORE_JSON = data/20261228_swirl_bound/SWIRL_CHECK.json（第 68.3 节的扫描：chip 这一套、stem 这种取法应当和它相同）

OUT_JSON：
    cap_points     每种取法查上限的点有几个（不算坑底周围的水平圆面）；sphere_radius_um、grid_step_um
    maps[位置的一套][取法]   now、with 各有（位置 × 方向 的表）：below = 坑底正对处的漩涡数，ring = 离它 40 微米的一圈上最大的，
                   ring_20 = 20 微米的一圈上最大的，at_aim = 对准点处的（follows 这一套里就是团心处），largest_slope = 能做到的最大陡度；
                   with 另有 along_line。places_across_along_um、height_um、zero_line_deg 是这一套的位置和方向
    lines[位置的一套][取法]  swirl_largest（with 的 below、ring 里最大的漩涡数，同第 68.3 节；follows 这一套里团心 = 对准点，它离坑底
                   0 或 40 微米，已经在 below、ring 查的点里）、slope_loss_largest（with 比 now 的最大陡度降得最多的那个坑降了几成）、
                   各自过没过、passed；另记 along_line_largest、now_swirl_largest（不带 swirl_max 时的）、at_aim_largest（对准点处的
                   漩涡数里最大的：chip 这一套里对准点离坑底最远 300 微米，团不在那里，只是读数）
    slopes[位置的一套][取法]  带 swirl_max 时能做到的最大陡度：lowest、median、highest，和 by_direction（每个方向在各个位置里最低的）
    against_stem[位置的一套][取法]  同一个坑（同一个位置、同一个方向）上这种取法的最大陡度 ÷ stem 的：lowest、median、highest，
                   和 lower_by_more_than_10_percent（低 10 % 以上的坑有几个）
    same_as_before  chip、stem 的 with 和第 68.3 节的比：identical 逐位相同的个数、largest_difference 差得最多的那个差多少
"""
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from worldmodel.datagen import chip, helmet
from worldmodel.planner import pits
from worldmodel.vessel import force_account

HERE = Path(force_account.__file__).resolve().parents[2]
RING_UM = 40.0                                                        # 同第 68.3 节：三对的长条坑最多偏开团心这么远
FOLLOW_UM = 40.0                                                      # helmet 跟着团走时坑底离对准点最远多少
CHIP_PLACES = [(0, 0), (0, 100), (0, 200), (0, -200), (0, 300), (-34, 10), (34, 10), (-17, 210)]   # 同第 68.3 节（横跨、沿通道，微米）
CAPS = ("stem", "sphere", "lower_half_sphere")
SHARED = {}                                                           # 各个进程里都有的一份：圆片清单、音调、三种取法的单位声音、两份求解的设置


def ready(shared):
    """每个进程开始时把共用的东西放好。"""
    SHARED.update(shared)


def circle(radius_um):
    """对准平面上以原点为中心、这个半径的一圈 8 个点（米）。"""
    turn = np.arange(8) * np.pi / 4
    return 1e-6 * radius_um * np.column_stack([np.cos(turn), np.sin(turn), np.zeros(8)])


def swirl(made, point_m):
    """这个解在对准平面上 point_m 正对处的漩涡数（绝对值）。"""
    single = SHARED["helmet"]["single_disc_pressure_at_aim_Pa"]
    return pits.measured(SHARED["discs"], SHARED["tone_Hz"], made["strength"] * single / SHARED["at_aim"], made["timing_rad"],
                         np.asarray(point_m, float) * [1.0, 1.0, 0.0], single)["swirl"]


def pit(job):
    """一个坑、一种取法：job = (位置的一套, 取法, 第几个位置, 第几个方向, 坑底, 零线的角度)。返回前四项和 now、with 各自的读数。"""
    group, cap, place, direction, bottom_m, zero_line_rad = job
    bottom_m = np.array(bottom_m)
    found = {}
    for name, solve_cfg in (("now", SHARED["solve_now"]), ("with", SHARED["solve_with"])):
        made = pits.solve(SHARED["discs"], SHARED["tone_Hz"], dict(bottom_m=bottom_m, round=False, zero_line_rad=zero_line_rad, slope=np.inf),
                          SHARED["at_aim"], SHARED["in_cap"][cap], SHARED["helmet"], solve_cfg)
        largest = lambda points: max(swirl(made, bottom_m + way) for way in points)
        found[name] = dict(below=swirl(made, bottom_m), ring=largest(circle(RING_UM)), ring_20=largest(circle(RING_UM / 2)),
                           at_aim=swirl(made, np.zeros(3)), largest_slope=made["largest_slope"])
        if "along_line" in made:
            found[name]["along_line"] = made["along_line"]
    return group, cap, place, direction, found


def main(config_json, site_json, before_json, out_json, workers):
    cfg, site = json.loads(Path(config_json).read_text()), json.loads(Path(site_json).read_text())
    traps, account, lines = cfg["traps"], cfg["account"], cfg["swirl_tests"]["offline"]
    record, _, _, _, _, cluster_m = force_account.frozen_cluster(cfg, account["starts"][0])
    run_cfg = force_account.with_setting(cfg, record["config"], "solved")
    stem = chip.walled_stem(chip.load_cavity(Path(site["simulator_root"]), run_cfg["chip"]["apparatus"]))
    tone_Hz = json.loads((HERE / account["fork_json"]).read_text())["hold"]["tone_Hz"]
    discs = helmet.load_discs(HERE / cfg["helmet"]["file"])
    sphere = dict(cap_sphere_radius_m=traps["solve"]["cap_radius_m"])   # 球的半径 = 水平圆面的半径（400 微米）
    helmets = {cap: dict(run_cfg["helmet"], **({} if cap == "stem" else dict(sphere, cap_points=cap))) for cap in CAPS}
    units = {cap: helmet.unit_sound(discs, tone_Hz, stem, helmets[cap], site["field"], site["device"]) for cap in CAPS}
    shared = dict(discs=discs, tone_Hz=tone_Hz, at_aim=units["stem"][0], in_cap={cap: units[cap][1] for cap in CAPS}, helmet=run_cfg["helmet"],
                  solve_now=traps["solve"], solve_with=dict(traps["solve"], swirl_max=traps["swirl_max"]["new_array"]))
    angles = np.arange(0.0, 180.0, 5.0)
    places = dict(chip=[[1e-6 * across, 1e-6 * along, float(cluster_m[2])] for across, along in CHIP_PLACES],
                  follows=[[0.0, 0.0, 0.0], *circle(FOLLOW_UM).tolist()])
    jobs = [(group, cap, p, a, bottom_m, float(np.radians(angle)))
            for group, some in places.items() for cap in CAPS for p, bottom_m in enumerate(some) for a, angle in enumerate(angles)]
    # 另起干净的进程（spawn）：这个进程已经在显卡上算过单位声音，子进程只在处理器上解坑
    with ProcessPoolExecutor(int(workers), mp_context=multiprocessing.get_context("spawn"), initializer=ready, initargs=(shared,)) as pool:
        found = list(pool.map(pit, jobs, chunksize=8))
    print("pits:", len(found), flush=True)

    maps, checks, slopes, against = {}, {}, {}, {}
    for group, some in places.items():
        maps[group], checks[group], slopes[group], against[group] = {}, {}, {}, {}
        for cap in CAPS:
            mine = [one for one in found if one[:2] == (group, cap)]
            table = {}
            for name in ("now", "with"):
                table[name] = {reading: np.zeros((len(some), len(angles))) for reading in mine[0][4][name]}
                for _, _, place, direction, one in mine:
                    for reading, value in one[name].items():
                        table[name][reading][place, direction] = value
            both = table["with"]
            swirl_largest = float(max(both["below"].max(), both["ring"].max()))
            loss = float((1.0 - both["largest_slope"] / table["now"]["largest_slope"]).max())
            checks[group][cap] = dict(swirl_largest=swirl_largest, swirl_passed=bool(swirl_largest <= lines["swirl_max"]),
                                      slope_loss_largest=loss, slope_loss_passed=bool(loss <= lines["slope_loss_max"]),
                                      passed=bool(swirl_largest <= lines["swirl_max"] and loss <= lines["slope_loss_max"]),
                                      along_line_largest=float(both["along_line"].max()),
                                      now_swirl_largest=float(max(table["now"]["below"].max(), table["now"]["ring"].max())),
                                      at_aim_largest=float(both["at_aim"].max()))
            slopes[group][cap] = dict(lowest=float(both["largest_slope"].min()), median=float(np.median(both["largest_slope"])),
                                      highest=float(both["largest_slope"].max()), by_direction=both["largest_slope"].min(axis=0).tolist())
            maps[group][cap] = {name: {reading: values.tolist() for reading, values in table[name].items()} for name in table}
        reference = np.array(maps[group]["stem"]["with"]["largest_slope"])
        for cap in CAPS[1:]:
            ratio = np.array(maps[group][cap]["with"]["largest_slope"]) / reference
            against[group][cap] = dict(lowest=float(ratio.min()), median=float(np.median(ratio)), highest=float(ratio.max()),
                                       lower_by_more_than_10_percent=int((ratio < 0.9).sum()), pits=int(ratio.size))
        maps[group].update(places_across_along_um=(1e6 * np.array(some)[:, :2]).tolist(), height_um=1e6 * float(some[0][2]), zero_line_deg=angles.tolist())

    before = json.loads(Path(before_json).read_text())["map"]["with"]
    same = {name: dict(identical=int((np.array(maps["chip"]["stem"]["with"][name]) == np.array(before[name])).sum()), of=len(CHIP_PLACES) * len(angles),
                       largest_difference=float(np.abs(np.array(maps["chip"]["stem"]["with"][name]) - np.array(before[name])).max()))
            for name in ("below", "ring", "largest_slope")}
    made = dict(what="声压上限的点换到 helmet 的对准点周围的一个球以后，长条坑的离线扫描（README 第 69 节）",
                tone_Hz=tone_Hz, discs=len(discs), ring_um=RING_UM, follow_um=FOLLOW_UM, swirl_max=traps["swirl_max"]["new_array"], rounds=traps["solve"]["rounds"],
                cap_points=dict({cap: int(units[cap][1].shape[1]) for cap in CAPS}, sphere_radius_um=1e6 * sphere["cap_sphere_radius_m"],
                                grid_step_um=1e6 * run_cfg["helmet"]["cap_grid_step_m"]),
                lines_asked=dict(swirl_max=lines["swirl_max"], slope_loss_max=lines["slope_loss_max"]),
                lines=checks, slopes=slopes, against_stem=against, same_as_before=same, maps=maps)
    Path(out_json).write_text(json.dumps(made, indent=1) + "\n")
    print(json.dumps({key: made[key] for key in ("cap_points", "lines", "against_stem", "same_as_before")}, indent=1))
    print(json.dumps({group: {cap: {key: value for key, value in one.items() if key != "by_direction"} for cap, one in some.items()}
                      for group, some in slopes.items()}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
