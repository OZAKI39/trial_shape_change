"""推力比：带推力的分叉里“推力多大、朝哪边、通道壁把团减慢几倍”怎么取，和每个起点的浮力、三对的长条坑最大能给的拉力
（2026-12-28，“这一轮换一个做法”的清单第二部分（一）、第三部分 1；README 第 70 节）。

为什么不按坡度取：坡度是某一段血管的属性；通用的量是“推力相对坑能拉住的力有多大、朝哪边”。所以大团先取推力比，再换成坡度。
小一些的团太轻（浮力 18–1 601 皮牛，坑的最大拉力 908–3 080 皮牛）：芯片竖起来推力比也只到 0.02–0.52，推力比在 0–1 里取不出来，
所以直接取 sin 坡度，推力比照实反算、记下（用户 2026-12-29 定的）。
    推力     浮力沿芯片平面的那个分量 = 浮力 × sin 坡度
    推力比   推力 ÷ 这个团在推力的方向上三对的长条坑最大能给的拉力；0 = 平放，1 = 坑刚好拉不住
    减慢倍数 通道壁把整团的运动减慢几倍 = 1 + wall_strength ×（K − 1），K 是仿真器的圆管公式给的倍数（封顶 10；130 微米的团在
             150 微米高的通道里都到了封顶，所以 wall_strength =（倍数 − 1）÷ 9）

用法（在本工程根目录，用仿真器的环境；THRUST_JSON = configs/slope_forks.json，那里写着每一项的意思）：
    python -m worldmodel.planner.thrust draw THRUST_JSON OUT_DIR
        各套起点的组合：每个组合的推力比、方向、减慢倍数（照 draw 的取法；这时还没有坡度）。写 OUT_DIR/DRAWN.json。不算仿真，几秒钟
    python -m worldmodel.planner.thrust pull THRUST_JSON SITE_JSON OUT_DIR SET [FIRST LAST]
        一套起点里第 FIRST 到 LAST − 1 个起点（不写 = 全部）：浮力、圆管公式的倍数，和各个方向上的最大拉力（pull 的算法）。
        每个起点写 OUT_DIR/pull/SET_<种子>.json 和同名的 .npz（各个距离上的力）。不推进时间，只在冻结的团上求力
    python -m worldmodel.planner.thrust combos THRUST_JSON OUT_DIR
        合起来：每个组合的坡度（取的是推力比的：sin 坡度 = 推力比 × 最大拉力 ÷ 浮力，超过 1 的取 90° 并记 capped；取的是
        sin 坡度或坡度的：推力比 = 浮力 × sin 坡度 ÷ 最大拉力）和交给分叉的改动（run_changes）。
        写 OUT_DIR/COMBOS.json（planner/fork_states.py 的 slopes 照它出分叉的清单）和 OUT_DIR/STARTS.json（每个起点一行的表）
    python -m worldmodel.planner.thrust inputs THRUST_JSON OUT_DIR COUNTS_JSON
        开跑前的输入核对：大团的各个起点一行（inputs 的说明），和 COUNTS_JSON（模型文件夹里的 COUNTS.json）记的直径逐个比。
        先要有 OUT_DIR/ARCHIVES.json（planner/fork_states.py 的 archives 在留着存档的那台机器上写的）。写 OUT_DIR/INPUT_CHECK.json

DRAWN.json、COMBOS.json：{哪一套: {种子: [组合, …]}}，每个组合：
    slot            这个起点的第几个组合（分叉的候选号 = first_number + 43 × slot + 第几种分叉）
    thrust_ratio、toward_deg、slow_factor   取到的推力比、推力的方向（芯片平面里从 +x 即“横跨往右”起逆时针，90 = 沿通道往前）、
                    减慢倍数；uniform 的组合取到的是 sin_tilt（sin 坡度），fixed 的组合（清单里指定坡度的）取到的是 tilt_deg，
                    这两种的推力比在 combos 里反算
    ratio_bin、slow_bin   落在第几档（grid 的取法才有）
    wall            减慢倍数怎么来：drawn = 取到的；own = 起点自己的 wall_strength；vessel = 这个团在血管里的减慢倍数
    COMBOS.json 另有 tilt_deg、capped、pull_pN、buoyancy_pN、wall_strength、run_changes
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from microbubble.hydrodynamics import TUBE_FACTOR_TOP, block_radii, tube_factor

from ..datagen import camera, chip, helmet, simulate
from ..vessel import force_account
from . import fork_states

HERE = Path(__file__).resolve().parents[2]
ALONG_DEG, ACROSS_DEG = 90.0, 0.0                               # 沿通道往前、横跨往右：每个起点都另算这两个方向的最大拉力


def draw(thrust_json, out_dir):
    """各套起点的组合（见本文件开头）。一套起点的 combos 写哪一种取法：

    grid     每个起点 5 个组合：推力比的 5 档各一个、减慢倍数的 5 档各一个，档内推力比均匀取、减慢倍数按对数均匀取。两样错开配：
             第 i 个起点（first_index + 它在这一套里的次序）的第 k 个组合，推力比在第 k 档，减慢倍数在第 (m × k + i) 除以 5 的余数档，
             m = i ÷ 5 取整 + 1。每 5 个起点把 25 个格子各占一次，m 换一个数是为了下 5 个起点换一种配法。方向：全部 grid 的组合
             （grid_starts × 5 个）把一圈分成同样多的扇区，打乱以后一个组合一个扇区，扇区里均匀取。
    uniform  每个起点 per_start 个组合：这一套全部的组合把 sin 坡度的 0–1、方向的一圈各分成同样多的格，打乱以后一个组合一格，
             格里均匀取（小一些的团用；为什么取 sin 坡度见本文件开头）；减慢倍数用起点自己的。kept 里点到的起点：它的头一个
             组合换成指定的（先试的那几条分叉用的，slot 也照它的）。
    fixed    每个起点都做 fixed 里列的几个：指定坡度 tilt_deg；toward_deg 不写 = 沿通道（不带 tilt_toward_deg，和以前的带坡分叉
             同一种写法）；wall 不写 = own。"""
    cfg = json.loads(Path(thrust_json).read_text())
    thrust = cfg["thrust"]
    ratios, slows, total = thrust["ratio_bins"], thrust["slow_bins"], 5 * thrust["grid_starts"]
    sectors = np.random.default_rng([thrust["seed"], 0]).permutation(total)
    made = {}
    for number, (set_name, chosen) in enumerate(cfg["sets"].items()):
        starts = fork_states.slope_starts(cfg, set_name)[1]
        rng = np.random.default_rng([thrust["seed"], 1 + number])
        mine = {}
        if chosen["combos"] == "grid":
            for order, one in enumerate(starts):
                i = chosen["first_index"] + order
                mine[one["seed"]] = []
                for k in range(len(ratios)):
                    b = ((i // 5 + 1) * k + i) % len(slows)
                    low, high = np.log(slows[b])
                    mine[one["seed"]].append(dict(
                        slot=k, ratio_bin=k, slow_bin=b, thrust_ratio=float(rng.uniform(*ratios[k])), wall="drawn",
                        slow_factor=float(np.exp(rng.uniform(low, high))), toward_deg=float((sectors[5 * i + k] + rng.uniform()) * 360 / total)))
        elif chosen["combos"] == "uniform":
            count = chosen["per_start"] * len(starts)
            cells = [np.random.default_rng([thrust["seed"], 1 + number, which]).permutation(count) for which in range(2)]
            for order, one in enumerate(starts):
                mine[one["seed"]] = [dict(slot=k, sin_tilt=float((cells[0][chosen["per_start"] * order + k] + rng.uniform()) / count),
                                          toward_deg=float((cells[1][chosen["per_start"] * order + k] + rng.uniform()) * 360 / count), wall="own")
                                     for k in range(chosen["per_start"])]
            for seed, kept in chosen.get("kept", {}).items():
                mine[int(seed)][0] = dict(kept, wall="own")
        else:
            for one in starts:
                mine[one["seed"]] = [dict(dict(wall="own"), slot=k, **fixed) for k, fixed in enumerate(chosen["fixed"])]
        made[set_name] = mine
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "DRAWN.json").write_text(json.dumps(made, indent=1) + "\n")
    for set_name, mine in made.items():
        print(set_name, len(mine), "starts,", sum(len(some) for some in mine.values()), "combinations")


def cluster(one, prefix_dir):
    """起点 one 在分叉那一步的粒子：(那条运行的记录, 起始状态的各项, 各粒子的位置（米）, 哪些粒子是主要的团的)。
    大团的起点（prefix_dir：留着存档的那一批）取存档那一刻的位置，整批粒子就是这一个团（同力的账的 frozen_cluster）。
    别的起点是普通运行里的一步：取这一步开始的那张画面，主要的团 = 相机认出来的那个（样本里排第一的团），粒子中心落在它的轮廓里
    就算它的（datagen/camera.py 的 owners，同造样本时的认法）。"""
    folder = HERE / one["run_folder"]
    record = json.loads((folder / "RUN.json").read_text())
    if prefix_dir:
        folder = HERE / prefix_dir / f"run_{one['seed']:06d}"
        positions_m = np.load(folder / "trajectory.npz")["positions_m"][-1].astype(float)
        return record, dict(np.load(folder / "start.npz")), positions_m, np.ones(len(positions_m), bool)
    sim = record["config"]["simulation"]
    frame = one["step"] * (round(record["config"]["knobs"]["step_s"] / sim["fixed_step_s"]) // sim["save_every_steps"])   # 每一步几张画面
    positions_m = np.load(folder / "trajectory.npz")["positions_m"][frame].astype(float)
    owner = camera.owners(positions_m, record["view_centre_y_m"], record["config"]["camera"],
                          camera.stored_outlines(dict(np.load(folder / "objects.npz")), frame))
    return record, dict(np.load(folder / "start.npz")), positions_m, owner == np.load(folder / "samples.npz")["before_id"][one["step"], 0]


def pull(thrust_json, site_json, out_dir, set_name, first=0, last=None):
    """一套起点里各个起点的浮力和最大拉力（力的账的办法：团冻结，团心放在 helmet 的对准点上，声阱的中心也在那里）。

    最大拉力（每个方向一个数）：把整批粒子沿这个方向从阱心挪开 thrust.pull.displacements_um 里的各个距离（推力就是把团往这边推），
    用仿真器的力函数（datagen/simulate.py 的 force_model）求主要的团的各粒子受的“声场直接给的力”（primary_force_N）之和，取它指回
    阱心的分量；三对的长条坑（thrust.pull.hold_candidates，4 个零线方向）× 各个距离里最大的那个。喇叭的设置就是分叉里用的那一种：
    起点自己的配置（配方、声压上限 helmet.largest_pressure_in_stem_Pa）、分叉的音调，由闭环和分叉共用的程序出
    （force_account.trap_knobs → closed_loop.knobs_at → designed.command）。
    方向：这个起点各个组合的 toward_deg（fixed 的组合不写时是沿通道），另加沿通道往前、横跨往右两个。
    浮力：仿真器力函数交出的浮力，主要的团的各粒子加起来的大小。
    圆管公式的倍数：主要的团当成一块（hydrodynamics.block_radii 的直径），通道的高取芯片的（K_chip，封顶）和血管的管腔直径（K_vessel）。"""
    cfg, site, out_dir = json.loads(Path(thrust_json).read_text()), json.loads(Path(site_json).read_text()), Path(out_dir)
    thrust, chosen = cfg["thrust"], cfg["sets"][set_name]
    drawn = json.loads((out_dir / "DRAWN.json").read_text())[set_name]
    lumen_m = 1e-3 * json.loads((HERE / thrust["vessel_rig_json"]).read_text())["block"]["lumen_diameter_mm"]
    low, high, step = thrust["pull"]["displacements_um"]
    displacement_um = np.arange(low, high + step / 2, step)
    (out_dir / "pull").mkdir(parents=True, exist_ok=True)
    for one in fork_states.slope_starts(cfg, set_name)[1][int(first):None if last is None else int(last)]:
        began = time.perf_counter()
        record, start, positions_m, main = cluster(one, chosen.get("data_dir") and str(Path(chosen["data_dir"]) / "prefix"))
        record_cfg, here = record["config"], np.isfinite(positions_m[:, 0])
        start, positions_m, main = simulate.remaining(start, here, positions_m[here]), positions_m[here], main[here]
        bubbles = np.bincount(start["member_group"], minlength=len(positions_m)) * main
        relative_m = positions_m - bubbles @ positions_m / bubbles.sum()
        cavity = chip.load_cavity(Path(site["simulator_root"]), record_cfg["chip"]["apparatus"])
        discs = helmet.load_discs(HERE / record_cfg["helmet"]["file"])
        traps = force_account.trap_knobs(dict(account=thrust["pull"]), force_account.with_setting(None, record_cfg, None), site, discs,
                                         chip.walled_stem(cavity), one["seed"], one["angle_deg"], np.zeros(1))
        model = simulate.force_model(site, record_cfg, discs, start, record["start"]["adhesion_force_N"], traps["tone_Hz"])
        toward_deg = sorted({ALONG_DEG, ACROSS_DEG} | {combo.get("toward_deg", ALONG_DEG) for combo in drawn[str(one["seed"])]})
        back_N = np.zeros((len(toward_deg), len(displacement_um), len(traps["candidates"])))
        for w, toward in enumerate(np.radians(toward_deg)):
            way = np.array([np.cos(toward), np.sin(toward), 0.0])
            for d, moved_um in enumerate(displacement_um):
                for t, (amplitude, timing_rad) in enumerate(zip(traps["amplitude_Pa_eq"][0], traps["timing_rad"][0])):
                    model.control(amplitude, timing_rad)
                    out = model(relative_m + 1e-6 * moved_um * way)
                    model.wait_for_singular_value_check()
                    back_N[w, d, t] = -out["primary_force_N"][main].sum(axis=0) @ way
        best = back_N.reshape(len(toward_deg), -1).argmax(axis=1)
        diameter_m = 2 * float(block_radii(positions_m[main], start["radii_m"][main], np.zeros(main.sum(), int))[0])
        k_chip = float(min(tube_factor(diameter_m / cavity.channel_height_m), TUBE_FACTOR_TOP))
        k_vessel = float(tube_factor(diameter_m / lumen_m))
        made = dict(
            seed=one["seed"], run_folder=one["run_folder"], step=one["step"], particles=int(len(positions_m)), particles_in_cluster=int(main.sum()),
            bubbles_in_cluster=int(bubbles.sum()), wall_strength=record["wall_strength"],
            buoyancy_pN=1e12 * float(np.linalg.norm(out["buoyancy_force_N"][main].sum(axis=0))), block_diameter_um=1e6 * diameter_m,
            k_chip=k_chip, k_vessel=k_vessel, slow_factor=1 + record["wall_strength"] * (k_chip - 1),
            slow_factor_in_vessel=1 + record["wall_strength"] * (k_vessel - 1), toward_deg=toward_deg,
            pull_pN=(1e12 * back_N.reshape(len(toward_deg), -1).max(axis=1)).tolist(),
            pull_at_um=displacement_um[best // len(traps["candidates"])].tolist(),
            pull_candidate=traps["candidates"][best % len(traps["candidates"])].tolist(),
            peak_Pa=traps["peak_Pa"][0].tolist(), tone_Hz=traps["tone_Hz"], seconds=time.perf_counter() - began)
        name = out_dir / "pull" / f"{set_name}_{one['seed']:06d}"
        np.savez_compressed(f"{name}.npz", toward_deg=toward_deg, displacement_um=displacement_um, candidates=traps["candidates"], back_N=back_N,
                            amplitude_Pa_eq=traps["amplitude_Pa_eq"][0], timing_rad=traps["timing_rad"][0])
        Path(f"{name}.json").write_text(json.dumps(made, indent=1) + "\n")
        print(f"{set_name} {one['seed']}: buoyancy {made['buoyancy_pN']:.0f} pN, pull along {made['pull_pN'][toward_deg.index(ALONG_DEG)]:.0f} pN, "
              f"{made['seconds']:.0f} s", flush=True)


def combos(thrust_json, out_dir):
    """每个组合的坡度和交给分叉的改动（见本文件开头）。改动（run_changes 的 simulation 一节）：tilt_deg；方向是取出来的才写
    tilt_toward_deg；减慢倍数不是起点自己的才写 wall_strength =（倍数 − 1）÷（K_chip − 1）。"""
    cfg, out_dir = json.loads(Path(thrust_json).read_text()), Path(out_dir)
    drawn, made, table = json.loads((out_dir / "DRAWN.json").read_text()), {}, []
    for set_name, mine in drawn.items():
        made[set_name] = {}
        for seed, some in mine.items():
            start = json.loads((out_dir / "pull" / f"{set_name}_{int(seed):06d}.json").read_text())
            table.append(dict(set=set_name, **{key: value for key, value in start.items() if key != "seconds"}))
            made[set_name][seed] = []
            for combo in some:
                pull_pN = start["pull_pN"][start["toward_deg"].index(combo.get("toward_deg", ALONG_DEG))]
                changes = {}
                if "tilt_deg" in combo:                           # 指定坡度的：推力比由它反算
                    sine = float(np.sin(np.radians(combo["tilt_deg"])))
                    more = dict(tilt_deg=combo["tilt_deg"], thrust_ratio=start["buoyancy_pN"] * sine / pull_pN, capped=False)
                elif "sin_tilt" in combo:                         # 取的是 sin 坡度的：推力比也由它反算
                    sine = combo["sin_tilt"]
                    more = dict(tilt_deg=float(np.degrees(np.arcsin(sine))), thrust_ratio=start["buoyancy_pN"] * sine / pull_pN, capped=False)
                else:
                    sine = combo["thrust_ratio"] * pull_pN / start["buoyancy_pN"]
                    more = dict(tilt_deg=float(np.degrees(np.arcsin(min(sine, 1.0)))), capped=bool(sine > 1))
                changes["tilt_deg"] = more["tilt_deg"]
                if "toward_deg" in combo:
                    changes["tilt_toward_deg"] = combo["toward_deg"]
                factor = dict(own=start["slow_factor"], vessel=start["slow_factor_in_vessel"]).get(combo["wall"], combo.get("slow_factor"))
                wall_strength = start["wall_strength"] if combo["wall"] == "own" else (factor - 1) / (start["k_chip"] - 1)
                if combo["wall"] != "own":
                    changes["wall_strength"] = wall_strength
                made[set_name][seed].append(dict(combo, **more, slow_factor=factor, wall_strength=wall_strength, pull_pN=pull_pN,
                                                 buoyancy_pN=start["buoyancy_pN"], thrust_pN=start["buoyancy_pN"] * min(sine, 1.0),
                                                 run_changes=dict(simulation=changes)))
    (out_dir / "COMBOS.json").write_text(json.dumps(made, indent=1) + "\n")
    (out_dir / "STARTS.json").write_text(json.dumps(table, indent=1) + "\n")
    every = [combo for mine in made.values() for some in mine.values() for combo in some]
    print(len(table), "starts,", len(every), "combinations,", sum(combo["capped"] for combo in every), "capped at 90 degrees")


def inputs(thrust_json, out_dir, counts_json):
    """开跑前的输入核对。大团的各个起点一行：起点文件夹、粒子数（起点清单记的、起点文件夹里最后一张画面的、存档里的）、直径（起点清单
    记的、COUNTS_JSON 记的——它是样本里存的 32 位小数，清单的数先化成 32 位再比）、存档停在第几步（清单的 step、存档的 next_step）、
    wall_strength、浮力、最大拉力（沿通道往前、横跨往右）。passed = 粒子数都是 thrust.particles、直径逐个相同、步数相同。"""
    cfg, out_dir = json.loads(Path(thrust_json).read_text()), Path(out_dir)
    counts = json.loads(Path(counts_json).read_text())
    recorded = {row["start"]: row["diameter_um"] for part in ("train_data", "large_test_data") for row in counts[part]["safe_steps_on_large_starts"]}
    saved = {row["seed"]: row for row in json.loads((out_dir / "ARCHIVES.json").read_text())}
    pulled = {row["seed"]: row for row in json.loads((out_dir / "STARTS.json").read_text())}
    rows = []
    for set_name, chosen in cfg["sets"].items():
        if "data_dir" in chosen:
            for one in fork_states.slope_starts(cfg, set_name)[1]:
                mine, kept = pulled[one["seed"]], saved[one["seed"]]
                row = dict(
                    set=set_name, seed=one["seed"], start_folder=one["run_folder"], archive=kept["archive"], particles_in_list=one["particles"],
                    particles_in_last_frame=mine["particles"], particles_in_archive=kept["particles"],
                    particles_present_in_archive=kept["particles_present"], diameter_um=one["diameter_um"], diameter_um_in_counts=recorded[one["seed"]],
                    step=one["step"], archive_next_step=kept["next_step"], wall_strength=one["wall_strength"], buoyancy_pN=mine["buoyancy_pN"],
                    pull_along_pN=mine["pull_pN"][mine["toward_deg"].index(ALONG_DEG)],
                    pull_across_pN=mine["pull_pN"][mine["toward_deg"].index(ACROSS_DEG)])
                row["particles_same"] = len({cfg["thrust"]["particles"], row["particles_in_list"], row["particles_in_last_frame"],
                                             row["particles_in_archive"], row["particles_present_in_archive"]}) == 1
                row["diameter_same"] = bool(np.float32(row["diameter_um"]) == np.float32(row["diameter_um_in_counts"]))
                row["step_same"] = row["step"] == row["archive_next_step"]
                rows.append(row)
    passed = all(row[name] for row in rows for name in ("particles_same", "diameter_same", "step_same"))
    (out_dir / "INPUT_CHECK.json").write_text(json.dumps(dict(counts_json=str(counts_json), particles=cfg["thrust"]["particles"], passed=passed,
                                                              starts=rows), indent=1) + "\n")
    for row in rows:
        print(row["set"], row["seed"], row["particles_in_archive"], f"{row['diameter_um']:.5f} {row['diameter_um_in_counts']:.5f}", row["step"],
              row["archive_next_step"], f"{row['wall_strength']:.3f} {row['buoyancy_pN']:.0f} {row['pull_along_pN']:.0f} {row['pull_across_pN']:.0f}",
              "same" if row["particles_same"] and row["diameter_same"] and row["step_same"] else "DIFFERENT")
    print(len(rows), "starts;", "all the same" if passed else "NOT all the same")


if __name__ == "__main__":
    dict(draw=draw, pull=pull, combos=combos, inputs=inputs)[sys.argv[1]](*sys.argv[2:])
