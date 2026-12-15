"""“加快预训练数据生成的改动清单（12-15）”改动 5 的对照：接触步交给求解器的候选对按每对粒子自己的相对位移取
（仿真器的运行开关 contact_candidates = "relative"；native/contact_step.cpp），和不开时比。

存下的步都取自第二轮小批（data/20261214_round2_batch），从这一步开始时存下的粒子位置出发，只算这一步：
    seed38_step04                   平稳的高音调步（2.75 MHz，793 个粒子）
    seed36_step04、seed43_step01    两个猛的低音调步（0.30、0.50 MHz；第三轮改动 3a 用过的两个）
每一步算几遍（ARM）：
    off          开关不开（现在的规则）
    on           开关打开
    off_repeat   开关不开，16 片的声源幅值都乘 1.000001（同第三轮 3a 里“对照的那一遍”）：一点点差别本身会让结果差多少
算法、旋钮、设置的取法同 data/20261214_run_scripts/r3_substep.py 的 run（生成器的 in_parts，一步旋钮，旋钮取这一步当时实际用的
那一份，设置取这条运行自己的 RUN.json 里记的整份配置），另外让仿真器每个小步的记录留着（simulation.keep_step_records）。

用法（在本工程根目录；PYTHONPATH 同造样本时一样，另加 data/20261214_run_scripts：团一级的量法用它里面 r3_substep.py 的 measured）：
    python data/20261215_run_scripts/accel_candidates.py run SITE_JSON BATCH_DIR OUT_DIR SEED STEP ARM   算一遍（STEP 从 0 数）
    python data/20261215_run_scripts/accel_candidates.py numbers OUT_DIR                                 汇总成 OUT_DIR/CANDIDATES.json
一遍的结果写在 OUT_DIR/seed<SEED>_step<STEP>/<ARM>/：
    result.npz    各张画面那一刻全部粒子的位置（离了场、没算到的是空值）、相机画面（同 r3_substep.py）
    records.npz   每个小步一行：candidate_count（宽名单的对数，含壁）、solver_candidate_count（最后一次求解交给求解器的对数；
                  这个小步没有解二次规划时是 0）、active_count（真正顶着的对数）、candidate_refill_rounds（补了几轮）、
                  contact_s（接触步用时）、qp_build_s / qp_setup_s / qp_update_s / qp_solve_s（其中求解器的几段）、forces_s（算力用时）、
                  qp_iterations（线性化几次）、solver_iterations（求解器迭代几次）。仿真器还没有这个开关时那两列是 −1
    RESULT.json   怎么结束的、用时、各道检查没过的小步数

numbers 比的数：
    每张画面那一刻，同一个粒子在两遍里的位置差多少（中位数、最大；两遍里都还在场的粒子）
    团一级的数（r3_substep.measured：开始那张画面里面积最大的 4 个团各自挪了多远、朝哪边、步末找不找得到）；
    “挪动的距离和 off 那一遍相差不超过一成”的团有几个（第三轮 3a 的同一条规则）
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from r3_substep import KNOBS, REPEAT_FACTOR, measured
from worldmodel.datagen import chip, designed, generate, helmet, simulate

# 每一遍：开关开不开、声源幅值乘多少
ARMS = dict(off=(False, 1.0), on=(True, 1.0), off_repeat=(False, REPEAT_FACTOR))
WITHIN = 0.1                                                # 团挪动的距离相差不超过这么多算对得上（第三轮 3a 的规则）
COLUMNS = ("candidate_count", "solver_candidate_count", "active_count", "candidate_refill_rounds", "contact_s", "qp_build_s",
           "qp_setup_s", "qp_update_s", "qp_solve_s", "forces_s", "qp_iterations", "solver_iterations")


def run(site_json, batch_dir, out_dir, seed, step, arm):
    site = json.loads(Path(site_json).read_text())
    source = Path(batch_dir) / "runs" / f"run_{seed:06d}"
    record = json.loads((source / "RUN.json").read_text())
    cfg, (switch_on, factor) = record["config"], ARMS[arm]
    sim = cfg["simulation"]
    sim["keep_step_records"] = True
    if switch_on:
        sim["contact_candidates"] = "relative"
    frames_per_step = round(cfg["knobs"]["step_s"] / sim["fixed_step_s"]) // sim["save_every_steps"]
    start = dict(np.load(source / "start.npz"))
    now_m = np.load(source / "trajectory.npz")["positions_m"][step * frames_per_step].astype(float)
    here = np.isfinite(now_m[:, 0])
    stored = np.load(source / "knobs.npz")
    knobs = {name: stored[name][step:step + 1] for name in KNOBS}
    knobs["amplitude_Pa_eq"], knobs["stem_peak_Pa"] = knobs["amplitude_Pa_eq"] * factor, knobs["stem_peak_Pa"] * factor
    folder = Path(out_dir) / f"seed{seed:02d}_step{step:02d}" / arm
    folder.mkdir(parents=True)
    root = Path(site["simulator_root"])
    cavity = chip.load_cavity(root, cfg["chip"]["apparatus"])
    discs = helmet.load_discs(generate.HERE / cfg["helmet"]["file"])
    began = time.perf_counter()
    times_s, positions_m, summary, pictures = generate.in_parts(
        site, cfg, cavity, discs, folder, seed, record["view_centre_y_m"], simulate.remaining(start, here, now_m[here]),
        record["start"]["adhesion_force_N"], knobs, dict(step_class=np.array([designed.RANDOM]), substep_halvings=np.zeros(1, int)))
    whole = np.full((len(times_s), len(here), 3), np.nan)
    whole[:, here] = positions_m
    np.savez_compressed(folder / "result.npz", times_s=times_s, positions_m=whole, pictures=pictures, radii_m=start["radii_m"],
                        bubbles=np.bincount(start["member_group"], minlength=len(start["radii_m"])))
    # 每个小步的记录：这一步里交给仿真器的各次按先后接起来
    rows = [row for part in sorted((folder / "parts").iterdir()) for row in json.loads((part / "sim" / "STEP_RECORDS.json").read_text())]
    np.savez_compressed(folder / "records.npz", **{name: np.array([row.get(name, -1) for row in rows]) for name in COLUMNS},
                        solver_status=np.array([row["solver_status"] for row in rows]))
    result = dict(seed=seed, step=step, arm=arm, contact_candidates=sim.get("contact_candidates"), amplitude_factor=factor,
                  fixed_step_s=sim["fixed_step_s"], tone_Hz=float(knobs["tone_Hz"][0]), stem_peak_Pa=float(knobs["stem_peak_Pa"][0]),
                  step_class=int(stored["step_class"][step]), wall_strength=record["wall_strength"], particles=int(len(here)),
                  particles_at_start=int(here.sum()), view_centre_y_m=record["view_centre_y_m"], camera=cfg["camera"],
                  ended=summary["ended"], status=summary["status"], reason=summary["reason"], accepted_steps=summary["accepted_steps"],
                  particles_left=summary["particles_left"], steps_failing_gates=summary["steps_failing_gates"],
                  step_ms=summary["step_ms"], seconds=time.perf_counter() - began,
                  simulator_s=sum(part["call_s"] for part in summary["parts"]), parts=summary["parts"])
    (folder / "RESULT.json").write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(folder, result["ended"], result["reason"], round(result["seconds"]), "s", flush=True)


def position_difference(case, arm):
    """每张画面那一刻，同一个粒子在 arm 和 off 两遍里的位置差（微米）：(中位数的清单, 最大值的清单)；只算两遍里都还在场的粒子。"""
    a, b = (np.load(case / name / "result.npz")["positions_m"] for name in ("off", arm))
    frames = min(len(a), len(b))
    apart = np.linalg.norm(a[:frames] - b[:frames], axis=2) * 1e6
    return ([float(np.nanmedian(row)) if np.isfinite(row).any() else None for row in apart],
            [float(np.nanmax(row)) if np.isfinite(row).any() else None for row in apart])


def numbers(out_dir):
    out_dir, cases = Path(out_dir), []
    for case in sorted(out_dir.glob("seed*_step*")):
        first = json.loads((case / "off" / "RESULT.json").read_text())
        one = dict(case=case.name, seed=first["seed"], step=first["step"], tone_Hz=first["tone_Hz"], stem_peak_Pa=first["stem_peak_Pa"],
                   step_class=first["step_class"], wall_strength=first["wall_strength"], particles_at_start=first["particles_at_start"],
                   arms={})
        base, sets = measured(case, "off", None)
        for arm in ARMS:
            if not (case / arm / "RESULT.json").is_file():
                continue
            result, records = json.loads((case / arm / "RESULT.json").read_text()), np.load(case / arm / "records.npz")
            got = base if arm == "off" else measured(case, arm, sets)[0]
            got.update(status=result["status"], steps_failing_gates=result["steps_failing_gates"], step_ms=result["step_ms"],
                       substeps={name: records[name].tolist() for name in COLUMNS},
                       solver_status={name: int((records["solver_status"] == name).sum()) for name in sorted(set(records["solver_status"].tolist()))})
            if arm != "off":
                median_um, largest_um = position_difference(case, arm)
                got.update(position_difference_median_um=median_um, position_difference_max_um=largest_um)
                if got["complete"] and base["complete"]:
                    pairs = [(a, b) for a, b in zip(base["clusters"], got["clusters"]) if "move_um" in a and "move_um" in b]
                    got.update(cluster_move_difference=[abs(b["move_um"] - a["move_um"]) / a["move_um"] for a, b in pairs],
                               clusters_within=sum(abs(b["move_um"] - a["move_um"]) <= WITHIN * a["move_um"] for a, b in pairs),
                               clusters_compared=len(pairs),
                               same_lost_set=[a["lost"] for a in base["clusters"]] == [b["lost"] for b in got["clusters"]])
            one["arms"][arm] = got
        cases.append(one)
        print(one["case"], f"{one['tone_Hz'] / 1e6:.2f} MHz, wall {one['wall_strength']:.2f}, {one['particles_at_start']} particles")
        for arm, got in one["arms"].items():
            sub = {name: np.array(values) for name, values in got["substeps"].items()}
            solved = sub["solver_candidate_count"] > 0
            print(f"   {arm:10s} {got['ended']} {got['reason']}, {got['accepted_steps']} substeps, {got['simulator_s']:.1f} s; "
                  f"contact {1e3 * sub['contact_s'].mean():.1f} ms, qp solve {1e3 * sub['qp_solve_s'].mean():.1f} ms per substep; "
                  f"candidates {sub['candidate_count'].mean():.0f}, to solver {sub['solver_candidate_count'][solved].mean() if solved.any() else 0:.0f} "
                  f"(in {int(solved.sum())} substeps), active {sub['active_count'].mean():.0f}, refill rounds {int(np.maximum(sub['candidate_refill_rounds'], 0).sum())} "
                  f"(largest {int(sub['candidate_refill_rounds'].max())}); gates failing {got['steps_failing_gates']}")
            if got["complete"]:
                print("      clusters: " + "; ".join((f"{c['move_um']:7.2f} um at {c['direction_deg']:6.1f} deg" if "move_um" in c else "all left")
                                                    + (" LOST" if c["lost"] else "") for c in got["clusters"])
                      + f"; left {got['particles_left']}; particle move median {got['particle_move_median_um']:.2f} um")
            if "cluster_move_difference" in got:
                print(f"      against off: clusters within {WITHIN:.0%}: {got['clusters_within']} of {got['clusters_compared']}; "
                      f"cluster move differs by " + ", ".join(f"{100 * d:.3g} %" for d in got["cluster_move_difference"])
                      + f"; particle position differs by median {got['position_difference_median_um'][-1]:.3g} um, max {got['position_difference_max_um'][-1]:.3g} um at the end")
    (out_dir / "CANDIDATES.json").write_text(json.dumps(cases, indent=1, default=float) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6]), sys.argv[7])
    else:
        numbers(sys.argv[2])
