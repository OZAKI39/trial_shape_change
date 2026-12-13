"""小步长的对照：同一个起始状态、同一串旋钮，用不同的仿真小步各跑一遍，看结果差多少。

用法（在本工程根目录，PYTHONPATH 同造样本时一样）：
    python data/20261208_step_size/step_size_check.py SITE_JSON SCRATCH_DIR OUT_DIR WORKERS
每个种子取造样本时的起始状态和前 KNOB_STEPS 步旋钮（和第一批样本里这条运行的开头相同），小步长取 STEPS_S 里的每一个。
SCRATCH_DIR 放仿真器的原始输出（每个小步都存位置，较大，可以删）；OUT_DIR 写：
    RESULTS.json           每个（种子, 小步长）一行：一个小步里粒子挪了多远、每 20.4 毫秒的位置和最细小步那次差多少、样本说了什么
    positions_<种子>.npz    每个小步长下每 20.4 毫秒的粒子位置
"""

import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[2]
SEEDS = (0, 1, 2, 3, 4, 5, 6, 7)
KNOB_STEPS = 3
STEPS_S = (31.875e-6, 63.75e-6, 127.5e-6, 255e-6, 510e-6)  # 最细的那个当参照；63.75 微秒是造样本用的
FRAME_S = 0.0204
# 做这次测试时造样本的起始规则（默认值后来改成了 16 个泡一组、大团 64–2000 个泡按对数均匀取）
START_THEN = dict(large_clump_bubbles=None, large_clump_draw="uniform", bubbles_per_group=8, group_cap_m=6e-06, group_scale_m=6e-06)


def one(job):
    """一个（种子, 小步长）：跑仿真，量每个小步里粒子挪了多远，再按造样本的做法出画面、跟踪、取样本。"""
    site_json, scratch, seed, step_s = job
    import workflows.f10ag as f10ag

    from worldmodel.datagen import camera, chip, helmet, samples, simulate, starts

    site = json.loads(Path(site_json).read_text())
    cfg = json.loads((HERE / "configs" / "generator.json").read_text())
    cfg["start"] = dict(cfg["start"], **START_THEN)
    root = Path(site["simulator_root"])
    policy = f10ag.load_pretrain_policy(root)
    cavity = chip.load_cavity(root, cfg["chip"]["apparatus"])
    stem = chip.walled_stem(cavity)
    discs = helmet.load_discs(HERE / cfg["helmet"]["file"])
    reach = cfg["camera"]["view_centre_range_m"]
    view_centre_y_m = float(np.random.default_rng([seed, 4]).uniform(-reach, reach))
    start, record = starts.make_start(seed, policy, cfg, stem, view_centre_y_m, root, site["table_dir"])
    knobs = {name: values[:KNOB_STEPS] for name, values in
             helmet.draw_knobs(seed, cfg, discs, stem, site["field"], site["device"]).items()}

    cfg["simulation"] = dict(cfg["simulation"], fixed_step_s=step_s, save_every_steps=1)
    folder = Path(scratch) / f"seed_{seed:03d}" / f"step_{step_s * 1e6:.3f}us"
    folder.mkdir(parents=True)
    begin = time.perf_counter()
    times_s, positions_m, summary = simulate.run(site, cfg, cavity, discs, start, record["adhesion_force_N"], knobs, folder, folder.name)
    seconds = time.perf_counter() - begin

    # 每个小步里每个粒子挪了多远，以它自己的半径为单位
    moved = np.linalg.norm(np.diff(positions_m, axis=0), axis=2) / start["radii_m"]
    every = round(FRAME_S / step_s)
    frames = positions_m[::every]
    per_knob = round(cfg["knobs"]["step_s"] / FRAME_S)
    done = (len(frames) - 1) // per_knob
    frames = frames[:done * per_knob + 1]
    out = dict(seed=seed, step_s=step_s, particles=len(start["radii_m"]), status=summary["status"], reason=summary["reason"],
               small_steps=int(summary["accepted_steps"]), seconds=seconds, knob_steps_done=int(done),
               tone_Hz=knobs["tone_Hz"].tolist(), stem_peak_Pa=knobs["stem_peak_Pa"].tolist(),
               moved_over_radius=dict(zip(("median", "p99", "p999", "largest"),
                                          [float(v) for v in (*np.percentile(moved, [50, 99, 99.9]), moved.max())])) if moved.size else None,
               percent_of_small_steps_with_a_particle_above_0p3_radius=float(100 * np.mean(moved.max(axis=1) > 0.3)) if moved.size else None,
               percent_of_small_steps_with_a_particle_above_0p1_radius=float(100 * np.mean(moved.max(axis=1) > 0.1)) if moved.size else None)
    if done:
        pictures = camera.frames(frames, start["radii_m"], view_centre_y_m, cfg["camera"], seed)
        objects, events, contours = camera.track(pictures, cfg["camera"]["background_grey"])
        owners = np.array([camera.owners(frames[k * per_knob], view_centre_y_m, cfg["camera"], contours.get(k * per_knob, []))
                           for k in range(done + 1)])
        bubbles = np.bincount(start["member_group"], minlength=len(start["radii_m"]))
        made = samples.from_run(objects, owners, bubbles, view_centre_y_m, cfg["camera"], done, per_knob,
                                cfg["samples"]["clumps_in"], cfg["samples"]["slots_out"])
        out.update(split=made["split"].tolist(), merge=made["merge"].tolist(), merge_with_other=made["merge_with_other"].tolist(),
                   slots_used=made["after_mask"].sum(axis=1).tolist(),
                   clumps_in_view_at_end=int((objects["frame"] == done * per_knob).sum()))
    return out, frames.astype(np.float32), start["radii_m"], view_centre_y_m


def main(site_json, scratch, out_dir, workers):
    out_dir = Path(out_dir)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = "1"
    from worldmodel.datagen import simulate

    simulate.libraries(json.loads(Path(site_json).read_text()))
    jobs = [(site_json, scratch, seed, step_s) for seed in SEEDS for step_s in STEPS_S]
    rows, frames, radii, centres = [], {}, {}, {}
    with multiprocessing.get_context("spawn").Pool(int(workers), maxtasksperchild=1) as pool:
        for row, positions, radius, centre in pool.imap_unordered(one, jobs):
            rows.append(row)
            frames[row["seed"], row["step_s"]] = positions
            radii[row["seed"]], centres[row["seed"]] = radius, centre
            print(row["seed"], f"{row['step_s'] * 1e6:.3f} us", row["status"], row["reason"], f"{row['seconds']:.0f} s", flush=True)
    # 每 20.4 毫秒的位置和最细小步那次差多少（微米；每个时刻取所有粒子的中位数和第 90 百分位）
    finest = min(STEPS_S)
    for row in rows:
        mine, reference = frames[row["seed"], row["step_s"]], frames[row["seed"], finest]
        count = min(len(mine), len(reference))
        apart = np.linalg.norm(mine[:count].astype(float) - reference[:count], axis=2) * 1e6
        row["apart_from_finest_um"] = dict(median=np.median(apart, axis=1).round(4).tolist(), p90=np.percentile(apart, 90, axis=1).round(4).tolist())
    rows.sort(key=lambda row: (row["seed"], row["step_s"]))
    (out_dir / "RESULTS.json").write_text(json.dumps(dict(seeds=SEEDS, knob_steps=KNOB_STEPS, steps_s=STEPS_S, frame_s=FRAME_S, runs=rows), indent=1) + "\n")
    for seed in SEEDS:
        np.savez_compressed(out_dir / f"positions_{seed:03d}.npz", radii_m=radii[seed], view_centre_y_m=centres[seed],
                            **{f"step_{step_s * 1e6:.3f}us": frames[seed, step_s] for step_s in STEPS_S})


if __name__ == "__main__":
    main(*sys.argv[1:5])
