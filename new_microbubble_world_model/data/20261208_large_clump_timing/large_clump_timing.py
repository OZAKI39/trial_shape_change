"""大团的计时测试：把起始状态里每个大团的泡数定在 LEVELS 里的每一档，看一个仿真小步要多久、一条运行要多久。

用法（在本工程根目录，PYTHONPATH 同造样本时一样）：
    python data/20261208_large_clump_timing/large_clump_timing.py SITE_JSON SCRATCH_DIR OUT_DIR WORKERS [BUDGET_S]
每一档、每个种子一条运行。造样本的规则不变（1–4 个大团 + 2–64 个小团，小团面积是大团的 10–65 %，8 个泡一组变成一个粒子，
同样的旋钮、同样的仿真小步），只把"每个大团多少个泡"从 64–255 之间随机取换成这一档的数（每个大团一样多）。
同一个种子在各档里团的个数相同，只是每个团的泡数按比例变多，所以 SEEDS 里的三个种子就是"团少、中等、团多"三种起始状态
（200 个种子按粒子数排，第 10、50、90 百分位的那三个）。
每条运行的仿真最多算 BUDGET_S 秒（仿真器自己的用时上限：到时停下，已经算完的小步照常计时），默认 1200 秒。
SCRATCH_DIR 放仿真器的原始输出（可以删）；OUT_DIR 写 RESULTS.json：每条运行一行（出错的运行记下出错信息）。
"""

import json
import multiprocessing
import os
import resource
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[2]
LEVELS = (255, 500, 1000, 2000, 4000)  # 每个大团的泡数；255 是现在的上限
SEEDS = (89, 199, 63)                  # 团少（2 大 3 小）、中等（4 大 4 小）、团多（4 大 45 小）
BUDGET_S = 1200.0
# 做这次测试时造样本的起始规则（默认值后来改成了 16 个泡一组、大团的泡数范围写在配置里）
START_THEN = dict(large_clump_bubbles=None, large_clump_draw="uniform", bubbles_per_group=8, group_cap_m=6e-06, group_scale_m=6e-06)


def one(job):
    """一条运行：造起始状态 → 抽旋钮 → 仿真（最多 budget_s 秒）→ 给存下的画面出图、跟踪。返回这条运行的用时等。"""
    site_json, scratch, level, seed, budget_s = job
    import workflows.f10ag as f10ag

    from worldmodel.datagen import camera, chip, helmet, simulate, starts

    out = dict(level=level, seed=seed)
    try:
        site = json.loads(Path(site_json).read_text())
        cfg = json.loads((HERE / "configs" / "generator.json").read_text())
        cfg["simulation"] = dict(cfg["simulation"], budget_s=budget_s)
        cfg["start"] = dict(cfg["start"], **START_THEN)
        root = Path(site["simulator_root"])
        policy = f10ag.load_pretrain_policy(root)
        policy["random_state"]["bubble_count_range"] = [level, level]
        cavity = chip.load_cavity(root, cfg["chip"]["apparatus"])
        stem = chip.walled_stem(cavity)
        discs = helmet.load_discs(HERE / cfg["helmet"]["file"])
        reach = cfg["camera"]["view_centre_range_m"]
        view_centre_y_m = float(np.random.default_rng([seed, 4]).uniform(-reach, reach))

        begin = time.perf_counter()
        start, record = starts.make_start(seed, policy, cfg, stem, view_centre_y_m, root, site["table_dir"])
        started = time.perf_counter()
        knobs = helmet.draw_knobs(seed, cfg, discs, stem, site["field"], site["device"])
        prepared = time.perf_counter()
        out.update(large_clumps=record["large_clumps"], small_clumps=record["small_clumps"], bubbles=record["bubbles"],
                   particles=record["particles"], start_s=started - begin, knobs_s=prepared - started)

        folder = Path(scratch) / f"level_{level:04d}" / f"seed_{seed:03d}"
        folder.mkdir(parents=True)
        times_s, positions_m, summary = simulate.run(site, cfg, cavity, discs, start, record["adhesion_force_N"], knobs,
                                                     folder, folder.name)
        simulated = time.perf_counter()
        pictures = camera.frames(positions_m, start["radii_m"], view_centre_y_m, cfg["camera"], seed)
        objects, _, _ = camera.track(pictures, cfg["camera"]["background_grey"])
        pictured = time.perf_counter()

        sim = cfg["simulation"]
        um2 = cfg["camera"]["um_per_px"] ** 2
        out.update(
            status=summary["status"], reason=summary["reason"], small_steps=int(summary["accepted_steps"]),
            small_steps_per_run=round(float(knobs["duration_s"].sum()) / sim["fixed_step_s"]),
            simulate_s=simulated - prepared, loop_s=summary["wall_s"], step_ms=summary["step_ms"],
            min_collective_singular_value=summary["min_collective_singular_value"],
            pictures=len(pictures), pictures_per_run=len(knobs["duration_s"]) * round(cfg["knobs"]["step_s"] / sim["fixed_step_s"]) // sim["save_every_steps"] + 1,
            pictures_s=pictured - simulated,
            four_largest_area_um2_at_start=(np.sort(objects["area"][objects["frame"] == 0])[::-1][:4] * um2).tolist(),
        )
    except Exception:
        out["error"] = traceback.format_exc()
    out["peak_memory_GB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # Linux 上 ru_maxrss 的单位是 KB
    return out


def main(site_json, scratch, out_dir, workers, budget_s=BUDGET_S):
    out_dir = Path(out_dir)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = "1"  # 和成批造样本时一样：每条运行一个线程
    from worldmodel.datagen import simulate

    simulate.libraries(json.loads(Path(site_json).read_text()))
    jobs = [(site_json, scratch, level, seed, float(budget_s)) for level in LEVELS for seed in SEEDS]
    jobs.sort(key=lambda job: -job[2])  # 大的先开始
    rows, begin = [], time.perf_counter()
    with multiprocessing.get_context("spawn").Pool(int(workers), maxtasksperchild=1) as pool:
        for row in pool.imap_unordered(one, jobs):
            rows.append(row)
            print(f"{time.perf_counter() - begin:.0f} s: level {row['level']} seed {row['seed']}:",
                  row.get("error", "").strip().splitlines()[-1:] or
                  (row["status"], row["reason"], row["particles"], "particles", row["small_steps"], "small steps", f"{row['loop_s']:.0f} s"),
                  flush=True)
            rows.sort(key=lambda r: (r["level"], SEEDS.index(r["seed"])))
            (out_dir / "RESULTS.json").write_text(json.dumps(dict(levels=LEVELS, seeds=SEEDS, budget_s=float(budget_s), workers=int(workers),
                                                                  runs=rows), indent=1, default=float) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:6])
