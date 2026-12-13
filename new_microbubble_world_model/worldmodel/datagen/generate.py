"""造样本的命令行入口。

用法（在本工程根目录；PYTHONPATH 里要有本工程、仿真器工程根目录、跟踪程序所在目录，见 README）：
    python -m worldmodel.datagen.generate table   SITE_JSON                      建振动大表（只需一次）
    python -m worldmodel.datagen.generate run     SITE_JSON OUT_DIR SEED [STEPS [CHANGES_JSON]]
                                                                                 跑一条运行（STEPS：只跑前几步，试跑用）
    python -m worldmodel.datagen.generate batch   SITE_JSON OUT_DIR FIRST LAST WORKERS [CHANGES_JSON]
                                                                                 成批跑 SEED = FIRST … LAST − 1，同时跑 WORKERS 条
    python -m worldmodel.datagen.generate collect OUT_DIR                        把跑完的运行汇总成一个数据文件
    python -m worldmodel.datagen.generate retake  OUT_DIR WORKERS                从跑完的运行重新取"主要的团 + 近邻"样本
                                                                                 （不重跑仿真；写 OUT_DIR/dataset_main_clump.npz）

SITE_JSON：这台机器上的路径和算力设置（configs/site_laptop.json、configs/site_server.json）。
CHANGES_JSON：可以不给。给了就是一个只写"要改的数"的文件，形如 {"start": {"bubbles_per_group": 16}}，盖在
configs/generator.json 上（做对比时用）；每条运行实际用的整份配置都记在它的 RUN.json 里。
一条运行写在 OUT_DIR/runs/run_<SEED 六位>/：
    RUN.json         这条运行的全部说明：画面位置、起始状态、是否跑完、用时
    start.npz        起始状态（粒子和它们代表的泡）
    knobs.npz        每一步的旋钮
    trajectory.npz   每 20.4 毫秒一次的粒子位置
    objects.npz      跟踪程序找到的泡泡团（每帧每个一行）、事件、轮廓
    samples.npz      按步取好的样本
    sim/             仿真器自己的输出（SUMMARY.json、trajectory.h5）
已经有 RUN.json 的运行，成批跑时跳过（中断后可以接着跑）。
"""

import json
import multiprocessing
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[2]
SINGLE_THREAD = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")


def load(site_json, changes_json=None):
    """读这台机器的设置和造样本的配置。changes_json：只写了要改的数的文件（{节名: {数名: 值}}），盖在配置上。"""
    site = json.loads(Path(site_json).read_text())
    cfg = json.loads((HERE / "configs" / "generator.json").read_text())
    if changes_json:
        for section, values in json.loads(Path(changes_json).read_text()).items():
            cfg[section].update(values)
    return site, cfg


def build_table(site_json):
    from . import helmet, vibration

    site, cfg = load(site_json)
    os.chdir(site["simulator_root"])  # 仿真器缓存的 APECSS 库路径是相对它的根目录记的
    meta = vibration.build(Path(site["simulator_root"]), cfg, helmet.tones_Hz(cfg["knobs"]), site["table_dir"],
                           site["apecss_dir"], site["apecss_threads"])
    print("table built:", len(meta["radii_m"]), "radii,", len(meta["tones_Hz"]), "tones,", meta["levels"], "levels,",
          meta["seconds_total"], "s")


def one_run(site_json, out_dir, seed, steps=None, changes_json=None):
    """一条运行的全过程：画面位置 → 起始状态 → 旋钮 → 仿真 → 相机画面 → 跟踪 → 样本。返回 RUN.json 的内容。"""
    import workflows.f10ag as f10ag

    from . import chip, helmet, starts

    begin = time.perf_counter()
    site, cfg = load(site_json, changes_json)
    if steps is not None:
        cfg["knobs"]["steps_per_run"] = steps
    root = Path(site["simulator_root"])
    folder = Path(out_dir) / "runs" / f"run_{seed:06d}"
    folder.mkdir(parents=True)
    policy = f10ag.load_pretrain_policy(root)
    cavity = chip.load_cavity(root, cfg["chip"]["apparatus"])
    stem = chip.walled_stem(cavity)
    discs = helmet.load_discs(HERE / cfg["helmet"]["file"])

    reach = cfg["camera"]["view_centre_range_m"]
    view_centre_y_m = float(np.random.default_rng([seed, 4]).uniform(-reach, reach))
    start, start_record = starts.make_start(seed, policy, cfg, stem, view_centre_y_m, root, site["table_dir"])
    knobs = helmet.draw_knobs(seed, cfg, discs, stem, site["field"], site["device"])
    return finish_run(site, cfg, cavity, discs, folder, seed, view_centre_y_m, start, start_record, knobs, begin)


def finish_run(site, cfg, cavity, discs, folder, seed, view_centre_y_m, start, start_record, knobs, begin):
    """一条运行从“起始状态和旋钮都有了”往后的全过程：存起始状态和旋钮 → 仿真 → 相机画面 → 跟踪 → 样本 → RUN.json。
    one_run 用它；起始状态不是按造样本的规则抽的运行也用它（planner/size.py 的单个大团），写出来的文件夹和造样本的一样。
    folder：这条运行的文件夹（已经建好）；begin：这条运行开始的时刻（time.perf_counter()）。返回 RUN.json 的内容。"""
    from . import camera, samples, simulate

    np.savez_compressed(folder / "start.npz", **start)
    np.savez_compressed(folder / "knobs.npz", **knobs)
    prepared = time.perf_counter()

    times_s, positions_m, summary = simulate.run(site, cfg, cavity, discs, start, start_record["adhesion_force_N"], knobs,
                                                 folder, folder.name)
    simulated = time.perf_counter()

    # 只用跑完的整步：每步 frames_per_step 张画面，第 0 张是起始状态
    sim = cfg["simulation"]
    steps_per_knob = round(cfg["knobs"]["step_s"] / sim["fixed_step_s"])
    frames_per_step = steps_per_knob // sim["save_every_steps"]
    done = summary["accepted_steps"] // steps_per_knob
    times_s, positions_m = times_s[:done * frames_per_step + 1], positions_m[:done * frames_per_step + 1]
    np.savez_compressed(folder / "trajectory.npz", times_s=times_s, positions_m=positions_m.astype(np.float32),
                        radii_m=start["radii_m"])
    pictures = camera.frames(positions_m, start["radii_m"], view_centre_y_m, cfg["camera"], seed)
    objects, events, contours = camera.track(pictures, cfg["camera"]["background_grey"])
    points = [(frame, ident, contour.reshape(-1, 2)) for frame in sorted(contours) for ident, contour in contours[frame]]
    np.savez_compressed(
        folder / "objects.npz", **objects,
        events=json.dumps([dict(frame=int(e["frame"]), type=e["type"], ids=[int(i) for i in e["ids"]], result=int(e["result"]))
                           for e in events]),
        contour_frame=np.array([p[0] for p in points], np.int32), contour_id=np.array([p[1] for p in points], np.int32),
        contour_offset=np.cumsum([0] + [len(p[2]) for p in points]),
        contour_xy=np.concatenate([p[2] for p in points]).astype(np.int16) if points else np.zeros((0, 2), np.int16),
    )
    # 每一步开始那张画面里，每个粒子属于哪个泡泡团；每个粒子代表几个泡
    owners = np.array([camera.owners(positions_m[k * frames_per_step], view_centre_y_m, cfg["camera"],
                                     contours.get(k * frames_per_step, [])) for k in range(done + 1)])
    bubbles = np.bincount(start["member_group"], minlength=len(start["radii_m"]))
    made = samples.from_run(objects, owners, bubbles, view_centre_y_m, cfg["camera"], done, frames_per_step,
                            cfg["samples"]["clumps_in"], cfg["samples"]["slots_out"])
    np.savez_compressed(folder / "samples.npz", **made)
    finished = time.perf_counter()

    record = dict(
        seed=seed, view_centre_y_m=view_centre_y_m, start=start_record, steps_requested=cfg["knobs"]["steps_per_run"],
        steps_done=int(done), frames=len(times_s), simulation=summary,
        events={kind: sum(e["type"] == kind for e in events) for kind in ("merge", "split", "appear", "lost", "enter", "exit")},
        seconds=dict(prepare=prepared - begin, simulate=simulated - prepared, camera_and_samples=finished - simulated),
        site=site, config=cfg,
    )
    (folder / "RUN.json").write_text(json.dumps(record, indent=1, default=float) + "\n")
    return record


def worker(job):
    """成批跑时一条运行的外壳：程序本身出错时把出错信息写进这条运行的文件夹（ERROR.txt），其余运行照常进行。"""
    site_json, out_dir, seed, changes_json = job
    begin = time.perf_counter()
    try:
        record = one_run(site_json, out_dir, seed, changes_json=changes_json)
    except Exception:
        (Path(out_dir) / "runs" / f"run_{seed:06d}" / "ERROR.txt").write_text(traceback.format_exc())
        return seed, 0, "ERROR", 0, time.perf_counter() - begin
    return seed, record["steps_done"], record["simulation"]["status"], record["start"]["particles"], sum(record["seconds"].values())


def batch(site_json, out_dir, first, last, workers, changes_json=None):
    out_dir = Path(out_dir)
    todo = [seed for seed in range(first, last) if not (out_dir / "runs" / f"run_{seed:06d}" / "RUN.json").is_file()]
    for seed in todo:  # 上次中断留下的半截运行（没有 RUN.json）清掉重跑
        shutil.rmtree(out_dir / "runs" / f"run_{seed:06d}", ignore_errors=True)
    print(len(todo), "runs to do,", workers, "at a time", flush=True)
    # 每条运行只用一个线程，线程数要在子进程启动、载入 numpy 之前定好
    for name in SINGLE_THREAD:
        os.environ[name] = "1"
    site, _ = load(site_json)
    from . import simulate

    simulate.libraries(site)  # 先在这里编译好，子进程都用缓存
    begin = time.perf_counter()
    samples_done = 0
    with multiprocessing.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        for count, (seed, done, status, particles, seconds) in enumerate(
                pool.imap_unordered(worker, [(site_json, str(out_dir), seed, changes_json) for seed in todo]), start=1):
            samples_done += done
            print(f"{count}/{len(todo)} run {seed}: {status}, {done} steps, {particles} particles, {seconds:.0f} s; "
                  f"{samples_done} samples in {time.perf_counter() - begin:.0f} s", flush=True)


def collect(out_dir):
    """把所有跑完的运行汇总成 OUT_DIR/dataset.npz（一行一条样本）和 OUT_DIR/DATASET.json（统计）。"""
    out_dir = Path(out_dir)
    columns, runs = {}, []
    for folder in sorted((out_dir / "runs").glob("run_*")):
        if not (folder / "RUN.json").is_file():
            continue
        record = json.loads((folder / "RUN.json").read_text())
        steps = record["steps_done"]
        runs.append(dict(seed=record["seed"], steps_done=steps, status=record["simulation"]["status"],
                         reason=record["simulation"]["reason"], particles=record["start"]["particles"],
                         bubbles=record["start"]["bubbles"], large_clumps=record["start"]["large_clumps"],
                         small_clumps=record["start"]["small_clumps"], view_centre_y_m=record["view_centre_y_m"],
                         seconds=sum(record["seconds"].values()), step_ms=record["simulation"]["step_ms"],
                         events=record["events"]))
        if steps == 0:
            continue
        made, knobs = np.load(folder / "samples.npz"), np.load(folder / "knobs.npz")
        row = {name: made[name] for name in made.files}
        row.update(seed=np.full(steps, record["seed"]), step=np.arange(steps),
                   view_centre_y_um=np.full(steps, record["view_centre_y_m"] * 1e6))
        for name in ("tone_Hz", "duration_s", "strength", "timing_rad", "stem_peak_Pa"):
            row[name] = knobs[name][:steps]
            row["last_" + name] = np.concatenate([np.zeros_like(knobs[name][:1]), knobs[name][:steps - 1]])
        for name, values in row.items():
            columns.setdefault(name, []).append(values)
    dataset = {name: np.concatenate(values) for name, values in columns.items()}
    np.savez_compressed(out_dir / "dataset.npz", **dataset)
    statuses = [run["status"] for run in runs]
    summary = dict(runs=len(runs), runs_complete=statuses.count("PASS"), samples=int(len(dataset["seed"])),
                   samples_with_split=int(dataset["split"].sum()), samples_with_merge=int(dataset["merge"].sum()),
                   samples_with_merge_with_other=int(dataset["merge_with_other"].sum()),
                   samples_with_a_lost_clump=int(dataset["lost"].any(axis=1).sum()),
                   run_seconds_total=float(sum(run["seconds"] for run in runs)), per_run=runs)
    (out_dir / "DATASET.json").write_text(json.dumps(summary, indent=1) + "\n")
    print({key: value for key, value in summary.items() if key != "per_run"})


def retake_run(job):
    """一条跑完的运行重新取"主要的团 + 近邻"样本。返回 {列名: 数组}（一行一条样本）；这条运行一步都没跑完时返回 None。

    每个粒子属于哪个团，照造样本时的做法从存下来的粒子位置和轮廓重新定（存的位置是单精度的，压在轮廓边上的粒子可能和当时差一个像素）。
    """
    from . import camera, samples

    folder, how = job
    record = json.loads((folder / "RUN.json").read_text())
    steps = record["steps_done"]
    if steps == 0:
        return None
    cfg = record["config"]
    sim = cfg["simulation"]
    frames_per_step = round(cfg["knobs"]["step_s"] / sim["fixed_step_s"]) // sim["save_every_steps"]
    objects, start = dict(np.load(folder / "objects.npz")), np.load(folder / "start.npz")
    positions_m = np.load(folder / "trajectory.npz")["positions_m"].astype(float)
    owners = np.array([camera.owners(positions_m[k * frames_per_step], record["view_centre_y_m"], cfg["camera"],
                                     camera.stored_outlines(objects, k * frames_per_step)) for k in range(steps + 1)])
    bubbles = np.bincount(start["member_group"], minlength=len(start["radii_m"]))
    row = samples.around_main(objects, owners, bubbles, record["view_centre_y_m"], cfg["camera"], steps, frames_per_step,
                              how["mains"], how["neighbours"], how["slots_out"])
    step, knobs = row["step"], np.load(folder / "knobs.npz")
    row.update(seed=np.full(len(step), record["seed"]), view_centre_y_um=np.full(len(step), record["view_centre_y_m"] * 1e6))
    for name in ("tone_Hz", "duration_s", "strength", "timing_rad", "stem_peak_Pa"):
        row[name] = knobs[name][step]
        row["last_" + name] = np.where((step > 0).reshape(-1, *[1] * (knobs[name].ndim - 1)), knobs[name][np.maximum(step - 1, 0)], 0)
    return row


def retake(out_dir, workers):
    """所有跑完的运行重新取"主要的团 + 近邻"样本，写 OUT_DIR/dataset_main_clump.npz 和 OUT_DIR/DATASET_MAIN_CLUMP.json。
    取法的三个数用 configs/generator.json 的 main_clump_samples。row 一列 = 这条样本那一步在 OUT_DIR/dataset.npz 里是第几行。"""
    out_dir = Path(out_dir)
    how = json.loads((HERE / "configs" / "generator.json").read_text())["main_clump_samples"]
    begin = time.perf_counter()
    folders = [folder for folder in sorted((out_dir / "runs").glob("run_*")) if (folder / "RUN.json").is_file()]
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        made = [row for row in pool.imap(retake_run, [(folder, how) for folder in folders], chunksize=4) if row is not None]
    dataset = {name: np.concatenate([row[name] for row in made]) for name in made[0]}
    old = np.load(out_dir / "dataset.npz")
    where = {(int(s), int(k)): n for n, (s, k) in enumerate(zip(old["seed"], old["step"]))}
    dataset["row"] = np.array([where[(int(s), int(k))] for s, k in zip(dataset["seed"], dataset["step"])])
    np.savez_compressed(out_dir / "dataset_main_clump.npz", **dataset)
    summary = dict(how=how, runs=len(made), samples=int(len(dataset["seed"])), samples_with_split=int(dataset["split"].sum()),
                   samples_with_merge=int(dataset["merge"].sum()), samples_with_merge_with_other=int(dataset["merge_with_other"].sum()),
                   samples_with_main_clump_lost=int(dataset["lost"].sum()),
                   samples_by_nodes=np.bincount(dataset["before_mask"].sum(axis=1), minlength=how["neighbours"] + 2).tolist(),
                   seconds=time.perf_counter() - begin)
    (out_dir / "DATASET_MAIN_CLUMP.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print(summary)


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "table":
        build_table(sys.argv[2])
    elif command == "run":
        record = one_run(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else None,
                         sys.argv[6] if len(sys.argv) > 6 else None)
        print(json.dumps({key: record[key] for key in ("seed", "steps_done", "start", "events", "seconds")}, indent=1, default=float))
        print(json.dumps(record["simulation"], indent=1, default=float))
    elif command == "batch":
        batch(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), sys.argv[7] if len(sys.argv) > 7 else None)
    elif command == "collect":
        collect(sys.argv[2])
    elif command == "retake":
        retake(sys.argv[2], int(sys.argv[3]))
