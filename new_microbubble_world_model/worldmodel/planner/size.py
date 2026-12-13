"""“团的大小”测试的起点：单独一个比正式样本里的团大得多的泡泡团，放在竖通道正中间，造成和造样本的运行一样的文件夹，
planner/cycle.py（“弄松 → 压”的循环测试）就能原样拿它当起点去算。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境）：
    python -m worldmodel.planner.size starts SIZE_JSON SITE_JSON OUT_DIR WORKERS [BUBBLES] [CHANGES_JSON]
        造起点，同时造 WORKERS 个。BUBBLES（可以不写）= 只造这几种泡数的，逗号隔开（如 2000,4000）。已经造好的不重造。
        CHANGES_JSON（可以不写）= 只写了要改的数的文件，盖在 configs/generator.json 上（同 datagen/generate.py 的 CHANGES_JSON）；
        比“一组几个泡”时用（configs/size_group_064.json、size_group_128.json）：同一个编号在各批里是同样的泡、同样的位置，只有分组不同。
        分组时的内存随泡数的平方涨：一万个泡 3.5 GB（笔记本上一次只能造一个），16000 个泡约 9 GB。
    python -m worldmodel.planner.size list SIZE_JSON OUT_DIR
        把造好的起点列成清单 OUT_DIR/PLANS.npz、PLANS.json（格式同 planner/cycle.py starts 写出的）
    python -m worldmodel.planner.size timing TIMING_JSON SITE_JSON OUT_DIR TIMING_DIR NAME
        计时：同一个起点、同样的旋钮，换几种算法设置各算一小段，量一个仿真小步各部分用多久（见下）。结果写 TIMING_DIR/NAME.json
    python -m worldmodel.planner.size forces FORCES_JSON SITE_JSON FORCES_DIR NUMBER [THREADS]
        声力核对：同一个团（运行的编号 NUMBER），每个泡单独算一遍当标准，和几种分组（FORCES_JSON 的 batches）各自算出来的声力比
        （见下）。THREADS = 泡间距离、泡间力、联立方程组装用几个线程（不写 = 1）。结果写 FORCES_DIR/FORCES_NUMBER.json
之后照 planner/cycle.py 的用法出题、算（DATA_DIR 和 FOLLOW_DIR 都写这里的 OUT_DIR）：
    python -m worldmodel.planner.cycle plan CYCLE_JSON OUT_DIR OUT_DIR TEST_DIR
    python -m worldmodel.planner.cycle run SITE_JSON OUT_DIR TEST_DIR WORKERS
数都在 SIZE_JSON（configs/size_starts.json）和 TIMING_JSON（configs/size_timing.json），那里写着每一项的意思。

一个起点怎么造：
    长团     starts.clump（仿真器的弹道聚集生成器，和造样本时同一个）。圆球 aspect = 1；扁团 aspect = 0.5、压扁的方向竖着
    放       团的中心在竖通道正中间（x = 0，y = 0，对准点的正上方），最高的泡贴着通道顶；画面中心也在 y = 0
    分组     starts.particles_of（造样本时 make_start 用的同一段：同拍 + 紧凑，默认 16 个泡一组变成一个粒子，粘力照样定）
    放一步   不出声算一步（generate.finish_run：仿真 → 相机画面 → 跟踪 → 样本，文件夹同造样本的 runs/run_XXXXXX）
测试从“第 1 步开始时”出发，也就是不出声那一步结束时的状态。

计时（timing）怎么做：
    起点     TIMING_JSON 的 runs 里列的那几个造好的起点（从不出声那一步结束时的状态出发）
    旋钮     线形声阱：2.75 MHz、头一对喇叭和两边紧挨着的两对、波谷压在团的中心（和“团的大小”测试里压团用的一样）
    设置     variants 里 NAME 那一套的每一种盖在 configs/generator.json 的 simulation 上各算 substeps 个小步，
             一种一种挨着算，不同时算。第一种是对照。每个进程先空算几个小步，把编译好的程序都载进来，免得算进用时里
    量什么   仿真器自己记的每个小步各部分的用时（力的各部分、接触步）取平均；最后那一刻全部粒子的位置和对照差多少
    线程数由启动这个程序时的环境变量定（OPENBLAS_NUM_THREADS、NUMBA_NUM_THREADS、OMP_NUM_THREADS），记在结果里；
    variants 里写了 force_threads 的，NUMBA_NUM_THREADS 不能比它小。

声力核对（forces）怎么做：
    为什么   一组泡变成一个粒子以后，组与组之间按中心的距离算互相的影响，整组泡当成感受到同一个外来声压；组越大这越不准。
             这一项直接量差多少，不走时间步
    标准     同一批泡，每个泡自己当一个粒子（位置、半径就是分组前的），全部泡联立求解。这是这个仿真器能算的最细的一档
    声音     FORCES_JSON 里写的几种，都对准这个团全部泡的中心、用第 0 对喇叭：trap = 测试里压团用的线形声阱；loosen = 测试里
             弄松用的那一种（波峰压在团上，音调按“音调 × 直径”取）；sweep_tones_Hz 里每个音调各一次只开一对、波谷压在团上
    比什么   声力 = 声场直接给的力 + 泡与泡之间的力（不算粘力、浮力）。把标准里每个泡受的力按这种分组加到各个粒子上，
             和这种分组自己算出来的每个粒子受的力比：
             unit_force_error  全部粒子上“差的大小”的平方和开方 ÷ 标准的平方和开方（0 = 一模一样，1 = 差得和力本身一样大）。
                               紧挨着的两组之间泡贴泡的吸力很大，分组以后改成按中心算，这一项主要差在这里；这种力在压实的团里
                               被接触顶住，不带来运动，所以另外看下面几项
             field_force_error 同上，只算声场直接给的那部分力（它由每个粒子的振动决定，最直接地反映“振动算得对不对”）
             net_force_ratio、net_force_angle_deg  整团的合力：大小是标准的几倍，方向差多少度
             squeeze_ratio、stretch_ratio  Σ 粒子离中心的距离 × 力，沿第 0 对喇叭的连线方向、和垂直于它的方向各一个，是标准的几倍
             shape_drive_ratio 上面两个方向之差（声力想把团朝一个方向压扁、朝另一个方向拉长的那部分，决定形变快慢）是标准的几倍

PLANS.npz 里（第一维都是起点）：seed（运行的编号）、step（都是 1）、size（PLANS.json 的 sizes 里第几种，按泡数从少到多）、
main_id（相机画面里这个团的编号）、centre_m（团的中心）、turn（头一对喇叭用第几对）、fresh（都是 False）、row（都是 −1，没有用），
以及每个起点的几个数：bubbles、particles、width_um、length_um（从上往下看，短的方向和长的方向各有多大：2√5 × 位置的标准差）、
thickness_um（上下方向，同样的算法）。pair_axis：8 对喇叭的连线方向。
"""

import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

import numpy as np

from ..datagen import camera, chip, generate, helmet, simulate, starts
from . import cycle, execute, loosen, pairs


def numbers(settings):
    """全部起点：[(运行的编号, 泡数, 形状的名字, aspect, 种子), ...]，按泡数从少到多。"""
    return [(bubbles + 10 * k + seed, bubbles, shape, aspect, seed)
            for bubbles in settings["bubbles"] for k, (shape, aspect) in enumerate(settings["shapes"].items()) for seed in settings["seeds"]]


def one_start(job):
    """造一个起点。返回 (运行的编号, 用时)。"""
    import workflows.f10ag as f10ag

    size_json, site_json, out_dir, changes_json, number, bubbles, shape, aspect, seed = job
    begin = time.perf_counter()
    settings = json.loads(Path(size_json).read_text())
    site, cfg = generate.load(site_json, changes_json)
    cfg["knobs"]["steps_per_run"] = 1
    root = Path(site["simulator_root"])
    policy = f10ag.load_pretrain_policy(root)
    cavity = chip.load_cavity(root, cfg["chip"]["apparatus"])
    stem = chip.walled_stem(cavity)
    discs = helmet.load_discs(generate.HERE / cfg["helmet"]["file"])
    s, state = cfg["start"], policy["random_state"]

    rng = np.random.default_rng([number, 20261213])
    sigma_g, cluster_seed = float(rng.uniform(*state["radius"]["sigma_g_range"])), int(rng.integers(2**31))
    x, r = starts.clump(bubbles, cluster_seed, state["radius"], sigma_g, aspect, s["radius_step_m"], upright=True)
    x[:, 2] += stem["half_depth_m"] - s["ceiling_gap_m"] - (x[:, 2] + r).max()   # 挂在通道顶下面
    record = dict(large_clumps=1, small_clumps=0, sigma_g=sigma_g, large_bubbles=[bubbles], small_bubbles=[],
                  shape=shape, aspect=aspect, cluster_seed=cluster_seed)
    start, record = starts.particles_of([(x, r)], record, number, policy, cfg, stem, root, site["table_dir"])
    plates = len(discs)
    silent = dict(tone_Hz=np.array([settings["silent_tone_Hz"]]), duration_s=np.array([cfg["knobs"]["step_s"]]), on=np.zeros((1, plates), bool),
                  strength=np.zeros((1, plates)), timing_rad=np.zeros((1, plates)), amplitude_Pa_eq=np.zeros((1, plates)),
                  stem_peak_Pa=np.zeros(1), scale=np.ones(1))
    folder = Path(out_dir) / "runs" / f"run_{number:06d}"
    folder.mkdir(parents=True)
    generate.finish_run(site, cfg, cavity, discs, folder, number, 0.0, start, record, silent, begin)
    return number, time.perf_counter() - begin


def make(size_json, site_json, out_dir, workers, only="", changes_json=None):
    settings, out_dir = json.loads(Path(size_json).read_text()), Path(out_dir)
    wanted = {int(one) for one in only.split(",") if one}
    for name in execute.SINGLE_THREAD:  # 每份活只用一个线程，要在子进程启动、载入 numpy 之前定好
        os.environ[name] = "1"
    from ..datagen import simulate

    simulate.libraries(json.loads(Path(site_json).read_text()))  # 先在这里编译好，子进程都用缓存
    jobs = [(size_json, site_json, str(out_dir), changes_json, *one) for one in numbers(settings)[::-1]   # 大的先造
            if not (out_dir / "runs" / f"run_{one[0]:06d}" / "RUN.json").is_file() and (not wanted or one[1] in wanted)]
    began = time.perf_counter()
    with multiprocessing.get_context("spawn").Pool(int(workers), maxtasksperchild=1) as pool:
        for count, (number, took) in enumerate(pool.imap_unordered(one_start, jobs), start=1):
            print(f"{count}/{len(jobs)} run {number}: {took:.0f} s; {time.perf_counter() - began:.0f} s in all", flush=True)


def listing(size_json, out_dir):
    settings, out_dir = json.loads(Path(size_json).read_text()), Path(out_dir)
    made = [one for one in numbers(settings) if (out_dir / "runs" / f"run_{one[0]:06d}" / "RUN.json").is_file()]
    sizes = list(dict.fromkeys(f"{shape}_{bubbles}" for _, bubbles, shape, _, _ in numbers(settings)))
    cfg = json.loads((out_dir / "runs" / f"run_{made[0][0]:06d}" / "RUN.json").read_text())["config"]
    pair_list, axes = pairs.pair_axes(helmet.load_discs(generate.HERE / cfg["helmet"]["file"]))
    rows = {name: [] for name in ("seed", "size", "main_id", "centre_m", "turn", "bubbles", "particles", "width_um", "length_um", "thickness_um")}
    for number, bubbles, shape, _, seed in made:
        folder = out_dir / "runs" / f"run_{number:06d}"
        record = json.loads((folder / "RUN.json").read_text())
        frame = round(cfg["knobs"]["step_s"] / cfg["simulation"]["fixed_step_s"]) // cfg["simulation"]["save_every_steps"]   # 第 1 步开始那张画面
        positions_m = np.load(folder / "trajectory.npz")["positions_m"][frame].astype(float)
        owner = camera.owners(positions_m, record["view_centre_y_m"], cfg["camera"], camera.stored_outlines(np.load(folder / "objects.npz"), frame))
        each = np.bincount(np.load(folder / "start.npz")["member_group"], minlength=len(positions_m))
        seen = np.bincount(owner, weights=each)
        seen[0] = 0
        inside = owner == seen.argmax()
        weights = each[inside] / each[inside].sum()
        centre = weights @ positions_m[inside]
        away = (positions_m[inside] - centre) * 1e6
        flat = loosen.DIAMETER * np.sqrt(np.linalg.eigvalsh((away[:, :2] * weights[:, None]).T @ away[:, :2]))
        for name, value in zip(rows, (number, sizes.index(f"{shape}_{bubbles}"), seen.argmax(), centre, settings["turns"][settings["seeds"].index(seed)],
                                      bubbles, len(positions_m), flat[0], flat[1], loosen.DIAMETER * np.sqrt(weights @ away[:, 2] ** 2))):
            rows[name].append(value)
        print(f"run {number}: {shape} {bubbles} bubbles, {len(positions_m)} particles, {flat[0]:.0f} × {flat[1]:.0f} µm wide, "
              f"{rows['thickness_um'][-1]:.0f} µm thick, {100 * seen.max() / each.sum():.0f} % of the bubbles in the camera's cluster")
    count = len(made)
    np.savez_compressed(out_dir / "PLANS.npz", row=np.full(count, -1), step=np.ones(count, int), fresh=np.zeros(count, bool), pair_axis=axes,
                        **{name: np.array(values) for name, values in rows.items()})
    kept = dict(data_dir=str(out_dir.resolve()), starts=settings, cases=count, sizes=sizes, pairs=[list(pair) for pair in pair_list],
                pair_axis_deg=(np.degrees(np.arctan2(axes[:, 1], axes[:, 0])) % 180).tolist())
    (out_dir / "PLANS.json").write_text(json.dumps(kept, indent=1, ensure_ascii=False) + "\n")


def timing(timing_json, site_json, out_dir, timing_dir, name):
    settings, out_dir, timing_dir = json.loads(Path(timing_json).read_text()), Path(out_dir), Path(timing_dir)
    site, cfg = generate.load(site_json)
    root = Path(site["simulator_root"])
    cavity = chip.load_cavity(root, cfg["chip"]["apparatus"])
    stem = chip.walled_stem(cavity)
    discs = helmet.load_discs(generate.HERE / cfg["helmet"]["file"])
    pair_list, _ = pairs.pair_axes(discs)
    tone = settings["tone_Hz"]
    unit = helmet.unit_sound(discs, tone, stem, cfg["helmet"], "cpu", None)
    frame = round(cfg["knobs"]["step_s"] / cfg["simulation"]["fixed_step_s"]) // cfg["simulation"]["save_every_steps"]
    rows = []
    for number in settings["runs"]:
        folder = out_dir / "runs" / f"run_{number:06d}"
        record = json.loads((folder / "RUN.json").read_text())
        start = dict(np.load(folder / "start.npz"))
        start["positions_m"] = np.load(folder / "trajectory.npz")["positions_m"][frame].astype(float)
        each = np.bincount(start["member_group"], minlength=len(start["radii_m"]))
        centre = (each / each.sum()) @ start["positions_m"]
        every = pairs.pair_commands(discs, pair_list, tone, centre[None], stem, cfg["helmet"], settings["strength"], unit, fan=settings["fan"])
        strength, timing_rad, amplitude = [values[0] for values in next(o for o in every if o[:2] == (0, 1))[2:5]]
        substeps = settings["substeps"]

        def knobs(count):
            return dict(tone_Hz=np.array([tone]), duration_s=np.array([count * cfg["simulation"]["fixed_step_s"]]), strength=strength[None],
                        timing_rad=timing_rad[None], amplitude_Pa_eq=amplitude[None])

        reference = None
        for variant, changes in settings["variants"][name].items():
            sim = dict(cfg["simulation"], save_every_steps=substeps, **changes)
            scratch = timing_dir / "sim" / name / f"run_{number:06d}_{variant}"
            if not rows:   # 这个进程头一回：空算几个小步
                simulate.run(site, dict(cfg, simulation=dict(sim, save_every_steps=settings["warm_up_substeps"])), cavity, discs, start,
                             record["start"]["adhesion_force_N"], knobs(settings["warm_up_substeps"]), timing_dir / "sim" / name / "warm_up", "warm_up")
            _, positions_m, summary = simulate.run(site, dict(cfg, simulation=sim), cavity, discs, start, record["start"]["adhesion_force_N"],
                                                   knobs(substeps), scratch, scratch.name)
            reference = positions_m[-1] if reference is None else reference
            rows.append(dict(run=number, bubbles=int(each.sum()), particles=len(each), variant=variant, changes=changes,
                             status=summary["status"], substeps=int(summary["accepted_steps"]), wall_s=summary["wall_s"], step_ms=summary["step_ms"],
                             coupling_reuse=summary["coupling_reuse"], min_singular_value=summary["min_collective_singular_value"],
                             largest_move_um=float(np.linalg.norm(positions_m[-1] - positions_m[0], axis=1).max() * 1e6),
                             largest_difference_from_first_variant_nm=float(np.abs(positions_m[-1] - reference).max() * 1e9)))
            print({key: rows[-1][key] for key in ("run", "particles", "variant", "status", "substeps", "coupling_reuse",
                                                  "largest_difference_from_first_variant_nm")},
                  "ms per substep:", round(rows[-1]["step_ms"]["forces"] + rows[-1]["step_ms"]["contact"], 2), flush=True)
            (timing_dir / f"{name}.json").write_text(json.dumps(dict(
                settings=settings, threads={key: os.environ.get(key) for key in execute.SINGLE_THREAD}, rows=rows), indent=1, default=float) + "\n")


def force_check(forces_json, site_json, forces_dir, number, threads="1"):
    settings, site, number = json.loads(Path(forces_json).read_text()), json.loads(Path(site_json).read_text()), int(number)
    folders = {name: Path(folder) / "runs" / f"run_{number:06d}" for name, folder in settings["batches"].items()}
    first = next(iter(folders.values()))
    record = json.loads((first / "RUN.json").read_text())
    cfg = dict(record["config"], simulation=dict(record["config"]["simulation"], force_threads=int(threads)))
    stem = chip.walled_stem(chip.load_cavity(Path(site["simulator_root"]), cfg["chip"]["apparatus"]))
    discs = helmet.load_discs(generate.HERE / cfg["helmet"]["file"])
    pair_list, axes = pairs.pair_axes(discs)
    along, across = axes[0], np.array([-axes[0][1], axes[0][0]])
    grouped = {name: dict(np.load(folder / "start.npz")) for name, folder in folders.items()}
    x, r = grouped[next(iter(grouped))]["member_positions_m"], grouped[next(iter(grouped))]["member_radii_m"]
    centre = x.mean(axis=0)
    diameter_um = float(loosen.DIAMETER * np.sqrt(((x[:, :2] - centre[:2]) ** 2).mean(axis=0)).mean() * 1e6)
    thickness_um = float(loosen.DIAMETER * (x[:, 2] - centre[2]).std() * 1e6)
    # 标准：每个泡自己当一个粒子
    models = {"1": dict(positions_m=x, radii_m=r, member_group=np.arange(len(r)), member_radii_m=r, member_positions_m=x), **grouped}

    table = helmet.tones_Hz(cfg["knobs"])
    nearest = lambda tone: float(table[np.abs(table - tone).argmin()])
    sounds = [("trap", nearest(settings["trap_tone_Hz"]), 1, settings["trap_fan"]),
              ("loosen", float(cycle.loosening_tone(table, diameter_um, settings["loosen_product"])), 0, 0),
              *((f"pair_{nearest(tone) / 1e6:g}_MHz", nearest(tone), 1, 0) for tone in settings["sweep_tones_Hz"])]
    commands = []
    for label, tone, trough, fan in sounds:
        every = pairs.pair_commands(discs, pair_list, tone, centre[None], stem, cfg["helmet"], settings["strength"], fan=fan)
        _, timing_rad, amplitude, _, centre_Pa = [values[0] for values in next(one for one in every if one[:2] == (0, trough))[2:]]
        commands.append((label, tone, timing_rad, amplitude, float(np.abs(centre_Pa))))

    forces, seconds = {}, {}
    for name, start in models.items():
        began = time.perf_counter()
        model = simulate.force_model(site, cfg, discs, start, record["start"]["adhesion_force_N"], commands[0][1])
        for label, tone, timing_rad, amplitude, _ in commands:
            if tone != model.physics.frequency_Hz:
                model.set_frequency(helmet.sound_source(discs, tone, site["field"], site["device"]))
            model.control(amplitude, timing_rad)
            out = model(start["positions_m"])
            model.wait_for_singular_value_check()
            forces[name, label] = np.stack([out["primary_force_N"] + out["secondary_force_N"], out["primary_force_N"]])
        seconds[name] = time.perf_counter() - began
        print(f"run {number}: model {name}, {len(start['radii_m'])} particles, {seconds[name]:.0f} s", flush=True)

    rows = []
    for name, start in grouped.items():
        labels, particles = start["member_group"], len(start["radii_m"])
        away = start["positions_m"][:, :2] - centre[:2]
        for label, tone, _, _, centre_Pa in commands:
            summed = lambda force: np.stack([np.bincount(labels, weights=force[:, k], minlength=particles) for k in range(3)], axis=1)
            standard, standard_field = summed(forces["1", label][0]), summed(forces["1", label][1])
            mine, mine_field = forces[name, label]
            moment = lambda force, axis: float((away @ axis) @ (force[:, :2] @ axis))
            net, net_standard = mine.sum(axis=0), standard.sum(axis=0)
            rows.append(dict(
                batch=name, sound=label, tone_Hz=tone, centre_Pa=centre_Pa,
                unit_force_error=float(np.linalg.norm(mine - standard) / np.linalg.norm(standard)),
                field_force_error=float(np.linalg.norm(mine_field - standard_field) / np.linalg.norm(standard_field)),
                shape_drive_ratio=(moment(mine, along) - moment(mine, across)) / (moment(standard, along) - moment(standard, across)),
                net_force_ratio=float(np.linalg.norm(net) / np.linalg.norm(net_standard)),
                net_force_angle_deg=float(np.degrees(np.arccos(np.clip(net @ net_standard / np.linalg.norm(net) / np.linalg.norm(net_standard), -1, 1)))),
                net_force_standard_pN=float(np.linalg.norm(net_standard) * 1e12),
                squeeze_ratio=moment(mine, along) / moment(standard, along), stretch_ratio=moment(mine, across) / moment(standard, across),
                squeeze_standard_pN_um=moment(standard, along) * 1e18, stretch_standard_pN_um=moment(standard, across) * 1e18))
    batches = {name: dict(
        particles=len(start["radii_m"]), smallest_group=int(np.bincount(start["member_group"]).min()), largest_group=int(np.bincount(start["member_group"]).max()),
        same_bubbles=bool(np.array_equal(start["member_radii_m"], r) and np.abs(start["member_positions_m"] - x).max() < 1e-9),   # 位置只许差舍入误差（各批之间实测最多差 2 × 10⁻¹¹ 米）
        particle_diameter_um=float(2e6 * np.median(start["radii_m"])), layers_across_thickness=float(thickness_um / (2e6 * np.median(start["radii_m"]))),
        adhesion_force_pN=float(json.loads((folders[name] / "RUN.json").read_text())["start"]["adhesion_force_N"] * 1e12),
        seconds=seconds[name]) for name, start in grouped.items()}
    Path(forces_dir).mkdir(parents=True, exist_ok=True)
    (Path(forces_dir) / f"FORCES_{number:06d}.json").write_text(json.dumps(dict(
        run=number, bubbles=len(r), diameter_um=diameter_um, thickness_um=thickness_um, standard_seconds=seconds["1"], settings=settings,
        batches=batches, rows=rows), indent=1) + "\n")


if __name__ == "__main__":
    dict(starts=make, list=listing, timing=timing, forces=force_check)[sys.argv[1]](*sys.argv[2:])
