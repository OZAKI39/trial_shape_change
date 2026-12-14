"""“整团阻力”的验证测试：一团粒子被声阱拖着整个走的时候，水的阻力该按“每个粒子各受各的”算，还是按“整团是一个实心球”算。

用法（在本工程根目录，PYTHONPATH 同造样本时一样，用仿真器的环境）：
    python -m worldmodel.planner.drag plan DRAG_JSON SITE_JSON DATA_DIR CYCLE_DIR OUT_DIR   出题，并把不走时间步的那部分算完（OUT_DIR 必须是新文件夹）
    python -m worldmodel.planner.drag run SITE_JSON DATA_DIR OUT_DIR WORKERS                走时间步：一次仿真是一份活，同时算 WORKERS 份
    python -m worldmodel.planner.drag gather OUT_DIR                                        只把已经算完的那些次汇总
CYCLE_DIR：“弄松 → 压”第二轮扫描的文件夹（用它的中团、大团起点）。数都在 DRAG_JSON：configs/drag_test.json（第一次，2026-12-13），
configs/drag_rpy.json（2026-12-14：换成“粒子间流体相互影响”再算“声阱挪一下”）。

为什么要做：
    仿真器里每个粒子（一组 16 个泡）各受各的阻力，粒子的阻力半径 = 组内各泡半径之和（等于每个泡各受各的阻力）。一团粒子被
    声阱拖着整个走时，阻力就是全部泡的阻力加起来：这等于假设水能从泡和泡之间自由流过去。实际上压实的团走的时候把泡之间的水
    一起带着走，阻力只和团的外形有关，约等于同样大小的实心球。两种算法差很多倍，决定团跟不跟得上移动的声阱。

三种阻力（都写成“半径”：阻力 = 6π × 黏度 × 半径）：
    each    每个粒子各受各的：主要的团里全部泡的半径加起来（仿真器现在的算法）
    body    整团是一个实心球：√5 × 团里各粒子位置三个主方向标准差的几何平均（均匀的球这样算出来是它的半径），不小于“体积等于
            各粒子体积之和的球”的半径。仿真器的运行开关 cluster_drag = "body"（hydrodynamics.body_drag_force，默认关）用的就是它：
            连在一起的每一块粒子整块平移按这个阻力算，块内粒子之间的相对运动照旧
    rigid   独立的核对：把团当成一堆粘死的球，球和球之间隔着水的相互影响用 Rotne–Prager–Yamakawa 的公式（不等大、不重叠的球），
            解出整团朝三个方向平移时各球受的力，加起来（rigid_body_radius_m；三个方向取平均）。只在 plan 里算，仿真器不用它

plan（不走时间步）：
    每个中团、大团起点：三种阻力的半径；声阱（三对喇叭合成的线形声阱，2.75 MHz）放在离团的中心不同远近的地方时，团里各粒子
    受的力加起来沿头一对连线方向的那一份（simulate.force_model，和仿真器在一条运行里算力用的是同一个对象）。由它得到声阱在
    团的中心附近每挪 1 微米多出多少拉力（stiffness）、最大能拉多大（pull_max），再估两种阻力下团回到声阱里要多久（阻力 ÷ stiffness）、
    声阱匀速走时最快能跟多快（pull_max ÷ 阻力）。
run（走时间步；每一档大小取 3 个起点，团原样）：
    step    声阱一开始就放在离团的中心 20、40、80 微米处，然后不动
    move    声阱匀速走（一步一跳），一共走 163.2 微米，再停 2 步
    用哪几种算法算、各算几步写在 DRAG_JSON 的 step.laws、move.laws；每一种算法另外改哪些仿真设置写在 DRAG_JSON 的 laws
    （名字随便起，值盖在那条运行自己的仿真设置上）。第一次是 each、body 各算一遍，step 另用 body_fine（整团阻力、仿真小步减半）
    算一遍，看小步够不够细。
    每存一次位置量一次（2.04 毫秒）：起点时主要的团的那些粒子，按每个粒子代表的泡数加权。

plan 写出 OUT_DIR/PLANS.npz、PLANS.json：
    seed, step, size, main_id, turn, diameter_at_start_um, from_case   每个起点（27 个）；同 CYCLE_DIR/PLANS.npz，from_case = 它在那里是第几个
    pair, pair_axis          每个起点的头一对是第几对、它的连线方向
    particles, bubbles       主要的团有几个粒子、几个泡
    each_um, body_um, rigid_um   三种阻力的半径（微米）
    offsets_um, force_pN     声阱离团的中心多远；这时整团沿连线方向受的力（起点 × 远近；正 = 朝连线的正方向）
    stiffness_N_m, pull_max_pN   见上（pull_max：声阱在前面、在后面两边各自最大的拉力里小的那个）
    settle_s, fastest_um_s   估出来的回到声阱里要多久、最快能跟多快（起点 × 两种阻力：each、body）
    job_start, job_law, job_kind, job_value, job_steps, job_trap_um   每一份活：第几个起点、哪种算法（PLANS.json 的 laws 里第几种）、哪种测试
                             （KINDS 里第几种）、声阱挪多远（微米）或者走多快（微米每秒）、一共几步、每一步声阱在哪儿（活 × 步，
                             没有的步是 NaN）
run 写出：
    OUT_DIR/executions/<活的名字>/   原始输出（同 execute.py）和 measured.npz（已经有它的活不再重算）
    OUT_DIR/FOLLOWED.npz：
        job_...                  同 PLANS.npz
        have, done               这份活算过了没有、算完了没有
        times_s                  每个存下来的时刻（活 × 时刻；没有的是 NaN）
        trap_um                  这一刻声阱在哪儿
        along_um, across_um, up_um   团的中心沿连线、垂直于连线、朝上各挪了多远
        size_along_um, size_across_um   团沿连线、垂直于连线有多大（2√5 × 位置的标准差）
        joined                   团里最大的一块占团的几成泡（粒子中心相隔不到两个半径之和的 1.25 倍算连着，同仿真器的整团阻力）
        reach_s                  step：团走完声阱挪开距离的 63 % 用了多久（没走到是 NaN）
        share                    最后一刻团挪的距离 ÷ 声阱挪的距离
        lag_um                   move：声阱走到头那一刻，团落后声阱多远
    OUT_DIR/FOLLOWED.json        设置、用时
"""

import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

from microbubble.hydrodynamics import BODY_LINK_OVER_SUM

from ..datagen import chip, helmet, simulate
from . import cycle, execute, loosen, pairs

KINDS = ("step", "move")
REACH = 1 - np.exp(-1)             # 走完 63 %：阻力和回复力都不变时，这正好是“阻力 ÷ stiffness”那么久
EACH = ("strength", "timing_rad", "amplitude_Pa_eq")
FRAME = ("along_um", "across_um", "up_um", "size_along_um", "size_across_um", "joined")


def rigid_body_radius_m(positions_m, radii_m, viscosity_Pa_s):
    """把这些球当成粘死的一团，整团平移时的阻力（三个方向的平均）÷ (6π × 黏度)。

    Rotne–Prager–Yamakawa 的迁移率（不等大、不重叠的两个球 i、j，相隔 r）：
        M_ij = [(1 + (a_i² + a_j²) / (3 r²)) I + (1 − (a_i² + a_j²) / r²) r̂ r̂] / (8π 黏度 r)，M_ii = I / (6π 黏度 a_i)
    各球的速度 = M × 各球受的力。让全部球以同一个单位速度走，解出各球受的力，加起来就是整团的阻力。
    """
    n = len(positions_m)
    apart = positions_m[:, None, :] - positions_m[None, :, :]
    r = np.linalg.norm(apart, axis=-1)
    np.fill_diagonal(r, 1.0)
    along = apart[:, :, :, None] * apart[:, :, None, :] / (r**2)[:, :, None, None]
    s = (radii_m[:, None] ** 2 + radii_m[None, :] ** 2) / r**2
    mobility = ((1 + s / 3)[:, :, None, None] * np.eye(3) + (1 - s)[:, :, None, None] * along) / (8 * np.pi * viscosity_Pa_s * r)[:, :, None, None]
    mobility[np.arange(n), np.arange(n)] = np.eye(3) / (6 * np.pi * viscosity_Pa_s * radii_m)[:, None, None]
    force = np.linalg.solve(mobility.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n), np.tile(np.eye(3), (n, 1)))
    return np.trace(force.reshape(n, 3, 3).sum(axis=0)) / 3 / (6 * np.pi * viscosity_Pa_s)


def body_radius_m(positions_m, radii_m):
    """整团当成一个实心球时的半径（同仿真器的 hydrodynamics.body_drag_force）。"""
    deviations = np.sqrt(np.linalg.eigvalsh(np.cov(positions_m.T, bias=True)))
    return max(np.sqrt(5) * np.cbrt(deviations.prod()), np.cbrt((radii_m**3).sum()))


class Scene:
    """一个起点要用的东西：那条运行、粒子、主要的团、头一对喇叭、声阱的旋钮。"""

    def __init__(self, site, data_dir, plans, case, trap):
        self.folder, self.positions_m, self.inside, self.bubbles, _ = cycle.members(data_dir, plans, case)
        self.record = json.loads((self.folder / "RUN.json").read_text())
        self.cfg, self.trap, self.site = self.record["config"], trap, site
        self.start = dict(np.load(self.folder / "start.npz"))
        self.discs = helmet.load_discs(execute.HERE / self.cfg["helmet"]["file"])
        self.stem = chip.walled_stem(chip.load_cavity(Path(site["simulator_root"]), self.cfg["chip"]["apparatus"]))
        self.pair_list, axes = pairs.pair_axes(self.discs)
        self.pair = int(plans["turn"][case]) % len(self.pair_list)
        self.axis = np.append(axes[self.pair], 0.0)
        self.across = np.array([-self.axis[1], self.axis[0], 0.0])
        self.weights = self.bubbles[self.inside] / self.bubbles[self.inside].sum()
        self.centre_m = self.weights @ self.positions_m[self.inside]
        self.unit = helmet.unit_sound(self.discs, trap["tone_Hz"], self.stem, self.cfg["helmet"], "cpu", None)

    def knobs(self, trap_um):
        """声阱（声压为零的线）放在离团起点时的中心沿连线 trap_um 微米处（一串）的旋钮，每处一份。"""
        targets = self.centre_m + np.asarray(trap_um, float)[:, None] * 1e-6 * self.axis
        every = pairs.pair_commands(self.discs, self.pair_list, self.trap["tone_Hz"], targets, self.stem, self.cfg["helmet"],
                                    self.trap["strength"], self.unit, fan=self.trap["fan"])
        values = next(one for one in every if one[:2] == (self.pair, 1))[2:5]
        return [dict(zip(EACH, each), tone_Hz=self.trap["tone_Hz"]) for each in zip(*values)]


def weigh(scene, offsets_um):
    """不走时间步：三种阻力的半径，和声阱放在各处时整团沿连线方向受的力（N）。"""
    forces = simulate.force_model(scene.site, scene.cfg, scene.discs, scene.start, scene.record["start"]["adhesion_force_N"], scene.trap["tone_Hz"])
    pulls = []
    for one in scene.knobs(offsets_um):
        forces.control(one["amplitude_Pa_eq"], one["timing_rad"])
        pulls.append(forces(scene.positions_m)["total_force_N"][scene.inside].sum(axis=0) @ scene.axis)
    viscosity = forces.physics.viscosity_Pa_s
    forces.response.close()
    drag_radii_m = np.bincount(scene.start["member_group"], weights=scene.start["member_radii_m"], minlength=len(scene.start["radii_m"]))
    x, a = scene.positions_m[scene.inside], scene.start["radii_m"][scene.inside]
    return (drag_radii_m[scene.inside].sum(), body_radius_m(x, a), rigid_body_radius_m(x, a, viscosity)), np.array(pulls), viscosity


def plan(drag_json, site_json, data_dir, cycle_dir, out_dir):
    settings, site = json.loads(Path(drag_json).read_text()), json.loads(Path(site_json).read_text())
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    began = time.perf_counter()
    old = np.load(Path(cycle_dir) / "PLANS.npz")
    wanted = [pairs.SIZES.index(name) for name in settings["starts"]["sizes"]]
    cases = np.flatnonzero(np.isin(old["size"], wanted))
    plans = {name: old[name][cases] for name in ("seed", "step", "size", "main_id", "turn", "diameter_at_start_um")}
    low, high, spacing = settings["weigh"]["offsets_um"]
    offsets_um = np.arange(low, high + spacing / 2, spacing)
    step_s = None
    rows = {name: [] for name in ("pair", "pair_axis", "particles", "bubbles", "each_um", "body_um", "rigid_um", "force_pN", "stiffness_N_m",
                                  "pull_max_pN", "settle_s", "fastest_um_s")}
    for k in range(len(cases)):
        scene = Scene(site, Path(data_dir), plans, k, settings["trap"])
        step_s = scene.cfg["knobs"]["step_s"]
        radii_m, pull_N, viscosity = weigh(scene, offsets_um)
        middle = len(offsets_um) // 2                                        # 声阱正好在团的中心的那一个
        stiffness = (pull_N[middle + 1] - pull_N[middle - 1]) / (2 * spacing * 1e-6)
        pull_max = min(pull_N[middle:].max(), -pull_N[:middle + 1].min())
        drag = 6 * np.pi * viscosity * np.array(radii_m[:2])                 # each、body
        for name, value in zip(rows, (scene.pair, scene.axis[:2], int(scene.inside.sum()), int(scene.bubbles[scene.inside].sum()),
                                      *(radius * 1e6 for radius in radii_m), pull_N * 1e12, stiffness, pull_max * 1e12,
                                      drag / stiffness, pull_max / drag * 1e6)):
            rows[name].append(value)
        print(f"{k + 1}/{len(cases)} weighed, {time.perf_counter() - began:.0f} s", flush=True)

    # 走时间步的那部分：每一档按起点时的直径从小到大排，等间隔取 per_size 个（3 个 = 最小、中间、最大）
    chosen = []
    for size in wanted:
        ranked = np.flatnonzero(plans["size"] == size)[np.argsort(plans["diameter_at_start_um"][plans["size"] == size], kind="stable")]
        chosen += [int(ranked[round(q)]) for q in np.linspace(0, len(ranked) - 1, settings["starts"]["per_size"])]
    laws = [name for name in settings["laws"] if name != "use"]
    jobs = []
    for start in chosen:
        for law, steps in settings["step"]["laws"].items():
            jobs += [(start, laws.index(law), 0, offset, np.repeat(offset, steps)) for offset in settings["step"]["offsets_um"]]
        for law in settings["move"]["laws"]:
            for speed, steps in zip(settings["move"]["speeds_um_s"], settings["move"]["steps"]):
                trap_um = speed * step_s * np.minimum(np.arange(steps + settings["move"]["hold_steps"]) + 1, steps)
                jobs.append((start, laws.index(law), 1, speed, trap_um))
    longest = max(len(job[4]) for job in jobs)
    job_trap_um = np.full((len(jobs), longest), np.nan)
    for row, job in zip(job_trap_um, jobs):
        row[:len(job[4])] = job[4]
    names = [f"case_{start:03d}_{laws[law]}_{KINDS[kind]}_{value:04.0f}" for start, law, kind, value, _ in jobs]
    np.savez_compressed(out_dir / "PLANS.npz", **plans, from_case=cases, offsets_um=offsets_um, save_every_steps=settings["save_every_steps"],
                        **{name: np.array(values) for name, values in rows.items()},
                        job_start=np.array([job[0] for job in jobs]), job_law=np.array([job[1] for job in jobs]),
                        job_kind=np.array([job[2] for job in jobs]), job_value=np.array([job[3] for job in jobs]),
                        job_steps=np.array([len(job[4]) for job in jobs]), job_trap_um=job_trap_um)
    (out_dir / "PLANS.json").write_text(json.dumps(dict(
        test="whole-cluster drag", cycle_dir=str(cycle_dir), settings=settings, laws=laws, kinds=KINDS, jobs=names, chosen_starts=chosen,
        step_s=step_s, viscosity_Pa_s=viscosity, seconds_weighing=round(time.perf_counter() - began, 1)), indent=1, ensure_ascii=False))
    print(f"{len(cases)} starts weighed, {len(jobs)} jobs ({int(sum(len(job[4]) for job in jobs))} steps) on starts {chosen}")


def one_run(job):
    """一份活：照定好的旋钮一口气算完，每个存下来的时刻量一次，写 measured.npz。返回 (第几份活, 用时)。"""
    site_json, data_dir, out_dir, j = job
    began = time.perf_counter()
    out_dir = Path(out_dir)
    plans, record = np.load(out_dir / "PLANS.npz"), json.loads((out_dir / "PLANS.json").read_text())
    settings = record["settings"]
    scene = Scene(json.loads(Path(site_json).read_text()), Path(data_dir), plans, int(plans["job_start"][j]), settings["trap"])
    steps = int(plans["job_steps"][j])
    several = scene.knobs(plans["job_trap_um"][j, :steps])
    folder = out_dir / "executions" / record["jobs"][j]
    if folder.exists():                                                  # 上一次断在半路的：改名留着，重新算
        folder.rename(folder.with_name(folder.name + "_interrupted"))
    result = execute.one_step(scene.site, scene.folder, int(plans["step"][plans["job_start"][j]]), lambda n, now_m: several, folder,
                              int(plans["save_every_steps"]), steps, None, settings["laws"][record["laws"][plans["job_law"][j]]])
    measured = dict(times_s=np.zeros(0), **{name: np.zeros(0) for name in FRAME})
    if result["done"]:
        outcome = np.load(folder / "outcome.npz")
        radii_m, inside, weights = scene.start["radii_m"], scene.inside, scene.weights
        frames = []
        for now_m in outcome["dense_positions_m"].astype(float):
            centre = weights @ now_m[inside]
            away = now_m[inside] - centre
            linked = cdist(now_m[inside], now_m[inside]) < BODY_LINK_OVER_SUM * (radii_m[inside][:, None] + radii_m[inside][None])
            label = connected_components(csr_matrix(linked), directed=False)[1]
            frames.append(((centre - scene.centre_m) @ scene.axis * 1e6, (centre - scene.centre_m) @ scene.across * 1e6,
                           (centre - scene.centre_m)[2] * 1e6, loosen.DIAMETER * np.sqrt(weights @ (away @ scene.axis) ** 2) * 1e6,
                           loosen.DIAMETER * np.sqrt(weights @ (away @ scene.across) ** 2) * 1e6, np.bincount(label, weights=weights).max()))
        measured = dict(times_s=outcome["dense_times_s"], **dict(zip(FRAME, np.array(frames).T)))
    np.savez_compressed(folder / "measured.npz", done=result["done"], status=result["status"], seconds=result["seconds"], **measured)
    return j, time.perf_counter() - began


def run(site_json, data_dir, out_dir, workers):
    out_dir, workers = Path(out_dir), int(workers)
    plans, names = np.load(out_dir / "PLANS.npz"), json.loads((out_dir / "PLANS.json").read_text())["jobs"]
    for name in execute.SINGLE_THREAD:  # 每份活只用一个线程，要在子进程启动、载入 numpy 之前定好
        os.environ[name] = "1"
    simulate.libraries(json.loads(Path(site_json).read_text()))  # 先在这里编译好，子进程都用缓存
    # 长的先算；已经量完的不再算
    jobs = [(site_json, str(data_dir), str(out_dir), int(j)) for j in np.argsort(-plans["job_steps"], kind="stable")
            if not (out_dir / "executions" / names[j] / "measured.npz").exists()]
    began, seconds = time.perf_counter(), []
    with multiprocessing.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        for j, took in pool.imap_unordered(one_run, jobs):
            seconds.append(took)
            if len(seconds) % 20 == 0 or len(seconds) == len(jobs):
                print(f"{len(seconds)}/{len(jobs)} done, {time.perf_counter() - began:.0f} s", flush=True)
    gather(out_dir, workers=workers, jobs_computed=len(jobs), seconds_wall=round(time.perf_counter() - began, 1), seconds_per_job=[round(v, 1) for v in seconds])


def gather(out_dir, **timing):
    """把已经量完的那些次（executions/*/measured.npz）汇成 OUT_DIR/FOLLOWED.npz、FOLLOWED.json。

    timing：run 交过来的用时那几项（这一回算了几份活、墙上时间）。seconds_simulating = 各份活仿真用时加起来（不管是哪一回算的）。
    """
    out_dir = Path(out_dir)
    plans, record = np.load(out_dir / "PLANS.npz"), json.loads((out_dir / "PLANS.json").read_text())
    names, step_s = record["jobs"], record["step_s"]
    every = [np.load(path) if path.exists() else None for path in (out_dir / "executions" / name / "measured.npz" for name in names)]
    longest = max(len(one["times_s"]) for one in every if one is not None)
    table = {name: np.full((len(names), longest), np.nan) for name in ("times_s", "trap_um") + FRAME}
    have, done = np.array([one is not None for one in every]), np.array([one is not None and bool(one["done"]) for one in every])
    reach_s, share, lag_um = (np.full(len(names), np.nan) for _ in range(3))
    for j, one in enumerate(every):
        if not done[j]:
            continue
        n, times_s, trap_row = len(one["times_s"]), one["times_s"], plans["job_trap_um"][j, :plans["job_steps"][j]]
        for name in ("times_s",) + FRAME:
            table[name][j, :n] = one[name]
        # 每个时刻声阱在哪儿：这一刻所在的那一步的位置（一步的最后一刻还算这一步）
        table["trap_um"][j, :n] = trap_row[np.clip(np.ceil(times_s / step_s - 1e-9).astype(int) - 1, 0, len(trap_row) - 1)]
        along = one["along_um"]
        share[j] = along[-1] / trap_row[-1]
        if KINDS[plans["job_kind"][j]] == "step":
            reached = np.flatnonzero(along >= REACH * trap_row[0])
            if len(reached):                                             # 头一次走到 63 % 的那一刻（在前后两个时刻之间按直线取）
                k = reached[0]
                reach_s[j] = times_s[k - 1] + (times_s[k] - times_s[k - 1]) * (REACH * trap_row[0] - along[k - 1]) / (along[k] - along[k - 1])
        else:
            arrive = np.flatnonzero(trap_row == trap_row[-1])[0] + 1     # 声阱走到头是第几步结束
            lag_um[j] = trap_row[-1] - along[np.argmin(np.abs(times_s - arrive * step_s))]
    np.savez_compressed(out_dir / "FOLLOWED.npz", **{name: plans[name] for name in plans.files}, have=have, done=done, **table,
                        reach_s=reach_s, share=share, lag_um=lag_um)
    (out_dir / "FOLLOWED.json").write_text(json.dumps(dict(
        record, have=int(have.sum()), done=int(done.sum()),
        seconds_simulating=round(sum(float(one["seconds"]) for one in every if one is not None), 1), **timing), indent=1, ensure_ascii=False))
    print(f"{int(have.sum())}/{len(names)} computed, {int(done.sum())} done")


if __name__ == "__main__":
    dict(plan=plan, run=run, gather=gather)[sys.argv[1]](*sys.argv[2:])
