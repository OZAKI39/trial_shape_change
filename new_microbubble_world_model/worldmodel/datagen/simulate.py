"""把一个起始状态和一串旋钮交给仿真器跑完。

用的是仿真器预训练档的积分循环 integration.integrate_pretrain，原样调用：集体耦合（带传播时延）、
编译的接触步（QPALM）、浮力、竖通道四面壁。和仿真器自己的入口 workflows.f10ag.run_pretrain 相比，这里只是
把三样东西换成造样本要的：
    声源     helmet 的 16 片圆片（acoustics.WaterDiscs / gpu.GPUWaterDiscs）
    起始状态  starts.make_start 给的粒子（一组泡一个）
    振动     每个成员泡查共用的大表（vibration.SharedTableResponse），再由仿真器的 GroupedResponse 合成每个粒子的振动

cfg["simulation"] 里可以多写两项给大团加速用的（不写 = 和以前逐位相同）：
    coupling_reuse   {"tolerance": …, "max_iterations": …, "factorisation_cost": …}：粒子之间联立求解不每个小步重新分解，留着旧分解迭代修正
                     （仿真器 forces.KeptFactorisation）；摘要里的 coupling_reuse 是它的记数
    force_threads    泡间距离、泡间力、联立方程组装用几个线程（仿真器说明：结果与线程数无关）

force_model 不推进时间：交出仿真器在一条运行里算力用的那个对象（设置同 run），给它粒子位置就得到这一刻每个粒子受的力。
"""

import json
from pathlib import Path

import h5py
import numpy as np

import workflows.f10ag as f10ag
from microbubble.acoustics import WaterDiscs
from microbubble.bubble_response import GroupedResponse
from microbubble.contact import cached_contact_library
from microbubble.forces import CPUForces, cached_pair_forces_library
from microbubble.integration import integrate_pretrain
from microbubble.io import identity
from microbubble.parameters import Physics

from . import helmet
from .vibration import SharedTableResponse


def libraries(site):
    """仿真器的两个编译库（接触步、泡间力）的文件路径。第一次调用时编译，之后直接用缓存。
    缓存记录里的路径可能是相对仿真器根目录写的，这里都接到根目录上。"""
    root = Path(site["simulator_root"])
    contact = cached_contact_library(site["daqp_dir"], root / "build" / "contact", qpalm_dir=site["qpalm_dir"])
    pairs = cached_pair_forces_library(root / "build" / "pair_forces")
    return str(root / contact["library"]), str(root / pairs["library"])


def particle_response(site, sim, start, source, physics):
    """每个粒子（一组泡）的振动：成员泡各查共用的大表，组内的泡互相影响，合成一个粒子的振动（仿真器的 GroupedResponse）。
    source：这个音调下的声源（acoustics.WaterDiscs），只用它的音调和波数。"""
    members = SharedTableResponse(site["table_dir"], start["member_radii_m"], source.frequency)
    sound_speed_m_s = 2 * np.pi * source.frequency / source.k if sim["propagation_delay"] else None
    return GroupedResponse(members, start["member_group"], np.arange(len(start["member_radii_m"])),
                           start["member_positions_m"], physics.density_kg_m3, sound_speed_m_s)


def force_model(site, cfg, discs, start, adhesion_force_N, tone_Hz):
    """仿真器在一条运行里算力用的那个对象（forces.CPUForces），停在音调 tone_Hz 上。不推进时间。

    各项设置和 run 交给积分循环（integration.integrate_pretrain 里建 CPUForces 的那一处）的相同：集体耦合、传播时延、
    粘力、浮力、声场在哪里算。用法同积分循环：control(声源幅值, 先后) 定旋钮，再给它粒子位置，它交出这一刻每个粒子受的
    各项力；换音调用 set_frequency(helmet.sound_source(discs, 新音调, site["field"], site["device"]))。
    """
    sim = cfg["simulation"]
    policy = f10ag.load_pretrain_policy(Path(site["simulator_root"]))
    host = WaterDiscs(discs, tone_Hz)
    physics = Physics(frequency_Hz=tone_Hz)
    return CPUForces(particle_response(site, sim, start, host, physics), physics,
                     helmet.sound_source(discs, tone_Hz, site["field"], site["device"]), sim["coupling"], policy["singular_guard"],
                     wavenumber_rad_m=host.k if sim["propagation_delay"] else 0.0, adhesion_force_N=adhesion_force_N,
                     adhesion_range_m=policy["adhesion"]["range_m"], pair_library=libraries(site)[1], radii_m=start["radii_m"],
                     gravity_m_s2=policy["gravity_m_s2"] if sim["buoyancy"] else 0.0, threads=sim.get("force_threads", 1),
                     coupling_reuse=sim.get("coupling_reuse"))


def run(site, cfg, cavity, discs, start, adhesion_force_N, knobs, out_dir, name):
    """跑一条运行。仿真器的输出写在 out_dir/sim。

    返回 (times_s, positions_m, summary)：存下来的各时刻、各时刻每个粒子的位置（帧 × 粒子 × 3）、这条运行的摘要
    （是否跑完、停下的原因、每个仿真小步各部分平均用了几毫秒）。
    """
    root = Path(site["simulator_root"])
    sim = cfg["simulation"]
    policy = f10ag.load_pretrain_policy(root)
    policy["stepping"] = dict(policy["stepping"], fixed_step_s=sim["fixed_step_s"], budget_s=sim["budget_s"])
    segments = helmet.segments(knobs)
    first_tone_Hz = segments[0]["frequency_Hz"]
    source = WaterDiscs(discs, first_tone_Hz)
    context = f10ag.Context(physics=Physics(frequency_Hz=first_tone_Hz), response=None, cavity=cavity, discs=source, device="cpu")
    contact, pairs = libraries(site)
    task = dict(
        id=name, duration=float(knobs["duration_s"].sum()), variant="FIXED_STEP",
        coupling=sim["coupling"], propagation_delay=sim["propagation_delay"],
        field=site["field"], device=site["device"], response="shared_table", group_response="members",
        contact="compiled", contact_qp_solver=sim["contact_qp_solver"], contact_library=contact,
        pair_library=pairs, force_threads=sim.get("force_threads", 1), buoyancy=sim["buoyancy"], walls=sim["walls"],
        save_interval_s=sim["save_every_steps"] * sim["fixed_step_s"],
        adhesion_force_N=adhesion_force_N, adhesion_range_m=policy["adhesion"]["range_m"],
    )
    if "cluster_drag" in sim:  # 整团阻力（仿真器的运行开关；configs/generator.json 从 2026-12-13 起开着，配置里不写 = 每个粒子各受各的阻力）
        task["cluster_drag"] = sim["cluster_drag"]
    if "coupling_reuse" in sim:  # 给大团加速用的“旧分解 + 迭代修正”（仿真器的运行开关；不写 = 每个小步都重新分解，和以前逐位相同）
        task["coupling_reuse"] = sim["coupling_reuse"]
    context.response = particle_response(site, sim, start, source, context.physics)
    # 一个粒子的阻力半径 = 组内各泡半径之和（与仿真器的分组运行相同）
    drag_radii_m = np.bincount(start["member_group"], weights=start["member_radii_m"], minlength=len(start["radii_m"]))
    sim_dir = Path(out_dir) / "sim"
    result = integrate_pretrain(task, context, start["positions_m"], start["radii_m"], segments, policy, sim_dir,
                                identity(root), drag_radii_m)
    stats = context.response.stats()
    context.response.close()

    with h5py.File(sim_dir / "trajectory.h5") as f5:
        times_s, positions_m = f5["time_s"][()], f5["positions_m"][()]
    # 每步记录（几万行）只留平均用时，原文件删掉以免占盘；仿真器的 SUMMARY.json 和轨迹都留着
    records = json.loads((sim_dir / "STEP_RECORDS.json").read_text())
    (sim_dir / "STEP_RECORDS.json").unlink()
    parts = sorted({key for row in records for key in row["force_parts"]})
    step_ms = {} if not records else dict(  # 第一个小步就停下的运行没有记录
        forces=1e3 * float(np.mean([row["forces_s"] for row in records])),
        contact=1e3 * float(np.mean([row["contact_s"] for row in records])),
        **{key[:-2]: 1e3 * float(np.mean([row["force_parts"].get(key, 0.0) for row in records])) for key in parts})
    summary = dict(status=result["status"], reason=result["reason"], completed_s=result["completed_s"],
                   requested_s=result["requested_s"], accepted_steps=result["accepted_steps"], wall_s=result["wall_s"],
                   step_ms=step_ms, min_collective_singular_value=result["min_collective_singular_value"],
                   steps_failing_gates=result["steps_failing_gates"], response=stats, coupling_reuse=result["coupling_reuse"])
    return times_s, positions_m, summary
