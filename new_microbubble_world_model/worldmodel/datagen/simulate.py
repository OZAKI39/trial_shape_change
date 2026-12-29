"""把一个起始状态和一串旋钮交给仿真器跑完。

用的是仿真器预训练档的积分循环 integration.integrate_pretrain，原样调用：集体耦合（带传播时延）、
编译的接触步（QPALM）、浮力、竖通道四面壁。和仿真器自己的入口 workflows.f10ag.run_pretrain 相比，这里只是
把三样东西换成造样本要的：
    声源     helmet 的 16 片圆片（acoustics.WaterDiscs / gpu.GPUWaterDiscs）
    起始状态  starts.make_start 给的粒子（一组泡一个）
    振动     每个成员泡查共用的大表（vibration.SharedTableResponse），再由仿真器的 GroupedResponse 合成每个粒子的振动

cfg["simulation"] 里另有两项阻力的开关，原样交给仿真器（integration.integrate_pretrain 的说明）：
    cluster_drag     "body" = 整团阻力；"rpy" = 粒子间流体相互影响（2026-12-14 起）；"rpy_bonded" = 另把粘在一起的一块粒子在算水流时
                     当成不变形的一块；"rpy_bonded_turn" = 这一块的转动也按不变形的一块算；不写 = 每个粒子各受各的阻力
    particle_drag    "contact" = 粒子的阻力半径用接触半径（2026-12-14 起；particle_drag_factor = 乘在上面的系数）；不写 = 组内各泡半径之和
旋钮里有 second_tone_Hz（一个数）、second_amplitude_Pa_eq、second_timing_rad（段 × 片）时，那些段同时出第二个音调（2026-12-14 起；
“声阱稳住、同时用低音调弄松”用）：这里另建一份第二音调下的粒子振动交给仿真器，仿真器用第二个力计算对象把两个音调的声力相加
（integration.integrate_pretrain 的说明）。旋钮里没有这几项时和以前逐位相同。
cfg["simulation"] 里写了 adhesion_force_N 时，粘力用它，不用起点记录里的值（2026-12-14 起：预训练里粘力设为 0。重跑以前造的起点时，
起点自己的记录里存的还是按每对泡 6 pN 算出来的值，要靠这一项盖掉）。粘力的作用范围照旧取仿真器策略文件里的 0.2 微米，和粘力大小无关：
"rpy_bonded" 靠它判断哪些粒子算一块。
cfg["simulation"] 里另有两项 2026-12-14 起的运行开关，原样交给仿真器（不写 = 和以前逐位相同）：
    open_ends        true = 粒子走到有壁那一段的尽头时离场：仿真器不再让整条运行停下，而是正常结束这一次计算，摘要的 status 是
                     "PARTICLES_AT_END"，particles_at_end 是到了尽头的粒子在这一次交进去的粒子里的序号；轨迹的最后一个时刻是它们
                     到尽头之前最后算完的那个小步（不一定落在存画面的时刻上）。把它们拿掉接着算是 generate.py 的 in_parts 的事
    wall_strength    通道壁的修正的强弱（一个数；0 或不写 = 不修正）：粘成的每一块的整体运动除以 1 + 强弱 ×（圆管公式的倍数 − 1）
cfg["simulation"] 里可以多写两项给大团加速用的（不写 = 和以前逐位相同）：
    coupling_reuse   {"tolerance": …, "max_iterations": …, "factorisation_cost": …}：粒子之间联立求解不每个小步重新分解，留着旧分解迭代修正
                     （仿真器 forces.KeptFactorisation）；摘要里的 coupling_reuse 是它的记数
    force_threads    泡间距离、泡间力、联立方程组装用几个线程（仿真器说明：结果与线程数无关）
cfg["simulation"] 里写了 contact_candidates 时原样交给仿真器（2026-12-15 起的运行开关；不写 = 和以前逐位相同）：
    contact_candidates   "relative" = 接触步交给求解器的候选对按每对粒子自己的相对位移取（窄名单），解完以后把原来那份宽名单里
                         没交出去的对查一遍，有被压进去的就补进名单重解（仿真器 native/contact_step.cpp）；每个小步的记录里多两个数：
                         solver_candidate_count（最后一次求解交给求解器的对数）、candidate_refill_rounds（补了几轮）
cfg["simulation"] 里写了 keep_step_records: true 时，仿真器每个小步的记录（sim/STEP_RECORDS.json）留着不删（对照用；平时只留平均用时）。
cfg["simulation"] 里或者站点设置 site 里写了 group_solve: "gpu" 时（2026-12-24 起的运行开关，README 第 61 节的小测试；都不写 = 在处理器上算，
和以前逐位相同）：每组泡组内联立解的那一步放到这台机器的显卡（site["device"]）上算（仿真器 gpu.GPUGroupSolve），和处理器上算的只差舍入。
写在站点设置里 = 用这份站点设置的运行都这样算，运行自己的配置不变——从已有的存档接着算的运行（读档分叉、闭环）要用这一种写法：
存档只认配置没变的运行（generate.identity），而“在哪里算”和声场一样（site["field"]）不算进配置。两处都写了时用运行自己配置里的。
cfg["simulation"] 里写了 tilt_deg 时（2026-12-28 起的运行开关，README 第 65 节；不写 = 芯片平放，和以前逐位相同）：芯片绕横跨通道的
那条轴（x）斜过这么多度，浮力的方向从 +z 变成（0, sin, cos）——正的角度让浮力多出一个沿竖通道正方向（+y）的分量；通道、壁、声场都
还在芯片自己的坐标里。原样交给仿真器（任务的 up_direction，仿真器 forces.CPUForces 的同名参数）；0 度就是平放。
另写了 tilt_toward_deg 时（2026-12-28 起，README 第 70 节；不写 = 上面的沿竖通道斜，和加这一项之前逐位相同）：芯片朝任意方向斜，
这个数是浮力沿芯片平面的那个分量（“推力”）在芯片平面里朝哪——从 +x（横跨通道）起逆时针的角度，90 = 沿竖通道往前（+y）；
浮力的方向是（sin 坡度 · cos 这个角, sin 坡度 · sin 这个角, cos 坡度）。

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


def up_direction(sim):
    """浮力的方向（“上”在芯片坐标里的单位向量）：芯片斜过 sim["tilt_deg"] 度；没写 tilt_toward_deg 时绕横跨通道的那条轴斜，
    写了就朝它说的方向斜（见本文件开头）。"""
    tilt = np.radians(sim["tilt_deg"])
    if "tilt_toward_deg" not in sim:
        return [0.0, float(np.sin(tilt)), float(np.cos(tilt))]
    toward = np.radians(sim["tilt_toward_deg"])
    return [float(np.sin(tilt) * np.cos(toward)), float(np.sin(tilt) * np.sin(toward)), float(np.cos(tilt))]


def particle_response(site, sim, start, source, physics):
    """每个粒子（一组泡）的振动：成员泡各查共用的大表，组内的泡互相影响，合成一个粒子的振动（仿真器的 GroupedResponse）。
    source：这个音调下的声源（acoustics.WaterDiscs），只用它的音调和波数。sim 或 site 里写了 group_solve: "gpu" 时组内联立在显卡上算。"""
    members = SharedTableResponse(site["table_dir"], start["member_radii_m"], source.frequency)
    sound_speed_m_s = 2 * np.pi * source.frequency / source.k if sim["propagation_delay"] else None
    return GroupedResponse(members, start["member_group"], np.arange(len(start["member_radii_m"])),
                           start["member_positions_m"], physics.density_kg_m3, sound_speed_m_s,
                           device=site["device"] if sim.get("group_solve", site.get("group_solve")) == "gpu" else None)


def force_model(site, cfg, discs, start, adhesion_force_N, tone_Hz):
    """仿真器在一条运行里算力用的那个对象（forces.CPUForces），停在音调 tone_Hz 上。不推进时间。

    各项设置和 run 交给积分循环（integration.integrate_pretrain 里建 CPUForces 的那一处）的相同：集体耦合、传播时延、
    粘力、浮力、声场在哪里算。用法同积分循环：control(声源幅值, 先后) 定旋钮，再给它粒子位置，它交出这一刻每个粒子受的
    各项力；换音调用 set_frequency(helmet.sound_source(discs, 新音调, site["field"], site["device"]))。
    """
    sim = cfg["simulation"]
    adhesion_force_N = sim.get("adhesion_force_N", adhesion_force_N)   # 设置里写了就用设置里的，没有才用起点记录里的
    policy = f10ag.load_pretrain_policy(Path(site["simulator_root"]))
    host = WaterDiscs(discs, tone_Hz)
    physics = Physics(frequency_Hz=tone_Hz)
    return CPUForces(particle_response(site, sim, start, host, physics), physics,
                     helmet.sound_source(discs, tone_Hz, site["field"], site["device"]), sim["coupling"], policy["singular_guard"],
                     wavenumber_rad_m=host.k if sim["propagation_delay"] else 0.0, adhesion_force_N=adhesion_force_N,
                     adhesion_range_m=policy["adhesion"]["range_m"], pair_library=libraries(site)[1], radii_m=start["radii_m"],
                     gravity_m_s2=policy["gravity_m_s2"] if sim["buoyancy"] else 0.0, threads=sim.get("force_threads", 1),
                     coupling_reuse=sim.get("coupling_reuse"), **(dict(up_direction=up_direction(sim)) if "tilt_deg" in sim else {}))


def remaining(start, here, positions_m):
    """起始状态里只留还在场的粒子，交给 run 接着算。here：每个粒子还在不在场（bool）；positions_m：留下的粒子此刻的位置。
    只含 run 用到的几项；粒子重新从 0 编号，成员泡跟着各自的粒子留下或拿掉。"""
    kept = here[start["member_group"]]
    return dict(positions_m=positions_m, radii_m=start["radii_m"][here], member_group=(np.cumsum(here) - 1)[start["member_group"][kept]],
                member_radii_m=start["member_radii_m"][kept], member_positions_m=start["member_positions_m"][kept])


def run(site, cfg, cavity, discs, start, adhesion_force_N, knobs, out_dir, name, fixed_step_s=None):
    """跑一条运行。仿真器的输出写在 out_dir/sim。
    fixed_step_s：这一次用的仿真小步长（秒）；不写 = 配置里的 simulation.fixed_step_s。存位置的间隔不跟着变，
    仍是配置里的 save_every_steps × fixed_step_s（generate.py 的 in_parts 用更短的小步重算一步时用）。

    返回 (times_s, positions_m, summary)：存下来的各时刻、各时刻每个粒子的位置（帧 × 粒子 × 3）、这条运行的摘要
    （是否跑完、停下的原因、每个仿真小步各部分平均用了几毫秒；contact_rows：接触步每个小步平均的候选对数 candidates、交给求解器
    的对数 solver、真正顶着的对数 active，和一共补了几轮 refill_rounds；开了 open_ends 时另有 particles_at_end）。
    """
    root = Path(site["simulator_root"])
    sim = cfg["simulation"]
    adhesion_force_N = sim.get("adhesion_force_N", adhesion_force_N)   # 设置里写了就用设置里的，没有才用起点记录里的
    policy = f10ag.load_pretrain_policy(root)
    policy["stepping"] = dict(policy["stepping"], fixed_step_s=fixed_step_s or sim["fixed_step_s"], budget_s=sim["budget_s"])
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
        task["cluster_drag"] = sim["cluster_drag"]      # "body"、"rpy"、"rpy_bonded"、"rpy_bonded_turn"（见本文件开头）
    for key in ("particle_drag", "particle_drag_factor"):  # 粒子的阻力半径用接触半径（仿真器 2026-12-14 起的运行开关；不写 = 组内各泡半径之和）
        if key in sim:
            task[key] = sim[key]
    for key in ("open_ends", "wall_strength"):  # 粒子到尽头时离场、通道壁的修正（仿真器 2026-12-14 起的运行开关；不写 = 和以前逐位相同）
        if key in sim:
            task[key] = sim[key]
    if "coupling_reuse" in sim:  # 给大团加速用的“旧分解 + 迭代修正”（仿真器的运行开关；不写 = 每个小步都重新分解，和以前逐位相同）
        task["coupling_reuse"] = sim["coupling_reuse"]
    if "contact_candidates" in sim:  # 接触步交给求解器的候选对怎么取（仿真器 2026-12-15 起的运行开关；不写 = 和以前逐位相同）
        task["contact_candidates"] = sim["contact_candidates"]
    if "group_solve" in sim or "group_solve" in site:  # 组内联立在哪里算（2026-12-24 起的运行开关；只是记进任务，仿真器的积分循环不读它）
        task["group_solve"] = sim.get("group_solve", site.get("group_solve"))
    if "tilt_deg" in sim:  # 芯片斜放：浮力的方向（仿真器 2026-12-28 起的运行开关；不写 = 平放，和以前逐位相同）
        task["up_direction"] = up_direction(sim)
    context.response = particle_response(site, sim, start, source, context.physics)
    second = {}
    if "second_tone_Hz" in knobs:  # 有的段同时出第二个音调（仿真器 2026-12-14 起的运行开关；旋钮里没有它 = 和以前逐位相同）
        task["second_frequency_Hz"] = float(knobs["second_tone_Hz"])
        second = dict(second_response=particle_response(site, sim, start, WaterDiscs(discs, task["second_frequency_Hz"]),
                                                        Physics(frequency_Hz=task["second_frequency_Hz"])))
    # 一个粒子的阻力半径 = 组内各泡半径之和（与仿真器的分组运行相同）；任务里写了 particle_drag = contact 时仿真器不用它
    drag_radii_m = np.bincount(start["member_group"], weights=start["member_radii_m"], minlength=len(start["radii_m"]))
    sim_dir = Path(out_dir) / "sim"
    result = integrate_pretrain(task, context, start["positions_m"], start["radii_m"], segments, policy, sim_dir,
                                identity(root), drag_radii_m, **second)
    stats = context.response.stats()
    context.response.close()
    for response in second.values():
        response.close()

    with h5py.File(sim_dir / "trajectory.h5") as f5:
        times_s, positions_m = f5["time_s"][()], f5["positions_m"][()]
    # 每步记录（几万行）只留平均用时，原文件删掉以免占盘（配置里写了 keep_step_records 时留着）；仿真器的 SUMMARY.json 和轨迹都留着
    records = json.loads((sim_dir / "STEP_RECORDS.json").read_text())
    if not sim.get("keep_step_records"):
        (sim_dir / "STEP_RECORDS.json").unlink()
    parts = sorted({key for row in records for key in row["force_parts"]})
    step_ms = {} if not records else dict(  # 第一个小步就停下的运行没有记录
        forces=1e3 * float(np.mean([row["forces_s"] for row in records])),
        contact=1e3 * float(np.mean([row["contact_s"] for row in records])),
        **{key[:-2]: 1e3 * float(np.mean([row["force_parts"].get(key, 0.0) for row in records])) for key in parts})
    # 接触步每个小步平均：宽名单里的候选对数、交给求解器的对数、真正顶着的对数；这一次计算里一共补了几轮（见本文件开头 contact_candidates）
    contact_rows = {} if not records else dict(
        candidates=float(np.mean([row["candidate_count"] for row in records])),
        solver=float(np.mean([row["solver_candidate_count"] for row in records])),
        active=float(np.mean([row["active_count"] for row in records])),
        refill_rounds=int(sum(row["candidate_refill_rounds"] for row in records)))
    summary = dict(status=result["status"], reason=result["reason"], completed_s=result["completed_s"],
                   requested_s=result["requested_s"], accepted_steps=result["accepted_steps"], wall_s=result["wall_s"],
                   step_ms=step_ms, min_collective_singular_value=result["min_collective_singular_value"],
                   steps_failing_gates=result["steps_failing_gates"], response=stats, coupling_reuse=result["coupling_reuse"],
                   contact_rows=contact_rows)
    if "particles_at_end" in result:
        summary["particles_at_end"] = result["particles_at_end"]
    return times_s, positions_m, summary
