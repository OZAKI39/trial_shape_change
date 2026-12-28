"""
Time integration of the pretraining tier (integrate_pretrain).
"""

import time, traceback, resource, json
from pathlib import Path
import numpy as np, h5py
from .analysis import endpoint
from .contact import sparse_sequential_step
from .hydrodynamics import sparse_resistance, body_drag_force, interaction_force
from .io import write, sha, clean


PRETRAIN_LABELS = [
    "PRETRAIN_TIER",
    "NUMERICAL_TOLERANCES_RELAXED_TO_OBSERVATION_SCALE",
    "NO_WALL_CONTACT_MODEL",
]


def integrate_pretrain(t, c, initial, radii_m, segments, policy, out, ident, drag_radii_m=None, second_response=None):
    """
    在给定气泡初始位置、每个泡的半径 radii_m（2026-11-07 起泡大小不一）、分段控制序列（segments，每一段有振幅、相位）、物理上下文 c、策略 policy 下，
    自适应时间步推进气泡位置，计算声场作用力、气泡耦合、接触约束，保存轨迹，输出运行摘要
    预训练层特点：力的计算默认在 CPU；用稀疏接触求解；
    步长是固定步长 dt，每个控制段切成整数个等长小步，每步都接受，不再作废、减半、记忆失败步长，也不再在一步内重新线性化
    drag_radii_m（2026-12-06 起，分组前后对比）：一个粒子代表一组泡时，决定它阻力的半径（组内各泡半径之和；
    逐泡模型里每个泡各有自己的阻力，一组泡一起动时阻力是它们的和），radii_m 仍是接触用的半径。None：阻力按 radii_m，与以前相同。
    整团阻力（2026-12-13 起，验证测试用的运行开关，任务里写 "cluster_drag": "body" 才开，不写与以前相同）：连在一起的每一块粒子，
    整块的平移按一个实心球受的阻力算（hydrodynamics.body_drag_force），块内粒子之间的相对运动照旧。
    粒子间流体相互影响（2026-12-14 起的运行开关，任务里写 "cluster_drag": "rpy" 才开）：每个粒子没有接触时的速度按
    Rotne–Prager–Yamakawa 公式由全部粒子受的力算出（hydrodynamics.interaction_force），不分块；整团平移和团内变形用同一套算法。
    写 "cluster_drag": "rpy_bonded" 时另加一条：表面相隔不到粘力作用范围（adhesion_range_m）的粒子算粘在一起，粘成的一块在算水流时
    当成不变形的一块：只有整块受的合力带起水流（按各粒子自己的阻力分到块内每个粒子上；块内互相抵消的力，比如粘力、声阱里
    一边往里挤一边往外推的那一份，不带起水流），算出来的附加力也整块加起来、再按各粒子自己的阻力分回去，于是整块多出同一个
    速度，块内粒子之间的相对运动和不开这个开关时一样（接触、粘力顶住的受力平衡不该带起水流；不加这一条时压实的团在声阱下
    会像一滴水那样流开，不出声时还会被粘力带着自己漂）。这时壁也按块处理：块里有粒子贴着某面壁时，整块受的合力里指向这面壁的
    那一份由壁顶住，不拿去算水流（粒子仍按自己的阻力受这份力），整块多出来的速度里指向这面壁的那一份也不加（不加这一条时，
    靠浮力贴在通道顶上的团会被放大了的浮力压扁）。
    写 "cluster_drag": "rpy_bonded_turn" 时（2026-12-14 起）再加一条：粘成的一块的转动也按不变形的一块算。上一条只把整块的平移
    改成了一整块的，转动仍是每个粒子各按自己的阻力（27 个压实的团上，绕竖直轴的转动只有按一整块算的 0.12–0.32 倍）。这一条下，
    三个以上粒子的块里，带起水流的力取“各粒子自己的力 ÷ 自己的阻力”在块内拟合成“平移 + 转动”以后再乘回阻力（块受的力矩也带起
    水流），算出来的速度也在块内拟合成“平移 + 转动”；靠着一面壁的块只保留绕这面壁法线的转动，靠着两面以上的不转
    （hydrodynamics.interaction_force 的 turning）。
    写了 "rpy_bonded" 或 "rpy_bonded_turn" 而任务里的 adhesion_range_m 缺失或不大于 0 时报错：这时没有粒子算粘在一起，
    算出来的其实是不分块的 "rpy"（粘力大小可以是 0，范围不能缺）。
    粒子的阻力半径（2026-12-14 起的运行开关 "particle_drag"）："members"（默认，不写也是它）= 交进来的 drag_radii_m（组内各泡半径之和）；
    "contact" = 接触半径 radii_m 乘 "particle_drag_factor"（默认 1；留给以后按实验校正），这时不用 drag_radii_m。挤在一起的一组泡，
    水从外面绕过去、不从缝里穿过。开了以后“分组前后时间尺度一致”不再成立，和逐泡的对照运行不可比（运行标签里写着）。
    旧分解 + 迭代修正（2026-12-13 起，给大团加速用的运行开关，任务里写 "coupling_reuse": {"tolerance": …, "max_iterations": …, "factorisation_cost": …}
    才开，不写与以前逐位相同）：集体耦合的联立方程不每步重新分解（forces.KeptFactorisation）；运行摘要里多一项 coupling_reuse
    （用旧分解解出来的步数、迭代次数、重新分解的次数）。
    第二个音调（2026-12-14 起的运行开关；交进 second_response、任务里写 "second_frequency_Hz" 才开，不交与以前逐位相同）：两个不同音调的
    声力按时间平均后可以相加（泡的振动是线性时严格成立；外壳非线性时是近似）。整条运行有一个固定的第二音调；某一段里写了
    "second_amplitude_Pa_equivalent"、"second_phase_rad" 时，这一段的每个小步用第二个 CPUForces 对象（一直停在第二音调上，
    振动查 second_response，自己留着声场）再算一次声力（主声力 + 泡间声力；粘力、浮力只在第一个对象里算一次），两份相加后
    再进整团阻力 / 粒子间流体相互影响和接触步。这些段里力的计算量约翻倍。没有做的：两个音调的声压加起来以后泡的振动幅度
    变大带来的非线性（两个音调各查各的表）。
    通道壁的修正（2026-12-14 起的运行开关，任务里写 "wall_strength": 一个大于 0 的数才开，不写或写 0 与以前逐位相同；只能和
    "rpy_bonded"、"rpy_bonded_turn" 一起用）：粒子间流体相互影响是按没有壁的水算的，通道只有 150 微米高，团越大壁挡得越多。
    开了以后，粘成的每一块的整体运动（平移；"rpy_bonded_turn" 时连同转动）除以 1 + wall_strength ×（K − 1），K 是“球在圆管正中”
    的阻力倍数（Haberman 和 Sayre 1958；hydrodynamics.tube_factor），直径比 = 这一块的直径 ÷ 竖通道的高，封顶 10；块内粒子之间的
    相对运动不变。圆管公式只用来给出“随块的大小怎么变”，强弱 wall_strength 由调用的一方定（1 = 圆管公式的估计）。
    两端开口（2026-12-14 起的运行开关，任务里写 "open_ends": true 才开，不写与以前逐位相同；只能和 "walls": "trunk" 一起用）：
    有壁那一段的两头本来是开口（一头是端口，一头通往支路）。不开时，有粒子的表面离任一端不到保护距离，整条运行报
    PRETRAIN_WALL_GUARD 停下。开了以后不报错：这一次计算在这个小步之前正常结束（这个小步不接受，轨迹里最后一个时刻是它之前
    已接受的状态），status 是 "PARTICLES_AT_END"，摘要里的 particles_at_end 是这个小步里到了尽头的粒子的编号。调用的一方把这些
    粒子拿掉、用剩下的粒子接着算（世界模型工程的 datagen/generate.py）；小步循环里不增减粒子。
    浮力的方向（2026-12-28 起的运行开关，任务里写 "up_direction": [x, y, z] 才起作用，不写 = +z，与以前逐位相同）：“上”在本程序
    坐标里的单位向量，开了浮力（"buoyancy": true）时每个泡的浮力沿它（forces.CPUForces 的 up_direction）。芯片斜放时用：
    通道和壁仍在原来的坐标里，只有浮力多出一个沿通道的分量。
    接触步的候选对按每对粒子的相对位移取（2026-12-15 起的运行开关，任务里写 "contact_candidates": "relative" 才开，不写与以前
    逐位相同；只用于 C++ 版接触步）：接触步挑“这一小步里可能碰上”的对时，范围是按全场走得最快的那个粒子定的，低音调的步里一个
    粒子走得快，所有的对都跟着放宽，候选对是真正顶着的对的几十倍，求解器都要处理。开了以后，这份宽名单照旧找、照旧用来做各道
    检查，但交给求解器的只是其中按这一对自己的相对位移可能碰上的对（中心距离 ≤ 两个半径之和 + 两个粒子自由位移之差的大小 +
    0.5 R；壁：间隙 ≤ 这个粒子自由位移的大小 + 0.5 R）；解完以后把宽名单里没交出去的每一对照同一个线性化的约束查一遍，有被压
    进去的（超过接触步判断“约束满足”的容差）就补进名单、从刚才的解接着解，最多补 3 轮，还有就退回整份宽名单（即不开时的做法）。
    接触步解的是只有一个解的问题，所以结果和不开时只差求解器的精度。每个小步的记录多两个数：solver_candidate_count（最后一次
    求解交给求解器的对数，这个小步没有解二次规划时是 0）、candidate_refill_rounds（补了几轮）。
    """
    from dataclasses import replace

    from scipy.spatial import cKDTree
    from .forces import CPUForces
    from .acoustics import WaterSquares

    # 入口参数、导入、声场模式分支选择
    begin = time.perf_counter()
    field = t["field"]
    discs, field_device = c.discs, "cpu"        # 默认值先设成 CPU，用 GPU 时再改

    # field 声场计算模式
    # direct：      CPU 上用 FNM 实时积分圆盘声源声场；
    # direct_gpu：  GPU 上 GPUWaterDiscs + FNM 实时积分，就是你最早看到的那套 Warp FNM 内核。
    # 注意：不管 direct 还是 direct_gpu，都只是声场计算设备；
    # 预训练的主体动力学循环、接触求解依然跑在 CPU 上，注释写了 CPU forces。
    if field not in ("direct", "direct_gpu"):
        raise ValueError("PRETRAIN field must be 'direct' or 'direct_gpu'")
    if field == "direct_gpu":
        from .gpu import GPUWaterDiscs, GPUWaterSquares

        # 声源形状随芯片：旧芯片是圆片（WaterDiscs），Y 形通道芯片是方片（WaterSquares）；GPU 版本对应
        gpu_sources = GPUWaterSquares if isinstance(c.discs, WaterSquares) else GPUWaterDiscs

        # 按当前频率选积分点数。声场的算法（FNM）是把每枚 PZT 圆片表面分成许多点做数值积分，
        # 频率越高，波长越短，需要的点越多才算得准
        # 5 MHz 以下用 96；10 MHz 以下用 192；超过 10 MHz 报错，因为那里没检查过精度
        order = c.discs.quadrature_order(c.discs.frequency)
        discs = gpu_sources(c.discs, order, t.get("device", "cuda:0"))

        # 在显卡上建一个 GPU 版的圆片声场模型
        field_device = f"{discs.device.alias} ({discs.device.name})"

    def disc_model(frequency_Hz):
        # 换频率时，按新频率重新建一个圆片声场模型，而且放在和原来相同的设备上（CPU 或 GPU）
        # 圆片声场模型里只有频率会改变"声场长什么样"，其他参数只是改变"每枚圆片推得多大力、相位差多少"
        sound_speed = 2 * np.pi * c.discs.frequency / c.discs.k
        host = type(c.discs)(c.discs.elements, frequency_Hz, sound_speed)
        if field == "direct_gpu":
            order = host.quadrature_order(frequency_Hz)
            return gpu_sources(host, order, t.get("device", "cuda:0"))
        return host

    from .contact import CompiledContactStep, DaqpQP
    # "compiled"（C++ 版）或 "python"（Python 版）
    contact = t["contact"]
    # 有约束的二次规划用哪个求解器："daqp"、"osqp"、"proxqp"（2026-11-12 起）或 "qpalm"（2026-11-14 起，2026-11-15 起是策略默认），
    # 后三个只用于 C++ 版；任务里没写时用策略默认值
    qp_solver = t.get("contact_qp_solver", policy["contact_qp_solver"])
    if contact == "compiled":
        # 通道壁（2026-11-13 起）：walls 为 "trunk" 时主干四面壁作为硬接触
        walls = c.cavity.lumen.trunk_walls() if t.get("walls") == "trunk" else None
        # 接触步交给求解器的候选对（2026-12-15 起的运行开关）：任务里写 "contact_candidates": "relative" 时只交窄名单
        solver = compiled_contact = CompiledContactStep(t["contact_library"], policy, qp_solver, walls,
                                                        t.get("contact_candidates") == "relative")
    else:
        compiled_contact = walls = None
        solver = qp = DaqpQP(t["contact_library"], policy["daqp"]["iteration_limit"])

    # 初始化气泡状态、物理常数
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    cfg = policy["stepping"]
    # R：参考半径（中位半径 1.78 µm），接触步里位移和阻力的单位；radii：每个泡自己的半径
    R = c.physics.radius_m
    radii = np.asarray(radii_m, dtype=float)
    drag_radii = None if drag_radii_m is None else np.asarray(drag_radii_m, dtype=float)
    particle_drag = t.get("particle_drag", "members")
    if particle_drag not in ("members", "contact"):
        raise ValueError("PRETRAIN particle_drag must be 'members' or 'contact'")
    if particle_drag == "contact":
        # 阻力半径 = 接触半径 × 系数；系数是 1 时和“没有分组”走同一条路（drag_radii = None）
        factor = t.get("particle_drag_factor", 1.0)
        drag_radii = None if factor == 1.0 else factor * radii
    zeta = 6 * np.pi * c.physics.viscosity_Pa_s * R
    x = np.asarray(initial, dtype=float).copy()
    start = x.copy()

    # 初始化 CPUForces（力计算器）
    forces = CPUForces(
        c.response,
        c.physics,
        discs,
        t["coupling"],
        policy["singular_guard"],
        wavenumber_rad_m=c.discs.k if t.get("propagation_delay") else 0.0,
        adhesion_force_N=t.get("adhesion_force_N", 0.0),
        adhesion_range_m=t.get("adhesion_range_m", 0.0),
        pair_library=t["pair_library"],
        radii_m=radii,
        gravity_m_s2=policy["gravity_m_s2"] if t.get("buoyancy") else 0.0,  # 浮力（2026-11-13 起）
        up_direction=t.get("up_direction", (0.0, 0.0, 1.0)),  # 浮力的方向（2026-12-28 起的运行开关；不写 = +z，和以前逐位相同）
        threads=t["force_threads"],  # 泡间距离、F2、M 组装的线程数（2026-11-15 起）
        coupling_reuse=t.get("coupling_reuse"),  # 集体耦合的“旧分解 + 迭代修正”（2026-12-13 起；不写 = 每步重新分解）
    )

    # 第二个音调的力计算器（不交 second_response 时没有它，下面循环里那一句也不执行）
    second_forces = None
    if second_response is not None:
        second_Hz = float(t["second_frequency_Hz"])
        second_forces = CPUForces(
            second_response,
            replace(c.physics, frequency_Hz=second_Hz),
            disc_model(second_Hz),
            t["coupling"],
            policy["singular_guard"],
            wavenumber_rad_m=c.discs.k * second_Hz / c.discs.frequency if t.get("propagation_delay") else 0.0,
            pair_library=t["pair_library"],
            radii_m=radii,
            threads=t["force_threads"],
            coupling_reuse=t.get("coupling_reuse"),
        )

    # 保存时刻、边界、步长控制参数
    labels = ident["labels"] + PRETRAIN_LABELS
    if second_forces is not None:
        labels = labels + ["SECOND_TONE_FORCES_ADDED"]
    if t.get("adhesion_force_N", 0.0) > 0:
        labels = labels + ["PHENOMENOLOGICAL_ADHESION"]
    body_drag = t.get("cluster_drag") == "body"
    if body_drag:
        labels = labels + ["CLUSTER_BODY_DRAG"]
    flow_coupling = t.get("cluster_drag") in ("rpy", "rpy_bonded", "rpy_bonded_turn")
    bonded_blocks = t.get("cluster_drag") in ("rpy_bonded", "rpy_bonded_turn")
    block_turning = t.get("cluster_drag") == "rpy_bonded_turn"      # 粘成的一块的转动也按不变形的一块算
    bond_gap = t.get("adhesion_range_m", 0.0) if bonded_blocks else None   # 粘在一起的粒子算一块
    if bonded_blocks and not bond_gap > 0:
        # 范围是 0 时没有粒子算粘在一起，会悄悄退化成不分块的 "rpy"（它在压实的团上不能用）
        raise ValueError(f"PRETRAIN cluster_drag '{t['cluster_drag']}' needs adhesion_range_m > 0")
    if flow_coupling:
        labels = labels + ["PARTICLE_FLOW_COUPLING_RPY" if bond_gap is None else "PARTICLE_FLOW_COUPLING_RPY_RIGID_BONDED_BLOCKS"]
    if block_turning:
        labels = labels + ["BONDED_BLOCKS_TURN_AS_RIGID_BODIES"]
    if particle_drag == "contact":
        labels = labels + ["PARTICLE_DRAG_CONTACT_RADIUS"]
    wall_strength = t.get("wall_strength", 0.0)                     # 通道壁的修正的强弱（0 = 不修正）
    channel_height = None
    if wall_strength:
        if not bonded_blocks:
            raise ValueError("PRETRAIN wall_strength needs cluster_drag 'rpy_bonded' or 'rpy_bonded_turn'")
        channel_height = next(s for s in c.cavity.lumen.segments if s["id"] == "trunk")["depth_m"]
        labels = labels + ["TUBE_WALL_FACTOR_ON_BONDED_BLOCKS"]
    open_ends = bool(t.get("open_ends"))                            # 粒子走到有壁那一段的尽头时离场，不让整条运行停下
    if open_ends:
        if t.get("walls") != "trunk":
            raise ValueError("PRETRAIN open_ends needs walls = 'trunk'")
        labels = labels + ["OPEN_ENDS_PARTICLES_LEAVE"]
    T = t["duration"]
    save = t["save_interval_s"]
    dt = cfg["fixed_step_s"]

    def steps_in(span, what):
        # 把一段时间换算成"等于几个固定步长"，并且要求必须正好是整数个步长
        n = round(span / dt)
        if n < 1 or abs(n * dt - span) > 1e-9 * span:
            raise ValueError(f"PRETRAIN {what} ({span} s) must be a whole number of fixed steps ({dt} s)")
        return n

    # 积分循环开始前的准备
    total = steps_in(T, "duration")                     # 整条运行一共多少步
    save_every = steps_in(save, "save_interval_s")      # 每隔几步存一帧
    ends = np.cumsum([steps_in(s["duration_s"], "segment duration") for s in segments])
    boundaries = [s["start_s"] + s["duration_s"] for s in segments]
    clock = 0.0
    times, states = [0.0], [x.copy()]
    records = []
    switches = taken = 0
    reason = None
    guard = policy["wall_guard_over_R"] * R
    solved = ("no_candidates", "unconstrained_verified", "daqp_solved", "osqp_solved", "proxqp_solved", "qpalm_solved")

    def clearance(z):
        # 计算气泡表面到腔体壁、腔体两端的最小间隙（各泡按自己的半径）
        # 由腔体自己算：旧芯片的直圆通道（PDMSCavity）或 Y 形通道（YChannelCavity）
        # 主干四面壁是接触时（2026-11-13 起），保护只管有壁那一段的两端（端口、通往支路的开口）
        if t.get("walls") == "trunk":
            return c.cavity.walled_clearance(z, radii)
        return c.cavity.clearance(z, radii)

    at_end = None       # 两端开口时：到了尽头的粒子的编号（有了它，这一次计算就此正常结束）
    try:
        if clearance(x) <= guard:
            if not open_ends:
                raise RuntimeError("PRETRAIN_WALL_GUARD")
            at_end = np.flatnonzero(c.cavity.walled_end_gaps(x, radii) <= guard)
        
        # 主循环（仿真步进核心，固定步长，第 n 步从 n·dt 走到 (n+1)·dt）
        for n in range(total if at_end is None else 0):
            # 超时预算保护
            if time.perf_counter() - begin > cfg["budget_s"]:
                raise RuntimeError("PRETRAIN_WALL_BUDGET")
            clock = n * dt
            
            # 找到当前属于哪一个激励段
            k = int(np.searchsorted(ends, n, side="right"))
            seg = segments[k]
            
            # 给forces设置当前段的振幅、相位
            # 换频率：每个泡的振动状态连续带入新频率，声场计算器按新频率重建
            if seg["frequency_Hz"] != forces.physics.frequency_Hz:
                forces.set_frequency(disc_model(seg["frequency_Hz"]))
                switches += 1
            forces.control(seg["amplitude_Pa_equivalent"], seg["phase_rad"])

            # ============== 1. 力评估：输入气泡位置，得到合力 ===================================
            # 声场 + 耦合 + 响应，算出每个气泡合力（耗时记入每步记录，2026-11-12 起）
            forces_start = time.perf_counter()
            f = forces(x)
            # 交给接触步的合力。整团阻力开着时，每一块粒子再加一份让整块按实心球的阻力平移的力（块内相对运动不变）；
            # 粒子间流体相互影响开着时，每个粒子再加一份力，让它没有接触时正好走出考虑了别的粒子带起的水流以后的速度
            total_force = f["total_force_N"]
            if second_forces is not None and "second_amplitude_Pa_equivalent" in seg:
                # 这一段同时出第二个音调：它的声力（主声力 + 泡间声力）加在第一个音调的合力上
                second_forces.control(seg["second_amplitude_Pa_equivalent"], seg["second_phase_rad"])
                total_force = total_force + second_forces(x)["total_force_N"]
            if body_drag:
                total_force = total_force + body_drag_force(x, total_force, radii, radii if drag_radii is None else drag_radii, walls)
            if flow_coupling:
                total_force = total_force + interaction_force(x, total_force, radii, radii if drag_radii is None else drag_radii, walls,
                                                              bond_gap, block_turning, wall_strength, channel_height)
            forces_s = time.perf_counter() - forces_start

            # ============== 2. 稀疏接触约束求解步进：sparse_sequential_step ====================
            # 带气泡之间排斥约束的位移更新，每个有约束的步都直接用 DAQP 求解，热启动
            # 根据合力算出泡在这一步之后的新位置，并保证泡和泡不互相穿透
            if compiled_contact is None:
                # Python 版
                r = sparse_sequential_step(
                    x, total_force, R, radii, zeta, dt,
                    sparse_resistance(x, R, radii, drag_radii_m=drag_radii)["A"], policy, qp
                )
            else:
                # C++ 版；接触步的总耗时（含阻力矩阵、候选对、二次规划和各项检查）记入每步记录
                contact_start = time.perf_counter()
                r = compiled_contact(x, total_force, R, radii, zeta, dt, drag_radii)
                r["contact_s"] = time.perf_counter() - contact_start

            # 取联立求解的最小奇异值检查结果（2026-11-07 起放在接触步之后；11-12 起检查在力计算里算完）。紧接在接触步之后、
            # 记录和其余检查之前：不通过时停在这里，这一步不记录、不接受，停止原因与以前在力计算里检查时相同
            # （接触步只在力不是有限数或位置不合法时自己报错，被这项检查拦下的力仍是有限数）
            check_start = time.perf_counter()
            forces.wait_for_singular_value_check()
            if second_forces is not None and "second_amplitude_Pa_equivalent" in seg:
                second_forces.wait_for_singular_value_check()
            check_wait_s = time.perf_counter() - check_start

            row = dict(
                time_s=clock,
                dt_s=dt,
                segment=k,
                solver_status=r["solver_status"],
                qp_iterations=r["qp_iterations"],
                active_count=r["active_count"],
                candidate_count=r["candidate_count"],
                wall_active_count=r.get("wall_active_count", 0),  # 带接触力的壁接触数（2026-11-13 起）
                gates=r["gates"],
                forces_s=forces_s,              # 力计算（声场、响应、联立求解、F2、F1、粘附）
                force_parts=dict(forces.timings),  # 力计算各部分耗时（CPUForces.timings，2026-11-12 起）
                check_wait_s=check_wait_s,      # 接触步之后取最小奇异值检查结果用了多久（11-12 起检查在力计算里，约为 0）
            )
            if compiled_contact is not None:
                # 接触步耗时和求解器信息（2026-11-12 起，用于比较 DAQP 与 OSQP）
                # 交给求解器的对数和补了几轮（2026-12-15 起；不开 contact_candidates 时前者等于候选对数、后者是 0）
                for key in ("contact_s", "solver_iterations", "qp_build_s", "qp_setup_s", "qp_update_s",
                            "qp_solve_s", "qp_rebuilt", "osqp_status", "osqp_polish", "solver_candidate_count",
                            "candidate_refill_rounds"):
                    row[key] = r[key]
            records.append(row)

            # ================= 只有下面三种情况停止整条运行 =====================================
            # 约束问题没解出来
            if r["solver_status"] not in solved:
                raise RuntimeError("PRETRAIN_CONTACT_UNSOLVED:" + r["solver_status"])
            
            # 出现真实重叠
            if not r["gates"].get("TRUE_GEOMETRY_PASS", True):
                raise RuntimeError("PRETRAIN_OVERLAP")
            
            # 出现了候选名单之外的接触
            if not r["gates"].get("CANDIDATE_COVERAGE", True):
                raise RuntimeError("PRETRAIN_CONTACT_OUTSIDE_CANDIDATES")
            
            # ============= 步接受，更新位置、时钟 ===============================================
            # 算出所有泡里，泡表面离管壁或两个端面最近的那个距离。小于等于保护距离（2R = 3.56 µm）就停止运行
    # （两端开口时：记下是哪几个粒子到了尽头，这一次计算正常结束，这个小步不接受）
            y = r["positions_m"]
            if clearance(y) <= guard:
                if not open_ends:
                    raise RuntimeError("PRETRAIN_WALL_GUARD")
                at_end = np.flatnonzero(c.cavity.walled_end_gaps(y, radii) <= guard)
                break

            # 算出每个泡这一步走了多远，取最大的那个
            row["max_displacement_m"] = float(np.linalg.norm(y - x, axis=1).max())

            x = y
            taken = n + 1
            clock = taken * dt
            if taken % save_every == 0 or taken == total:
                times.append(clock)
                states.append(x.copy())

    except Exception as ex:
        reason = repr(ex)
        (out / "exception.txt").write_text(traceback.format_exc())

    # 运行中途停下时，把最后一个已接受的状态也存进轨迹
    if times[-1] < clock:
        times.append(clock)
        states.append(x.copy())

    # 把整条运行的轨迹写进 trajectory.h5 文件
    complete = reason is None
    path = out / "trajectory.h5"
    with h5py.File(path, "w") as h5:
        h5["time_s"] = times
        h5.create_dataset("positions_m", data=np.asarray(states), compression="gzip")
        h5["particle_id"] = np.arange(len(x))
        h5["radii_m"] = radii
        if drag_radii is not None:
            h5["drag_radii_m"] = drag_radii
        active = [
            next((i for i, b in enumerate(boundaries) if ts < b - 1e-15), len(segments) - 1)
            for ts in times
        ]
        h5["action_segment"] = np.array(active)
        h5["action_amplitude_Pa_equivalent"] = np.array(
            [segments[i]["amplitude_Pa_equivalent"] for i in active], float
        )
        h5["action_phase_rad"] = np.array([segments[i]["phase_rad"] for i in active], float)
        h5["action_frequency_Hz"] = np.array([segments[i]["frequency_Hz"] for i in active], float)
        if second_forces is not None:
            # 第二个音调的指令（没有同时出第二个音调的段都是 0）
            blank = [0.0] * len(segments[0]["amplitude_Pa_equivalent"])
            h5["action_second_amplitude_Pa_equivalent"] = np.array(
                [segments[i].get("second_amplitude_Pa_equivalent", blank) for i in active], float
            )
            h5["action_second_phase_rad"] = np.array([segments[i].get("second_phase_rad", blank) for i in active], float)
            h5.attrs["second_frequency_Hz"] = second_Hz
        h5.attrs.update(
            scope="PRETRAIN_TIER",
            coupling=t["coupling"],
            field=field,
            field_device=field_device,
            contact=contact,
            propagation_delay=bool(t.get("propagation_delay")),
            sampling="Positions at the requested save times; fixed steps land exactly there",
            labels=json.dumps(labels),
            adhesion_force_N=float(t.get("adhesion_force_N", 0.0)),
            adhesion_range_m=float(t.get("adhesion_range_m", 0.0)),
            training_ready=False,
        )

    # 记录运行日志
    r = dict(
        id=t["id"],
        task=t,
        status="FAIL" if not complete else "PASS" if at_end is None else "PARTICLES_AT_END",
        reason=reason,
        completed_s=clock,
        requested_s=T,
        N=len(x),
        scope="PRETRAIN_TIER",
        coupling=t["coupling"],
        field=field,
        field_device=field_device,
        frequencies_Hz=sorted({s["frequency_Hz"] for s in segments}),
        frequency_switches=switches,
        contact=contact,
        contact_qp_solver=qp_solver,
        buoyancy=bool(t.get("buoyancy")),
        walls=t.get("walls"),
        # DAQP 的迭代次数（每次换一个工作集）或 OSQP 的 ADMM 迭代次数，整条运行合计
        **{f"{qp_solver}_iterations": solver.iterations},
        contact_s=sum(row.get("contact_s", 0.0) for row in records),
        labels=labels,
        training_ready=False,
        trajectory_path=path.name,
        trajectory_sha256=sha(path),
        initial=endpoint(start, start),
        final=endpoint(start, x),
        contacts_final=int(np.count_nonzero(
            [np.linalg.norm(x[j] - x[i]) <= 2.01 * (0.5 * (radii[i] + radii[j]))
             for i, j in cKDTree(x).query_pairs(2.01 * radii.max())]
        )),
        accepted_steps=taken,
        fixed_step_s=dt,
        force_evaluations=forces.calls,
        # 第二个音调的力算了几次（没开这个开关时是 None）
        second_force_evaluations=None if second_forces is None else second_forces.calls,
        # Gates are recorded, not enforced: steps that did not pass each one (diagnostic only).
        steps_failing_gates={
            g: sum(1 for row in records if not row["gates"].get(g, True))
            for g in sorted({g for row in records for g in row["gates"]})
        },
        min_collective_singular_value=forces.min_singular_value,
        # 旧分解 + 迭代修正的记数（没开这个开关时是 None）
        coupling_reuse=None if forces.reuse is None else dict(
            solves=forces.reuse.solves, iterations=forces.reuse.iterations, factorisations=forces.reuse.factorisations),
        wall_s=time.perf_counter() - begin,
        rss_peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        identity=ident,
    )
    if open_ends:
        r["particles_at_end"] = [] if at_end is None else at_end.tolist()
    write(out / "STEP_RECORDS.json", records)
    write(out / "SUMMARY.json", r)
    print("PRETRAIN", t["id"], r["status"], clock, "steps", taken, flush=True)
    return clean(r)
