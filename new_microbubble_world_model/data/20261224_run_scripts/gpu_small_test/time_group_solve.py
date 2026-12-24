"""小测试第 2 步：一个小步里占时最多的那一块搬到显卡上，量结果差多少、快多少。

那一块 = “每组泡组内联立解一次”（仿真器 bubble_response.GroupedResponse._per_group）：每个粒子代表一组泡，组内的泡互相影响，
每一组各解一个 (I + χK) u = χp（组员数 × 组员数的复数方程），基频取 u 之和，2–8 次谐波把组员的直接相加。组与组之间互不相干。
    处理器上现在的写法   全部组补成同样大（最大那一组的组员数），一起交给 np.linalg.solve
    显卡版 rows          仿真器的 gpu.GPUGroupSolve（默认关着的运行开关用的就是它；核在仿真器的 _warp_groups.py）：各组按自己的组员数算，
                         消元的每一步里一个组的各行同时算（一个线程管一行），一遍要启动的两百多个核事先录成一张图
    显卡版 one_thread    最直接的写法（只在这个脚本里，当对照）：一组一个线程，组装、列主元消元、回代都在这一个线程里顺着做
三种的输入、输出相同：每个泡的 8 次谐波（泡 × 8，复数）、每组的声压（组，复数）→ 每组的 8 次谐波（组 × 8）。
显卡版每一遍都把这两样输入传上去、把结果传回来；组内的耦合核 K、组员表、工作区只在开头传一次、留在显卡上。

用法（仿真器的解释器；线程数的四个环境变量在启动前设成 1，同闭环）：
    python -B data/20261224_run_scripts/gpu_small_test/time_group_solve.py SITE_JSON SETTINGS_JSON OUT_DIR NAME START
SETTINGS_JSON：configs/group_solve_timing.json；NAME：这一份的名字（结果写在 OUT_DIR/NAME.json）；START：时间表从哪一刻开始
（time.time() 的秒；0 = 备好了就开始）。同时跑 12 份时 12 份用同一个 START；备好的时候已经过了 START 就报错停下。

结果里每一档泡数一行：实际的泡数、组数、最大的组员数；两种显卡版各自和处理器版结果的相对差（基频：每组 |差| ÷ |处理器版| 的
最大值；8 次谐波一起：最大的 |差| ÷ 最大的 |处理器版|），计时之前用真的输入比一次（difference），全部计时结束以后换一份输入
（各组的声压乘上同一个复数，振动重新查表）再比一次（difference_after）——后一次是为了确认计时的那些遍算的确实是传上去的输入；
三段各自每一遍的用时（平均、中位数、最短，毫秒）和遍数。
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp

from microbubble._warp_groups import driven_by, over, times
from microbubble.bubble_response import GroupedResponse
from microbubble.gpu import GPUGroupSolve, complex_pairs
from worldmodel.datagen import generate, simulate
from worldmodel.datagen.vibration import SharedTableResponse

import time_substeps

wp.set_module_options({"enable_backward": False})


@wp.kernel
def group_response_one_thread(
    source: wp.array2d(dtype=wp.vec2d),         # 泡 × 8：每个泡的体积振动谐波
    slot_source: wp.array2d(dtype=wp.int32),    # 组 × 最大组员数：这一格的组员是第几个泡
    counts: wp.array(dtype=wp.int32),           # 组：这一组有几个组员（排在前面的几格）
    coupling: wp.array3d(dtype=wp.vec2d),       # 组 × 组员 × 组员：组内耦合核 K（对角线是 0）
    pressure: wp.array(dtype=wp.vec2d),         # 组：组中心处的声压
    matrix: wp.array3d(dtype=wp.vec2d),         # 工作区，组 × 组员 × 组员
    right: wp.array2d(dtype=wp.vec2d),          # 工作区，组 × 组员
    out: wp.array2d(dtype=wp.vec2d),            # 组 × 8：每组的体积振动谐波
):
    g = wp.tid()
    n = counts[g]
    p = pressure[g]
    divisor = driven_by(p)

    # 组装 M = I + χK 和右边 χp
    for a in range(n):
        chi = over(source[slot_source[g, a], 0], divisor)
        right[g, a] = times(chi, p)
        for b in range(n):
            entry = times(chi, coupling[g, a, b])
            if a == b:
                entry = wp.vec2d(entry[0] + wp.float64(1.0), entry[1])
            matrix[g, a, b] = entry

    # 列主元消元：主元行换到第 k 行
    for k in range(n):
        best = k
        largest = wp.abs(matrix[g, k, k][0]) + wp.abs(matrix[g, k, k][1])
        for i in range(k + 1, n):
            size = wp.abs(matrix[g, i, k][0]) + wp.abs(matrix[g, i, k][1])
            if size > largest:
                largest = size
                best = i
        if best != k:
            for j in range(k, n):
                held = matrix[g, k, j]
                matrix[g, k, j] = matrix[g, best, j]
                matrix[g, best, j] = held
            held = right[g, k]
            right[g, k] = right[g, best]
            right[g, best] = held
        pivot = matrix[g, k, k]
        for i in range(k + 1, n):
            factor = over(matrix[g, i, k], pivot)
            for j in range(k + 1, n):
                matrix[g, i, j] = matrix[g, i, j] - times(factor, matrix[g, k, j])
            right[g, i] = right[g, i] - times(factor, right[g, k])

    # 回代（解写回 right），基频 = 各组员的 u 之和
    total = wp.vec2d(wp.float64(0.0), wp.float64(0.0))
    for back in range(n):
        k = n - 1 - back
        left = right[g, k]
        for j in range(k + 1, n):
            left = left - times(matrix[g, k, j], right[g, j])
        u = over(left, matrix[g, k, k])
        right[g, k] = u
        total = total + u
    out[g, 0] = total

    # 2–8 次谐波：组员的直接相加
    for h in range(1, 8):
        total = wp.vec2d(wp.float64(0.0), wp.float64(0.0))
        for a in range(n):
            total = total + source[slot_source[g, a], h]
        out[g, h] = total


class OneThreadGroupSolve:
    """显卡版 one_thread（当对照）：一组一个线程。参数和调用同仿真器的 gpu.GPUGroupSolve。"""

    def __init__(self, slot_source, counts, coupling, sources, device):
        wp.init()
        self.device = wp.get_device(device)
        if not self.device.is_cuda:
            raise ValueError("OneThreadGroupSolve requires a CUDA device")
        groups, most = np.shape(slot_source)
        self.groups = groups
        self.source = wp.zeros((int(sources), 8), dtype=wp.vec2d, device=self.device)
        self.pressure = wp.zeros(groups, dtype=wp.vec2d, device=self.device)
        self.out = wp.zeros((groups, 8), dtype=wp.vec2d, device=self.device)
        self.inputs = [self.source, wp.array(np.asarray(slot_source, dtype=np.int32), dtype=wp.int32, device=self.device),
                       wp.array(np.asarray(counts, dtype=np.int32), dtype=wp.int32, device=self.device),
                       wp.array(complex_pairs(coupling), dtype=wp.vec2d, device=self.device), self.pressure,
                       wp.zeros((groups, most, most), dtype=wp.vec2d, device=self.device),
                       wp.zeros((groups, most), dtype=wp.vec2d, device=self.device), self.out]

    def __call__(self, source_harmonics, P):
        self.source.assign(complex_pairs(source_harmonics))
        self.pressure.assign(complex_pairs(P))
        wp.launch(group_response_one_thread, dim=self.groups, inputs=self.inputs, device=self.device)
        return self.out.numpy().view(complex)[..., 0]


GPU_VERSIONS = dict(rows=GPUGroupSolve, one_thread=OneThreadGroupSolve)


def real_inputs(site, settings):
    """真的输入：(起点的粒子和成员泡, 每个粒子处的声压, 物理参数, 泡间耦合的传播时延用的波数)。照仿真器在一个小步里的做法算到声压为止。"""
    listed, loop = json.loads(Path(settings["states_json"]).read_text()), json.loads(Path(settings["loop_config"]).read_text())
    one = next(state for state in listed["states"] if state["seed"] == settings["seed"])
    at = time_substeps.fork_state(site, one)
    knobs = time_substeps.first_step_knobs(site, listed, loop, one, at, settings["candidate"])
    here, now_m = at["saved"]["here"], at["saved"]["now_m"]
    start = simulate.remaining(at["start"], here, now_m[here])
    forces = simulate.force_model(site, at["cfg"], at["discs"], start, at["record"]["start"]["adhesion_force_N"], float(knobs["tone_Hz"][0]))
    forces.control(knobs["amplitude_Pa_eq"][0], knobs["timing_rad"][0])
    P = forces.u @ forces.discs.evaluate(start["positions_m"], forces.direct_order)[0]
    forces.response.close()
    return start, P, forces.physics, forces.wavenumber_rad_m


def sized(site, start, P, physics, wavenumber_rad_m, bubbles):
    """泡数刚够 bubbles 个的一份输入：按组的次序循环着取组，够了为止。返回 (仿真器的 GroupedResponse, 每组的声压)。
    wavenumber_rad_m：泡间耦合的传播时延用的波数（0 = 不考虑时延）。"""
    counts = np.bincount(start["member_group"])
    order = np.argsort(start["member_group"], kind="stable")
    first = np.cumsum(counts) - counts
    taken, total = [], 0
    while total < bubbles:
        group = len(taken) % len(counts)
        taken.append(group)
        total += counts[group]
    members = np.concatenate([order[first[group]:first[group] + counts[group]] for group in taken])
    member_group = np.repeat(np.arange(len(taken)), counts[taken])
    table = SharedTableResponse(site["table_dir"], start["member_radii_m"][members], physics.frequency_Hz)
    sound_speed_m_s = 2 * np.pi * physics.frequency_Hz / wavenumber_rad_m if wavenumber_rad_m else None
    grouped = GroupedResponse(table, member_group, np.arange(len(members)), start["member_positions_m"][members],
                              physics.density_kg_m3, sound_speed_m_s)
    return grouped, P[taken]


def differences(got, expected):
    """显卡版的结果 got 和处理器版的结果 expected（都是 组 × 8）的两个相对差。"""
    return dict(fundamental=float((np.abs(got[:, 0] - expected[:, 0]) / np.abs(expected[:, 0])).max()),
                all_harmonics=float(np.abs(got - expected).max() / np.abs(expected).max()))


def phase(call, begin, seconds):
    """从 begin（time.time() 的秒）起的 seconds 秒里一遍接一遍地调用 call。返回每一遍的用时（毫秒）。"""
    if time.time() > begin:
        raise RuntimeError("the schedule has already passed this phase")
    time.sleep(begin - time.time())
    spent = []
    while time.time() < begin + seconds:
        clock = time.perf_counter()
        call()
        spent.append(1e3 * (time.perf_counter() - clock))
    return spent


def main(site_json, settings_json, out_dir, name, start_at):
    site, settings = json.loads(Path(site_json).read_text()), json.loads(Path(settings_json).read_text())
    start, P, physics, wavenumber_rad_m = real_inputs(site, settings)
    versions = settings["gpu_versions"]
    cases = []
    for bubbles in settings["bubbles"]:                           # 先全部备好（建对象、核的编译和载入、核对结果），再按时间表计时
        grouped, pressure = sized(site, start, P, physics, wavenumber_rad_m, bubbles)
        source = grouped.response.query(pressure[grouped.source_group])
        expected = grouped._per_group(source, pressure)
        row = dict(bubbles_asked=bubbles, bubbles=int(grouped.response.n), groups=int(grouped.groups), largest_group=int(grouped.slots.shape[1]))
        calls = dict(cpu=lambda grouped=grouped, source=source, pressure=pressure: grouped._per_group(source, pressure))
        solvers = {}
        for version in versions:
            solvers[version] = on_gpu = GPU_VERSIONS[version](grouped.member_source[grouped.slots], grouped.filled.sum(axis=1), grouped.kernel,
                                                                 grouped.response.n, site["device"])
            row[f"gpu_{version}_difference"] = differences(on_gpu(source, pressure), expected)
            calls[f"gpu_{version}"] = lambda on_gpu=on_gpu, source=source, pressure=pressure: on_gpu(source, pressure)
        cases.append((row, calls, grouped, pressure, solvers))
        print("ready", row, flush=True)
    span = settings["phase_s"] + settings["gap_s"]
    begin = float(start_at) or time.time() + settings["gap_s"]
    rows, slot = [], 0
    for row, calls, _, _, _ in cases:
        for what, call in calls.items():
            spent = phase(call, begin + slot * span, settings["phase_s"])
            row[what] = dict(calls=len(spent), mean_ms=float(np.mean(spent)), median_ms=float(np.median(spent)), shortest_ms=float(np.min(spent)))
            slot += 1
        rows.append(row)
        print(row["bubbles"], {what: round(row[what]["median_ms"], 3) for what in calls}, flush=True)
    for row, _, grouped, pressure, solvers in cases:              # 计时结束以后换一份输入再比一次
        other = pressure * (0.5 + 0.3j)
        source = grouped.response.query(other[grouped.source_group])
        expected = grouped._per_group(source, other)
        for version, on_gpu in solvers.items():
            row[f"gpu_{version}_difference_after"] = differences(on_gpu(source, other), expected)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = wp.get_device(site["device"])
    (out_dir / f"{name}.json").write_text(json.dumps(dict(
        settings=settings, site=site, device=f"{device.alias} ({device.name})", threads={key: os.environ.get(key) for key in generate.SINGLE_THREAD},
        start_at=begin, rows=rows), indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
