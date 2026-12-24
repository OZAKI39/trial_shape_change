"""
Float64 Warp kernels for the in-group coupled solve of bubble_response.GroupedResponse._per_group
(2026-12-24, run switch; gpu.GPUGroupSolve launches them).

Every group solves (I + χK) u = χp for its own members (members × members, complex); the groups do
not depend on each other. One thread per group doing the whole elimination is slower than the CPU
(RTX 4060 Laptop, 289 groups of up to 104: 120 ms against 81 ms), so the rows of a group are
eliminated in parallel: per elimination step k two kernels, `pick` (one thread per group: the pivot
row) and `eliminate` (one thread per row of a group). Rows are not swapped: `used` marks the rows
that have been pivot rows, `pivot_row[g, k]` names the pivot row of step k. `assemble`,
`back_substitute` and `add_harmonics` run once per solve.

Complex numbers are vec2d (real, imag), as in _warp_discs.
"""

import warp as wp

wp.set_module_options({"enable_backward": False})


@wp.func
def times(a: wp.vec2d, b: wp.vec2d):
    # 复数相乘
    return wp.vec2d(a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


@wp.func
def over(a: wp.vec2d, b: wp.vec2d):
    # 复数相除 a ÷ b
    size = b[0] * b[0] + b[1] * b[1]
    return wp.vec2d((a[0] * b[0] + a[1] * b[1]) / size, (a[1] * b[0] - a[0] * b[1]) / size)


@wp.func
def driven_by(p: wp.vec2d):
    # 算 χ 时的除数：组的声压；声压是 0 的组取 1（同 GroupedResponse._per_group）
    if p[0] == wp.float64(0.0) and p[1] == wp.float64(0.0):
        return wp.vec2d(wp.float64(1.0), wp.float64(0.0))
    return p


@wp.kernel
def assemble(
    source: wp.array2d(dtype=wp.vec2d),         # APECSS 泡 × 8：每个泡的体积振动谐波
    slot_source: wp.array2d(dtype=wp.int32),    # 组 × 最大组员数：这一格的组员用的是第几个 APECSS 泡
    counts: wp.array(dtype=wp.int32),           # 组：这一组有几个组员（排在前面的几格）
    coupling: wp.array3d(dtype=wp.vec2d),       # 组 × 组员 × 组员：组内耦合核 K（对角线是 0）
    pressure: wp.array(dtype=wp.vec2d),         # 组：组中心处的声压
    matrix: wp.array3d(dtype=wp.vec2d),         # 工作区，组 × 组员 × 组员：M = I + χK
    right: wp.array2d(dtype=wp.vec2d),          # 工作区，组 × 组员：右边 χp
    used: wp.array2d(dtype=wp.int32),           # 工作区，组 × 组员：这一行当过主元行了没有
):
    g, a = wp.tid()
    n = counts[g]
    if a >= n:
        return
    p = pressure[g]
    chi = over(source[slot_source[g, a], 0], driven_by(p))       # 这个组员每 Pa 的基频体积振动
    right[g, a] = times(chi, p)
    used[g, a] = 0
    for b in range(n):
        entry = times(chi, coupling[g, a, b])
        if a == b:
            entry = wp.vec2d(entry[0] + wp.float64(1.0), entry[1])
        matrix[g, a, b] = entry


@wp.kernel
def pick(
    k: wp.int32,                                # 消元的第几步
    counts: wp.array(dtype=wp.int32),
    matrix: wp.array3d(dtype=wp.vec2d),
    used: wp.array2d(dtype=wp.int32),
    pivot_row: wp.array2d(dtype=wp.int32),      # 工作区，组 × 组员：第 k 步的主元在哪一行
):
    g = wp.tid()
    n = counts[g]
    if k >= n:
        return
    # 还没当过主元行的各行里，第 k 列 |实部| + |虚部| 最大的那一行（同 LAPACK 的取法）
    best = int(-1)
    largest = wp.float64(-1.0)
    for i in range(n):
        if used[g, i] == 0:
            size = wp.abs(matrix[g, i, k][0]) + wp.abs(matrix[g, i, k][1])
            if size > largest:
                largest = size
                best = i
    pivot_row[g, k] = best
    used[g, best] = 1


@wp.kernel
def eliminate(
    k: wp.int32,
    counts: wp.array(dtype=wp.int32),
    matrix: wp.array3d(dtype=wp.vec2d),
    right: wp.array2d(dtype=wp.vec2d),
    used: wp.array2d(dtype=wp.int32),
    pivot_row: wp.array2d(dtype=wp.int32),
):
    g, i = wp.tid()
    n = counts[g]
    if k >= n or i >= n or used[g, i] == 1:
        return
    best = pivot_row[g, k]
    factor = over(matrix[g, i, k], matrix[g, best, k])
    for j in range(k + 1, n):
        matrix[g, i, j] = matrix[g, i, j] - times(factor, matrix[g, best, j])
    right[g, i] = right[g, i] - times(factor, right[g, best])


@wp.kernel
def back_substitute(
    counts: wp.array(dtype=wp.int32),
    matrix: wp.array3d(dtype=wp.vec2d),
    right: wp.array2d(dtype=wp.vec2d),
    pivot_row: wp.array2d(dtype=wp.int32),
    unknown: wp.array2d(dtype=wp.vec2d),        # 工作区，组 × 组员：解 u
    out: wp.array2d(dtype=wp.vec2d),            # 组 × 8：每组的体积振动谐波
):
    g = wp.tid()
    n = counts[g]
    total = wp.vec2d(wp.float64(0.0), wp.float64(0.0))
    for back in range(n):
        k = n - 1 - back
        row = pivot_row[g, k]
        left = right[g, row]
        for j in range(k + 1, n):
            left = left - times(matrix[g, row, j], unknown[g, j])
        u = over(left, matrix[g, row, k])
        unknown[g, k] = u
        total = total + u
    out[g, 0] = total                                             # 基频 = 各组员的 u 之和


@wp.kernel
def add_harmonics(
    source: wp.array2d(dtype=wp.vec2d),
    slot_source: wp.array2d(dtype=wp.int32),
    counts: wp.array(dtype=wp.int32),
    out: wp.array2d(dtype=wp.vec2d),
):
    g, h = wp.tid()
    if h == 0:                                                    # 基频由 back_substitute 写
        return
    total = wp.vec2d(wp.float64(0.0), wp.float64(0.0))
    for a in range(counts[g]):                                    # 2–8 次谐波：组员的直接相加
        total = total + source[slot_source[g, a], h]
    out[g, h] = total
