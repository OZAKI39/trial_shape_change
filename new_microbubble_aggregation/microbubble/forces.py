"""
Forces of the pretraining tier: F1, F2 (pair and collective closure), adhesion.
CPUForces assembles them. The frozen production Warp force kernel was removed with the HF/LF
path on 2026-11-06 (user decision; last in commit 03e0701). Since 2026-11-07 (user decision) F2
with the propagation delay and the pair distances are compiled (native/pair_forces.cpp,
CompiledPairForces); the instantaneous F2 (pair_forces) and the rest are NumPy.
Since 2026-11-07 (user decision) bubbles differ in size: every pair term takes the radius of each
bubble (radii_m), the near field and the adhesion gap go by the sum of the two radii.
Since 2026-11-15 (force optimisation, evidence/20261115_force_opt/) the distances, F2 and the
assembly of the collective matrix run on CPUForces' `threads` threads (policy "force_threads"),
the distance and collective matrices are reused from step to step instead of allocated anew, and
the singular-value check keeps a smaller Krylov space (LANCZOS_NCV). Every result is the same
bit for bit except the check's sigma_min, which agrees to its tolerance.
"""

import ctypes
import hashlib
import json
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import Future
from pathlib import Path

import math

import numba
import numpy as np
from scipy.linalg import lapack
from scipy.sparse.linalg import LinearOperator, eigsh, gmres

from .io import sha

PAIR_FORCES_SOURCE = Path(__file__).resolve().parents[1] / "native" / "pair_forces.cpp"
# Without -mfma: no fused multiply-add, so pair_distances() equals np.linalg.norm bit for bit and
# the collective solve sees the same distances as before the library existed.
# -fopenmp (since 2026-11-15): the rows of the distances and of F2 on several threads; it changes
# no arithmetic (the rows add their terms in the order of the former single loop).
PAIR_FORCES_LIBRARY_FLAGS = ["-O3", "-fPIC", "-shared", "-fopenmp"]

# 2026-11-12 起（用户决定，evidence/20261112_osqp_contact/）：方程 M u = χp 用 scipy 的 LAPACK zgetrf + zgetrs
# 解（同一个 LU 分解，多线程），最小奇异值检查不再做完整 SVD（zgesdd），而是复用这个 LU（smallest_singular_value）。
# 原因（服务器 7950X，7000 泡）：np.linalg.solve（NumPy 自带 OpenBLAS 的 zgesv）不论 OPENBLAS_NUM_THREADS 设多少
# 都只用一个核，12.5 s；scipy 的 zgetrf 16 线程 1.3 s，解逐位相同；完整 SVD 78–122 s，复用 LU 的 Lanczos 法
# 2.3 s（16 线程），σ_min 至少前 4 位相同。
# 检查在主线程上紧接着解方程算，不再放到第二个线程（2026-11-07 至 11-12 曾放在第二个线程上，与 F2、接触步
# 同时算）：scipy 自带 OpenBLAS 的 LAPACK 被两个线程同时调用时会写坏内存（服务器实测，1000 阶 LU 上两个线程
# 同时 zgetrs 即崩溃）。检查的结果仍要等到 wait_for_singular_value_check() 才交出，运行停下的位置不变。
DENSE_SVD_MAX = 64  # 泡数不超过它时检查仍用完整 SVD（小矩阵很便宜；ARPACK 要求矩阵远大于所求特征值个数）
LANCZOS_TOL = 1e-8  # ARPACK 求 (M Mᴴ)⁻¹ 最大特征值的相对精度
# ARPACK 的 Krylov 子空间维数（2026-11-15 起，受力优化）。原来是 scipy 的默认 20：ARPACK 每轮先把子空间填满
# 再判断收敛，所以即使起始向量（上一步的特征向量）已经很准，每次检查也至少要乘 20 次左右。取 8 后，700 泡
# 实测热启动从 21 次降到 17 次、冷启动从 31 次升到 33 次，σ_min 与完整 SVD 的相对差都在 1e-15 量级；
# 收敛判据仍是 LANCZOS_TOL，检查的含义不变（evidence/20261115_force_opt/）。
LANCZOS_NCV = 8


def _lap(timings, key, start):
    """记下从 start 到现在的耗时（s）为 timings[key]，返回现在的时刻（CPUForces.__call__ 的计时点）。"""
    now = time.perf_counter()
    timings[key] = now - start
    return now


def feedback_weight(d, radius_sum, end=4.0):
    # radius_sum: 两泡半径之和（等大时为 2R）
    s = np.clip((np.asarray(d) / radius_sum - 1) / (end - 1), 0, 1)
    return 1 - s * s * (3 - 2 * s)


def coupled_fundamental(v_i, v_j, p_i, p_j, d, physics, chi_zero_i, chi_zero_j):
    chi_i = v_i / p_i if abs(p_i) > 0 else chi_zero_i
    chi_j = v_j / p_j if abs(p_j) > 0 else chi_zero_j
    k = physics.density_kg_m3 * (2 * np.pi * physics.frequency_Hz) ** 2 / (4 * np.pi * d)
    a, b = k * chi_i, k * chi_j
    determinant = 1 - a * b
    if abs(determinant) < 1e-6:
        raise ValueError("Singular pair closure; no force clipping")
    u_i, u_j = (v_i - a * v_j) / determinant, (v_j - b * v_i) / determinant
    return u_i, u_j, p_i - k * u_j, p_j - k * u_i, determinant


def pair_reference(x, radii_m, harmonics, pressure, physics, chi_zero):
    f = np.zeros_like(x, dtype=float)
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            delta = x[j] - x[i]
            d = float(np.linalg.norm(delta))
            if d <= 0:
                raise ValueError("Coincident bubbles")
            corr = np.sum(np.arange(1, 9) ** 2 * np.real(harmonics[i] * np.conj(harmonics[j])))
            radius_sum = radii_m[i] + radii_m[j]
            if physics.force_model == "f2_near_field_candidate":
                w = feedback_weight(d, radius_sum, physics.feedback_end_over_sum)
                if w > 0:
                    vi, vj, _, _, _ = coupled_fundamental(
                        harmonics[i, 0],
                        harmonics[j, 0],
                        pressure[i],
                        pressure[j],
                        d,
                        physics,
                        chi_zero[i],
                        chi_zero[j],
                    )
                    corr += w * (
                        np.real(vi * np.conj(vj))
                        - np.real(harmonics[i, 0] * np.conj(harmonics[j, 0]))
                    )
            q = min(d / (physics.transition_over_sum * radius_sum), 1)
            core = physics.soft_core_over_sum * radius_sum * (1 - q) ** 2
            pair = (
                physics.density_kg_m3
                * (2 * np.pi * physics.frequency_Hz) ** 2
                / (8 * np.pi)
                * (corr * delta)
                / (d * d + core * core) ** 1.5
            )
            f[i] += pair
            f[j] -= pair
    return f


def pair_forces(x, radii_m, harmonics, pressure, physics, chi_zero, fundamental=None):
    """
    泡与泡之间的二次声力 F2（二次 Bjerknes 力）：两个泡都在振动，各自辐射声波推拉对方。
    同相振动的两个泡互相吸引，反相振动的互相排斥
    这是不带传播延迟（声波瞬间到达）的版本；带延迟的版本（默认）是 CompiledPairForces.delayed_pair_forces
    radii_m：每个泡的半径（m）；近场软核和双泡反馈的距离按两泡半径之和计（2026-11-07 起，泡大小不一）。
    chi_zero：每个泡在声压为 0 处的响应（每 Pa 的体积振动），长度 n
    """
    # 列出所有泡对和它们的距离
    x = np.asarray(x, dtype=float)
    i, j = np.triu_indices(len(x), 1)
    delta = x[j] - x[i]
    d = np.linalg.norm(delta, axis=1)
    if np.any(d <= 0):
        raise ValueError("Coincident bubbles")
    
    # 第 1 到第 8 次谐波的权重
    order = np.arange(1, 9) ** 2

    if fundamental is None:
        # ************ 成对模式 ****************
        corr = np.sum(order * np.real(harmonics[i] * np.conj(harmonics[j])), axis=1)
        if physics.force_model == "f2_near_field_candidate":
            w = feedback_weight(d, radii_m[i] + radii_m[j], physics.feedback_end_over_sum)
            m = w > 0
            if np.any(m):
                vi, vj = harmonics[i[m], 0], harmonics[j[m], 0]
                pi, pj = pressure[i[m]], pressure[j[m]]
                ci = np.where(np.abs(pi) > 0, vi / np.where(np.abs(pi) > 0, pi, 1), chi_zero[i[m]])
                cj = np.where(np.abs(pj) > 0, vj / np.where(np.abs(pj) > 0, pj, 1), chi_zero[j[m]])
                k = (
                    physics.density_kg_m3
                    * (2 * np.pi * physics.frequency_Hz) ** 2
                    / (4 * np.pi * d[m])
                )
                a, b = k * ci, k * cj
                determinant = 1 - a * b
                if np.any(np.abs(determinant) < 1e-6):
                    raise ValueError("Singular pair closure; no force clipping")
                ui, uj = (vi - a * vj) / determinant, (vj - b * vi) / determinant
                corr[m] += w[m] * (np.real(ui * np.conj(uj)) - np.real(vi * np.conj(vj)))
    else:
        # ************ 全体耦合模式 ************
        u = np.asarray(fundamental)
        corr = np.sum(
            order[1:] * np.real(harmonics[i, 1:] * np.conj(harmonics[j, 1:])), axis=1
        ) + np.real(u[i] * np.conj(u[j]))

    # 近距离的平滑处理，两泡很近时会变得很大、很陡。这里加一个"软核"（尺度为两泡半径之和）
    radius_sum = radii_m[i] + radii_m[j]
    q = np.minimum(d / (physics.transition_over_sum * radius_sum), 1)
    core = physics.soft_core_over_sum * radius_sum * (1 - q) ** 2

    # 算出力并加到每个泡上
    pair = (
        physics.density_kg_m3
        * (2 * np.pi * physics.frequency_Hz) ** 2
        / (8 * np.pi)
        * corr[:, None]
        * delta
        / ((d * d + core * core) ** 1.5)[:, None]
    )
    f = np.zeros_like(x)
    np.add.at(f, i, pair)
    np.add.at(f, j, -pair)
    return f


def smallest_singular_value(M, lu, piv, singular_guard, start=None):
    """
    方阵 M = I + χK 的最小奇异值；低于 singular_guard 时报错（接近集体共振，不做正则化）。
    M：泡数不超过 DENSE_SVD_MAX 时用它做完整 SVD，更多时不用（可为 None，M 已被 LU 就地改写）。
    lu, piv：M 的 LU 分解（scipy.linalg.lapack.zgetrf，collective_fundamental 解方程用的同一个）。
    2026-11-12 起（用户决定）不再做完整 SVD：σ_min = 1/√λ，λ 是 (M Mᴴ)⁻¹ 的最大特征值，由 ARPACK 的 Lanczos 法
    （eigsh）求出，相对精度 LANCZOS_TOL；每乘一次 (M Mᴴ)⁻¹ = M⁻ᴴ M⁻¹ 只用这个 LU 做两次三角回代（zgetrs，
    不转置和共轭转置），代价约（乘积次数）× n² 而不是 n³。
    start：起始向量。2026-11-12（第二阶段）起用上一次力计算求出的特征向量（CPUForces 保存），相邻两步的 M
    相差很小，乘积次数从约 60 次降到约 20 次；没有时（第一次）用固定的随机向量（种子 0），同一矩阵结果相同。
    Krylov 子空间维数 LANCZOS_NCV（2026-11-15 起 8，原为 scipy 默认的 20）。
    返回 (σ_min, 特征向量)；完整 SVD 时特征向量为 None。
    """
    n = len(lu)
    vector = None
    if n <= DENSE_SVD_MAX:
        smallest = float(np.linalg.svd(M, compute_uv=False)[-1])
    else:
        def inverse_gram(v):
            y = lapack.zgetrs(lu, piv, v)[0]
            return lapack.zgetrs(lu, piv, y, trans=2)[0]

        if start is None or len(start) != n:
            start = np.random.default_rng(0).standard_normal(n).astype(complex)
        operator = LinearOperator((n, n), matvec=inverse_gram, dtype=complex)
        largest, vectors = eigsh(operator, k=1, which="LM", tol=LANCZOS_TOL, v0=start, ncv=LANCZOS_NCV)
        smallest = float(1 / np.sqrt(largest[0].real))
        vector = vectors[:, 0]
    if smallest < singular_guard:
        raise ValueError("Near-singular collective response; no regularization")
    return smallest, vector


@numba.njit(parallel=True, cache=True)
def _assemble_coupling(D, chi, rho_w2, k, out):
    """
    M = I + χK 写入 out（n × n，按列存放，供 zgetrf 就地分解）：K_ij = ρω² e^(−ik d_ij) / (4π d_ij)（i ≠ j），
    M_ij = δ_ij + χ_i K_ij。2026-11-12（第二阶段）起代替 NumPy 的整矩阵运算（组装时少建约 5 个 n × n 临时数组，
    按列并行）；每个元素的运算与 NumPy 版逐步相同：1/(4π d) 先乘后除，e^(−ikd) 的实部和虚部为 cos(kd)、
    −sin(kd)，K·e，χ·(K·e) = (a·re − b·im, a·im + b·re)。k = 0 时与 NumPy 版逐位相同；k > 0 时只差舍入：
    NumPy 2.2 的复数乘法在有 FMA 的 CPU 上用乘加融合指令（约四分之一的元素差最后一位，而且随 CPU 的 SIMD
    路径而变），这里是普通乘法。D 对称（CompiledPairForces.distances），按行读 D[j, i] 即按列写 out[i, j]。
    """
    n = D.shape[0]
    four_pi = 4 * np.pi
    for j in numba.prange(n):
        for i in range(n):
            if i == j:
                out[i, j] = 1.0
            else:
                d = D[j, i]
                coefficient = rho_w2 / (four_pi * d)
                if k > 0.0:
                    phase = k * d
                    re = coefficient * math.cos(phase)
                    im = -(coefficient * math.sin(phase))
                else:
                    re = coefficient
                    im = 0.0
                a = chi[i].real
                b = chi[i].imag
                out[i, j] = complex(a * re - b * im, a * im + b * re)


class KeptFactorisation:
    """
    集体耦合的“旧分解 + 迭代修正”（2026-12-13 起，运行开关 "coupling_reuse"；不写这个开关 = 不用，和以前逐位相同）。
    为什么：每次力计算都要解 M u = χp（M = I + χK，n × n）。LU 分解的代价按 n³ 涨，别的部分只按 n² 涨，粒子上千以后
    一小步的时间大半花在分解上。相邻两个小步里粒子只挪一点点，M 变得很少，不必每步重新分解：留着前面某一步的分解
    (lu, piv)，把它当成“差不多的逆”，用 GMRES 迭代把这一步的方程解到给定的精度。每迭代一次 = 乘一次这一步的 M、
    用旧分解回代一次，都按 n² 涨。迭代 max_iterations 次还没到精度（M 离旧分解太远了，或者换了音调），这一步就照以前
    那样重新分解、直接解，这次的分解留作后面的旧分解。
    迭代从哪里起步：前两步的解顺着往前推一步（2 u₁ − u₂；只有一步时用 u₁）。旋钮不变时相邻几步的解变得很平顺，这样起步
    离答案已经很近；它要是比“从零起步”还差（旋钮刚换过），就从零起步。
    什么时候主动重新分解：旧分解越旧，每步要迭代的次数越多。factorisation_cost = 重新分解一次（连同检查）抵得上迭代多少次
    （按机器实测的用时填；不写 = 只在迭代不到精度时才重新分解）。可以写一个数，也可以写 [a, b]，表示 a + b × n（分解按 n³ 涨、
    迭代一次按 n² 涨，所以粒子越多，分解一次抵得上的迭代次数越多）。写了时，从上次分解算起，如果“这一步迭代的次数 × 已经过了
    几步”不小于“factorisation_cost + 这几步迭代次数的总和”，也就是再拖下去每步平均的花费只会变多，下一步就重新分解。
    这条规则只看迭代次数，不看钟表，所以同样的输入每次在哪一步重新分解都一样。
    精度：迭代解出来的 u 每次都用这一步真正的 M 验算，‖χp − M u‖ ≤ tolerance × ‖χp‖ 才交出去，否则重新分解。
    最小奇异值检查（“接近集体共振就停下”那道闸）要用这一步 M 的分解，所以只在重新分解的那些步做；两次之间交出去的是
    最近一次检查得到的值。
    记数（整条运行累计）：solves 用旧分解解出来的步数，iterations 一共迭代了多少次（没到精度、白做的也算），
    factorisations 重新分解了多少次。
    """
    def __init__(self, tolerance, max_iterations, factorisation_cost=None):
        self.tolerance, self.max_iterations, self.factorisation_cost = float(tolerance), int(max_iterations), factorisation_cost
        self.lu = self.piv = self.smallest = None
        self.earlier = []  # 前两步的解（新的在后）
        self.age = self.spent = 0  # 从上次分解算起：用旧分解解了几步、一共迭代了几次
        self.solves = self.iterations = self.factorisations = 0

    def forget(self):
        """丢掉留着的分解和前两步的解（换了音调，M 完全不同了）。"""
        self.piv = None
        self.earlier = []

    def remember(self, u):
        """记下这一步的解，下一步迭代从它起步。"""
        self.earlier = self.earlier[-1:] + [u]

    def keep(self, lu, piv, smallest):
        """留下这一步的分解（复制一份：lu 所在的工作区下一步要用来组装 M）和这一步检查得到的最小奇异值。"""
        if self.lu is None or self.lu.shape != lu.shape:
            self.lu = np.empty(lu.shape, dtype=complex, order="F")
        self.lu[...] = lu
        self.piv, self.smallest = piv, smallest
        self.age = self.spent = 0
        self.factorisations += 1

    def solve(self, M, b):
        """用留着的分解迭代求 M u = b；到了精度返回 u，没有留着的分解或者没到精度返回 None。"""
        if self.piv is None:
            return None
        size = np.linalg.norm(b)
        if size == 0.0:
            return np.zeros_like(b)

        def back(v):
            return lapack.zgetrs(self.lu, self.piv, v)[0]

        def count(_):
            self.iterations += 1

        # 起步的解和它的残差 r = b − M u
        u, r = np.zeros_like(b), b
        if self.earlier and len(self.earlier[-1]) == len(b):
            guess = 2 * self.earlier[-1] - self.earlier[0] if len(self.earlier) == 2 else self.earlier[-1]
            left = b - M @ guess
            if np.linalg.norm(left) < size:
                u, r = guess, left
        # 左乘旧分解的逆以后迭代求修正量 e：(M₀⁻¹ M) e = M₀⁻¹ r，M₀⁻¹ M 接近单位阵。GMRES 自己看的是左乘以后的残差，
        # 所以每一轮结束都用真正的 M 验算一次；差一点没到精度时再迭代一轮，总共不超过 max_iterations 次
        operator = LinearOperator(M.shape, matvec=lambda v: back(M @ v), dtype=complex)
        start = self.iterations
        while np.linalg.norm(r) > self.tolerance * size:
            allowed = self.max_iterations - (self.iterations - start)
            if allowed < 1:
                return None
            u = u + gmres(operator, back(r), rtol=0.1 * self.tolerance * size / np.linalg.norm(r), atol=0.0, restart=allowed,
                          maxiter=1, callback=count, callback_type="pr_norm")[0]
            r = b - M @ u
        self.solves += 1
        self.age += 1
        self.spent += self.iterations - start
        if self.factorisation_cost is not None:
            cost = self.factorisation_cost
            cost = cost if np.isscalar(cost) else cost[0] + cost[1] * len(b)
            if (self.iterations - start) * self.age >= cost + self.spent:
                self.piv = None  # 下一步重新分解
        return u


def collective_fundamental(D, harmonics, pressure, physics, chi_zero, singular_guard=1e-3, wavenumber_rad_m=0.0,
                           start_vector=None, timings=None, workspace=None, reuse=None):
    """
    所有气泡的基频振荡耦合在一起联立求解；只耦合基频（fundamental），高次谐波互不耦合、各自独立
    D：泡间距离矩阵（m，CompiledPairForces.distances，一次力计算里与 F2、粘附力共用）
    返回 (u, smallest, vector)：u 是联立求解得到的基频体积振动（M u = χp，zgetrf + zgetrs）；smallest 是 M = I + χK
    的最小奇异值（复用同一个 LU），装在 concurrent.futures.Future 里：smallest.result() 取值，
    低于 singular_guard 时在 smallest.result() 处报错（smallest_singular_value）；vector 是求 σ_min 时得到的
    特征向量，下一次力计算的 start_vector（泡数不超过 DENSE_SVD_MAX 时为 None）。
    M 由 _assemble_coupling 组装（2026-11-12 第二阶段起，Numba，按列存放），泡数超过 DENSE_SVD_MAX 时就地 LU 分解。
    Numba 的线程数由调用者用 numba.set_num_threads 设定（CPUForces 设为它的 threads）。
    timings：给出 dict 时写入各部分耗时（s）：assembly_s（组装 M）、lu_s、solve_s、check_s（2026-11-12 起）
    workspace：n × n 复数、按列存放的数组（2026-11-15 起，CPUForces 每条运行分配一次）：M 组装在它里面（并就地
    分解），调用后内容被改写；不给时每次新建（7000 泡时 M 有 0.78 GB，每步新分配都要重新映射内存页）。
    reuse：KeptFactorisation（2026-12-13 起，“旧分解 + 迭代修正”）或 None。None 时和以前逐位相同。给了时：先用它留着的
    分解迭代求解；解到了精度就不分解、不检查，smallest 里是最近一次检查的值，vector 原样交回 start_vector；
    否则照下面分解、求解、检查，并把这次的分解留给它。
    """
    clock = time.perf_counter()
    p = np.asarray(pressure)
    n = len(D)
    nz = np.abs(p) > 0
    chi = np.ascontiguousarray(np.where(nz, harmonics[:, 0] / np.where(nz, p, 1), chi_zero), dtype=complex)

    rho_w2 = physics.density_kg_m3 * (2 * np.pi * physics.frequency_Hz) ** 2
    M = np.empty((n, n), dtype=complex, order="F") if workspace is None else workspace
    _assemble_coupling(np.ascontiguousarray(D, dtype=float), chi, rho_w2, float(wavenumber_rad_m), M)
    marks = [time.perf_counter()]
    if reuse is not None:
        u = reuse.solve(M, chi * p)
        if u is not None:
            reuse.remember(u)
            smallest = Future()
            smallest.set_result(reuse.smallest)
            if timings is not None:
                timings.update(assembly_s=marks[0] - clock, lu_s=0.0, solve_s=time.perf_counter() - marks[0], check_s=0.0)
            return u, smallest, start_vector
        marks = [time.perf_counter()]  # 白做的迭代记在组装里，下面三项仍是分解、直接求解、检查各自的用时
    # 一次 LU 分解（zgetrf，多线程），解方程和最小奇异值检查共用（2026-11-12 起）；泡数超过 DENSE_SVD_MAX 时
    # 检查只用 LU，M 就地分解，不再复制一份（M 按列存放，overwrite_a 时 zgetrf 直接改写它）
    in_place = n > DENSE_SVD_MAX
    lu, piv, info = lapack.zgetrf(M, overwrite_a=in_place)
    if in_place:
        M = None
    if info > 0:
        raise np.linalg.LinAlgError("Singular matrix")  # 同 np.linalg.solve
    marks.append(time.perf_counter())
    u = lapack.zgetrs(lu, piv, chi * p)[0]
    if reuse is not None:
        reuse.remember(u)
    marks.append(time.perf_counter())
    # 最小奇异值检查紧接着在主线程上算；结果（或"接近奇异"的报错）先存起来，调用者在用这组力推动泡之前
    # 再取（CPUForces.wait_for_singular_value_check，积分循环在接触步之后调用），运行停在原来的位置
    smallest = Future()
    vector = None
    try:
        value, vector = smallest_singular_value(M, lu, piv, singular_guard, start_vector)
        smallest.set_result(value)
        if reuse is not None:
            reuse.keep(lu, piv, value)
    except ValueError as error:
        smallest.set_exception(error)
    if timings is not None:
        marks.append(time.perf_counter())
        timings.update(assembly_s=marks[0] - clock, lu_s=marks[1] - marks[0], solve_s=marks[2] - marks[1],
                       check_s=marks[3] - marks[2])
    return u, smallest, vector


def cached_pair_forces_library(cache_dir, compiler="g++"):
    """
    native/pair_forces.cpp 编译成的库，按源码只编译一次（同 contact.cached_contact_library）。
    缓存条目 cache_dir/<key 前 16 位>/，key = 源码、编译器及其版本、PAIR_FORCES_LIBRARY_FLAGS 的
    SHA-256：任何一项变了就是新条目，已有条目不重建、不覆盖。新条目先在临时目录里编译再改名，
    同时开始的几条运行不会读到写了一半的库。返回条目的 BUILD.json，外加 "cached"（条目原来就在）。
    """
    version = subprocess.run([compiler, "-dumpfullversion"], capture_output=True, text=True)
    compiler_version = version.stdout.strip()
    key_text = json.dumps([sha(PAIR_FORCES_SOURCE), compiler, compiler_version, PAIR_FORCES_LIBRARY_FLAGS])
    key = hashlib.sha256(key_text.encode()).hexdigest()
    cache_dir = Path(cache_dir)
    entry = cache_dir / key[:16]
    cached = (entry / "BUILD.json").is_file()
    if not cached:
        cache_dir.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".staging_", dir=cache_dir))
        target = staging / "libpair_forces.so"
        cmd = [compiler, *PAIR_FORCES_LIBRARY_FLAGS, str(PAIR_FORCES_SOURCE), "-o", str(target)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            shutil.rmtree(staging)
            raise RuntimeError("Compiled pair forces build failed:\n" + r.stderr[-4000:])
        record = dict(
            library=str(entry / target.name),
            library_sha256=sha(target),
            source_sha256=sha(PAIR_FORCES_SOURCE),
            compiler=compiler,
            compiler_version=compiler_version,
            command=cmd,
            cache_key=key,
        )
        (staging / "BUILD.json").write_text(json.dumps(record, indent=1))
        try:
            staging.rename(entry)
        except OSError:  # 另一条运行先建好了同一个条目，就用那一个
            shutil.rmtree(staging)
    return dict(json.loads((entry / "BUILD.json").read_text()), cached=cached)


class CompiledPairForces:
    """
    native/pair_forces.cpp（cached_pair_forces_library 编译的库）经 ctypes 调用：
    - distances(x)：泡间距离矩阵 D（m），与 np.linalg.norm(x[:, None] - x[None], axis=-1) 逐位相同；
      一次力计算里联立求解、F2、粘附力共用这一份
    - delayed_pair_forces(...)：带传播延迟的泡间二次声力 F2（N），各项与 2026-11-07 之前的 NumPy 版相同，
      末位因求和顺序等不同而有舍入差（evidence/20261107_pair_forces_compiled/）
    threads：两者按行（每个泡一行）分给几个 OpenMP 线程（2026-11-15 起）；结果与线程数无关，与以前的单线程
    逐对循环逐位相同（native/pair_forces.cpp 开头的说明）。
    """

    def __init__(self, library, threads=1):
        lib = ctypes.CDLL(str(library))
        pointer = ctypes.c_void_p
        lib.pair_distances.restype = ctypes.c_int
        lib.pair_distances.argtypes = [ctypes.c_int, pointer, ctypes.c_int, pointer]
        lib.delayed_pair_forces.restype = ctypes.c_int
        lib.delayed_pair_forces.argtypes = [
            ctypes.c_int,     # 泡数 n
            pointer,          # x（n x 3，m）
            pointer,          # D（n x n，m）
            pointer,          # 体积振动的 1-8 次谐波（n x 8，复数，m^3）
            pointer,          # 声压 P（n，复数，Pa）
            pointer,          # 全体耦合的基频 u（n，复数）；成对模式为空指针
            pointer,          # chi_zero：每个泡在声压为 0 处的响应（n，复数）
            ctypes.c_double,  # 波数 k（rad/m）
            ctypes.c_double,  # rho (2 pi f)^2
            pointer,          # 每个泡的半径（n，m）
            ctypes.c_double,  # transition_over_sum
            ctypes.c_double,  # soft_core_over_sum
            ctypes.c_int,     # 成对模式加双泡反馈（force_model == "f2_near_field_candidate"）
            ctypes.c_double,  # feedback_end_over_sum
            ctypes.c_int,     # 线程数
            pointer,          # 输出：每个泡受的 F2（n x 3，N）
        ]
        self.lib = lib
        self.threads = int(threads)

    def distances(self, x, out=None):
        """
        泡间距离矩阵 D（n × n，m）。out：给出时（n × n 浮点、按行存放，2026-11-15 起 CPUForces 每条运行
        分配一次）写进它并返回它，内容在下一次调用时被改写；不给时新建。
        """
        x = np.ascontiguousarray(x, dtype=float)
        D = np.empty((len(x), len(x))) if out is None else out
        if self.lib.pair_distances(len(x), x.ctypes.data, self.threads, D.ctypes.data):
            raise ValueError("Coincident bubbles")
        return D

    def delayed_pair_forces(self, x, D, radii_m, harmonics, pressure, physics, chi_zero, fundamental, k):
        """
        带传播延迟（波数 k > 0）的 F2。fundamental=None：成对模式（单泡振动，加双泡反馈）；
        给出全体耦合的基频 u 时，基频项用 u、不加双泡反馈。D 是 distances(x)。
        radii_m：每个泡的半径（m）；chi_zero：每个泡在声压为 0 处的响应（长度 n）。
        """
        x = np.ascontiguousarray(x, dtype=float)
        radii = np.ascontiguousarray(radii_m, dtype=float)
        H = np.ascontiguousarray(harmonics, dtype=complex)
        P = np.ascontiguousarray(pressure, dtype=complex)
        chi0 = np.ascontiguousarray(chi_zero, dtype=complex)
        u = None if fundamental is None else np.ascontiguousarray(fundamental, dtype=complex)
        rho_w2 = physics.density_kg_m3 * (2 * np.pi * physics.frequency_Hz) ** 2
        f = np.empty_like(x)
        status = self.lib.delayed_pair_forces(
            len(x), x.ctypes.data, D.ctypes.data, H.ctypes.data, P.ctypes.data,
            None if u is None else u.ctypes.data, chi0.ctypes.data, k, rho_w2,
            radii.ctypes.data, physics.transition_over_sum, physics.soft_core_over_sum,
            int(physics.force_model == "f2_near_field_candidate"), physics.feedback_end_over_sum,
            self.threads, f.ctypes.data,
        )
        if status == 2:
            raise ValueError("Singular pair closure; no force clipping")
        return f


@numba.njit(cache=True)
def _pairs_within_gap(D, radii, range_m):
    """
    泡对 i < j 中表面间隙 D_ij − (R_i + R_j) < range_m 的，按行的顺序（与 np.nonzero(np.triu(D − R_i − R_j <
    range_m, 1)) 相同，粘附力按同样的顺序相加）。2026-11-12（第二阶段）起代替那个 NumPy 写法：它要建好几个
    n × n 的临时数组（7000 泡时每个 0.4 GB）。返回 (i, j)，int64。
    """
    n = D.shape[0]
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            if D[i, j] - (radii[i] + radii[j]) < range_m:
                count += 1
    first = np.empty(count, dtype=np.int64)
    second = np.empty(count, dtype=np.int64)
    k = 0
    for i in range(n):
        for j in range(i + 1, n):
            if D[i, j] - (radii[i] + radii[j]) < range_m:
                first[k] = i
                second[k] = j
                k += 1
    return first, second


def adhesion_forces(x, D, radii_m, force_N, range_m):
    """Phenomenological short-range adhesion between bubble surfaces (pretraining tier only).

    Not a measured law. Lipid-shelled SonoVue clusters formed by ultrasound stay together for a
    while after the ultrasound is switched off and translate with little deformation (user
    observations, A/B tracking), which neither acoustic coupling model reproduces
    (evidence/polydispersity_static_20261103/ (deleted 2026-11-09, user decision)). A pair whose surface gap h = d - R_i - R_j is below
    range_m attracts along the line of centres with F = force_N (1 - h / range_m)^2: force_N at
    contact (h <= 0), smoothly zero at h = range_m, as in discrete-element adhesive contact
    models. Work to separate a touching pair: force_N range_m / 3. Equal and opposite.
    D: the pair distances (CompiledPairForces.distances, shared within one force evaluation).
    radii_m: the radius of every bubble (m).
    """
    x = np.asarray(x, dtype=float)
    f = np.zeros_like(x)
    if force_N <= 0:
        return f
    # pairs i < j within range, in the order of np.triu_indices (so the sums below add in the
    # same order as when every pair was listed first)
    radii = np.asarray(radii_m, dtype=float)
    i, j = _pairs_within_gap(np.ascontiguousarray(D, dtype=float), radii, float(range_m))
    if len(i) == 0:
        return f
    delta = x[j] - x[i]
    d = D[i, j]
    magnitude = force_N * np.clip(1 - (d - (radii[i] + radii[j])) / range_m, 0, 1) ** 2
    pull = (magnitude / d)[:, None] * delta  # on i, towards j
    np.add.at(f, i, pull)
    np.add.at(f, j, -pull)
    return f


class CPUForces:
    """
    预训练管线专用的力计算器
    职责：输入气泡位置 x，一次性算出：声场声压、初级声辐射力、气泡间次级耦合力、可选粘附力，打包返回合力字典

    【直接 FNM 模式】声场后端：直接在气泡位置上用 FNM 积分圆盘声源，无插值缓存框限制。
                            （discs：WaterDiscs 在 CPU 上，gpu.GPUWaterDiscs 在 GPU 上）

    气泡响应：response 需有 knots 和 query(P)；预训练档用 bubble_response.CarriedApecssResponse

    a. 预训练 CPU 版，和 Warp GPU 内核物理模型一致（F1/F2 力公式相同）；
    b. coupling 二选一：pairwise（冻结模型，经典两两耦合） / collective（集体耦合，需要collective_fundamental）；
    c. wavenumber_rad_m=0：耦合瞬时到达（无传播时延）；k>0 开启声波传播时延；
    d. 粘附力是唯象模型，单独开关；
    e. pair_library：cached_pair_forces_library 编译的库（泡间距离、带传播时延的 F2，2026-11-07 起）；
       radii_m：每个泡的半径（m，2026-11-07 起泡大小不一），F2 近场、粘附的间隙和 χ₀ 都按各泡的半径；
    f. 集体耦合时，__call__ 交出力时最小奇异值检查的结果还没交出（2026-11-07 起；11-12 起检查在力计算里
       算完，结果先存着）：调用者用这组力推动泡之前，必须调用 wait_for_singular_value_check()。
    g. gravity_m_s2 > 0（2026-11-13 起，用户决定）：每个泡受浮力 ρ g (4/3)π R_i³，沿 +z 向上（芯片平放，
       z 竖直向上），R_i 为静止半径，气体密度相对水忽略；0 时没有浮力，与以前相同。
       up_direction（2026-12-28 起，运行开关）：浮力的方向（“上”在本程序坐标里的单位向量）；不写 = +z，与以前逐位相同。
       芯片斜放时“上”不再是 +z，浮力就有一个沿通道的分量。
    h. threads（2026-11-15 起，策略 "force_threads"）：泡间距离、F2（编译库）和集体耦合矩阵 M 的组装（Numba）
       用的线程数，结果与它无关。泡间距离矩阵和 M 各分配一次、每步重复使用（泡数在一个对象里不变）。
    i. coupling_reuse（2026-12-13 起，运行开关，默认 None = 不用，和以前逐位相同）：集体耦合的“旧分解 + 迭代修正”，
       写成 {"tolerance": 相对残差上限, "max_iterations": 最多迭代几次, "factorisation_cost": 可以不写}，见 KeptFactorisation。
       换音调时旧分解作废。
    """
    def __init__(
        self,
        response,
        physics,
        discs,
        coupling="pairwise",
        singular_guard=1e-3,
        wavenumber_rad_m=0.0,
        adhesion_force_N=0.0,
        adhesion_range_m=0.0,
        *,
        pair_library,
        radii_m,
        gravity_m_s2=0.0,
        threads=1,
        coupling_reuse=None,
        up_direction=(0.0, 0.0, 1.0),
    ):
        """
        先检查传进来的设置是否合理，再把它们存起来，并算好一个后面每步都要用的量
        """
        if coupling not in ("pairwise", "collective"):
            raise ValueError("coupling must be 'pairwise' or 'collective'")
        if discs is None:
            raise ValueError("CPUForces needs the disc model (discs); there is no field cache here")
        if discs.frequency != physics.frequency_Hz:
            raise ValueError("Direct field frequency differs from the bubble response frequency")

        # 存下气泡响应（带状态的 APECSS 泡）和物理参数
        self.response, self.physics = response, physics
        # 存下耦合方式和 singular_guard
        self.coupling, self.singular_guard = coupling, singular_guard
        # 存下传播延迟用的波数 k
        self.wavenumber_rad_m = float(wavenumber_rad_m)

        if adhesion_force_N < 0 or (adhesion_force_N > 0 and not adhesion_range_m > 0):
            raise ValueError("Adhesion needs force >= 0 and, when on, a positive range")

        # 存下最大粘附力和作用距离
        self.adhesion_force_N = float(adhesion_force_N)
        self.adhesion_range_m = float(adhesion_range_m)

        # 编译库：泡间距离和带传播时延的 F2（native/pair_forces.cpp），按行分给 threads 个线程
        self.threads = int(threads)
        self.pairs = CompiledPairForces(pair_library, self.threads)

        # 每个泡的半径（m）
        self.radii_m = np.asarray(radii_m, dtype=float)

        # 每步重复使用的工作区（2026-11-15 起）：泡间距离矩阵，集体耦合时还有 M（按列存放，供 zgetrf 就地分解）
        n = len(self.radii_m)
        self.distance_workspace = np.empty((n, n))
        self.coupling_workspace = np.empty((n, n), dtype=complex, order="F") if coupling == "collective" else None

        # 浮力（2026-11-13 起）：每个泡 ρ g (4/3)π R_i³，沿 up_direction（不写 = +z）；gravity_m_s2 = 0 时为 0（不加进合力）
        self.buoyancy_N = np.outer(physics.density_kg_m3 * gravity_m_s2 * (4 / 3) * np.pi * self.radii_m ** 3, up_direction)
        self.gravity_m_s2 = float(gravity_m_s2)

        # 存下圆片声场模型，并按频率选好积分点数（5 MHz 以下是 96）
        # 积分点数由声源自己按登记表给出：圆片 DIRECT_QUADRATURE_ORDERS，方片/矩形片按片的尺寸查 PLATE_QUADRATURE_ORDERS
        self.discs = discs
        self.direct_order = discs.quadrature_order(discs.frequency)
        self.chi_zero = self._chi_zero()
        # 每个声源一路指令。四片 PZT 的芯片是 4 路（顺序 Y-, Y+, X-, X+）；
        # 2026-12-08 起路数取声源的个数，16 片的 helmet 是 16 路（顺序同声源文件里的顺序）
        self.u = np.zeros(len(discs.elements), complex)
        self.calls = 0
        self.min_singular_value = None
        self.pending_check = None  # 最近一次力计算的最小奇异值检查结果（concurrent.futures.Future）
        self.timings = {}  # 最近一次力计算各部分的耗时（s，2026-11-12 起，积分循环写入每步记录）
        self.singular_vector = None  # 上一次求 σ_min 得到的特征向量，下一次的起始向量（2026-11-12 第二阶段起）
        # 集体耦合的“旧分解 + 迭代修正”（2026-12-13 起）；None = 每次力计算都重新分解
        self.reuse = KeptFactorisation(**coupling_reuse) if coupling_reuse and coupling == "collective" else None

    def control(self, amplitude_Pa, phase_rad):
        # 设置激励, 根据当前分段的振幅、相位，更新源向量 u（检查和公式同 CachedWaterBasis.vector）
        a, p = np.asarray(amplitude_Pa, float), np.asarray(phase_rad, float)
        sources = len(self.discs.elements)  # 路数 = 声源个数（四片 PZT 的芯片是 4，helmet 是 16）
        if (
            a.shape != (sources,)
            or p.shape != (sources,)
            or not np.isfinite(a).all()
            or not np.isfinite(p).all()
            or np.any(a < 0)
        ):
            count = "Four" if sources == 4 else str(sources)
            raise ValueError(f"{count} finite independent amplitudes/phases required")
        self.u = a * np.exp(1j * p)

    def _chi_zero(self):
        # 每 1 Pa 声压能让泡的体积振动多大
        # 受力计算里，每个泡的响应系数一般直接用"体积振动 ÷ 声压"算出来。
        # 但某个泡所在位置的声压恰好是 0 时（比如所有通道都关着），这个除法就变成 0 ÷ 0，算不出来
        # 这时就用 χ₀ 代替。泡大小不一（2026-11-07 起），每个泡各有一个 χ₀
        k = self.response.knots[0]
        return self.response.probe(np.full(len(self.radii_m), k + 0j))[:, 0] / k

    def set_frequency(self, discs):
        """
        换驱动频率（预训练档分段切换）：物理参数、声场计算器、积分阶数、传播时延波数和零压响应
        一起换；气泡响应（CarriedApecssResponse）把每个泡的振动状态连续带入新频率。
        """
        from dataclasses import replace

        f = float(discs.frequency)
        self.response.set_frequency(f)
        self.wavenumber_rad_m *= f / self.physics.frequency_Hz
        self.physics = replace(self.physics, frequency_Hz=f)
        self.discs = discs
        self.direct_order = discs.quadrature_order(f)
        self.chi_zero = self._chi_zero()
        if self.reuse is not None:
            self.reuse.forget()

    def __call__(self, x):
        """
        核心计算入口（输入气泡位置 x，返回所有力）
        """
        # ====== discs（direct / direct_gpu） =======================
        # 调用 _warp_discs 计算（direct_gpu；direct 在 CPU 上用 acoustics.WaterDiscs）
        # FNM 直接积分圆盘声源（direct：CPU；direct_gpu：GPU），在气泡位置算出压力基 h、梯度 g；
        # 不受缓存盒子限制，只要在 PZT 圆盘前方有效区域就行。
        timings = {}
        clock = time.perf_counter()
        h, g = self.discs.evaluate(x, self.direct_order)

        self.calls += 1
        P = self.u @ h
        G = np.einsum("i,inj->nj", self.u, g)
        clock = _lap(timings, "field_s", clock)

        # ============== 调用声场中气泡的振动响应模块 =================
        # CarriedApecssResponse（预训练档）：喂入声压 P，C 库做 ODE 积分，更新内部携带的动力学状态，返回 H
        H = self.response.query(P)
        clock = _lap(timings, "response_s", clock)

        # 泡间距离矩阵只算一次（编译库），联立求解、F2、粘附力共用
        D = self.pairs.distances(x, self.distance_workspace)
        clock = _lap(timings, "distances_s", clock)

        if self.coupling == "collective":
            # Numba 组装 M 的线程数（2026-11-15 起）。Numba 默认用全部逻辑核（服务器 32 个）：700 泡运行里组装要
            # 约 6.7 ms，12 个线程约 0.8 ms。OpenMP 线程做完自己那份后先空转一阵再休眠，线程数等于逻辑核数时
            # 空转的线程与还在算的线程抢同一个物理核（推测；改成立即休眠 OMP_WAIT_POLICY=passive 后 32 线程也只要
            # 约 1 ms）；空转多了还会用完服务器容器的 CPU 配额（约 15.4 个核）而被限流
            numba.set_num_threads(self.threads)
            V1, smallest, self.singular_vector = collective_fundamental(
                D, H, P, self.physics, self.chi_zero, self.singular_guard, self.wavenumber_rad_m,
                self.singular_vector, timings, self.coupling_workspace, self.reuse
            )
            fundamental = V1
            clock = _lap(timings, "coupling_s", clock)
        else:
            # 冻结模型，没有集体耦合
            V1 = H[:, 0]
            fundamental = None

        # pair = 次级力（气泡 - 气泡之间的相互耦合力，F2）
        # 波数大于 0（开着传播延迟，这是默认设置）时，用编译库里带延迟的版本
        if self.wavenumber_rad_m > 0:
            pair = self.pairs.delayed_pair_forces(
                x, D, self.radii_m, H, P, self.physics, self.chi_zero, fundamental,
                self.wavenumber_rad_m,
            )
        else:
            pair = pair_forces(x, self.radii_m, H, P, self.physics, self.chi_zero, fundamental)
        clock = _lap(timings, "pair_forces_s", clock)

        # 初级声辐射力（F1）：声场直接作用在气泡上的主辐射力，公式来自声辐射力理论
        primary = -0.5 * np.real(V1[:, None] * np.conj(G))
        clock = _lap(timings, "primary_s", clock)

        out = dict(
            pressure_Pa=P,
            primary_force_N=primary,
            secondary_force_N=pair,
            total_force_N=primary + pair,
        )

        # 可选粘附力叠加
        if self.adhesion_force_N > 0:
            adhesion = adhesion_forces(
                x, D, self.radii_m, self.adhesion_force_N, self.adhesion_range_m
            )
            out.update(adhesion_force_N=adhesion, total_force_N=primary + pair + adhesion)
            clock = _lap(timings, "adhesion_s", clock)
        if self.gravity_m_s2 > 0:
            out.update(buoyancy_force_N=self.buoyancy_N, total_force_N=out["total_force_N"] + self.buoyancy_N)
        self.timings = timings

        # 集体耦合：最小奇异值检查的结果先存着，先交出力；调用者用这组力推动泡之前
        # 调用 wait_for_singular_value_check()（积分循环在接触步之后调用）
        if self.coupling == "collective":
            self.pending_check = smallest

        return out

    def wait_for_singular_value_check(self):
        """
        集体耦合：取最近一次力计算的最小奇异值检查结果，记下最小值；低于 singular_guard 时
        在这里报错（"Near-singular collective response"），这组力不能用来推动泡。成对耦合没有这项检查。
        """
        if self.coupling == "collective":
            self.min_singular_value = min(self.pending_check.result(), self.min_singular_value or np.inf)
