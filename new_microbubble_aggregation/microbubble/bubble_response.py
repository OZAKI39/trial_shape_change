"""APECSS bubble responses with native/apecss_harmonics.c.

CarriedApecssResponse computes the response during a pretraining-tier run: every bubble carries
its own APECSS radial state from step to step (the default bubble response of this tier).
apecss_harmonics() runs one bubble to its settled response with the same driver (a reference for
the carried bubbles). The frozen response tables and their readers were removed with the frozen
HF/LF path on 2026-11-06 (user decision); the table files stay in inputs/response/ as data.
TabulatedApecssResponse (2026-12-06, user decision; run config "response": "apecss_table") reads the
vibration off a table that the run itself fills with the same APECSS bubbles started from rest, one
table per bubble set and frequency; it does not read the frozen tables.
GroupedResponse (2026-12-06, comparison of grouped bubbles) sums the bubbles of a group into
the response of one particle, for runs whose particles each stand for several bubbles.
"""

import json
import hashlib
import subprocess
import time
from pathlib import Path
import numpy as np
from .io import sha

DRIVER_SOURCE = Path(__file__).resolve().parents[1] / "native" / "apecss_harmonics.c"
DRIVER_MARKER = "APECSS_HARMONICS_JSON "
# Bubble, shell and liquid parameters of the APECSS model (configs/pretrain_policy.json
# apecss_response.bubble; same names as the "case" of the admission records
# inputs/response/*/PHYSICS_GATE.json they were copied from).
BUBBLE_KEYS = (
    "radius_m",
    "ambient_pressure_Pa",
    "polytropic_exponent",
    "density_kg_m3",
    "sound_speed_m_s",
    "viscosity_Pa_s",
    "sigma_water_N_m",
    "sigma_initial_N_m",
    "elasticity_N_m",
    "shell_viscosity_kg_s",
)


def shell_parameters(case, radius_m, law):
    """
    半径为 radius_m 的泡的 APECSS 参数（2026-11-07 起泡大小不一，用户决定）：其余参数同 case，
    包膜弹性和包膜粘性随半径变（configs/pretrain_policy.json apecss_response.shell_vs_radius）：
      elasticity = max(case 弹性 + elasticity_N_m_per_um x (R - R_case)[um], elasticity_floor_N_m)
      shell_viscosity = case 粘性 x 10^(shell_viscosity_decades_per_um x (R - R_case)[um])
    斜率是 Tu et al. 2009（J. Acoust. Soc. Am. 126, 2954）图 4 中 SonoVue 数据的拟合
    （evidence/20261107_f2_physics_check/），线经过 case（R_case = 1.78 um），所以 R = R_case 时逐位等于 case。
    """
    shift_um = (radius_m - case["radius_m"]) * 1e6
    elasticity = max(case["elasticity_N_m"] + law["elasticity_N_m_per_um"] * shift_um,
                     law["elasticity_floor_N_m"])
    viscosity = case["shell_viscosity_kg_s"] * 10 ** (law["shell_viscosity_decades_per_um"] * shift_um)
    return dict(case, radius_m=float(radius_m), elasticity_N_m=float(elasticity),
                shell_viscosity_kg_s=float(viscosity))


def apecss_options(bubble, ode_tolerance=1e-10):
    """APECSS options text: Rayleigh-Plesset with acoustic radiation, ideal gas, Marmottant shell.

    This is the model and the ODE tolerance of the frozen tables (inputs/response/; their
    stored responses were reproduced by response_check, removed 2026-11-06). Floats are written
    with repr, so they round-trip exactly. bubble: the parameters named in BUBBLE_KEYS (the
    pretraining tier passes configs/pretrain_policy.json apecss_response.bubble).
    """
    # 看 10 个参数是否都给了，缺哪个就报错，并列出缺了哪些
    missing = [k for k in BUBBLE_KEYS if k not in bubble]
    if missing:
        raise ValueError(f"APECSS bubble parameters missing: {missing}")
    
    # 把 10 个参数都转成浮点数，放进字典 
    v = {k: float(bubble[k]) for k in BUBBLE_KEYS}

    # 10 个值都必须是有限数（不能是无穷大或 NaN），初始表面张力不能为负
    if not all(np.isfinite(x) for x in v.values()) or v["sigma_initial_N_m"] < 0:
        raise ValueError("APECSS bubble parameters must be finite; initial surface tension >= 0")
    
    # 除初始表面张力外（它可以为 0），其余 9 个参数都必须大于 0；ODE 容差也必须大于 0
    if min(x for k, x in v.items() if k != "sigma_initial_N_m") <= 0 or not ode_tolerance > 0:
        raise ValueError("APECSS bubble parameters and ODE tolerance must be positive")
    
    # 外壳的初始表面张力不能大于水的表面张力。
    # Marmottant 模型里，外壳的表面张力最大只能到水的值（外壳破裂时就是水的表面张力），超过就不符合这个模型
    if v["sigma_initial_N_m"] > v["sigma_water_N_m"]:
        raise ValueError("Marmottant initial surface tension cannot exceed that of water")
    
    # 气泡本身：用带声辐射的 Rayleigh–Plesset 方程描述半径怎么随时间变化
    # 气泡表面：用 Marmottant 模型描述脂质外壳
    # APECSS 解方程时允许的误差，预训练档用 1e-8
    return (
        "BUBBLE\n"
        f"InitialRadius {v['radius_m']!r}\n"
        "RPModel RPAR\n"
        f"PressureAmbient {v['ambient_pressure_Pa']!r}\n"
        "END\n\n"
        "GAS\n"
        "EoS IG\n"
        f"PolytropicExponent {v['polytropic_exponent']!r}\n"
        "END\n\n"
        "LIQUID\n"
        f"ReferenceDensity {v['density_kg_m3']!r}\n"
        f"ReferenceSoundSpeed {v['sound_speed_m_s']!r}\n"
        f"Viscosity {v['viscosity_Pa_s']!r}\n"
        "END\n\n"
        "INTERFACE\n"
        f"SurfaceTensionCoeff {v['sigma_water_N_m']!r}\n"
        "LipidCoatingModel Marmottant\n"
        f"SigmaInit {v['sigma_initial_N_m']!r}\n"
        f"Elasticity {v['elasticity_N_m']!r}\n"
        f"DilatationalViscosity {v['shell_viscosity_kg_s']!r}\n"
        "END\n\n"
        "ODESOLVER\n"
        f"Tolerance {float(ode_tolerance)!r}\n"
        "END\n"
    )


LIBRARY_FLAGS = ["-O3", "-fPIC", "-shared", "-fopenmp", "-DAPECSS_HARMONICS_LIBRARY"]
EXECUTABLE_FLAGS = ["-O3"]


def apecss_sources(apecss_dir):
    """(resolved apecss_dir, include/apecss.h, sorted src/*.c, SHA-256 over all of them)."""
    apecss_dir = Path(apecss_dir).expanduser().resolve()
    sources = sorted((apecss_dir / "src").glob("*.c"))
    header = apecss_dir / "include" / "apecss.h"
    if not sources or not header.is_file():
        raise FileNotFoundError(f"No APECSS sources (src/*.c, include/apecss.h) in {apecss_dir}")
    digest = hashlib.sha256()
    for p in [header, *sources]:
        digest.update(p.relative_to(apecss_dir).as_posix().encode() + b"\0" + sha(p).encode())
    return apecss_dir, header, sources, digest.hexdigest()


def build_apecss_harmonics(apecss_dir, out_dir, compiler="gcc", library=False):
    """Compile native/apecss_harmonics.c together with the APECSS sources in apecss_dir.

    library=False: the command-line driver (key "executable"); library=True: the shared library
    of carried bubbles used by CarriedApecssResponse (key "library", OpenMP).
    """
    apecss_dir, header, sources, source_sha256 = apecss_sources(apecss_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if library:
        target = out_dir / "libapecss_harmonics.so"
        cmd = [compiler, *LIBRARY_FLAGS]
    else:
        target = out_dir / "apecss_harmonics"
        cmd = [compiler, *EXECUTABLE_FLAGS]
    cmd += ["-I", str(header.parent), str(DRIVER_SOURCE), *map(str, sources)]
    cmd += ["-lm", "-o", str(target)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("APECSS driver build failed:\n" + r.stderr[-4000:])

    def git(*args):
        g = subprocess.run(["git", "-C", str(apecss_dir), *args], capture_output=True, text=True)
        return g.stdout.strip() if g.returncode == 0 else None

    kind = "library" if library else "executable"
    return {
        kind: str(target),
        f"{kind}_sha256": sha(target),
        "driver_sha256": sha(DRIVER_SOURCE),
        "apecss_dir": str(apecss_dir),
        "apecss_commit": git("rev-parse", "HEAD"),
        "apecss_source_changes": git("status", "--porcelain", "--", "src", "include"),
        "apecss_source_sha256": source_sha256,
        "command": cmd,
    }


def cached_apecss_library(apecss_dir, cache_dir, compiler="gcc"):
    """The carried-bubble library of build_apecss_harmonics(library=True), compiled once per
    source set.

    Entry cache_dir/<key[:16]>/ with key = SHA-256 of the driver source, the APECSS sources,
    the compiler and LIBRARY_FLAGS: a changed source, compiler or flag gives a new entry, and an
    entry is never rebuilt or overwritten. A new entry is compiled in a staging folder and then
    renamed, so runs starting together never load a half-written library. Returns the build
    record (BUILD.json of the entry) plus "cached": True when the entry already existed.
    """
    import shutil
    import tempfile

    apecss_dir, _, _, source_sha256 = apecss_sources(apecss_dir)
    key_text = json.dumps([sha(DRIVER_SOURCE), source_sha256, compiler, LIBRARY_FLAGS])
    key = hashlib.sha256(key_text.encode()).hexdigest()
    cache_dir = Path(cache_dir)
    entry = cache_dir / key[:16]
    cached = (entry / "BUILD.json").is_file()
    if not cached:
        cache_dir.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".staging_", dir=cache_dir))
        record = build_apecss_harmonics(apecss_dir, staging, compiler, library=True)
        record.update(library=str(entry / Path(record["library"]).name), cache_key=key)
        (staging / "BUILD.json").write_text(json.dumps(record, indent=1))
        try:
            staging.rename(entry)
        except OSError:  # another run finished the same entry first; use that one
            shutil.rmtree(staging)
    return dict(json.loads((entry / "BUILD.json").read_text()), cached=cached)


def apecss_harmonics(
    executable,
    options_path,
    frequency_Hz,
    pressure_Pa,
    *,
    tolerance=1e-6,
    min_cycles=4,
    max_cycles=400,
    cycles=None,
    history=False,
    timeout_s=600,
):
    """Settled volume harmonics of one bubble at one drive (see native/apecss_harmonics.c).

    status CONVERGED: harmonics no longer change (estimated remaining relative error <= tolerance);
    PERIOD_DOUBLING / NOT_CONVERGED / SOLVER_FAILED: no single settled response, not usable as one.
    cycles=N runs exactly N cycles instead (status FIXED_CYCLES), as the frozen tables did with 48.
    """
    args = [str(executable), "-options", str(options_path)]
    args += ["-freq", repr(float(frequency_Hz)), "-amp", repr(float(pressure_Pa))]
    args += ["-tol", repr(float(tolerance)), "-mincycles", str(int(min_cycles))]
    args += ["-maxcycles", str(int(max_cycles))]
    if cycles is not None:
        args += ["-cycles", str(int(cycles))]
    if history:
        args.append("-history")
    r = subprocess.run(args, capture_output=True, text=True, timeout=timeout_s)
    lines = [s for s in r.stdout.splitlines() if s.startswith(DRIVER_MARKER)]
    if r.returncode not in (0, 3) or len(lines) != 1:
        raise RuntimeError(
            f"APECSS driver exit {r.returncode}:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
        )
    out = json.loads(lines[0][len(DRIVER_MARKER) :])
    if out["status"] != "SOLVER_FAILED":
        out["harmonics_m3"] = np.array(out.pop("harmonics_re_m3")) + 1j * np.array(
            out.pop("harmonics_im_m3")
        )
        if out["estimated_relative_error"] < 0:
            out["estimated_relative_error"] = float("inf")
    return out


CARRIED_STATUS = (
    "CONVERGED",
    "NOT_CONVERGED",
    "PERIOD_DOUBLING",
    "SOLVER_FAILED",
    "ZERO_DRIVE",
    "FIXED_CYCLES",
)
CARRIED_TALLIES = 17  # mean, then cos/sin of harmonics 1..8 (native/apecss_harmonics.c)


class CarriedApecssResponse:
    """
     带记忆（携带状态）的气泡动力学求解器，是 APECSS 模型的 Python 封装对象，
     底层调用编译好的 C 库，只给预训练管线（run_pretrain，response="apecss"）用
    """
    def __init__(
        self,
        library,
        options_paths,
        frequency_Hz,
        *,
        tolerance=1e-3,
        min_cycles_warm=1,
        min_cycles_cold=4,
        max_cycles=400,
        q_refresh=10,
        threads=1,
    ):
        """
        加载编译好的 APECSS C 库，告诉 Python 怎么调用它，然后为每个气泡建一份 APECSS 状态，并准备好几个计数用的变量
        options_paths：每个泡一个 APECSS 输入文件（2026-11-07 起泡大小不一，各泡的半径和包膜参数不同）
        """
        import ctypes

        # 加载编译好的 APECSS 动态库
        lib = ctypes.CDLL(str(library))
        lib.carried_create.restype = ctypes.c_void_p
        lib.carried_create.argtypes = [ctypes.c_char_p, ctypes.c_double]
        lib.carried_rest_volume.restype = ctypes.c_double
        lib.carried_rest_volume.argtypes = [ctypes.c_void_p]
        dp = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        ip = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
        lib.carried_advance.restype = ctypes.c_int
        lib.carried_advance.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, dp, dp]
        lib.carried_advance.argtypes += [ctypes.c_double] + [ctypes.c_int] * 5
        lib.carried_advance.argtypes += [dp, ip, ip, dp, dp]
        lib.carried_stats.argtypes = [ctypes.c_void_p] + [ctypes.POINTER(ctypes.c_long)] * 2
        lib.carried_free.argtypes = [ctypes.c_void_p]
        lib.carried_set_frequency.restype = ctypes.c_int
        lib.carried_set_frequency.argtypes = [ctypes.c_void_p, ctypes.c_double]

        # 记下：加载好的库、气泡个数、每个泡的 APECSS 输入文件路径（转成 C 能读的字节串）、当前频率，以及推进时用的设置
        self.options = [str(path).encode() for path in options_paths]
        self._ctypes, self.lib, self.n = ctypes, lib, len(self.options)
        self.frequency_Hz = float(frequency_Hz)
        self.settings = dict(
            tolerance=float(tolerance),
            min_cycles_warm=int(min_cycles_warm),
            min_cycles_cold=int(min_cycles_cold),
            max_cycles=int(max_cycles),
            q_refresh=int(q_refresh),
            threads=int(threads),
        )

        # 调用 n 次 carried_create，为每个泡建一份自己的 APECSS 状态；每个泡的静止体积
        self.handles = self._create()
        self.rest_volume_m3 = np.array([lib.carried_rest_volume(h) for h in self.handles])
        self.knots = np.array([1.0, np.inf])
        self.last_P = self.last_H = None
        self.calls = self.cache_hits = 0
        self.frequency_switches = 0
        self.seconds = 0.0
        self.cycles_per_call = []

    def _create(self):
        """
        按每个泡的输入文件新建 n 个气泡，返回它们的"句柄"数组
        """
        h = [self.lib.carried_create(options, self.frequency_Hz) for options in self.options]
        return (self._ctypes.c_void_p * self.n)(*h)

    def _advance(self, handles, P):
        """
        把所有气泡在各自的声压下往前推进，直到振动稳定，然后取出每个泡的体积振动
        """
        n = len(P)
        if n != len(handles):
            raise ValueError("One pressure per bubble required")
        H = np.zeros((n, CARRIED_TALLIES))
        cycles, status = np.zeros(n, np.int32), np.zeros(n, np.int32)
        estimate, extrema = np.zeros(n), np.zeros((n, 2))
        s = self.settings

        # 调用 C 推进所有泡
        failures = self.lib.carried_advance(
            handles,
            n,
            np.ascontiguousarray(P.real),
            np.ascontiguousarray(P.imag),
            s["tolerance"],
            s["min_cycles_warm"],
            s["min_cycles_cold"],
            s["max_cycles"],
            s["q_refresh"],
            s["threads"],
            H,
            cycles,
            status,
            estimate,
            extrema,
        )

        if failures:
            bad = sorted({CARRIED_STATUS[v] for v in status if v not in (0, 4)})
            raise ValueError("APECSS_CARRIED_" + "_".join(bad))
        
        # 换算成体积振动返回（每个泡乘自己的静止体积）
        harmonics = self.rest_volume_m3[:, None] * (H[:, 1::2] - 1j * H[:, 2::2])
        return harmonics, cycles

    def query(self, P):
        """
        询问"在这组声压下，每个泡怎么振动"的入口，供受力模块调用
        每一步算力时，受力模块先算出每个泡位置上的声压 P，
        然后调用它，拿回每个泡的体积振动 H，再用来算一次力 F1 和泡间力 F2
        """
        # 把传进来的声压统一转成复数数组：每个泡一个复数，同时表示幅值和相位
        P = np.asarray(P, complex)
        
        # 如果这次的声压和上一次完全一样，比如这一段四路都关着、声压全是 0，就直接返回上次的结果，不重新算
        if self.last_P is not None and np.array_equal(P, self.last_P):
            self.cache_hits += 1
            return self.last_H.copy()

        # 正常情况：调用上一个函数 _advance，让所有泡带着各自的状态在这组声压下往前推进到振动稳定，取回体积振动
        begin = time.perf_counter()
        harmonics, cycles = self._advance(self.handles, P)
        self.seconds += time.perf_counter() - begin
        self.calls += 1
        self.cycles_per_call.append(cycles)

        # 把这次的声压和结果存起来，供下一次比较
        self.last_P, self.last_H = P.copy(), harmonics
        return harmonics.copy()

    def probe(self, P):
        """
        临时探测：用一批全新的气泡，从静止开始，在给定声压下算出振动，算完就把这批泡删掉
        P：每个泡一个声压（长度 n）；第 k 个探测泡用第 k 个泡的输入文件（同样的半径和包膜）
        """
        P = np.asarray(P, complex)
        probe = self._create()    # 按每个泡的输入文件新建 n 个从静止开始的气泡，拿到它们的句柄
        try:
            return self._advance(probe, P)[0]
        finally:
            for h in probe:
                self.lib.carried_free(h)

    def set_frequency(self, frequency_Hz):
        """
        在控制段切换到新频率时调用：让所有正在运行的泡改用新的驱动频率，
        并且每个泡带着自己当前的状态继续，不从头开始
        """
        f = float(frequency_Hz)
        if not (np.isfinite(f) and f > 0):
            raise ValueError("Positive finite frequency required")
        
        # 对每个泡调用 C 函数
        # 更新频率相关的量： 周期 T = 1/f、角频率 ω = 2πf、驱动频率
        # 限制下一步的积分步长（APECSS 内部解气泡振动方程用的时间步）： 不超过新周期的 1/64，之后再自动调整
        for h in self.handles:
            if self.lib.carried_set_frequency(h, f):
                raise ValueError("APECSS_CARRIED_FREQUENCY")

        self.frequency_Hz = f               # Python 这边也记下新频率
        self.last_P = self.last_H = None    # 清空上一次的声压和结果。频率变了，即使声压恰好一样，响应也不同，不能直接沿用
        self.frequency_switches += 1

    def stats(self):
        """
        Settings and cycle counts of the carried bubbles (written next to a run).
        """
        c = np.array(self.cycles_per_call) if self.cycles_per_call else np.zeros((0, self.n))
        later = c[1:]
        return dict(
            settings=self.settings,
            frequency_Hz=self.frequency_Hz,
            frequency_switches=self.frequency_switches,
            calls=self.calls,
            cache_hits=self.cache_hits,
            seconds_in_apecss=self.seconds,
            cycles_total=int(c.sum()),
            cycles_per_bubble_call_mean=float(c.mean()) if c.size else None,
            cycles_first_call_max=int(c[0].max()) if len(c) else None,
            cycles_later_calls_max=int(later.max()) if later.size else None,
            cycles_later_calls_histogram={
                int(k): int(v) for k, v in zip(*np.unique(later, return_counts=True))
            },
        )

    def close(self):
        if self.handles is not None:
            for h in self.handles:
                self.lib.carried_free(h)
            self.handles = None


HARMONIC_ORDERS = np.arange(1, 9)  # 体积振动的 1–8 次谐波
# 声压反号等于相位转半圈：H_n(−a) = (−1)^n H_n(a)，所以每 Pa 的振动 H_n(a) / a 在奇次谐波上左右相同，偶次谐波上反号
MIRROR = (-1.0) ** (HARMONIC_ORDERS + 1)


class TabulatedApecssResponse:
    """
    振动查表（2026-12-06，用户决定；运行配置 "response": "apecss_table"）。

    现算（CarriedApecssResponse.query）每一步都让每个泡的 APECSS 状态接着往前算到稳定。这里改成：每个泡先在一排
    声压（0、step、2 step、…，step = pressure_step_Pa）上各算一次"从静止开始、算到稳定"的振动
    （response.probe，与现算同一个 APECSS 模型、同一份泡参数），存成表；运行中每一步只按泡所在位置的声压在表里
    插值，不再调用 APECSS。受力模块（forces.CPUForces）和 GroupedResponse 把它当成普通的响应对象用。

    1. 表里存每 Pa 的体积振动 H_n(a) / a（档数 × 泡数 × 8 次谐波，a 是声压的幅值）。a = 0 那一档：基频取 1 Pa
       下的响应（与 CPUForces 的 χ₀ 是同一个数），2–8 次谐波取 0（声压趋于 0 时它们比声压降得快）。
    2. 插值：声压幅值落在第 j 档和第 j + 1 档之间时，取第 j − 1、j、j + 1、j + 2 四档，用过这四点的三次多项式。
       j = 0 时的"第 −1 档"由对称性得到（MIRROR）。
    3. 相位：声压的相位是 φ 时，n 次谐波乘 e^(i n φ)（CarriedApecssResponse 的结果也满足这个关系）。
    4. 表按需加长：某一步的声压超出已有的档时补算缺的档（每补一档，所有泡各从静止算一次），所以表没有上限。
       插值只用相邻四档，所以同一个泡、同一个频率、同一个声压查到的值与表是什么时候加长的无关。
    5. 每个频率一张表：换频率时换表，换回用过的频率时沿用已有的表。

    与现算的差别有两处：现算的泡带着上一步的状态接着算，表里的泡每次都从静止算起；另有插值的误差。实测见
    evidence/20261206_vibration_table/。response 里那批带状态的泡在这里不往前算，只用它的 probe。
    """

    def __init__(self, response, pressure_step_Pa):
        self.response = response
        self.n, self.knots = response.n, response.knots
        self.frequency_Hz = response.frequency_Hz
        self.pressure_step_Pa = float(pressure_step_Pa)
        self.tables = {self.frequency_Hz: self._zero_pressure_table()}  # 频率（Hz）→ 每 Pa 的体积振动表
        self.lookups = 0
        self.seconds_in_lookup = self.seconds_building = 0.0

    def _zero_pressure_table(self):
        """当前频率的表的第 0 档（声压为 0）：基频取 1 Pa 下每 Pa 的响应（同 CPUForces._chi_zero），谐波为 0。"""
        first = np.zeros((1, self.n, 8), dtype=complex)
        k = self.knots[0]
        first[0, :, 0] = self.response.probe(np.full(self.n, k + 0j))[:, 0] / k
        return first

    def _extend(self, top):
        """当前频率的表至少要有第 0 到第 top 档：缺的每一档，所有泡各从静止算一次。返回这张表。"""
        table = self.tables[self.frequency_Hz]
        if top < len(table):
            return table
        begin = time.perf_counter()
        pressures = self.pressure_step_Pa * np.arange(len(table), top + 1)
        added = [self.response.probe(np.full(self.n, a + 0j)) / a for a in pressures]
        self.tables[self.frequency_Hz] = table = np.concatenate([table, added])
        self.seconds_building += time.perf_counter() - begin
        return table

    def query(self, P):
        """每个泡所在位置的声压 P（复数）→ 每个泡的体积振动谐波（泡数 × 8），由表插值得到。"""
        P = np.asarray(P, complex)
        a = np.abs(P)
        position = a / self.pressure_step_Pa
        cell = np.floor(position).astype(np.int64)  # 声压幅值落在第 cell 档和第 cell + 1 档之间
        table = self._extend(int(cell.max()) + 2)

        begin = time.perf_counter()
        t = (position - cell)[:, None]  # 在这两档之间的位置，0–1
        bubble = np.arange(self.n)
        below = np.where((cell > 0)[:, None], table[np.maximum(cell - 1, 0), bubble], MIRROR * table[1, bubble])
        per_pascal = (
            -t * (t - 1) * (t - 2) / 6 * below
            + (t + 1) * (t - 1) * (t - 2) / 2 * table[cell, bubble]
            - (t + 1) * t * (t - 2) / 2 * table[cell + 1, bubble]
            + (t + 1) * t * (t - 1) / 6 * table[cell + 2, bubble]
        )
        harmonics = per_pascal * a[:, None] * np.exp(1j * np.angle(P)[:, None] * HARMONIC_ORDERS)
        self.seconds_in_lookup += time.perf_counter() - begin
        self.lookups += 1
        return harmonics

    def probe(self, P):
        """从静止开始现算（CarriedApecssResponse.probe），不查表；CPUForces 用它求 χ₀。"""
        return self.response.probe(P)

    def set_frequency(self, frequency_Hz):
        """换驱动频率：换成该频率的表；第一次用到这个频率时新建（只有第 0 档，其余按需补）。"""
        self.response.set_frequency(frequency_Hz)
        self.frequency_Hz = self.response.frequency_Hz
        if self.frequency_Hz not in self.tables:
            self.tables[self.frequency_Hz] = self._zero_pressure_table()

    def stats(self):
        """APECSS 泡的统计（这里不往前算带状态的泡，calls 为 0），外加表的档距、每个频率的表顶、查表次数和耗时。"""
        step = self.pressure_step_Pa
        return dict(self.response.stats(), table=dict(
            pressure_step_Pa=step,
            top_pressure_Pa={f"{f:.0f}": step * (len(table) - 1) for f, table in self.tables.items()},
            lookups=self.lookups,
            seconds_in_lookup=self.seconds_in_lookup,
            seconds_building=self.seconds_building,
        ))

    def close(self):
        self.response.close()


class GroupedResponse:
    """
    一个粒子代表一组泡时的振动响应（2026-12-06，"分组前后对比"，用户决定；只有起始状态带 groups 的运行用它）。

    受力模块（forces.CPUForces）把它当成普通的响应对象用：给每个粒子（组）所在处的声压，拿回每个粒子的体积振动。
    里面仍是 APECSS 泡（response：现算的 CarriedApecssResponse，或查表的 TabulatedApecssResponse），只是多了"从泡到组"的合计：

    1. 一组里的泡都按组中心处的声压算各自的振动（现算时 APECSS 泡带状态）。member_source 说明每个成员泡的振动取自哪一个
       APECSS 泡：每个成员各算一个（response 里的泡数 = 成员数），或者一组只算一个代表泡、组内成员都用它
       （response 里的泡数 = 组数）。
    2. 基频：组内的泡互相影响，按成员在起始时刻的相对位置（member_positions_m，之后当作不变）联立求解
       (I + χ K) u = χ p，K_ab = ρω² e^(−ik d_ab) / (4π d_ab)（与 forces.collective_fundamental 同一个核），
       组的基频体积振动是 u 之和。组与组之间的影响不在这里算：CPUForces 拿这个和当作一个粒子的振动，
       再在粒子之间做同样的联立求解。
    3. 2–8 次谐波：成员的谐波直接相加（逐泡模型里高次谐波也不联立）。

    近似所在：别的组对本组每个成员的影响，按组中心之间的距离算（各成员看到的外来声压相同）；组的内部形状不变。
    sound_speed_m_s：泡间耦合的传播时延用的声速；None 表示不考虑时延（k = 0）。
    device（2026-12-24 起的运行开关，默认 None = 在处理器上算，和以前逐位相同）：给了显卡（如 "cuda:0"）时，第 2、3 步放到
    显卡上算（gpu.GPUGroupSolve：各组按自己的组员数列主元消元）；和处理器上算的只差舍入（实测相对差约 1e-15）。
    """

    def __init__(self, response, member_group, member_source, member_positions_m, density_kg_m3, sound_speed_m_s, device=None):
        self.response = response
        self.knots = response.knots
        self.density_kg_m3 = float(density_kg_m3)
        self.sound_speed_m_s = sound_speed_m_s
        member_group = np.asarray(member_group, dtype=np.int64)
        self.member_source = np.asarray(member_source, dtype=np.int64)
        self.groups = int(member_group.max()) + 1

        # 每个 APECSS 泡属于哪一组（按它所在组的中心声压驱动）
        self.source_group = np.zeros(response.n, dtype=np.int64)
        self.source_group[self.member_source] = member_group

        # 把成员排成 组数 × 最大组员数 的表：slots 是成员编号，filled 标出真有成员的格子（空格子的振动恒为 0）
        counts = np.bincount(member_group, minlength=self.groups)
        order = np.argsort(member_group, kind="stable")
        column = np.arange(len(order)) - np.repeat(np.cumsum(counts) - counts, counts)
        self.slots = np.zeros((self.groups, int(counts.max())), dtype=np.int64)
        self.filled = np.zeros(self.slots.shape, dtype=bool)
        self.slots[member_group[order], column] = order
        self.filled[member_group[order], column] = True

        # 组内成员两两之间的距离（m）；对角线和空格子记为无穷远（耦合为 0）
        positions = np.asarray(member_positions_m, dtype=float)[self.slots]
        distance = np.linalg.norm(positions[:, :, None, :] - positions[:, None, :, :], axis=-1)
        pair = self.filled[:, :, None] & self.filled[:, None, :] & ~np.eye(self.slots.shape[1], dtype=bool)
        self.distance_m = np.where(pair, distance, np.inf)
        self.kernel = self._kernel(response.frequency_Hz)

        # 组内联立放到显卡上算（运行开关；不开时不载入 Warp）
        self.on_gpu = None
        if device is not None:
            from .gpu import GPUGroupSolve

            self.on_gpu = GPUGroupSolve(self.member_source[self.slots], counts, self.kernel, response.n, device)

    def _kernel(self, frequency_Hz):
        """组内耦合核 K（组数 × 组员 × 组员）：ρω² e^(−ik d) / (4π d)，k = ω / 声速（不考虑时延时为 0）。"""
        omega = 2 * np.pi * frequency_Hz
        wavenumber = 0.0 if self.sound_speed_m_s is None else omega / self.sound_speed_m_s
        finite = np.isfinite(self.distance_m)
        d = np.where(finite, self.distance_m, 1.0)
        kernel = self.density_kg_m3 * omega**2 * np.exp(-1j * wavenumber * d) / (4 * np.pi * d)
        return np.where(finite, kernel, 0.0)

    def _per_group(self, source_harmonics, P):
        """由每个 APECSS 泡的谐波（泡数 × 8）和每组的声压 P（组数）得到每组的谐波（组数 × 8）。"""
        if self.on_gpu is not None:
            return self.on_gpu(source_harmonics, P)
        members = source_harmonics[self.member_source][self.slots] * self.filled[:, :, None]  # 组 × 组员 × 8
        driven = np.abs(P) > 0
        chi = members[:, :, 0] / np.where(driven, P, 1)[:, None]  # 每个成员每 Pa 的基频体积振动；P = 0 的组为 0
        matrix = np.eye(self.slots.shape[1]) + chi[:, :, None] * self.kernel
        fundamental = np.linalg.solve(matrix, (chi * P[:, None])[:, :, None])[:, :, 0]
        harmonics = members.sum(axis=1)
        harmonics[:, 0] = fundamental.sum(axis=1)
        return harmonics

    def query(self, P):
        """每个粒子（组）处的声压 P → 每个粒子的体积振动谐波（组数 × 8），APECSS 泡带着状态往前推进。"""
        P = np.asarray(P, complex)
        return self._per_group(self.response.query(P[self.source_group]), P)

    def probe(self, P):
        """同 query，但用一批从静止开始的临时泡（CarriedApecssResponse.probe），不动运行中的泡。"""
        P = np.asarray(P, complex)
        return self._per_group(self.response.probe(P[self.source_group]), P)

    def set_frequency(self, frequency_Hz):
        """换驱动频率：APECSS 泡带着状态换频率，组内耦合核按新频率重算。"""
        self.response.set_frequency(frequency_Hz)
        self.kernel = self._kernel(float(frequency_Hz))
        if self.on_gpu is not None:
            self.on_gpu.set_coupling(self.kernel)

    def stats(self):
        """APECSS 泡的统计（CarriedApecssResponse.stats），外加组数、成员数和实际计算的 APECSS 泡数。"""
        return dict(self.response.stats(), groups=self.groups, members=len(self.member_source),
                    apecss_bubbles=self.response.n)

    def close(self):
        self.response.close()
