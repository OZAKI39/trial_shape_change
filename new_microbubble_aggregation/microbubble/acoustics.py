"""Finite circular water sources: pressure and gradient of the four PZT discs (SI).

FNM single integral: Kelly & McGough (2006), Eq. 9, PMC2117898.
The source amplitude is rho*c*v_n (Pa-equivalent), not measured face pressure.
Re[P exp(+i omega t)]; no PDMS reflection, elastic waves or mutual source scattering.
The field is evaluated directly at the bubbles (WaterDiscs; gpu.GPUWaterDiscs on the GPU).
The stored cubic field cache and its interpolation were removed with the frozen HF/LF path on
2026-11-06 (user decision); the cache files stay in inputs/fields/ as data.
"""

from functools import lru_cache
import numpy as np
from numpy.polynomial.legendre import leggauss


@lru_cache(maxsize=8)
def _gauss_legendre(order):
    return leggauss(order)


def gauss_legendre(order):
    """leggauss(order), computed once per order; returns copies (identical numbers)."""
    if isinstance(order, bool) or int(order) != order or order < 1:
        raise ValueError("Quadrature order must be a positive integer")
    nodes, weights = _gauss_legendre(int(order))
    return nodes.copy(), weights.copy()


class WaterDiscs:
    def __init__(self, elements, frequency_Hz=2.5e6, sound_speed_m_s=1500.0):
        self.elements = elements
        self.frequency = float(frequency_Hz)
        self.k = 2 * np.pi * self.frequency / sound_speed_m_s

    def quadrature_order(self, frequency_Hz):
        """Registered FNM order of the discs at this frequency (DIRECT_QUADRATURE_ORDERS)."""
        return direct_quadrature_order(frequency_Hz)

    def evaluate(self, points, order=48):
        """Pressure and analytic derivative of the SAME converged integral."""
        x = np.atleast_2d(points)
        nodes, weights = gauss_legendre(order)
        cs = np.cos((nodes + 1) * np.pi / 2)
        weights = weights / 2
        pressures, gradients = [], []
        for e in self.elements:
            n = np.asarray(e["normal_local"], float)
            delta = x - e["center_local_m"]
            z = delta @ n
            lateral = delta - z[:, None] * n
            r = np.linalg.norm(lateral, axis=1)
            a = e["active_diameter_m"] / 2
            if np.any(z <= 0) or not np.isfinite(x).all():
                raise ValueError("Only finite points in front of each piston are admitted")
            rr, zz = r[:, None], z[:, None]
            D = rr**2 + a * a - 2 * a * rr * cs
            N = a * (a - rr * cs)
            W = N / D
            d = np.sqrt(zz**2 + D)
            E = np.exp(-1j * self.k * d)
            E0 = np.exp(-1j * self.k * zz)
            Wr = (-a * cs * D - N * (2 * rr - 2 * a * cs)) / D**2
            p = ((W * (E0 - E)) * weights).sum(1)
            pr = ((Wr * (E0 - E) + W * 1j * self.k * E * (rr - a * cs) / d) * weights).sum(1)
            pz = ((W * (-1j * self.k * E0 + 1j * self.k * E * zz / d)) * weights).sum(1)
            direction = np.divide(
                lateral, r[:, None], out=np.zeros_like(lateral), where=r[:, None] > 0
            )
            pressures.append(p)
            gradients.append(pz[:, None] * n + pr[:, None] * direction)
        return np.asarray(pressures), np.asarray(gradients)

    def rayleigh_reference(self, points, radial_order=64, angular_order=192):
        """Independent two-dimensional area quadrature including its derivative."""
        x = np.atleast_2d(points)
        t, w = leggauss(radial_order)
        angle = np.arange(angular_order) * 2 * np.pi / angular_order
        pp, gg = [], []
        for e in self.elements:
            n = np.asarray(e["normal_local"], float)
            u = np.cross(n, [0, 0, 1])
            u /= np.linalg.norm(u)
            v = np.cross(n, u)
            a = e["active_diameter_m"] / 2
            r = (t + 1) * a / 2
            src = np.asarray(e["center_local_m"]) + (
                r[:, None, None]
                * (np.cos(angle)[None, :, None] * u + np.sin(angle)[None, :, None] * v)
            ).reshape(-1, 3)
            weights = np.repeat(w * a / 2 * r * 2 * np.pi / angular_order, angular_order)
            dvec = x[:, None, :] - src
            d = np.linalg.norm(dvec, axis=-1)
            wave = np.exp(-1j * self.k * d)
            pp.append(1j * self.k / (2 * np.pi) * np.sum(wave / d * weights, axis=1))
            gg.append(
                1j
                * self.k
                / (2 * np.pi)
                * np.sum((wave * (-1j * self.k * d - 1) / d**3 * weights)[..., None] * dvec, axis=1)
            )
        return np.asarray(pp), np.asarray(gg)


class WaterSquares:
    """Finite square or rectangular water sources (the 5.4 mm square PZT plates of the Y-channel chip,
    2026-11-09; the 7 x 8 mm plates of the T-channel chip, 2026-11-17): pressure and gradient (SI), same
    amplitude (rho*c*v_n, Pa-equivalent), time convention and interface as WaterDiscs (elements,
    frequency, k, evaluate(points, order)).

    FNM for a planar polygonal piston (McGough 2004, rectangular pistons, JASA 115:1934): the
    Rayleigh integral ik/(2 pi) * integral of exp(-ikR)/R dS, written in polar coordinates about
    the projection q of the field point onto the face, integrates exactly along each ray; what
    remains is one integral along each edge,
        p = 1/(2 pi) * sum over edges of integral_0^L (exp(-ikz) - exp(-ikR(u))) * l / s(u)^2 du,
    with z the height above the face, s(u) the in-plane distance from q to the point u along the
    edge, R = sqrt(z^2 + s^2), and l the signed distance from q to the edge line (positive on the
    inner side; edges counter-clockwise). l / s^2 du is the angle the edge element subtends at q,
    so the sum is right with q inside or outside the face, and (exp(-ikz) - exp(-ikR)) / s^2 stays
    finite as s -> 0. The gradient differentiates the same integrand (Gauss-Legendre on each edge).

    Element keys: center_local_m, normal_local (into the water), side_m, edge_axis_local (one
    in-plane edge direction). side_m is one length (square) or two, [along edge_axis_local, along
    normal x edge_axis_local] (rectangle); see plate_halves.
    """

    def __init__(self, elements, frequency_Hz=2.5e6, sound_speed_m_s=1500.0):
        self.elements = elements
        self.frequency = float(frequency_Hz)
        self.k = 2 * np.pi * self.frequency / sound_speed_m_s

    def quadrature_order(self, frequency_Hz):
        """Registered FNM order per edge of these plates at this frequency: the table checked for their size
        (PLATE_QUADRATURE_ORDERS; all plates of one chip have the same size)."""
        (size,) = {tuple(sorted(np.broadcast_to(np.asarray(e["side_m"], float), 2).tolist())) for e in self.elements}
        return square_quadrature_order(frequency_Hz, PLATE_QUADRATURE_ORDERS[size])

    def evaluate(self, points, order=48):
        """Pressure (sources, N) and analytic gradient (sources, N, 3) of the SAME integral."""
        x = np.atleast_2d(points)
        nodes, weights = gauss_legendre(order)
        t, w = (nodes + 1) / 2, weights / 2  # on [0, 1]
        k = self.k
        pressures, gradients = [], []
        for e in self.elements:
            n, e1, e2, corners = square_frame(e)
            delta = x - e["center_local_m"]
            z = delta @ n
            if np.any(z <= 0) or not np.isfinite(x).all():
                raise ValueError("Only finite points in front of each piston are admitted")
            q = np.stack([delta @ e1, delta @ e2], axis=-1)  # projection, in-plane coordinates
            zz = z[:, None]
            E0 = np.exp(-1j * k * zz)
            p = np.zeros(len(x), complex)
            pz = np.zeros(len(x), complex)
            pq = np.zeros((len(x), 2), complex)
            for a, b in zip(corners, np.roll(corners, -1, axis=0)):
                length = np.linalg.norm(b - a)
                tangent = (b - a) / length
                outward = np.array([tangent[1], -tangent[0]])
                l = ((a - q) @ outward)[:, None]  # signed distance of q from the edge line
                d = a + (length * t)[:, None] * tangent - q[:, None, :]  # q -> edge nodes (N, M, 2)
                s2 = (d**2).sum(-1)
                R = np.sqrt(zz**2 + s2)
                E = np.exp(-1j * k * R)
                diff = E0 - E
                ww = w * length
                p += (diff * l / s2 * ww).sum(1)
                pz += ((-1j * k * E0 + 1j * k * E * zz / R) * l / s2 * ww).sum(1)
                inner = (
                    -1j * k * E * l / (R * s2) + 2 * diff * l / s2**2
                )[..., None] * d - (diff / s2)[..., None] * outward
                pq += (inner * ww[None, :, None]).sum(1)
            pressures.append(p / (2 * np.pi))
            gradients.append(
                (pz[:, None] * n + pq[:, :1] * e1 + pq[:, 1:] * e2) / (2 * np.pi)
            )
        return np.asarray(pressures), np.asarray(gradients)

    def rayleigh_reference(self, points, order=256):
        """Independent area quadrature of the Rayleigh integral over each plate (order x order
        Gauss-Legendre points) and its derivative; for checks, not for runs."""
        x = np.atleast_2d(points)
        t, w = leggauss(order)
        pp, gg = [], []
        for e in self.elements:
            _, e1, e2, _ = square_frame(e)
            half_1, half_2 = plate_halves(e)
            u, v = np.meshgrid(t * half_1, t * half_2, indexing="ij")
            src = np.asarray(e["center_local_m"]) + u.reshape(-1, 1) * e1 + v.reshape(-1, 1) * e2
            weights = np.outer(w, w).ravel() * half_1 * half_2
            dvec = x[:, None, :] - src
            d = np.linalg.norm(dvec, axis=-1)
            wave = np.exp(-1j * self.k * d)
            pp.append(1j * self.k / (2 * np.pi) * np.sum(wave / d * weights, axis=1))
            gg.append(
                1j
                * self.k
                / (2 * np.pi)
                * np.sum((wave * (-1j * self.k * d - 1) / d**3 * weights)[..., None] * dvec, axis=1)
            )
        return np.asarray(pp), np.asarray(gg)


class MeasuredStandingWaves:
    """通道里的局部声场直接按实验看到的条纹给定：四个一维驻波（2026-11-17 起，用户要求"参数尽可能从实验数据出发"）。

    为什么不用 PZT 声源模型：T 形芯片 2.75 MHz 的实验（PZT1、PZT2）里，横跨竖部的条纹相距约 205 µm，比水中半波长
    （约 270 µm，WaterSquares 在水里算出的间距）短约 25%；按间距反推的波速约 1130 m/s，接近 PDMS。推断是声音主要经
    PDMS 传到 150 µm 深的薄水层（new_microbubble_experiment/customer_workspace/validation/20261117_tchip_trial/）。
    这里不算 PZT 和 PDMS，只把泡团所在处的声场写成实验看到的形状：
        shape "sin"：p = A sin(k_p s)，s = 0 处是节点（相当于一对相对的 PZT 反相）；
        shape "cos"：p = A cos(k_p s)，s = 0 处声压最高（同相）；
        s = (r - origin_m) · axis（axis 归一化），k_p = 2π f / pattern_speed_m_s，
    相邻节点相距 pattern_speed_m_s / (2 f)。pattern_speed_m_s 由实测间距和实测频率换算（2 × 间距 × 频率）；
    换到别的频率时，间距按同一个波速外推，这一点没有实验检验过。垂直于 axis 的方向上处处相同（实验条纹横贯整个
    通道宽度），没有行波成分。

    接口与 WaterSquares 相同（elements, frequency, k, quadrature_order, evaluate），四个 mode 对应运行的四路通道
    （顺序 Y−, Y+, X−, X+，见 inputs/local_field_tchip_20261117.json）。驱动幅值是该 mode 的峰值声压 [Pa]，
    不是 Pa-eq。k 仍是水中波数：泡与泡之间隔着水，泡间耦合的传播时延用它。

    Element keys: label, axis, origin_m, shape ("sin" | "cos"), pattern_speed_m_s.
    """

    def __init__(self, elements, frequency_Hz=2.75e6, sound_speed_m_s=1500.0):
        self.elements = elements
        self.frequency = float(frequency_Hz)
        self.k = 2 * np.pi * self.frequency / sound_speed_m_s

    def quadrature_order(self, frequency_Hz):
        """Analytic field: no quadrature (0, passed back to evaluate and ignored)."""
        return 0

    def stripe_spacing_m(self, element):
        """Distance between neighbouring nodes of this mode at the current frequency [m]."""
        return element["pattern_speed_m_s"] / (2 * self.frequency)

    def evaluate(self, points, order=0):
        """Pressure (modes, N) and gradient (modes, N, 3) per unit peak pressure, complex like the PZT models."""
        x = np.atleast_2d(np.asarray(points, float))
        pressures, gradients = [], []
        for e in self.elements:
            axis = np.asarray(e["axis"], float)
            axis = axis / np.linalg.norm(axis)
            k_pattern = 2 * np.pi * self.frequency / e["pattern_speed_m_s"]
            phase = k_pattern * ((x - np.asarray(e["origin_m"], float)) @ axis)
            if e["shape"] == "sin":
                p, slope = np.sin(phase), np.cos(phase)
            elif e["shape"] == "cos":
                p, slope = np.cos(phase), -np.sin(phase)
            else:
                raise ValueError("MeasuredStandingWaves shape must be 'sin' or 'cos'")
            pressures.append(p.astype(complex))
            gradients.append(((k_pattern * slope)[:, None] * axis[None, :]).astype(complex))
        return np.asarray(pressures), np.asarray(gradients)


def plate_halves(element):
    """Half side lengths of a plate along e1 and e2 [m]. side_m is one length (square, Y-channel chip)
    or two, [along e1, along e2] (rectangle, T-channel chip, 2026-11-17); a square gives the same
    numbers as before."""
    half_1, half_2 = np.broadcast_to(np.asarray(element["side_m"], float), 2) / 2
    return half_1, half_2


def square_frame(element):
    """Unit normal (into the water), in-plane axes e1 (edge_axis_local), e2 = normal x e1, and the
    four corners in (e1, e2) coordinates, counter-clockwise (squares and rectangles)."""
    n = np.asarray(element["normal_local"], float)
    e1 = np.asarray(element["edge_axis_local"], float)
    e2 = np.cross(n, e1)
    half_1, half_2 = plate_halves(element)
    corners = np.array([[-half_1, -half_2], [half_1, -half_2], [half_1, half_2], [-half_1, half_2]])
    return n, e1, e2, corners


# FNM quadrature order for direct evaluation at arbitrary points in the lumen (no cache).
# Order 48 is exact only near the centre: against order 800 over the whole lumen
# (|x| < 16 mm, r < 0.75 mm) it errs by 6e-10 at 2.5 MHz, 1.5e-2 at 5 MHz and 1e-1 at
# 10 MHz, while 96 points (up to 5 MHz) and 192 points (up to 10 MHz) stay below 1e-13.
# See evidence/20261103_pretrain_direct_field/DIRECT_FIELD_CHECK.json.
DIRECT_QUADRATURE_ORDERS = ((5e6, 96), (10e6, 192))


def direct_quadrature_order(frequency_Hz):
    """Registered FNM order for direct evaluation anywhere in the lumen at this frequency.

    Raises above 10 MHz (the AFG limit): no order has been checked there.
    """
    for limit_Hz, order in DIRECT_QUADRATURE_ORDERS:
        if frequency_Hz <= limit_Hz:
            return order
    raise ValueError("No checked direct-field quadrature order above 10 MHz")


# FNM order per edge of the square plates of the Y-channel chip (2026-11-09). Against order 768 at 3000
# points filling the whole Y channel: 48 points stay at 3.4e-13 (relative, pressure and gradient) up to
# 7.5 MHz but err 3e-7 at 10 MHz, 64 points stay at 5.3e-13 up to 10 MHz; 80 is taken up to 10 MHz for a
# margin. See evidence/20261109_y_channel_chip/ (ORDER_SCAN.json).
SQUARE_QUADRATURE_ORDERS = ((5e6, 48), (10e6, 80))

# FNM order per edge of the 7 x 8 mm plates of the T-channel chip (2026-11-17; 7 mm side vertical, 14.5 x 8.3 mm block,
# the crossbar's outer wall about 1 mm from the Y+ plate). The plates are larger and much nearer the channel, so the
# edge integrands oscillate more: against order 768 at 3000 points filling the whole T channel, the Y chip's orders
# err 1.5e-8 at 5 MHz (48) and 5.4e-6 at 10 MHz (80). 64 points stay at 9e-13 up to 6.25 MHz and 80 up to
# 7.5 MHz; 96 points reach 3e-14 at 10 MHz and 112 stay at 7e-13 up to 12.5 MHz. 80 and 128 are taken for a
# margin. See evidence/20261117_t_channel_chip/ (CHECKS.json).
T_CHIP_PLATE_QUADRATURE_ORDERS = ((5e6, 80), (10e6, 128))

# The checked order tables by plate size (sorted sides, m): the order needed depends on the plates and on how near
# the channel lies, so each table holds only for the chip it was checked on.
PLATE_QUADRATURE_ORDERS = {
    (0.0054, 0.0054): SQUARE_QUADRATURE_ORDERS,  # Y-channel chip
    (0.007, 0.008): T_CHIP_PLATE_QUADRATURE_ORDERS,  # T-channel chip
}


def square_quadrature_order(frequency_Hz, orders=SQUARE_QUADRATURE_ORDERS):
    """Registered FNM order per edge from a checked table (default: the Y chip's squares); raises above 10 MHz
    (not checked there)."""
    for limit_Hz, order in orders:
        if frequency_Hz <= limit_Hz:
            return order
    raise ValueError("No checked square-plate quadrature order above 10 MHz")
