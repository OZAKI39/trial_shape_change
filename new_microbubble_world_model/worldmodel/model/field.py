"""声场公式层：给定一步旋钮和几个位置，用造样本的同一个公式算出每个位置的声场，整理成 8 个数交给网络。
这一层没有可以训练的数，也不往回传梯度（声场在高音调下随位置变得很快，让梯度穿过它容易不稳）。

每个位置怎么算（全程双精度，最后转成网络用的单精度）：
  1. 每片圆片每单位声源幅值的声压和斜率：照仿真器 microbubble/acoustics.py 的 WaterDiscs.evaluate 用 PyTorch 重写
     （同一个单重积分、同样的求积阶数）。点取在通道中面上，仿真器的坐标是（横, 沿, 0），同 datagen/practice.py 的 sound_at。
  2. 乘旋钮再相加：第 k 片的系数 = 强弱 × single_disc_pressure_at_aim_Pa ÷（这一片单独开时对准点的声压幅值）× e^(i × 先后)，
     同 sound_at；配置里给了 correction_file 时再乘一个修正量（每个音调、每片一个复数，给真机校正留的口子）。
     得到这个位置的声压 p 和它的斜率。
  3. 声压平方的斜率 g = 2 Re(p* ∇p)，沿、横两个分量。
  4. 曲率：在这个位置的沿、横两个方向各偏 ±h，再算 4 个点的 g，用差分得到 |p|² 的三个二阶导数 H沿沿、H横横、H沿横。
这 6 个原始量（RAW）带着声压的绝对大小。

整理成 8 个数（NUMBERS）：先按这一步的驱动强度和波长折算，去掉声压的绝对大小。R = single_disc_pressure_at_aim_Pa² × 16 片
强弱的平方和，k = 2π × 频率 ÷ 声速，c(v) = log10(1 + v ÷ ref)：
    相对声压（1 个）       c(|p|² ÷ R)                         这个位置的声压相对这一步的驱动有多大
    斜率（2 个）           g 的方向 × c(|g| ÷ (kR))            团往哪边走
    平均曲率（1 个）       m = (H沿沿 + H横横) ÷ 2 的正负号 × c(|m| ÷ (k²R))     这里像谷还是像峰，有多陡
    曲率的偏向（2 个）     A = ((H沿沿 − H横横) ÷ 2, H沿横)；A 的方向 × c(|A| ÷ (k²R))   哪个方向陡、哪个方向平
    团的朝向相对声场（2 个） q = 团的朝向两个数（扁的程度 × cos 2θ、× sin 2θ），n = −A ÷ |A|；
                           q∥ = q₁n₁ + q₂n₂，q⊥ = q₁n₂ − q₂n₁    团的长轴顺着声场“松”的方向有几成
A 和团的朝向是同一种记法（两倍角）：A 指着最陡的方向，−A 指着最平（“松”）的方向。|A| = 0 时朝向的 2 个数取 0；
16 片全关（R = 0）、或者没有这个团时 8 个数全是 0。
声压的绝对大小只通过每一步 1 个“驱动强度”进模型：L = log10(16 片强弱的平方和)，16 片全关时取 −4（drive_level）。

按团的实际范围量（2026-12-19 起，“改动清单（第二轮）”改动 3；raw 的 h_m、spread，extent_step）：上面的算法只在团的中心量，曲率的步长
h 是 3 微米。2.5 MHz 下声阱的零点到最近的波峰约 150 微米，团的半径和它可比时，团的边缘实际受到的收紧比“中心的曲率 × 半径”小，
只看中心会把声阱的作用估得过头。所以形状小网络可以改读这样量的一份：每个团用自己的步长 h = radius_factor × 等效半径（等效半径 =
√(面积 ÷ π)；不小于配置的 h_um），曲率还是四周 4 个点的斜率之差 ÷ 2h（量到的是团的两边实际受到的收紧），|p|² 和斜率取 5 个点的平均
（h = 0.8 倍半径时，5 个点的平均和整个圆面上的平均到二阶相等）。8 个数的折算办法不变。团很小（h 落在下限 3 微米上）时曲率和原来的
算法相同，|p|² 和斜率只差“5 个点平均”和“中心一点”的那一点（步长 3 微米时相对差在千分之一上下）。大模型照旧用在中心量的那一份。

漩涡数（swirl；2026-12-20 起，“改动清单（第三轮）：找一种不带漩涡的办法搬动大团”改动 1）：点形声阱是两条垂直的线形声阱错开四分之一拍
合成的，声压的节拍绕着零点依次推进，团会跟着转。swirl 给出一个位置上这股“绕着转”有多强、朝哪边（−1 到 1）。
planner/rotation.py 拿它和从粒子位置量到的转角对照。配置的 features.local_field.swirl 为真时（2026-12-20 起，“改动清单（第四轮）”改动 1）
它是交给网络的第 9 个声场数（count = 9；团心处的漩涡数原样，带正负号，全关的步、没有的团是 0）：被甩的大团全是点形三对声阱下的，
而前 8 个数里没有“转”这个量。不写这个开关时仍是 8 个数，已有的模型照旧能读，输出不变。
"""

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parents[2]
RAW = ("squared", "slope_along", "slope_across", "curve_along", "curve_across", "curve_cross")  # |p|²、g 两个、二阶导数三个
NUMBERS = 8
LEAN = slice(4, 6)                            # 8 个数里“曲率的偏向”那 2 个的位置（net.py 的 drift_passed 取它的方向）
QUADRATURE_ORDERS = ((5e6, 96), (10e6, 192))  # 同仿真器 microbubble.acoustics.DIRECT_QUADRATURE_ORDERS（频率上限, 阶数）
CHUNK = 1000                                  # 一次最多算多少个位置（每个位置 5 个点 × 16 片 × 求积点；只管占多少内存，不改结果）
ALL_OFF_LEVEL = -4.0                          # 16 片全关时的驱动强度


def quadrature_order(frequency_Hz):
    """这个频率下单重积分用几个求积点（同仿真器的 direct_quadrature_order）。"""
    return next(order for limit, order in QUADRATURE_ORDERS if frequency_Hz <= limit)


def drive_level(power):
    """驱动强度 L：power = 16 片强弱的平方和（…）→ log10(power)，全关时是 ALL_OFF_LEVEL。"""
    return torch.where(power > 0, power.log10(), torch.full_like(power, ALL_OFF_LEVEL))


class LocalField(nn.Module):
    """团所在位置的声场。settings：配置的 features.local_field（h_um、ref、sound_speed_m_s、discs、
    single_disc_pressure_at_aim_Pa、correction_file；swirl 为真时漩涡数是第 9 个声场数）。count：交给网络几个数（8 或 9）。"""

    def __init__(self, settings):
        super().__init__()
        self.h_m, self.ref = settings["h_um"] * 1e-6, settings["ref"]
        self.sound_speed, self.single = settings["sound_speed_m_s"], settings["single_disc_pressure_at_aim_Pa"]
        self.with_swirl = bool(settings.get("swirl"))
        self.count = NUMBERS + self.with_swirl
        discs = json.loads((HERE / settings["discs"]).read_text())["discs"]
        number = lambda values: torch.tensor(values, dtype=torch.float64)
        # 圆片的数不是训练出来的，也不存进模型文件
        self.register_buffer("centre", number([d["center_local_m"] for d in discs]), persistent=False)
        self.register_buffer("normal", number([d["normal_local"] for d in discs]), persistent=False)
        self.register_buffer("radius", number([d["active_diameter_m"] / 2 for d in discs]), persistent=False)
        self.at_aim = {}        # {频率（kHz）: 每片单独开、单位声源幅值时对准点的声压幅值（片）}
        self.correction = {}    # {频率（kHz）: 每片的修正量（片，复数）}；没有修正文件时是空的
        if settings.get("correction_file"):
            made = np.load(HERE / settings["correction_file"])
            self.correction = {round(tone / 1e3): torch.as_tensor(row, dtype=torch.complex128)
                               for tone, row in zip(made["tone_Hz"], made["correction"])}

    def unit(self, points_m, k, order):
        """每片圆片每单位声源幅值在各点的声压（片 × 点）和斜率（片 × 点 × 3），复数。
        points_m（点 × 3，仿真器的坐标）；k（点）每个点各自的波数；order：求积点的个数。算式同 WaterDiscs.evaluate。"""
        nodes, weights = np.polynomial.legendre.leggauss(order)
        cs = torch.as_tensor(np.cos((nodes + 1) * np.pi / 2))
        weights = torch.as_tensor(weights / 2)
        normal = self.normal[:, None]                                   # 片 × 1 × 3
        delta = points_m[None] - self.centre[:, None]                   # 片 × 点 × 3
        z = (delta * normal).sum(-1)
        lateral = delta - z[..., None] * normal
        r = lateral.norm(dim=-1)
        a = self.radius[:, None, None]
        rr, zz, kk = r[..., None], z[..., None], k[None, :, None]
        D = rr**2 + a * a - 2 * a * rr * cs
        N = a * (a - rr * cs)
        W = N / D
        d = (zz**2 + D).sqrt()
        E = torch.exp(-1j * kk * d)
        E0 = torch.exp(-1j * kk * zz)
        Wr = (-a * cs * D - N * (2 * rr - 2 * a * cs)) / D**2
        p = ((W * (E0 - E)) * weights).sum(-1)
        pr = ((Wr * (E0 - E) + W * 1j * kk * E * (rr - a * cs) / d) * weights).sum(-1)
        pz = ((W * (-1j * kk * E0 + 1j * kk * E * zz / d)) * weights).sum(-1)
        direction = torch.where(r[..., None] > 0, lateral / r[..., None].clamp_min(1e-300), torch.zeros_like(lateral))
        return p, pz[..., None] * normal + pr[..., None] * direction

    def aim_pressure(self, kHz):
        """这个频率下每片单独开、单位声源幅值时对准点（原点）的声压幅值（片）；算过的记着。"""
        if kHz not in self.at_aim:
            k = torch.tensor([2 * math.pi * kHz * 1e3 / self.sound_speed], dtype=torch.float64)
            self.at_aim[kHz] = self.unit(torch.zeros(1, 3, dtype=torch.float64), k, quadrature_order(kHz * 1e3))[0][:, 0].abs()
        return self.at_aim[kHz]

    def extent_step(self, ln_area_um2, radius_factor):
        """按团的实际范围量时每个团的步长（米）：radius_factor × 等效半径，不小于配置的 h_um。ln_area_um2：团的 ln 面积（微米²）。"""
        radius_m = (ln_area_um2.double().exp() / math.pi).sqrt() * 1e-6
        return (radius_factor * radius_m).clamp_min(self.h_m)

    def coefficient(self, kHz, drive):
        """每片的系数（位置 × 片，复数）：drive × single_disc_pressure_at_aim_Pa ÷（这一片单独开时对准点的声压幅值），有修正文件时
        再乘修正量。kHz（位置）：各个位置那一步的频率（整千赫）；drive（位置 × 片，复数）：“强弱 × e^(i × 先后)”。"""
        coefficient = drive.to(torch.complex128) * self.single
        for tone in kHz.unique().tolist():                               # 每片按“单独开时对准点的声压”折算，再乘修正量
            rows = kHz == tone
            coefficient[rows] = coefficient[rows] / self.aim_pressure(tone)
            if tone in self.correction:
                coefficient[rows] = coefficient[rows] * self.correction[tone]
        return coefficient

    @torch.no_grad()
    def swirl(self, frequency_Hz, drive, place_um):
        """几个位置各自的“漩涡数”（位置，双精度，−1 到 1）；参数同 raw。声压在通道平面里的斜率是两个复数（横 a、沿 b），
        漩涡数 = 2 Im(a* b) ÷ (|a|² + |b|²)。声压为零的地方附近 p ≈ a × 横 + b × 沿：单独一条线形声阱的 a、b 是同一个节拍，
        漩涡数 0；两条垂直的线形声阱错开四分之一拍合成的点形声阱 b = ±i a，漩涡数 ±1，声压的节拍绕着这一点依次推进
        （+1 = 相位从横的正方向转向沿的正方向时增加）。斜率全是 0 的位置（16 片全关）记 0。位置多于 CHUNK 个时分几次算。"""
        if len(place_um) > CHUNK:
            return torch.cat([self.swirl(frequency_Hz[k:k + CHUNK], drive[k:k + CHUNK], place_um[k:k + CHUNK])
                              for k in range(0, len(place_um), CHUNK)])
        kHz = torch.round(frequency_Hz / 1e3).long()
        frequency = kHz.double() * 1e3
        k = 2 * math.pi * frequency / self.sound_speed
        coefficient = self.coefficient(kHz, drive)
        spots = place_um.double() * 1e-6
        points = torch.stack([spots[:, 1], spots[:, 0], torch.zeros_like(spots[:, 0])], dim=-1)
        gradient = torch.zeros(len(place_um), 3, dtype=torch.complex128)
        orders = torch.tensor([quadrature_order(f) for f in frequency.tolist()])
        for order in orders.unique().tolist():
            rows = torch.nonzero(orders == order)[:, 0]
            each_slope = self.unit(points[rows], k[rows], order)[1]
            gradient[rows] = (coefficient[rows][..., None] * each_slope.transpose(0, 1)).sum(1)
        across, along = gradient[:, 0], gradient[:, 1]
        size = across.abs() ** 2 + along.abs() ** 2
        return torch.where(size > 0, 2 * (across.conj() * along).imag / size.clamp_min(1e-300), torch.zeros_like(size))

    @torch.no_grad()
    def raw(self, frequency_Hz, drive, place_um, h_m=None, spread=False):
        """几个位置各自的 6 个原始量（位置 × 6，双精度，顺序同 RAW；单位 Pa²、Pa²/m、Pa²/m²）。

        frequency_Hz（位置）这个位置那一步的频率；drive（位置 × 片，复数）那一步每片的“强弱 × e^(i × 先后)”；
        place_um（位置 × 2：沿、横）；h_m：差分的步长（一个数，或者每个位置各一个），不给就用配置的；spread 为真时 |p|² 和斜率
        取 5 个点的平均（按团的实际范围量，见本文件开头），否则只用中心那一点。位置多于 CHUNK 个时分几次算。
        """
        h = torch.as_tensor(self.h_m if h_m is None else h_m, dtype=torch.float64).expand(len(place_um))
        if len(place_um) > CHUNK:
            return torch.cat([self.raw(frequency_Hz[k:k + CHUNK], drive[k:k + CHUNK], place_um[k:k + CHUNK], h[k:k + CHUNK], spread)
                              for k in range(0, len(place_um), CHUNK)])
        kHz = torch.round(frequency_Hz / 1e3).long()
        frequency = kHz.double() * 1e3                                   # 音调表都是 1 kHz 的整倍数
        k = 2 * math.pi * frequency / self.sound_speed
        coefficient = self.coefficient(kHz, drive)
        # 每个位置 5 个点：本身，沿 ±h，横 ±h
        offset = torch.tensor([[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], dtype=torch.float64)
        spots = place_um.double()[:, None] * 1e-6 + offset * h[:, None, None]    # 位置 × 5 × 2（沿、横，米）
        points = torch.stack([spots[..., 1], spots[..., 0], torch.zeros_like(spots[..., 0])], dim=-1).reshape(-1, 3)
        slope = torch.zeros(len(place_um), 5, 2, dtype=torch.float64)
        squared = torch.zeros(len(place_um), 5, dtype=torch.float64)
        orders = torch.tensor([quadrature_order(f) for f in frequency.tolist()])
        for order in orders.unique().tolist():
            rows = torch.nonzero(orders == order)[:, 0]
            pick = (rows[:, None] * 5 + torch.arange(5)).reshape(-1)
            each, each_slope = self.unit(points[pick], k[rows].repeat_interleave(5), order)
            weight = coefficient[rows].repeat_interleave(5, dim=0)       # 点 × 片
            pressure = (weight * each.T).sum(-1)
            gradient = (weight[..., None] * each_slope.transpose(0, 1)).sum(1)       # 点 × 3
            g = 2 * (pressure.conj()[:, None] * gradient).real[:, [1, 0]]            # 沿（仿真器的 y）、横（x）
            slope[rows] = g.reshape(len(rows), 5, 2)
            squared[rows] = (pressure.abs() ** 2).reshape(len(rows), 5)
        curve_along = (slope[:, 1, 0] - slope[:, 2, 0]) / (2 * h)
        curve_across = (slope[:, 3, 1] - slope[:, 4, 1]) / (2 * h)
        curve_cross = ((slope[:, 3, 0] - slope[:, 4, 0]) + (slope[:, 1, 1] - slope[:, 2, 1])) / (4 * h)   # 两种算法取平均
        here, here_slope = (squared.mean(1), slope.mean(1)) if spread else (squared[:, 0], slope[:, 0])
        return torch.stack([here, here_slope[:, 0], here_slope[:, 1], curve_along, curve_across, curve_cross], dim=-1)

    @staticmethod
    def loose(raw):
        """“松”的方向 n = −A ÷ |A|（…, 2；和团的朝向两个数同一种两倍角的记法）；|A| = 0 时是 0。raw：6 个原始量（…, 6）。"""
        lean = torch.stack([(raw[..., 3] - raw[..., 4]) / 2, raw[..., 5]], dim=-1)
        return -(lean / lean.norm(dim=-1).clamp_min(1e-300)[..., None])

    @torch.no_grad()
    def numbers(self, raw, frequency_Hz, power, heading, there, swirl=None):
        """6 个原始量 → 交给网络的 8 个数（批 × 团 × 8，单精度）；给了 swirl 时后面接上它，共 9 个。

        raw（批 × 团 × 6）；frequency_Hz、power（批）这一步的频率、16 片强弱的平方和；heading（批 × 团 × 2）团的朝向两个数；
        there（批 × 团）有没有这个团；swirl（批 × 团）团心处的漩涡数（self.swirl 算的）。
        """
        k = (2 * math.pi * torch.round(frequency_Hz / 1e3) * 1e3 / self.sound_speed)[:, None]
        R = (self.single**2 * power.double())[:, None]
        on = (R > 0) & there
        R = torch.where(on, R, torch.ones_like(R))                       # 全关的步、没有的团：先按 1 算，最后填 0
        fold = lambda value: torch.log10(1 + value / self.ref)
        squared, g, (h_along, h_across, h_cross) = raw[..., 0], raw[..., 1:3], raw[..., 3:6].unbind(-1)
        g_size = g.norm(dim=-1)
        mean = (h_along + h_across) / 2
        lean_size = torch.stack([(h_along - h_across) / 2, h_cross], dim=-1).norm(dim=-1)
        loose = self.loose(raw)
        lean_way = -loose
        q = heading.double()
        out = torch.cat([
            fold(squared / R)[..., None],
            g / g_size.clamp_min(1e-300)[..., None] * fold(g_size / (k * R))[..., None],
            (mean.sign() * fold(mean.abs() / (k**2 * R)))[..., None],
            lean_way * fold(lean_size / (k**2 * R))[..., None],
            (q * loose).sum(-1, keepdim=True),
            (q[..., 0] * loose[..., 1] - q[..., 1] * loose[..., 0])[..., None]] + ([] if swirl is None else [swirl.double()[..., None]]), dim=-1)
        return (out * on[..., None]).float()
