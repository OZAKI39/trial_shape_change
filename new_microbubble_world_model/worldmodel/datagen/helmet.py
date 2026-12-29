"""helmet 的 16 片圆片，和每一步的旋钮。

旋钮（一步一组，每一步全部重新随机抽）：
    音调        从等间隔的一组音调里取一个
    开关        16 片各自开或关
    强弱        0 到 1；1 = 只开这一片时对准点处的声压是 single_disc_pressure_at_aim_Pa
    先后        0 到 2π（相位）
    时长        固定
    总音量      配置里有 knobs.loudness 时（2026-12-14 起，“大批生成前的改动清单”改动 5）：每一步另抽一个数，这一步 16 片的强弱
                一起乘上它。一半的步取 1，另一半在 0.1 到 1 之间按倍数均匀取，样本里才有声压弱的步。它不是另一个旋钮：
                乘完以后仍然只是 16 片各自的强弱，模型的输入不变；每一步抽到多少只作为标记存下来（loudness）
交给仿真器的是每片的"声源幅值"（Pa-eq，仿真器 acoustics.WaterDiscs 的单位）和相位。声源幅值 = 强弱 ×
single_disc_pressure_at_aim_Pa ÷（这个音调下一片圆片每单位幅值在对准点产生的声压）。

强弱是按声压定义的，不是按电压：同一个强弱在每个音调上都是对准点处同样大的声压。真实的喇叭在各个音调上每伏电压出多大的声压
不一样（多半只在共振的音调附近出得响），所以到真机上要先有一张表：每个要用的音调，这一片每伏电压在对准点出多大的声压。然后
    强弱 = 这一片的电压 × 这个音调下每伏在对准点出的声压 ÷ single_disc_pressure_at_aim_Pa（6 kPa）
某个音调上真机最多只能出到五分之一，对模型来说就是这个音调的强弱最多用到 0.2；样本里有总音量小的步，模型才见过这样的强弱。

配置的 helmet 一节里另有两个运行开关（2026-12-28 起，README 第 69 节，进血管用；都不写 = 和以前逐位相同）：
    follows      true = helmet 整体平移着跟团走（不转）：每一步开始时把对准点挪到团此刻的中心（aim_point；水平两个方向和高度都跟），
                 算声场时每片圆片的中心加上对准点（moved），朝向不变；出旋钮的一方在 helmet 自己的坐标里算（坑底 = 声阱的对准点 −
                 helmet 的对准点）。不写 = helmet 不动，对准点一直在芯片坐标的原点；两种情形走同一段程序
    cap_points   查声压上限的那张点网取在哪（cap_grid）：不写 = 竖通道有壁那一段里的点网（stem_grid，在芯片的坐标里）；
                 "sphere" = helmet 的对准点周围半径 cap_sphere_radius_m 的一个球里的方格点；"lower_half_sphere" = 只取这个球在
                 对准平面以下的一半（含对准平面上的点）。后两种在 helmet 自己的坐标里是固定的，每个音调只算一次；间隔都是
                 cap_grid_step_m。helmet 跟着团走时竖通道的点网相对 helmet 每一步都在变，所以 follows 要和后两种之一一起用
"""

import json
from pathlib import Path

import numpy as np

from microbubble.acoustics import WaterDiscs


def load_discs(path):
    """声源清单（inputs/helmet_v7A.json 的 discs）。"""
    return json.loads(Path(path).read_text())["discs"]


def tones_Hz(knob_cfg):
    """全部音调（Hz）：100 kHz 到 2.75 MHz 每 50 kHz 一个，共 54 个。"""
    t = knob_cfg["tones_Hz"]
    return np.arange(t["first"], t["last"] + 1, t["step"], dtype=float)


def sound_source(discs, frequency_Hz, field, device):
    """这个音调下的声场计算器：field 为 "direct_gpu" 时在显卡上算，否则在 CPU 上算（同一个公式）。"""
    host = WaterDiscs(discs, frequency_Hz)
    if field == "direct_gpu":
        from microbubble.gpu import GPUWaterDiscs

        return GPUWaterDiscs(host, host.quadrature_order(frequency_Hz), device)
    return host


def stem_grid(stem, helmet_cfg):
    """竖通道有壁那一段里的一张点网（N × 3，米），用来找一步旋钮下声压最大的地方。"""
    step = helmet_cfg["cap_grid_step_m"]
    across = np.arange(-stem["half_width_m"], stem["half_width_m"] + step / 2, step)
    along = np.arange(stem["y_low_m"], stem["y_high_m"] + step / 2, step)
    x, y, z = np.meshgrid(across, along, np.array(helmet_cfg["cap_grid_heights_m"]), indexing="ij")
    return np.column_stack([x.ravel(), y.ravel(), z.ravel()])


def sphere_grid(helmet_cfg, lower_half=False):
    """helmet 的对准点周围一个球里的方格点（N × 3，米；helmet 自己的坐标）：半径 cap_sphere_radius_m，间隔 cap_grid_step_m。
    lower_half 为真时只取对准平面以下的一半（z ≤ 0）。"""
    radius, step = helmet_cfg["cap_sphere_radius_m"], helmet_cfg["cap_grid_step_m"]
    line = np.arange(-radius, radius + step / 2, step)
    x, y, z = (values.ravel() for values in np.meshgrid(line, line, line, indexing="ij"))
    inside = (np.sqrt(x ** 2 + y ** 2 + z ** 2) <= radius + step * 1e-6) & ((z <= step * 1e-6) | (not lower_half))
    return np.column_stack([x[inside], y[inside], z[inside]])


def cap_grid(stem, helmet_cfg):
    """查声压上限的那张点网（N × 3，米），照配置的 helmet.cap_points 取（见本文件开头）。"""
    where = helmet_cfg.get("cap_points")
    if where is None:
        return stem_grid(stem, helmet_cfg)
    return sphere_grid(helmet_cfg, lower_half=where == "lower_half_sphere")


def aim_point(helmet_cfg, centre_m):
    """这一步 helmet 的对准点在芯片坐标里的位置（米）：helmet 跟着团走时（helmet.follows）是团此刻的中心 centre_m，否则是原点。"""
    return np.array(centre_m, float) if helmet_cfg.get("follows") else np.zeros(3)


def moved(discs, at_m):
    """整体平移到对准点 at_m（米）的圆片清单：每片的中心加上 at_m，朝向和别的各项不变。"""
    return [dict(one, center_local_m=(np.array(one["center_local_m"], float) + at_m).tolist()) for one in discs]


def unit_sound(discs, tone_Hz, stem, helmet_cfg, field, device):
    """这个音调下每片圆片每单位声源幅值产生的声压：在对准点的大小（片），和在查上限的那张点网（cap_grid；不写 cap_points 时是
    竖通道点网）各点的值（片 × 点，复数）。都在 helmet 自己的坐标里算。"""
    points = np.vstack([np.zeros((1, 3)), cap_grid(stem, helmet_cfg)])  # 第 0 个点是对准点
    source = sound_source(discs, tone_Hz, field, device)
    pressure = source.evaluate(points, source.quadrature_order(tone_Hz))[0]
    return np.abs(pressure[:, 0]), pressure[:, 1:]


def within_cap(strength, timing_rad, at_aim, in_stem, helmet_cfg):
    """同一个音调下的一步或几步旋钮（强弱、先后：（…, 片））→ 不超过上限的旋钮。at_aim、in_stem：unit_sound 给的这个音调的数。

    返回 (strength, amplitude, peak, scale)：按上限调小以后的强弱，交给仿真器的声源幅值（Pa-eq），竖通道里声压最大处的值，
    为了不超过上限强弱被乘了多少（1 = 没动）。
    """
    single, cap = helmet_cfg["single_disc_pressure_at_aim_Pa"], helmet_cfg["largest_pressure_in_stem_Pa"]
    amplitude = strength * single / at_aim
    peak = np.abs((amplitude * np.exp(1j * timing_rad)) @ in_stem).max(axis=-1)
    over = peak > cap
    scale = np.where(over, cap / np.where(over, peak, 1.0), 1.0)
    return strength * scale[..., None], amplitude * scale[..., None], np.where(over, cap, peak), scale


def loudness(pick, loud, count):
    """count 个总音量：以 loud["full_probability"] 的概率取 1，否则在 loud["range"] 里按倍数均匀取（在对数上均匀取，再换回来）。
    pick：随机数发生器；loud：配置的 knobs.loudness。"""
    quiet = pick.random(count) >= loud["full_probability"]
    low, high = loud["range"]
    return np.where(quiet, np.exp(pick.uniform(np.log(low), np.log(high), count)), 1.0)


def draw_knobs(seed, cfg, discs, stem, field, device):
    """一条运行全部步的旋钮。同一个 seed 得到同一串旋钮。

    返回的每个数组第一维是步：
        tone_Hz, duration_s, on（开关）, strength（强弱 0–1，已乘上总音量、再按上限调小）, timing_rad（先后）,
        amplitude_Pa_eq（交给仿真器的声源幅值）, stem_peak_Pa（这一步竖通道里声压最大处的值）,
        scale（为了不超过上限，这一步的强弱被乘了多少；1 = 没动）,
        loudness（这一步的总音量；配置里没有 knobs.loudness 时都是 1，别的数和以前逐位相同）。
    总音量用单独的一串随机数（[seed, 8]），所以音调、开关、强弱、先后抽到的数和没有总音量时一样。
    """
    knob_cfg, helmet_cfg = cfg["knobs"], cfg["helmet"]
    rng = np.random.default_rng([seed, 3])
    steps, count = knob_cfg["steps_per_run"], len(discs)
    level = loudness(np.random.default_rng([seed, 8]), knob_cfg["loudness"], steps) if "loudness" in knob_cfg else np.ones(steps)
    tone = rng.choice(tones_Hz(knob_cfg), size=steps)
    on = rng.random((steps, count)) < knob_cfg["on_probability"]
    strength = on * rng.random((steps, count)) * level[:, None]
    timing = on * rng.uniform(0.0, 2 * np.pi, (steps, count))

    per_tone = {}
    amplitude, peak, scale = np.zeros((steps, count)), np.zeros(steps), np.ones(steps)
    for i, f in enumerate(tone):
        if f not in per_tone:
            per_tone[f] = unit_sound(discs, f, stem, helmet_cfg, field, device)
        strength[i], amplitude[i], peak[i], scale[i] = within_cap(strength[i], timing[i], *per_tone[f], helmet_cfg)
    return dict(tone_Hz=tone, duration_s=np.full(steps, knob_cfg["step_s"]), on=on, strength=strength,
                timing_rad=timing, amplitude_Pa_eq=amplitude, stem_peak_Pa=peak, scale=scale, loudness=level)


def segments(knobs):
    """旋钮 → 仿真器积分循环要的"指令段"清单（integration.integrate_pretrain 的 segments）。
    旋钮里有 second_amplitude_Pa_eq、second_timing_rad（段 × 片）时，其中不全是 0 的那些段同时出第二个音调
    （仿真器 2026-12-14 起的运行开关；第二个音调是多少由 simulate.run 写进任务）。"""
    starts = np.concatenate([[0.0], np.cumsum(knobs["duration_s"])[:-1]])
    out = [dict(start_s=float(start), duration_s=float(duration), frequency_Hz=float(tone),
                amplitude_Pa_equivalent=amplitude.tolist(), phase_rad=timing.tolist())
           for start, duration, tone, amplitude, timing
           in zip(starts, knobs["duration_s"], knobs["tone_Hz"], knobs["amplitude_Pa_eq"], knobs["timing_rad"])]
    if "second_amplitude_Pa_eq" in knobs:
        for one, amplitude, timing in zip(out, knobs["second_amplitude_Pa_eq"], knobs["second_timing_rad"]):
            if np.any(amplitude):
                one["second_amplitude_Pa_equivalent"], one["second_phase_rad"] = amplitude.tolist(), timing.tolist()
    return out
