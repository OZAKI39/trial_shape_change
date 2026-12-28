"""按需要求解：把一个声阱写成“要一个什么样的坑”，再解出每片圆片的强弱和先后（2026-12-28，README 第 65 节）。

原来的配方（planner/pairs.py 的 pair_commands）是照着“一圈 16 片、相对的两片一对”写的：线形声阱的零线只能取各对连线的垂直方向
（每 22.5° 一个），直接用到上下两圈的阵列上时坑底的竖直斜率不是 0（README 第 64.3 节）。这里不看圆片怎么排，只说要一个什么样的坑，
由程序在这份圆片清单上解出来：对任何圆片清单都是同一段程序，没有为哪个阵列写的分支，同样的输入得到同样的输出。

一个坑（pit）用四样东西描述：
    bottom_m        坑底（声压为 0 的那一点）在哪：helmet 自己的坐标，米
    round           圆的坑（点形声阱）还是长条的坑（线形声阱）
    zero_line_rad   长条的坑的零线朝哪：水平面里从 +x 起逆时针的角度（圆的坑不用）
    slope           坑有多陡：坑底处水平方向的声压斜率 ÷（波数 × 单片在对准点的声压），不带单位（同 SLOPES.json）
要求（解的时候都是等式）：
    坑底处声压为 0；坑底处竖直方向的声压斜率为 0；
    长条的坑：沿零线的斜率为 0，垂直于零线的斜率为 slope；
    圆的坑：两个垂直的水平方向（x、y）一样陡，y 方向比 x 方向晚四分之一拍（同原来的点形声阱：垂直的那一对晚四分之一拍）。
竖直斜率那一条可以放宽（2026-12-28，README 第 66 节）：配置里写了 vertical_max（比如 0.01）时，要求改成“坑底处竖直方向的声压
斜率不超过水平陡度的这么多成”，不写 = 0，就是上面的等式，和以前逐位相同。只有一圈的阵列（芯片的 helmet）上，坑底一离开对准点，
竖直斜率严格为 0 就把能做到的陡度压到 0.01–0.27；原来的配方在这些地方本来也不是严格的 0（最大是水平的 0.83 %）。上下两圈的
新阵列仍用 0。
限制：每片的强弱不超过 1；坑底周围 cap_radius_m 以内的声压不超过 helmet.largest_pressure_in_stem_Pa（查的点：过坑底的水平面上
每 cap_step_m 一个，cap_points）；调用的一方自己查上限的那张点网（“竖通道点网”，helmet.unit_sound 的第二项）上的声压也不超过它
（solve 的 in_cap）。上限的取法没有变：调用的一方照旧再按那张点网查一遍（helmet.within_cap），因为点网已经在求解里，这一遍不会
再把坑调小。只管坑底周围那一圈、不把点网放进来时，解出来的坑在竖通道别处会超上限，照旧查一遍就被整体调小到六到九成（新阵列、
薄片芯片上实测）；放进来以后能做到的最大陡度不变。

解法（solve）：未知数是每片的“强弱 × e^(i × 先后)”（每片一个复数）。先把陡度定成 1，在上面的等式下让“各片的强弱”和“各点的
声压 ÷ 上限”里最大的那个尽量小（least_largest）；这个最小值的倒数就是这份圆片清单在这个坑上能做到的最大陡度。要的陡度不超过它时
把解按比例缩到要的陡度，超过时取最大陡度（差多少由调用的一方报告）。
放宽竖直斜率时（least_largest_within）：竖直斜率是“不超过一个固定的数”，别的各行是“最大的那个尽量小”，两种要求不能直接放进同一个
least_largest。做法：把竖直斜率乘上一个倍数当成多出来的一行，解出来以后“最大的那个 ÷ 倍数”就是竖直斜率的上界；倍数越小竖直斜率
放得越开。对倍数做固定 HALVINGS 次二分（上端 = 竖直斜率严格为 0 的那个解，下端 = 完全不管竖直斜率的那个解），只留竖直斜率在
限内的解，取其中“最大的那个”最小的一个；完全不管时竖直斜率已经在限内，就直接用那个解。每一步仍是确定的线性代数。
两种阵列、坑底离开对准点 0–300 微米、三个零线方向和圆的坑上试过二分 6、12、20 次：能做到的最大陡度到小数第三位都相同，取 6。
芯片的 helmet 上放宽到 1 % 时，这些坑都是“完全不管时已经在限内”（竖直斜率最多是水平的 0.7 %），不用二分。
least_largest 是“让最大的那个尽量小”的标准算法——Lawson 的迭代加权最小二乘（Lawson 1961；用在复数上见 Ellacott 和 Williams
1976）：每一轮解一个加权最小二乘，再把每一行的权乘上这一行这一轮的大小，大的那几行越来越重；固定迭代 rounds 轮，取其中
“最大的那个”最小的一轮。轮数固定、每一步都是确定的线性代数，所以同样的输入得到同样的输出。
轮数不是越多越好。上面的要求只管坑底那一点，团却有一百多微米宽、几十微米厚。头一轮（各行的权相同）是“各片的强弱和各点的
声压的平方和最小”的那个解，声场最平滑；几十轮以后“最大的那个”已经到头，再迭代下去只在一大片几乎一样好的解里换来换去，坑底
那一点上的要求照样满足，坑周围几十微米的声场却越来越乱（零线转了方向、带上漩涡）。新阵列、薄片芯片上实测（vessel/force_account.py
的 pits，数在 PITS.json 的 rounds_scan：坑底比对准平面高 33.5 微米、沿通道离开对准点 0–300 微米的 4 处，4 个零线方向）：不迭代时
最大陡度 3.45–3.52，10 轮 3.82–3.88，50 轮 3.90–3.92、对准平面上离坑底 40 微米的一圈漩涡数最大 0.016；100 轮陡度不变、漩涡数
0.034；200 轮以上陡度只多 0.002，漩涡数到 0.19（闭环的检查线是 0.05）。所以轮数取 50。
这次扫描的 4 个零线方向（0°、45°、90°、135°）都是这个阵列的对称方向。零线离 45° 的整数倍 15° 以上时，50 轮解出来的坑有一部分
漩涡数过线：8 个位置 × 36 个方向（每 5° 一个）里坑底正下方 16 个、离坑底 40 微米的一圈上 21 个，最大 0.084；20 轮时一个也没有
（最大 0.014），能做到的最大陡度比 50 轮低 0–2.2 %（README 第 67.6 节，data/20261228_run_scripts/integral_hold/swirl_scan.py）。
有坡的闭环里团会转到这些方向上，被检查拦停。用户用另一份声场程序验算时 20 轮也有 4 个方向过线，过线的方向也不同：漩涡出现在
哪儿是碰巧的，不能靠减轮数来躲。轮数仍是 50，另加下面“漩涡数的要求”。
漩涡数的要求（2026-12-28，README 第 68 节；配置里写了 swirl_max 才有，只管长条的坑）：上面的要求只管坑底那一点，团心却在坑底旁边
几十微米（竖直方向差二三十微米，坑偏开团心时水平方向最多再差 40 微米），那里的声场转不转没有管。干净的长条坑里声压只随“离零线
多远”变；沿零线一有斜率，图案就转起来。所以在闭环量漩涡数的那个平面（对准平面，z = 0：model/field.py 的 swirl 在这个平面上
团心处量）上、坑底正对处周围取 17 个点（swirl_points：正对处 1 个，半径 20、40 微米的两圈各 8 个；40 微米 = 闭环的
transport.ahead_um，坑最多偏开团心这么远），要求每个点上“沿零线方向的声压斜率”不超过 swirl_max × 坑的陡度（解的时候陡度定成 1）。
漩涡数 = 2 Im(a* b) ÷ (|a|² + |b|²) 不超过 2 ×（沿零线的斜率 ÷ 垂直于零线的斜率），所以这个比值不超过 0.015 时漩涡数最多约
0.03，在闭环 0.05 的检查线以内。
解法同放宽竖直斜率（least_largest_within，这时“不超过一个固定的数”的是 17 行）：不管这几行时已经在限内就直接用那个解，这些坑和
不写 swirl_max 时逐位相同；否则对倍数二分 SWIRL_HALVINGS 次，下端 = 不管这几行的那个解的“最大的那个”÷ 限，上端 = 下端的
SWIRL_TOP 倍（16 片减去 4 个等式只剩 12 个自由度，17 行当等式解不出来，所以上端不能用“这几行严格为 0”的那个解），只留各行都在
限内的解，取其中最陡的。二分里一个在限内的都没有时，用上端那个倍数的解（这几行压得最狠的一个），它可能仍超过限：solve 返回的
along_line 是做到的那个比值，闭环的漩涡检查照旧在后面。vertical_max 和 swirl_max 同时用在长条的坑上怎么解还没有做，solve 报错。
配置（rounds、cap_radius_m、cap_step_m、可以不写的 vertical_max 和 swirl_max，和各种声阱要的陡度 slopes）在调用的一方的 designed.solve
（configs/vessel_rig.json 的 traps.solve 是定下来的那一份）。
"""

import numpy as np

from ..datagen import helmet

HALVINGS = 6                                                          # 放宽竖直斜率时对倍数二分几次（见本文件开头）
SWIRL_RINGS_M = (20e-6, 40e-6)                                        # 漩涡数的要求：坑底正对处周围查的两圈的半径（外圈 = 闭环的 transport.ahead_um）
SWIRL_PER_RING = 8                                                    # 每一圈几个点
SWIRL_HALVINGS = 7                                                    # 漩涡数的要求：对倍数二分几次
SWIRL_TOP = 200.0                                                     # 漩涡数的要求：倍数的上端是下端的多少倍


def cap_points(solve_cfg):
    """坑底周围查声压上限的那些点（相对坑底，米；点 × 3）：过坑底的水平面上、离坑底不超过 cap_radius_m 的方格点，间隔 cap_step_m。"""
    radius, step = solve_cfg["cap_radius_m"], solve_cfg["cap_step_m"]
    line = np.arange(-radius, radius + step / 2, step)
    x, y = (values.ravel() for values in np.meshgrid(line, line, indexing="ij"))
    near = np.hypot(x, y) <= radius + step * 1e-6
    return np.column_stack([x[near], y[near], np.zeros(near.sum())])


def least_largest(equal, value, limited, rounds):
    """在 equal @ a = value 的各个 a（复数的一列）里，找让 |limited @ a| 的各行里最大的那个尽量小的一个。
    equal（等式 × 片）、value（等式）、limited（行 × 片）都是复数。返回 (a, 最大的那个)。Lawson 的迭代加权最小二乘，固定 rounds 轮。"""
    start = np.linalg.lstsq(equal, value, rcond=None)[0]              # 满足等式的解里最短的那个
    _, sizes, turned = np.linalg.svd(equal)
    free = turned[int((sizes > sizes[0] * 1e-12).sum()):].conj().T    # 不动等式的各个方向（片 × 自由度）
    rows, fixed = limited @ free, limited @ start
    weight = np.full(len(rows), 1.0 / len(rows))
    best, largest = start, np.abs(fixed).max()
    for _ in range(rounds):
        weighted = rows.conj().T * weight
        step = np.linalg.lstsq(weighted @ rows, -(weighted @ fixed), rcond=None)[0]   # 权集中到少数几行以后这个方程组会缺秩，取最短的解
        size = np.abs(fixed + rows @ step)
        if size.max() < largest:
            best, largest = start + free @ step, size.max()
        weight = weight * size
        weight = weight / weight.sum()
    return best, float(largest)


def swirl_points(bottom_m):
    """漩涡数的要求查的那些点（米；点 × 3）：对准平面（z = 0，闭环量漩涡数的那个平面）上，坑底正对处 1 个，和以它为中心、半径
    SWIRL_RINGS_M 的各圈上从 +x 起等间隔的 SWIRL_PER_RING 个。"""
    turn = np.arange(SWIRL_PER_RING) * 2 * np.pi / SWIRL_PER_RING
    around = [radius * np.column_stack([np.cos(turn), np.sin(turn)]) for radius in SWIRL_RINGS_M]
    flat = np.vstack([np.zeros((1, 2)), *around]) + np.asarray(bottom_m, float)[:2]
    return np.column_stack([flat, np.zeros(len(flat))])


def least_largest_within(equal, value, limited, bounded, bound, rounds, halvings=HALVINGS, top=None):
    """同 least_largest，另要求 |bounded @ a| 的各行都不超过 bound（一个固定的数；bounded 是一行或者几行）：见本文件开头“放宽竖直
    斜率时”和“漩涡数的要求”。对倍数二分 halvings 次。top：倍数的上端怎么取——None = 用“这几行严格为 0”的那个解定（这几行当等式
    解得出来时：竖直斜率的一行）；给了数 = 下端的 top 倍（这几行当等式解不出来时：漩涡数的 17 行），这时二分里一个在限内的解都没有
    就用上端那个倍数的解，它的这几行可能仍超过 bound。
    返回 (a, |limited @ a| 的各行里最大的那个)。"""
    bounded = np.atleast_2d(bounded)
    largest_of = lambda a: float(np.abs(limited @ a).max())
    loose = least_largest(equal, value, limited, rounds)[0]           # 完全不管这几行
    if np.abs(bounded @ loose).max() <= bound:
        return loose, largest_of(loose)
    low, best = largest_of(loose) / bound, None                       # 倍数的下端；到现在为止在限内的解里最陡的一个
    if top is None:
        best = least_largest(np.vstack([equal, bounded]), np.append(value, np.zeros(len(bounded))), limited, rounds)[0]   # 这几行严格为 0
        high = largest_of(best) / bound
    else:
        high = top * low
    for _ in range(halvings):
        times = float(np.sqrt(low * high))
        a, largest = least_largest(equal, value, np.vstack([limited, times * bounded]), rounds)
        if largest <= times * bound:                                  # 这时 |bounded @ a| 的各行 ≤ largest ÷ times ≤ bound
            high = times
            if best is None or largest_of(a) < largest_of(best):
                best = a
        else:
            low = times
    if best is None:                                                  # 一个在限内的都没有：用上端那个倍数的解
        best = least_largest(equal, value, np.vstack([limited, high * bounded]), rounds)[0]
    return best, largest_of(best)


def solve(discs, tone_Hz, pit, at_aim, in_cap, helmet_cfg, solve_cfg):
    """在这份圆片清单上解出一个坑的喇叭设置。pit：见本文件开头；at_aim、in_cap：helmet.unit_sound 给的两样——每片每单位声源幅值在
    对准点的声压（强弱 1 = 对准点处 single_disc_pressure_at_aim_Pa），和在调用的一方查上限的那张点网各点的声压（片 × 点）；in_cap
    给 None 时只管坑底周围那一圈（核对用户试算的数时这样用）。
    返回 dict：strength、timing_rad（片）、slope（做到的陡度）、largest_slope（这个坑上能做到的最大陡度）；配置里写了 swirl_max 的
    长条的坑另有 along_line（swirl_points 的各点上沿零线方向的斜率里最大的那个 ÷ 坑的陡度；不超过 swirl_max 才算做到了要求）。"""
    single, cap = helmet_cfg["single_disc_pressure_at_aim_Pa"], helmet_cfg["largest_pressure_in_stem_Pa"]
    source = helmet.sound_source(discs, tone_Hz, "cpu", None)         # 同 pairs.pair_commands：在处理器上算
    bottom = np.asarray(pit["bottom_m"], float)
    pressure, slope = source.evaluate(np.vstack([bottom[None], bottom + cap_points(solve_cfg)]), source.quadrature_order(tone_Hz))
    unit = single / at_aim                                            # 每片：强弱 1 时的声源幅值
    at_bottom = pressure[:, 0] * unit / single                        # 每片强弱 1 时坑底的声压、斜率，都除成不带单位的数
    steep = slope[:, 0] * unit[:, None] / (source.k * single)
    if pit["round"]:
        equal, value, upright = np.array([at_bottom, steep[:, 0], steep[:, 1], steep[:, 2]]), np.array([0.0, 1.0, 1.0j, 0.0]), 3
    else:
        line = np.array([np.cos(pit["zero_line_rad"]), np.sin(pit["zero_line_rad"]), 0.0])
        across = np.array([-line[1], line[0], 0.0])
        equal, value, upright = np.array([at_bottom, steep @ line, steep[:, 2], steep @ across]), np.array([0.0, 0.0, 0.0, 1.0 + 0.0j]), 2
    limited = np.vstack([np.eye(len(discs)), (pressure[:, 1:] * unit[:, None]).T / cap] + ([] if in_cap is None else [(in_cap * unit[:, None]).T / cap]))
    vertical_max = solve_cfg.get("vertical_max", 0.0)
    swirl_max = 0.0 if pit["round"] else solve_cfg.get("swirl_max", 0.0)   # 漩涡数的要求只管长条的坑
    if vertical_max > 0 and swirl_max > 0:
        raise ValueError("vertical_max 和 swirl_max 同时用在长条的坑上还没有做（见 planner/pits.py 开头）")
    kept = {}                                                         # 返回里多出来的项
    if swirl_max > 0:                                                 # 漩涡数的要求：对准平面上那些点沿零线方向的斜率（点 × 片），不超过陡度（这里定成 1）的这么多成
        below = source.evaluate(swirl_points(bottom), source.quadrature_order(tone_Hz))[1] @ line
        along_line = (below * unit[:, None]).T / (source.k * single)
        drive, largest = least_largest_within(equal, value, limited, along_line, swirl_max, solve_cfg["rounds"], SWIRL_HALVINGS, SWIRL_TOP)
        kept["along_line"] = float(np.abs(along_line @ drive).max())
    elif vertical_max > 0:                                            # 竖直斜率（equal 的第 upright 行）放宽：不超过水平陡度（这里定成 1）的这么多成
        rest = np.arange(len(value)) != upright
        drive, largest = least_largest_within(equal[rest], value[rest], limited, equal[upright], vertical_max, solve_cfg["rounds"])
    else:
        drive, largest = least_largest(equal, value, limited, solve_cfg["rounds"])
    made = min(pit["slope"], 1.0 / largest)
    drive = drive * made
    return dict(strength=np.abs(drive), timing_rad=np.mod(np.angle(drive), 2 * np.pi), slope=made, largest_slope=1.0 / largest, **kept)


def measured(discs, tone_Hz, amplitude_Pa_eq, timing_rad, point_m, single):
    """一组喇叭设置在一个点上量到的：声压、水平方向最陡的斜率 horizontal、和它垂直的方向上的斜率 horizontal_least、竖直方向的斜率
    （都除以单片在对准点的声压；斜率再除以波数），水平方向最陡的那个方向（从 +x 起逆时针的角度，度，0–180），和漩涡数的大小 swirl
    （model/field.py 的 swirl 的绝对值：0 = 单独一条线形声阱，1 = 点形声阱；斜率全是 0 时记 0）。画表、核对用。"""
    source = helmet.sound_source(discs, tone_Hz, "cpu", None)
    pressure, slope = source.evaluate(np.asarray(point_m, float)[None], source.quadrature_order(tone_Hz))
    drive = amplitude_Pa_eq * np.exp(1j * timing_rad)
    got = drive @ slope[:, 0]
    # 水平方向最陡的斜率：斜率的水平两个分量（复数）拼成的 2 × 2 实矩阵的最大奇异值，方向是对应的那个右奇异向量
    _, sizes, turned = np.linalg.svd(np.array([got[:2].real, got[:2].imag]))
    return dict(pressure=float(abs(drive @ pressure[:, 0])) / single, horizontal=float(sizes[0]) / (source.k * single),
                horizontal_least=float(sizes[1]) / (source.k * single), vertical=float(abs(got[2])) / (source.k * single),
                swirl=float(2 * sizes[0] * sizes[1] / (sizes ** 2).sum()) if sizes[0] > 0 else 0.0,
                steepest_deg=float(np.degrees(np.arctan2(turned[0, 1], turned[0, 0])) % 180.0))
