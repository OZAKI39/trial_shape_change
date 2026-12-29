"""芯片上"仿真器有壁的那一段竖通道"在哪里。

仿真器现在只给竖通道的四面壁做了硬接触（运行开关 "walls": "trunk"），而且只在从竖通道端口到
"离岔口 1.5 个通道宽"这一段有效（geometry.YChannel.walled_section_gaps）。泡泡团只能放在这一段里。
"""

from microbubble.geometry import YChannelCavity
from microbubble.io import read


def load_cavity(simulator_root, apparatus):
    """读芯片几何文件，建仿真器的通道对象。"""
    return YChannelCavity(read(simulator_root / apparatus)["geometry"])


def walled_stem(cavity):
    """有壁那一段的范围（米）：沿通道 y 从 y_low_m 到 y_high_m，横向半宽，上下半高。
    T 形通道芯片的竖通道沿 +y（端口在 y 小的一头），所以直接用 y。
    腔体不是芯片（一段血管，vessel/lumen.py）时没有竖通道，返回 None：这时声压上限的点不能取竖通道点网（配置的 helmet.cap_points
    要写 sphere 一类，datagen/helmet.py 的 cap_grid）。"""
    if not isinstance(cavity, YChannelCavity):
        return None
    trunk = next(s for s in cavity.lumen.segments if s["id"] == "trunk")
    y_low_m = float(trunk["port"][1])
    return dict(
        y_low_m=y_low_m,
        y_high_m=y_low_m + trunk["length_m"] - 1.5 * trunk["width_m"],
        half_width_m=trunk["width_m"] / 2,
        half_depth_m=trunk["depth_m"] / 2,
    )
