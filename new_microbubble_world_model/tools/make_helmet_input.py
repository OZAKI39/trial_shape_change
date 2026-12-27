"""把 helmet 设计文件里的 16 片圆片换成仿真器能读的声源清单（每个设计文件只需运行一次）。

用法：
    python tools/make_helmet_input.py GEOMETRY_JSON OUT_JSON
GEOMETRY_JSON：实验工程里从 3dm 设计文件读出来的几何，两种都认：
    experiment/validation/20261202_helmet_array_v7/GEOMETRY.json            芯片用的 helmet v7（取版本 A）→ inputs/helmet_v7A.json
    experiment/validation/20261227_vessel_rig_two_rings/GEOMETRY.json       血管段装置的上下两圈 helmet → inputs/helmet_vessel_rig_two_rings.json
OUT_JSON：写出的声源清单（键名同仿真器 acoustics.WaterDiscs）。

坐标系：原点 = helmet 的对准点，z 向上，单位米；圆片的位置写的是发声面的圆心。
helmet v7：x 沿横通道，y 沿竖通道（与仿真器的 T 形通道芯片文件相同，对准点 = 芯片文件的参考点）。设计文件里圆片的方位角是
11.25° + k × 22.5°，整圈转 90° 后与自己重合，所以“设计文件的 x 轴对着横通道还是竖通道”得到的是同一圈圆片，只是编号不同；
这里不转，编号沿用设计文件。
血管段装置：x、y、z 同血管场景（子支往下走的那一种，vessel/scene.py）；helmet 只平移、不转，所以“相对对准点”的这一份清单
在对准点挪到哪里都能用。第 k 片（上圈）和第 k + 8 片（下圈）隔着对准点正对。
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def chip_helmet(design):
    """helmet v7 的设计文件 → (声源清单, 说明, 坐标系, 记进 source 的版本, 假设)。"""
    discs = []
    for pzt in design["versions"]["A"]["pzt"]:
        centre_mm = np.array(pzt["centre"]) - np.array(pzt["aim_point"])
        discs.append(dict(
            id=pzt["name"],
            center_local_m=(centre_mm * 1e-3).tolist(),
            normal_local=pzt["axis_towards_focus"],
            active_diameter_m=2e-3 * round(pzt["radius"], 9),
            azimuth_deg=round(pzt["azimuth_deg"], 6),
            tilt_deg=round(pzt["tilt_deg"], 6),
        ))
    return (discs,
            "helmet v7（版本 A）的 16 片圆片：每片中心离对准点 35 mm，在对准面上方 25°，轴线对着对准点；"
            "键名与仿真器 acoustics.WaterDiscs 的声源清单相同",
            "原点 = 对准点 = T 形通道芯片文件的参考点；x 沿横通道，y 沿竖通道，z 向上；单位 m",
            dict(version="A"),
            "对准点放在 T 形通道竖通道的中点、通道中面上（未经用户确认的假设）")


def vessel_rig_helmet(design):
    """血管段装置的设计文件 → 同 chip_helmet 的五样。取 helmet.discs 里“相对对准点”的那一列。"""
    discs = [dict(
        id=disc["name"],
        center_local_m=(np.array(disc["face_centre_from_aim_point"]) * 1e-3).tolist(),
        normal_local=disc["normal_towards_aim_point"],
        active_diameter_m=2e-3 * disc["radius_mm"],
        azimuth_deg=disc["azimuth_deg"],
        elevation_deg=disc["elevation_deg"],
    ) for disc in design["helmet"]["discs"]]
    return (discs,
            "血管段装置的 helmet：上下两圈各 8 片，发声面的圆心离对准点 35 mm，仰角 ±35.264°，轴线对着对准点；"
            "键名与仿真器 acoustics.WaterDiscs 的声源清单相同",
            "原点 = 对准点；x、y、z 同血管场景（子支往下走），z 向上；单位 m。helmet 整体平移跟着团走、不转",
            dict(),
            "声场按均匀的水算，PDMS 块没有算进去")


def main(geometry_json: Path, out_json: Path) -> None:
    design = json.loads(geometry_json.read_text())
    discs, description, frame, version, assumed = (chip_helmet if "versions" in design else vessel_rig_helmet)(design)
    record = dict(
        description=description,
        frame=frame,
        source=dict(file=str(geometry_json), sha256=hashlib.sha256(geometry_json.read_bytes()).hexdigest(), **version),
        assumed=assumed,
        discs=discs,
    )
    out_json.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    print(len(discs), "discs ->", out_json)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
