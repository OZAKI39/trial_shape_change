"""把 helmet 设计文件里的 16 片圆片换成仿真器能读的声源清单（只需运行一次）。

用法：
    python tools/make_helmet_input.py GEOMETRY_JSON OUT_JSON
GEOMETRY_JSON：实验工程里从 3dm 设计文件抽出来的几何
    （new_microbubble_experiment/experiment/validation/20261202_helmet_array_v7/GEOMETRY.json，版本 A）。
OUT_JSON：inputs/helmet_v7A.json。

坐标系（与仿真器的 T 形通道芯片文件相同）：原点 = helmet 的对准点 = 芯片文件的参考点（竖通道中点、通道中面上），
x 沿横通道，y 沿竖通道，z 向上，单位米。设计文件里圆片的方位角是 11.25° + k × 22.5°，整圈转 90° 后与自己重合，
所以"设计文件的 x 轴对着横通道还是竖通道"得到的是同一圈圆片，只是编号不同；这里不转，编号沿用设计文件。
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def main(geometry_json: Path, out_json: Path) -> None:
    design = json.loads(geometry_json.read_text())["versions"]["A"]
    discs = []
    for pzt in design["pzt"]:
        centre_mm = np.array(pzt["centre"]) - np.array(pzt["aim_point"])
        discs.append(dict(
            id=pzt["name"],
            center_local_m=(centre_mm * 1e-3).tolist(),
            normal_local=pzt["axis_towards_focus"],
            active_diameter_m=2e-3 * round(pzt["radius"], 9),
            azimuth_deg=round(pzt["azimuth_deg"], 6),
            tilt_deg=round(pzt["tilt_deg"], 6),
        ))
    record = dict(
        description="helmet v7（版本 A）的 16 片圆片：每片中心离对准点 35 mm，在对准面上方 25°，轴线对着对准点；"
                    "键名与仿真器 acoustics.WaterDiscs 的声源清单相同",
        frame="原点 = 对准点 = T 形通道芯片文件的参考点；x 沿横通道，y 沿竖通道，z 向上；单位 m",
        source=dict(file=str(geometry_json), sha256=hashlib.sha256(geometry_json.read_bytes()).hexdigest(), version="A"),
        assumed="对准点放在 T 形通道竖通道的中点、通道中面上（未经用户确认的假设）",
        discs=discs,
    )
    out_json.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    print(len(discs), "discs ->", out_json)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
