"""振动查表：一张一次建好、所有运行共用的大表。

仿真器的查表（bubble_response.TabulatedApecssResponse）是每条运行自己建表：表里每个泡一列，换一个音调就要
把这条运行的每个泡在每一档声压上各算一次。这里把表改成"每个半径一列"：泡的半径只从一张固定的清单里取
（每 radius_step_m 一个），于是表只跟"音调 × 声压档 × 半径"有关，建一次就够，运行时只读不算。

表里的数、档距、插值公式都和仿真器的查表相同：
    建表   用仿真器自己的类（f10ag.carried_apecss_response + TabulatedApecssResponse），清单里每个半径一个泡，
           每个音调把表填到 top_pressure_Pa；
    查表   SharedTableResponse 继承 TabulatedApecssResponse，只换掉"表从哪来"，插值（query）一行不改。
所以半径在清单上的泡，查到的振动和仿真器自己建表查到的是同一个数。

文件（table_dir 下）：
    per_pascal.npy   复数数组，形状（音调, 声压档, 半径, 8 次谐波）：每 Pa 声压引起的体积振动
    TABLE.json       半径清单、音调清单、档距、建表用时、所用 APECSS 参数的摘要
"""

import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np

import workflows.f10ag as f10ag
from microbubble.bubble_response import TabulatedApecssResponse


def radius_list_m(policy, radius_step_m):
    """半径清单（米）：策略文件规定的半径范围里每 radius_step_m 一个。"""
    low_m, high_m = policy["random_state"]["radius"]["range_m"]
    return np.arange(round(low_m / radius_step_m), round(high_m / radius_step_m) + 1) * radius_step_m


def build(simulator_root, cfg, tones_Hz, table_dir, apecss_dir, threads):
    """建大表并存盘。threads：APECSS 同时算几个泡。"""
    policy = f10ag.load_pretrain_policy(simulator_root)
    step_Pa = policy["apecss_response"]["table"]["pressure_step_Pa"]
    radii_m = radius_list_m(policy, cfg["start"]["radius_step_m"])
    top_level = round(cfg["table"]["top_pressure_Pa"] / step_Pa)
    # 在第 top_level − 2 档和下一档之间查一次，表就会填到第 top_level 档（插值要用到上面两档）
    asked_Pa = (top_level - 1.5) * step_Pa
    table_dir = Path(table_dir)
    table_dir.mkdir(parents=True)
    per_pascal = np.lib.format.open_memmap(table_dir / "per_pascal.npy", mode="w+", dtype=np.complex128,
                                           shape=(len(tones_Hz), top_level + 1, len(radii_m), 8))
    seconds = []
    with tempfile.TemporaryDirectory(prefix="apecss_table_") as build_dir:
        response, record = f10ag.carried_apecss_response(
            simulator_root, {"apecss_dir": apecss_dir, "apecss_threads": threads}, policy, tones_Hz[0], radii_m, build_dir)
        table = TabulatedApecssResponse(response, step_Pa)
        for k, tone_Hz in enumerate(tones_Hz):
            begin = time.perf_counter()
            table.set_frequency(tone_Hz)
            table.query(np.full(len(radii_m), asked_Pa + 0j))
            per_pascal[k] = table.tables[table.frequency_Hz]
            del table.tables[table.frequency_Hz]
            seconds.append(time.perf_counter() - begin)
            print(f"table {tone_Hz / 1e6:.2f} MHz  {seconds[-1]:.1f} s", flush=True)
        table.close()
    per_pascal.flush()
    case = {key: record[key] for key in ("bubble", "shell_vs_radius", "ode_tolerance")}
    meta = dict(
        radii_m=radii_m.tolist(), radius_step_m=cfg["start"]["radius_step_m"], tones_Hz=[float(f) for f in tones_Hz],
        pressure_step_Pa=step_Pa, levels=top_level + 1, top_pressure_Pa=top_level * step_Pa,
        apecss_case=case, apecss_case_sha256=hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest(),
        apecss_threads=threads, seconds_per_tone=[round(s, 2) for s in seconds], seconds_total=round(sum(seconds), 1),
    )
    (table_dir / "TABLE.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


class SharedTableResponse(TabulatedApecssResponse):
    """一条运行的泡在大表里的那几列，当作仿真器的响应对象用（forces.CPUForces、GroupedResponse 都认它）。

    radii_m：这条运行每个泡的半径，必须都在半径清单上。换音调时只是换成大表里那个音调的一片，不做任何计算。
    声压超出表顶时报错（造样本时旋钮有上限，正常不会碰到）。
    """

    def __init__(self, table_dir, radii_m, frequency_Hz):
        table_dir = Path(table_dir)
        meta = json.loads((table_dir / "TABLE.json").read_text())
        self.shared = np.load(table_dir / "per_pascal.npy", mmap_mode="r")
        self.column = np.round((np.asarray(radii_m) - meta["radii_m"][0]) / meta["radius_step_m"]).astype(np.int64)
        if np.abs(np.asarray(meta["radii_m"])[self.column] - radii_m).max() > 1e-12:
            raise ValueError("bubble radii must be on the table's radius list")
        self.tone_index = {round(f): k for k, f in enumerate(meta["tones_Hz"])}
        self.n, self.knots = len(self.column), np.array([1.0, np.inf])
        self.pressure_step_Pa = meta["pressure_step_Pa"]
        self.lookups = 0
        self.seconds_in_lookup = self.seconds_building = 0.0
        self.frequency_switches = -1  # 下面这一次是设起始音调，不算"换音调"
        self.set_frequency(frequency_Hz)

    def _extend(self, top):
        table = self.tables[self.frequency_Hz]
        if top >= len(table):
            raise ValueError(f"sound pressure beyond the shared table ({(len(table) - 1) * self.pressure_step_Pa:.0f} Pa)")
        return table

    def probe(self, P):
        """"从静止算起"的振动：表里存的就是它，所以直接查表。"""
        return self.query(P)

    def set_frequency(self, frequency_Hz):
        self.frequency_Hz = float(frequency_Hz)
        self.tables = {self.frequency_Hz: np.ascontiguousarray(self.shared[self.tone_index[round(frequency_Hz)]][:, self.column])}
        self.frequency_switches += 1

    def stats(self):
        return dict(bubbles=self.n, frequency_Hz=self.frequency_Hz, frequency_switches=self.frequency_switches,
                    lookups=self.lookups, seconds_in_lookup=self.seconds_in_lookup)

    def close(self):
        self.shared = None
