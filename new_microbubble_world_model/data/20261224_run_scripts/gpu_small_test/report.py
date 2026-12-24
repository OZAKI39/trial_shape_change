"""小测试第 3 步：把两个计时脚本的结果合成表和三个推算的倍数。

用法：
    python -B data/20261224_run_scripts/gpu_small_test/report.py OUT_DIR
OUT_DIR：run.sh 写结果的文件夹（substeps/single.json、substeps/together_XX.json、substeps/together_gpu_XX.json、
group_solve/single.json、group_solve/together_XX.json）。写 OUT_DIR/REPORT.json，并把两张表打印出来。

表 1（一个小步各部分，每个小步平均的毫秒；各部分的含义见 time_substeps.py 开头）：五列——单独一份的原样、关掉 coupling_reuse、
组内联立在显卡上，同时 12 份的原样、组内联立在显卡上。一列的数是这一列全部的格（起点 × 候选，12 份时再 × 12）的平均；
占比 = 这一部分 ÷ loop（力的计算 + 接触步）。
表 2（组内联立这一块，一遍的毫秒，中位数）：四档泡数 × 处理器版、显卡版 rows、显卡版 one_thread；单独一份，和 12 份同时
（12 份各自中位数的中位数）。
三个推算的倍数（整个小步快几倍；用单独一份原样那一列的占比，s = 表 2 里 18,500 个泡那一档 处理器版 ÷ 显卡版 rows）：
    (1) 只搬组内联立这一块：1 ÷ (1 − f + f ÷ s)，f = 这一块的占比
    (2) INDEPENDENT 里的各块（每个泡、每组、每对各算各的那些）都按 s 加速：同一个式子，f = 这些块的占比之和
    (3) 除接触步以外全部不花时间：1 ÷ 接触步的占比
另记实测的两个倍数：打开开关以后整个小步实际快几倍（单独一份、12 份同时各一个）。
"""

import json
import sys
from pathlib import Path

import numpy as np

PARTS = ("field", "lookup", "group", "distances", "assembly", "lu", "solve", "check", "pair_forces", "primary", "flow", "contact")
# 推算 (2) 里算作“各算各的”的块：每个泡查表、每组组内联立、每对粒子之间的力和距离、联立方程的组装（每个元素）、主声力（每个粒子）。
# 不算的：声场（已经在显卡上）、粒子之间联立方程的分解 / 求解 / 检查（一整个方程）、水流和整块阻力、接触步。
INDEPENDENT = ("lookup", "group", "distances", "assembly", "pair_forces", "primary")
COLUMNS = (("single", "reuse_on"), ("single", "reuse_off"), ("single", "group_gpu"), ("together", "reuse_on"), ("together_gpu", "group_gpu"))


def rows_of(folder, pattern, variant):
    """folder 里文件名合 pattern 的各份结果里，设置是 variant 的各格。"""
    return [row for path in sorted(folder.glob(pattern)) for row in json.loads(path.read_text())["rows"] if row["variant"] == variant]


def column(rows):
    """一列：各部分每个小步平均的毫秒（各格的平均）、占 loop 的比、格数。"""
    ms = {name: float(np.mean([row["ms"][name] for row in rows])) for name in (*PARTS, "forces", "loop", "call")}
    return dict(cells=len(rows), ms=ms, share={name: ms[name] / ms["loop"] for name in PARTS},
                loop_by_cell=[dict(seed=row["seed"], candidate=row["candidate"], loop=row["ms"]["loop"]) for row in rows])


def faster(share, factor):
    """占比 share 的那一部分快 factor 倍以后，整体快几倍。"""
    return 1.0 / (1.0 - share + share / factor)


def main(out_dir):
    out_dir = Path(out_dir)
    table = {}
    for name, variant in COLUMNS:
        pattern = "single.json" if name == "single" else f"{name}_[0-9][0-9].json"
        table[f"{name}/{variant}"] = column(rows_of(out_dir / "substeps", pattern, variant))
    single = json.loads((out_dir / "substeps" / "single.json").read_text())["rows"]
    base, off, gpu = table["single/reuse_on"], table["single/reuse_off"], table["single/group_gpu"]

    block = dict(single=json.loads((out_dir / "group_solve" / "single.json").read_text())["rows"], together=[])
    copies = [json.loads(path.read_text())["rows"] for path in sorted((out_dir / "group_solve").glob("together_[0-9][0-9].json"))]
    for k, row in enumerate(block["single"]):
        block["together"].append(dict(
            bubbles=row["bubbles"], copies=len(copies),
            **{what: float(np.median([rows[k][what]["median_ms"] for rows in copies])) for what in ("cpu", "gpu_rows", "gpu_one_thread")}))
    differences = [value for rows in [block["single"], *copies] for row in rows for key, pair in row.items() if "difference" in key
                   for value in pair.values()]
    full = next(row for row in block["single"] if row["bubbles_asked"] == 18500)
    factor = full["cpu"]["median_ms"] / full["gpu_rows"]["median_ms"]
    independent = sum(base["share"][name] for name in INDEPENDENT)
    report = dict(
        table=table, block=block,
        block_largest_relative_difference=float(max(differences)),
        block_factor_at_18500=factor,
        projections=dict(only_this_block=faster(base["share"]["group"], factor), all_independent_blocks=faster(independent, factor),
                         independent_share=independent, everything_but_contact_free=1.0 / base["share"]["contact"]),
        measured=dict(single=base["ms"]["loop"] / gpu["ms"]["loop"],
                      together=table["together/reuse_on"]["ms"]["loop"] / table["together_gpu/group_gpu"]["ms"]["loop"]),
        coupling_reuse=dict(off_over_on=off["ms"]["loop"] / base["ms"]["loop"],
                            largest_position_difference_nm=max(row["largest_difference_from_first_variant_nm"] for row in single
                                                               if row["variant"] == "reuse_off"),
                            largest_move_um=[row["largest_move_um"] for row in single if row["variant"] == "reuse_on"]),
        group_gpu_largest_position_difference_nm=max(row["largest_difference_from_first_variant_nm"] for row in single
                                                     if row["variant"] == "group_gpu"),
        together_over_single=dict(reuse_on=table["together/reuse_on"]["ms"]["loop"] / base["ms"]["loop"],
                                  group_gpu=table["together_gpu/group_gpu"]["ms"]["loop"] / gpu["ms"]["loop"]),
        call_ms_single=base["ms"]["call"],
    )
    (out_dir / "REPORT.json").write_text(json.dumps(report, indent=1) + "\n")

    heads = [f"{name}/{variant}" for name, variant in COLUMNS]
    print("| part | " + " | ".join(heads) + " |")
    print("|---|" + "---|" * len(heads))
    for name in PARTS:
        print(f"| {name} | " + " | ".join(f"{table[head]['ms'][name]:.2f} ({100 * table[head]['share'][name]:.0f} %)" for head in heads) + " |")
    for name in ("forces", "loop", "call"):
        print(f"| {name} | " + " | ".join(f"{table[head]['ms'][name]:.2f}" for head in heads) + " |")
    print("| cells | " + " | ".join(str(table[head]["cells"]) for head in heads) + " |")
    print()
    print("| bubbles | groups | cpu | gpu_rows | gpu_one_thread | cpu / gpu_rows | 12: cpu | 12: gpu_rows | 12: gpu_one_thread |")
    print("|---|---|---|---|---|---|---|---|---|")
    for row, many in zip(block["single"], block["together"]):
        print(f"| {row['bubbles']} | {row['groups']} | {row['cpu']['median_ms']:.2f} | {row['gpu_rows']['median_ms']:.2f} | "
              f"{row['gpu_one_thread']['median_ms']:.2f} | {row['cpu']['median_ms'] / row['gpu_rows']['median_ms']:.1f} | "
              f"{many['cpu']:.2f} | {many['gpu_rows']:.2f} | {many['gpu_one_thread']:.2f} |")
    print()
    for key in ("block_largest_relative_difference", "block_factor_at_18500", "projections", "measured", "coupling_reuse",
                "group_gpu_largest_position_difference_nm", "together_over_single", "call_ms_single"):
        print(key, json.dumps(report[key]))


if __name__ == "__main__":
    main(*sys.argv[1:])
