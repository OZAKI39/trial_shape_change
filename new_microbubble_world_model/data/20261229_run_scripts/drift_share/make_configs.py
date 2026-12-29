"""README 第 71 节第一条线过了以后要用的闭环配置（用户 2026-12-29 “对第 70 节的答复”第四部分：照第 70.1 节的原计划往下走）。
都从第 70 节写好的那一套（data/20261229_run_scripts/thrust/make_configs.py 写的）复制，只换两样：模型换成这一轮的
models/20261229_unit_drift_share，重标误差范围读的闭环文件夹换成这一轮的 data/20261229_drift_share_loops；别的逐项相同
（量自由漂移交给模型、b 只当读数、保留积分控制；候选、界线、路标表、求解的设置都不动）。

用法（在本工程根目录）：python data/20261229_run_scripts/drift_share/make_configs.py

    configs/closed_loop_drift_share_slope_{0,5,10}deg.json    ← configs/closed_loop_free_drift_slope_*.json        第三条线的 36 条
    configs/closed_loop_drift_share_exam_<组名>.json           ← configs/closed_loop_free_drift_exam_<组名>.json    第四条线的考试 18 条
    configs/closed_loop_drift_share_expected.json             ← configs/closed_loop_free_drift_expected.json       重标误差范围用的 8 条
    configs/closed_loop_route_thrust_drift_share.json         ← configs/closed_loop_route_thrust_free_drift.json   “连着走”里新模型的那一种
    configs/error_range_drift_share.json                      ← configs/error_range_free_drift.json                给新模型重标误差范围
"""
from pathlib import Path

EARLIER, MODEL = "models/20261229_unit_free_drift", "models/20261229_unit_drift_share"
EARLIER_LOOPS, LOOPS = "data/20261229_thrust_loops", "data/20261229_drift_share_loops"
NOTE = ("（README 第 71 节：这一份是从 {source} 原样复制的，只把模型换成 " + MODEL + "、闭环的文件夹换成 " + LOOPS
        + "；data/20261229_run_scripts/drift_share/make_configs.py 写的，不要手改。）")

copies = [(path, Path(str(path).replace("free_drift", "drift_share"))) for path in sorted(Path("configs").glob("closed_loop_free_drift_*.json"))]
copies += [(Path("configs/closed_loop_route_thrust_free_drift.json"), Path("configs/closed_loop_route_thrust_drift_share.json")),
           (Path("configs/error_range_free_drift.json"), Path("configs/error_range_drift_share.json"))]
for source, out in copies:
    text = source.read_text().replace(EARLIER, MODEL).replace(EARLIER_LOOPS, LOOPS)
    head, rest = text.split('",\n', 1)                                # 第一项是 purpose：在它的末尾补一句这一份是怎么来的
    out.write_text(head + NOTE.format(source=source) + '",\n' + rest)
    print(out)
