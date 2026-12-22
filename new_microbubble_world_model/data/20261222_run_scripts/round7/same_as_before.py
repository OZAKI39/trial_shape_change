"""README 第 55 节的两项核对：一遍闭环里的几条任务和另一遍比。只用标准库，哪个环境都能跑。

用法：python data/20261222_run_scripts/round7/same_as_before.py HOW NEW_DIR OLD_DIR TASK [TASK ...]
    HOW = bytes：HISTORY.json、RESULT.json、每一步的选择文件 steps/choice_XX.json 逐字节相同才算过（不写 plan.global 时要这样）；
    HOW = picks：每一步挑的候选相同才算过；另报去掉这一轮新加的几项（HISTORY.json 每一项的 waypoint、plan、replanned、replan_reason，
                 RESULT.json 的 plans）以后内容是不是完全相同（第一版规划器下的变形状任务要这样）。
每条任务打印一行；有一条没过，退出码是 1。"""
import json
import sys
from pathlib import Path

NEW = ("waypoint", "plan", "replanned", "replan_reason")
how, new, old = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
passed = True
for task in sys.argv[4:]:
    a, b = new / "tasks" / task, old / "tasks" / task
    if how == "bytes":
        names = ["HISTORY.json", "RESULT.json"] + sorted(f"steps/{path.name}" for folder in (a, b) for path in (folder / "steps").glob("choice_*.json"))
        names = list(dict.fromkeys(names))
        different = [name for name in names if not ((a / name).is_file() and (b / name).is_file() and (a / name).read_bytes() == (b / name).read_bytes())]
        print(f"{task}: {len(names)} files compared, {len(names) - len(different)} byte-identical, different: {different}")
        passed &= not different
    else:
        one, other = json.loads((a / "RESULT.json").read_text()), json.loads((b / "RESULT.json").read_text())
        picks = [[step["candidate"] for step in made["history"]] for made in (one, other)]
        bare = {name: value for name, value in one.items() if name != "plans"}
        bare["history"] = [{name: value for name, value in step.items() if name not in NEW} for step in one["history"]]
        print(f"{task}: picks {picks[0]} / {picks[1]}, same picks: {picks[0] == picks[1]}, same content without the new items: {bare == other}")
        passed &= picks[0] == picks[1]
sys.exit(0 if passed else 1)
