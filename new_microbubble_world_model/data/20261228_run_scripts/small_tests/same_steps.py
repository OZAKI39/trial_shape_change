"""0° 的回归：一条闭环任务重跑的一遍，和原来的记录是不是每一步相同。

用法：python data/20261228_run_scripts/small_tests/same_steps.py NEW_TASK_DIR OLD_TASK_DIR OUT_JSON
比两条任务的 RESULT.json：怎么结束的、到位没有、几步、结束时的状态；每一次决策挑的候选、决策前的状态、做完以后量到的变化（seen）、
模型说的变化（said）、每个候选的 p 和 D。全部逐位相同才算相同；不同时写明头一处不同在哪一次决策的哪一项，并以 1 退出。"""
import json
import sys
from pathlib import Path

new, old = (json.loads((Path(folder) / "RESULT.json").read_text()) for folder in sys.argv[1:3])
ITEMS = ("candidate", "state", "seen", "said", "failure", "distance", "steps")
different = [f"{name}: {new[name]} / {old[name]}" for name in ("ended", "success", "steps", "state") if new[name] != old[name]]
for k, (a, b) in enumerate(zip(new["history"], old["history"])):
    different += [f"decision {k}, {name}: {a.get(name)} / {b.get(name)}" for name in ITEMS if a.get(name) != b.get(name)]
if len(new["history"]) != len(old["history"]):
    different.append(f"decisions: {len(new['history'])} / {len(old['history'])}")
record = dict(what="重跑的一遍（new）和原来的记录（old）逐项比：ended、success、steps、结束时的 state，每次决策的 " + "、".join(ITEMS),
              new=sys.argv[1], old=sys.argv[2], decisions=len(new["history"]), steps=new["steps"], same=not different, first_differences=different[:10])
Path(sys.argv[3]).write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
print(json.dumps(record, indent=1, ensure_ascii=False))
sys.exit(1 if different else 0)
