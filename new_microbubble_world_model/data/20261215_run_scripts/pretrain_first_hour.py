"""启动后头一个小时的数（清单“做完报什么”）：算完几条；每个小步各部分的平均用时，和先算完的 53 条并排；
头几条大运行的“旧分解 + 迭代修正”记数和“检查”“分解”的用时。只读各条运行的 RUN.json。"""
import calendar, json, pathlib, time
import numpy as np

runs = pathlib.Path("data/20261215_pretrain_512/runs")
launch = calendar.timegm(time.strptime("2026-12-15 12:36:22", "%Y-%m-%d %H:%M:%S"))
old_seeds = set(range(48)) | {75, 84, 226, 280, 410}
old, new, later = [], [], 0
for path in sorted(runs.glob("run_*/RUN.json")):
    record = json.loads(path.read_text())
    if record["seed"] in old_seeds:
        old.append(record)
    elif path.stat().st_mtime <= launch + 3600:
        new.append(record)
    else:
        later += 1
print("new runs finished in the first hour:", len(new), "| finished later:", later, "| earlier 53:", len(old))
print("first-hour statuses:", {s: [r["simulation"]["status"] for r in new].count(s) for s in sorted({r["simulation"]["status"] for r in new})})


def table(records):
    steps = sum(r["simulation"]["accepted_steps"] for r in records)
    wall = sum(r["simulation"]["wall_s"] for r in records)
    ms = {}
    for r in records:
        for key, value in r["simulation"]["step_ms"].items():
            ms[key] = ms.get(key, 0.0) + value * r["simulation"]["accepted_steps"] / steps
    whole = 1e3 * wall / steps
    rows = dict(contact=ms["contact"], coupling=ms["coupling"], check=ms["check"], lu=ms["lu"],
                flow_etc=ms["forces"] - ms["coupling"] - ms["response"] - ms["pair_forces"] - ms["field"] - ms["distances"] - ms.get("primary", 0.0),
                response=ms["response"], pair_forces=ms["pair_forces"], field=ms["field"])
    rows["other"] = whole - rows["contact"] - rows["coupling"] - rows["flow_etc"] - rows["response"] - rows["pair_forces"] - rows["field"]
    return whole, rows, steps, wall, sum(sum(r["seconds"].values()) for r in records)


for name, records in (("earlier 53", old), ("first hour", new)):
    whole, rows, steps, wall, seconds = table(records)
    particles = [len(r["start"]["bubbles_per_particle"]) if "bubbles_per_particle" in r["start"] else None for r in records]
    print(f"{name}: runs {len(records)}, substeps {steps}, simulator hours {wall / 3600:.2f}, run core-hours {seconds / 3600:.2f}, ms per substep {whole:.1f}")
    print("   " + "; ".join(f"{key} {value:.2f} ms = {100 * value / whole:.1f} %" for key, value in rows.items()))
print("start keys:", list(new[0]["start"]))
print("largest first-hour runs and seeds 75, 84 (seed, particles at start, bubbles, steps, wall s, ms per substep, check, lu, coupling, contact, coupling_reuse, contact_rows):")
key_n = lambda r: -r["simulation"]["response"]["bubbles"] if isinstance(r["simulation"]["response"].get("bubbles"), (int, float)) else 0
for r in sorted(new, key=key_n)[:8] + [r for r in old if r["seed"] in (75, 84)]:
    s = r["simulation"]
    print("  ", r["seed"], s["response"].get("groups"), s["response"].get("bubbles"), r["steps_done"], round(s["wall_s"]), round(1e3 * s["wall_s"] / s["accepted_steps"], 1),
          {k: round(s["step_ms"][k], 1) for k in ("check", "lu", "coupling", "contact", "forces")}, s.get("coupling_reuse"), s.get("contact_rows"),
          "halvings", s["substep_halvings"], "left", s["particles_left"], "resumes", s.get("resumes"))
