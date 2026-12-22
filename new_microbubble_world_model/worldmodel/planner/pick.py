"""模型自己挑下一批分叉（“改动清单（第四轮）：让模型认得危险，自己挑仿真，算出新动作”改动 4；README 第 52 节）。

以前每一批分叉算哪些是人定的：每个起点把每种声阱各试一遍。这里先让三份模型把池子里的每一对（起点, 动作）答一遍（不算仿真），
挑它们最拿不准的去算：三份说法不一的，和“会不会失败”的把握在一半上下的。另外随便抽一些当对照，算完以后看挑的那些是不是真的比
随便抽的更容易答错（判据 4-1）。

用法（在本工程根目录；PYTHONPATH 同闭环 planner/closed_loop.py）：
    python -m worldmodel.planner.pick offers PICK_JSON SITE_JSON OUT_DIR    仿真器的环境：每个起点出一份候选（读起点的存档，不算仿真的步）
    python -m worldmodel.planner.pick score PICK_JSON OUT_DIR               带 PyTorch 的环境：打分、挑，写 PICKED.json、POOL.npz 和分叉的清单
    python -m worldmodel.planner.pick judged PICK_JSON OUT_DIR              带 PyTorch 的环境：分叉算完、汇总成样本以后算判据 4-1，写 JUDGED.json
PICK_JSON = configs/pick_forks.json（每个数的来历写在那里）。OUT_DIR = 这一批分叉的文件夹（generate forks 也写在这里）。

offers   池子里的每个起点（PICK_JSON 的 starts：几份起点清单）建 OUT_DIR/offers/start_<编号>/，写 TASK.json，照闭环的 simulate 出一份候选
         （SAMPLES.npz、OFFER.npz、OFFER.json）：候选表用 PICK_JSON 的 closed_loop 那份配置的（原有的 14 种、搬运的 4 种、参数表里新加的）。
score    每个起点上，三份模型（closed_loop 那份配置的 model_dirs）把每个候选连着推完它的几步（closed_loop.rolled，两步的动作推两步）。
         池子 = 全部（起点, 候选）里去掉已经算过的（computed_data 的样本文件里有这个分叉的）；closed_loop 那份配置写了 candidates.allowed 时
         （2026-12-21 起，“改动清单（第五轮）”改动 4 里“没过闸”的那一路）再去掉不在里面的候选（点形声阱）。每一对的分数 =
             三份答案散开的程度（closed_loop.spread_of：和闭环里的 D 同样的两个除数）+ score.failure_weight × p ×（1 − p）
         p = 这个动作失败的把握（closed_loop.failure_of）；p ×（1 − p）在 p = 一半时最大。答不出团的那一份模型不参加“散开的程度”。
         按分数从高到低取 by_score 个，每个起点最多 per_start_max 个、每个候选号最多 per_action_max 个；剩下的里随机抽 random 个
         （随机数种子 random_seed）。挑中的每一对在算仿真之前把三份模型的回答存下来。写：
             PICKED.json   pool（池子有几对、几个起点、去掉了几对已经算过的、几对不在 candidates.allowed 里的）；picked：每个挑中的分叉一项 —— seed、candidate、
                           chosen（score 按分数挑的 / random 随机抽的）、score、spread、failure、failure_by_step、steps（这个动作几步）、
                           start（这一刻团的 ln(长 ÷ 宽)、位置）、first_step（三份模型对第 1 步的回答：failure 把握的平均、failure_by_model、
                           answered、ratio_ln_by_model、place_um_by_model 第 1 步以后的 ln(长 ÷ 宽) 和位置）
             POOL.npz      池子里每一对的 seed、candidate、score、spread、failure、chosen（0 没挑中、1 按分数、2 随机）
             FORKS_<k>.json   分叉的清单，起点的存档在同一个文件夹里的归一份（清单的 prefix_dir 是整份共用的）；交给 generate forks。
                           每个起点只列挑中的候选（candidate_numbers）。一步的动作整段保持 hold.steps 步（同以前的分叉）；两步的动作
                           （搬运）连做 hold.steps ÷ 2 次，写成逐步的一串，轮到第几次用哪一对喇叭同闭环（fork_states.offered 的 turn）。
judged   判据 4-1。OUT_DIR 的样本文件（generate collect、retake 以后的 dataset_main_clump.npz）里每个分叉的第 1 步，和存下来的回答比。
         “第 1 步答错” = 失败判反了（把握过 wrong.says_failure_above 说会失败、真实没失败，或者反过来；真实的失败 = model/data.py 的
         failure_labels），或者真实没失败而位置差了 wrong.position_um 以上、或者 ln(长 ÷ 宽) 的变化差了 wrong.shape_ln 以上（位置和形状用
         答得出团的几份模型的平均；一份都答不出算答错）。真实失败的步不比位置和形状（规矩 2：失败的步只问“会不会失败”）。
         写 JUDGED.json：按分数挑的、随机抽的各自答错几成，差（挑的 − 随机的）和按起点有放回地重抽 bootstraps 次的中间 95 %；
         挑的那一成比随机的高算通过；每个分叉一行（答错没有、错在哪一项、真实的和模型说的）。仿真在第 1 步就提前结束的分叉没有样本、
         没有标准答案，不参加判据，记在 no_first_step（哪个起点、哪个候选、怎么挑中的、模型说的把握）；forks 等数的是参加判据的。
"""

import json
import sys
from pathlib import Path

import numpy as np

from . import closed_loop

HERE = Path(__file__).resolve().parents[2]


def offers(pick_json, site_json, out_dir):
    cfg = json.loads(Path(pick_json).read_text())
    loop = json.loads((HERE / cfg["closed_loop"]).read_text())
    for states_json in cfg["starts"]:
        listed = json.loads(Path(states_json).read_text())
        for one in listed["states"]:
            folder = Path(out_dir) / "offers" / f"start_{one['seed']}"
            folder.mkdir(parents=True, exist_ok=True)
            task = dict(closed_loop.start_task(loop, listed, one), name=folder.name, states_json=states_json)
            (folder / "TASK.json").write_text(json.dumps(task, indent=1) + "\n")
            closed_loop.simulate(site_json, folder)
            print(folder.name, flush=True)


def fork_lists(cfg, loop, picked, out_dir):
    """挑中的分叉 → 分叉的清单（见本文件开头的 FORKS_<k>.json）。返回写了哪几份。"""
    from . import fork_states

    by_prefix = {}                                                # 存档所在的文件夹 → 清单
    for states_json in cfg["starts"]:
        listed = json.loads(Path(states_json).read_text())
        axes, hold = np.array(listed["pair_axes"]), listed["hold"]
        for one in listed["states"]:
            mine = sorted(fork["candidate"] for fork in picked if fork["seed"] == one["seed"])
            if not mine:
                continue
            offer = json.loads((out_dir / "offers" / f"start_{one['seed']}" / "OFFER.json").read_text())
            at = lambda turn: dict(zip(*fork_states.offered(offer["zero_pair"], axes, listed["config"]["hold"]["aim_offset_um"], loop.get("transport"),
                                                            loop.get("parameters"), turn)))
            plain = lambda trap: {name: (int(value) if name.startswith("trap") else float(value)) for name, value in trap.items()}
            changes = []
            for number in mine:
                steps = at(0)[number]
                if len(steps) == 1:                               # 一步的动作：整段保持
                    changes.append(plain(steps[0]))
                else:                                             # 几步的动作：连做几次，逐步的一串
                    changes.append([plain(trap) for turn in range(hold["steps"] // len(steps)) for trap in at(turn)[number]])
            made = by_prefix.setdefault(str(Path(one["run_folder"]).parent), dict(
                what="模型挑的分叉的清单（planner/pick.py；README 第 52 节）", hold=hold, prefix_dir=str(Path(one["run_folder"]).parent),
                pair_axes=listed["pair_axes"], states=[]))
            made["states"].append(dict({name: value for name, value in one.items() if name != "candidates"}, state=len(made["states"]),
                                       zero_pair=offer["zero_pair"], candidate_numbers=mine, candidates=changes))
    names = []
    for k, made in enumerate(by_prefix.values()):
        names.append(f"FORKS_{k}.json")
        (out_dir / names[-1]).write_text(json.dumps(made, indent=1, ensure_ascii=False) + "\n")
    return names


def score(pick_json, out_dir):
    from ..model import data

    cfg, out_dir = json.loads(Path(pick_json).read_text()), Path(out_dir)
    loop = json.loads((HERE / cfg["closed_loop"]).read_text())
    with np.load(Path(cfg["computed_data"]) / "dataset_main_clump.npz") as computed:
        idents = np.unique(computed["seed"][computed["seed"] >= data.FORK_STRIDE])
    already = {(int(ident % data.FORK_STRIDE), int(ident // data.FORK_STRIDE - 1)) for ident in idents}
    permitted = loop["candidates"].get("allowed")                 # 写了就只在这几个候选号里挑
    pool, skipped, left_out, folders = [], 0, 0, sorted((out_dir / "offers").iterdir())
    for folder in folders:
        task, offer = json.loads((folder / "TASK.json").read_text()), json.loads((folder / "OFFER.json").read_text())
        rows, made = dict(np.load(folder / "SAMPLES.npz")), dict(np.load(folder / "OFFER.npz"))
        last = closed_loop.largest_now(rows, offer["step"])
        now = rows["after"][last, 0]
        steps = [1 + len(rest) for rest in offer["follow"]]
        first = closed_loop.rolled(loop, rows, last, made, now, [1] * len(steps))
        whole = closed_loop.rolled(loop, rows, last, made, now, steps)
        failure, by_step = closed_loop.failure_of(whole)
        for c, number in enumerate(offer["numbers"]):
            if (task["seed"], number) in already:
                skipped += 1
                continue
            if permitted is not None and number not in permitted:
                left_out += 1
                continue
            mine = whole["answered"][:, c]
            spread = float(closed_loop.spread_of(whole["ratio_ln"][mine, c:c + 1], whole["place_um"][mine, c:c + 1], loop["cost"])[0]) if mine.any() else 0.0
            pool.append(dict(
                seed=task["seed"], candidate=number, steps=steps[c], score=spread + cfg["score"]["failure_weight"] * float(failure[c] * (1 - failure[c])),
                spread=spread, failure=float(failure[c]), failure_by_step=by_step[c, :steps[c]].tolist(),
                start=dict(ratio_ln=closed_loop.ratio_of(now), along_um=float(now[0]), across_um=float(now[1])),
                first_step=dict(failure=float(first["failure"][:, c, 0].mean()), failure_by_model=first["failure"][:, c, 0].tolist(),
                                answered=first["answered"][:, c].tolist(), ratio_ln_by_model=first["ratio_ln"][:, c].tolist(),
                                place_um_by_model=first["place_um"][:, c].tolist())))
        print(folder.name, len(offer["numbers"]), "candidates", flush=True)
    taken, per_start, per_action = [], {}, {}
    for k in sorted(range(len(pool)), key=lambda k: -pool[k]["score"]):
        one = pool[k]
        if len(taken) < cfg["by_score"] and per_start.get(one["seed"], 0) < cfg["per_start_max"] and per_action.get(one["candidate"], 0) < cfg["per_action_max"]:
            taken.append(k)
            per_start[one["seed"]], per_action[one["candidate"]] = per_start.get(one["seed"], 0) + 1, per_action.get(one["candidate"], 0) + 1
    rest = [k for k in range(len(pool)) if k not in taken]
    drawn = np.random.default_rng(cfg["random_seed"]).choice(rest, size=cfg["random"], replace=False).tolist()
    picked = [dict(pool[k], chosen="score") for k in taken] + [dict(pool[k], chosen="random") for k in drawn]
    chosen = np.zeros(len(pool), int)
    chosen[taken], chosen[drawn] = 1, 2
    np.savez_compressed(out_dir / "POOL.npz", chosen=chosen, **{name: np.array([one[name] for one in pool]) for name in ("seed", "candidate", "score", "spread", "failure")})
    record = dict(what="模型挑的分叉和挑之前三份模型的回答（planner/pick.py；README 第 52 节）", config=cfg, model_dirs=loop["model_dirs"],
                  pool=dict(pairs=len(pool), starts=len(folders), already_computed=skipped, not_allowed=left_out),
                  fork_lists=fork_lists(cfg, loop, picked, out_dir), picked=picked)
    (out_dir / "PICKED.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(dict(record["pool"], by_score=len(taken), random=len(drawn), fork_lists=record["fork_lists"],
                          score_of_the_last_taken=pool[taken[-1]]["score"], score_median_of_the_pool=float(np.median([one["score"] for one in pool])))))


def judged(pick_json, out_dir):
    from ..model import check, data
    from ..model.shape_net import load_model

    cfg, out_dir = json.loads(Path(pick_json).read_text()), Path(out_dir)
    loop, wrong = json.loads((HERE / cfg["closed_loop"]).read_text()), cfg["wrong"]
    picked = json.loads((out_dir / "PICKED.json").read_text())["picked"]
    raw = dict(np.load(out_dir / "dataset_main_clump.npz"))
    failed, _, far = data.failure_labels(raw, load_model(HERE / loop["model_dirs"][0])[1]["failure"])
    opening = {int(raw["seed"][row]): int(row) for row in data.fork_first_rows(raw)}
    table, missing = [], []
    for fork in picked:
        ident = fork["seed"] + data.FORK_STRIDE * (fork["candidate"] + 1)
        if ident not in opening:                                  # 仿真在第 1 步就提前结束，没有样本：不参加判据，另记
            missing.append(dict(seed=fork["seed"], candidate=fork["candidate"], chosen=fork["chosen"], said_failure=fork["first_step"]["failure"]))
            continue
        row, said = opening[ident], fork["first_step"]
        mine = np.array(said["answered"])
        one = dict(seed=fork["seed"], candidate=fork["candidate"], chosen=fork["chosen"], truly_failed=bool(failed[row]), truly_moved_far=bool(far[row]),
                   said_failure=said["failure"], failure_wrong=bool((said["failure"] > wrong["says_failure_above"]) != failed[row]),
                   position_off_um=None, shape_off_ln=None)
        if not failed[row] and mine.any():                        # 真实没失败：再比位置和形状
            before, after = raw["before"][row, 0], raw["after"][row, 0]
            place = np.array(said["place_um_by_model"])[mine].mean(0)
            one["position_off_um"] = float(np.hypot(*(place - after[:2])))
            one["shape_off_ln"] = float(abs(np.array(said["ratio_ln_by_model"])[mine].mean() - closed_loop.ratio_of(after)))
            one["true_move_um"], one["true_shape_ln"] = (after[:2] - before[:2]).tolist(), closed_loop.ratio_of(after) - closed_loop.ratio_of(before)
        one["wrong"] = bool(one["failure_wrong"] or (not failed[row] and (not mine.any() or one["position_off_um"] > wrong["position_um"]
                                                                          or one["shape_off_ln"] > wrong["shape_ln"])))
        table.append(one)
    is_wrong, by_score = np.array([one["wrong"] for one in table], float), np.array([one["chosen"] == "score" for one in table])

    def statistic(times):
        share = lambda rows: float((is_wrong * times)[rows].sum() / times[rows].sum())
        return {"wrong.by_score": share(by_score), "wrong.random": share(~by_score), "wrong.by_score_minus_random": share(by_score) - share(~by_score)}

    made = check.resample(statistic, np.array([one["seed"] for one in table]), np.random.default_rng(0), cfg["bootstraps"])
    record = dict(forks=len(table), by_score=int(by_score.sum()), random=int((~by_score).sum()), wrong=made,
                  wrong_counts=dict(by_score=int(is_wrong[by_score].sum()), random=int(is_wrong[~by_score].sum())),
                  criterion=dict(passed=bool(made["wrong.by_score"]["value"] > made["wrong.random"]["value"])), no_first_step=missing, table=table)
    (out_dir / "JUDGED.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({name: value for name, value in record.items() if name != "table"}, indent=1))


if __name__ == "__main__":
    dict(offers=offers, score=score, judged=judged)[sys.argv[1]](*sys.argv[2:])
