"""“一个模型，一条命令重训”（2026-12-20，“改动清单（第四轮）：让模型认得危险，自己挑仿真，算出新动作”规矩 1、改动 1；README 第 52 节）。

对外是一个模型：控制器要知道的只有四件事，这一步会不会失败、团走到哪、形状变到哪一档、模型自己有多大把握。前三件各有一个出口
（模型 B 的 failure、模型 B 的格子、形状小网络和档次头），第四件来自三个种子的分歧。里面仍是三块 × 三个种子，全部用同一份数据、
同一种分法一起重训、一起检验，整体换或者整体不换。入口是 tools/retrain_unit.sh，它调这里的两条命令，中间依次跑
model.train、model.shape_net、model.level_head、model.check_holds、model.check_levels、model.compare_holds。

用法（在本工程根目录，用带 PyTorch 的环境，见 README）：
    python -m worldmodel.model.unit prepare  UNIT_JSON TRAIN_DATA OUT_DIR [PREVIOUS_DIR [ONLY]]
    python -m worldmodel.model.unit reuse    UNIT_JSON OUT_DIR PREVIOUS_DIR SEED
    python -m worldmodel.model.unit criteria UNIT_JSON OUT_DIR
    python -m worldmodel.model.unit relabelled UNIT_JSON TRAIN_DATA PREVIOUS_DIR OUT_JSON
UNIT_JSON = configs/unit.json（每个数的来历写在那里）；TRAIN_DATA = 训练用的那一批样本；OUT_DIR = 这一版模型的文件夹
（models/<日期>_unit）：seed<k>/base（模型 B）、seed<k>/shape_net（形状小网络）、seed<k>/combined（带档次头的组合模型，读模型的地方用它）。

prepare（训练之前，几分钟）：
    1. 写每个种子三块各自的配置（OUT_DIR/configs/model_seed<k>.json、shape_net_seed<k>.json、level_head_seed<k>.json）：UNIT_JSON 点的三份配置
       各改 training.seed；模型 B 的另改 training.threads。给了 PREVIOUS_DIR（上一版模型的文件夹）时是接着训：模型 B 的配置另改遍数、学习率、
       warmup_epochs（UNIT_JSON 的 continue），training.start_from = PREVIOUS_DIR/seed<k>/base；2026-12-21 起（“改动清单（第五轮）”改动 1、2）
       接着训另写 training.keep（定长、留最后一遍）和 failure.size_weight（大团样本在“失败”这一项里加权），都取自 continue。
       再给了 ONLY（一个或几个用逗号隔开的小块名字，比如 failure）时只更新这几块：写进 training.only，其余参数冻住。
       每个种子的模型 B 的配置都写 training.watch = OUT_DIR/WATCH.npz（下面第 4 件写的）。
    2. 把三批样本（TRAIN_DATA、check_data、large_test_data）各照模型 B 的配置读一遍：声场文件里还没有漩涡数的这时补算（三个种子同时训练
       之前先算好，免得它们同时写同一个文件）。
    3. 数一数失败的步（OUT_DIR/COUNTS.json）：每批样本的训练、验证、测试三份里各有多少条样本，其中失败的多少条，失败的分两类报：
       出事的（分裂、丢泡、散开）、只是挪得远的（没出事，团还在而团心一步挪动超过 failure.flung_um）；其中大团上的（这一步开始时等效
       直径不小于 criteria.large_um）同样几个数；训练那一份另分开数运行的样本和分叉的样本。有分叉的那一批另按起点列出大团起点上线形和
       搬运的分叉（候选 criteria.safe_families）的步：每个起点几步、失败几步（safe_steps_on_large_starts；判据 1-1 后半句的底数）。
    4. 列出“记住了没有”要看的样本（OUT_DIR/WATCH.npz；watch_rows）：进了训练的大团起点上各分叉的第 1 步，“先压一步、再开点形”的
       分叉的第 2 步也算。训练时每一遍结束把模型对它们的失败把握记下来（model/train.py 的 watch），criteria 用它们出“记住了没有”两行。

reuse（只训了失败出口的那一版，每个种子的模型 B 训完以后；tools/retrain_unit.sh 给了 ONLY 时调）：
    1. 核对别的出口逐位不变：新旧两个模型 B 的参数里只有 ONLY 点到的小块不同；在 check_data 的测试样本和 large_test_data 每个分叉的第 1 步上，
       除 failure 以外的各个输出逐个数相同。写 OUT_DIR/seed<k>/SAME_OTHER_OUTLETS.json；有不同的就报错停下。
    2. 形状小网络和档次头沿用上一版的（它们读的是模型 B 的答案，答案没变，重训得到的也只会是同一个）：把 PREVIOUS_DIR/seed<k> 的
       shape_net、combined 两个文件夹里的网络和训练记录复制过来，BASE.json 改成指向这一版的模型 B。

criteria（三个种子都训练、检验完以后；OUT_DIR/CRITERIA.json、CRITERIA.npz）：改动 1 的四条判据，界线在 UNIT_JSON 的 criteria，算法：
    1-1 大团上认得出失败   large_test_data 里每个分叉的第 1 步（data.fork_first_rows）。把握 = 三个种子的 failure 出口过 sigmoid 以后的平均。
                          点形三对的分叉里把握超过 says_failure_above 的占几成；线形和搬运的分叉里真没事的（标准答案是“没失败”），
                          把握超过 safe_above 的占几成（不多于 safe_share_max 算过；把握的平均和最大值照报，不作判据）。
    1-2 把握和实际对得上   check_data 的测试样本：把握的平均 ÷ 标准答案里失败的比例。
    1-3 位移不变坏        大团检验起点上搬运的分叉的第 1 步（一步以后团还在、三个种子都答得出团的）：模型说的位移（三个种子平均）和真实位移的
                          夹角余弦、长度之比，各取中位数；check_data 的测试样本上一步的位置误差：每个种子的新模型和同一个种子的默认模型各自把
                          答案和真实的团配对（check.compare），只在两个模型都配上了的真实的团上比，各取中心相距的中位数，三个种子平均，新 − 默认。
    1-4 形状不变坏        读 OUT_DIR/COMPARE_HOLDS_with_default.json（compare_holds 写的）里验证保持段的整段误差之差、五档答对率之差。
    范围 = 把运行整条有放回地重抽 bootstraps 次的中间 95 %（check.resample，随机数种子 0）。all_passed：四条是不是都过；
    passed_without_1_1：后三条是不是都过（“改动清单（第五轮）”里没过闸的那一路，模型换不换看这三条，1-1 只报告）。
    另报三样，都不作闸（2026-12-21 起，“改动清单（第五轮）”改动 1）：
    remembered “记住了没有”两行   OUT_DIR/WATCH.npz 列的样本（训练里用过的大团起点），把握 = 三个种子的平均，按档（criteria.remembered_tiers：
                          起点的编号在哪一段）分开：点形三对的步里把握超过 says_failure_above 的几个；真没事的线形和搬运的步里把握超过
                          safe_above 的几个。1-1 没过时用它分出是没记住（这里也认不出）还是没推广（这里认得出、没见过的起点上认不出）。
    remembered_by_epoch   三个种子的模型 B 都有训练时记的 WATCH.npz 时：同样两行随遍数怎么变（第 0 遍 = 训练之前）。
    和上一版比            UNIT_JSON 有 reference_dirs 时（上一版的三份组合模型）：1-3 的位置误差另算新 − 上一版（算法同新 − 默认）；
                          OUT_DIR 里有 COMPARE_HOLDS_with_reference.json 时 1-4 另报新 − 上一版。
    CRITERIA.npz：大团检验起点每个分叉第 1 步的把握（每个种子的、平均的）、标准答案、候选号、真实的和模型说的位移，画图用；
    remembered_ 开头的几项是 WATCH.npz 列的样本上同样几个数（fork 分叉的编号、step 分叉里的第几步、action 这一步是哪个候选、tier 哪一档）。

relabelled（2026-12-22，“改动清单（第六轮）：小的掉块不算出事，控制器多看一个动作”改动 1、2 开头的两件事；README 第 54 节；不训练，只读文件）：
    模型 B 的配置（UNIT_JSON 的 model）的 failure 里加了分裂的容差 split_max 以后，
    1. 标签改了多少（TRAIN_DATA）：全部样本和训练、验证、测试三份里各有多少条，失败的从多少条变成多少条，改判的（原来失败、现在没失败）
       多少条，其中大团上的（criteria.large_um 以上）多少条；原来只因为分裂而失败的多少条，其中变成的团没存全、一律不改判的多少条。
    2. 上一版模型（PREVIOUS_DIR，它的 CRITERIA.npz 里存着每条样本的把握）在新标签下的判据 1-1、1-2：把握不变，只换标准答案。
       1-1 后半句的“真没事的”、1-2 的“实际失败的比例”照新标签重数，算法同 criteria；原来的数并排列出。只报告，不作闸。
    写 OUT_JSON。
"""

import copy
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

from ..datagen.samples import EXTRAS
from . import check, data
from .compare_holds import nest
from .net import answered
from .shape_net import HERE, load_model


def write(path, content):
    """把一个 dict 写成 JSON 文件。"""
    Path(path).write_text(json.dumps(content, indent=1, ensure_ascii=False) + "\n")


def counted(raw, rows, settings, large_um):
    """一批样本里失败的步：这几条样本有多少条，其中失败的多少条，失败的分两类：event 出事的（分裂、丢泡、散开）、far_only 只是挪得远的
    （没出事，团还在而团心挪动超过 failure.flung_um）；far 是挪得远的全部（含同时出事的）；后面三个 _share 是它们各占几成。large 是
    其中大团上的（这一步开始时主要的团的等效直径不小于 large_um）同样几个数。raw：样本文件的内容；settings：配置的 failure。"""
    failed, event, far = (values[rows] for values in data.failure_labels(raw, settings))
    large = raw["before_extra"][rows, 0, EXTRAS.index("eq_diam_um")] >= large_um

    def numbers(keep):
        made = dict(samples=int(keep.sum()), failed=int((failed & keep).sum()), event=int((event & keep).sum()),
                    far_only=int((far & ~event & keep).sum()), far=int((far & keep).sum()))
        return dict(made, **{f"{name}_share": made[name] / made["samples"] if made["samples"] else None for name in ("failed", "event", "far_only")})

    return dict(numbers(np.ones(len(rows), bool)), large=numbers(large))


def safe_steps_on_large_starts(raw, settings, c):
    """大团起点上线形和搬运的分叉（候选 c.safe_families）的步，按起点列：每个起点一项 —— start 起点的种子、diameter_um 分叉第 1 步开始时
    团的等效直径、steps 几步（每一步取对着最大的团的那条样本，clump = 0）、failed、event、far_only 同 counted。只列 diameter_um 不小于
    c.large_um 的起点。"""
    failed, event, far = data.failure_labels(raw, settings)
    rows = np.flatnonzero((raw["fork_state"] >= 0) & (raw["clump"] == 0) & np.isin(raw["fork_candidate"], c["safe_families"]))
    start = raw["seed"][rows] % data.FORK_STRIDE
    made = []
    for one in np.unique(start):
        mine = rows[start == one]
        diameter = float(raw["before_extra"][mine[raw["step"][mine].argmin()], 0, EXTRAS.index("eq_diam_um")])
        if diameter >= c["large_um"]:
            made.append(dict(start=int(one), diameter_um=diameter, steps=int(len(mine)), failed=int(failed[mine].sum()), event=int(event[mine].sum()),
                             far_only=int((far & ~event)[mine].sum())))
    return made


def watch_rows(raw, train_rows, c, two_step):
    """“记住了没有”要看的样本（见本文件开头）：训练那一份里、起点的编号落在 c.remembered_tiers 某一档里的分叉，每个分叉的第 1 步
    （对着最大的团的那条样本，clump = 0）；“先压一步、再开点形”的分叉（候选号从 two_step.first_number 起的“线形的种数 × 点形的种数”个；
    再往后的号是别的分叉，比如闭环任务的运行，2026-12-25 起）的第 2 步也算。
    这一步是哪个候选（action）：一般的分叉就是它的候选号；“先压一步、再开点形”的分叉第 1 步是 two_step.lines 里的线形声阱、第 2 步是
    two_step.points 里的点形声阱（候选号 = first_number + 点形的种数 × 第几种线形 + 第几种点形，同 planner/fork_states.py）。
    只留 action 是点形三对（c.point_three_pairs）或者线形和搬运（c.safe_families）的。返回 dict（都按样本排）：rows 样本序号、fork 分叉的编号、
    step 分叉里的第几步（0、1）、action、tier 第几档（c.remembered_tiers 里的次序）、failed 标准答案、point 是不是点形三对、
    safe 是不是真没事的线形和搬运；另有 tiers（各档的名字）和两条界线 says_failure_above、safe_above。
    raw：样本文件的内容；train_rows：训练那一份的样本序号；two_step：“先压一步、再开点形”的分叉的编号规则（没有这种分叉时照样给）。"""
    mine = train_rows[(raw["fork_state"][train_rows] >= 0) & (raw["clump"][train_rows] == 0)]
    start = raw["seed"][mine] % data.FORK_STRIDE
    tiers = list(c["remembered_tiers"])
    tier = np.full(len(mine), -1)
    for k, name in enumerate(tiers):
        low, high = c["remembered_tiers"][name]
        tier[(start >= low) & (start < high)] = k
    mine, tier = mine[tier >= 0], tier[tier >= 0]
    first_step = {}                                               # 分叉的编号 → 它第 1 步的步号
    for fork, step in zip(raw["seed"][mine], raw["step"][mine]):
        first_step[int(fork)] = min(int(step), first_step.get(int(fork), int(step)))
    step = raw["step"][mine] - np.array([first_step[int(fork)] for fork in raw["seed"][mine]])
    candidate = raw["fork_candidate"][mine]
    lines, points = np.array(two_step["lines"]), np.array(two_step["points"])
    paired = (candidate >= two_step["first_number"]) & (candidate < two_step["first_number"] + len(lines) * len(points))   # 再往后的号是别的分叉
    behind = np.where(paired, candidate - two_step["first_number"], 0)
    action = np.where(paired, np.where(step == 0, lines[behind // len(points)], points[behind % len(points)]), candidate)
    failed = data.failure_labels(raw, c["failure_settings"])[0][mine]
    point, family = np.isin(action, c["point_three_pairs"]), np.isin(action, c["safe_families"])
    keep = ((step == 0) | (paired & (step == 1))) & (point | family)
    return dict(rows=mine[keep], fork=raw["seed"][mine][keep], step=step[keep], action=action[keep], tier=tier[keep], failed=failed[keep],
                point=point[keep], safe=(family & ~failed)[keep], tiers=np.array(tiers),
                says_failure_above=np.array(c["says_failure_above"]), safe_above=np.array(c["safe_above"]))


def remembered(confidence, watch):
    """“记住了没有”两行（见本文件开头）。confidence：WATCH.npz 列的各条样本的失败把握（三个种子的平均）；watch：WATCH.npz 的内容。
    返回 {档的名字: {point_three_pairs: 点形三对的步 —— steps 几条（first_steps 分叉的第 1 步、second_steps 先压一步以后的第 2 步各几条）、
    truly_failed 真失败的、says_failure 把握过界线的（另按第 1、2 步分开）、confidence_mean 把握的平均；line_and_transport: 线形和搬运的步里
    真没事的 —— truly_fine 几条、confidence_above 把握过界线的、confidence_mean}}。某一档没有样本时那几个平均是 None。"""
    said, wary = confidence > float(watch["says_failure_above"]), confidence > float(watch["safe_above"])
    mean = lambda keep: float(confidence[keep].mean()) if keep.any() else None
    made = {}
    for k, name in enumerate(watch["tiers"].tolist()):
        here = watch["tier"] == k
        point, safe = here & watch["point"], here & watch["safe"]
        first, second = point & (watch["step"] == 0), point & (watch["step"] == 1)
        made[name] = dict(
            point_three_pairs=dict(steps=int(point.sum()), first_steps=int(first.sum()), second_steps=int(second.sum()),
                                   truly_failed=int((point & watch["failed"]).sum()), says_failure=int((point & said).sum()),
                                   says_failure_first_steps=int((first & said).sum()), says_failure_second_steps=int((second & said).sum()),
                                   says_failure_and_truly_failed=int((point & said & watch["failed"]).sum()), above=float(watch["says_failure_above"]),
                                   confidence_mean=mean(point)),
            line_and_transport=dict(truly_fine=int(safe.sum()), confidence_above=int((safe & wary).sum()), above=float(watch["safe_above"]),
                                    confidence_mean=mean(safe)))
    return made


def prepare(unit_json, train_data, out_dir, previous_dir=None, only=None):
    """训练之前：写每个种子的配置、补算漩涡数、数一数失败的步、列出“记住了没有”要看的样本（见本文件开头）。"""
    unit, out_dir = json.loads(Path(unit_json).read_text()), Path(out_dir)
    (out_dir / "configs").mkdir(parents=True, exist_ok=True)
    model = json.loads(Path(unit["model"]).read_text())
    for k in unit["seeds"]:
        one = copy.deepcopy(model)
        one["training"].update(seed=k, threads=unit["threads"], watch=str(out_dir / "WATCH.npz"))
        if previous_dir:                                          # 接着训：定长、留最后一遍，大团样本在“失败”这一项里加权
            again = unit["continue"]
            one["training"].update(epochs=again["epochs"], learning_rate=one["training"]["learning_rate"] * again["learning_rate_factor"],
                                   warmup_epochs=again["warmup_epochs"], start_from=f"{previous_dir}/seed{k}/base", keep=again["keep"])
            one["failure"]["size_weight"] = again["failure_size_weight"]
            if only:
                one["training"]["only"] = only.split(",")
        write(out_dir / "configs" / f"model_seed{k}.json", one)
        for part in ("shape_net", "level_head"):
            one = json.loads(Path(unit[part]).read_text())
            one["training"]["seed"] = k
            write(out_dir / "configs" / f"{part}_seed{k}.json", one)
    torch.set_num_threads(unit["threads"])
    large_um = unit["criteria"]["large_um"]
    record = dict(unit_json=str(unit_json), previous_dir=previous_dir, only=only, failure=model["failure"], large_um=large_um)
    for name, folder in (("train_data", train_data), ("check_data", unit["check_data"]), ("large_test_data", unit["large_test_data"])):
        loaded = data.load(folder, model)                         # 第一次读时把漩涡数补算进声场文件
        raw = loaded["data"]
        forked = raw["fork_state"] >= 0 if "fork_state" in raw else np.zeros(len(raw["seed"]), bool)
        parts = {part: counted(raw, rows, model["failure"], large_um) for part, rows in loaded["rows"].items()}
        train = loaded["rows"]["train"]
        parts["train_from_runs"] = counted(raw, train[~forked[train]], model["failure"], large_um)
        parts["train_from_forks"] = counted(raw, train[forked[train]], model["failure"], large_um)
        linked = (loaded["next"].numpy() >= 0)[train]
        record[name] = dict(data_dir=str(folder), runs={part: int(len(np.unique(raw["seed"][rows]))) for part, rows in loaded["rows"].items()},
                            train_samples_linked_to_a_next_step=int(linked.sum()), **parts)
        if forked.any():
            record[name]["safe_steps_on_large_starts"] = safe_steps_on_large_starts(raw, model["failure"], unit["criteria"])
        print(name, json.dumps({part: (one["samples"], one["failed"], one["event"], one["far_only"], one["large"]["samples"], one["large"]["failed"])
                                for part, one in parts.items()}), flush=True)
        if name == "train_data":                                  # “记住了没有”要看的样本
            watch = watch_rows(raw, train, dict(unit["criteria"], failure_settings=model["failure"]),
                               json.loads(Path(unit["two_step_forks"]).read_text())["two_step"])
            np.savez_compressed(out_dir / "WATCH.npz", **watch)
            record["watched_samples"] = {tier: dict(point_three_pairs=one["point_three_pairs"]["steps"], truly_failed=one["point_three_pairs"]["truly_failed"],
                                                     truly_fine_line_and_transport=one["line_and_transport"]["truly_fine"])
                                         for tier, one in remembered(np.zeros(len(watch["rows"])), watch).items()}
            print("watched", json.dumps(record["watched_samples"]), flush=True)
    write(out_dir / "COUNTS.json", record)


def reuse(unit_json, out_dir, previous_dir, seed):
    """只训了失败出口的那一版的一个种子：核对别的出口逐位不变，再沿用上一版的形状小网络和档次头（见本文件开头）。"""
    unit, out_dir, previous_dir = json.loads(Path(unit_json).read_text()), Path(out_dir), Path(previous_dir)
    new, old = out_dir / f"seed{seed}" / "base", previous_dir / f"seed{seed}" / "base"
    only = json.loads((out_dir / "configs" / f"model_seed{seed}.json").read_text())["training"]["only"]
    states = [torch.load(folder / "model.pt", weights_only=True)["state"] for folder in (new, old)]
    changed = sorted(name for name in states[0] if not torch.equal(states[0][name], states[1][name]))
    record = dict(new=str(new), old=str(old), only=only, parameters=len(states[0]), parameters_changed=changed, outputs={})
    same = all(name.split(".")[0] in only for name in changed)
    models = [load_model(folder)[0] for folder in (new, old)]
    cfg = json.loads((out_dir / "configs" / f"model_seed{seed}.json").read_text())
    torch.set_num_threads(unit["threads"])                        # 两个模型用同样的线程数算：线程数不同，浮点数相加的次序不同，末位会差
    raw = dict(np.load(Path(unit["large_test_data"]) / "dataset_main_clump.npz"))
    for name, folder, rows in (("check_data_test", unit["check_data"], None), ("large_test_data_first_steps", unit["large_test_data"], data.fork_first_rows(raw))):
        loaded = data.load(folder, cfg)
        batch = data.take(loaded["x"], torch.as_tensor(loaded["rows"]["test"] if rows is None else rows))
        with torch.no_grad():
            answers = [model(batch) for model in models]
        record["outputs"][name] = dict(samples=int(len(batch["tone"])), same={key: bool(torch.equal(answers[0][key], answers[1][key])) for key in answers[0]})
        same = same and all(equal for key, equal in record["outputs"][name]["same"].items() if key not in only)
    record["other_outlets_unchanged"] = bool(same)
    write(out_dir / f"seed{seed}" / "SAME_OTHER_OUTLETS.json", record)
    print(json.dumps(record, ensure_ascii=False))
    if not same:
        raise SystemExit(f"seed {seed}：除 {only} 以外还有别的参数或输出变了，见 SAME_OTHER_OUTLETS.json")
    for part, names in (("shape_net", ("shape_net.pt", "TRAINING.json")), ("combined", ("shape_net.pt", "level_head.pt", "TRAINING.json"))):
        folder = out_dir / f"seed{seed}" / part
        folder.mkdir()
        for name in names:
            shutil.copyfile(previous_dir / f"seed{seed}" / part / name, folder / name)
        write(folder / "BASE.json", dict(base_dir=str(new.resolve().relative_to(HERE))))   # 同 shape_net.py 写的：从本工程根目录写起


def main_answers(model_dir, data_dir, rows):
    """一个模型（文件夹；组合模型或者单独的模型 B）对 data_dir 里 rows 这几条样本各答一步。返回 dict：
    move_um    模型说的主要的团的位移（样本 × 2：沿、横，微米；算答案的格子里面积最大的那个 − 这一步开始时主要的团）
    answered   答不答得出团（样本，真假；net.answered）
    failure    “这一步会不会失败”的把握（样本，0–1）；模型没有这个出口时是 None
    cfg、loaded、batch、out、present、sure   模型存的配置、照它读的样本、这一批输入、模型的输出、哪些格子算答案和各格子的把握"""
    model, cfg, _ = load_model(Path(model_dir))
    torch.set_num_threads(cfg["training"]["threads"])
    loaded = data.load(data_dir, cfg)
    batch = data.take(loaded["x"], torch.as_tensor(rows))
    with torch.no_grad():
        out = model(batch)
    present, sure = answered(out)
    best = out["inside"][..., 2].masked_fill(~present, -torch.inf).argmax(dim=1)
    said = out["inside"][torch.arange(len(rows)), best]
    return dict(move_um=(said[:, :2] - batch["before_inside"][:, 0, :2]).numpy(), answered=present.any(1).numpy(),
                failure=out["failure"].sigmoid().numpy() if "failure" in out else None,
                cfg=cfg, loaded=loaded, batch=batch, out=out, present=present, sure=sure)


def paired_apart(new, old):
    """同一批样本上两个模型各自配对以后，两个模型都配上了的真实的团：返回（第几条样本, 新模型的中心相距, 旧模型的中心相距）（微米）。
    new、old：main_answers 的结果。"""
    made = []
    for one in (new, old):
        batch = one["batch"]
        result = check.compare(one["cfg"], one["out"]["inside"], one["present"], batch["after_inside"], batch["after_mask"], one["sure"])
        code = result["sample"] * batch["after_mask"].shape[1] + result["truth"]
        made.append(dict(zip(code.tolist(), result["apart_um"].tolist())))
    shared = np.array(sorted(set(made[0]) & set(made[1])))
    return shared // new["batch"]["after_mask"].shape[1], np.array([made[0][c] for c in shared]), np.array([made[1][c] for c in shared])


def criteria(unit_json, out_dir):
    """改动 1 的四条判据（见本文件开头）：写 OUT_DIR/CRITERIA.json、CRITERIA.npz。"""
    unit, out_dir = json.loads(Path(unit_json).read_text()), Path(out_dir)
    c = unit["criteria"]
    new_dirs = [str(out_dir / f"seed{k}" / "combined") for k in unit["seeds"]]
    rng = np.random.default_rng(0)

    # 大团检验起点：每个分叉的第 1 步
    raw = dict(np.load(Path(unit["large_test_data"]) / "dataset_main_clump.npz"))
    rows = data.fork_first_rows(raw)
    each = [main_answers(folder, unit["large_test_data"], rows) for folder in new_dirs]
    failed, event, far = (values[rows] for values in data.failure_labels(raw, each[0]["cfg"]["failure"]))
    still_there = data.step_flags(raw, each[0]["cfg"]["failure"]["unseen_max"])["still_there"][rows]
    candidate = raw["fork_candidate"][rows]
    confidence = np.stack([one["failure"] for one in each])
    mean = confidence.mean(0)
    point, safe = np.isin(candidate, c["point_three_pairs"]), np.isin(candidate, c["safe_families"]) & ~failed
    said, wary = mean > c["says_failure_above"], mean > c["safe_above"]
    first = dict(
        forks=int(len(rows)),
        point_three_pairs=dict(forks=int(point.sum()), truly_failed=int((point & failed).sum()), truly_moved_far=int((point & far).sum()),
                               says_failure=int((point & said).sum()), share=float(said[point].mean()), needed=c["found_share_min"],
                               confidence_least=float(mean[point].min()), passed=bool(said[point].mean() >= c["found_share_min"])),
        line_and_transport=dict(forks=int(np.isin(candidate, c["safe_families"]).sum()), truly_fine=int(safe.sum()),
                                above=c["safe_above"], confidence_above=int((safe & wary).sum()), share=float(wary[safe].mean()),
                                allowed=c["safe_share_max"], mean_confidence=float(mean[safe].mean()), largest_confidence=float(mean[safe].max()),
                                passed=bool(wary[safe].mean() <= c["safe_share_max"])))
    first["passed"] = first["point_three_pairs"]["passed"] and first["line_and_transport"]["passed"]
    true_move = raw["after"][rows, 0, :2] - raw["before"][rows, 0, :2]
    said_move = np.mean([one["move_um"] for one in each], axis=0)
    moved = np.isin(candidate, c["transport"]) & still_there & np.logical_and.reduce([one["answered"] for one in each])
    true_um, said_um = np.hypot(*true_move.T), np.hypot(*said_move.T)
    cosine = float(np.median(((said_move * true_move).sum(1) / (said_um * true_um))[moved]))
    ratio = float(np.median((said_um / true_um)[moved]))
    transport = dict(forks=int(moved.sum()), cosine_median=cosine, length_ratio_median=ratio, cosine_needed=c["cosine_min"], length_ratio_allowed=c["length_ratio"],
                     passed=bool(cosine >= c["cosine_min"] and c["length_ratio"][0] <= ratio <= c["length_ratio"][1]))

    # 测试运行：把握和实际对不对得上、一步的位置误差
    rows_of = lambda loaded: loaded["rows"]["test"]
    sample_rows = rows_of(data.load(unit["check_data"], each[0]["cfg"]))
    new = [main_answers(folder, unit["check_data"], sample_rows) for folder in new_dirs]
    loaded = new[0]["loaded"]
    seed = loaded["data"]["seed"][sample_rows]
    check_failed = loaded["x"]["failure_true"].numpy()[sample_rows] > 0
    check_confidence = np.mean([one["failure"] for one in new], axis=0)
    others = dict(default=("position_error_um", unit["default_dirs"]))            # 和谁比：名字 →（结果里叫什么, 三份模型）
    if unit.get("reference_dirs"):
        others["reference"] = ("position_error_vs_reference_um", unit["reference_dirs"])
    paired = {name: [paired_apart(a, main_answers(folder, unit["check_data"], sample_rows)) for a, folder in zip(new, folders)]
              for name, (_, folders) in others.items()}

    def statistic(times):
        out = {"calibration.said_share": np.average(check_confidence, weights=times), "calibration.true_share": np.average(check_failed, weights=times)}
        out["calibration.ratio"] = out["calibration.said_share"] / out["calibration.true_share"]
        for name, (key, _) in others.items():
            sides = []
            for sample, apart_new, apart_old in paired[name]:
                pairs = np.repeat(np.arange(len(sample)), times[sample])
                sides.append((np.median(apart_new[pairs]), np.median(apart_old[pairs])))
            out[f"{key}.new"], out[f"{key}.{name}"] = np.mean(sides, axis=0)
            out[f"{key}.new_minus_{name}"] = out[f"{key}.new"] - out[f"{key}.{name}"]
        return out

    made = nest(check.resample(statistic, seed, rng, c["bootstraps"]))
    low, high = c["calibration_ratio"]
    calibration = dict(samples=int(len(sample_rows)), runs=int(len(np.unique(seed))), **made["calibration"], allowed=c["calibration_ratio"],
                       said_share_by_seed=[float(one["failure"].mean()) for one in new],
                       passed=bool(low <= made["calibration"]["ratio"]["value"] <= high))
    position = dict(samples=int(len(sample_rows)), runs=int(len(np.unique(seed))), pairs_by_seed=[int(len(sample)) for sample, _, _ in paired["default"]],
                    **made["position_error_um"], passed=bool(made["position_error_um"]["new_minus_default"]["low"] <= 0))
    if "reference" in others:                                     # 和上一版比，只报告
        position["versus_reference"] = dict(reference_dirs=unit["reference_dirs"], **made["position_error_vs_reference_um"])

    # 形状：compare_holds 已经算好的验证保持段
    holds = json.loads((out_dir / "COMPARE_HOLDS_with_default.json").read_text())["validation"]
    shape = dict(holds_used=holds["holds_used"], runs=holds["runs"], error_ln=holds["error_ln"], level_accuracy=holds["level_accuracy"],
                 passed=bool(holds["error_ln"]["new_minus_old"]["low"] <= 0 and holds["level_accuracy"]["new_minus_old"]["high"] >= 0))
    if (out_dir / "COMPARE_HOLDS_with_reference.json").is_file():   # 和上一版比，只报告
        holds = json.loads((out_dir / "COMPARE_HOLDS_with_reference.json").read_text())["validation"]
        shape["versus_reference"] = dict(holds_used=holds["holds_used"], error_ln=holds["error_ln"], level_accuracy=holds["level_accuracy"])

    # “记住了没有”：训练里用过的大团起点（只报告）
    watch = dict(np.load(out_dir / "WATCH.npz"))
    train_data = json.loads((out_dir / "COUNTS.json").read_text())["train_data"]["data_dir"]
    kept = np.stack([main_answers(folder, train_data, watch["rows"])["failure"] for folder in new_dirs])
    by_epoch = None
    logs = [out_dir / f"seed{k}" / "base" / "WATCH.npz" for k in unit["seeds"]]
    if all(path.is_file() for path in logs):                      # 训练时每一遍记下的把握：三个种子平均以后同样数一遍
        along = np.mean([np.load(path)["confidence"] for path in logs], axis=0)
        by_epoch = [dict(epoch=epoch, **remembered(confidence, watch)) for epoch, confidence in enumerate(along)]

    record = {"unit_json": str(unit_json), "new_dirs": new_dirs, "default_dirs": unit["default_dirs"], "criteria": c,
              "1-1": first, "1-2": calibration, "1-3": dict(transport_first_step=transport, position_error_um=position,
                                                            passed=bool(transport["passed"] and position["passed"])), "1-4": shape}
    record["all_passed"] = bool(all(record[name]["passed"] for name in ("1-1", "1-2", "1-3", "1-4")))
    record["passed_without_1_1"] = bool(all(record[name]["passed"] for name in ("1-2", "1-3", "1-4")))   # 没过闸的那一路看的是这三条（第 53 节）
    record.update(remembered=remembered(kept.mean(0), watch), remembered_by_epoch=by_epoch, train_data=train_data)
    write(out_dir / "CRITERIA.json", record)
    np.savez_compressed(out_dir / "CRITERIA.npz", fork=raw["seed"][rows], candidate=candidate, confidence=confidence, failed=failed, event=event, far=far,
                        still_there=still_there, true_move_um=true_move, said_move_um=said_move, check_confidence=check_confidence, check_failed=check_failed,
                        check_seed=seed, remembered_confidence=kept,
                        **{f"remembered_{name}": watch[name] for name in ("fork", "step", "action", "tier", "failed", "point", "safe", "tiers")})
    print(json.dumps({name: record[name] for name in ("1-1", "1-2", "1-3", "1-4", "all_passed", "passed_without_1_1", "remembered")}, indent=1, ensure_ascii=False))


def relabelled(unit_json, train_data, previous_dir, out_json):
    """分裂加了容差以后标签改了多少、上一版模型在新标签下的判据 1-1、1-2（见本文件开头）：写 OUT_JSON。"""
    unit, previous_dir = json.loads(Path(unit_json).read_text()), Path(previous_dir)
    model, c = json.loads(Path(unit["model"]).read_text()), unit["criteria"]
    new = model["failure"]
    old = {name: value for name, value in new.items() if name != "split_max"}

    raw = dict(np.load(Path(train_data) / model["data"]["file"]))
    before, after = data.failure_labels(raw, old), data.failure_labels(raw, new)
    flags = data.step_flags(raw, old["unseen_max"])
    only_split = flags["split"] & ~flags["bubbles"] & ~flags["scattered"] & ~before[2]
    large = raw["before_extra"][:, 0, EXTRAS.index("eq_diam_um")] >= c["large_um"]
    turned = before[0] & ~after[0]

    def numbers(rows):
        keep = np.zeros(len(turned), bool)
        keep[rows] = True
        return dict(samples=int(keep.sum()), failed_before=int((before[0] & keep).sum()), failed_now=int((after[0] & keep).sum()),
                    relabelled=int((turned & keep).sum()), relabelled_on_large=int((turned & large & keep).sum()),
                    failed_only_by_split_before=int((only_split & keep).sum()),
                    of_which_not_stored_whole=int((only_split & (raw["descendants_dropped"] > 0) & keep).sum()))

    counts = dict(all=numbers(np.arange(len(turned))), **{part: numbers(rows) for part, rows in data.parts(raw, model["data"]).items()})

    # 上一版模型：把握不变，只换标准答案
    kept = np.load(previous_dir / "CRITERIA.npz")
    raw = dict(np.load(Path(unit["large_test_data"]) / "dataset_main_clump.npz"))
    rows = data.fork_first_rows(raw)
    mean, candidate = kept["confidence"].mean(0), kept["candidate"]
    point, family = np.isin(candidate, c["point_three_pairs"]), np.isin(candidate, c["safe_families"])
    said, wary = mean > c["says_failure_above"], mean > c["safe_above"]
    first = dict(same_forks_as_the_record=bool(np.array_equal(kept["fork"], raw["seed"][rows])),
                 point_three_pairs=dict(forks=int(point.sum()), says_failure=int((point & said).sum()), share=float(said[point].mean()),
                                        needed=c["found_share_min"], passed=bool(said[point].mean() >= c["found_share_min"])))
    for name, failed in (("line_and_transport_before", data.failure_labels(raw, old)[0][rows]), ("line_and_transport", data.failure_labels(raw, new)[0][rows])):
        safe = family & ~failed
        first[name] = dict(forks=int(family.sum()), truly_fine=int(safe.sum()), above=c["safe_above"], confidence_above=int((safe & wary).sum()),
                           share=float(wary[safe].mean()), allowed=c["safe_share_max"], mean_confidence=float(mean[safe].mean()),
                           largest_confidence=float(mean[safe].max()), passed=bool(wary[safe].mean() <= c["safe_share_max"]))
    first["passed"] = first["point_three_pairs"]["passed"] and first["line_and_transport"]["passed"]

    raw = dict(np.load(Path(unit["check_data"]) / "dataset_main_clump.npz"))
    rows = data.parts(raw, model["data"])["test"]
    was, now = data.failure_labels(raw, old)[0][rows], data.failure_labels(raw, new)[0][rows]

    def statistic(times):
        out = {"said_share": np.average(kept["check_confidence"], weights=times), "true_share": np.average(now, weights=times),
               "true_share_before": np.average(was, weights=times)}
        return dict(out, ratio=out["said_share"] / out["true_share"], ratio_before=out["said_share"] / out["true_share_before"])

    made = check.resample(statistic, kept["check_seed"], np.random.default_rng(0), c["bootstraps"])
    low, high = c["calibration_ratio"]
    calibration = dict(samples=int(len(rows)), same_samples_as_the_record=bool(np.array_equal(kept["check_failed"], was)), relabelled=int((was & ~now).sum()),
                       **made, allowed=c["calibration_ratio"], passed=bool(low <= made["ratio"]["value"] <= high))
    record = {"unit_json": str(unit_json), "train_data": str(train_data), "previous_dir": str(previous_dir), "failure": new, "large_um": c["large_um"],
              "labels": counts, "previous_model_with_new_labels": {"1-1": first, "1-2": calibration}}
    write(out_json, record)
    print(json.dumps(record, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    dict(prepare=prepare, reuse=reuse, criteria=criteria, relabelled=relabelled)[sys.argv[1]](*sys.argv[2:])
