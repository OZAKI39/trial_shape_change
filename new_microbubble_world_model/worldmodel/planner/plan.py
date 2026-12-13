"""规划程序第一次测试的第一步：挑案例，给每个案例挑旋钮。

用法（在本工程根目录，用带 PyTorch 的环境；PYTHONPATH 里要有本工程和仿真器工程根目录，见 README）：
    python -m worldmodel.planner.plan PLANNER_JSON SITE_JSON MODEL_DIR DATA_DIR OUT_DIR
OUT_DIR 必须是新文件夹。写出 OUT_DIR/PLANS.npz 和 OUT_DIR/PLANS.json。

案例（configs/planner.json 的 test）：测试运行里只是挪动、并且至少有一个团真实挪了一段的样本（照"4 个团"的样本 dataset.npz 挑，
哪一种模型挑出来的都是同一批）。此刻 = 这条样本的"之前"，目标 = 这条样本真实的"之后"。
    答 4 个团的模型：目标是 4 个团一步以后变成的全部的团。
    "主要的团 + 近邻"的模型：每个案例取要挪得最远的那个目标团，它由之变来的那个团当主要的团（main_clumps），
    案例换成"主要的团 + 近邻"样本里的那一条，目标只有主要的团该变成的团。
每个案例交出四组旋钮，第二步交给仿真器各算一步（随机数只管抽候选，和模型打的分无关，所以同一份设置下 random 和第一轮的
那批候选对哪一个模型都一样，算过的 replay、random 不用再算）：
    replay   这条样本原来的旋钮（重算一遍应该回到目标：检验"重算"这件事本身，也是能做到的最好结果）
    planner  规划程序挑的（交叉熵方法几轮里模型打分最好的一组）
    first    只看第一轮（照造样本的抽法抽的那一批）时模型打分最好的一组
    random   第一轮的第 0 组候选：随便抽的一组旋钮
PLANS.npz（第一维都是案例）：
    row, seed, step                          这个案例是 dataset.npz 的第几行、哪条运行、第几步
    clump, example                           只有"主要的团 + 近邻"的模型有：主要的团在这一步开始时面积第几大（从 0 数）、
                                             这个案例是 dataset_main_clump.npz 的第几行
    <组>_tone_Hz, _strength, _timing_rad, _amplitude_Pa_eq, _stem_peak_Pa     这一组旋钮
    <组>_score                               模型给这一组旋钮打的分（离目标多远，越小越近；带出口的模型是各种假设按把握加权的平均）
    <组>_answer, _sure                       模型认为照这一组旋钮一步以后的泡泡团（格子 × 8 个数）和每格的把握；
                                             带出口的模型前面多一维"假设"（哪几个近邻混进来了，见 search.answers）
    <组>_weight, _mix                        只有带出口的模型有：每一种假设有几成可能（假设）、每个近邻"泡会混进来"的把握（近邻）
    round_best                               每一轮候选里最好的分（案例 × 轮）
    planner_round                            planner 那一组出自第几轮
    replay_rank                              原来的旋钮按模型的打分，在第一轮那批候选里排第几（0 = 比它们都好）
    first_scores                             第一轮全部候选的分（案例 × 候选）
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from ..datagen import chip, helmet
from ..model import clumps, data
from ..model.net import ResponseModel
from . import search

HERE = Path(__file__).resolve().parents[2]
GROUPS = ("replay", "planner", "first", "random")


def needed_moves(raw, rows):
    """这几条样本里每个目标团要挪多远（样本 × 格子，微米；没有团的格子是 0）：目标团的位置 − 它由之变来的那个团的位置。"""
    parent = raw["after_from"][rows].argmax(axis=2)
    origin = np.take_along_axis(raw["before"][rows][:, :, :2], parent[:, :, None], axis=1)
    return np.hypot(*np.moveaxis(raw["after"][rows][:, :, :2] - origin, -1, 0)) * raw["after_mask"][rows]


def main_clumps(raw, rows):
    """这几条样本各自的"主要的团"：要挪得最远的那个目标团（它在"之后"的第几个格子），和它由之变来的那个团（"之前"的第几个）。"""
    slot = needed_moves(raw, rows).argmax(axis=1)
    return slot, raw["after_from"][rows, slot].argmax(axis=1)


def pick_cases(raw, rows, settings):
    """测试样本里挑案例：只是挪动、4 个团都还在、个数没变、至少一个团挪了 needed_move_um 以上；每条运行随机取最多 cases_per_run 条。"""
    quiet = ~(raw["split"] | raw["merge"] | raw["merge_with_other"] | raw["lost"].any(axis=1))[rows]
    same_count = raw["after_mask"][rows].sum(axis=1) == raw["before_mask"][rows].sum(axis=1)
    fit = rows[quiet & same_count & (needed_moves(raw, rows).max(axis=1) >= settings["needed_move_um"])]
    chosen = []
    for run in np.unique(raw["seed"][fit]):
        mine = fit[raw["seed"][fit] == run]
        rng = np.random.default_rng([settings["seed"], int(run)])
        chosen.extend(sorted(rng.choice(mine, size=min(settings["cases_per_run"], len(mine)), replace=False)))
    return np.array(chosen), int(len(fit))


def main(planner_json, site_json, model_dir, data_dir, out_dir):
    started = time.time()
    settings = json.loads(Path(planner_json).read_text())
    site = json.loads(Path(site_json).read_text())
    model_dir, data_dir, out_dir = Path(model_dir), Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True)
    saved = torch.load(model_dir / "model.pt", weights_only=True)
    model_cfg = saved["config"]
    torch.set_num_threads(settings["search"]["threads"])
    loaded = data.load(data_dir, model_cfg)
    x, raw, tones_Hz = loaded["x"], loaded["data"], loaded["tones_Hz"]
    model = ResponseModel(model_cfg, len(tones_Hz))
    model.load_state_dict(saved["state"])
    model.eval()
    generator_cfg = json.loads(next(iter(sorted(data_dir.glob("runs/run_*/RUN.json")))).read_text())["config"]
    stem = chip.walled_stem(chip.load_cavity(Path(site["simulator_root"]), generator_cfg["chip"]["apparatus"]))
    cap = search.Cap(generator_cfg, helmet.load_discs(HERE / generator_cfg["helmet"]["file"]), stem)

    main_clump, mix_in = bool(model_cfg["data"].get("main_clump")), bool(model_cfg.get("mix_in"))
    steps = dict(np.load(data_dir / "dataset.npz")) if main_clump else raw  # 案例照"4 个团"的样本挑
    cases, fitting = pick_cases(steps, np.unique(raw["row"][loaded["rows"]["test"]]) if main_clump else loaded["rows"]["test"], settings["test"])
    print(len(cases), "cases from", fitting, "fitting test samples in", len(np.unique(steps["seed"][cases])), "runs", flush=True)
    examples, more = cases, {}
    if main_clump:  # 每个案例换成"主要的团 + 近邻"样本里的那一条
        where = {(int(row), int(clump)): n for n, (row, clump) in enumerate(zip(raw["row"], raw["clump"]))}
        clump = main_clumps(steps, cases)[1]
        examples = np.array([where[int(row), int(k)] for row, k in zip(cases, clump)])
        more = dict(clump=clump, example=examples)
    rng = np.random.default_rng(settings["search"]["seed"])
    unpaired = settings["score"]["unpaired"]
    columns = {}

    def keep(group, tone_Hz, strength, timing_rad, amplitude, peak, score, inside, sure, weight, mix):
        """记下一组旋钮和模型对它的答案（inside：假设 × 格子 × 9；sure：假设 × 格子；weight：假设；mix：近邻）。"""
        numbers = clumps.to_numbers(torch.as_tensor(inside)).numpy()
        answer = dict(answer=numbers, sure=sure, weight=weight, mix=mix) if mix_in else dict(answer=numbers[0], sure=sure[0])
        for name, value in dict(tone_Hz=tone_Hz, strength=strength, timing_rad=timing_rad, amplitude_Pa_eq=amplitude, stem_peak_Pa=peak,
                                score=score, **answer).items():
            columns.setdefault(f"{group}_{name}", []).append(np.asarray(value))

    def answered(case, tone, strength, timing_rad):
        """模型对这个案例的一组旋钮的答案和打的分：（分, inside, sure, weight, mix），后四项去掉了"第几组候选"那一维。"""
        answer = search.answers(model, model_cfg, case, tones_Hz, tone, strength, timing_rad)
        return (search.believed_distance(model_cfg, unpaired, answer, case["after_inside"], case["after_mask"]).item(),
                answer["inside"][:, 0].numpy(), answer["sure"][:, 0].numpy(), answer["weight"][:, 0].numpy(), answer["mix"][0].numpy())

    for count, row in enumerate(examples, start=1):
        case = data.take(x, torch.as_tensor([row]))
        goal, goal_mask = case["after_inside"], case["after_mask"]
        found = search.search(model, model_cfg, case, goal, goal_mask, tones_Hz, cap, generator_cfg["knobs"]["on_probability"],
                              settings["search"], unpaired, rng)
        # 原来的旋钮：模型给它打几分，在第一轮那批候选里排第几
        score, *answer = answered(case, data.tone_index(raw["tone_Hz"][[row]], tones_Hz), raw["strength"][[row]], raw["timing_rad"][[row]])
        amplitude = np.load(data_dir / "runs" / f"run_{raw['seed'][row]:06d}" / "knobs.npz")["amplitude_Pa_eq"][raw["step"][row]]  # 这条运行当时交给仿真器的原数
        keep("replay", raw["tone_Hz"][row], raw["strength"][row], raw["timing_rad"][row], amplitude, raw["stem_peak_Pa"][row], score, *answer)
        first = found["first"]
        for group, one in (("planner", found["best"]), ("first", found["first_best"])):
            keep(group, tones_Hz[one["tone"]], one["strength"], one["timing_rad"], one["amplitude"], one["peak"], one["score"],
                 one["inside"], one["sure"], one["weight"], one["mix"])
        keep("random", tones_Hz[first["tone"][0]], first["strength"][0], first["timing_rad"][0], first["amplitude"][0], first["peak"][0],
             first["score"][0], *answered(case, first["tone"][:1], first["strength"][:1], first["timing_rad"][:1])[1:])
        for name, value in (("round_best", found["rounds"]), ("planner_round", found["best"]["round"]),
                            ("replay_rank", int((first["score"] < score).sum())), ("first_scores", first["score"])):
            columns.setdefault(name, []).append(np.asarray(value))
        if count % 10 == 0 or count == len(cases):
            print(f"{count}/{len(cases)} cases, {time.time() - started:.0f} s", flush=True)

    np.savez_compressed(out_dir / "PLANS.npz", row=cases, seed=steps["seed"][cases], step=steps["step"][cases], **more,
                        **{name: np.stack(values) for name, values in columns.items()})
    record = dict(data_dir=str(data_dir.resolve()), model_dir=str(model_dir), main_clump=main_clump, mix_in=mix_in, settings=settings,
                  groups=list(GROUPS), cases=int(len(cases)), runs=int(len(np.unique(steps["seed"][cases]))), fitting_test_samples=fitting,
                  seconds=time.time() - started)
    (out_dir / "PLANS.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    print({name: value for name, value in record.items() if name != "settings"})


if __name__ == "__main__":
    main(*sys.argv[1:6])
