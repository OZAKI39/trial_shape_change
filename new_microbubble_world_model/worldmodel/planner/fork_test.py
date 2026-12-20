"""分叉检验（“控制器的改动清单（第一轮）”改动 4）：同一个状态下换动作，模型排得对不对。

每个起点上仿真器分别试过几种声阱、各保持几步（datagen/generate.py 的 forks），这里让模型对同样的几种各往后推，再看模型挑的那一种在
仿真器里是不是真的好。现有的检验量的都是“换一个状态，模型答得准不准”；控制器要的是“同一个状态下换动作，模型排得对不对”。

用法（在本工程根目录，用带 PyTorch 的环境，见 README）：
    python -m worldmodel.planner.fork_test same  CONFIG_JSON STATES_JSON DATA_DIR OUT_JSON    判据 1：分叉的仿真靠不靠得住（见最后一段）
    python -m worldmodel.planner.fork_test score CONFIG_JSON STATES_JSON DATA_DIR OUT_DIR [MODEL_DIR ...]
                                                                                              模型打分、四种挑法、判据 2–4
    python -m worldmodel.planner.fork_test again CONFIG_JSON STATES_JSON DATA_DIR OUT_DIR OLD_DIR
                                                                                              模型的数不重算，取 OLD_DIR 里上一次 score 存的，
                                                                                              真实的数、挑法、判据照现在的规则重算（不用跑模型）
    python -m worldmodel.planner.fork_test one_step CONFIG_JSON STATES_JSON DATA_DIR OUT_JSON PATHS_NPZ [MODEL_DIR ...]
                                                                                              从真实状态出发只推一步的偏差（见最后一段）
    python -m worldmodel.planner.fork_test groups CONFIG_JSON OUT_JSON NAME=DIR[,DIR] [NAME=DIR[,DIR] ...]
                                                                                              外推检验：几个模型在两组大团上并排比（见最后一段）
CONFIG_JSON = configs/fork_test.json；STATES_JSON = planner/fork_states.py 写的清单；DATA_DIR = 分叉的那一批（generate forks 算的 runs/，
和 collect、retake 写的 dataset_main_clump.npz，带 fork_state、fork_candidate 两列）。MODEL_DIR：给了就用这几个模型（一个种子一个文件夹），
档次范围的阈值取它们上一层文件夹里的 CHECK_LEVELS_SCOPE.json；不给就用配置的 test.model_dirs、test.levels_json。
score 的最后可以再加 --larger：只算起点的直径（清单里的面积折算）不小于 test.diameter_edges_um 最后一个界线的起点（外推检验的 A 组；
存下来的各个数组只有这些起点，states 一项记它们在清单里是第几个）。
score 写 OUT_DIR/FORK_TEST.json（判据和各项只报告的数）、OUT_DIR/FORK_TEST.npz（每个起点 × 每个候选的数，画图用）、
OUT_DIR/FORK_PATHS.npz（每个分叉每一步以后的数，例子动画用：rows 各步的样本序号，没有真实样本的步是 −1；true_path 真实的 ln(长 ÷ 宽)
从分叉那一刻起变了多少；model_path 每个种子连推一次的；draw_path 每个种子抽样连推的各份，单精度；seeds 各模型档次头的随机数种子）。

每个分叉的保持段（fork_chains）：第一条样本 = 分叉那一步、主要的团是画面里最大的团（clump = 0）、声阱对着它的那条；往后怎么接用
    check_holds.followed（和第 44–47 节的整段检验同一个接法）。“原样”的候选不在这里用。
真实的数（truth；“以后的团”取主要的团变成的最大的那个）：
    一步里主要的团出没出事（step_flags；2026-12-19 起的定义，“改动清单（第二轮）”改动 1。之前“一步以后的面积不到之前的七成”也算，
    那是声阱把团压紧了，不是出事）：
        split        分裂：一步以后变成了不止一个团（样本的 split）
        bubbles      丢泡：团还在画面里，可是它的泡有 test.unseen_max 以上不在任何一个认出来的团里（unseen_fraction）；或者整个团
                     找不到了（lost），并且不是因为走出了画面
        scattered    散开：主要的团变成的几个团里，最大的那个的面积占不到这几个团加起来的一半（它一定同时算分裂，单列出来看）
    不算出事、单独记的：
        out          出画面：团完整地走到了画面的边上或外面 = 一步以后主要的团变成的最大的那个团贴着画面的边（after_extra 的 at_edge），
                     或者团找不到了、而它的泡有一半以上在画面外面或从尽头离了场（outside_fraction + left_fraction）。这是任务的边界，
                     这一段到此为止，不算成功，也不算出事；它后面的步不再看
        压紧         面积变小而泡没有少：不设界线，整段的面积之比 area_ratio（最后一步以后 ÷ 分叉那一刻）照常报告
    out_of_view  这一段里团出了画面（它之前没有出事）
    survived     撑到了最后一步：保持段接满 hold.steps 步，最后一步以后主要的团还在，中途没有出画面
    change_ln    整段 ln(长 ÷ 宽) 的变化（没撑到的是空值）；level = 它的档（clumps.elongation_level）
    move_first_um、move_all_um   第 1 步以后、最后一步以后主要的团挪了多少（沿、横，微米；那时团不在了的是空值）
    event、event_first   这一段里（到出画面的那一步为止）、第 1 步里出没出事（三种各自有没有：event_split、event_bubbles、event_scattered）
    failed       出了事，或者没撑到最后一步而又不是因为出了画面
模型的数（三个种子；连推、抽样、合抽都调用 check_holds 的 roll、sampled 和 check_levels 的 pool、scores）：
    每一步模型读的旋钮和近邻，是这个分叉里仿真器真实走过的那一步的（同第 44–47 节）。真实的保持段没接满 hold.steps 步的分叉
    （主要的团中途没了，或者声阱对着的团换了），后面的步没有真实的样本：用最后一条真实样本的近邻和旋钮补满（padded；上一步的旋钮也换成
    这一步的），这样模型对每个候选都有 hold.steps 步的预测，挑的时候不会因为“真实里没撑到”就看不到这个候选。
    said_ln      每个种子连推一次的整段变化（种子 × 起点 × 候选），model_change_ln = 三个种子的平均；有一个种子中途答不出团
                 （它认为团没了），这个候选就不参加挑（answered 为假）
    probabilities、in_range   三个种子合抽的五档概率、档次范围（阈值用 test.levels_json 里现成的，不重定）；counted = 每个种子答得出的份数
                 都不少于一半
    model_move_first_um   第 1 步答的位移（三个种子平均）
    risk_pieces、risk_gone   风险的两个分（三个种子平均）：第 1 步“各格的把握加起来 − 1”（主要的团会多出几个团），和“1 − 还在的把握”
目标和四种挑法（数在 configs/fork_test.json 的 test）：
    变长   全部起点，在 shape_candidates 里挑；成功 = 撑到最后一步，并且真实的整段变化 ≥ +LEVEL_EDGES[0]
    变圆   长的起点，在 shape_candidates 里挑；成功 = 撑到最后一步，并且真实的整段变化 ≤ −LEVEL_EDGES[0]
    搬运   全部起点、四个目标方向各算一次，在 move_candidates 里挑；不分成败，量第 1 步真实位移在目标方向上走了几微米
    模型挑   变长取模型说的整段变化最大的候选，变圆取最小的，搬运取模型说的第 1 步位移在目标方向上最大的
    手工规则 变长 hand_longer，变圆 hand_rounder，搬运用对准点偏向目标方向的那一个
    随便挑   这个起点上各候选的结果取平均（没撑到的算不成功）；事后最好 = 真实结果最好的那个候选（上限）
判据（FORK_TEST.json 的 criteria；范围 = 按起点整个有放回地重抽 test.bootstraps 次的中间 95 %，check.resample，随机数种子 0）：
    2 变形   成功率，模型挑 − 随便挑，变长、变圆各一个差：两个差的范围都整个在 0 以上
    3 搬运   模型挑的候选，第 1 步朝目标方向走的距离的平均：范围整个在 0 以上
    4 安全   failed 的比例，模型挑（变长、变圆合起来）− 随便挑：范围不整个在 0 以上（safety；只算出事的那一份另列在 safety_events）
    （判据 1“分叉的仿真靠得住”是另一项核对，不在这里算。）
只报告的（reported）：每种候选真实做到了什么（per_candidate）；模型挑 − 手工规则、事后最好 − 模型挑（在 goals、move 里）；
    unseen_fraction 各个分叉段的每一步里（团还在、没出画面）主要的团的泡不在任何一个团里的份额的分布；
    by_start_diameter 按起点的直径（2√(面积 ÷ π)，面积取这个起点各个分叉第一条样本里主要的团的，取中位数；界线 test.diameter_edges_um）分组：起点数、长的起点数，手工规则的两个候选真实的
            整段变化的中位数（变圆的只算长的起点），搬运的四个候选第 1 步朝各自的对准方向走的距离的中位数，模型说的 − 真实的整段变化的平均
            （test.line_three_pair_candidates 一起算；变圆的那个候选只算长的起点），变长、变圆各自模型挑对、手工规则挑对的起点数；
    ranking 同一个起点的变形候选，模型的排序和真实的排序相关（每个起点一个 Spearman，取平均），真实结果差 pair_gap_ln 以上的两个候选
            模型排对的比例；
    optimism 模型说的 − 真实的整段变化，挑中的候选和全部候选各一个平均；
    range_coverage 真实的档落在档次范围里的比例（标称 90 %），全部分叉段上、模型挑中的段上；
    cautious 保守的挑法：只在“档次范围整个落在目标那一边”的候选里挑，多少起点挑得出来、挑出来的成功率；
    move_prediction 搬运的候选上，模型答的第 1 步位移和真实位移的方向一致程度（夹角余弦）、长度之比；
    risk 两个风险分把出事的分叉排在前面的本事（0.5 = 瞎猜，1 = 全排对）。

判据 1（same）：头几个起点各有一个“原样”的分叉（动作表不改，只是从存档接着走 hold.steps 步），它应当和原来那条运行走出同样的结果。
    每个这样的起点比三样，写进 OUT_JSON：
    粒子位置     分叉存的 trajectory.npz 和原来那条运行存的，从头到分叉的最后一步逐位相同吗（都是单精度）；不同时记从第几张画面开始
                 不同、分叉的那几步里最大差多少微米
    主要的团     分叉那一步画面里最大的团，按“它变成的最大的团”一步一步跟到最后（main_path），两边最后的位置差多少微米、整段
                 ln(长 ÷ 宽) 的变化差多少；位置差不到 POSITION_UM、变化差不到 CHANGE_LN 算对得上（两边的主团都在末尾没了时变化的差记 0）
    样本         分叉的每一步，两边的样本（各个主要的团的之前、之后的数）是不是逐个相同；最后一步的后面接的是停住的画面，
                 个别团认得可能不一样，单独数（只报告）
    判据：粒子位置全部逐位相同；或者只在末位上有差（换了一种核时会这样），而主要的团对得上的起点不少于 SHARE。

从真实状态出发只推一步（one_step；“改动清单（第二轮）”改动 3 的第 0 步，不训练）：连着往后推时模型越推越偏，是一步一步的误差攒出来的，
    还是模型在“声阱已经开了几步”的状态上本身就答不准。每个分叉段的每一步（真实的样本，团一步以后还在）：模型读这一步真实的起点和旋钮，
    答这一步 ln(长 ÷ 宽) 变多少（几个种子平均；有种子答不出团的不算），减去真实的这一步变化。按声阱已经开到第几步（1 到 hold.steps）、
    起点的直径在 test.diameter_edges_um 最后一个界线的上下分开，手工规则的两个候选所在的两类（test.line_three_pair_candidates 一起算一类；
    变圆的那个候选只算长的起点）各一行：steps 这一格有几条样本，true 真实的一步变化的平均，one_step 偏差的平均，
    rolled 同一批分叉连着往后推时这一步的增量（上一次 score 存的 FORK_PATHS.npz 里模型的 − 真实的；一步都没漂时它等于 one_step）。

外推检验（groups；“改动清单（第二轮）”改动 3）：几个模型（每个 NAME 一个，按给的顺序）在它们都没见过的大团上并排比。每个模型给一个或
    两个 score 写的文件夹：第一个是上一轮的分叉（只用起点直径不小于 test.diameter_edges_um 最后一个界线的起点，A 组），第二个（可以不给）
    是大团靶子的分叉（全部起点，B 组）；两个都给时另有合起来的一组 AB；第一个空着（NAME=,DIR）= 这个模型只在 B 组上比。每组、每个模型报四样（范围 = 按起点整个有放回地重抽
    test.bootstraps 次的中间 95 %，随机数种子 0；某一次重抽里算不出来的数——比如一个长的起点都没抽到时变圆的成功率——那一次不算）：
    error_ln        整段变化的误差 |模型 − 真实|：变形的候选里真实撑到了、模型有答案的，先在一个起点上取平均，再在起点上取平均
    bias            模型 − 真实的平均：line_three_pair（test.line_three_pair_candidates 一起算）、point_three_pair_long_states（变圆的
                    那个候选，只算长的起点）；by_step 是同样两类每一步以后的（连着往后推的轨迹，FORK_PATHS.npz）
    success         模型挑的候选在仿真器里的成功率，和手工规则、随便挑并排：longer、rounder（只算长的起点），both = 两个目标合起来的
                    模型挑、手工规则和它们的差 model_minus_hand
    pairs_right     同一个起点上真实结果相差 test.pair_gap_ln 以上的两个候选，模型排对的比例
    模型之间成对的差（differences）：后给的模型 − 先给的模型的 error_ln，在每个组上各一个（同一批起点上相减）。
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata, spearmanr

from ..datagen.generate import FORK_STRIDE
from ..datagen.samples import EXTRAS
from ..model import check, clumps, data
from ..model.check_holds import COPIES, DRAW_SEEDS, followed, ratio_ln, roll, sampled
from ..model.check_levels import pool, scores
from ..model.net import answered
from ..model.shape_net import load_model

AIMS = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, -1.0], [-1.0, 0.0]])    # 搬运的四个目标方向（沿、横）：横 +、沿 +、横 −、沿 −，同清单的候选
POSITION_UM, CHANGE_LN, SHARE = 1.0, 0.02, 0.9                        # 判据 1：主要的团最后的位置、整段变化差多少以内算对得上；这样的起点至少占几成
SAMPLE_COLUMNS = ("clump", "before", "before_mask", "after", "after_mask", "lost", "split")   # 判据 1 比样本时看哪几列


def fork_chains(raw, rows, states, column):
    """每个分叉的保持段：{(起点, 第几列): 一串样本序号}。第一条 = 分叉那一步、clump = 0、声阱对着它的那条样本；没有这样一条的分叉不在里面。
    states：这次用的起点（清单的 states 或者其中的一部分），返回的“起点”是它在 states 里的序号；不在 states 里的起点的分叉不用。
    column：{候选号: 它在（起点 × 候选）的表里是第几列}，不在里面的候选（“原样”）不用。"""
    chains, position = {}, {one["state"]: k for k, one in enumerate(states)}    # 清单里的第几个 → states 里的第几个
    for chain in followed(raw, rows):
        first = chain[0]
        state, candidate = position.get(int(raw["fork_state"][first])), int(raw["fork_candidate"][first])
        if state is not None and candidate in column and raw["step"][first] == states[state]["step"] and raw["clump"][first] == 0:
            chains[state, column[candidate]] = chain
    return chains


def step_flags(raw, unseen_max):
    """每条样本那一步里主要的团的几件事（见本文件开头）：dict，各是一串真假（样本）：split、bubbles、scattered（三种出事）、
    out（出了画面，不算出事）、still_there（一步以后主要的团还在）。unseen_max：丢泡的界线。"""
    still_there = raw["after_mask"][:, 0] & ~raw["lost"]
    away = raw["outside_fraction"][:, 0] + raw["left_fraction"][:, 0]       # 主要的团的泡这一步结束时在画面外面、或从尽头离了场的份额
    out = np.where(still_there, raw["after_extra"][:, 0, EXTRAS.index("at_edge")] > 0, away > 0.5)
    areas = np.where(raw["after_mask"], raw["after"][:, :, 2], 0.0)         # 主要的团变成的各个团的面积
    return dict(split=raw["split"], bubbles=~out & (~still_there | (raw["unseen_fraction"] > unseen_max)),
                scattered=still_there & (areas.max(1) < 0.5 * areas.sum(1)), out=out, still_there=still_there)


def truth(x, raw, chains, shape, steps, unseen_max):
    """每个分叉真实的数（见本文件开头）：dict，各项的头两维是（起点, 候选）。shape = (起点数, 候选数)；没有保持段的分叉都按没撑到算。"""
    flags = step_flags(raw, unseen_max)
    still_there = flags["still_there"]
    kinds = {f"event_{name}": flags[name] for name in ("split", "bubbles", "scattered")}
    bad = flags["split"] | flags["bubbles"] | flags["scattered"]            # 这一步出了事
    out = dict(survived=np.zeros(shape, bool), change_ln=np.full(shape, np.nan), move_first_um=np.full((*shape, 2), np.nan),
               move_all_um=np.full((*shape, 2), np.nan), event=np.zeros(shape, bool), event_first=np.zeros(shape, bool), steps=np.zeros(shape, int),
               out_of_view=np.zeros(shape, bool), area_ratio=np.full(shape, np.nan), unseen_largest=np.full(shape, np.nan),
               rows=np.full((*shape, steps), -1), path=np.full((*shape, steps), np.nan), **{name: np.zeros(shape, bool) for name in kinds})
    inside_before, inside_after = x["before_inside"][:, 0].numpy(), x["after_inside"][:, 0].numpy()
    for where, chain in chains.items():
        first, last = chain[0], chain[-1]
        left = np.flatnonzero(flags["out"][chain])
        used = chain[:left[0] + 1] if len(left) else chain                  # 出了画面，这一段到此为止
        out["steps"][where] = len(chain)
        out["rows"][where][:len(chain)] = chain
        out["path"][where][:len(chain)] = np.where(still_there[chain], ratio_ln(inside_after[chain]) - ratio_ln(inside_before[first]), np.nan)
        out["event"][where], out["event_first"][where] = bad[used].any(), bad[first]
        out["out_of_view"][where] = len(left) > 0 and not bad[used].any()
        out["survived"][where] = len(chain) == steps and still_there[last] and not len(left)
        for name, values in kinds.items():
            out[name][where] = values[used].any()
        seen = used[still_there[used] & ~flags["out"][used]]                # 团还在、没出画面的那几步
        if len(seen):
            out["unseen_largest"][where] = raw["unseen_fraction"][seen].max()
        if still_there[first]:
            out["move_first_um"][where] = inside_after[first, :2] - inside_before[first, :2]
        if out["survived"][where]:
            out["change_ln"][where] = ratio_ln(inside_after[last]) - ratio_ln(inside_before[first])
            out["move_all_um"][where] = inside_after[last, :2] - inside_before[first, :2]
            out["area_ratio"][where] = raw["after"][last, 0, 2] / raw["before"][first, 0, 2]
    out["failed"] = out["event"] | (~out["survived"] & ~out["out_of_view"])
    return out


def padded(x, chains, steps):
    """让每个保持段都正好 steps 步：真实的保持段不够长的，后面用它最后一条样本补（近邻和旋钮不变，上一步的旋钮也换成这一步的，
    声阱已开几步接着数）。返回（后面接上了这些补的样本的 x, 每段 steps 个样本序号的列表（顺序同 chains））。"""
    source, held, rows = [], [], []
    count = len(x["tone"])
    for chain in chains:
        short = steps - len(chain)
        rows.append(list(chain) + list(range(count + len(source), count + len(source) + short)))
        source += [chain[-1]] * short
        held += list(range(len(chain), steps))
    pick = torch.as_tensor(source, dtype=torch.long)
    extra = {name: values[pick].clone() for name, values in x.items()}
    extra["last_tone"], extra["last_knobs"] = extra["tone"].clone(), extra["knobs"].clone()
    extra["has_history"][:] = True
    extra["held_steps"] = torch.as_tensor(held, dtype=x["held_steps"].dtype)
    return {name: torch.cat([values, extra[name]]) for name, values in x.items()}, rows


def choose(score, allowed):
    """每个起点在 allowed（起点 × 候选）的候选里取 score（起点 × 候选；空值的不参加）最大的：候选号（起点）；没有可取的起点是 −1。"""
    masked = np.where(allowed & ~np.isnan(score), score, -np.inf)
    return np.where(np.isfinite(masked.max(1)), masked.argmax(1), -1)


def taken(values, pick, missing):
    """每个起点挑中的那个候选的数：values（起点 × 候选）、pick（起点；−1 = 没有挑）→（起点）；没有挑的填 missing。"""
    return np.where(pick >= 0, values[np.arange(len(pick)), np.maximum(pick, 0)], missing)


def weighted(values, times):
    """按起点加权的平均（values 的第一维是起点，可以有空值，空值不算）。"""
    weight = np.broadcast_to(np.reshape(times, (-1,) + (1,) * (values.ndim - 1)), values.shape) * ~np.isnan(values)
    return np.nansum(values * weight) / weight.sum()


def ranked_first(score, bad):
    """一个分数把出事的排在前面的本事：随便取一个出事的、一个没出事的，出事的那个分数更高的概率（一样高算一半）。"""
    rank = rankdata(score)
    return float((rank[bad].sum() - bad.sum() * (bad.sum() + 1) / 2) / (bad.sum() * (~bad).sum()))


def predicted(model_dirs, t, data_dir, states, column, shape, steps):
    """模型的数（见本文件开头）：几个种子各连推一次、各抽样连推。返回（x, raw, chains, 模型的数）：x、raw 是 data.load 读的样本，
    chains 是每个分叉的保持段（fork_chains），模型的数是 dict：said、moved、draws、pieces、gone、paths、draw_paths 各是每个种子一份的列表，
    seeds 是各模型档次头的随机数种子。"""
    m = dict(said=[], moved=[], draws=[], pieces=[], gone=[], paths=[], draw_paths=[], seeds=[])
    for model_dir in model_dirs:
        model, model_cfg, _ = load_model(Path(model_dir))
        model_cfg, _ = check.scoped(model_cfg, t["largest_fraction_min"])
        torch.set_num_threads(model_cfg["training"]["threads"])
        loaded = data.load(data_dir, model_cfg)
        x, raw = loaded["x"], loaded["data"]
        chains = fork_chains(raw, loaded["rows"]["test"], states, column)
        where = tuple(np.array(list(chains)).T)                          # 有保持段的分叉在（起点 × 候选）的表里的位置
        first = np.array([chain[0] for chain in chains.values()])
        start = ratio_ln(x["before_inside"][first, 0]).numpy()
        x_all, rows = padded(x, list(chains.values()), steps)
        with torch.no_grad():
            end, complete, path = roll(model, x_all, rows)
            out = model(data.take(x_all, torch.as_tensor(first)))
        k = model.levels.config["training"]["seed"]
        one = dict(said=np.full(shape, np.nan), moved=np.full((*shape, 2), np.nan), draws=np.full((*shape, COPIES), np.nan),
                   pieces=np.full(shape, np.nan), gone=np.full(shape, np.nan), paths=np.full((*shape, steps), np.nan),
                   draw_paths=np.full((*shape, COPIES, steps), np.nan, np.float32))
        one["said"][where] = np.where(complete, ratio_ln(end) - start, np.nan)
        one["moved"][where] = path[:, 0, :2] - x["before_inside"][first, 0, :2].numpy()
        one["draws"][where], one["draw_paths"][where] = sampled(model, x_all, rows, start, DRAW_SEEDS["test"] + k)
        one["paths"][where] = ratio_ln(path) - start[:, None]
        one["pieces"][where] = out["presence"].sigmoid().sum(1).numpy() - 1.0
        one["gone"][where] = 1.0 - out["alive"].sigmoid().numpy()
        for name, values in one.items():
            m[name].append(values)
        m["seeds"].append(k)
        print("model", model_dir, "holds", len(chains), "padded", sum(len(chain) < steps for chain in chains.values()), flush=True)
    return x, raw, chains, m


def stored(old_dir, model_dirs, t, data_dir, states, column):
    """模型的数不重算，取 old_dir 里上一次 score 存的（FORK_TEST.npz、FORK_PATHS.npz）；样本和保持段照常读（只用第一个模型存的配置）。
    返回同 predicted，只是模型的数里没有每个种子各自的抽样和风险分，换成存着的合起来的那几样：probabilities、counted、pieces_mean、gone_mean。"""
    _, model_cfg, _ = load_model(Path(model_dirs[0]))
    model_cfg, _ = check.scoped(model_cfg, t["largest_fraction_min"])
    loaded = data.load(data_dir, model_cfg)
    old, old_paths = np.load(Path(old_dir) / "FORK_TEST.npz"), np.load(Path(old_dir) / "FORK_PATHS.npz")
    m = dict(said=list(old["said_ln"]), moved=[old["model_move_first_um"]], probabilities=old["probabilities"], counted=old["counted"],
             pieces_mean=old["risk_pieces"], gone_mean=old["risk_gone"], paths=list(old_paths["model_path"]), draw_paths=list(old_paths["draw_path"]),
             seeds=old_paths["seeds"].tolist())
    return loaded["x"], loaded["data"], fork_chains(loaded["data"], loaded["rows"]["test"], states, column), m


def main(config_json, states_json, data_dir, out_dir, model_dirs=(), old_dir=None, larger=False):
    cfg = json.loads(Path(config_json).read_text())
    t, steps = cfg["test"], cfg["hold"]["steps"]
    levels_json = Path(model_dirs[0]).parent / "CHECK_LEVELS_SCOPE.json" if model_dirs else t["levels_json"]
    model_dirs = list(model_dirs) or t["model_dirs"]
    states = json.loads(Path(states_json).read_text())["states"]
    if larger:                                                       # 只算大的起点（外推检验的 A 组）
        states = [one for one in states if 2.0 * np.sqrt(one["area_um2"] / np.pi) >= t["diameter_edges_um"][-1]]
    candidates = sorted(t["shape_candidates"] + t["move_candidates"])
    column = {candidate: k for k, candidate in enumerate(candidates)}
    shape = (len(states), len(candidates))
    threshold = json.loads(Path(levels_json).read_text())["range_threshold"]
    edge = clumps.LEVEL_EDGES[0]

    # 模型的数：三个种子各连推一次、各抽样连推，再合抽；或者取上一次存的
    if old_dir is None:
        x, raw, chains, made = predicted(model_dirs, t, data_dir, states, column, shape, steps)
        flat = [dict(level_draws=one.reshape(-1, one.shape[-1])) for one in made["draws"]]
        probabilities, counted = (values.reshape(*shape, *values.shape[1:]) for values in pool(flat, "level_draws"))   # 没有保持段的分叉不算
        risk_pieces, risk_gone = np.stack(made["pieces"]).mean(0), np.stack(made["gone"]).mean(0)
    else:
        x, raw, chains, made = stored(old_dir, model_dirs, t, data_dir, states, column)
        probabilities, counted, risk_pieces, risk_gone = made["probabilities"], made["counted"], made["pieces_mean"], made["gone_mean"]
    true = truth(x, raw, chains, shape, steps, t["unseen_max"])
    said = np.stack(made["said"])
    answered = ~np.isnan(said).any(0)
    model_change = np.where(answered, said.mean(0), np.nan)
    model_move = np.stack(made["moved"]).mean(0)
    in_range = (scores(probabilities.reshape(-1, clumps.LEVELS)) <= threshold).reshape(*shape, clumps.LEVELS) & counted[..., None]
    level = clumps.elongation_level(np.where(true["survived"], true["change_ln"], 0.0))

    # 四种挑法
    shape_set = np.isin(candidates, t["shape_candidates"])[None].repeat(shape[0], 0)
    move_columns = [column[candidate] for candidate in t["move_candidates"]]
    long = np.array([one["long"] for one in states])
    every = np.arange(shape[0])
    success = dict(longer=true["survived"] & (true["change_ln"] >= edge), rounder=true["survived"] & (true["change_ln"] <= -edge))
    sign, hand, used = dict(longer=1.0, rounder=-1.0), dict(longer=column[t["hand_longer"]], rounder=column[t["hand_rounder"]]), dict(longer=np.ones(shape[0], bool), rounder=long)
    resample = lambda statistic, keep: check.resample(statistic, every[keep], np.random.default_rng(0), t["bootstraps"])
    goals, picks = {}, {}
    for goal in ("longer", "rounder"):
        keep = used[goal]
        pick = choose(sign[goal] * model_change, shape_set & answered)
        picks[goal] = pick
        got = dict(model=taken(success[goal], pick, False)[keep].astype(float), hand=success[goal][keep, hand[goal]].astype(float),
                   random=success[goal][keep][:, shape_set[0]].mean(1), best=success[goal][keep][:, shape_set[0]].any(1).astype(float))

        def statistic(times, got=got):
            mean = {name: np.average(values, weights=times) for name, values in got.items()}
            return dict(mean, model_minus_random=mean["model"] - mean["random"], model_minus_hand=mean["model"] - mean["hand"],
                        best_minus_model=mean["best"] - mean["model"])

        goals[goal] = dict(states=int(keep.sum()), states_without_a_pick=int((pick[keep] < 0).sum()),
                           picked=np.bincount(np.array(candidates)[pick[keep][pick[keep] >= 0]], minlength=max(candidates) + 1).tolist(),
                           **resample(statistic, keep))

    # 搬运：四个目标方向各算一次，量第 1 步真实位移在目标方向上走了几微米
    along_true = np.stack([true["move_first_um"][:, move_columns] @ aim for aim in AIMS], axis=1)       # 起点 × 目标方向 × 搬运的候选
    along_model = np.stack([model_move[:, move_columns] @ aim for aim in AIMS], axis=1)
    move_pick = np.stack([choose(along_model[:, d], answered[:, move_columns]) for d in range(len(AIMS))], axis=1)
    picks["move"] = np.where(move_pick >= 0, np.array(t["move_candidates"])[np.maximum(move_pick, 0)], -1)
    reach = dict(model=np.stack([taken(along_true[:, d], move_pick[:, d], np.nan) for d in range(len(AIMS))], axis=1),
                 hand=np.stack([along_true[:, d, d] for d in range(len(AIMS))], axis=1), random=np.nanmean(along_true, axis=2),
                 best=np.nanmax(along_true, axis=2))

    def reached(times):
        mean = {name: weighted(values, times) for name, values in reach.items()}
        return dict(mean, model_minus_random=mean["model"] - mean["random"], model_minus_hand=mean["model"] - mean["hand"],
                    best_minus_model=mean["best"] - mean["model"])

    move = dict(states=shape[0], directions=len(AIMS), picks_without_a_true_move=int(np.isnan(reach["model"]).sum()),
                picked_the_candidate_aimed_that_way=float(np.mean(move_pick == np.arange(len(AIMS)))), **resample(reached, np.ones(shape[0], bool)))

    # 安全：failed（出了事，或者没撑到最后一步而又不是因为出了画面）的比例，模型挑（变长、变圆合起来）− 随便挑；只算出事的另列
    def unsafe(flags):
        flags = flags.astype(float)
        by_chance = flags[:, shape_set[0]].mean(1)
        pick = {goal: taken(flags, picks[goal], 1.0) for goal in ("longer", "rounder")}

        def statistic(times):
            weight = np.concatenate([times, times * long])
            mean = lambda values: np.average(values, weights=weight)
            model_rate, random_rate = mean(np.concatenate([pick["longer"], pick["rounder"]])), mean(np.concatenate([by_chance, by_chance]))
            return dict(model=model_rate, random=random_rate, model_minus_random=model_rate - random_rate)

        return dict(picks=int(shape[0] + long.sum()), picks_flagged=int(pick["longer"].sum() + pick["rounder"][long].sum()),
                    **resample(statistic, np.ones(shape[0], bool)))

    safe, safe_events = unsafe(true["failed"]), unsafe(true["event"])
    criteria = {
        "2_shape": dict(longer=goals["longer"]["model_minus_random"], rounder=goals["rounder"]["model_minus_random"],
                        passed=bool(goals["longer"]["model_minus_random"]["low"] > 0 and goals["rounder"]["model_minus_random"]["low"] > 0)),
        "3_move": dict(model_um=move["model"], passed=bool(move["model"]["low"] > 0)),
        "4_safety": dict(model_minus_random=safe["model_minus_random"], passed=bool(safe["model_minus_random"]["low"] <= 0))}

    # 只报告的
    median = lambda values: float(np.nanmedian(values)) if (~np.isnan(values)).any() else None
    per_candidate = []
    for candidate, k in column.items():
        row = dict(candidate=candidate, holds=int((true["steps"][:, k] > 0).sum()), survived=float(true["survived"][:, k].mean()),
                   event=float(true["event"][:, k].mean()), failed=float(true["failed"][:, k].mean()),
                   events_by_kind=dict(split=float(true["event_split"][:, k].mean()), bubbles=float(true["event_bubbles"][:, k].mean()),
                                       scattered=float(true["event_scattered"][:, k].mean())),
                   out_of_view=float(true["out_of_view"][:, k].mean()), area_ratio_median=median(true["area_ratio"][:, k]),
                   ended_early_without_an_event_in_view=float((~true["survived"][:, k] & ~true["event"][:, k] & ~true["out_of_view"][:, k]).mean()),
                   change_ln_median=dict(long=median(true["change_ln"][long, k]), round=median(true["change_ln"][~long, k])),
                   longer_success=float(success["longer"][:, k].mean()), rounder_success_long_states=float(success["rounder"][long, k].mean()),
                   model_change_ln_median=dict(long=median(model_change[long, k]), round=median(model_change[~long, k])))
        if candidate in t["move_candidates"]:
            aim = AIMS[t["move_candidates"].index(candidate)]
            row.update(toward_aim_first_step_um=median(true["move_first_um"][:, k] @ aim), toward_aim_all_steps_um=median(true["move_all_um"][:, k] @ aim),
                       toward_aim_first_step_share=float(np.nanmean(true["move_first_um"][:, k] @ aim > 0)))
        per_candidate.append(row)

    both = shape_set & answered & true["survived"]                       # 模型有答案、真实里也撑到了的变形候选
    orders, pairs_right, pairs_all = [], 0, 0
    for s in range(shape[0]):
        k = np.flatnonzero(both[s])
        if len(k) >= 3:
            orders.append(spearmanr(model_change[s, k], true["change_ln"][s, k])[0])
        a, b = np.meshgrid(k, k, indexing="ij")
        apart = (true["change_ln"][s, a] - true["change_ln"][s, b]) >= t["pair_gap_ln"]
        pairs_all += int(apart.sum())
        pairs_right += int((apart & (model_change[s, a] > model_change[s, b])).sum())
    picked = lambda values, goal: taken(values, picks[goal], np.nan)[used[goal]]
    over = model_change - true["change_ln"]
    covered = np.where(true["survived"] & counted, np.take_along_axis(in_range, level[..., None], -1)[..., 0].astype(float), np.nan)
    cautious = {}
    for goal, side in (("longer", slice(3, None)), ("rounder", slice(0, 2))):
        other = np.ones(clumps.LEVELS, bool)
        other[side] = False
        sure = shape_set & answered & in_range[..., side].any(-1) & ~in_range[..., other].any(-1)
        pick = choose(sign[goal] * model_change, sure)[used[goal]]
        won = taken(success[goal][used[goal]], pick, False)
        cautious[goal] = dict(states=int(used[goal].sum()), states_with_a_pick=int((pick >= 0).sum()), successes=int(won[pick >= 0].sum()),
                              success_rate_of_picks=float(won[pick >= 0].mean()) if (pick >= 0).any() else None)
    m, r = model_move[:, move_columns].reshape(-1, 2), true["move_first_um"][:, move_columns].reshape(-1, 2)
    clear = np.hypot(*r.T) > check.MOVED_UM
    cosine = (m[clear] * r[clear]).sum(1) / (np.hypot(*m[clear].T) * np.hypot(*r[clear].T) + 1e-12)
    scored = (true["steps"] > 0) & ~np.isnan(risk_pieces)
    risk = {}
    for name, values in (("pieces", risk_pieces), ("gone", risk_gone)):
        risk[name] = dict(event_first_step=ranked_first(values[scored], true["event_first"][scored]), failed=ranked_first(values[scored], true["failed"][scored]))
    flags = step_flags(raw, t["unseen_max"])
    in_holds = np.concatenate([np.asarray(chain) for chain in chains.values()])
    unseen = raw["unseen_fraction"][in_holds[flags["still_there"][in_holds] & ~flags["out"][in_holds]]]
    # 起点的直径：这个起点各个分叉的保持段第一条样本里主要的团的面积折算，取中位数（同一张画面，个别分叉认的团不一样）；一个保持段都没有的用清单里的
    diameter = np.array([2.0 * np.sqrt(one["area_um2"] / np.pi) for one in states])
    for state in range(shape[0]):
        firsts = [chain[0] for (s, _), chain in chains.items() if s == state]
        if firsts:
            diameter[state] = np.median(2.0 * np.sqrt(raw["before"][firsts, 0, 2] / np.pi))
    lines = [column[candidate] for candidate in t["line_three_pair_candidates"]]
    toward = np.stack([true["move_first_um"][:, k] @ aim for k, aim in zip(move_columns, AIMS)], axis=1)   # 起点 × 搬运的候选：朝各自的对准方向
    by_diameter = []
    for group in range(len(t["diameter_edges_um"]) + 1):
        keep = np.digitize(diameter, t["diameter_edges_um"]) == group
        row = dict(diameter_um=[([0.0] + t["diameter_edges_um"])[group], (t["diameter_edges_um"] + [None])[group]], states=int(keep.sum()),
                   long_states=int((keep & long).sum()), diameter_range_um=[float(diameter[keep].min()), float(diameter[keep].max())] if keep.any() else None,
                   hand_longer_true_change_ln_median=median(true["change_ln"][keep, hand["longer"]]),
                   hand_rounder_true_change_ln_median_long_states=median(true["change_ln"][keep & long, hand["rounder"]]),
                   toward_aim_first_step_um_median=median(toward[keep]),
                   line_three_pair_model_minus_true_ln_mean=float(np.nanmean(over[keep][:, lines])) if keep.any() else None,
                   hand_rounder_model_minus_true_ln_mean_long_states=float(np.nanmean(over[keep & long, hand["rounder"]])) if (keep & long).any() else None)
        for goal in ("longer", "rounder"):
            use = keep & used[goal]
            row[goal] = dict(states=int(use.sum()), model_right=int(taken(success[goal], picks[goal], False)[use].sum()),
                             hand_right=int(success[goal][use, hand[goal]].sum()))
        by_diameter.append(row)
    reported = dict(
        per_candidate=per_candidate,
        unseen_fraction=dict(steps=int(len(unseen)), unseen_max=t["unseen_max"], share_above_zero=float(np.mean(unseen > 0)),
                             share_above_max=float(np.mean(unseen > t["unseen_max"])),
                             percentiles={f"{q:g}": float(np.percentile(unseen, q)) for q in (50, 90, 99, 100)},
                             holds_with_a_step_above_max=int((true["unseen_largest"] > t["unseen_max"]).sum())),
        by_start_diameter=by_diameter,
        ranking=dict(states=len(orders), rank_correlation_mean=float(np.mean(orders)), pairs=pairs_all, pairs_right=float(pairs_right / pairs_all)),
        optimism=dict(all_candidates=float(np.nanmean(over[shape_set])), picked_longer=float(np.nanmean(picked(over, "longer"))),
                      picked_rounder=float(np.nanmean(picked(over, "rounder")))),
        range_coverage=dict(all_holds=float(np.nanmean(covered)), holds=int((~np.isnan(covered)).sum()),
                            picked=float(np.nanmean(np.concatenate([picked(covered, "longer"), picked(covered, "rounder")]))),
                            picked_holds=int((~np.isnan(np.concatenate([picked(covered, "longer"), picked(covered, "rounder")]))).sum())),
        cautious=cautious,
        move_prediction=dict(holds=int(clear.sum()), moved_um=check.MOVED_UM, direction_cosine_mean=float(cosine.mean()),
                             length_ratio_median=float(np.median(np.hypot(*m[clear].T) / np.hypot(*r[clear].T)))),
        risk=dict(holds=int(scored.sum()), with_an_event_first_step=int(true["event_first"][scored].sum()), failed=int(true["failed"][scored].sum()), **risk))

    record = dict(config=cfg, states_json=str(states_json), data_dir=str(data_dir), range_threshold=threshold, levels_json=str(levels_json),
                  level_edges=list(clumps.LEVEL_EDGES), states=shape[0], long_states=int(long.sum()), only_larger_states=larger,
                  candidates=candidates, forks=int(shape[0] * shape[1]), holds=int((true["steps"] > 0).sum()), holds_padded=int(((true["steps"] > 0) & (true["steps"] < steps)).sum()),
                  survived=int(true["survived"].sum()), out_of_view=int(true["out_of_view"].sum()), events=int(true["event"].sum()),
                  model_dirs=[str(folder) for folder in model_dirs], model_numbers_from=None if old_dir is None else str(old_dir),
                  model_answered=int(answered.sum()), criteria=criteria, goals=goals, move=move, safety=safe, safety_events=safe_events, reported=reported)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "FORK_TEST.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    np.savez_compressed(
        out_dir / "FORK_TEST.npz", candidates=np.array(candidates), long=long, seed=np.array([one["seed"] for one in states]),
        states=np.array([one["state"] for one in states]),
        step=np.array([one["step"] for one in states]), hold_steps=true["steps"], survived=true["survived"], true_change_ln=true["change_ln"], true_level=level,
        true_move_first_um=true["move_first_um"], true_move_all_um=true["move_all_um"], event=true["event"], event_first=true["event_first"], failed=true["failed"],
        event_split=true["event_split"], event_bubbles=true["event_bubbles"], event_scattered=true["event_scattered"], out_of_view=true["out_of_view"],
        area_ratio=true["area_ratio"], start_diameter_um=diameter,
        said_ln=said, answered=answered, model_change_ln=model_change, model_move_first_um=model_move, probabilities=probabilities, counted=counted,
        in_range=in_range, risk_pieces=risk_pieces, risk_gone=risk_gone, pick_longer=np.where(picks["longer"] >= 0, np.array(candidates)[np.maximum(picks["longer"], 0)], -1),
        pick_rounder=np.where(picks["rounder"] >= 0, np.array(candidates)[np.maximum(picks["rounder"], 0)], -1), pick_move=picks["move"])
    np.savez_compressed(out_dir / "FORK_PATHS.npz", candidates=np.array(candidates), rows=true["rows"], true_path=true["path"], model_path=np.stack(made["paths"]),
                        draw_path=np.stack(made["draw_paths"]), seeds=np.array(made["seeds"]))
    print(json.dumps(dict(criteria=criteria, goals=goals, move=move, safety=safe, safety_events=safe_events), indent=1, ensure_ascii=False))


def main_path(raw, seed, step, steps):
    """样本文件 raw 里，运行 seed 第 step 步画面里最大的团（clump = 0）按“它变成的最大的团”一步一步往后跟，最多 steps 步：
    一串样本序号（主要的团没了、或者它变成的团不在下一步面积最大的几个里，就停）。"""
    mine = np.flatnonzero(raw["seed"] == seed)
    where = {(int(raw["step"][i]), int(raw["before_id"][i, 0])): int(i) for i in mine}
    rows = [int(i) for i in mine if raw["step"][i] == step and raw["clump"][i] == 0]
    while rows and len(rows) < steps and raw["after_mask"][rows[-1], 0] and not raw["lost"][rows[-1]]:
        following = where.get((int(raw["step"][rows[-1]]) + 1, int(raw["after_id"][rows[-1], 0])))
        if following is None:
            break
        rows.append(following)
    return rows


def same(config_json, states_json, data_dir, out_json):
    """判据 1（见本文件开头）：“原样”的分叉和原来那条运行走出同样的结果吗。"""
    cfg = json.loads(Path(config_json).read_text())
    steps, data_dir = cfg["hold"]["steps"], Path(data_dir)
    old = dict(np.load(Path(cfg["states"]["data_dir"]) / cfg["states"]["sample_file"]))
    new = dict(np.load(data_dir / cfg["states"]["sample_file"]))
    ratio = lambda numbers: np.log(numbers[3] / numbers[4])
    rows = []
    for state, one in enumerate(json.loads(Path(states_json).read_text())["states"]):
        if one["candidates"][-1] is not None:
            continue
        ident, step = one["seed"] + FORK_STRIDE * len(one["candidates"]), one["step"]
        config = json.loads((Path(one["run_folder"]) / "RUN.json").read_text())["config"]
        per_step = round(config["knobs"]["step_s"] / config["simulation"]["fixed_step_s"]) // config["simulation"]["save_every_steps"]
        frames = (step + steps) * per_step + 1
        was = np.load(Path(one["run_folder"]) / "trajectory.npz")["positions_m"][:frames]
        now = np.load(data_dir / "runs" / f"run_{ident:06d}" / "trajectory.npz")["positions_m"][:frames]
        row = dict(state=state, seed=one["seed"], step=step, frames=[len(was), len(now)], identical=bool(len(was) == len(now) and np.array_equal(was, now, equal_nan=True)))
        if not row["identical"] and len(was) == len(now):
            differs = np.flatnonzero([not np.array_equal(a, b, equal_nan=True) for a, b in zip(was, now)])
            apart = np.linalg.norm(now[step * per_step:] - was[step * per_step:], axis=-1)
            row.update(first_frame_differing=int(differs[0]), fork_starts_at_frame=step * per_step,
                       largest_difference_um=float(np.nanmax(apart) * 1e6) if np.isfinite(apart).any() else None)
        a, b = main_path(old, one["seed"], step, steps), main_path(new, ident, step, steps)
        row["main_steps"] = [len(a), len(b)]
        if len(a) == len(b) and a:
            end_a, end_b = old["after"][a[-1], 0], new["after"][b[-1], 0]
            change_a, change_b = ratio(end_a) - ratio(old["before"][a[0], 0]), ratio(end_b) - ratio(new["before"][b[0], 0])
            # 两边的主团都在这一段的末尾没了（没有长宽可算）时，两边一样，差记 0
            row.update(main_end_apart_um=float(np.hypot(*(end_a[:2] - end_b[:2]))),
                       main_change_apart_ln=0.0 if np.isnan(change_a) and np.isnan(change_b) else float(abs(change_a - change_b)))
        row["main_agrees"] = bool(row.get("main_end_apart_um", np.inf) < POSITION_UM and row.get("main_change_apart_ln", np.inf) < CHANGE_LN)
        different = []
        for k in range(step, step + steps):
            was_rows, now_rows = np.flatnonzero((old["seed"] == one["seed"]) & (old["step"] == k)), np.flatnonzero((new["seed"] == ident) & (new["step"] == k))
            different.append(not (len(was_rows) == len(now_rows) and all(np.array_equal(old[name][was_rows], new[name][now_rows]) for name in SAMPLE_COLUMNS)))
        row.update(steps_with_different_samples=int(sum(different[:-1])), last_step_samples_differ=bool(different[-1]))
        rows.append(row)
    identical, agree = sum(row["identical"] for row in rows), sum(row["main_agrees"] for row in rows)
    largest = [row["largest_difference_um"] for row in rows if row.get("largest_difference_um") is not None]
    record = dict(states=len(rows), positions_identical=identical, largest_difference_um=max(largest) if largest else 0.0,
                  main_agrees=agree, main_agrees_share=agree / len(rows), tolerance=dict(position_um=POSITION_UM, change_ln=CHANGE_LN, share=SHARE),
                  states_with_different_samples_before_the_last_step=sum(row["steps_with_different_samples"] > 0 for row in rows),
                  states_with_different_samples_at_the_last_step=sum(row["last_step_samples_differ"] for row in rows),
                  passed=bool(identical == len(rows) or agree / len(rows) >= SHARE), per_state=rows)
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({name: value for name, value in record.items() if name != "per_state"}, indent=1, ensure_ascii=False))


def group_numbers(made, paths, keep, t):
    """一个模型在一组起点上要比的数（见本文件开头“外推检验”）。made、paths：score 写的 FORK_TEST.npz、FORK_PATHS.npz 的内容；
    keep：用哪些起点（真假）。返回 dict：每个起点一个数的几样（error、line、point、各种挑法成功没有），和轨迹上每一步的偏差。"""
    candidates = made["candidates"].tolist()
    shape_set = np.isin(candidates, t["shape_candidates"])
    lines, point = [candidates.index(c) for c in t["line_three_pair_candidates"]], candidates.index(t["hand_rounder"])
    long, edge = made["long"][keep], clumps.LEVEL_EDGES[0]
    true, said = made["true_change_ln"][keep], made["model_change_ln"][keep]
    over = said - true                                                  # 没撑到的、模型没有答案的是空值
    success = dict(longer=made["survived"][keep] & (true >= edge), rounder=made["survived"][keep] & (true <= -edge))
    out = dict(long=long, error=np.nanmean(np.where(shape_set, np.abs(over), np.nan), axis=1), line=np.nanmean(over[:, lines], axis=1),
               point=np.where(long, over[:, point], np.nan))
    for goal, hand in (("longer", t["hand_longer"]), ("rounder", t["hand_rounder"])):
        pick = made[f"pick_{goal}"][keep]
        column = np.array([candidates.index(c) if c >= 0 else 0 for c in pick])
        out[f"{goal}_model"] = np.where(pick >= 0, success[goal][np.arange(len(pick)), column], False).astype(float)
        out[f"{goal}_hand"] = success[goal][:, candidates.index(hand)].astype(float)
        out[f"{goal}_random"] = success[goal][:, shape_set].mean(1)
    both = shape_set & made["survived"][keep] & made["answered"][keep]
    right, pairs = np.zeros(len(true)), np.zeros(len(true))
    for s in range(len(true)):
        k = np.flatnonzero(both[s])
        a, b = np.meshgrid(k, k, indexing="ij")
        apart = (true[s, a] - true[s, b]) >= t["pair_gap_ln"]
        pairs[s], right[s] = apart.sum(), (apart & (said[s, a] > said[s, b])).sum()
    path = paths["model_path"].mean(0)[keep] - paths["true_path"][keep]   # 起点 × 候选 × 步
    out.update(pairs=pairs, pairs_right=right, line_by_step=np.nanmean(path[:, lines], axis=1), point_by_step=np.where(long[:, None], path[:, point], np.nan))
    return out


def groups(config_json, out_json, named):
    """外推检验（见本文件开头）：named = ["名字=文件夹[,文件夹]", ...]，每个模型的 score 结果。"""
    t = json.loads(Path(config_json).read_text())["test"]
    folders = {one.split("=")[0]: one.split("=")[1].split(",") for one in named}
    numbers, sizes = {}, {}
    for name, dirs in folders.items():
        parts = {}
        for group, folder in zip("AB", dirs):
            if not folder:                                              # “名字=,文件夹”：这个模型只有 B 组的结果
                continue
            made, paths = np.load(Path(folder) / "FORK_TEST.npz"), np.load(Path(folder) / "FORK_PATHS.npz")
            keep = made["start_diameter_um"] >= t["diameter_edges_um"][-1] if group == "A" else np.ones(len(made["seed"]), bool)
            parts[group] = dict(group_numbers(made, paths, keep, t), seed=made["seed"][keep])
        if len(parts) == 2:
            parts["AB"] = {key: np.concatenate([parts["A"][key], parts["B"][key]]) for key in parts["A"]}
        numbers[name] = parts
    mean = lambda values, times: float(np.nansum(values * times) / np.sum(times * ~np.isnan(values)))
    record = dict(config_test=t, folders=folders, groups={})
    for group in ("A", "B", "AB"):
        have = [name for name in numbers if group in numbers[name]]
        if not have:
            continue
        first = numbers[have[0]][group]
        for name in have[1:]:
            if not np.array_equal(numbers[name][group]["seed"], first["seed"]):
                raise ValueError(f"{name} 和 {have[0]} 在 {group} 组上的起点不是同一批")

        def statistic(times):
            out = {}
            for name in have:
                n = numbers[name][group]
                both_weight = np.concatenate([times, times * n["long"]])
                both = {kind: float(np.average(np.concatenate([n[f"longer_{kind}"], n[f"rounder_{kind}"]]), weights=both_weight)) for kind in ("model", "hand")}
                out.update({f"{name}.error_ln": mean(n["error"], times), f"{name}.bias.line_three_pair": mean(n["line"], times),
                            f"{name}.bias.point_three_pair_long_states": mean(n["point"], times),
                            f"{name}.pairs_right": float((n["pairs_right"] * times).sum() / max((n["pairs"] * times).sum(), 1)),
                            f"{name}.success.both.model": both["model"], f"{name}.success.both.hand": both["hand"],
                            f"{name}.success.both.model_minus_hand": both["model"] - both["hand"]})
                for goal, weight in (("longer", times), ("rounder", times * n["long"])):   # 重抽到一个长的起点都没有时，变圆的几个数是空值
                    out.update({f"{name}.success.{goal}.{kind}": float(np.average(n[f"{goal}_{kind}"], weights=weight)) if weight.sum() else np.nan
                                for kind in ("model", "hand", "random")})
            for k, later in enumerate(have):
                for earlier in have[:k]:
                    out[f"differences.{later}_minus_{earlier}.error_ln"] = out[f"{later}.error_ln"] - out[f"{earlier}.error_ln"]
            return out

        count, rng = len(first["seed"]), np.random.default_rng(0)
        exact = statistic(np.ones(count, int))
        draws = [statistic(np.bincount(rng.integers(count, size=count), minlength=count)) for _ in range(t["bootstraps"])]
        made = {key: dict(value=float(exact[key]), low=float(np.nanpercentile([draw[key] for draw in draws], 2.5)),
                          high=float(np.nanpercentile([draw[key] for draw in draws], 97.5))) for key in exact}
        nested = {}
        for key, value in made.items():
            where = nested
            for word in key.split(".")[:-1]:
                where = where.setdefault(word, {})
            where[key.split(".")[-1]] = value
        for name in have:
            n = numbers[name][group]
            nested[name]["bias"]["by_step"] = dict(line_three_pair=np.nanmean(n["line_by_step"], axis=0).tolist(),
                                                   point_three_pair_long_states=np.nanmean(n["point_by_step"], axis=0).tolist())
            nested[name]["pairs"] = int(n["pairs"].sum())
        record["groups"][group] = dict(states=int(len(first["seed"])), long_states=int(first["long"].sum()), seeds=first["seed"].tolist(), **nested)
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    show = lambda v: f"{v['value']:+.3f} ({v['low']:+.3f} to {v['high']:+.3f})"
    for group, made in record["groups"].items():
        print("group", group, "states", made["states"], "long", made["long_states"])
        for name in folders:
            if name in made:
                one = made[name]
                print(f"  {name}: error {show(one['error_ln'])}; bias line {show(one['bias']['line_three_pair'])}, point {show(one['bias']['point_three_pair_long_states'])}; "
                      f"pairs right {one['pairs_right']['value']:.3f}; success both model {one['success']['both']['model']['value']:.3f} hand "
                      f"{one['success']['both']['hand']['value']:.3f} diff {show(one['success']['both']['model_minus_hand'])}")
        for key, value in made.get("differences", {}).items():
            print(f"  {key}: error {show(value['error_ln'])}")


def one_step(config_json, states_json, data_dir, out_json, paths_npz, model_dirs=()):
    """从真实状态出发只推一步的偏差（见本文件开头）。paths_npz：同一批分叉上一次 score 存的 FORK_PATHS.npz（连着往后推的每一步）。"""
    cfg = json.loads(Path(config_json).read_text())
    t, steps = cfg["test"], cfg["hold"]["steps"]
    model_dirs = list(model_dirs) or t["model_dirs"]
    states = json.loads(Path(states_json).read_text())["states"]
    candidates = sorted(t["shape_candidates"] + t["move_candidates"])
    column = {candidate: k for k, candidate in enumerate(candidates)}
    rolled = np.load(paths_npz)
    said = []
    for model_dir in model_dirs:
        model, model_cfg, _ = load_model(Path(model_dir))
        model_cfg, _ = check.scoped(model_cfg, t["largest_fraction_min"])
        torch.set_num_threads(model_cfg["training"]["threads"])
        loaded = data.load(data_dir, model_cfg)
        x, raw = loaded["x"], loaded["data"]
        chains = fork_chains(raw, loaded["rows"]["test"], states, column)
        rows = np.concatenate([np.asarray(chain) for chain in chains.values()])
        with torch.no_grad():
            out = model(data.take(x, torch.as_tensor(rows)))
        present, _ = answered(out)
        best = out["inside"][..., 2].masked_fill(~present, -torch.inf).argmax(dim=1)
        change = ratio_ln(out["inside"][torch.arange(len(rows)), best]) - ratio_ln(x["before_inside"][rows, 0])
        said.append(np.where(present.any(1).numpy(), change.numpy(), np.nan))
        print("model", model_dir, "samples", len(rows), "without an answer", int((~present.any(1)).sum()), flush=True)
    said = np.stack(said).mean(0)
    still_there = raw["after_mask"][rows, 0] & ~raw["lost"][rows]
    true = np.where(still_there, (ratio_ln(x["after_inside"][rows, 0]) - ratio_ln(x["before_inside"][rows, 0])).numpy(), np.nan)
    state = np.concatenate([np.full(len(chain), s) for (s, _), chain in chains.items()])
    col = np.concatenate([np.full(len(chain), k) for (_, k), chain in chains.items()])
    held = np.concatenate([np.arange(len(chain)) for chain in chains.values()])
    diameter = np.array([np.median([2.0 * np.sqrt(raw["before"][chain[0], 0, 2] / np.pi) for (s, _), chain in chains.items() if s == n] or [np.nan])
                         for n in range(len(states))])
    long = np.array([one["long"] for one in states])
    # 连着往后推时每一步的增量：这一步以后的变化 − 上一步以后的变化（第 1 步就是它自己）
    grow = lambda path: np.diff(np.concatenate([np.zeros((*path.shape[:-1], 1)), path], axis=-1), axis=-1)
    rolled_over = (grow(rolled["model_path"].mean(0)) - grow(rolled["true_path"]))[state, col, held]
    kinds = dict(line_three_pair=np.isin(col, [column[c] for c in t["line_three_pair_candidates"]]),
                 point_three_pair_long_states=(col == column[t["hand_rounder"]]) & long[state])
    large = diameter[state] >= t["diameter_edges_um"][-1]
    mean = lambda values: float(np.nanmean(values)) if (~np.isnan(values)).any() else None
    table = {}
    for kind, mine in kinds.items():
        for size, side in (("smaller", ~large), ("larger", large)):
            cells = []
            for k in range(steps):
                keep = mine & side & (held == k) & ~np.isnan(true) & ~np.isnan(said)
                cells.append(dict(held_steps=k + 1, steps=int(keep.sum()), true=mean(true[keep]), one_step=mean((said - true)[keep]),
                                  rolled=mean(rolled_over[keep])))
            table[f"{kind}_{size}"] = cells
    record = dict(config=cfg, states_json=str(states_json), data_dir=str(data_dir), model_dirs=[str(folder) for folder in model_dirs],
                  rolled_from=str(paths_npz), diameter_edge_um=t["diameter_edges_um"][-1], samples=int(len(rows)),
                  samples_with_the_cluster_still_there=int(still_there.sum()), samples_without_an_answer=int(np.isnan(said).sum()), table=table)
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    for name, cells in table.items():
        print(name, " | ".join(f"{c['held_steps']}: n {c['steps']} true {c['true']:+.3f} one {c['one_step']:+.3f} rolled {c['rolled']:+.3f}" for c in cells if c["steps"]))


if __name__ == "__main__":
    if sys.argv[1] == "one_step":
        one_step(*sys.argv[2:7], model_dirs=sys.argv[7:])
    elif sys.argv[1] == "same":
        same(*sys.argv[2:6])
    elif sys.argv[1] == "score":
        main(*sys.argv[2:6], model_dirs=[word for word in sys.argv[6:] if word != "--larger"], larger="--larger" in sys.argv)
    elif sys.argv[1] == "groups":
        groups(sys.argv[2], sys.argv[3], sys.argv[4:])
    else:
        main(*sys.argv[2:6], old_dir=sys.argv[6])
