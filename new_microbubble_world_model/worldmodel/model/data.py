"""读一批样本（dataset.npz），换成训练和检验用的张量。

一条样本 = 一步旋钮：此刻最大的 4 个泡泡团 + 这一步和上一步的旋钮 → 一步以后由这 4 个变来的泡泡团（最多 8 个）。
另外找出"连着的两条样本"：同一条运行里紧挨着的两步，并且后一步交给模型的那几个团，正好是前一步结束时
由那 4 个变来的团里面积最大的几个。只有这样的两条，才能让模型从自己第一步的答案出发再答一步、和真实结果比
（训练时连着算两步）。别的团挤进了最大的 4 个时，第二步的起点里有模型第一步没有答的团，这样的两条不连。

配置里有 practice 时，另外读练习题（datagen.practice 写出的文件）：每条样本里每个团所在位置的标准答案，和另外出的题。

配置的 data.main_clump 为真时读的是"主要的团 + 近邻"的样本（datagen.samples.around_main；文件名写在 data.file）：
一条样本 = 一步旋钮里的一个主要的团：主要的团 + 离它最近的几个团 + 旋钮 → 一步以后主要的团变成的团。
这时连着的两条样本按 chain_main 找。
配置里有 mix_in 时另有每个近邻的标准答案 mixed_true：一步以后由主要的团变来的团里有没有原来在这个近邻里的泡。

每条样本另有一个数 wall（2026-12-14 起）：造这条样本的那条运行的通道壁修正的强弱（样本文件的 wall_strength；生成器每条运行
随机取一个，仿真器里粘成的每一块的整体运动按它减慢）。更早造的样本文件没有这一列，那时没有壁的修正，就是 0。配置的
features.wall_strength 为真时网络把它和旋钮一起读进去（net.py）；到真机上它是要靠录像定的那一个数。

每条样本另有一个数 held_steps（2026-12-18 起；形状小网络可以把它当第 16 个输入，见 shape_net.py）：这一步之前，同一种声阱已经
对着这个团开了几步 = 样本文件的 hold_step，只在设计步（step_class = DESIGNED）并且声阱对着的就是第 0 个团（target_slot = 0；
"主要的团 + 近邻"的样本里就是主要的团）时取它；随机步、捞回来的一步、对着别的团的设计步都是 0。hold_step 换声阱种类时从 0 重新数。
读样本时现算，不改样本文件；更早造的样本文件没有设计步（没有 step_class 这一列），全是 0。
配置里有 features.local_field 时（2026-12-15 起，声场公式层，见 field.py）：每条样本里每个团真实位置上的声场预先算好，
连同算它们时用的位置一起放进 x（field：6 个原始量；field_place）。第一次算完写到样本文件夹里的 field_<样本文件名>.npz，
以后直接读；文件里记着算它用的设置和位置，和现在的对不上就重算。local_field.swirl 为真时（2026-12-20 起，“改动清单（第四轮）”改动 1）
每个团真实位置上的漩涡数也预先算好（x 的 swirl），存在同一个文件里；文件里还没有就只补算这一样，6 个原始量不重算。
配置里有 alive 时另有每条样本的 alive_true：主要的团一步以后还在不在画面里（样本文件里的 lost 取反）。
配置里 features.shape_history 是 1 或 3 时（2026-12-16 起；只用于"主要的团 + 近邻"的样本）另有主要的团的形状历史
（before_shape_move、before_has_shape_move，见 shape_history）：读样本时现算，不改样本文件。

配置的 data 里有 scope 时（2026-12-17 起；只用于"主要的团 + 近邻"的样本）：从"已经分散"的状态开始的样本不用。
"已经分散" = 这一步开始时画面里最大的团，面积不到同一条运行第 0 步时的 scope.largest_fraction_min（largest_fraction）；
这一步里各个团的样本都不用。它们从训练、验证、测试三份样本序号里去掉，指向它们的 next 记为 −1（连不上）；
起点还没分散、一步以后散了的样本（"走散的那一步"）照常用。样本文件本身不改。不写 scope 时不筛，和以前一样。

配置的 data 里有 fork_training 时（2026-12-19 起，“改动清单（第二轮）”改动 3；分叉数据进训练的开关）：读档分叉的样本（样本文件的
fork_state 不是 −1；datagen/generate.py）按编号除以 8 的余数本来都归测试。fork_training = {seeds: 哪些起点（原来那条运行的种子）,
candidates: 哪些候选} 里点到的分叉的样本改归训练（原来那条运行的种子 = 分叉的编号除以 generate.FORK_STRIDE 的余数）；没点到的
分叉、别的运行都照原来的分法。不写这一项 = 不改，和以前一样。没有分叉这两列的样本文件（更早造的）里没有分叉，这一项不起作用。

配置里有 failure 时（2026-12-20 起，“改动清单（第四轮）”改动 1；“这一步会不会失败”的出口，见 net.py）另有每条样本的标准答案
failure_true：这一步里出事（step_flags 的 split、bubbles、scattered 任何一项为真），或者主要的团一步以后还在、而团心这一步挪动超过
failure.flung_um（和闭环的 flung_um 同一条界线；团心 = 主要的团变成的最大的那个团）。后一类在大团上是“被甩”；在普通的训练运行里
它只是“挪得远”（小团在低音调下一步走一百多微米很常见，766 条训练运行里占 15 %），所以别的各项都不因为它改：这些步照旧进位置和
形状的误差、照旧往下连，形状小网络取样本的规则也不变（清单原来的第 3 条不执行，12-20 夜的修订，README 第 52 节）。
配置的 failure 里有 size_weight 时（2026-12-21 起，“改动清单（第五轮）：让模型在按下之前认出大团上的危险”改动 2）另有每条样本在
“失败”这一项里的权重 failure_weight（failure_weights）：只按这一步开始时主要的团的等效直径定，不按失败与否。120 微米以上的团只占
训练样本的 0.84 %，这一项又是全部样本的普通平均，大团在里面几乎没有分量。不写 size_weight = 不加权，和以前一样。
配置的 failure 里有 split_max 时（2026-12-22 起，“改动清单（第六轮）：小的掉块不算出事，控制器多看一个动作”改动 1；README 第 54 节）
分裂加一个容差：主要的团变成了不止一个团，并且掉出去的面积占比（split_share）超过 split_max，才算分裂；变成的团比样本里存得下的
还多时（descendants_dropped 大于 0，占比只算得出下限）一律算分裂。丢泡、散开、挪得远三样不变。原因：130 微米的团（约 289 个粒子）
掉出去 1 个粒子，相机上是 2 % 的面积，旧定义把它和团裂成两半记成同一类。不写 split_max = 没有容差，和以前逐位相同。
配置的 features.free_drift 为真时（2026-12-28 起，README 第 67.7、69 节；net.py）x 里另有 free_drift（样本 × 团 × 2：沿、横，微米/步）：
自由漂移 = 不开声场时这个团一步漂多少，见 free_drift。读样本时现算，不改样本文件；不写这一项时 x 里没有它，和以前一样。
"""

import json
from pathlib import Path

import numpy as np
import torch

from ..datagen.samples import EXTRAS
from . import clumps
from .field import LocalField

HERE = Path(__file__).resolve().parents[2]
DISCS = 16
FORK_STRIDE = 8_000_000       # 分叉的编号 = 原来的种子 + 它 ×（候选号 + 1），同 datagen/generate.py（那个文件的命令要仿真器的环境，这里不引入）
KNOB_NUMBERS = 2 + 3 * DISCS  # 音调、时长，每片的强弱、强弱 × cos(先后)、强弱 × sin(先后)
RANDOM, DESIGNED = 0, 1       # 一步的类别（样本文件的 step_class；捞回来的一步是 2），同 datagen/designed.py（那个文件要仿真器的环境，这里不引入）


def tone_table(data_dir):
    """这批样本的音调表（Hz），从第一条运行记下的配置里读。"""
    record = json.loads(next(iter(sorted(Path(data_dir).glob("runs/run_*/RUN.json")))).read_text())
    tones = record["config"]["knobs"]["tones_Hz"]
    return np.arange(tones["first"], tones["last"] + tones["step"] / 2, tones["step"], dtype=float)


def knob_numbers(tone_Hz, duration_s, strength, timing_rad, cfg):
    """一步旋钮 → 一串数（KNOB_NUMBERS 个）：音调 ÷ tone_scale_Hz，时长 ÷ duration_scale_s，16 片各自的强弱，
    强弱 × cos(先后)，强弱 × sin(先后)。关着的那片强弱是 0，这三样都是 0。"""
    f = cfg["features"]
    return np.concatenate([(tone_Hz / f["tone_scale_Hz"])[:, None], (duration_s / f["duration_scale_s"])[:, None],
                           strength, strength * np.cos(timing_rad), strength * np.sin(timing_rad)], axis=1, dtype=np.float32)


def plate_drive(knobs, tone_scale_Hz):
    """knob_numbers 写的那一串数（批 × KNOB_NUMBERS）→（频率 Hz（批，双精度）, 每片的“强弱 × e^(i × 先后)”（批 × 片，复数））。
    tone_scale_Hz：配置的 features.tone_scale_Hz（knob_numbers 里音调除的那个数）。"""
    frequency = knobs[:, 0].double() * tone_scale_Hz
    return frequency, torch.complex(knobs[:, 2 + DISCS:2 + 2 * DISCS].double(), knobs[:, 2 + 2 * DISCS:].double())


def local_field(data_dir, cfg, x):
    """每条样本里每个团真实位置上的声场：{"field": 6 个原始量（样本 × 团 × 6，双精度；没有的团是 0）, "field_place": 算它们时
    用的位置（样本 × 团 × 2）}；local_field.swirl 为真时另有 "swirl"：漩涡数（样本 × 团，双精度；没有的团是 0）。
    读样本文件夹里的 field_<样本文件名>.npz；没有、或者它记的设置、位置和现在的对不上，就算一遍再写。文件记的设置里不含 swirl 这个开关：
    要漩涡数而文件里还没有时，只补算漩涡数、连同原来的各项重写这个文件，不带这个开关的模型照旧能读它。"""
    settings = cfg["features"]["local_field"]
    place, there = x["before_inside"][..., :2], x["before_mask"]
    path = Path(data_dir) / f"field_{Path(cfg['data'].get('file', 'dataset.npz')).stem}.npz"
    note = json.dumps(dict({name: value for name, value in settings.items() if name != "swirl"}, tone_scale_Hz=cfg["features"]["tone_scale_Hz"]),
                      sort_keys=True)
    kept = {}
    if path.exists():
        made = np.load(path)
        if str(made["settings"]) == note and np.array_equal(made["place"], place.numpy()) and np.array_equal(made["there"], there.numpy()):
            kept = {name: torch.as_tensor(made[name]) for name in ("field", "swirl") if name in made}
    wanted = ("field", "swirl") if settings.get("swirl") else ("field",)
    if any(name not in kept for name in wanted):
        layer = LocalField(settings)
        frequency, drive = plate_drive(x["knobs"], cfg["features"]["tone_scale_Hz"])
        sample, clump = torch.nonzero(there, as_tuple=True)
        if "field" not in kept:
            kept["field"] = torch.zeros(*there.shape, 6, dtype=torch.float64)
            kept["field"][sample, clump] = layer.raw(frequency[sample], drive[sample], place[sample, clump])
        if "swirl" in wanted and "swirl" not in kept:
            kept["swirl"] = torch.zeros(there.shape, dtype=torch.float64)
            kept["swirl"][sample, clump] = layer.swirl(frequency[sample], drive[sample], place[sample, clump])
        np.savez(path, place=place.numpy(), there=there.numpy(), settings=note, **{name: value.numpy() for name, value in kept.items()})
    return dict({name: kept[name] for name in wanted}, field_place=place)


def tone_index(tone_Hz, tones_Hz):
    """音调在音调表里的序号。"""
    return np.abs(tone_Hz[:, None] - tones_Hz[None]).argmin(axis=1)


def sound_answer(slope, cfg):
    """|p|² 的斜率（…, 2；沿、横，Pa²/m）→（练习题要答的 3 个数, 有没有答案）。

    3 个数：斜率的方向（长度为 1 的两个数）和大小（取以 10 为底的对数，减去 size_centre_log10）。
    旋钮全关着的时候斜率是 0，没有方向，这样的题没有答案。
    """
    size = np.hypot(slope[..., 0], slope[..., 1])
    known = size > 0
    size = np.where(known, size, 1.0)
    return np.concatenate([slope / size[..., None], np.log10(size)[..., None] - cfg["practice"]["size_centre_log10"]], axis=-1), known


def chain(data):
    """连着的两条样本。返回（next, next_from）：
 
    next[i]：样本 i 的下一步是哪条样本；没有、或者不连，是 −1。
    next_from[i, c]：下一步交给模型的第 c 个团，是样本 i 的"之后"里的第几个；没有这个团是 −1。
    """
    seed, step = data["seed"], data["step"]
    where = {(int(s), int(k)): i for i, (s, k) in enumerate(zip(seed, step))}
    clumps_in = data["before"].shape[1]
    following = np.full(len(seed), -1)
    following_from = np.full((len(seed), clumps_in), -1)
    for i in range(len(seed)):
        j = where.get((int(seed[i]), int(step[i]) + 1))
        if j is None:
            continue
        after = data["after"][i][data["after_mask"][i]]
        source = []
        for c in np.flatnonzero(data["before_mask"][j]):
            same = np.flatnonzero((after == data["before"][j, c, :after.shape[1]]).all(axis=1))  # 同一张画面上的同一个团：数完全相同
            source.append(int(same[0]) if len(same) else -1)
        if source and min(source) >= 0 and len(source) == min(clumps_in, len(after)):
            following[i] = j
            following_from[i, :len(source)] = source
    return following, following_from


def chain_main(data):
    """"主要的团 + 近邻"的样本里连着的两条。返回（next, next_from），形状和含义同 chain：

    next[i]：同一条运行的下一步里，以"样本 i 的主要的团变成的最大的那个团"为主要的团的那条样本；没有是 −1
             （主要的团没了，或者它变成的团到下一步不在面积最大的几个里）。
    next_from[i, c]：下一条样本交给模型的第 c 个团，是样本 i 要答的第几个团；不是由样本 i 的主要的团变来的（一般的近邻）是 −1。
    同一张画面上的同一个团编号相同，所以按编号对。
    """
    where = {(int(s), int(k), int(i)): n for n, (s, k, i) in enumerate(zip(data["seed"], data["step"], data["before_id"][:, 0]))}
    following = np.full(len(data["seed"]), -1)
    following_from = np.full(data["before_mask"].shape, -1)
    for i in np.flatnonzero(data["after_mask"][:, 0]):
        j = where.get((int(data["seed"][i]), int(data["step"][i]) + 1, int(data["after_id"][i, 0])))
        if j is None:
            continue
        following[i] = j
        for c in np.flatnonzero(data["before_mask"][j]):
            same = np.flatnonzero(data["after_mask"][i] & (data["after_id"][i] == data["before_id"][j, c]))
            if len(same):
                following_from[i, c] = same[0]
    return following, following_from


def shape_history(data, following, steps):
    """主要的团的形状历史：往回看 steps 步，每一步 5 个数。返回（before_shape_move（样本 × 团 × 步数 × 5）,
    before_has_shape_move（样本 × 团 × 步数））。

    5 个数 = 主要的团这一步起点的 ln 面积、ln 长、ln 宽和两个朝向数（clumps.SHAPE），减去它上一步起点的同样 5 个数；
    第 k 组（k = 0 最近）是往回第 k 步的起点减去再往回一步的起点。上一步从 following（chain_main 的 next）反过来查：
    样本 i 的下一条是 j，j 的主要的团的上一步起点就是样本 i 的主要的团。只有样本 i 这一步没有分裂、合并，而且只有一条样本
    指向 j 时才算有历史；往回的每一步各自按这个条件判断，哪一步不满足，从那一步起更早的都填 0、标记为假。
    近邻一律没有形状历史（全是 0、假）。"""
    shape = clumps.to_inside(torch.as_tensor(data["before"][:, 0, :8])).numpy()[:, clumps.SHAPE]
    linked = np.flatnonzero(following >= 0)
    pointed = np.bincount(following[linked], minlength=len(following))                     # 有几条样本指向它
    quiet = ~(data["split"] | data["merge"] | data["merge_with_other"])
    usable = linked[quiet[linked] & (pointed[following[linked]] == 1)]
    previous = np.full(len(following), -1)
    previous[following[usable]] = usable
    move = np.zeros((len(following), data["before"].shape[1], steps, shape.shape[1]), np.float32)
    has = np.zeros(move.shape[:3], bool)
    now, known = np.arange(len(following)), np.ones(len(following), bool)
    for k in range(steps):
        back = previous[now]
        known = known & (back >= 0)
        move[known, 0, k] = shape[now[known]] - shape[back[known]]
        has[known, 0, k] = True
        now = np.where(known, back, 0)
    return move, has


def split_share(raw):
    """每条样本那一步里主要的团掉出去的面积占比（样本，0 到 1）：1 − 最大的一块 ÷ 各块之和。一块 = 一步以后由主要的团变来的一个团，
    大小 = 它的面积 × 它的泡里来自主要的团的占比（after_from 的第 0 列；别的团并进来的那一部分不算）。只变成一个团时是 0。
    变成的团比样本里存得下的还多时（descendants_dropped 大于 0）没存下的几块不在里面，这个数只是下限。raw：样本文件的内容。"""
    pieces = np.where(raw["after_mask"], raw["after"][:, :, 2] * raw["after_from"][:, :, 0], 0.0)
    total = pieces.sum(1)
    return np.where(total > 0, 1.0 - pieces.max(1) / np.where(total > 0, total, 1.0), 0.0)


def step_flags(raw, unseen_max, split_max=None):
    """每条样本那一步里主要的团的几件事：dict，各是一串真假（样本）。三种出事（2026-12-19 起的定义，说明见 planner/fork_test.py 开头）：
    split 分裂、bubbles 丢泡（团还在画面里，它的泡有 unseen_max 以上不在任何一个认出来的团里；或者整个团找不到了，并且不是因为
    走出了画面）、scattered 散开；不算出事的：out（出了画面）、still_there（一步以后主要的团还在）。另有 split_share：掉出去的面积占比
    （样本，0 到 1，见 split_share）。raw：样本文件的内容。
    split_max（2026-12-22 起，见本文件开头）：给了数时分裂加容差，split = 变成了不止一个团，并且 split_share 超过 split_max 或者
    变成的团没存全（descendants_dropped 大于 0）；不给 = 变成了不止一个团就算，和以前一样。"""
    still_there = raw["after_mask"][:, 0] & ~raw["lost"]
    away = raw["outside_fraction"][:, 0] + raw["left_fraction"][:, 0]       # 主要的团的泡这一步结束时在画面外面、或从尽头离了场的份额
    out = np.where(still_there, raw["after_extra"][:, 0, EXTRAS.index("at_edge")] > 0, away > 0.5)
    areas = np.where(raw["after_mask"], raw["after"][:, :, 2], 0.0)         # 主要的团变成的各个团的面积
    share = split_share(raw)
    split = raw["split"] if split_max is None else raw["split"] & ((share > split_max) | (raw["descendants_dropped"] > 0))
    return dict(split=split, bubbles=~out & (~still_there | (raw["unseen_fraction"] > unseen_max)),
                scattered=still_there & (areas.max(1) < 0.5 * areas.sum(1)), out=out, still_there=still_there, split_share=share)


def failure_labels(raw, settings):
    """“这一步会不会失败”的标准答案（见本文件开头）：返回（失败（样本，真假）, 出事（样本，真假）, 团还在而挪得远（样本，真假））；
    失败 = 后两样有一样为真。raw：样本文件的内容；settings：配置的 failure（flung_um、unseen_max；有 split_max 时分裂带容差）。"""
    flags = step_flags(raw, settings["unseen_max"], settings.get("split_max"))
    moved_um = np.hypot(*(raw["after"][:, 0, :2] - raw["before"][:, 0, :2]).T)
    event, far = flags["split"] | flags["bubbles"] | flags["scattered"], flags["still_there"] & (moved_um > settings["flung_um"])
    return event | far, event, far


def failure_weights(raw, settings):
    """“失败”这一项里每条样本的权重（见本文件开头）：这一步开始时主要的团的等效直径在 below_um 微米以下是 1，above_um 以上是 factor，
    中间线性过渡。同样大小的团上失败和没失败的样本权重相同，所以把握不会被整体抬高。raw：样本文件的内容；settings：配置的
    failure.size_weight（below_um、above_um、factor）。返回（样本）。"""
    size_um = raw["before_extra"][:, 0, EXTRAS.index("eq_diam_um")]
    share = np.clip((size_um - settings["below_um"]) / (settings["above_um"] - settings["below_um"]), 0.0, 1.0)
    return 1.0 + (settings["factor"] - 1.0) * share


def fork_first_rows(raw):
    """样本文件里每个读档分叉的第 1 步：分叉的那些样本（fork_state 不是 −1）里 clump = 0、步号最小的那一条的序号，从小到大排。"""
    opening = {}                                                  # 分叉的编号 → 它第 1 步的那条样本
    for row in np.flatnonzero((raw["fork_state"] >= 0) & (raw["clump"] == 0)):
        ident = int(raw["seed"][row])
        if ident not in opening or raw["step"][row] < raw["step"][opening[ident]]:
            opening[ident] = int(row)
    return np.array(sorted(opening.values()))


def largest_fraction(data):
    """"主要的团 + 近邻"的样本：每条样本那一步开始时画面里最大的团的面积（那一步 clump = 0 的样本里第 0 个团的面积），
    除以同一条运行第 0 步的这个数（样本）。样本文件里没有第 0 步的运行，它的样本是空值（NaN；和任何数比都不小，不算分散）。"""
    first = data["clump"] == 0
    largest = {(int(s), int(k)): float(a) for s, k, a in zip(data["seed"][first], data["step"][first], data["before"][first, 0, 2])}
    start = np.array([largest.get((int(s), 0), np.nan) for s in data["seed"]])
    now = np.array([largest[(int(s), int(k))] for s, k in zip(data["seed"], data["step"])])
    return now / start


def free_drift(data):
    """每条样本的自由漂移（样本 × 2：沿、横，微米/步）：不开声场时团一步漂多少，量出来的。样本文件的 free_drift_from 一列是量它的
    那条“全关”分叉的编号（datagen/generate.py：同一个起点、同一个坡度下 16 片全关的那条分叉；−1 = 没量，平放的运行和分叉都是）。
    取那条分叉的头一步（对着最大的团的那条样本，clump = 0）：主要的团变成的最大的团的中心 − 这一步开始时主要的团的中心，
    和闭环里“关一步声，这一步团心挪了多少”是同一种量法（planner/closed_loop.py）。同一条分叉的各步、各个团都用这一个数。
    没量的样本是 0；没有这一列的样本文件（更早造的，全是平放的）全是 0。"""
    made = np.zeros((len(data["seed"]), 2))
    if "free_drift_from" not in data:
        return made
    source = data["free_drift_from"]
    for ident in np.unique(source[source >= 0]):
        mine = np.flatnonzero((data["seed"] == ident) & (data["clump"] == 0))
        first = mine[data["step"][mine].argmin()]
        made[source == ident] = data["after"][first, 0, :2] - data["before"][first, 0, :2]
    return made


def parts(data, d):
    """样本按运行分成三份：{"train" / "validation" / "test": 样本序号}。data：样本文件的内容；d：配置的 data（seed_modulus、
    validation_remainder、test_remainder；有 fork_training 时点到的分叉的样本改归训练，见本文件开头）。不管 scope。"""
    remainder = data["seed"] % d["seed_modulus"]
    part = np.where(remainder == d["validation_remainder"], 1, np.where(remainder == d["test_remainder"], 2, 0))
    if d.get("fork_training") and "fork_state" in data:  # 点到的分叉的样本改归训练
        part[(data["fork_state"] >= 0) & np.isin(data["seed"] % FORK_STRIDE, d["fork_training"]["seeds"])
             & np.isin(data["fork_candidate"], d["fork_training"]["candidates"])] = 0
    return dict(train=np.flatnonzero(part == 0), validation=np.flatnonzero(part == 1), test=np.flatnonzero(part == 2))


def load(data_dir, cfg):
    """一批样本 → dict：

    x          训练用的张量（第一维是样本）；其中 wall 是每条样本的通道壁修正的强弱，held_steps 是声阱已经对着这个团开了几步（见本文件开头）
    next, next_from   连着的两条样本（见 chain）；配置的 data 里有 scope 时，指向"已经分散"的样本的 next 是 −1
    rows       {"train" / "validation" / "test": 样本序号}，按运行划分；配置的 data 里有 scope 时不含"已经分散"的样本
    tones_Hz   音调表
    data       样本文件（data.file，没写就是 dataset.npz）的原样内容（numpy），检验和画图用
    practice   另外出的练习题（tone、knobs、place、sound；place 已除以位置的两个刻度）；配置里没有 practice 时是 None
    配置里有 practice 时 x 里另有 sound（样本 × 团 × 3，练习题的标准答案）和 sound_known（样本 × 团，有这个团并且有答案）。
    配置里有 mix_in 时 x 里另有 mixed_true（样本 × 近邻，1 = 要答的某个团里有原来在这个近邻里的泡）。
    配置里有 features.local_field 时 x 里另有 field、field_place（见 local_field）；有 alive 时另有 alive_true（样本，1 = 主要的团还在）。
    配置里 features.shape_history 不是 0 时 x 里另有 before_shape_move、before_has_shape_move（见 shape_history）。
    配置里有 failure 时 x 里另有 failure_true（样本，1 = 这一步失败）；failure.size_weight 另给 failure_weight（样本，见 failure_weights）；
    local_field.swirl 为真时另有 swirl。features.free_drift 为真时另有 free_drift（样本 × 团 × 2，见 free_drift；一条样本里各个团同一个数）。
    """
    data = dict(np.load(Path(data_dir) / cfg["data"].get("file", "dataset.npz")))
    tones_Hz = tone_table(data_dir)
    numbers = data["before"].shape[2] - 2  # 每个泡泡团 8 个数，"之前"的另有上一步挪了多少（2 个数）
    tone, last_tone = tone_index(data["tone_Hz"], tones_Hz), tone_index(data["last_tone_Hz"], tones_Hz)
    knobs = knob_numbers(data["tone_Hz"], data["duration_s"], data["strength"], data["timing_rad"], cfg)
    last_knobs = knob_numbers(data["last_tone_Hz"], data["last_duration_s"], data["last_strength"], data["last_timing_rad"], cfg)
    last_tone[~data["has_history"]] = len(tones_Hz)  # 第一步没有上一步：用表外的一个序号表示
    last_knobs[~data["has_history"]] = 0.0
    number = lambda v: torch.as_tensor(np.asarray(v), dtype=torch.float32)
    x = dict(
        before_inside=clumps.to_inside(number(data["before"][:, :, :numbers])), before_move=number(data["before"][:, :, numbers:]),
        before_has_move=torch.as_tensor(data["before_has_move"]), before_mask=torch.as_tensor(data["before_mask"]),
        after_inside=clumps.to_inside(number(data["after"])), after_mask=torch.as_tensor(data["after_mask"]),
        tone=torch.as_tensor(tone), knobs=number(knobs), last_tone=torch.as_tensor(last_tone), last_knobs=number(last_knobs),
        has_history=torch.as_tensor(data["has_history"]),
        wall=number(data["wall_strength"] if "wall_strength" in data else np.zeros(len(tone))),
        held_steps=number(np.where((data["step_class"] == DESIGNED) & (data["target_slot"] == 0), data["hold_step"], 0)
                          if "step_class" in data else np.zeros(len(tone))),
    )
    if cfg.get("mix_in"):
        x["mixed_true"] = number(((data["after_from"][:, :, 1:] > 0) & data["after_mask"][:, :, None]).any(axis=1) & data["before_mask"][:, 1:])
    if cfg.get("alive"):
        x["alive_true"] = number(~data["lost"])
    if cfg.get("failure"):
        x["failure_true"] = number(failure_labels(data, cfg["failure"])[0])
        if cfg["failure"].get("size_weight"):
            x["failure_weight"] = number(failure_weights(data, cfg["failure"]["size_weight"]))
    if cfg["features"].get("free_drift"):
        x["free_drift"] = number(free_drift(data))[:, None].expand(-1, data["before"].shape[1], -1).contiguous()
    if cfg["features"].get("local_field"):
        x.update(local_field(data_dir, cfg, x))
    practice = None
    if cfg.get("practice"):
        made = np.load(HERE / cfg["practice"]["file"])
        answer, known = sound_answer(made["sample_slope"], cfg)
        x.update(sound=number(answer), sound_known=torch.as_tensor(known & data["before_mask"]))
        answer, known = sound_answer(made["slope"], cfg)
        index = made["tone"][known].astype(np.int64)
        f = cfg["features"]
        practice = dict(  # 时长不进"听声音"的小网络，这里照样本的时长填
            tone=torch.as_tensor(index), sound=number(answer[known]),
            knobs=torch.as_tensor(knob_numbers(tones_Hz[index], np.full(len(index), data["duration_s"][0]), made["strength"][known],
                                               made["timing_rad"][known], cfg)),
            place=number(made["place_um"][known] / np.array([f["along_scale_um"], f["across_scale_um"]])))
    following, following_from = chain_main(data) if cfg["data"].get("main_clump") else chain(data)
    if cfg["features"].get("shape_history"):
        move, has = shape_history(data, following, cfg["features"]["shape_history"])
        x.update(before_shape_move=torch.as_tensor(move), before_has_shape_move=torch.as_tensor(has))
    d = cfg["data"]
    rows = parts(data, d)
    if d.get("scope"):  # 从"已经分散"的状态开始的样本不用
        gone = largest_fraction(data) < d["scope"]["largest_fraction_min"]
        rows = {name: r[~gone[r]] for name, r in rows.items()}
        following[np.isin(following, np.flatnonzero(gone))] = -1
    return dict(x=x, next=torch.as_tensor(following), next_from=torch.as_tensor(following_from), rows=rows, tones_Hz=tones_Hz, data=data,
                practice=practice)


def take(x, rows):
    """取出这几条样本，作为网络的一批输入（和它们的真实答案）。"""
    return {name: values[rows] for name, values in x.items()}
