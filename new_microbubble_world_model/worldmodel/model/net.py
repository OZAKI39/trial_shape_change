"""响应模型：旋钮 + 此刻最大的 4 个泡泡团 → 一步以后的泡泡团，写在固定个数的格子里。

三段（和已定的方案一一对应）：
  1. 图网络：每个泡泡团是一个点，每两个团之间有连线。每个点先按"自己的数 + 旋钮"写一条笔记，
     再和别的点互相传几轮消息（消息里带着两个团的相对位置和间隙），笔记里就有了"周围有谁"。
  2. 读出：固定个数的格子，每个格子把所有的笔记都看一遍，各有各的侧重（注意力），看几遍。
  3. 作答：每个格子先指出"我写的是由哪个团变来的"（对 4 个团各指几成，加起来是 1），
     再写出"这一格有没有泡泡团"和这个泡泡团一步以后的 9 个数。
     这 9 个数 = 原样 + 改动量：原样是被指的那几个团现在的数按指的成数平均（只指一个团时就是那个团现在的数），
     网络只写改动量。泡泡团一步只挪几微米，而位置本身有几千微米，所以让网络写改动量。

泡泡团的数直接进、直接出，中间没有"压成隐藏的数"的那一层；笔记只在这一步里用，不传到下一步。

配置里 features.wall_strength 为真时（2026-12-14 起），旋钮那一串数后面多接一个数：这条样本的通道壁修正的强弱（batch 的 wall；
data.py）。它不是旋钮，是这条运行的水有多“稠”的一个说明：同样的旋钮，壁越强团走得越慢。不写这一项时网络和以前一样。

配置里有 practice（练习题）时，网络里多一小块"听声音"：看这一步的旋钮和一个团的位置，写出"这个位置的声音是什么样"
的一串数（声音笔记），和别的数一起写进这个团的笔记。训练时另有一个小出口让它回答练习题（这个位置的声音朝哪边变大、
变大得多快，标准答案由声场公式算）；模型用的时候仍然只吃旋钮和泡泡团。
配置里 loss.spread 为真时，每个格子多答一个数：位置的"把握范围"（以这个团的等效直径为单位）。

配置里有 mix_in 时（只用于"主要的团 + 近邻"的样本），多一个出口和一道前提：
  出口：消息传完以后，每个近邻的笔记和主要的团的笔记一起交给一个两层的小网络，写出"这个近邻的泡会混进主要的团变成的团里"的把握。
  前提：格子读笔记之前，"混进来了"的近邻的笔记上加一串学出来的数。哪些近邻算"混进来了"由 batch 里的 mixed 给
        （训练时给真实的；想看"如果它混进来了"就给假设的）；没给就按模型自己的把握过半算。

配置里有 features.local_field 时（2026-12-15 起；这时不能再有 practice，两样同时写就报错）：“旋钮 → 声场”这一段不让网络学，
改用公式算（field.py 的声场公式层，没有可以训练的数）。每个团的笔记的输入里，"声音笔记"的位置换成这个团所在位置的 8 个数
（相对声压、斜率、曲率、团的朝向相对声场）。batch 带着预先算好的 field、field_place 时，位置和 field_place 相同的团直接用，
对不上的团现算（连着两步时第二步的主要的团是模型自己答的位置）；没带就全部现算。local_field.drive_level 为真时，
"读旋钮"那一小块的输入里本步和上一步各多一个数：驱动强度 L（没有上一步时是 0）。声压的绝对大小不在那 8 个数里，只在 L 里。
配置里 features.plate_knobs 写成 false 时：16 片各自的强弱、强弱 × cos（先后）、强弱 × sin（先后）不再直接交给"读旋钮"那一小块
（本步和上一步各去掉 48 个数），只留音调、时长、驱动强度；声场公式层照旧从 batch 的 knobs 里取它们来算声场。不写 = true。
配置里有 alive 时（只用于"主要的团 + 近邻"的样本）多一个出口：消息传完以后（"混进来"那一步之后），主要的团的笔记交给一个
两层的小网络，写出"主要的团一步以后还在不在画面里"的把握。
配置里 features.shape_history 是 1 或 3 时（2026-12-16 起）：每个团的笔记的输入里多"形状历史"：往回看几步，每一步 6 个数
= 这个团的形状那一步变了多少（5 个数，data.shape_history；除以 SHAPE_MOVE_SCALE，没有历史时是 0）和"有没有这一步的历史"的标记。
只有主要的团有，近邻的全是 0。不写或者写 0 时没有这项输入，网络和以前一样。
配置的 features.local_field.swirl 为真时（2026-12-20 起，“改动清单（第四轮）”改动 1）：每个团的声场数从 8 个变成 9 个，第 9 个是团心处的
漩涡数（field.py）。batch 带着预先算好的 swirl、field_place 时，位置相同的团直接用，其余现算（field_swirl）。不写时仍是 8 个。
配置里有 failure 时（同一轮；只用于"主要的团 + 近邻"的样本）多一个出口，做法同 alive：消息传完以后，主要的团的笔记交给一个两层的
小网络，写出"这一步会不会失败"的把握（失败 = 出事或被甩，标准答案见 data.py）。模型分两层回答：第一层是这个把握，
第二层是"没失败的话团走到哪、形状怎么变"（各个格子的答案）。
配置里 features.free_drift 为真时（2026-12-28 起，README 第 67.7、69 节）：每个团的笔记的输入里多 2 个数，接在最后——自由漂移
= 不开声场时这个团一步漂多少（沿、横，微米；batch 的 free_drift，批 × 团 × 2），除以 features.free_drift_scale_um（照比例缩，不取对数：
全关时团挪的就是它，是一条斜率 1 的直线；推力大、通道壁减慢少的团一步能漂几百微米，所以它的单位比“上一步挪了多少”的大）。
芯片斜放时浮力有一个沿通道的分量，团自己会漂；这个数是量出来的（data.py 的 free_drift；闭环里关一步声量，planner/closed_loop.py），
不是从坡度算的。平放的样本里它是 0。不写这一项时没有这 2 个输入，网络和以前一样。
配置里有 features.free_drift_share 时（2026-12-29 起，“对第 70 节的答复”第二部分；要同时有 features.free_drift 和 features.local_field）：
自由漂移另外直接加进位置的答案——位置（沿、横）= 原样 + 网络写的改动量 × move_scale_um + S × 自由漂移（drift_passed）。
S 是“推力漏过去几成”：S = (e1 + e2) / 2 × I + (e1 − e2) / 2 × [[c, s], [s, −c]]。e1、e2 是作答时每个格子多写的 2 个数（share：另一个
线性层，读同样的格子，过 sigmoid 落在 0–1 之间），e1 是声场最陡的方向上漏过去的份额，e2 是最平的方向上的；(c, s) 是这个团所在位置
“曲率的偏向”那 2 个声场数的方向（公式层算好的，不让网络学），全关时是 (0, 0)，S = (e1 + e2) / 2 × I。为什么：坑里的团被恒定的力
推着时，一步的位移 = 没有推力时的位移 + 份额 × 自由漂移，份额只看坑在这个方向有多硬，不看推力多大；长条的坑只拦横跨沟的推力，
所以份额分方向。起点：share 的权重是 0，偏置取让 e1 = e2 = free_drift_share.start 的值（“推力几乎全漏过去”，网络学的是坑拦住多少）。
平放的样本自由漂移是 0，这一项是 0，答案和不写这一项时逐位相同。作为输入的那 2 个数照旧留着（失败出口要靠它认出“漂得远”）。
"""

import math

import torch
from torch import nn

from . import clumps
from .data import DISCS, KNOB_NUMBERS, plate_drive
from .field import LEAN, LocalField, drive_level

SHAPE_MOVE_SCALE = 0.1  # 形状历史的 5 个数进网络之前除以它（一步里形状的对数变化大多在 0.1 上下）


def layers(inputs, width, outputs):
    """两层的小网络。"""
    return nn.Sequential(nn.Linear(inputs, width), nn.GELU(), nn.Linear(width, outputs))


def answered(out):
    """模型的哪些格子算答案：（算不算（批 × 格子）, 每个格子"有泡泡团"的把握）。把握过半的格子算；模型有"还在不在"的出口时，
    一个格子都没有过半、而这个出口的把握过半的样本里，把握最高的那个格子也算。检验、连着往后推、组合模型换形状都按这个读法。"""
    sure = out["presence"].sigmoid()
    present = sure > 0.5
    if "alive" in out:
        rescued = ~present.any(1) & (out["alive"] > 0)
        present[rescued, sure[rescued].argmax(1)] = True
    return present, sure


class Readout(nn.Module):
    """格子读一遍笔记：格子之间先互相看一眼（免得两个格子写同一个团），再各自去看笔记，再各自想一想。"""

    def __init__(self, width, heads):
        super().__init__()
        self.among = nn.MultiheadAttention(width, heads, batch_first=True)
        self.look = nn.MultiheadAttention(width, heads, batch_first=True)
        self.think = layers(width, 4 * width, width)
        self.norm_among, self.norm_look, self.norm_think = nn.LayerNorm(width), nn.LayerNorm(width), nn.LayerNorm(width)

    def forward(self, slots, notes, absent):
        """返回新的格子；absent：哪些位置没有泡泡团。"""
        a = self.norm_among(slots)
        slots = slots + self.among(a, a, a, need_weights=False)[0]
        slots = slots + self.look(self.norm_look(slots), notes, notes, key_padding_mask=absent, need_weights=False)[0]
        return slots + self.think(self.norm_think(slots))


class ResponseModel(nn.Module):
    def __init__(self, cfg, tones):
        """cfg：configs/model.json 的内容；tones：音调表里有几个音调。"""
        super().__init__()
        f, n, d = cfg["features"], cfg["network"], cfg["data"]
        width = n["width"]
        # 9 个数各自减去多少、除以多少再进网络；位置的改动量以 move_scale_um 为单位
        self.register_buffer("shift", torch.tensor([0.0, 0.0, math.log(f["area_scale_um2"]), math.log(f["length_scale_um"]),
                                                    math.log(f["width_scale_um"]), 0.0, 0.0, 0.0, 0.0]))
        self.register_buffer("scale", torch.tensor([f["along_scale_um"], f["across_scale_um"]] + [1.0] * 7))
        self.register_buffer("change_unit", torch.tensor([f["move_scale_um"]] * 2 + [1.0] * 7))
        self.move_scale_um, self.gap_scale_um = f["move_scale_um"], f["gap_scale_um"]
        self.tone = nn.Embedding(tones + 1, n["tone_width"])  # 最后一个 = "没有上一步"
        self.wall = bool(f.get("wall_strength"))                       # 通道壁修正的强弱也读进去
        self.practice, self.spread = bool(cfg.get("practice")), bool(cfg.get("loss", {}).get("spread"))
        self.local_field = bool(f.get("local_field"))                  # 团所在位置的声场由公式算好交给网络
        if self.local_field and self.practice:
            raise ValueError("features.local_field 和 practice 不能同时用：声场由公式算时不做练习题")
        self.tone_scale_Hz = f["tone_scale_Hz"]
        self.level = self.local_field and bool(f["local_field"].get("drive_level"))   # 驱动强度 L 也读进去
        self.plates = bool(f.get("plate_knobs", True))                 # 每片的强弱和先后直接交给"读旋钮"那一小块
        self.knobs = layers(2 * (n["tone_width"] + (KNOB_NUMBERS if self.plates else 2) + self.level) + 1 + self.wall, width, width)
        if self.local_field:
            self.field = LocalField(f["local_field"])
        sound_note = n["sound_note"] if self.practice else self.field.count if self.local_field else 0
        if self.practice:
            sizes = [n["tone_width"] + KNOB_NUMBERS - 1 + 2] + [n["sound_width"]] * n["sound_layers"]
            self.sound = nn.Sequential(*(part for a, b in zip(sizes, sizes[1:]) for part in (nn.Linear(a, b), nn.GELU())),
                                       nn.Linear(n["sound_width"], sound_note))
            self.sound_answer = nn.Linear(sound_note, 3)  # 练习题的答案：斜率的方向（2 个数）和大小（1 个数）
        self.shape_history = f.get("shape_history", 0)                 # 形状历史往回看几步（0 = 没有这项输入）
        self.free_drift = bool(f.get("free_drift"))                    # 自由漂移（不开声场时这个团一步漂多少）也读进去
        self.free_drift_scale_um = f.get("free_drift_scale_um")
        self.note = layers(len(clumps.INSIDE) + 3 + width + sound_note + 6 * self.shape_history + 2 * self.free_drift, width, width)
        self.message = nn.ModuleList(layers(2 * width + 3, width, width) for _ in range(n["message_rounds"]))
        self.update = nn.ModuleList(layers(2 * width, width, width) for _ in range(n["message_rounds"]))
        self.main_clump = bool(d.get("main_clump"))  # "主要的团 + 近邻"的样本：第 0 个团是主要的团，只答它
        self.rank = nn.Parameter(torch.zeros(d["clumps_in"], width))   # 第几个团（面积从大到小；main_clump 时第 0 个是主要的团，其余从近到远）
        self.slots = nn.Parameter(torch.randn(d["slots_out"], width) * 0.5)
        self.readout = nn.ModuleList(Readout(width, n["heads"]) for _ in range(n["readout_layers"]))
        self.norm = nn.LayerNorm(width)
        if not self.main_clump:
            self.point_slot, self.point_note = nn.Linear(width, width), nn.Linear(width, width)  # 格子指向哪个团
            # 一开始第 k 个格子指着第 k 个团（格子比团多，后面的格子从头再轮一遍），所以没训练时的答案就是"每个团都不动"
            lean = torch.zeros(d["slots_out"], d["clumps_in"])
            lean[torch.arange(d["slots_out"]), torch.arange(d["slots_out"]) % d["clumps_in"]] = n["point_start"]
            self.point_lean = nn.Parameter(lean)
        self.answer = nn.Linear(width, 1 + len(clumps.INSIDE) + self.spread)
        nn.init.zeros_(self.answer.weight)  # 一开始改动量是 0，答案就是"原样"
        nn.init.zeros_(self.answer.bias)
        self.drift_share = f.get("free_drift_share")                   # 自由漂移直接加进位置的答案（见本文件开头）；None = 不加
        if self.drift_share:
            self.share = nn.Linear(width, 2)                           # 每个格子的 e1、e2（过 sigmoid 之前）
            nn.init.zeros_(self.share.weight)                          # 一开始每个格子的份额都是 start
            nn.init.constant_(self.share.bias, math.log(self.drift_share["start"] / (1 - self.drift_share["start"])))
        self.mix_in = bool(cfg.get("mix_in"))
        if self.mix_in:
            self.mix = layers(2 * width, width, 1)           # 这个近邻的泡会不会混进来
            self.mixed = nn.Parameter(torch.zeros(width))    # "混进来了"加在近邻笔记上的一串数；一开始是 0，加了等于没加
        self.alive_out = bool(cfg.get("alive"))
        if self.alive_out:
            self.alive = layers(width, width, 1)             # 主要的团一步以后还在不在画面里
        self.failure_out = bool(cfg.get("failure"))
        if self.failure_out:
            self.failure = layers(width, width, 1)           # 这一步会不会失败（出事或被甩）

    def read_knobs(self, knobs, has_history=None):
        """一步旋钮的一串数（批 × KNOB_NUMBERS）→ 交给"读旋钮"那一小块的数：plate_knobs 为假时只留音调、时长；
        要驱动强度时后面接上 L（has_history 给了时，没有上一步的样本 L 填 0）。"""
        seen = [knobs if self.plates else knobs[:, :2]]
        if self.level:
            level = drive_level((knobs[:, 2:2 + DISCS] ** 2).sum(-1))
            seen.append((level if has_history is None else level * has_history.float())[:, None])
        return torch.cat(seen, dim=-1)

    @staticmethod
    def helmet_place(batch, inside):
        """声场公式层要的各个团的位置（批 × 团 × 2：沿、横，微米），在 helmet 自己的坐标里：batch 带着 aim_um（批 × 2：这一步 helmet 的
        对准点，沿、横，微米；helmet 跟着团走时由 planner/closed_loop.py 给）时是团的位置减去它；不带时 helmet 在原点不动，就是团的位置。"""
        place = inside[..., :2].detach()
        return place - batch["aim_um"][:, None] if "aim_um" in batch else place

    def field_raw(self, batch, inside, there):
        """每个团所在位置的 6 个原始量（批 × 团 × 6，双精度；没有的团是 0）。batch 带着 field、field_place 时，
        位置和 field_place 相同的团用预先算好的，其余现算（位置照 helmet_place 换到 helmet 自己的坐标里）。"""
        frequency, drive = plate_drive(batch["knobs"], self.tone_scale_Hz)
        raw = torch.zeros(*there.shape, 6, dtype=torch.float64)
        need = there
        if "field" in batch:
            same = there & (batch["field_place"] == inside[..., :2]).all(-1)
            raw[same] = batch["field"][same]
            need = there & ~same
        if need.any():
            sample, clump = torch.nonzero(need, as_tuple=True)
            raw[sample, clump] = self.field.raw(frequency[sample], drive[sample], self.helmet_place(batch, inside)[sample, clump])
        return raw

    def field_swirl(self, batch, inside, there):
        """每个团所在位置的漩涡数（批 × 团，双精度；没有的团是 0）。batch 带着 swirl、field_place 时，位置和 field_place 相同的团
        用预先算好的，其余现算；做法同 field_raw。"""
        frequency, drive = plate_drive(batch["knobs"], self.tone_scale_Hz)
        swirl = torch.zeros(there.shape, dtype=torch.float64)
        need = there
        if "swirl" in batch:
            same = there & (batch["field_place"] == inside[..., :2]).all(-1)
            swirl[same] = batch["swirl"][same]
            need = there & ~same
        if need.any():
            sample, clump = torch.nonzero(need, as_tuple=True)
            swirl[sample, clump] = self.field.swirl(frequency[sample], drive[sample], self.helmet_place(batch, inside)[sample, clump])
        return swirl

    def field_numbers(self, batch, inside, there):
        """每个团所在位置的 8 个数（批 × 团 × 8）：field_raw 的 6 个原始量，经 LocalField.numbers 整理；local_field.swirl 为真时
        后面接上漩涡数（field_swirl），共 9 个。"""
        frequency, _ = plate_drive(batch["knobs"], self.tone_scale_Hz)
        swirl = self.field_swirl(batch, inside, there) if self.field.with_swirl else None
        return self.field.numbers(self.field_raw(batch, inside, there), frequency, (batch["knobs"][:, 2:2 + DISCS] ** 2).sum(-1),
                                  inside[..., 5:7].detach(), there, swirl)

    @staticmethod
    def drift_passed(share, points, free_drift, field, there):
        """自由漂移里漏过去的那一截 S × 自由漂移（批 × 格子 × 2：沿、横，微米；S 见本文件开头）。
        share（批 × 格子 × 2）：e1、e2，声场最陡的方向上、最平的方向上各漏过去几成；points（批 × 格子 × 团）：每个格子对每个团指了几成；
        free_drift（批 × 团 × 2）；field（批 × 团 × 声场数）：公式层给的声场数；there（批 × 团）：有没有这个团。
        格子指着哪个团，就用哪个团的自由漂移和 (c, s)，按指的成数平均（同 reference 的做法）。(c, s) = “曲率的偏向”那 2 个数
        （两倍角记法，指着最陡的方向）归一化以后的方向；这 2 个数是 0（全关、各个方向一样陡）时取 (0, 0)。"""
        lean = field[..., LEAN]
        size = lean.norm(dim=-1, keepdim=True)
        way = torch.where(size > 0, lean / size.clamp_min(1e-30), torch.zeros_like(lean)) * there[..., None]
        c, s = (points @ way).unbind(-1)
        drift = points @ (free_drift * there[..., None])
        even, odd = share.sum(-1) / 2, (share[..., 0] - share[..., 1]) / 2
        return torch.stack([even * drift[..., 0] + odd * (c * drift[..., 0] + s * drift[..., 1]),
                            even * drift[..., 1] + odd * (s * drift[..., 0] - c * drift[..., 1])], dim=-1)

    def listen(self, tone, knobs, place):
        """"听声音"：tone（批）音调序号，knobs（批, KNOB_NUMBERS）这一步旋钮的一串数，
        place（批, 个数, 2）位置（沿、横，已除以 along_scale_um、across_scale_um）→ 每个位置的声音笔记（批, 个数, sound_note）。"""
        seen = torch.cat([self.tone(tone), knobs[:, :1], knobs[:, 2:]], dim=-1)  # 时长和"声音朝哪边变大"无关，不给
        return self.sound(torch.cat([seen[:, None].expand(-1, place.shape[1], -1), place], dim=-1))

    def forward(self, batch):
        """batch：data.take 给出的一批（用到 before_*、tone、knobs、last_tone、last_knobs、has_history；features.wall_strength 为真时另用 wall；
        有 features.local_field 时 field、field_place（和 local_field.swirl 为真时的 swirl）可有可无；features.shape_history 不是 0 时
        另用 before_shape_move、before_has_shape_move；features.free_drift 为真时另用 free_drift）。
        有 features.free_drift_share 时返回的 dict 里另有 drift_share（批, 格子, 2）：每个格子的 e1、e2。

        返回 dict：presence（批, 格子）这一格有没有泡泡团（没过 sigmoid 的数）；inside（批, 格子, 9）这一格的泡泡团；
        reference（批, 格子, 9）原样；points（批, 格子, 团）每个格子对每个团指了几成。
        main_clump 时：只有主要的团（第 0 个）和每个近邻之间有连线，每个格子都指着主要的团（答案 = 主要的团原样 + 改动量）。
        有练习题时另有 sound（批, 团, 3）：每个团所在位置练习题的答案；loss.spread 为真时另有 spread（批, 格子）：位置的把握范围。
        有 mix_in 时另有 mix（批, 近邻）：每个近邻"泡会混进来"的把握（没过 sigmoid 的数）；这时 batch 里可以有
        mixed（批, 近邻；1 = 这个近邻混进来了），没有就按 mix 过半算。
        有 alive 时另有 alive（批）：主要的团一步以后还在不在的把握（没过 sigmoid 的数）。
        有 failure 时另有 failure（批）：这一步会不会失败的把握（没过 sigmoid 的数）。
        """
        inside, there = batch["before_inside"], batch["before_mask"]
        knobs = self.knobs(torch.cat([self.tone(batch["tone"]), self.read_knobs(batch["knobs"]),
                                      self.tone(batch["last_tone"]), self.read_knobs(batch["last_knobs"], batch["has_history"]),
                                      batch["has_history"][:, None].float()] + ([batch["wall"][:, None]] if self.wall else []), dim=-1))
        moved = batch["before_has_move"][..., None].float()
        seen = [(inside - self.shift) / self.scale, batch["before_move"] / self.move_scale_um * moved, moved,
                knobs[:, None].expand(-1, inside.shape[1], -1)]
        if self.practice:
            sound = self.listen(batch["tone"], batch["knobs"], seen[0][..., :2])
            seen.append(sound)
        if self.local_field:
            field = self.field_numbers(batch, inside, there)
            seen.append(field)
        if self.shape_history:
            known = batch["before_has_shape_move"].float()
            seen += [(batch["before_shape_move"] / SHAPE_MOVE_SCALE * known[..., None]).flatten(2), known]
        if self.free_drift:
            seen.append(batch["free_drift"] / self.free_drift_scale_um)
        notes = self.note(torch.cat(seen, dim=-1))
        # 连线上的数：从这个团看另一个团在哪（沿、横），两个团的边缘隔多远（中心距 ÷ 两个半径之和，取对数）
        apart = inside[:, None, :, :2] - inside[:, :, None, :2]                      # [批, 收, 发, 2]
        radius = clumps.diameter_um(inside) / 2
        gap = ((apart ** 2).sum(-1) + 1e-6).sqrt() / (radius[:, :, None] + radius[:, None, :])
        link = torch.cat([apart / self.gap_scale_um, gap.log()[..., None]], dim=-1)
        linked = (there[:, :, None] & there[:, None, :] & ~torch.eye(inside.shape[1], dtype=torch.bool, device=inside.device))[..., None]
        if self.main_clump:  # 中心节点：两头里有一头是主要的团的连线才留
            centre = torch.arange(inside.shape[1], device=inside.device) == 0
            linked = linked & (centre[:, None] | centre[None, :])[None, :, :, None]
        for message, update in zip(self.message, self.update):
            pairs = torch.cat([notes[:, :, None].expand(-1, -1, inside.shape[1], -1),
                               notes[:, None].expand(-1, inside.shape[1], -1, -1), link], dim=-1)
            heard = (message(pairs) * linked).sum(dim=2)
            notes = notes + update(torch.cat([notes, heard], dim=-1))
        notes = notes + self.rank
        if self.mix_in:
            mix = self.mix(torch.cat([notes[:, 1:], notes[:, :1].expand(-1, notes.shape[1] - 1, -1)], dim=-1))[..., 0]
            mixed = batch["mixed"] if "mixed" in batch else ((mix > 0) & there[:, 1:]).float()
            notes = torch.cat([notes[:, :1], notes[:, 1:] + mixed[..., None] * self.mixed], dim=1)
        if self.alive_out:
            alive = self.alive(notes[:, 0])[..., 0]
        if self.failure_out:
            failure = self.failure(notes[:, 0])[..., 0]
        slots = self.slots[None].expand(len(inside), -1, -1)
        for readout in self.readout:
            slots = readout(slots, notes, ~there)
        slots = self.norm(slots)
        if self.main_clump:
            points = torch.zeros(*slots.shape[:2], inside.shape[1], dtype=inside.dtype, device=inside.device)
            points[..., 0] = 1.0
        else:
            aim = self.point_slot(slots) @ self.point_note(notes).transpose(1, 2) / math.sqrt(slots.shape[-1]) + self.point_lean
            points = aim.masked_fill(~there[:, None, :], -torch.inf).softmax(dim=-1)
        reference = points @ (inside * there[..., None])
        answer = self.answer(slots)
        numbers = 1 + len(clumps.INSIDE)
        said = reference + answer[..., 1:numbers] * self.change_unit
        if self.drift_share:                                           # 位置另加漏过去的那一截自由漂移
            share = self.share(slots).sigmoid()
            said = torch.cat([said[..., :2] + self.drift_passed(share, points, batch["free_drift"], field, there), said[..., 2:]], dim=-1)
        out = dict(presence=answer[..., 0], inside=said, reference=reference, points=points)
        if self.drift_share:
            out["drift_share"] = share
        if self.practice:
            out["sound"] = self.sound_answer(sound)
        if self.spread:
            out["spread"] = answer[..., numbers].exp()
        if self.mix_in:
            out["mix"] = mix
        if self.alive_out:
            out["alive"] = alive
        if self.failure_out:
            out["failure"] = failure
        return out
