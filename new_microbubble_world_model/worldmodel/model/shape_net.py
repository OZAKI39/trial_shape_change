"""形状小网络（2026-12-17 起）：团保持完整时，主要的团这一步形状怎么变。接在模型 B 后面用（组合模型 WithShapeNet），
模型 B 照旧管位置、团的个数、"混进来"和"还在不在"。读模型的地方都用这里的 load_model。

用法（在本工程根目录，用带 PyTorch 的环境，见 README）：
    python -m worldmodel.model.shape_net CONFIG_JSON DATA_DIR BASE_DIR OUT_DIR [--train-runs-fraction 数]
CONFIG_JSON = configs/shape_net.json（15 个输入）或 configs/shape_net_held.json（多一个"声阱已开几步"，见下面）；换随机种子时用
只改了 training.seed 的拷贝。BASE_DIR = 配的大模型的文件夹（模型 B，从本工程根目录写起）：声场公式层的设置、样本文件、
训练 / 验证 / 测试的分法都取它存的配置，范围（data.scope）取 CONFIG_JSON 的。
OUT_DIR 必须是新文件夹，它就是组合模型的文件夹：写出 shape_net.pt（网络的参数、输入的均值和标准差、输出的标准差、配置、
输入的名单 inputs）、TRAINING.json（每一遍的训练和验证误差、留下的是第几遍、样本数、用了哪几条训练运行）、BASE.json（配的大模型的文件夹）。
--train-runs-fraction（2026-12-18 起，默认 1）：只用这么大比例的训练运行（数据量—准确率曲线用；fewer_runs）。验证、测试样本不变，
    挑最好的一遍照旧用全部验证样本；输入的均值、标准差和输出的标准差在留下的训练样本上量。

小网络（ShapeNet）：
    输入 15 个数（INPUTS 的前 15 个，FIRST_INPUTS），都是主要的团这一步的：声场公式层在它所在位置给出的 8 个数（和模型 B 用的
    同一套，朝向用这个团自己的两个朝向数）、驱动强度（field.drive_level，16 片强弱的平方和取对数）、音调（MHz）、ln 面积、
    扁的程度（两个朝向数的模）、腰、实心度、通道壁修正的强弱。配置里 inputs.held_steps 为真时（2026-12-18 起）另有第 16 个：
    声阱已经对着这个团开了几步（data.py 的 held_steps；随机步、捞回来的一步、对着别的团的设计步是 0），喂 min(它, HELD_MAX)。
    它是动作的一部分（控制器自己知道对着哪个团、开的哪种声阱、开了几步），连着往后推时每一步用这一步自己的。
    配置里有 inputs.field_extent 时（2026-12-19 起，“改动清单（第二轮）”改动 3；{radius_factor: 0.8}）：声场的 8 个数和"松"的方向 n 改用
    按这个团的实际范围量的那一份（field.py：步长 = radius_factor × 等效半径，|p|² 和斜率取 5 个点的平均），输入还是那 15 个；训练时、
    组合模型里都现算（main_raw）。大模型照旧用在中心量的那一份。这个设置随配置存在 shape_net.pt 里，没有就是在中心量。
    配的大模型的配置里 features.local_field.swirl 为真时（2026-12-20 起，“改动清单（第四轮）”改动 1）另读主要的团团心处的漩涡数
    （INPUTS 的 swirl；和大模型读的第 9 个声场数是同一个数，训练时取预先算好的，组合模型里取 ResponseModel.field_swirl 的），
    输入从 15 个变成 16 个。
    每个数减去训练样本上的均值、再除以标准差。网络读哪几个输入存在 shape_net.pt 的 inputs 里；没存的（2026-12-17、18 训的）就是 15 个。
    输出 5 个数（OUTPUTS）= 这一步的变化：ln 长、ln 宽、两个朝向数的变化 Δq 沿声场"松"的方向 n 的分量（Δq·n）、垂直于它的分量
    （Δq₀n₁ − Δq₁n₀）、ln 面积。n 就是 LocalField.loose。网络答的是每个数除以训练样本上的标准差以后的值。
    两层，每层 network.width 个单元（GELU）。误差 = 绝对值误差（除以标准差以后 5 个数的平均）。
训练样本：主要的团一步以后还在（after_mask 的第 0 个为真、lost 为假）的样本；范围之外的（data.scope，见 data.py）不用。
    配置的 data 一节里除了说明以外的各项（scope；2026-12-19 起可以有 fork_training = 哪些分叉的样本进训练，见 data.py）都盖在大模型
    存的配置的 data 上再读样本。
    真实的变化 = 主要的团变成的最大的那个团（after 的第 0 个）减去主要的团（before 的第 0 个），按 change 换成 5 个数。
    AdamW；学习率按余弦曲线从 learning_rate 降到 0（每一批更新一次）；留下验证误差最小的那一遍。

组合模型（WithShapeNet）：对外的用法和 ResponseModel 一样（forward(batch) 返回同样的几项），里面多做三件事：
    1. 小网络先答一步：用这一批里主要的团现在的数（before_inside 的第 0 个）和它所在位置的声场（ResponseModel.field_raw：
       位置和预先算好的相同就用预先算好的，否则现算；算好的原始量也交给大模型，它就不用再算一遍）；读"声阱已开几步"的小网络
       另用这一批的 held_steps。
    2. 把变化加到现在的形状上（apply）：ln 长、ln 宽、ln 面积各加上答的变化；两个朝向数 q 加上 沿 × n + 垂直 × (n₁, −n₀)，
       再把 q 的模改成 tanh(max(ln 长 − ln 宽, 0) ÷ 2)，让扁的程度和长、宽一致（clumps.to_inside 里扁的程度就是这个数）。
    3. 大模型照常作答；按 net.answered 的读法它正好答了一个格子时，这个格子的 5 个形状数（clumps.SHAPE）换成第 2 步的结果；
       答了 0 个或不止 1 个格子时不换。位置、腰、实心度、"有没有团"、混进来、"还在不在"、reference 都是大模型的原样。
    连着往后推（check.own_main_start）拿到的是换过形状的答案，下一步小网络就从它出发。
组合模型可以再接一个档次头（2026-12-18 起，level_head.py；模型文件夹里有 level_head.pt 时 load_model 接上）：小网络一个参数都不动，
    档次头读小网络第二层的数，多给一项 aspect_bins（这一步长宽比变化的分布）；打开 draw_aspect 时，连推的每一步从这个分布里抽
    长宽比的变化（见 WithShapeNet）。
"""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import clumps, data
from .data import DISCS, plate_drive
from .field import LocalField, drive_level
from .net import ResponseModel, answered

HERE = Path(__file__).resolve().parents[2]
INPUTS = ("relative_pressure", "slope_along", "slope_across", "mean_curvature", "curvature_lean_1", "curvature_lean_2",
          "heading_along_loose", "heading_across_loose", "drive_level", "tone_MHz", "ln_area", "flatness", "waist", "solidity", "wall",
          "held_steps", "swirl")    # seen 给的全部输入；一个小网络读其中哪几个，存在 shape_net.pt 的 inputs 里
FIRST_INPUTS = INPUTS[:15]          # 2026-12-17 起的 15 个输入；shape_net.pt 里没存 inputs 的模型就是这 15 个
HELD_MAX = 11                       # 声阱已开几步最多喂到这么多（训练样本里最大就是 11）
OUTPUTS = ("ln_length", "ln_width", "heading_along_loose", "heading_across_loose", "ln_area")


def seen(layer, raw, frequency_Hz, power, main, wall, held, swirl=None):
    """小网络的全部输入（批 × 17，顺序同 INPUTS）和声场"松"的方向 n（批 × 2，双精度）。
    layer：声场公式层（LocalField）；raw：主要的团所在位置的 6 个原始量（批 × 6）；frequency_Hz、power：这一步的频率、
    16 片强弱的平方和（批）；main：主要的团的 9 个数（批 × 9）；wall：通道壁修正的强弱（批）；held：声阱已经对着这个团开了几步
    （批，data.py 的 held_steps），超过 HELD_MAX 的按 HELD_MAX；swirl：主要的团团心处的漩涡数（批），不给时这一列是 0
    （不读它的小网络用不着）。"""
    numbers = layer.numbers(raw[:, None], frequency_Hz, power, main[:, None, 5:7], torch.ones(len(main), 1, dtype=torch.bool))[:, 0]
    swirl = torch.zeros(len(main)) if swirl is None else swirl.float()
    inputs = torch.cat([numbers, drive_level(power)[:, None], (frequency_Hz / 1e6).float()[:, None], main[:, 2:3],
                        main[:, 5:7].norm(dim=-1, keepdim=True), main[:, 7:9], wall[:, None], held.clamp(max=HELD_MAX)[:, None], swirl[:, None]],
                       dim=-1)
    return inputs, layer.loose(raw)


def main_raw(layer, raw, frequency_Hz, drive, main, extent):
    """小网络读的主要的团所在位置的 6 个原始量（批 × 6）。extent：配置的 inputs.field_extent，没有（None）时就是在中心量的 raw
    （批 × 6，已经算好的）；有时按这个团的实际范围现算（LocalField.raw 的 h_m、spread）。frequency_Hz（批）、drive（批 × 片）：
    这一步的频率和每片的“强弱 × e^(i × 先后)”；main：主要的团的 9 个数（批 × 9）。"""
    if extent is None:
        return raw
    return layer.raw(frequency_Hz, drive, main[:, :2].detach(), layer.extent_step(main[:, 2].detach(), extent["radius_factor"]), spread=True)


def change(main, after, n):
    """真实的一步变化（批 × 5，顺序同 OUTPUTS）：after − main（都是 9 个数），两个朝向数的变化拆成沿 n 和垂直于 n 的分量。"""
    delta, n = after - main, n.to(main.dtype)
    return torch.stack([delta[:, 3], delta[:, 4], (delta[:, 5:7] * n).sum(-1), delta[:, 5] * n[:, 1] - delta[:, 6] * n[:, 0], delta[:, 2]], dim=-1)


def apply(main, step, n):
    """主要的团现在的 9 个数（批 × 9）加上一步的变化 step（批 × 5，顺序同 OUTPUTS）→ 一步以后的 9 个数（只改 clumps.SHAPE 那 5 个）。"""
    n = n.to(main.dtype)
    after = main.clone()
    after[:, 2], after[:, 3], after[:, 4] = main[:, 2] + step[:, 4], main[:, 3] + step[:, 0], main[:, 4] + step[:, 1]
    q = main[:, 5:7] + step[:, 2:3] * n + step[:, 3:4] * torch.stack([n[:, 1], -n[:, 0]], dim=-1)
    flat = torch.tanh((after[:, 3] - after[:, 4]).clamp_min(0.0) / 2)
    after[:, 5:7] = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12) * flat[:, None]
    return after


class ShapeNet(nn.Module):
    """names 里的几个输入（INPUTS 里的名字，按 INPUTS 的顺序；默认 FIRST_INPUTS 的 15 个）→ 一步的 5 个变化。
    输入的均值、标准差和输出的标准差是训练样本上量的，存在模型里（不训练）。"""

    def __init__(self, width, names=FIRST_INPUTS, extent=None):
        super().__init__()
        self.names = tuple(names)
        self.extent = extent                                        # 配置的 inputs.field_extent：声场按团的实际范围量（None = 在中心量）
        self.pick = [INPUTS.index(name) for name in self.names]     # seen 给的全部输入里取哪几列
        self.net = nn.Sequential(nn.Linear(len(self.names), width), nn.GELU(), nn.Linear(width, width), nn.GELU(), nn.Linear(width, len(OUTPUTS)))
        self.register_buffer("in_mean", torch.zeros(len(self.names)))
        self.register_buffer("in_std", torch.ones(len(self.names)))
        self.register_buffer("out_std", torch.ones(len(OUTPUTS)))

    def features(self, inputs):
        """seen 给的全部输入（批 × 17，原样；只读 names 那几列）→ 第二层 GELU 之后的数（批 × width）：最后一层看到的就是它们，
        档次头（level_head.py）也读它们。"""
        return self.net[:-1]((inputs[:, self.pick] - self.in_mean) / self.in_std)

    def forward(self, inputs):
        """seen 给的全部输入（批 × 17，原样）→ 网络答的变化（批 × 5，除以输出的标准差以后的值；乘 out_std 就是原样的单位）。"""
        return self.net[-1](self.features(inputs))


class WithShapeNet(nn.Module):
    """组合模型：大模型（ResponseModel，带声场公式层）+ 形状小网络，见本文件开头。
    levels：档次头（level_head.LevelHead，2026-12-18 起；没有就是 None）。有它时小网络第二层的数只算一次，交给小网络的最后一层，
    也交给档次头；输出多一项 aspect_bins（批 × 箱数）：主要的团（或裂开后最大的那块）这一步长宽比的变化 Δa = Δln 长 − Δln 宽
    落在各箱的概率。别的各项算法不变。
    draw_aspect：抽样的开关，默认 None（关）。设成一个 torch.Generator 就打开（只在有档次头时起作用）：这一步的 Δa 不用小网络的答案，
    从 aspect_bins 里抽（LevelHead.draw，随机数取自这个 Generator，结果可以重现）；大小的变化 Δs = (Δln 长 + Δln 宽) ÷ 2 仍用小网络的，
    换回 Δln 长 = Δs + Δa ÷ 2、Δln 宽 = Δs − Δa ÷ 2 再交给 apply。关着时输出和没有档次头时逐位相同。"""

    def __init__(self, base, shape, levels=None):
        super().__init__()
        self.base, self.shape, self.levels = base, shape, levels
        self.draw_aspect = None

    def forward(self, batch):
        inside, there = batch["before_inside"], batch["before_mask"]
        raw = self.base.field_raw(batch, inside, there)
        here = dict(field=raw, field_place=inside[..., :2])           # 算好的声场交给大模型，它不用再算一遍
        if self.base.field.with_swirl:
            here["swirl"] = self.base.field_swirl(batch, inside, there)
        out = self.base(dict(batch, **here))
        frequency, drive = plate_drive(batch["knobs"], self.base.tone_scale_Hz)
        inputs, n = seen(self.base.field, main_raw(self.base.field, raw[:, 0], frequency, drive, inside[:, 0], self.shape.extent), frequency,
                         (batch["knobs"][:, 2:2 + DISCS] ** 2).sum(-1), inside[:, 0], batch["wall"], batch["held_steps"],
                         here["swirl"][:, 0] if "swirl" in here else None)
        hidden = self.shape.features(inputs)
        step, extra = self.shape.net[-1](hidden) * self.shape.out_std, {}
        if self.levels is not None:
            extra["aspect_bins"] = self.levels(hidden).softmax(-1)
            if self.draw_aspect is not None:
                size, aspect = (step[:, 0] + step[:, 1]) / 2, self.levels.draw(extra["aspect_bins"], self.draw_aspect)
                step = torch.cat([(size + aspect / 2)[:, None], (size - aspect / 2)[:, None], step[:, 2:]], dim=-1)
        after = apply(inside[:, 0], step, n)
        present, _ = answered(out)
        one = torch.nonzero(present.sum(1) == 1)[:, 0]
        slot = present[one].float().argmax(1)
        shaped = out["inside"].clone()
        shaped[one, slot, clumps.SHAPE] = after[one, clumps.SHAPE]
        return dict(out, inside=shaped, **extra)


def load_model(model_dir, field_discs=None):
    """读一个模型文件夹 → (模型（eval 状态）, 配置, 音调表)。三个检验程序（以后的规划器也）都用它。
    field_discs：给了（一份圆片清单的路径，相对工程根目录）就把大模型的声场公式层换成这份清单（features.local_field.discs；
    2026-12-28 起，换了阵列的闭环用，README 第 65 节）；圆片的数不存在模型文件里，权重一个不动，返回的配置里也是换过的。
    文件夹里有 shape_net.pt 时是组合模型：按 BASE.json 读出大模型、包上小网络（读哪几个输入按 shape_net.pt 存的 inputs，
    没存就是 FIRST_INPUTS），配置和音调表是大模型的；
    另有 level_head.pt 时（2026-12-18 起）再接上档次头（模型的 levels；头的配置在 levels.config 里）：它存的五档界线要和
    clumps.LEVEL_EDGES 相同，不同就报错。没有 shape_net.pt 就是一个 ResponseModel（model.pt），和以前一样。"""
    from .level_head import LevelHead             # level_head 要用本文件里的东西，所以在这里才读进来
    model_dir = Path(model_dir)
    combined = (model_dir / "shape_net.pt").exists()
    base_dir = HERE / json.loads((model_dir / "BASE.json").read_text())["base_dir"] if combined else model_dir
    saved = torch.load(base_dir / "model.pt", weights_only=True)
    if field_discs is not None:
        features = saved["config"]["features"]
        saved["config"] = dict(saved["config"], features=dict(features, local_field=dict(features["local_field"], discs=field_discs)))
    model = ResponseModel(saved["config"], len(saved["tones_Hz"]))
    model.load_state_dict(saved["state"])
    if combined:
        made = torch.load(model_dir / "shape_net.pt", weights_only=True)
        width = made["config"]["network"]["width"]
        shape = ShapeNet(width, made.get("inputs", FIRST_INPUTS), made["config"].get("inputs", {}).get("field_extent"))
        shape.load_state_dict(made["state"])
        levels = None
        if (model_dir / "level_head.pt").exists():
            head = torch.load(model_dir / "level_head.pt", weights_only=True)
            if tuple(head["config"]["levels"]["edges"]) != clumps.LEVEL_EDGES:
                raise ValueError(f"{model_dir / 'level_head.pt'} 存的五档界线 {head['config']['levels']['edges']} 和 clumps.LEVEL_EDGES {clumps.LEVEL_EDGES} 不同")
            levels = LevelHead(head["config"], width)
            levels.load_state_dict(head["state"])
        model = WithShapeNet(model, shape, levels)
    model.eval()
    return model, saved["config"], saved["tones_Hz"]


def training_samples(data_dir, base, cfg):
    """小网络（和档次头，level_head.py）用的样本：主要的团一步以后还在（after_mask 的第 0 个为真、lost 为假）、在范围之内的样本。
    base：配的大模型存的配置（声场公式层的设置、样本文件、分法）；cfg：小网络的配置（data 一节除了说明以外的各项盖在 base 的 data 上：
    scope、fork_training；inputs.field_extent：声场按团的实际范围量）。返回 dict：inputs（样本 × 17，seen 给的全部输入，顺序同 INPUTS）、
    target（真实的一步变化，样本 × 5，顺序同 OUTPUTS）、rows（{"train" / "validation" / "test": 这些样本的序号}）、seed（每条样本是哪条运行的）。"""
    loaded = data.load(data_dir, dict(base, data=dict(base["data"], **{name: value for name, value in cfg["data"].items() if name != "use"})))
    x, raw = loaded["x"], loaded["data"]
    kept = x["after_mask"][:, 0].numpy() & ~raw["lost"]          # 主要的团一步以后还在
    rows = {name: torch.as_tensor(r[kept[r]]) for name, r in loaded["rows"].items()}
    frequency, drive = plate_drive(x["knobs"], base["features"]["tone_scale_Hz"])
    layer = LocalField(base["features"]["local_field"])
    here = main_raw(layer, x["field"][:, 0], frequency, drive, x["before_inside"][:, 0], cfg.get("inputs", {}).get("field_extent"))
    inputs, n = seen(layer, here, frequency, (x["knobs"][:, 2:2 + DISCS] ** 2).sum(-1), x["before_inside"][:, 0], x["wall"], x["held_steps"],
                     x["swirl"][:, 0] if "swirl" in x else None)
    return dict(inputs=inputs, target=change(x["before_inside"][:, 0], x["after_inside"][:, 0], n), rows=rows, seed=raw["seed"])


def fewer_runs(rows, seed, fraction):
    """只留一部分训练运行：训练样本所在的运行（种子排好序）用 np.random.default_rng(0).permutation 打乱一次，取前 round(fraction × 条数) 条，
    所以小的比例取的运行包含在大的比例里。验证、测试样本不动。返回（新的 rows, 留下的运行的种子（按打乱后的顺序））。"""
    runs = np.random.default_rng(0).permutation(np.unique(seed[rows["train"].numpy()]))
    chosen = runs[:round(fraction * len(runs))]
    return dict(rows, train=rows["train"][torch.as_tensor(np.isin(seed[rows["train"].numpy()], chosen))]), chosen


def main(config_file, data_dir, base_dir, out_dir, train_runs_fraction=1.0):
    cfg = json.loads(Path(config_file).read_text())
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True)
    t = cfg["training"]
    torch.set_num_threads(t["threads"])
    torch.manual_seed(t["seed"])
    started = time.time()
    base = torch.load(Path(base_dir) / "model.pt", weights_only=True)["config"]
    made = training_samples(data_dir, base, cfg)
    rows, runs = fewer_runs(made["rows"], made["seed"], train_runs_fraction)
    inputs, target = made["inputs"], made["target"]
    extra = [name for name, used in (("held_steps", cfg.get("inputs", {}).get("held_steps")), ("swirl", base["features"]["local_field"].get("swirl")))
             if used]                                            # 15 个之外还读哪几个
    net = ShapeNet(cfg["network"]["width"], FIRST_INPUTS + tuple(extra), cfg.get("inputs", {}).get("field_extent"))
    train_in, train_out = inputs[rows["train"]], target[rows["train"]]
    net.in_mean.copy_(train_in[:, net.pick].mean(0))
    net.in_std.copy_(train_in[:, net.pick].std(0))
    net.out_std.copy_(train_out.std(0))
    error = lambda given, wanted: (net(given) - wanted / net.out_std).abs().mean()
    optimiser = torch.optim.AdamW(net.parameters(), lr=t["learning_rate"], weight_decay=t["weight_decay"])
    batches = math.ceil(len(train_in) / t["batch"])
    schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda k: 0.5 * (1.0 + math.cos(math.pi * k / (t["epochs"] * batches))))
    history, best, state = [], None, None
    for epoch in range(1, t["epochs"] + 1):
        order, total = torch.randperm(len(train_in)), 0.0
        for k in range(batches):
            pick = order[k * t["batch"]:(k + 1) * t["batch"]]
            loss = error(train_in[pick], train_out[pick])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
            total += float(loss) * len(pick)
        with torch.no_grad():
            validation = float(error(inputs[rows["validation"]], target[rows["validation"]]))
        history.append(dict(epoch=epoch, train=total / len(train_in), validation=validation, seconds=time.time() - started))
        if best is None or validation < best["validation"]:
            best, state = history[-1], copy.deepcopy(net.state_dict())
        print(f"epoch {epoch:4d}  train {history[-1]['train']:.4f}  validation {validation:.4f}  best {best['epoch']}", flush=True)
    base_name = str(Path(base_dir).resolve().relative_to(HERE))
    torch.save(dict(state=state, config=cfg, inputs=list(net.names)), out_dir / "shape_net.pt")
    (out_dir / "BASE.json").write_text(json.dumps(dict(base_dir=base_name), indent=1) + "\n")
    record = dict(data_dir=str(Path(data_dir).resolve()), base_dir=base_name, config=cfg, torch=torch.__version__, seconds=time.time() - started,
                  parameters=sum(p.numel() for p in net.parameters()), inputs=net.names, outputs=OUTPUTS,
                  samples={name: int(len(r)) for name, r in rows.items()},
                  train_runs=dict(fraction=train_runs_fraction, count=int(len(runs)), seeds=sorted(int(s) for s in runs)),
                  best_epoch=best["epoch"], best=best, history=history)
    (out_dir / "TRAINING.json").write_text(json.dumps(record, indent=1, ensure_ascii=False))
    print("samples", record["samples"], "parameters", record["parameters"], "best epoch", best["epoch"], f"{record['seconds']:.0f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("config_file", "data_dir", "base_dir", "out_dir"):
        parser.add_argument(name)
    parser.add_argument("--train-runs-fraction", type=float, default=1.0)
    given = parser.parse_args()
    main(given.config_file, given.data_dir, given.base_dir, given.out_dir, given.train_runs_fraction)
