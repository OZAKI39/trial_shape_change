"""形状小网络（2026-12-17 起）：团保持完整时，主要的团这一步形状怎么变。接在模型 B 后面用（组合模型 WithShapeNet），
模型 B 照旧管位置、团的个数、"混进来"和"还在不在"。读模型的地方都用这里的 load_model。

用法（在本工程根目录，用带 PyTorch 的环境，见 README）：
    python -m worldmodel.model.shape_net CONFIG_JSON DATA_DIR BASE_DIR OUT_DIR
CONFIG_JSON = configs/shape_net.json（换随机种子时用只改了 training.seed 的拷贝）。BASE_DIR = 配的大模型的文件夹（模型 B，
从本工程根目录写起）：声场公式层的设置、样本文件、训练 / 验证 / 测试的分法都取它存的配置，范围（data.scope）取 CONFIG_JSON 的。
OUT_DIR 必须是新文件夹，它就是组合模型的文件夹：写出 shape_net.pt（网络的参数、输入的均值和标准差、输出的标准差、配置）、
TRAINING.json（每一遍的训练和验证误差、留下的是第几遍、样本数）、BASE.json（配的大模型的文件夹）。

小网络（ShapeNet）：
    输入 15 个数（INPUTS），都是主要的团这一步的：声场公式层在它所在位置给出的 8 个数（和模型 B 用的同一套，朝向用这个团
    自己的两个朝向数）、驱动强度（field.drive_level，16 片强弱的平方和取对数）、音调（MHz）、ln 面积、扁的程度（两个朝向数的模）、
    腰、实心度、通道壁修正的强弱。每个数减去训练样本上的均值、再除以标准差。
    输出 5 个数（OUTPUTS）= 这一步的变化：ln 长、ln 宽、两个朝向数的变化 Δq 沿声场"松"的方向 n 的分量（Δq·n）、垂直于它的分量
    （Δq₀n₁ − Δq₁n₀）、ln 面积。n 就是 LocalField.loose。网络答的是每个数除以训练样本上的标准差以后的值。
    两层，每层 network.width 个单元（GELU）。误差 = 绝对值误差（除以标准差以后 5 个数的平均）。
训练样本：主要的团一步以后还在（after_mask 的第 0 个为真、lost 为假）的样本；范围之外的（data.scope，见 data.py）不用。
    真实的变化 = 主要的团变成的最大的那个团（after 的第 0 个）减去主要的团（before 的第 0 个），按 change 换成 5 个数。
    AdamW；学习率按余弦曲线从 learning_rate 降到 0（每一批更新一次）；留下验证误差最小的那一遍。

组合模型（WithShapeNet）：对外的用法和 ResponseModel 一样（forward(batch) 返回同样的几项），里面多做三件事：
    1. 小网络先答一步：用这一批里主要的团现在的数（before_inside 的第 0 个）和它所在位置的声场（ResponseModel.field_raw：
       位置和预先算好的相同就用预先算好的，否则现算；算好的原始量也交给大模型，它就不用再算一遍）。
    2. 把变化加到现在的形状上（apply）：ln 长、ln 宽、ln 面积各加上答的变化；两个朝向数 q 加上 沿 × n + 垂直 × (n₁, −n₀)，
       再把 q 的模改成 tanh(max(ln 长 − ln 宽, 0) ÷ 2)，让扁的程度和长、宽一致（clumps.to_inside 里扁的程度就是这个数）。
    3. 大模型照常作答；按 net.answered 的读法它正好答了一个格子时，这个格子的 5 个形状数（clumps.SHAPE）换成第 2 步的结果；
       答了 0 个或不止 1 个格子时不换。位置、腰、实心度、"有没有团"、混进来、"还在不在"、reference 都是大模型的原样。
    连着往后推（check.own_main_start）拿到的是换过形状的答案，下一步小网络就从它出发。
组合模型可以再接一个档次头（2026-12-18 起，level_head.py；模型文件夹里有 level_head.pt 时 load_model 接上）：小网络一个参数都不动，
    档次头读小网络第二层的数，多给一项 aspect_bins（这一步长宽比变化的分布）；打开 draw_aspect 时，连推的每一步从这个分布里抽
    长宽比的变化（见 WithShapeNet）。
"""

import copy
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch import nn

from . import clumps, data
from .data import DISCS, plate_drive
from .field import LocalField, drive_level
from .net import ResponseModel, answered

HERE = Path(__file__).resolve().parents[2]
INPUTS = ("relative_pressure", "slope_along", "slope_across", "mean_curvature", "curvature_lean_1", "curvature_lean_2",
          "heading_along_loose", "heading_across_loose", "drive_level", "tone_MHz", "ln_area", "flatness", "waist", "solidity", "wall")
OUTPUTS = ("ln_length", "ln_width", "heading_along_loose", "heading_across_loose", "ln_area")


def seen(layer, raw, frequency_Hz, power, main, wall):
    """小网络的 15 个输入（批 × 15，顺序同 INPUTS）和声场"松"的方向 n（批 × 2，双精度）。
    layer：声场公式层（LocalField）；raw：主要的团所在位置的 6 个原始量（批 × 6）；frequency_Hz、power：这一步的频率、
    16 片强弱的平方和（批）；main：主要的团的 9 个数（批 × 9）；wall：通道壁修正的强弱（批）。"""
    numbers = layer.numbers(raw[:, None], frequency_Hz, power, main[:, None, 5:7], torch.ones(len(main), 1, dtype=torch.bool))[:, 0]
    inputs = torch.cat([numbers, drive_level(power)[:, None], (frequency_Hz / 1e6).float()[:, None], main[:, 2:3],
                        main[:, 5:7].norm(dim=-1, keepdim=True), main[:, 7:9], wall[:, None]], dim=-1)
    return inputs, layer.loose(raw)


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
    """15 个输入 → 一步的 5 个变化。输入的均值、标准差和输出的标准差是训练样本上量的，存在模型里（不训练）。"""

    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(len(INPUTS), width), nn.GELU(), nn.Linear(width, width), nn.GELU(), nn.Linear(width, len(OUTPUTS)))
        self.register_buffer("in_mean", torch.zeros(len(INPUTS)))
        self.register_buffer("in_std", torch.ones(len(INPUTS)))
        self.register_buffer("out_std", torch.ones(len(OUTPUTS)))

    def features(self, inputs):
        """输入（批 × 15，原样）→ 第二层 GELU 之后的数（批 × width）：最后一层看到的就是它们，档次头（level_head.py）也读它们。"""
        return self.net[:-1]((inputs - self.in_mean) / self.in_std)

    def forward(self, inputs):
        """输入（批 × 15，原样）→ 网络答的变化（批 × 5，除以输出的标准差以后的值；乘 out_std 就是原样的单位）。"""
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
        out = self.base(dict(batch, field=raw, field_place=inside[..., :2]))
        frequency, _ = plate_drive(batch["knobs"], self.base.tone_scale_Hz)
        inputs, n = seen(self.base.field, raw[:, 0], frequency, (batch["knobs"][:, 2:2 + DISCS] ** 2).sum(-1), inside[:, 0], batch["wall"])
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


def load_model(model_dir):
    """读一个模型文件夹 → (模型（eval 状态）, 配置, 音调表)。三个检验程序（以后的规划器也）都用它。
    文件夹里有 shape_net.pt 时是组合模型：按 BASE.json 读出大模型、包上小网络，配置和音调表是大模型的；
    另有 level_head.pt 时（2026-12-18 起）再接上档次头（模型的 levels；头的配置在 levels.config 里）：它存的五档界线要和
    clumps.LEVEL_EDGES 相同，不同就报错。没有 shape_net.pt 就是一个 ResponseModel（model.pt），和以前一样。"""
    from .level_head import LevelHead             # level_head 要用本文件里的东西，所以在这里才读进来
    model_dir = Path(model_dir)
    combined = (model_dir / "shape_net.pt").exists()
    base_dir = HERE / json.loads((model_dir / "BASE.json").read_text())["base_dir"] if combined else model_dir
    saved = torch.load(base_dir / "model.pt", weights_only=True)
    model = ResponseModel(saved["config"], len(saved["tones_Hz"]))
    model.load_state_dict(saved["state"])
    if combined:
        made = torch.load(model_dir / "shape_net.pt", weights_only=True)
        width = made["config"]["network"]["width"]
        shape = ShapeNet(width)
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


def training_samples(data_dir, base, scope):
    """小网络（和档次头，level_head.py）用的样本：主要的团一步以后还在（after_mask 的第 0 个为真、lost 为假）、在范围 scope 之内的样本。
    base：配的大模型存的配置（声场公式层的设置、样本文件、分法）。返回 dict：inputs（样本 × 15，顺序同 INPUTS）、target（真实的一步变化，
    样本 × 5，顺序同 OUTPUTS）、rows（{"train" / "validation" / "test": 这些样本的序号}）。"""
    loaded = data.load(data_dir, dict(base, data=dict(base["data"], scope=scope)))
    x, raw = loaded["x"], loaded["data"]
    kept = x["after_mask"][:, 0].numpy() & ~raw["lost"]          # 主要的团一步以后还在
    rows = {name: torch.as_tensor(r[kept[r]]) for name, r in loaded["rows"].items()}
    frequency, _ = plate_drive(x["knobs"], base["features"]["tone_scale_Hz"])
    inputs, n = seen(LocalField(base["features"]["local_field"]), x["field"][:, 0], frequency, (x["knobs"][:, 2:2 + DISCS] ** 2).sum(-1),
                     x["before_inside"][:, 0], x["wall"])
    return dict(inputs=inputs, target=change(x["before_inside"][:, 0], x["after_inside"][:, 0], n), rows=rows)


def main(config_file, data_dir, base_dir, out_dir):
    cfg = json.loads(Path(config_file).read_text())
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True)
    t = cfg["training"]
    torch.set_num_threads(t["threads"])
    torch.manual_seed(t["seed"])
    started = time.time()
    base = torch.load(Path(base_dir) / "model.pt", weights_only=True)["config"]
    made = training_samples(data_dir, base, cfg["data"]["scope"])
    inputs, target, rows = made["inputs"], made["target"], made["rows"]
    net = ShapeNet(cfg["network"]["width"])
    train_in, train_out = inputs[rows["train"]], target[rows["train"]]
    net.in_mean.copy_(train_in.mean(0))
    net.in_std.copy_(train_in.std(0))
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
    torch.save(dict(state=state, config=cfg), out_dir / "shape_net.pt")
    (out_dir / "BASE.json").write_text(json.dumps(dict(base_dir=base_name), indent=1) + "\n")
    record = dict(data_dir=str(Path(data_dir).resolve()), base_dir=base_name, config=cfg, torch=torch.__version__, seconds=time.time() - started,
                  parameters=sum(p.numel() for p in net.parameters()), inputs=INPUTS, outputs=OUTPUTS,
                  samples={name: int(len(r)) for name, r in rows.items()}, best_epoch=best["epoch"], best=best, history=history)
    (out_dir / "TRAINING.json").write_text(json.dumps(record, indent=1, ensure_ascii=False))
    print("samples", record["samples"], "parameters", record["parameters"], "best epoch", best["epoch"], f"{record['seconds']:.0f} s")


if __name__ == "__main__":
    main(*sys.argv[1:5])
