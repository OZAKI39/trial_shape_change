"""档次头（2026-12-18 起）：接在形状小网络第二层的数后面，给出主要的团这一步长宽比的变化 Δa = Δln 长 − Δln 宽 落在各个箱里的概率。
形状小网络和模型 B 一个参数都不动，只训练这个头。整段落在五档（clumps.elongation_level）里的概率不由它直接给：check_holds 打开组合模型的
draw_aspect 抽样连推，check_levels 把三个种子的抽样合起来。

用法（在本工程根目录，用带 PyTorch 的环境，见 README）：
    python -m worldmodel.model.level_head CONFIG_JSON DATA_DIR SHAPE_DIR OUT_DIR
CONFIG_JSON = configs/level_head.json（换随机种子时用只改了 training.seed 的拷贝）。SHAPE_DIR = 种子 k 的组合模型的文件夹（README 第 43 节，
从本工程根目录写起）；头接在它的小网络上，样本、范围、训练 / 验证的分法都和这个小网络的相同（范围取小网络存的配置）。
OUT_DIR 必须是新文件夹，它就是带档次头的组合模型的文件夹：shape_net.pt、BASE.json 从 SHAPE_DIR 原样复制；level_head.pt（头的参数和配置：
箱、软标签的宽度、五档的界线、随机数种子）；TRAINING.json（每一遍的训练和验证交叉熵、留下的是第几遍、样本数、训练样本一步 Δa 的
第 1 和第 99 百分位、落在箱的范围里的占几成）。

箱（配置的 bins）：count 个，从 first 起，每个宽 width（56 个，−0.675 到 +0.725，宽 0.025）。五档的界线 ±0.10、±0.40 正好落在箱边上，
    所以换界线不用重训，把箱重新加起来就行（新界线也要落在箱边上）。
软标签（soft_labels）：真实的 Δa 对每个箱的标签 = 以 Δa 为中心、标准差 σ = sigma_in_widths × 箱宽的高斯落在这个箱里的面积；第一个和最后一个
    箱向外延到无穷，所以每条样本的标签合起来是 1（Farebrother 2024 的 HL-Gauss）。
头（LevelHead）：小网络第二层 GELU 之后的数（width 个）→ hidden 个（GELU）→ 箱数个 logits；softmax 以后就是各箱的概率。
训练：小网络冻住，只训练头。误差 = 交叉熵（软标签乘各箱的对数概率，加起来取负，对样本取平均）。AdamW；学习率按余弦曲线从 learning_rate
    降到 0（每一批更新一次）；留下验证交叉熵最小的那一遍。
"""

import copy
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .shape_net import HERE, load_model, training_samples


class LevelHead(nn.Module):
    """小网络第二层的数（批 × width_in）→ 各箱的 logits（批 × 箱数）。config：头的配置（configs/level_head.json 的内容）；
    edges：箱边（箱数 + 1 个，从配置算出，随参数一起存）。"""

    def __init__(self, config, width_in):
        super().__init__()
        bins, hidden = config["bins"], config["network"]["hidden"]
        self.config = config
        self.net = nn.Sequential(nn.Linear(width_in, hidden), nn.GELU(), nn.Linear(hidden, bins["count"]))
        self.register_buffer("edges", (bins["first"] + bins["width"] * torch.arange(bins["count"] + 1, dtype=torch.float64)).float())

    def forward(self, hidden):
        return self.net(hidden)

    def draw(self, probabilities, generator):
        """每一行按概率（批 × 箱数）抽一个箱，再在这个箱里均匀取一个数 → Δa（批）；随机数取自 generator（torch.Generator）。"""
        pick = torch.multinomial(probabilities, 1, generator=generator)[:, 0]
        low, high = self.edges[:-1][pick], self.edges[1:][pick]
        return low + (high - low) * torch.rand(len(pick), generator=generator)


def soft_labels(delta, edges, sigma):
    """真实的 Δa（样本）→ 各箱的软标签（样本 × 箱数，每行合起来是 1）。edges：箱边；sigma：高斯的标准差。第一个和最后一个箱向外延到无穷。"""
    inner = torch.special.ndtr((edges[1:-1].double()[None] - delta.double()[:, None]) / sigma)
    ones = torch.ones(len(delta), 1, dtype=torch.float64)
    cumulative = torch.cat([torch.zeros_like(ones), inner, ones], dim=1)
    return (cumulative[:, 1:] - cumulative[:, :-1]).float()


def main(config_file, data_dir, shape_dir, out_dir):
    cfg = json.loads(Path(config_file).read_text())
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True)
    t = cfg["training"]
    torch.set_num_threads(t["threads"])
    torch.manual_seed(t["seed"])
    started = time.time()
    combined, base, _ = load_model(shape_dir)          # 种子 k 的组合模型：只用它的小网络（冻住）和配的大模型存的配置
    scope = torch.load(Path(shape_dir) / "shape_net.pt", weights_only=True)["config"]["data"]["scope"]
    made = training_samples(data_dir, base, scope)
    rows = made["rows"]
    with torch.no_grad():
        hidden = combined.shape.features(made["inputs"])
    delta = made["target"][:, 0] - made["target"][:, 1]                 # 一步的 Δa = Δln 长 − Δln 宽
    head = LevelHead(cfg, hidden.shape[1])
    labels = soft_labels(delta, head.edges, cfg["bins"]["sigma_in_widths"] * cfg["bins"]["width"])
    train_in, train_out = hidden[rows["train"]], labels[rows["train"]]
    error = lambda given, wanted: -(wanted * head(given).log_softmax(-1)).sum(-1).mean()
    optimiser = torch.optim.AdamW(head.parameters(), lr=t["learning_rate"], weight_decay=t["weight_decay"])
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
            validation = float(error(hidden[rows["validation"]], labels[rows["validation"]]))
        history.append(dict(epoch=epoch, train=total / len(train_in), validation=validation, seconds=time.time() - started))
        if best is None or validation < best["validation"]:
            best, state = history[-1], copy.deepcopy(head.state_dict())
        print(f"epoch {epoch:4d}  train {history[-1]['train']:.4f}  validation {validation:.4f}  best {best['epoch']}", flush=True)
    for name in ("shape_net.pt", "BASE.json"):
        shutil.copyfile(Path(shape_dir) / name, out_dir / name)
    torch.save(dict(state=state, config=cfg), out_dir / "level_head.pt")
    train_delta = delta[rows["train"]].numpy()
    record = dict(data_dir=str(Path(data_dir).resolve()), shape_dir=str(Path(shape_dir).resolve().relative_to(HERE)),
                  base_dir=json.loads((Path(shape_dir) / "BASE.json").read_text())["base_dir"], config=cfg, torch=torch.__version__,
                  seconds=time.time() - started, parameters=sum(p.numel() for p in head.parameters()),
                  samples={name: int(len(r)) for name, r in rows.items()},
                  train_step_change=dict(percentile_1=float(np.percentile(train_delta, 1)), percentile_99=float(np.percentile(train_delta, 99)),
                                         inside_bins=float(np.mean((train_delta >= float(head.edges[0])) & (train_delta <= float(head.edges[-1]))))),
                  best_epoch=best["epoch"], best=best, history=history)
    (out_dir / "TRAINING.json").write_text(json.dumps(record, indent=1, ensure_ascii=False))
    print("samples", record["samples"], "parameters", record["parameters"], "best epoch", best["epoch"], f"{record['seconds']:.0f} s")


if __name__ == "__main__":
    main(*sys.argv[1:5])
