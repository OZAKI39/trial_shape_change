"""核对（2026-12-18 之二的改动清单，改动 1 的判据三没满足时“先查代码”）：新的小网络是不是真的读了“声阱已开几步”、读了有没有用。
在 data/20261215_pretrain_512 的验证样本上（和训练时挑最好的一遍用的是同一批），旧的（第 43 节，15 个输入）和新的（16 个输入）
同一个种子成对比：
    inputs            小网络读几个输入；新的第 16 个输入在训练样本上的均值、标准差（缩放用的 in_mean、in_std）
    validation_error  一步的验证误差（和训练时同一个算法：5 个变化除以输出的标准差以后的绝对值误差，样本上平均），
                      全部验证样本、“已开几步”不是 0 的（设计步、声阱对着主要的团、hold_step ≥ 1）、是 0 的，各算一次
    aspect_by_held    对着主要的团的设计步按 hold_step 分组（0–1、2–5、6 以上）：真实的、旧的、新的一步长宽比变化 Δln(长/宽)
                      的绝对值的中位数（清单里的图：头两步 0.060，第 6 步以后 0.039）
    response          新的小网络在“已开几步”不是 0 的验证样本上，把这一项换成 0 以后，答的 Δln(长/宽) 变了多少（绝对值的中位数）
用法（在本工程根目录，用带 PyTorch 的环境）：PYTHONPATH=. python models/20261218_held_steps/check_held_input.py OUT_JSON
"""

import json
import sys

import numpy as np
import torch

from worldmodel.model.data import DESIGNED
from worldmodel.model.shape_net import load_model, training_samples

DATA = "data/20261215_pretrain_512"
GROUPS = ((0, 1), (2, 5), (6, 99))      # hold_step 的分组（含两头）

base = torch.load("models/20261215_field/field_no_plates_seed0/model.pt", weights_only=True)["config"]
made = training_samples(DATA, base, dict(largest_fraction_min=0.5))
inputs, target, val = made["inputs"], made["target"], made["rows"]["validation"]
raw = np.load(f"{DATA}/dataset_main_clump.npz")
aimed = torch.as_tensor((raw["step_class"] == DESIGNED) & (raw["target_slot"] == 0))[val]
hold_step = torch.as_tensor(raw["hold_step"])[val]
held = inputs[val, -1] > 0
aspect = lambda change: (change[:, 0] - change[:, 1]).abs()          # 一步的 |Δln 长 − Δln 宽|
record = {}
for k in range(3):
    nets = dict(old=load_model(f"models/20261217_shape_net/field_no_plates_shape_net_seed{k}")[0].shape,
                new=load_model(f"models/20261218_held_steps/field_no_plates_held_steps_seed{k}")[0].shape)
    zeroed = inputs[val].clone()
    zeroed[:, -1] = 0.0
    with torch.no_grad():
        error = {name: (net(inputs[val]) - target[val] / net.out_std).abs().mean(1) for name, net in nets.items()}
        said = {name: net(inputs[val]) * net.out_std for name, net in nets.items()}
        without = nets["new"](zeroed) * nets["new"].out_std
    groups = {f"{low}-{high}": aimed & (hold_step >= low) & (hold_step <= high) for low, high in GROUPS}
    record[f"seed{k}"] = dict(
        inputs=dict(old=len(nets["old"].names), new=len(nets["new"].names), held_mean=float(nets["new"].in_mean[-1]),
                    held_std=float(nets["new"].in_std[-1])),
        validation_samples=dict(all=int(len(val)), held_not_0=int(held.sum()), held_0=int((~held).sum())),
        validation_error={name: dict(all=float(e.mean()), held_not_0=float(e[held].mean()), held_0=float(e[~held].mean())) for name, e in error.items()},
        aspect_by_held={word: dict(steps=int(group.sum()), true=float(aspect(target[val])[group].median()),
                                   **{name: float(aspect(change)[group].median()) for name, change in said.items()})
                        for word, group in groups.items()},
        response=float(aspect(said["new"] - without)[held].median()))
    print(k, json.dumps(record[f"seed{k}"]), flush=True)
open(sys.argv[1], "w").write(json.dumps(record, indent=1) + "\n")
