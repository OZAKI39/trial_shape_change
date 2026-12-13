"""模型用不用团和团之间的连线：让连线上传的话不带任何"邻居是谁、在哪"的内容，在测试运行上再答一遍，和原样的答案比。

用法（在本工程根目录，用带 PyTorch 的环境）：
    python -m worldmodel.model.wiring MODEL_DIR DATA_DIR
不重新训练，网络里的数一个不改：只是在答题的时候，把每条连线上传的话换成全部测试样本、全部连线上的话的平均
（WIRINGS 里的 blank）。这样每个团听到的是一句对谁都一样的话，里面没有它自己的邻居的任何内容。
（不直接换成 0：训练时每个团几乎总有邻居，"什么都没听到"是网络没见过的输入，换成 0 量出来的不只是连线的用处。）
配对、"差多少"、方向对不对的算法都用 check.py 的。
写出 MODEL_DIR/WIRING.json：all（原样）、blank（连线上的话换成平均）和 blank_minus_all 各自的数，每个数带区间（把测试运行整条重抽）：
    direction_cosine     只是挪动的团（真实挪动超过 check.MOVED_UM），模型说的方向和真实方向的夹角余弦的平均
    error_um             只是挪动的团，模型答的位置和真实位置相距的中位数
    count_right_quiet / _split / _merge
                         没有分裂合并的样本、有分裂的样本、交给模型的团里有两个并成一个的样本：模型答的个数对了的占几成
    difference_quiet / _split / _merge
                         同样三类样本：配上的各对"差多少"的平均
另有 answer_change_um：换了以后，同一个格子答的位置变了多少（两边把握都过半的格子；第 25、50、75、90 百分位）。
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import check, clumps, data
from .net import ResponseModel

WIRINGS = ("all", "blank")


class Blank(nn.Module):
    """顶替网络里"传话"那一层：每条连线上传的话都换成这一批里全部连线上的话的平均。"""

    def __init__(self, message, linked):
        """message：原来的那一层；linked（批, 收, 发, 1）：哪些连线是真的（两头都有团，不是自己连自己）。"""
        super().__init__()
        self.message, self.linked = message, linked

    def forward(self, pairs):
        said = self.message(pairs)
        return ((said * self.linked).sum(dim=(0, 1, 2)) / self.linked.sum()).expand_as(said)


def main(model_dir, data_dir):
    model_dir = Path(model_dir)
    saved = torch.load(model_dir / "model.pt", weights_only=True)
    cfg = saved["config"]
    loaded = data.load(data_dir, cfg)
    x, raw = loaded["x"], loaded["data"]
    rows = loaded["rows"]["test"]
    batch = data.take(x, torch.as_tensor(rows))
    seed, tone = raw["seed"][rows], raw["tone_Hz"][rows]
    kinds = dict(quiet=~(raw["split"] | raw["merge"] | raw["merge_with_other"])[rows], split=raw["split"][rows], merge=raw["merge"][rows])
    there = batch["before_mask"]
    linked = (there[:, :, None] & there[:, None, :] & ~torch.eye(there.shape[1], dtype=torch.bool))[..., None]
    per, places, sures = {}, {}, {}
    for wiring in WIRINGS:
        model = ResponseModel(cfg, len(saved["tones_Hz"]))
        model.load_state_dict(saved["state"])
        model.eval()
        if wiring == "blank":
            model.message = nn.ModuleList(Blank(message, linked) for message in model.message)
        with torch.no_grad():
            out = model(batch)
        sure = out["presence"].sigmoid()
        result = check.compare(cfg, out["inside"], sure > 0.5, batch["after_inside"], batch["after_mask"], sure)
        answer_numbers = clumps.to_numbers(out["inside"]).numpy()
        sample, _, true, said = check.moves(raw, rows, result, answer_numbers)
        far = np.hypot(*true.T)
        per[wiring] = dict(result=result, sample=sample, far=far, error=np.hypot(*(said - true).T),
                           cosine=(said * true).sum(1) / (np.hypot(*said.T) * far + 1e-12))
        places[wiring], sures[wiring] = answer_numbers[..., :2], sure.numpy()

    def statistic(times):
        out = {}
        for wiring, p in per.items():
            w = times[p["sample"]]
            pairs = np.repeat(np.arange(len(w)), w)
            clear = pairs[p["far"][pairs] > check.MOVED_UM]
            out[f"{wiring}.direction_cosine"] = np.mean(p["cosine"][clear])
            out[f"{wiring}.error_um"] = np.median(p["error"][pairs])
            for band in check.BANDS_MHZ:
                out[f"{wiring}.direction_cosine_{band}"] = np.mean(p["cosine"][clear[check.in_band(tone[p["sample"][clear]], band)]])
            r = p["result"]
            for kind, flags in kinds.items():
                out[f"{wiring}.count_right_{kind}"] = np.average((r["answers"] == r["truths"])[flags], weights=times[flags])
                mine = flags[r["sample"]]
                out[f"{wiring}.difference_{kind}"] = np.average(r["total"][mine], weights=times[r["sample"]][mine])
        for name in [n.split(".", 1)[1] for n in out if n.startswith("all.")]:
            out[f"blank_minus_all.{name}"] = out[f"blank.{name}"] - out[f"all.{name}"]
        return out

    flat, record = check.resample(statistic, seed, np.random.default_rng(0)), {}
    for name, value in flat.items():
        record.setdefault(name.split(".")[0], {})[name.split(".")[1]] = value
    both = (sures["all"] > 0.5) & (sures["blank"] > 0.5)
    change = np.hypot(*(places["blank"] - places["all"])[both].T)
    record.update(samples=int(len(rows)), runs=int(len(np.unique(seed))), samples_by_kind={kind: int(flags.sum()) for kind, flags in kinds.items()},
                  answer_change_um={str(q): float(np.percentile(change, q)) for q in (25, 50, 75, 90)})
    (model_dir / "WIRING.json").write_text(json.dumps(record, indent=1) + "\n")
    for name in ("direction_cosine", "error_um", "count_right_quiet", "count_right_split", "count_right_merge",
                 "difference_quiet", "difference_split", "difference_merge"):
        print(name, *(f"{w} {record[w][name]['value']:.3f} [{record[w][name]['low']:.3f}, {record[w][name]['high']:.3f}]" for w in (*WIRINGS, "blank_minus_all")))
    print("answer change um", record["answer_change_um"], record["samples_by_kind"])


if __name__ == "__main__":
    main(*sys.argv[1:3])
