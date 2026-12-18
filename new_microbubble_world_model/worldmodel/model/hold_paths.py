"""保持段连推时每一步以后的长宽比变化（例子动画画整段的档次用，2026-12-18）。

用法（在本工程根目录，用带 PyTorch 的环境，见 README）：
    python -m worldmodel.model.hold_paths OUT_NPZ DATA_DIR MODEL_DIR [MODEL_DIR ...] [--largest-fraction-min 数]
MODEL_DIR 是带档次头的组合模型（各个随机数种子，顺序随意）。保持段的取法、连推、抽样连推都用 check_holds 的（holds、roll、sampled），
抽样的随机数种子也同 check_holds（DRAW_SEEDS["test"] + 档次头的种子），所以每份最后一步的变化和 CHECK_HOLDS*.npz 的 level_draws
逐位相同，连推一次的最后一步和 model_change_ln 逐位相同。只算测试运行的保持段。
写 OUT_NPZ：
    rows        每段每一步的样本序号（段 × 最多几步；段已经结束的是 −1）
    true_path   每一步以后真实的 ln(长/宽) 的变化：这一步以后主要的团变成的最大的那个团，减第一步之前的（段 × 最多几步）
    model_path  每个模型连推一次（不抽样）每一步以后答的变化（模型 × 段 × 最多几步；没有答案的是空值）
    draw_path   每个模型抽样连推每一步以后的变化（模型 × 段 × COPIES × 最多几步；答不出的是空值）
    seeds       各模型档次头的随机数种子（模型的顺序同上）
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import check, data
from .check_holds import DRAW_SEEDS, ends, holds, ratio_ln, roll, sampled
from .shape_net import load_model


def main(out_npz, data_dir, model_dirs, largest_fraction_min=None):
    model_paths, draw_paths, seeds = [], [], []
    for model_dir in model_dirs:
        model, cfg, _ = load_model(Path(model_dir))
        cfg, _ = check.scoped(cfg, largest_fraction_min)
        torch.set_num_threads(cfg["training"]["threads"])
        loaded = data.load(data_dir, cfg)
        x = loaded["x"]
        chains = holds(loaded["data"], loaded["rows"]["test"])
        _, _, start, _, _ = ends(x, chains)
        with torch.no_grad():
            _, _, path = roll(model, x, chains)
        seeds.append(model.levels.config["training"]["seed"])
        model_paths.append(ratio_ln(path) - start[:, None])
        draw_paths.append(sampled(model, x, chains, start, DRAW_SEEDS["test"] + seeds[-1])[1])
    rows = np.full((len(chains), max(map(len, chains))), -1)
    for h, chain in enumerate(chains):
        rows[h, :len(chain)] = chain
    true_path = np.where(rows >= 0, ratio_ln(x["after_inside"][torch.as_tensor(np.maximum(rows, 0)), 0].numpy()) - start[:, None], np.nan)
    np.savez_compressed(out_npz, rows=rows, true_path=true_path, model_path=np.stack(model_paths), draw_path=np.stack(draw_paths), seeds=np.array(seeds))
    print("saved", out_npz, "holds", len(chains), "models", len(seeds))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="保持段连推时每一步以后的长宽比变化（例子动画用）")
    parser.add_argument("out_npz")
    parser.add_argument("data_dir")
    parser.add_argument("model_dirs", nargs="+")
    parser.add_argument("--largest-fraction-min", type=float, default=None)
    arguments = parser.parse_args()
    main(arguments.out_npz, arguments.data_dir, arguments.model_dirs, arguments.largest_fraction_min)
