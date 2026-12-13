"""替身试验：网络自己从旋钮学"声压斜率朝哪边"，要多少条样本；换一种读旋钮的办法又要多少。

真实样本里，团往哪边挪基本由它所在位置 |p|² 的斜率方向定（README 第 13 节）。这里把这一件事单拿出来：
    输入 = 一步旋钮（音调、16 片的强弱和先后）+ 一个位置；要答的 = 那个位置 |p|² 斜率的方向。
斜率由造样本时同一个声场公式算出，所以想要多少条都有，不用跑仿真。位置取自正式那批样本里泡泡团真实出现过的位置，
旋钮按造样本的抽法抽，每组旋钮配 4 个位置（和一条样本里 4 个团一样）。
它比真的任务容易：答案没有噪声，损失全部压在方向上，网络只干这一件事。所以真的模型需要的样本只会更多。

两种读旋钮的办法（reading）：
    plain  和现在的模型一样：音调查表 + 音调 + 每片的强弱、强弱 × cos(先后)、强弱 × sin(先后)，和位置一起进一个多层网络。
    pairs  先把 16 片两两配对：每一对的"两片强弱相乘 × cos(先后之差)"和"× sin(先后之差)"，加上每片强弱的平方（共 256 个数）；
           网络只看音调和位置，写出 256 × 2 个系数；答案 = 这 256 个数 × 系数再相加。只用旋钮本身，不用声场公式。

三步（make、figure 用仿真器的环境，train 用带 PyTorch 的环境；都在本工程根目录、PYTHONPATH 同 README 第 4 节）：
    python models/20261208_direction_test/direction_test.py make   OUT_DIR
    python models/20261208_direction_test/direction_test.py train  OUT_DIR N READING     N = 用多少组旋钮训练
    python models/20261208_direction_test/direction_test.py figure OUT_DIR FIG_DIR
figure 还把真模型的两次训练（"位置"这一项的权重 1 和 10）在测试运行上的方向余弦画在旁边。
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "20261208_group_16_clumps_2000"
SETS = (("train", 300000), ("validation", 3000), ("test", 5000))  # 各造多少组旋钮
BANDS_MHZ = ((0.1, 0.3), (0.35, 0.95), (1.0, 2.75))
WIDTH, BATCH, PASSES, LEAST_UPDATES, BOOTSTRAPS = 256, 1024, 20, 8000, 300
SERVER_MINUTES_PER_SAMPLE = 81.1 / 9839  # 正式那批：9839 条样本用了服务器 81.1 分钟


def make(out_dir):
    from worldmodel.datagen import helmet
    from worldmodel.datagen.practice import slope_at

    data = np.load(DATA / "dataset.npz")
    cfg = json.loads((DATA / "runs" / "run_000000" / "RUN.json").read_text())["config"]
    discs = helmet.load_discs(ROOT / cfg["helmet"]["file"])
    tones = helmet.tones_Hz(cfg["knobs"])
    pool = data["before"][:, :, :2][data["before_mask"]]  # 泡泡团真实出现过的位置（沿、横，微米）
    rng = np.random.default_rng(0)
    for name, count in SETS:
        tone = rng.integers(len(tones), size=count)
        on = rng.random((count, len(discs))) < cfg["knobs"]["on_probability"]
        strength, timing = on * rng.random(on.shape), on * rng.uniform(0.0, 2 * np.pi, on.shape)
        place = pool[rng.integers(len(pool), size=(count, 4))]
        slope = slope_at(tones[tone], strength, timing, place, cfg, discs)
        np.savez(Path(out_dir) / f"standin_{name}.npz", tone=tone.astype(np.int16), tone_Hz=tones[tone], strength=strength.astype(np.float32),
                 timing_rad=timing.astype(np.float32), place_um=place.astype(np.float32), slope=slope.astype(np.float32))
        print(name, count, flush=True)


def train(out_dir, count, reading):
    import torch
    from torch import nn

    torch.manual_seed(0)
    pair_a, pair_b = np.triu_indices(16, k=1)

    def load(name, limit=None):
        d = np.load(Path(out_dir) / f"standin_{name}.npz")
        a, phase = d["strength"][:limit], d["timing_rad"][:limit]
        if reading == "plain":
            knobs = np.concatenate([a, a * np.cos(phase), a * np.sin(phase)], axis=1)
        else:
            both, lag = a[:, pair_a] * a[:, pair_b], phase[:, pair_a] - phase[:, pair_b]
            knobs = np.concatenate([a**2, both * np.cos(lag), both * np.sin(lag)], axis=1)
        size = np.hypot(*np.moveaxis(d["slope"][:limit], -1, 0))
        setting, spot = np.nonzero(size > 0)  # 全关着的旋钮没有斜率，不用
        tensor = lambda v, kind=torch.float32: torch.as_tensor(np.ascontiguousarray(v), dtype=kind)
        return dict(knobs=tensor(knobs), tone=tensor(d["tone"][:limit], torch.long), tone_MHz=d["tone_Hz"][:limit] / 1e6,
                    place=tensor(d["place_um"][:limit] / np.array([1000.0, 500.0])), setting=tensor(setting, torch.long), spot=tensor(spot, torch.long),
                    unit=tensor(d["slope"][:limit][setting, spot] / size[setting, spot][:, None]))

    class Net(nn.Module):
        def __init__(self, knob_numbers):
            super().__init__()
            self.tone = nn.Embedding(54, 32)
            inputs = 32 + 2 + (knob_numbers if reading == "plain" else 0)
            outputs = 2 if reading == "plain" else 2 * knob_numbers
            self.body = nn.Sequential(nn.Linear(inputs, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH), nn.GELU(),
                                      nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, outputs))

        def forward(self, part, rows):
            setting = part["setting"][rows]
            seen = [self.tone(part["tone"][setting]), part["place"][setting, part["spot"][rows]]]
            if reading == "plain":
                return self.body(torch.cat([*seen, part["knobs"][setting]], dim=-1))
            factors = self.body(torch.cat(seen, dim=-1)).reshape(len(rows), 2, -1)
            return (factors * part["knobs"][setting][:, None]).sum(-1)

    def cosines(part):
        with torch.no_grad():
            said = net(part, torch.arange(len(part["setting"])))
        return ((said * part["unit"]).sum(-1) / (said.norm(dim=-1) + 1e-12)).numpy()

    parts = dict(train=load("train", count), validation=load("validation"), test=load("test"))
    net = Net(parts["train"]["knobs"].shape[1])
    rows = len(parts["train"]["setting"])
    updates = max(LEAST_UPDATES, PASSES * rows // BATCH)
    optimiser = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=1e-3, total_steps=updates, pct_start=0.05)
    best, started, curve = -2.0, time.time(), []
    for k in range(updates):
        pick = torch.randint(rows, (BATCH,))
        loss = ((net(parts["train"], pick) - parts["train"]["unit"][pick]) ** 2).sum(-1).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()
        if (k + 1) % 500 == 0 or k + 1 == updates:
            now = float(cosines(parts["validation"]).mean())
            curve.append((k + 1, now))
            if now > best:
                best, state = now, {name: value.clone() for name, value in net.state_dict().items()}
            print(f"{reading} {count}: update {k + 1}/{updates} validation cosine {now:.3f} best {best:.3f} {time.time() - started:.0f} s", flush=True)
    net.load_state_dict(state)
    test = parts["test"]
    cosine, setting = cosines(test), test["setting"].numpy()
    tone = test["tone_MHz"][setting]
    rng = np.random.default_rng(0)
    draws = [np.bincount(rng.integers(len(test["tone"]), size=len(test["tone"])), minlength=len(test["tone"]))[setting] for _ in range(BOOTSTRAPS)]

    def summary(inside):
        means = [np.average(cosine[inside], weights=w[inside]) for w in draws]
        return dict(value=float(cosine[inside].mean()), low=float(np.percentile(means, 2.5)), high=float(np.percentile(means, 97.5)))

    record = dict(reading=reading, settings=count, rows=rows, updates=updates, seconds=time.time() - started, validation_best=best,
                  validation_curve=curve, test_all=summary(np.ones(len(cosine), bool)),
                  test_by_band={f"{low:g}-{high:g}": summary((tone > low - 0.01) & (tone < high + 0.01)) for low, high in BANDS_MHZ})
    (Path(out_dir) / f"RESULT_{reading}_{count:06d}.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "validation_curve"}, indent=1))


def figure(out_dir, fig_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from worldmodel.figures import style

    style.use_arial()
    results = [json.loads(path.read_text()) for path in sorted(Path(out_dir).glob("RESULT_*.json"))]
    colours = dict(zip((f"{low:g}-{high:g}" for low, high in BANDS_MHZ), ("#0072B2", "#CC79A7", "#D55E00")))
    dashes = dict(plain="-", pairs=(0, (3, 1.5)))
    fig, axes = plt.subplots(1, 2, figsize=(0.62 * style.PAGE_WIDTH_IN, 2.1), gridspec_kw=dict(width_ratios=[1.9, 1]))
    fig.subplots_adjust(left=0.12, right=0.965, top=0.86, bottom=0.2, wspace=0.5)
    # a：替身试验里方向对了几成，随训练用的旋钮组数
    ax = axes[0]
    for reading, dash in dashes.items():
        chosen = sorted((r for r in results if r["reading"] == reading), key=lambda r: r["settings"])
        for band, colour in colours.items():
            parts = [r["test_by_band"][band] for r in chosen]
            ax.errorbar([r["settings"] for r in chosen], [p["value"] for p in parts],
                        yerr=[[p["value"] - p["low"] for p in parts], [p["high"] - p["value"] for p in parts]],
                        color=colour, ls=dash, marker="o", ms=2.5, elinewidth=0.5)
    ax.axhline(0, color="#7A7A7A", lw=0.5)
    ax.set_xscale("log")
    ax.set_ylim(-0.05, 1)
    ax.set_xlabel("Knob settings used for training")
    ax.set_ylabel("Direction right on unseen\nsettings (mean cosine)")
    first = ax.legend(handles=[Line2D([], [], color=c, label=f"{b.replace('-', '–')} MHz") for b, c in colours.items()],
                      loc="upper left", handlelength=1.0, borderaxespad=0.1, labelspacing=0.25)
    ax.add_artist(first)
    ax.legend(handles=[Line2D([], [], color="k", ls=dash, label=f"knobs read {'as they are' if reading == 'plain' else 'in pairs'}")
                       for reading, dash in dashes.items()], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.8,
              columnspacing=1.2, borderaxespad=0.2)
    # b：真模型，"位置"这一项的权重 1 和 10
    ax = axes[1]
    weights = {}
    for x, (label, folder) in enumerate((("1", ROOT / "models" / "20261208_first_model"), ("10", Path(out_dir) / "position_x10"))):
        part = json.loads((folder / "CHECK.json").read_text())["moves"]["direction_cosine"]
        weights[label] = part
        ax.bar(x, part["value"], width=0.6, color="#E69F00", lw=0)
        ax.errorbar(x, part["value"], yerr=[[part["value"] - part["low"]], [part["high"] - part["value"]]], fmt="none", ecolor="k", elinewidth=0.5)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(range(2), list(weights))
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(-0.05, 1)
    ax.set_xlabel("Position weight in the loss")
    ax.set_ylabel("Direction right on test\nruns (mean cosine)")
    for ax, tag in zip(axes, "ab"):
        style.letter(ax, tag, dx=-0.22 if tag == "a" else -0.42, dy=1.03)
    style.save(fig, fig_dir, "fig_direction_test")
    table = [dict(reading=r["reading"], settings=r["settings"], server_hours_to_make=round(r["settings"] * SERVER_MINUTES_PER_SAMPLE / 60, 1),
                  all=r["test_all"], **r["test_by_band"]) for r in sorted(results, key=lambda r: (r["reading"], r["settings"]))]
    (Path(fig_dir) / "DIRECTION_TEST.json").write_text(json.dumps(dict(standin=table, real_model_position_weight=weights), indent=1) + "\n")
    for row in table:
        print(row["reading"], row["settings"], row["server_hours_to_make"], "h", {k: round(row[k]["value"], 3) for k in ("all", *colours)})


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2])
    elif sys.argv[1] == "train":
        train(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    else:
        figure(sys.argv[2], sys.argv[3])
