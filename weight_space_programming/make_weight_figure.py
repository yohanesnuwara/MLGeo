"""Figure: the TabPFN weights changed by the chosen edit (edits_tabpfn/E_final.md), before / after / delta.

    python make_weight_figure.py   ->  figures/fig4_tabpfn_weights.png

Row 1: x_embed.metadata_linear.weight (128 x 30), edit E3_linear_z_off.py.
Row 2: base_mlp.0.bias of the attention-sharpness MLP in each of the 24 ICL layers (24 x 64),
       edit E_neff_k10_L1224.py.
The edits are applied by running the edit files themselves on a copy of the checkpoint.
"""
import glob
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from safetensors.torch import load_file

ROOT = Path(__file__).parent
EDITS = [ROOT / "edits_tabpfn" / "E3_linear_z_off.py", ROOT / "edits_tabpfn" / "E_neff_k10_L1224.py"]
CKPT = glob.glob(os.path.expanduser("~/.cache/tabpfn/tabpfn-v3.5*.safetensors"))[0]

before = {k: v.float() for k, v in load_file(CKPT).items()}
after = {k: v.clone() for k, v in before.items()}


def get(name):
    return after[name].clone()


def set_(name, t):
    after[name] = torch.as_tensor(t, dtype=torch.float32).reshape(after[name].shape)


for f in EDITS:
    ns = {"np": np, "torch": torch, "__file__": str(f)}
    exec(compile(f.read_text(), str(f), "exec"), ns)
    ns["edit"](get, set_, {})

changed = sorted(k for k in before if not torch.equal(before[k], after[k]))
print("tensors changed:", len(changed))

meta = "x_embed.metadata_linear.weight"
bias = [f"icl_blocks.{L}.icl_attention.softmax_scaling_layer.base_mlp.0.bias" for L in range(24)]
rows = [
    ("Cell embedder: metadata_linear.weight  (128 x 30)", before[meta].numpy(), after[meta].numpy(),
     "input column", "output unit"),
    ("Attention-sharpness MLP: first-layer bias, ICL layers 0-23  (24 x 64)",
     torch.stack([before[b] for b in bias]).numpy(), torch.stack([after[b] for b in bias]).numpy(),
     "hidden unit", "ICL layer"),
]

# diverging: blue <-> neutral gray <-> red (reference palette), equal arms
CMAP = LinearSegmentedColormap.from_list("div", ["#123f73", "#257de0", "#efefef", "#ec4647", "#8f1d1d"])
INK, MUTED = "#1f1f1f", "#6b6b6b"
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": "#d0d0d0"})

fig = plt.figure(figsize=(13, 8.6))
subs = fig.subfigures(2, 1, height_ratios=[1.45, 1], hspace=0.04)
axes = np.array([sf.subplots(1, 3) for sf in subs])
for r, (title, A, B, xl, yl) in enumerate(rows):
    subs[r].suptitle(title, x=0.01, ha="left", fontsize=11, weight="bold")
    D = B - A
    lim = float(np.abs(np.concatenate([A.ravel(), B.ravel()])).max())
    dlim = float(np.abs(D).max())
    for c, (M, name, l) in enumerate([(A, "initial (pretrained)", lim), (B, "edited", lim), (D, "delta = edited - initial", dlim)]):
        ax = axes[r, c]
        im = ax.imshow(M, cmap=CMAP, norm=TwoSlopeNorm(0, -l, l), aspect="auto", interpolation="nearest")
        ax.set_title(name, fontsize=10, loc="left")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=8)
        if r == 0:
            ax.set_xticks([1, 4, 17.5])
            ax.set_xticklabels(["z", "NaN", "rank sin/cos"], fontsize=8)
            for x in (2.5, 5.5):
                ax.axvline(x, color="#9a9a9a", lw=0.6)
        else:
            ax.set_yticks(range(0, 24, 4))
            ax.axhline(11.5, color="#9a9a9a", lw=0.6)

nz = np.count_nonzero(rows[0][2] - rows[0][1])
nb = np.count_nonzero(rows[1][2] - rows[1][1])
subs[1].text(0.01, 0.02,
         f"Edit E3 sets the 3 'value z' columns to 0 ({nz} of {rows[0][1].size} weights).  "
         f"Edit n_eff subtracts w*log(10) from the bias in ICL layers 12-23 ({nb} of {rows[1][1].size} values), "
         f"so those layers attend as if the context had 1/10 the rows.  "
         f"In total {nz + nb} of TabPFN's ~219M parameters change.  Colour scale: blue negative, gray 0, red positive; "
         "delta panels use their own scale.", fontsize=8, color=MUTED, wrap=True)
subs[1].subplots_adjust(bottom=0.27, top=0.86, wspace=0.32)
subs[0].subplots_adjust(bottom=0.12, top=0.9, wspace=0.32)
out = ROOT / "figures" / "fig4_tabpfn_weights.png"
fig.savefig(out, dpi=200)
print(out)
