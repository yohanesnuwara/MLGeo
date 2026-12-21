"""Read a trained (or edited) PINN on the design geology: where are the errors?
    python diagnose.py NET [EDIT ...]     ->  figures/diag_NET.png and a text summary
Uses the true velocity of geology A (design only, like a design fold); edits never see it."""
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

import core as C

name, edits = sys.argv[1], sys.argv[2:]
net = C.load(name)
if edits:
    net, ch = C.apply_edits(net, edits)
    print("changed:", ch)
d = C.dataset("A")
sub = (slice(None, None, 4), slice(None, None, 4))
X, Z = C.GX[sub], C.GZ[sub]
tx, tz = torch.tensor(X.ravel(), dtype=torch.float32), torch.tensor(Z.ravel(), dtype=torch.float32)
with torch.no_grad():
    vp = net.v(tx, tz).numpy().reshape(X.shape)
vt = C.velocity("A", X, Z)

# traveltime errors per held-out source and receiver
tab = C.picks_table(d, C.TEST_SRC)
t = torch.tensor(tab)
with torch.no_grad():
    tp = net.T(t[:, 0], t[:, 1], t[:, 2]).numpy()
err = 1000 * (tp - tab[:, 4])
off = np.abs(tab[:, 0] - tab[:, 2])
well = tab[:, 1] > 0
print(f"held-out RMSE {np.sqrt((err**2).mean()):.2f} ms, MAE {np.abs(err).mean():.2f}, bias {err.mean():+.2f}")
for xs in C.TEST_SRC:
    m = tab[:, 2] == np.float32(xs)
    print(f"  source {xs:.1f}: surface RMSE {np.sqrt((err[m & ~well]**2).mean()):6.2f}  well RMSE {np.sqrt((err[m & well]**2).mean()):6.2f}  "
          f"bias {err[m].mean():+6.2f}")
for lo, hi in [(0, 0.3), (0.3, 0.8), (0.8, 1.4), (1.4, 2.0)]:
    m = (off >= lo) & (off < hi) & ~well
    print(f"  surface offset {lo:.1f}-{hi:.1f} km: RMSE {np.sqrt((err[m]**2).mean()):6.2f}  bias {err[m].mean():+6.2f}  n {m.sum()}")
big = np.argsort(-np.abs(err))[:8]
print("  largest errors (x, z, xs, err ms):", [(float(tab[i, 0]), float(tab[i, 1]), float(tab[i, 2]), round(float(err[i]), 1)) for i in big])

# the same on training sources (picks are noisy, compare with truth)
tab2 = C.picks_table(d, C.TRAIN_SRC)
t2 = torch.tensor(tab2)
with torch.no_grad():
    e2 = 1000 * (net.T(t2[:, 0], t2[:, 1], t2[:, 2]).numpy() - tab2[:, 4])
print(f"training-source RMSE vs truth {np.sqrt((e2**2).mean()):.2f} ms")

# a full traveltime field for one held-out source vs fast marching
xs = 1.1
Tref = C.fmm_times("A", xs)[sub]
with torch.no_grad():
    Tp = net.T(tx, tz, torch.full_like(tx, xs)).numpy().reshape(X.shape)
gen = torch.Generator().manual_seed(5)
r = net.residual(tx, tz, torch.full_like(tx, xs)).detach().numpy().reshape(X.shape)

fig, ax = plt.subplots(2, 3, figsize=(15, 7))
kw = dict(extent=[0, 2, 1, 0], aspect="auto")
for a, M, title, cmap, lim in [(ax[0, 0], vt, "true v (km/s)", "viridis", None), (ax[0, 1], vp, "PINN v", "viridis", None),
                               (ax[0, 2], vp - vt, "v error", "RdBu_r", 0.6), (ax[1, 0], 1000 * (Tp - Tref), f"T error, src {xs} (ms)", "RdBu_r", 20),
                               (ax[1, 1], r, "eikonal residual, src 1.1", "RdBu_r", 0.3)]:
    im = a.imshow(M, cmap=cmap, vmin=(-lim if lim else vt.min()), vmax=(lim if lim else vt.max()), **kw)
    a.set_title(title)
    plt.colorbar(im, ax=a)
    a.plot(C.REC[:, 0], C.REC[:, 1], "k.", ms=2)
    a.plot(C.TRAIN_SRC, 0 * C.TRAIN_SRC, "r*", ms=8)
    a.plot(C.TEST_SRC, 0 * C.TEST_SRC, "w*", ms=8, mec="k")
a = ax[1, 2]
sc = a.scatter(tab[:, 0] - tab[:, 2], tab[:, 1], c=err, cmap="RdBu_r", vmin=-15, vmax=15, s=10)
a.set_title("held-out errors: offset vs receiver depth")
a.invert_yaxis()
plt.colorbar(sc, ax=a)
fig.tight_layout()
out = C.ROOT / "figures" / f"diag_{name}{'_edited' if edits else ''}.png"
fig.savefig(out, dpi=90)
print(out)
