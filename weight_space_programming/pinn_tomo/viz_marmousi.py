"""Explanatory figures for the Marmousi test, in the form a geophysicist would draw them.
  fig_marmousi_1_survey.png      what Marmousi is, the windows, and the survey (sources, receivers, wavefronts, rays)
  fig_marmousi_2_inversion.png   per window: true velocity | initial PINN | inverted PINN | residual
  fig_marmousi_3_convergence.png loss curves: training misfit, held-out misfit, eikonal residual, velocity error
  fig_marmousi_4_forward.png     a held-out shot: observed vs predicted first arrivals, unedited vs edited, and the
                                 reciprocity error the edit removes
Needs log/hist_*_s0.npz (hist_marmousi.py) and the seed-0 networks from final_marmousi.py."""
import json

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle
from scipy.interpolate import RegularGridInterpolator

import core as C

INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"
S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"
UNED, EDIT = "#6b6b6b", S1
FIG = C.ROOT / "figures"
WINS = ("M1", "M2", "M3")
SUB = (slice(None, None, 8), slice(None, None, 8))
EXT = [0, 2, 1, 0]
EDITF = [C.ROOT / "edits" / "S1b_reciprocity_trust.py"]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2)


def rays(model, xs, recs, step=0.004):
    """Trace rays back from each receiver to the source down the FMM traveltime gradient (true model)."""
    T = C.fmm_times(model, xs)
    gz, gx = np.gradient(T, C.DX)
    zg, xg = np.linspace(0, 1, C.NZ), np.linspace(0, 2, C.NX)
    fx, fz = (RegularGridInterpolator((zg, xg), g, bounds_error=False, fill_value=0) for g in (gx, gz))
    out = []
    for rx, rz in recs:
        p = np.array([rx, max(rz, 1e-3)])
        path = [p.copy()]
        for _ in range(3000):
            if np.hypot(p[0] - xs, p[1]) < 3 * step:
                path.append([xs, 0.0])
                break
            g = np.array([fx((p[1], p[0])), fz((p[1], p[0]))]).ravel()
            n = np.hypot(*g)
            if n == 0:
                break
            p = p - step * g / n
            p[1] = max(p[1], 0.0)
            path.append(p.copy())
        out.append(np.array(path))
    return T, out


# ------------------------------------------------------------------ figure 1: what Marmousi is, and the survey
d = np.load(C.MARM_FILE)
fig = plt.figure(figsize=(12, 8.6))
a0 = fig.add_axes([0.07, 0.56, 0.84, 0.38])
im = a0.imshow(d["v"], extent=[d["x"][0], d["x"][-1], d["z"][-1], d["z"][0]], cmap="Blues", aspect="auto")
cb = fig.colorbar(im, ax=a0, pad=0.01)
cb.set_label("P velocity (km/s)", color=INK2)
for m, (x0, z0) in C.MARM.items():
    a0.add_patch(Rectangle((x0, z0), 2, 1, fill=False, ec=INK, lw=2))
    a0.text(x0 + 1, z0 - 0.06, m, ha="center", va="bottom", color=INK, fontsize=11, weight="bold")
a0.set_xlabel("x (km)", color=INK2)
a0.set_ylabel("depth (km)", color=INK2)
a0.set_title("(a) Marmousi: a synthetic 2D velocity model of a faulted, folded basin (IFP, 1988), used as a standard "
             "test for imaging and inversion", loc="left", color=INK, fontsize=10.5)
style(a0)

m = "M3"
a1 = fig.add_axes([0.07, 0.07, 0.5, 0.37])
V = C.velocity(m, C.GX, C.GZ)
im = a1.imshow(V, extent=EXT, cmap="Blues", aspect="auto", vmin=1.5, vmax=3.6)
xs0 = 0.5
T, rr = rays(m, xs0, [(x, 0.0) for x in np.arange(1.0, 2.01, 0.25)] + [(C.WELL_X, z) for z in (0.3, 0.6, 0.9)])
cs = a1.contour(C.GX, C.GZ, T * 1000, levels=np.arange(50, 1000, 50), colors=INK, linewidths=0.6, alpha=0.6)
a1.clabel(cs, cs.levels[::2], fmt="%d ms", fontsize=7)
for p in rr:
    a1.plot(p[:, 0], p[:, 1], color=S2, lw=1.6)
rec = C.REC
a1.plot(rec[rec[:, 1] == 0, 0], np.full((rec[:, 1] == 0).sum(), 0.008), "v", color=INK, ms=4, clip_on=False,
        label="surface receivers (41)")
a1.plot(rec[rec[:, 1] > 0, 0], rec[rec[:, 1] > 0, 1], "s", color=INK, ms=3.5, label="receivers in a well (19)")
a1.plot(C.TRAIN_SRC, np.zeros(5), "*", color=S2, ms=14, mec=INK, clip_on=False, label="training shots (5)")
a1.plot(C.TEST_SRC, np.zeros(5), "*", color="white", ms=14, mec=INK, clip_on=False, label="held-out shots (5)")
a1.set_xlim(0, 2)
a1.set_ylim(1, 0)
a1.set_xlabel("x within window (km)", color=INK2)
a1.set_ylabel("depth below window top (km)", color=INK2)
a1.set_title(f"(b) Window {m} and the survey: wavefronts (black) and rays (orange) from the shot at x = {xs0} km",
             loc="left", color=INK, fontsize=10.5, pad=14)
style(a1)
a1.legend(loc="lower left", fontsize=8, framealpha=0.9)
ax = fig.add_axes([0.62, 0.07, 0.35, 0.37])
ax.axis("off")
ax.text(0, 1, "How the test uses Marmousi", fontsize=11, weight="bold", color=INK, va="top")
ax.text(0, 0.92, "\n".join([
    "1. Cut three 2 x 1 km windows out of the model.",
    "2. Forward model: fast marching through the true",
    "   velocity gives first-arrival times for 10 shots",
    "   at 60 receivers.  Add 2 ms noise = 'picks'.",
    "3. Invert: train a PINN on the picks of 5 shots",
    "   (orange stars) plus the eikonal equation",
    "   v^2 |grad T|^2 = 1.  It learns T(x, z, shot) and",
    "   v(x, z) together.",
    "4. Score: predict the first arrivals of the 5",
    "   held-out shots (white stars), compare with",
    "   the noise-free truth.",
    "5. Edit: apply the frozen reciprocity edit to",
    "   the trained PINN (no retraining) and score",
    "   again on the same held-out shots.",
]), fontsize=9.5, color=INK, va="top", family="monospace")
fig.savefig(FIG / "fig_marmousi_1_survey.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------------ figure 2: inversion, per window
H = {m: dict(np.load(C.LOG / f"hist_{m}_s0.npz")) for m in WINS}
fig, axs = plt.subplots(3, 4, figsize=(15, 8.4), constrained_layout=True)
for i, m in enumerate(WINS):
    vt = C.velocity(m, C.GX[SUB], C.GZ[SUB])
    h = H[m]
    v0, vf = h["snaps"][0], h["snaps"][-1]
    lo, hi = float(vt.min()), float(vt.max())
    res = vf - vt
    panels = [(vt, f"{m}: true velocity", "Blues", lo, hi),
              (v0, f"initial PINN, step 0 (about {v0.mean():.1f} km/s everywhere)", "Blues", lo, hi),
              (vf, f"inverted PINN (step {int(h['snap_step'][-1])})", "Blues", lo, hi),
              (res, f"residual: inverted - true (RMS {np.sqrt((res ** 2).mean()):.2f} km/s)", "RdBu_r", -0.8, 0.8)]
    for j, (a, t, cm, vmin, vmax) in enumerate(panels):
        ax = axs[i, j]
        im = ax.imshow(a, extent=EXT, cmap=cm, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_title(t, loc="left", fontsize=9.5, color=INK)
        ax.tick_params(colors=INK2, labelsize=8)
        if j == 3:
            ax.add_patch(Rectangle((0.2, 0), 1.6, 0.6, fill=False, ec=INK, ls="--", lw=1))
            ax.text(1.0, 0.57, "nominal ray-covered region", ha="center", va="bottom", fontsize=7.5, color=INK,
                    bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))
        if j in (2, 3):
            cb = fig.colorbar(im, ax=ax, shrink=0.85)
            cb.set_label("km/s", color=INK2, fontsize=8)
        if j == 0:
            ax.set_ylabel("depth (km)", color=INK2)
        if i == 2:
            ax.set_xlabel("x (km)", color=INK2)
fig.suptitle("Traveltime tomography with a PINN on three Marmousi windows (seed 0).  The PINN starts from a "
             "near-constant velocity; first arrivals only resolve the shallow, ray-covered part.",
             fontsize=11, color=INK, x=0.01, ha="left")
fig.savefig(FIG / "fig_marmousi_2_inversion.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------------ figure 3: convergence
fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
cols = dict(zip(WINS, (S1, S2, S3)))
for m in WINS:
    h = H[m]
    axs[0].plot(h["step"], h["train_rms_ms"], color=cols[m], lw=1.2, alpha=0.8, label=f"{m} training picks")
    axs[0].plot(h["eval_step"], h["test_rmse_ms"], color=cols[m], lw=2.2, ls="--", label=f"{m} held-out shots")
    axs[1].plot(h["step"], h["eik_rms"], color=cols[m], lw=1.2, label=m)
    axs[2].plot(h["eval_step"], h["v_rmse"], color=cols[m], lw=2, label=m)
axs[0].axhline(C.NOISE_MS, color=INK2, lw=1, ls=":")
axs[0].text(5000, C.NOISE_MS * 0.93, "pick noise (2 ms)", ha="center", va="top", fontsize=8, color=INK2)
axs[0].set(yscale="log", ylabel="traveltime misfit RMS (ms)",
           title="(a) Data misfit: training picks (solid, includes noise)\nand held-out shots vs truth (dashed)")
axs[1].set(yscale="log", ylabel="RMS of v^2|grad T|^2 - 1", title="(b) Physics misfit: eikonal residual\non random collocation points")
axs[2].set(ylabel="velocity RMS error (km/s)", title="(c) Model error: inverted vs true velocity\n(whole window)")
for ax in axs:
    ax.set_xlabel("Adam step", color=INK2)
    ax.grid(color=GRID)
    style(ax)
    ax.title.set_fontsize(10)
    ax.title.set_ha("left")
    ax.title.set_position((0, 1))
axs[0].legend(fontsize=7.5, ncol=1, frameon=False)
axs[2].legend(fontsize=8, frameon=False)
fig.savefig(FIG / "fig_marmousi_3_convergence.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------------ figure 4: forward prediction and the edit
m = "M3"
net = C.load(f"{m}_s0")
ed = C.apply_edits(net, EDITF)[0]
dd = C.dataset(m)
surf = dd["rec"][:, 1] == 0
gain = []
for i, xs in enumerate(dd["src"]):
    if xs not in C.TEST_SRC:
        continue
    keep = surf & ~np.isclose(dd["rec"][:, 0], xs)
    rx = torch.tensor(dd["rec"][keep, 0], dtype=torch.float32)
    z0 = torch.zeros_like(rx)
    s = torch.full_like(rx, float(xs))
    with torch.no_grad():
        tu, te = net.T(rx, z0, s).numpy(), ed.T(rx, z0, s).numpy()
    tt = dd["T"][i, keep]
    gain.append((xs, i, keep, tu, te, tt, 1000 * np.sqrt(((tu - tt) ** 2).mean()), 1000 * np.sqrt(((te - tt) ** 2).mean())))
order = sorted(gain, key=lambda g: g[6] - g[7])
xs, i, keep, tu, te, tt, ru, re = order[len(order) // 2]          # the median-improvement held-out shot (rule fixed here)
rx = dd["rec"][keep, 0]
fig, axs = plt.subplots(2, 2, figsize=(13, 8.6), constrained_layout=True)
ax = axs[0, 0]
ax.plot(rx, 1000 * dd["picks"][i, keep], "o", color=INK2, ms=3.5, label="noisy picks (not used in training)")
ax.plot(rx, 1000 * tt, color=INK, lw=2, label="true first arrival")
ax.plot(rx, 1000 * tu, color=UNED, lw=1.6, ls="--", label=f"unedited PINN (RMSE {ru:.2f} ms)")
ax.plot(rx, 1000 * te, color=EDIT, lw=1.6, label=f"edited PINN (RMSE {re:.2f} ms)")
ax.axvline(xs, color=S2, lw=1)
ax.invert_yaxis()
ax.set(xlabel="receiver x (km)", ylabel="first-arrival time (ms)",
       title=f"(a) Held-out shot at x = {xs} km, {m}: first-break picks\n(time down, as on a shot gather)")
ax.legend(fontsize=8, frameon=False)
ax = axs[0, 1]
ax.axhline(0, color=INK2, lw=1)
ax.plot(rx, 1000 * (tu - tt), color=UNED, lw=1.6, ls="--", marker="o", ms=3, label="unedited - true")
ax.plot(rx, 1000 * (te - tt), color=EDIT, lw=1.6, marker="o", ms=3, label="edited - true")
ax.axvline(xs, color=S2, lw=1)
ax.set(xlabel="receiver x (km)", ylabel="traveltime residual (ms)", title="(b) Residual: predicted - true, same shot")
ax.legend(fontsize=8, frameon=False)
ax = axs[1, 0]
R = [json.loads(line) for line in open(C.LOG / "final_marmousi.jsonl")]
w = 0.38
for k, g in enumerate(sorted(gain)):
    ax.bar(k - w / 2, g[6], w, color=UNED, label="unedited" if k == 0 else None, zorder=3)
    ax.bar(k + w / 2, g[7], w, color=EDIT, label="edited" if k == 0 else None, zorder=3)
ax.set_xticks(range(len(gain)), [f"x = {g[0]}" for g in sorted(gain)])
ax.set(ylabel="RMSE at surface receivers (ms)", xlabel="held-out shot",
       title=f"(c) All 5 held-out shots, {m} seed 0 (surface receivers)")
ax.grid(axis="y", color=GRID, zorder=0)
ax.legend(fontsize=8, frameon=False)
ax = axs[1, 1]
g = torch.tensor(np.round(np.arange(0.1, 1.901, 0.05), 3), dtype=torch.float32)
A, B = torch.meshgrid(g, g, indexing="ij")
zz = torch.zeros_like(A.ravel())
with torch.no_grad():
    asym = 1000 * (net.T(A.ravel(), zz, B.ravel()) - net.T(B.ravel(), zz, A.ravel())).numpy().reshape(A.shape)
lim = float(np.abs(asym).max())
im = ax.imshow(asym, extent=[0.1, 1.9, 1.9, 0.1], cmap="RdBu_r", vmin=-lim, vmax=lim)
fig.colorbar(im, ax=ax, label="T(shot b -> rec a) - T(shot a -> rec b)  (ms)")
ax.set(xlabel="b (km)", ylabel="a (km)",
       title=f"(d) The flaw: the unedited PINN breaks reciprocity\n(swap shot and receiver -> time should not change; max {lim:.1f} ms)")
for a in axs.ravel():
    style(a)
    a.title.set_fontsize(10)
    a.title.set_ha("left")
    a.title.set_position((0, 1))
fig.savefig(FIG / "fig_marmousi_4_forward.png", dpi=150)
plt.close(fig)
print("saved 4 figures; shot shown:", xs, f"{ru:.2f} -> {re:.2f} ms")
