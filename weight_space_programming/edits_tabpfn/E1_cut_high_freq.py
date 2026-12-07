"""E1: smoother value encoding.  Drop the Fourier components whose frequency exceeds 3 (in units of the
context-standardised value) in any of the three group slots; keep low frequencies, the linear z path, ranks.

Why: blending TabPFN 80/20 with the Wyllie equation lowers RMSE in all three design folds (CV7 pass 8 preds),
i.e. a smoother, physics-like dependence on the inputs transfers better between wells.  sin/cos(f z) with |f| > 3
oscillate faster than once per standard deviation and let the network fit well-specific wiggles.
Zeroing in_linear columns (sin_k and cos_k) removes component k exactly; nothing is rescaled.
"""


def edit(get, set, acts):
    f = get("x_embed.fourier.frequencies")          # (3 slots, 32)
    w = get("x_embed.fourier.in_linear.weight")      # (128, 64): 32 sin columns then 32 cos columns
    high = (f.abs() > 3.0).any(dim=0)
    w[:, :32][:, high] = 0
    w[:, 32:][:, high] = 0
    set("x_embed.fourier.in_linear.weight", w)
