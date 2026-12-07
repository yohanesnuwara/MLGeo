"""E3: switch off only the linear-z path of the cell embedder (metadata_linear columns 0-2), keep Fourier and
ranks.  The linear path is the only unbounded one: it carries a cell's value straight through, so an input
outside the context range extrapolates linearly.  (T5 = this + Fourier off; this isolates the linear part.)"""


def edit(get, set, acts):
    w = get("x_embed.metadata_linear.weight")
    w[:, 0:3] = 0
    set("x_embed.metadata_linear.weight", w)
