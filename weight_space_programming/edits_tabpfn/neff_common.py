"""Shared code for the effective-sample-size edits (E4-E6), imported by the edit files.

Mechanism (read from the weights, CV7/E analysis): every ICL attention layer scales its queries by
base_mlp(log n), n = number of context rows.  The learned scale grows with n in all 24 layers (x1.28-1.48 from
n=300 to n=3000): with more rows TabPFN attends more sharply, trusting nearer neighbours.  It learned this on
synthetic tables with independent rows.  Well-log rows are not independent: the 1/e correlation length of the
context logs is 50-85 rows (CV folds), so 3,000 rows carry the information of far fewer.
Edit: feed base_mlp log(n / K) instead of log(n), exactly, by shifting the first layer's bias:
    base_mlp.0.bias  -=  base_mlp.0.weight[:, 0] * log(K)
No tensor is rescaled; nothing reads DT.
"""
import math


def neff_edit(get, set, K, layers=range(24)):
    for L in layers:
        p = f"icl_blocks.{L}.icl_attention.softmax_scaling_layer.base_mlp.0."
        w, b = get(p + "weight"), get(p + "bias")
        set(p + "bias", b - w[:, 0] * math.log(K))
