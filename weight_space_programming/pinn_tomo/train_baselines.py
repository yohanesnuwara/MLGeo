"""Train the unedited PINNtomo networks (Adam, 10,000 steps) on a geology for several seeds.
    python train_baselines.py A 0 1 2
Saves nets/{model}_s{seed}.pt and logs held-out metrics to log/baselines.jsonl."""
import sys
import time

import core as C

model, seeds = sys.argv[1], [int(s) for s in sys.argv[2:]]
assert model == "A" or "--final" in sys.argv, "model B is the blind geology: only final_test.py may touch it"
for s in seeds:
    t = time.time()
    net = C.train(model, s, steps=10000, log_every=2000)
    C.save(net, f"{model}_s{s}")
    m = C.evaluate(net, model)
    C.log("baselines.jsonl", {"model": model, "seed": s, "steps": 10000, **m, "seconds": round(time.time() - t)})
    print(f"{model} seed {s}: " + "  ".join(f"{k} {v:.4f}" for k, v in m.items()), flush=True)
