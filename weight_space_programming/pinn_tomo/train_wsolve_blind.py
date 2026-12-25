"""Train the blind networks of PLAN_weightsolve.md (N10-N12 x seeds 0-2, recipe R5) ahead of the blind run.
Training only: nothing is scored, plotted or printed about these windows.  final_wsolve.py loads the saved nets.
Same code path as the moonshot's S arm (C.train with R5).  2 workers at 1 thread each."""
import multiprocessing as mp
import time

BLIND = ("N10", "N11", "N12")


def job(args):
    m, s = args
    import torch
    import core as C
    import mpasses as MP
    torch.set_num_threads(1)
    name = f"{m}_s{s}_wsblind"
    if (C.NETS / f"{name}.pt").exists():
        return name, 0
    t = time.time()
    C.save(C.train(m, s, log_every=0, **MP.R5), name)
    return name, round(time.time() - t)


if __name__ == "__main__":
    import core as C
    for m in BLIND:
        C.dataset(m)                     # generates and caches the picks; not inspected
    with mp.get_context("spawn").Pool(2) as pool:
        for name, sec in pool.imap_unordered(job, [(m, s) for m in BLIND for s in (0, 1, 2)]):
            print(f"trained {name} ({sec}s)", flush=True)
