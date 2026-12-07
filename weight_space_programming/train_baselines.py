"""Gradient-trained networks and the repo's GBR baseline.

  networks/pretrained_11A.npz   Adam, trained on 15_9-F-11A only  (Track B starts from this)
  networks/adam_11A_1B.npz      Adam, trained on 11A + 1B         (fair gradient-descent baseline)
  networks/gbr_11A_1B.pkl       GradientBoostingRegressor(max_depth=10, n_estimators=1000), the
                                tuned model of notebook/demo_volve_soniclog_prediction.ipynb
Same architecture (6-32-32-1 tanh) and the same inputs as the hand-written networks.
"""
import pickle
import sys

import numpy as np
import torch
from sklearn.ensemble import GradientBoostingRegressor

import harness as H

ROOT = H.ROOT


def train_adam(Z, y, steps=4000, lr=3e-3, seed=0):
    torch.manual_seed(seed)
    m = torch.nn.Sequential(torch.nn.Linear(6, 32), torch.nn.Tanh(), torch.nn.Linear(32, 32),
                            torch.nn.Tanh(), torch.nn.Linear(32, 1))
    mu, sd = y.mean(), y.std()
    X = torch.tensor(Z, dtype=torch.float32)
    T = torch.tensor((y - mu) / sd, dtype=torch.float32)[:, None]
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.mean((m(X) - T) ** 2)
        loss.backward()
        opt.step()
        sched.step()
    W = [p.detach().double().numpy() for p in m.parameters()]
    # fold the target scaling into the last layer so the net outputs DT in us/ft
    return {"W1": W[0].T, "b1": W[1], "W2": W[2].T, "b2": W[3],
            "W3": W[4].T * sd, "b3": W[5] * sd + mu}


if __name__ == "__main__":
    W = H.load_wells()
    tr, pr = W[H.TRAIN_WELL], W[H.PRACTICE_WELL]
    H.save(train_adam(tr["Z"], tr["y"]), ROOT / "networks/pretrained_11A.npz")
    Zb, yb = np.vstack([tr["Z"], pr["Z"]]), np.concatenate([tr["y"], pr["y"]])
    H.save(train_adam(Zb, yb), ROOT / "networks/adam_11A_1B.npz")
    if "--no-gbr" not in sys.argv:
        gbr = GradientBoostingRegressor(max_depth=10, n_estimators=1000, random_state=0).fit(Zb, yb)
        with open(ROOT / "networks/gbr_11A_1B.pkl", "wb") as f:
            pickle.dump(gbr, f)
    print("done")
