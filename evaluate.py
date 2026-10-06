import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lifelines import AalenJohansenFitter
from pycox.evaluation import EvalSurv
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score
from sksurv.metrics import cumulative_dynamic_auc

from train import DATASETS, bins, build, config, labels, layout, load_split


def cif(logits):
    B = logits.shape[0]
    p = torch.softmax(torch.from_numpy(logits).view(B, -1), dim=1).view(logits.shape).numpy()
    return np.cumsum(p, axis=2)


@torch.no_grad()
def predict(model, x, a, device, bs):
    model.eval()
    out = [model(torch.from_numpy(x[i:i + bs]).to(device), torch.from_numpy(a[i:i + bs]).to(device))[0].cpu().numpy()
           for i in range(0, len(x), bs)]
    return cif(np.concatenate(out))


def ctd(F, dur, ev, cuts, K):
    res = []
    for r in range(1, K + 1):
        m = (ev == 0) | (ev == r)
        e = (ev[m] == r).astype(int)
        if m.sum() < 10 or e.sum() < 5:
            continue
        surv = pd.DataFrame((1.0 - F[m, r - 1]).T, index=cuts)
        res.append(float(EvalSurv(surv, dur[m], e, censor_surv="km").concordance_td()))
    return float(np.mean(res))


def calibrate(Fv, val, Ft, cuts, K):
    if K > 1:
        shift = np.stack([AalenJohansenFitter().fit(val[0], val[1], event_of_interest=r).predict(cuts).to_numpy()
                          - Fv[:, r - 1, :].mean(axis=0) for r in range(1, K + 1)])
        return np.clip(Ft + np.maximum.accumulate(shift, axis=1)[None], 0.0, 1.0)
    out = Ft.copy()
    m = (val[1] == 0) | (val[1] == 1)
    idx, e = bins(cuts, val[0])[m], val[1][m] == 1
    for k in range(Ft.shape[2]):
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        out[:, 0, k] = iso.fit(Fv[m, 0, k], (e & (idx <= k)).astype(float)).predict(Ft[:, 0, k])
    return out


def auc_early(F, cuts, train, test, horizons):
    y = []
    for d, e in (train, test):
        s = np.zeros(len(d), dtype=[("event", bool), ("time", float)])
        s["event"], s["time"] = e == 1, d
        y.append(s)
    vals = []
    for t in horizons:
        try:
            vals.append(float(cumulative_dynamic_auc(y[0], y[1], F[:, 0, bins(cuts, t)], np.array([t]))[0][0]))
        except ValueError:
            vals.append(float("nan"))
    return float(np.nanmean(vals))


def auprc(F, test, t):
    d, e = test
    Fa = F.sum(axis=1)
    j = max(0, min(int(np.searchsorted(np.linspace(0, d.max(), Fa.shape[-1]), t, side="right")) - 1, Fa.shape[-1] - 1))
    y = np.where(d <= t, (e > 0).astype(int), 0)
    return float(average_precision_score(y, np.clip(Fa[:, j], 1e-6, 1 - 1e-6)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data", default="data")
    ap.add_argument("--ckpt", default=None)
    a = ap.parse_args()
    c = config(a.dataset)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc = Path(a.data) / a.dataset / f"processed_seed{a.seed}"
    tn, K = c["tensor"], c["risks"]
    keys = layout(c)
    cuts = np.load(proc / f"cuts_{tn}.npy").astype(float)
    test, val = (load_split(proc, tn, s) for s in ("test", "val"))
    train = labels(proc, tn, "train")
    d42, e42 = labels(Path(a.data) / a.dataset / "processed_seed42", tn, "test")
    model = build(c, keys, test[0].shape[1], len(cuts)).to(device)
    ckpt = a.ckpt or Path("checkpoints") / f"{a.dataset}_seed{a.seed}.pt"
    model.load_state_dict(torch.load(ckpt, map_location=device))
    Ft = predict(model, *test[:2], device, c["batch_size"])
    Fv = predict(model, *val[:2], device, c["batch_size"])
    Fc = calibrate(Fv, val[2:], Ft, cuts, K)
    print(json.dumps({"dataset": a.dataset, "seed": a.seed, "c_td": ctd(Fc, *test[2:], cuts, K),
                      "auc_e": auc_early(Fc, cuts, train, test[2:], c["horizons"]),
                      "auprc": auprc(Ft, test[2:], float(np.median(d42[e42 > 0])))}, indent=1))


if __name__ == "__main__":
    main()
