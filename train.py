import argparse
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, TensorDataset

from model import MCadence

DATASETS = ["eicu", "mimic", "mcmed", "hirid", "hirid_circ"]


def config(ds):
    cfg = yaml.safe_load(open(Path(__file__).with_name("config.yaml")))
    return {**cfg["common"], **cfg["datasets"][ds]}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def layout(c):
    keys, s = [], 0
    for n, d in c["modalities"].items():
        keys.append((n, (s, s + d)))
        s += d
    return keys


def labels(proc, tn, split):
    return (np.load(proc / f"durations_{split}_{tn}.npy").astype(np.float64),
            np.load(proc / f"events_{split}_{tn}.npy").astype(np.int64))


def load_split(proc, tn, split):
    x = np.load(proc / f"x_{split}_{tn}.npy").astype(np.float32)
    a = np.load(proc / f"modality_mask_{split}_{tn}.npy").astype(np.float32)
    return (x, a) + labels(proc, tn, split)


def bins(cuts, t):
    return np.clip(np.searchsorted(cuts, t, side="right") - 1, 0, len(cuts) - 1)


def build(c, keys, seq_len, n_bins):
    return MCadence(keys, c["risks"], n_bins, seq_len, pool=c["pool"], mask_strength=c["mask_strength"])


def pad_softmax(logits):
    flat = logits.view(logits.shape[0], -1)
    return torch.cat([flat, torch.zeros_like(flat[:, :1])], dim=1).softmax(1)[:, :-1].view(logits.shape)


def nll(logits, idx, ev, w, eps=1e-7):
    e = (ev.view(-1) - 1).int()
    event = (e != -1).float()
    idx = idx.view(-1).int()
    p = pad_softmax(logits)
    i = torch.arange(logits.size(0), device=logits.device)
    idx = idx.clamp(0, p.shape[2] - 1)
    e = e.clamp(-1, p.shape[1] - 1)
    loss_e = -p[i, e, idx].relu().add(eps).log().mul(event)
    S = (1 - p.cumsum(2)[i, :, idx].sum(1)).relu()
    loss_c = -S.add(eps).log().mul(1 - event)
    return ((loss_e + loss_c) * w[ev.long().view(-1)]).mean()


def rank(logits, idx, ev, R, sigma):
    e = ev.float().view(-1) - 1
    B, K = logits.shape[:2]
    p = pad_softmax(logits)
    y = torch.zeros_like(p)
    y[torch.arange(B, device=y.device), :, idx.view(-1).clamp(0, y.shape[2] - 1).long()] = 1.0
    losses = []
    for k in range(K):
        Fk = p[:, k].cumsum(1).matmul(y[:, k].transpose(0, 1))
        r = (torch.ones((B, 1), device=p.device).matmul(Fk.diag().view(1, -1)) - Fk).transpose(0, 1)
        losses.append((R * torch.exp(-r / sigma)).mean(1, keepdim=True).view(-1) * (e == k).float())
    return sum(lo.mean() for lo in losses)


def rank_pairs(idx, ev):
    d, e = idx[:, None], ev[:, None]
    return ((e > 0) & ((d < d.T) | ((d == d.T) & (e.T == 0)))).float()


def objective(model, batch, c, w):
    x, a, idx, ev = batch
    logits, dag, l1 = model(x, a)
    n = nll(logits, idx, ev, w)
    r = rank(logits, idx, ev, rank_pairs(idx, ev), c["sigma"]) * c["rank_scale"]
    return c["alpha"] * n + (1 - c["alpha"]) * r + c["dag_lambda"] * dag + c["l1_lambda"] * l1


def train_epoch(model, batches, opt, c, w, device):
    model.train()
    for batch in batches:
        opt.zero_grad()
        loss = objective(model, [t.to(device) for t in batch], c, w)
        if torch.isnan(loss) or torch.isinf(loss):
            continue
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()


@torch.no_grad()
def val_loss(model, batches, c, w, device):
    model.eval()
    vl = [objective(model, [t.to(device) for t in batch], c, w).item() for batch in batches]
    vl = [v for v in vl if not math.isnan(v)]
    return sum(vl) / max(len(vl), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="checkpoints")
    a = ap.parse_args()
    c = config(a.dataset)
    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc = Path(a.data) / a.dataset / f"processed_seed{a.seed}"
    tn = c["tensor"]
    keys = layout(c)
    cuts = np.load(proc / f"cuts_{tn}.npy")
    data = {}
    for split in ("train", "val"):
        x, av, dur, ev = load_split(proc, tn, split)
        data[split] = TensorDataset(*(torch.from_numpy(t) for t in (x, av, bins(cuts, dur), ev)))
    model = build(c, keys, data["train"].tensors[0].shape[1], len(cuts)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=7)
    w = torch.tensor(c["class_weights"], dtype=torch.float32, device=device)
    train_loader = DataLoader(data["train"], batch_size=c["batch_size"], shuffle=True, drop_last=True)
    val_loader = DataLoader(data["val"], batch_size=c["batch_size"], shuffle=False)
    out = Path(a.out) / f"{a.dataset}_seed{a.seed}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    best, wait = float("inf"), 0
    for epoch in range(1, c["epochs"] + 1):
        train_epoch(model, train_loader, opt, c, w, device)
        val = val_loss(model, val_loader, c, w, device)
        sched.step(val)
        if val < best:
            best, wait = val, 0
            torch.save(model.state_dict(), out)
        else:
            wait += 1
        print(f"epoch {epoch} val_loss {val:.4f}", flush=True)
        if wait >= c["patience"]:
            break


if __name__ == "__main__":
    main()
