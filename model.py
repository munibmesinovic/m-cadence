import math

import torch
import torch.nn as nn
import torch.nn.functional as F

PRECEDENCE = ["static", "icd", "dynamic", "rad"]


def dagma(A):
    return -torch.linalg.slogdet(torch.eye(A.shape[0], device=A.device, dtype=A.dtype) - A * A)[1]


class IntraGraph(nn.Module):
    def __init__(self, n, tau=0.05, gamma=0.1):
        super().__init__()
        self.W = nn.Parameter(torch.tril(torch.randn(n, n) * 0.01, diagonal=-1))
        self.tau, self.gamma = tau, gamma

    def forward(self):
        return self.W * torch.sigmoid((self.W.abs() - self.tau) / self.gamma)


class SoftPool(nn.Module):
    def __init__(self, n_in, n_out, hidden=64):
        super().__init__()
        self.assign = nn.Sequential(nn.Linear(1, hidden), nn.ReLU(), nn.Linear(hidden, n_out))
        self.n_in, self.n_out = n_in, n_out

    def forward(self, x):
        lead = x.shape[:-1]
        x = x.reshape(-1, self.n_in, 1)
        S = F.softmax(self.assign(x), dim=-1)
        denom = S.sum(dim=1, keepdim=True).clamp(min=1e-8)
        pooled = (S * x).sum(dim=1, keepdim=True) / denom
        return pooled.squeeze(1).reshape(*lead, self.n_out)


class TokenEmbed(nn.Module):
    def __init__(self, seq_len, n, d, dropout):
        super().__init__()
        self.projs = nn.ModuleList([nn.Linear(seq_len, d) for _ in range(n)])
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = x.permute(0, 2, 1)
        return self.drop(torch.stack([p(h[:, i, :]) for i, p in enumerate(self.projs)], dim=1))


class GIN(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))
        self.bn = nn.BatchNorm1d(d)

    def forward(self, h, A, m):
        agg = torch.bmm(A.unsqueeze(0) * m.unsqueeze(1), h)
        u = self.mlp((1 + self.eps) * h + agg)
        B, N, d = u.shape
        return self.bn(u.reshape(-1, d)).reshape(B, N, d)


class Attention(nn.Module):
    def __init__(self, d, heads, dropout, b, eps):
        super().__init__()
        self.heads, self.d_head = heads, d // heads
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.out_proj = nn.Linear(d, d)
        self.dropout = nn.Dropout(dropout)
        self.b, self.eps = b, eps

    def forward(self, x, A, m):
        B, N, d = x.shape
        q = self.q_proj(x).reshape(B, N, self.heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).reshape(B, N, self.heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).reshape(B, N, self.heads, self.d_head).transpose(1, 2)
        att = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        att = att + (torch.log(A.abs() + self.eps) * self.b).unsqueeze(0).unsqueeze(0)
        att = att.masked_fill((m == 0).unsqueeze(1).unsqueeze(1), float("-inf"))
        w = self.dropout(torch.nan_to_num(F.softmax(att, dim=-1), nan=0.0))
        return self.out_proj(torch.matmul(w, v).transpose(1, 2).reshape(B, N, d))


class Block(nn.Module):
    def __init__(self, d, heads, dropout, b, eps):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.attn = Attention(d, heads, dropout, b, eps)
        self.norm2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(4 * d, d), nn.Dropout(dropout))

    def forward(self, h, A, m):
        h = h + self.attn(self.norm1(h), A, m)
        return h + self.ff(self.norm2(h))


class MCadence(nn.Module):
    def __init__(self, modality_keys, num_risks, num_bins, seq_len, pool=None, mask_strength=1.0,
                 d_model=128, heads=4, n_blocks=2, head_hidden=128, head_dropout=0.3,
                 embed_dropout=0.1, attn_dropout=0.1, eps=1e-6):
        super().__init__()
        pool = pool or {}
        self.keys = modality_keys
        self.nodes = {n: min(pool.get(n, e - s), e - s) for n, (s, e) in modality_keys}
        self.ranges, o = {}, 0
        for n, d in self.nodes.items():
            self.ranges[n], o = (o, o + d), o + d
        self.total = o
        self.pools = nn.ModuleDict({n: SoftPool(e - s, self.nodes[n])
                                    for n, (s, e) in modality_keys if self.nodes[n] < e - s})
        self.intra = nn.ModuleDict({n: IntraGraph(d) for n, d in self.nodes.items()})
        rank = {n: i for i, n in enumerate(PRECEDENCE)}
        self.cross_pairs = [(i, j) for i in self.nodes for j in self.nodes if i != j and rank[i] < rank[j]]
        self.cross_gate = nn.Parameter(torch.zeros(len(self.cross_pairs)))
        self.token_embed = TokenEmbed(seq_len, o, d_model, embed_dropout)
        self.gin = nn.ModuleList([GIN(d_model)])
        self.attn_blocks = nn.ModuleList([Block(d_model, heads, attn_dropout, mask_strength, eps)
                                          for _ in range(n_blocks)])
        self.shared = nn.Linear(d_model, d_model)
        self.heads = nn.ModuleList([nn.Sequential(nn.Linear(d_model, head_hidden), nn.ReLU(),
                                                  nn.BatchNorm1d(head_hidden), nn.Dropout(head_dropout),
                                                  nn.Linear(head_hidden, num_bins))
                                    for _ in range(num_risks)])

    def adjacency(self):
        device = self.cross_gate.device
        A = torch.zeros(self.total, self.total, device=device)
        for n, (s, e) in self.ranges.items():
            A[s:e, s:e] = self.intra[n]()
        for k, (i, j) in enumerate(self.cross_pairs):
            (si, ei), (sj, ej) = self.ranges[i], self.ranges[j]
            A[sj:ej, si:ei] = self.cross_gate[k]
        idx = torch.arange(self.total, device=device)
        A[idx, idx] = torch.where(A[idx, idx].abs() > 1e-6, A[idx, idx], torch.ones_like(A[idx, idx]))
        return A

    def forward(self, x, avail):
        xs, ms = [], []
        for i, (n, (s, e)) in enumerate(self.keys):
            xs.append(self.pools[n](x[:, :, s:e]) if n in self.pools else x[:, :, s:e])
            ms.append(avail[:, i:i + 1].expand(-1, self.nodes[n]))
        x = torch.cat(xs, dim=-1)
        A = self.adjacency()
        h = self.token_embed(x)
        m = torch.cat(ms, dim=-1)
        for layer in self.gin:
            h = F.relu(layer(h, A, m))
        for blk in self.attn_blocks:
            h = blk(h, A, m)
        valid = m.unsqueeze(-1)
        z = self.shared((h * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1))
        logits = torch.stack([head(z) for head in self.heads], dim=1)
        dag = sum(dagma(g()) for g in self.intra.values())
        l1 = sum(g().abs().sum() for g in self.intra.values())
        return logits, dag, l1
