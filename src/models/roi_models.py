"""Region-level deep models. All three take the SAME inputs, so differences reflect architecture:

  x   (B, 200, F)   node features per Schaefer region: ALFF, fALFF [, FC to each Yeo-7 network]
                    + fixed position (centroid xyz, network one-hot)
  fc  (B, 200, 200) Fisher-z functional connectivity (subject-specific, or the training-fold group mean
                    for the ALFF-only condition)

and return (cdrsb_z, dx_logits), like the voxel CNN (src/models/cnn3d.py).

  RegionGNN          2 message-passing layers over a top-k FC graph; readout = mean per Yeo-7 network
  RegionTransformer  ViT-style: one token per region + [CLS]; optional FC bias on attention scores
  PaintedCNN         paints region features back into a 6 mm MNI grid and runs a small 3D CNN
"""
import torch
from torch import nn

from src.models.cnn3d import CNN3D


def fc_graph(fc, k=10):
    """Top-k positive FC edges per node, symmetrized, + self loops, then D^-1/2 A D^-1/2. fc: (B, N, N)."""
    w = fc.clamp(min=0)
    thr = w.topk(k, dim=-1).values[..., -1:]                     # k-th largest per row
    a = torch.where(w >= thr, w, torch.zeros_like(w))
    a = torch.maximum(a, a.transpose(1, 2)) + torch.eye(a.shape[-1], device=a.device)
    d = a.sum(-1).rsqrt()
    return d.unsqueeze(-1) * a * d.unsqueeze(-2)


class GraphLayer(nn.Module):
    """h_i' = ReLU( W_self h_i + W_neigh * sum_j A_ij h_j ), residual when sizes match."""

    def __init__(self, d_in, d_out, dropout):
        super().__init__()
        self.self_lin, self.neigh_lin = nn.Linear(d_in, d_out), nn.Linear(d_in, d_out, bias=False)
        self.norm, self.drop, self.res = nn.LayerNorm(d_out), nn.Dropout(dropout), d_in == d_out

    def forward(self, h, adj):
        out = self.drop(torch.relu(self.norm(self.self_lin(h) + self.neigh_lin(adj @ h))))
        return out + h if self.res else out


class RegionGNN(nn.Module):
    def __init__(self, d_in, network_onehot, hidden=16, layers=2, k=10, dropout=0.3, n_classes=3):
        super().__init__()
        self.k = k
        self.layers = nn.ModuleList([GraphLayer(d_in if i == 0 else hidden, hidden, dropout) for i in range(layers)])
        pool = network_onehot.T.float()                           # (7, 200): mean of the regions in each network
        self.register_buffer("pool", pool / pool.sum(1, keepdim=True))
        d = hidden * pool.shape[0]
        self.drop = nn.Dropout(dropout)
        self.reg_head, self.cls_head = nn.Linear(d, 1), nn.Linear(d, n_classes)

    def forward(self, x, fc):
        adj, h = fc_graph(fc, self.k), x
        for layer in self.layers:
            h = layer(h, adj)
        z = self.drop((self.pool @ h).flatten(1))                 # (B, 7 * hidden)
        return self.reg_head(z).squeeze(1), self.cls_head(z)


class BiasedAttentionLayer(nn.Module):
    """Pre-norm transformer encoder layer; attention scores get + gamma_h * FC_ij (per head) if fc is given."""

    def __init__(self, d, heads, ff, dropout, fc_bias):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, d))
        self.drop = nn.Dropout(dropout)
        self.gamma = nn.Parameter(torch.zeros(heads)) if fc_bias else None
        self.last_attn = None

    def forward(self, x, fc=None):
        B, L, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        s = q @ k.transpose(-1, -2) / self.dh ** 0.5                       # (B, h, L, L)
        if self.gamma is not None and fc is not None:
            bias = torch.zeros(B, L, L, device=x.device)
            bias[:, 1:, 1:] = fc                                            # [CLS] (token 0) gets no bias
            s = s + self.gamma.view(1, -1, 1, 1) * bias.unsqueeze(1)
        attn = s.softmax(-1)
        self.last_attn = attn.detach()
        x = x + self.drop(self.proj((self.drop(attn) @ v).transpose(1, 2).reshape(B, L, D)))
        return x + self.drop(self.ff(self.n2(x)))


class RegionTransformer(nn.Module):
    def __init__(self, d_in, d=16, heads=2, depth=1, ff=32, dropout=0.3, fc_bias=False, n_classes=3):
        super().__init__()
        self.embed = nn.Linear(d_in, d)      # position (xyz + network) is part of x, so it is embedded too
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.layers = nn.ModuleList([BiasedAttentionLayer(d, heads, ff, dropout, fc_bias) for _ in range(depth)])
        self.norm, self.drop = nn.LayerNorm(d), nn.Dropout(dropout)
        self.reg_head, self.cls_head = nn.Linear(d, 1), nn.Linear(d, n_classes)

    def forward(self, x, fc):
        h = torch.cat([self.cls.expand(len(x), -1, -1), self.embed(x)], 1)
        for layer in self.layers:
            h = layer(h, fc)
        z = self.drop(self.norm(h[:, 0]))
        return self.reg_head(z).squeeze(1), self.cls_head(z)

    def cls_attention(self):
        """(B, 200) attention from [CLS] to each region in the last layer, averaged over heads."""
        return self.layers[-1].last_attn[:, :, 0, 1:].mean(1)


class PaintedCNN(nn.Module):
    """Each region's features are written into every voxel of that region (6 mm grid); background = 0."""

    def __init__(self, n_channels, label_grid, channels=(4, 8, 16, 32), dropout=0.5, n_classes=3):
        super().__init__()
        self.register_buffer("labels", torch.as_tensor(label_grid, dtype=torch.long))   # 0 = background, 1..200
        self.cnn = CNN3D(in_channels=n_channels, channels=channels, dropout=dropout, n_classes=n_classes)

    def forward(self, x, fc=None):
        B, N, C = x.shape
        padded = torch.cat([torch.zeros(B, 1, C, device=x.device), x], 1)    # index 0 -> background
        vol = padded[:, self.labels]                                       # (B, X, Y, Z, C)
        return self.cnn(vol.permute(0, 4, 1, 2, 3).contiguous())
