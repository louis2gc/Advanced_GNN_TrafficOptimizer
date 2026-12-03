"""GNN actor-critic for traffic-signal control (plain PyTorch, no PyG).

1. Approach encoder: MLP on each approach's features -> one vector per approach (padding ignored).
2. Node init: pooled approach vectors + pooled vectors of the approaches currently green + phase timing.
3. Message passing: L edge-aware attention layers. Two relations, each with its own weights:
     "fwd": upstream -> downstream (traffic heading my way),
     "rev": downstream -> upstream (storage left where my traffic goes).
   Road direction != information direction, so both are kept separate.
4. Actor: score each green phase from [node vector, summary of the approaches that phase serves,
   is-current flag]. Logit of "keep" (action 0) = score of the current phase; logit of "request phase k"
   = score of phase k. Illegal actions are masked to -inf BEFORE the softmax.
5. Critic: centralised, mean of node vectors -> value of the whole network.
`use_graph=False` replaces message passing by per-node MLPs of the same depth (no exchange between nodes),
for the "does the graph help at equal information" comparison.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rl.contract import GraphSpec, FEATURE_SCALE, EDGE_SCALE, CHANNELS

NEG = -1e9


def mlp(i, h, o, n=2):
    layers, d = [], i
    for _ in range(n - 1):
        layers += [nn.Linear(d, h), nn.ReLU()]; d = h
    return nn.Sequential(*layers, nn.Linear(d, o))


def masked_mean(x, m, dim):
    m = m.unsqueeze(-1).float()
    return (x * m).sum(dim) / m.sum(dim).clamp(min=1.0)


class EdgeAttention(nn.Module):
    """One relation of edge-aware attention: messages from src to dst, softmax over each dst's in-edges."""

    def __init__(self, d, de, heads=2):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.q = nn.Linear(d, d); self.k = nn.Linear(d + de, d); self.v = nn.Linear(d + de, d)

    def forward(self, h, src, dst, e):
        # h [B,N,d], src/dst [E], e [E,de]
        B, N, d = h.shape
        ee = e.unsqueeze(0).expand(B, -1, -1)
        kv_in = torch.cat([h[:, src], ee], -1)
        q = self.q(h[:, dst]).view(B, -1, self.h, self.dk)
        k = self.k(kv_in).view(B, -1, self.h, self.dk)
        v = self.v(kv_in).view(B, -1, self.h, self.dk)
        logit = (q * k).sum(-1) / self.dk ** 0.5                       # [B,E,H]
        idx = dst.view(1, -1, 1).expand(B, -1, self.h)
        mx = torch.full((B, N, self.h), NEG, device=h.device).scatter_reduce(1, idx, logit, "amax", include_self=True)
        w = torch.exp(logit - mx.gather(1, idx))
        den = torch.zeros(B, N, self.h, device=h.device).scatter_add(1, idx, w)
        alpha = w / den.gather(1, idx).clamp(min=1e-9)                 # softmax over in-edges of each dst
        out = torch.zeros(B, N, self.h, self.dk, device=h.device)
        out.index_add_(1, dst, alpha.unsqueeze(-1) * v)
        return out.view(B, N, d), alpha                                # nodes without in-edges get 0


class GNNLayer(nn.Module):
    def __init__(self, d, de, relations):
        super().__init__()
        self.relations = relations
        self.att = nn.ModuleDict({r: EdgeAttention(d, de) for r in relations})
        self.self_lin = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, h, edge_index, e):
        src, dst = edge_index
        agg = self.self_lin(h)
        for r in self.relations:
            s, t = (src, dst) if r == "fwd" else (dst, src)
            m, _ = self.att[r](h, s, t, e)
            agg = agg + m
        return self.norm(h + F.relu(agg))


class SignalPolicy(nn.Module):
    def __init__(self, graph: GraphSpec, d=64, layers=2, relations=("fwd", "rev"), use_graph=True):
        super().__init__()
        self.use_graph = use_graph
        self.register_buffer("edge_index", torch.as_tensor(graph.edge_index, dtype=torch.long))
        self.register_buffer("edge_attr", torch.as_tensor(graph.edge_attr / EDGE_SCALE, dtype=torch.float32))
        self.register_buffer("amask", torch.as_tensor(graph.approach_mask))
        self.register_buffer("phase_app", torch.as_tensor(graph.phase_approaches))
        self.register_buffer("pmask", torch.as_tensor(graph.phase_mask))
        self.register_buffer("fscale", torch.as_tensor(FEATURE_SCALE))
        self.p_max = graph.p_max
        self.app_enc = mlp(len(CHANNELS), d, d)
        self.node_init = mlp(3 * d + 2, d, d)
        de = graph.edge_attr.shape[1]
        if use_graph:
            self.layers = nn.ModuleList([GNNLayer(d, de, relations) for _ in range(layers)])
        else:
            self.layers = nn.ModuleList([nn.Sequential(nn.Linear(d, d), nn.ReLU()) for _ in range(layers)])
        self.phase_head = mlp(2 * d + 1, d, 1)
        self.keep_bias = nn.Parameter(torch.zeros(1))
        self.critic = mlp(d, d, 1)

    def forward(self, x, phase, elapsed, in_transition, action_mask):
        """x [B,N,A,C] raw features (rl.contract.apply_variant), phase [B,N], elapsed [B,N], in_transition [B,N],
        action_mask [B,N,P+1] bool. Returns masked logits [B,N,P+1] and value [B]."""
        B = x.shape[0]
        am = self.amask.unsqueeze(0).expand(B, -1, -1)
        a = self.app_enc(x / self.fscale) * am.unsqueeze(-1)                     # [B,N,A,d]
        cur = self.phase_app[torch.arange(self.phase_app.shape[0], device=x.device), phase]  # [B,N,A]
        node_feat = torch.cat([masked_mean(a, am, 2), a.max(2).values, masked_mean(a, cur & am, 2),
                               (elapsed / 60.0).unsqueeze(-1), in_transition.float().unsqueeze(-1)], -1)
        h = self.node_init(node_feat)
        for layer in self.layers:
            h = layer(h, self.edge_index, self.edge_attr) if self.use_graph else layer(h) + h
        # per-phase summaries [B,N,P,d]
        pa = self.phase_app.unsqueeze(0).float()                                 # [1,N,P,A]
        summ = torch.einsum("bnpa,bnad->bnpd", pa.expand(B, -1, -1, -1), a) / pa.sum(-1, keepdim=True).clamp(min=1)
        is_cur = F.one_hot(phase, self.p_max).float().unsqueeze(-1)              # [B,N,P,1]
        hp = h.unsqueeze(2).expand(-1, -1, self.p_max, -1)
        score = self.phase_head(torch.cat([hp, summ, is_cur], -1)).squeeze(-1)  # [B,N,P]
        keep = score.gather(2, phase.unsqueeze(-1)) + self.keep_bias
        logits = torch.cat([keep, score], -1).masked_fill(~action_mask, NEG)
        value = self.critic(h.mean(1)).squeeze(-1)
        return logits, value


def obs_to_tensors(x, obs_list, device="cpu"):
    """Stack a list of (model input array, Observation) into batched tensors."""
    t = lambda arrs, dt: torch.as_tensor(np.stack(arrs), dtype=dt, device=device)
    return (t(x, torch.float32), t([o.phase for o in obs_list], torch.long),
            t([o.elapsed for o in obs_list], torch.float32), t([o.in_transition for o in obs_list], torch.bool),
            t([o.action_mask for o in obs_list], torch.bool))
