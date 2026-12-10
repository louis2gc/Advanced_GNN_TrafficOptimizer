"""PyTorch Geometric version of the message-passing part of `rl.model.SignalPolicy`.

`rl/model.py` implements its attention with dense tensors and scatter ops so it has no PyG dependency.
This file writes the same computation with `torch_geometric.nn.MessagePassing`. The modules use the same
parameter names as the dense ones (`q`, `k`, `v`, `att.fwd`, `att.rev`, `self_lin`, `norm`), so trained
weights load with a plain `load_state_dict`. `tests/test_pyg_layers.py` checks that both versions give
the same outputs, with random weights and with a trained checkpoint.

Batching: the dense model works on h [B, N, d], i.e. B copies of one road graph with N intersections.
PyG instead puts the B graphs side by side as one big graph with B*N nodes: graph b's node i becomes
node b*N + i and its edges are shifted by b*N (`batch_graph` does this with `torch_geometric.data.Batch`).
Since the copies are not connected, messages never cross from one sample to another.

Relation to `torch_geometric.nn.TransformerConv(d, d // heads, heads=heads, edge_dim=de, root_weight=False)`:
it computes the same attention (query from the destination, scaled dot product with sqrt(d_head), softmax
over each destination's in-edges, sum of alpha * value), but it is NOT exactly equivalent. Split our
linear layers on the concatenation [h_src, e] into a node part and an edge part:
    key   = k([h_src, e]) = K_h h_src + K_e e + b_k
    value = v([h_src, e]) = V_h h_src + V_e e + b_v
TransformerConv computes key = lin_key(h_src) + W_e e and value = lin_value(h_src) + W_e e with ONE
edge matrix W_e (`lin_edge`, no bias) shared by key and value. The two match exactly only if K_e == V_e
(then take lin_key = (K_h, b_k), lin_value = (V_h, b_v), lin_edge = K_e). Our trained model has K_e != V_e,
so it cannot be loaded into TransformerConv: what an edge (length, lanes, free-flow time) does to "how much
to listen" (key) and to "what is said" (value) is learned separately here. The rest maps directly:
our `self_lin` plays the role of TransformerConv's `lin_skip` (root weight), applied once per layer
instead of once per relation.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax


class EdgeAttentionConv(MessagePassing):
    """Edge-aware multi-head attention for one relation (messages flow edge_index[0] -> edge_index[1]).

    For every edge j -> i with edge features e_ji:
      1. query  q_i  = Q h_i                (what node i is looking for)
      2. key    k_ji = K [h_j, e_ji]        (what the sender and the road between them offer)
      3. value  v_ji = V [h_j, e_ji]        (the message content)
      4. score  s_ji = <q_i, k_ji> / sqrt(d_head), one per head
      5. alpha_ji = softmax of s_ji over all edges arriving at i (weights sum to 1 per node and head)
      6. output h'_i = sum_j alpha_ji * v_ji, heads concatenated back to d. No in-edges -> 0.
    """

    def __init__(self, d, de, heads=2):
        super().__init__(aggr="add", node_dim=0)  # step 6: sum messages; dim 0 of x indexes nodes
        self.heads, self.dk = heads, d // heads
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d + de, d)
        self.v = nn.Linear(d + de, d)

    def forward(self, x, edge_index, edge_attr):
        """x [num_nodes, d], edge_index [2, E] (row 0 = source, row 1 = destination), edge_attr [E, de]."""
        out = self.propagate(edge_index, x=x, edge_attr=edge_attr)    # [num_nodes, heads, dk]
        return out.reshape(-1, self.heads * self.dk)

    def message(self, x_i, x_j, edge_attr, index, ptr, size_i):
        # PyG calls this once with all edges: x_i = destination features, x_j = source features
        # (both [E, d]); `index` is the destination of each edge, used to group edges for the softmax.
        H, dk = self.heads, self.dk
        q = self.q(x_i).view(-1, H, dk)
        kv_in = torch.cat([x_j, edge_attr], dim=-1)
        k = self.k(kv_in).view(-1, H, dk)
        v = self.v(kv_in).view(-1, H, dk)
        alpha = softmax((q * k).sum(-1) / dk ** 0.5, index, ptr, size_i)   # [E, H]
        return alpha.unsqueeze(-1) * v                                     # [E, H, dk], summed per destination


class GNNLayerPyG(nn.Module):
    """One layer of `rl.model.GNNLayer`: h' = LayerNorm(h + ReLU(S h + m_fwd + m_rev)).

    m_fwd: attention over upstream neighbours (edges as given, upstream -> downstream).
    m_rev: attention over downstream neighbours, same edges flipped, own weights, same edge features.
    S h:   a linear map of the node's own state (a "self loop" kept separate from the neighbours).
    The residual (h + ...) and LayerNorm keep the scale stable when layers are stacked.
    """

    def __init__(self, d, de, relations=("fwd", "rev")):
        super().__init__()
        self.relations = relations
        self.att = nn.ModuleDict({r: EdgeAttentionConv(d, de) for r in relations})
        self.self_lin = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, h, edge_index, edge_attr):
        agg = self.self_lin(h)
        for r in self.relations:
            ei = edge_index if r == "fwd" else edge_index.flip(0)    # rev: swap source and destination rows
            agg = agg + self.att[r](h, ei, edge_attr)
        return self.norm(h + F.relu(agg))


def batch_graph(edge_index, edge_attr, B, N):
    """B copies of one graph as a single PyG graph: edge_index [2, B*E] (copy b shifted by b*N), edge_attr [B*E, de]."""
    g = Batch.from_data_list([Data(edge_index=edge_index, edge_attr=edge_attr, num_nodes=N)] * B)
    return g.edge_index, g.edge_attr


class MessagePassingStack(nn.Module):
    """The L message-passing layers of a SignalPolicy, in PyG. Input/output in the dense layout [B, N, d]."""

    def __init__(self, d, de, n_layers, relations=("fwd", "rev")):
        super().__init__()
        self.layers = nn.ModuleList([GNNLayerPyG(d, de, relations) for _ in range(n_layers)])

    def forward(self, h, edge_index, edge_attr):
        B, N, d = h.shape
        ei, ea = batch_graph(edge_index, edge_attr, B, N)
        x = h.reshape(B * N, d)              # row b*N + i = node i of sample b, matching batch_graph
        for layer in self.layers:
            x = layer(x, ei, ea)
        return x.view(B, N, d)

    @classmethod
    def from_policy(cls, policy_or_state):
        """Build the stack and copy the GNN weights from a trained SignalPolicy (module or state_dict)."""
        sd = policy_or_state.state_dict() if isinstance(policy_or_state, nn.Module) else policy_or_state
        layer_sd = {k[len("layers."):]: v for k, v in sd.items() if k.startswith("layers.")}
        n_layers = 1 + max(int(k.split(".")[0]) for k in layer_sd)
        relations = tuple(r for r in ("fwd", "rev") if f"0.att.{r}.q.weight" in layer_sd)
        d = layer_sd["0.self_lin.weight"].shape[0]
        de = layer_sd[f"0.att.{relations[0]}.k.weight"].shape[1] - d
        stack = cls(d, de, n_layers, relations)
        stack.layers.load_state_dict(layer_sd)   # same parameter names as rl.model.GNNLayer: strict copy
        return stack
