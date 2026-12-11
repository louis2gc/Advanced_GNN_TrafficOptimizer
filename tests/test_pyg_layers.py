"""The PyG layers (rl/pyg_layers.py) must reproduce the dense layers of rl/model.py exactly.

Run with  .venv/bin/python -m pytest tests/test_pyg_layers.py -q
"""
from pathlib import Path
import numpy as np
import pytest
import torch

pytest.importorskip("torch_geometric")
from torch_geometric.nn import TransformerConv
from rl.contract import GraphSpec, CHANNELS
from rl.fake_env import FakeSignalEnv
from rl.model import EdgeAttention, GNNLayer, SignalPolicy
from rl.pyg_layers import EdgeAttentionConv, MessagePassingStack, batch_graph

CKPT = Path(__file__).resolve().parents[1] / "results/cruise/runs/lam_adamw_2/policy_00175.pt"
ATOL = 1e-5


def fake_graph():
    g = FakeSignalEnv().graph
    return g, torch.as_tensor(g.edge_index), torch.as_tensor(g.edge_attr / 100.0)


def flat(h):
    return h.reshape(-1, h.shape[-1])


def test_batch_graph_offsets():
    _, ei, ea = fake_graph(); N, E = 6, ei.shape[1]
    bei, bea = batch_graph(ei, ea, B=3, N=N)
    assert bei.shape == (2, 3 * E) and bea.shape == (3 * E, ea.shape[1])
    assert torch.equal(bei[:, E:2 * E], ei + N) and torch.equal(bei[:, 2 * E:], ei + 2 * N)


@pytest.mark.parametrize("drop_in_edges_of", [None, 0])
def test_edge_attention_conv_matches_dense(drop_in_edges_of):
    torch.manual_seed(0)
    g, ei, ea = fake_graph(); N, B, d = g.n_nodes, 4, 16
    if drop_in_edges_of is not None:             # node with no incoming edge must get exactly 0
        keep = ei[1] != drop_in_edges_of; ei, ea = ei[:, keep], ea[keep]
    dense = EdgeAttention(d, ea.shape[1])
    conv = EdgeAttentionConv(d, ea.shape[1]); conv.load_state_dict(dense.state_dict())
    h = torch.randn(B, N, d)
    ref, _ = dense(h, ei[0], ei[1], ea)
    bei, bea = batch_graph(ei, ea, B, N)
    out = conv(flat(h), bei, bea).view(B, N, d)
    torch.testing.assert_close(out, ref, atol=ATOL, rtol=0)
    if drop_in_edges_of is not None:
        assert torch.all(out[:, drop_in_edges_of] == 0)


def test_stack_matches_dense_random_weights():
    torch.manual_seed(1)
    g, _, _ = fake_graph(); B = 5
    pol = SignalPolicy(g, d=32, layers=3)
    for p in pol.parameters():                   # non-default weights, incl. LayerNorm affine
        torch.nn.init.normal_(p, std=0.3)
    stack = MessagePassingStack.from_policy(pol)
    h = torch.randn(B, g.n_nodes, 32)
    ref = h
    for layer in pol.layers:
        ref = layer(ref, pol.edge_index, pol.edge_attr)
    torch.testing.assert_close(stack(h, pol.edge_index, pol.edge_attr), ref, atol=ATOL, rtol=0)


def policy_from_checkpoint(path):
    """Rebuild the trained SignalPolicy without SUMO: the graph is stored in the state_dict buffers."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd, args = ck["state"], ck["args"]
    n, a_max = sd["amask"].shape
    graph = GraphSpec(node_ids=[str(i) for i in range(n)], edge_index=sd["edge_index"].numpy(),
                      edge_attr=sd["edge_attr"].numpy(), approach_mask=sd["amask"].numpy(),
                      approach_edge=-np.ones((n, a_max), np.int64),
                      phase_approaches=sd["phase_app"].numpy(), phase_mask=sd["pmask"].numpy())
    pol = SignalPolicy(graph, d=args["hidden"], layers=args["layers"], use_graph=not args["no_graph"])
    pol.load_state_dict(sd)                      # also restores the scaled edge_attr buffer
    return pol.eval(), sd


@pytest.mark.skipif(not CKPT.exists(), reason="trained checkpoint not available")
def test_stack_matches_dense_trained_checkpoint():
    pol, sd = policy_from_checkpoint(CKPT)
    stack = MessagePassingStack.from_policy(sd).eval()
    N, B = pol.amask.shape[0], 8
    # realistic node states: run the trained encoder on random traffic features, capture h before the GNN
    g = torch.Generator().manual_seed(0)
    x = torch.rand(B, N, pol.amask.shape[1], len(CHANNELS), generator=g) * pol.fscale * 2
    phase = torch.zeros(B, N, dtype=torch.long)
    elapsed = torch.rand(B, N, generator=g) * 60
    mask = torch.ones(B, N, pol.p_max + 1, dtype=torch.bool)
    seen = {}
    def record(name, take_input):                # a forward hook must return None, else it replaces the output
        def hook(module, inputs, output):
            seen[name] = inputs[0] if take_input else output
        return hook
    hooks = [pol.layers[0].register_forward_hook(record("h0", True)),
             pol.layers[-1].register_forward_hook(record("hL", False))]
    with torch.no_grad():
        pol(x, phase, elapsed, torch.zeros(B, N, dtype=torch.bool), mask)
        out = stack(seen["h0"], pol.edge_index, pol.edge_attr)
    for hk in hooks: hk.remove()
    torch.testing.assert_close(out, seen["hL"], atol=ATOL, rtol=0)


def transformer_conv_from(conv: EdgeAttentionConv, d):
    """TransformerConv with our weights split into node / edge parts; edge part taken from the KEY linear."""
    H, dk = conv.heads, conv.dk
    de = conv.k.in_features - d
    tc = TransformerConv(d, dk, heads=H, edge_dim=de, root_weight=False)
    with torch.no_grad():
        tc.lin_query.weight.copy_(conv.q.weight); tc.lin_query.bias.copy_(conv.q.bias)
        tc.lin_key.weight.copy_(conv.k.weight[:, :d]); tc.lin_key.bias.copy_(conv.k.bias)
        tc.lin_value.weight.copy_(conv.v.weight[:, :d]); tc.lin_value.bias.copy_(conv.v.bias)
        tc.lin_edge.weight.copy_(conv.k.weight[:, d:])          # one shared edge matrix
    return tc


def test_transformer_conv_equivalent_only_with_tied_edge_weights():
    torch.manual_seed(2)
    g, ei, ea = fake_graph(); N, B, d = g.n_nodes, 3, 16
    conv = EdgeAttentionConv(d, ea.shape[1])
    bei, bea = batch_graph(ei, ea, B, N); x = torch.randn(B * N, d)
    # untied (as trained): TransformerConv cannot reproduce the separate edge part of the value
    assert not torch.allclose(transformer_conv_from(conv, d)(x, bei, bea), conv(x, bei, bea), atol=1e-3)
    # tie the edge part of value to that of key: now exactly equal
    with torch.no_grad():
        conv.v.weight[:, d:] = conv.k.weight[:, d:]
    torch.testing.assert_close(transformer_conv_from(conv, d)(x, bei, bea), conv(x, bei, bea), atol=ATOL, rtol=0)


@pytest.mark.skipif(not CKPT.exists(), reason="trained checkpoint not available")
def test_trained_edge_weights_are_not_tied():
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)["state"]
    d = sd["layers.0.self_lin.weight"].shape[0]
    for key in [k for k in sd if k.endswith(".k.weight")]:
        k_e, v_e = sd[key][:, d:], sd[key.replace(".k.", ".v.")][:, d:]
        assert (k_e - v_e).abs().max() > 1e-2, key
