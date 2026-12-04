"""Checks for the step-4 controller: run with  .venv/bin/python -m pytest tests/test_rl.py -q"""
import numpy as np
import torch
from torch.distributions import Categorical
from rl.contract import apply_variant
from rl.fake_env import FakeSignalEnv
from rl.model import SignalPolicy, obs_to_tensors
from rl.ppo import PPOConfig, rollout, update


def batch(env, obs, variant="all_routes"):
    return obs_to_tensors([apply_variant(obs, variant)], [obs])


def node_outputs(policy, tensors):
    """Node embeddings after message passing (re-run forward up to the GNN layers)."""
    out = {}
    h = policy.layers[-1].register_forward_hook(lambda m, i, o: out.setdefault("h", o))
    policy(*tensors); h.remove()
    return out["h"][0]


def test_messages_follow_edge_direction():
    env = FakeSignalEnv(); g = env.graph; obs = env.reset("mid", 0)
    src, dst = g.edge_index
    j = 0                                        # perturb node 0
    for rel, receivers in [("fwd", set(dst[src == j])), ("rev", set(src[dst == j]))]:
        torch.manual_seed(0)
        pol = SignalPolicy(g, layers=1, relations=(rel,)).eval()
        t = batch(env, obs); h0 = node_outputs(pol, t)
        x = t[0].clone(); x[0, j] += 5.0          # change node j's approach features
        h1 = node_outputs(pol, (x,) + t[1:])
        changed = {i for i in range(g.n_nodes) if i != j and not torch.allclose(h0[i], h1[i], atol=1e-6)}
        assert changed == receivers, (rel, changed, receivers)


def test_no_graph_has_no_exchange():
    env = FakeSignalEnv(); g = env.graph; obs = env.reset("mid", 0)
    pol = SignalPolicy(g, use_graph=False).eval()
    t = batch(env, obs); h0 = node_outputs(pol, t)
    x = t[0].clone(); x[0, 0] += 5.0
    h1 = node_outputs(pol, (x,) + t[1:])
    assert all(torch.allclose(h0[i], h1[i]) for i in range(1, g.n_nodes))


def test_mask_applied_before_sampling():
    env = FakeSignalEnv(); g = env.graph; pol = SignalPolicy(g)
    obs = env.reset("high", 1)
    for _ in range(60):
        logits, _ = pol(*batch(env, obs))
        p = Categorical(logits=logits[0]).probs.detach().numpy()
        assert np.all(p[~obs.action_mask] < 1e-12)
        a = Categorical(logits=logits[0]).sample().numpy()
        assert obs.action_mask[np.arange(g.n_nodes), a].all()
        obs = env.step(a).obs                     # env raises on an illegal action


def test_padding_is_ignored():
    env = FakeSignalEnv(); g = env.graph; obs = env.reset("mid", 0)
    pol = SignalPolicy(g).eval()
    t = batch(env, obs); l0, v0 = pol(*t)
    x = t[0].clone(); x[0][~torch.as_tensor(g.approach_mask)] = 99.0   # garbage in padded approach slots
    l1, v1 = pol(*((x,) + t[1:]))
    assert torch.allclose(l0, l1) and torch.allclose(v0, v1)


def test_variants_hide_route_channels():
    from rl.baselines import max_pressure
    env = FakeSignalEnv(); obs = env.reset("mid", 0); bg_seen = 0.0
    for _ in range(60):
        obs = env.step(max_pressure(obs, env.graph)).obs
        assert np.all(apply_variant(obs, "traffic")[..., 3:] == 0)
        np.testing.assert_array_equal(apply_variant(obs, "fleet_routes")[..., 3:], obs.route_eta[..., 0])
        np.testing.assert_array_equal(apply_variant(obs, "all_routes")[..., 3:], obs.route_eta.sum(-1))
        bg_seen += obs.route_eta[..., 1].sum()
    assert bg_seen > 0                           # background in transit exists, visible to all_routes only


def test_ppo_update_runs():
    env = FakeSignalEnv(episode_s=120); pol = SignalPolicy(env.graph)
    opt = torch.optim.Adam(pol.parameters(), 3e-4)
    b, m = rollout(env, pol, "fleet_routes", "mid", 1000, 1.0)
    st = update(pol, opt, [b], PPOConfig(epochs=1, minibatch=8))
    assert np.isfinite(list(st.values())).all() and len(b["rew"]) == 24


# ---------------------------------------------------------------- SUMO adapter (needs `sumo` on PATH)
import shutil, pytest
needs_sumo = pytest.mark.skipif(shutil.which("sumo") is None, reason="SUMO not on PATH (activate .venv)")


@needs_sumo
def test_sumo_adapter_matches_episode():
    from rl.sumo_env import SumoSignalEnv
    env = SumoSignalEnv(variant="all_routes", start=23400, end=23400 + 60)
    g = env.graph
    assert g.edge_index.max() < g.n_nodes and g.approach_mask.sum() == sum(len(env.signals[k].incoming) for k in env.ids)
    obs = env.reset("background", 1)
    assert env.episode.controlled == set(env.ids)
    rng = np.random.default_rng(0); pol = SignalPolicy(g)
    while True:
        logits, _ = pol(*obs_to_tensors([apply_variant(obs, "all_routes")], [obs]))
        a = Categorical(logits=logits[0]).sample().numpy()
        assert obs.action_mask[np.arange(g.n_nodes), a].all()
        assert (obs.action_mask[:, 1:].sum(1) <= 1).all()          # only the next green can be requested
        assert not obs.action_mask[obs.in_transition, 1:].any()      # nothing but "keep" during clearance
        res = env.step(a); obs = res.obs
        if res.done:
            break
    env.close()


@needs_sumo
def test_demand_range_draws_background_scale_per_seed():
    from rl.sumo_env import SumoSignalEnv
    env = SumoSignalEnv(variant="traffic", start=3600, end=3600 + 10, demand_range=(0.4, 0.6))
    drawn = []
    for seed in (1, 2, 1):
        env.reset("background", seed)
        scale = float(env.episode.command[env.episode.command.index("--scale") + 1])
        assert 0.4 <= env.demand <= 0.6 and scale == env.demand   # background config: scale = fraction
        drawn.append(env.demand)
    env.close()
    assert drawn[0] == drawn[2] and drawn[0] != drawn[1]          # reproducible per seed, varies across seeds


# ---------------------------------------------------------------- training script
def test_train_resume_and_checkpoints():
    import csv, subprocess, sys
    from rl.train import ROOT
    name = "pytest_resume_tmp"; out = ROOT / "runs" / name
    shutil.rmtree(out, ignore_errors=True)
    cmd = [sys.executable, "-m", "rl.train", "--env", "fake", "--iters", "2", "--ckpt-every", "1", "--name", name]
    try:
        subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True)
        cmd[cmd.index("--iters") + 1] = "3"
        res = subprocess.run(cmd + ["--resume"], cwd=ROOT, check=True, capture_output=True, text=True)
        assert "resumed pytest_resume_tmp at iteration 2" in res.stdout
        rows = list(csv.DictReader(open(out / "log.csv")))
        assert [int(r["iter"]) for r in rows] == [0, 1, 2]
        assert torch.load(out / "policy.pt", weights_only=False)["iter"] == 2
        assert sorted(p.name for p in (out / "ckpt").iterdir()) == [f"policy_{i:05d}.pt" for i in (1, 2, 3)]
    finally:
        shutil.rmtree(out, ignore_errors=True)
