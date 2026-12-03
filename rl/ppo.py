"""Shared-parameter multi-agent PPO with a centralised critic.

All lights use the same network. The joint action log-probability is the sum of the per-light
log-probabilities (lights with a single legal action contribute 0). One global reward per decision step
(rl.contract.reward), one value for the whole network, GAE advantages.
"""
from dataclasses import dataclass
import numpy as np
import torch
from torch.distributions import Categorical
from rl.contract import apply_variant, reward
from rl.model import obs_to_tensors


@dataclass
class PPOConfig:
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    minibatch: int = 128
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    reward_scale: float = 0.1


def rollout(env, policy, variant, scenario, seed, lambda_bg, greedy=False, eta_noise=0.0, rng=None):
    """Play one episode. Returns the transitions (for PPO) and episode metrics."""
    obs = env.reset(scenario, seed)
    n = env.graph.n_nodes
    buf = dict(x=[], obs=[], act=[], logp=[], val=[], rew=[], done=[])
    wf = wb = ret = 0.0
    while True:
        x = apply_variant(_noisy(obs, eta_noise, rng), variant)
        with torch.no_grad():
            logits, v = policy(*obs_to_tensors([x], [obs]))
            dist = Categorical(logits=logits[0])
            a = logits[0].argmax(-1) if greedy else dist.sample()
            lp = dist.log_prob(a).sum()
        res = env.step(a.numpy())
        r = reward(res, lambda_bg, n)
        for k, val in zip(buf, (x, obs, a.numpy(), lp.item(), v.item(), r, res.done)):
            buf[k].append(val)
        wf += res.wait_fleet; wb += res.wait_bg; ret += r
        obs = res.obs
        if res.done:
            break
    metrics = dict(scenario=scenario, seed=seed, ret=ret, wait_fleet_h=wf / 3600, wait_bg_h=wb / 3600, **res.info)
    return buf, metrics


def _noisy(obs, sigma, rng):
    """Multiplicative noise on the route channels (robustness test). sigma=0 -> unchanged."""
    if not sigma:
        return obs
    from dataclasses import replace
    noise = rng.lognormal(0.0, sigma, obs.route_eta.shape).astype(np.float32)
    return replace(obs, route_eta=obs.route_eta * noise)


def gae(rew, val, done, gamma, lam):
    adv = np.zeros(len(rew), np.float32); last = 0.0
    for t in reversed(range(len(rew))):
        nv = 0.0 if done[t] else val[t + 1]
        delta = rew[t] + gamma * nv - val[t]
        last = delta + gamma * lam * (0.0 if done[t] else last)
        adv[t] = last
    return adv, adv + np.asarray(val, np.float32)


def update(policy, opt, bufs, cfg: PPOConfig):
    """One PPO update on a list of episode buffers. Returns loss diagnostics."""
    cat = {k: sum((b[k] for b in bufs), []) for k in bufs[0]}
    advs, rets = [], []
    for b in bufs:
        r = [x * cfg.reward_scale for x in b["rew"]]
        a, rt = gae(r, b["val"], b["done"], cfg.gamma, cfg.gae_lambda)
        advs.append(a); rets.append(rt)
    adv = torch.as_tensor(np.concatenate(advs)); ret = torch.as_tensor(np.concatenate(rets))
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    old_lp = torch.as_tensor(cat["logp"], dtype=torch.float32)
    act = torch.as_tensor(np.stack(cat["act"]), dtype=torch.long)
    tensors = obs_to_tensors(cat["x"], cat["obs"])
    T = len(old_lp); stats = []
    for _ in range(cfg.epochs):
        for idx in torch.randperm(T).split(cfg.minibatch):
            logits, v = policy(*(t[idx] for t in tensors))
            dist = Categorical(logits=logits)
            lp = dist.log_prob(act[idx]).sum(-1)
            ratio = torch.exp(lp - old_lp[idx])
            pg = -torch.min(ratio * adv[idx], ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv[idx]).mean()
            vl = (v - ret[idx]).pow(2).mean()
            ent = dist.entropy().sum(-1).mean()
            loss = pg + cfg.value_coef * vl - cfg.entropy_coef * ent
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm); opt.step()
            stats.append((pg.item(), vl.item(), ent.item()))
    pg, vl, ent = np.mean(stats, 0)
    return dict(policy_loss=pg, value_loss=vl, entropy=ent)
