"""Parallel episode collection: one SUMO environment per worker process (spawned, 1 torch thread each).

  pool = RolloutPool(workers=16, env_kwargs=dict(window_s=1800, ...), variant="fleet_routes",
                     policy_kwargs=dict(d=64, layers=2, use_graph=True))
  results = pool.run(policy.state_dict(), [(scenario, seed, lambda_bg), ...])   # [(buffer, metrics) | None]

A job whose episode fails (e.g. SUMO crash) is retried once with another seed; if that fails too it returns
None and the caller skips it, so one bad episode does not end a long training run.
"""
import multiprocessing as mp
import traceback

_env = _policy = _variant = None


def _init(env_kwargs, variant, policy_kwargs):
    global _env, _policy, _variant
    import torch
    torch.set_num_threads(1)
    from rl.envs import make_env
    from rl.model import SignalPolicy
    _env = make_env("sumo", variant, **env_kwargs)
    _policy = SignalPolicy(_env.graph, **policy_kwargs)
    _variant = variant
    import atexit
    atexit.register(_env.close)          # close this worker's SUMO when the pool shuts down


def _run(job):
    from rl.ppo import rollout
    state, scenario, seed, lambda_bg = job
    _policy.load_state_dict(state)
    for attempt, sd in enumerate((seed, seed + 7919)):
        try:
            return rollout(_env, _policy, _variant, scenario, sd, lambda_bg)
        except Exception:
            print(f"episode {scenario} seed {sd} failed (attempt {attempt + 1}):\n{traceback.format_exc()}",
                  flush=True)
            try:
                _env.close()
            except Exception:
                pass
    return None


class RolloutPool:
    def __init__(self, workers, env_kwargs, variant, policy_kwargs):
        self.pool = mp.get_context("spawn").Pool(workers, _init, (env_kwargs, variant, policy_kwargs))

    def run(self, state, jobs):
        state = {k: v.detach().cpu() for k, v in state.items()}
        return self.pool.map(_run, [(state, *job) for job in jobs], chunksize=1)

    def close(self):
        self.pool.close()
        self.pool.join()
