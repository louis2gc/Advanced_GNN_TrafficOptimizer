"""Reference controllers that act through the same contract (Observation -> actions).

These are sanity baselines for the fake env. On SUMO, the official Webster / max-pressure baselines come
from the shared TraCI loop; these can be used there too since they only read the Observation.
"""
import numpy as np
from rl.contract import GraphSpec, Observation


def fixed_cycle(obs: Observation, graph: GraphSpec, green_s: float = 30.0) -> np.ndarray:
    """Cycle through the real green phases, `green_s` seconds each."""
    act = np.zeros(graph.n_nodes, np.int64)
    for i in range(graph.n_nodes):
        phases = np.flatnonzero(graph.phase_mask[i])
        if obs.elapsed[i] >= green_s and len(phases) > 1:
            nxt = phases[(np.searchsorted(phases, obs.phase[i]) + 1) % len(phases)]
            if obs.action_mask[i, 1 + nxt]:
                act[i] = 1 + nxt
    return act


def max_pressure(obs: Observation, graph: GraphSpec) -> np.ndarray:
    """Pick the green phase whose served approaches have the largest queue x free downstream space.
    Keep the current phase if it is the best (or if switching is not allowed)."""
    q = obs.approach_feat[..., 0]
    free = np.clip(1.0 - obs.approach_feat[..., 2], 0.0, 1.0)
    pressure = np.einsum("npa,na->np", graph.phase_approaches.astype(np.float32), q * free)
    pressure[~graph.phase_mask] = -np.inf
    act = np.zeros(graph.n_nodes, np.int64)
    for i in range(graph.n_nodes):
        best = int(np.argmax(pressure[i]))
        if best != obs.phase[i] and obs.action_mask[i, 1 + best] and pressure[i, best] > pressure[i, obs.phase[i]]:
            act[i] = 1 + best
    return act


BASELINES = {"fixed": fixed_cycle, "maxpressure": max_pressure}
