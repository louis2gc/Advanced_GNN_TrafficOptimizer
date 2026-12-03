"""Interface between the traffic-signal environment (SUMO loop or fake env) and the GNN controller.

Both `rl/fake_env.py` and the SUMO/TraCI loop implement `SignalEnv`. The model and PPO only see what is
defined here, so swapping the fake env for SUMO should need no model change.

Conventions (to agree on together):
* Nodes  = controlled SUMO traffic-light ids, in a fixed order (sorted ids). N nodes.
* Edges  = directed road connections between controlled lights, upstream -> downstream.
           edge_index[0] = upstream node, edge_index[1] = downstream node.
* Approaches = incoming road edges of a light, ordered as in SUMO's controlled links
           (traci.trafficlight.getControlledLinks), padded to A_max with `approach_mask`.
* Phases = green phases of the light's program, padded to P_max. `phase_approaches[i, k, a]` says
           whether green phase k of light i serves approach a.
* Actions: one int per light. 0 = keep the current green / wait. k >= 1 = request green phase k-1.
           The env runs the transition (yellow, all-red) itself and enforces minimum green; during a
           transition only action 0 is legal. `action_mask[i]` has P_max + 1 entries.
* Features are raw units (vehicles, fraction, seconds); the model rescales with FEATURE_SCALE.
* Route channels (`route_eta`): vehicles expected to reach the approach within each horizon bin,
           estimated from their current position and assigned route. Source 0 = ride-hailing fleet,
           source 1 = background vehicles already in the network. Future TLC requests and vehicles not
           yet inserted are never included. `apply_variant` decides what the policy may see.
"""
from dataclasses import dataclass, field
from typing import Protocol
import numpy as np

# approach feature channels seen by the model (after apply_variant)
CHANNELS = ("queue", "arrivals_recent", "downstream_occ", "eta_0_30", "eta_30_60", "eta_60_120")
HORIZON_BINS_S = ((0, 30), (30, 60), (60, 120))
FEATURE_SCALE = np.array([20.0, 5.0, 1.0, 10.0, 10.0, 10.0], dtype=np.float32)
EDGE_FEATURES = ("length_m", "lanes", "free_flow_time_s")
EDGE_SCALE = np.array([200.0, 3.0, 20.0], dtype=np.float32)
VARIANTS = ("traffic", "fleet_routes", "all_routes")
DECISION_INTERVAL_S = 5


@dataclass
class GraphSpec:
    node_ids: list                  # [N] SUMO traffic-light ids, fixed order
    edge_index: np.ndarray          # [2, E] int64, upstream -> downstream
    edge_attr: np.ndarray           # [E, len(EDGE_FEATURES)] float32, raw units
    approach_mask: np.ndarray       # [N, A_max] bool, real approach slots
    approach_edge: np.ndarray       # [N, A_max] int64, graph edge feeding the approach, -1 = map boundary / padding
    phase_approaches: np.ndarray    # [N, P_max, A_max] bool, approaches served by each green phase
    phase_mask: np.ndarray          # [N, P_max] bool, real phase slots

    @property
    def n_nodes(self): return len(self.node_ids)

    @property
    def a_max(self): return self.approach_mask.shape[1]

    @property
    def p_max(self): return self.phase_mask.shape[1]


@dataclass
class Observation:
    approach_feat: np.ndarray       # [N, A_max, 3] float32: queue, arrivals_recent, downstream_occ
    route_eta: np.ndarray           # [N, A_max, 3 bins, 2 sources] float32: fleet, background
    phase: np.ndarray               # [N] int64, current green phase (target phase during a transition)
    elapsed: np.ndarray             # [N] float32, seconds since the current green started
    in_transition: np.ndarray       # [N] bool
    action_mask: np.ndarray         # [N, P_max + 1] bool
    time_s: float = 0.0


@dataclass
class StepResult:
    obs: Observation
    wait_fleet: float               # vehicle-seconds of road waiting by fleet vehicles during the interval
    wait_bg: float                  # same for background vehicles (service / parking stops excluded)
    done: bool
    info: dict = field(default_factory=dict)  # diagnostics: throughput, teleports, unfinished, ...


class SignalEnv(Protocol):
    graph: GraphSpec
    def reset(self, scenario_id: str, seed: int) -> Observation: ...
    def step(self, actions: np.ndarray) -> StepResult: ...


def apply_variant(obs: Observation, variant: str) -> np.ndarray:
    """Model input [N, A_max, len(CHANNELS)]: current traffic + the route channels the variant allows."""
    if variant == "traffic":
        eta = np.zeros(obs.route_eta.shape[:3], np.float32)
    elif variant == "fleet_routes":
        eta = obs.route_eta[..., 0]
    elif variant == "all_routes":
        eta = obs.route_eta.sum(-1)
    else:
        raise ValueError(f"unknown variant {variant!r}, expected one of {VARIANTS}")
    return np.concatenate([obs.approach_feat, eta], axis=-1).astype(np.float32)


def reward(res: StepResult, lambda_bg: float, n_nodes: int) -> float:
    """Common reward: minus road waiting accumulated in the interval, background weighted by lambda_bg.
    Divided by (nodes x interval) so the scale does not depend on network size."""
    return -(res.wait_fleet + lambda_bg * res.wait_bg) / (n_nodes * DECISION_INTERVAL_S)
