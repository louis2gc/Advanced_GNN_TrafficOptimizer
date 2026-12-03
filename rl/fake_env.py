"""Small synthetic traffic-signal environment implementing rl.contract.SignalEnv.

Purpose: develop and test the GNN + PPO before the SUMO/TraCI loop exists. It is a point-queue model,
not a traffic simulator; only its interface matters.

Network: 2 x 3 grid of signalised intersections, two-way roads between neighbours, plus boundary entries
on a few sides, so intersections have 2, 3 or 4 approaches and 2 or 3 green phases.
Dynamics (1 s steps, one decision every 5 s):
* Boundary vehicles arrive as a Poisson process (rate depends on scenario and time); half are fleet.
* A green approach discharges 1 vehicle / 2 s if the receiving approach has storage left (spillback).
* A discharged vehicle goes straight with prob. 0.75, otherwise turns; it travels the edge (~12 s) and
  joins the next intersection's queue, or leaves the network.
* Changing phase: request when elapsed green >= MIN_GREEN, then YELLOW + ALL_RED seconds with no green.
Route channels: vehicles on the edge feeding an approach are visible with their arrival time (fleet and
background separately); fleet vehicles entering at the boundary are announced 120 s ahead (their
platform knows the assigned route). Background vehicles not yet in the network are never visible.
"""
import math
from collections import deque
import numpy as np
from rl.contract import GraphSpec, Observation, StepResult, HORIZON_BINS_S, DECISION_INTERVAL_S

DIRS = ("N", "E", "S", "W")
DELTA = {"N": (-1, 0), "E": (0, 1), "S": (1, 0), "W": (0, -1)}
OPP = {"N": "S", "S": "N", "E": "W", "W": "E"}
ROWS, COLS = 2, 3
BOUNDARY = {(0, 0): ["W"], (1, 0): ["W"], (0, 2): ["E"], (0, 1): ["N"]}
PHASES = (("N", "S"), ("E", "W"), ("N",))     # third phase (protected N) only where all 4 approaches exist
SAT_HEADWAY_S, STORAGE, MIN_GREEN, YELLOW, ALL_RED = 2.0, 20, 10, 4, 2
FLEET_SHARE, ANNOUNCE_S, EPISODE_S = 0.5, 120, 1800
SCENARIO_RATE = {"low": 0.07, "mid": 0.12, "high": 0.17}   # veh/s per boundary entry at the peak


class FakeSignalEnv:
    def __init__(self, episode_s=EPISODE_S):
        self.episode_s = episode_s
        self.nodes = [(r, c) for r in range(ROWS) for c in range(COLS)]
        idx = {n: i for i, n in enumerate(self.nodes)}
        # approach slots: slot = direction the vehicles come from
        self.slots = []
        for (r, c) in self.nodes:
            s = [d for d in DIRS if (r + DELTA[d][0], c + DELTA[d][1]) in idx or d in BOUNDARY.get((r, c), [])]
            self.slots.append(s)
        a_max = max(len(s) for s in self.slots)
        n = len(self.nodes)
        rng = np.random.default_rng(0)
        edges, attr = [], []
        approach_edge = -np.ones((n, a_max), np.int64)
        self.edge_tt = []
        for i, (r, c) in enumerate(self.nodes):
            for d in DIRS:
                nb = (r + DELTA[d][0], c + DELTA[d][1])
                if nb in idx:          # edge i -> nb; at nb the vehicle comes from direction OPP[d]
                    j = idx[nb]
                    length = float(rng.uniform(120, 180)); lanes = int(rng.integers(1, 3)); tt = length / 12.5
                    approach_edge[j, self.slots[j].index(OPP[d])] = len(edges)
                    edges.append((i, j)); attr.append((length, lanes, tt)); self.edge_tt.append(tt)
        self.phases = []
        for s in self.slots:
            ph = [p for p in PHASES if any(d in s for d in p)]
            if len(s) < 4:
                ph = [p for p in ph if p != ("N",)]
            self.phases.append(ph)
        p_max = max(len(p) for p in self.phases)
        amask = np.zeros((n, a_max), bool); pmask = np.zeros((n, p_max), bool)
        pa = np.zeros((n, p_max, a_max), bool)
        for i in range(n):
            amask[i, :len(self.slots[i])] = True
            for k, p in enumerate(self.phases[i]):
                pmask[i, k] = True
                for d in p:
                    if d in self.slots[i]:
                        pa[i, k, self.slots[i].index(d)] = True
        self.graph = GraphSpec(node_ids=[f"fake_{r}_{c}" for r, c in self.nodes],
                               edge_index=np.array(edges, np.int64).T.copy(), edge_attr=np.array(attr, np.float32),
                               approach_mask=amask, approach_edge=approach_edge, phase_approaches=pa, phase_mask=pmask)
        self.idx = idx

    # ---------------------------------------------------------------- helpers
    def _target(self, i, a):
        """Where a vehicle discharged from approach a of node i goes: (node j, slot b) or None (leaves)."""
        d_from = self.slots[i][a]
        straight = OPP[d_from]
        options = [d for d in DIRS if d != d_from]
        d_to = straight if self.rng.random() < 0.75 else self.rng.choice([d for d in options if d != straight])
        r, c = self.nodes[i]
        nb = (r + DELTA[d_to][0], c + DELTA[d_to][1])
        if nb not in self.idx:
            return None
        j = self.idx[nb]
        return j, self.slots[j].index(OPP[d_to])

    def _occupancy(self, j, b):
        return len(self.queue[j][b]) + len(self.transit[j][b])

    def _rate(self, t):
        return self.peak_rate * (0.6 + 0.4 * math.sin(math.pi * t / self.episode_s))

    # ---------------------------------------------------------------- contract
    def reset(self, scenario_id="mid", seed=0):
        self.rng = np.random.default_rng(seed)
        self.peak_rate = SCENARIO_RATE[scenario_id]
        n, a = self.graph.n_nodes, self.graph.a_max
        self.t = 0
        self.queue = [[deque() for _ in range(a)] for _ in range(n)]      # fleet flags, FIFO
        self.transit = [[[] for _ in range(a)] for _ in range(n)]         # (arrival_time, is_fleet)
        self.next_turn = [[deque() for _ in range(a)] for _ in range(n)]  # pre-drawn targets for queued vehicles
        self.credit = np.zeros((n, a))
        self.phase = np.zeros(n, np.int64); self.elapsed = np.zeros(n, np.float32)
        self.trans_left = np.zeros(n, np.int64); self.target = np.zeros(n, np.int64)
        self.arrived_recent = np.zeros((n, a), np.float32)
        self.served = 0; self.exited = 0
        # boundary schedule for the whole episode: (time, node, slot, is_fleet)
        self.schedule = []
        for (r, c), ds in BOUNDARY.items():
            i = self.idx[(r, c)]
            for d in ds:
                tt = 0.0
                while True:
                    tt += self.rng.exponential(1.0 / self._rate(tt))
                    if tt >= self.episode_s:
                        break
                    self.schedule.append((tt, i, self.slots[i].index(d), self.rng.random() < FLEET_SHARE))
        self.schedule.sort()
        self.sched_ptr = 0
        return self._obs()

    def step(self, actions):
        actions = np.asarray(actions, np.int64)
        mask = self._action_mask()
        if not mask[np.arange(len(actions)), actions].all():
            raise ValueError("illegal action")
        for i, act in enumerate(actions):
            if act > 0:
                self.target[i] = act - 1; self.trans_left[i] = YELLOW + ALL_RED
        wait_f = wait_b = 0.0
        self.arrived_recent[:] = 0
        for _ in range(DECISION_INTERVAL_S):
            wf, wb = self._tick(); wait_f += wf; wait_b += wb
        done = self.t >= self.episode_s
        info = dict(throughput=self.exited, served=self.served,
                    unfinished=sum(len(q) for qs in self.queue for q in qs) + sum(len(x) for xs in self.transit for x in xs),
                    teleports=0)
        return StepResult(self._obs(), wait_f, wait_b, done, info)

    def _tick(self):
        t = self.t
        # boundary arrivals
        while self.sched_ptr < len(self.schedule) and self.schedule[self.sched_ptr][0] < t + 1:
            _, i, a, fl = self.schedule[self.sched_ptr]; self.sched_ptr += 1
            self._join(i, a, fl)
        # transit arrivals
        for i in range(self.graph.n_nodes):
            for a in range(self.graph.a_max):
                tr = self.transit[i][a]
                if tr and tr[0][0] < t + 1:
                    keep = []
                    for (ta, fl) in tr:
                        if ta < t + 1: self._join(i, a, fl)
                        else: keep.append((ta, fl))
                    self.transit[i][a] = keep
        # signals + discharge
        for i in range(self.graph.n_nodes):
            if self.trans_left[i] > 0:
                self.trans_left[i] -= 1
                if self.trans_left[i] == 0:
                    self.phase[i] = self.target[i]; self.elapsed[i] = 0
                continue
            self.elapsed[i] += 1
            for a in np.flatnonzero(self.graph.phase_approaches[i, self.phase[i]]):
                q = self.queue[i][a]
                if not q:
                    self.credit[i, a] = 0; continue
                self.credit[i, a] = min(self.credit[i, a] + 1.0 / SAT_HEADWAY_S, 1.0)
                if self.credit[i, a] < 1.0:
                    continue
                tgt = self.next_turn[i][a][0]
                if tgt is not None and self._occupancy(*tgt) >= STORAGE:
                    continue  # spillback: receiving road full
                self.credit[i, a] -= 1.0
                fl = q.popleft(); self.next_turn[i][a].popleft(); self.served += 1
                if tgt is None:
                    self.exited += 1
                else:
                    j, b = tgt
                    e = self.graph.approach_edge[j, b]
                    self.transit[j][b].append((t + 1 + self.edge_tt[e], fl))
        # waiting accrues for every queued vehicle
        wf = sum(sum(q) for qs in self.queue for q in qs)
        wb = sum(len(q) for qs in self.queue for q in qs) - wf
        self.t += 1
        return float(wf), float(wb)

    def _join(self, i, a, fl):
        self.queue[i][a].append(fl); self.next_turn[i][a].append(self._target(i, a))
        self.arrived_recent[i, a] += 1

    def _action_mask(self):
        g = self.graph
        m = np.zeros((g.n_nodes, g.p_max + 1), bool); m[:, 0] = True
        for i in range(g.n_nodes):
            if self.trans_left[i] == 0 and self.elapsed[i] >= MIN_GREEN:
                m[i, 1:] = g.phase_mask[i]; m[i, 1 + self.phase[i]] = False
        return m

    def _obs(self):
        g = self.graph; n, a = g.n_nodes, g.a_max
        feat = np.zeros((n, a, 3), np.float32); eta = np.zeros((n, a, len(HORIZON_BINS_S), 2), np.float32)
        for i in range(n):
            for s in range(len(self.slots[i])):
                feat[i, s, 0] = len(self.queue[i][s])
                feat[i, s, 1] = self.arrived_recent[i, s]
                # downstream occupancy of the roads this approach mostly feeds (straight movement)
                d_to = OPP[self.slots[i][s]]; r, c = self.nodes[i]
                nb = (r + DELTA[d_to][0], c + DELTA[d_to][1])
                if nb in self.idx:
                    j = self.idx[nb]; feat[i, s, 2] = self._occupancy(j, self.slots[j].index(self.slots[i][s])) / STORAGE
                for (ta, fl) in self.transit[i][s]:
                    self._bin(eta, i, s, ta - self.t, 0 if fl else 1)
        k = self.sched_ptr                       # announced fleet boundary arrivals
        while k < len(self.schedule) and self.schedule[k][0] < self.t + ANNOUNCE_S:
            ta, i, s, fl = self.schedule[k]; k += 1
            if fl:
                self._bin(eta, i, s, ta - self.t, 0)
        return Observation(approach_feat=feat, route_eta=eta, phase=np.where(self.trans_left > 0, self.target, self.phase),
                           elapsed=self.elapsed.copy(), in_transition=self.trans_left > 0,
                           action_mask=self._action_mask(), time_s=float(self.t))

    @staticmethod
    def _bin(eta, i, s, dt, src):
        for b, (lo, hi) in enumerate(HORIZON_BINS_S):
            if lo <= dt < hi:
                eta[i, s, b, src] += 1; return
