"""Adapter: Olivier's shared TraCI loop (sim.control.Episode + sim.rides.Fleet) -> rl.contract.SignalEnv.

The loop itself is unchanged; this only translates.
* Nodes: the signals Episode controls (cyclic static programs, `Signal.advance_to` non-empty), sorted ids.
* Approaches: the signal's incoming lanes, in `Signal.incoming` order (same as signals.json).
* Phases: the stable greens of the cycle (keys of `advance_to`), in program order.
* Actions: Episode only offers HOLD or ADVANCE to the next green of the cycle. In contract terms the only
  green that can be requested is the next one, so the mask unmasks just that phase and the adapter sends
  ADVANCE for it. During yellow / all-red only "keep" is legal, and `phase` is the green being entered.
* Edges: signal i -> signal j when an outgoing lane of i reaches an incoming lane of j within
  MAX_HOPS road edges without passing another controlled signal. Attributes: summed length, minimum
  lane count, free-flow time.
* Route channels: for each vehicle on the road, walk its remaining route at free-flow speed and count it at
  every controlled approach it reaches within 120 s (split over the lanes that serve its next edge).
  Fleet = `fleet.assigned_vehicle_ids()`; background = other moving, non-parked vehicles. Only computed
  when the variant can see them.
* Waiting: Episode's stopped vehicle-seconds per class; parking and service stops are already excluded.

Scenario ids for reset(): "background" (data/sumo/background_weekday.sumocfg at `scale`), or the path of a
fleet scenario prepared with `python -m sim.rides prepare/calibrate` (balanced.sumocfg at scale 1).
"""
from collections import deque
from pathlib import Path
import numpy as np
import sumolib
import traci
from traci import constants as tc

from rl.contract import GraphSpec, Observation, StepResult, HORIZON_BINS_S
from sim.control import CONFIG, Episode
from sim.signals import ADVANCE, GREEN, HOLD, Signal

ROOT = Path(__file__).resolve().parents[1]
NET = ROOT / "data/sumo/lower_manhattan.net.xml"
MAX_HOPS = 4
HORIZON_S = HORIZON_BINS_S[-1][1]


class SumoSignalEnv:
    def __init__(self, variant="traffic", start=23400, end=36000, scale=0.5, interval=5, min_green=7,
                 max_green=60, signal_ids=None, window_s=None, control_signals=True, demand_range=None,
                 demand_levels=None, snapshots=True, event_prob=0.0, event_venues=None, event_size=(200, 1000),
                 event_duration=(900, 1800), events=None):
        """window_s: if set, each reset() runs a window of that length starting at a seed-dependent
        quarter hour in [start, end - window_s] (short training episodes). control_signals=False runs
        Episode's Webster plans unchanged (only "keep" is legal).
        demand_range=(lo, hi): background demand as a fraction of full demand, drawn uniformly per
        reset() from the seed (e.g. (0.4, 0.6) instead of always 0.5). For fleet scenarios the drawn
        fraction is relative to the scenario's prepared scale and only scales the background routes;
        TLC fleet requests (inserted through TraCI) are unchanged. None = fixed scale.

        Cruise scenarios (python -m sim.rides.cruise prepare/snapshot; detected from requests.json):
        demand_levels: background levels to draw from per reset (default: 1.0 only); snapshots: start from the
        saved state at the last full hour before the window (warm-up <= 1 h instead of from midnight);
        event_prob: chance that a reset adds a venue event (sim.rides.venues) inside the window, at one of
        event_venues (default TRAIN_VENUES), with event_size requests over event_duration s (ranges);
        events: fixed list of dicts (venue, start_s, n, duration_s) instead of random events (evaluation)."""
        self.variant, self.start, self.end, self.scale = variant, start, end, scale
        self.demand_range = demand_range
        self.demand = scale
        self.window_s, self.control_signals = window_s, control_signals
        self.kw = dict(interval=interval, min_green=min_green, max_green=max_green)
        self.net = sumolib.net.readNet(str(NET))
        self.signals = self._read_signals(signal_ids)
        self.ids = sorted(self.signals)
        self.greens = [sorted(self.signals[k].advance_to) for k in self.ids]
        self._build_graph()
        self.episode = None
        self.fleet = None
        self.demand_levels, self.snapshots = demand_levels, snapshots
        self.event_prob, self.event_size, self.event_duration = event_prob, event_size, event_duration
        self.event_venues, self.events, self.event = event_venues, events, None
        self.surge = None          # (first_s, last_s, multiplier): copies of the requests in [first, last) (test)
        self._roads = None

    # ------------------------------------------------------------------ static structure
    @staticmethod
    def _read_signals(signal_ids):
        """Read signal programs at t=0 without warm-up (same Webster programs Episode uses)."""
        label = "rl_static"
        traci.start(["sumo", "-c", str(CONFIG), "--no-warnings", "--end", "1"], label=label, doSwitch=False)
        conn = traci.getConnection(label)
        try:
            sig = {k: Signal.from_sumo(conn, k) for k in conn.trafficlight.getIDList()}
        finally:
            conn.close()
        sig = {k: s for k, s in sig.items() if s.advance_to}
        if signal_ids is not None:
            sig = {k: sig[k] for k in signal_ids}
        return sig

    def _build_graph(self):
        n = len(self.ids)
        a_max = max(len(self.signals[k].incoming) for k in self.ids)
        p_max = max(len(g) for g in self.greens)
        lane_of = {}                               # incoming lane id -> (node, approach slot)
        self.edge_lanes = {}                       # road edge id -> [(node, slot, lane id)]
        for i, k in enumerate(self.ids):
            for a, lane in enumerate(self.signals[k].incoming):
                lane_of[lane] = (i, a)
                self.edge_lanes.setdefault(lane.rsplit("_", 1)[0], []).append((i, a, lane))
        amask = np.zeros((n, a_max), bool); pmask = np.zeros((n, p_max), bool)
        pa = np.zeros((n, p_max, a_max), bool)
        self.lane_next_edges = {}                  # (node, slot) -> set of edges its movements lead to
        self.lane_down = {}                        # (node, slot) -> outgoing lane indices
        for i, k in enumerate(self.ids):
            s = self.signals[k]
            amask[i, :len(s.incoming)] = True
            for p, g in enumerate(self.greens[i]):
                pmask[i, p] = True
                for link, up, _ in s.movements:
                    if s.states[g][link] in GREEN:
                        pa[i, p, up] = True
            for _, up, down in s.movements:
                self.lane_down.setdefault((i, up), set()).add(down)
                self.lane_next_edges.setdefault((i, up), set()).add(s.outgoing[down].rsplit("_", 1)[0])
        # signal-to-signal edges by walking downstream road edges
        edges, attr, approach_edge = {}, {}, -np.ones((n, a_max), np.int64)
        for i, k in enumerate(self.ids):
            for out_edge in {l.rsplit("_", 1)[0] for l in self.signals[k].outgoing}:
                frontier = deque([(self.net.getEdge(out_edge), 0.0, 99, 0.0, 0)])
                seen = set()
                while frontier:
                    e, length, lanes, tt, hops = frontier.popleft()
                    if e.getID() in seen:
                        continue
                    seen.add(e.getID())
                    length += e.getLength(); lanes = min(lanes, e.getLaneNumber()); tt += e.getLength() / e.getSpeed()
                    hits = [(j, a) for (j, a, _) in self.edge_lanes.get(e.getID(), []) if j != i]
                    if hits:
                        for j, a in hits:
                            key = (i, j)
                            if key not in edges or length < attr[key][0]:
                                edges[key] = True; attr[key] = (length, lanes, tt)
                            approach_edge[j, a] = -2 - i   # placeholder: upstream node, resolved below
                        continue
                    if hops + 1 < MAX_HOPS:
                        for nxt in e.getOutgoing():
                            if nxt.allows("passenger"):
                                frontier.append((nxt, length, lanes, tt, hops + 1))
        keys = sorted(edges)
        index = {key: e for e, key in enumerate(keys)}
        for j in range(n):
            for a in range(a_max):
                if approach_edge[j, a] <= -2:
                    approach_edge[j, a] = index[(-2 - approach_edge[j, a], j)]
        self.graph = GraphSpec(node_ids=list(self.ids),
                               edge_index=np.array(keys, np.int64).reshape(-1, 2).T.copy(),
                               edge_attr=np.array([attr[k] for k in keys], np.float32).reshape(-1, 3),
                               approach_mask=amask, approach_edge=approach_edge, phase_approaches=pa, phase_mask=pmask)
        self.edge_tt = {e.getID(): e.getLength() / e.getSpeed() for e in self.net.getEdges()}
        self.edge_len = {e.getID(): e.getLength() for e in self.net.getEdges()}

    # ------------------------------------------------------------------ contract
    def reset(self, scenario_id="background", seed=1):
        self.close()
        if scenario_id == "background":
            config, scale, self.fleet = CONFIG, self.scale, None
            base = self.scale
        else:
            from sim.rides.demand import load_manifest
            from sim.rides.fleet import Fleet
            scen = Path(scenario_id)
            config, scale = scen / "balanced.sumocfg", 1
            manifest = load_manifest(scen / "requests.json")
            if manifest[0].get("fleet_model") == "cruise":
                return self._reset_cruise(scen, manifest, seed)
            base = float(manifest[0]["scale"])
            if manifest[0]["end"] < self.end:
                raise ValueError(f"{scen} was prepared to {manifest[0]['end']} s but episodes run to {self.end} s; "
                                 "prepare it with a later --end")
            self.fleet = Fleet.open(scen, manifest)
        self.demand = base
        if self.demand_range:
            # separate stream from the window choice so windows stay identical with and without scaling
            self.demand = float(np.random.default_rng([seed, 7]).uniform(*self.demand_range))
            scale = scale * self.demand / base
        start, end = self.start, self.end
        if self.window_s:
            start = int(np.random.default_rng(seed).choice(np.arange(self.start, self.end - self.window_s + 1, 900)))
            end = start + self.window_s
        self.episode = Episode(config, start=start, end=end, scale=scale, seed=seed, signal_ids=self.ids,
                               control_signals=self.control_signals, **self.kw)
        if self.fleet is not None:
            self.fleet.bind(self.episode)
        for attempt in range(3):              # a SUMO start that never opens its port should not end training
            try:
                obs = self.episode.reset()
                break
            except traci.FatalTraCIError as e:
                if attempt == 2:
                    raise
                print(f"SUMO start failed ({e}); retrying reset", flush=True)
        if self.control_signals and sorted(self.episode.controlled) != self.ids:
            raise RuntimeError("Episode controls a different set of signals than the graph")
        return self._convert(obs)

    def _shared_roads(self):
        if self._roads is None:                     # one road model for all scenarios (same network)
            from sim.demand.common import load_zones
            from sim.rides.demand import Roads
            self._roads = Roads(self.net)
            self._roads.curb_positions(load_zones())
        return self._roads

    def _window(self, seed):
        start, end = self.start, self.end
        if self.window_s:
            start = int(np.random.default_rng(seed).choice(np.arange(self.start, self.end - self.window_s + 1, 900)))
            end = start + self.window_s
        return start, end

    def _reset_cruise(self, scen, manifest, seed):
        import pickle
        from sim.rides.cruise import CruiseFleet
        from sim.rides.venues import TRAIN_VENUES, event_requests
        if manifest[0]["end"] < self.end:
            raise ValueError(f"{scen} was prepared to {manifest[0]['end']} s but episodes run to {self.end} s")
        levels = self.demand_levels or [1.0]
        self.demand = float(np.random.default_rng([seed, 7]).choice(levels))
        start, end = self._window(seed)
        fleet = CruiseFleet.open(scen, manifest, roads=self._shared_roads())
        fleet.rng_seed = seed
        # venue event: fixed (evaluation) or random (training)
        self.event = None
        specs = list(self.events or [])
        rng = np.random.default_rng([seed, 11])
        if not specs and self.event_prob and rng.random() < self.event_prob:
            venues = self.event_venues or TRAIN_VENUES
            duration = int(rng.integers(*self.event_duration))
            specs = [dict(venue=str(rng.choice(venues)), n=int(rng.integers(*self.event_size)), duration_s=duration,
                          start_s=int(start + rng.integers(0, max(1, (end - start) // 2))))]
        for k, e in enumerate(specs):
            reqs = event_requests(fleet.roads, list(fleet.requests.values()), e["venue"], e["start_s"], e["n"],
                                  e["duration_s"], np.random.default_rng([seed, 13, k]), prefix=f"event{k}")
            fleet.add_requests(reqs)
            self.event = dict(e, requests=len(reqs))
        if self.surge:                 # like sim.rides.demand --surge, but at runtime: same trips, jittered times
            import dataclasses
            first, last, mult = self.surge
            srng = np.random.default_rng([seed, 17])
            base = [r for r in fleet.requests.values() if first <= r.time_s < last and not r.surge]
            extra = []
            for r in base:
                for _ in range(int(mult - 1) + (srng.random() < (mult - 1) % 1)):
                    t = int(np.clip(r.time_s + srng.integers(-30, 31), first, last - 1))
                    extra.append(dataclasses.replace(r, id=f"surge_{len(extra):05d}", time_s=t, surge=True))
            fleet.add_requests(extra)
        load_state = None
        hour = start // 3600 * 3600
        states = scen / "states" / f"{self.demand:g}"
        if self.snapshots and hour > 0 and (states / f"sumo_{hour}.xml.gz").exists():
            load_state = (states / f"sumo_{hour}.xml.gz", hour)
            with open(states / f"fleet_{hour}.pkl", "rb") as f:
                fleet.restore = pickle.load(f)
        self.fleet = fleet
        self.episode = Episode(scen / "cruise.sumocfg", start=start, end=end, scale=self.demand, seed=seed,
                               signal_ids=self.ids, control_signals=self.control_signals, load_state=load_state,
                               **self.kw)
        fleet.bind(self.episode)
        for attempt in range(3):
            try:
                obs = self.episode.reset()
                break
            except traci.FatalTraCIError as e:
                if attempt == 2:
                    raise
                print(f"SUMO start failed ({e}); retrying reset", flush=True)
        if self.control_signals and sorted(self.episode.controlled) != self.ids:
            raise RuntimeError("Episode controls a different set of signals than the graph")
        return self._convert(obs)

    def step(self, actions):
        actions = np.asarray(actions, np.int64)
        cmd = {}
        for i, k in enumerate(self.ids):
            if actions[i] > 0:
                if not self._mask[i, actions[i]]:
                    raise ValueError(f"illegal action {actions[i]} for signal {k}")
                cmd[k] = ADVANCE
            else:
                cmd[k] = HOLD
        res = self.episode.step(cmd)
        w = res.waiting_vehicle_s
        wait_bg = float(w.get("background", 0)); wait_fleet = float(sum(v for c, v in w.items() if c != "background"))
        info = {}
        if res.done:
            info = self.episode.summary()
            info["teleports"] = sum(info["teleports"].values())
            info["unfinished"] = sum(info["active_at_end"].values()) + info["pending_insertion_at_end"]
            info["throughput"] = sum(info["arrived"].values())
            info["demand"] = self.demand
            if type(self.fleet).__name__ == "CruiseFleet":
                fs = self.fleet.summary(self.episode.start, self.episode.end)
                waits = [v["pickup_wait_mean_s"] for v in fs.values() if v["pickup_wait_mean_s"] is not None]
                info["pickup_wait_s"] = float(np.mean(waits)) if waits else float("nan")
                info["event"] = 1.0 if self.event else 0.0
        return StepResult(self._convert(res.observation), wait_fleet, wait_bg, res.done, info)

    def sim_max_pressure(self, obs=None):
        """Olivier's max-pressure (sim.signals.max_pressure) expressed as contract actions."""
        from sim.signals import max_pressure
        act = np.zeros(len(self.ids), np.int64)
        for i, k in enumerate(self.ids):
            if max_pressure(self.signals[k], self.episode.observation.signals[k]) == ADVANCE:
                act[i] = int(np.flatnonzero(self._mask[i, 1:])[0]) + 1
        return act

    def close(self):
        if self.episode is not None:
            self.episode.close(); self.episode = None

    # ------------------------------------------------------------------ translation
    def _convert(self, obs):
        g = self.graph; n, a_max = g.n_nodes, g.a_max
        feat = np.zeros((n, a_max, 3), np.float32)
        phase = np.zeros(n, np.int64); elapsed = np.zeros(n, np.float32); trans = np.zeros(n, bool)
        mask = np.zeros((n, g.p_max + 1), bool); mask[:, 0] = True
        for i, k in enumerate(self.ids):
            o, s, greens = obs.signals[k], self.signals[k], self.greens[i]
            na = len(s.incoming)
            feat[i, :na, 0] = o.incoming_queue
            feat[i, :na, 1] = o.incoming_arrivals
            for a in range(na):
                downs = self.lane_down.get((i, a), ())
                feat[i, a, 2] = np.mean([o.outgoing_occupancy[d] for d in downs]) if downs else 0.0
            if o.phase in greens:
                phase[i] = greens.index(o.phase)
            else:                                   # clearance: report the green being entered
                trans[i] = True
                nxt = next(((o.phase + d) % len(s.states) for d in range(1, len(s.states))
                            if (o.phase + d) % len(s.states) in greens))
                phase[i] = greens.index(nxt)
            elapsed[i] = o.phase_elapsed_s
            if o.action_mask[ADVANCE]:
                nxt_green = greens[(greens.index(o.phase) + 1) % len(greens)]
                mask[i, 1 + greens.index(nxt_green)] = True
        self._mask = mask
        return Observation(approach_feat=feat, route_eta=self._route_eta(), phase=phase, elapsed=elapsed,
                           in_transition=trans, action_mask=mask, time_s=float(obs.time_s))

    def _route_eta(self):
        g = self.graph
        eta = np.zeros((g.n_nodes, g.a_max, len(HORIZON_BINS_S), 2), np.float32)
        if self.variant == "traffic":
            return eta
        conn = self.episode.connection
        fleet = set(self.fleet.assigned_vehicle_ids()) if self.fleet is not None else set()
        vehicles = [(v, 0) for v in fleet]
        if self.variant == "all_routes":
            for v, data in self.episode.active.items():
                if v not in fleet and not data[tc.VAR_STOPSTATE] & 1 and self.episode.classes.get(v) == "background":
                    vehicles.append((v, 1))
        for v, src in vehicles:
            try:
                route = conn.vehicle.getRoute(v); ri = conn.vehicle.getRouteIndex(v)
                road = conn.vehicle.getRoadID(v); pos = conn.vehicle.getLanePosition(v)
            except traci.TraCIException:
                continue
            if ri < 0 or road != route[ri]:
                continue                            # inside a junction: skip until back on an edge
            t = (self.edge_len[road] - pos) / max(self.edge_len[road] / self.edge_tt[road], 0.1)
            for e_i in range(ri, len(route)):
                e = route[e_i]
                if e_i > ri:
                    t += self.edge_tt.get(e, 0.0)
                if t >= HORIZON_S:
                    break
                hits = self.edge_lanes.get(e)
                if not hits:
                    continue
                nxt = route[e_i + 1] if e_i + 1 < len(route) else None
                lanes = [(i, a) for (i, a, _) in hits if nxt is None or nxt in self.lane_next_edges.get((i, a), ())]
                lanes = lanes or [(i, a) for (i, a, _) in hits]
                b = next(b for b, (lo, hi) in enumerate(HORIZON_BINS_S) if lo <= t < hi)
                for i, a in lanes:
                    eta[i, a, b, src] += 1.0 / len(lanes)
        return eta
