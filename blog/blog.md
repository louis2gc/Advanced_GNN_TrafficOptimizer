# Can Uber Help Your Traffic Lights? Ride-Hailing-Aware Graph RL for Signal Control in Lower Manhattan

*By [Name 1], [Name 2] and [Name 3] as part of the Stanford CS224W course project.*

![The Lower Manhattan signal graph](figures/fig11_signal_graph.png)
*Figure 1. The graph our controller reasons over: 45 controlled signals (nodes) and 114 directed signal-to-signal links on the Lower Manhattan street network.*

Every traffic light in a city reacts to the past. A loop detector or camera sees the queue that has already formed, and the controller decides what to do about it. Yet some of the vehicles on the road are not a mystery at all: when you call an Uber, the platform knows which driver is coming, which route they will take, and roughly when they will reach each intersection. In Lower Manhattan, ride-hailing and taxis can make up a large share of the cars on the street.

That raises a simple question, and the one this project is about:

> **Does sharing near-term ride-hailing route information with a graph-based signal controller reduce delay, beyond what the controller can already achieve by coordinating on current traffic alone?**

We built a SUMO simulation of the Financial District from public NYC data, trained a graph neural network (GNN) controller with reinforcement learning, and ran a matched information ablation: the same model, the same training episodes, and only the inputs changed. The short answer is **yes, by about 30%, but with an important failure mode** that we describe at the end.

All code, data pipelines, trained checkpoints and per-episode results are in our GitHub repository: **[REPO LINK]**. It replaces the Colab for this project, because training needs a cluster and SUMO. Every figure in this post is regenerated from the committed results by `python blog/scripts/make_all.py`.

---

## 1. Why a graph?

A city's traffic lights form a network. A light that turns green sends a platoon of cars to the next light downstream. If the downstream street is full, that green is wasted: the cars cannot move, and they block the intersection. Good control is therefore about coordination. Each light needs to know what is coming from upstream and how much room is left downstream.

This maps naturally onto a graph:

- **Nodes** are the 45 signalized intersections we control (of 55 signals in the map).
- **Directed edges** connect a light to the next controlled light downstream: 114 edges, found by walking at most 4 road segments along the street network.
- **Edge features** are road length, number of lanes, and free-flow travel time.
- **Node features** describe each light's incoming approaches (up to 11 per light): queue length, recent arrivals, downstream occupancy, and the current phase and how long it has been green.


A GNN lets every light build a representation that combines its own state with its neighbors' states through **message passing**, the core idea of graph ML. After *k* rounds, a light's representation depends on everything within *k* hops. Because every light shares the same weights, one model controls a network of any size, and every intersection contributes training signal to the same parameters. This is the idea behind CoLight [1], which uses graph attention [2] for signal control and which we follow closely.

## 2. The data: building a Lower Manhattan from public sources

The course requires public data, and the whole simulation is built from it:

| Source | What we use it for |
|---|---|
| OpenStreetMap | roads, lanes, one-ways and signals for the Financial District (below Fulton St) |
| MTA tunnel crossings and Congestion Relief Zone entries (2026) | hourly inflow and outflow, parking build-up |
| NYC DOT automated traffic counts | hour-of-day demand profile and per-lane rates |
| **NYC TLC trip records [7]** (Yellow Taxi and High-Volume For-Hire, Jan–Jun 2026) | every ride-hailing and taxi request: time, pickup zone and drop-off zone |
| NYC DOT traffic speeds | held out for validation only |

The road network is simulated in **SUMO** [6], a microscopic traffic simulator, controlled step by step from Python through its TraCI API.

**Background traffic** (private cars, deliveries, through traffic) is generated from one calibrated median weekday. **Ride-hailing** comes from the real TLC records for each specific date. Each day's roughly 10,000 requests that touch the map are turned into simulated trips. Ride-hailing and taxi drivers are persistent vehicles: they stay online according to hourly shift targets, drive to a curb spot weighted by where pickups happen at that hour, wait, are dispatched to the nearest request, drive the passenger, and cruise again. The background is thinned so that **about 50% of the vehicles on the road are ride-hailing or taxis**, while the total load stays at our reference level.

We also generate **venue events** at runtime: 200–1,000 extra requests over 15–30 minutes near a venue, the way a ferry arrival or a game ending produces a burst of ride requests. Two venues (Whitehall ferry, Battery Park City) are used in training. A third, **Pier 11 / Wall St, is never seen in training** and is kept for the test.

**Splits are by date.** January–April 2026 provides 83 training weekdays, May provides 20 validation weekdays (for every hyperparameter and checkpoint choice), and June provides 21 test weekdays, used once for the final tables. Holidays are removed.

## 3. The model: edge-aware graph attention

The controller is an actor-critic network with four parts.

**(1) Approach encoder.** Each approach *a* of light *i* has a feature vector with six channels: `queue`, `arrivals_recent`, `downstream_occ`, plus three **route channels**, the number of vehicles expected to reach that approach in 0–30 s, 30–60 s and 60–120 s. A shared MLP encodes each approach, and approaches are pooled (mean, max, and the mean over the approaches that are currently green) together with the phase timing to form the initial node vector $h_i^{(0)}$.

**(2) Edge-aware attention, in both directions.** In each layer, light *i* attends over its in-neighbors *j*. The query comes from the receiving light, while the key and value come from the sender *and* the edge features $e_{ji}$ (length, lanes, travel time):

$$
\alpha_{ji} = \operatorname{softmax}_{j \in \mathcal{N}(i)}\!\left(\frac{(W_q h_i)^\top W_k [h_j \,\|\, e_{ji}]}{\sqrt{d_k}}\right), \qquad
m_i = \sum_{j \in \mathcal{N}(i)} \alpha_{ji}\, W_v [h_j \,\|\, e_{ji}]
$$

We use **two relations with separate weights**. "Forward" messages travel upstream → downstream and tell a light what traffic is heading its way. "Reverse" messages travel downstream → upstream and tell it how much storage is left where its traffic will go. Road direction is not the same as information direction, and a light needs both. Each layer is

$$
h_i^{(k+1)} = \mathrm{LayerNorm}\Big(h_i^{(k)} + \mathrm{ReLU}\big(W_s h_i^{(k)} + m_i^{\text{fwd}} + m_i^{\text{rev}}\big)\Big)
$$

with 2 layers, 2 heads, and hidden size 64.

**(3) Actor.** For each legal green phase, the actor scores the light's vector together with a summary of the approaches that phase serves. Action 0 means "keep the current green", and action *k* means "switch to phase *k*". The simulator enforces yellow, all-red and minimum green, and illegal actions are masked to −∞ *before* the softmax.

**(4) Centralized critic.** The mean of all node vectors gives a single value for the whole network.

### In PyG

We trained with a dense PyTorch implementation that processes a batch of episodes as `[B, N, d]` tensors. For this post, and for anyone who wants to reuse the layer, we also wrote it as a PyTorch Geometric `MessagePassing` module [9]. A unit test loads our trained checkpoint and checks that it produces **the same outputs** as the dense version:

```python
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax

class EdgeAttentionConv(MessagePassing):
    """Edge-aware multi-head attention for one relation (messages flow edge_index[0] -> edge_index[1])."""
    def __init__(self, d, de, heads=2):
        super().__init__(aggr="add", node_dim=0)   # sum the weighted messages arriving at each node
        self.heads, self.dk = heads, d // heads
        self.q = nn.Linear(d, d)                   # query from the receiving light
        self.k = nn.Linear(d + de, d)              # key from [sender, road features]
        self.v = nn.Linear(d + de, d)              # value from [sender, road features]

    def forward(self, x, edge_index, edge_attr):
        out = self.propagate(edge_index, x=x, edge_attr=edge_attr)   # [num_nodes, heads, dk]
        return out.reshape(-1, self.heads * self.dk)

    def message(self, x_i, x_j, edge_attr, index, ptr, size_i):
        # x_i: receiver features, x_j: sender features, one row per edge; index: receiver of each edge
        H, dk = self.heads, self.dk
        q = self.q(x_i).view(-1, H, dk)
        kv_in = torch.cat([x_j, edge_attr], dim=-1)
        k, v = self.k(kv_in).view(-1, H, dk), self.v(kv_in).view(-1, H, dk)
        alpha = softmax((q * k).sum(-1) / dk ** 0.5, index, ptr, size_i)   # softmax over each node's in-edges
        return alpha.unsqueeze(-1) * v
```

One layer uses two of these convolutions, one per direction, on a batch of B copies of the road graph:

```python
from torch_geometric.data import Batch, Data

# B snapshots of the same road graph -> one PyG graph with B*N nodes (copy b's edges shifted by b*N)
g = Batch.from_data_list([Data(edge_index=edge_index, edge_attr=edge_attr, num_nodes=N)] * B)
x = h.reshape(B * N, d)
m_fwd = conv_fwd(x, g.edge_index, g.edge_attr)          # upstream -> downstream: what is coming
m_rev = conv_rev(x, g.edge_index.flip(0), g.edge_attr)  # downstream -> upstream: how much room is left
h = norm(x + F.relu(self_lin(x) + m_fwd + m_rev)).view(B, N, d)

Readers who know PyG may ask why we don't use `TransformerConv` [8] with `edge_dim`. It computes the same attention (query from the receiver, scaled dot product, softmax over in-edges), but it adds **one shared** edge projection to both the key and the value. Our layer uses separate linears on `[h_j, e_ji]`, so the edge contribution to keys ($K_e e$) and to values ($V_e e$) can differ. The two layers coincide only when $K_e = V_e$. That is not the case for our trained weights, which our tests check: after tying $V_e = K_e$, `TransformerConv` reproduces our layer exactly. The code is in `rl/pyg_layers.py`, and the equivalence tests are in `tests/test_pyg_layers.py`.

### The ablation: same model, different eyes

The three variants have **identical architectures and input sizes**. Only the route channels differ:

```python
def apply_variant(obs, variant):
    """Model input [N, A_max, 6]: current traffic + the route channels the variant may see."""
    if variant == "traffic":         # current queues only: route channels zeroed
        eta = np.zeros(obs.route_eta.shape[:3], np.float32)
    elif variant == "fleet_routes":  # + upcoming arrivals of ride-hailing/taxi vehicles
        eta = obs.route_eta[..., 0]
    elif variant == "all_routes":    # + upcoming arrivals of every vehicle (an upper bound)
        eta = obs.route_eta.sum(-1)
    return np.concatenate([obs.approach_feat, eta], axis=-1)
```

The route channels are computed from each vehicle's *current* position and *assigned* route at free-flow speed, which is information a platform has at decision time. Future requests that haven't been made yet are never included.

A fourth variant, **`fleet_routes`, no graph**, keeps the `fleet_routes` inputs but replaces message passing with per-node MLPs of the same depth. It answers a separate question: given the same information, does coordination through the graph help?

## 4. Training: multi-agent PPO in SUMO

All 45 lights share one policy. We train with PPO [3], using the clipped objective, GAE advantages [11] and an entropy bonus. The joint log-probability of a decision is the sum of the per-light log-probabilities. The reward at every 5-second decision step is

$$
r_t = -\frac{W^{\text{fleet}}_t + \lambda \, W^{\text{bg}}_t}{N \cdot 5\text{ s}}
$$

where $W$ is the stopped vehicle-seconds accumulated during the step by ride-hailing vehicles and by background vehicles. Scheduled pickup, drop-off and parking stops are excluded, so the controller can't benefit from cars that are *supposed* to be stopped. λ weights background delay. λ = 1 treats every car equally, and λ > 1 protects private cars from being sacrificed for ride-hailing.

Each training episode is a **30-minute window anywhere in the day**, on a random training date, at a background level drawn from {0.8, 1.0, 1.2}, with a venue event in 25% of episodes. Episodes start from saved hourly simulation snapshots, which cuts reset time from 48 s to 7 s. Sixteen SUMO worker processes collect 16 episodes per PPO iteration on Stanford's Sherlock cluster, at 60–120 s per iteration.

### A matched comparison from the very first run

In our first training round, all four variants used identical settings (Adam, λ = 1, learning rate 3e-4, 300 iterations, seed 0), and because the episode sampler is seeded, **they trained on exactly the same sequence of episodes**. That makes the training curves directly comparable, episode by episode:

![Training curves, matched round](figures/fig01_training_curves.png)
*Figure 2. Total stopped vehicle-hours per training episode (smoothed). All four variants saw identical episodes. The `traffic` variant plateaus around 22 veh-h, while every route-aware variant reaches about 16.5.*

Over iterations 100–300, the paired gap to `traffic` is **−5.06 ± 0.27 veh-h** for `fleet_routes`, −5.90 ± 0.28 for `all_routes` and −5.09 ± 0.26 for `fleet_routes` without the graph. The route information makes a large difference before any tuning.

![PPO diagnostics](figures/fig02_ppo_losses.png)
*Figure 3. Policy loss, value loss and entropy for the final runs, with checkpoints every 25 iterations. The selected checkpoint (175) is highlighted.*

The losses tell the same story from the inside. Training is stable for every variant, but the `traffic` critic keeps a value loss about three times higher (7.3 vs 2.2–2.9 over iterations 151–175). Its policy entropy also *rises* again after iteration 100. Without route channels, current queues are a poor predictor of the delay that is about to arrive, so both the critic and the actor stay uncertain. Part of the value-loss gap comes from `traffic` having larger returns to predict, so it is only suggestive.

### Choosing hyperparameters on May, not June

We then tuned on `fleet_routes`, comparing the optimizer (Adam vs AdamW [10]) and λ ∈ {0.5, 1, 2}, and saving a checkpoint every 25 iterations. Every candidate was evaluated on the **same 160 May episodes**: 20 days × 4 windows (08:00, 12:30, 17:30, 22:00) × {no event, 600-request event}.

![Hyperparameter and checkpoint selection on May](figures/fig03_may_selection.png)
*Figure 4. May validation score of every checkpoint. AdamW at λ = 2, iteration 175, scored 17.1 veh-h against Webster's 24.7 and was selected.*

Comparing each configuration at its best checkpoint, AdamW beats Adam at λ = 1 by −1.74 ± 0.14 veh-h (paired), and λ = 2 beats λ = 1 by a smaller −0.44 ± 0.11. With one seed per configuration, the λ ranking is weak, and the optimizer effect is the clearer one. The other variants were then trained once with the chosen setting (AdamW, λ = 2, 175 iterations, seed 0) and evaluated on June exactly once.

## 5. Results on the held-out June test

We compare against two classical controllers. **Webster** [5] runs fixed cycle plans timed from the demand, which is what most cities run. **Max-pressure** [4] is a well-known adaptive rule that serves the phase with the largest upstream-minus-downstream queue difference. Each June condition has **84 paired episodes** (21 days × 4 windows): every controller faces exactly the same demand, events and random seed.

![June test results](figures/fig04_june_test.png)
*Figure 5. Change in total stopped time vs Webster on the June test (mean of paired per-episode changes ± standard error).*

| Policy | Normal day | Event, training venue | Event, **unseen** venue | Surge 6× |
|---|---|---|---|---|
| `fleet_routes` | **−30.8%** | **−32.0%** | −45.2% | +18.2% |
| `fleet_routes`, no graph | −30.7% | **−32.0%** | **−46.2%** | +31.1% |
| `all_routes` | −24.0% | −26.1% | −40.6% | +23.8% |
| `traffic` | −4.9% | −1.2% | −31.6% | **−11.4%** |
| Max-pressure | +17.7% | +27.1% | −10.0% | −3.8% |
| Webster (veh-h per episode) | 25.1 | 26.1 | 28.4 | 120.0 |

Paired standard errors are 1–4 percentage points. The absolute values for every cell are in `blog/figures/fig04b_june_table.png` in the repo. Four observations stand out.

**1. Ride-hailing routes are what helps.** On a normal June day, `fleet_routes` cuts total stopped time by about 31%, while the same model without route information gains only about 5%. Per episode, the route-aware controller beats Webster in **all 84 of 84** windows (median ratio 0.68):

![Per-episode scatter](figures/fig05_paired_scatter.png)
*Figure 6. Each dot is one June episode: `fleet_routes` vs Webster stopped time. Every point below the diagonal is a win.*

**2. Everybody gains, not just Uber.** You might worry that a ride-hailing-aware controller simply prioritizes ride-hailing vehicles at the expense of everyone else. It doesn't: ride-hailing stopped time falls from 16.9 to 11.3 veh-h (−33%), and **background traffic also falls**, from 8.2 to 6.4 veh-h (−23%). Knowing where a platoon is headed lets the controller time greens better for everyone at that intersection.

![Fleet vs background](figures/fig06_who_gains.png)
*Figure 7. Stopped time split into ride-hailing/taxi and background vehicles, normal June days.*

The gain also holds at every time of day: from −23% in the 08:00 window to −38% at 22:00. The queue-only `traffic` controller, by contrast, is **22% worse than Webster in the 17:30 evening peak**. That is exactly when route information about where the evening rush is heading matters most.

![Time of day](figures/fig07_time_of_day.png)
*Figure 8. Change vs Webster by window start time, normal June days.*

**3. It transfers to an unseen venue.** At Pier 11, which never appeared in training, `fleet_routes` cuts delay by 45%. The policy did not memorize two venues: it learned to read the route channels.

**4. Pickup waits are set by drivers, not lights.** Average pickup waits stay around 250 s on normal days and 600 s during events whatever the controller. Signals make trips smoother but can't create drivers.

![Pickup waits](figures/fig10_pickup_waits.png)
*Figure 9. Mean pickup wait by controller and condition.*

## 6. Does the graph help?

This is a graph ML course, so we have to ask: does message passing between lights matter?

Under normal conditions, **not measurably**. The paired difference between `fleet_routes` with and without the graph is 0.00 ± 0.12 veh-h. Once a light knows which vehicles are coming in the next two minutes, its own inputs carry most of what it needs, and the route channels already encode part of what neighbors would tell it.

The picture changes when the network is overloaded. Under the 6× surge, the no-graph model is **12.0 ± 1.4 veh-h worse** than the GNN (+31% vs +18% against Webster). When queues spill back from one intersection into the next, the downstream-to-upstream messages are exactly the information a light needs to avoid sending cars into a full street.

![Graph vs no graph](figures/fig08_graph_vs_nograph.png)
*Figure 10. Paired difference in stopped time, GNN minus no-graph, per condition.*

## 7. The failure mode: extreme surges

The route-aware models have a clear weakness. When we copy every ride request in the window six times, far outside anything seen in training, `fleet_routes` becomes **18% worse than Webster**: it leaves about 1,520 vehicles unfinished at the end of the window against 1,300 under Webster. Meanwhile `traffic` and max-pressure, which only react to queues, hold up (−11% and −4%).

In a separate, earlier experiment on morning windows (3 training seeds per variant, 22 paired June windows), a *moderate* surge, which doubles fleet requests for 15 minutes, did **not** break the route-aware policies. `fleet_routes` went from −27.8% vs Webster on normal mornings to −25.8% under the surge, and `all_routes` from −33.2% to −31.7%.

![Surge robustness](figures/fig09_surge_robustness.png)
*Figure 11. Change vs Webster under a moderate surge (2× for 15 min, morning experiment, 3 seeds) and an extreme surge (6×, main experiment).*

Together these give a clean statement: **route-aware policies handle moderate demand shifts but fail far outside their training distribution, where they over-trust route signals that no longer reflect what the network can absorb.** The obvious fix is to include surges in training, or to fall back to a queue-based controller when the route channels leave the training range.

## 8. Limitations

- **One training seed per variant** in the main experiment. Seed-to-seed variation in PPO can be large. The matched training curves (Figure 2) and the consistency between May and June make the main effect credible, but rankings between close variants (`fleet_routes` vs `all_routes`) are not reliable. Only `fleet_routes` had its λ and checkpoint chosen on May, which favors it in that comparison.
- **Simulation, not a city.** Background demand comes from one calibrated median weekday. Only ride-hailing varies by date, from real TLC records. Driver cruising behavior is modeled, not observed.
- **Route availability.** We assume the platform shares assigned and cruising routes with the city in real time, which is a policy question as much as a technical one.

## 9. Conclusion

With the same GNN, the same training episodes and the same tuning protocol, giving traffic lights a two-minute look-ahead on ride-hailing vehicles cut total stopped time by about 30% in a simulated Lower Manhattan with about 50% ride-hailing. A controller that sees only current queues gained about 5%. The gain is shared by ride-hailing and private cars, and it transfers to an unseen event venue. Message passing adds little in normal traffic but matters under overload. And the route-aware policies, robust to a moderate surge, break under an extreme one that queue-based controllers survive.

The broader lesson for graph ML: **the most valuable thing a graph model can get is sometimes not a better architecture but better node features.** Here, those features already exist in a ride-hailing company's dispatch system.

---

## References

[1] H. Wei, N. Xu, H. Zhang, G. Zheng, X. Zang, C. Chen, W. Zhang, Y. Zhu, K. Xu, Z. Li. *CoLight: Learning Network-level Cooperation for Traffic Signal Control.* CIKM 2019.
[2] P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò, Y. Bengio. *Graph Attention Networks.* ICLR 2018.
[3] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. *Proximal Policy Optimization Algorithms.* arXiv:1707.06347, 2017.
[4] P. Varaiya. *Max pressure control of a network of signalized intersections.* Transportation Research Part C, 2013.
[5] F. V. Webster. *Traffic Signal Settings.* Road Research Technical Paper No. 39, 1958.
[6] P. A. Lopez et al. *Microscopic Traffic Simulation using SUMO.* IEEE ITSC 2018.
[7] NYC Taxi & Limousine Commission. *TLC Trip Record Data*, 2026. https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
[8] Y. Shi, Z. Huang, S. Feng, H. Zhong, W. Wang, Y. Sun. *Masked Label Prediction: Unified Message Passing Model for Semi-Supervised Classification.* IJCAI 2021.
[9] M. Fey, J. E. Lenssen. *Fast Graph Representation Learning with PyTorch Geometric.* ICLR Workshop 2019.
[10] I. Loshchilov, F. Hutter. *Decoupled Weight Decay Regularization.* ICLR 2019.
[11] J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel. *High-Dimensional Continuous Control Using Generalized Advantage Estimation.* ICLR 2016.

*All figures were made by the authors. Map data © OpenStreetMap contributors.*
