"""TraCI check on the Lower Manhattan net: inject a vehicle at time t, then change its destination while moving."""
import random, sys, sumolib, traci

NET = "data/sumo/lower_manhattan.net.xml"
net = sumolib.net.readNet(NET)
edges = [e for e in net.getEdges() if e.allows("passenger") and e.getLength() > 50]
rng = random.Random(0)

def reachable_pair():
    while True:
        a, b = rng.sample(edges, 2)
        path, _ = net.getShortestPath(a, b, vClass="passenger")
        if path and len(path) > 4:
            return a.getID(), b.getID()

traci.start(["sumo", "-n", NET, "--no-step-log", "--time-to-teleport", "-1"])
traci.route.add("r0", list(reachable_pair()))                 # endpoints only; SUMO routes on insertion
for _ in range(30): traci.simulationStep()                    # advance to t = 30 s
traci.vehicle.add("rh_driver_1", "r0", depart="now")          # inject at t
for _ in range(20): traci.simulationStep()                    # vehicle is now moving
v = "rh_driver_1"
old = traci.vehicle.getRoute(v)
print(f"t={traci.simulation.getTime():.0f} on {traci.vehicle.getRoadID(v)} speed={traci.vehicle.getSpeed(v):.1f} dest={old[-1]}")
cur = traci.vehicle.getRoadID(v)
new_dest = next(e.getID() for e in rng.sample(edges, len(edges))
                if e.getID() not in old and net.getShortestPath(net.getEdge(cur), e, vClass="passenger")[0])
traci.vehicle.changeTarget(v, new_dest)                       # reroutes from current position
print("new dest:", traci.vehicle.getRoute(v)[-1], "== requested:", traci.vehicle.getRoute(v)[-1] == new_dest)
while v in traci.vehicle.getIDList(): last = traci.vehicle.getRoadID(v); traci.simulationStep()
print(f"arrived at t={traci.simulation.getTime():.0f}, last edge {last} == new dest: {last == new_dest}")
traci.close()
