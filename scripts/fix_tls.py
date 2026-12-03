"""Post-process netconvert's default signal programs: give merging streams the same green.

netconvert's default ("opposites") programs treat every pair of conflicting links as needing different
green phases. That is right for streams that CROSS, but wrong for streams that only MERGE into the same
road (e.g. the FDR underpass exit and the West St surface lanes, both northbound, meeting at the Morris St
crosswalk signal). Splitting those cuts each stream's green to a third of the cycle.

Only merges involving a highway-class approach (motorway, motorway_link, trunk, trunk_link) are
treated this way: ordinary street corners keep separate phases (in reality they protect pedestrians).

Phases whose green links do not conflict at all are combined too (again only at junctions with a
highway-class approach, so ordinary corners keep their pedestrian-style phases) (netconvert sometimes gives two
non-conflicting roads separate phases, e.g. the underpass and surface lanes of West St at Morris St).

Rule: two main green phases A and B are combined when every conflict between a link green in A and a link
green in B is a merge (both links lead to the same outgoing edge). In the combined phase the links that were
green in B but merge with A become 'g' (green, but yield at the merge). Phases are rebuilt as
green (sum of the two durations) + yellow, so the cycle length is unchanged.

Usage: python scripts/fix_tls.py NET.net.xml [--dry-run]
"""
import sys, xml.etree.ElementTree as ET

path = sys.argv[1]; dry = "--dry-run" in sys.argv
tree = ET.parse(path); root = tree.getroot()

# foes per (junction, internal link index), and connection info per (tls, linkIndex)
foes = {}
for j in root.iter("junction"):
    for rq in j.findall("request"):
        foes[(j.get("id"), int(rq.get("index")))] = rq.get("foes")[::-1]  # bit k = foe with link k
HIGHWAY = {"highway.motorway", "highway.motorway_link", "highway.trunk", "highway.trunk_link"}
etype = {e.get("id"): e.get("type") for e in root.iter("edge")}
links = {}
for c in root.iter("connection"):
    if c.get("tl") is None or c.get("via") is None:
        continue
    via = c.get("via")                       # ":<junction>_<k>_<lane>"
    jid, k = via[1:].rsplit("_", 2)[0], int(via[1:].rsplit("_", 2)[1])
    links[(c.get("tl"), int(c.get("linkIndex")))] = dict(frm=c.get("from"), to=c.get("to"), junction=jid, k=k)


def conflict_kind(tl, a, b):
    la, lb = links.get((tl, a)), links.get((tl, b))
    if not la or not lb or la["junction"] != lb["junction"]:
        return None
    f = foes.get((la["junction"], la["k"]), "")
    if lb["k"] >= len(f) or f[lb["k"]] != "1":
        return None
    if la["to"] != lb["to"]:
        return "cross"
    return "merge" if (etype.get(la["frm"]) in HIGHWAY or etype.get(lb["frm"]) in HIGHWAY) else "cross"


changed = 0
for tl in root.iter("tlLogic"):
    tid = tl.get("id"); phases = tl.findall("phase")
    greens = [p for p in phases if "y" not in p.get("state") and any(ch in "Gg" for ch in p.get("state"))]
    states = [list(p.get("state")) for p in greens]; durs = [float(p.get("duration")) for p in greens]
    if len(states) < 2:
        continue
    merged = True; did = False
    while merged:
        merged = False
        for i in range(len(states)):
            for j in range(i + 1, len(states)):
                A, B = states[i], states[j]
                ga = [x for x, ch in enumerate(A) if ch in "Gg"]
                gb = [x for x, ch in enumerate(B) if ch in "Gg" and A[x] not in "Gg"]
                kinds = {conflict_kind(tid, a, b) for a in ga for b in gb} - {None}
                hwy = any(etype.get(links.get((tid, x), {}).get("frm")) in HIGHWAY for x in ga + gb)
                if gb and hwy and kinds <= {"merge"}:  # only merges, or no conflict at all; highway junctions only
                    for b in gb:
                        mergers = any(conflict_kind(tid, a, b) == "merge" for a in ga)
                        A[b] = "g" if mergers else B[b]
                    durs[i] += durs[j]; del states[j]; del durs[j]
                    merged = did = True
                    break
            if merged:
                break
    if not did:
        continue
    changed += 1
    print(f"{tid}: {len(greens)} -> {len(states)} green phases")
    if dry:
        continue
    for p in phases:
        tl.remove(p)
    for i, (s, d) in enumerate(zip(states, durs)):
        nxt = states[(i + 1) % len(states)]
        ET.SubElement(tl, "phase", duration=f"{d:g}", state="".join(s))
        y = "".join("y" if ch in "Gg" and nxt[x] not in "Gg" else ch for x, ch in enumerate(s))
        if y != "".join(s):
            ET.SubElement(tl, "phase", duration="3", state=y)
print(f"{changed} traffic lights changed")
if not dry:
    tree.write(path, encoding="UTF-8", xml_declaration=True)
