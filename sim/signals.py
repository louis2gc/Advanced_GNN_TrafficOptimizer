"""Cyclic SUMO signal actions and a lane-based max-pressure baseline."""

from dataclasses import dataclass
from typing import NamedTuple

from traci import constants as tc

HOLD, ADVANCE = 0, 1
GREEN = frozenset("Gg")
YELLOW = frozenset("Yy")


class SignalObservation(NamedTuple):
    phase: int
    phase_elapsed_s: float
    incoming_queue: tuple[int, ...]
    incoming_arrivals: tuple[int, ...]
    outgoing_queue: tuple[int, ...]
    outgoing_occupancy: tuple[float, ...]
    action_mask: tuple[bool, bool]


@dataclass(frozen=True)
class Signal:
    id: str
    program: str
    states: tuple[str, ...]
    incoming: tuple[str, ...]
    outgoing: tuple[str, ...]
    # Movement indices (signal link, incoming lane, outgoing lane).
    movements: tuple[tuple[int, int, int], ...]
    advance_to: dict[int, int]

    @classmethod
    def from_sumo(cls, connection, signal_id):
        tls = connection.trafficlight
        program = tls.getProgram(signal_id)
        logic = next(logic for logic in tls.getAllProgramLogics(signal_id) if logic.programID == program)
        states = tuple(phase.state for phase in logic.phases)
        links = tls.getControlledLinks(signal_id)
        # Lane order is stable across episodes and keeps SUMO's turning links intact.
        incoming = tuple(sorted({link[0] for group in links for link in group}))
        outgoing = tuple(sorted({link[1] for group in links for link in group}))
        movements = tuple(sorted({
            (index, incoming.index(link[0]), outgoing.index(link[1]))
            for index, group in enumerate(links) for link in group
        }))
        cyclic = all(not phase.next or tuple(phase.next) == ((index + 1) % len(states),)
                     for index, phase in enumerate(logic.phases))
        valid = states and all(len(state) == len(links) for state in states)
        advances = (cycle_transitions(states) if
                    logic.type == tc.TRAFFICLIGHT_TYPE_STATIC and cyclic and movements and valid else {})
        return cls(signal_id, program, states, incoming, outgoing, movements, advances)


def cycle_transitions(states):
    """Map a stable green to the first clearance phase in its existing cycle."""
    greens = [index for index, state in enumerate(states)
              if GREEN.intersection(state) and not YELLOW.intersection(state)]
    if len(greens) < 2:
        return {}

    advances = {}
    for index, current in enumerate(greens):
        target = greens[(index + 1) % len(greens)]
        first = (current + 1) % len(states)
        clearance = []
        phase = first
        while phase != target:
            clearance.append(states[phase])
            phase = (phase + 1) % len(states)
        if not clearance:
            return {}
        path = (states[current], *clearance, states[target])
        for before, after in zip(path, path[1:]):
            if any(old in GREEN and new not in GREEN | YELLOW for old, new in zip(before, after)):
                return {}
        advances[current] = first
    return advances


def max_pressure(signal, observation):
    """Drain upstream queues with a movement pressure of upstream minus downstream queue."""
    if not observation.action_mask[ADVANCE]:
        return HOLD

    phase = observation.phase
    next_phase = next((phase + offset) % len(signal.states) for offset in range(1, len(signal.states))
                      if (phase + offset) % len(signal.states) in signal.advance_to)
    turning_options = {}
    for _, upstream, downstream in signal.movements:
        turning_options.setdefault(upstream, set()).add(downstream)

    def pressure(index):
        # Approximate unknown turn proportions uniformly across outgoing lanes.
        served = {(up, down) for link, up, down in signal.movements if signal.states[index][link] in GREEN}
        return sum((observation.incoming_queue[up] - observation.outgoing_queue[down]) /
                   len(turning_options[up]) for up, down in sorted(served))

    return ADVANCE if pressure(next_phase) > pressure(phase) else HOLD
