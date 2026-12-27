"""Independent evaluation ledger for repeated visits to controlled inlets."""

from collections import Counter, defaultdict
import statistics


class InletVisits:
    def __init__(self, env):
        self.active = {}
        self.visits = []
        self.seconds = Counter()
        self.seen = set()
        self.observe(env)

    def observe(self, env):
        now = env.time
        self.present = set(env.env.eng.get_vehicles(include_waiting=True))
        self.seen.update(self.present)
        for node in env.env.list_intersection:
            name = node.inter_name
            ids = {
                v for v in node.list_lane_vehicle_current_step_in if "shadow" not in v
            }
            active = self.active.setdefault(name, {})
            for v in sorted(active.keys() - ids):
                self.visits.append((name, v, active.pop(v), now))
            for v in ids:
                active.setdefault(v, now)
                # Include entrants exactly at the horizon in the denominator only.
                self.seconds[v] += int(now < env.horizon)

    def ledger(self):
        pending = [
            (name, v, start, None)
            for name, active in self.active.items()
            for v, start in sorted(active.items())
        ]
        return {
            "visits": self.visits + pending,
            "seen": sorted(self.seen),
            "remaining": sorted(self.present),
        }

    def metrics(self, upstream_att):
        mean = statistics.mean(self.seconds.values()) if self.seconds else 0.0
        return {
            "inlet_ATT": mean,
            "ATT_minus_inlet": upstream_att - mean,
            "inlet_vehicles": len(self.seconds),
            "observed_vehicles": len(self.seen),
            "completed_vehicles": len(self.seen - self.present),
        }


def audit_visits(ledger, start, end, upstream_totals):
    totals = defaultdict(int)
    last = {}
    seen, remaining = set(ledger["seen"]), set(ledger["remaining"])
    if not remaining <= seen:
        raise AssertionError("Unknown remaining vehicles")
    for junction, vehicle, enter, leave in ledger["visits"]:
        stop = end if leave is None else leave
        key = (junction, vehicle)
        if (
            vehicle not in seen
            or "shadow" in vehicle
            or not last.get(key, start) <= enter <= stop <= end
        ):
            raise AssertionError(f"Invalid inlet visit: {key}")
        last[key] = stop
        totals[vehicle] += stop - enter
    mean = statistics.mean(totals.values()) if totals else 0.0
    upstream = statistics.mean(upstream_totals.values()) if upstream_totals else 0.0
    metrics = {
        "inlet_ATT": mean,
        "ATT_minus_inlet": upstream - mean,
        "inlet_vehicles": len(totals),
        "observed_vehicles": len(seen),
        "completed_vehicles": len(seen - remaining),
        "remaining_vehicles_including_waiting": len(remaining),
    }
    differences = sum(
        totals.get(v) != upstream_totals.get(v)
        for v in totals.keys() | upstream_totals.keys()
    )
    return metrics, differences
