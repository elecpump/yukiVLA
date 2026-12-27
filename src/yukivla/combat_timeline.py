"""Episode-relative milliseconds. Holds are sampled at u, edges in [u,u+dt)."""

from bisect import bisect_left, bisect_right

from .combat_action import HORIZONTAL, VERTICAL
from .combat_bindings import DEFAULT_BINDINGS, CombatBindings


def _interval(row):
    if isinstance(row, dict):
        return row["start_ms"], row["end_ms"]
    return tuple(row)


def _axis(state, names):
    active = [i for i in (1, 2) if names[i] in state]
    if not active:
        return 0, True
    if len(active) == 2 and state[names[1]] == state[names[2]]:
        return 0, False
    return max(active, key=lambda i: state[names[i]]), True


class CombatTimeline:
    def __init__(self, meta, events):
        self.meta = meta
        self.duration = meta["duration_ms"]
        b = CombatBindings.from_dict(meta["bindings"])
        if not set(DEFAULT_BINDINGS.reserved) <= set(b.reserved):
            raise ValueError("missing reserved hotkeys")
        self.mapping = {
            v: k
            for k, v in b.active_mapping(
                enable_dash=meta.get("enable_dash", False),
                enable_focus=meta.get("enable_focus", False),
            ).items()
        }
        self.invalid = [
            _interval(x)
            for name in (
                "long_poll_gaps",
                "invalid_intervals",
                "excluded_intervals",
                "invalid_intervals_ms",
                "excluded_intervals_ms",
            )
            for x in meta.get(name, [])
        ]
        if meta.get("takeover_ms", 0) > 0:
            self.invalid.append((0, meta["takeover_ms"]))
        if any(not 0 <= a < b for a, b in self.invalid):
            raise ValueError("invalid interval")
        state = {self.mapping[k]: -1 for k in meta.get("initial_held_keys", [])}
        self.times = [-1]
        self.states = [state.copy()]
        self.attacks = []
        self.attack_times = []
        self.jumps = []
        self.jump_edges = []
        onset = None
        previous = -1
        eof = False
        # Poll order is observable, ordering within a single poll isn't.
        events = tuple(events)
        vertical_polls = {
            e["poll_index"]
            for e in events
            if self.mapping[e["key"]] in VERTICAL and not e["synthetic_eof"]
        }
        for event in events:
            t = event["at_ms"]
            key = self.mapping[event["key"]]
            poll = event["poll_index"]
            down = event["event_type"] == "KEY_DOWN"
            synthetic = event["synthetic_eof"]
            if (
                not self.times[-1] <= t <= self.duration
                or poll < previous
                or event["event_type"] not in ("KEY_DOWN", "KEY_UP")
                or down == (key in state)
                or (eof and not synthetic)
                or synthetic
                and (down or t != self.duration)
            ):
                raise ValueError("unordered or unbalanced input")
            previous = poll
            if synthetic:
                eof = True
                del state[key]
                continue
            if down:
                state[key] = poll
            else:
                del state[key]
            self.times.append(t)
            self.states.append(state.copy())
            if key == "ATTACK" and down:
                aim, valid = _axis(state, VERTICAL)
                if poll in vertical_polls:
                    valid = False
                self.attacks.append({"at_ms": t, "aim": VERTICAL[aim], "valid": valid})
                self.attack_times.append(t)
            if key == "JUMP":
                self.jump_edges.append(t)
                if down:
                    onset = t
                    self.jumps.append(
                        {"onset_ms": t, "release_ms": None, "duration_ms": None}
                    )
                elif onset is not None:
                    self.jumps[-1].update(release_ms=t, duration_ms=t - onset)
                    onset = None
        self.unbalanced = bool(state)
        self.short_hop_count = self.short_hops(50)

    def short_hops(self, dt):
        return sum(
            j["duration_ms"] is not None and j["duration_ms"] < dt for j in self.jumps
        )

    def valid(self, u, end):
        return 0 <= u < end <= self.duration and not any(
            a < end and b > u for a, b in self.invalid
        )

    def sample(self, t, config, latency_offset_ms=0):
        targets = {name: [] for name in ("move", "aim", *config.binary_heads)}
        masks = {name: [] for name in targets}
        for h in range(config.horizon_h):
            u = t + latency_offset_ms + h * config.step_duration_ms
            end = u + config.step_duration_ms
            valid = self.valid(u, end)
            state = self.states[bisect_right(self.times, u) - 1]
            move, mv = _axis(state, HORIZONTAL)
            aim, av = _axis(state, VERTICAL)
            i = bisect_left(self.attack_times, u)
            attack = i < len(self.attacks) and self.attack_times[i] < end
            if attack:
                aim = VERTICAL.index(self.attacks[i]["aim"])
                av = self.attacks[i]["valid"]
            values = {"move": move, "aim": aim, "attack": int(attack)}
            for name, labels in targets.items():
                labels.append(values.get(name, int(name.upper() in state)))
                masks[name].append(
                    int(valid and {"move": mv, "aim": av}.get(name, True))
                )
        return targets, masks

    def jump_edge_in(self, start, end):
        i = bisect_left(self.jump_edges, start)
        return i < len(self.jump_edges) and self.jump_edges[i] < end
