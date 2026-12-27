"""Timestamp replay of step-zero decisions. No live input backend is attached."""

from collections import Counter

import cv2
import numpy as np

from .combat_action import HORIZONTAL, VERTICAL, CombatAction
from .combat_bindings import CombatBindings
from .combat_dataset import audit_entries, episode_samples, verify_combat_manifest
from .combat_model import load_combat_checkpoint
from .combat_policy import CombatPolicy
from .combat_tasks import crossroads_task_spec
from .contracts import FramePacket, Source
from .contracts_v2 import DecisionToken, PolicyInput


def _ratio(a, b):
    return a / b if b else 0.0


def _matches(truth, pred, tol):
    """Maximize ordered matches, then minimize total absolute timing error.

    Only visit pairs inside the tolerance band. A Fenwick tree stores the best
    chain ending in each prediction prefix. Descending updates prevent reuse of
    a ground-truth event.
    """
    from bisect import bisect_left, bisect_right

    tree = [((0, 0), None)] * (len(pred) + 1)

    def prefix(n):
        best = tree[0]
        while n:
            if tree[n][0] > best[0]:
                best = tree[n]
            n -= n & -n
        return best

    for i, t in enumerate(truth):
        lo, hi = bisect_left(pred, t - tol), bisect_right(pred, t + tol)
        for j in reversed(range(lo, hi)):
            (count, score), prev = prefix(j)
            candidate = ((count + 1, score - abs(pred[j] - t)), (i, j, prev))
            n = j + 1
            while n < len(tree):
                if candidate[0] > tree[n][0]:
                    tree[n] = candidate
                n += n & -n
    pairs = []
    node = prefix(len(pred))[1]
    while node:
        i, j, node = node
        pairs.append((i, j))
    return reversed(pairs)


class Metrics:
    def __init__(self):
        self.count = Counter()
        self.release = []
        self.duration = []

    def add(self, samples, tl, actions, dt, delay=0):
        c = self.count
        attacks = []
        jumps = []
        held = False
        # Count all valid human events, including those in capture holes and
        # before the first delayed commit. Only polling/exclusion gaps are unknown.
        end = 0
        for left, right in sorted(tl.invalid):
            c["ms"] += max(0, min(tl.duration, left) - end)
            end = max(end, right)
        c["ms"] += max(0, tl.duration - end)
        for s, a in zip(samples, actions, strict=True):
            t = s.at_ms + delay
            if not s.masks["attack"][0]:
                held = None
                continue
            pred = {"move": HORIZONTAL.index(a.move), "aim": VERTICAL.index(a.aim)}
            for name, p in pred.items():
                if s.masks[name][0]:
                    y = s.targets[name][0]
                    c[name, y, "actual"] += 1
                    c[name, p, "pred"] += 1
                    c[name, y, "hit"] += int(y == p)
            if all(m[0] for m in s.masks.values()):
                c["frames"] += 1
                c["exact"] += all(
                    v[0] == (pred[k] if k in pred else getattr(a, k))
                    for k, v in s.targets.items()
                )
            if a.attack:
                attacks.append((t, a.aim))
            if a.jump and held is False:
                jumps.append([t, None])
            if not a.jump and held and jumps and jumps[-1][1] is None:
                jumps[-1][1] = t
            held = a.jump

        gt = [e for e in tl.attacks if tl.valid(e["at_ms"], e["at_ms"] + 1)]
        gj = [e for e in tl.jumps if tl.valid(e["onset_ms"], e["onset_ms"] + 1)]
        c["short"] += sum(
            e["duration_ms"] is not None and e["duration_ms"] < dt for e in gj
        )
        c["all_jumps"] += len(gj)

        for e in gt:
            if e["valid"]:
                c[e["aim"]] += 1
        for name, truth, pred in (
            ("attack", [e["at_ms"] for e in gt], [e[0] for e in attacks]),
            ("jump", [e["onset_ms"] for e in gj], [e[0] for e in jumps]),
        ):
            c[name, "truth"] += len(truth)
            c[name, "pred"] += len(pred)
            for tol in (50, 100):
                for i, j in _matches(truth, pred, tol):
                    c[name, tol] += 1
                    if tol == 100:
                        if name == "attack":
                            if gt[i]["valid"] and gt[i]["aim"] == attacks[j][1]:
                                c["joint", gt[i]["aim"]] += 1
                        else:
                            r, p = gj[i]["release_ms"], jumps[j][1]
                            if (
                                r is not None
                                and p is not None
                                and tl.valid(truth[i], r + 1)
                            ):
                                self.release.append(abs(r - p))
                                self.duration.append(
                                    abs(gj[i]["duration_ms"] - (p - pred[j]))
                                )

    def report(self):
        c = self.count
        out = {}
        for name in ("move", "aim"):
            scores = []
            for i in range(3):
                n = c[name, i, "actual"] + c[name, i, "pred"]
                if n:
                    scores.append(2 * c[name, i, "hit"] / n)
            out[name + "_macro_f1"] = _ratio(sum(scores), len(scores))
        for tol in (50, 100):
            for name, key in (("jump", "jump_onset"), ("attack", "attack_event")):
                hits = c[name, tol]
                out[f"{key}_f1_{tol}ms"] = _ratio(
                    2 * hits, c[name, "truth"] + c[name, "pred"]
                )
            hits = c["attack", tol]
            out[f"attack_precision_{tol}ms"] = _ratio(hits, c["attack", "pred"])
            out[f"attack_recall_{tol}ms"] = _ratio(hits, c["attack", "truth"])
        for aim in ("UP", "DOWN"):
            out[f"joint_{aim.lower()}_attack_recall"] = _ratio(c["joint", aim], c[aim])
        return dict(
            out,
            jump_release_mae_ms=float(np.mean(self.release)) if self.release else None,
            jump_release_p95_ms=float(np.percentile(self.release, 95))
            if self.release
            else None,
            jump_duration_mae_ms=float(np.mean(self.duration))
            if self.duration
            else None,
            false_attacks_per_min=_ratio(
                60000 * (c["attack", "pred"] - c["attack", 100]), c["ms"]
            ),
            exact_chord_accuracy=_ratio(c["exact"], c["frames"]),
            suppressed_attack_rate=_ratio(c["suppressed"], c["requested"]),
            fallback_holds_only_rate=_ratio(c["fallback"], c["commits"]),
            short_hop_fraction=_ratio(c["short"], c["all_jumps"]),
            frames=c["frames"],
            attack_count=c["attack", "truth"],
            jump_count=c["jump", "truth"],
            matched_releases=len(self.release),
        )


def evaluate_episode(
    entry, engine, *, execution_aware=True, latency_ms=0, metrics=None
):
    cfg = engine.config
    if type(latency_ms) != int or latency_ms < 0:
        raise ValueError("latency")
    delay = latency_ms if execution_aware else 0
    samples, tl = episode_samples(entry, cfg, delay)
    bindings = CombatBindings.from_dict(tl.meta["bindings"])
    task = crossroads_task_spec(
        tl.meta["task_id"],
        instruction=tl.meta["instruction"],
        bindings=bindings,
        enable_dash=cfg.enable_dash,
        enable_focus=cfg.enable_focus,
    )
    if delay >= task.decision_timeout_ms:
        raise ValueError("expired replay decision")
    policy = CombatPolicy(engine, bindings)
    gate = policy.executor_factory()
    session, epoch, generation = gate.start_session()
    actions = []
    history = []
    for i, s in enumerate(samples):
        t = s.at_ms
        history.append(
            FramePacket(i, t, Source.LIVE, cv2.imread(str(s.frame_paths[-1])))
        )
        history = history[-cfg.history_k :]
        step = policy.decide(
            PolicyInput(task, s.instruction, frames=tuple(history))
        ).action_chunk.steps[0]
        if execution_aware:
            now = t + delay
            for tap in gate.active_taps:
                if tap.due_at_ms <= now:
                    gate.complete_tap(tap, tap.due_at_ms)
            gate.apply_action(
                DecisionToken(session, epoch, i, i, t, generation), step, task, now
            )
            step = gate.last_applied_action
        keys = {tl.mapping[k] for k in step.hold_keys}
        actions.append(
            CombatAction(
                next((x for x in HORIZONTAL if x in keys), "STOP"),
                next((x for x in VERTICAL if x in keys), "NEUTRAL"),
                "JUMP" in keys,
                bool(step.taps),
                "DASH" in keys,
                "FOCUS" in keys,
            )
        )
    local = Metrics()
    for meter in (local, metrics):
        if meter is None:
            continue
        meter.add(samples, tl, actions, cfg.step_duration_ms, delay)
        meter.count.update(
            suppressed=gate.suppressed_attacks,
            fallback=gate.fallback_holds_only_commits,
            requested=gate.emitted_attacks
            + gate.suppressed_attacks
            + gate.fallback_holds_only_commits,
            commits=len(samples),
        )
    return local.report()


def _evaluate_entries(entries, engine, execution_aware=True, latency_ms=0):
    audit_entries(entries)
    total = Metrics()
    reports = {
        e["episode_id"]: evaluate_episode(
            e,
            engine,
            execution_aware=execution_aware,
            latency_ms=latency_ms,
            metrics=total,
        )
        for e in entries
    }
    return {
        "overall": total.report(),
        "episodes": reports,
        "execution_aware": execution_aware,
        "latency_ms": latency_ms,
    }


def evaluate_combat_manifest_split(
    manifest,
    checkpoint=None,
    split="val",
    *,
    engine=None,
    execution_aware=True,
    latency_ms=0,
):
    if split not in ("train", "val"):
        raise ValueError("use evaluate_combat_holdout_gate")
    entries = verify_combat_manifest(manifest, False)["splits"][split]
    if engine is None:
        engine = load_combat_checkpoint(checkpoint)
    return _evaluate_entries(entries, engine, execution_aware, latency_ms)
