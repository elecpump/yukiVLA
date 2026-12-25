"""Compare independent closed-loop runs in input order."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .dataset_v2 import check_correction, frozen_ids, read_json


def _change(current, base):
    delta = current - base
    return {
        "failure_rate_delta": delta,
        "relative_failure_reduction": -delta / base if base else None,
        "improved": delta < 0,
    }


def compare_closed_loop_rounds(
    round_reports, *, frozen_holdout=None, blocked_spawn_buckets=()
):
    locked = frozen_ids(frozen_holdout) if frozen_holdout is not None else None
    rounds = []
    for report in round_reports:
        runs = report["runs"]
        if not runs:
            raise ValueError("empty round")
        reasons = Counter()
        incidents = 0
        for run in runs:
            summary = run.get("summary", run)
            if locked is not None or blocked_spawn_buckets:
                check_correction(run, locked or (), blocked_spawn_buckets)
                if summary is not run:
                    check_correction(summary, locked or (), blocked_spawn_buckets)
            unsafe = run.get("os_release_verified") is False
            if unsafe:
                reasons["unsafe_release"] += 1
            elif summary["outcome_status"] != "SUCCESS":
                reasons[summary.get("reason") or "unknown"] += 1
            incidents += (
                unsafe
                or bool(summary.get("residual_keys"))
                or bool(summary.get("uncertain_keys"))
            )
        n = len(runs)
        failures = reasons.total()
        rate = failures / n
        baseline = _change(rate, rounds[0]["failure_rate"] if rounds else rate)
        previous = _change(rate, rounds[-1]["failure_rate"]) if rounds else None
        rounds.append(
            dict(
                round_id=report["round_id"],
                error=report.get("error"),
                unverified_checkpoint_override=report.get(
                    "unverified_checkpoint_override", False
                ),
                episodes=n,
                successes=n - failures,
                failures=failures,
                success_rate=(n - failures) / n,
                failure_rate=rate,
                failure_reasons=dict(reasons),
                residual_key_incidents=incidents,
                **baseline,
                vs_previous=previous,
            )
        )
    if not rounds:
        raise ValueError("no rounds")
    return {"rounds": rounds, "improved": rounds[-1]["improved"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", nargs="+", type=Path, required=True)
    parser.add_argument("--frozen-holdout", type=Path)
    parser.add_argument("--blocked-spawn-buckets", nargs="+", default=())
    args = parser.parse_args(argv)
    reports = [{"round_id": p.stem, **read_json(p)} for p in args.rounds]
    print(
        json.dumps(
            compare_closed_loop_rounds(
                reports,
                frozen_holdout=args.frozen_holdout,
                blocked_spawn_buckets=args.blocked_spawn_buckets,
            ),
            indent=2,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
