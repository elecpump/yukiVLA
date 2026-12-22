"""JSONL replay CLI and programmatic file input."""

import argparse
from pathlib import Path
from collections.abc import Iterator

from .contracts import ReplayEvent, TaskConfig, dump_json, load_json
from .scheduler import Scheduler


def read_events(path: Path) -> Iterator[ReplayEvent]:
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                yield ReplayEvent.from_dict(load_json(line))
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay yukiVLA observations")
    parser.add_argument("replay", type=Path)
    parser.add_argument("--config", type=Path, help="Complete TaskConfig JSON file")
    parser.add_argument("--task-id", default="demo")
    args = parser.parse_args(argv)
    try:
        goal = (TaskConfig.from_dict(load_json(args.config.read_text(encoding="utf-8")))
                if args.config else TaskConfig())
        scheduler = Scheduler(goal, args.task_id)
        # Validate syntax before running so an invalid trailing line is rejected too.
        scheduler.run(list(read_events(args.replay)))
        for record in scheduler.records:
            print(dump_json(record))
        print(dump_json(scheduler.summary))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(2, f"error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
