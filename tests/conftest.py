"""Shared acceptance helpers."""
from dataclasses import replace

import py_trees
import pytest

from yukivla.contracts import (
    Color, DoorDetection, ExecutorGuardState, Observation, Phase, ReplayEvent, TaskConfig,
)
from yukivla.scheduler import Scheduler


def observation(at, x=0.5, *, frame=None, captured=None, prompt=True,
                opened=(), doors=None, error=None):
    if doors is None:
        doors = [] if x is None else [DoorDetection(Color.BLUE, x)]
    obs = Observation(
        at + 1 if frame is None else frame,
        at if captured is None else captured,
        "replay", "failed" if error else "ok", error,
        doors, prompt, opened,
    )
    return ReplayEvent(at, "observation", observation=obs)


def tick(at):
    return ReplayEvent(at, "clock_tick")


def control(at, action="cancel", fault=None):
    return ReplayEvent(at, "control", action=action, fault_point=fault)


def keys(scheduler):
    return [(event.at_ms, event.key, event.type, event.ok) for event in scheduler.key_events]


def down_times(scheduler, key="E"):
    return [event.at_ms for event in scheduler.key_events
            if event.key == key and event.type == "KEY_DOWN" and event.ok]


def at(scheduler, time):
    return next(record for record in scheduler.records if record.clock_ms == time)


def assert_clean(scheduler, reason):
    assert scheduler.summary.reason == reason
    assert scheduler.held_keys == set()
    assert scheduler.summary.residual_keys == []
    assert scheduler.executor.guard_state == ExecutorGuardState.DISARMED_TERMINAL
    assert scheduler.board.progress.phase == Phase.TERMINATED
    assert scheduler.tree.root.status == py_trees.common.Status.INVALID
    assert all(child.status == py_trees.common.Status.INVALID and child.clock_ms == 0
               for child in scheduler.tree.root.children)
    assert scheduler.records[-1].outcome_status == scheduler.summary.outcome_status
    assert scheduler.records[-1].reason == reason
    assert scheduler.records[-1].held_keys == []
    assert [event for record in scheduler.records for event in record.key_events] == scheduler.key_events


@pytest.fixture
def replay():
    def run(events, reason, **kwargs):
        scheduler = Scheduler(replace(TaskConfig(), **kwargs))
        scheduler.run(events)
        assert_clean(scheduler, reason)
        return scheduler
    return run
