"""Runs in one process keep their own browser events (s1226-7, part B).

Plain bubus buses in threads of their own, as the service runs its plans; the last test does the same with the
real Agent. After a browser-use or bubus bump a red test here means: read bubus ``EventBus`` again, then change
``own_events.py`` or delete it.
"""

import asyncio
import gc
import logging
import threading
import weakref
from unittest.mock import MagicMock, patch

import pytest
from bubus import BaseEvent, EventBus, service

from browser_service.agent import own_events
from browser_service.tasks import workflow as wf
from tests.test_agent.test_live_plan_page import ScriptedModel, site  # noqa: F401  (fixture)
from tests.test_tasks.test_workflow_execution import (  # noqa: F401  (fixture)
    arm,
    run_workflow,
    workflow_harness,
)

LONG = 120  # only a broken test waits so long


class Parent(BaseEvent):
    pass


class Child(BaseEvent):
    pass


class Small(BaseEvent):
    pass


@pytest.fixture(autouse=True)
def plain_bubus(monkeypatch):
    """bubus' own functions and no known bus at the start of each test, whatever ran before."""
    for owner, name in ((EventBus, "_start"), (service, "_get_global_lock")):
        own = getattr(owner, name)
        monkeypatch.setattr(owner, name, getattr(own, "__wrapped__", own))
    monkeypatch.setattr(service, "_global_eventbus_lock", None)
    monkeypatch.setattr(EventBus, "all_instances", weakref.WeakSet())
    monkeypatch.setattr(EventBus, own_events._INSTALLED, False, raising=False)


def run(main):
    """As the service does it. asyncio.run would wait for ever: a bus takes no cancel."""
    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(main())
    finally:
        loop.close()


def in_threads(job, *given):
    """What ``job`` answers for each, all started together. A run that hangs is a failure, no endless test."""
    answers = {}

    def one(number, what):
        answers[number] = job(what)

    threads = [threading.Thread(target=one, args=g, daemon=True) for g in enumerate(given)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(LONG)
    assert sorted(answers) == list(range(len(given))), "a run failed or hangs"
    return [answers[number] for number in range(len(given))]


def events_taken(others: int) -> int:
    """How many of ``others`` waiting events the one busy run handles in its own thread."""
    queued, done, at_home = threading.Barrier(others + 1), threading.Event(), []

    async def waits():
        bus, home = EventBus(), threading.get_ident()
        bus.on(Small, lambda event: at_home.append(threading.get_ident() == home))
        event = bus.dispatch(Small())
        queued.wait(LONG)  # this loop stands still, so the event stays in the queue
        assert done.wait(LONG)
        await event

    async def busy():
        bus = EventBus()

        async def parent(event):
            bus.dispatch(Small())  # queued before the child: bubus looks at every bus before that
            await bus.dispatch(Child())

        bus.on(Parent, parent)
        queued.wait(LONG)
        try:
            await bus.dispatch(Parent())
        finally:
            done.set()

    in_threads(run, busy, *[waits] * others)
    assert len(at_home) == others
    return at_home.count(False)


def order_beside_another_run() -> list[str]:
    """Two buses of one run, while another run handles an event in the middle of the first one's handler."""
    holds, other_done, order = threading.Event(), threading.Event(), []

    async def two_buses():
        one, two = EventBus(), EventBus()
        await two.dispatch(Small())  # a bus first used inside a handler would hold that one's lock

        async def long(event):
            order.append("one starts")
            two.dispatch(small)
            holds.set()
            assert other_done.wait(LONG)
            for _ in range(200):  # turns of the loop, no time: enough for the other bus to begin
                await asyncio.sleep(0)
            order.append("one ends")

        small = Small()
        one.on(Parent, long)
        two.on(Small, lambda event: order.append("two"))
        await one.dispatch(Parent())
        await small

    async def other():
        assert holds.wait(LONG)
        try:
            await EventBus().dispatch(Small())
        finally:
            other_done.set()

    in_threads(run, two_buses, other)
    return order


def test_the_installed_bubus_still_needs_and_takes_the_change():
    """Goes red on a bump that moves what we change, and on one that keeps the runs apart by itself."""
    mixed = ["one starts", "two", "one ends"]
    assert (events_taken(1), order_beside_another_run()) == (1, mixed)
    assert own_events.keep_runs_apart()
    assert (events_taken(1), order_beside_another_run()) == (0, [mixed[0], mixed[2], mixed[1]])


def test_ten_runs_at_once():
    assert own_events.keep_runs_apart()
    assert events_taken(9) == 0


@pytest.mark.parametrize("changed", [False, True])
def test_one_run_keeps_its_order_of_events(changed):
    """Parents and children across two buses of one run, one of them made before the loop runs."""
    if changed:
        assert own_events.keep_runs_apart()
    early, order = EventBus(), []

    async def main():
        late = EventBus()
        early.on("*", late.dispatch)  # forwarded, as browser-use may do

        async def parent(event):
            order.append("parent")
            child = await late.dispatch(Child())
            order.append(f"child {child.event_status}")

        async def child(event):
            small = await early.dispatch(Small())
            order.append(f"small {small.event_status}")

        early.on(Parent, parent)
        late.on(Child, child)
        early.on(Small, lambda event: order.append("small"))
        event = await early.dispatch(Parent())
        order.append(f"parent {event.event_status}")
        assert set(EventBus.all_instances) == {early, late}

    run(main)
    assert order == [
        "parent",
        "small",
        "small completed",
        "child completed",
        "parent completed",
    ]


def test_a_finished_run_is_not_seen_and_leaves_nothing():
    assert own_events.keep_runs_apart()
    alive, seen = [], []

    async def main():
        bus = EventBus()
        await bus.dispatch(Small())
        assert list(EventBus.all_instances) == [bus]
        alive.append(bus)
        lock = service._get_global_lock()
        assert lock is service._get_global_lock()
        seen.extend(map(weakref.ref, (bus, lock, asyncio.get_running_loop())))

    run(main)
    run(main)  # the first run's bus still lives, its loop is closed
    assert len(alive) == 2
    alive.clear()
    gc.collect()
    assert [ref() for ref in seen] == [None] * 6


def test_a_second_call_changes_nothing(caplog):
    with caplog.at_level(logging.WARNING):
        assert own_events.keep_runs_apart()
        first = dict(vars(EventBus)), service._get_global_lock
        assert own_events.keep_runs_apart()
    assert first == (dict(vars(EventBus)), service._get_global_lock)
    assert not caplog.records


def _gone(monkeypatch):
    monkeypatch.delattr(EventBus, "all_instances")


def _another_list(monkeypatch):
    monkeypatch.setattr(EventBus, "all_instances", {})


def _other_arguments(monkeypatch):
    monkeypatch.setattr(EventBus, "_start", lambda self, loop: None)


def _no_lock(monkeypatch):
    monkeypatch.delattr(service, "_get_global_lock")


def _another_flag(monkeypatch):
    monkeypatch.delattr(EventBus, "_is_running")


@pytest.mark.parametrize(
    "change", [_gone, _another_list, _other_arguments, _no_lock, _another_flag]
)
def test_another_bubus_stays_as_it_is(change, monkeypatch, caplog):
    change(monkeypatch)
    before = dict(vars(EventBus)), vars(service).get("_get_global_lock")
    with caplog.at_level(logging.INFO):
        assert own_events.keep_runs_apart() is False
    assert (dict(vars(EventBus)), vars(service).get("_get_global_lock")) == before
    (record,) = caplog.records
    assert record.levelno == logging.WARNING
    assert "(signal: runs-share-events)" in record.getMessage()


def test_a_plan_has_it_before_its_browser_session(workflow_harness):  # noqa: F811
    """The session makes the first bus of a run."""
    arm(workflow_harness, [])
    sessions_then = []
    with patch.object(wf, "keep_runs_apart") as keep:
        keep.side_effect = lambda: sessions_then.append(len(workflow_harness.sessions))
        run_workflow(workflow_harness)
    assert (sessions_then, len(workflow_harness.sessions)) == ([0], 1)


@pytest.mark.integration
@pytest.mark.live
def test_three_plans_started_together(site, monkeypatch):  # noqa: F811
    """Real browsers and the real Agent: each run handles its own events only, and finds its element."""
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "false")
    taken, process = [], EventBus.process_event

    async def counted(self, event, timeout=None):
        home = self._runloop_task.get_loop() if self._runloop_task else None
        if home not in (None, asyncio.get_running_loop()):
            taken.append(event.event_type)
        return await process(self, event, timeout=timeout)

    monkeypatch.setattr(EventBus, "process_event", counted)

    def plan(name):
        processor = MagicMock()
        wf.process_workflow_task(
            task_id=name,
            elements=[{"id": "elem_1", "description": "search box", "action": "get_text"}],
            url=f"{site.url}/{name}",
            user_query="Read the search box",
            session_config={"headless": True},
            task_processor=processor,
        )
        return processor.update_task.call_args.args[1]["results"]["success"]

    with (
        patch("browser_use.llm.google.ChatGoogle", side_effect=lambda **_: ScriptedModel()),
        patch.object(wf.config.llm, "model_provider", "gemini"),
        patch.object(wf.config.locator, "enable_element_verifier", False),
        patch.object(wf, "_nl_settings", None),
    ):
        found = in_threads(plan, "a", "b", "c")

    assert (taken, found, sorted(site.asked)) == ([], [True] * 3, ["/a", "/b", "/c"])
