"""Each run handles its own browser events, also when other runs work in the same process.

browser-use sends its browser events over bubus 1.5.6. A bubus handler that waits for an event takes queued events
from every bus of the process, another run's too, and handles them in the wrong thread: that run's browser
connection drops, or a screenshot waits 15 s. The one lock of all buses is mixed up between event loops as well.

Each run has a thread and an event loop of its own, so ``keep_runs_apart`` keeps the list of buses and the lock per
loop. Both stay on the loop and go with it. A single run sees what it saw before: all its own buses, one lock.

Referenced by: browser_service/tasks/workflow.py (before the browser session is made).
Depends on: bubus' EventBus.all_instances, EventBus._start, _get_global_lock (tests/test_agent/test_own_events.py
goes red on a bump that changes them).
"""

import asyncio
import functools
import inspect
import logging
import weakref

logger = logging.getLogger(__name__)

_INSTALLED = "_runs_kept_apart"


def keep_runs_apart() -> bool:
    """Give each event loop its own list of bubus buses and its own lock.

    Holds for the whole process; a second call changes nothing. False, with a warning, when bubus is not the one
    this was written for: runs that start together may then take each other's events.
    """
    try:
        from bubus import service

        bus = service.EventBus
        if getattr(bus, _INSTALLED, False):
            return True
        start, plain_lock, without_loop = bus._start, service._get_global_lock, bus.all_instances
        takes = [
            list(inspect.signature(f).parameters)
            for f in (start, plain_lock, service.ReentrantLock)
        ]
        known = isinstance(without_loop, weakref.WeakSet) and hasattr(bus, "_is_running")
        if takes != [["self"], [], []] or not known:
            raise TypeError(f"its buses take {takes} and stand in a {type(without_loop).__name__}")
    except Exception as e:
        logger.warning(
            "bubus has changed, runs that start together may take each other's browser events and fail or wait "
            f"({type(e).__name__}: {e}) (signal: runs-share-events)"
        )
        return False

    class BusesOfThisLoop:
        def __get__(self, _bus, _owner=None):
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return without_loop
            return vars(loop).setdefault("_own_buses", weakref.WeakSet())

    @functools.wraps(start)
    def _start(self):
        if not self._is_running:  # a bus made before its loop ran comes to it here
            bus.all_instances.add(self)
        start(self)

    @functools.wraps(plain_lock)
    def _get_global_lock():
        loop = asyncio.get_running_loop()
        return vars(loop).setdefault("_own_bus_lock", service.ReentrantLock())

    setattr(bus, "all_instances", BusesOfThisLoop())
    setattr(bus, "_start", _start)
    setattr(service, "_get_global_lock", _get_global_lock)
    setattr(bus, _INSTALLED, True)
    return True
