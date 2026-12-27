"""Three plans started together, with real browsers and the real Agent (s1226-7, part B).

Not in CI: it needs whole browser-use sessions, and the file's name keeps it out (tests/conftest.py).
The rules themselves are tested in test_own_events.py, which runs everywhere.
"""

import asyncio
from unittest.mock import MagicMock, patch

import pytest
from bubus import EventBus

from browser_service.tasks import workflow as wf
from tests.test_agent.test_live_plan_page import ScriptedModel, site  # noqa: F401  (fixture)
from tests.test_agent.test_own_events import in_threads, plain_bubus  # noqa: F401  (fixture)

pytestmark = [pytest.mark.integration, pytest.mark.live]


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
