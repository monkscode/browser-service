"""
Unit tests for browser_service.tasks.workflow — process_workflow_task end to end.

Purpose: process_workflow_task is the whole browser-service pipeline in one
         function: open a session, build the prompt, run the browser-use agent,
         pull locator results out of custom-action metadata, re-rank them,
         validate, and report metrics. It is ~1800 lines and was the single
         largest untested surface in the package — the existing workflow tests
         cover only the module-level JSON helpers and the task_processor guard.

Harness: run_unified_workflow is nested inside process_workflow_task and reaches
         for browser-use at call time, so nothing can be imported and tested in
         isolation. workflow_harness substitutes every external edge — the
         browser session, the LLM, the Agent, custom-action registration, client
         config, prompt builders, cleanup and metrics — and hands back the knobs.
         Tests then drive real code paths through it rather than asserting on
         mocks: the agent history fed in is shaped exactly like browser-use's
         AgentHistoryList, so the extraction and re-ranking logic under test is
         the production logic.

Tests:
  - Task status transitions to running then completed, with the result attached
  - A missing task_processor is rejected before any browser work starts
  - Locator results are extracted from custom-action metadata
  - An element the agent never reports is backfilled as failed, success False
  - A found=False payload is counted as a failure rather than dropped
  - The engine's own failure reason survives into the emitted result
  - A found payload with no locator is a failure
  - What the model says in done() is no result, in any shape
  - A success wins over a failure for the same element, in either order
  - A locator for an unrequested id does not stand in for a missing one
  - Re-ranking promotes the stable id locator over a volatile xpath
  - The id-priority check reads a framed id locator as an id, not as a violation
  - max_steps scales with element count
  - Vision mode: 'auto' excludes the screenshot action, 'on' does not
  - A failed custom-action registration fails the run before the agent starts
  - The old enable_custom_actions switch is accepted and ignored
  - Token usage is read from agent history, and from the fallback service
  - Provider selection: gemini, vertex, and the unsupported local provider
  - Agent failure is reported as a failed task rather than raised
  - Cleanup runs after the task is marked complete, never before
  - Metrics are recorded for a root workflow and skipped for a child
  - A hidden select chosen through its widget keeps the widget through the re-rank and the id forcer
"""

import asyncio
import json
import logging
import sys
import time
import types
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from browser_service.prompts.templates import UNTIL_CLICKS

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "test_locators" / "locator_fixtures"

# --------------------------------------------------------------------------
# Doubles shaped like the browser-use objects the function actually reads
# --------------------------------------------------------------------------


class FakeUsage:
    """Stands in for browser-use's UsageSummary."""

    def __init__(self, prompt=100, completion=50, total=150, cached=10, cost=0.0021, entry_count=1):
        self.total_prompt_tokens = prompt
        self.total_completion_tokens = completion
        self.total_tokens = total
        self.total_prompt_cached_tokens = cached
        self.total_cost = cost
        self.entry_count = entry_count


class FakeActionResult:
    """One ActionResult; custom actions publish their locator payload in metadata."""

    def __init__(self, metadata=None):
        self.metadata = metadata


class FakeModelOutput:
    def __init__(self, actions):
        self.action = actions


class FakeStep:
    """One AgentHistory entry."""

    def __init__(self, results=None, actions=None):
        self.result = list(results or [])
        self.model_output = FakeModelOutput(actions) if actions is not None else None


class FakeHistory:
    """Stands in for AgentHistoryList."""

    def __init__(self, steps=None, usage=None):
        self.history = list(steps or [])
        self.usage = usage


class FakeTools:
    def __init__(self):
        self.excluded = []

    def exclude_action(self, name):
        self.excluded.append(name)


class FakeAgent:
    """Stands in for browser_use.Agent.

    A real class rather than a MagicMock because the function under test makes
    several hasattr() decisions — on `tools`, `_pw_teardown` and
    `token_cost_service` — that a MagicMock would answer True to unconditionally,
    silently routing tests down branches they did not intend to exercise.
    """

    def __init__(self, **kwargs):
        self.init_kwargs = kwargs
        self.task = kwargs.get("task")
        self.override_system_message = kwargs.get("override_system_message")
        self.settings = MagicMock()
        self.settings.use_vision = kwargs.get("use_vision")
        self.tools = FakeTools()
        self.run_calls = []
        self.result = FakeHistory()
        self.run_error = None
        # How many times to fire on_step_end, mirroring the real Agent's
        # `await on_step_end(self)` once per step (service.py:2460-2461).
        self.steps_to_simulate = 1
        # Snapshot at construction time. Reading llm.ainvoke later would also see
        # a wrap applied afterwards; only this proves the LLM was already wrapped
        # when Agent got it, which is what nests token tracking outside our timer.
        self.llm_ainvoke_at_construction = getattr(kwargs.get("llm"), "ainvoke", None)

    async def run(self, max_steps=None, on_step_start=None, on_step_end=None):
        self.run_calls.append(max_steps)
        if on_step_end is not None:
            for _ in range(self.steps_to_simulate):
                await on_step_end(self)
        if self.run_error:
            raise self.run_error
        return self.result


class FakeSession:
    """Stands in for browser_use's BrowserSession."""

    def __init__(self, **kwargs):
        self.init_kwargs = kwargs
        self.started = False
        self.llm_screenshot_size = None
        self.start_error = None
        # Indexed elements the on_step_end DOM sampler will observe. A plain
        # dict, so len() and truthiness are honest: reading it changes nothing,
        # and an extra len(selector_map) or `if selector_map:` anywhere in the
        # workflow — registration.py:1382-1385 does both on the real map —
        # cannot shift what the sampler recorded.
        self.selector_map = {}
        # Per-step sizes, consumed in order by get_selector_map. The queue is
        # what advances, not __len__ of the thing handed back. Empty means every
        # step sees selector_map unchanged.
        self.selector_map_sizes = []
        self.selector_map_error = None

    async def start(self):
        if self.start_error:
            raise self.start_error
        self.started = True

    async def get_selector_map(self):
        if self.selector_map_error:
            raise self.selector_map_error
        if self.selector_map_sizes:
            size = self.selector_map_sizes.pop(0)
            return dict.fromkeys(range(size))
        return self.selector_map


class FakeClientConfig:
    name = "Default"
    minimum_wait_page_load_time = 0.5
    wait_for_network_idle_page_load_time = 1.0
    wait_between_actions = 0.5
    system_prompt_additions = []


class Harness:
    """Handles a test uses to steer a run and inspect what happened."""

    def __init__(self):
        self.agents = []
        self.sessions = []
        self.register_result = True
        self.cleanup = AsyncMock()
        self.task_processor = MagicMock()
        self.updates = []

        def _update(task_id, payload):
            # Snapshot rather than store by reference: the caller reuses dicts,
            # and the ordering assertions below depend on point-in-time values.
            self.updates.append((task_id, dict(payload)))

        self.task_processor.update_task.side_effect = _update

    @property
    def agent(self):
        return self.agents[-1]

    @property
    def session(self):
        return self.sessions[-1]

    def statuses(self):
        return [payload.get("status") for _, payload in self.updates]


def loc(locator, type_, unique=True, valid=True, **extra):
    """One candidate locator.

    unique and valid are not decoration: the re-ranker drops any candidate
    missing either flag before scoring, so a fixture without them re-ranks an
    empty list and silently keeps the original winner.
    """
    return {"locator": locator, "type": type_, "unique": unique, "valid": valid, **extra}


def locator_metadata(element_id, best_locator, all_locators=None, found=True):
    """A custom-action metadata payload as registration.py publishes it."""
    return {
        "element_id": element_id,
        "found": found,
        "best_locator": best_locator,
        "all_locators": all_locators if all_locators is not None else [loc(best_locator, "id")],
    }


@pytest.fixture
def workflow_harness():
    """Substitute every external edge of run_unified_workflow.

    Yields a Harness. Defaults describe the common case — gemini provider,
    custom actions registering successfully, vision mode 'auto' — and each test
    overrides only the axis it is about.

    browser_use.llm.google and browser_use.browser.session are replaced with
    stub modules in sys.modules rather than patched in place. Importing the real
    browser_use.llm.google pulls google.genai -> mcp.types, which under coverage
    tracing dies with KeyError: 'pydantic.root_model' — pydantic's
    _get_caller_frame_info(depth=3) misreads the stack once the tracer adds
    frames. The rest of the suite never imports it, so this file would otherwise
    be the one place the whole run breaks under --cov. run_unified_workflow
    imports both lazily from inside the function, so a stub is all it ever sees;
    nothing here needs the real classes, since both are substituted anyway.
    """
    from browser_service.tasks import workflow as wf

    harness = Harness()

    def make_agent(**kwargs):
        agent = FakeAgent(**kwargs)
        harness.agents.append(agent)
        return agent

    def make_session(**kwargs):
        session = FakeSession(**kwargs)
        harness.sessions.append(session)
        return session

    session_stub = types.ModuleType("browser_use.browser.session")
    session_stub.BrowserSession = MagicMock(side_effect=make_session)
    google_stub = types.ModuleType("browser_use.llm.google")
    google_stub.ChatGoogle = MagicMock()
    harness.browser_session_cls = session_stub.BrowserSession
    harness.chat_google = google_stub.ChatGoogle

    fake_config = MagicMock()
    fake_config.headless = True
    fake_config.enable_custom_actions = True
    fake_config.agent_vision_mode = "auto"
    fake_config.locator.enable_element_verifier = False
    fake_config.llm.model_provider = "gemini"
    fake_config.llm.google_model = "gemini-2.5-flash"
    fake_config.llm.google_api_key = "test-key"

    with (
        patch.dict(
            sys.modules,
            {
                "browser_use.browser.session": session_stub,
                "browser_use.llm.google": google_stub,
            },
        ),
        patch.object(wf, "Agent", side_effect=make_agent),
        patch.object(wf, "config", fake_config),
        patch.object(
            wf, "register_custom_actions", side_effect=lambda *a, **k: harness.register_result
        ),
        patch.object(wf, "capture_session_pid", return_value=4242),
        patch.object(wf, "cleanup_browser_resources", harness.cleanup),
        patch.object(wf, "get_client_config", return_value=FakeClientConfig()),
        patch.object(wf, "build_workflow_prompt", return_value="WORKFLOW PROMPT"),
        patch.object(wf, "build_system_prompt", return_value="SYSTEM PROMPT"),
        patch.object(wf, "_nl_settings", None),
    ):
        harness.config = fake_config
        yield harness


def run_workflow(harness, elements=None, **kwargs):
    """Invoke process_workflow_task with harness defaults."""
    from browser_service.tasks.workflow import process_workflow_task

    elements = elements if elements is not None else [{"id": "elem_1", "description": "search box"}]
    params = {
        "task_id": "task-1",
        "elements": elements,
        "url": "https://example.test/search",
        "user_query": "find the search box",
        "session_config": {},
        "task_processor": harness.task_processor,
    }
    params.update(kwargs)
    process_workflow_task(**params)
    return harness


def arm(harness, steps, usage=None):
    """Pre-load the history the fake agent will return.

    The Agent is constructed inside the function under test, so its result has
    to be installed via the factory rather than up front.
    """
    from browser_service.tasks import workflow as wf

    original = wf.Agent.side_effect

    def make_and_arm(**kwargs):
        agent = original(**kwargs)
        agent.result = FakeHistory(steps, usage)
        return agent

    wf.Agent.side_effect = make_and_arm


class TestTaskLifecycle:
    """Tests for status transitions and the guard on task_processor."""

    def test_requires_task_processor(self):
        """Without a processor there is nothing to report to — fail before opening a browser."""
        from browser_service.tasks.workflow import process_workflow_task

        with pytest.raises(ValueError, match="task_processor"):
            process_workflow_task(
                task_id="t",
                elements=[],
                url="https://example.test",
                user_query="q",
                session_config={},
                task_processor=None,
            )

    def test_marks_running_then_completed(self, workflow_harness):
        """The task goes running before the browser opens and completed after results land."""
        arm(workflow_harness, [FakeStep([FakeActionResult(locator_metadata("elem_1", "id=q"))])])

        run_workflow(workflow_harness)

        assert workflow_harness.statuses() == ["running", "completed"]

    def test_completed_update_carries_results(self, workflow_harness):
        """The completed payload contains the results the poller will read."""
        arm(workflow_harness, [FakeStep([FakeActionResult(locator_metadata("elem_1", "id=q"))])])

        run_workflow(workflow_harness)

        _, completed = workflow_harness.updates[-1]
        assert completed["results"]["summary"]["successful"] == 1
        assert completed["results"]["results"][0]["best_locator"] == "id=q"


class TestResultExtraction:
    """Tests for pulling locator payloads out of custom-action metadata."""

    def test_extracts_locator_from_metadata(self, workflow_harness):
        """The primary path reads ActionResult.metadata, not the agent's text output."""
        arm(
            workflow_harness,
            [FakeStep([FakeActionResult(locator_metadata("elem_1", "id=search"))])],
        )

        run_workflow(workflow_harness)

        results = workflow_harness.updates[-1][1]["results"]
        assert results["success"] is True
        assert results["results"][0]["element_id"] == "elem_1"

    def test_all_requested_elements_found_reports_success(self, workflow_harness):
        """The success flag still means what it says when nothing is missing."""
        arm(
            workflow_harness,
            [
                FakeStep(
                    [
                        FakeActionResult(locator_metadata("elem_1", "id=search")),
                        FakeActionResult(locator_metadata("elem_2", "id=submit")),
                    ]
                )
            ],
        )

        run_workflow(
            workflow_harness,
            elements=[
                {"id": "elem_1", "description": "search box"},
                {"id": "elem_2", "description": "submit button"},
            ],
        )

        results = workflow_harness.updates[-1][1]["results"]
        assert results["success"] is True
        assert results["summary"]["successful"] == 2
        assert results["summary"]["failed"] == 0

    def test_silently_dropped_element_reports_failure(self, workflow_harness):
        """An element the agent never reported is a missing locator, not a success.

        When the agent never calls find_unique_locator for elem_2 it emits no
        metadata for it, so extraction produces no entry. The element is backfilled
        as found=False and `success` is measured against the requested element ids,
        so half the locators missing reports success False — matching the summary,
        which already carried the truth (total_elements 2, successful 1).
        """
        arm(
            workflow_harness,
            [FakeStep([FakeActionResult(locator_metadata("elem_1", "id=search"))])],
        )

        run_workflow(
            workflow_harness,
            elements=[
                {"id": "elem_1", "description": "search box"},
                {"id": "elem_2", "description": "submit button"},
            ],
        )

        results = workflow_harness.updates[-1][1]["results"]
        assert results["summary"]["total_elements"] == 2
        assert results["summary"]["successful"] == 1
        assert results["summary"]["success_rate"] == 0.5
        assert results["summary"]["failed"] == 1
        assert results["success"] is False
        dropped = [r for r in results["results"] if r["element_id"] == "elem_2"]
        assert dropped and dropped[0]["found"] is False

    def test_not_found_payload_reason_is_preserved(self, workflow_harness):
        """The engine's own diagnosis survives into the emitted result.

        The rejected payload is the only place the reason exists — the backfill
        would otherwise report a generic 'no result' for an element the agent
        diagnosed precisely.
        """
        rejected = {
            "element_id": "elem_2",
            "found": False,
            "error": "Semantic mismatch: expected 'Submit'",
            "error_type": "SemanticMismatch",
            "semantic_match": False,
        }
        arm(
            workflow_harness,
            [
                FakeStep(
                    [
                        FakeActionResult(locator_metadata("elem_1", "id=search")),
                        FakeActionResult(rejected),
                    ]
                )
            ],
        )

        run_workflow(
            workflow_harness,
            elements=[
                {"id": "elem_1", "description": "search box"},
                {"id": "elem_2", "description": "submit button"},
            ],
        )

        results = workflow_harness.updates[-1][1]["results"]
        entry = next(r for r in results["results"] if r["element_id"] == "elem_2")
        assert entry["found"] is False
        assert entry["error"] == "Semantic mismatch: expected 'Submit'"
        assert entry["error_type"] == "SemanticMismatch"
        assert entry["semantic_match"] is False
        # The request's own description stands; the payload cannot rewrite it.
        assert entry["description"] == "submit button"

    @staticmethod
    def _final_record(harness, payloads):
        arm(harness, [FakeStep([FakeActionResult(p) for p in payloads])])
        run_workflow(harness, elements=[{"id": "elem_2", "description": "submit button"}])
        return harness.updates[-1][1]["results"]["results"][0]

    def test_refusal_does_not_replace_an_earlier_rejection(self, workflow_harness):
        """bs #72 follow-up: a later "named no element" refusal must not erase a real rejection."""
        rejected = {
            "element_id": "elem_2",
            "found": False,
            "error": "Semantic mismatch: expected 'Submit'",
            "error_type": "SemanticMismatch",
        }
        refusal = {
            "element_id": "elem_2",
            "found": False,
            "error": "named no element",
            "error_type": "NoElementEvidence",
            "evidence": "none",
        }
        entry = self._final_record(workflow_harness, [rejected, refusal])
        assert entry["error"] == "Semantic mismatch: expected 'Submit'"
        assert entry["error_type"] == "SemanticMismatch"
        assert "evidence" not in entry

    def test_refusal_keeps_earlier_rejection_when_another_element_is_found(self, workflow_harness):
        """The rule holds for one element while another one is found."""
        rejected = {"element_id": "elem_2", "found": False, "error": "Semantic mismatch"}
        refusal = {
            "element_id": "elem_2",
            "found": False,
            "error": "named no element",
            "evidence": "none",
        }
        arm(
            workflow_harness,
            [
                FakeStep(
                    [
                        FakeActionResult(locator_metadata("elem_1", "id=search")),
                        FakeActionResult(rejected),
                        FakeActionResult(refusal),
                    ]
                )
            ],
        )
        run_workflow(
            workflow_harness,
            elements=[
                {"id": "elem_1", "description": "search box"},
                {"id": "elem_2", "description": "submit button"},
            ],
        )
        results = workflow_harness.updates[-1][1]["results"]["results"]
        entry = next(r for r in results if r["element_id"] == "elem_2")
        assert entry["error"] == "Semantic mismatch"
        assert "evidence" not in entry

    def test_evidenced_rejection_replaces_an_earlier_refusal(self, workflow_harness):
        refusal = {
            "element_id": "elem_2",
            "found": False,
            "error": "named no element",
            "evidence": "none",
        }
        rejected = {"element_id": "elem_2", "found": False, "error": "Semantic mismatch"}
        entry = self._final_record(workflow_harness, [refusal, rejected])
        assert entry["error"] == "Semantic mismatch"
        assert "evidence" not in entry

    def test_second_refusal_keeps_the_refusal_marker(self, workflow_harness):
        """The retry cap hands the workflow a second refusal: still "nothing was checked"."""
        refusal = {
            "element_id": "elem_2",
            "found": False,
            "error": "named no element",
            "evidence": "none",
        }
        entry = self._final_record(workflow_harness, [refusal, dict(refusal)])
        assert entry["evidence"] == "none"

    def test_refusal_alone_carries_the_refusal_marker(self, workflow_harness):
        refusal = {
            "element_id": "elem_2",
            "found": False,
            "error": "named no element",
            "evidence": "none",
        }
        entry = self._final_record(workflow_harness, [refusal])
        assert entry["evidence"] == "none"

    OPTION_REFUSAL = {
        "element_id": "elem_2",
        "found": False,
        "best_locator": None,
        "error": "option not shown in the list the click opened",
        "record_tier": "option_missing",
    }

    def test_option_refusal_keeps_its_metadata(self, workflow_harness):
        entry = self._final_record(workflow_harness, [self.OPTION_REFUSAL])
        assert entry["found"] is False and entry["record_tier"] == "option_missing"
        assert entry["error"] == "option not shown in the list the click opened"

    def test_refusal_not_replaced_by_retry(self, workflow_harness):
        """The retry's locator call still returns found: the refusal stands (primary path)."""
        retry = locator_metadata("elem_2", "id=ship")
        entry = self._final_record(workflow_harness, [self.OPTION_REFUSAL, retry])
        assert entry["found"] is False and entry["record_tier"] == "option_missing"

    def test_disabled_refusal_not_replaced_by_retry(self, workflow_harness):
        """An option_disabled refusal is final too, like option_missing."""
        disabled = dict(
            self.OPTION_REFUSAL, error="option is disabled", record_tier="option_disabled"
        )
        retry = locator_metadata("elem_2", "id=ship")
        entry = self._final_record(workflow_harness, [disabled, retry])
        assert entry["found"] is False and entry["record_tier"] == "option_disabled"
        assert entry["error"] == "option is disabled"

    def test_refusal_not_replaced_by_a_later_rejection(self, workflow_harness):
        later = {"element_id": "elem_2", "found": False, "error": "Semantic mismatch"}
        entry = self._final_record(workflow_harness, [self.OPTION_REFUSAL, later])
        assert entry["record_tier"] == "option_missing"
        assert entry["error"] == "option not shown in the list the click opened"

    def test_what_a_refusal_stands_against(self):
        """The rule itself, one payload at a time."""
        from browser_service.tasks.workflow import _refusal_stands

        rejected = {"elem_2": dict(self.OPTION_REFUSAL)}
        assert _refusal_stands(rejected, "elem_2", locator_metadata("elem_2", "id=ship"))
        assert _refusal_stands(rejected, "elem_2", {"element_id": "elem_2", "found": False})
        assert not _refusal_stands(
            rejected, "elem_2", dict(self.OPTION_REFUSAL)
        )  # a refusal may replace
        assert not _refusal_stands(rejected, "elem_3", locator_metadata("elem_3", "id=x"))
        assert not _refusal_stands(
            {"elem_2": {"found": False}}, "elem_2", locator_metadata("elem_2", "id=x")
        )

    def test_found_still_replaced_by_found(self, workflow_harness):
        """Today's replace rule is unchanged: a found result with record fields, then a retry."""
        first = dict(locator_metadata("elem_2", "id=first"), option_locator='role=option[name="A"]')
        second = locator_metadata("elem_2", "id=second")
        entry = self._final_record(workflow_harness, [first, second])
        assert entry["best_locator"] == "id=second" and "option_locator" not in entry

    def test_failed_element_contributes_no_approach_metrics(self, workflow_harness):
        """element_approach_metrics stays what it has always been: located elements.

        The consuming chart buckets each entry by fallback_depth to show which
        strategy tier resolved it. A failure stamps depth 7 without having
        resolved anything, so it must not enter that series.
        """
        arm(
            workflow_harness,
            [
                FakeStep(
                    [
                        FakeActionResult(
                            {
                                "element_id": "elem_1",
                                "found": False,
                                "error": "coordinates landed on BODY",
                                "approach_metrics": {
                                    "locator_approach": "coordinate_fallback",
                                    "fallback_depth": 7,
                                    "success": False,
                                },
                            }
                        )
                    ]
                )
            ],
        )

        run_workflow(workflow_harness)

        results = workflow_harness.updates[-1][1]["results"]
        assert results["results"][0]["error"] == "coordinates landed on BODY"
        assert "approach_metrics" not in results["results"][0]
        assert results["summary"]["element_approach_metrics"] == []

    def test_failed_element_does_not_claim_custom_action_usage(self, workflow_harness):
        """A backfilled failure must not count as a custom-action success.

        metrics.custom_action_used is not decoration: the NL backend's tool
        tallies it to report how many elements the
        custom-action path resolved. Stamping it from the custom_actions_enabled
        FLAG rather than from what happened made every failure increment that
        tally — a 2-element run resolving 1 reported 2 uses. Same class of bug
        as test_failed_element_contributes_no_approach_metrics, other counter.
        """
        arm(
            workflow_harness,
            [FakeStep([FakeActionResult(locator_metadata("elem_1", "id=search"))])],
        )

        run_workflow(
            workflow_harness,
            elements=[
                {"id": "elem_1", "description": "search box"},
                {"id": "elem_2", "description": "submit button"},
            ],
        )

        results = workflow_harness.updates[-1][1]["results"]["results"]
        by_id = {r["element_id"]: r for r in results}
        assert by_id["elem_1"]["metrics"]["custom_action_used"] is True
        assert by_id["elem_2"]["metrics"]["custom_action_used"] is False
        # The tally both consumers compute must match the elements resolved.
        tallied = sum(1 for r in results if r.get("metrics", {}).get("custom_action_used"))
        assert tallied == 1

    def test_rejected_payload_metrics_do_not_win_over_the_backfill(self, workflow_harness):
        """A rejected payload's own `metrics` must not overwrite the backfill's.

        The backfill stamps metrics.custom_action_used=False for a failed
        element — it resolved nothing. `record.update(rejected)` overlays the
        engine's diagnosis, but a stray metrics dict on the payload must not
        ride along and re-inflate the custom-action tally. Same counter as
        test_failed_element_does_not_claim_custom_action_usage, other door.
        """
        rejected = {
            "element_id": "elem_2",
            "found": False,
            "error": "Semantic mismatch",
            "metrics": {"custom_action_used": True},
        }
        arm(
            workflow_harness,
            [
                FakeStep(
                    [
                        FakeActionResult(locator_metadata("elem_1", "id=search")),
                        FakeActionResult(rejected),
                    ]
                )
            ],
        )

        run_workflow(
            workflow_harness,
            elements=[
                {"id": "elem_1", "description": "search box"},
                {"id": "elem_2", "description": "submit button"},
            ],
        )

        results = workflow_harness.updates[-1][1]["results"]["results"]
        by_id = {r["element_id"]: r for r in results}
        assert by_id["elem_2"]["found"] is False
        assert by_id["elem_2"]["metrics"]["custom_action_used"] is False
        tallied = sum(1 for r in results if r.get("metrics", {}).get("custom_action_used"))
        assert tallied == 1

    def test_unreported_element_gets_the_generic_reason(self, workflow_harness):
        """No payload means no diagnosis to preserve — say exactly that."""
        arm(
            workflow_harness,
            [FakeStep([FakeActionResult(locator_metadata("elem_1", "id=search"))])],
        )

        run_workflow(
            workflow_harness,
            elements=[
                {"id": "elem_1", "description": "search box"},
                {"id": "elem_2", "description": "submit button"},
            ],
        )

        results = workflow_harness.updates[-1][1]["results"]
        entry = next(r for r in results["results"] if r["element_id"] == "elem_2")
        assert entry["error"] == "No locator reported by the agent"

    def test_found_payload_without_locator_is_a_failure(self, workflow_harness):
        """found=True with no best_locator is rejected — and must not count as found.

        The extractor's gate requires both, so such a payload is dropped. It has
        to come back as failed, never as a found entry that carries no locator.
        """
        arm(
            workflow_harness,
            [
                FakeStep(
                    [
                        FakeActionResult(
                            {"element_id": "elem_1", "found": True, "error": "locator went missing"}
                        )
                    ]
                )
            ],
        )

        run_workflow(workflow_harness)

        results = workflow_harness.updates[-1][1]["results"]
        assert results["success"] is False
        assert results["summary"]["successful"] == 0
        assert results["results"][0]["found"] is False
        assert results["results"][0]["error"] == "locator went missing"

    def test_later_success_wins_over_an_earlier_failure(self, workflow_harness):
        """A retry that succeeds must not be overwritten by the failure before it."""
        arm(
            workflow_harness,
            [
                FakeStep(
                    [FakeActionResult({"element_id": "elem_1", "found": False, "error": "no dice"})]
                ),
                FakeStep([FakeActionResult(locator_metadata("elem_1", "id=search"))]),
            ],
        )

        run_workflow(workflow_harness)

        results = workflow_harness.updates[-1][1]["results"]
        assert results["success"] is True
        assert len(results["results"]) == 1
        assert results["results"][0]["found"] is True
        assert results["results"][0]["best_locator"] == "id=search"
        assert "error" not in results["results"][0]

    def test_failure_after_a_success_does_not_undo_it(self, workflow_harness):
        """The reverse order: a late failure must not displace a locator already found."""
        arm(
            workflow_harness,
            [
                FakeStep([FakeActionResult(locator_metadata("elem_1", "id=search"))]),
                FakeStep(
                    [FakeActionResult({"element_id": "elem_1", "found": False, "error": "no dice"})]
                ),
            ],
        )

        run_workflow(workflow_harness)

        results = workflow_harness.updates[-1][1]["results"]
        assert results["success"] is True
        assert len(results["results"]) == 1
        assert results["results"][0]["best_locator"] == "id=search"

    def test_found_false_payload_is_counted_as_failed(self, workflow_harness):
        """An explicit not-found report becomes a failed result, not a dropped one.

        The extractor only records metadata with found truthy, so an element the
        agent explicitly reports as not found leaves results_list untouched. The
        backfill puts it back as found=False, so it is counted as failed and the
        workflow reports success False.
        """
        arm(
            workflow_harness,
            [
                FakeStep(
                    [
                        FakeActionResult(locator_metadata("elem_1", "id=search")),
                        FakeActionResult(locator_metadata("elem_2", "id=submit", found=False)),
                    ]
                )
            ],
        )

        run_workflow(
            workflow_harness,
            elements=[
                {"id": "elem_1", "description": "search box"},
                {"id": "elem_2", "description": "submit button"},
            ],
        )

        results = workflow_harness.updates[-1][1]["results"]
        assert [r["element_id"] for r in results["results"]] == ["elem_1", "elem_2"]
        assert results["summary"]["failed"] == 1
        assert results["success"] is False

    def test_unrequested_element_does_not_cover_a_missing_one(self, workflow_harness):
        """success is measured per requested id, not by counting found entries.

        An agent that reports a locator for an id nobody asked for must not let
        that entry stand in for a requested element it never found — a count
        comparison would call this run a success.
        """
        arm(
            workflow_harness,
            [
                FakeStep(
                    [
                        FakeActionResult(locator_metadata("elem_1", "id=search")),
                        FakeActionResult(locator_metadata("elem_99", "id=stray")),
                    ]
                )
            ],
        )

        run_workflow(
            workflow_harness,
            elements=[
                {"id": "elem_1", "description": "search box"},
                {"id": "elem_2", "description": "submit button"},
            ],
        )

        results = workflow_harness.updates[-1][1]["results"]
        assert results["success"] is False

    def test_no_results_at_all_is_a_failure(self, workflow_harness):
        """Zero extracted results: every requested element comes back as failed."""
        arm(workflow_harness, [FakeStep([FakeActionResult(None)])])

        run_workflow(
            workflow_harness,
            elements=[
                {"id": "elem_1", "description": "search box"},
                {"id": "elem_2", "description": "submit button"},
            ],
        )

        results = workflow_harness.updates[-1][1]["results"]
        assert results["success"] is False
        assert [r["element_id"] for r in results["results"]] == ["elem_1", "elem_2"]
        assert all(r["found"] is False for r in results["results"])
        assert results["summary"]["failed"] == 2

    def test_ignores_action_results_without_metadata(self, workflow_harness):
        """Native browser-use actions carry no metadata and must not become results."""
        arm(
            workflow_harness,
            [
                FakeStep([FakeActionResult(None)]),
                FakeStep([FakeActionResult(locator_metadata("elem_1", "id=q"))]),
            ],
        )

        run_workflow(workflow_harness)

        assert len(workflow_harness.updates[-1][1]["results"]["results"]) == 1


def _claim(element_id):
    """An answer the model made up: every field a real one of find_unique_locator holds."""
    return {
        "element_id": element_id,
        "found": True,
        "best_locator": "id=never-checked",
        "element_info": {"id": "never-checked"},
        "locators": [{"type": "id", "locator": "id=never-checked", "validated": True, "count": 1}],
    }


def _history(done_text, *metadata):
    """browser-use's own history: a call per ``metadata``, then done(``done_text``)."""
    from browser_use.agent.views import ActionResult, AgentHistory, AgentHistoryList
    from browser_use.browser.views import BrowserStateHistory

    results = [ActionResult(extracted_content="x", metadata=m) for m in metadata]
    results.append(ActionResult(is_done=True, success=True, extracted_content=done_text))
    state = BrowserStateHistory(
        url="u", title="t", tabs=[], interacted_element=[None], screenshot_path=None
    )
    return AgentHistoryList(
        history=[AgentHistory(model_output=None, result=results, state=state)], usage=None
    )


class TestWhatDoneSaysIsNoResult:
    """The model's own words in done() ship nothing: only a call of find_unique_locator does."""

    TWO = [
        {"id": "elem_1", "description": "search box"},
        {"id": "elem_2", "description": "submit button"},
    ]

    @staticmethod
    def _run(harness, history, elements):
        from browser_service.tasks import workflow as wf

        original = wf.Agent.side_effect

        def make(**kwargs):
            agent = original(**kwargs)
            agent.result = history
            return agent

        wf.Agent.side_effect = make
        run_workflow(harness, elements=elements)
        results = harness.updates[-1][1]["results"]
        assert "error" not in results  # the run itself did not fail
        assert "never-checked" not in repr(results)
        return results

    @pytest.mark.parametrize(
        "text",
        [
            json.dumps({"elements_found": [_claim("elem_1"), _claim("elem_2")]}),
            f"Result: {json.dumps(_claim('elem_1'))}\nResult: {json.dumps(_claim('elem_2'))}",
            f"All done: {_claim('elem_1')} and {_claim('elem_2')}",
        ],
        ids=["json", "result-lines", "prose"],
    )
    def test_a_made_up_answer_in_text(self, workflow_harness, text):
        results = self._run(workflow_harness, _history(text), self.TWO)
        assert [(r["element_id"], r["found"], r["error"]) for r in results["results"]] == [
            ("elem_1", False, "No locator reported by the agent"),
            ("elem_2", False, "No locator reported by the agent"),
        ]
        assert results["success"] is False and results["summary"]["failed"] == 2

    def test_a_made_up_answer_as_a_dict(self, workflow_harness):
        history = FakeHistory([FakeStep([types.SimpleNamespace(result=_claim("elem_1"))])])
        history.history[0].state = types.SimpleNamespace(tool_results=[_claim("elem_1")])
        history.all_results = [types.SimpleNamespace(result=_claim("elem_1"))]
        results = self._run(workflow_harness, history, self.TWO)
        assert [(r["found"], bool(r["error"])) for r in results["results"]] == [(False, True)] * 2

    def test_the_real_result_ships_and_the_made_up_one_does_not(self, workflow_harness):
        text = json.dumps({"elements_found": [_claim("elem_1"), _claim("elem_2")]})
        real = locator_metadata("elem_1", "id=search")
        results = self._run(workflow_harness, _history(text, real), self.TWO)
        shipped = [(r["found"], r.get("best_locator")) for r in results["results"]]
        assert shipped == [(True, "id=search"), (False, None)]

    def test_the_reason_of_a_rejection_outlives_a_made_up_answer(self, workflow_harness):
        refused = {"element_id": "elem_1", "found": False, "error": "not the element"}
        results = self._run(
            workflow_harness, _history(json.dumps(_claim("elem_1")), refused), self.TWO[:1]
        )
        assert [(r["found"], r["error"]) for r in results["results"]] == [
            (False, "not the element")
        ]


class TestReranking:
    """Tests for the post-process re-rank that decides the emitted best_locator."""

    def test_promotes_id_over_xpath(self, workflow_harness):
        """A volatile xpath must not stay the winner when a stable id is available."""
        arm(
            workflow_harness,
            [
                FakeStep(
                    [
                        FakeActionResult(
                            locator_metadata(
                                "elem_1",
                                "xpath=//div[3]/input",
                                all_locators=[
                                    loc("xpath=//div[3]/input", "xpath"),
                                    loc("id=search", "id"),
                                ],
                            )
                        )
                    ]
                )
            ],
        )

        run_workflow(workflow_harness)

        result = workflow_harness.updates[-1][1]["results"]["results"][0]
        assert result["best_locator"] == "id=search"
        assert result["all_locators"][0]["locator"] == "id=search"

    # F1: a swap flags came_back only on an element the test READS. The action reaches
    # commit_reranked_winner from the workflow's own elements list, at both call sites.

    @staticmethod
    def _swap_by_reranker(harness, action):
        """elem_1 swaps xpath -> id in the re-ranker (both candidates unique + valid)."""
        arm(
            harness,
            [
                FakeStep(
                    [
                        FakeActionResult(
                            locator_metadata(
                                "elem_1",
                                "xpath=//div[3]/input",
                                all_locators=[
                                    loc("xpath=//div[3]/input", "xpath"),
                                    loc("id=search", "id"),
                                ],
                            )
                        )
                    ]
                )
            ],
        )
        run_workflow(
            harness, elements=[{"id": "elem_1", "description": "the box", "action": action}]
        )
        result = harness.updates[-1][1]["results"]["results"][0]
        assert result["best_locator"] == "id=search"  # the swap really happened
        return result

    @staticmethod
    def _swap_by_forced_id(harness, action):
        """elem_1 swaps xpath -> id in the priority-violation forcer: no candidate is
        unique, so the re-ranker skips it, and the element's own id then forces the swap."""
        md = locator_metadata(
            "elem_1",
            "xpath=//div[3]/input",
            all_locators=[
                loc("xpath=//div[3]/input", "xpath", unique=False),
                loc("id=search", "id", unique=False),
            ],
        )
        md["element_info"] = {"id": "search"}
        arm(harness, [FakeStep([FakeActionResult(md)])])
        run_workflow(
            harness, elements=[{"id": "elem_1", "description": "the box", "action": action}]
        )
        result = harness.updates[-1][1]["results"]["results"][0]
        assert result["best_locator"] == "id=search"  # the swap really happened
        return result

    def test_reranker_swap_on_a_click_element_carries_no_came_back(self, workflow_harness):
        assert "came_back" not in self._swap_by_reranker(workflow_harness, "click")

    def test_reranker_swap_on_a_read_element_flags_came_back(self, workflow_harness):
        assert self._swap_by_reranker(workflow_harness, "get_text")["came_back"] is True

    def test_forced_id_swap_on_a_click_element_carries_no_came_back(self, workflow_harness):
        assert "came_back" not in self._swap_by_forced_id(workflow_harness, "click")

    def test_forced_id_swap_on_a_read_element_flags_came_back(self, workflow_harness):
        assert self._swap_by_forced_id(workflow_harness, "get_text")["came_back"] is True

    def test_swap_on_an_element_without_an_action_is_still_flagged(self, workflow_harness):
        # a spec with no action key (or no spec at all) -> the fail-safe flag, as before
        arm(
            workflow_harness,
            [
                FakeStep(
                    [
                        FakeActionResult(
                            locator_metadata(
                                "elem_1",
                                "xpath=//div[3]/input",
                                all_locators=[
                                    loc("xpath=//div[3]/input", "xpath"),
                                    loc("id=search", "id"),
                                ],
                            )
                        )
                    ]
                )
            ],
        )
        run_workflow(workflow_harness)  # default element: no "action" key
        result = workflow_harness.updates[-1][1]["results"]["results"][0]
        assert result["best_locator"] == "id=search"
        assert result["came_back"] is True


class TestIdPriorityCheck:
    """The id-priority check asks 'is the best locator an id' after stripping the frame hop."""

    FRAME = 'iframe[id="app-frame"]'

    @staticmethod
    def _check(harness, caplog, md):
        arm(harness, [FakeStep([FakeActionResult(md)])])
        with caplog.at_level(logging.INFO):
            run_workflow(
                harness, elements=[{"id": "elem_1", "description": "x", "action": "click"}]
            )
        result = harness.updates[-1][1]["results"]["results"][0]
        return result, [r.getMessage() for r in caplog.records]

    def test_framed_id_best_is_an_id(self, workflow_harness, caplog):
        best = f"{self.FRAME} >>> #search"
        md = locator_metadata("elem_1", best, all_locators=[loc(best, "id")])
        md["element_info"] = {"id": "search"}
        md["iframe_context"] = self.FRAME

        result, messages = self._check(workflow_harness, caplog, md)

        assert not any("PRIORITY VIOLATION" in m or "CRITICAL" in m for m in messages)
        assert any("Validation passed" in m for m in messages)
        assert result["best_locator"] == best

    def test_framed_xpath_best_with_an_id_still_logs_the_violation(self, workflow_harness, caplog):
        best = f"{self.FRAME} >>> xpath=//div[3]/input"
        md = locator_metadata("elem_1", best, all_locators=[loc(best, "xpath")])
        md["element_info"] = {"id": "search"}
        md["iframe_context"] = self.FRAME

        _, messages = self._check(workflow_harness, caplog, md)

        assert any("PRIORITY VIOLATION" in m for m in messages)

    def test_top_level_text_best_holding_a_frame_separator_is_forced_to_the_id(
        self, workflow_harness, caplog
    ):
        best = 'text="Go >>> #2"'
        md = locator_metadata(
            "elem_1",
            best,
            all_locators=[loc(best, "text", unique=False), loc("id=go2", "id", unique=False)],
        )
        md["element_info"] = {"id": "go2"}

        result, messages = self._check(workflow_harness, caplog, md)

        assert result["best_locator"] == "id=go2"
        assert any("Forcing ID locator: id=go2" in m for m in messages)


async def _hidden_select_pick() -> dict:
    """A real select step on the record tier's ``hiddennext`` page (Chosen: a display:none select with a stable id,
    its widget div#ship_chosen beside it): the select's result, as the dropdown handler gives it, after the record
    tier chose through the widget."""
    from playwright.async_api import async_playwright

    from browser_service.agent.record_tier import apply_record_result
    from browser_service.agent.registration import _do_interaction

    page_file = FIXTURES_DIR / "record_tier_dropdowns.html"
    entries = [
        loc("id=ship", "id", stability="stable"),
        loc('[id="ship"]', "css", stability="stable"),
    ]
    result = locator_metadata("elem_1", "id=ship", all_locators=entries)
    result.update(
        element_info={"tagName": "select", "id": "ship"},
        element_type="dropdown",
        dropdown_framework="native",
        select_id="ship",
    )
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        try:
            page = await browser.new_page()
            await page.goto(page_file.resolve().as_uri() + "?shape=hiddennext", wait_until="load")
            record_out: dict = {"read_listed": ["id=ship", '[id="ship"]']}
            specs = {"elem_1": {"action": "select", "value": "Germany"}}
            await _do_interaction(
                None, page, "id=ship", "elem_1", None, specs, set(), record_out=record_out
            )
            await apply_record_result(result, record_out, page, page.locator("id=ship"))
        finally:
            await browser.close()
    return result


class TestHiddenSelectWidget:
    """A hidden select chosen through its widget is described by the widget: the re-rank and the id forcer, which
    read only all_locators and element_info, never put the select's stable id back."""

    @pytest.mark.integration
    def test_hidden_select_widget_survives_rerank_and_id_forcing(self, workflow_harness, caplog):
        md = asyncio.run(_hidden_select_pick())
        assert md["best_locator"] == "id=ship_chosen" and md["read_locator"]  # the route ran
        arm(workflow_harness, [FakeStep([FakeActionResult(md)])])

        with caplog.at_level(logging.INFO):
            run_workflow(
                workflow_harness,
                elements=[
                    {
                        "id": "elem_1",
                        "description": "country",
                        "action": "select",
                        "value": "Germany",
                    }
                ],
            )

        result = workflow_harness.updates[-1][1]["results"]["results"][0]
        messages = [r.getMessage() for r in caplog.records]
        assert not any("PRIORITY VIOLATION" in m or "CRITICAL" in m for m in messages)
        assert result["best_locator"] == "id=ship_chosen"
        assert result["all_locators"][0]["locator"] == "id=ship_chosen"
        assert result["element_info"]["id"] == "ship_chosen"


class TestAgentConfiguration:
    """Tests for how the Agent and session are constructed."""

    def test_max_steps_scales_with_elements(self, workflow_harness):
        """Budget is navigate + 6/element + done + buffer; too low and the agent truncates."""
        arm(workflow_harness, [])

        run_workflow(
            workflow_harness,
            elements=[{"id": f"elem_{i}", "description": "x"} for i in range(3)],
        )

        assert workflow_harness.agent.run_calls == [1 + 3 * 6 + 1 + 8]

    @pytest.mark.parametrize(
        "thens, loops",
        [
            ([["press Enter"], ["click it again", "go back"], []], 0),
            ([['click it again until the month shows "May"', "go back"], [], []], 1),
            ([['click it again until a shows "1"'], ['click it again until b shows "2"'], None], 2),
            (
                [
                    ['click it again until a shows "1"', 'click it again until b shows "2"'],
                    ['click it again until c shows "3"'],
                    [],
                ],
                3,
            ),
            ([["click it again until it works"], "click it again until a", [7]], 0),
            # a step back has no steps of its own: the buffer holds eight when every element uses all six
            (
                [
                    ['type "click it again until" into it', "press Enter"],
                    ["click elem_0 again"],
                    [],
                ],
                0,
            ),
        ],
        ids=["no-loop", "one", "two", "two-on-one-element", "no-known-step", "back"],
    )
    def test_a_loop_of_clicks_has_its_own_steps(self, workflow_harness, thens, loops):
        arm(workflow_harness, [])

        run_workflow(
            workflow_harness,
            elements=[
                {"id": f"elem_{i}", "description": "x", "action": "click", "then": then}
                for i, then in enumerate(thens)
            ],
        )

        assert workflow_harness.agent.run_calls == [1 + 3 * 6 + 1 + 8 + loops * UNTIL_CLICKS]

    def test_viewport_is_pinned(self, workflow_harness):
        """Vision coordinates only match Playwright's if the viewport is fixed."""
        arm(workflow_harness, [])

        run_workflow(workflow_harness)

        kwargs = workflow_harness.session.init_kwargs
        assert kwargs["viewport"] == {"width": 1920, "height": 1080}
        assert kwargs["no_viewport"] is False

    def test_auto_vision_excludes_screenshot_action(self, workflow_harness):
        """In 'auto' the screenshot action is dropped so its schema tokens are not paid."""
        workflow_harness.config.agent_vision_mode = "auto"
        arm(workflow_harness, [])

        run_workflow(workflow_harness)

        assert workflow_harness.agent.init_kwargs["use_vision"] == "auto"
        assert "screenshot" in workflow_harness.agent.tools.excluded

    def test_vision_on_keeps_screenshot_action(self, workflow_harness):
        """The 'on' escape hatch keeps full vision and the action in the schema."""
        workflow_harness.config.agent_vision_mode = "on"
        arm(workflow_harness, [])

        run_workflow(workflow_harness)

        assert workflow_harness.agent.init_kwargs["use_vision"] is True
        assert "screenshot" not in workflow_harness.agent.tools.excluded


class TestCustomActionRegistration:
    """Without our tool there is no run; the switch that once turned it off does nothing."""

    def test_a_failed_registration_fails_the_run_before_the_agent_starts(
        self, workflow_harness, caplog
    ):
        workflow_harness.register_result = False

        run_workflow(
            workflow_harness,
            elements=[
                {"id": "elem_1", "description": "search box"},
                {"id": "elem_2", "description": "submit button"},
            ],
        )

        assert workflow_harness.agent.run_calls == []  # no step, so no token
        assert workflow_harness.statuses() == ["running", "completed"]
        results = workflow_harness.updates[-1][1]["results"]
        assert results["success"] is False and results["summary"]["failed"] == 2
        assert "registration failed" in results["error"]
        assert results["results"] == []  # nobody looked: NLRF then says "could not be checked"
        logged = [r for r in caplog.records if r.levelno == logging.ERROR]
        assert any(results["error"] in r.getMessage() for r in logged)
        workflow_harness.cleanup.assert_awaited_once()

    @pytest.mark.parametrize(
        "asked, env, warnings",
        [(None, True, 0), (True, True, 0), (False, True, 1), (None, False, 1), (True, False, 0)],
    )
    def test_the_old_switch_is_accepted_and_ignored(
        self, workflow_harness, caplog, asked, env, warnings
    ):
        workflow_harness.config.enable_custom_actions = env
        arm(workflow_harness, [FakeStep([FakeActionResult(locator_metadata("elem_1", "id=q"))])])

        run_workflow(workflow_harness, enable_custom_actions=asked)

        results = workflow_harness.updates[-1][1]["results"]
        assert results["success"] is True
        assert results["summary"]["custom_actions_enabled"] is True
        said = [r for r in caplog.records if "enable_custom_actions" in r.getMessage()]
        assert [r.levelno for r in said] == [logging.WARNING] * warnings

    def test_secrets_reach_registration(self, workflow_harness):
        """The request's secrets map is handed to register_custom_actions, never to Agent."""
        from browser_service.tasks import workflow as wf

        arm(workflow_harness, [])

        with patch.object(wf, "register_custom_actions", return_value=True) as register:
            run_workflow(workflow_harness, secrets={"PW": "x-made-up-1"})

        assert register.call_args.kwargs["secrets"] == {"PW": "x-made-up-1"}

    @pytest.mark.parametrize("url", ["https://a.test/x?q=1", " a.test/x?q=1 "])
    def test_the_plans_page_is_opened_by_our_code(self, workflow_harness, url):
        """The plan's address as it is, before the model's first answer, and the prompt names the same.
        browser-use's own guess at an address in the task text stays off: the wording must not decide."""
        from browser_service.tasks import workflow as wf

        arm(workflow_harness, [])
        run_workflow(workflow_harness, url=url)
        kwargs = workflow_harness.agent.init_kwargs
        assert kwargs["directly_open_url"] is False
        same = "https://a.test/x?q=1"
        assert kwargs["initial_actions"] == [{"navigate": {"url": same, "new_tab": False}}]
        assert wf.build_workflow_prompt.call_args.kwargs["url"] == same

    @pytest.mark.parametrize(
        "url, others_too",
        [
            ("https://a.test/try?filename=part_of_a_long_name&b=%26", True),
            ("https://a.test/#/a/route/of/an/app/that/is/long?q=1", True),
            ("https://a.test/a/very/long/path/without/any/query/at/all", False),
            ("https://a.test/x?q=1", False),
        ],
    )
    def test_the_model_reads_the_plans_address_whole(self, workflow_harness, url, others_too):
        """browser-use's own cut (25 characters after ? or #) stays for a plan it does not hurt."""
        from browser_use import Agent

        arm(workflow_harness, [])
        run_workflow(workflow_harness, url=url)
        limit = workflow_harness.agent.init_kwargs["_url_shortening_limit"]
        given = types.SimpleNamespace(_url_shortening_limit=limit)
        assert Agent._replace_urls_in_text(given, f"open: {url}\nnext") == (
            f"open: {url}\nnext",
            {},
        )
        assert (limit > 25) == others_too

    def test_the_model_reads_a_later_address_whole(self, workflow_harness):
        """An address the plan opens later is typed by the model, from the prompt's own line."""
        from browser_use import Agent

        from browser_service.prompts import build_workflow_prompt

        later = "https://b.test/try?filename=part_of_a_very_long_name&b=%26"
        elements = [
            {"id": "elem_1", "description": "box", "navigate_before": None},
            {"id": "elem_2", "description": "box", "navigate_before": later},
        ]
        arm(workflow_harness, [])
        run_workflow(workflow_harness, elements=elements, url="https://a.test/")
        limit = workflow_harness.agent.init_kwargs["_url_shortening_limit"]
        given = types.SimpleNamespace(_url_shortening_limit=limit)
        prompt = build_workflow_prompt("q", "https://a.test/", elements)
        assert f"Then navigate to {later}\n" in Agent._replace_urls_in_text(given, prompt)[0]

    def test_the_agent_reads_the_whole_page_list(self, workflow_harness):
        """The list is changed before the agent is made; its length goes to the agent."""
        from browser_service.agent import page_list
        from browser_service.tasks import workflow as wf

        arm(workflow_harness, [])
        agents_then = []
        with patch.object(wf, "show_the_whole_page") as show:
            show.side_effect = lambda: agents_then.append(len(workflow_harness.agents))
            run_workflow(workflow_harness)
        assert agents_then == [0]
        given = workflow_harness.agent.init_kwargs
        assert "include_attributes" not in given  # test ids on every cell would double the list
        assert given["max_clickable_elements_length"] == page_list.MAX_LIST_CHARS == 50_000

    def test_agent_never_gets_the_secrets_map(self, workflow_harness):
        """browser-use's Agent gets no sensitive_data / allowed_domains and never the value."""
        from browser_service.tasks import workflow as wf

        arm(workflow_harness, [])

        with patch.object(wf, "register_custom_actions", return_value=True):
            run_workflow(workflow_harness, secrets={"PW": "x-made-up-1"})

        kwargs = workflow_harness.agent.init_kwargs
        assert "sensitive_data" not in kwargs
        assert "allowed_domains" not in kwargs
        assert "x-made-up-1" not in repr(kwargs)


class TestTokenAccounting:
    """Tests for token usage, which drives cost reporting."""

    def test_reads_usage_from_history(self, workflow_harness):
        """Token counts come from AgentHistoryList.usage when present."""
        arm(
            workflow_harness,
            [FakeStep([FakeActionResult(locator_metadata("elem_1", "id=q"))])],
            usage=FakeUsage(prompt=1200, completion=340, total=1540, cached=64, cost=0.0042),
        )

        run_workflow(workflow_harness)

        summary = workflow_harness.updates[-1][1]["results"]["summary"]
        assert summary["input_tokens"] == 1200
        assert summary["output_tokens"] == 340
        assert summary["total_tokens"] == 1540
        assert summary["cached_tokens"] == 64
        assert summary["actual_cost"] == pytest.approx(0.0042)

    def test_missing_usage_reports_zeroes(self, workflow_harness):
        """No usage data must report zero cost, not crash or invent a number."""
        arm(workflow_harness, [FakeStep([FakeActionResult(locator_metadata("elem_1", "id=q"))])])

        run_workflow(workflow_harness)

        summary = workflow_harness.updates[-1][1]["results"]["summary"]
        assert summary["total_tokens"] == 0
        assert summary["actual_cost"] == 0.0

    def test_llm_call_count_is_history_length(self, workflow_harness):
        """One history entry is one LLM round trip."""
        arm(
            workflow_harness,
            [
                FakeStep([FakeActionResult(None)]),
                FakeStep([FakeActionResult(None)]),
                FakeStep([FakeActionResult(locator_metadata("elem_1", "id=q"))]),
            ],
        )

        run_workflow(workflow_harness)

        assert workflow_harness.updates[-1][1]["results"]["summary"]["total_llm_calls"] == 3

    def test_our_first_step_is_no_llm_call(self, workflow_harness):
        """browser-use writes the page we open into the history as step 0; no model was asked."""
        ours, models = FakeStep([FakeActionResult(None)]), FakeStep([FakeActionResult(None)])
        ours.metadata = types.SimpleNamespace(step_number=0)
        models.metadata = types.SimpleNamespace(step_number=1)
        arm(workflow_harness, [ours, models])

        run_workflow(workflow_harness)

        assert workflow_harness.updates[-1][1]["results"]["summary"]["total_llm_calls"] == 1


class TestProviderSelection:
    """Tests for LLM provider wiring."""

    def test_gemini_provider_uses_api_key(self, workflow_harness):
        """The Gemini Developer API path passes an api_key, not credentials."""
        arm(workflow_harness, [])

        run_workflow(workflow_harness)

        chat = workflow_harness.chat_google
        assert chat.call_args.kwargs["api_key"] == "test-key"
        assert "vertexai" not in chat.call_args.kwargs

    def test_vertex_provider_uses_credentials(self, workflow_harness):
        """Vertex uses pre-loaded credentials — no file I/O inside the workflow."""
        workflow_harness.config.llm.model_provider = "vertex"
        workflow_harness.config.llm.vertexai_credentials = "CREDS"
        workflow_harness.config.llm.vertexai_project = "proj"
        workflow_harness.config.llm.vertexai_location = "us-central1"
        arm(workflow_harness, [])

        run_workflow(workflow_harness)

        chat = workflow_harness.chat_google
        assert chat.call_args.kwargs["vertexai"] is True
        assert chat.call_args.kwargs["credentials"] == "CREDS"
        assert chat.call_args.kwargs["project"] == "proj"

    def test_local_provider_is_rejected(self, workflow_harness):
        """browser-service needs a Google vision model; local must fail loudly, not silently."""
        workflow_harness.config.llm.model_provider = "local"
        arm(workflow_harness, [])

        run_workflow(workflow_harness)

        results = workflow_harness.updates[-1][1]["results"]
        assert results["success"] is False
        assert "not supported" in results["error"]


class TestFailureHandling:
    """Tests for the error paths."""

    def test_agent_failure_becomes_failed_result(self, workflow_harness):
        """An agent crash is reported through the task, not raised at the caller."""
        from browser_service.tasks import workflow as wf

        original = wf.Agent.side_effect

        def make_broken(**kwargs):
            agent = original(**kwargs)
            agent.run_error = RuntimeError("model refused")
            return agent

        wf.Agent.side_effect = make_broken

        run_workflow(workflow_harness)

        results = workflow_harness.updates[-1][1]["results"]
        assert results["success"] is False
        assert "model refused" in results["error"]
        assert results["summary"]["failed"] == 1

    def test_session_start_failure_is_reported(self, workflow_harness):
        """A browser that will not launch fails the task cleanly."""
        workflow_harness.browser_session_cls.side_effect = RuntimeError("chrome missing")

        run_workflow(workflow_harness)

        results = workflow_harness.updates[-1][1]["results"]
        assert results["success"] is False
        assert "chrome missing" in results["error"]

    def test_failed_session_is_still_handed_to_cleanup(self, workflow_harness):
        """A session whose start() failed must still be cleaned up, not leaked."""
        from browser_service.tasks import workflow as wf

        def make_failing(**kwargs):
            session = FakeSession(**kwargs)
            session.start_error = RuntimeError("start timed out")
            workflow_harness.sessions.append(session)
            return session

        workflow_harness.browser_session_cls.side_effect = make_failing

        run_workflow(workflow_harness)

        assert workflow_harness.updates[-1][1]["results"]["success"] is False
        assert workflow_harness.cleanup.await_args.kwargs["session"] is workflow_harness.session


class TestCleanupOrdering:
    """Tests for the Task 19 guarantee that cleanup runs after completion is published."""

    def test_cleanup_runs_after_completed_status(self, workflow_harness):
        """Cleanup costs seconds; the poller must see 'completed' before it starts."""
        order = []

        def record_update(task_id, payload):
            order.append(f"status:{payload.get('status')}")
            workflow_harness.updates.append((task_id, dict(payload)))

        workflow_harness.task_processor.update_task.side_effect = record_update
        workflow_harness.cleanup.side_effect = lambda *a, **k: order.append("cleanup")

        arm(workflow_harness, [FakeStep([FakeActionResult(locator_metadata("elem_1", "id=q"))])])
        run_workflow(workflow_harness)

        assert order.index("status:completed") < order.index("cleanup")

    def test_cleanup_receives_captured_pid(self, workflow_harness):
        """The PID captured while Chrome was alive is what cleanup must be given."""
        arm(workflow_harness, [])

        run_workflow(workflow_harness)

        assert workflow_harness.cleanup.await_args.kwargs["browser_pid"] == 4242


class TestCostLines:
    """The cost lines of a run in the log."""

    def test_a_run_with_cost_tracking_on(self, workflow_harness, caplog):
        from browser_service.tasks import workflow as wf

        arm(workflow_harness, [FakeStep([FakeActionResult(locator_metadata("elem_1", "id=q"))])])

        with (
            patch.object(wf, "_nl_settings", MagicMock(TRACK_LLM_COSTS=True)),
            caplog.at_level("INFO"),
        ):
            run_workflow(workflow_harness)

        assert "WORKFLOW COST METRICS" in caplog.text
        assert workflow_harness.statuses() == ["running", "completed"]


class TestActionUsageAccounting:
    """The run counts custom-action vs execute_js usage for observability."""

    def test_retry_replaces_earlier_custom_action_result(self, workflow_harness):
        """A second custom-action payload for the same element wins over the first."""
        arm(
            workflow_harness,
            [
                FakeStep(
                    [
                        FakeActionResult(locator_metadata("elem_1", "id=first")),
                        FakeActionResult(locator_metadata("elem_1", "id=second")),
                    ]
                )
            ],
        )
        run_workflow(workflow_harness)

        results = workflow_harness.updates[-1][1]["results"]["results"]
        by_id = {r["element_id"]: r for r in results}
        assert by_id["elem_1"]["best_locator"] == "id=second"

    def test_execute_js_without_custom_action_is_flagged(self, workflow_harness, caplog):
        """An agent that reaches for execute_js instead of the custom action is warned about."""
        js_action = types.SimpleNamespace(model_fields_set={"execute_js"})
        arm(workflow_harness, [FakeStep(results=[], actions=[js_action])])

        with caplog.at_level(logging.WARNING, logger="browser_service.tasks.workflow"):
            run_workflow(workflow_harness)

        assert any("execute_js" in r.getMessage() for r in caplog.records)


class TestPhaseTimingsPayload:
    """The seven-span identify_s breakdown is only useful if it reaches the
    summary. Everything downstream (backend merge, WorkflowMetrics, bench CSV)
    reads these two keys by name, and WorkflowMetrics drops undeclared keys
    silently — so a rename here surfaces as an empty column, not an error.
    """

    def _arm_dom(self, harness, sizes, error=None):
        """Pre-load what get_selector_map() reports, one entry per agent step.

        The sizes go into an explicit queue that get_selector_map pops, and each
        step is handed a real dict of that size. Nothing here overrides __len__:
        a dict subclass that advanced a counter from __len__ would also advance
        it from `if selector_map:` (dict truthiness routes through __len__), so
        any incidental read in the workflow would silently shift the asserted
        max and median.
        """
        from browser_service.tasks import workflow as wf

        original = wf.Agent.side_effect

        def make_and_arm(**kwargs):
            agent = original(**kwargs)
            agent.steps_to_simulate = len(sizes) or 1
            return agent

        wf.Agent.side_effect = make_and_arm

        session_factory = harness.browser_session_cls.side_effect

        def make_and_arm_session(**kwargs):
            session = session_factory(**kwargs)
            session.selector_map_sizes = list(sizes)
            session.selector_map_error = error
            return session

        harness.browser_session_cls.side_effect = make_and_arm_session

    def test_summary_carries_all_five_service_side_spans(self, workflow_harness):
        """submit_s and poll_wait_s are the backend's; these five are ours."""
        arm(workflow_harness, [FakeStep([FakeActionResult(locator_metadata("elem_1", "id=q"))])])

        run_workflow(workflow_harness)

        timings = workflow_harness.updates[-1][1]["results"]["summary"]["phase_timings"]
        assert set(timings) == {
            "queue_s",
            "session_setup_s",
            "agent_setup_s",
            "agent_run_s",
            "postprocess_s",
        }
        assert all(v >= 0.0 for v in timings.values())

    def test_queue_s_measures_the_wait_before_a_worker_picked_the_task_up(self, workflow_harness):
        """queue_s is the only span derived from a foreign dict plus a cast,
        and it was the only one with no behavioural test. The harness's
        task_processor is a MagicMock, so get_task_status(...).get(...) returned
        a MagicMock, float() of it is 1.0, and queue_s came out around 1.78e9 —
        which sailed past the `>= 0.0` assertion above."""
        arm(workflow_harness, [FakeStep([FakeActionResult(locator_metadata("elem_1", "id=q"))])])
        workflow_harness.task_processor.get_task_status.return_value = {
            "created_at": time.time() - 2.0
        }

        run_workflow(workflow_harness)

        timings = workflow_harness.updates[-1][1]["results"]["summary"]["phase_timings"]
        assert timings["queue_s"] == pytest.approx(2.0, abs=0.5)

    def test_queue_s_is_zero_when_created_at_is_missing_or_null(self, workflow_harness):
        """`.get(k, default)` does NOT cover a present-but-null key, and
        float(None) raises. These two lines run before the try/except that
        marks a task failed, so an exception here would strand the task as
        "running" forever and leak one of max_concurrent_tasks."""
        arm(workflow_harness, [FakeStep([FakeActionResult(locator_metadata("elem_1", "id=q"))])])
        workflow_harness.task_processor.get_task_status.return_value = {"created_at": None}

        run_workflow(workflow_harness)

        timings = workflow_harness.updates[-1][1]["results"]["summary"]["phase_timings"]
        assert timings["queue_s"] == pytest.approx(0.0, abs=0.5)

    def test_a_broken_task_row_does_not_fail_the_workflow(self, workflow_harness):
        """The guard's whole point: a metric must never be able to strand a
        task. A non-numeric created_at must degrade to 0.0, not propagate."""
        arm(workflow_harness, [FakeStep([FakeActionResult(locator_metadata("elem_1", "id=q"))])])
        workflow_harness.task_processor.get_task_status.return_value = {"created_at": "n/a"}

        run_workflow(workflow_harness)

        result = workflow_harness.updates[-1][1]["results"]
        assert result["summary"]["phase_timings"]["queue_s"] == 0.0
        assert result["success"] is True

    def test_agent_run_span_mirrors_execution_time(self, workflow_harness):
        """agent_run_s must be the already-shipped execution_time, not a re-measure."""
        arm(workflow_harness, [FakeStep([FakeActionResult(locator_metadata("elem_1", "id=q"))])])

        run_workflow(workflow_harness)

        results = workflow_harness.updates[-1][1]["results"]
        assert results["summary"]["phase_timings"]["agent_run_s"] == pytest.approx(
            round(results["execution_time"], 3)
        )

    def test_dom_samples_are_collected_once_per_step(self, workflow_harness):
        """The on_step_end hook is what prices cross_origin_iframes=True."""
        self._arm_dom(workflow_harness, [100, 2143, 1876])
        arm(workflow_harness, [FakeStep([FakeActionResult(locator_metadata("elem_1", "id=q"))])])

        run_workflow(workflow_harness)

        diag = workflow_harness.updates[-1][1]["results"]["summary"]["agent_diagnostics"]
        assert diag["dom_elements_max"] == 2143
        assert diag["dom_elements_median"] == 1876

    def test_reading_the_sampled_map_again_does_not_shift_the_samples(self):
        """What the fake hands back must be inert. The sampler is the only thing
        that advances the queue; measuring the same map twice — which the real
        workflow does at registration.py:1382-1385 via `if selector_map:` and
        `len(selector_map)` — must not consume a step's sample."""
        session = FakeSession()
        session.selector_map_sizes = [7, 99]

        first = asyncio.run(session.get_selector_map())
        assert [len(first), bool(first), len(first)] == [7, True, 7]

        second = asyncio.run(session.get_selector_map())
        assert len(second) == 99
        assert session.selector_map_sizes == []

    def test_a_dom_sampler_failure_does_not_fail_the_step_or_the_workflow(
        self, workflow_harness, caplog
    ):
        """The hook runs inside browser-use's step loop, which awaits it without
        a guard of its own (agent/service.py:2460-2461) — an exception here would
        propagate into _execute_step and break the run. It must degrade to "not
        measured" instead, and say so: dom_elements_max = 0 otherwise reads as
        "the page had zero indexed elements" rather than "the sampler broke".
        """
        self._arm_dom(workflow_harness, [], error=RuntimeError("selector map gone"))
        arm(workflow_harness, [FakeStep([FakeActionResult(locator_metadata("elem_1", "id=q"))])])

        with caplog.at_level(logging.DEBUG, logger="browser_service.tasks.workflow"):
            run_workflow(workflow_harness)

        result = workflow_harness.updates[-1][1]["results"]
        assert result["success"] is True
        assert result["summary"]["agent_diagnostics"]["dom_elements_max"] == 0
        assert "DOM sampling failed for this step" in caplog.text

    def test_summary_carries_agent_diagnostics(self, workflow_harness):
        arm(workflow_harness, [FakeStep([FakeActionResult(locator_metadata("elem_1", "id=q"))])])

        run_workflow(workflow_harness)

        diag = workflow_harness.updates[-1][1]["results"]["summary"]["agent_diagnostics"]
        assert set(diag) == {
            "dom_elements_max",
            "dom_elements_median",
            "llm_429_count",
            "retry_lost_s",
            "llm_total_s",
            "llm_max_s",
            "llm_calls_actual",
            "steps_total_s",
            "llm_coverage_gap",
        }
        assert diag["llm_429_count"] == 0

    def test_llm_is_timed_before_the_agent_is_constructed(self, workflow_harness):
        """Agent.__init__ -> register_llm (agent/service.py:419) captures whatever
        ainvoke is at that moment. Wrapping after would put browser-use's token
        bookkeeping inside our timer instead of outside it."""
        arm(workflow_harness, [FakeStep([FakeActionResult(locator_metadata("elem_1", "id=q"))])])

        run_workflow(workflow_harness)

        wrapped = workflow_harness.agent.llm_ainvoke_at_construction
        assert wrapped is not None
        assert wrapped.__name__ == "timed_ainvoke"

    def test_summary_carries_the_llm_split_fields(self, workflow_harness):
        arm(
            workflow_harness,
            [FakeStep([FakeActionResult(locator_metadata("elem_1", "id=q"))])],
            usage=FakeUsage(entry_count=0),
        )

        run_workflow(workflow_harness)

        diag = workflow_harness.updates[-1][1]["results"]["summary"]["agent_diagnostics"]
        assert diag["llm_total_s"] == 0.0  # the fake agent never calls ainvoke
        assert diag["llm_calls_actual"] == 0
        assert diag["llm_coverage_gap"] == 0  # 0 tracked - 0 ours


@pytest.mark.parametrize("read", [[404, None], [None, None]])
def test_the_answer_carries_the_status_of_the_plans_page(workflow_harness, read):
    """The first step's status stays; a later step reads none."""
    from browser_service.tasks import workflow as wf

    make = wf.Agent.side_effect

    def make_stepping(**kwargs):
        agent = make(**kwargs)

        async def run(max_steps=None, on_step_start=None, on_step_end=None):
            for _ in read:
                await on_step_start(agent)
            return agent.result

        agent.run = run
        return agent

    wf.Agent.side_effect = make_stepping
    with patch.object(wf, "_log_opened_page", AsyncMock(side_effect=read)):
        run_workflow(workflow_harness)
    assert workflow_harness.updates[-1][1]["results"]["page_status"] == read[0]


@pytest.mark.parametrize("found", [True, False])
def test_the_dialogs_nobody_answered_stand_in_their_elements_result(workflow_harness, found):
    from browser_service.tasks import workflow as wf

    make = wf.Agent.side_effect

    def make_with_dialogs(**kwargs):
        agent = make(**kwargs)
        agent._dialogs_without_rule = {"elem_1": ["confirm"], "elem_9": ["alert"]}
        steps = [FakeStep([FakeActionResult(locator_metadata("elem_1", "id=a"))])] if found else []
        agent.result = FakeHistory(steps, usage=FakeUsage())
        return agent

    wf.Agent.side_effect = make_with_dialogs
    run_workflow(workflow_harness)
    (result,) = workflow_harness.updates[-1][1]["results"]["results"]
    assert result["found"] is found and result["dialogs"] == ["confirm"]
