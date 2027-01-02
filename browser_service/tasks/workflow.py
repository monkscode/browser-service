"""
Workflow task processing module.

This module handles the execution of workflow tasks, including:
- Browser session management
- Agent initialization and execution
- Locator extraction and validation
- Result processing and metrics tracking
"""

import asyncio
import dataclasses
import json
import logging
import re
import statistics
import time

import structlog

logger = logging.getLogger(__name__)
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit


def _refusal_stands(rejected_payloads: dict, elem_id, payload: dict) -> bool:
    """True when the record tier refused ``elem_id`` (option absent / disabled) and ``payload`` is no
    refusal itself: a retry's locator call still returns found, but the refusal stays final."""
    return bool(
        elem_id
        and rejected_payloads.get(elem_id, {}).get("record_tier")
        and not payload.get("record_tier")
    )


def bind_request_context(workflow_id=None, org_id=None, user_id=None) -> None:
    """Bind the FastAPI-supplied correlation id + org/user into structlog so every
    browser_use.log line for this job carries the same id as the FastAPI side.

    Clears first: workers run on a reused ThreadPoolExecutor thread, and Python does
    NOT reset contextvars between submitted tasks, so without this a task missing
    org_id/user_id would inherit the previous task's identity (cross-request leak).
    Mirrors bind_workflow_context() on the FastAPI side."""
    structlog.contextvars.clear_contextvars()
    ctx = {}
    if workflow_id:
        ctx["workflow_id"] = workflow_id
    if org_id:
        ctx["org_id"] = org_id
    if user_id:
        ctx["user_id"] = user_id
    if ctx:
        structlog.contextvars.bind_contextvars(**ctx)


def _resolve_use_vision(vision_mode: str):
    """Map config.agent_vision_mode to the browser-use Agent use_vision argument.

    'on' → full vision on every step (escape hatch); 'auto' → vision-off with
    failure-triggered escalation (when find_unique_locator first fails, registration.py
    attaches the screenshot to the next LLM call and _keep_vision_on keeps it on for
    every later call of the run)."""
    return True if vision_mode == "on" else "auto"


def _apply_vision_mode(agent, use_vision) -> None:
    """In 'auto' mode, drop the model-facing screenshot action from the schema.

    browser-use auto-excludes it only when use_vision is not 'auto'
    (agent/service.py:317-323), so 'auto' would otherwise pay the action's
    schema tokens every call. The failure-triggered attachment is
    registry-independent — message_manager reads ActionResult.metadata only —
    so escalation keeps working with the action excluded (verified live,
    forced-failure replay 2026-07-17)."""
    if use_vision == "auto":
        agent.tools.exclude_action("screenshot")


def _prune_unused_actions(agent) -> None:
    """Drop default actions this service can never use from the model-facing schema.

    Same rationale and mechanism as _apply_vision_mode above: every registered
    action's parameter schema is serialised into response_format on EVERY LLM
    call, so an action we never invoke is a fixed per-call tax.

    save_as_pdf renders the page to a PDF. This service only ever resolves
    locators and hands them back — there is no PDF consumer anywhere in
    browser_service, and no run has ever invoked it.

    Measured (browser-use 0.13.7, the real 24-action registry, optimised schema
    as sent): 16,244 chars with it, 14,185 without — ~515 tokens per call.
    That matters now because 0.13.7 added three verbose fields to
    SaveAsPdfAction (display_header_footer, header_template, footer_template)
    which, with a smaller InputTextAction description bump, grew the whole
    action schema 15,033 -> 16,244 chars vs 0.12.6, i.e. ~+303 tokens on every
    call — the entire source of the +2.3% token regression measured on the
    2026-07-31 bench. Excluding this one action more than reverses it.

    search is a WEB search: it leaves the page the locators are read from.
    find_elements and search_page reach the model only as "Found 13 elements
    matching ...": browser-use sets long_term_memory on both and then drops their
    extracted_content, so a model asks again and again (163 calls in one 2026-12
    model test). evaluate and find_text do answer, and stay.

    upload_file is the one tool that can give a page a file of this machine (a file the
    model wrote first, or a download). An upload step is done by find_unique_locator with
    a placeholder, so no file of ours may leave this way.

    Deliberately NOT excluded: read_file/write_file/replace_file.
    They are worth a further ~560 tokens per call, but browser-use's own
    extract/done flows can write files and the <file_system>/<todo_contents>
    prompt blocks advertise them to the model, so removing them is a
    behavioural change that needs its own evidence. Without upload_file none of
    them reaches a page.
    """
    for name in ("save_as_pdf", "search", "find_elements", "search_page", "upload_file"):
        agent.tools.exclude_action(name)


# Import browser-use components
from browser_use import Agent

from browser_service.agent import register_custom_actions
from browser_service.agent.own_events import keep_runs_apart
from browser_service.agent.page_list import MAX_LIST_CHARS, show_the_whole_page
from browser_service.agent.real_click import click_what_is_reachable
from browser_service.browser import capture_session_pid, cleanup_browser_resources
from browser_service.browser.browser_use_link import (
    all_elements,
    cdp_call,
    cdp_session_of,
    current_url,
)
from browser_service.browser.extensions import unpack_extensions_one_at_a_time

# Import local modules
from browser_service.config import config
from browser_service.prompts import build_system_prompt, build_workflow_prompt
from browser_service.prompts.workflow import page_address, until_steps

try:
    from src.backend.core.config import settings as _nl_settings
except ImportError:
    _nl_settings = None
try:
    from clients import get_client_config
except ImportError:
    # Standalone browser-service mode
    class _MockClientConfig:
        name = "Default"
        minimum_wait_page_load_time = 0.5
        wait_for_network_idle_page_load_time = 1.0
        wait_between_actions = 0.5
        system_prompt_additions = []

    def get_client_config(url: str):
        return _MockClientConfig()


def _not_found_record(elem: Dict[str, Any], error: str) -> Dict[str, Any]:
    """The result of an element that has no locator, and why."""
    return {
        "element_id": elem.get("id"),
        "description": elem.get("description"),
        "found": False,
        "error": error,
        "validated": False,
        "count": 0,
        "unique": False,
        "valid": False,
        "validation_method": "playwright",
        "metrics": {
            "execution_time": 0,
            "estimated_llm_calls": 0,
            "estimated_cost": 0,
            # The NL backend's tool tallies this key to report how many elements the custom
            # action resolved: this one resolved nothing.
            "custom_action_used": False,
        },
    }


def summarize_dom_samples(samples: list[int]) -> tuple[int, int]:
    """(max, median) indexed-element counts across agent steps.

    Prices cross_origin_iframes=True, which indexes 2000+ elements on some pages
    and whose token cost has never been measured.
    """
    if not samples:
        return (0, 0)
    return (max(samples), int(statistics.median(samples)))


async def _raise_status_of_error_body(response) -> None:
    """httpx response hook for OpenRouter: a host's error inside an HTTP 200 gets the error's own status.

    openai then raises it as that error; without this it reads as a model answer with no choices.
    Logs nothing: the response holds the request, and that holds the key.
    """
    if response.status_code != 200 or "event-stream" in response.headers.get("content-type", ""):
        return
    await response.aread()
    try:
        body = response.json()
    except ValueError:
        return
    if not isinstance(body, dict):
        return
    error, choices = body.get("error"), body.get("choices")
    if not error and isinstance(choices, list) and choices and isinstance(choices[0], dict):
        error = choices[0].get("error")
        if error:
            response._content = json.dumps({"error": error}).encode()
    if error:
        code = error.get("code") if isinstance(error, dict) else None
        response.status_code = code if isinstance(code, int) and 400 <= code <= 599 else 502


def instrument_llm_timing(llm, durations: list[float] | None = None) -> list[float]:
    """Wrap llm.ainvoke to record each model call's wall clock.

    Appends to `durations` when given (a second client can share one list), else to a new one.

    Returns the list it appends to — one entry per ainvoke, NOT per API call.
    That distinction matters in one direction only. browser-use's empty-action
    retry calls ainvoke a second time (agent/service.py:1664), so that retry
    does get its own entry. But ChatGoogle.ainvoke also retries internally
    (llm/google/chat.py:526-541), and those attempts are invisible here: they
    happen inside a single entry, and their backoff sleeps are counted as part
    of that call's duration.

    That inner loop is narrower than it looks, and it does NOT hide 429s.
    Measured against browser-use 0.12.6 by driving the real ainvoke with a
    stubbed client:
      - A provider 429 makes 1 API call and 0 backoff sleeps. The raw provider
        exception is not a ModelProviderError, so the loop's retry branch never
        matches it; the `except Exception` branch converts it to
        ModelProviderError(429) and re-raises unconditionally. It reaches
        _handle_step_error and lands in history as ActionResult(error=...),
        which is what extract_agent_diagnostics counts.
      - A parse or empty-response failure on the structured-output path — the
        agent's main path — is raised by _make_api_call itself as
        ModelProviderError(500), which IS retryable: 5 API calls and 4 backoff
        sleeps (~1/2/4/9s, ~16s total) inside one entry.
    So a single entry whose duration exceeds ~15s is that case. llm_max_s is
    the detector; there is no separate counter for it.

    Re-verified on the 0.13.7 bump: the retry loop itself is byte-identical to
    0.12.6, so both cases above still hold. 0.13.7 adds a THIRD case that did
    not exist before — a response finishing on MAX_TOKENS now raises
    ModelOutputTruncatedError (llm/google/chat.py:196-212), status 400,
    deliberately kept out of the same-provider retry loop. It is "recoverable"
    only by switching to a fallback_llm, and we configure none, so it fails the
    step on the first attempt with 0 retries — where 0.12.6 would have fallen
    through to the parse-repair path above and retried up to 5 times. Currently
    unreachable in practice: we set no max_output_tokens, and 112k lines of
    logs/browser_use.log contain zero MAX_TOKENS/truncation events. If step
    failures ever spike with no matching llm_429_count, look here first.

    The list is per-instance and closure-local by construction: the service
    runs up to config.max_concurrent_tasks workflows in a ThreadPoolExecutor,
    each with its own llm_instance and Agent. Module-level state would
    cross-contaminate them.

    Call this BEFORE Agent(...) is constructed. Agent.__init__ hands the instance
    to register_llm (browser_use/agent/service.py:425), which captures whatever
    ainvoke is at that moment — so browser-use's token bookkeeping nests OUTSIDE
    this timer and is excluded from what we measure.

    Mirrors browser-use's own wrapping pattern, signature included
    (browser_use/tokens/service.py:369-395), so positional and keyword callers
    both keep working.

    One deliberate divergence since 0.13.7: upstream now patches via
    object.__setattr__ (tokens/service.py:397) so Pydantic-backed chat models
    cannot reject the assignment. Plain setattr is still correct here because
    ChatGoogle is a non-frozen @dataclass, so the two are equivalent for it.

    Records in a finally and catches nothing: a timed-out or cancelled call still
    burned wall clock, and swallowing the exception would change agent behaviour.
    """
    durations = [] if durations is None else durations
    original = llm.ainvoke

    async def timed_ainvoke(messages, output_format=None, **kwargs):
        started = time.perf_counter()
        try:
            return await original(messages, output_format, **kwargs)
        finally:
            durations.append(time.perf_counter() - started)

    setattr(llm, "ainvoke", timed_ainvoke)
    return durations


# The phrase indicators browser-use itself uses to classify a provider error as
# 429 (llm/google/chat.py:563-567), matched the same way — lowercased. Matching
# only the literal "RESOURCE_EXHAUSTED" token missed every provider that phrases
# the quota error differently, and a miss reads as llm_429_count = 0, i.e. "no
# rate limiting", which is the false-clean this metric exists to prevent.
#
# browser-use's list also carries a bare "429". Ours deliberately does not:
# browser-use applies its list only to provider error text, whereas this runs
# against every ActionResult.error, and tool failures quote the element index —
# "Element index 429 not available" (tools/service.py:712). On a page indexing
# 2000+ elements, which is exactly what this instrumentation exists to price,
# index 429 is unremarkable, and the bare token would charge that step's whole
# duration to retry_lost_s.
#
# Dropping it costs no recall on what this project actually sees. Both real
# Vertex 429 shapes in logs/ carry a phrase: "429 RESOURCE_EXHAUSTED. {'error':
# … 'status': 'RESOURCE_EXHAUSTED'}}" and "429 Too Many Requests' for url
# 'https://aiplatform.googleapis.com/…'".
_RATE_LIMIT_INDICATORS = (
    "rate limit",
    "resource exhausted",
    "resource_exhausted",
    "quota exceeded",
    "too many requests",
)


def _is_rate_limit_error(error) -> bool:
    if not error:
        return False
    lowered = str(error).lower()
    return any(indicator in lowered for indicator in _RATE_LIMIT_INDICATORS)


async def _opened_page_status(agent) -> Optional[int]:
    """The HTTP status of the page that is open now, after every redirect; None when it has none.

    The page is asked: browser-use does not say the status.
    """

    async def read():
        expression = "performance.getEntriesByType('navigation')[0]?.responseStatus"
        answer = await cdp_call(
            await cdp_session_of(agent.browser_session),
            "Runtime.evaluate",
            {"expression": expression, "returnByValue": True},
        )
        return answer["result"].get("value")

    try:
        status = await asyncio.wait_for(read(), 3)
        return status if type(status) is int and status > 0 else None  # 0: no server answered
    except Exception as e:  # a page that cannot be asked must never end a run
        logger.debug(f"The status of the plan's page is not known: {type(e).__name__}")
        return None


async def _log_opened_page(agent, address: str) -> Optional[int]:
    """One log line before the model's first answer: the plan's page and whether it loaded.
    Returns the page's HTTP status, None when it is not known.

    Host and path only: the other parts of an address can hold a password, a key or a token.
    An answer of the server counts as loaded, its 404 page too; the line names an error status.
    """
    if agent.state.n_steps != 1:
        return None
    status = await _opened_page_status(agent)
    for _ in range(6):  # a check page (bot wall) answers 5xx, then opens the real page by itself
        if not status or status < 500:
            break
        await asyncio.sleep(1)
        status = await _opened_page_status(agent)
    try:

        def shown(url: str) -> str:
            parts = urlsplit(url)
            host = parts.netloc.rpartition("@")[2]
            return parts._replace(netloc=host, query="", fragment="").geturl()

        error = agent.state.last_result[0].error
        asked, landed = shown(address), shown(await current_url(agent.browser_session))
        # The browser writes a bare host with a slash: no redirect.
        now = f" (now at {landed})" if landed.rstrip("/") != asked.rstrip("/") else ""
        if status and status >= 400:
            now += f" (answered {status})"
        if error or not landed.startswith("http"):
            logger.warning(
                f"🌐 The plan's page {asked}: did not load{now}, the model may open it "
                f"(signal: plan-page-not-loaded)"
            )
        else:
            logger.info(f"🌐 The plan's page {asked}: loaded{now} (signal: plan-page-opened)")
    except Exception as e:  # a log line must never end a run
        logger.warning(
            f"Whether the plan's page loaded is not known: {type(e).__name__} "
            f"(signal: plan-page-unread)"
        )
    return status


def extract_agent_diagnostics(
    agent_result, dom_samples: list[int], llm_durations: list[float] | None = None
) -> dict:
    """DOM size, 429 cost, and the LLM / non-LLM split of agent_run_s.

    Never raises: instrumentation must not break the pipeline it measures. A
    malformed history yields zeros, which read as "not measured" downstream.

    429s are counted here rather than scraped from logs/browser_use.log, which
    accumulates across days and makes a raw count meaningless. Counting them
    off the history is sound because ChatGoogle does not retry a 429 — it
    converts the provider error and re-raises on the first attempt, so every
    429 fails its step and appears as an ActionResult.error. See
    instrument_llm_timing for the measured evidence and for the one failure
    class ChatGoogle DOES retry.

    retry_lost_s sums the duration of steps that failed on a rate limit — the
    work the agent has to redo on a later step. It is not backoff time; no
    backoff happens for a 429 (see above), and the ~16s a retried parse failure
    does spend sleeping lands in llm_total_s, not here.

    Raw measurements only. step_non_llm_s (= steps_total_s - llm_total_s) and
    agent_overhead_s (= agent_run_s - steps_total_s, the opening of the plan's
    page included) are derived at analysis time, so a wrong relationship shows
    up instead of being baked in.

    llm_coverage_gap is the instrument checking itself, but read it carefully.
    entry_count is len(usage_history) (tokens/service.py:498), and that list is
    appended to ONLY under `if result.usage:` inside tracked_ainvoke
    (tokens/service.py:381) — so it counts successful calls that reported usage,
    not calls. Ours counts every ainvoke, failures included, and our wrapper is
    installed BEFORE register_llm, so tracked_ainvoke nests strictly outside it.

    Therefore the gap is <= 0 by construction while one LLM instance is
    registered:
      - 0  — every call returned usage metadata.
      - negative — that many calls raised or came back without usage. Benign
        and expected; it is NOT an alarm, and total_llm_calls should still use
        llm_calls_actual, which is the honest count of ainvoke calls made. Not
        of API calls — a provider-side parse retry makes up to 5 API calls
        inside one ainvoke; see instrument_llm_timing.
      - positive — a second LLM instance got registered and we never saw its
        calls. The element verifier's client is such a second instance; the
        gap stays <= 0 only because that client is timed into the same list.
    """
    dom_max, dom_median = summarize_dom_samples(dom_samples)
    # `is not None`, never truthiness: an empty list means "wrapped, zero calls",
    # which is a measurement, not a missing one.
    calls = llm_durations if llm_durations is not None else []
    diagnostics = {
        "dom_elements_max": dom_max,
        "dom_elements_median": dom_median,
        "llm_429_count": 0,
        "retry_lost_s": 0.0,
        "llm_total_s": round(sum(calls), 3),
        "llm_max_s": round(max(calls, default=0.0), 3),
        "llm_calls_actual": len(calls),
        "steps_total_s": 0.0,
        # None, not 0: "we could not check coverage" must never read as
        # "coverage was perfect". An empty CSV cell is the alarm.
        "llm_coverage_gap": None,
    }
    if agent_result is None:
        return diagnostics
    try:
        count = 0
        lost = 0.0
        steps_total = 0.0
        for item in getattr(agent_result, "history", []) or []:
            meta = getattr(item, "metadata", None)
            duration = float(getattr(meta, "duration_seconds", 0.0) or 0.0)
            steps_total += duration
            if any(
                _is_rate_limit_error(getattr(r, "error", None))
                for r in getattr(item, "result", None) or []
            ):
                count += 1
                lost += duration
        diagnostics["llm_429_count"] = count
        diagnostics["retry_lost_s"] = round(lost, 3)
        diagnostics["steps_total_s"] = round(steps_total, 3)
        entry_count = getattr(getattr(agent_result, "usage", None), "entry_count", None)
        if entry_count is not None and llm_durations is not None:
            diagnostics["llm_coverage_gap"] = int(entry_count) - len(calls)
    except Exception as e:  # never break the pipeline for a metric
        logger.warning(f"Agent diagnostics extraction failed (suppressed): {e}")
    return diagnostics


def process_workflow_task(
    task_id: str,
    elements: List[Dict[str, Any]],
    url: str,
    user_query: str,
    session_config: Dict[str, Any],
    enable_custom_actions: Optional[bool] = None,
    task_processor=None,  # TaskProcessor — used to update task status atomically
    parent_workflow_id: Optional[str] = None,
    org_id: Optional[str] = None,
    user_id: Optional[str] = None,
    secrets: Optional[Dict[str, str]] = None,
) -> None:
    """
    Process elements as a UNIFIED WORKFLOW in a single browser session.

    This is the primary processing function for ALL tasks. Instead of creating separate
    Agent instances for each element, this creates ONE Agent that performs the entire
    workflow: navigate → act → extract all locators in sequence.

    Benefits:
    - Single Agent session (optimal cost)
    - Context preserved across all actions
    - No "empty page" or navigation issues
    - Agent understands the complete workflow
    - Matches user intent naturally

    Args:
        task_id: Unique task identifier
        elements: List of element specs [{"id": "elem_1", "description": "...", "action": "..."}]
        url: Target URL
        user_query: Full user query for context (e.g., "search for shoes and get product name")
        session_config: Browser configuration
        enable_custom_actions: Accepted from older callers and ignored; false logs a warning
        secrets: Optional NAME -> value for steps whose value is exactly {{NAME}}; handed only to
                 register_custom_actions (never to the Agent), never logged
    """
    bind_request_context(workflow_id=parent_workflow_id or task_id, org_id=org_id, user_id=user_id)

    if task_processor is None:
        raise ValueError("task_processor parameter is required for task tracking")

    task_processor.update_task(
        task_id,
        {
            "status": "running",
            "started_at": time.time(),
            "message": f"Processing {len(elements)} elements as unified workflow",
        },
    )

    # Time this task spent queued before a worker picked it up. update_task
    # merges, so created_at (processor.py:88/:131) survives the started_at write.
    #
    # Wrapped because these two lines run BEFORE the try/except that marks a
    # task failed: an exception here escapes the worker callable entirely, so
    # the task stays "running" forever, is never TTL-evicted (_evict_completed
    # only removes completed rows) and permanently consumes one of
    # max_concurrent_tasks. A metric must never be able to do that. `.get(k, d)`
    # alone is not enough — it returns None for a present-but-null key, and
    # float(None) raises.
    try:
        _task_row = task_processor.get_task_status(task_id) or {}
        queue_s = max(0.0, time.time() - float(_task_row.get("created_at") or time.time()))
    except Exception as e:
        logger.warning(f"queue_s measurement failed (suppressed): {e}")
        queue_s = 0.0

    logger.info(f"🚀 Starting WORKFLOW MODE for task {task_id}")
    logger.info(f"   Elements: {len(elements)}")
    logger.info(f"   URL: {url}")
    logger.info(f"   Query: {user_query[:100]}...")

    if enable_custom_actions is None:
        enable_custom_actions = config.enable_custom_actions
    if not enable_custom_actions:
        logger.warning(
            "enable_custom_actions=false is ignored: elements are found with our tool only "
            "(signal: custom-actions-switch-ignored)"
        )

    # Browser handles for post-completion cleanup (Task 19 / TIER-0 0.2).
    # run_unified_workflow() deposits whatever resources it created here; the
    # sync wrapper below runs cleanup_browser_resources() with them AFTER the
    # task is marked completed, so the polling client never waits through
    # cleanup (median 11.7s/generation on the 2026-07-06 bench baseline).
    cleanup_handles: Dict[str, Any] = {}

    async def run_unified_workflow():
        """Execute the entire workflow in ONE Agent session."""
        from browser_use.browser.session import BrowserSession
        from browser_use.llm.google import ChatGoogle

        session = None
        connected_browser = None
        playwright_instance = None
        browser_pid = None  # Captured after session.start() for orphan cleanup

        try:
            # Initialize browser session ONCE
            _t_session = time.perf_counter()
            logger.info("🌐 Initializing browser session...")

            # CRITICAL: Set explicit viewport for consistent coordinates
            # browser-use in headful mode (headless=False) defaults to no_viewport=True
            # which makes content fit to window, causing coordinate misalignment.
            # Setting explicit viewport ensures:
            # 1. Vision AI sees page at this exact resolution
            # 2. Coordinates from vision AI match our Playwright validation
            # 3. document.elementFromPoint(x, y) returns the same element vision AI identified
            VIEWPORT_WIDTH = 1920
            VIEWPORT_HEIGHT = 1080

            # ========================================
            # CLIENT-SPECIFIC CONFIGURATION
            # ========================================
            # Get client-specific timing and prompt hints based on URL
            client_config = get_client_config(url)
            logger.info(f"📋 Client config: {client_config.name}")
            if client_config.name != "Default":
                logger.info(
                    f"   Timing: wait_page_load={client_config.minimum_wait_page_load_time}s, "
                    f"network_idle={client_config.wait_for_network_idle_page_load_time}s, "
                    f"wait_between_actions={client_config.wait_between_actions}s"
                )
                if client_config.system_prompt_additions:
                    logger.info(
                        f"   Prompt hints: {len(client_config.system_prompt_additions)} application-specific hints"
                    )

            keep_runs_apart()
            unpack_extensions_one_at_a_time()
            click_what_is_reachable()
            session = BrowserSession(
                headless=session_config.get("headless", config.headless),
                viewport={"width": VIEWPORT_WIDTH, "height": VIEWPORT_HEIGHT},
                no_viewport=False,  # CRITICAL: Force browser-use to respect viewport (default is True when headless=False)
                minimum_wait_page_load_time=client_config.minimum_wait_page_load_time,
                wait_for_network_idle_page_load_time=client_config.wait_for_network_idle_page_load_time,
                wait_between_actions=client_config.wait_between_actions,
                # CRITICAL: Enable iframe content crawling for proper locator extraction
                # Without this, get_browser_state_summary() only returns main page elements (~86)
                # With this, iframe content is indexed in selector_map (2000+ elements)
                cross_origin_iframes=True,
                # Prevent agent from navigating to ad/analytics/tracker domains during element detection
                prohibited_domains=[
                    "ads.google.com",
                    "analytics.google.com",
                    "googletagmanager.com",
                    "doubleclick.net",
                    "facebook.net",
                    "connect.facebook.net",
                ],
            )
            logger.info(
                f"📐 Viewport set to {VIEWPORT_WIDTH}x{VIEWPORT_HEIGHT} for coordinate consistency (no_viewport=False)"
            )

            # browser-use requires explicit start() call
            logger.info("🚀 Starting browser session...")
            await session.start()
            logger.info("✅ Browser session started successfully")
            session_setup_s = time.perf_counter() - _t_session
            _t_agent_setup = time.perf_counter()

            # Capture browser PID immediately — Chrome is guaranteed alive here.
            # Must happen BEFORE agent.run() because browser-use fires
            # on_BrowserStopEvent (killing the parent Chrome) before agent.run()
            # returns, making session.cdp_url unavailable at cleanup time.
            browser_pid = capture_session_pid(session)
            if browser_pid:
                logger.info(f"📍 Captured browser PID {browser_pid} for orphan cleanup")
            else:
                logger.warning("⚠️ Could not capture browser PID — orphan cleanup will be skipped")

            # Calculate dynamic max_steps based on workflow complexity
            # Formula: navigate(1) + process_elements(elements * 6: three tries with a look between them) + done(1) + buffer(8)
            # Buffer increased from 5 to 8 for browser-use 0.12.0 agent planning overhead (2-3 steps)
            # until_steps: the clicks the agent makes itself for a "click it again until ..."
            dynamic_max_steps = 1 + (len(elements) * 6) + 1 + 8 + until_steps(elements)
            logger.info(f"📊 Dynamic max_steps: {dynamic_max_steps} (for {len(elements)} elements)")

            # NOTE: Element sequencing is handled by the AI agent based on:
            # 1. The order elements are received (from Step Planner)
            # 2. The 'action' field on each element (input/click/submit vs get_text/get_attribute)
            # 3. Prompt instructions that guide the AI to perform actions before reading results
            # No manual categorization needed - the AI understands workflow semantics

            # ========================================
            # NEW APPROACH: Use Playwright's Built-in Methods
            # ========================================
            # Instead of embedding 2000+ lines of JavaScript in the prompt (causing LLM timeout),
            # we use a simplified prompt where the agent only finds elements and returns coordinates.
            # Then Python uses Playwright's built-in methods for locator extraction and F12-style validation.

            logger.info("🔧 Using Browser Library with Playwright validation")

            logger.info(
                f"🧪 ENABLE_ACTION_FIT={'on' if config.locator.enable_action_fit else 'off'} "
                f"(E2 action-fit + read-target rules)"
            )

            # Opened by our code and named in the prompt: one string
            page_url = page_address(url)

            # Build workflow prompt
            unified_objective = build_workflow_prompt(
                user_query=user_query,
                url=page_url,
                elements=elements,
                client_hints=client_config.system_prompt_additions,
            )
            logger.info(f"📝 Built workflow prompt for {len(elements)} elements")

            # Create Agent
            # NOTE: browser-use 0.12.0 moved max_steps to agent.run() and renamed
            # system_prompt to override_system_message
            #
            # NOTE: We do NOT manually set session._original_viewport_size here.

            # Build LLM instance based on provider.
            # Credentials for Vertex AI are pre-loaded in BrowserServiceConfig.__init__()
            # and cached on config.llm.vertexai_credentials — no file I/O here.
            if config.llm.model_provider == "vertex":
                llm_instance = ChatGoogle(
                    model=config.llm.google_model,
                    vertexai=True,
                    credentials=config.llm.vertexai_credentials,
                    project=config.llm.vertexai_project,
                    location=config.llm.vertexai_location,
                    temperature=0.1,
                    thinking_budget=0,
                )
                logger.info(
                    f"🔑 Using Vertex AI: project={config.llm.vertexai_project}, "
                    f"location={config.llm.vertexai_location}, model={config.llm.google_model}"
                )
            elif config.llm.model_provider == "openrouter":
                from openai import DefaultAsyncHttpxClient, omit

                from browser_service.agent.openrouter_client import RepairingChatOpenRouter

                # ChatOpenRouter passes an unset temperature / top_p / seed as null, and a null
                # counts as sent. openai drops a body field whose extra_body value is `omit`.
                absent = dict.fromkeys(["top_p", "seed", *config.llm.openrouter_omit], omit)
                llm_instance = RepairingChatOpenRouter(
                    model=config.llm.openrouter_model,
                    api_key=config.llm.openrouter_api_key,
                    temperature=0.1,
                    max_retries=1,
                    http_client=DefaultAsyncHttpxClient(
                        event_hooks={"response": [_raise_status_of_error_body]}
                    ),
                    # Nested: ChatOpenRouter spreads its extra_body as arguments of create().
                    extra_body={"extra_body": {**absent, **config.llm.openrouter_body}},
                )
                logger.info(
                    f"🔑 Using OpenRouter: model={config.llm.openrouter_model}, "
                    f"body={config.llm.openrouter_body}, omit={config.llm.openrouter_omit}, "
                    f"point_unit={config.llm.point_unit}"
                )
            elif config.llm.model_provider == "local":
                # browser-service does not support local/Ollama — validate() already reports
                # this as an error at startup. Raise explicitly if execution somehow reaches here.
                raise RuntimeError(
                    "MODEL_PROVIDER=local is not supported by browser-service. "
                    "Browser-service requires a Google vision model (gemini or vertex)."
                )
            else:
                # "gemini" — Gemini Developer API
                llm_instance = ChatGoogle(
                    model=config.llm.google_model,
                    api_key=config.llm.google_api_key,
                    temperature=0.1,
                    thinking_budget=0,
                )
                logger.info(f"🔑 Using Gemini API: model={config.llm.google_model}")

            # Wrap BEFORE Agent(...): Agent.__init__ hands this instance to
            # register_llm (agent/service.py:425), which captures whatever
            # ainvoke is then — so token accounting nests outside this timer.
            # One wrap covers every path: page_extraction_llm defaults to the
            # same object (service.py:253-255), compaction_llm falls back to it
            # (service.py:1162), and judge_llm is never invoked (use_judge=False).
            llm_durations = instrument_llm_timing(llm_instance)

            # bs #62: the element verifier's client is a clone of the agent's own with one
            # retry (the custom action's handler is its only user).
            # replace() copies dataclass fields only, so the clone does not inherit
            # the timing wrap above — time it into the same list, before Agent(...).
            verifier_llm = None
            verifier_state = "on"
            if not config.locator.enable_element_verifier:
                verifier_state = "off (flag)"
            else:
                try:
                    verifier_llm = dataclasses.replace(llm_instance, max_retries=1)
                    instrument_llm_timing(verifier_llm, llm_durations)
                except Exception as e:
                    verifier_llm = None
                    verifier_state = "off (client clone failed)"
                    logger.warning(
                        f"Element verifier off: could not clone the model client ({type(e).__name__})"
                    )

            use_vision = _resolve_use_vision(config.agent_vision_mode)
            show_the_whole_page()
            agent = Agent(
                task=unified_objective,
                browser_session=session,
                llm=llm_instance,
                use_vision=use_vision,
                override_system_message=build_system_prompt(),
                use_thinking=False,
                calculate_cost=True,
                use_judge=False,
                # The plan's page is opened before the model's first answer: a model that types the
                # address itself can open another page of the site. browser-use's own switch stays
                # off: it guesses the address out of the prompt.
                initial_actions=[{"navigate": {"url": page_url, "new_tab": False}}],
                directly_open_url=False,
                # browser-use cuts every address it shows the model 25 characters after its ? or #.
                # The plan's own must stay whole: the model types the later ones, and may have to
                # open the first again.
                _url_shortening_limit=max(
                    25,
                    *(
                        len(address) - len(re.split("[?#]", address, maxsplit=1)[0])
                        for address in (
                            page_url,
                            *(str(e.get("navigate_before") or "") for e in elements),
                        )
                    ),
                ),
                max_clickable_elements_length=MAX_LIST_CHARS,
            )
            if config.llm.model_provider == "openrouter":
                # browser-use turns vision off for any model name holding "deepseek"
                # (agent/service.py:475); the models we run there do read images.
                agent.settings.use_vision = use_vision
            if verifier_llm is not None:
                # Its tokens must reach the usage summary; an untracked client is never used.
                try:
                    agent.token_cost_service.register_llm(verifier_llm)
                except Exception as e:
                    verifier_llm = None
                    verifier_state = "off (token tracking failed)"
                    logger.warning(
                        f"Element verifier off: could not track its tokens ({type(e).__name__})"
                    )
            logger.info(f"Element verifier: {verifier_state}")
            _apply_vision_mode(agent, use_vision)
            _prune_unused_actions(agent)
            logger.info(
                f"👁️ Agent vision mode: {config.agent_vision_mode} (use_vision={use_vision!r})"
            )

            session.llm_screenshot_size = (VIEWPORT_WIDTH, VIEWPORT_HEIGHT)
            logger.info(
                f"LLM screenshot size: {VIEWPORT_WIDTH}x{VIEWPORT_HEIGHT} (matches viewport)"
            )

            # ========================================
            # REGISTER CUSTOM ACTIONS
            # ========================================
            # Register custom actions with the agent after creation.
            # The custom action will get the page object from browser_session during execution,
            # ensuring we use the SAME browser that's already open (no new browser instance needed).
            # This is the key strategy: validate locators using the existing browser_use browser.
            # Pass None for page since the custom action will get it from browser_session during execution.
            # Pass elements so the action handler can set is_done=True automatically when all
            # expected element IDs have been processed, terminating the agent loop without
            # relying on the LLM to call done() with the correct JSON format.
            if not register_custom_actions(
                agent,
                page=None,
                elements=elements,
                secrets=secrets,
                user_query=user_query,
                verifier_llm=verifier_llm,
            ):
                # Without our tool no element can be found: end here, before the agent costs a call.
                raise RuntimeError(
                    "Custom action registration failed, so no element could be looked up"
                )
            logger.info("✅ Custom actions registered successfully")

            # Run the unified workflow
            logger.info("🤖 Starting unified Agent...")

            # Log available actions for debugging
            if hasattr(agent, "tools") and agent.tools:
                if hasattr(agent.tools, "registry") and hasattr(agent.tools.registry, "registry"):
                    action_registry = agent.tools.registry.registry
                    if hasattr(action_registry, "actions"):
                        available_actions = list(action_registry.actions.keys())
                        logger.info(f"📋 Available custom actions: {available_actions}")
                    else:
                        logger.info("📋 Tools registry structure unknown")
                else:
                    logger.info("📋 Tools registry structure unknown")
            else:
                logger.info("⚠️ Agent has no tools registered")

            agent_setup_s = time.perf_counter() - _t_agent_setup

            dom_samples: list[int] = []

            async def _on_step_end(_agent):
                # all_elements() is a cache read —
                # no CDP call, so this cannot inflate agent_run_s. The unused
                # parameter is required by AgentHookFunc (agent/service.py:130).
                try:
                    dom_samples.append(len(await all_elements(session)))
                except Exception as e:
                    # A metric must never fail a step — but it must not fail
                    # silently either: an empty sample list yields
                    # dom_elements_max = 0, which reads as "the page had zero
                    # indexed elements" rather than "the sampler broke".
                    logger.debug(f"DOM sampling failed for this step (suppressed): {e}")

            page_status = None

            async def _on_step_start(_agent):
                nonlocal page_status
                page_status = page_status or await _log_opened_page(_agent, page_url)

            start_time = time.time()
            try:
                agent_result = await agent.run(
                    max_steps=dynamic_max_steps,
                    on_step_start=_on_step_start,
                    on_step_end=_on_step_end,
                )
            finally:
                execution_time = time.time() - start_time
                # Start postprocess_s HERE, not after the teardown: _pw_teardown
                # is browser.close() + playwright.stop() (agent/registration.py),
                # and stop() terminates the node driver subprocess, which is not
                # free. Timing it after would leave that window in no phase at
                # all, and the whole point of this breakdown is that the spans
                # account for identify_s rather than leaving unexplained residue.
                _t_postprocess = time.perf_counter()
                teardown = getattr(agent, "_pw_teardown", None)
                if teardown:
                    try:
                        await teardown()
                    except Exception as e:
                        logger.warning(f"Playwright teardown error (suppressed): {e}")

            logger.info(f"✅ Agent completed in {execution_time:.1f}s")

            # ========================================
            # TOKEN USAGE EXTRACTION from browser-use
            # ========================================
            # Extract actual token usage from AgentHistoryList.usage (UsageSummary)
            token_usage = {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "cached_tokens": 0,
                "actual_cost": 0.0,
            }

            # Debug: Log agent_result structure
            logger.info(f"🔍 DEBUG: agent_result type = {type(agent_result)}")
            logger.info(
                f"🔍 DEBUG: hasattr(agent_result, 'usage') = {hasattr(agent_result, 'usage')}"
            )

            if hasattr(agent_result, "usage") and agent_result.usage:
                usage = agent_result.usage
                logger.info(f"🔍 DEBUG: usage type = {type(usage)}")

                # Try to dump the usage object for full visibility
                try:
                    if hasattr(usage, "model_dump"):
                        logger.info(f"🔍 DEBUG: usage.model_dump() = {usage.model_dump()}")
                    elif hasattr(usage, "__dict__"):
                        logger.info(f"🔍 DEBUG: usage.__dict__ = {usage.__dict__}")
                except Exception as e:
                    logger.warning(f"🔍 DEBUG: Could not dump usage object: {e}")

                # Extract token counts from UsageSummary.
                #
                # actual_cost is NOT comparable across the browser-use
                # 0.12.6/0.13.7 boundary. Up to 0.12.6, UsageSummary.total_cost
                # was total_prompt_cost + total_completion_cost +
                # total_prompt_cached_cost, but total_prompt_cost ALREADY
                # included the cached-read cost via the
                # TokenCostCalculated.prompt_cost property — so cached tokens
                # were charged twice. 0.13.7 dropped the trailing term
                # (tokens/service.py:497), charging them once.
                #
                # Measured on the 30-run 2026-07-31 baseline: fitting
                # cost = a*(prompt-cached) + b*cached + c*completion recovers
                # litellm's exact gemini-3.5-flash input ($1.50/1M) and output
                # ($9.00/1M) rates with zero residual, and b = $0.30/1M against
                # a real cache_read_input_token_cost of $0.15/1M — exactly 2x.
                # The fix lowers reported cost by $0.15/1M * cached_tokens
                # (~$0.0018/run, ~3.8% of run total_cost). That drop is
                # bookkeeping, not efficiency: do not read it as a saving, and
                # adjust the baseline before gating cost across the boundary.
                token_usage = {
                    "input_tokens": getattr(usage, "total_prompt_tokens", 0) or 0,
                    "output_tokens": getattr(usage, "total_completion_tokens", 0) or 0,
                    "total_tokens": getattr(usage, "total_tokens", 0) or 0,
                    "cached_tokens": getattr(usage, "total_prompt_cached_tokens", 0) or 0,
                    "actual_cost": getattr(usage, "total_cost", 0.0) or 0.0,
                }

                logger.info("📊 ACTUAL TOKEN USAGE from browser-use:")
                logger.info(f"   Input tokens (prompt): {token_usage['input_tokens']}")
                logger.info(f"   Output tokens (completion): {token_usage['output_tokens']}")
                logger.info(f"   Total tokens: {token_usage['total_tokens']}")
                logger.info(f"   Cached tokens: {token_usage['cached_tokens']}")
                logger.info(f"   Actual cost: ${token_usage['actual_cost']:.6f}")
            else:
                logger.warning("⚠️ No token usage data available from agent_result.usage")

                # Fallback: Try agent.token_cost_service if available
                if hasattr(agent, "token_cost_service"):
                    logger.info("🔍 DEBUG: Trying fallback via agent.token_cost_service...")
                    try:
                        usage_summary = await agent.token_cost_service.get_usage_summary()
                        if usage_summary:
                            logger.info(f"🔍 DEBUG: Fallback usage_summary = {usage_summary}")
                            token_usage = {
                                "input_tokens": getattr(usage_summary, "total_prompt_tokens", 0)
                                or 0,
                                "output_tokens": getattr(
                                    usage_summary, "total_completion_tokens", 0
                                )
                                or 0,
                                "total_tokens": getattr(usage_summary, "total_tokens", 0) or 0,
                                "cached_tokens": getattr(
                                    usage_summary, "total_prompt_cached_tokens", 0
                                )
                                or 0,
                                "actual_cost": getattr(usage_summary, "total_cost", 0.0) or 0.0,
                            }
                            logger.info("📊 TOKEN USAGE from fallback (token_cost_service):")
                            logger.info(f"   Total tokens: {token_usage['total_tokens']}")
                    except Exception as e:
                        logger.warning(f"⚠️ Could not get usage from token_cost_service: {e}")

            # Check if agent actually used the custom action
            if hasattr(agent_result, "history"):
                custom_action_calls = 0
                execute_js_calls = 0
                for step in agent_result.history:
                    # find_unique_locator is a registered custom action — it does NOT appear in
                    # model_fields_set, which only covers native browser-use Pydantic actions.
                    # Count it from ActionResult.metadata, which the action handler populates
                    # on every successful call (failed calls have no metadata).
                    if hasattr(step, "result") and step.result:
                        for action_result in step.result:
                            if (
                                hasattr(action_result, "metadata")
                                and isinstance(action_result.metadata, dict)
                                and action_result.metadata.get("element_id")
                                and action_result.metadata.get("found")
                                and action_result.metadata.get("best_locator")
                            ):
                                custom_action_calls += 1
                    # execute_js IS a native browser-use action with a Pydantic model, so
                    # model_fields_set correctly reflects its usage.
                    if step.model_output and step.model_output.action:
                        for action_model in step.model_output.action:
                            if "execute_js" in action_model.model_fields_set:
                                execute_js_calls += 1

                logger.info(
                    f"📊 Action usage: find_unique_locator={custom_action_calls}, execute_js={execute_js_calls}"
                )

                if custom_action_calls == 0 and execute_js_calls > 0:
                    logger.warning(
                        "⚠️ Agent used execute_js instead of find_unique_locator custom action!"
                    )
                    logger.warning(
                        "   This may indicate the custom action wasn't properly registered or visible to the agent"
                    )
                elif custom_action_calls > 0:
                    logger.info(
                        f"✅ Agent successfully used find_unique_locator custom action {custom_action_calls} times"
                    )

            # ========================================
            # METRICS LOGGING: LLM Call Count
            # ========================================
            # Track LLM calls from agent history for cost tracking
            # Phase: Error Handling and Logging | Requirements: 6.1, 6.2, 6.3, 9.5
            llm_call_count = 0
            if hasattr(agent_result, "history") and agent_result.history:
                # Count steps that involved LLM calls (agent actions); step 0 is the page we opened
                llm_call_count = sum(
                    getattr(getattr(step, "metadata", None), "step_number", None) != 0
                    for step in agent_result.history
                )
                logger.info(f"📊 METRIC: Total LLM calls in workflow: {llm_call_count}")

            logger.info(f"📊 METRIC: Workflow execution time: {execution_time:.2f}s")

            # ========================================
            # EXTRACT RESULTS FROM CUSTOM ACTION METADATA
            # ========================================
            # The only source of a result: what the model itself says, in done() or anywhere
            # else, was never checked against the page and is not read.
            results_list = []
            # element_id -> the payload that was rejected below. Kept out of
            # results_list so a later successful call for the same element still
            # wins; read by the backfill to report WHY a locator is missing.
            rejected_payloads: dict = {}

            if hasattr(agent_result, "history") and agent_result.history:
                logger.info("🎯 Extracting results from custom action metadata...")

                for idx, step in enumerate(agent_result.history):
                    if hasattr(step, "result") and step.result:
                        if isinstance(step.result, list):
                            for action_result in step.result:
                                if hasattr(action_result, "metadata") and isinstance(
                                    action_result.metadata, dict
                                ):
                                    metadata = action_result.metadata
                                    elem_id = metadata.get("element_id")
                                    if _refusal_stands(rejected_payloads, elem_id, metadata):
                                        continue

                                    # Check if this is a custom action result with locator data
                                    if (
                                        elem_id
                                        and metadata.get("found")
                                        and metadata.get("best_locator")
                                    ):
                                        logger.info(
                                            f"   ✅ Found custom action result for {elem_id}: {metadata.get('best_locator')}"
                                        )

                                        # Check if we already have this element
                                        existing_idx = next(
                                            (
                                                i
                                                for i, r in enumerate(results_list)
                                                if r.get("element_id") == elem_id
                                            ),
                                            None,
                                        )

                                        if existing_idx is None:
                                            # First occurrence, add it
                                            metadata["metrics"] = {"custom_action_used": True}
                                            results_list.append(metadata)
                                        else:
                                            # Already have it (agent retry/update), replace with latest
                                            logger.info(
                                                f"   🔄 Updating {elem_id} with latest result"
                                            )
                                            metadata["metrics"] = {"custom_action_used": True}
                                            results_list[existing_idx] = metadata
                                    elif elem_id:
                                        # Not found, or found without a locator.
                                        # Either way it carries the engine's
                                        # reason — the only copy of it.
                                        # A refusal (bs #72: named no element) never
                                        # replaces an earlier rejection: that one was checked.
                                        if not (
                                            metadata.get("evidence") == "none"
                                            and elem_id in rejected_payloads
                                        ):
                                            rejected_payloads[elem_id] = metadata

                if results_list:
                    logger.info(
                        f"   🎉 Extracted {len(results_list)}/{len(elements)} elements via custom action metadata"
                    )
                else:
                    logger.warning("   ⚠️  No custom action results found in metadata")

            workflow_completed = len(results_list) == len(elements)
            logger.info(
                f"📝 Workflow completed: {workflow_completed}, Results: {len(results_list)}"
            )

            # Elements still missing an entry — none extracted, or only some — are
            # backfilled once, below.
            if not results_list:
                logger.error("Could not extract any element results from workflow")

            # best_locator is the address the agent step proved (text, identity, action fit,
            # checker): nothing here picks another one. all_locators reports it first, then the
            # other unique and valid ones; a group's address matches many by design.
            for result in results_list:
                best = result["best_locator"]
                entries = result.get("all_locators") or []
                if result.get("element_type") != "collection":
                    entries = [e for e in entries if e.get("unique") and e.get("valid")]
                if entries:
                    result["all_locators"] = sorted(entries, key=lambda e: e.get("locator") != best)
                logger.info(f"   ✅ {result['element_id']}: {best} ({len(entries)} locators)")

            # Backfill the elements that produced no entry at all: one the agent
            # never called find_unique_locator for, and one it reported as
            # found=False (the extraction above only records found payloads).
            # Without this they are indistinguishable from elements that were
            # never requested, and `failed` below can only ever be 0.
            reported_ids = {r.get("element_id") for r in results_list}
            for elem in elements:
                elem_id = elem.get("id")
                if elem_id in reported_ids:
                    continue
                record = _not_found_record(elem, "No locator reported by the agent")
                rejected = rejected_payloads.get(elem_id)
                if rejected:
                    # Keep the engine's own diagnosis — error, error_type,
                    # semantic_match, whatever it recorded — but never its found
                    # or identity claims: a payload rejected for claiming found
                    # without a locator must not re-enter as found, and the
                    # requested description is the canonical one.
                    #
                    # metrics is the same exception as approach_metrics below:
                    # this element resolved nothing, so custom_action_used must
                    # stay False. A rejected payload carrying its own metrics
                    # would otherwise ride the overlay in and re-inflate the
                    # custom-action tally the NL backend's tool computes.
                    own_metrics = record["metrics"]
                    record.update(rejected)
                    record["metrics"] = own_metrics
                    record["element_id"] = elem_id
                    record["description"] = elem.get("description")
                    record["found"] = False
                    # A payload may carry error=None explicitly; .get(default)
                    # downstream would not replace that, so coalesce here.
                    record["error"] = record["error"] or "No locator reported by the agent"
                    # approach_metrics is the exception: element_approach_metrics
                    # feeds a strategy-distribution chart that buckets elements by
                    # fallback_depth, and every row in it today is an element that
                    # WAS located. Failures stamp depth 7, so passing them through
                    # would inflate that bucket with elements the tier did not
                    # actually resolve. Failure-side strategy data needs its own
                    # decision (consistent stamping + a chart that splits the two),
                    # not a side effect of this backfill.
                    record.pop("approach_metrics", None)
                logger.warning(f"   ❌ {elem_id}: {record['error']}")
                results_list.append(record)

            # What the agent did by itself after our typing and the test needs too (own_step.py)
            own_steps = getattr(agent, "_own_steps", None)
            for result in results_list:
                if isinstance(own_steps, dict) and result.get("found"):
                    result.update(own_steps.get(result.get("element_id")) or {})

            # How a repaired step was done, and the step that stopped the run (held_steps.py)
            held = getattr(agent, "_held_answers", None)
            for result in results_list:
                if isinstance(held, dict):
                    result.update(held.get(result.get("element_id")) or {})

            dialogs = getattr(agent, "_dialogs_without_rule", {})
            for result in results_list:
                if kinds := dialogs.get(result.get("element_id")):
                    result["dialogs"] = kinds

            # Calculate metrics
            successful = sum(1 for r in results_list if r.get("found", False))
            failed = len(results_list) - successful

            # ========================================
            # METRICS LOGGING: Cost Calculation
            # ========================================
            # Actual cost is calculated by browser-use's TokenCostService
            # Phase: Error Handling and Logging | Requirements: 6.1, 6.2, 6.3, 9.5

            # Only log cost metrics if TRACK_LLM_COSTS is enabled
            if _nl_settings and _nl_settings.TRACK_LLM_COSTS:
                # Calculate average metrics
                avg_llm_calls_per_element = (
                    llm_call_count / len(elements) if len(elements) > 0 else 0
                )

                logger.info("=" * 80)
                logger.info("📊 WORKFLOW COST METRICS")
                logger.info("=" * 80)
                logger.info(f"Total LLM calls: {llm_call_count}")
                logger.info(f"Average LLM calls per element: {avg_llm_calls_per_element:.1f}")
                logger.info(f"Actual cost (from browser-use): ${token_usage['actual_cost']:.6f}")
                logger.info(
                    f"Cost per element: ${token_usage['actual_cost'] / len(elements):.6f}"
                    if len(elements) > 0
                    else "N/A"
                )
                logger.info(f"Total execution time: {execution_time:.2f}s")
                logger.info(
                    f"Average time per element: {execution_time / len(elements):.2f}s"
                    if len(elements) > 0
                    else "N/A"
                )
                logger.info("--- TOKEN METRICS ---")
                logger.info(f"Total tokens: {token_usage['total_tokens']}")
                logger.info(f"Input tokens (prompt): {token_usage['input_tokens']}")
                logger.info(f"Output tokens (completion): {token_usage['output_tokens']}")
                logger.info(f"Cached tokens: {token_usage['cached_tokens']}")
                logger.info("=" * 80)

            # ========================================
            # VALIDATION VERIFICATION BEFORE WORKFLOW COMPLETION
            # ========================================
            # Verify all elements have proper validation data
            logger.info("🔍 Verifying validation data for all elements...")

            validation_issues = []
            elements_without_validation = []
            elements_not_unique = []
            elements_not_valid = []

            for result in results_list:
                elem_id = result.get("element_id", "unknown")

                # Check if element has validated=True
                if not result.get("validated", False):
                    validation_issues.append(f"{elem_id}: missing validated=True")
                    elements_without_validation.append(elem_id)

                # Check if element has count=1 and unique=True (only for found elements)
                if result.get("found", False):
                    count = result.get("count", 0)
                    unique = result.get("unique", False)
                    valid = result.get("valid", False)
                    element_type = result.get("element_type", "single")

                    # Collections are EXPECTED to have count > 1 and unique=False
                    if element_type == "collection":
                        # For collections, check if count > 1 and valid=True
                        if count > 1 and valid:
                            logger.debug(
                                f"   ✅ {elem_id}: Collection with {count} elements (expected)"
                            )
                        else:
                            validation_issues.append(
                                f"{elem_id}: Invalid collection (count={count}, valid={valid})"
                            )
                            if not valid:
                                elements_not_valid.append(elem_id)
                            if count <= 1:
                                elements_not_unique.append(elem_id)
                    else:
                        # For single elements, require count=1 and unique=True
                        if count != 1 or not unique:
                            validation_issues.append(
                                f"{elem_id}: count={count}, unique={unique} (expected count=1, unique=True)"
                            )
                            elements_not_unique.append(elem_id)

                        if not valid:
                            validation_issues.append(
                                f"{elem_id}: valid={valid} (expected valid=True)"
                            )
                            elements_not_valid.append(elem_id)

            # Log validation summary
            if validation_issues:
                logger.warning(
                    f"⚠️ Validation issues found for {len(validation_issues)} element(s):"
                )
                for issue in validation_issues:
                    logger.warning(f"   - {issue}")
            else:
                logger.info("✅ All elements have complete validation data")

            # Create validation summary for results
            validation_summary = {
                "total_elements": len(results_list),
                "elements_with_validation": len(results_list) - len(elements_without_validation),
                "elements_without_validation": len(elements_without_validation),
                "elements_unique": len(
                    [r for r in results_list if r.get("unique", False) and r.get("found", False)]
                ),
                "elements_not_unique": len(elements_not_unique),
                "elements_valid": len(
                    [r for r in results_list if r.get("valid", False) and r.get("found", False)]
                ),
                "elements_not_valid": len(elements_not_valid),
                "validation_issues": validation_issues,
                "elements_without_validation_list": elements_without_validation,
                "elements_not_unique_list": elements_not_unique,
                "elements_not_valid_list": elements_not_valid,
            }

            logger.info("📊 Validation Summary:")
            logger.info(f"   Total elements: {validation_summary['total_elements']}")
            logger.info(
                f"   Elements with validation: {validation_summary['elements_with_validation']}/{validation_summary['total_elements']}"
            )
            logger.info(
                f"   Elements with unique locators: {validation_summary['elements_unique']}/{successful}"
            )
            logger.info(
                f"   Elements with valid locators: {validation_summary['elements_valid']}/{successful}"
            )

            if validation_issues:
                logger.warning(f"   ⚠️ {len(validation_issues)} validation issue(s) detected")
            # ========================================

            # CRITICAL: Only consider workflow successful if ALL elements have unique locators
            # This ensures we don't proceed with placeholder locators or non-unique locators.
            # Measured per requested element id, not by count: an entry for an id
            # nobody asked for must not stand in for a requested one that is missing.
            found_ids = {r.get("element_id") for r in results_list if r.get("found", False)}
            all_found = bool(elements) and all(e.get("id") in found_ids for e in elements)

            # ========================================
            # COLLECT ELEMENT APPROACH METRICS
            # ========================================
            # Extract approach_metrics from each element result for pattern analysis
            # This enables tracking which locator approach worked best for different element types
            from urllib.parse import urlparse

            url_domain = urlparse(url).netloc if url else ""

            element_approach_metrics = []
            for result in results_list:
                approach_data = result.get("approach_metrics")
                if approach_data:
                    # Create new dict to avoid mutating original result
                    approach_entry = {
                        **approach_data,
                        "element_id": result.get("element_id", ""),
                        "url_domain": url_domain,
                    }
                    element_approach_metrics.append(approach_entry)

            postprocess_s = time.perf_counter() - _t_postprocess

            return {
                "success": all_found,  # Changed from 'successful > 0' to require ALL elements found
                "workflow_mode": True,
                "workflow_completed": workflow_completed,
                "results": results_list,
                "page_status": page_status,
                "summary": {
                    "total_elements": len(elements),
                    "successful": successful,
                    "failed": failed,
                    "success_rate": successful / len(elements) if len(elements) > 0 else 0,
                    # Cost tracking metrics
                    "total_llm_calls": llm_call_count,
                    "avg_llm_calls_per_element": llm_call_count / len(elements)
                    if len(elements) > 0
                    else 0,
                    "custom_actions_enabled": True,  # always; NLRF reads the field
                    # Actual token usage from browser-use
                    "total_tokens": token_usage["total_tokens"],
                    "input_tokens": token_usage["input_tokens"],
                    "output_tokens": token_usage["output_tokens"],
                    "cached_tokens": token_usage["cached_tokens"],
                    "actual_cost": token_usage["actual_cost"],
                    # Per-element approach metrics for pattern analysis
                    "element_approach_metrics": element_approach_metrics,
                    # identify_s phase breakdown (2026-07-26 efficiency check).
                    # The backend adds submit_s and poll_wait_s on its side.
                    "phase_timings": {
                        "queue_s": round(queue_s, 3),
                        "session_setup_s": round(session_setup_s, 3),
                        "agent_setup_s": round(agent_setup_s, 3),
                        "agent_run_s": round(execution_time, 3),
                        "postprocess_s": round(postprocess_s, 3),
                    },
                    "agent_diagnostics": extract_agent_diagnostics(
                        agent_result, dom_samples, llm_durations
                    ),
                },
                "validation_summary": validation_summary,  # Add validation summary to results
                "execution_time": execution_time,
                "session_id": str(id(session)),
            }

        except Exception as e:
            logger.error(f"❌ Workflow task error: {e}", exc_info=True)
            return {
                "success": False,
                "workflow_mode": True,
                "error": str(e),
                "results": [],  # nobody looked, so no element is "not found"
                "summary": {
                    "total_elements": len(elements),
                    "successful": 0,
                    "failed": len(elements),
                    "success_rate": 0,
                },
            }
        finally:
            # Playwright cache cleanup removed — no module-level cache exists.
            # Each custom action creates and destroys its own Playwright instance.

            # Task 19: do NOT clean up here. Deposit the handles for the sync
            # wrapper, which runs cleanup AFTER publishing the completed status.
            # This finally runs on success and on exception, so a session whose
            # start() failed is still captured for cleanup.
            cleanup_handles["session"] = session
            cleanup_handles["connected_browser"] = connected_browser
            cleanup_handles["playwright_instance"] = playwright_instance
            cleanup_handles["browser_pid"] = browser_pid

    # Run the async workflow
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)  # unset in finally before loop.close()
    try:
        results = loop.run_until_complete(run_unified_workflow())

        # Update task status
        task_processor.update_task(
            task_id,
            {
                "status": "completed",
                "completed_at": time.time(),
                "message": f"Workflow completed: {results['summary']['successful']}/{results['summary']['total_elements']} elements found",
                "results": results,
            },
        )

        logger.info(f"🎉 Workflow task {task_id} completed successfully")
        if "summary" in results and "success_rate" in results["summary"]:
            logger.info(f"   Success rate: {results['summary']['success_rate'] * 100:.1f}%")

    except Exception as e:
        logger.exception(f"❌ Failed to execute workflow task {task_id}: {e}")
        task_processor.update_task(
            task_id,
            {
                "status": "completed",
                "completed_at": time.time(),
                "message": f"Workflow failed: {str(e)}",
                "results": {
                    "success": False,
                    "workflow_mode": True,
                    "error": str(e),
                    "results": [],
                    "summary": {
                        "total_elements": len(elements),
                        "successful": 0,
                        "failed": len(elements),
                    },
                },
            },
        )
    finally:
        # Task 19 (TIER-0 0.2): browser cleanup runs HERE, after the task was
        # marked completed above — the polling client already has its results
        # and stops waiting. The worker thread (and thus the concurrency slot's
        # real capacity — executor max_workers == max_concurrent_tasks) is
        # still held until Chrome is confirmed dead, so cleanup cannot leak:
        # same guarantees as before, minus the user-visible wait.
        try:
            loop.run_until_complete(
                cleanup_browser_resources(
                    session=cleanup_handles.get("session"),
                    connected_browser=cleanup_handles.get("connected_browser"),
                    playwright_instance=cleanup_handles.get("playwright_instance"),
                    browser_pid=cleanup_handles.get("browser_pid"),
                )
            )
        except Exception as cleanup_error:
            # Results are already published; a cleanup failure must never
            # clobber them. The orphan-detection logging inside
            # cleanup_browser_resources() and the PID-scoped cleanup_worker
            # remain the safety net for leaked Chrome processes.
            logger.error(
                f"⚠️ Post-completion browser cleanup failed: {cleanup_error}", exc_info=True
            )

        # Unset the thread-local loop BEFORE closing it.
        # ThreadPoolExecutor reuses worker threads; without this, the next task
        # on the same thread would inherit the closed loop from set_event_loop()
        # above and fail immediately. asyncio.run() / asyncio.Runner follow the
        # same pattern: set_event_loop(None) then loop.close().
        asyncio.set_event_loop(None)
        loop.close()
