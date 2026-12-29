"""
The one place that reads and drives browser-use's live browser session.

Our code asks here for the element list, the node behind a number, the page's own
connection, the view's size or a click; the names browser-use gives them, its private
ones included, stay in this file. browser-use 1.0 has none of them (its browser session
and its dom package are gone), so all of this is replaced there.

Other places that use browser-use, each already one place for one thing:
- tasks/workflow.py: builds and starts the session, the model client and the Agent, and
  reads the run's history and token usage
- agent/registration.py: registers our tool (Tools, ActionResult)
- agent/page_list.py: the page list the model is shown (wraps the DOM serializer)
- agent/real_click.py: whether something covers an element before its click (wraps a watchdog)
- browser/extensions.py: one run at a time unpacks the extensions (wraps the profile)
- agent/own_events.py: the event buses of each run (wraps bubus, browser-use's own library)
- agent/openrouter_client.py: the OpenRouter client (wraps ChatOpenRouter)
- agent/element_verifier.py: the message classes of its one model call
- browser/session.py: a session manager no run uses
- browser/cleanup.py: the public ``cdp_url`` of a session that is being closed
- the fields of a DOM node (node_name, attributes, absolute_position, xpath, ...), read
  where a node is used: registration.py, read_step_identity.py, page_list.py

Referenced by: agent.registration, agent.read_step_identity, agent.dialogs, agent.real_click, tasks.workflow,
browser.cleanup
Depends on: browser-use 0.13.7 (BrowserSession, its watchdogs, browser.events)
"""

import logging
import re
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)


def current_elements(browser_session) -> Optional[Dict[Any, Any]]:
    """The map the agent's index came from, None when there is none. A read step uses only
    this one, never all_elements(): in browser-use
    0.13.7 a scroll's clear_cache() only rebinds the watchdog's selector_map to None
    (browser/watchdogs/dom_watchdog.py:848-850), while the session's
    _cached_selector_map still holds the pre-scroll dict (browser/session.py:2474),
    and get_selector_map() returns that cached dict first (session.py:2716-2721).
    Nothing is rebuilt or renumbered, but after a scroll that dict no longer
    matches the page. K reads the watchdog's map, so after a scroll it sees "no
    selector map" and fails closed (Review Focus 1)."""
    watchdog = getattr(browser_session, "_dom_watchdog", None)
    selector_map = getattr(watchdog, "selector_map", None)
    if isinstance(selector_map, dict) and selector_map:
        return selector_map
    return None


async def all_elements(browser_session) -> Dict[Any, Any]:
    """The last map the session kept (it outlives a scroll), else the current one, else {}.
    A cache read: no CDP call."""
    return await browser_session.get_selector_map()


def kept_elements(browser_session) -> Optional[Dict[Any, Any]]:
    """Only the map the session kept."""
    return getattr(browser_session, "_cached_selector_map", None)


async def element_behind(browser_session, number: int):
    """The node the agent's number stands for, None when the list has no such number."""
    return await browser_session.get_element_by_index(number)


def view_size(browser_session) -> Tuple[int, int]:
    """Width and height of the view the agent's screenshot shows, in CSS pixels."""
    return getattr(browser_session, "_original_viewport_size", None) or (1920, 1080)


def is_connected(browser_session) -> bool:
    """browser-use's own flag, no round trip."""
    return browser_session.is_cdp_connected


def open_tabs(browser_session) -> list[str]:
    """The ids of the open tabs, oldest first, from browser-use's own list (no browser call); [] when it has none."""
    try:
        targets = browser_session.session_manager.get_all_page_targets()
        return [target.target_id for target in targets if target.target_type == "page"]
    except Exception:  # noqa: BLE001 — a session that is closing keeps no list
        return []


def agent_tab(browser_session) -> Optional[str]:
    """The id of the tab the agent is on, None between two tabs."""
    return getattr(browser_session, "agent_focus_target_id", None)


async def current_url(browser_session) -> str:
    """The address of the page the agent is on."""
    return await browser_session.get_current_page_url()


def root_client(browser_session) -> Any:
    """browser-use's connection to the whole browser, None before it is there."""
    return getattr(browser_session, "_cdp_client_root", None)


def keep_dialog_message(browser_session, message: str) -> None:
    """A dialog's words, for the page state the model is shown next."""
    browser_session._closed_popup_messages.append(message)


def launched_pid(browser_session) -> Optional[int]:
    """The process id of the Chrome browser-use started itself, None when it does not say."""
    pid = getattr(getattr(browser_session, "_local_browser_watchdog", None), "browser_pid", None)
    return pid if isinstance(pid, int) and pid > 0 else None


async def _sent(browser_session, event) -> Any:
    event = browser_session.event_bus.dispatch(event)
    await event
    return await event.event_result(raise_if_any=True, raise_if_none=False)


async def type_text(browser_session, node, text: str, secret: Optional[str]) -> Any:
    """Clear the field and type. ``secret`` is the NAME when text is an org secret: browser-use then
    logs ``<NAME>``."""
    from browser_use.browser.events import TypeTextEvent

    return await _sent(
        browser_session,
        TypeTextEvent(
            node=node,
            text=text,
            clear=True,
            is_sensitive=secret is not None,
            sensitive_key_name=secret,
        ),
    )


async def click(browser_session, node) -> Any:
    """Click; a dict with ``validation_error`` when browser-use refuses (a file input, a <select>)."""
    from browser_use.browser.events import ClickElementEvent

    return await _sent(browser_session, ClickElementEvent(node=node))


async def select_option(browser_session, node, text: str) -> Any:
    """Pick the option with this text; {"success": "true"} when it held."""
    from browser_use.browser.events import SelectDropdownOptionEvent

    return await _sent(browser_session, SelectDropdownOptionEvent(node=node, text=text))


async def cdp_session_of(browser_session, target_id=None):
    """browser-use's own connection to the target (page or frame) a node lives in; without one, to the page
    the agent is on."""
    return await browser_session.get_or_create_cdp_session(target_id=target_id, focus=False)


async def cdp_call(
    cdp_session, method: str, params: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Fail closed on a page-JS error: a CDP response that carries ``exceptionDetails``
    (e.g. a throwing evaluated function) is NOT a successful result — Runtime domain
    calls return HTTP-success with the thrown Error object standing in for the return
    value, which a caller reading it as an array/object would silently misread as
    empty/false rather than as a broken read."""
    domain, name = method.split(".", 1)
    call = getattr(getattr(cdp_session.cdp_client.send, domain), name)
    result = await call(params=params, session_id=cdp_session.session_id)
    if isinstance(result, dict) and result.get("exceptionDetails"):
        raise RuntimeError(f"{method} raised: {result['exceptionDetails']!r}")
    return result


# CDP URL pattern: ws[s]://HOST:PORT/devtools/browser/UUID
# Supports: ws://, wss://, IPv4, IPv6, hostnames
_CDP_URL_PATTERN = re.compile(r"^wss?://[^\s/]+/devtools/browser/")


def _extract_cdp_host_port(cdp_url: str) -> str:
    """Extract host:port from CDP URL for cleaner logging."""
    if "/devtools/" in cdp_url:
        return cdp_url.split("/devtools/")[0]
    return cdp_url


def cdp_url_of(browser_session) -> Optional[str]:
    """
    Get CDP URL from browser_session using multiple fallback strategies.

    This function is pure: it only reads from browser_session and returns the
    URL. It intentionally does NOT write to any module-level globals in
    cleanup.py — those globals are shared across concurrent tasks and the
    "last writer wins" semantics would cause one session's cleanup to target
    another session's browser. The primary cleanup path (browser_pid captured
    in workflow.py right after session.start()) is the only reliable mechanism
    for concurrent use.

    Strategies (in priority order):
    1. Direct cdp_url attribute
    2. cdp_client.url attribute
    3. Search all public attributes for WebSocket DevTools URL pattern

    Args:
        browser_session: The browser-use session object

    Returns:
        CDP URL string if found, None otherwise
    """
    if not browser_session:
        return None

    # Strategy 1: Direct cdp_url attribute (most common).
    # The read sits inside the try, not behind a hasattr() guard: hasattr()
    # performs the read itself and swallows only AttributeError, so a property
    # raising anything else would escape before the try was entered and skip
    # the remaining strategies.
    try:
        cdp_url = getattr(browser_session, "cdp_url", None)
        if cdp_url and _CDP_URL_PATTERN.match(cdp_url):
            logger.info(
                f"✅ CDP URL from browser_session.cdp_url: {_extract_cdp_host_port(cdp_url)}"
            )
            return cdp_url
    except Exception as e:
        logger.debug(f"Strategy 1 (cdp_url): {e}")

    # Strategy 2: cdp_client.url attribute. Same shape as strategy 1 — and the
    # one that matters: browser-use's BrowserSession.cdp_client asserts the CDP
    # client is initialised, so reading it on a session that has been reset
    # raises AssertionError rather than AttributeError.
    try:
        cdp_client = getattr(browser_session, "cdp_client", None)
        cdp_url = getattr(cdp_client, "url", None)
        if cdp_url and _CDP_URL_PATTERN.match(cdp_url):
            logger.info(f"✅ CDP URL from cdp_client.url: {_extract_cdp_host_port(cdp_url)}")
            return cdp_url
    except Exception as e:
        logger.debug(f"Strategy 2 (cdp_client.url): {e}")

    # Strategy 3: Search all public attributes for WebSocket DevTools URL
    logger.debug("🔍 Searching all attributes for CDP URL...")
    for attr in dir(browser_session):
        if attr.startswith("_"):
            continue
        try:
            value = getattr(browser_session, attr, None)
            if value and isinstance(value, str) and _CDP_URL_PATTERN.match(value):
                logger.info(
                    f"✅ CDP URL found in attribute '{attr}': {_extract_cdp_host_port(value)}"
                )
                return value
        except Exception:
            pass

    logger.warning("⚠️ Could not find CDP URL in browser_session")
    return None
