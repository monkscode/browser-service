"""
What a performed step did to the page, only what was SEEN (roadmap 2026-12-25, step 1e).

Read before and after a click, submit, select, check or uncheck: the page's address, the open tabs, and,
when the step's own element is a box or leads to one, whether it is ticked. The log gets one line per step.
The model gets a tick or a new address that was seen, else nothing: most real changes of a page show in none of these
three, and a model told "nothing happened" clicks again and flips a toggle back.

Limits: what comes after the settling wait is not seen (a slow server, a choice that opens a page, a new tab
after Playwright's own click: browser-use's click event waits half a second, that one does not), nor an
address inside a frame. What the page does by its own timer between the two reads, such as opening a tab, is
taken for the step's.

Referenced by: agent/registration.py
Depends on: locators/step_target.py (what counts as a box)
"""

import asyncio
import logging
from collections.abc import Callable
from typing import Any
from urllib.parse import unquote, unquote_plus, urlsplit

from browser_service.locators.step_target import _BOX_JS

logger = logging.getLogger(__name__)

EFFECT_ACTIONS = frozenset({"click", "submit", "select", "check", "uncheck"})

# The most one read may take, before and after the action each.
_READ_S = 0.5
_ADDRESS_CHARS = 80

# null for an element that has left the page: what took its place may be another one.
_TICKED_JS = f"""
(el) => {{
    const box = el.isConnected ? ({_BOX_JS})(el, false) : null;
    return box && box.ticked;
}}
"""


async def _box(locate, locators) -> tuple[Any, bool | None]:
    """The first of ``locators`` that leads to a box, as an ElementHandle, and its state."""
    for locator in filter(None, locators):
        handle = await locate(locator).element_handle(timeout=_READ_S * 1000)
        ticked = await handle.evaluate(_TICKED_JS)
        if ticked is not None:
            return handle, ticked
    return None, None


async def look_before(page, locate: Callable[[str], Any], *locators: str | None) -> dict | None:
    """What ``seen_after`` compares with; None when the page cannot be read. Never raises.
    ``locators``: the step's element, then the hidden box it stands for; ``locate`` makes the Locator."""
    try:
        before = {"url": page.url, "tabs": list(page.context.pages), "box": None, "ticked": None}
    except Exception:
        return None
    try:
        before["box"], before["ticked"] = await asyncio.wait_for(_box(locate, locators), _READ_S)
    except Exception as e:
        logger.debug(f"   the step's element was not read as a box ({type(e).__name__})")
    return before


def _place(url: str) -> str:
    """Host and path of a web address, "" for any other. Its query, fragment and user name stay out."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        return ""
    return parts.netloc.rpartition("@")[2] + parts.path


async def seen_after(page, before: dict | None, hide: Callable[[str], str]) -> tuple[str, str]:
    """(for the model, for the log): the first is "" when no change was seen. Never raises.
    ``hide`` gives "" for a text that shows an org secret."""
    if before is None:
        return "", "the page could not be read before it"
    told, logged = [], []
    try:
        if before["box"] is not None:
            try:
                ticked = await asyncio.wait_for(before["box"].evaluate(_TICKED_JS), _READ_S)
            except Exception:  # the page moved on, or is busy
                ticked = None
            if ticked is not None and ticked is not before["ticked"]:
                told.append(f"box now {'ticked' if ticked else 'unticked'}")
        url = page.url
        if url != before["url"]:
            place = _place(url)
            forms = (place, unquote(place), unquote_plus(place))
            if place != _place(before["url"]) and all(map(hide, forms)):
                if len(place) > _ADDRESS_CHARS:
                    place = place[: _ADDRESS_CHARS - 3] + "..."
                told.append(f"page moved to {place}")
            else:
                logged.append("the address changed, in a part that is not shown")
        if any(tab not in before["tabs"] for tab in page.context.pages):
            # For the log only: the finder stays on the page it knows, and a model sent to the new tab loses its next element.
            logged.append("a new tab opened")
    except Exception as e:
        logged.append(f"the page could not be read after it ({type(e).__name__})")
    return (
        "".join(f" · {change}" for change in told),
        ", ".join(told + logged) or "no address, tab or tick change seen",
    )
