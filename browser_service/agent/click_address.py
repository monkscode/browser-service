"""The address of an element WE clicked must still lead to it alone after that click.

"Add three elements": the button's address ``.example button`` is one element until the first click adds a second button,
and the test's second click ends in a strict mode violation. The finder cannot know that; the page shows it right after
our own click.

Before the click the element is kept, with its other addresses that lead to it and to nothing else: those the finder
listed, then its role with its name, then its tag with its text. After the click, and before each thing the agent does
until our next element, the shipped address is counted again. More than one element in the same document, and the clicked
one still shown: the first kept address that still leads to it alone takes its place. It held on both sides of the click,
so the test can use it for every one. Nothing better, another document, or the element is gone: the address stays.
Nothing is counted before a click has reached the kept element itself: ours may have failed, or hit another one.

The finder and its order are not touched, and an address that stays one ships as ever. The result has left for the agent
by then, so the new address is laid over it at the end of the run, as ``own_step`` is.

Referenced by: agent/registration.py
Depends on: locators/pointed_identity.py (``proven``), locators/frame_locator.py, locators/stability.py
"""

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from browser_service.locators.css_tokens import quote_value, robot_safe
from browser_service.locators.frame_locator import add_frame, frame_root, strip_frame
from browser_service.locators.pointed_identity import proven
from browser_service.locators.stability import STABLE, classify_locator
from browser_service.locators.validation import convert_to_playwright_locator

logger = logging.getLogger(__name__)

_READ_S = 1.5
# The finder's own list is short; a longer one is not worth the wait before a click.
_MOST = 6
_NAME_CHARS = 60

# [tag, role, name] of a button or a link, its name as a person reads it; null for any other element.
_NAMED_JS = """
(e) => {
    const input = e.localName === 'input';
    const role = e.getAttribute('role')
        || (e.localName === 'button' || (input && ['submit', 'button'].includes(e.type)) ? 'button' : '')
        || (e.localName === 'a' && e.href ? 'link' : '');
    if (!['button', 'link', 'tab', 'menuitem'].includes(role)) return null;
    return [input ? '' : e.localName, role, e.getAttribute('aria-label') || (input ? e.value : e.innerText) || ''];
}
"""

_SHOWN_JS = "(e) => e.isConnected && e.checkVisibility()"

# Was the element clicked since? Heard on its way down, before the page's own code can stop it there.
_HEAR_JS = """
(e) => {
    const heard = { click: false };
    e.addEventListener('click', () => { heard.click = true; }, { capture: true, once: true });
    return heard;
}
"""


@dataclass
class _Clicked:
    id: str
    page: Any
    iframe: str | None
    address: str  # without its frame, as the others
    element: Any = None
    others: list[dict] = field(default_factory=list)
    heard: Any = None  # ``_HEAR_JS``


class ClickAddresses:
    """``hide`` returns another text for one that shows a secret."""

    def __init__(self, hide: Callable[[str], str]):
        self._hide = hide
        self._last: _Clicked | None = None
        self.answers: dict[str, dict] = {}  # element id -> what replaces its address in the result

    def _at(self, clicked: _Clicked):
        selector = convert_to_playwright_locator(clicked.address)[0]
        return frame_root(clicked.page, clicked.iframe).locator(selector)

    async def before_click(self, element_id: str, page, iframe: str | None, result: dict) -> None:
        """We are about to click the element of ``result``. Never raises."""
        self._last = None
        address = strip_frame(result.get("best_locator") or "", iframe)
        if not address or result.get("element_type") == "collection":
            return
        clicked = _Clicked(element_id, page, iframe, address)
        try:
            await asyncio.wait_for(self._keep(clicked, result.get("all_locators") or []), _READ_S)
            self._last = clicked if clicked.others else None
        except Exception as e:  # noqa: BLE001 — the address stays, as ever
            logger.debug(
                f"   the other addresses of {element_id} were not read ({type(e).__name__})"
            )

    async def _keep(self, clicked: _Clicked, listed: list[dict]) -> None:
        if await self._at(clicked).count() != 1:
            return
        clicked.element = await self._at(clicked).element_handle(timeout=1000)
        entries = [
            {**e, "locator": strip_frame(e["locator"], clicked.iframe)}
            for e in listed[:_MOST]
            if isinstance(e.get("locator"), str) and e.get("unique") and e.get("valid")
            if not e.get("action_misfit")
        ]
        tag, role, name = await clicked.element.evaluate(_NAMED_JS) or ("", "", "")
        quoted = quote_value(name, collapse=True) if len(name) <= _NAME_CHARS else ""
        named = [f"role={role}[name={quoted}]"] if quoted else []
        named += [f"{tag}:has-text({quoted})"] if quoted and tag else []
        entries += [{"type": "text", "locator": n} for n in named if robot_safe(n)]
        entries.sort(
            key=lambda e: classify_locator(e["locator"]) != STABLE
        )  # a place in a list comes last
        for entry in entries:
            one = entry["locator"]
            if one == clicked.address or self._hide(one) != one:
                continue
            if await proven(clicked.page, clicked.iframe, one, clicked.element, False) == (
                True,
                "same",
            ):
                clicked.others.append(entry)
        if clicked.others:
            clicked.heard = await clicked.element.evaluate_handle(_HEAR_JS)

    def replaced(self, element_id: str) -> None:
        """Another pick takes the place of the earlier one: what we know of that one's address goes with it."""
        self.answers.pop(element_id, None)
        if self._last and self._last.id == element_id:
            self._last = None

    def close(self) -> None:
        """Our next element is found: what the page does from here on is not that click's."""
        self._last = None

    async def count_again(self) -> None:
        """After our click, and before each thing the agent does then. Never raises."""
        if self._last is None:
            return
        try:
            await asyncio.wait_for(self._count_again(self._last), _READ_S)
        except Exception:  # noqa: BLE001 — another document, or the page is busy with one
            self._last = None

    async def _count_again(self, clicked: _Clicked) -> None:
        if not await clicked.heard.evaluate("(heard) => heard.click"):
            return  # the agent may still click it
        shown = await clicked.element.evaluate(_SHOWN_JS)
        if await self._at(clicked).count() < 2:
            return
        while shown and clicked.others:
            entry = clicked.others.pop(0)
            one = entry["locator"]
            if await proven(clicked.page, clicked.iframe, one, clicked.element, False) != (
                True,
                "same",
            ):
                continue
            logger.info(
                f"   ⇄ {clicked.id}: {clicked.address!r} leads to several elements after its own click, "
                f"{one!r} still to this one (signal: address-after-click)"
            )
            clicked.address, full = one, add_frame(one, clicked.iframe)
            tier = {"stability": entry.get("stability") or classify_locator(full)}
            new = {
                **entry,
                "locator": full,
                "count": 1,
                "unique": True,
                "valid": True,
                "validated": True,
                **tier,
            }
            self.answers[clicked.id] = {"best_locator": full, "all_locators": [new], **tier}
            return
        logger.info(
            f"   ⇄ {clicked.id}: {clicked.address!r} leads to several elements after its own click, "
            f"nothing better is known (signal: address-after-click-stays)"
        )
        self._last = None
