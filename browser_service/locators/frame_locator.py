"""
The frame prefix of a locator inside an iframe (browser-service #35).

A locator validated inside a frame only works in the generated test when it
names the frame: ``iframe[id="x"] >>> <locator>`` (Browser Library's frame
piercing). Without it the test looks in the main page — it times out, or, when
the main page has a same-selector element, passes on the WRONG element. Bench
q09 shipped ``p[contenteditable='true']`` bare 5 times in 18 runs on
2026-10-02 because the agent-candidate exit never added the frame.

The rule used to be written four times as a nested function in
smart_locator.py, applied to a result by a fifth, and stripped by hand in
agent/actions.py — and every exit decided for itself whether to call one.
It lives here once:

- add_frame / strip_frame: the string rule and its inverse.
- apply_frame_to_result: prefix the best locator AND every ``all_locators``
  entry, mark the result positional when the frame hop is ordinal, and record
  the frame under ``iframe_context``.
- ensure_frame_on_result: the gate at the exit of find_unique_locator_action.
  Every result leaves through it, so a new exit cannot forget the frame. It
  only ever ADDS a missing frame: with no frame, on a not-found result, or
  when nothing is bare, the same object comes back unchanged.

- frame_root / frame_element: where a locator without its hops is counted, and the frame's own
  element. ``iframe_context`` may hold several hops, ``<frame> >>> <frame in it>``: Browser Library
  turns EVERY `` >>> `` into a frame hop. A point finds one frame; a frame inside a frame is
  found by the element's number (agent/registration.py) or its name (agent/named_pick.py).
- frame_selector: how one frame is named.

Referenced by: locators/smart_locator.py, locators/pointed_identity.py, locators/list_read.py,
agent/actions.py, agent/named_pick.py, agent/registration.py
Depends on: locators/stability.py, locators/css_tokens.py
"""

import re
from typing import Any, Optional

from browser_service.locators.css_tokens import css_attr
from browser_service.locators.stability import (
    POSITIONAL,
    STABLE,
    is_dynamic_text,
    is_positional_locator,
    score_stability,
)

# Browser Library's frame-piercing separator: <frame selector> >>> <locator>.
FRAME_SEPARATOR = " >>> "

# Class tokens usable as a bare `.class` selector — anything with CSS meta
# characters (Tailwind `w-1/2`, `md:flex`) is skipped rather than escaped.
_CSS_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")


def frame_root(page, iframe_context: Optional[str]):
    """What a locator without its frame hops is counted in: the page, or its (innermost) frame."""
    for hop in iframe_context.split(FRAME_SEPARATOR) if iframe_context else ():
        page = page.frame_locator(hop)
    return page


def frame_element(page, iframe_context: str):
    """The Locator of the (innermost) frame's own element."""
    outer, _, own = iframe_context.rpartition(FRAME_SEPARATOR)
    return frame_root(page, outer).locator(own)


def frame_selector(attrs: dict, others: list[dict], ordinal: int, tag: str = "iframe") -> str:
    """The selector of one frame of a document. ``others``: the attributes of the document's other
    frames; ``ordinal``: its place among them all."""
    frame_id = attrs.get("id", "")
    name = attrs.get("name", "")
    title = (attrs.get("title", "") or "").strip()

    # Cascade (G6): id → name → title → unique stable class → ordinal.
    # The ordinal is last because async third-party iframes (ASTPP:
    # #jsd-widget) shift iframe order between discovery and RF
    # runtime — `iframe >> nth=N` then points at a DIFFERENT frame.
    # bs #60: a value Robot would change gives "" and the cascade falls through to the
    # next level — never to "no frame". So does one that two frames share.
    for key, value in (("id", frame_id), ("name", name)):
        css = css_attr(key, value)
        if css and not any(o.get(key) == value for o in others):
            return f"{tag}{css}"
    title_css = css_attr("title", title)
    title_taken = any((o.get("title", "") or "").strip() == title for o in others)
    if title_css and not is_dynamic_text(title) and not title_taken:
        # CKEditor 4 body: title="Rich Text Editor, {field}" —
        # deterministic per editor instance, no id/name.
        return f"{tag}{title_css}"
    for cls in (attrs.get("class", "") or "").split():
        if not _CSS_IDENTIFIER_RE.match(cls):
            continue  # CSS meta chars — not a bare .class token
        if score_stability("class", cls) != STABLE:
            continue  # init-order counters (cke_1) die next session
        if any(cls in (o.get("class", "") or "").split() for o in others):
            continue  # shared with another frame — ambiguous
        return f"{tag}.{cls}"
    # Last resort: its place. Downstream marks the whole composite positional (B2).
    return f"{tag} >> nth={ordinal}"


def _carries_frame(locator: str, iframe_context: str) -> bool:
    """True when ``locator`` starts with the full hop, ``<frame> >>> ``.

    Starting with the frame's text is not enough: an <iframe> nested in the
    frame can have an in-frame locator that begins with — or equals — the
    host frame's own selector (``iframe.editor-preview`` inside
    ``iframe.editor``). Read as "already framed", it would ship bare and
    resolve, at page level, to the host frame.
    """
    return locator.startswith(f"{iframe_context}{FRAME_SEPARATOR}")


def add_frame(locator: str, iframe_context: Optional[str]) -> str:
    """``locator`` addressed through ``iframe_context``; idempotent."""
    if iframe_context and not _carries_frame(locator, iframe_context):
        return f"{iframe_context}{FRAME_SEPARATOR}{locator}"
    return locator


def strip_frame(locator: str, iframe_context: Optional[str]) -> str:
    """``locator`` without its ``iframe_context`` hop — the form a
    ``page.frame_locator(iframe_context)`` search root can resolve."""
    if iframe_context and _carries_frame(locator, iframe_context):
        return locator[len(iframe_context) + len(FRAME_SEPARATOR) :]
    return locator


def _is_locator(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


def _entries(result: dict) -> list[dict]:
    """The all_locators entries, tolerating a missing or malformed list."""
    entries = result.get("all_locators")
    return [e for e in entries if isinstance(e, dict)] if isinstance(entries, list) else []


def apply_frame_to_result(result: dict, iframe_context: Optional[str]) -> dict:
    """Apply the frame to best_locator and every entry of all_locators."""
    if not iframe_context:
        return result

    if _is_locator(result.get("best_locator")):
        result["best_locator"] = add_frame(result["best_locator"], iframe_context)

    entries = _entries(result)
    for loc in entries:
        if _is_locator(loc.get("locator")):
            loc["locator"] = add_frame(loc["locator"], iframe_context)

    # An ordinal iframe hop (iframe >> nth=N >>> ...) encodes DOM order:
    # the whole composite is positional even when the inner locator is
    # stable (B2). Row-anchored results are exempt from the whole-string
    # check — their >> nth=0 is the containment collapse (structural,
    # parent-first document order); for those only the hop itself can
    # make the composite positional.
    best = result.get("best_locator") or ""
    positional_scope = iframe_context if result.get("row_anchored") else best
    if best and is_positional_locator(positional_scope):
        result["stability"] = POSITIONAL
        for loc in entries:
            loc["stability"] = POSITIONAL

    result["iframe_context"] = iframe_context
    return result


def ensure_frame_on_result(result: Any, iframe_context: Optional[str]) -> Any:
    """The exit gate: add the frame to a found result that lacks it.

    Returns ``result`` itself, unchanged, when there is no frame, when the
    result is not a found result, or when neither the best locator nor any
    alternative is bare — so the exits that already carry the frame are
    provably unaffected.
    """
    if not iframe_context or not isinstance(result, dict) or not result.get("found"):
        return result

    locators = [result.get("best_locator")] + [e.get("locator") for e in _entries(result)]
    if all(_carries_frame(loc, iframe_context) for loc in locators if isinstance(loc, str) and loc):
        return result

    return apply_frame_to_result(result, iframe_context)
