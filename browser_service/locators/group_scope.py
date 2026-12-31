"""
A group stays inside the table or list the agent pointed at, and leaves out the rows a filter hid.

Refuses by default: the group's address stays as it was (with a log line) unless the step's words name one list or
table, the pointed row is proven (the agent's number; a text it sent must be in that row), and every match outside
its box lies in a box of another kind: not around it, not a copy of it (same class, same tags up to where the
two meet).

A group with hidden matches keeps them, too (a closed menu, a tab that is not open, a list folded on purpose), unless
the shown ones are just the number the test counts, or each hidden one was itself seen in this very document before one
of our own actions (``keep_shown``, ``shown_group``). Nothing else is proof: no look, no text, no earlier page.

Referenced by: agent/actions.py, agent/registration.py
Depends on: locators/css_tokens.py, locators/list_read.py, locators/read_target.py, locators/stability.py
"""

import asyncio
import logging
import re

from browser_service.locators.css_tokens import robot_safe
from browser_service.locators.list_read import LISTS_CSS
from browser_service.locators.read_target import ANCESTOR_AT_JS, structural_address
from browser_service.locators.stability import classify_locator

logger = logging.getLogger(__name__)

# "the results table" and "in Table 1" name one box: an opening word, then plain words up to the noun. "every row
# of the table" does too; "every table row on the page", "all links" and "all rows per table" name none.
_OPENS = r"(?:the|this|that|of|in|on|from|inside|within)"
_PLAIN = rf"(?:(?!(?:{_OPENS}|an?|each|every|any|all|both|either|per|and)\b)[^\s,;:.()]+\s+)*"
_BOX = r"(?:list|table|grid|listbox)\b(?!\s+(?:rows?|items?)\b)"
_ONE_BOX_RE = re.compile(rf"\b{_OPENS}\s+{_PLAIN}{_BOX}(?!\s+of\b)", re.I)
# ... and these speak of more than one: "every table" (not "each table cell"), "all tables" (not "the web tables
# grid"), "the table in each section" (not "the table with all columns"), "the first table and the second table".
_MORE_BOXES_RE = re.compile(
    rf"\b(?:each|every|any|both|either|per)\s+{_PLAIN}{_BOX}(?!\s+(?!(?:{_OPENS}|and|or)\b)\w)"
    rf"|\b(?:lists|tables|grids|listboxes)\b(?!\s+{_BOX})"
    rf"|\b{_BOX}(?!\s+of\s+all\b)[^,;:.()]*\b(?:(?:in|on|of|for|from|under|inside|within|and)\s+"
    rf"(?:each|every|any|all|both)|per|and\s+(?:the\s+)?{_PLAIN}{_BOX})\b",
    re.I,
)

# A name in quotes is one name: "Income and Expenses". An apostrophe opens none.
_QUOTED_RE = re.compile(r"\"[^\"]*\"|“[^”]*”|(?<!\w)'[^']*'(?!\w)")

# null: nothing lies outside the pointed row's box. Else {up: the steps from the target to the box, inside: how many
# matches it holds, proven}.
_SCOPE_JS = f"""
(matches, {{t, numbered, words}}) => {{
    const boxOf = (m) => m.parentElement && m.parentElement.closest('{LISTS_CSS}');
    const flat = (s) => s.replace(/\\s+/g, '').replace(/(\\.\\.\\.|…)$/, '').toLowerCase();
    let row = t;
    while (row && !matches.includes(row)) row = row.parentElement;
    const box = row && boxOf(row), outside = box ? matches.filter((m) => !box.contains(m)) : [];
    if (!outside.length) return null;
    // the tags from a box up to where it meets the other: the menu in <nav> is no copy of the list in <main>
    const path = (n, other) => n.contains(other) ? '' : n.localName + ' ' + path(n.parentElement, other);
    const another = (b) => b && !b.contains(box) && (b.className !== box.className || path(b, box) !== path(box, b));
    let up = 0;
    for (let n = t; n !== box; n = n.parentElement) up++;
    return {{up, inside: matches.length - outside.length, proven: outside.every((m) => another(boxOf(m)))
        && (words ? flat(row.textContent).includes(flat(words)) : numbered)}};
}}
"""
_HELD_JS = "(matches, box) => matches.every((m) => box.contains(m)) ? matches.length : -1"


def names_one_box(words: str) -> bool:
    """Do the ``words`` speak of one list or table, and of no other?"""
    words = _QUOTED_RE.sub(lambda name: re.sub(r"\band\b", "&", name[0], flags=re.I), words)
    return bool(_ONE_BOX_RE.search(words)) and not _MORE_BOXES_RE.search(words)


def _inner_forms(locator: str) -> list[str]:
    """What may stand behind the box's address: the locator, else its last step (its earlier steps can lie
    above the box). The caller counts each."""
    if locator.startswith(("xpath=", "/", "(")):
        return [locator, "xpath=//" + locator.rpartition("/")[2]]
    return [locator, re.split(r"[\s>+~]+", locator)[-1]]


async def scoped_group(
    root,
    locator: str,
    target,
    *,
    numbered: bool,
    text: str,
    words: str,
    expects: int | None,
) -> tuple[str, int] | None:
    """(the address of the group inside the pointed box, how many it finds), or None: ``locator`` stands.

    ``root``: the page or the frame ``locator`` (without a frame hop) is counted in. ``target``: the element
    the agent pointed at. ``numbered``: by its number. ``text``: the text it sent. ``words``: the step's
    description. ``expects``: the number of elements the test counts. Raises when the page cannot be read."""
    found = await root.locator(locator).evaluate_all(
        _SCOPE_JS, {"t": target, "numbered": numbered, "words": text}
    )
    if not found:
        return None
    wide = await root.locator(locator).count()
    counted = {expects, *map(int, re.findall(r"\b\d{1,5}\b", words))}
    if found["proven"] and names_one_box(words) and wide not in counted:
        box = (await target.evaluate_handle(ANCESTOR_AT_JS, found["up"])).as_element()
        address = (await structural_address(root, box, "") or {}).get("locator")
        for inner in _inner_forms(locator) if address else ():
            scoped = f"{address} >> {inner}"
            try:
                held = await root.locator(scoped).evaluate_all(_HELD_JS, box)
            except Exception:  # a last step cut out of quotes is no selector
                continue
            if held == found["inside"] and robot_safe(scoped):
                logger.info(
                    f"   GROUP SCOPED: '{locator}' finds {wide} elements in more than one table or list, "
                    f"the pointed one holds {held} — using '{scoped}' (signal: group-scoped)"
                )
                return scoped, held
    logger.info(
        f"   GROUP LEFT WIDE: '{locator}' finds {wide} elements, not proven to be one list's (signal: group-scope-kept)"
    )
    return None


_SHOWS_JS = "const shows = (e) => e.checkVisibility({visibilityProperty: true});"

# The elements that show now go into `seen`. Weak: what the page drops is not held.
_KEEP_SHOWN_JS = f"""
(seen) => {{
    {_SHOWS_JS}
    for (const e of document.querySelectorAll('*')) if (shows(e)) seen.add(e);
    return seen;
}}
"""

# null: every match is shown, or none. Else {shown: how many are, proven}: the test counts just those, or what hides
# each hidden one was seen before our actions.
_SHOWN_JS = f"""
(matches, {{expects, seen}}) => {{
    {_SHOWS_JS}
    const hidden = matches.filter((e) => !shows(e)), shown = matches.length - hidden.length;
    if (!hidden.length || !shown) return null;
    if (shown === expects) return {{shown, proven: true}};
    const hider = (e) => e.parentElement && !shows(e.parentElement) ? hider(e.parentElement) : e;
    return {{shown, proven: !!seen && hidden.every((e) => seen.has(hider(e)))}};
}}
"""
_SHOWN_TIMEOUT_S = 3.0
SHOWN = " >> visible=true"


async def keep_shown(page, seen=None):
    """The elements that ``page`` shows now, added to ``seen``, those of the calls before: a set that lives in the
    page. It ends with its document, so a new page or a reload starts a new one, a new address alone does not. When the
    page cannot be read, ``seen`` as it was: what it holds was shown. Never raises."""
    try:
        if seen is not None and await _is_alive(seen):
            await asyncio.wait_for(seen.evaluate(_KEEP_SHOWN_JS), _SHOWN_TIMEOUT_S)
            return seen
        new = page.evaluate_handle(f"() => ({_KEEP_SHOWN_JS})(new WeakSet())")
        return await asyncio.wait_for(new, _SHOWN_TIMEOUT_S)
    except Exception as e:  # noqa: BLE001 — never in the way of the action
        logger.info(f"   The elements the page shows could not be kept: {type(e).__name__}")
        return seen


async def _is_alive(seen) -> bool:
    """Is the document of ``seen`` still the page's?"""
    try:
        return await asyncio.wait_for(seen.evaluate("() => true"), _SHOWN_TIMEOUT_S)
    except Exception:
        return False


async def shown_group(root, locator: str, expects: int | None, seen=None) -> tuple[str, int] | None:
    """(the address of the shown ones of a group, how many it finds), or None: ``locator`` stands.

    ``root``: the page or the frame ``locator`` (without a frame hop) is counted in. ``expects``: the number of
    elements the test counts. ``seen``: what ``keep_shown`` gave before our actions. Never raises.
    shortcut: rows that a page draws anew and hides at once were not seen, so they stay in the group; upgrade when a
    real page shows it."""
    if seen is not None and not await _is_alive(seen):
        seen = None
    try:
        found = await asyncio.wait_for(
            root.locator(locator).evaluate_all(_SHOWN_JS, {"expects": expects, "seen": seen}),
            _SHOWN_TIMEOUT_S,
        )
        if not found:
            return None
        only = locator + SHOWN
        # Playwright calls an element without a height hidden, though what floats in it is seen.
        if found["proven"] and await root.locator(only).count() == found["shown"]:
            logger.info(
                f"   GROUP SHOWN: '{locator}' finds hidden elements too — using '{only}', "
                f"{found['shown']} elements (signal: group-shown-only)"
            )
            return only, found["shown"]
        logger.info(
            f"   GROUP KEPT: '{locator}' finds hidden elements too, not proven that a filter hid them "
            f"(signal: group-hidden-kept)"
        )
    except Exception as e:
        logger.info(
            f"   The hidden ones of the group could not be read: {type(e).__name__} (signal: group-hidden-unread)"
        )
    return None


def with_scope(result: dict, scoped: str, count: int) -> dict:
    """``result`` shipping the ``scoped`` address: the locator, the one entry and what is said about them."""
    stability = classify_locator(scoped)
    first = next((e for e in result.get("all_locators") or [] if isinstance(e, dict)), {})
    entry = {**first, "locator": scoped, "count": count, "stability": stability}
    return {
        **result,
        "best_locator": scoped,
        "stability": stability,
        "count": count,
        "all_locators": [entry],
    }
