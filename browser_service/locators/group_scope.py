"""
A group stays inside the table or list the agent pointed at.

Refuses by default: the group's address stays as it was (with a log line) unless the step's words name one list or
table, the pointed row is proven (the agent's number; a text it sent must be in that row), and every match outside
its box lies in a box of another kind: not around it, not a copy of it (same class, same tags up to where the
two meet).

Referenced by: agent/actions.py
Depends on: locators/css_tokens.py, locators/list_read.py, locators/read_target.py, locators/stability.py
"""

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
