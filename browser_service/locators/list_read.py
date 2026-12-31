"""
A read of a whole list, table or grid (d06).

A plain <ul> has no number in the list the model reads, so the model points at one row of it and sends the
list's text. The finder then knows only the row, and says that nothing matches. ``whole_read`` runs after the
finder on a step that reads the text of one element, and only when the step's words name a list
(``names_a_list``); every other step, "the results area" too, passes as it came:

- Nothing found: the list, table or grid at or above the pointed element whose WHOLE text is the text sent is
  the element (``_confirmed_node``: two signs, the point and the full text). A text that is cut, or that the
  page no longer shows, confirms nothing. A row never ships here, nor a list that is all of a row with others
  beside it: "the list no longer contains X" could then never fail.
- Found, but the list around the box shows the same text, which is so while the list has one row: the list
  ships, for the same reason.
- What stays not found names the list around the point and its address, but only when a word of the step is in
  the list's own names or in the heading before it: the agent sends back what we name, so a list under a wrong
  point must not be named.

An address is never a path by position alone, never on a volatile token and never holds the text read
(``structural_address``).

``part_of_each``: the one part of every item of a list that the agent pointed at; ``named_part_of_each``: the one
its own address finds in every item, when it pointed at a whole item.

Referenced by: agent/actions.py, agent/registration.py, locators/group_scope.py
Depends on: locators/read_target.py, locators/pointed_identity.py, locators/frame_locator.py,
    locators/validation.py
"""

import logging
import re

from browser_service.locators.action_fit import FIT_READ_TIMEOUT_MS
from browser_service.locators.css_tokens import robot_safe
from browser_service.locators.frame_locator import frame_root, strip_frame
from browser_service.locators.pointed_identity import pointed_target
from browser_service.locators.read_target import (
    OWN_TEXT_JS,
    _confirmed_node,
    _rewritten_result,
    carries_value,
    own_texts_match,
    structural_address,
)
from browser_service.locators.validation import convert_to_playwright_locator

logger = logging.getLogger(__name__)

# The head of a description ends at the first of these: "first item IN the results list" names an item.
_HEAD_END_RE = re.compile(
    r"[(\[,;:]|\b(?:in|on|of|for|from|with|without|at|to|by|inside|within|under|below|above|over|near|next|"
    r"beside|behind|after|before|between|across|that|which|where|when|while|and|or|showing|shown|containing|"
    r"holding|listing|displaying|displayed)\b"
)
_LISTS = frozenset({"list", "table", "grid", "listbox"})
# Words for the box around something: "saved addresses list container".
_BOXES = frozenset({"container", "area", "section", "region", "box", "panel", "block"})
# Words that say nothing about which list.
_ANY_LIST = (
    _LISTS
    | _BOXES
    | {"page", "main", "content", "item", "items", "rows", "this", "that", "with", "from", "your"}
    | {"displayed", "displaying", "containing", "contains", "holding", "showing", "shown"}
)
# What follows names another thing: "the addresses list below the navigation menu".
_BESIDE_RE = re.compile(
    r"\b(?:below|under|above|over|near|next|beside|behind|after|before|between)\b"
)


def names_a_list(description: str | None) -> bool:
    """True when the words name a whole list, table or grid, not one item of it or something about it."""
    words = re.sub(r"(?<!\w)(['\"]).*?\1(?!\w)", " ", (description or "").lower())
    head = re.findall(r"[^\W_]+", _HEAD_END_RE.split(words, maxsplit=1)[0])
    return next((word for word in reversed(head) if word not in _BOXES), None) in _LISTS


LISTS_CSS = "ul, ol, table, select, [role=list], [role=table], [role=grid], [role=listbox]"

# The nearest list, table or grid at or above ``el``. ``same``: that one, or the body of a table, when it is
# drawn (a list of floating messages has no size of its own) and shows just what ``el`` shows. Not when that is
# all of a row with others of its kind beside it (a card that holds only a list of facts, a <tbody> a record).
# shortcut: rows that are each a <ul> in a plain div are not known as rows; upgrade on a real case.
_LIST_AT_JS = """
(el, same) => {
    const LISTS = '__LISTS__';
    if (!same) return el.closest(LISTS);
    const text = (n) => (n.innerText || '').replace(/\\s+/g, '');
    const mine = text(el);
    const ROW = 'li, tr, tbody, [role=row], [role=listitem], [role=option]';
    const up = (r) => r.parentElement && r.parentElement.closest(ROW);
    const oneOfMany = (n) => {
        for (let r = n.closest(ROW); r && text(r) === mine; r = up(r)) {
            if ([...r.parentNode.children].some((s) => s !== r && s.localName === r.localName)) return true;
        }
        return false;
    };
    return mine && [LISTS, 'tbody, [role=rowgroup]'].map((kind) => el.closest(kind))
        .find((n) => n && n.offsetWidth && n.offsetHeight && text(n) === mine && !oneOfMany(n)) || null;
}
""".replace("__LISTS__", LISTS_CSS)
_SAME_JS = "(a, b) => a === b"

# Is one of ``words`` in the names of the list or in the nearest heading before it? By the first five letters
# without a last s: "address" and "addresses", "task" and "tasks" are one word. A class that says only how a list
# looks ("table-responsive") names none.
# shortcut: a page in another language than the step, and a list whose heading says something else, are not
# named; upgrade on a real case.
_CALLED_JS = """
(el, words) => {
    const NAMES = ['id', 'class', 'name', 'aria-label', 'data-testid', 'data-test', 'data-qa', 'data-cy'];
    const before = [...el.getRootNode().querySelectorAll('h1, h2, h3, h4, h5, h6, legend, [role=heading]')]
        .filter((h) => h.compareDocumentPosition(el) & Node.DOCUMENT_POSITION_FOLLOWING).pop();
    const said = [...NAMES.map((name) => el.getAttribute(name)), el.caption && el.caption.textContent,
        before && before.textContent].join(' ').replace(/([a-z])([A-Z])/g, '$1 $2').toLowerCase()
        .split(/[^\\p{L}\\p{N}]+/u);
    const LOOKS = ['list', 'table', 'grid', 'container', 'group', 'display', 'responsive', 'content', 'section'];
    const stem = (word) => word.replace(/s$/, '').slice(0, 5);
    return words.some((w) => said.some((s) => s.length > 3 && !LOOKS.includes(s) && stem(s) === stem(w)));
}
"""


async def _list_at(handle, same: bool):
    return (await handle.evaluate_handle(_LIST_AT_JS, same)).as_element()


def step_words(words: str) -> list[str]:
    """The words of a step that can be the name of a list (``_CALLED_JS``)."""
    said = _BESIDE_RE.split(words.lower(), maxsplit=1)[0]
    return [w for w in re.findall(r"[^\W_]+", said) if len(w) > 3 and w not in _ANY_LIST]


async def _is_called(box, words: str) -> bool:
    own = step_words(words)
    return bool(own) and await box.evaluate(_CALLED_JS, own)


async def _address(root, box, text: str) -> dict | None:
    """The structural address of ``box``; None for <body> and for a path by position."""
    address = await structural_address(root, box, text)
    by_place = address and (address["kind"] == "tag" or address["kind"].endswith("xpath"))
    return None if by_place else address


def _moved(result: dict, address: dict, source: str, frame) -> dict:
    """``result`` with ``address`` as its only locator. A result that found nothing gets the fields of a found
    one."""
    if not result.get("found"):
        result = {
            "element_id": result.get("element_id"),
            "description": result.get("description"),
            "found": True,
            "element_info": {},
            "coordinates": result.get("coordinates"),
            "validated": True,
            "count": 1,
            "unique": True,
            "valid": True,
            "semantic_match": True,
            "validation_method": "playwright",
            "approach_metrics": {
                "locator_approach": "whole_read",
                "fallback_depth": 7,
                "success": True,
                "is_collection": False,
                "is_in_iframe": bool(frame),
            },
        }
    earlier = result.get("best_locator") or ""
    return _rewritten_result(result, {**address, "source": source}, earlier, frame)


def box_hint(where: str) -> str:
    return (
        f"Your point is inside the box {where}. If the step means all of it, call again with "
        f"candidate_locator={where}, a text it shows as expected_text and no element_index"
    )


def _named(result: dict, where: str) -> dict:
    """``result``, not found, with the list round the point named to the agent, and in ``named_box`` for the caller."""
    logger.info(f"   📎 THE LIST AROUND THE POINT is '{where}' (signal: read-list-named)")
    hint = box_hint(where)
    error = f"{(result.get('error') or 'Not found').rstrip('.')}. {hint}"
    out = {**result, "error": error, "named_box": where}
    if result.get("read_address_unconfirmed"):
        out["read_address_unconfirmed"] = f"{result['read_address_unconfirmed']}. {hint}"
    return out


# A place in the address of a part is allowed for a table column only: in a card "the first link" is a badge or a
# pinned link in the next card.
_COLUMN_RE = re.compile(r"t[dh][^ :]*:nth-of-type\(\d+\)( > [^:]+)?")
# Every item holds exactly one of ``parts``, each with a text and at the same place, ``part`` among them; some item
# shows more than that. The place: a class can mark the winner, who is at home in one row and away in the next.
# ``column``: and every row has the same cells, none of them spanning. ``said``: and no item shows that text
# outside its part.
_ONE_IN_EACH_JS = """
(items, {part, parts, column, said}) => {
    const flat = (s) => (s || '').replace(/\\s+/g, '').toLowerCase();
    const text = (n) => flat(n.innerText);
    const times = (n) => text(n).split(flat(said)).length;
    const cells = (r) => [...r.children].map((c) => [c.localName, c.colSpan, c.rowSpan].join()).join('|');
    const place = (n, item) => n === item ? '' : place(n.parentElement, item) + '>' + n.localName
        + [...n.parentElement.children].filter((s) => s.localName === n.localName).indexOf(n);
    return parts.includes(part) && parts.length === items.length && parts.every(text)
        && items.every((item) => parts.filter((p) => item.contains(p)).length === 1)
        && items.every((item, i) => place(parts[i], item) === place(parts[0], items[0]))
        && items.some((item, i) => text(item) !== text(parts[i]))
        && (!column || new Set(items.map(cells)).size === 1)
        && (!said || items.every((item, i) => times(item) === times(parts[i])));
}
"""


async def part_of_each(root, items: str, text: str, target, by_number: bool) -> str | None:
    """``items``, the list the finder climbed to from ``text``: the address of the one part of every item that
    is ``target``, the element the agent pointed at, or the nearest one around it that shows the text. The
    text alone names no part: in the row "Reds 10 10" the losses read like the wins. None when the target
    does not show the text, when that is all an item shows, or when no address finds one part in each.
    ``by_number`` False: the target lies under the agent's point, which can be one cell off or a guess, so no
    item may show the text a second time."""
    part = (await _confirmed_node(target, text))[0] if target is not None else None
    if part is None:
        return None
    address = await structural_address(root, part, text)
    # the way down from its item is the last step of "article >> nth=0 >> h3 > a"
    inner = address["locator"].rpartition(" >> ")[2] if address else ""
    column = ":nth-" in inner
    if not inner or (column and not _COLUMN_RE.fullmatch(inner)):
        return None
    parts = f"{items} >> {inner}"
    args = {
        "part": part,
        "parts": await root.locator(parts).element_handles(),
        "column": column,
        "said": None if by_number else text.rstrip(".…"),
    }
    return parts if await root.locator(items).evaluate_all(_ONE_IN_EACH_JS, args) else None


def inner_forms(locator: str) -> list[str]:
    """What may stand behind the address of a box: the locator, else its last step (its earlier steps can lie
    above the box). The caller counts each."""
    if locator.startswith(("xpath=", "/", "(")):
        return [locator, "xpath=//" + locator.rpartition("/")[2]]
    return [locator, re.split(r"[\s>+~]+", locator)[-1]]


async def named_part_of_each(root, items: str, text: str, target, named: str) -> str | None:
    """``items``, the list the finder climbed to: the address of the one part of every item that ``named``, the
    agent's own address, finds there. "Yoga Strap 6 foot $14.00" is no price, its ``.price`` is. ``target``,
    what the agent pointed at, must be such an item or hold its part, and one part must show ``text``. None when
    the target shows the text itself, or when an item holds no part or two."""
    if target is None or own_texts_match(await target.evaluate(OWN_TEXT_JS), text):
        return None
    named = convert_to_playwright_locator(named)[0]
    column = ":nth-" in named
    if "nth=" in named or (column and not re.search(r"\bt[dh]:nth-", named)):
        return None
    meant = await root.locator(named).element_handles()
    for inner in inner_forms(named):
        parts = f"{items} >> {inner}"
        try:
            held = await root.locator(parts).element_handles()
        except Exception:  # a last step cut out of quotes is no selector
            continue
        at = await target.evaluate(
            "(t, {held, meant}) => held.every((p) => meant.includes(p)) ? held.findIndex((p) => t.contains(p)) : -1",
            {"held": held, "meant": meant},
        )
        if at < 0 or not robot_safe(parts):
            continue
        args = {"part": held[at], "parts": held, "column": column, "said": None}
        if not await root.locator(items).evaluate_all(_ONE_IN_EACH_JS, args):
            continue
        texts = await root.locator(parts).evaluate_all(f"(els) => els.map({OWN_TEXT_JS})")
        # found by the value itself, it loses the item whose value changes; the "reviews" of "12 reviews" stays
        if carries_value(named, text) and len({own[0] for own in texts}) == 1:
            continue
        if any(own_texts_match(own, text) for own in texts):
            return parts
    return None


async def whole_read(
    page,
    frame: str | None,
    result: dict,
    *,
    words: str,
    text: str,
    element_data: dict | None,
    by_index: bool,
    point: tuple[float, float],
) -> dict:
    """``result``, the finder's answer for a step that reads the text of one element, or a better one (the
    module's rules). ``words``: the step's description. ``text``: what the agent sent. Raises when the page
    cannot be read."""
    if not names_a_list(words):
        return result
    root = frame_root(page, frame)
    if result.get("found"):
        one = result.get("unique") is not False and not result.get("row_anchored")
        if not one or result.get("element_type") in ("collection", "dropdown"):
            return result
        best = convert_to_playwright_locator(strip_frame(result["best_locator"], frame))[0]
        shipped = await root.locator(best).element_handle(timeout=FIT_READ_TIMEOUT_MS)
        its_list = await _list_at(shipped, True)
        if its_list is None or await its_list.evaluate(_SAME_JS, shipped):
            return result
        address = await _address(root, its_list, await shipped.inner_text())
        if not address:
            return result
        logger.info(
            f"   📎 READ ADDRESS: '{best}' is all that the list around it shows now and the step reads "
            f"the list — using '{address['locator']}' (signal: read-list-not-its-row)"
        )
        return _moved(result, address, "list around it", frame)
    near = None
    for number in (True, False) if by_index else (False,):
        target = await pointed_target(page, frame, element_data, number, None if number else point)
        if target is None:
            continue
        node = (await _confirmed_node(target, text, whole=True))[0] if text else None
        its_list = await _list_at(node, True) if node is not None else None
        address = await _address(root, its_list, text) if its_list is not None else None
        if address:
            logger.info(
                f"   📎 READ ADDRESS: the list around the point shows the whole text sent — using "
                f"'{address['locator']}' (signal: read-whole-list)"
            )
            return _moved(result, address, "whole text around the point", frame)
        around = await _list_at(target, False)
        if near is None and around is not None and await _is_called(around, words):
            near = await _address(root, around, text)
    return _named(result, near["locator"]) if near else result
