"""
The one place that finds a group: the rows of a table, the items of a list, cards.

Order, used by ``find_unique_locator_at_coordinates`` for a step that means several elements:
    1. ``find_group``: the item that shows the words, walked up to its list; then the class (or the tr / li
       tag) of the pointed element
    2. ``rows_around``: the pointed element walked up to its list (from pointed_address.py)
    3. ``table_rows``: the rows of the table or grid around the pointed element, one row included
With words, 3 goes before 2. The walk itself (``_walk_to_collection``) is one for 1 and 2.
``group_scope.py`` then keeps the answer inside the pointed table or list.

Referenced by:
    - browser_service.locators.smart_locator, browser_service.locators.pointed_address

Depends on:
    - browser_service.locators.smart_locator (``is_dropdown_element``, imported when called: a cycle)
    - Playwright page object or frame locator (passed in; not imported)
"""

import re
from typing import Optional

import structlog

from .base import build_locator_result

logger = structlog.get_logger(__name__)

# Words of a description that mean several elements.
_GROUP_WORDS = (
    "rows",
    "items",
    "all ",
    "each",
    "every",
    "list of",
    "filtered",
    "cells",
    "column cell",
    "results table",
    "data table",
)


def _names_a_group(element_description: str) -> bool:
    """Do the words of the description mean several elements?"""
    named = any(words in element_description.lower() for words in _GROUP_WORDS)
    if named:
        logger.info("collection.detected_by_description", element_description=element_description)
    return named


def _extract_collection_class(element_data: dict) -> Optional[str]:
    """
    Find the most specific class that identifies collection items.

    SMART APPROACH:
    1. Prioritize classes containing semantic patterns (row, item, tr, card, etc.)
    2. Skip short/cryptic utility classes using pattern detection (not hardcoded lists)
    3. Return None if no suitable class found (better to fail than use wrong class)

    Args:
        element_data: Dict with element attributes

    Returns:
        Most appropriate class for collection matching, or None if not suitable
    """

    class_name = element_data.get("className", "")
    if not class_name:
        return None

    classes = class_name.split()

    # PRIORITY 1: Classes containing semantic collection patterns
    # These ARE the actual collection classes we want
    collection_patterns = ["row", "item", "tr", "card", "entry", "record", "group", "cell", "list"]
    for cls in classes:
        cls_lower = cls.lower()
        for pattern in collection_patterns:
            if pattern in cls_lower:
                logger.info("collection.class_extracted", cls=cls, pattern=pattern)
                return cls

    # PRIORITY 2: Skip utility-like classes using pattern detection
    # Utility classes typically: short (<=5 chars) OR follow letter-number pattern (mt-4, px-12)
    for cls in classes:
        # Skip if too short (likely utility: mt-4, p-2, d-flex are ~5 chars or less)
        if len(cls) <= 5:
            continue
        # Skip if matches pattern: 1-4 letters + hyphen + number (e.g., mt-4, px-12, col-6)
        if re.match(r"^[a-z]{1,4}-\d+$", cls.lower()):
            continue
        # Skip if matches pattern: single letter + hyphen (e.g., d-flex, m-auto)
        if re.match(r"^[a-z]-", cls.lower()):
            continue
        # This looks like a meaningful class name
        logger.info("collection.class_component_like", cls=cls)
        return cls

    # No suitable class found - better to return None than use wrong class
    logger.info("collection.no_class_found", class_name=class_name)
    return None


# The menu's `ul li` is no group for an item of the `ol` beside it. A grid column says nothing of the item in it: the
# columns of the footer are not the cards of the page (bs #46).
_ITS_GROUP_JS = """(matches, {pointed, grid}) => {
    const part = (e) => e.closest('header, footer, nav, aside');
    return matches.includes(pointed) && (!grid || matches.every((m) => part(m) === part(pointed)));
}"""


async def _find_collection_locator(page, element_data: dict) -> Optional[dict]:
    """The elements of the pointed element's kind: for a tr / li with a class the rows / items, else its class."""
    collection_class = _extract_collection_class(element_data)
    if not collection_class:
        return None
    tag = element_data.get("tagName", "").lower()
    # the first row of a table without a tbody is its header
    ways = {"tr": ["tbody tr", "table tr:not(:first-child)"], "li": ["ul li", "ol li"]}.get(tag, [])
    xpath = element_data.get("xpath")
    try:
        pointed = await page.locator(f"xpath={xpath}").element_handles() if xpath else []
    except Exception:  # its frame went away, say: the group is searched without it
        pointed = []
    for locator in [*ways, f".{collection_class}"]:
        try:
            count = await page.locator(locator).count()
            if count > 1 and len(pointed) == 1:
                args = {"pointed": pointed[0], "grid": locator.lower().startswith(".col-")}
                if not await page.locator(locator).evaluate_all(_ITS_GROUP_JS, args):
                    continue
        except Exception:  # a class that is no plain word
            continue
        if count > 1:
            return {
                "locator": locator,
                "count": count,
                "row_class": element_data.get("className", ""),
                "tag": tag,
                "source": "element_data_collection",
            }
    return None


# A one-word beacon is not specific enough to anchor a collection, and the
# only corpus case it would unlock ("Cierra", from a grid row's concatenated
# expected_text) is blocked further down the traversal anyway: every ReactTable
# class matches the isLayoutClass `^[a-z]{1,2}-` rule, so the row container
# never carries a meaningful class. Verified against a live demoqa-shaped DOM —
# a perfect "Cierra" beacon still returns no row container.
_BEACON_MIN_WORDS = 2
_BEACON_MIN_CHARS = 8


def _beacon_prefixes(text: str) -> list[str]:
    """Word-boundary prefixes of `text`, longest first, excluding `text` itself.

    The beacon the vision agent reports is not always a text node on the page.
    books.toscrape renders ``<a title="A Light in the Attic">A Light in the
    ...</a>``: the full title is an attribute, the text node is truncated. The
    full string matches neither the exact nor the substring lookup, but its
    prefix "A Light in the" matches the rendered node and the walk up from
    there finds the collection.

    Longest first, so the most specific beacon that exists on the page wins —
    a short prefix can start the walk from the wrong instance (A4).
    """
    words = text.split()
    prefixes = []
    for count in range(len(words) - 1, 0, -1):
        if count < _BEACON_MIN_WORDS:
            break
        prefix = " ".join(words[:count])
        if len(prefix) < _BEACON_MIN_CHARS:
            break
        prefixes.append(prefix)
    return prefixes


async def _resolve_beacon(page, needle: str, truncated: bool, text: str):
    """Locate the element the walk starts from, or None.

    Exact match first — a substring beacon can start the walk from the wrong
    instance (A4). Then substring. Then word-boundary prefixes, which are only
    reached once the reported text has already failed both, so a beacon that
    resolves today cannot be changed by the retry.
    """
    if not truncated and '"' not in needle:
        exact = page.locator(f'text="{needle}"').first
        if await exact.count() > 0:
            return exact

    substring = page.locator(f"text={needle}").first
    if await substring.count() > 0:
        return substring

    for prefix in _beacon_prefixes(needle):
        candidate = page.locator(f"text={prefix}").first
        if await candidate.count() > 0:
            logger.info("collection.beacon_prefix_match", text=text, prefix=prefix)
            return candidate

    return None


# The walk both beacons start: climb to the first ancestor that repeats among its siblings and describe it.
# Semantic class matching is per hyphen/underscore SEGMENT — the old substring regex made 'flex-grow-1' a row
# container ("g-r-o-w"). Framework layout classes (row, col-*, flex utilities …) are never emitted and never count
# toward sibling similarity (A4). `includeSelf` lets the start element itself be the row: the text beacon is a node
# INSIDE a row and is called without it (unchanged); the indexed element can be the item (bs #33).
# A row or list item alone in its list is a group of one (bs #47): the cards further out are the group only when most
# of them hold one such item too. Two dashboard panels are not the one result in the first. Rows and list items further
# out stay. A lone div is a part of its card (a ribbon, a body with a state class), never a group.
_WALK_TO_COLLECTION_JS = """
    (el, includeSelf) => {
        const isLayoutClass = (cls) => {
            const c = cls.toLowerCase();
            return ['row', 'rows', 'container', 'grid', 'flex', 'wrapper'].includes(c) ||
                /^col(-|$)/.test(c) ||
                /^(flex|align|justify|order|offset)-/.test(c) ||
                /^[a-z]{1,2}-/.test(c);
        };
        const SEMANTIC = ['row', 'tr', 'item', 'record', 'entry', 'card', 'group'];
        const hasSemanticSegment = (cls) =>
            cls.toLowerCase().split(/[-_]/).some(seg => SEMANTIC.includes(seg));
        const cssSafe = (s) => /^[A-Za-z][A-Za-z0-9_-]*$/.test(s);

        let current = el;
        let first = includeSelf === true;
        let lone = null, isAlike = null, settled = false;
        while (current && current.parentElement) {
            if (first) {
                first = false;
            } else {
                current = current.parentElement;
            }
            const tag = current.tagName.toLowerCase();
            if (tag === 'body' || tag === 'html') break;
            const className = (typeof current.className === 'string' ? current.className : '') || '';
            const classes = className.split(/\\s+/).filter(c => c.length > 0);
            const role = current.getAttribute('role') || '';

            const structural = tag === 'tr' || tag === 'li' ||
                role === 'row' || role === 'listitem';
            if (!structural && !classes.some(hasSemanticSegment)) continue;

            // A non-structural element with nothing but layout
            // classes has no semantic anchor - not a data row.
            const meaningful = classes.filter(c => !isLayoutClass(c));
            if (!structural && meaningful.length === 0) continue;

            const parent = current.parentElement;
            if (!parent) continue;

            // Collection = >1 siblings sharing the row's meaningful
            // class set. Same tag alone is not enough - a lone
            // styled banner next to unrelated same-tag panels is
            // not a collection.
            const similar = Array.from(parent.children).filter(s =>
                s.tagName === current.tagName &&
                meaningful.every(c => s.classList.contains(c))
            );
            if (similar.length <= 1 && !settled) {
                const beside = Array.from(parent.children).filter(s => s !== current &&
                    s.tagName === current.tagName &&
                    (tag !== 'tr' || s.querySelector('td')));  // a heading row is no item
                if (!lone && structural && !beside.length) {
                    lone = current;
                    const byRole = tag !== 'tr' && tag !== 'li';
                    isAlike = (e) => meaningful.every(c => e.classList.contains(c)) &&
                        (!byRole || e.getAttribute('role') === role);
                }
                continue;
            }
            const others = lone && !structural ? similar.filter(s => s !== current) : [];
            const withOne = others.filter(s =>
                Array.from(s.getElementsByTagName(lone.tagName)).filter(isAlike).length === 1);
            if (withOne.length * 2 < others.length) {
                current = lone;
                lone = null;
                first = settled = true;
                continue;
            }

            // Emitted class: semantic first, then any meaningful
            // class long enough to be a component name.
            const bestClass =
                meaningful.find(c => hasSemanticSegment(c) && cssSafe(c)) ||
                meaningful.find(c => c.length > 5 && cssSafe(c)) ||
                null;

            // Scope anchor: the row's own parent (id > class > tag).
            let parentAnchor = null;
            const ptag = parent.tagName.toLowerCase();
            if (parent.id && cssSafe(parent.id)) {
                parentAnchor = '#' + parent.id;
            } else {
                const pcn = (typeof parent.className === 'string' ? parent.className : '') || '';
                const parentClass = pcn.split(/\\s+/).filter(c => c.length > 0)
                    .find(c => !isLayoutClass(c) && cssSafe(c));
                parentAnchor = parentClass ? '.' + parentClass :
                    (ptag !== 'body' && ptag !== 'html' ? ptag : null);
            }

            return {
                tag: tag,
                className: bestClass,
                allClasses: className,
                parentAnchor: parentAnchor,
                siblingCount: similar.length,
                role: role,
                parentTag: ptag
            };
        }
        return null;
    }
"""


async def _walk_to_collection(
    page, start, include_self: bool = False, source: str = "text_traversal"
) -> Optional[dict]:
    """Walk up from `start` (a locator for ONE element) to the repeating row/item container.

    Returns {'locator', 'count', 'row_class', 'tag', 'source'} for a locator scoped to the row's own parent that
    matches at least one element on `page`, or None. The text beacon calls it without `include_self` — the same
    one-argument evaluate as before. Exceptions propagate: each caller owns its handling.
    """
    if include_self:
        row_info = await start.evaluate(_WALK_TO_COLLECTION_JS, True)
    else:
        row_info = await start.evaluate(_WALK_TO_COLLECTION_JS)

    if row_info:
        logger.info(
            "collection.row_container_found",
            tag=row_info["tag"],
            cls=row_info.get("className") or "",
        )
        logger.info("collection.sibling_count", count=row_info["siblingCount"])

        # Generate collection locator, scoped to the row's own parent —
        # never a bare page-global class (A4: `.row` matched every grid
        # row on the page, chrome included).
        tag = row_info.get("tag", "")
        best_class = row_info.get("className")
        anchor = row_info.get("parentAnchor")

        if best_class:
            suffix = f"{tag}.{best_class}"
        elif tag in ("tr", "li"):
            suffix = tag
        elif row_info.get("role") == "row":
            suffix = '[role="row"]'
        else:
            logger.info("collection.indeterminate_locator", row_info=str(row_info))
            return None

        if anchor:
            locator = f"{anchor} > {suffix}"
        elif best_class or row_info.get("role") == "row":
            locator = suffix
        elif tag == "tr":
            locator = "tbody tr"
        else:  # tag == 'li'
            locator = "ul li, ol li"

        # Validate the locator
        try:
            count = await page.locator(locator).count()
            if count >= 1:
                logger.info("collection.traversal_locator_validated", locator=locator, count=count)
                return {
                    "locator": locator,
                    "count": count,
                    "row_class": row_info.get("className"),
                    "tag": row_info.get("tag"),
                    "source": source,
                }
            else:
                logger.info("collection.locator_zero_matches", locator=locator)
        except Exception as e:
            logger.info("collection.traversal_validation_failed", error=str(e))
    else:
        logger.info("collection.traversal_no_row_container")

    return None


async def _find_collection_by_text_traversal(page, expected_text: str) -> Optional[dict]:
    """
    Find collection (table rows, list items) by using expected_text as a beacon.

    Args:
        page: Playwright page object
        expected_text: Text that should be in one of the collection items (e.g., "Cierra")

    Returns:
        Dict with 'locator', 'count', 'row_class' if found, None otherwise
    """
    if not expected_text or len(expected_text.strip()) < 2:
        return None

    text = expected_text.strip()
    logger.info("collection.text_traversal_start", text=text)

    try:
        # Step 1: Find the beacon element. Prefer an exact text match — a
        # substring beacon can start the walk from the wrong instance (A4).
        # browser-use truncates long expected_text with a literal ellipsis
        # ("A Light in the ..."), so a truncated beacon prefix-matches via
        # the substring engine instead.
        needle = text
        truncated = needle.endswith("...") or needle.endswith("…")
        if truncated:
            needle = needle.rstrip(".…").strip()
            if not needle:
                logger.info("collection.beacon_empty_after_truncation", text=text)
                return None

        text_locator = await _resolve_beacon(page, needle, truncated, text)
        if text_locator is None:
            logger.info("collection.text_not_found", text=text)
            return None

        # Step 2: Traverse UP to the row container (_walk_to_collection; the beacon itself excluded).
        return await _walk_to_collection(page, text_locator)

    except Exception as e:
        logger.warning("collection.text_traversal_failed", error=str(e))
        return None


async def find_group(
    ctx,
    words: Optional[str],
    element_data: Optional[dict],
    element_description: str,
    flagged: bool = False,
) -> Optional[dict]:
    """The group that shows the words, else the elements of the pointed element's kind. Only for a step
    ``flagged`` as a group a row that is the only one now counts."""
    by_words = await _find_collection_by_text_traversal(ctx, words or "")
    if by_words and by_words["count"] > 1:
        return by_words
    from ..smart_locator import is_dropdown_element

    # The outer `.row` around a drawn dropdown is no group.
    if element_data and not is_dropdown_element(element_data, element_description):
        found = await _find_collection_locator(ctx, element_data)
        if found and (not words or await _shows(ctx, found["locator"], words)):
            return found
    return by_words if flagged else None


async def _shows(ctx, locator: str, words: str) -> bool:
    """Does one of the first three matches show the words?"""
    first = await ctx.locator(locator).evaluate_all(
        "rows => rows.slice(0, 3).map(r => r.textContent || '')"
    )
    return any(words.lower() in text.lower() for text in first)


# A list drawn without list tags and classes: the role its items carry.
_ITEM_ROLE_JS = """t => {
    const item = t.closest('[role=listitem], [role=option], [role=treeitem], [role=menuitem]');
    return item ? `[role="${item.getAttribute('role')}"]` : '';
}"""


async def rows_around(ctx, target) -> Optional[dict]:
    """The rows or items the element ``target`` is one of, or lies in: {locator, count}; None when there are none."""
    found = await _walk_to_collection(ctx, target, include_self=True, source="pointed_element")
    if not found and (items := await target.evaluate(_ITEM_ROLE_JS)):
        found = {"locator": items, "count": await ctx.locator(items).count()}
        return found if found["count"] > 1 else None
    return found


_TABLE_WORDS = ("table", "grid", "row", "cell", "data", "result", "record", "entry")

# The rows of the table or grid around the element, header rows left out where the markup tells them.
_TABLE_ROWS_JS = """el => {
    const box = el.closest('table, [role=grid], [role=table]');
    if (!box) return ["", 0];
    const ways = ['.rt-tbody .rt-tr-group'];
    if (box.localName === 'table') ways.push('tbody tr');
    else if (box.getAttribute('role') === 'grid') ways.push('[role="rowgroup"]:not(:first-child) [role="row"]',
        '[role="row"]:not(:has(th)):not([role="columnheader"])');
    const way = [...ways, '[role="row"]'].find((way) => box.querySelector(way));
    return way ? [way, box.querySelectorAll(way).length] : ["", 0];
}"""


async def table_rows(ctx, target, element_description: str) -> Optional[dict]:
    """The rows of the table around ``target``, a single one included, when the description speaks of one.
    The address is page-wide: rows of a second table make it no answer."""
    if not any(word in element_description.lower() for word in _TABLE_WORDS):
        return None
    try:
        rows, own = await target.evaluate(_TABLE_ROWS_JS)
        count = await ctx.locator(rows).count() if rows else 0
    except Exception as e:
        logger.warning("collection.table_rows_failed", error=str(e))
        return None
    if not count or count != own:
        return None
    return {"locator": rows, "count": count, "source": "table_rows"}


def group_result(found: dict, element_id: str, element_description: str) -> dict:
    """The finder's answer for a group."""
    logger.info("collection.locator_found", **found)
    source, row_class = found["source"], found.get("row_class") or ""
    return build_locator_result(
        element_id=element_id,
        description=element_description,
        best_locator=found["locator"],
        element_type="collection",
        strategy_name=f"Group by {source.replace('_', ' ')}",
        classifier_confidence="",
        classifier_signals=[],
        unique=False,
        count=found["count"],
        element_info={"tagName": found.get("tag") or "", "className": row_class, "source": source},
    )
