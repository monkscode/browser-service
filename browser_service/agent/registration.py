"""
Custom action registration for browser-use agent.

This module handles the registration of custom actions with the browser-use agent.
Custom actions allow the agent to call deterministic Python code during workflow execution,
bypassing the need for LLM calls for specific operations like locator validation.

Key Functions:
- register_custom_actions: Register custom actions with browser-use agent

The registration process:
1. Creates or retrieves the Tools instance from the agent
2. Defines parameter models for custom actions using Pydantic
3. Registers action handlers that wrap the actual implementation
4. Handles page object retrieval from browser_session via CDP
5. Converts results to ActionResult format for the agent

Playwright Connection Lifecycle (Day 04 — lazy, once-per-run):
- Playwright is connected lazily on the first find_unique_locator call within agent.run()
- The connection is reused for every subsequent call in the same run (one connect per workflow)
- Torn down by _teardown_playwright() called from the workflow finally block after agent.run() returns
- Each concurrent workflow has its own pw_cache closure — no shared state between workflows

Usage:
    from browser_service.agent.registration import register_custom_actions

    success = register_custom_actions(agent, page=None)
    if success:
        # Agent can now call find_unique_locator action
        pass
"""

import asyncio
import contextlib
import json
import logging
import mimetypes
import re
import time
from functools import partial
from typing import Any, Optional

from browser_service.agent import named_pick
from browser_service.agent.click_address import ClickAddresses
from browser_service.agent.dialogs import (
    answer_browser_use,
    answer_playwright,
    answer_to,
    dialog_rule,
)
from browser_service.agent.held_steps import HeldSteps
from browser_service.agent.own_step import _COVERED_JS, OwnSteps
from browser_service.agent.record_tier import (
    OPTION_SELECTORS,
    POLL_S,
    REFUSAL_ERRORS,
    TOTAL_S,
    _click_once,
    _dispose,
    _escape,
    apply_record_result,
    hidden_select_widget,
    other_option,
    record_choice,
    select_text,
    shows,
)
from browser_service.agent.step_effect import EFFECT_ACTIONS, look_before, seen_after
from browser_service.agent.step_truth import (
    FIELD_JS,
    TAKES,
    iso_date,
    not_chosen,
    not_taken,
    offers,
)
from browser_service.browser import browser_use_link
from browser_service.locators.action_fit import (
    FIT_READ_TIMEOUT_MS,
    IDENTITY_ACTIONS,
    PERFORMED_ACTIONS,
    READ_ACTIONS,
)
from browser_service.locators.frame_locator import (
    FRAME_SEPARATOR,
    add_frame,
    frame_root,
    frame_selector,
    strip_frame,
)
from browser_service.locators.group_scope import SHOWN, keep_shown, shown_group, with_scope
from browser_service.locators.hidden_value import (
    HIDES_TEXT_JS,
    HIDES_VALUE_JS,
    SECRET_MARK,
    holds_secret,
    node_hides_value,
    node_text,
)
from browser_service.locators.list_read import (
    box_hint,
    named_part_of_each,
    names_a_list,
    part_of_each,
)
from browser_service.locators.pointed_identity import (
    _hit_at,
    box_is_hit,
    count_inner_controls,
    index_or_point,
    is_sample_row,
    point_only,
    pointed_target,
    shown_target,
    shows_row_text,
)
from browser_service.locators.read_change import (
    CAME_BACK,
    NOT_CAME_BACK,
    UNCHECKED,
    read_came_back,
    read_changed_since,
    snapshot_html,
)
from browser_service.locators.read_target import (
    _ROW_PLACE_RE,
    OWN_TEXT_JS,
    names_text,
    normalize_text,
)
from browser_service.locators.smart_locator import (
    _derive_row_anchor_text_from_description,
    _should_treat_as_collection,
)
from browser_service.locators.stability import (
    POSITIONAL,
    classify_locator,
    is_positional_locator,
)
from browser_service.locators.step_target import (
    BOX_ACTIONS,
    box_state,
    file_flaw,
    hidden_input_of,
    under_own_part,
)
from browser_service.prompts.workflow import (
    _strip_rf_select_prefix,
    enter_is_ours,
    file_name,
    goes_back_to,
    step_action,
    then_steps,
)

# Get logger
logger = logging.getLogger(__name__)

# The actions _do_interaction performs. One list: F1 keeps the page right before each of
# them, so an action added here is snapshotted and performed, never one without the other.
_PERFORMED_ACTIONS = PERFORMED_ACTIONS

# A failed search that says nothing about the agent's pick: our own time limit, or the browser went away.
_LOST_CALLS = frozenset({"TimeoutError", "CancelledError", "TargetClosedError"})


class _PlaywrightConnectionError(RuntimeError):
    """Raised exclusively by _ensure_playwright when the CDP session is dead or unreachable.

    Keeping this separate from RuntimeError prevents unrelated RuntimeErrors raised
    inside the find_unique_locator action body from being misidentified as dead-browser
    signals, which would terminate the agent prematurely with is_done=True.
    """


def _select_best_page(browser):
    """Return the most recently opened non-blank page across all CDP contexts, or None.

    Iterates contexts and pages in reverse (most-recently-opened last) so that the
    active tab is preferred when Chrome exposes an empty leading context or when a
    new tab was opened after the initial connect.
    """
    for ctx in reversed(browser.contexts):
        for pg in reversed(ctx.pages):
            if pg.url and pg.url not in ("about:blank", ""):
                return pg
    return None


async def _tab_id(page) -> Optional[str]:
    """The page's own tab id, None when the browser does not say."""

    async def ask():
        cdp = await page.context.new_cdp_session(page)
        try:
            return (await cdp.send("Target.getTargetInfo"))["targetInfo"]["targetId"]
        finally:
            await cdp.detach()

    try:
        return await asyncio.wait_for(ask(), timeout=2)
    except Exception as e:  # noqa: BLE001 — the tab closed meanwhile
        logger.debug(f"The id of a tab could not be read ({type(e).__name__})")
        return None


async def _agent_page(bs, browser, current, tab_ids: dict):
    """The page of the tab the agent is on, told by the tab's own id: two tabs can show one address.

    With one tab open there is nothing to tell and no browser call. When it cannot be told: ``current``, or the
    newest page once that one is closed or blank. ``tab_ids`` (page -> id) is kept by the caller."""
    pages = [page for ctx in browser.contexts for page in ctx.pages]
    tabs = browser_use_link.open_tabs(bs)
    if len(pages) == 1 and len(tabs) < 2:
        tab_ids.update(zip(pages, tabs))
        return pages[0]
    agent_tab = browser_use_link.agent_tab(bs)
    for page in pages if agent_tab else ():
        if tab_ids.get(page) is None:
            tab_ids[page] = await _tab_id(page)
        if tab_ids[page] == agent_tab:
            return page
    if current not in pages or current.url in ("about:blank", ""):
        current = _select_best_page(browser) or current
    logger.info(
        f"The agent's tab is not among the {len(pages)} pages the finder sees: it goes on with the page "
        f"it knows (signal: agent-tab-not-told)"
    )
    return current


def _collection_flag(
    flag: Optional[bool],
    group: Optional[bool],
    action: str,
    description: str,
    row_anchor_text: Optional[str],
) -> Optional[bool]:
    """The is_collection the finder gets: many matches are for a group only.

    True: the agent's own flag, or NLRF's ``group`` mark on a step that performs nothing (a click or a
    typing step acts on one element; there the mark only allows). None: an empty flag from an older NLRF
    (no mark) whose description words name a collection, today's path. Else False: one element."""
    if flag is True or (group is True and action not in _PERFORMED_ACTIONS):
        return True
    if (
        flag is None
        and group is None
        and _should_treat_as_collection(None, description, row_anchor_text)
    ):
        return None
    return False


async def _is_any_of(active_page, target, locators, iframe_context: Optional[str]) -> bool:
    """True when ``target`` (a Playwright Locator) is the one element that one of ``locators`` finds."""
    for locator in locators:
        try:
            other = _step_locator(active_page, locator, iframe_context)[1]
            if await other.count() == 1 and await target.evaluate(
                "(el, other) => el === other",
                await other.element_handle(timeout=2000),
                timeout=2000,
            ):
                return True
        except Exception:  # noqa: BLE001 — a locator that finds nothing now is not this element
            continue
    return False


def _backend_node_id(dom_node) -> Optional[int]:
    """The node's CDP backend id, or None when there is no real one.

    K v1 (read-step identity) compares nodes by backend id, never by xpath:
    browser-use's <svg> xpaths never resolve in an HTML document, and a
    re-render shifts positions (S1 spike, 2026-09-23). A MagicMock attribute
    or a bool is not an id and must never reach a CDP call.
    """
    value = getattr(dom_node, "backend_node_id", None)
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _extract_dom_node_attributes(dom_node) -> dict:
    """
    Extract standard attributes from a browser-use DOM node.

    This helper prevents code duplication across multiple locations
    where element attributes need to be extracted for locator generation.

    Args:
        dom_node: EnhancedDOMTreeNode from browser-use

    Returns:
        Dictionary with standard element attributes
    """
    attrs = dom_node.attributes if hasattr(dom_node, "attributes") else {}
    # Carry WHICH test attribute produced the value — an element with only
    # data-test must not be looked up as [data-testid=...] (0 matches, hook lost).
    # The same four, in the same order, as ELEMENT_DATA_JS (locators/click_target.py).
    test_attrs = ("data-testid", "data-test", "data-qa", "data-cy")
    data_test_attr = next(filter(attrs.get, test_attrs), "data-testid")
    # Task G parent scan: Bootstrap-3-style conventions mark invalid fields
    # on the PARENT div (form-group has-error) while the field's own class
    # list stays clean — carry the immediate parent's classes as evidence.
    parent = getattr(dom_node, "parent_node", None)
    parent_attrs = getattr(parent, "attributes", None) if parent is not None else None
    parent_class = parent_attrs.get("class", "") if isinstance(parent_attrs, dict) else ""
    # A row's listener sits on its tbody/table (selmap3: <tr js=False parent_js=True>); `is True`
    # because a MagicMock attribute is truthy.
    chain = [dom_node, parent, getattr(parent, "parent_node", None)]
    has_click_listener = any(
        getattr(n, "has_js_click_listener", None) is True for n in chain if n is not None
    )
    return {
        "tagName": dom_node.node_name.lower() if hasattr(dom_node, "node_name") else "",
        "id": attrs.get("id", ""),
        "name": attrs.get("name", ""),
        "className": attrs.get("class", ""),
        "ariaLabel": attrs.get("aria-label", ""),
        # Task G (nlrf G7): ARIA invalid-state signal — nlrf's state-verification
        # assembler emits a Get Attribute assertion when the field carries it.
        "ariaInvalid": attrs.get("aria-invalid", ""),
        "parentClassName": parent_class,
        "placeholder": attrs.get("placeholder", ""),
        "title": attrs.get("title", ""),
        "href": "" if node_hides_value(dom_node) else attrs.get("href", ""),
        "role": attrs.get("role", ""),
        "dataTestId": attrs.get(data_test_attr, ""),
        "dataTestAttr": data_test_attr,
        "type": attrs.get("type", ""),  # For input elements
        # A password / secret-marked field never reports what it holds (D8).
        "value": ""
        if node_hides_value(dom_node)
        else attrs.get("value", ""),  # Current value of input
        "xpath": dom_node.xpath if hasattr(dom_node, "xpath") else "",
        "backendNodeId": _backend_node_id(dom_node),
        "hasClickListener": has_click_listener,
    }


def _dom_node_text(dom_node) -> str:
    """Text content for a DOM node, "" when the node is text-less.

    Both browser-use accessors return None for a node carrying no text (an icon
    button, an image). Every caller stores this as ``textContent``, which a
    downstream log line slices — so the default belongs here, in one place,
    rather than being re-derived at each call site where a miss reintroduces the
    crash.

    The preferred accessor wins whenever it EXISTS, mirroring the if/elif this
    replaced: an empty meaningful text is an answer, not a reason to fall back.

    A password input or a secret-marked field skips its value (D8): browser-use reads
    the ``value`` attribute first, and a React page copies what was typed into it. So does a
    box around a marked field: its text would show what was typed.

    Returns:
        The node's text, always a str — never None.
    """
    if node_hides_value(dom_node) or holds_secret(dom_node):
        return node_text(dom_node)
    if hasattr(dom_node, "get_meaningful_text_for_llm"):
        return dom_node.get_meaningful_text_for_llm() or ""
    if hasattr(dom_node, "get_all_children_text"):
        return dom_node.get_all_children_text() or ""
    return ""


_FRAME_TAGS = ("iframe", "frame")


def _document_of(node):
    """The document that ``node`` stands in, in browser-use's own tree: the parent of a document is the frame it is
    shown in. None when the parents do not lead to one (a test's node)."""
    above = getattr(node, "parent_node", None)
    while isinstance(name := getattr(above, "node_name", None), str) and name != "#document":
        above = getattr(above, "parent_node", None)
    return above if name == "#document" else None


def _frame_hop(frame, indexed=()) -> tuple[str, int]:
    """The selector of a frame in its own document, and its place among the frames of its tag there. All of them
    count, also those the agent is not shown; those in a closed shadow root last, no address reaches them.
    ``indexed``: the frames to count when the tree does not say."""
    tag, document = frame.node_name.lower(), _document_of(frame)
    alike = [] if document else [o for o in indexed if o.node_name.lower() == tag]
    todo: list = [document] if document else []
    closed: list = []
    while todo or closed:
        node = (todo or closed).pop()
        if node.node_name.lower() == tag:
            alike.append(node)
        for root in reversed(node.shadow_roots or ()):
            (closed if root.shadow_root_type == "closed" else todo).append(root)
        todo += reversed(node.children_nodes or ())
    at = [o is frame for o in alike].index(True)
    attrs = [getattr(o, "attributes", None) or {} for o in alike]
    return frame_selector(attrs[at], attrs[:at] + attrs[at + 1 :], at, tag), at


def _home_of(node) -> tuple[str, Any] | None:
    """The hops to the document a numbered ``node`` stands in ("" for the page itself), and that document; of a
    frame, the document in it. None when browser-use's tree does not say: then the point decides."""
    document = _document_of(node)
    if document is None:
        return None
    is_frame = node.node_name.lower() in _FRAME_TAGS
    home, hops = document, []
    if is_frame:
        home, hops = node.content_document, [_frame_hop(node)[0]]
    while (frame := document.parent_node) is not None:
        hops.insert(0, _frame_hop(frame)[0])
        document = _document_of(frame)
    return FRAME_SEPARATOR.join(hops), home


def _detect_iframe_context(selector_map, coords: tuple) -> tuple:
    """
    Detect if element coordinates are inside an iframe's bounding box.

    This enables locator extraction for elements inside iframes by checking
    if the target coordinates fall within any iframe's bounds.

    Args:
        selector_map: Browser-use selector_map containing all elements
        coords: Tuple of (x, y) coordinates to check

    Returns:
        Tuple of (iframe_locator, iframe_id) if inside iframe, (None, None) otherwise.
        iframe_locator is the selector (e.g., 'iframe[id="main"]' or 'iframe[name="content"]')
    """
    if not selector_map or not coords:
        return None, None

    x, y = coords

    # A <frame> of a frameset is one too (bs #92). One hop names a frame of the page itself, never one in a frame.
    # shortcut: a call without a number, pointed into a frame of that frame, is not found by its point; one with a
    # number does not come here (_home_of).
    iframes = [
        elem
        for elem in selector_map.values()
        if hasattr(elem, "node_name")
        and elem.node_name.lower() in _FRAME_TAGS
        and getattr(_document_of(elem), "parent_node", None) is None
    ]

    for elem in iframes:
        if not (hasattr(elem, "absolute_position") and elem.absolute_position):
            continue
        pos = elem.absolute_position
        # Check if coordinates are within iframe bounds
        if not (pos.x <= x <= pos.x + pos.width and pos.y <= y <= pos.y + pos.height):
            continue

        iframe_locator, iframe_ordinal = _frame_hop(elem, iframes)
        attrs = getattr(elem, "attributes", None) or {}
        logger.info(f"🖼️ IFRAME DETECTED: Element at ({x}, {y}) is inside {iframe_locator}")
        names = (attrs.get("id"), attrs.get("name"), (attrs.get("title") or "").strip())
        identifier = next(filter(None, names), str(iframe_ordinal))
        return iframe_locator, identifier

    return None, None


def _keep_vision_on(agent) -> bool:
    """After a failed locator step, keep the screenshot on for the rest of this run.

    In 'auto' mode browser-use attaches an include_screenshot image to the ONE next call
    only; the agent can spend that call on another action and point blind again. It reads
    settings.use_vision on every step (agent/service.py:1138, 0.13.7), so flipping 'auto'
    to True keeps every later call sighted. An explicit True / False is left alone.
    Returns True only when it flipped.
    """
    settings = getattr(agent, "settings", None)
    if settings is None or getattr(settings, "use_vision", None) != "auto":
        return False
    settings.use_vision = True
    logger.info(
        "👁️ Vision kept on for the rest of this run after a failed locator step "
        "(signal: vision-sticky-on)"
    )
    return True


def _point_unit():
    """The point unit stated to the model: "grid", "pixel", or None (gemini / vertex: nothing stated)."""
    from browser_service.config import config

    return config.llm.point_unit


def _point_description(axis: str) -> str:
    """The x / y field description of find_unique_locator, with the unit when one is stated."""
    base = f"{axis} coordinate of element center"
    side, size = ("width", 1920) if axis == "X" else ("height", 1080)
    unit = _point_unit()
    if unit == "grid":
        return f"{base}, 0-1000 of the screenshot {side} ((0, 0) is the top-left corner)"
    if unit == "pixel":
        return f"{base}, in pixels of the 1920x1080 screenshot, 0-{size} ((0, 0) is the top-left corner)"
    return base


def _pixels_to_grid(params, browser_session):
    """The params with a pixel point put on the 0-1000 grid that every later line reads."""
    width, height = browser_use_link.view_size(browser_session)
    # + 0.5 = the pixel's centre: the scaling truncates, and an edge could come back one pixel off.
    return params.model_copy(
        update={
            "x": (int(params.x) + 0.5) * 1000 / width,
            "y": (int(params.y) + 0.5) * 1000 / height,
        }
    )


def _pixel_point(params, scaled_x, scaled_y, viewport_w, viewport_h):
    """bs #75: an index-less call's raw point read as screen pixels, or None when it has an index, lies outside the viewport or equals the scaled point."""
    # In pixel mode the point was pixels and is converted: there is no second reading of it.
    if params.element_index is not None or _point_unit() == "pixel":
        return None
    point = (int(params.x), int(params.y))
    inside = 0 <= point[0] < viewport_w and 0 <= point[1] < viewport_h
    return point if inside and point != (scaled_x, scaled_y) else None


# How the finder's reasons name a place, always in page pixels: behind the tag of an element, or in one of its three
# sentences. "Meet at (12, 30)" is the page's own text.
_TOLD_PLACE_RE = re.compile(
    r"((?<=> )at|^The point|^The coordinates|^No element at coordinates) \((-?\d+), (-?\d+)\)"
)


def _in_tool_unit(reason: str, viewport_w: int, viewport_h: int) -> str:
    """``reason`` for the model, its places as x and y in the unit the tool takes: the model sends back a
    place it was told (run c29e1040: told (705, 330) in pixels, it sent that on the 0-1000 grid)."""
    pixels = _point_unit() == "pixel"
    width, height = (viewport_w, viewport_h) if pixels else (1000, 1000)

    def told(place):
        x, y = int(place[2]) * width / viewport_w, int(place[3]) * height / viewport_h
        return f"{place[1]} x={round(x)}, y={round(y)}"

    return _TOLD_PLACE_RE.sub(told, reason)


def _unit_hint(params, scaled_x, scaled_y, viewport_w, viewport_h, landed_on=None):
    """bs #91: the reply line naming the 0-1000 grid unit, for an index-less point that failed."""
    grid_x = round(params.x * 1000 / viewport_w, 1)
    grid_y = round(params.y * 1000 / viewport_h, 1)
    # a no-evidence refusal checked nothing at the point: claim a landing only when one was seen
    landing = f", where it landed on {landed_on.upper()} (empty page)" if landed_on else ""
    return (
        f" Note: x and y are read on a 0-1000 grid of the screenshot ((0, 0) top-left, (1000, 1000) "
        f"bottom-right), not as page pixels. Your ({params.x:g}, {params.y:g}) became page pixel "
        f"({scaled_x}, {scaled_y}) on this {viewport_w}x{viewport_h} page{landing}. "
        f"If you measured your point in page pixels (for example with evaluate and getBoundingClientRect), "
        f"send the CENTRE of the element's box converted: x = pixel_x * 1000 / {viewport_w}, "
        f"y = pixel_y * 1000 / {viewport_h} (your point would be x={grid_x:g}, y={grid_y:g}), "
        f"with the element's visible text as expected_text if it has any."
    )


def _find_smallest_containing_element(selector_map, coords, viewport_area, skip_tag=None):
    """
    Find the selector_map element with the smallest bounding box containing coords.

    Skips elements whose bounding box covers more than 80% of the viewport — these
    are page wrappers (<body>, #page-container) not specific interactive targets.
    When the LLM provides wrong coordinates, only wrappers match, so skipping them
    lets the text-based strategies in smart_locator.py take over.

    Args:
        selector_map: browser-use selector_map (idx → EnhancedDOMTreeNode)
        coords: (x, y) tuple in page-absolute pixels
        viewport_area: viewport_w * viewport_h, used for the wrapper threshold
        skip_tag: optional uppercase tag name to always skip (e.g. 'IFRAME' when
                  looking for an element nested inside an iframe — we want the
                  contained element, not the iframe itself)

    Returns:
        (idx, dom_node) of the best match, or (None, None) if no match found
    """
    if not selector_map or not coords:
        return None, None

    x, y = coords
    wrapper_threshold = viewport_area * 0.8
    skip_tag_upper = skip_tag.upper() if skip_tag else None
    best_match = (None, None)
    best_area = float("inf")

    for idx, elem in selector_map.items():
        if not (hasattr(elem, "absolute_position") and elem.absolute_position):
            continue
        pos = elem.absolute_position
        if not (pos.x <= x <= pos.x + pos.width and pos.y <= y <= pos.y + pos.height):
            continue
        if (
            skip_tag_upper
            and hasattr(elem, "node_name")
            and elem.node_name.upper() == skip_tag_upper
        ):
            continue
        area = pos.width * pos.height
        if area <= 0:
            continue
        if area > wrapper_threshold:
            logger.debug(
                f"   ⏭️ Skipping [{idx}]: covers {area / viewport_area:.0%} of viewport "
                f"(likely page wrapper)"
            )
            continue
        if area < best_area:
            best_area = area
            best_match = (idx, elem)

    return best_match


async def _index_against_point(
    active_page, selector_map, indexed_data, centre, point, text, viewport_area, home=None
) -> tuple[Optional[str], Optional[int]]:
    """``index_or_point`` for one call: its verdict and, for "both", the pointed element's own number
    when it has one. ``centre``: the middle of the numbered element's box, for its frame when its
    ``home`` (``_home_of``) is not known. Two documents (one of them in a frame) or a page that cannot
    be read: the number stands. Never raises."""
    try:
        frame = _detect_iframe_context(selector_map, point)[0]
        if (frame or "") != (
            home[0] if home else _detect_iframe_context(selector_map, centre)[0] or ""
        ):
            return None, None
        root = frame_root(active_page, frame)
        numbered = root.locator(f"xpath={indexed_data['xpath']}")
        hit = await _hit_at(active_page, frame, point)
        if hit is None or await numbered.count() != 1:  # count first: no wait on a dead xpath
            return None, None
        verdict = await index_or_point(await numbered.element_handle(timeout=1000), hit, text)
        if verdict != "both":
            return verdict, None
        number, node = _find_smallest_containing_element(selector_map, point, viewport_area)
        box = await pointed_target(
            active_page, frame, {"xpath": getattr(node, "xpath", "")}, True, None
        )
        return verdict, number if box is not None and await box_is_hit(box, hit) else None
    except Exception as e:  # noqa: BLE001 — an unread page changes nothing
        logger.warning(
            f"   ⚠️ The number and the point were not compared ({type(e).__name__}): the number "
            f"stands (signal: index-point-unread)"
        )
        return None, None


# ═══════════════════════════════════════════════════════════════════════════════
# INTERACTION HELPERS (B0–C) — module-level so unit tests can import directly.
# performed_actions and element_specs are passed as explicit parameters rather
# than captured from a closure: this keeps concurrency isolation intact (each
# workflow creates its own set/dict in register_custom_actions) while making
# the dependency on mutable state visible at the call site and testable without
# closure-piercing tricks.
# ═══════════════════════════════════════════════════════════════════════════════


# Must match NLRF's _SECRET_VALUE_RE (element_identification.py): the WHOLE value is
# {{ NAME }}, any case, spaces allowed inside the braces; NLRF upper-cases the name.
_SECRET_VALUE_RE = re.compile(r"\{\{\s*([A-Za-z][A-Za-z0-9_]{0,63})\s*\}\}")


def secret_name(value: str, secrets: dict[str, str]) -> str | None:
    """NAME when the whole value is ``{{ NAME }}`` and NAME (upper-cased) is a key of
    ``secrets``; else None — the value is then typed literally, as today."""
    match = _SECRET_VALUE_RE.fullmatch(value) if isinstance(value, str) else None
    name = match.group(1).upper() if match else None
    return name if name in secrets else None


def _shown(value: str, secret: str | None) -> str:
    """What a note or log line shows for a value: ``<NAME>`` for a secret."""
    return f"<{secret}>" if secret else value


def _without_secret(text, secrets: dict[str, str]) -> str:
    """``text``, or "" when it shows an org secret (its first 8 characters: the text may be cut).

    The secret mark hides a field, what is inside it and the text of a box around it, never a page
    that repeats the value."""
    text = str(text or "")
    flat = " ".join(text.split())
    heads = (" ".join(value.split())[:8] for value in secrets.values())
    return "" if any(head and head in flat for head in heads) else text


def _error_text(error: Exception, secret: str | None) -> str | Exception:
    """An exception as a note or log line shows it: its type only when a secret is in play."""
    return type(error).__name__ if secret else error


async def _wait_for_page_stability(active_page) -> None:
    """Wait for page to stabilize after a click/submit/select that may trigger navigation.

    domcontentloaded (not networkidle) — HTML parsed and DOM built is sufficient
    for the next find_unique_locator call. Times out silently if the page is
    already stable or no navigation occurred. asyncio.sleep(0) yields to the
    event loop first so any pending CDP navigation events are dispatched before
    wait_for_load_state checks the current load state — prevents the race where
    the CDP click fires but navigation hasn't started yet when we check."""
    try:
        await asyncio.sleep(0)
        await active_page.wait_for_load_state("domcontentloaded", timeout=5000)
    except Exception:
        pass


async def _dispatch_browser_use_event(
    browser_session,
    node,
    action: str,
    value: str,
    element_id: str,
    performed_actions: set,
    secret: str | None = None,
):
    """Attempt the interaction via browser-use's built-in event bus (preferred path).

    Returns (note, status) on success or not_applicable.
    Returns (None, None) as the universal fall-through signal — Playwright path retries.
    performed_actions.add() is called on confirmed success and on a click or select event that ran out of
    time (it may have landed), never on fall-through.

    secret is the NAME when value is an org secret: the event is marked sensitive (browser-use
    then logs ``<NAME>``) and the note and log show ``<NAME>``, never the value."""
    try:
        if action in ("input", "type"):
            if not value:
                return "", "not_applicable"
            await browser_use_link.type_text(browser_session, node, value, secret)
            # TypeTextEvent types via CDP key events (character-by-character) — reliable if no exception raised.
            # Returns {input_x, input_y, actual_value} (0.12.6, re-verified 0.13.7). Built-in concatenation-detection retry
            # self-corrects append-instead-of-replace without caller intervention — but NOT for a
            # sensitive event, so _do_interaction checks a secret's field itself.
            performed_actions.add(element_id)
            return f"\n✅ AUTO-ACTION COMPLETE: Typed '{_shown(value, secret)}'", "auto_ok"

        elif action in ("click", "submit"):
            click_meta = await browser_use_link.click(browser_session, node)
            if isinstance(click_meta, dict) and "validation_error" in click_meta:
                # browser-use rejected click (file input or <select> element).
                # Fall through to Playwright which may handle these differently.
                return None, None
            performed_actions.add(element_id)
            return "\n✅ AUTO-ACTION COMPLETE: Clicked element", "auto_ok"

        elif action == "select":
            if not value:
                return "", "not_applicable"
            sel = await browser_use_link.select_option(browser_session, node, value)
            if isinstance(sel, dict) and sel.get("success") == "true":
                performed_actions.add(element_id)
                return f"\n✅ AUTO-SELECT: Selected '{_shown(value, secret)}'", "auto_ok"
            # Any failure (Tom Select sibling pattern, option not found, unrecognised element, etc.)
            # — fall through to Playwright which has a wider selection strategy.
            # Do NOT add to performed_actions here; Playwright path will handle it.
            return None, None

        elif action in ("check", "uncheck"):
            # browser-use has no dedicated check/uncheck event — verified from source.
            # ClickElementEvent is a blind toggle with no state awareness (just clicks coordinates).
            # Fall through to Playwright's loc.check() / loc.uncheck() which are state-aware.
            return None, None

    except Exception as e:
        logger.warning(
            f"   AUTO-ACTION event path error for {element_id} ({action}): {_error_text(e, secret)}"
        )
        if isinstance(e, TimeoutError) and action in ("click", "submit", "select"):
            # The event's own time ran out (15 s, a select 8 s): a script that keeps the page busy means
            # that it landed, and a second one can order twice.
            # shortcut: a page that froze before the click reads the same, so its click is skipped;
            # upgrade when browser-use tells how far it came.
            performed_actions.add(element_id)
            return (
                f"\n✅ AUTO-ACTION COMPLETE: {action} sent, the page was slow after it",
                "auto_ok",
            )
        # Any other error: nothing landed — fall through to Playwright.
        return None, None


def _step_locator(active_page, locator_str: str, iframe_context: str | None):
    """(root, locator) for a step: the page, or Playwright's own frame locator for the
    step's frame — the form Browser Library turns ``<frame> >>> <locator>`` into."""
    root = frame_root(active_page, iframe_context)
    return root, root.locator(strip_frame(locator_str, iframe_context))


async def _part_or_items(
    active_page,
    iframe_context: str | None,
    result: dict,
    text: str,
    target,
    by_number: bool,
    answers: dict,
    ask,
    named: str = "",
) -> dict:
    """``result``, a list the finder climbed to from ``text``; or the one part of every item the agent pointed
    at (``part_of_each``), when the verifier says the step reads just the part (bench q10: "titles" shipped
    the whole cards). ``answers``: what it said before for this element, ``_part_seen`` → answer; a real
    answer stands while the parts show the same texts, since a second call may get another one.
    ``named``: the agent's own address, when it sent one; then the part is what that finds in every item
    (``named_part_of_each``)."""
    try:
        best = result["best_locator"]
        root, items = _step_locator(active_page, best, iframe_context)
        items_at = strip_frame(best, iframe_context)
        if named:
            part = await named_part_of_each(
                root, items_at, text, target, strip_frame(named, iframe_context)
            )
        else:
            part = await part_of_each(root, items_at, text, target, by_number)
        if part is None:
            return result
        parts = root.locator(part)
        shipped = add_frame(part, iframe_context) if iframe_context else part
        seen = await _part_seen(active_page, iframe_context, shipped)
        reads = answers.get(seen) or await ask(items, parts)
        logger.info(
            f"   📎 '{best}' or its part '{part}': the step reads {reads} (signal: list-part-{reads})"
        )
        if not seen or await _part_seen(active_page, iframe_context, shipped) != seen:
            return result  # the page changed during the question
        if reads in ("part", "items"):
            answers[seen] = reads
        if reads != "part":
            return result
        tier = {"stability": classify_locator(shipped)}
        entry = {**result["all_locators"][0], "locator": shipped, **tier}
        own = await parts.first.evaluate(
            "e => ({tagName: e.localName, className: e.getAttribute('class') || ''})",
            timeout=FIT_READ_TIMEOUT_MS,
        )
        return {
            **result,
            "best_locator": shipped,
            **tier,
            "all_locators": [entry],
            "element_info": {**(result.get("element_info") or {}), **own},
        }
    except Exception as e:  # noqa: BLE001 — the whole items ship, as before
        logger.info(f"   The part of the list was not judged ({type(e).__name__})")
        return result


async def _part_seen(active_page, iframe_context: str | None, part: str) -> tuple | None:
    """What the verifier's answer about ``part`` stands for: its address and the texts it shows now."""
    try:
        parts = _step_locator(active_page, part, iframe_context)[1]
        return part, *await parts.all_inner_texts()
    except Exception:  # noqa: BLE001 — unknown: no earlier answer counts
        return None


async def _scrolled_centre(active_page, iframe_context: str | None, element_data: dict):
    """Scroll the indexed element into view, once: the centre of its box then, or None when it is still
    above or left of the view, has no box, or cannot be read."""
    try:
        target = await pointed_target(active_page, iframe_context, element_data, True, None)
        if target is None:
            return None
        await target.scroll_into_view_if_needed(timeout=2000)
        box = await target.bounding_box()
    except Exception as e:
        logger.info(f"   📜 the element could not be scrolled to ({type(e).__name__})")
        return None
    if not box:
        return None
    centre = (int(box["x"] + box["width"] / 2), int(box["y"] + box["height"] / 2))
    return centre if min(centre) >= 0 else None


async def _shipped_element(
    active_page, locator_str: str, iframe_context: str | None, secrets: dict[str, str]
) -> str:
    """The element a shipped locator resolves to, for its log line; "" for a field that hides its value."""
    from browser_service.agent.element_verifier import ELEMENT_FACTS_JS

    try:
        loc = _step_locator(active_page, locator_str, iframe_context)[1].first
        facts = await loc.evaluate(
            f"el => {HIDES_VALUE_JS}(el) ? null : ({ELEMENT_FACTS_JS})(el)", timeout=2000
        )
        if not facts:
            return ""
        box = await loc.bounding_box(timeout=2000)
        at = "({x:.0f}, {y:.0f}, {width:.0f}, {height:.0f})".format(**box) if box else "none"
        text = _without_secret(facts.get("text"), secrets)[:40]
        el_id = _without_secret(facts.get("id"), secrets)
        return f"<{facts['tag']}> id={el_id!r} text={text!r} box={at}"
    except Exception as e:  # noqa: BLE001 — a log line must never drop a pick
        return f"not read ({type(e).__name__})"


# Does the page show ONE whole list and nothing but it, as it does after loading? Yes only for the one shape named
# here, any other is "not sure": a wrong number would make a wrong test pass (looser rules did, on pages like SHAPES).
# So cards in one wrapper a line, two links a card and a list with an advert in it are "not sure" too, though a person
# could count them. A group inside a shadow root as well: the next root may hold more of it.
# shortcut: rows drawn in view only, with a longer column of text beside them, are "sure" though wrong; upgrade when
# a real page shows it.
_WHOLE_GROUP_JS = """(els) => {
  if (els.length < 2 || els.some((e) => e.getRootNode() !== document)) return false;
  const seen = (e) => e.checkVisibility({opacityProperty: true, visibilityProperty: true});
  const area = (e) => e.getBoundingClientRect(), page = document.documentElement;
  const header = (e) => e.matches('thead tr') || (e.matches('tr,[role=row]') && !e.querySelector('td,[role=cell],[role=gridcell]'));
  const members = new Set(els), span = document.createRange();
  span.setStartBefore(els[0]);
  span.setEndAfter(els.at(-1));
  const list = span.commonAncestorContainer;
  const parts = new Set(els.map((e) => { while (e.parentElement !== list) e = e.parentElement; return e; }));

  // ONE LIST: one element holds them all, and each of its parts holds one
  if (parts.size < els.length || els.some(header)) return false;

  // NOTHING LEFT OUT: no part like the others without a member, no words between the members, no element like one elsewhere
  const tags = new Set([...parts].map((e) => e.localName)), names = new Set([...parts].flatMap((e) => [...e.classList]));
  const plain = [...parts].some((e) => !e.classList.length), between = (e) => span.intersectsNode(e) && e.textContent.trim();
  const alike = (e) => tags.has(e.localName) && (plain || /^(li|tr)$/.test(e.localName) || [...e.classList].some((name) => names.has(name)));
  if ([...list.children].some((e) => !parts.has(e) && !header(e) && (alike(e) || between(e)) && seen(e) && area(e).height)) return false;
  const same = [...new Set(els.filter((e) => e.classList.length)
    .map((e) => [e.localName, ...e.classList].map((name) => CSS.escape(name)).join('.')))];
  if (same.length && [...document.querySelectorAll(same.join())].some((e) => !members.has(e) && !header(e) && seen(e))) return false;

  // NOTHING UNDRAWN: no room for one more part between the last member and what follows it, in the list, in its scroll
  // box, and in whatever holds the list and is longer than the window
  const lowest = Math.max(...els.map((e) => area(e).bottom)), room = Math.min(...[...parts].map((e) => area(e).height)) - 1;
  for (let p = list; p && p !== document.body && p !== page; p = p.parentElement) {
    const style = getComputedStyle(p), box = /auto|scroll/.test(style.overflowY) && p.scrollHeight > p.clientHeight;
    if (p !== list && !box && (area(p).bottom <= innerHeight || /flex|grid/.test(getComputedStyle(p.parentElement).display))) continue;
    const below = [...p.querySelectorAll('*')].filter((e) => !e.childElementCount && e.textContent.trim() && seen(e))
      .map((e) => area(e).top).filter((top) => top >= lowest - 1);
    const end = box ? area(p).top + p.scrollHeight - (p === list ? 0 : parseFloat(style.paddingBottom)) : area(p).bottom;
    if (Math.min(end, ...below) - lowest > room) return false;
    if (box) break;
  }

  // EVERY MEMBER SHOWN: visible, on the page, in no scrolled box, cut off by none
  return els.every((e) => {
    let box = area(e);
    if (!seen(e) || !box.width || !box.height || box.right <= 0 || box.bottom <= 0 || box.left >= page.scrollWidth) return false;
    for (let p = e.parentElement; p; p = p.parentElement) {
      if (p.scrollTop > 0) return false;
      if (p === document.body || p === page) continue;
      const flow = getComputedStyle(p).overflow, frame = area(p);
      if (/auto|scroll/.test(flow)) box = frame;
      else if (/hidden|clip/.test(flow) && (box.right <= frame.left || box.left >= frame.right
        || box.bottom <= frame.top || box.top >= frame.bottom)) return false;
    }
    return true;
  });
}"""


async def _count_shown(
    active_page, locator_str: str, iframe_context: str | None, expected: int
) -> tuple[int | None, bool]:
    """(how many elements the locator finds, sure). Sure: another number than ``expected``, the same one 2 s
    later (rows may still arrive), and the page shows the whole group (_WHOLE_GROUP_JS). (None, False) when it
    cannot be read or the group is gone."""
    try:
        loc = _step_locator(active_page, locator_str, iframe_context)[1]
        seen = await loc.count()
        if seen == expected:
            return seen, False
        await asyncio.sleep(2)
        # one read: a row may arrive between two
        again, whole = await loc.evaluate_all(f"(els) => [els.length, ({_WHOLE_GROUP_JS})(els)]")
        at_top = await active_page.evaluate("scrollY === 0")  # the page around a frame too
        return again or None, again == seen and whole and at_top
    except Exception as e:  # noqa: BLE001 — a number that was not read is no difference
        logger.info(f"   the group could not be counted ({type(e).__name__})")
        return None, False


# The shown text of one message, as the test's Get Text reads it. null: it is hidden, holds a field, a list or a table,
# or the site was not asked for English, the language of the test's own browser.
_MESSAGE_JS = """(el) => {
    const MORE = 'input:not([type=hidden]), textarea, select, ul, ol, dl, table, iframe, [contenteditable], '
        + ['textbox', 'list', 'listbox', 'menu', 'table', 'grid'].map((role) => `[role=${role}]`).join(', ');
    if (el.matches(MORE) || el.querySelector(MORE) || !el.checkVisibility()) return null;
    return navigator.language.toLowerCase().startsWith('en') ? el.innerText : null;
}"""

# Did the page kept before the last action hold this message already, shown or not? A page that only talks about it did not:
# 'Confirm the message "Sent!" is visible'. There something stands beside the words in the same piece of text (text node);
# the text of an element that is still there begins and ends where such a piece does, however tags cut it.
_SAID_BEFORE_JS = """([html, text]) => {
    const kept = new DOMParser().parseFromString(html, 'text/html');
    kept.querySelectorAll('script, style, template, noscript').forEach((e) => e.remove());
    const plain = (s) => s.replace(/\\s+/g, '').toLowerCase();
    const words = plain(text), walk = kept.createTreeWalker(kept.body, NodeFilter.SHOW_TEXT), starts = [0], pieces = [];
    if (!words) return true;  // a mark JavaScript calls blank and Python does not: the search below would never end
    while (walk.nextNode()) {
        pieces.push(plain(walk.currentNode.data));
        starts.push(starts.at(-1) + pieces.at(-1).length);
    }
    const page = pieces.join('');
    for (let at = page.indexOf(words), first = 0; at >= 0; at = page.indexOf(words, at + 1)) {
        while (starts[first + 1] <= at) first++;
        let last = first;
        while (starts[last + 1] < at + words.length) last++;
        if (starts[first] === at && starts[last + 1] === at + words.length) return true;
    }
    return false;
}"""

_LONGEST_MESSAGE = 300
_TYPE_AGAIN_RE = re.compile(r'type "(.*)" into ')


def _typed_values(specs: dict[str, dict]) -> set[str]:
    """Every text the plan types, but a stored secret's ``{{NAME}}``."""
    values = [spec["value"] for spec in specs.values() if spec["action"] in ("input", "type")]
    again = [_TYPE_AGAIN_RE.match(step) for spec in specs.values() for step in spec["then"] or ()]
    return {" ".join(str(v).split()) for v in [*values, *(m[1] for m in again if m)]} - {""}


async def _message_text(
    active_page,
    tab: int,
    locator_str: str,
    iframe_context: str | None,
    typed: set[str],
    secrets: dict[str, str],
    kept_pages: list,
) -> str | None:
    """The words of the message this read found, for a test that was asked to check them and not told which.

    None for all that may not be the message's own words: a text that is another one a second later, one of the page
    before our last action in this ``tab`` (or that page was not kept), more than one element, a long text, one that shows
    a stored secret. In a tab without an action of ours it is the last one in any: that opened it. A typed text is cut out and
    stands as ``{typed}``: it never leaves by this way, a password neither."""
    try:
        here = [kept for kept in kept_pages if kept[0] == tab] or kept_pages
        before = here[-1][1] if here else ""
        if before is None or (kept_pages and iframe_context):  # a frame's own page is not kept
            return None
        loc = _step_locator(active_page, locator_str, iframe_context)[1]
        text = await loc.evaluate(_MESSAGE_JS, timeout=2000)  # raises when it finds several
        if not text or not text.strip() or len(text) > _LONGEST_MESSAGE:
            return None
        await asyncio.sleep(1)
        if text != await loc.evaluate(_MESSAGE_JS, timeout=2000):
            return None
        if before and await active_page.evaluate(_SAID_BEFORE_JS, [before, text]):
            return None
        if not _without_secret(text, secrets):
            return None
        for value in sorted(typed, key=len, reverse=True):
            words = r"\s+".join(map(re.escape, value.split()))  # the page may show other blanks
            text = re.sub(rf"(?<!\w){words}(?!\w)", "{typed}", text, flags=re.IGNORECASE)
            if len(value) > 3 and value.casefold() in " ".join(text.split()).casefold():
                return None  # inside a longer word: nothing sure is left of it
        return text
    except Exception as e:  # noqa: BLE001 — words that were not read are not given
        logger.info(f"   the message could not be read ({type(e).__name__})")
        return None


_LONGEST_SHOWN = 1000
# The text of the one element that holds most words of ``value`` (a row of a list), as the test's Get Text reads it, when no
# line of it holds the whole value; and the small base number right behind the value ("1101" and a lowered 2 read "11012").
# null: a field, a hidden element, one that shows a hidden value, or one that holds the value as it is.
_SHOWN_JS = f"""(els, value) => {{
    const flat = (s) => s.replace(/\\s+/g, ' ').trim().toLowerCase(), words = flat(value).split(' ');
    const held = (el) => words.filter((w) => flat(el.innerText).includes(w)).length;
    const texts = els.filter((el) => el.innerText && !el.matches('input, textarea, select') && el.checkVisibility()
        && !{HIDES_TEXT_JS}(el));
    if (!texts.length) return null;
    const el = texts.reduce((best, one) => held(one) > held(best) ? one : best);
    const low = (s) => s.matches('sub') || getComputedStyle(s).verticalAlign === 'sub', word = /[\\p{{L}}\\p{{N}}_]/u;
    const beside = (s, side) => {{
        const range = document.createRange();
        range.selectNodeContents(el);
        range[side](s);
        return range.toString().toLowerCase();
    }};
    const base = [...el.querySelectorAll('*')].find((s) => {{
        if (!/^\\d{{1,2}}$/.test(s.textContent.trim()) || !low(s)) return false;
        const before = beside(s, 'setEndBefore'), at = before.length - flat(value).length;
        return before.endsWith(flat(value)) && !word.test(before[at - 1] || ' ') && !word.test(beside(s, 'setStartAfter')[0] || ' ');
    }});
    const whole = (one) => one.innerText.split('\\n').some((line) => flat(line).includes(flat(value)));
    if (!base && texts.some(whole)) return null;
    return {{ text: el.innerText, tail: base ? base.textContent.trim() : '' }};
}}"""


async def _shown_text(
    active_page, locator_str: str, iframe_context: str | None, value: str, secrets: dict[str, str]
) -> dict[str, str]:
    """What a read element shows in place of the text the test wants there: ``shown_text``, and ``shown_tail`` for a base
    number. {} when it holds the text, when it cannot be read, is long or shows a stored secret."""
    try:
        loc = _step_locator(active_page, locator_str, iframe_context)[1]
        seen = await loc.evaluate_all(_SHOWN_JS, value)
    except Exception as e:  # noqa: BLE001 — a text that was not read is not given
        logger.info(f"   the shown text could not be read ({type(e).__name__})")
        return {}
    if not seen or len(seen["text"]) > _LONGEST_SHOWN or not _without_secret(seen["text"], secrets):
        return {}
    return {"shown_text": seen["text"], **({"shown_tail": seen["tail"]} if seen["tail"] else {})}


# The options of ``select`` whose label is ``value`` in any letter case, else those that hold it, two words or more, as
# whole words ("price: low to high" in "Sort by price: low to high"). One word is no proof: a list without "Large" may
# still hold "Extra Large". What such a label adds must say nothing about the choice: half of the other options add the
# same ("Sort by", "per page"), or it is a bracket without letters at the end, a price ("(6,40 €)"). The "Not" of a lone
# "Not in stock" and the "West" of "West New York" do.
_HOLDING_JS = r"""(select, value) => {
    const flat = (s) => s.replace(/\s+/g, ' ').trim().toLowerCase(), words = flat(value);
    const options = [...select.options], same = options.filter((o) => words && flat(o.label) === words);
    if (same.length || !words.includes(' ')) return same;
    const said = words.replace(/[.*+?^${}()|[\]\\/]/g, '\\$&');
    const whole = new RegExp(`(?<![\\p{L}\\p{N}])${said}(?![\\p{L}\\p{N}])`, 'u');
    return options.filter((o) => {
        const at = flat(o.label).search(whole);
        if (at < 0 || o.matches(':disabled')) return false;
        const before = flat(o.label).slice(0, at), after = flat(o.label).slice(at + words.length);
        if (!before && /^ \([^()\p{L}]*\)$/u.test(after)) return true;
        const alike = options.filter((x) => flat(x.label).startsWith(before) && flat(x.label).endsWith(after));
        return (alike.length - 1) * 2 >= options.length - 1;
    });
}"""

# The label of the one option that fits the plan's value by its text or its value attribute, any letter case, else that
# holds it (``_HOLDING_JS``), when it is the one selected now and no other option reads the same. A no-break space stays, at
# its start too (an option drawn further in). Tom Select draws its box right behind the <select>.
_PICKED_JS = f"""(el, value) => {{
    const select = el.matches('select') ? el : el.closest('.ts-wrapper')?.previousElementSibling;
    if (!select?.matches('select') || {HIDES_VALUE_JS}(select)) return '';
    const flat = (s) => s.replace(/\\s+/g, ' ').trim().toLowerCase(), options = [...select.options];
    const bare = (s) => s.replace(/^[ \\t\\n\\r\\f]+|[ \\t\\n\\r\\f]+$/g, '');
    const same = options.filter((o) => [o.label, o.text, o.value].some((s) => flat(s) === flat(value)));
    const fits = same.length ? same : ({_HOLDING_JS})(select, value);
    const label = fits.length === 1 && fits[0].selected ? bare(fits[0].label) : '';
    return options.filter((o) => bare(o.label) === label).length === 1 ? label : '';
}}"""


async def _document_text(active_page, iframe_context: str | None) -> str | None:
    """All that the document of a step shows; None when it cannot be read."""
    try:
        body = frame_root(active_page, iframe_context).locator("body")
        return await body.inner_text(timeout=1000)
    except Exception as e:  # noqa: BLE001 — a text that was not read proves nothing
        logger.info(f"   the page's text could not be read ({type(e).__name__})")
        return None


async def _shows_no_text(active_page, locator_str: str, iframe_context: str | None) -> bool:
    """True when the one element at ``locator_str`` shows and announces nothing (``OWN_TEXT_JS``). A group, or a page
    that cannot be read, is False."""
    try:
        loc = _step_locator(active_page, locator_str, iframe_context)[1]
        return not any(await loc.evaluate(OWN_TEXT_JS, timeout=1000))
    except Exception as e:  # noqa: BLE001 — unknown is not empty
        logger.info(f"   the text of the pick could not be read ({type(e).__name__})")
        return False


async def _picked_label(
    active_page, locator_str: str, iframe_context: str | None, value: str
) -> str:
    """The page's own words of the option a select step picked for ``value``; "" when they are not sure."""
    try:
        loc = _step_locator(active_page, locator_str, iframe_context)[1]
        return await loc.evaluate(_PICKED_JS, value, timeout=1000)
    except Exception as e:  # noqa: BLE001 — the pick may have opened another page
        logger.info(f"   the picked option could not be read ({type(e).__name__})")
        return ""


async def _mark_secret_field(active_page, locator_str: str, iframe_context: str | None) -> None:
    """Mark the step's field before a secret is typed, so no later read of it shows the value (D8).

    A failure logs the exception type only (its message could hold the field's text)
    and typing carries on."""
    try:
        _, loc = _step_locator(active_page, locator_str, iframe_context)
        # Only a label's mark goes to its field (Playwright's fill follows label.control and nothing else).
        await loc.evaluate(
            "el => ((el.localName === 'label' && el.control) || el)"
            f".setAttribute('{SECRET_MARK}', '')",
            timeout=2000,
        )
    except Exception as e:
        logger.warning(f"   ⚠️ could not mark the secret field: {type(e).__name__}")


async def _field_holds(
    active_page, locator_str: str, iframe_context: str | None, expected: str
) -> bool:
    """True when the step's field holds ``expected``, or cannot be read (a contenteditable
    editor) — then the typing result stands, as the fill tier accepts an unread fill."""
    try:
        _, loc = _step_locator(active_page, locator_str, iframe_context)
        return await loc.input_value(timeout=2000) == expected
    except Exception:
        return True


async def _read_field(active_page, locator_str: str, iframe_context: str | None) -> dict | None:
    """What the step's element shows now (``step_truth.FIELD_JS``), None when it cannot be read."""
    try:
        loc = _step_locator(active_page, locator_str, iframe_context)[1]
        state = await loc.evaluate(FIELD_JS, timeout=1000)
        return state if isinstance(state, dict) else None
    except Exception as e:  # noqa: BLE001 — what was not read proves nothing
        logger.info(f"   the element could not be read ({type(e).__name__})")
        return None


async def _event_result_stands(
    active_page,
    locator_str: str,
    iframe_context: str | None,
    element_id: str,
    performed_actions: set,
    status: str,
    value: str,
    secret: str | None,
    was: dict | None,
) -> bool:
    """False when the typing left its field as it was or empty, or a secret's left it without the secret. ``was``: the
    field before it (``_read_field``), None for an action that types nothing.

    A sensitive event skips browser-use's own read-back and "field not cleared" retry, so
    a pre-filled field can keep its old text. The caller then falls through to the
    Playwright fill() tier — one fill, the action no longer counted as performed."""
    if was and status == "auto_ok":
        now = await _read_field(active_page, locator_str, iframe_context)
        if not_taken(was, now, value):
            performed_actions.discard(element_id)
            logger.info(
                f"   {element_id}: the typing changed nothing there (signal: typing-not-taken)"
            )
            return False
    if (
        not secret
        or status != "auto_ok"
        or await _field_holds(active_page, locator_str, iframe_context, value)
    ):
        return True
    performed_actions.discard(element_id)
    logger.info(
        f"   🔑 {element_id}: the field does not hold <{secret}> after typing — typing it with fill()"
    )
    return False


# Does the field refuse this text? The rule of Playwright's fill() up to 1.62, which set the value, then raised "Malformed
# value"; 1.66 raises nothing and leaves the field empty. Asked on a copy, so what stands in the field stays.
_REFUSES_JS = """(el, text) => {
    const f = el.matches('input, textarea, select') ? el : el.closest('label')?.control || el;
    if (f.localName !== 'input') return false;
    const said = f.type === 'color' ? text.trim().toLowerCase() : text.trim();
    if (!['color', 'date', 'time', 'datetime-local', 'month', 'range', 'week'].includes(f.type)) return false;
    const copy = f.cloneNode();
    copy.value = said;
    return copy.value !== said;
}"""


async def _fill_field(
    active_page,
    locator_str: str,
    iframe_context: str | None,
    value: str,
    element_id: str,
    performed_actions: set,
    secret: str | None = None,
) -> tuple[str, str] | None:
    """Playwright's ``fill``, the call the generated test types with: (note, status), or None when it
    raised or the field takes no such text. What the page made of the text stands: a mask, a shortened text, a field that took its
    value and emptied itself (a second way of typing would give it twice)."""
    shown = _shown(value, secret)
    try:
        _, loc = _step_locator(active_page, locator_str, iframe_context)
        refused = False
        with contextlib.suppress(Exception):  # not asked: fill() tells
            refused = await loc.evaluate(_REFUSES_JS, value, timeout=1000) is True
        if refused:
            logger.info(f"   ⌨️ {element_id}: the field takes no such text (signal: fill-refused)")
            return None
        await loc.fill(value, timeout=5000)
    except Exception as e:
        logger.info(f"   ⌨️ {element_id}: fill() raised {type(e).__name__} (signal: fill-raised)")
        return None
    performed_actions.add(element_id)
    try:
        actual = await loc.input_value(timeout=2000)
    except Exception:
        # input_value() unsupported (e.g. contenteditable) — accept fill result
        return f"\n✅ AUTO-ACTION COMPLETE: Typed '{shown}' (fill, unverified)", "auto_partial"
    if actual == value:
        return f"\n✅ AUTO-ACTION COMPLETE: Typed '{shown}' (fill, verified)", "auto_ok"
    # the page reformatted the value (a mask, maxlength): the test's Fill Text gets the same
    field_shows = "another value" if secret else f"'{actual}'"
    return (
        f"\n✅ AUTO-ACTION COMPLETE: Typed '{shown}' (fill, field shows {field_shows})",
        "auto_partial",
    )


def _next_step_types(element_specs: dict, element_id: str) -> bool:
    """True when the plan's element after ``element_id`` is typed or selected too, and nothing is
    left to do on this one: a key that follows needs its focus."""
    if element_specs.get(element_id, {}).get("then"):
        return False
    ids = iter(element_specs)
    after = next(ids, None) if element_id in ids else None  # `in` stops right behind element_id
    return element_specs.get(after, {}).get("action") in ("input", "type", "select")


async def _leave_field(active_page, locator_str: str, iframe_context: str | None) -> None:
    """Take the focus from the filled field, as the test's next typing step does: a suggestion list
    that is still open covers the next field. A failure changes nothing."""
    try:
        _, loc = _step_locator(active_page, locator_str, iframe_context)
        # fill() types into a label's control, so that is the field to leave
        await loc.evaluate(
            "el => ((el.localName === 'label' && el.control) || el).blur()", timeout=2000
        )
    except Exception as e:
        logger.info(f"   the filled field was not left ({type(e).__name__})")


# Only a visible container can hold the option the click opened (#40); the list is the record tier's.
_VISIBLE_CONTAINERS = ", ".join(f"{sel}:visible" for sel in OPTION_SELECTORS)

# Playwright's text matcher drops these two before it compares: a value made only of them is empty to the tier.
_INVISIBLE = str.maketrans("", "", "\N{ZERO WIDTH SPACE}\N{SOFT HYPHEN}")

# Record-tier outcomes that end the step: the option was clicked, or the list proves it is not there.
_RECORD_DONE = {"recorded", "no_unique_locator"}
_RECORD_REFUSED = {
    "option_missing": "the option is not shown in the list the click opened",
    "option_disabled": "the option is disabled",
}


# Of the lists that show now, the click opened those not in `before`; the outermost ones: one inside another holds the
# same options. [how many, the places of the options that stand in one]. One look at the elements themselves: a list
# found again by its place may be another one by then.
_OPENED_JS = """(_, [lists, before, options]) => {
    const inside = (e, box) => box.contains(e) || !!e.getRootNode().host && inside(e.getRootNode().host, box);
    const ours = lists.filter((e) => !before.includes(e));
    const opened = ours.filter((e) => !ours.some((o) => o !== e && o.contains(e)));
    return [opened.length, options.flatMap((e, i) => opened.some((o) => o !== e && inside(e, o)) ? [i] : [])];
}"""


async def _option_in_opened(scope, before: list, value: str):
    """The option that shows ``value`` in the lists of ``scope`` that the click opened (not in ``before``), whole
    text first, then a part of it, and how it was matched. Twice the whole text in the one opened list: the first.
    Else (None, how many) when it is not there exactly once: another list of the page is another field's, and a
    wrong click is worse than a failed step (bs #51).
    The list and its options have TOTAL_S to show."""
    lists = scope.locator(_VISIBLE_CONTAINERS)
    until = time.monotonic() + TOTAL_S
    while True:
        late = time.monotonic() >= until
        for how in ("exact", "partial") if late else ("exact",):
            texts = scope.get_by_text(value, exact=how == "exact").filter(visible=True)
            options, shown = await texts.element_handles(), await lists.element_handles()
            if not options:
                continue
            opened, ours = await options[0].evaluate(_OPENED_JS, [shown, before, options])
            if ours:
                one = len(ours) == 1 or (how == "exact" and opened == 1)
                return (options[ours[0]], how) if one else (None, len(ours))
        if late:
            return None, 0
        await asyncio.sleep(POLL_S)


def _skip_record_tier(reason: str, element_id: str) -> None:
    """The fixed line for a select step the record tier does not run on or gives back (never a value)."""
    logger.info(f"   record_tier=skipped reason={reason} element={element_id}")


def _put_record(record_out: dict, res, value: str) -> None:
    """The tier's outcome on ``record_out``, with what the read proof needs (``apply_record_result``)."""
    record_out.update(
        outcome=res.outcome,
        option_locator=res.option_locator,
        option_typed=res.option_typed,
        shown_before=res.shown_before,
        field_name=res.field_name,
        own_counts=res.own_counts,
        option_texts=res.option_texts,
        picked_text=res.picked_text,
        before_listed=res.before_listed,
        value=value,
    )


async def _record_tier_step(
    active_page,
    locator_str: str,
    iframe_context: str | None,
    value: str,
    element_id: str,
    performed_actions: set,
    record_out: dict | None,
):
    """Run the dropdown record tier for a select step on a non-native element, or on the widget of a
    native select Playwright counts hidden (``_hidden_select_step``). A visible native select keeps
    today's route. ``record_out["read_listed"]`` (the call site's in-frame locator strings) are the
    read proof's listed candidates.

    Returns ``(done, pre_clicked)``: ``done`` is ``(note, status)`` when the tier ended the
    step; otherwise the step goes on as before and ``pre_clicked`` holds the option lists that
    showed before the tier's click, for the click-to-open tier, when that click was made."""
    try:
        root, loc = _step_locator(active_page, locator_str, iframe_context)
        tag = await loc.evaluate("e => e.tagName", timeout=2000)
        if not isinstance(tag, str):
            raise TypeError(type(tag).__name__)
        if tag.upper() == "SELECT":
            if await loc.is_visible():
                _skip_record_tier("native_select", element_id)
                return None, None
            return await _hidden_select_step(
                active_page,
                root,
                loc,
                iframe_context,
                value,
                element_id,
                performed_actions,
                record_out,
            )
        # For Tier 2, only for a non-native element: a native select makes today's calls
        before = await root.locator(_VISIBLE_CONTAINERS).element_handles()
    except Exception as e:
        logger.debug("   record tier: step (%s)", type(e).__name__)
        _skip_record_tier("error", element_id)
        return None, None
    opener_handle = None
    if record_out is not None:  # the node the tier clicks: a later read locator must land on it
        try:
            opener_handle = await loc.element_handle(timeout=2000)
        except Exception as e:
            logger.debug("   record tier: opener handle (%s)", type(e).__name__)
    res = await record_choice(
        active_page,
        root,
        loc,
        value,
        iframe_context,
        opener_selector=strip_frame(locator_str, iframe_context),
        read_listed=record_out.get("read_listed") if record_out is not None else None,
    )
    logger.info(f"   record_tier={res.outcome} element={element_id}")
    if record_out is not None:
        _put_record(record_out, res, value)
        if res.outcome == "recorded" and opener_handle is not None:
            record_out["opener_handle"] = opener_handle  # apply_record_result disposes it
            opener_handle = None
    if opener_handle is not None:
        await opener_handle.dispose()
    if res.outcome in _RECORD_DONE:
        performed_actions.add(element_id)
        return (
            f"\n✅ AUTO-SELECT: Selected '{value}' (record tier, {res.outcome})",
            "auto_ok",
        ), None
    if res.outcome in _RECORD_REFUSED:
        return (
            f"\n⚠️ AUTO-SELECT FAILED: {_RECORD_REFUSED[res.outcome]} ({res.outcome}). "
            f"Do not retry it or select it yourself; move to the next element.",
            "auto_failed",
        ), None
    return None, before if res.clicked else None


async def _hidden_select_step(
    active_page,
    root,
    select_loc,
    iframe_context: str | None,
    value: str,
    element_id: str,
    performed_actions: set,
    record_out: dict | None,
):
    """A native select Playwright counts hidden (Chosen, Choices.js, …): its test step would time out, so the
    tier picks through the select's visible widget (``hidden_select_widget``), whose handle is the node the
    read proof lands on. Proven only when the pick is recorded and the select's own chosen text then shows the
    value; the result is then rewritten to the widget (``record_out["widget"]``). A select that already shows
    the value proves nothing that way, so the widget first picks another option (``other_option``; none: today's
    path, nothing clicked) and the select must show it and not the value; a switch or pick back whose click landed
    but was not proven leaves the discovery page on that option. Anything else: one Escape (the tier's own on a
    refusal) and today's path on the select, never a refusal (an option missing from the widget's list is not
    reported); a pick made in a wrong widget is not undone."""
    widget = await hidden_select_widget(root, select_loc)
    if widget is None:
        _skip_record_tier("hidden_select_no_widget", element_id)
        return None, None
    widget_loc = root.locator(widget.locator)
    handle = await widget_loc.element_handle(timeout=2000) if record_out is not None else None

    async def not_proven(outcome: str):
        await _dispose(handle)
        if outcome not in REFUSAL_ERRORS:  # record_choice already pressed Escape on a refusal
            await _escape(active_page)
        logger.debug("   record tier: hidden select not proven (%s)", outcome)
        _skip_record_tier("hidden_select_not_proven", element_id)
        return None, None

    if shows(await select_text(select_loc), value):
        other = await other_option(select_loc, value)
        if not other:
            await _dispose(handle)
            _skip_record_tier("hidden_select_no_other", element_id)
            return None, None
        sw = await record_choice(
            active_page, root, widget_loc, other, iframe_context, opener_selector=widget.locator
        )
        now = await select_text(select_loc)
        if sw.outcome != "recorded" or not shows(now, other) or shows(now, value):
            return await not_proven(sw.outcome)
    res = await record_choice(
        active_page,
        root,
        widget_loc,
        value,
        iframe_context,
        opener_selector=widget.locator,
        read_listed=[widget.locator],
    )
    if res.outcome != "recorded" or not shows(await select_text(select_loc), value):
        return await not_proven(res.outcome)
    logger.info(f"   record_tier={res.outcome} element={element_id}")
    if record_out is not None:
        _put_record(record_out, res, value)
        # bs's framed-result rule (apply_frame_to_result): an ordinal frame hop makes the composite positional
        framed = add_frame(widget.locator, iframe_context)
        record_out.update(
            opener_handle=handle,  # apply_record_result disposes it
            widget={
                "locator": widget.locator,
                "element_info": widget.element_info,
                "stability": POSITIONAL
                if is_positional_locator(framed)
                else classify_locator(widget.locator),
            },
        )
    performed_actions.add(element_id)
    return (f"\n✅ AUTO-SELECT: Selected '{value}' (record tier, {res.outcome})", "auto_ok"), None


def _list_reason(why: str, secrets: dict[str, str]) -> str:
    """Why a list did not take the step; without its options when one of them shows an org secret."""
    return why if _without_secret(why, secrets) else "the list does not show what the step means"


def _not_performed(action: str, why: str) -> tuple[str, str]:
    """(note, status) of a step that was not performed; the memory line repeats the reason."""
    logger.info(f"   ⚠️ {action} not performed: {why} (signal: step-not-performed)")
    return f"\n⚠️ {action} NOT performed: {why}", "auto_failed"


# How long a clicked box may take to change (a switch that asks its server first).
_BOX_WAIT_S = 3.0


async def _set_box(
    loc, hidden_input, action: str, element_id: str, performed_actions: set, refused_actions
) -> tuple[str, str] | None:
    """Tick or untick the box ``loc`` leads to: read its state, click only when it differs, read it again.
    None for a toggle button, which the caller clicks. ``hidden_input``: see ``box_state``.

    One click, never a second. It is a normal click. A box under a part of its own widget is clicked
    there, as the test clicks it: such a library listens on its drawn part only (``under_own_part``).
    Any other box that cannot take a click (zero size, not displayed, under a cookie bar) is pressed in
    the page. No forced click on those: it lands on whatever covers the box. Playwright's own ``check()``
    is not used: it waits for a visible input, so it fails on most styled boxes.
    What no later call can change (a ticked radio to untick, a state that did not change) joins
    ``refused_actions``."""
    tick = action == "check"
    word = "ticked" if tick else "unticked"
    try:
        state = await box_state(loc, hidden_input)
    except Exception as e:
        return _not_performed(action, f"it could not be read ({type(e).__name__})")
    if state is None:
        return _not_performed(
            action, "it is no checkbox, radio button or switch, and no label of one"
        )
    if state["toggle"]:
        return None
    if state["ticked"] is tick:
        performed_actions.add(element_id)
        return f"\n✅ AUTO-ACTION COMPLETE: already {word}, not clicked", "auto_ok"
    if state["disabled"]:
        return _not_performed(action, "it is disabled")
    if state["radio"] and not tick:
        if refused_actions is not None:
            refused_actions.add(element_id)
        return _not_performed(
            action, "a ticked radio button cannot be unticked by a click, it was left alone"
        )
    try:
        try:
            # its state is read again below, so what the click opens is not waited for
            await _click_once(loc, no_wait_after=True, timeout=5000)
        except Exception:
            # none was sent; the page may have changed the box itself since
            if (await box_state(loc, hidden_input) or state)["ticked"] is not tick:
                if await under_own_part(loc):
                    await _click_once(loc, no_wait_after=True, force=True, timeout=2000)
                else:
                    await box_state(loc, hidden_input, press=True)
    except Exception as e:
        return _not_performed(action, f"it could not be clicked ({type(e).__name__})")
    end = time.monotonic() + _BOX_WAIT_S
    while True:
        try:
            now = await box_state(loc, hidden_input)
        except Exception:
            now = None
        if now is not None and now["ticked"] is tick:
            performed_actions.add(element_id)
            return f"\n✅ AUTO-ACTION COMPLETE: {word}, state read again", "auto_ok"
        if time.monotonic() > end:
            break
        await asyncio.sleep(0.1)
    if now is None:  # the page moved on with the click
        performed_actions.add(element_id)
        return (
            "\n✅ AUTO-ACTION COMPLETE: clicked, its state could not be read again",
            "auto_partial",
        )
    if refused_actions is not None:
        refused_actions.add(element_id)
    return _not_performed(
        action, f"it was clicked once and is still not {word}; do not click it again"
    )


# What an uploaded file holds during discovery: never a file of our disk, never the user's own.
_PLACEHOLDER = b"Placeholder file, sent while the test was written.\n"


async def _set_file(
    loc, path: str, element_id: str, performed_actions: set, refused_actions
) -> tuple[str, str]:
    """Give the file input a placeholder under the name in ``path``, a path of the user's machine: its
    folder is dropped and nothing is opened here. No click: that opens a file dialog.
    When the giving itself raises, the file may be in (a script that works on it for long): the element
    joins ``refused_actions``, so no later call gives it again. A flaw found before can be tried again.
    shortcut: a page that reads the content (an image preview, a CSV import) refuses the placeholder and
    shows its error; upgrade when a user's own file can be sent."""
    name = file_name(path)
    if not name:
        return _not_performed("upload", "the step names no file")
    kind = mimetypes.guess_type(name)[0] or "application/octet-stream"
    try:
        flaw = await file_flaw(loc)
    except Exception as e:
        flaw = f"the page did not take the file ({type(e).__name__})"
    if flaw:
        return _not_performed("upload", flaw)
    try:
        await loc.set_input_files(
            {"name": name, "mimeType": kind, "buffer": _PLACEHOLDER}, timeout=5000
        )
    except Exception as e:
        if refused_actions is not None:
            refused_actions.add(element_id)
        return _not_performed(
            "upload",
            f"giving the file raised {type(e).__name__}; the page may have taken it, do not repeat it",
        )
    performed_actions.add(element_id)
    return f"\n✅ AUTO-ACTION COMPLETE: gave the page a placeholder named '{name}'", "auto_ok"


# How many levels above ``el`` its nearest block stands that the page shows; 0: none, short of the page itself.
_SHOWN_ABOVE_JS = """
(el) => {
    let up = 1;
    for (let e = el.parentElement; e && !e.matches('body, main, [role=main]'); e = e.parentElement, up++) {
        const box = e.getBoundingClientRect();
        if (e.checkVisibility({ visibilityProperty: true }) && box.width > 4 && box.height > 4) return up;
    }
    return 0;
}
"""


async def _click_under_the_pointer(page, loc) -> str:
    """Click what the page shows only while the pointer is over its row (a delete cross). The way from it to the block
    the pointer has to be over first, or "": nothing was clicked then, and the pointer is away again."""
    try:
        if await loc.is_visible():
            return ""
        up = await loc.evaluate(_SHOWN_ABOVE_JS, timeout=1000)
        if not up:
            return ""
        block = f"xpath=ancestor::*[{up}]"
        try:
            await loc.locator(block).hover(timeout=2000)
            await loc.wait_for(state="visible", timeout=1000)
            await _click_once(loc, timeout=2000)
            return block
        except Exception:
            await page.mouse.move(0, 0)  # what else it opened closes, as if it had not been there
    except Exception as e:
        logger.debug(f"   no hover before the click ({type(e).__name__})")
    return ""


async def _do_interaction_playwright(
    active_page,
    locator_str: str,
    action: str,
    value: str,
    element_id: str,
    performed_actions: set,
    dropdown_framework: str = "",
    select_id: str | None = None,
    datepicker_framework: str = "",
    iframe_context: str | None = None,
    secret: str | None = None,
    pre_clicked: list | None = None,
    fill_raised: bool = False,
    refused_actions: set | None = None,
    hidden_input: str | None = None,
    record_out: dict | None = None,
):
    """Playwright fallback with layered retry chains.

    record_out gets ``hover_first``, the address of the block the pointer had to be over before the click.

    refused_actions is for a check / uncheck / upload step (``_set_box``, ``_set_file``), hidden_input
    for a check / uncheck step.

    secret is the NAME when value is an org secret: every note and log line shows
    ``<NAME>`` where it would show the value or the field's read-back, and an exception
    by its type only.

    pre_clicked is set when the record tier already clicked the opener: the option lists that
    showed before that click. The click-to-open tier then skips its own click and uses them.

    fill_raised is True when ``fill()`` raised for this field just before: it is not tried again.

    Each action type runs through multiple strategies in order, stopping at first success.
    All strategies exhausted → auto_failed. performed_actions.add() only on confirmed success.

    iframe_context is the frame the step is in, as the action detected it. A locator
    found there arrives as ``<frame> >>> <locator>`` — Browser Library's frame piercing,
    which Playwright reads as "a child of the iframe element". Every strategy therefore
    works from ``root``: the page, or Playwright's own frame locator — the mechanism the
    validator uses and the one Browser Library turns ``>>>`` into, so the step is
    performed on the element the generated test will act on. A frame that cannot be
    entered fails the strategies; nothing is ever tried at page level, where the inner
    locator can name a different element."""
    shown = _shown(value, secret)
    try:
        root, loc = _step_locator(active_page, locator_str, iframe_context)
        if action in ("input", "type"):
            if not value:
                return "", "not_applicable"

            # Tier 0 (flatpickr): the widget's own API is the only
            # deterministic path — the input is readonly, so fill() below
            # would wait its full timeout. setDate parses
            # the value with the instance's own date format (lenient with
            # date-only values — verified live on ASTPP 2026-07-08).
            if datepicker_framework == "flatpickr":
                try:
                    diag = await loc.evaluate(
                        """(el, v) => {
                            try {
                                const fp = el._flatpickr;
                                if (!fp) return 'no_fp';
                                fp.setDate(v, true);
                                if (!fp.selectedDates || fp.selectedDates.length === 0) return 'no_date';
                                return 'ok';
                            } catch(e) {
                                return 'error:' + e.message;
                            }
                        }""",
                        value,
                    )
                    if diag == "ok":
                        performed_actions.add(element_id)
                        return (
                            f"\n✅ AUTO-ACTION COMPLETE: Set date '{shown}' (flatpickr setDate JS)",
                            "auto_ok",
                        )
                    logger.info(
                        f"   ⚠️ flatpickr.tier0_js_failed: reason={diag} locator={locator_str!r} value={shown!r}"
                    )
                except Exception as e:
                    logger.warning(
                        f"   ⚠️ flatpickr.tier0_exception: locator={locator_str!r} "
                        f"error={_error_text(e, secret)}"
                    )
                # Fall through to the generic input tiers — fail-open,
                # same contract as the Tom Select JS tiers.

            # Tier 1: fill() — fires an input event
            if not fill_raised:
                filled = await _fill_field(
                    active_page,
                    locator_str,
                    iframe_context,
                    value,
                    element_id,
                    performed_actions,
                    secret,
                )
                if filled is not None:
                    return filled

            # Tier 3: JS value assignment + dispatch events — last resort
            try:
                was = await _read_field(active_page, locator_str, iframe_context)
                await loc.evaluate(
                    "(el, v) => { el.value = v; el.dispatchEvent(new Event('input', {bubbles: true})); el.dispatchEvent(new Event('change', {bubbles: true})); }",
                    value,
                )
                now = await _read_field(active_page, locator_str, iframe_context)
                if why := not_taken(was, now, value):
                    return _not_performed(action, why)
                performed_actions.add(element_id)
                return (
                    f"\n✅ AUTO-ACTION COMPLETE: Typed '{shown}' (JS, unverified)",
                    "auto_partial",
                )
            except Exception as e:
                return (
                    f"\n⚠️ AUTO-ACTION FAILED (input): all strategies exhausted — "
                    f"{_error_text(e, secret)}",
                    "auto_failed",
                )

        elif action in ("click", "submit"):
            # A next tier runs only when no click was sent: a second one can order twice.
            # Tier 1: standard click
            try:
                await _click_once(loc, timeout=5000)
                performed_actions.add(element_id)
                return "\n✅ AUTO-ACTION COMPLETE: Clicked", "auto_ok"
            except Exception:
                pass

            # Tier 1b: shown only while the pointer is over its row
            if block := await _click_under_the_pointer(active_page, loc):
                performed_actions.add(element_id)
                if record_out is not None:
                    record_out["hover_first"] = f"{locator_str} >> {block}"
                logger.info(
                    f"   🖱️ {element_id}: shown only under the pointer, which went over its "
                    f"{block!r} first (signal: hover-first)"
                )
                return "\n✅ AUTO-ACTION COMPLETE: Clicked (pointer over its row first)", "auto_ok"

            # Tier 2: force click — bypasses actionability. Not on an element under something that is no part
            # of it: the click lands there (on an option of an open list). Tier 3 presses it in the page.
            try:
                if not await loc.evaluate(_COVERED_JS, timeout=1000) or await under_own_part(loc):
                    await _click_once(loc, force=True, timeout=5000)
                    performed_actions.add(element_id)
                    return "\n✅ AUTO-ACTION COMPLETE: Clicked (force)", "auto_ok"
            except Exception:
                pass

            # Tier 3: JS click — bypasses all Playwright checks and overlays
            try:
                await loc.evaluate("el => el.click()")
                performed_actions.add(element_id)
                logger.info(
                    f"   ⚠️ {element_id}: only a script could click it, the test's own click may fail "
                    f"(signal: click-by-script)"
                )
                return "\n✅ AUTO-ACTION COMPLETE: Clicked (JS)", "auto_ok"
            except Exception as e:
                return (
                    f"\n⚠️ AUTO-ACTION FAILED (click): all strategies exhausted — {e}",
                    "auto_failed",
                )

        elif action == "select":
            if not value:
                return "", "not_applicable"

            # Tom Select: JavaScript is the only reliable path.
            # The underlying <select> is hidden (display:none) so native select_option() always
            # fails. Run JS strategies before click-to-open — no wasted timeout attempts on
            # native options that are structurally guaranteed to fail.
            if dropdown_framework == "tom-select":
                # Tier 0 (preferred): direct getElementById when select_id is known.
                # Bypasses all DOM traversal — most reliable path, zero UI interaction needed.
                # Evaluated on root's own document element, so `document` is the
                # frame's document for an element inside an iframe.
                if select_id:
                    try:
                        diag = await root.locator(":root").evaluate(
                            """(_root, args) => {
                                try {
                                    const select = document.getElementById(args.selectId);
                                    if (!select) return 'no_select';
                                    const ts = select.tomselect || select._tomSelect;
                                    if (!ts) return 'no_ts';
                                    const v = args.value;
                                    const opt = Array.from(select.options).find(
                                        o => o.text.trim() === v
                                          || o.value === v
                                          || o.text.trim().toLowerCase() === v.toLowerCase()
                                    );
                                    if (!opt) return 'no_opt';
                                    ts.setValue(opt.value, false);
                                    select.dispatchEvent(new Event('change', {bubbles: true}));
                                    return 'ok';
                                } catch(e) {
                                    return 'error:' + e.message;
                                }
                            }""",
                            {"selectId": select_id, "value": value},
                        )
                        if diag == "ok":
                            performed_actions.add(element_id)
                            return (
                                f"\n✅ AUTO-SELECT: Selected '{shown}' (Tom Select JS via select_id)",
                                "auto_ok",
                            )
                        else:
                            logger.info(
                                f"   ⚠️ tom_select.tier0_js_failed: reason={diag} select_id={select_id!r} value={shown!r}"
                            )
                    except Exception as e:
                        logger.warning(
                            f"   ⚠️ tom_select.tier0_exception: select_id={select_id!r} error={_error_text(e, secret)}"
                        )

                # Tier 0b: locator-based traversal when select_id is unavailable.
                # Standard Tom Select DOM has <select> as the *previous sibling* of .ts-wrapper,
                # not a child. The old wrapper.querySelector('select') returned null for this
                # structure — fixed here by checking previousElementSibling first.
                try:
                    diag = await loc.evaluate(
                        """(el, targetText) => {
                            try {
                                const wrapper = el.closest('.ts-wrapper') || el.parentElement;
                                if (!wrapper) return 'no_wrapper';
                                let select = null;
                                if (wrapper.previousElementSibling && wrapper.previousElementSibling.tagName === 'SELECT')
                                    select = wrapper.previousElementSibling;
                                if (!select && wrapper.parentElement)
                                    select = wrapper.parentElement.querySelector('select');
                                if (!select) return 'no_select';
                                const ts = select.tomselect || select._tomSelect;
                                if (!ts) return 'no_ts';
                                const opt = Array.from(select.options).find(
                                    o => o.text.trim() === targetText
                                      || o.value === targetText
                                      || o.text.trim().toLowerCase() === targetText.toLowerCase()
                                );
                                if (!opt) return 'no_opt';
                                ts.setValue(opt.value, false);
                                select.dispatchEvent(new Event('change', {bubbles: true}));
                                return 'ok';
                            } catch(e) {
                                return 'error:' + e.message;
                            }
                        }""",
                        value,
                    )
                    if diag == "ok":
                        performed_actions.add(element_id)
                        return (
                            f"\n✅ AUTO-SELECT: Selected '{shown}' (Tom Select JS via locator)",
                            "auto_ok",
                        )
                    else:
                        logger.info(
                            f"   ⚠️ tom_select.tier0b_js_failed: reason={diag} locator={locator_str!r} value={shown!r}"
                        )
                except Exception as e:
                    logger.warning(
                        f"   ⚠️ tom_select.tier0b_exception: locator={locator_str!r} error={_error_text(e, secret)}"
                    )

                # Fall through to click-to-open as last resort for Tom Select.

            else:
                # Non-Tom-Select: try native select_option first.

                # Tier 1a: native <select> by visible label text
                try:
                    await loc.select_option(label=value, timeout=2000)
                    performed_actions.add(element_id)
                    return f"\n✅ AUTO-SELECT: Selected '{shown}' (native label)", "auto_ok"
                except Exception:
                    pass

                # Tier 1b: native <select> by HTML value attribute
                try:
                    await loc.select_option(value=value, timeout=2000)
                    performed_actions.add(element_id)
                    return f"\n✅ AUTO-SELECT: Selected '{shown}' (native value attr)", "auto_ok"
                except Exception:
                    pass

                # Tier 1c: the ONE option whose label holds the plan's words
                try:
                    at = await loc.evaluate(
                        "(el, value) => !el.matches('select') ? []"
                        f" : ({_HOLDING_JS})(el, value).map((o) => o.index)",
                        "" if secret else value,
                        timeout=2000,
                    )
                    if len(at) == 1:
                        await loc.select_option(index=at[0], timeout=2000)
                        performed_actions.add(element_id)
                        return f"\n✅ AUTO-SELECT: Selected '{shown}' (part of a label)", "auto_ok"
                except Exception:
                    pass

            # Tier 2: click-to-open — last resort for Tom Select, primary UI path for all others
            # (Select2, ARIA listbox, Bootstrap select, any custom dropdown).
            parent = loc.locator("..")
            dropdown_opened = False
            try:
                # The lists that show before the click: a list already showing is never taken for ours.
                # pre_clicked: the record tier's click opened it, and it looked before that click.
                before = pre_clicked
                if before is None:
                    before = await root.locator(_VISIBLE_CONTAINERS).element_handles()
                    await _click_once(loc, timeout=3000)
                dropdown_opened = True

                # THIS dropdown's list, not the first one in the page (#40): one beside the control when its
                # parent holds any, else anywhere (a portal).
                near = await parent.locator(", ".join(OPTION_SELECTORS)).count()
                option, how = await _option_in_opened(parent if near else root, before, value)
                if option is not None:
                    await _click_once(option, timeout=3000)
                    dropdown_opened = False
                    performed_actions.add(element_id)
                    return f"\n✅ AUTO-SELECT: Selected '{shown}' (click-to-open, {how})", "auto_ok"
                logger.info(
                    f"   the opened list holds the option {how} times, not once: nothing is picked "
                    f"(signal: opened-list-not-once)"
                )

            except Exception:
                pass
            finally:
                # Always close dropdown on exit — an open dropdown overlays the page and
                # blocks all subsequent element interactions.
                if dropdown_opened:
                    try:
                        await active_page.keyboard.press("Escape")
                        await active_page.wait_for_timeout(100)
                    except Exception:
                        pass

            return f"\n⚠️ AUTO-SELECT FAILED: all strategies exhausted for '{shown}'", "auto_failed"

        elif action in BOX_ACTIONS:
            box = (
                _step_locator(active_page, hidden_input, iframe_context)[1]
                if hidden_input
                else None
            )
            done = await _set_box(loc, box, action, element_id, performed_actions, refused_actions)
            if done is not None:
                return done
            # A toggle button (aria-pressed) stays a click.
            return await _do_interaction_playwright(
                active_page,
                locator_str,
                "click",
                "",
                element_id,
                performed_actions,
                iframe_context=iframe_context,
            )

        elif action == "upload":
            return await _set_file(loc, value, element_id, performed_actions, refused_actions)

        elif action == "hover":
            # The pointer stays, so what opened is open for the next element. Never forced: on a
            # covered element it would rest on the cover.
            try:
                await loc.hover(timeout=5000)
            except Exception as e:
                return _not_performed(
                    action, f"the pointer could not rest on it ({type(e).__name__})"
                )
            performed_actions.add(element_id)
            return "\n✅ AUTO-ACTION COMPLETE: the pointer rests on it", "auto_ok"

    except Exception as e:
        return f"\n⚠️ AUTO-ACTION FAILED ({action}): {_error_text(e, secret)}", "auto_failed"


def _memory_line(
    element_id: str,
    locator: str,
    interaction_status: str,
    action: str,
    already_performed: bool,
    why_not: str = "",
) -> str:
    """Build the long_term_memory sticky note for one element.

    browser-use 0.13.7 (agent/message_manager/service.py:332-336) is an if/elif:
    when long_term_memory is set, extracted_content is DISCARDED. So this line is
    the ONLY thing the model still sees about the call — and a locator-only note
    says nothing about whether the interaction happened. For an element whose
    action is invisible on screen (a password field shows dots) the agent then has
    no evidence in either channel and re-queries, median 19 times, until
    dynamic_max_steps kills the run.

    Status-accurate by construction: performed_actions is added to only on
    confirmed success (:419, :494), so auto_failed can never read as performed —
    the agent must keep seeing that failure to attempt the native recovery.

    This is a FACT about what already happened, not forward-looking guidance, so
    it does not reopen what the April cf99834 minimal-memory rule guards against.

    why_not: the reason a step was not performed (``_not_performed``), "" for the older actions.
    """
    if interaction_status == "auto_ok":
        return f"{element_id} ✅ {action} performed · validated = {locator}"
    if interaction_status == "auto_failed":
        return f"{element_id} ⚠️ {action} NOT performed{why_not} · validated = {locator}"
    # not_applicable is overloaded — "this action performs nothing" (get_text) and
    # "already done". performed_actions tells them apart; _completed_elements does
    # NOT, because it also holds elements whose interaction failed.
    if already_performed:
        return f"{element_id} ✅ already performed · validated = {locator}"
    return f"{element_id} validated = {locator}"


async def _do_interaction(
    browser_session,
    active_page,
    locator_str: str,
    element_id: str,
    element_index: int | None,
    element_specs: dict,
    performed_actions: set,
    dropdown_framework: str = "",
    select_id: str | None = None,
    datepicker_framework: str = "",
    iframe_context: str | None = None,
    secrets: dict[str, str] | None = None,
    record_out: dict | None = None,
    refused_actions: set | None = None,
    hidden_input: str | None = None,
):
    """Orchestrate the interaction for one element — record tier, fill, event path, Playwright fallback.

    Returns (note, status, action, value). action and value are returned alongside note/status
    so the caller never needs to re-read element_specs independently (single source of truth).
    value is the step's value as sent — ``{{NAME}}`` for an org secret, never the secret.

    A select step on a non-native element (or the widget of a hidden native select) runs the record
    tier first (before browser-use's select event, which would pick some custom widgets by JS and
    skip it); ``record_out``, when given, holds the call site's ``read_listed`` and is filled with its
    ``outcome``, ``option_locator``, ``option_typed``, ``shown_before``, ``field_name``,
    ``own_counts``, ``option_texts``, ``picked_text``, ``before_listed`` and ``value`` (and
    ``widget`` for a hidden select). A step it does not end goes on below, sharing its opener click.
    A typing step is ``fill()`` first, as the generated test types; browser-use's typing event (its
    made-up blur closes a suggestion list the test still has open) only when ``fill()`` raised.
    A step the tier refused (option absent or disabled) joins ``refused_actions`` and stays final:
    a later call clicks nothing, so a retry never reaches the event path and picks at discovery."""
    if element_id in performed_actions or element_id in (refused_actions or ()):
        return "", "not_applicable", "", ""
    spec = element_specs.get(element_id, {})
    action = spec.get("action", "get_text")
    value = spec.get("value", "")
    if action not in _PERFORMED_ACTIONS:
        return "", "not_applicable", action, value

    # Tom Select: the ts-control is an <input>, so the agent labels it "input"/"type".
    # Typing into it filters the dropdown but never commits a selection.
    # Remap to "select" so the JS setValue() path runs instead of TypeTextEvent.
    if dropdown_framework == "tom-select" and action in ("input", "type"):
        action = "select"

    # Strip Robot Framework "label    X" / "value    X" strategy prefix so the
    # bare option text reaches JS comparisons and get_by_text() calls.
    # A typing step's value has none: "text editor" is an option there.
    if spec.get("action") == "select" and not spec.get("typed"):
        raw_value = value
        value = _strip_rf_select_prefix(value)
        if value != raw_value:
            prefix = raw_value.split(None, 1)[0]
            logger.info(
                f"   🔧 RF prefix stripped for {element_id}: '{raw_value}' → '{value}' (prefix='{prefix}')"
            )
        else:
            parts = raw_value.split(None, 1)
            if len(parts) == 2:
                logger.info(
                    f"   ℹ️  select value for {element_id}: '{value}' (first token '{parts[0]}' not an RF prefix — kept as-is)"
                )
            else:
                logger.debug(
                    f"   ℹ️  select value for {element_id}: '{value}' (single token — no prefix possible)"
                )

    # NLRF #131: a value that is exactly {{NAME}} becomes the org secret here, for the typing
    # call only. `sent` (the name) is what every note, log line and the return carry.
    sent = value
    secrets = secrets or {}
    secret = secret_name(value, secrets) if action in ("input", "type", "select") else None
    if secret:
        value = secrets[secret]
        await _mark_secret_field(active_page, locator_str, iframe_context)

    # A secret never enters the record tier (its option locator would hold the secret); nor does an
    # empty value (today's not_applicable runs) or a Tom Select (its JS tiers keep the step: an option
    # missing from the native select may be loaded remotely). The tier compares the value trimmed and
    # with its spaces collapsed, as Playwright's text engines do.
    pre_clicked = None
    tier_value = " ".join(value.split()) if action == "select" else ""
    if (
        action == "select"
        and not secret
        and tier_value.translate(_INVISIBLE).strip()
        and dropdown_framework != "tom-select"
    ):
        done, pre_clicked = await _record_tier_step(
            active_page,
            locator_str,
            iframe_context,
            tier_value,
            element_id,
            performed_actions,
            record_out,
        )
        if done:
            if done[1] == "auto_ok":
                await _wait_for_page_stability(active_page)
            elif refused_actions is not None:
                refused_actions.add(element_id)
            return done[0], done[1], action, sent
    elif action == "select":
        _skip_record_tier(
            "secret"
            if secret
            else "tom_select"
            if dropdown_framework == "tom-select"
            else "no_value",
            element_id,
        )

    if action in ("click", "submit"):
        state = await _read_field(active_page, locator_str, iframe_context)
        if why := not_chosen(state, spec.get("description", "")):
            return *_not_performed(action, _list_reason(why, secrets)), action, sent

    # flatpickr keeps its own path: its field is read-only, so fill() would only wait.
    fill_raised = False
    was = None
    if action in ("input", "type") and value and datepicker_framework != "flatpickr":
        filled = await _fill_field(
            active_page, locator_str, iframe_context, value, element_id, performed_actions, secret
        )
        if (
            filled is None and not secret
        ):  # a secret's field has its own check (``_event_result_stands``)
            was = await _read_field(active_page, locator_str, iframe_context)
            if was and was["type"] == "date" and (iso := iso_date(value)):
                filled = await _fill_field(
                    active_page,
                    locator_str,
                    iframe_context,
                    iso,
                    element_id,
                    performed_actions,
                    secret,
                )
                if filled is not None and record_out is not None and not secret:
                    record_out["typed_value"] = iso
        if filled is not None:
            if _next_step_types(element_specs, element_id):
                await _leave_field(active_page, locator_str, iframe_context)
            return (*filled, action, sent)
        fill_raised = True
        if was and was["presses"]:  # a wrong pick: every other way of typing would click it
            return (
                *_not_performed(action, "it is a button or a link, it takes no text"),
                action,
                sent,
            )
        # a <select> or a self-made dropdown: choose it there
        if was and not was["typable"] and not secret:
            picked: dict = {"read_listed": (record_out or {}).get("read_listed")}
            note, status, _, _ = await _do_interaction(
                browser_session,
                active_page,
                locator_str,
                element_id,
                element_index,
                {**element_specs, element_id: {**spec, "action": "select", "typed": True}},
                performed_actions,
                iframe_context=iframe_context,
                record_out=picked,
            )
            if element_id in performed_actions:
                logger.info(
                    f"   {element_id}: it takes no text, chosen instead (signal: typed-as-choice)"
                )
                if record_out is not None:
                    label = was["list"] and await _picked_label(
                        active_page, locator_str, iframe_context, value
                    )
                    # a no-break space of the label stays: the test picks by the exact label
                    flat = re.sub(r"[ \t\n\r\f]+", " ", label or "").strip(" ")
                    record_out.update(picked)
                    if not flat or _without_secret(flat, secrets):  # a label may show a secret
                        record_out["chosen"] = flat or " ".join(value.split())
                return note, status, "select", sent
            if was["list"]:  # keys typed into it would choose another option
                why = f"it is a list and does not offer '{value}', it offers: {offers(was)}"
                return *_not_performed("select", _list_reason(why, secrets)), "select", sent

    # check/uncheck skip the event path entirely — browser-use has no state-aware check event.
    # Tom Select skips it too: SelectDropdownOptionEvent targets native <select> elements;
    # the indexed node is the ts-control <input>, so the event always returns (None, None).
    # Calling get_element_by_index() (a real CDP round-trip) only to get (None, None) from
    # _dispatch_browser_use_event is wasteful. _set_box reads the state itself; go there
    # directly without any event-path overhead.
    # flatpickr skips it for the same reason: TypeTextEvent "succeeds" against the
    # readonly input without changing widget state — only the Playwright path's
    # setDate JS tier actually sets the date.
    # A secret select skips it too: browser-use's select event logs the option text and has
    # no sensitive switch. An upload skips it: browser-use's event opens a path of our disk. A hover
    # has no event.
    if (
        action not in BOX_ACTIONS | {"upload", "hover"}
        and dropdown_framework != "tom-select"
        and datepicker_framework != "flatpickr"
        and not (secret and action == "select")
    ):
        if element_index is not None and browser_session is not None:
            try:
                node = await asyncio.wait_for(
                    browser_use_link.element_behind(browser_session, element_index),
                    timeout=10,
                )
                if node is not None:
                    fill_raised = False  # the event's click may open the field for a second fill()
                    note, status = await _dispatch_browser_use_event(
                        browser_session,
                        node,
                        action,
                        value,
                        element_id,
                        performed_actions,
                        secret=secret,
                    )
                    # None = fall-through signal; Playwright handles it
                    if note is not None and await _event_result_stands(
                        active_page,
                        locator_str,
                        iframe_context,
                        element_id,
                        performed_actions,
                        status,
                        value,
                        secret,
                        was,
                    ):
                        if was and was["type"] in TAKES and record_out is not None:
                            now = await _read_field(active_page, locator_str, iframe_context)
                            if now and now["shown"] and now["shown"] != value:
                                record_out["typed_value"] = now["shown"]
                        if action in ("click", "submit", "select") and status == "auto_ok":
                            await _wait_for_page_stability(active_page)
                        return note, status, action, sent
            except Exception as e:
                logger.warning(
                    f"   AUTO-ACTION event path failed for {element_id}: {_error_text(e, secret)}"
                )

    # Fallback: Playwright layered retry chain (always used for check/uncheck; fallback for others)
    note, status = await _do_interaction_playwright(
        active_page,
        locator_str,
        action,
        value,
        element_id,
        performed_actions,
        dropdown_framework=dropdown_framework,
        select_id=select_id,
        datepicker_framework=datepicker_framework,
        iframe_context=iframe_context,
        secret=secret,
        pre_clicked=pre_clicked,
        fill_raised=fill_raised,
        refused_actions=refused_actions,
        hidden_input=hidden_input,
        record_out=record_out,
    )
    if action not in ("input", "type") and status in ("auto_ok", "auto_partial"):
        await _wait_for_page_stability(active_page)
    return note, status, action, sent


def register_custom_actions(
    agent, page=None, elements=None, secrets=None, user_query: str = "", verifier_llm=None
) -> bool:
    """
    Register custom actions with browser-use agent.

    This function registers the find_unique_locator custom action that allows
    the agent to call deterministic Python code for locator finding and validation.

    Args:
        agent: Browser-use Agent instance
        page: Unused — kept for API compatibility. The Playwright page is obtained
              lazily via CDP inside the handler (_ensure_playwright). Do not rely on
              this parameter.
        elements: Optional list of element specs [{"id": "elem_1", "action": "get_text", ...}].
                  When provided, completion is tracked via a closure dict. Once every expected
                  element ID is found or given up (three failed calls), is_done=True is returned so the
                  browser-use agent loop terminates automatically — no LLM call to done() needed.
        secrets: Optional NAME -> value (NLRF #131). A step whose value is exactly {{NAME}}
                 is typed with the value by _do_interaction; the step specs keep the name.
                 The map lives only in this closure — never in the Agent or its task text.
        user_query: The user's plain-words request (bs #62). The element verifier judges each
                    pick against it and the step's description and action — never the value.
        verifier_llm: The chat model the element verifier asks "is this the element the step
                      means?" (bs #62). None = no verifier: no call, no log line, today's path.

    Returns:
        bool: True if registration succeeded, False otherwise

    Phase: Custom Action Implementation
    Requirements: 3.1, 8.1, 9.1
    """
    try:
        logger.info("🔧 Registering custom actions with browser-use agent...")

        # Import required classes for custom action registration
        from typing import Literal

        from browser_use.agent.views import ActionResult
        from browser_use.tools.service import Tools
        from pydantic import BaseModel, Field, field_validator

        # Import the action implementation
        from browser_service.agent import element_verifier
        from browser_service.agent.actions import _ships_a_group, find_unique_locator_action

        # ========================================
        # COMPLETION TRACKING (closure variables)
        # ========================================
        # Build a map of expected element IDs → action types from the elements list.
        # The inner action handler updates _completed_elements on each success and sets
        # is_done=True once every expected element ID has been processed, terminating
        # the browser-use agent loop without relying on the LLM to call done().
        _secrets: dict = dict(secrets or {})
        _element_specs: dict = {}
        if elements:
            for _i, _elem in enumerate(elements):
                _eid = _elem.get("id", f"elem_unknown_{_i}")
                _element_specs[_eid] = {
                    "action": step_action(_elem),
                    "value": _elem.get("value", "") or "",
                    # #62: NLRF's own words for the step, logged beside the agent's pick.
                    "description": _elem.get("description", "") or "",
                    # NLRF #162: every step of this element is a wait / hover / upload / count.
                    # An upload reads nothing, also one that names no file (step_action).
                    "locate_only": _elem.get("locate_only") is True
                    or _elem.get("action") == "upload",
                    # NLRF's word: does the step mean several elements? None = an older NLRF.
                    "group": _elem["group"] if isinstance(_elem.get("group"), bool) else None,
                    # The answer the test gives to a page's dialog; None = the plan says nothing.
                    "dialog": dialog_rule(_elem),
                    # What the test does right after this action. The agent does it, never bs.
                    "then": then_steps(_elem, elements),
                    # NLRF's word: the plan's Enter after this typing is one the request never asked for.
                    "enter_unasked": enter_is_ours(_elem, elements),
                    # How many elements the test counts there; None = it counts none, or an older NLRF.
                    "expects_count": _elem["expects_count"]
                    if type(_elem.get("expects_count")) is int
                    and _elem["expects_count"] > 0
                    and step_action(_elem) in READ_ACTIONS
                    else None,
                    # The test is to check a message whose words the request does not say.
                    "wants_text": _elem.get("wants_text") is True
                    and step_action(_elem) in READ_ACTIONS,
                    # The text the test wants this element to show; "" = none, or an older NLRF.
                    "shows": _elem["shows"].strip()
                    if isinstance(_elem.get("shows"), str) and step_action(_elem) in READ_ACTIONS
                    else "",
                }
        _expected_element_ids: set = set(_element_specs.keys())
        _total_expected: int = len(_expected_element_ids)
        _completed_elements: dict = {}  # element_id → best_locator (mutated by inner function)
        # #31: element_id → how many times its read address came back
        # unconfirmed. The first gets one retry with the reason; after that
        # the element is reported not found (owner: "Retry once, then not found").
        _read_address_attempts: dict = {}
        # Point-then-prove D3: element_id → refusals of a locator that missed the pointed
        # element; the first gets one retry with a screenshot, the second is NOT FOUND.
        _identity_attempts: dict = {}
        # element_id → the picks refused because their row holds the box the step means; the first gets
        # its own retry, and the same pick again ships.
        _row_box_picks: dict = {}
        # bs #72: element_id → refusals for naming no element; the second is NOT FOUND.
        _no_evidence_attempts: dict = {}
        # element_id → [the agent's calls that shipped nothing since it was last found, refusals
        # included; the calls we lost ourselves (_LOST_CALLS)]. The third of either closes the element.
        _failed_calls: dict = {}
        # element_id → the line that answers every later call on a closed element, without a search.
        _given_up: dict = {}

        def _all_done() -> bool:
            """Every requested element is found or given up (never True without a request), and no step waits for
            one that is being repaired."""
            done = set(_completed_elements) | set(_given_up)
            return _total_expected > 0 and done >= _expected_element_ids and not _holding.rest()

        def _told_not_found(element_id: str) -> bool:
            """Was the agent told that this element is recorded as NOT FOUND?"""
            rules_of_two = (
                _read_address_attempts,
                _identity_attempts,
                _no_evidence_attempts,
                _verifier_rejections,
            )
            return (
                any(rule.get(element_id, 0) > 1 for rule in rules_of_two)
                or len(_row_box_picks.get(element_id, ())) > 1
            )

        def _next_open() -> str:
            """The first element of the plan that is neither found nor given up, "" when none is. One
            already reported NOT FOUND comes after the others: its reply said to go on."""
            left = [
                e for e in _element_specs if e not in _completed_elements and e not in _given_up
            ]
            if not left:
                return ""
            told = {e: _told_not_found(e) for e in left}
            first = min(left, key=lambda e: told[e])
            return f"{first}, one last try" if told[first] else first

        def _todo(element_id: str) -> list:
            """What the test does right after this element's action (``then``), up to the first step back to an
            element that is not found: what follows would act on something the plan does not mean."""
            steps: list = []
            spec = _element_specs.get(element_id, {})
            if _holding.holding and spec.get("action") in READ_ACTIONS:
                return steps  # the step before it was not pressed, so nothing follows it
            for step in spec.get("then") or []:
                if (goes_back_to(step) or "it") not in ("it", *_completed_elements):
                    break
                steps.append(step)
            return steps

        def _progress(element_id: str, again: bool = False) -> str:
            """The end of a found element's memory line: done, what is closed, which one is next (a
            model that saw only the locator asked for a finished element 33 times). "" while its
            action is not performed, so that step is never called done, and when nothing is open.
            A locate-only step may be a hover or an upload an older NLRF sends as a read, which nobody
            performed, or a wait or a count, complete once found: its words, the prompt's own, are true
            for all of them. A hover or an upload sent as such is performed here, flag or no flag.
            A step with something left to do (``then``) is not DONE: that comes before the next
            element. ``again``: it was found before, so the agent may have done it already. A step of the
            element found last may go back to this one: then those steps are the ones still to do."""
            spec = _element_specs.get(element_id, {})
            following, rest = _next_open(), _holding.rest()
            if not following and not rest:
                return ""
            acts = spec.get("action") in _PERFORMED_ACTIONS
            undone = acts and element_id not in _performed_actions
            steps = _todo(next(reversed(_completed_elements), "")) if again else []
            if element_id not in map(goes_back_to, steps):
                steps = _todo(element_id)
            todo = ""
            if steps:
                when = "if you did not do it yet" if again else "still to do"
                tools = (
                    "input, click, send_keys or go_back, with the [number] that element shows now"
                    if any(map(goes_back_to, steps))
                    else "send_keys, click or go_back"
                )
                todo = (
                    f"{'once it is done' if undone else when}, by you ({tools}, "
                    f"not find_unique_locator): {', then '.join(steps)}"
                )
            if undone and element_id not in _refused_actions:
                return f" · {todo or rest}" if todo or rest else ""
            located = spec.get("locate_only") and not acts
            closed = ", ".join(e for e in _given_up if e not in _completed_elements)
            parts = [
                "locator stored, no action performed" if located else "",
                todo or ("" if located or undone else "DONE"),
                f"closed: {closed}" if closed else "",
                rest or f"next: {following}",
            ]
            return "".join(f" · {part}" for part in parts if part)

        def _closed_reply(element_id: str, metadata=None):
            """The one answer of a closed element. No error: browser-use ends a run after 5 error
            results in a row, and the elements after this one would never be tried."""
            following = _next_open()
            return ActionResult(
                extracted_content=_given_up[element_id]
                + (f" Next: {following}." if following else ""),
                is_done=_all_done(),
                metadata=metadata,
            )

        def _failed_call(element_id: str, metadata: dict, wrong_pick: bool = False):
            """Count a call that shipped nothing; the reply that closes the element, or None before the
            third. ``wrong_pick``: what it found was refused as another element."""
            counts = _failed_calls.setdefault(element_id, [0, 0])
            ours = metadata.get("error_type") in _LOST_CALLS
            counts[ours] += 1
            if counts[ours] < 3:
                return None
            logger.info(
                f"⛔ GIVEN UP: {element_id} after {sum(counts)} failed calls (signal: given-up)"
            )
            stands = (
                "; its earlier validated locator stands"
                if element_id in _completed_elements
                else ""
            )
            acts = _element_specs.get(element_id, {}).get("action") in _PERFORMED_ACTIONS
            _given_up[element_id] = (
                f"'{element_id}' was not found after {sum(counts)} tries{stands}. Do not try it "
                f"again: continue with the remaining elements."
            ) + (" Do not perform this step's action yourself." if wrong_pick and acts else "")
            return _closed_reply(element_id, metadata)

        # bs #62: element_id → picks the verifier judged a different element; the second is NOT FOUND.
        _verifier_rejections: dict = {}
        # bs #114: (element_id, tab) → the locators the verifier answered "mismatch" for. Another tab shows
        # another element under the same locator.
        _verifier_mismatches: dict = {}
        # element_id → what was answered about its accepted group's number ({} = the expected one), kept from
        # the first group on that held another number than the test expects.
        _page_counts: dict = {}
        # element_id → {``_part_seen`` of a list's part: "part" or "items", the verifier's answer}.
        _list_answers: dict = {}
        # element_id → the text a failed call of a read named. The next call that finds an element without any text
        # is told so, once.
        _said_texts: dict = {}
        # element_id → the boxes a refusal named as the way out for a step that reads a whole list.
        _named_boxes: dict = {}
        # The click performed last, while a read that expects a text is still open: its tab, frame and locator, and what
        # its document showed before it.
        _before_click: dict = {}
        # element_id → the result that shipped the part of a list.
        _list_parts: dict = {}
        # D3 (dialog-clobber): element_id → True when the stored result was
        # fully validated (validated=True and semantic_match not False).
        # A re-query may only replace a fully-validated result with another
        # fully-validated one — the clobber run overwrote the correct Sign
        # In locator with a semantically-mismatched dialog found at the
        # WRONG page state (announcement modal up, 43s after validation).
        _completed_quality: dict = {}
        # element_id → the tab its accepted locator is on: the same address on another tab is another element.
        _completed_tabs: dict = {}
        _performed_actions: set = (
            set()
        )  # idempotency guard — per register_custom_actions() call = per workflow
        # Elements whose option the record tier refused (absent / disabled): final, never retried.
        _refused_actions: set = set()
        # F1: the page as it was right before the latest action bs performed —
        # {"element_id": ..., "html": ...}. A later read compares its OWN locator
        # against it (read_change.read_changed_since).
        _last_action_snapshot: dict = {"element_id": None, "html": None, "tab": None}
        # F1 (came back): (tab, the page before) for EVERY action bs performed, in order (None = an action
        # was performed and no page was kept), and the reads flagged so far. A re-query of a
        # read REPLACES its earlier result, so a flag must live here, not only in the result.
        _kept_pages: list = []
        # tab -> the elements its page has shown before our actions (group_scope.keep_shown)
        _shown_before: dict = {}
        _came_back_flagged: set = set()

        # The element of the latest call: its step may open a dialog, and so may what the agent does after it.
        _at: dict = {"element": None}
        # element_id → the kinds of dialog that got an answer the plan does not give; the workflow puts them into
        # its result. One before the first call, while the page loads, stands with the first element. One the
        # agent's own click opened counts too: that is nearly always the step, done or tried again by the agent.
        _without_rule: dict = {}
        agent._dialogs_without_rule = _without_rule

        # What the agent does by itself after our typing, for the test (own_step.py).
        _own = OwnSteps(_element_specs, lambda text: _without_secret(text, _secrets))
        # A step that did not take holds the later ones until it is repaired (held_steps.py).
        _holding = HeldSteps(
            _element_specs,
            _performed_actions,
            closed=lambda e: e in _given_up or _told_not_found(e),
            failed_calls=lambda e: _failed_calls.get(e, [0])[0],
            hide=lambda text: _without_secret(text, _secrets),
            secret=lambda value: secret_name(value, _secrets),
        )
        # An address that led to one element until our own click on it (click_address.py).
        _clicked = ClickAddresses(lambda text: _without_secret(text, _secrets))

        async def _says_it_elsewhere(
            page, locator: str, iframe_context, tab: int, element_id: str
        ) -> bool:
            """True when a read picked the very element we clicked last, that one does not show the text the test
            expects, and its document shows it only since that click. Never raises."""
            spec = _element_specs.get(element_id) or {}
            words, before = spec.get("shows"), _before_click.get("text")
            if (
                not words
                or spec["action"] != "get_text"
                or spec["locate_only"]
                or secret_name(words, _secrets)
                or before is None
                or names_text(before, words)
                or (tab, iframe_context) != (_before_click["tab"], _before_click["frame"])
            ):
                return False
            target = _step_locator(page, locator, iframe_context)[1]
            if not await _is_any_of(page, target, [_before_click["locator"]], iframe_context):
                return False
            try:
                own = await target.evaluate(OWN_TEXT_JS, timeout=1000)
            except Exception as e:  # noqa: BLE001 — the pick stays
                logger.info(f"   the clicked element could not be read ({type(e).__name__})")
                return False
            return not any(names_text(text, words) for text in own)

        def _dialog_answer(kind: str):
            _own.dialog()
            rule = _element_specs.get(_at["element"], {}).get("dialog")
            # before the first call: the first element, whose rule the plan may hold
            element = _at["element"] or next(iter(_element_specs), None)
            if element and _element_specs.get(element, {}).get("dialog") is None:
                kinds = _without_rule.setdefault(element, [])
                if kind not in kinds:  # both connections ask
                    kinds.append(kind)
            return answer_to(kind, rule)

        def _dialog_message(message: str) -> str:
            return _without_secret(message, _secrets)

        if browser_use_link.root_client(getattr(agent, "browser_session", None)):
            answer_browser_use(agent.browser_session, _dialog_answer, _dialog_message)

        # ========================================
        # PER-RUN PLAYWRIGHT CACHE (Change A — Day 04)
        # ========================================
        # One Playwright connection per agent.run() invocation, opened lazily on the
        # first find_unique_locator call and reused for every subsequent call in the same
        # run. Torn down by _teardown_playwright() in the workflow finally block.
        pw_cache: dict = {"instance": None, "browser": None, "page": None}
        _tab_ids: dict = {}  # page -> its tab's id, asked once, and only while several tabs are open
        _tab_numbers: dict = {}  # a tab's id, and its page while the id is not known -> its number
        _tab_openers: dict = {}  # tab id -> the element whose action opened it, when that is sure

        def _tab_number(page) -> int:
            """1 = the tab the first element was looked for in, 2 = the next one, ... By the tab's own id: when
            Playwright connects again (only it died), every page is a new object."""
            keys = [key for key in (_tab_ids.get(page), page) if key is not None]
            new = len(set(_tab_numbers.values())) + 1
            number = next((_tab_numbers[key] for key in keys if key in _tab_numbers), new)
            _tab_numbers.update(dict.fromkeys(keys, number))
            return number

        def _name_the_tab(result: dict, page) -> None:
            """``tab``: its number; ``tab_opened_by``: the element of ours that opened it, only when that is sure."""
            result["tab"] = _tab_number(page)
            if opener := _tab_openers.get(_tab_ids.get(page)):
                result["tab_opened_by"] = opener

        def _note_the_opener(bs, page, before: list[str], element_id: str) -> None:
            """Our action on ``page`` opened one tab: keep whose it was. Not when two opened, nor when a tab
            newer than ``page`` was open: the test's switch to the newest tab might take that one."""
            opened = [tab for tab in browser_use_link.open_tabs(bs) if tab not in before]
            if len(opened) == 1 and before[-1:] == [_tab_ids.get(page)]:
                _tab_openers[opened[0]] = element_id

        async def _ensure_playwright(bs):
            """
            Lazy connect on first call; reuse on subsequent calls within the same run.

            Probe 20 (day-04-preflight) FAILED: session.reconnect() does not recover
            from BrowserStopEvent teardown (session was already destroyed before the
            probe could run). Per the spec FAIL path (option a), a stale connection
            mid-run is treated as fatal — _PlaywrightConnectionError is raised so the
            agent surfaces the error and downstream pipelines can retry the workflow.
            """
            if pw_cache["page"] is not None:
                # Health-check the cached connection before reusing it.
                # Primary: browser-use's CDP liveness flag (no round-trip).
                # Secondary: lightweight CDP round-trip to confirm Playwright side is alive.
                try:
                    if bs is not None and not browser_use_link.is_connected(bs):
                        raise _PlaywrightConnectionError("session.is_cdp_connected is False")
                    pw_cache["page"] = await _agent_page(
                        bs, pw_cache["browser"], pw_cache["page"], _tab_ids
                    )
                    await pw_cache["page"].evaluate("1")  # minimal CDP round-trip
                except Exception as exc:
                    logger.warning(f"Stale Playwright connection ({exc}); tearing down.")
                    # Probe 20 FAIL: reconnect() cannot recover from BrowserStopEvent
                    # teardown. Surface as fatal rather than attempting reconnect.
                    try:
                        if pw_cache["browser"] is not None:
                            await pw_cache["browser"].close()
                    except Exception as cleanup_exc:
                        logger.debug(
                            f"browser.close() failed during stale-connection cleanup: {cleanup_exc}"
                        )
                    try:
                        if pw_cache["instance"] is not None:
                            await pw_cache["instance"].stop()
                    except Exception as cleanup_exc:
                        logger.debug(
                            f"instance.stop() failed during stale-connection cleanup: {cleanup_exc}"
                        )
                    pw_cache.update({"instance": None, "browser": None, "page": None})
                    if bs is not None and browser_use_link.is_connected(bs):
                        return await _ensure_playwright(
                            bs
                        )  # only Playwright died, the browser lives
                    raise _PlaywrightConnectionError(
                        f"Playwright connection became stale mid-run ({exc}). "
                        "Probe 20 confirmed reconnect() cannot recover from "
                        "BrowserStopEvent teardown — surfacing error to agent."
                    ) from exc

                return pw_cache["page"]

            # Fresh connect (first call this run).
            from playwright.async_api import async_playwright as _async_playwright

            cdp_url = browser_use_link.cdp_url_of(bs)
            if not cdp_url:
                raise _PlaywrightConnectionError(
                    "No CDP URL on browser_session — cannot connect Playwright"
                )
            instance = await _async_playwright().start()
            try:
                connected = await instance.chromium.connect_over_cdp(cdp_url)
                page_obj = await _agent_page(bs, connected, None, _tab_ids)
                if page_obj is None:
                    # No non-blank page yet — fall back to first available page or fail.
                    contexts = connected.contexts
                    if not contexts or not contexts[0].pages:
                        raise _PlaywrightConnectionError(
                            f"CDP browser has no usable page "
                            f"(contexts={len(contexts)}, "
                            f"pages={len(contexts[0].pages) if contexts else 0})"
                        )
                    page_obj = contexts[0].pages[0]
                    logger.warning(
                        f"No non-blank page found; using contexts[0].pages[0] ({page_obj.url!r})"
                    )
                answer_playwright(page_obj, _dialog_answer, _dialog_message)
                try:
                    await page_obj.wait_for_load_state("domcontentloaded", timeout=5000)
                except Exception as e:
                    logger.warning(f"wait_for_load_state: {e}")
            except Exception:
                # connect_over_cdp (or page retrieval) failed — stop the instance we
                # already started so it doesn't leak, then re-raise to the caller.
                try:
                    await instance.stop()
                except Exception:
                    pass
                raise
            pw_cache.update({"instance": instance, "browser": connected, "page": page_obj})
            logger.info("✅ Playwright connected (lazy, once-per-run)")
            return page_obj

        async def _teardown_playwright():
            """Called from the workflow finally block when agent.run() returns."""
            await _clicked.count_again()
            agent._held_answers = await _holding.finish()
            _steps = await _own.answers()
            agent._own_steps = {
                e: {**_clicked.answers.get(e, {}), **_steps.get(e, {})}
                for e in [*_clicked.answers, *_steps]
            }
            try:
                if pw_cache["browser"] is not None:
                    await pw_cache["browser"].close()
            except Exception as e:
                logger.debug(f"Playwright browser close during teardown: {e}")
            try:
                if pw_cache["instance"] is not None:
                    await pw_cache["instance"].stop()
            except Exception as e:
                logger.debug(f"Playwright instance stop during teardown: {e}")
            pw_cache.update({"instance": None, "browser": None, "page": None})

        # Define parameter model for find_unique_locator action
        class FindUniqueLocatorParams(BaseModel):
            """Parameters for find_unique_locator custom action"""

            x: float = Field(description=_point_description("X"))
            y: float = Field(description=_point_description("Y"))
            element_id: str = Field(description="Element identifier (elem_1, elem_2, etc.)")
            element_description: str = Field(
                description="The element's description from ELEMENTS TO FIND, copied word for word"
            )
            expected_text: Optional[str] = Field(
                default=None,
                description="The exact text seen on the element (e.g., 'Add to Cart'); for a field its placeholder or label. The element found is checked against it.",
            )
            candidate_locator: Optional[str] = Field(
                default=None,
                description="Optional candidate locator to validate first (e.g., 'id=search-input')",
            )
            element_index: Optional[int] = Field(
                default=None,
                description="The [number] the element itself shows in the DOM list. Send it whenever there is one. Leave it out for text that shows none.",
            )
            is_collection: Optional[bool] = Field(
                default=None,
                description="True when the element means several at once (table rows, list items): the locator then matches all of them.",
            )
            row_anchor_text: Optional[str] = Field(
                default=None,
                description=(
                    "For a control that every row repeats (Edit, Delete, Download, a row checkbox or "
                    "link): the text that names the row, exactly as the row shows it, e.g. '64625' for "
                    "'Edit customer 64625'. Leave it out for an element that the page has once."
                ),
            )
            # Vision-derived classification piggybacked on the per-step LLM
            # call. The locator pipeline corroborates this against a live
            # Playwright DOM probe before committing to a specialized
            # handler — the hint is one of two required sources of truth,
            # never unilateral. See docs/ELEMENT_TYPE_CLASSIFIER_ARCHITECTURE.md.
            element_type: Optional[
                Literal[
                    "dropdown",
                    "checkbox",
                    "radio",
                    "input",
                    "button",
                    "link",
                    "image",
                    "label",
                    "text-area",
                    "table",
                    "file-upload",
                    "date-picker",
                    "other",
                ]
            ] = Field(
                default=None,
                description="The kind of control, when you are sure. It chooses how the element is searched.",
            )
            framework_hint: Optional[
                Literal[
                    # Dropdown frameworks
                    "tom-select",
                    "select2",
                    "kendo",
                    "react-select",
                    "vue-select",
                    "ant-design",
                    "material-ui",
                    # Date-picker frameworks
                    "flatpickr",
                    # Table / grid frameworks
                    "datatables",
                    "ag-grid",
                    "material-table",
                    "react-table",
                    # Generic — visible widget looks like a plain HTML control
                    "native",
                    # Vision sees a custom widget that doesn't match any of the above
                    "other",
                ]
            ] = Field(
                default=None,
                description="The UI framework the control is drawn with, when you are sure; 'native' is plain HTML.",
            )

            @field_validator(
                "element_index", "is_collection", "element_type", "framework_hint", mode="before"
            )
            @classmethod
            def _blank_is_not_given(cls, value):
                """A model that fills in "" left the field out; a type error would cost the whole call."""
                return None if isinstance(value, str) and not value.strip() else value

        # Get or create Tools instance from agent
        if not hasattr(agent, "tools") or agent.tools is None:
            logger.info("   Creating new Tools instance for agent")
            tools = Tools()
            agent.tools = tools
        else:
            logger.info("   Using existing Tools instance from agent")
            tools = agent.tools

        async def _control(index: int, browser_session):
            """What the finder needs of the element with this number: its data, its centre, its frame."""
            node = await browser_use_link.element_behind(browser_session, index)
            if node is None or not node.absolute_position:
                return None
            box = node.absolute_position
            centre = (int(box.x + box.width / 2), int(box.y + box.height / 2))
            data = {**_extract_dom_node_attributes(node), "textContent": _dom_node_text(node)}
            if home := _home_of(node):
                return data, centre, home[0] or None
            elements = await browser_use_link.all_elements(browser_session)
            return data, centre, _detect_iframe_context(elements, centre)[0]

        async def _behind(index: int, browser_session):
            """The element behind the agent's number, in Playwright's hands; None when it is not there."""
            given = await _control(index, browser_session)
            if given is None:
                return None
            page = await _ensure_playwright(browser_session)
            return await pointed_target(page, given[2], given[0], True, None)

        _run_action = tools.registry.execute_action

        async def _watched_action(action_name, params, browser_session=None, **context):
            await _clicked.count_again()
            if action_name == "input" and (_iso := iso_date(str(params.get("text", "")))):
                _field = await browser_use_link.element_behind(browser_session, params["index"])
                if _field is not None and (_field.attributes or {}).get("type") == "date":
                    params = {
                        **params,
                        "text": _iso,
                    }  # browser-use would empty the field and say "typed"
            if action_name != "find_unique_locator":
                # first: a refused act must not enter the finished test as the agent's own step
                if _not_now := await _holding.refuses(
                    action_name, params, lambda i: _behind(i, browser_session)
                ):
                    return ActionResult(extracted_content=_not_now)
                _sent = await _own.before(
                    action_name, params, lambda i: _control(i, browser_session)
                )
                if _sent:
                    logger.info(
                        f"   ↵ {_sent}: our click did it already, no Enter is pressed (signal: enter-held-back)"
                    )
                    return ActionResult(
                        extracted_content=f"The button beside the field of {_sent} was clicked right after the typing and "
                        "the page has answered it, so no Enter is needed and none was pressed."
                    )
            result = await _run_action(
                action_name=action_name, params=params, browser_session=browser_session, **context
            )
            if action_name != "find_unique_locator":
                await _holding.acted(getattr(result, "error", None))
                await _own.after(action_name)
            if _all_done():  # the agent's own act did the plan's last step
                result.is_done = True
            return result

        setattr(tools.registry, "execute_action", _watched_action)

        # Register the find_unique_locator action
        @tools.registry.action(
            description="Find the locator of one element, check it in the page and perform the element's action.",
            param_model=FindUniqueLocatorParams,
        )
        async def find_unique_locator(
            params: FindUniqueLocatorParams, browser_session
        ) -> ActionResult:
            """
            Custom action wrapper that calls find_unique_locator_action.

            This function is called by the browser-use agent when it needs to find
            a unique locator for an element. It wraps the find_unique_locator_action
            function and returns results in ActionResult format.

            The browser_session parameter is provided by browser-use and contains
            the active browser context with the page that's currently open.
            """
            # bs #114: browser-use's multi_act skips the actions queued after this call while this is True
            # (read after the call); stopped by default, so a result with no error (a refusal, NOT FOUND, a
            # kept earlier locator) stops them without counting a failure. Only a shipped pick lets them run.
            _own_action = tools.registry.registry.actions["find_unique_locator"]
            _own_action.terminates_sequence = True
            try:
                logger.info("🎯 Custom action 'find_unique_locator' called by agent")
                logger.info(f"   Element: {params.element_id} - {params.element_description}")
                # #62: NLRF's step beside the agent's own description, so a wrong pick shows as two
                # lines that disagree. Never the step's value: for a login it is the password.
                _step = _element_specs.get(params.element_id)
                if _step is None:
                    logger.info("   Step (NLRF): not in the request")
                else:
                    logger.info(
                        f"   Step (NLRF): {_step['description'] or '(no description)'} "
                        f"(action: {_step['action']})"
                    )
                if params.element_id in _given_up:
                    logger.info(
                        f"   ⛔ {params.element_id} is closed: answered without a search "
                        f"(signal: closed-element-not-searched)"
                    )
                    return _closed_reply(params.element_id)
                _at["element"] = params.element_id
                await _own.looked_for(params.element_id)
                logger.info(f"   Coordinates: ({params.x}, {params.y})")
                if _point_unit() == "pixel":
                    params = _pixels_to_grid(params, browser_session)
                if params.expected_text:
                    logger.info(f'   Expected text: "{params.expected_text}"')

                # ALWAYS log element_index to debug what LLM is passing
                logger.info(
                    f"   Element index: {params.element_index} (None means LLM did not provide it)"
                )

                # ========================================
                # ELEMENT INDEX: Get element directly from browser-use DOM
                # ========================================
                # When element_index is provided, we can get the exact element from
                # browser-use's DOM state. This gives us:
                # 1. Accurate element attributes (id, class, text, aria-label, etc.)
                # 2. Confirmed bounding box coordinates (actual position, not LLM guess)
                # 3. Much higher accuracy for locator generation

                element_data_from_index = None
                _home = None  # the numbered element's own frame and document (_home_of)
                confirmed_coords = None
                selector_map = (
                    None  # Will be populated either from element_index lookup or CDP fallback
                )

                if params.element_index is not None and browser_session:
                    try:
                        logger.info(
                            f"📋 Getting element [{params.element_index}] from browser-use DOM..."
                        )

                        # ========================================
                        # Get selector_map from browser-use DOM watchdog
                        # ========================================
                        # When element_index is provided, it came from browser-use's snapshot,
                        # so the element WILL be in the selector_map (same data source).
                        selector_map = browser_use_link.current_elements(browser_session)
                        if selector_map:
                            logger.info(f"   📊 Using selector_map: {len(selector_map)} elements")
                        else:
                            # No current map: the last one the session kept
                            selector_map = await browser_use_link.all_elements(browser_session)
                            logger.info(
                                f"   📊 Fallback to get_selector_map(): {len(selector_map) if selector_map else 0} elements"
                            )

                        # Log diagnostics
                        if selector_map:
                            available_indices = sorted(selector_map.keys())
                            if available_indices:
                                logger.info(
                                    f"   📊 Index range: {min(available_indices)} - {max(available_indices)}"
                                )
                            # Log sample elements to verify table cells (td/th) are indexed
                            sample_types = {}
                            for idx in available_indices[:50]:
                                tag = (
                                    selector_map[idx].node_name.upper()
                                    if hasattr(selector_map[idx], "node_name")
                                    else "?"
                                )
                                sample_types[tag] = sample_types.get(tag, 0) + 1
                            logger.info(
                                f"   📊 Element types in sample: {dict(sorted(sample_types.items(), key=lambda x: -x[1]))}"
                            )

                        # Look up element from selector_map
                        dom_node = selector_map.get(params.element_index) if selector_map else None

                        if dom_node:
                            logger.info(f"   ✅ Found element [{params.element_index}] in DOM")

                            # Extract element attributes for locator generation
                            element_data_from_index = _extract_dom_node_attributes(dom_node)

                            element_data_from_index["textContent"] = _dom_node_text(dom_node)
                            _home = _home_of(dom_node)

                            # Get confirmed coordinates from bounding box
                            if (
                                hasattr(dom_node, "absolute_position")
                                and dom_node.absolute_position
                            ):
                                pos = dom_node.absolute_position
                                confirmed_coords = (
                                    int(pos.x + pos.width / 2),
                                    int(pos.y + pos.height / 2),
                                )
                                logger.info(
                                    f"   📍 Confirmed coordinates: {confirmed_coords} (from DOM bounding box)"
                                )

                            logger.info(
                                f"   📝 Element tag: <{element_data_from_index['tagName']}>"
                            )
                            if element_data_from_index.get("id"):
                                logger.info(f"   📝 Element id: {element_data_from_index['id']}")
                            if element_data_from_index.get("xpath"):
                                logger.info(
                                    f"   📝 Element xpath: {element_data_from_index['xpath']}"
                                )
                            if element_data_from_index.get("textContent"):
                                text_preview = element_data_from_index["textContent"][:50]
                                logger.info(
                                    f'   📝 Element text: "{text_preview}..."'
                                    if len(element_data_from_index.get("textContent", "")) > 50
                                    else f'   📝 Element text: "{element_data_from_index["textContent"]}"'
                                )
                        else:
                            logger.warning(
                                f"   ⚠️ Element [{params.element_index}] not found in selector_map (available indices: {sorted(selector_map.keys()) if selector_map else 'none'})"
                            )
                    except Exception as e:
                        logger.warning(f"   ⚠️ Could not get element by index: {e}")
                        logger.debug("   Full error:", exc_info=True)

                # A number that is not on the page is no number: 0 and -1, which some models fill in,
                # or a stale one. An empty map proves nothing about a real one.
                _number = params.element_index
                _number_note = ""  # opens the reply of a failed call whose number was dropped
                if (
                    _number is not None
                    and _number not in (selector_map or {})
                    and (selector_map or _number <= 0)
                ):
                    if _number > 0:
                        _number_note = f"Element [{_number}] is not in the DOM list now. "
                    logger.info(
                        f"   [{_number}] is not on the page: the call goes on without a number "
                        f"(signal: index-not-on-page)"
                    )
                    params = params.model_copy(update={"element_index": None})

                # ========================================
                # COORDINATE SCALING: Vision AI → Viewport Pixels
                # ========================================
                # Vision AI (Gemini) uses a normalized coordinate space [0-1000]
                # when identifying element positions from screenshots. This is
                # different from actual CSS pixel coordinates used by the DOM.
                #
                # WHY THIS IS NEEDED:
                # - element_index is only available for INTERACTABLE elements
                # - For non-interactable elements (table cells, text spans, labels),
                #   we rely on coordinate-based lookup using Vision AI coords
                # - Without scaling, coordinate lookups fail for table extraction
                #   (e.g., "get text from first row, second column")
                #
                # COORDINATE SOURCES:
                # - Vision AI (Gemini): Normalized [0-1000] space → NEEDS SCALING
                # - DOM element_index: CSS pixel coords → NO SCALING (handled above)
                #
                # Scaling formula: pixel_coord = (normalized_coord / 1000) * viewport_size
                GEMINI_COORD_SPACE = 1000

                viewport_w, viewport_h = browser_use_link.view_size(browser_session)

                scaled_x = int((params.x / GEMINI_COORD_SPACE) * viewport_w)
                scaled_y = int((params.y / GEMINI_COORD_SPACE) * viewport_h)

                logger.info(
                    f"Coordinate scaling: ({params.x}, {params.y}) → ({scaled_x}, {scaled_y}) [0-1000 to {viewport_w}x{viewport_h}]"
                )

                # Lazy connect: one Playwright connection per agent.run(), reused across all calls.
                active_page = await _ensure_playwright(browser_session)
                _tab = _tab_number(active_page)

                from browser_service.config import config as _bs_config

                # E2: the step's action reaches the cascade only when the flag
                # is on; None keeps today's path (no fitness reads).
                _step_action = (
                    _element_specs.get(params.element_id, {}).get("action")
                    if _bs_config.locator.enable_action_fit
                    else None
                )

                _group_mark = _element_specs.get(params.element_id, {}).get("group")
                _is_collection = _collection_flag(
                    params.is_collection,
                    _group_mark,
                    _element_specs.get(params.element_id, {}).get("action", "get_text"),
                    params.element_description,
                    params.row_anchor_text,
                )
                if _is_collection is not params.is_collection:
                    logger.info(
                        f"   📌 is_collection {params.is_collection} → {_is_collection} for "
                        f"{params.element_id}: the plan's group mark is {_group_mark} "
                        f"(signal: collection-flag-settled)"
                    )

                # The number names one element and the point, with the agent's exact text, lies on another
                # (d02, d21): index_or_point decides. Never for a group (its text is one member's), nor
                # for a step that names a row (its text may be the row's).
                _equal_text = None  # the finding when nobody can say which of the two is meant
                if (
                    element_data_from_index is not None
                    and selector_map is not None
                    and _step is not None
                    and confirmed_coords
                    and params.expected_text
                    and _step_action is not None
                    and _is_collection is False
                    # no picture ("auto" until a call fails) or the element off it: the point is a guess
                    and getattr(getattr(agent, "settings", None), "use_vision", None) != "auto"
                    and 0 <= confirmed_coords[0] < viewport_w
                    and 0 <= confirmed_coords[1] < viewport_h
                    and not (params.row_anchor_text or "").strip()
                    and not any(
                        _derive_row_anchor_text_from_description(words)
                        for words in (params.element_description, _step["description"])
                    )
                ):
                    _means, _other = await _index_against_point(
                        active_page,
                        selector_map,
                        element_data_from_index,
                        confirmed_coords,
                        (scaled_x, scaled_y),
                        params.expected_text,
                        viewport_w * viewport_h,
                        _home,
                    )
                    if _means == "point":
                        logger.info(
                            f"   🎯 NUMBER DROPPED: [{params.element_index}] does not show the text the "
                            f"agent sent, the element under its point ({scaled_x}, {scaled_y}) does — "
                            f"the call goes on from the point (signal: index-dropped-for-point)"
                        )
                        _number_note = (
                            f"[{params.element_index}] does not show the text you sent: your point was "
                            f"used instead. "
                        )
                        params = params.model_copy(update={"element_index": None})
                        element_data_from_index = confirmed_coords = _home = None
                    elif _means == "both":
                        _named = (
                            f", [{_other}] <{selector_map[_other].node_name.lower()}>"
                            if _other is not None
                            else ""
                        )
                        logger.info(
                            f"   ⛔ TWO ELEMENTS, ONE TEXT: [{params.element_index}] and the element under "
                            f"the point ({scaled_x}, {scaled_y}){_named} both show the text the agent "
                            f"sent — refused (signal: index-and-point-equal-text)"
                        )
                        _equal_text = {
                            "element_id": params.element_id,
                            "description": params.element_description,
                            "found": False,
                            "error": (
                                f"your point is on another element with the same text{_named}. If you "
                                f"mean [{params.element_index}], point at its own centre"
                            ),
                            "error_type": "IndexAndPointDiffer",
                        }

                # bs #75 E2: the index's OWN box centre, taken before STEP A can replace
                # confirmed_coords with the box of whatever sits at the scaled point.
                indexed_centre = confirmed_coords
                # Point-then-prove: "by index" = the index FOUND a node; a stale index is no index.
                indexed = element_data_from_index
                index_found = indexed is not None

                # ========================================
                # FALLBACK: Find element from selector_map using coordinates
                # ========================================
                # When element_index is NOT provided (which is typical for custom
                # dropdowns, dynamically loaded elements, or complex components),
                # we can still get element_data by finding which element's bounding box
                # contains the given coordinates. This is more accurate than coordinate-based
                # JavaScript extraction.
                if element_data_from_index is None and browser_session:
                    try:
                        logger.info(
                            f"🔍 STEP A: Finding element at ({scaled_x}, {scaled_y}) from selector_map..."
                        )
                        selector_map = await browser_use_link.all_elements(browser_session)

                        if selector_map:
                            # Log element types to verify what's indexed
                            sample_types = {}
                            for idx, elem in list(selector_map.items())[:100]:
                                tag = elem.node_name.upper() if hasattr(elem, "node_name") else "?"
                                sample_types[tag] = sample_types.get(tag, 0) + 1
                            logger.info(f"📊 Selector map has {len(selector_map)} elements")
                            logger.info(
                                f"📊 Types: {dict(sorted(sample_types.items(), key=lambda x: -x[1]))}"
                            )

                            viewport_area = viewport_w * viewport_h
                            idx, dom_node = _find_smallest_containing_element(
                                selector_map,
                                (scaled_x, scaled_y),
                                viewport_area,
                            )

                            if dom_node is not None:
                                logger.info(f"   ✅ Found element [{idx}] at coordinates!")
                                elem_tag = (
                                    dom_node.node_name
                                    if hasattr(dom_node, "node_name")
                                    else "unknown"
                                )
                                logger.info(f"   📝 Element tag: <{elem_tag}>")

                                # Extract element attributes
                                element_data_from_index = _extract_dom_node_attributes(dom_node)

                                element_data_from_index["textContent"] = _dom_node_text(dom_node)

                                # Get confirmed coordinates from bounding box
                                if (
                                    hasattr(dom_node, "absolute_position")
                                    and dom_node.absolute_position
                                ):
                                    pos = dom_node.absolute_position
                                    confirmed_coords = (
                                        int(pos.x + pos.width / 2),
                                        int(pos.y + pos.height / 2),
                                    )
                                    logger.info(f"   📍 Confirmed coordinates: {confirmed_coords}")

                                if element_data_from_index.get("id"):
                                    logger.info(
                                        f"   📝 Element id: {element_data_from_index['id']}"
                                    )
                            else:
                                logger.warning(f"   ⚠️ No element found at ({scaled_x}, {scaled_y})")
                        else:
                            logger.warning("   ⚠️ selector_map is empty or None")
                    except Exception as e:
                        logger.warning(f"   ⚠️ Could not find element by coordinates: {e}")
                        logger.debug("   Full error:", exc_info=True)

                # ========================================
                # FALLBACK-FIRST APPROACH for element_index
                # ========================================
                # IMPORTANT: Check params.element_index (what LLM provided), not element_data_from_index
                # (which may have been populated by coordinate lookup above)
                element_index_was_none = params.element_index is None

                if element_index_was_none and element_data_from_index is None:
                    # Coordinate lookup also failed - will rely on smart_locator.py fallbacks
                    logger.info("⚠️ element_index not provided AND coordinate lookup failed")
                    logger.info(
                        "   Will try TEXT-FIRST/SEMANTIC/COORDINATE strategies in smart_locator.py"
                    )
                    logger.info("   If all fail, will request LLM retry")

                    # Fetch selector_map for iframe detection
                    try:
                        if kept := browser_use_link.kept_elements(browser_session):
                            selector_map = kept
                            logger.info(f"   📊 Got selector_map: {len(selector_map)} elements")
                    except Exception as e:
                        logger.debug(f"   Could not get selector_map: {e}")

                final_x, final_y = scaled_x, scaled_y
                if confirmed_coords:
                    final_x, final_y = confirmed_coords
                    logger.info(f"Using DOM-confirmed coordinates: ({final_x}, {final_y})")
                else:
                    logger.info(f"Using scaled coordinates: ({final_x}, {final_y})")

                # ========================================
                # IFRAME DETECTION: Check if element is inside an iframe
                # ========================================
                iframe_context = None
                frame_box_swapped = False
                if selector_map:
                    # A numbered element is in its own frame, whatever lies over its middle.
                    if _home:
                        iframe_context = _home[0] or None
                    else:
                        iframe_context, _ = _detect_iframe_context(selector_map, (final_x, final_y))
                    if iframe_context:
                        logger.info(f"   Element will be searched inside iframe: {iframe_context}")

                        # ========================================
                        # IFRAME ELEMENT HANDLING (Optional Refinement)
                        # ========================================
                        # COORDINATE ASSUMPTION: Browser-use provides page-absolute coordinates
                        # via `absolute_position` which includes accumulated `total_frame_offset`
                        # from parent iframes (see browser_use/dom/service.py lines 530-535).
                        #
                        # EDGE CASES where this may fail silently:
                        # - Cross-origin iframes (may have iframe-relative coords)
                        # - Dynamically loaded content (not yet indexed)
                        #
                        # GRACEFUL FALLBACK: If bbox matching fails, find_unique_locator_action
                        # handles iframe_context properly with coordinate translation.
                        # This override is an OPTIMIZATION, not required for correctness.

                        logger.info(
                            "🖼️ Iframe detected - attempting element lookup from selector_map"
                        )
                        logger.info(f"   📊 Selector map has {len(selector_map)} elements")

                        try:
                            # Find element by coordinates in selector_map — skip the iframe
                            # itself (we want the contained element) and page wrappers
                            # (see _find_smallest_containing_element for wrapper rationale).
                            if selector_map:
                                viewport_area = viewport_w * viewport_h
                                idx, dom_node = _find_smallest_containing_element(
                                    {
                                        i: node
                                        for i, node in selector_map.items()
                                        if not _home
                                        or node.node_name.lower() not in _FRAME_TAGS
                                        and _document_of(node) is _home[1]
                                        and (
                                            i == params.element_index
                                            or indexed
                                            and indexed["tagName"] in _FRAME_TAGS
                                        )
                                    },
                                    (final_x, final_y),
                                    viewport_area,
                                    skip_tag="FRAME"
                                    if iframe_context.startswith("frame")
                                    else "IFRAME",
                                )

                                if dom_node is not None:
                                    # The indexed node's data gives way to another box: the
                                    # gate's target then comes from the point, not the index.
                                    frame_box_swapped = idx != params.element_index
                                    logger.info(f"   ✅ Found element [{idx}] inside iframe!")
                                    elem_tag = (
                                        dom_node.node_name
                                        if hasattr(dom_node, "node_name")
                                        else "unknown"
                                    )
                                    logger.info(f"   📝 Element tag: <{elem_tag}>")

                                    # Update element_data_from_index with the correct element
                                    element_data_from_index = _extract_dom_node_attributes(dom_node)
                                    element_data_from_index["textContent"] = _dom_node_text(
                                        dom_node
                                    )

                                    logger.info(
                                        f"   📝 Element id: {element_data_from_index.get('id', 'N/A')}"
                                    )
                                else:
                                    logger.info(
                                        "   ℹ️ No bbox match found - will use find_unique_locator_action fallback"
                                    )
                                    logger.debug(
                                        "   (This is normal for cross-origin iframes or coord system mismatch)"
                                    )
                            else:
                                logger.info(
                                    "   ℹ️ No selector_map available - will use find_unique_locator_action fallback"
                                )
                        except Exception as e:
                            logger.warning(f"   ⚠️ Element lookup failed: {e}")
                            logger.debug("   Full error:", exc_info=True)

                # Where the tree does not say (_home), the numbered element may lie in a frame of that frame (j02).
                if (
                    iframe_context
                    and not _home
                    and indexed
                    and indexed["tagName"] not in _FRAME_TAGS
                ):
                    iframe_context = await named_pick.innermost_frame(
                        active_page, iframe_context, (final_x, final_y), indexed["xpath"]
                    )

                # Point-then-prove D1: for a performed or read step an index-less smallest box
                # (STEP A or the frame lookup) stands only when it IS the element under the
                # agent's point, or that element's control; else the call goes on from the point
                # alone.
                if (
                    not index_found
                    and element_data_from_index is not None
                    and active_page is not None
                    and _step_action in IDENTITY_ACTIONS | READ_ACTIONS
                ):
                    try:
                        _point = (scaled_x, scaled_y)
                        _point_frame = _detect_iframe_context(selector_map, _point)[0]
                        _drop = ""
                        if _point_frame != iframe_context:  # another document: never the hit
                            _drop = (
                                f"is in {iframe_context or 'the main document'} but the point "
                                f"{_point} is in {_point_frame or 'the main document'}"
                            )
                        else:
                            # _hit_at raises on a read error: the except keeps the box unjudged
                            _hit = await _hit_at(active_page, _point_frame, _point)
                            _box = (
                                await pointed_target(
                                    active_page, _point_frame, element_data_from_index, True, None
                                )
                                if _hit is not None
                                else None
                            )
                            if _hit is not None and _box is None:
                                logger.warning(
                                    f"   ⚠️ Point-box check: the box "
                                    f"<{element_data_from_index.get('tagName')}> could not be "
                                    f"resolved in the page — kept (signal: point-box-kept-unjudged)"
                                )
                            elif _hit is None or not await box_is_hit(_box, _hit):
                                _drop = f"is not the element under the point {_point}"
                        if _drop:
                            logger.info(
                                f"   🎯 POINT-BOX DROPPED: the smallest indexed box "
                                f"<{element_data_from_index.get('tagName')}> {_drop} — the call "
                                f"goes on from the point (signal: point-box-dropped)"
                            )
                            element_data_from_index = None
                            confirmed_coords = None
                            final_x, final_y = _point
                            iframe_context = _point_frame
                    except Exception as e:
                        logger.warning(
                            f"   ⚠️ Point-box check failed, the box is kept: {e} "
                            f"(signal: point-box-kept-unjudged)"
                        )

                # A valid number whose box is above or left of the view is refused (d24, y = -151).
                # Last before the search: the frame above was read from the same old boxes.
                _agent_point: tuple[int, int] | None = (scaled_x, scaled_y)
                if indexed is not None and min(final_x, final_y) < 0 and active_page is not None:
                    _centre = await _scrolled_centre(active_page, iframe_context, indexed)
                    if _centre is not None:
                        logger.info(
                            f"   📜 [{params.element_index}] was outside the view at ({final_x}, "
                            f"{final_y}): scrolled to, now at {_centre} (signal: scrolled-into-view)"
                        )
                        final_x, final_y = indexed_centre = _centre
                        _agent_point = None  # it was read off the page as it stood before

                # A row text names the row AROUND the pointed element. For a group the agent also sends the
                # text of the one item it points at, a sample of the group: with it one item shipped. A row
                # that the plan's own words name stays a row. Without a row text the finder reads one from the
                # agent's description, so the same holds there: the plan's words take its place.
                _by_number = index_found and not frame_box_swapped
                _pixels = _pixel_point(params, scaled_x, scaled_y, viewport_w, viewport_h)
                if (
                    _step is not None
                    and _group_mark is True
                    and _step["action"] not in _PERFORMED_ACTIONS
                ):
                    _item = None
                    for _field, _row_text, _group_value in (
                        ("row_anchor_text", params.row_anchor_text, None),
                        (
                            "element_description",
                            _derive_row_anchor_text_from_description(params.element_description),
                            _step["description"],
                        ),
                    ):
                        if not normalize_text(_row_text):
                            continue
                        if names_text(_step["description"], _row_text):
                            break
                        _item = _item or await shown_target(
                            active_page,
                            iframe_context,
                            element_data_from_index,
                            _by_number,
                            None if _by_number else _agent_point,
                            _pixels,
                            params.expected_text,
                        )
                        if not await shows_row_text(_item, _row_text) and not await is_sample_row(
                            _item, _row_text, f"{_step['description']}\n{user_query}"
                        ):
                            break  # a real row: the finder takes the row text before the description
                        logger.info(
                            f"   📌 {params.element_id}: the row text '{_row_text}' is the pointed "
                            f"item's, the plan means a group: no row (signal: group-sample-is-no-row)"
                        )
                        params = params.model_copy(update={_field: _group_value})

                _locate_only = _element_specs.get(params.element_id, {}).get("locate_only", False)
                _search = partial(
                    find_unique_locator_action,
                    x=final_x,  # Use confirmed or scaled coordinates
                    y=final_y,  # Use confirmed or scaled coordinates
                    element_id=params.element_id,
                    element_description=params.element_description,
                    expected_text=params.expected_text,  # Pass expected_text for semantic validation
                    candidate_locator=params.candidate_locator,
                    element_data=element_data_from_index,  # Pass element attributes from DOM
                    page=active_page,
                    iframe_context=iframe_context,  # Pass iframe context if detected
                    browser_session=browser_session,
                    vision_type_hint=params.element_type,  # LLM's visual type classification (1 of 2 sources)
                    vision_framework_hint=params.framework_hint,  # LLM's framework guess (any specialized type)
                    row_anchor_text=params.row_anchor_text,  # Row-scoped rescue for per-row actions (G1)
                    action=_step_action,  # E2 fitness + read-target rules (flag on only)
                    # K v1 + read gate screen point: the indexed element's own box centre, else
                    # the agent's raw point scaled as a 0-1000 grid point (never STEP A's box).
                    vision_point=(indexed_centre or (scaled_x, scaled_y)),
                    # bs #75: an index-less point the grid scaling may have mis-read; the read gate
                    # tries it as pixels last. Off-screen or equal to the scaled point = no source.
                    pixel_point=_pixels,
                    locate_only=_locate_only,
                    pointed_by_index=_by_number,
                    agent_point=_agent_point,  # as sent, also beside an index
                    step_description=(_step or {}).get("description") or None,
                    row_box_picks=tuple(_row_box_picks.get(params.element_id, ())),
                    expects_count=(_step or {}).get("expects_count"),
                )
                result: Any = _equal_text or await _search(
                    is_collection=_is_collection,  # many matches for a group only
                    group_mark=_group_mark,
                    sent_flag=params.is_collection,
                )
                if result.pop("one_of_group", False):
                    # The group search leaves a poor address for one element: a position, or its own text.
                    # The plan's words name the group, not this one: no words for it.
                    one = await _search(is_collection=False, step_description="")
                    result = one if one.get("found") else result

                if (
                    verifier_llm is not None
                    and _step is not None
                    and _step_action == "get_text"
                    and not _locate_only
                    and params.expected_text
                    # its own address says what it means: only a card it pointed at by number is asked about
                    and (_by_number or not params.candidate_locator)
                    and result.get("found")
                    and result.get("element_type") == "collection"
                ):
                    _items = result
                    result = await _part_or_items(
                        active_page,
                        iframe_context,
                        _items,
                        params.expected_text.strip(),
                        await pointed_target(
                            active_page,
                            iframe_context,
                            element_data_from_index,
                            _by_number,
                            None if _by_number else _agent_point,
                        ),
                        _by_number,
                        _list_answers.setdefault(params.element_id, {}),
                        partial(
                            element_verifier.step_reads,
                            verifier_llm,
                            user_query,
                            _step["description"],
                        ),
                        _without_secret(params.candidate_locator, _secrets).strip(),
                    )
                    if result is not _items:
                        _list_parts[params.element_id] = result

                # The verifier said that the step reads the part: a later call, pointed elsewhere or without a
                # text, does not bring the whole items back.
                _part = _list_parts.get(params.element_id)
                if (
                    _part is not None
                    and result.get("found")
                    and (_completed_elements.get(params.element_id) or "").removesuffix(SHOWN)
                    == _part["best_locator"]
                    and _part["best_locator"].startswith(result["best_locator"] + " >> ")
                    and _list_answers[params.element_id].get(
                        await _part_seen(active_page, iframe_context, _part["best_locator"])
                    )
                    == "part"
                ):
                    logger.info(
                        f"   📎 '{result['best_locator']}' holds the part the step reads: "
                        f"'{_part['best_locator']}' stays (signal: list-part-kept)"
                    )
                    result = _part

                # The search ends in "not found", often because the point, which the model guesses while
                # it has no picture, lies elsewhere. What the model NAMED, its own locator or the text,
                # decides then, on the verifier's word. Not when it sent the element's own number (a frame's
                # number says only where), nor when the step names a row.
                _by_name = None
                _own_address = _without_secret(params.candidate_locator, _secrets).strip()
                # Of a long list the verifier sees the words sent too, not the sort line alone. Not for a step that
                # reads one value: there they would speak for any box around it.
                _own_text = _without_secret(params.expected_text, _secrets).strip()
                _list_words = _own_text if names_a_list((_step or {}).get("description")) else ""
                if (
                    verifier_llm is not None
                    and _step is not None
                    and _step_action is not None
                    and _is_collection is not None
                    and not (params.row_anchor_text or "").strip()
                    and not any(
                        _derive_row_anchor_text_from_description(words)
                        for words in (params.element_description, _step["description"])
                    )
                ):
                    _by_name = partial(
                        named_pick.pick,
                        active_page,
                        candidate=_own_address,
                        text=_own_text,
                        around=_list_words,
                        action=_step_action,
                        group=_is_collection,
                        search=partial(
                            _search,
                            is_collection=_is_collection,
                            group_mark=_group_mark,
                            sent_flag=params.is_collection,
                        ),
                        ask=partial(
                            element_verifier.verify_pick,
                            verifier_llm,
                            user_query,
                            _step["description"],
                            "locate" if _locate_only else _step["action"],
                        ),
                        judged=_verifier_mismatches.setdefault((params.element_id, _tab), set()),
                        clean=lambda words: _without_secret(words, _secrets),
                    )
                _text_refused = result.pop("candidate_text_refused", False)
                # A read whose number is a field with other words: the message made from the field stands elsewhere.
                _other_field = result.pop("shows_other_words", False) and _step_action == "get_text"
                _missed = {
                    "element_id": params.element_id,
                    "description": params.element_description,
                    "found": False,
                    "coordinates": result.get("coordinates"),
                }
                # The agent takes the way out a refusal named, the box itself: that is asked about, whatever text came
                # with it, before the one line of it that shows this text.
                _way_out = (
                    params.element_index is None
                    and params.element_id not in _completed_elements
                    and _own_address.removeprefix("css=") in _named_boxes.get(params.element_id, ())
                )
                if _way_out and _by_name is not None:
                    _found = bool(result.get("found"))
                    _own_pick, _its_frame = await _by_name(
                        _missed if _found else result, by_text=False, text=""
                    )
                    if _own_pick.get("found"):
                        result, iframe_context = _own_pick, _its_frame
                    elif not _found:
                        result = _own_pick
                elif (
                    not result.get("found")
                    and _by_name is not None
                    and params.element_id not in _completed_elements
                    and (
                        indexed is None or indexed["tagName"] in ("iframe", "frame") or _other_field
                    )
                ):
                    result, _its_frame = await _by_name(result)
                    if result.get("found"):
                        iframe_context = _its_frame
                        params = params.model_copy(update={"element_index": None})

                # The step reads what the click before it did ("the button says it was clicked"), and the agent points at
                # the button again, which does not say it. The one element that does since that click is asked about.
                if (
                    result.get("found")
                    and _by_name is not None
                    and _is_collection is False
                    and params.element_id not in _completed_elements
                    and await _says_it_elsewhere(
                        active_page, result["best_locator"], iframe_context, _tab, params.element_id
                    )
                ):
                    _own_pick, _its_frame = await _by_name(
                        _missed,
                        candidate=f"{iframe_context} >>> " if iframe_context else "",
                        text=_element_specs[params.element_id]["shows"],
                    )
                    if _own_pick.get("found") and _its_frame == iframe_context:
                        logger.info(
                            f"   🗨️ {params.element_id}: the clicked element does not show the text the test expects, "
                            f"'{_own_pick['best_locator']}' does since the click (signal: read-moved-to-message)"
                        )
                        result = _own_pick
                        params = params.model_copy(update={"element_index": None})

                # A box the verifier refused is no way out any more.
                if _box := result.pop("named_box", ""):
                    _named_boxes.setdefault(params.element_id, set()).add(_box)
                    if _box in {
                        strip_frame(judged, iframe_context)
                        for judged in _verifier_mismatches.get((params.element_id, _tab), ())
                    }:
                        for _reply in ("error", "read_address_unconfirmed"):
                            if result.get(_reply):
                                result[_reply] = result[_reply].replace(f". {box_hint(_box)}", "")

                # A group leaves out what a filter hid: the user counts and reads the shown rows.
                if result.get("found") and _ships_a_group(
                    result, {"is_collection": _is_collection, "group_mark": _group_mark}
                ):
                    _shown_only = await shown_group(
                        frame_root(active_page, iframe_context),
                        strip_frame(result["best_locator"], iframe_context),
                        (_step or {}).get("expects_count"),
                        # a frame's own elements are not kept
                        None if iframe_context else _shown_before.get(_tab),
                    )
                    if _shown_only:
                        _only, _many = _shown_only
                        if iframe_context:
                            _only = add_frame(_only, iframe_context)
                        result = {
                            **with_scope(result, _only, _many),
                            "visibility_filtered": True,
                        }

                # The agent named a text, found nothing, and now sends none: what it points at shows no text at all
                # (a drawn meter beside its label "(75%)"). Told once; a value that comes later passes the second time.
                if (
                    result.get("found")
                    and _step_action == "get_text"
                    and not _locate_only
                    and not (params.expected_text or "").strip()
                    and params.element_id in _said_texts
                    and params.element_id not in _completed_elements
                    # a third failed call closes the element: its last one is not refused for this
                    and _failed_calls.get(params.element_id, [0])[0] < 2
                    and await _shows_no_text(active_page, result["best_locator"], iframe_context)
                ):
                    _said = _said_texts.pop(params.element_id)
                    logger.info(
                        f"   ⛔ NO TEXT: '{result['best_locator']}' shows none, the call before named one "
                        f"(signal: read-shows-no-text)"
                    )
                    result = {
                        **result,
                        "found": False,
                        "best_locator": None,
                        "error": f"The element at your point shows no text, but you said it shows {_said!r}. "
                        f"Another element shows that, such as the label beside it: send that one with its "
                        f"whole text. If the text only comes later, send this call again",
                    }

                # Convert result to ActionResult format
                action_result = None
                if result.get("found"):
                    best_locator = result.get("best_locator")
                    # With an index bs clicks the indexed node, which here is the dead container.
                    _interaction_index = (
                        None if result.pop("inner_control", False) else params.element_index
                    )

                    # Get validation data from result (not validation_summary)
                    validation_method = result.get("validation_method", "playwright")

                    # ========================================
                    # D3 — RE-REGISTRATION DOWNGRADE GUARD
                    # ========================================
                    # Strong = validated and not an explicitly-degraded path
                    # (degraded paths mark semantic_match=False; strong paths
                    # set True or omit the key). A strong stored result is
                    # never replaced by a weak re-query: the first validation
                    # ran at the step-order-correct page state, the re-query
                    # did not. The blocked ActionResult carries NO metadata,
                    # so workflow.py's extraction never sees the weak result.
                    # A last-resort answer flagged by the fitness rule (E2) is
                    # weak: it must never overwrite a validated, fitting result.
                    _new_strong = (
                        bool(result.get("validated"))
                        and result.get("semantic_match") is not False
                        and result.get("action_fit") != "misfit"
                    )
                    _prev_locator = _completed_elements.get(params.element_id)
                    # Second short-circuit reason (2026-07-23 Stage 2): an
                    # equal-strength repeat of an element whose interaction is
                    # already CONFIRMED done. Gated on _performed_actions, not
                    # _completed_elements — the latter also holds elements whose
                    # interaction failed, and blocking their re-query would kill a
                    # genuine recovery.
                    _already_performed = params.element_id in _performed_actions
                    if (
                        _prev_locator is not None
                        and _completed_quality.get(params.element_id, False)
                        and (not _new_strong or _already_performed)
                    ):
                        if _new_strong:
                            logger.info(
                                f"   ⛔ Re-query for {params.element_id} repeats an "
                                f"element whose interaction already completed "
                                f"— keeping the validated locator {_prev_locator} "
                                f"(signal: repeat-of-completed-element-blocked)"
                            )
                            _blocked_reason = "The interaction for this element already completed."
                        else:
                            logger.info(
                                f"   ⛔ Re-query for {params.element_id} returned a "
                                f"lower-confidence result ({result.get('best_locator')}) "
                                f"— keeping the validated locator {_prev_locator} "
                                f"(signal: re-registration-downgrade-blocked)"
                            )
                            _blocked_reason = (
                                "The new lower-confidence result was discarded — "
                                "the earlier validated locator stands."
                            )
                        return ActionResult(
                            extracted_content=(
                                f"✅ Element {params.element_id} is already validated.\n"
                                f"Locator: {_prev_locator}\n"
                                f"{_blocked_reason} "
                                f"Proceed to the next element."
                            ),
                            long_term_memory=_memory_line(
                                params.element_id,
                                _prev_locator,
                                "not_applicable",
                                "",
                                _already_performed,
                            )
                            + _progress(params.element_id, again=True),
                        )

                    # ========================================
                    # bs #62 — ELEMENT VERIFIER
                    # ========================================
                    # A model judges whether the pick is the element NLRF's step means. A "mismatch"
                    # on a new element is asked again once, then NOT FOUND; on a re-query of an
                    # accepted element the accepted locator stands (D3's shape). Fail-open: any error
                    # in this block logs a warning and the pick ships, except a locator this element's
                    # verifier called a mismatch: it ships again only on an answer (bs #114). A silent first
                    # answer on a picture-only pick is asked once more, and silent twice it is refused
                    # (bs #97). A performed step (D6) and a point-only pick get the same re-ask; silent
                    # twice, a performed step ships only when the agent's own words agree and it holds
                    # no other control. A point-only pick ships only on "match": anything else, the
                    # verifier off or failing included, refuses it (D4). Every other step: as 615c9e7.
                    # A wordless read of one empty display (empty_named_read) is judged as a point-only
                    # pick, and the verifier is told the element's own class and that its text is empty.
                    _v_spec = _element_specs.get(params.element_id) or {}
                    _v_in_scope = _step_action in IDENTITY_ACTIONS
                    _v_empty_named = result.get("empty_named_read") is True
                    _v_named = result.pop("named_match", False)  # judged a match in named_pick
                    _v_point_only = not _v_named and (
                        point_only(
                            element_data_from_index,
                            params.expected_text,
                            _locate_only,
                            _step_action,
                            _is_collection,
                        )
                        or _v_empty_named
                    )
                    # The page holds another number of elements than the test expects: the verifier judges the
                    # group, and from then on every other group of this element, the expected number or not (19
                    # books and 20 categories on one page). The accepted address again is not counted: what was
                    # answered about it, at its own turn in the plan, stands.
                    _v_verdict = ""
                    _seen, _seen_sure, _differs, _judge_group = None, False, False, False
                    _expects = _v_spec.get("expects_count")
                    _same_pick = (
                        best_locator == _prev_locator
                        and _completed_tabs.get(params.element_id) == _tab
                    )
                    if _expects and not _same_pick:
                        _seen, _seen_sure = await _count_shown(
                            active_page, best_locator, iframe_context, _expects
                        )
                        _differs = _seen is not None and _seen != _expects
                        _judge_group = (
                            _differs
                            or params.element_id in _verifier_rejections
                            or params.element_id in _page_counts
                        )
                    if verifier_llm is not None or _v_point_only:
                        _v_refused, _v_why, _v_cause, _v_verdict = False, "", "", ""
                        _v_uncounted = False
                        _v_loc = best_locator
                        _v_accepted = _same_pick
                        _v_mismatched = _verifier_mismatches.get((params.element_id, _tab), ())
                        try:
                            _v_type = result.get("element_type")
                            # a hidden input's proxy is judged by the input: every path below compares
                            # this string, the one a "mismatch" was stored under
                            _v_info = result.get("element_info") or {}
                            _v_input = _v_info.get("input_locator")
                            if (
                                _v_info.get("hidden_input")
                                and isinstance(_v_input, str)
                                and _v_input
                            ):
                                _v_loc = _v_input
                            if verifier_llm is None:
                                _v_skip = "the verifier is off"
                            elif _v_named:
                                _v_skip, _v_verdict = "it just judged this pick a match", "match"
                            elif _v_type in ("collection", "file-upload") and not _judge_group:
                                _v_skip = f"element type {_v_type}"
                            elif params.is_collection is True and not _judge_group:
                                _v_skip = "is_collection was set"
                            elif not _v_spec:
                                _v_skip = "no NLRF step for this element"
                            elif _v_accepted:
                                _v_skip = "re-query returned the accepted locator"
                            # one mismatch on an empty display is final, whatever locator names it now
                            elif _v_empty_named and await _is_any_of(
                                active_page,
                                _step_locator(active_page, _v_loc, iframe_context)[1],
                                _v_mismatched,
                                iframe_context,
                            ):
                                _v_skip = "it judged this element a different one before"
                            else:
                                _v_skip = ""
                            if _v_skip:
                                logger.info(
                                    f"   🔎 Element verifier not asked for {params.element_id}: "
                                    f"{_v_skip} (signal: element-verifier-not-asked)"
                                )
                                # that locator was already accepted: it ships as today
                                _v_refused, _v_cause = _v_point_only and not _v_accepted, _v_skip
                            else:
                                _v_target = _step_locator(active_page, _v_loc, iframe_context)[1]
                                _v_facts = (
                                    await element_verifier.read_group_facts(_v_target)
                                    if _judge_group
                                    else await element_verifier.read_element_facts(
                                        _v_target, own=_v_empty_named, around=_list_words
                                    )
                                )
                                _v_graphic = isinstance(_v_facts, dict) and "graphic" in _v_facts
                                for _v_try in (1, 2):
                                    _v = await element_verifier.verify_pick(
                                        verifier_llm,
                                        user_query,
                                        _v_spec["description"],
                                        "locate"
                                        if _v_spec.get("locate_only") is True
                                        else _v_spec["action"],
                                        _v_facts,
                                    )
                                    _v_why = " ".join(_v.reason.split()[:25])
                                    if (
                                        _judge_group
                                    ):  # the agent must not look for a group of the right size
                                        _v_why = re.sub(r"\d+", "#", _v_why)
                                    _v_said = f" — {_v_why}" if _v_why else ""
                                    logger.info(
                                        f"   🔎 Element verifier for {params.element_id}: {_v.verdict} "
                                        f"(prompt {_v.prompt_tokens} / completion {_v.completion_tokens} "
                                        f"tokens, {_v.seconds:.1f}s) on '{_v_loc}'{_v_said} "
                                        f"(signal: element-verifier-{_v.verdict})"
                                    )
                                    # A silent verifier is asked once more on a pick whose facts were
                                    # read (without facts verify_pick makes no model call); on a
                                    # judged locator too, so a read is not refused on one silence.
                                    if not (
                                        _v_facts
                                        and _v.verdict == "skipped"
                                        and _v_try == 1
                                        and (
                                            _v_graphic
                                            or _v_point_only
                                            or _v_in_scope
                                            or _judge_group
                                            or _v_loc in _v_mismatched
                                        )
                                    ):
                                        break
                                    if _v_graphic:
                                        logger.info(
                                            f"   🔎 Element verifier gave no answer on the picture of "
                                            f"{params.element_id} — asking once more "
                                            f"(signal: element-verifier-graphic-reask)"
                                        )
                                    else:
                                        logger.info(
                                            f"   🔎 Element verifier gave no answer on "
                                            f"{params.element_id} — asking once more "
                                            f"(signal: element-verifier-silent-reask)"
                                        )
                                _v_verdict = _v.verdict
                                if _v.verdict == "mismatch":
                                    _verifier_mismatches.setdefault(
                                        (params.element_id, _tab), set()
                                    ).add(_v_loc)
                                # a skip reason (timeout, error name) is no judgement
                                if _v.verdict == "skipped":
                                    _v_why = ""
                                # A wordless pick is judged on its picture alone: it ships only on a clear "match".
                                _v_unsure_graphic = _v_graphic and _v.verdict == "unsure"
                                _v_silent_graphic = _v_graphic and _v.verdict == "skipped"
                                if _v_point_only:
                                    _v_refused, _v_cause = (
                                        _v.verdict != "match",
                                        f"verdict {_v.verdict}",
                                    )
                                elif _v_unsure_graphic or _v_silent_graphic:
                                    _v_signal = "unsure" if _v_unsure_graphic else "skipped"
                                    logger.info(
                                        f"   ⛔ Element verifier could not confirm the picture of "
                                        f"{params.element_id} — refused like a mismatch "
                                        f"(signal: element-verifier-{_v_signal}-graphic-refused)"
                                    )
                                    _v_refused = True
                                # a locator judged a mismatch: the rule after the except decides
                                elif (
                                    _v.verdict == "skipped"
                                    and _v_facts
                                    and _v_in_scope
                                    and _v_loc not in _v_mismatched
                                ):
                                    # D6, a performed step silent twice: the agent's own words decide, only for
                                    # an element that holds no other control (a container's text holds every word).
                                    _v_detail = ""
                                    if not element_verifier.words_agree(
                                        params.expected_text, _v_facts
                                    ):
                                        _v_detail = "the words do not agree"
                                    else:
                                        try:
                                            _v_inner = await count_inner_controls(_v_target)
                                        except Exception:  # noqa: BLE001 — a count not read is not 0
                                            _v_inner = None
                                        if type(_v_inner) is not int:
                                            _v_detail = "the words agree but its inner controls could not be counted"
                                        elif _v_inner:
                                            _v_detail = f"the words agree but it holds {_v_inner} other controls"
                                            _v_why = f"it holds {_v_inner} other controls; point at the one the step means"
                                    _v_refused = bool(_v_detail)
                                    if _v_refused:
                                        logger.info(
                                            f"   ⛔ Element verifier gave no answer twice on {params.element_id}: "
                                            f"{_v_detail} — refused like a mismatch "
                                            f"(signal: element-verifier-silent-words-refused)"
                                        )
                                    else:
                                        logger.info(
                                            f"   ✅ Element verifier gave no answer twice on {params.element_id}, "
                                            f"but the words agree and it holds no other control — it ships "
                                            f"(signal: element-verifier-silent-words-agree)"
                                        )
                                else:
                                    _v_refused = _v.verdict == "mismatch"
                        except Exception as _v_err:  # noqa: BLE001 — the verifier must never drop a pick
                            if _v_point_only:  # ...that only the verifier could prove: refused
                                _v_refused, _v_why = True, ""
                                _v_cause = f"error {type(_v_err).__name__}"
                            else:
                                _v_refused = False
                                logger.warning(
                                    f"   Element verifier step skipped for {params.element_id} "
                                    f"({type(_v_err).__name__}) — no verdict"
                                )
                        # bs #114: a locator this element's verifier called a mismatch ships again only on an
                        # answer ("match", or "unsure": the facts cannot tell). Silence, no facts, an error or
                        # the verifier not asked never overrule it. Not counted (owner): the agent keeps
                        # looking. An accepted locator queried again (its click failed, say) still ships.
                        if (
                            not _v_refused
                            and not _v_accepted
                            and _v_verdict not in ("match", "unsure")
                            and _v_loc in _v_mismatched
                        ):
                            _v_refused, _v_uncounted = True, True
                            _v_why = (
                                "the verifier judged this same pick a different element earlier"
                            )
                            logger.info(
                                f"   ⛔ Element verifier gave no answer on {params.element_id}, but it "
                                f"judged '{_v_loc}' a different element earlier — refused "
                                f"(signal: element-verifier-silent-after-mismatch-refused)"
                            )
                        if _v_refused and _v_point_only:
                            logger.info(
                                f"   ⛔ Element verifier did not confirm the point-only pick of "
                                f"{params.element_id} ({_v_cause}) — refused like a mismatch "
                                f"(signal: element-verifier-point-only-refused)"
                            )
                        # A list named by its first item: the model's own address was set aside for its text
                        # alone, and the finder's pick by that text is no match. The address is asked about
                        # once. Only for a step that reads no value: one value never gets the box around it.
                        _v_missed = (
                            _v_refused and _v_verdict == "mismatch" and _prev_locator is None
                        )
                        # The pick may pass for the list. So a list with the pick among its items is asked about
                        # too, but not when the step or the user names the text, or the step counts the items ("the
                        # first search result"): then that one item is meant.
                        _v_item = (
                            not _v_refused
                            and _v_verdict in ("match", "unsure")
                            and not _ROW_PLACE_RE.search(_v_spec.get("description") or "")
                            and not element_verifier.words_agree(
                                params.expected_text,
                                {"text": _v_spec.get("description"), "title": user_query},
                            )
                        )
                        _v_listed = (_v_missed or _v_item) and _text_refused and _locate_only
                        _v_away = None  # what the agent's own address is held against
                        if _v_missed and _own_address and not _v_listed:
                            with contextlib.suppress(
                                Exception
                            ):  # gone or unreadable: not asked about
                                if params.element_index is None:
                                    _v_pick = _step_locator(
                                        active_page, best_locator, iframe_context
                                    )[1]
                                    _v_away = await _v_pick.element_handle(timeout=2000)
                                else:
                                    _v_away = await pointed_target(
                                        active_page, iframe_context, indexed, True, None
                                    )
                        # Any other read: the finder set the model's own address aside for the element at its number or
                        # point, and that is no match. An address around the refused pick, or around the numbered
                        # element, is asked about only when the step reads a list; one elsewhere only when no number,
                        # which names an element, speaks against it.
                        if (
                            (_v_listed or (_v_missed and _own_address and _v_away is not None))
                            and _by_name is not None
                            and _step_action in READ_ACTIONS
                            and _is_collection is False
                        ):
                            _v_list = names_a_list(_v_spec.get("description"))
                            _own_pick, _its_frame = await _by_name(
                                _missed,
                                by_text=False,
                                item=_step_locator(active_page, best_locator, iframe_context)[1]
                                if _v_item
                                else None,
                                refused=_v_away,
                                box_ok=_v_list,
                                other_ok=params.element_index is None,
                                # for a list the text sent may be the heading over it
                                text="" if _v_list and not _v_listed else _own_text,
                            )
                            if _own_pick.pop("named_match", False):
                                result, iframe_context = _own_pick, _its_frame
                                best_locator, _new_strong = result["best_locator"], True
                                _v_refused, _v_verdict = False, "match"
                        if _v_refused:
                            _v_why = _v_why or (
                                "the verifier judged it a different element"
                                if _v_verdict == "mismatch"
                                else "the verifier could not confirm it is the element the step means"
                            )
                            if _prev_locator is not None:
                                # only a "mismatch" is a judgement; any other refusal is unconfirmed
                                _v_judged = _v_verdict == "mismatch"
                                logger.info(
                                    f"   ⛔ Re-query for {params.element_id} picked an element "
                                    f"{'the verifier judged different' if _v_judged else 'that could not be confirmed'} "
                                    f"({best_locator}) — keeping "
                                    f"the validated locator {_prev_locator} "
                                    f"(signal: element-verifier-requery-kept)"
                                )
                                return ActionResult(
                                    extracted_content=(
                                        f"✅ Element {params.element_id} is already validated.\n"
                                        f"Locator: {_prev_locator}\n"
                                        f"{'The verifier judged the new pick a different element' if _v_judged else 'The new pick could not be confirmed'} "
                                        f"— the earlier validated locator stands. "
                                        f"Proceed to the next element."
                                    ),
                                    long_term_memory=_memory_line(
                                        params.element_id,
                                        _prev_locator,
                                        "not_applicable",
                                        "",
                                        _already_performed,
                                    )
                                    + _progress(params.element_id, again=True),
                                )
                            _v_n = _verifier_rejections.get(params.element_id, 0)
                            _v_meta = {
                                **result,
                                "found": False,
                                "best_locator": None,
                                "error": _v_why,
                            }
                            if not _v_uncounted:
                                _v_n += 1
                                _verifier_rejections[params.element_id] = _v_n
                                closed = _failed_call(params.element_id, _v_meta, wrong_pick=True)
                                if closed is not None:
                                    return closed
                            # No long_term_memory: browser-use 0.13.7 drops extracted_content when it is set.
                            if _v_n <= 1:  # an uncounted refusal may leave it at 0
                                retry_msg = (
                                    f"The element picked for '{params.element_id}' is not the "
                                    f"element the step means: {_v_why}. Point at the element the step "
                                    f"means and call find_unique_locator again with its element_index "
                                    f"or the coordinates of its centre. A screenshot of the current "
                                    f"page is attached to your next message (when available)."
                                )
                                if _v_uncounted and _v_spec.get("action") in _PERFORMED_ACTIONS:
                                    # no error below, so nothing else tells the agent the pick is not to be used
                                    retry_msg += " Do not perform this step's action on it."
                                logger.info(
                                    f"🔄 ELEMENT VERIFIER RETRY for {params.element_id}: {_v_why} "
                                    f"(signal: element-verifier-retry)"
                                )
                                _keep_vision_on(agent)
                                return ActionResult(
                                    extracted_content=retry_msg,
                                    # An error counts toward max_failures (5 in a row end the run); an
                                    # uncounted refusal can repeat without bound, so it carries none.
                                    error=None if _v_uncounted else retry_msg,
                                    is_done=False,
                                    metadata={**_v_meta, "include_screenshot": True},
                                )
                            final_msg = (
                                f"'{params.element_id}' was again not the element the step "
                                f"means ({_v_why}); it is recorded as NOT FOUND. Do not retry "
                                f"it — continue with the remaining elements."
                            )
                            if _v_spec["action"] in _PERFORMED_ACTIONS:
                                final_msg += " Do not perform this step's action yourself."
                            logger.info(
                                f"⛔ ELEMENT VERIFIER NOT FOUND for {params.element_id} after "
                                f"{_v_n} rejections (signal: element-verifier-not-found)"
                            )
                            # No error: browser-use counts an error result as an agent
                            # failure, and 5 in a row end the run (max_failures).
                            return ActionResult(
                                extracted_content=final_msg,
                                is_done=False,
                                metadata=_v_meta,
                            )

                    if _judge_group:
                        # not when the verifier called this same group a different one before, nor when a
                        # group this element was accepted with holds another number
                        _sure = (
                            _seen_sure
                            and _v_verdict == "match"
                            and best_locator
                            not in _verifier_mismatches.get((params.element_id, _tab), ())
                            and (
                                _prev_locator is None
                                or _page_counts.get(params.element_id, {}).get("page_count")
                                == _seen
                            )
                        )
                        _page_counts[params.element_id] = (
                            {"page_count": _seen, "page_count_sure": _sure} if _differs else {}
                        )
                        if _differs:
                            logger.info(
                                f"   🔢 {params.element_id}: the page holds another number of elements than "
                                f"the test expects, {'proven' if _sure else 'not sure'} "
                                f"(signal: page-count-differs)"
                            )
                    result.update(_page_counts.get(params.element_id, {}))

                    # ========================================
                    # COMPLETION TRACKING
                    # ========================================
                    # Record this element as done. Use the element_id as the dict key so
                    # repeated calls for the same element overwrite rather than double-count
                    # (downgrades excepted — blocked above).
                    if params.element_id not in _completed_elements:
                        _clicked.close()
                        await _own.found(
                            params.element_id, active_page, best_locator, iframe_context
                        )
                    elif (best_locator, _tab) != (
                        _completed_elements[params.element_id],
                        _completed_tabs[params.element_id],
                    ):
                        _clicked.replaced(params.element_id)
                    _completed_elements[params.element_id] = best_locator
                    _completed_tabs[params.element_id] = _tab
                    _completed_quality[params.element_id] = _new_strong
                    _failed_calls.pop(params.element_id, None)

                    # Determine whether every expected element has been processed.
                    # Guard: _total_expected == 0 means elements=None/[] was passed, so we
                    # never auto-terminate (original behaviour preserved).
                    all_elements_done = _all_done()

                    _acts = params.element_id in _element_specs and _holding.acts(params.element_id)
                    if _acts:  # the agent may have repaired it: it is not done twice
                        await _holding.is_open(params.element_id)

                    # F1: snapshot before an action / mark a read that the last action changed.
                    _f1_pending = None  # (element_id, html) to keep once the action is performed
                    _f1_spec_action = _element_specs.get(params.element_id, {}).get(
                        "action", "get_text"
                    )
                    # bs will attempt this action (the same test _do_interaction applies first)
                    _f1_acts = (
                        _f1_spec_action in _PERFORMED_ACTIONS
                        and params.element_id not in _performed_actions
                    )
                    _f1_html = None  # the page taken before the action, when one was
                    try:
                        _f1_action = _element_specs.get(params.element_id, {}).get(
                            "action", "get_text"
                        )
                        if _f1_action in READ_ACTIONS:
                            _snap_id = _last_action_snapshot["element_id"]
                            if (
                                _last_action_snapshot["html"]
                                and _snap_id
                                and _snap_id != params.element_id
                                and _last_action_snapshot["tab"] == _tab
                                and not iframe_context
                            ):
                                _f1_status = await read_changed_since(
                                    active_page, best_locator, _last_action_snapshot["html"]
                                )
                                if _f1_status == "changed":
                                    result["changed_by_action"] = _snap_id
                                    logger.info(
                                        f"   🔁 {params.element_id}: its value changed after {_snap_id} "
                                        f"(signal: read-changed-by-action)"
                                    )
                        elif (
                            _f1_action in _PERFORMED_ACTIONS
                            and params.element_id not in _performed_actions
                        ):
                            # The saved page is the page right before the LATEST action bs
                            # PERFORMED, or nothing: a later read is never compared with an
                            # older action's page. The new value stays provisional until
                            # _do_interaction reports it did not skip the action.
                            _read_remains = any(
                                spec.get("action") in READ_ACTIONS
                                and eid not in _completed_elements
                                for eid, spec in _element_specs.items()
                            )
                            _html = await snapshot_html(active_page) if _read_remains else None
                            if _read_remains:
                                _shown_before[_tab] = await keep_shown(
                                    active_page, _shown_before.get(_tab)
                                )
                            _f1_html = _html
                            _f1_pending = (
                                params.element_id if _html is not None else None,
                                _html,
                            )
                    except Exception as _f1_err:  # noqa: BLE001 — F1 must never break discovery
                        _f1_pending = None
                        _last_action_snapshot.update(element_id=None, html=None)
                        logger.warning(
                            f"   F1 read-change step skipped ({type(_f1_err).__name__}): {_f1_err}"
                        )

                    # F1 (came back): does this read's value return to an earlier one? Its own
                    # try block: a failure flags the read (the fail-safe) and never breaks discovery.
                    if _f1_spec_action in READ_ACTIONS:
                        try:
                            if params.element_id in _came_back_flagged:
                                _came_back = UNCHECKED  # flagged earlier: not recomputed
                            elif not (_kept := [html for tab, html in _kept_pages if tab == _tab]):
                                _came_back = NOT_CAME_BACK
                            elif iframe_context:
                                _came_back = UNCHECKED  # a read in a frame is not checked
                            else:
                                _came_back = await read_came_back(active_page, best_locator, _kept)
                        except Exception as _cb_err:  # noqa: BLE001 — never break discovery
                            _came_back = UNCHECKED
                            logger.warning(
                                f"   F1 came-back check skipped ({type(_cb_err).__name__}): {_cb_err}"
                            )
                        if _came_back != NOT_CAME_BACK:
                            # the same key for a real came-back and a fail-safe one; the log tells them apart
                            result["came_back"] = True
                            _came_back_flagged.add(params.element_id)
                            if _came_back == CAME_BACK:
                                logger.info(
                                    f"   ↩️ {params.element_id}: its value came back to an earlier "
                                    f"value (signal: read-came-back)"
                                )
                            else:
                                logger.info(
                                    f"   ↩️ {params.element_id}: its value could not be checked "
                                    f"against the earlier pages — treated as came back "
                                    f"(signal: read-came-back-unchecked)"
                                )

                    if _v_spec.get("wants_text"):
                        _said = await _message_text(
                            active_page,
                            _tab,
                            best_locator,
                            iframe_context,
                            _typed_values(_element_specs),
                            _secrets,
                            _kept_pages,
                        )
                        if _said:
                            result["page_text"] = _said
                        logger.info(
                            f"   💬 {params.element_id}: the words of the message are "
                            f"{'given to the test' if _said else 'not sure, not given'} "
                            f"(signal: message-text)"
                        )

                    if _v_spec.get("shows") and not secret_name(_v_spec["shows"], _secrets):
                        _instead = await _shown_text(
                            active_page, best_locator, iframe_context, _v_spec["shows"], _secrets
                        )
                        if _instead:
                            result.update(_instead)
                            logger.info(
                                f"   🧩 {params.element_id}: the element does not hold the planned text as it is, "
                                f"its {len(_instead['shown_text'])} characters are given (signal: shown-text)"
                            )

                    # Read before the step acts: a click may leave the page the locator is on.
                    _shipped = ""
                    if not secret_name(_v_spec.get("value", ""), _secrets):
                        _shipped = await _shipped_element(
                            active_page, best_locator, iframe_context, _secrets
                        )

                    # Reached only on locator-find success — best_locator is non-None by construction here.
                    # Unpack 4-tuple — action and value come from _do_interaction directly so this block
                    # never needs to re-read _element_specs. Single source of truth for action/value.
                    # The record tier's listed read candidates: the result's locator strings, in-frame, once each
                    _listed = [best_locator] + [
                        e.get("locator")
                        for e in result.get("all_locators") or []
                        if isinstance(e, dict)
                    ]
                    _record_out: dict = {
                        "read_listed": list(
                            dict.fromkeys(
                                strip_frame(s, iframe_context)
                                for s in _listed
                                if isinstance(s, str) and s
                            )
                        )
                    }
                    _name_the_tab(result, active_page)
                    _shown = None
                    if _f1_acts and _acts:
                        _target = _step_locator(active_page, best_locator, iframe_context)[1]
                        if _by := await _holding.holder(params.element_id, _target):
                            result["interaction_status"] = "held_back"
                            _line = await _holding.hold(params.element_id, _by)
                            _line += f" · validated = {best_locator}" + (
                                f" · next: {_following}"
                                if not _holding.rest() and (_following := _next_open())
                                else ""
                            )
                            return ActionResult(
                                extracted_content=_line,
                                long_term_memory=_line,
                                metadata=result,
                                is_done=_all_done(),
                            )
                        _shown = await _holding.before_try(params.element_id, _target)
                    elif _holding.holding and _f1_spec_action in READ_ACTIONS:
                        # what this page counts and says is not what the test will see after the held steps
                        for _key in (
                            "page_count",
                            "page_count_sure",
                            "page_text",
                            "shown_text",
                            "shown_tail",
                        ):
                            result.pop(_key, None)
                    _url_before = active_page.url
                    _watched = _f1_spec_action in EFFECT_ACTIONS
                    if _watched:
                        _tabs_before = browser_use_link.open_tabs(browser_session)
                        _before = await look_before(
                            active_page,
                            lambda s: _step_locator(active_page, s, iframe_context)[1],
                            best_locator,
                            hidden_input_of(result),
                        )
                    if _f1_acts:
                        _before_click.clear()
                    if _f1_acts and _f1_spec_action in ("click", "submit"):
                        await _clicked.before_click(
                            params.element_id, active_page, iframe_context, result
                        )
                        if any(
                            spec["shows"] and eid not in _completed_elements
                            for eid, spec in _element_specs.items()
                        ):
                            _before_click.update(
                                tab=_tab,
                                frame=iframe_context,
                                locator=best_locator,
                                text=await _document_text(active_page, iframe_context),
                            )
                    _types = _f1_acts and _f1_spec_action in ("input", "type")
                    _ours = _types and _element_specs[params.element_id]["enter_unasked"]
                    if _types:
                        if _ours:
                            _tabs_before = browser_use_link.open_tabs(browser_session)
                            _before = await look_before(active_page, lambda s: None)
                        await _own.about_to_type(params.element_id, active_page, iframe_context)
                    interaction_note, interaction_status, _action, _value = await _do_interaction(
                        browser_session,
                        active_page,
                        best_locator,
                        params.element_id,
                        _interaction_index,
                        _element_specs,
                        _performed_actions,
                        dropdown_framework=result.get("dropdown_framework") or "",
                        select_id=result.get("select_id") or None,
                        datepicker_framework=result.get("datepicker_framework") or "",
                        iframe_context=iframe_context,
                        secrets=_secrets,
                        record_out=_record_out,
                        refused_actions=_refused_actions,
                        hidden_input=hidden_input_of(result),
                    )
                    result["interaction_status"] = interaction_status
                    if _f1_acts and _acts:
                        _hidden = hidden_input_of(result)
                        await _holding.tried(
                            params.element_id,
                            interaction_status,
                            active_page,
                            _target,
                            _step_locator(active_page, _hidden, iframe_context)[1]
                            if _hidden
                            else None,
                            interaction_note.partition(" NOT performed: ")[2].partition(";")[0],
                            _shown,
                            _url_before,
                        )
                    all_elements_done = (
                        _all_done()
                    )  # a step that waited for this one may be free now
                    # The test needs the first above its click, and types or picks the others as the page took them.
                    for _key in ("hover_first", "typed_value", "chosen"):
                        if _record_out.get(_key):
                            result[_key] = _record_out[_key]
                    if (
                        _action == "select"
                        and interaction_status == "auto_ok"
                        and not _record_out.get("outcome")
                        and not secret_name(_value, _secrets)
                    ):
                        _label = await _picked_label(
                            active_page, best_locator, iframe_context, _value
                        )
                        if _without_secret(_label, _secrets) and _label != _value:
                            result["option_label"] = _label
                            logger.info(
                                f"   🏷️ {params.element_id}: the option picked for '{_value}' reads "
                                f"'{_label}' (signal: option-label)"
                            )
                    if _types and _action in ("input", "type") and interaction_status == "auto_ok":
                        await _own.typed(
                            params.element_id, active_page, best_locator, iframe_context
                        )
                    _effect = ""  # for the model: a change that was seen, never "nothing changed"
                    if _ours and (_sent := await _own.send(params.element_id)):
                        _element_specs[params.element_id]["then"] = []
                        if _sent == "clicked":
                            await _wait_for_page_stability(active_page)
                            _moved = await seen_after(
                                active_page, _before, lambda text: _without_secret(text, _secrets)
                            )
                            _effect = " · then the button beside it was clicked" + _moved[0]
                            for _ in range(6 if "new tab" in _moved[0] else 0):
                                if browser_use_link.open_tabs(browser_session) != _tabs_before:
                                    break
                                await asyncio.sleep(0.05)
                            _note_the_opener(
                                browser_session, active_page, _tabs_before, params.element_id
                            )
                    if _watched and interaction_status in ("auto_ok", "auto_partial"):
                        # Playwright's click, unlike browser-use's, does not wait for the tab a link opens
                        for _ in range(6 if _tabs_before and _interaction_index is None else 0):
                            if browser_use_link.open_tabs(browser_session) != _tabs_before:
                                break
                            await asyncio.sleep(0.05)
                        _effect, _effect_log = await seen_after(
                            active_page, _before, lambda text: _without_secret(text, _secrets)
                        )
                        logger.info(
                            f"   👣 {params.element_id}: {_action} performed: {_effect_log} "
                            f"(signal: step-effect)"
                        )
                        _note_the_opener(
                            browser_session, active_page, _tabs_before, params.element_id
                        )
                    if _record_out.get("outcome"):
                        _rt_root, _rt_loc = _step_locator(active_page, best_locator, iframe_context)
                        await apply_record_result(
                            result, _record_out, _rt_root, _rt_loc, iframe_context
                        )
                        if "option_locator" in result:
                            logger.info(
                                f"   record_tier=read_locator set element={params.element_id} "
                                f"source={_record_out.get('read_source')}"
                                if result.get("read_locator")
                                else f"   record_tier=read_locator none element={params.element_id}"
                            )
                            if _record_out.get("read_refused"):
                                logger.info(
                                    f"   record_tier=read_locator refused_replaced "
                                    f"element={params.element_id}"
                                )
                    if result.get("record_tier"):
                        # The list proves the option is absent / disabled: NOT FOUND, final. Like the
                        # verifier's NOT FOUND: no error (browser-use counts one as an agent failure) and
                        # no long_term_memory (it would drop this message). It closes the element at once:
                        # workflow.py drops whatever a later call finds (_refusal_stands).
                        _completed_elements.pop(params.element_id, None)
                        _completed_quality.pop(params.element_id, None)
                        _given_up[params.element_id] = (
                            f"'{params.element_id}': {result['error']}; it is recorded as NOT "
                            f"FOUND. Do not retry it or select it yourself — move to the next "
                            f"element."
                        )
                        return _closed_reply(params.element_id, result)
                    if _f1_acts and interaction_status != "not_applicable":
                        _kept_pages.append((_tab, _f1_html))  # None = a gap: no page kept
                    if _f1_pending is not None and interaction_status != "not_applicable":
                        try:  # F1 must never break discovery
                            _last_action_snapshot.update(
                                element_id=_f1_pending[0], html=_f1_pending[1], tab=_tab
                            )
                        except Exception as _f1_err:  # noqa: BLE001
                            logger.warning(
                                f"   F1 read-change step skipped ({type(_f1_err).__name__}): {_f1_err}"
                            )
                    _idx = _interaction_index

                    # Build display_note for the success message.
                    # On auto_failed with element_index: name the exact browser-use native action + index.
                    # On auto_failed without element_index: provide the validated locator.
                    # On success/not_applicable: pass interaction_note through unchanged.
                    if interaction_status == "auto_failed":
                        if _action in ("click", "submit"):
                            if _idx is not None:
                                display_note = (
                                    f"\n⚠️ Automated click failed — all strategies exhausted. "
                                    f"FALLBACK REQUIRED: Call click(index={_idx}). "
                                    f"After clicking, wait for page updates — this may navigate to a new page."
                                )
                            else:
                                display_note = (
                                    f"\n⚠️ Automated click failed — all strategies exhausted. "
                                    f"Validated locator: {best_locator} | Action required: click. "
                                    f"Assess the current page state and use any available browser-use action "
                                    f"to complete this click. If no available action can complete it, proceed "
                                    f"to the next element — Robot Framework will handle it at execution time."
                                )
                        elif _action in ("input", "type", "select") and (
                            _secret := secret_name(_value, _secrets)
                        ):
                            # D18: no fallback call, no placeholder. browser-use 0.13.7 drops this note
                            # (long_term_memory is set); it shows only in its Final Result log line.
                            _verb, _does = (
                                ("select", "selects") if _action == "select" else ("input", "types")
                            )
                            display_note = (
                                f"\n⚠️ Automated {_verb} of <{_secret}> failed — all strategies "
                                f"exhausted. Do not {_verb} it yourself; proceed to the next "
                                f"element — Robot Framework {_does} it at execution time."
                            )
                        elif _action in ("input", "type"):
                            if _idx is not None:
                                display_note = (
                                    f"\n⚠️ Automated input failed — all strategies exhausted. "
                                    f'FALLBACK REQUIRED: Call input(index={_idx}, text="{_value}").'
                                )
                            else:
                                display_note = (
                                    f"\n⚠️ Automated input failed — all strategies exhausted. "
                                    f'Validated locator: {best_locator} | Action required: input "{_value}". '
                                    f"Assess the current page state and use any available browser-use action "
                                    f"to type this value. If no available action can complete it, proceed "
                                    f"to the next element — Robot Framework will handle it at execution time."
                                )
                        elif _action == "select":
                            if _idx is not None:
                                display_note = (
                                    f"\n⚠️ Automated select failed — all strategies exhausted. "
                                    f'FALLBACK REQUIRED: Call select_dropdown(index={_idx}, text="{_value}").'
                                )
                            else:
                                display_note = (
                                    f"\n⚠️ Automated select failed — all strategies exhausted. "
                                    f'Validated locator: {best_locator} | Action required: select "{_value}". '
                                    f"Assess the current page state and use any available browser-use action "
                                    f"to select this option. If no available action can complete it, proceed "
                                    f"to the next element — Robot Framework will handle it at execution time."
                                )
                        else:
                            display_note = interaction_note  # says why (_not_performed)
                    else:
                        display_note = (
                            interaction_note  # ✅ message, empty string, or "not_applicable"
                        )

                    # Interactions are now performed inside _do_interaction (see Change C above).
                    # SEQUENTIAL_PROCESSING_RULES no longer owns interaction execution.
                    if all_elements_done:
                        elements_found_json = json.dumps(
                            [
                                {
                                    "element_id": eid,
                                    "best_locator": loc,
                                    "found": True,
                                    "validated": True,
                                    "count": 1,
                                }
                                for eid, loc in _completed_elements.items()
                            ]
                        )
                        _lost = sorted(_expected_element_ids.difference(_completed_elements))
                        _all_line = (
                            f"All {_total_expected} elements done, not found: {', '.join(_lost)}."
                            if _lost
                            else f"All {_total_expected} locators found."
                        )
                        success_msg = (
                            f"✅ LOCATOR VALIDATED BY PLAYWRIGHT\n"
                            f"Element: {params.element_id}\n"
                            f"Locator: {best_locator}"
                            f"{display_note}\n"
                            f"{_all_line} "
                            f'Call done() with: {{"elements_found": {elements_found_json}}}'
                        )
                    else:
                        success_msg = (
                            f"✅ LOCATOR VALIDATED BY PLAYWRIGHT\n"
                            f"Element: {params.element_id}\n"
                            f"Locator: {best_locator}"
                            f"{display_note}\n"
                            + (
                                f"Now {', then '.join(_steps)}: the test does it next. Then proceed "
                                f"to the next element."
                                if (_steps := _todo(params.element_id))
                                else "Proceed to the next element."
                            )
                        )
                    # long_term_memory is the ONLY channel that survives here —
                    # browser-use discards extracted_content whenever it is set — so
                    # the interaction outcome rides along with the locator. See
                    # _memory_line for why this does not reopen the cf99834 rule.
                    long_term = _memory_line(
                        params.element_id,
                        best_locator,
                        interaction_status,
                        _action,
                        params.element_id in _performed_actions,
                        interaction_note.partition(" NOT performed")[2],  # _not_performed's reason
                    )
                    long_term += _effect + _progress(
                        params.element_id, again=_prev_locator is not None and not _f1_acts
                    )

                    logger.info(f"✅ Custom action succeeded: {best_locator}")
                    if _shipped:
                        logger.info(
                            f"   📦 SHIPPED ELEMENT {params.element_id}: {_shipped} "
                            f"(signal: shipped-element)"
                        )
                    logger.info(
                        f"   Completion: {len(_completed_elements)}/{_total_expected} all_done={all_elements_done}"
                    )

                    # Log if this was a fallback success (no element_index provided)
                    if element_index_was_none:
                        logger.info("")
                        logger.info(f"{'=' * 80}")
                        logger.info("✅ FALLBACK SUCCESS: Locator found WITHOUT element_index")
                        logger.info(f"{'=' * 80}")
                        logger.info(f"   Element: {params.element_id}")
                        logger.info(f"   Locator: {best_locator}")
                        logger.info(f"   Method: {validation_method} (no LLM retry needed)")
                        logger.info(f"{'=' * 80}")
                        logger.info("")

                    # a shipped pick: the actions queued after this call run as before. Not behind a typing whose
                    # Enter may still be the agent's to press, or that opened another page (``_ours``).
                    _own_action.terminates_sequence = bool(_ours)
                    action_result = ActionResult(
                        extracted_content=success_msg,
                        long_term_memory=long_term,
                        metadata=result,
                        is_done=all_elements_done,
                    )

                else:
                    # Error message for agent - CLEAR about failure
                    fallback_error = (
                        _without_secret(result.get("error"), _secrets)
                        or "Could not find unique locator"
                    )
                    logger.error(f"❌ Custom action failed: {fallback_error}")
                    fallback_error = _in_tool_unit(fallback_error, viewport_w, viewport_h)
                    _said_now = (params.expected_text or "").strip()
                    if _step_action == "get_text" and _said_now:
                        _said_texts[params.element_id] = _said_now
                    closed = _failed_call(
                        params.element_id, result, wrong_pick=bool(result.get("identity_unproven"))
                    )
                    if closed is not None:
                        return closed

                    # bs #72: a refusal for naming no element is counted per element_id;
                    # from the second one on the element is reported NOT FOUND (no retry).
                    _no_evidence = result.get("evidence") == "none"
                    _no_evidence_again = False
                    if _no_evidence:
                        _no_evidence_n = _no_evidence_attempts.get(params.element_id, 0) + 1
                        _no_evidence_attempts[params.element_id] = _no_evidence_n
                        _no_evidence_again = _no_evidence_n > 1

                    # ========================================
                    # RETRY (what the reply asks for depends on why the call failed)
                    # ========================================
                    # Without an element_index the reply asks for the element's OWN number,
                    # or its centre and exact text: text that shows no number has none.
                    _read_unconfirmed = result.get("read_address_unconfirmed")
                    if _no_evidence_again:
                        final_msg = (
                            f"'{params.element_id}' named no element again (no element_index "
                            f"matched and no expected_text was given); it is recorded as NOT "
                            f"FOUND. Do not retry it — continue with the remaining elements."
                        )
                        logger.info(
                            f"⛔ NO EVIDENCE NOT FOUND for {params.element_id} after {_no_evidence_n} attempts "
                            f"(signal: no-evidence-not-found)"
                        )
                        action_result = ActionResult(
                            extracted_content=final_msg,
                            is_done=False,
                            metadata=result,
                        )
                    elif _read_unconfirmed:
                        _n = _read_address_attempts.get(params.element_id, 0) + 1
                        _read_address_attempts[params.element_id] = _n
                        if _n == 1:
                            retry_msg = (
                                f"Could not confirm '{params.element_id}': {_read_unconfirmed}. "
                                f"Point at the element itself — its own text must be the text you read — "
                                f"and call find_unique_locator again with its element_index or the "
                                f"coordinates of its centre. A screenshot of the current page is attached "
                                f"to your next message (when available)."
                            )
                            logger.info(
                                f"🔄 READ ADDRESS RETRY for {params.element_id}: {_read_unconfirmed} "
                                f"(signal: read-address-retry)"
                            )
                            _keep_vision_on(agent)
                            action_result = ActionResult(
                                extracted_content=retry_msg,
                                error=retry_msg,
                                is_done=False,
                                metadata={**result, "include_screenshot": True},
                            )
                        else:
                            final_msg = (
                                f"'{params.element_id}' could not be confirmed again ({_read_unconfirmed}); "
                                f"it is recorded as NOT FOUND. Do not retry it — continue with the "
                                f"remaining elements."
                            )
                            logger.info(
                                f"⛔ READ ADDRESS NOT FOUND for {params.element_id} after {_n} attempts "
                                f"(signal: read-address-not-found)"
                            )
                            action_result = ActionResult(
                                extracted_content=final_msg,
                                is_done=False,
                                metadata=result,
                            )
                    elif result.get("identity_unproven"):
                        # Point-then-prove D3: the locator missed the pointed element.
                        _why = _in_tool_unit(result["identity_unproven"], viewport_w, viewport_h)
                        if result.get("row_box_pick"):  # counted apart: each kind has its one retry
                            _told = _row_box_picks.setdefault(params.element_id, [])
                            _told.append(result["row_box_pick"])
                            _n = len(_told)
                        else:
                            _n = _identity_attempts.get(params.element_id, 0) + 1
                            _identity_attempts[params.element_id] = _n
                        if _n == 1:
                            retry_msg = (
                                f"{fallback_error} Point at the element itself and call "
                                f"find_unique_locator again with its element_index or the "
                                f"coordinates of its centre. A screenshot is attached to your "
                                f"next message."
                            )
                            logger.info(
                                f"🔄 IDENTITY RETRY for {params.element_id}: {_why} "
                                f"(signal: identity-retry)"
                            )
                            _keep_vision_on(agent)
                            action_result = ActionResult(
                                extracted_content=retry_msg,
                                error=retry_msg,
                                is_done=False,
                                metadata={**result, "include_screenshot": True},
                            )
                        else:
                            final_msg = (
                                f"'{params.element_id}' was again not the element you pointed at "
                                f"({_why}); it is recorded as NOT FOUND. Do not retry it — continue "
                                f"with the remaining elements. Do not perform this step's action "
                                f"yourself."
                            )
                            logger.info(
                                f"⛔ IDENTITY NOT FOUND for {params.element_id} after {_n} attempts "
                                f"(signal: identity-not-found)"
                            )
                            # No error: browser-use ends a run after 5 error results in a row.
                            action_result = ActionResult(
                                extracted_content=final_msg,
                                is_done=False,
                                metadata=result,
                            )
                    elif element_index_was_none:
                        # bs #91: the scaled point failed; the agent may have sent page pixels.
                        unit_hint = ""
                        _landed_on = result.get("landed_on")
                        # a grid place cannot lie there: the agent sent pixels
                        _off_page = max(params.x, params.y) > 1000
                        if (
                            (_no_evidence or _landed_on or _off_page)
                            and not confirmed_coords
                            and _pixel_point(params, scaled_x, scaled_y, viewport_w, viewport_h)
                            is not None
                        ):
                            unit_hint = _unit_hint(
                                params, scaled_x, scaled_y, viewport_w, viewport_h, _landed_on
                            )
                            _outcome = "is off the page" if _off_page else "not checked"
                            if _landed_on:
                                _outcome = f"landed on {_landed_on}"
                            logger.info(
                                f"📐 COORDINATE UNIT HINT for {params.element_id}: ({params.x}, {params.y}) → "
                                f"({scaled_x}, {scaled_y}) {_outcome} (signal: coordinate-unit-hint)"
                            )
                        retry_msg = (
                            f"{_number_note}No locator for '{params.element_id}': {fallback_error}. "
                            f"A screenshot of the current page is attached to your next "
                            f"message (when available) — re-examine it together with the "
                            f"DOM state and find the element described as "
                            f"'{params.element_description}'. "
                            f"If the element itself shows a [number], send it as element_index. "
                            f"If not, send its centre on the screenshot as x, y and its exact "
                            f"visible text as expected_text. Never use another element's number."
                            f"{unit_hint}"
                        )
                        logger.info("")
                        logger.info(f"{'=' * 80}")
                        logger.info(
                            "🔄 RETRY TRIGGERED: element_index was None and fallback failed"
                        )
                        logger.info(f"{'=' * 80}")
                        logger.info(f"   Element: {params.element_id}")
                        logger.info(f"   Description: {params.element_description}")
                        logger.info(f"   Fallback failure reason: {fallback_error}")
                        logger.info("   Action: Requesting LLM to retry")
                        logger.info(f"{'=' * 80}")
                        logger.info("")
                        # A1-INLINE escalation: metadata={'include_screenshot': True}
                        # makes browser-use attach the current screenshot to the
                        # NEXT LLM call (message_manager/service.py:450-470) —
                        # vision-off runs get sight at the moment of failure,
                        # same run, same page state.
                        #
                        # The engine's failure payload rides along: workflow.py
                        # drops rejected payloads out of its results list, so
                        # this is its only channel for WHY an element has no
                        # locator. metadata is observability-only in browser-use
                        # (read for include_screenshot, never sent to the model),
                        # so carrying it costs nothing.
                        _keep_vision_on(agent)
                        action_result = ActionResult(
                            extracted_content=retry_msg,
                            error=retry_msg,
                            metadata={**result, "include_screenshot": True},
                        )
                    else:
                        # element_index WAS provided but still failed
                        _keep_vision_on(agent)
                        _what = f"Element [{params.element_index}] is not in the DOM list now."
                        if indexed is not None:
                            _text = _without_secret(indexed.get("textContent"), _secrets)
                            _text = " ".join(_text.split())[:40]
                            _what = (
                                f"Element [{params.element_index}] is <{indexed['tagName']}>"
                                + (f" showing '{_text}'." if _text else ".")
                            )
                        action_result = ActionResult(
                            # browser-use cuts an error to its first and last 100 characters
                            extracted_content=(
                                f"{_what} It gave no locator for '{params.element_id}': "
                                f"{fallback_error}. If it is not the element you mean, leave "
                                f"element_index out: send the right element's centre on the "
                                f"screenshot and its exact visible text."
                            ),
                            error=(
                                f"FAILED: Could not find unique locator for {params.element_id}. "
                                f"Error: {fallback_error}. A screenshot of the current page is "
                                f"attached to your next message (when available) — re-examine "
                                f"it and point at the element in it."
                            ),
                            is_done=False,  # Let agent try again with different approach
                            metadata={**result, "include_screenshot": True},
                        )

                return action_result

            except _PlaywrightConnectionError as e:
                # _PlaywrightConnectionError from _ensure_playwright means the browser
                # connection is dead (stale CDP or failed fresh connect). Surface as
                # is_done=True so the agent stops immediately rather than burning steps
                # retrying against a permanently unavailable browser.
                error_msg = f"Error in find_unique_locator custom action: {str(e)}"
                logger.error(f"❌ {error_msg}", exc_info=True)
                return ActionResult(error=error_msg, is_done=True)
            except Exception as e:
                error_msg = f"Error in find_unique_locator custom action: {str(e)}"
                logger.error(f"❌ {error_msg}", exc_info=True)
                return ActionResult(error=error_msg)

        # Expose teardown so the workflow finally block can close the shared connection.
        agent._pw_teardown = _teardown_playwright

        logger.info("✅ Custom action 'find_unique_locator' registered successfully")
        logger.info(
            "   Agent can now call: find_unique_locator(x, y, element_id, element_description, expected_text, candidate_locator, element_index, is_collection)"
        )
        return True

    except Exception as e:
        # The caller ends the run: without this action no element can be looked up
        logger.error(f"❌ Failed to register custom actions: {str(e)}")
        logger.error("   Stack trace:", exc_info=True)
        return False
