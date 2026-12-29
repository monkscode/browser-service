"""
Smart Locator Finder
====================

Deterministic locator extraction using multiple strategies.
Given coordinates, systematically tries different approaches to find unique locators.
"""

import logging
import math
import re
from typing import Any, Optional

from browser_service.locators.action_fit import FIT_READ_TIMEOUT_MS, check_action_fit
from browser_service.locators.css_tokens import css_attr, css_class, css_id, quote_value, robot_safe
from browser_service.locators.frame_locator import (
    add_frame,
    apply_frame_to_result,
    frame_element,
    strip_frame,
)
from browser_service.locators.hidden_value import (
    HIDES_TEXT_JS,
    HIDES_VALUE_JS,
    hides_value,
    node_hides_value,
    node_text,
)
from browser_service.locators.read_target import OWN_TEXT_JS, _unique_same, own_texts_match
from browser_service.locators.stability import (
    PLACE_WORDS,
    POSITIONAL,
    STABLE,
    VOLATILE,
    classify_locator,
    is_dynamic_text,
    is_positional_locator,
    score_stability,
    stability_rank,
)

logger = logging.getLogger(__name__)

# bs #72: the refusal for a call that names no element (agent/actions.py uses it too).
NO_EVIDENCE_ERROR = (
    "No element evidence: no element_index matched an element and no expected_text "
    "was given, so nothing was checked. Send the element's index, or its visible "
    "text as expected_text."
)

# Configuration Constants
# These values control the behavior of locator finding strategies

# Text validation thresholds
MIN_TEXT_LENGTH = 2  # Minimum text length to use for text-based locators
MAX_TEXT_DISPLAY_LENGTH = 50  # Maximum text length to display in logs (for actual text)
MAX_TEXT_CONTENT_LENGTH = 100  # Maximum text content to extract from elements

# Locator priorities (lower = better)
PRIORITY_ID = 1  # Native ID attribute
PRIORITY_TEST_ID = 2  # data-testid, data-test, data-qa
PRIORITY_NAME = 3  # name attribute
PRIORITY_ARIA_LABEL = 4  # aria-label
PRIORITY_PLACEHOLDER = 5  # placeholder, title
PRIORITY_TEXT = 6  # Visible text content
PRIORITY_ROLE = 7  # ARIA role with name
PRIORITY_CSS_PARENT_ID = 8  # CSS with parent ID context
PRIORITY_CSS_NTH_CHILD = 9  # CSS with nth-child
PRIORITY_CSS_CLASS = 10  # Simple CSS class
PRIORITY_XPATH_PARENT_ID = 11  # XPath with parent ID
PRIORITY_XPATH_PARENT_CLASS = 12  # XPath with parent class and position
PRIORITY_XPATH_TEXT = 13  # XPath with text content
PRIORITY_XPATH_TITLE = 14  # XPath with title
PRIORITY_XPATH_HREF = 15  # XPath with href (for links)
PRIORITY_XPATH_CLASS_POSITION = 16  # XPath with class and position
PRIORITY_XPATH_MULTI_ATTR = 17  # XPath with multiple attributes
PRIORITY_XPATH_FIRST_OF_CLASS = 18  # XPath - first element with class

# Dropdown detection patterns for coordinate-based validation
DROPDOWN_CSS_PATTERNS = [
    "k-multiselect",
    "k-dropdown",
    "k-combobox",  # Kendo UI
    "select2",
    "chosen",  # jQuery plugins
    "MuiSelect",
    "MuiAutocomplete",  # Material-UI
    "react-select",
    "ng-select",  # React/Angular
    "ts-wrapper",
    "ts-control",  # Tom Select
]

DROPDOWN_KEYWORDS = ["dropdown", "select", "combobox", "multiselect", "picker", "chooser"]

# Max distance (px) between browser-use coordinates and an element's center
# for the element to count as "the one the vision model saw". Shared by
# multi-match disambiguation and the text-singleton identity check (A5).
COORD_DISTANCE_THRESHOLD = 100


def is_dropdown_element(element_data: dict, element_description: Optional[str] = None) -> bool:
    """
    Multi-layered dropdown detection using all available signals.

    Priority order (most reliable first):
    1. Keyword from Test Planner (e.g., "Select Options By")
    2. Element description contains dropdown keywords
    3. ARIA role (combobox, listbox)
    4. Native <select> tag
    5. CSS class patterns (framework-specific)

    Args:
        element_data: Dict with element attributes from browser-use DOM
        element_description: Human-readable description of the element

    Returns:
        True if element appears to be a dropdown/select component
    """
    # Priority 1: Element description contains dropdown keywords
    if element_description:
        desc = element_description.lower()
        if any(kw in desc for kw in DROPDOWN_KEYWORDS):
            logger.debug(f"🔽 Dropdown detected via description: '{element_description}'")
            return True

    # Priority 2: ARIA role (accessibility standard)
    role = element_data.get("role", "").lower() if element_data else ""
    if role in ("combobox", "listbox"):
        logger.debug(f"🔽 Dropdown detected via ARIA role: '{role}'")
        return True

    # Priority 3: Native <select> tag
    tag = element_data.get("tagName", "").lower() if element_data else ""
    if tag == "select":
        logger.debug("🔽 Dropdown detected via <select> tag")
        return True

    # Priority 4: CSS class patterns (framework-specific)
    classes = element_data.get("className", "").lower() if element_data else ""
    for pattern in DROPDOWN_CSS_PATTERNS:
        if pattern.lower() in classes:
            logger.debug(f"🔽 Dropdown detected via CSS class pattern: '{pattern}'")
            return True

    return False


async def _validate_by_coordinates(
    page, locator: str, expected_coords: tuple, tolerance: int = 50
) -> tuple[bool, str]:
    """
    Validate locator by checking if element is at expected coordinates.

    This is used as an alternative to text-based validation for dropdowns
    where the visible text may not be in the input element itself.

    Args:
        page: Playwright page object (can be page or frame)
        locator: The locator string to validate
        expected_coords: Tuple of (x, y) coordinates from browser-use
        tolerance: Maximum pixel distance for coordinate match (default 50px)

    Returns:
        Tuple of (is_match: bool, reason: str)
    """
    try:
        element = page.locator(locator)
        count = await element.count()

        if count != 1:
            return False, f"not_unique (count={count})"

        box = await element.bounding_box()
        if not box:
            return False, "no_bounding_box"

        # Calculate center of element
        center_x = box["x"] + box["width"] / 2
        center_y = box["y"] + box["height"] / 2

        # Calculate distance from expected coordinates
        dx = abs(center_x - expected_coords[0])
        dy = abs(center_y - expected_coords[1])

        if dx < tolerance and dy < tolerance:
            logger.info(
                f"   ✅ Coordinate validation PASSED: locator at ({center_x:.0f}, {center_y:.0f}), expected {expected_coords}, delta=({dx:.0f}, {dy:.0f})"
            )
            return True, "coordinate_match"
        else:
            logger.warning(
                f"   ⚠️ Coordinate validation FAILED: locator at ({center_x:.0f}, {center_y:.0f}), expected {expected_coords}, delta=({dx:.0f}, {dy:.0f})"
            )
            return False, f"coord_mismatch: delta=({dx:.0f}, {dy:.0f})"

    except Exception as e:
        logger.warning(f"   ⚠️ Coordinate validation error: {e}")
        return False, f"error: {e}"


async def _shorten_xpath(page, full_xpath: str) -> tuple[str, bool]:
    """
    Find shortest unique suffix of xpath.

    Progressively shortens the xpath from left to right until finding
    the shortest suffix that still uniquely identifies the element.

    Args:
        page: Playwright page or frame_locator context
        full_xpath: Full xpath string (with or without 'xpath=' prefix)

    Returns:
        Tuple of (shortened_xpath, was_shortened)
    """
    # Remove leading 'xpath=' if present and normalize
    xpath = full_xpath.replace("xpath=", "")
    if xpath.startswith("/html"):
        xpath = xpath[1:]  # Remove leading /

    parts = xpath.split("/")

    # Need at least 2 parts to shorten
    if len(parts) < 3:
        return full_xpath, False

    # Try progressively shorter suffixes (right to left)
    # Start from 2nd-to-last segment and work backwards
    for start in range(len(parts) - 2, 0, -1):
        suffix = "//" + "/".join(parts[start:])
        try:
            count = await page.locator(f"xpath={suffix}").count()
            if count == 1:
                logger.info(f"   ✂️ Shortened xpath: {full_xpath} → {suffix}")
                return f"xpath={suffix}", True
        except Exception:
            continue

    logger.debug("   ⚠️ Could not shorten xpath (no unique suffix found)")
    return full_xpath if full_xpath.startswith("xpath=") else f"xpath={full_xpath}", False


def _generate_attribute_css(element_data: dict) -> list[dict]:
    """
    Generate CSS locators from element attributes when no direct locators are available.

    This is used as an alternative to long xpaths - tries to create stable
    CSS locators using role, type, and class attributes.

    Args:
        element_data: Dict with element attributes from browser-use DOM

    Returns:
        List of candidate locator dicts with 'locator', 'priority', 'strategy' keys
    """
    candidates = []
    tag = element_data.get("tagName", "").lower()
    role = element_data.get("role", "")
    classes = element_data.get("className", "")
    input_type = element_data.get("type", "")

    # Priority A: role attribute (very stable for accessibility)
    if role:
        locator = f'{tag}[role="{role}"]' if tag else f'[role="{role}"]'
        candidates.append(
            {
                "locator": locator,
                "type": "role-css",
                "priority": 12,  # New priority slot
                "strategy": f"Role-based CSS ({role})",
                "stability": STABLE,
            }
        )
        logger.debug(f"   📋 Generated role-based CSS: {locator}")

    # Priority B: type attribute for inputs
    if tag == "input" and input_type:
        locator = f'input[type="{input_type}"]'
        candidates.append(
            {
                "locator": locator,
                "type": "type-css",
                "priority": 13,
                "strategy": f"Input type CSS ({input_type})",
                "stability": STABLE,
            }
        )
        logger.debug(f"   📋 Generated type-based CSS: {locator}")

    # Priority C: Semantic class (if class contains meaningful patterns)
    if classes:
        semantic_patterns = ["input", "select", "dropdown", "combo", "multiselect", "picker"]
        for cls in classes.split():
            if any(p in cls.lower() for p in semantic_patterns):
                locator = css_class(cls)
                if not locator:
                    continue  # Skip invalid class names
                candidates.append(
                    {
                        "locator": locator,
                        "type": "class-css",
                        "priority": 14,
                        "strategy": f"Semantic class CSS (.{cls})",
                        "stability": score_stability("class", cls),
                    }
                )
                logger.debug(f"   📋 Generated semantic class CSS: {locator}")
                break  # Use only the first semantic class

    return candidates


# ========================================
# SHADOW DOM SUPPORT
# ========================================
# These JavaScript snippets handle Shadow DOM traversal for element detection.
# The helper function is defined once and embedded into each snippet to avoid
# duplication while maintaining self-contained JavaScript execution.

# Shared Shadow DOM traversal helper - embedded into each JS snippet
# This function recursively pierces through shadow roots to find the actual
# element at coordinates. Supports Material UI, Salesforce Lightning, etc.
_SHADOW_DOM_HELPER_JS = """
    function getElementFromPointWithShadow(root, x, y) {
        let element = root.elementFromPoint(x, y);
        if (!element) return null;
        
        // Recursively traverse through shadow roots
        while (element && element.shadowRoot) {
            const shadowElement = element.shadowRoot.elementFromPoint(x, y);
            if (shadowElement && shadowElement !== element) {
                element = shadowElement;
            } else {
                break;
            }
        }
        return element;
    }
"""

# Check if element exists at coordinates (returns boolean)
SHADOW_DOM_ELEMENT_FROM_POINT_JS = f"""
(args) => {{
    const {{x, y}} = args;
    {_SHADOW_DOM_HELPER_JS}
    return getElementFromPointWithShadow(document, x, y) ? true : false;
}}
"""

# Get tag name of element at coordinates (returns string or null)
SHADOW_DOM_TAG_NAME_JS = f"""
(args) => {{
    const {{x, y}} = args;
    {_SHADOW_DOM_HELPER_JS}
    const el = getElementFromPointWithShadow(document, x, y);
    return el ? el.tagName.toLowerCase() : null;
}}
"""

# Get full element data at coordinates (returns object or null)
SHADOW_DOM_ELEMENT_DATA_JS = f"""
(args) => {{
    const {{x, y}} = args;
    {_SHADOW_DOM_HELPER_JS}
    const el = getElementFromPointWithShadow(document, x, y);
    if (!el) return null;
    
    // Get text content, preferring innerText (visible text) over textContent
    let textContent = '';
    try {{
        textContent = (el.innerText || el.textContent || '').trim().substring(0, 100);
    }} catch (e) {{
        textContent = '';
    }}
    
    // Get element's bounding rect for coordinates
    const rect = el.getBoundingClientRect();
    
    return {{
        tagName: el.tagName.toLowerCase(),
        id: el.id || '',
        className: el.className || '',
        name: el.getAttribute('name') || '',
        placeholder: el.getAttribute('placeholder') || '',
        ariaLabel: el.getAttribute('aria-label') || '',
        dataTestId: el.getAttribute('data-testid') || el.getAttribute('data-test') || el.getAttribute('data-qa') || '',
        href: el.getAttribute('href') || '',
        type: el.getAttribute('type') || '',
        role: el.getAttribute('role') || '',
        title: el.getAttribute('title') || '',
        textContent: textContent,
        isInShadowDom: el.getRootNode() !== document,
        parentTagName: el.parentElement ? el.parentElement.tagName.toLowerCase() : '',
        parentId: el.parentElement ? (el.parentElement.id || '') : '',
        parentClassName: el.parentElement ? (el.parentElement.className || '') : '',
        coordinates: {{
            x: rect.x + rect.width / 2,
            y: rect.y + rect.height / 2,
            width: rect.width,
            height: rect.height,
            top: rect.top,
            left: rect.left,
            right: rect.right,
            bottom: rect.bottom
        }}
    }};
}}
"""


async def validate_semantic_match(
    node=None,
    expected_text: Optional[str] = None,
    *,
    page=None,
    locator: Optional[str] = None,
    accept_empty_interactive: bool = False,
) -> tuple[bool, str]:
    """
    Semantic validation that the matched element is the one the user meant.

    Primary path (node is not None): read the canonical "what the LLM saw for this node"
    surface that browser-use pre-populates on every selector_map entry (verified
    on 0.12.6 and 0.13.7).
    Probe 16 confirmed this distinguishes target from a wrong-sibling for text-bearing
    buttons, bare inputs, and icon-/aria-only elements — zero CDP round-trips.

    Fallback path (page + locator): count check then evaluate() on the located element.
    Returns (False, ...) immediately when count != 1; otherwise one evaluate() call (~2ms,
    probe 05 pattern). Works with both Playwright Page and FrameLocator callers.
    The haystack includes associated label text (``<label for=>``, wrapping ``<label>``,
    ``aria-labelledby``) so a correctly labeled form control passes without needing a
    placeholder (A2). The node path needs no equivalent: ax_name already carries the
    accessibility-computed name, which resolves labels.

    Anonymous-element behaviour: when expected_text is absent, accept only if the
    haystack is also empty (truly anonymous element — nothing semantic to compare).
    When expected_text IS provided, a match is required regardless of element type;
    nameless icon buttons are accepted only when no expected_text is supplied by the
    caller, so the caller must omit expected_text for icon-only elements rather than
    relying on a blanket carve-out that would accept any interactive element for
    arbitrary text queries.

    ``accept_empty_interactive`` (opt-in, q05 guard i): mirror the probe-18
    node-path carve-out on the locator path — when the located element's
    ENTIRE semantic surface is empty and its tag is interactive, accept on
    uniqueness. An element with no text surface cannot contradict any
    expected_text; the q05 veto (label-text expected_text vs an input whose
    label association is broken) killed a correct unique candidate. Only the
    agent-candidate check in actions.py passes True — the five other call
    sites keep the strict veto. Signal: empty-surface-interactive-accept.

    Returns (is_match, observed_text).
    """
    haystack = ""
    observed_text = ""
    _haystack_has_content = False  # True when at least one part is non-empty
    _primary_text_len = 0  # Full text length for container ratio check
    _haystack_parts_list: list = []  # Individual fields for per-field word matching
    _located_tag = ""  # Locator-path tag for the opt-in carve-out

    if node is not None:
        # Primary path — zero CDP round-trips. Read pre-computed attrs.
        ax = getattr(node, "ax_node", None)
        ax_name = getattr(getattr(ax, "name", None), "value", getattr(ax, "name", "")) or ""
        meaningful = ""
        attrs = node.attributes or {}
        hidden = node_hides_value(node)  # D8: a password / secret-marked field skips its value
        if hidden and not hides_value(attrs):
            ax_name = ""  # D16: inside a marked editor the AX name of a link is its typed text
        try:
            meaningful = (node_text(node) if hidden else node.get_meaningful_text_for_llm()) or ""
        except Exception:
            pass
        haystack_parts = [
            ax_name,
            meaningful,
            attrs.get("placeholder", ""),
            attrs.get("aria-label", ""),
            "" if hidden else attrs.get("value", ""),
            (getattr(node, "node_value", None) or ""),
        ]
        _haystack_has_content = any(str(p).strip() for p in haystack_parts)
        haystack = " | ".join(str(p) for p in haystack_parts).lower()
        observed_text = (meaningful or ax_name).strip()
        _primary_text_len = len(meaningful)
        _haystack_parts_list = [str(p).lower() for p in haystack_parts]

    elif page is not None and locator:
        # Legacy fallback — one evaluate() on the located element.
        # page.locator() works with both Playwright Page and FrameLocator.
        try:
            el = page.locator(locator)
            count = await el.count()
            if count != 1:
                return False, f"[Element count={count}, expected 1]"
            info = await el.evaluate(
                """el => {
                    // D8 / D12: a hidden-value field (password / secret-marked) shows no typed text
                    const h = """
                + HIDES_VALUE_JS
                + """(el);
                    // nor does what holds one: its text is read without the marked parts
                    const holds = (n) => !!n.querySelector('[nlrf-secret]');
                    const textOf = (n) => {
                        const c = holds(n) ? n.cloneNode(true) : n;
                        if (c !== n) c.querySelectorAll('[nlrf-secret]').forEach(m => m.remove());
                        return (c.textContent || '').trim();
                    };
                    const tc = h ? '' : textOf(el);
                    const doc = el.ownerDocument;
                    const labelText = el.labels
                        ? Array.from(el.labels)
                            .map(textOf)
                            .join(' ')
                        : '';
                    const labelledbyText = (el.getAttribute('aria-labelledby') || '')
                        .split(/\\s+/)
                        .filter(Boolean)
                        .map(id => {
                            const n = doc.getElementById(id);
                            return n && !n.closest('[nlrf-secret]') ? textOf(n) : '';
                        })
                        .join(' ');
                    return {
                        textContent: tc.slice(0, 500),
                        textContentLength: tc.length,
                        innerText: h || holds(el) ? '' : (el.innerText || '').trim().slice(0, 500),
                        placeholder: el.getAttribute('placeholder') || '',
                        ariaLabel: el.getAttribute('aria-label') || '',
                        value: h ? '' : (el.value || ''),
                        labelText: labelText.slice(0, 500),
                        labelledbyText: labelledbyText.slice(0, 500),
                        tagName: el.tagName || '',
                        isContentEditable: !!el.isContentEditable
                    };
                }"""
            )
            parts = [
                info.get("textContent", ""),
                info.get("innerText", ""),
                info.get("placeholder", ""),
                info.get("ariaLabel", ""),
                info.get("value", ""),
                info.get("labelText", ""),
                info.get("labelledbyText", ""),
            ]
            _haystack_has_content = any(p.strip() for p in parts)
            haystack = " | ".join(parts).lower()
            # Fallback chain covers every semantic surface so the mismatch
            # log's "got '…'" reflects what the element actually says —
            # empty observed_text now reliably means a surface-less element.
            observed_text = (
                info.get("innerText")
                or info.get("textContent")
                or info.get("ariaLabel")
                or info.get("labelText")
                or info.get("labelledbyText")
                or info.get("placeholder")
                or info.get("value")
                or ""
            ).strip()
            _primary_text_len = info.get("textContentLength", len(info.get("textContent", "")))
            _haystack_parts_list = [p.lower() for p in parts]
            _located_tag = (info.get("tagName") or "").lower()
        except Exception as e:
            logger.warning(f"   ⚠️ Semantic validation error: {e}")
            return False, f"[Error: {e}]"

    needle = (expected_text or "").strip().lower()
    if not needle:
        # Short-circuit removed. Accept only when haystack is also empty
        # (truly anonymous element — nothing semantic to compare against).
        return (not _haystack_has_content, observed_text)

    # q05 guard (i): locator-path mirror of the probe-18 carve-out, opt-in
    # only (agent-candidate check). A unique element whose entire semantic
    # surface is empty cannot contradict expected_text — vetoing it killed
    # the correct input[name='email'] when the agent attached the LABEL's
    # text and the label association was broken (no placeholder/aria/value
    # either). Same interactive-tag set as the node path below.
    if (
        accept_empty_interactive
        and not _haystack_has_content
        and _located_tag in {"button", "a", "input", "select", "textarea"}
    ):
        logger.info(
            f"   ✅ Semantic check: '{expected_text}' unverifiable — element "
            f"<{_located_tag}> has an empty semantic surface; accepting on "
            f"uniqueness (signal: empty-surface-interactive-accept)"
        )
        return (True, observed_text)

    # Probe 18 carve-out: SVG-only buttons and CDP fallback nodes have no accessible
    # text surface through no fault of the locator strategy. Rejecting them would silently
    # break delete/edit icon buttons on admin dashboards (demoqa.com/webtables pattern).
    # When the haystack is empty AND the tag is interactive, accept the match.
    # Non-interactive tags (div, span, p) are not carved out — they are more likely to
    # be container false positives and have no interactive affordance to justify this.
    # NOTE: the fast path in find_unique_locator_at_coordinates gates on
    # `children_nodes is not None` to prevent this from firing on CDP fallback nodes in
    # the general locator loop — the carve-out is intentional only for confirmed locators.
    if not _haystack_has_content and node is not None:
        _tag = (getattr(node, "tag_name", None) or getattr(node, "node_name", None) or "").lower()
        if _tag in {"button", "a", "input", "select", "textarea"}:
            return (True, observed_text)

    # Container rejection: an element whose text surface far exceeds the search term
    # is almost certainly a layout container that incidentally contains the text.
    # _primary_text_len reflects DOM children text (get_all_children_text fallback);
    # elements where get_meaningful_text_for_llm() returns an attribute value (aria-label,
    # value, placeholder) will have a short _primary_text_len and are unaffected.
    _container_threshold = max(len(expected_text) * 40, 500)
    if _primary_text_len > _container_threshold:
        return False, observed_text

    if needle in haystack:
        logger.info(f"   ✅ Semantic match: '{expected_text}' found in element surface")
        return (True, observed_text)

    # Word-level soft match — all significant words must appear in the same field.
    # Handles "login email" matching "Enter your login email" within one field.
    # Per-field prevents cross-field false positives: "delete" (meaningful) + "row"
    # (aria-label) no longer combine to match "delete row".
    words = [w for w in needle.split() if len(w) >= 2]
    if words and any(
        all(w in field for w in words) for field in _haystack_parts_list if field.strip()
    ):
        logger.info(f"   ✅ Semantic match (word-level): '{expected_text}' matched")
        return (True, observed_text)

    logger.warning(
        f"   ❌ Semantic MISMATCH: expected '{expected_text}', "
        f"got '{observed_text[:MAX_TEXT_CONTENT_LENGTH]}'"
    )
    return (False, observed_text)


# ========================================
# MULTI-ELEMENT COLLECTION DETECTION
# ========================================
# Helpers moved to handlers/collection.py. Re-exported here so in-module
# callers and existing test imports (`from .smart_locator import ...`)
# continue to work unchanged.
from .classifier import classify_element_type
from .handlers import checkbox as _checkbox_handler
from .handlers import collection as _collection_handler
from .handlers import date_picker as _date_picker_handler
from .handlers import dropdown as _dropdown_handler
from .handlers import file_upload as _file_upload_handler
from .handlers.checkbox import (
    find_checkbox_or_radio_by_label as _find_checkbox_or_radio_by_label,
)
from .handlers.checkbox import (
    resolve_hidden_input_proxy as _resolve_hidden_input_proxy,
)
from .handlers.collection import (
    _find_collection_by_text_traversal,
    _is_collection_element,
)
from .handlers.dropdown import _xpath_string_literal


async def _disambiguate_by_coordinates(page, selector: str, x: float, y: float) -> Optional[dict]:
    """
    When multiple elements match a selector, find which one is at or closest to (x, y).

    Uses 3-layer approach:
    1. Visible filter - try to reduce to 1 visible element
    2. Bounding box match - find element containing coordinates
    3. Closest distance - fallback if coordinates slightly off

    Args:
        page: Playwright page object
        selector: The selector that matched multiple elements
        x, y: Target coordinates

    Returns:
        Dict with 'locator' and 'disambiguated': True if found, None otherwise
    """
    try:
        locator = page.locator(selector)
        count = await locator.count()

        if count <= 1:
            return None  # Nothing to disambiguate

        logger.info(
            f"   🔍 DISAMBIGUATE: '{selector}' has {count} matches, using coordinates ({x}, {y})"
        )

        # Track which selector to use for nth indexing
        base_selector_for_nth = selector

        # ========================================
        # Layer 1: Visible Filter
        # ========================================
        try:
            visible_selector = f"{selector} >> visible=true"
            visible_locator = page.locator(visible_selector)
            visible_count = await visible_locator.count()

            if visible_count == 1:
                logger.info("   ✅ DISAMBIGUATED (visible filter): Only 1 visible element")
                return {
                    "locator": visible_selector,
                    "disambiguated": True,
                    "strategy": "visible_filter",
                }
            elif visible_count < count:
                # Reduced count, use visible locator for next checks
                # IMPORTANT: Update base_selector_for_nth to use visible filter
                locator = visible_locator
                count = visible_count
                base_selector_for_nth = visible_selector  # FIX: Use visible selector for nth
                logger.info(f"   📉 Visible filter reduced to {visible_count} elements")
        except Exception as e:
            logger.info(f"   Visible filter failed: {e}")

        # ========================================
        # Layer 2: Bounding Box Match (exact hit)
        # ========================================
        best_exact_idx = -1
        for i in range(count):
            try:
                element = locator.nth(i)
                box = await element.bounding_box()

                if box:
                    # Check if (x, y) is inside this element's bounding box
                    if (
                        box["x"] <= x <= box["x"] + box["width"]
                        and box["y"] <= y <= box["y"] + box["height"]
                    ):
                        best_exact_idx = i
                        logger.info(
                            f"   ✅ DISAMBIGUATED (bounding box): Coordinates inside element {i}"
                        )
                        break
            except Exception as e:
                logger.info(f"   Bounding box check failed for element {i}: {e}")

        if best_exact_idx >= 0:
            indexed_selector = f"{base_selector_for_nth} >> nth={best_exact_idx}"
            return {"locator": indexed_selector, "disambiguated": True, "strategy": "bounding_box"}

        # ========================================
        # Layer 3: Closest Distance (fallback)
        # ========================================
        min_distance = float("inf")
        closest_idx = -1

        for i in range(count):
            try:
                element = locator.nth(i)
                box = await element.bounding_box()

                if box:
                    # Calculate distance to box center
                    center_x = box["x"] + box["width"] / 2
                    center_y = box["y"] + box["height"] / 2
                    distance = math.sqrt((x - center_x) ** 2 + (y - center_y) ** 2)

                    if distance < min_distance:
                        min_distance = distance
                        closest_idx = i
            except Exception as e:
                logger.info(f"   Distance check failed for element {i}: {e}")

        if closest_idx >= 0 and min_distance < COORD_DISTANCE_THRESHOLD:
            indexed_selector = f"{base_selector_for_nth} >> nth={closest_idx}"
            logger.info(
                f"   ✅ DISAMBIGUATED (closest distance): Element {closest_idx} is {min_distance:.1f}px away"
            )
            return {
                "locator": indexed_selector,
                "disambiguated": True,
                "strategy": "closest_distance",
                "distance": min_distance,
            }

        logger.info(
            f"   ⚠️ DISAMBIGUATION FAILED: No element within {COORD_DISTANCE_THRESHOLD}px (closest: {min_distance:.1f}px)"
        )
        return None

    except Exception as e:
        logger.info(f"   Disambiguation error: {e}")
        return None


async def _upgrade_to_visible_only(search_context, locator: str) -> Optional[str]:
    """
    Visibility-aware uniqueness rescue (G2 / Task A).

    Sites routinely keep hidden template DOM in the page permanently —
    closed Bootstrap modals with duplicated ids, mobile/desktop dual
    navs, inactive tab panels. A candidate that is unique among VISIBLE
    elements then fails the raw count()==1 check against its hidden
    twins and the cascade decays toward parent-CSS/positional locators
    (ASTPP audit: up to 19 duplicated ids per page).

    When the candidate matches >1 elements but exactly one is visible,
    return the composite ``{locator} >> visible=true`` instead of
    discarding it. Generic by construction: the ``>>`` chain works for
    every selector engine (css/#id, [attr=...], text=, xpath=), so all
    candidate families take the same path on any site. The visibility
    filter re-evaluates at RF runtime and selects whichever copy is
    visible then — the QA intent ("the Save you can see"). If several
    copies are visible at runtime the test fails loudly on strict-mode
    ambiguity rather than silently clicking a wrong element.

    Stability is a property of the base candidate: ``visible=true``
    encodes no DOM order, so callers keep the base stability score
    (classify_locator agrees — no positional pattern matches).

    Returns the composite locator string, or None when the upgrade does
    not apply (0 or 2+ visible matches, or the probe errored).
    """
    composite = f"{locator} >> visible=true"
    try:
        visible_count = await search_context.locator(composite).count()
    except Exception as e:
        logger.debug(f"   Visible-only upgrade check failed for {locator!r}: {e}")
        return None

    if visible_count == 1:
        logger.info(
            f"   👁️ VISIBILITY UPGRADE: '{locator}' matches multiple elements "
            f"but exactly one is visible → '{composite}'"
        )
        return composite
    return None


# Singular head nouns only: "all rowS with X" is a filtered collection,
# not one row's action, and must not derive an anchor (the \s+ right after
# the noun rejects the plural). Anchor forms: a quoted phrase, or an
# unquoted digit-leading token of >=2 chars (grid ids — account numbers,
# invoice ids — are the canonical row datum and go unquoted in natural
# phrasing; a lone digit like "3 columns" names a shape, not a datum, and
# bare words are too loose to trust).
_ROW_ANCHOR_DESC_PATTERN = re.compile(
    r"""\b(?:row|item|record|entry)\s+
        (?:that\s+|which\s+)?
        (?:contain(?:s|ing)?|ha(?:s|ving)|with|for|showing|shows|named|labell?ed)\s+
        (?:the\s+)?(?:[A-Za-z]\w*\s+)?
        (?:['"]([^'"]+)['"]|(\d[\w.\-]+))""",
    re.IGNORECASE | re.VERBOSE,
)


def _derive_row_anchor_text_from_description(description: Optional[str]) -> Optional[str]:
    """Recover a row-identifying datum from phrasing like "...the row
    containing 'Smith'...", "...the row that contains 'Smith'...", or
    "...the row for customer 4727985745..." when the caller left
    row_anchor_text blank.

    Per-row action descriptions already name the anchor (planner echoes the
    QA step's own wording) — deriving it here means the row-anchor rescue
    (_upgrade_to_row_anchor) fires even when the vision agent's
    find_unique_locator call never set row_anchor_text itself.
    """
    if not description:
        return None
    match = _ROW_ANCHOR_DESC_PATTERN.search(description)
    if not match:
        return None
    # "every row containing 'X'" / "each row with 'X'" iterate a filtered
    # COLLECTION despite the singular head noun — the pattern's plural
    # rejection can't see the determiner, so check the preceding word.
    preceding = description[: match.start()].split()
    if preceding and preceding[-1].lower() in ("every", "each"):
        return None
    anchor = (match.group(1) or match.group(2) or "").strip()
    return anchor or None


def correct_expected_text_for_row_anchor(
    expected_text: Optional[str],
    row_anchor_text: Optional[str],
    element_data: Optional[dict],
) -> tuple[Optional[str], bool]:
    """Repair an expected_text that IS the row anchor datum (ASTPP gate
    q02, 2026-07-16).

    The vision agent sometimes passes the row-identifying datum
    ('4727985745') as expected_text for a per-row control whose own text
    is different ('Edit'). Every accept built from that expected_text —
    text-first foremost — then targets the anchor CELL, which is unique
    on the page (count==1), so the row-anchor rescue never fires and the
    wrong element ships. When element_data carries positive evidence of
    the mismatch, trust the DOM: return the element's own text, which
    repeats across rows (count>1) and hands the existing rescue exactly
    the ambiguity it needs to emit the tr:has-text composite.

    No correction without positive evidence: element_data absent, its
    text empty (icon-only controls), or its text equal to the anchor
    (legit "click the 4727985745 link") all return the input unchanged.

    Returns (effective_expected_text, corrected).
    """
    anchor = " ".join(str(row_anchor_text or "").split())
    expected = " ".join(str(expected_text or "").split())
    if not anchor or not expected or expected != anchor:
        return expected_text, False
    elem_text = " ".join(
        str(
            (element_data or {}).get("textContent") or (element_data or {}).get("text") or ""
        ).split()
    )
    if not elem_text or elem_text == anchor:
        return expected_text, False
    return elem_text, True


def candidate_targets_row_anchor(
    candidate_locator: Optional[str],
    row_anchor_text: Optional[str],
) -> bool:
    """Does the agent's candidate locator target the row anchor datum
    itself (the data cell) instead of the row's control?

    True for shapes like ``text=4727985745``, ``[title='4727985745']``,
    ``td:has-text("4727985745")``. The anchor appearing only in a
    row-SCOPING segment (``tr:has-text("4727985745") >> a[title='Edit']``)
    is the correct composite shape — only the terminal segment counts.
    """
    anchor = (row_anchor_text or "").strip()
    if not anchor or not candidate_locator:
        return False
    return anchor in candidate_locator.split(">>")[-1]


_ROW_HOP_RE = re.compile(r"\b(?:tr|li):has-text\(\s*(['\"])(.*?)\1\s*\)")


def carries_row_anchor(locator: Optional[str], anchor: Optional[str]) -> bool:
    """bs #61: the locator scopes to the row by ``anchor`` — a tr / li ``:has-text`` hop whose literal equals it."""
    want = " ".join((anchor or "").split()).casefold()
    return bool(want) and any(
        " ".join(m.group(2).split()).casefold() == want for m in _ROW_HOP_RE.finditer(locator or "")
    )


def unanchored_row_datum(
    candidate_locator: Optional[str], element_description: Optional[str]
) -> Optional[str]:
    """bs #61: the row datum the step names (3+ chars) when a POSITIONAL candidate does not carry it, else None."""
    if not candidate_locator or not is_positional_locator(candidate_locator):
        return None
    anchor = _derive_row_anchor_text_from_description(element_description)
    if not anchor or len(anchor) < 3 or carries_row_anchor(candidate_locator, anchor):
        return None
    return anchor


def many_matches_error(count: int, performed: bool = False) -> str:
    """What the agent reads when only an address matching ``count`` elements was found for one element.

    ``performed``: the step clicks, types or selects. It acts on one element, so a list is no way out."""
    offer = "" if performed else ", or is_collection=true if the step means all of them"
    return f"it matches {count}. Send the one you mean{offer}"


def _should_treat_as_collection(
    is_collection: Optional[bool],
    element_description: Optional[str],
    row_anchor_text: Optional[str],
    group_mark: Optional[bool] = None,
) -> bool:
    """STEP 0.5 gate: does this request want the WHOLE collection, or one
    row's item?

    Trust order (revised 2026-07-16, owner-approved): a row_anchor_text —
    explicit or description-derived — names ONE specific row and wins over
    everything, including an explicit is_collection=True. The vision agent
    hallucinates the collection flag on per-row action steps (bench q04 r3:
    is_collection=true + no anchor on "the 'edit' link in the row containing
    'Smith'" sent the request down the collection path, which returned a
    bare 'tbody > tr' claimed found:true — the assembler then improvised an
    unusable locator; 8/12 real improvisations in the 507-run trace scan are
    this exact chain). Genuine collections ("get all book titles", "all rows
    with X") never derive a singular row anchor, so they keep this path.

    Below the anchor check, is_collection=True wins over the fuzzy
    description fallback (_is_collection_element — "data table", "table
    rows", ...), which false-positives on per-row action descriptions like
    "the 'edit' link ... in the first data table" (the table reference there
    scopes WHICH row to click, not "give me every row").

    ``group_mark`` is NLRF's own word for the step: with False the description does not vote.
    """
    if row_anchor_text:
        return False
    if is_collection is True:
        return True
    if group_mark is False:
        return False
    return bool(element_description) and _is_collection_element({}, element_description)


async def _upgrade_to_row_anchor(
    search_context,
    locator: str,
    row_anchor_text: Optional[str],
    x: Optional[float] = None,
    y: Optional[float] = None,
) -> Optional[dict]:
    """
    Row-anchored uniqueness rescue (G1/G8 / Task B).

    Data grids repeat identical action controls on every row (ASTPP:
    ``a[title="Edit"]`` x12). The only thing that distinguishes "Edit
    customer 64625" from the other Edit links is the ROW'S DATA, and
    only the QA step knows which datum identifies the row — so the
    anchor comes from the vision agent (``row_anchor_text``), never
    from guessing a cell value that may be data-bound (balance,
    timestamps).

    When the candidate matches >1 elements, try the row-scoped chain
    ``tr:has-text("{anchor}") >> {candidate}`` (then ``li:`` for
    repeated card/list layouts). Emit it only when exactly one element
    matches — rescued by the visible-only filter when a hidden template
    row duplicates the anchor — and, when coordinates are available,
    only when that element is the one the vision model actually saw.

    XPath-shaped candidates are skipped: whether a chained
    ``xpath=//...`` resolves relative to the row or from the document
    root depends on the selector-engine version (verified relative in
    our pinned Python Playwright, but the generated test runs under RF
    Browser's own bundled engine). A locator whose meaning can differ
    between discovery and runtime is exactly what this feature exists
    to eliminate, and xpath candidates are last-resort priority anyway.

    Anchored-on-QA-data is as stable as the QA case itself: callers
    keep the base candidate's stability score. A composite carrying the
    containment-collapse suffix ``>> visible=true >> nth=0`` (see
    ``_collapse_containment_chain``) is still base-stable — that nth=0
    picks the outermost element of ONE control's nesting chain via
    parent-first document order, not a page position — so payload sites
    that classify finished strings must classify the base instead
    (``classify_locator`` cannot see the difference). If the anchor
    data changes rows at RF runtime, the locator follows the data; if
    a second row ever matches, the test fails loudly on strict-mode
    ambiguity instead of silently acting on a wrong row.

    Returns:
        ``{'locator': composite}`` on success;
        ``{'ambiguous': True, 'composite': chain, 'rows': rows}`` when the
        anchor genuinely matches several elements — several rows, or several
        non-nested controls (Option 1: caller falls through to existing
        behavior and flags the payload ``row_anchor_ambiguous`` — demote,
        never delete; ``chain`` is the row-scoped chain that matched
        several and ``rows`` is its row selector, so the caller can address
        its own pick inside it);
        ``None`` when the upgrade does not apply.
    """
    anchor = (row_anchor_text or "").strip()
    if not anchor:
        return None
    if locator.startswith(("xpath=", "//", "(//")):
        logger.debug(
            f"   Row-anchor upgrade skipped for xpath candidate {locator!r} "
            f"(chained-xpath scoping is engine-version-dependent)"
        )
        return None

    quoted = quote_value(anchor, collapse=True)
    if not quoted:
        return None

    for container in ("tr", "li"):
        rows = f"{container}:has-text({quoted})"
        composite = f"{rows} >> {locator}"
        try:
            count = await search_context.locator(composite).count()
        except Exception as e:
            logger.debug(f"   Row-anchor probe failed for {composite!r}: {e}")
            return None

        if count == 0:
            continue

        if count > 1:
            # A hidden template row (modal grid copy) may duplicate the
            # anchor — unique-among-visible still wins (same rescue as G2).
            visible = await _upgrade_to_visible_only(search_context, composite)
            if visible:
                composite = visible
            else:
                # One control wearing several name tags (ASTPP: the row's
                # <a title="Edit"> AND its icon <span title="Edit">) is
                # counted twice by the chain. Collapsing over the VISIBLE
                # matches keeps every corner safe in one probe: an
                # all-hidden chain has no visible members (no collapse, no
                # locator to hidden DOM) and a hidden template row's
                # duplicate pair is filtered out before the chain check.
                collapsed = await _collapse_containment_chain(
                    search_context, f"{composite} >> visible=true"
                )
                if collapsed:
                    composite = collapsed
                else:
                    logger.info(
                        f"   ⚠️ ROW ANCHOR AMBIGUOUS: '{anchor}' matches "
                        f"{count} elements via {container}-scoped chain — "
                        f"falling through (flagged)"
                    )
                    return {"ambiguous": True, "composite": composite, "rows": rows}

        # Exactly one match — when vision coordinates are available,
        # require them to land on it: a unique match in a DIFFERENT row
        # (anchor text elsewhere) must not be emitted.
        if x is not None and y is not None:
            is_match, reason = await _singleton_matches_coordinates(search_context, composite, x, y)
            if not is_match:
                logger.info(
                    f"   ⚠️ Row-anchored match is not the element vision "
                    f"saw ({reason}) — skipping row anchor"
                )
                return None

        logger.info(
            f"   📌 ROW ANCHOR UPGRADE: '{locator}' anchored to the row "
            f"containing '{anchor}' → '{composite}'"
        )
        return {"locator": composite}

    return None


# Every pair of matches must be on one ancestor line — a strict nesting
# chain. Node.contains() is per-document, so matches spread across shadow
# roots never chain (safe fallback to the flagged Option-1 path).
_CONTAINMENT_CHAIN_JS = (
    "els => els.length > 1 && els.every(a => els.every(b => "
    "a === b || a.contains(b) || b.contains(a)))"
)


async def _collapse_containment_chain(search_context, selector: str) -> Optional[str]:
    """
    Nested-match collapse for the row-anchor rescue (q02, 2026-07-17).

    ASTPP stamps the same tooltip on a grid action link AND the icon
    inside it (``<a title="Edit"><span title="Edit">``), so the
    row-scoped chain counts one control twice and the rescue declared
    it ambiguous — every ASTPP grid action then shipped as the flagged
    positional fallback (``[title="Edit"] >> nth=18``, observed
    drifting from nth=16 overnight as the table grew). When ALL matches
    sit on one ancestor line (every pair nests) they are a single
    control: emit ``{selector} >> nth=0``. Document order puts a parent
    before its descendants, so nth=0 is the outermost element by
    STRUCTURE, not by page order — the composite still follows the
    row's datum when the table reorders. Callers therefore keep the
    base candidate's stability for the collapsed composite.

    Anything short of a full chain — a second control in the row, a
    second row matching the anchor, matches split across shadow roots,
    or a probe error — returns None and the caller keeps today's
    flagged Option-1 fallback.
    """
    try:
        is_chain = await search_context.locator(selector).evaluate_all(_CONTAINMENT_CHAIN_JS)
    except Exception as e:
        logger.debug(f"   Containment-chain probe failed for {selector!r}: {e}")
        return None
    if not is_chain:
        return None
    collapsed = f"{selector} >> nth=0"
    logger.info(
        f"   🪆 NESTED-MATCH COLLAPSE: all visible matches for "
        f"{selector!r} form one containment chain — one control, taking "
        f"the outermost → '{collapsed}'"
    )
    return collapsed


# True when any anchored row contains another (a layout table around the data,
# nested lists): the chain then scopes nothing, so it must not address a pick.
_ANCHOR_ROWS_NEST_JS = "els => els.some(a => els.some(b => a !== b && a.contains(b)))"


async def _address_pick_in_row_chain(
    search_context, rows: str, chain: str, pick_locator: str
) -> Optional[str]:
    """
    Address an already-picked element inside the row-scoped chain it sits in.

    An ambiguous row anchor (two tables both holding a "Smith" row) leaves
    the text route with a page-wide index such as ``text="edit" >> nth=0`` —
    the Nth edit link on the page, whatever rows come before it. When that
    SAME element is one of the chain's matches, ``{chain} >> nth=i`` names it
    by its position among the matches of the anchored rows
    (``{container}:has-text(anchor)``), so it follows the anchor row when
    other rows are added, removed or reordered, as long as those rows do not
    themselves match the anchor text.

    ``has-text`` is a case-insensitive substring: a row reading "Goldsmith" or
    "jsmith@..." also counts, and such a row added above the anchor row
    shifts the index. When anchored rows nest inside each other (a layout
    table around the data, nested lists) the chain scopes nothing, so this
    returns None and the caller keeps today's locator.

    ``i`` counts ALL of the chain's matches, hidden ones included, so the
    address resolves to the element ``pick_locator`` did. This never chooses
    an element: it only re-addresses the one already picked.

    Returns None — leaving the caller's locator as it was — when the anchored
    rows nest, the pick is not exactly one element, is not among the chain's
    matches, or anything fails or answers something unexpected. Never raises.
    """
    try:
        nested = await search_context.locator(rows).evaluate_all(_ANCHOR_ROWS_NEST_JS)
        if nested is not False:
            return None
        handle = await search_context.locator(pick_locator).element_handle(timeout=1000)
        if handle is None:
            return None
        index = await search_context.locator(chain).evaluate_all(
            "(els, t) => els.indexOf(t)", handle
        )
    except Exception as e:
        logger.debug(f"   In-rows address probe failed for {pick_locator!r} in {chain!r}: {e}")
        return None
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        return None
    return f"{chain} >> nth={index}"


_PLACE_RE = re.compile(PLACE_WORDS + r"\b")  # "the first shirt"
_TABLE_PLACE_RE = re.compile(PLACE_WORDS + r" (?:\w+ )?(?:table|list)\b")  # "in the first table"
# The parts of the page around ``el``, nearest first: a landmark that is not inside one item of many, and, only
# when the step says which table (``table``), the table or list around it by its id. No other id counts: the id of
# one card or one order's table follows that one when a newer one comes on top.
# shortcut: "the first table" with an id per item still keeps that item, upgrade if a real page shows it.
_PARTS_AROUND_JS = """
(el, table) => {
    const out = [];
    for (let n = el.parentElement; n && n.parentElement && n.localName !== 'body'; n = n.parentElement) {
        if (table && n.id && n.matches('table, tbody, ul, ol')) out.push([true, n.id]);
        if (n.matches('header, nav, main, footer') && !n.closest('article, section, li, tr')) out.push([false, n.localName]);
    }
    return out;
}
"""


async def _in_its_part(ctx, pick: str, base: str, table: bool) -> Optional[str]:
    """``pick``, told apart by its position only, as the ONE match of ``base`` in the nearest part of the page
    that holds one: ``nav >> text="Solutions"``. None: the position stays. Never raises."""
    try:
        target = await ctx.locator(pick).element_handle(timeout=1000)
        for by_id, name in await target.evaluate(_PARTS_AROUND_JS, table):
            stable = not by_id or score_stability("id", name) == STABLE
            part = (css_id(name) if by_id else name) if stable else ""
            for address in (f"{part} >> {base}", f"{part} >> {base} >> visible=true"):
                if part and robot_safe(address) and await _unique_same(ctx, address, target):
                    logger.info(f"   📌 IN ITS PART: '{address}' (signal: position-in-its-part)")
                    return address
    except Exception as e:
        logger.debug(f"   In-part address probe failed for {pick!r}: {e}")
    return None


def _classify_result_stability(
    result: dict, final_locator: str, iframe_context: Optional[str]
) -> str:
    """
    Stability for a text-first/semantic payload (E1/B2).

    Row-anchored results classify their BASE selector — the collapse
    suffix (``>> visible=true >> nth=0``) is structural, and
    classify_locator can't tell it from a genuine nth disambiguation
    (which never sets row_anchored). An ordinal iframe hop still makes
    the whole composite positional, exactly as
    ``frame_locator.apply_frame_to_result`` rules for STEP-0 results.
    Non-anchored results classify the finished locator (iframe prefix
    included when present, so a positional hop is caught there too).
    """
    if result.get("row_anchored"):
        if iframe_context and is_positional_locator(iframe_context):
            return POSITIONAL
        return classify_locator(result.get("row_anchor_base") or final_locator)
    return classify_locator(final_locator)


async def _singleton_matches_coordinates(
    page, selector: str, x: float, y: float
) -> tuple[bool, str]:
    """
    Identity check for a count==1 text match: is it the element the vision
    model saw at (x, y)? (A5)

    Same contract as multi-match disambiguation: the coordinates must fall
    inside the element's bounding box, or its center must be within
    COORD_DISTANCE_THRESHOLD. A hidden element (no bounding box) can never
    be what vision saw. Fails open on errors — the text already matched,
    and a transient check failure is not evidence of a wrong element.

    Returns:
        Tuple of (is_match: bool, reason: str)
    """
    try:
        box = await page.locator(selector).bounding_box()
        if not box:
            return False, "hidden (no bounding box)"

        if box["x"] <= x <= box["x"] + box["width"] and box["y"] <= y <= box["y"] + box["height"]:
            return True, "coords inside bounding box"

        center_x = box["x"] + box["width"] / 2
        center_y = box["y"] + box["height"] / 2
        distance = math.sqrt((x - center_x) ** 2 + (y - center_y) ** 2)
        if distance < COORD_DISTANCE_THRESHOLD:
            return True, f"center {distance:.0f}px from coords"
        return False, f"center {distance:.0f}px from coords (limit {COORD_DISTANCE_THRESHOLD}px)"
    except Exception as e:
        logger.warning(f"   ⚠️ Singleton identity check errored — accepting unchecked: {e}")
        return True, f"identity check skipped ({e})"


async def _checkbox_evidence_corroborated(
    probe_page,
    x: Optional[float],
    y: Optional[float],
    iframe_context: Optional[str],
    prefer_radio: bool,
) -> bool:
    """
    Second source of truth for the text-first checkbox/radio detour:
    does the live DOM actually have checkbox/radio structure at the
    click coordinates?

    Mirrors the STEP-0 dispatcher contract (classifier + probe must
    agree) for the path where no element_data exists: the description /
    vision hint is source one, this probe is source two.

    Returns True when the probe confirms. Inside iframes the probe's
    ``page.evaluate`` runs on the top document and can't see the frame's
    DOM — there the claim (description keywords or vision hint) gates
    alone, preserving iframe checkbox support.
    """
    if iframe_context:
        return True
    if probe_page is None or x is None or y is None:
        return False

    from .dom_probe import probe_specialized_type

    order = ("radio", "checkbox") if prefer_radio else ("checkbox", "radio")
    for suspected in order:
        result = await probe_specialized_type(probe_page, suspected, coords=(x, y))
        if result["confirmed"]:
            return True
    return False


async def _find_element_by_expected_text(
    page,
    expected_text: str,
    element_description: str,
    x: float = None,
    y: float = None,
    vision_type_hint: Optional[str] = None,
    probe_page=None,
    iframe_context: Optional[str] = None,
    row_anchor_text: Optional[str] = None,
    action: Optional[str] = None,  # Step action (E2a); None = no fitness rule
) -> Optional[dict]:
    """
    Try to find element directly by the expected visible text.
    This is the TEXT-FIRST approach - more reliable than coordinates.

    CHECKBOX/RADIO DETOUR: when the step gives real checkbox/radio
    evidence (description keywords or vision hint) AND the DOM probe
    confirms matching structure at the click coordinates, return the
    actual input element instead of the text label — clicking bare label
    text doesn't toggle inputs without a proper <label> association.
    The detour never triggers on text shape alone (A1): a short label
    like "Page 2" must not start a checkbox hunt.

    Args:
        page: Locator search context (Playwright page or frame_locator)
        expected_text: The actual text AI sees on the element
        element_description: Human-readable description (for context)
        x, y: Click coordinates from browser-use (probe corroboration)
        vision_type_hint: LLM's visual classification for the element
        probe_page: Page-level object for the DOM probe (page.evaluate
            doesn't exist on frame_locator search contexts)
        iframe_context: Iframe locator when the element is inside a
            frame — the probe can't see into frames, so description or
            vision evidence alone gates the detour there

    Returns:
        Dict with 'locator' and optionally 'element_type' if found, None otherwise.
        For backward compatibility, returns string locator for non-checkbox elements.
    """
    if not expected_text or len(expected_text.strip()) < MIN_TEXT_LENGTH:
        return None

    text = expected_text.strip()
    desc_lower = element_description.lower() if element_description else ""

    logger.info(f"🔍 TEXT-FIRST: Searching for element with text '{text}'")

    # ========================================
    # SPECIAL HANDLING: Checkbox/Radio Elements
    # ========================================
    # Two-source gate (same contract as the STEP-0 dispatcher): the
    # detour runs only when the step CLAIMS a checkbox/radio (description
    # keywords or vision hint) AND the live DOM probe finds matching
    # structure at the click coordinates. Text shape (length, leading
    # word) is not evidence — that heuristic sent 23% of text searches
    # into checkbox hunting with a 0% hit rate and could return a
    # checkbox for a pagination step (A1/C7).

    # Early exit for obvious non-form elements
    skip_checkbox_check = False
    if element_description:
        # Keywords that clearly indicate non-form elements
        non_form_keywords = [
            "button",
            "link",
            "heading",
            "title",
            "paragraph",
            "span",
            "div text",
            "label text",
            "banner",
            "menu item",
        ]
        if any(keyword in desc_lower for keyword in non_form_keywords):
            skip_checkbox_check = True
            logger.info("   ⏩ Skipping checkbox detection - element is clearly not a form input")

    if not skip_checkbox_check:
        # 'select the' intentionally absent: it's dropdown phrasing and
        # dragged select steps into checkbox hunting.
        is_checkbox_context = any(
            keyword in desc_lower
            for keyword in [
                "checkbox",
                "check box",
                "radio",
                "toggle",
                "check the",
                "tick",
                "untick",
                "check mark",
                "input element for",
            ]
        )
        hint_normalized = (vision_type_hint or "").lower().strip()
        hint_is_checkbox = hint_normalized in ("checkbox", "radio")

        if is_checkbox_context or hint_is_checkbox:
            prefer_radio = "radio" in desc_lower or hint_normalized == "radio"
            corroborated = await _checkbox_evidence_corroborated(
                probe_page=probe_page,
                x=x,
                y=y,
                iframe_context=iframe_context,
                prefer_radio=prefer_radio,
            )
            if corroborated:
                logger.info("   🎯 Checkbox/Radio context detected - checking for input element")
                checkbox_result = await _find_checkbox_or_radio_by_label(page, text)

                if checkbox_result:
                    # G3: a styled switch's real input can be display:none —
                    # discovery-time JS clicks succeed on it, but the
                    # generated RF Click would time out. Redirect to the
                    # visible clickable and keep the input for state reads.
                    proxy_info = await _resolve_hidden_input_proxy(page, checkbox_result["locator"])
                    if proxy_info:
                        checkbox_result = {
                            **checkbox_result,
                            "hidden_input": True,
                            "input_locator": checkbox_result["locator"],
                        }
                        if proxy_info.get("locator"):
                            checkbox_result["locator"] = proxy_info["locator"]
                            checkbox_result["proxy_kind"] = proxy_info["proxy_kind"]
                    # Return the checkbox/radio input locator instead of text
                    logger.info(
                        f"   ✅ Returning checkbox/radio locator: {checkbox_result['locator']}"
                    )
                    return checkbox_result
                else:
                    logger.info("   ⚠️ No checkbox/radio found, falling back to text-based search")
            else:
                logger.info(
                    f"   ⏩ Checkbox/radio claimed but DOM probe found no "
                    f"matching structure at ({x}, {y}) - skipping detour"
                )

    # ========================================
    # Standard Text-Based Search
    # ========================================
    # Build list of selectors to try based on expected_text
    selectors_to_try = []
    # bs #60: the quote kind the text needs; whitespace folded where Playwright folds it
    # (text=, role names, :has-text). "" = Robot would change it: that selector is not built.
    quoted = quote_value(text, collapse=True)

    # Exact text match (highest priority)
    if quoted:
        selectors_to_try.append(f"text={quoted}")

    # Role-based with exact name (very reliable for buttons/links)
    if quoted and (
        "button" in desc_lower
        or any(
            word in text.lower()
            for word in ["submit", "add", "delete", "save", "cancel", "ok", "yes", "no"]
        )
    ):
        selectors_to_try.extend(
            [
                f"role=button[name={quoted}]",
                f"button:has-text({quoted})",
            ]
        )

    if quoted and "link" in desc_lower:
        selectors_to_try.extend(
            [
                f"role=link[name={quoted}]",
                f"a:has-text({quoted})",
            ]
        )

    # Generic text-based selectors (CSS attribute equality is exact: no folding)
    # NOTE: Removed *:has-text() - it's too broad (matches every ancestor container)
    selectors_to_try.extend(
        s for s in (css_attr(a, text) for a in ("aria-label", "title", "placeholder")) if s
    )

    # Try partial matches if text is long: legacy text= matches an element's own text chunk, so
    # the first 20 characters find <span>Proceed to checkout <b>(3 items)</b></span> (bs #60 item 5)
    if len(text) > 20 and (short_quoted := quote_value(text[:20])):
        selectors_to_try.append(f"text={short_quoted}")

    # Try each selector
    for selector in selectors_to_try:
        try:
            count = await page.locator(selector).count()
            if count == 1:
                # A singleton is only "lucky" — verify it is the element the
                # vision model saw before trusting it (A5). A hidden duplicate
                # of the text must not shadow the real element; the next
                # selector (e.g. role=button[name=…]) may match it correctly.
                if x is not None and y is not None:
                    is_match, reason = await _singleton_matches_coordinates(page, selector, x, y)
                    if not is_match:
                        logger.info(
                            f"   ⚠️ '{selector}' is unique but {reason} — "
                            f"not the element at ({x}, {y}), trying next selector"
                        )
                        continue
                _misfit = await check_action_fit(page, selector, action, expected_text)
                if _misfit:
                    logger.info(
                        f"   ⛔ '{selector}' is unique but {_misfit} — trying next selector "
                        f"(signal: action-misfit-rejected)"
                    )
                    continue
                logger.info(f"   ✅ TEXT-FIRST SUCCESS: Found unique element with '{selector}'")
                # Return as dict for consistency, but no special element_type
                return {"locator": selector}
            elif count > 1:
                # G1: row-anchored rescue comes BEFORE nth= disambiguation —
                # anchoring to the QA-named row data survives reorder; nth=
                # silently acts on a different row when sort/data changes.
                row_ambiguous = False
                if row_anchor_text:
                    row = await _upgrade_to_row_anchor(page, selector, row_anchor_text, x=x, y=y)
                    if row and row.get("locator"):
                        _misfit = await check_action_fit(
                            page, row["locator"], action, expected_text
                        )
                        if _misfit:
                            logger.info(
                                f"   ⛔ row-anchored '{row['locator']}' — {_misfit}; trying next "
                                f"selector (signal: action-misfit-rejected)"
                            )
                            continue
                        logger.info(f"   ✅ TEXT-FIRST SUCCESS (row-anchored): {row['locator']}")
                        # row_anchor_base: the pre-anchor selector, so the
                        # payload site classifies the BASE — the collapse
                        # suffix (>> visible=true >> nth=0) is structural,
                        # not positional.
                        return {
                            "locator": row["locator"],
                            "row_anchored": True,
                            "row_anchor_base": selector,
                        }
                    row_ambiguous = bool(row and row.get("ambiguous"))
                # Try to disambiguate using coordinates if available
                if x is not None and y is not None:
                    result = await _disambiguate_by_coordinates(page, selector, x, y)
                    # "Fifth Avenue" is a name: the element's own text asks for no place.
                    _name = (expected_text or "").strip().lower()
                    _words = desc_lower.replace(_name, " ") if _name else desc_lower
                    _place = not row_ambiguous and _PLACE_RE.search(_words)
                    if result and not _place and " >> nth=" in result["locator"]:
                        _by = (row_ambiguous and (row or {}).get("composite")) or selector
                        _table = row_ambiguous and bool(_TABLE_PLACE_RE.search(desc_lower))
                        if _in := await _in_its_part(page, result["locator"], _by, _table):
                            result, row_ambiguous = {**result, "locator": _in}, False
                    if (
                        result
                        and row_ambiguous
                        and row
                        and row.get("composite")
                        and row.get("rows")
                    ):
                        # The anchor never moves the pick: re-running the
                        # coordinate pick on the chain shipped Smith's link
                        # for a pointer on Bach's (its closest-within-100-px
                        # layer). Only address the element already picked.
                        _in_rows = await _address_pick_in_row_chain(
                            page, row["rows"], row["composite"], result["locator"]
                        )
                        if _in_rows:
                            result = {**result, "locator": _in_rows}
                            logger.info(
                                f"   📌 ROW ANCHOR KEPT: ambiguous anchor, the picked element "
                                f"addressed inside its own rows → '{_in_rows}' "
                                f"(signal: row-anchor-indexed-in-rows)"
                            )
                    if result:
                        _misfit = await check_action_fit(
                            page, result["locator"], action, expected_text
                        )
                        if _misfit:
                            logger.info(
                                f"   ⛔ disambiguated '{result['locator']}' — {_misfit}; trying "
                                f"next selector (signal: action-misfit-rejected)"
                            )
                            continue
                        if row_ambiguous:
                            # Option 1 (owner, 2026-07-08): ambiguous anchor
                            # falls through to today's behavior, flagged so
                            # nlrf can warn — demote, never delete.
                            result["row_anchor_ambiguous"] = True
                        logger.info(
                            f"   ✅ TEXT-FIRST SUCCESS (disambiguated): {result['locator']}"
                        )
                        return result
                else:
                    # G2: no coordinates to disambiguate with, but hidden
                    # duplicates must not kill a visible-unique text match.
                    upgraded = await _upgrade_to_visible_only(page, selector)
                    if upgraded and await check_action_fit(page, upgraded, action, expected_text):
                        logger.info(
                            f"   ⛔ visible-only '{upgraded}' cannot perform '{action}'; trying "
                            f"next selector (signal: action-misfit-rejected)"
                        )
                        continue
                    if upgraded:
                        logger.info(f"   ✅ TEXT-FIRST SUCCESS (visible-only): {upgraded}")
                        return {"locator": upgraded}
                    logger.info(
                        f"   ⚠️ Multiple matches ({count}) for: {selector} (no coords for disambiguation)"
                    )
            # count == 0: no matches, try next
        except Exception as e:
            logger.info(f"   ⚠️ Selector failed: {selector} - {e}")
            pass

    logger.info(f"   ⚠️ TEXT-FIRST: No unique element found for text '{text}'")
    return None


async def _find_element_by_description(
    page, description: str, row_anchor_text: Optional[str] = None
) -> Optional[dict]:
    """
    Fallback: Try to find element by its description when coordinates fail.
    Returns ``{'locator': str}`` if found — with ``row_anchored`` /
    ``row_anchor_base`` stapled on when the G1 rescue built the locator,
    so the payload site classifies the base selector's stability instead
    of the composite (the collapse suffix is structural, not positional).
    Returns None otherwise.

    This is used when document.elementFromPoint() returns BODY/HTML,
    which happens when coordinates land in empty space (common with centered layouts).

    Strategy: Use Playwright's semantic locators based on the element description.
    This is more reliable than coordinate-based approach since it matches what
    the AI "sees" (text, role, label) rather than pixel positions.
    """
    if not description:
        return None

    # Extract key words from description (e.g., "Add Element button" -> ["Add", "Element"])
    # Also handle common variations
    desc_lower = description.lower()
    keywords = (
        description.replace("button", "")
        .replace("link", "")
        .replace("input", "")
        .replace("field", "")
        .strip()
        .split()
    )
    search_text = " ".join(keywords[:3])  # Use first 3 words max

    # Also try the full description as-is (without role words)
    full_text = " ".join(keywords)

    try:
        # Priority-ordered selectors based on Playwright best practices
        # Using semantic locators that match what the AI "sees"
        selectors_to_try = []

        # If description mentions "button", prioritize button locators
        if "button" in desc_lower:
            selectors_to_try.extend(
                [
                    f'role=button[name="{search_text}"]',
                    f'role=button[name="{full_text}"]',
                    f'button:has-text("{search_text}")',
                    f'button >> text="{search_text}"',
                ]
            )

        # If description mentions "link", prioritize link locators
        if "link" in desc_lower:
            selectors_to_try.extend(
                [
                    f'role=link[name="{search_text}"]',
                    f'role=link[name="{full_text}"]',
                    f'a:has-text("{search_text}")',
                ]
            )

        # If description mentions input/field, prioritize input locators
        if "input" in desc_lower or "field" in desc_lower:
            selectors_to_try.extend(
                [
                    f'role=textbox[name="{search_text}"]',
                    f'input[placeholder*="{search_text}"]',
                    f'input[name*="{search_text}"]',
                ]
            )

        # Generic selectors that work for any element type
        selectors_to_try.extend(
            [
                f'text="{search_text}"',
                f'text="{full_text}"',
                f'[aria-label*="{search_text}"]',
                f'[title*="{search_text}"]',
                f'[role="button"]:has-text("{search_text}")',
                f'button:has-text("{search_text}")',
                f'a:has-text("{search_text}")',
            ]
        )

        # Try each selector (bs #60: one Robot would change is never tried)
        for selector in filter(robot_safe, selectors_to_try):
            try:
                count = await page.locator(selector).count()
                if count == 1:
                    logger.info(f"   ✅ Found unique element with semantic locator: {selector}")
                    return {"locator": selector}
                elif count > 1:
                    # G1: row-anchored rescue for per-row action controls.
                    # This path has no coordinates, so ambiguity cannot be
                    # flagged here — it falls through unchanged.
                    if row_anchor_text:
                        row = await _upgrade_to_row_anchor(page, selector, row_anchor_text)
                        if row and row.get("locator"):
                            return {
                                "locator": row["locator"],
                                "row_anchored": True,
                                "row_anchor_base": selector,
                            }
                    # G2: hidden duplicates — unique-among-visible still wins.
                    upgraded = await _upgrade_to_visible_only(page, selector)
                    if upgraded:
                        return {"locator": upgraded}
                    logger.info(f"   ⚠️ Multiple matches ({count}) for: {selector}")
                # count == 0: no matches, try next
            except Exception as e:
                logger.info(f"   ⚠️ Selector failed: {selector} - {e}")
                pass

        logger.warning(f"   ❌ No unique element found for description: {description}")
        return None
    except Exception as e:
        logger.info(f"   Error in fallback search: {e}")
        return None


# =============================================================================
# ACCESSIBILITY API FALLBACK STRATEGY (STEP 2.5)
# =============================================================================
# These functions use Playwright's accessibility features to generate robust
# role-based locators. This is a fallback that queries the LIVE DOM (not cached
# indices), solving stale index issues and working reliably with dynamic content.
# =============================================================================


async def _find_element_by_playwright_role(
    search_context,
    expected_text: str,
    element_description: str,
    iframe_context: Optional[str] = None,
) -> Optional[dict]:
    """
    Find element using Playwright's native getBy* APIs (100% MCP parity).

    This is COORDINATE-INDEPENDENT and follows Microsoft's recommended approach.
    Uses the accessibility tree directly without needing pixel coordinates.

    Priority order (Microsoft/Playwright MCP recommendation):
    1. getByRole with name - Most stable, matches ARIA roles (exact match)
    2. getByLabel - For form inputs with associated labels
    3. getByPlaceholder - For text inputs with placeholder
    4. getByRole (partial) - Role match with partial name
    5. getByAltText - For images with alt attribute
    6. getByTitle - For elements with title attribute

    Args:
        search_context: Page or frame_locator for the target context
        expected_text: The visible text/label to search for
        element_description: Human-readable description for context
        iframe_context: Optional iframe locator for composite locators

    Returns:
        Dict with locator, count, and metadata if found, None otherwise
    """
    if not expected_text or len(expected_text.strip()) < MIN_TEXT_LENGTH:
        return None

    text = expected_text.strip()
    desc_lower = element_description.lower() if element_description else ""
    # bs #60: the role name as shipped ("" = Robot would change it: the role strategies are skipped)
    quoted = quote_value(text, collapse=True)

    logger.info("   🎯 PLAYWRIGHT ROLE: Trying native Playwright accessibility APIs")
    logger.info(f"      Text: '{text[:40]}...' | Description: '{desc_lower[:40]}...'")

    # Map description keywords to likely roles
    role_hints = []
    if any(kw in desc_lower for kw in ["button", "submit", "click", "press"]):
        role_hints.append("button")
    if any(kw in desc_lower for kw in ["link", "navigate", "go to"]):
        role_hints.append("link")
    if any(kw in desc_lower for kw in ["input", "text", "field", "enter", "type"]):
        role_hints.extend(["textbox", "combobox", "searchbox"])
    if any(kw in desc_lower for kw in ["checkbox", "check", "tick"]):
        role_hints.append("checkbox")
    if any(kw in desc_lower for kw in ["radio", "option"]):
        role_hints.append("radio")
    if any(kw in desc_lower for kw in ["tab"]):
        role_hints.append("tab")
    if any(kw in desc_lower for kw in ["menu", "dropdown"]):
        role_hints.extend(["menuitem", "option"])
    if any(kw in desc_lower for kw in ["heading", "title"]):
        role_hints.append("heading")

    # Common ARIA roles to try for interactive elements
    common_roles = [
        "button",
        "link",
        "textbox",
        "combobox",
        "checkbox",
        "radio",
        "tab",
        "menuitem",
        "option",
        "searchbox",
    ]

    # Prioritize hinted roles, then try common roles
    roles_to_try = role_hints + [r for r in common_roles if r not in role_hints]

    # Track what we tried for debugging
    attempts = []

    try:
        # Strategy 1: getByRole with exact name match
        for role in roles_to_try if quoted else ():
            try:
                locator_obj = search_context.get_by_role(role, name=text, exact=True)
                count = await locator_obj.count()
                attempts.append(f'role={role}[name="{text}"] -> {count}')

                if count == 1:
                    # Convert to string locator for Robot Framework compatibility
                    locator_str = f"role={role}[name={quoted}]"
                    locator_str = add_frame(locator_str, iframe_context)

                    logger.info(f"   ✅ PLAYWRIGHT ROLE SUCCESS: {locator_str}")
                    return {
                        "locator": locator_str,
                        "count": 1,
                        "unique": True,
                        "role": role,
                        "accessible_name": text,
                        "element_type": role,
                        "strategy": f"playwright_get_by_role_{role}",
                    }
            except Exception:
                pass  # Role not applicable, continue

        # Strategy 2: getByLabel - for form inputs
        try:
            locator_obj = search_context.get_by_label(text, exact=True)
            count = await locator_obj.count()
            attempts.append(f'label="{text}" -> {count}')

            if count == 1 and (label_css := css_attr("aria-label", text)):
                locator_str = label_css  # Closest RF equivalent
                locator_str = add_frame(locator_str, iframe_context)

                logger.info(f"   ✅ PLAYWRIGHT LABEL SUCCESS: {locator_str}")
                return {
                    "locator": locator_str,
                    "count": 1,
                    "unique": True,
                    "role": "textbox",  # Most common for labeled inputs
                    "accessible_name": text,
                    "element_type": "labeled-input",
                    "strategy": "playwright_get_by_label",
                }
        except Exception:
            pass

        # Strategy 3: getByPlaceholder - for text inputs
        try:
            locator_obj = search_context.get_by_placeholder(text, exact=True)
            count = await locator_obj.count()
            attempts.append(f'placeholder="{text}" -> {count}')

            if count == 1 and (placeholder_css := css_attr("placeholder", text)):
                locator_str = placeholder_css
                locator_str = add_frame(locator_str, iframe_context)

                logger.info(f"   ✅ PLAYWRIGHT PLACEHOLDER SUCCESS: {locator_str}")
                return {
                    "locator": locator_str,
                    "count": 1,
                    "unique": True,
                    "role": "textbox",
                    "accessible_name": text,
                    "element_type": "placeholder-input",
                    "strategy": "playwright_get_by_placeholder",
                }
        except Exception:
            pass

        # Strategy 4: getByRole with partial name match (less strict)
        for role in roles_to_try[:5] if quoted else ():  # Only try top 5 roles for partial match
            try:
                locator_obj = search_context.get_by_role(role, name=text, exact=False)
                count = await locator_obj.count()
                attempts.append(f'role={role}[name~="{text}"] -> {count}')

                if count == 1:
                    locator_str = f"role={role}[name={quoted}]"
                    locator_str = add_frame(locator_str, iframe_context)

                    logger.info(f"   ✅ PLAYWRIGHT ROLE (partial) SUCCESS: {locator_str}")
                    return {
                        "locator": locator_str,
                        "count": 1,
                        "unique": True,
                        "role": role,
                        "accessible_name": text,
                        "element_type": role,
                        "strategy": f"playwright_get_by_role_{role}_partial",
                    }
            except Exception:
                pass

        # Strategy 5: getByAltText - for images (MCP parity)
        try:
            locator_obj = search_context.get_by_alt_text(text, exact=True)
            count = await locator_obj.count()
            attempts.append(f'alt="{text}" -> {count}')

            if count == 1 and (alt_css := css_attr("alt", text)):
                locator_str = alt_css
                locator_str = add_frame(locator_str, iframe_context)

                logger.info(f"   ✅ PLAYWRIGHT ALT TEXT SUCCESS: {locator_str}")
                return {
                    "locator": locator_str,
                    "count": 1,
                    "unique": True,
                    "role": "img",
                    "accessible_name": text,
                    "element_type": "image",
                    "strategy": "playwright_get_by_alt_text",
                }
        except Exception:
            pass

        # Strategy 6: getByTitle - for elements with title attribute (MCP parity)
        try:
            locator_obj = search_context.get_by_title(text, exact=True)
            count = await locator_obj.count()
            attempts.append(f'title="{text}" -> {count}')

            if count == 1 and (title_css := css_attr("title", text)):
                locator_str = title_css
                locator_str = add_frame(locator_str, iframe_context)

                logger.info(f"   ✅ PLAYWRIGHT TITLE SUCCESS: {locator_str}")
                return {
                    "locator": locator_str,
                    "count": 1,
                    "unique": True,
                    "role": "generic",
                    "accessible_name": text,
                    "element_type": "titled-element",
                    "strategy": "playwright_get_by_title",
                }
        except Exception:
            pass

        # Log attempts for debugging
        logger.info("   ⚠️ PLAYWRIGHT ROLE: No unique match found")
        if attempts:
            logger.info(f"      Tried: {', '.join(attempts[:5])}...")

        return None

    except Exception as e:
        logger.warning(f"   ⚠️ PLAYWRIGHT ROLE error: {e}")
        return None


async def _find_element_via_accessibility_tree(
    page,
    expected_text: Optional[str] = None,
    element_description: Optional[str] = None,
    iframe_context: Optional[str] = None,
) -> Optional[dict]:
    """
    STEP 2.5c: Full Accessibility Tree Search (MCP Parity)

    Uses Playwright's NATIVE accessibility APIs to search the entire page.
    No custom JavaScript - automatically benefits from Playwright updates.

    Capabilities:
    - Full Accessibility Tree: Uses Playwright's built-in getBy* methods
    - Tree Search: Searches all elements by role/text/label
    - Fallback Matching: Exact → Partial → Contains (via regex)
    - No Coordinate Dependency: Pure text/role based search

    Args:
        page: Playwright page object
        expected_text: Text to search for in element names
        element_description: Description to derive role hints
        iframe_context: Optional iframe locator prefix

    Returns:
        Dict with locator, count, and metadata if found, None otherwise
    """
    import re

    if not expected_text:
        return None

    logger.info(f"   🌳 STEP 2.5c: Searching via Playwright native APIs for '{expected_text}'")

    # Derive role hints from description
    desc_lower = element_description.lower() if element_description else ""
    # q05 guard (ii): a description that names a field/input must never
    # resolve to a bare text node — get_by_text matches the LABEL when the
    # agent passes the label's text as expected_text, and a fill/Get Classes
    # target that is a <label> fails or lies at runtime.
    is_field_description = any(kw in desc_lower for kw in ("field", "input", "textbox", "text box"))
    role_hints = []
    if any(kw in desc_lower for kw in ["button", "submit", "click"]):
        role_hints.append("button")
    if any(kw in desc_lower for kw in ["link", "navigate", "go to", "menu"]):
        role_hints.append("link")
    if any(kw in desc_lower for kw in ["input", "text", "field", "enter", "type", "search"]):
        role_hints.extend(["textbox", "combobox", "searchbox"])
    if any(kw in desc_lower for kw in ["checkbox", "check"]):
        role_hints.append("checkbox")
    if any(kw in desc_lower for kw in ["dropdown", "select"]):
        role_hints.extend(["combobox", "listbox"])

    # If no role hints from description, try all common roles
    if not role_hints:
        role_hints = ["link", "button", "textbox", "combobox", "checkbox", "menuitem", "tab"]

    # Create regex pattern for flexible matching
    escaped_text = re.escape(expected_text)
    text_pattern = re.compile(escaped_text, re.IGNORECASE)
    # bs #60: the name as the shipped string spells it; "" = Robot would change it, the
    # role and text strategies are skipped (the label strategy below still runs).
    quoted = quote_value(expected_text, collapse=True)

    try:
        # Strategy 1: Try role-based search with Playwright's get_by_role
        # This uses Playwright's built-in accessibility tree traversal
        for role in role_hints if quoted else ():
            try:
                # Exact match
                locator_obj = page.get_by_role(role, name=expected_text, exact=True)
                count = await locator_obj.count()

                if count == 1:
                    locator_str = f"role={role}[name={quoted}]"
                    locator_str = add_frame(locator_str, iframe_context)

                    logger.info(f"   ✅ NATIVE API SUCCESS (exact): {locator_str}")
                    return {
                        "locator": locator_str,
                        "count": 1,
                        "unique": True,
                        "role": role,
                        "accessible_name": expected_text,
                        "element_type": role,
                        "strategy": "playwright_native_exact",
                    }

                # Partial match (case-insensitive, substring)
                locator_obj = page.get_by_role(role, name=expected_text, exact=False)
                count = await locator_obj.count()

                if count == 1:
                    locator_str = f"role={role}[name={quoted}]"
                    locator_str = add_frame(locator_str, iframe_context)

                    logger.info(f"   ✅ NATIVE API SUCCESS (partial): {locator_str}")
                    return {
                        "locator": locator_str,
                        "count": 1,
                        "unique": True,
                        "role": role,
                        "accessible_name": expected_text,
                        "element_type": role,
                        "strategy": "playwright_native_partial",
                    }

                # Regex match for more flexible matching
                locator_obj = page.get_by_role(role, name=text_pattern)
                count = await locator_obj.count()

                if count == 1:
                    locator_str = f"role={role}[name={quoted}]"
                    locator_str = add_frame(locator_str, iframe_context)

                    logger.info(f"   ✅ NATIVE API SUCCESS (regex): {locator_str}")
                    return {
                        "locator": locator_str,
                        "count": 1,
                        "unique": True,
                        "role": role,
                        "accessible_name": expected_text,
                        "element_type": role,
                        "strategy": "playwright_native_regex",
                    }

            except Exception as e:
                logger.debug(f"   Role {role} search failed: {e}")
                continue

        async def _text_match_is_form_control(locator_obj) -> bool:
            """q05 guard (ii): for field/input descriptions, a unique
            get_by_text match is acceptable only when it IS a form control
            (getByText matches inputs by value) or a contenteditable
            editor — never a bare label/text node."""
            try:
                info = await locator_obj.first.evaluate(
                    "el => ({tag: el.tagName, isContentEditable: "
                    "!!el.isContentEditable, id: el.id || '', "
                    "name: el.getAttribute('name') || ''})"
                )
            except Exception:
                return False
            tag = (info.get("tag") or "").lower()
            if tag in ("input", "textarea", "select") or info.get("isContentEditable"):
                return True
            logger.info(
                f"   ⛔ Unique text match is <{tag}>, not a form control — "
                f"rejected for field description "
                f"(signal: text-node-rejected-for-field-description)"
            )
            return False

        # Strategy 2: Try get_by_text (searches visible text content)
        try:
            locator_obj = page.get_by_text(expected_text, exact=True)
            count = await locator_obj.count()

            if (
                count == 1
                and quoted
                and (not is_field_description or await _text_match_is_form_control(locator_obj))
            ):
                # Get the text locator string
                locator_str = f"text={quoted}"
                locator_str = add_frame(locator_str, iframe_context)

                logger.info(f"   ✅ NATIVE TEXT SUCCESS: {locator_str}")
                return {
                    "locator": locator_str,
                    "count": 1,
                    "unique": True,
                    "accessible_name": expected_text,
                    "element_type": "text",
                    "strategy": "playwright_get_by_text",
                }
        except Exception:
            pass

        # Strategy 3: Try get_by_text with partial match
        try:
            locator_obj = page.get_by_text(expected_text, exact=False)
            count = await locator_obj.count()

            if (
                count == 1
                and quoted
                and (not is_field_description or await _text_match_is_form_control(locator_obj))
            ):
                locator_str = f"text={quoted}"
                locator_str = add_frame(locator_str, iframe_context)

                logger.info(f"   ✅ NATIVE TEXT (partial) SUCCESS: {locator_str}")
                return {
                    "locator": locator_str,
                    "count": 1,
                    "unique": True,
                    "accessible_name": expected_text,
                    "element_type": "text",
                    "strategy": "playwright_get_by_text_partial",
                }
        except Exception:
            pass

        # Strategy 4: Try get_by_label (for form elements).
        # get_by_label resolves the label ASSOCIATION to the control itself,
        # but 'label="..."' is NOT a valid locator engine at runtime
        # (Playwright: Unknown engine "label"; live-verified 2026-07-17,
        # zero lifetime emissions) — so emit the resolved control's own
        # attributes instead: id= first, then css tag[name=]. No runtime-
        # valid resolution -> fall through, never the broken label= string.
        try:
            locator_obj = page.get_by_label(expected_text, exact=False)
            count = await locator_obj.count()

            if count == 1:
                info = await locator_obj.first.evaluate(
                    "el => ({tag: el.tagName, isContentEditable: "
                    "!!el.isContentEditable, id: el.id || '', "
                    "name: el.getAttribute('name') || ''})"
                )
                tag = (info.get("tag") or "").lower()
                candidates = []
                if info.get("id"):
                    candidates.append(f"id={info['id']}")
                name_css = css_attr("name", str(info.get("name") or ""))
                if name_css and tag:
                    candidates.append(f"{tag}{name_css}")
                for resolved in filter(robot_safe, candidates):  # bs #60
                    if await page.locator(resolved).count() == 1:
                        locator_str = add_frame(resolved, iframe_context)
                        logger.info(
                            f"   ✅ NATIVE LABEL SUCCESS: {locator_str} "
                            f"(signal: label-resolved-to-control)"
                        )
                        return {
                            "locator": locator_str,
                            "count": 1,
                            "unique": True,
                            "accessible_name": expected_text,
                            "element_type": tag or "label",
                            "strategy": "playwright_get_by_label_resolved",
                        }
                logger.info(
                    "   ⚠️ get_by_label matched but the control has no "
                    "unique id/name — skipping (label= is not runtime-valid)"
                )
        except Exception:
            pass

        logger.info(f"   ⚠️ Native API search found no unique match for '{expected_text}'")
        return None

    except Exception as e:
        logger.warning(f"   ⚠️ Native API search error: {e}")
        return None


async def _get_element_accessibility_info(search_context, x: float, y: float) -> Optional[dict]:
    """
    Query the live DOM to get accessibility information for element at coordinates.

    Unlike cached element indices, this always reflects the CURRENT page state,
    solving stale index issues after search/filter/AJAX operations.

    Args:
        search_context: Page or frame_locator for the target context
        x, y: Coordinates of the target element

    Returns:
        Dict with role, accessible name, and other info, or None if failed
    """
    try:
        result = await search_context.evaluate(
            """
            ({x, y}) => {
                const element = document.elementFromPoint(x, y);
                if (!element) return null;
                
                // Get explicit role or derive from HTML semantics
                const explicitRole = element.getAttribute('role');
                const tagName = element.tagName.toLowerCase();
                
                // Map common HTML elements to implicit ARIA roles
                let implicitRole = null;
                if (tagName === 'button') implicitRole = 'button';
                else if (tagName === 'a' && element.hasAttribute('href')) implicitRole = 'link';
                else if (tagName === 'input') {
                    const type = element.getAttribute('type') || 'text';
                    if (type === 'checkbox') implicitRole = 'checkbox';
                    else if (type === 'radio') implicitRole = 'radio';
                    else if (type === 'submit' || type === 'button') implicitRole = 'button';
                    else if (type === 'search') implicitRole = 'searchbox';
                    else implicitRole = 'textbox';
                }
                else if (tagName === 'textarea') implicitRole = 'textbox';
                else if (tagName === 'select') implicitRole = 'combobox';
                else if (tagName === 'table') implicitRole = 'table';
                else if (tagName === 'tr') implicitRole = 'row';
                else if (tagName === 'td') implicitRole = 'cell';
                else if (tagName === 'th') implicitRole = 'columnheader';
                else if (tagName === 'ul' || tagName === 'ol') implicitRole = 'list';
                else if (tagName === 'li') implicitRole = 'listitem';
                else if (tagName === 'nav') implicitRole = 'navigation';
                else if (tagName === 'dialog') implicitRole = 'dialog';
                else if (['h1','h2','h3','h4','h5','h6'].includes(tagName)) implicitRole = 'heading';
                else if (tagName === 'img') implicitRole = 'img';
                
                const role = explicitRole || implicitRole;
                
                // Get accessible name following W3C AccName algorithm
                let accessibleName = null;
                
                // 1. aria-labelledby
                const labelledBy = element.getAttribute('aria-labelledby');
                if (labelledBy) {
                    const labels = labelledBy.split(' ')
                        .map(id => document.getElementById(id)?.textContent?.trim())
                        .filter(Boolean);
                    if (labels.length) accessibleName = labels.join(' ');
                }
                
                // 2. aria-label
                if (!accessibleName) {
                    accessibleName = element.getAttribute('aria-label');
                }
                
                // 3. Associated label for form elements
                if (!accessibleName && element.id) {
                    const label = document.querySelector(`label[for="${element.id}"]`);
                    if (label) accessibleName = label.textContent?.trim();
                }
                
                // 4. title attribute
                if (!accessibleName) {
                    accessibleName = element.getAttribute('title');
                }
                
                // 5. For buttons/links, use text content (never inside a hidden-value element, D16)
                if (!accessibleName && !"""
            + HIDES_TEXT_JS
            + """(element)) {
                    const interactiveRoles = ['button', 'link', 'tab', 'menuitem', 'option'];
                    if (interactiveRoles.includes(role) || ['BUTTON', 'A'].includes(element.tagName)) {
                        const text = element.textContent?.trim();
                        if (text && text.length < 100) accessibleName = text;
                    }
                }
                
                // 6. alt for images
                if (!accessibleName && tagName === 'img') {
                    accessibleName = element.getAttribute('alt');
                }
                
                // 7. placeholder for inputs
                if (!accessibleName && ['input', 'textarea'].includes(tagName)) {
                    accessibleName = element.getAttribute('placeholder');
                }
                
                // Check if element is part of a collection
                const collectionRoles = ['row', 'listitem', 'option', 'treeitem', 'menuitem', 'cell', 'gridcell'];
                const isCollection = collectionRoles.includes(role);
                
                return {
                    role: role,
                    accessibleName: accessibleName,
                    tagName: tagName,
                    isCollection: isCollection,
                    id: element.id || null,
                    className: element.className || null
                };
            }
        """,
            {"x": x, "y": y},
        )

        if result:
            logger.info(
                f"   🔍 Accessibility info: role={result.get('role')}, name='{str(result.get('accessibleName', ''))[:30]}...'"
            )
        return result

    except Exception as e:
        logger.warning(f"   ⚠️ Failed to get accessibility info: {e}")
        return None


async def _find_table_via_accessibility(
    search_context, x: float, y: float, expected_text: Optional[str] = None
) -> Optional[dict]:
    """
    Specialized table/grid detection using accessibility API.

    Handles tables that standard CSS selectors miss:
    - React-Table, AG Grid, MUI Table (via role attributes)
    - Custom data grids with proper ARIA markup
    - Dynamic tables after filtering/searching
    """
    try:
        # JavaScript to detect table/grid and extract ALL visible data row texts
        table_info = await search_context.evaluate(
            """
            ({x, y, expectedText}) => {
                let element = document.elementFromPoint(x, y);
                if (!element) return { found: false };
                
                let current = element;
                let rowElement = null;
                
                while (current && current !== document.body) {
                    const role = current.getAttribute('role');
                    const tag = current.tagName.toLowerCase();
                    
                    if (role === 'row' || tag === 'tr') {
                        rowElement = current;
                    }
                    
                    if (role === 'grid' || role === 'table' || tag === 'table') {
                        const rows = current.querySelectorAll('[role="row"], tr');
                        
                        // Filter out header rows (containing th or with columnheader role)
                        const dataRows = Array.from(rows).filter(r => {
                            const isHeader = r.querySelector('th') || 
                                           r.getAttribute('role') === 'columnheader' ||
                                           r.closest('thead');
                            return !isHeader;
                        });
                        
                        // Extract text content from ALL data rows (skip empty but keep all non-empty)
                        const rowTexts = dataRows
                            .map(r => r.textContent.trim())
                            .filter(text => text.length > 0);  // Skip blank rows
                        
                        // Find the best CSS selector for targeting data rows
                        // Priority: 1) role=row not in header, 2) tbody tr, 3) common table patterns
                        let rowSelector = null;
                        let selectorType = null;
                        
                        // Try React-Table pattern first (most specific)
                        const rtRows = current.querySelectorAll('.rt-tbody .rt-tr-group');
                        if (rtRows.length > 0) {
                            rowSelector = '.rt-tbody .rt-tr-group';
                            selectorType = 'react-table';
                        }
                        // Try standard table tbody rows
                        else if (tag === 'table') {
                            const tbodyRows = current.querySelectorAll('tbody tr');
                            if (tbodyRows.length > 0) {
                                rowSelector = 'tbody tr';
                                selectorType = 'html-table';
                            }
                        }
                        // Try ARIA grid with rowgroup (excludes header)
                        else if (role === 'grid') {
                            const rowgroupRows = current.querySelectorAll('[role="rowgroup"]:not(:first-child) [role="row"]');
                            if (rowgroupRows.length > 0) {
                                rowSelector = '[role="rowgroup"]:not(:first-child) [role="row"]';
                                selectorType = 'aria-grid';
                            } else {
                                // Fallback: all rows except those with th
                                rowSelector = '[role="row"]:not(:has(th)):not([role="columnheader"])';
                                selectorType = 'aria-row-generic';
                            }
                        }
                        // Generic fallback using role=row
                        if (!rowSelector) {
                            rowSelector = '[role="row"]';
                            selectorType = 'role-row-generic';
                        }
                        
                        return {
                            found: true,
                            role: role || (tag === 'table' ? 'table' : null),
                            ariaLabel: current.getAttribute('aria-label'),
                            totalRows: rows.length,
                            dataRowCount: dataRows.length,
                            visibleRowCount: rowTexts.length,
                            hadRowElement: !!rowElement,
                            tag: tag,
                            rowTexts: rowTexts,
                            rowSelector: rowSelector,
                            selectorType: selectorType
                        };
                    }
                    current = current.parentElement;
                }
                // No table/grid found - return debug info about what we found
                return { 
                    found: false, 
                    debugInfo: element ? `tag=${element.tagName.toLowerCase()}, role=${element.getAttribute('role')}, class=${element.className?.substring(0,50)}` : 'no element at coords'
                };
            }
        """,
            {"x": x, "y": y, "expectedText": expected_text},
        )

        if not table_info.get("found"):
            # Debug: Log what we found at coordinates
            debug_info = table_info.get("debugInfo", "No debug info")
            logger.info(f"   ⚠️ No table/grid found at coordinates ({x}, {y})")
            logger.info(f"   🔍 Debug: {debug_info}")
            return None

        visible_rows = table_info.get("visibleRowCount", 0)
        data_rows = table_info.get("dataRowCount", 0)
        row_texts = table_info.get("rowTexts", [])
        row_selector = table_info.get("rowSelector", "role=row")
        selector_type = table_info.get("selectorType", "generic")

        logger.info(
            f"   📊 Found {table_info.get('role') or 'table'} with {data_rows} data rows ({visible_rows} non-empty)"
        )
        logger.info(f"   📍 Row selector: {row_selector} (type: {selector_type})")

        role = table_info.get("role") or "table"
        aria_label = table_info.get("ariaLabel")

        # Verify the row selector works
        actual_count = await search_context.locator(row_selector).count()

        if actual_count == 0:
            # Fallback to role=row if specific selector fails
            logger.info(f"   ⚠️ Selector '{row_selector}' found 0 matches, falling back to role=row")
            row_selector = "role=row"
            actual_count = await search_context.locator(row_selector).count()

        if actual_count == 0:
            logger.info("   ⚠️ No rows found with any selector")
            return None

        logger.info(f"   ✅ Verified: {actual_count} rows found with '{row_selector}'")

        # Log first few row texts for debugging (limit to 3)
        if row_texts:
            for i, text in enumerate(row_texts[:3]):
                preview = text[:60] + "..." if len(text) > 60 else text
                logger.info(f"   📝 Row {i + 1}: {preview}")
            if len(row_texts) > 3:
                logger.info(f"   📝 ... and {len(row_texts) - 3} more rows")

        # Return result with ALL row data for FOR loop validation in Robot Framework
        return {
            "locator": row_selector,  # Locator for ALL data rows (not pre-filtered)
            "count": actual_count,
            "unique": False,  # Always False for table rows (collection)
            "role": "row",
            # Canonical collection vocabulary (same as the classifier's <tr>/<li>
            # verdict and the collection handler). Routes the assembler's FOR-loop
            # block and is exempt from the re-ranker's unique-locator filter and
            # the validation gate's count==1 rule. Was "table-rows", which nothing
            # downstream routed on.
            "element_type": "collection",
            "strategy": f"accessibility_table_{selector_type}",
            # Additional metadata for validation
            "row_texts": row_texts,  # Actual text content of each row
            "visible_row_count": visible_rows,
            "validation_text": expected_text,  # Text to validate each row contains
            "table_role": role,
            "table_label": aria_label,
        }

    except Exception as e:
        logger.warning(f"   ⚠️ Table accessibility detection failed: {e}")
        return None


async def _find_element_via_accessibility(
    page,
    x: float,
    y: float,
    element_description: str,
    expected_text: Optional[str] = None,
    search_context=None,
    iframe_context: Optional[str] = None,
    is_collection: Optional[bool] = None,  # Agent's flag; False refuses many (bs #93)
    group_mark: Optional[bool] = None,  # NLRF's word; False: no table detection, one element
) -> Optional[dict]:
    """
    STEP 2.5: Accessibility API Fallback Strategy

    Uses Playwright's live DOM query to generate robust role-based locators.
    Queries CURRENT page state (not stale indices), works after search/filter.

    Browser Library Compatible Output:
    - role=button[name="Submit"]
    - role=grid
    - role=row
    - role=textbox[name="Search"]
    """
    logger.info("=" * 60)
    logger.info("STEP 2.5: Trying ACCESSIBILITY API fallback")
    logger.info("=" * 60)

    ctx = search_context if search_context is not None else page
    desc_lower = element_description.lower() if element_description else ""

    # === STRATEGY 2.5a: COORDINATE-INDEPENDENT (Playwright Native APIs) ===
    # Try this FIRST - uses getByRole, getByLabel, etc. without coordinates
    # This is the Microsoft-recommended approach for accessibility
    if expected_text:
        pw_role_result = await _find_element_by_playwright_role(
            ctx, expected_text, element_description, iframe_context
        )
        if pw_role_result:
            logger.info(
                f"   ✅ STEP 2.5a SUCCESS (coordinate-independent): {pw_role_result['locator']}"
            )
            return pw_role_result
        logger.info(
            "   ⚠️ STEP 2.5a: Coordinate-independent approach failed, trying coordinate-based..."
        )

    # === STRATEGY 2.5b: COORDINATE-DEPENDENT (original approach) ===
    # Falls back to querying element at coordinates when no expected_text or 2.5a fails

    # Check for table/grid request
    table_keywords = ["table", "grid", "row", "rows", "cell", "data", "result", "record", "entry"]
    is_table_request = any(kw in desc_lower for kw in table_keywords)

    if is_table_request and group_mark is False and is_collection is not True:
        logger.info(
            "   📌 TABLE ROWS NOT TRIED: the plan says one element (signal: mark-false-refuses-many)"
        )
    elif is_table_request:
        logger.info("   🔍 Description suggests table/grid - trying table detection")
        table_result = await _find_table_via_accessibility(ctx, x, y, expected_text)

        if table_result:
            table_result["locator"] = add_frame(table_result["locator"], iframe_context)
            logger.info(f"   ✅ ACCESSIBILITY TABLE: {table_result['locator']}")
            return table_result

    acc_info = await _get_element_accessibility_info(ctx, x, y)

    if not acc_info or not acc_info.get("role"):
        logger.info(f"   ⚠️ No accessibility role found at coordinates ({x}, {y})")
        return None

    role = acc_info["role"]
    accessible_name = acc_info.get("accessibleName")
    role_is_collection = acc_info.get("isCollection", False)

    if accessible_name:
        # D2 (dialog-clobber): normalize whitespace BEFORE the name enters
        # any locator string. aria-sourced names can carry newlines (the
        # announcement-modal name did); a newline truncates the .robot
        # variable line and the selector dies at runtime, invisible to
        # dryrun. Playwright's role-engine name matching normalizes
        # whitespace itself, so the normalized form matches whenever the
        # raw form does.
        accessible_name = " ".join(str(accessible_name).split())

    quoted = quote_value(accessible_name) if accessible_name else ""
    if accessible_name and not quoted:
        return None  # bs #60: Robot would change the name; the cascade goes on
    if accessible_name:
        locator = f"role={role}[name={quoted}]"
    else:
        locator = f"role={role}"

    try:
        count = await ctx.locator(locator).count()

        if count == 0 and accessible_name:
            logger.info(f"   ⚠️ Role locator found 0 matches: {locator}")

            # Strategy 2.5b-1: Try Playwright's native get_by_role with EXACT match
            try:
                native_locator = ctx.get_by_role(role, name=accessible_name, exact=True)
                native_count = await native_locator.count()
                if native_count == 1:
                    locator = f"role={role}[name={quoted}]"
                    count = native_count
                    logger.info(f"   ✅ Playwright native exact match found: {locator}")
            except Exception:
                pass

            # Strategy 2.5b-2: Try Playwright's native get_by_role with PARTIAL match
            if count == 0:
                try:
                    native_locator = ctx.get_by_role(role, name=accessible_name, exact=False)
                    native_count = await native_locator.count()
                    if native_count == 1:
                        locator = f"role={role}[name={quoted}]"
                        count = native_count
                        logger.info(f"   ✅ Playwright native partial match found: {locator}")
                except Exception:
                    pass

            # Strategy 2.5b-3: Try CSS contains text selector
            if count == 0:
                try:
                    text_locator = f"{role}:has-text({quoted})"
                    text_count = await ctx.locator(text_locator).count()
                    if text_count == 1:
                        locator = f"role={role}:has-text({quoted})"
                        count = text_count
                        logger.info(f"   ✅ Text contains match found: {locator}")
                except Exception:
                    pass

            # Strategy 2.5b-4: Try role with normalized whitespace
            if count == 0:
                try:
                    normalized_name = " ".join(accessible_name.split())
                    if normalized_name != accessible_name:
                        norm_locator = f'role={role}[name="{normalized_name}"]'
                        norm_count = await ctx.locator(norm_locator).count()
                        if norm_count == 1:
                            locator = norm_locator
                            count = norm_count
                            logger.info(f"   ✅ Normalized whitespace match found: {locator}")
                except Exception:
                    pass

            # If all strategies failed, try STEP 2.5c (Full Accessibility Tree Search)
            if count == 0:
                logger.info(
                    f"   ⚠️ All 2.5b matching strategies failed for '{accessible_name}' - trying 2.5c tree search..."
                )
                tree_result = await _find_element_via_accessibility_tree(
                    page, expected_text, element_description, iframe_context
                )
                if tree_result:
                    return tree_result
                return None

        if count == 0:
            return None

        # Only accept unique locators (count=1) for non-collection elements
        if count > 1 and role_is_collection and is_collection is False:
            logger.info(
                "   📌 MANY MATCHES REFUSED: the agent flagged is_collection=False, so the "
                f"ARIA collection role {locator} ({count} matches) is not accepted "
                "(signal: flag-false-refuses-many)"
            )
        if count > 1 and (not role_is_collection or is_collection is False):
            logger.info(
                f"   ❌ Accessibility locator not unique: {locator} ({count} matches) - trying 2.5c tree search..."
            )
            tree_result = await _find_element_via_accessibility_tree(
                page, expected_text, element_description, iframe_context
            )
            if tree_result:
                return tree_result
            return None

        locator = add_frame(locator, iframe_context)

        logger.info(f"   ✅ ACCESSIBILITY SUCCESS: {locator} ({count} matches)")

        return {
            "locator": locator,
            "count": count,
            "unique": count == 1 and not role_is_collection,
            "role": role,
            "accessible_name": accessible_name,
            "element_type": role if count == 1 else "collection",  # NLRF reads a group by it
            "strategy": "accessibility_role",
        }

    except Exception as e:
        logger.warning(f"   ⚠️ Error validating accessibility locator: {e}")
        return None


def _attach_classifier_metadata(
    result: dict,
    type_info,
    probe_result: Optional[dict],
    vision_type_hint: Optional[str],
) -> None:
    """
    Stamp the classifier verdict + DOM probe verdict + vision hint onto
    a successful handler result. Lets the Code Assembler route on
    structured signals instead of guessing from element_type alone, and
    gives debug tooling a clean trail when classification was wrong.
    """
    if "element_type" not in result:
        result["element_type"] = type_info.primary_type
    result.setdefault("dropdown_framework", type_info.framework or "")
    result["classifier_confidence"] = type_info.confidence
    result["classifier_signals"] = list(type_info.signals)
    if probe_result is not None:
        result["dom_probe_confirmed"] = probe_result["confirmed"]
        result["dom_probe_framework"] = probe_result["framework"]
        result["dom_probe_signals"] = probe_result["signals"]
    if vision_type_hint:
        result["vision_type_hint"] = vision_type_hint


def _build_element_data_candidates(element_data: dict) -> list[dict]:
    """
    Build prioritized locator candidates from browser-use DOM attributes.

    Pure candidate generation for STEP 0 (element-data locators): direct
    attributes first (id, test id, name, aria-label, placeholder), then
    parent-context CSS for elements without id/name. Uniqueness validation
    happens in the caller.
    """
    locator_candidates = []

    # Priority 1: ID (most stable — unless the VALUE is session-generated;
    # stability demotes those below stable candidates in the caller's sort)
    if element_data.get("id"):
        element_id_val = element_data["id"]
        id_stability = score_stability("id", element_id_val)
        # bs #60: an id that is not a plain CSS identifier ships as [id="…"] ("-side",
        # "form:main", "a.b", "123"; a bare "#-side" cell is a Robot comment), "#id"
        # otherwise; skipped if it cannot be quoted.
        id_css = css_id(element_id_val)
        if id_css:
            bare = id_css.startswith("#")
            if bare:
                id_strategy = "ID selector from element_data"
            elif element_id_val.isdigit():
                id_strategy = "ID attribute selector (numeric ID)"
            else:
                id_strategy = "ID attribute selector"
            locator_candidates.append(
                {
                    "locator": id_css,
                    "type": "id" if bare else "id-attr",
                    "priority": PRIORITY_ID,
                    "strategy": id_strategy,
                    "stability": id_stability,
                }
            )

    # Priority 2: test attribute (very stable for testing)
    # dataTestId may have been sourced from data-test rather than data-testid
    # (see _extract_dom_node_attributes) — emit the attribute that actually
    # exists on the element or the selector matches 0 elements.
    if element_data.get("dataTestId"):
        test_attr = element_data.get("dataTestAttr") or "data-testid"
        locator_candidates.append(
            {
                "locator": f'[{test_attr}="{element_data["dataTestId"]}"]',
                "type": test_attr,
                "priority": PRIORITY_TEST_ID,
                "strategy": f"{test_attr} from element_data",
                "stability": score_stability(test_attr, element_data["dataTestId"]),
            }
        )

    # Priority 3: name attribute
    if element_data.get("name"):
        locator_candidates.append(
            {
                "locator": f'[name="{element_data["name"]}"]',
                "type": "name",
                "priority": PRIORITY_NAME,
                "strategy": "Name attribute from element_data",
                "stability": score_stability("name", element_data["name"]),
            }
        )

    # Priority 4: aria-label (with role if available)
    if element_data.get("ariaLabel"):
        aria_label = element_data["ariaLabel"]
        # aria-labels carry visible content: "Cart (3 items)" dies at RF
        # runtime when the count changes (B3).
        aria_stability = VOLATILE if is_dynamic_text(aria_label) else STABLE
        role = element_data.get("role")
        if role:
            locator_candidates.append(
                {
                    "locator": f'[role="{role}"][aria-label="{aria_label}"]',
                    "type": "aria-role",
                    "priority": PRIORITY_ARIA_LABEL,
                    "strategy": "ARIA label + role from element_data",
                    "stability": aria_stability,
                }
            )
        else:
            locator_candidates.append(
                {
                    "locator": f'[aria-label="{aria_label}"]',
                    "type": "aria-label",
                    "priority": PRIORITY_ARIA_LABEL,
                    "strategy": "ARIA label from element_data",
                    "stability": aria_stability,
                }
            )

    # Priority 5: placeholder (for inputs)
    if element_data.get("placeholder"):
        locator_candidates.append(
            {
                "locator": f'[placeholder="{element_data["placeholder"]}"]',
                "type": "placeholder",
                "priority": PRIORITY_PLACEHOLDER,
                "strategy": "Placeholder attribute from element_data",
                "stability": STABLE,
            }
        )

    # Priority 5.5: Parent-context CSS locators (for elements without id/name)
    # When element lacks direct id/name but has parent with id/class, generate
    # stable CSS selectors like "#parentId input" or ".parentClass input"
    # This is MORE STABLE than xpath because it uses semantic anchors
    if not element_data.get("id") and not element_data.get("name"):
        tag_name = element_data.get("tagName", "")
        parent_id = element_data.get("parentId", "")
        # STEP-0 (_extract_dom_node_attributes) emits the parent's classes as
        # `parentClassName`; only the coordinate-shape payload uses
        # `parentClass`. Read the STEP-0 key first, else this fallback is dead
        # on its only caller's payload.
        parent_class = element_data.get("parentClassName", "") or element_data.get(
            "parentClass", ""
        )
        input_type = element_data.get("type", "")

        # Build CSS selector using parent context
        parent_id_css = css_id(parent_id)
        if parent_id_css and tag_name:
            # Use parent id + tag name (e.g., "#formContainer input")
            css_locator = f"{parent_id_css} {tag_name}"
            if input_type:
                # Be more specific for inputs (e.g., "#formContainer input[type='text']")
                css_locator = f'{parent_id_css} {tag_name}[type="{input_type}"]'
            locator_candidates.append(
                {
                    "locator": css_locator,
                    "type": "parent-id-css",
                    "priority": PRIORITY_CSS_PARENT_ID,
                    "strategy": f"Parent ID context + tag (#{parent_id} {tag_name})",
                    "stability": score_stability("id", parent_id),
                }
            )
            logger.info(f"   📋 Added parent-context CSS: {css_locator}")

        elif parent_class and tag_name:
            # Use first significant class from parent (quoted when not plain)
            first_class = parent_class.split()[0] if " " in parent_class else parent_class
            class_css = css_class(first_class)
            if class_css:
                css_locator = f"{class_css} {tag_name}"
                if input_type:
                    css_locator = f'{class_css} {tag_name}[type="{input_type}"]'
                locator_candidates.append(
                    {
                        "locator": css_locator,
                        "type": "parent-class-css",
                        "priority": PRIORITY_CSS_CLASS,
                        "strategy": f"Parent class context + tag (.{first_class} {tag_name})",
                        "stability": score_stability("class", first_class),
                    }
                )
                logger.info(f"   📋 Added parent-context CSS: {css_locator}")

    return [c for c in locator_candidates if robot_safe(str(c["locator"]))]  # bs #60


# Candidate types that identify the ELEMENT ITSELF. Parent-context CSS is
# deliberately absent: it describes the neighbourhood, so its existence says
# nothing about whether this element can be found semantically.
#
# Allowlist, not denylist, and the direction of the failure is the reason. A
# genuinely semantic type added here and forgotten makes the gate stricter —
# more elements route to TEXT-FIRST, which is the pre-2026-07-22 behaviour and
# safe. A new NON-semantic type under a denylist would silently re-enable the
# xpath branch, which is the bug this exists to prevent.
# test_semantic_gate.test_every_emitted_type_is_classified holds the set in
# sync with what _build_element_data_candidates can emit.
_SEMANTIC_CANDIDATE_TYPES = frozenset(
    {
        "id",
        "id-attr",
        "data-testid",
        "data-test",
        "name",
        "aria-role",
        "aria-label",
        "placeholder",
    }
)


def _has_semantic_locators(locator_candidates: list[dict]) -> bool:
    """Does this element have a candidate that identifies IT, rather than
    where it sits?

    Gates the shortened-/full-xpath branch in
    ``_generate_locators_from_element_data``. The question it answers is "is
    there something better than text to try first?" — and a parent-context
    CSS selector is not, because it may match every sibling.

    Why this is not ``len(locator_candidates) > 0`` (2026-07-22, ``9e3fe36``):
    repairing the parentClassName read made the parent-context branch fire for
    every no-id/no-name element with a classed parent. On the ASTPP sidebar
    that candidate is ``.menuclass a`` — 16 matches, fails validation, wins
    nothing — but its mere presence flipped the gate, enabled the xpath
    branch, and STEP 0 then returned a positional suffix instead of declining
    to TEXT-FIRST. A candidate that fails validation was gating the decision
    to abandon semantic locators.
    """
    return any(c.get("type") in _SEMANTIC_CANDIDATE_TYPES for c in locator_candidates)


async def _generate_locators_from_element_data(
    search_context,  # Can be page or frame_locator when in iframe context
    element_data: dict[str, Any],
    element_id: str,
    element_description: str,
    expected_text: Optional[str] = None,
    iframe_context: Optional[str] = None,  # Pass iframe context to allow xpath for iframe elements
    confirmed_coords: Optional[tuple] = None,  # (x, y) from browser-use for coordinate validation
    vision_type_hint: Optional[str] = None,  # LLM's visual classification (1 of 2 sources of truth)
    vision_framework_hint: Optional[str] = None,  # LLM's framework guess
    page=None,  # Page-level reference for DOM probe (vs. search_context which can be frame_locator)
    row_anchor_text: Optional[str] = None,  # Row-identifying datum from the QA step (G1/Task B)
    action: Optional[str] = None,  # Step action (E2a); None = no fitness rule
    is_collection: Optional[
        bool
    ] = None,  # Agent's explicit collection flag; gates the no-text walk (bs #33)
    group_mark: Optional[bool] = None,  # NLRF's word for the step; None = an older NLRF
) -> Optional[dict]:
    """
    Generate and validate locators from element_data extracted from browser-use DOM.

    This is the FASTEST approach - we already have element attributes from browser-use DOM,
    so we can immediately try to generate locators without coordinate-based JavaScript.

    Priority order (most stable first):
    1. id attribute → id=xxx
    2. data-testid attribute → [data-testid="xxx"]
    3. name attribute → [name="xxx"]
    4. aria-label + role → [role="xxx"][aria-label="yyy"]
    5. placeholder → [placeholder="xxx"]
    6. xpath (from browser-use) → direct xpath

    For TABLE elements (td/th with xpath):
    - The xpath already contains precise table cell location
    - e.g., /html/body/.../table/tbody/tr[1]/td[2]

    Args:
        search_context: Playwright page or frame_locator object (for iframe elements)
        element_data: Dict with element attributes from browser-use DOM:
                     {tagName, id, name, className, ariaLabel, placeholder,
                      title, role, dataTestId, xpath, textContent}
        element_id: Element identifier
        element_description: Human-readable description
        expected_text: Optional expected text for semantic validation

    Returns:
        Complete result dict if locator found, None otherwise
    """
    if not element_data:
        return None

    logger.info("🔍 STEP 0: Trying ELEMENT-DATA locators from browser-use DOM")
    logger.info(f"   Tag: <{element_data.get('tagName', '?')}>")

    # Track what we have for debugging
    attrs_found = []
    if element_data.get("id"):
        attrs_found.append(f"id='{element_data['id']}'")
    if element_data.get("dataTestId"):
        attrs_found.append(f"data-testid='{element_data['dataTestId']}'")
    if element_data.get("name"):
        attrs_found.append(f"name='{element_data['name']}'")
    if element_data.get("ariaLabel"):
        attrs_found.append(f"aria-label='{element_data['ariaLabel']}'")
    if element_data.get("xpath"):
        attrs_found.append("xpath available")

    if attrs_found:
        logger.info(f"   Available attributes: {', '.join(attrs_found)}")
    else:
        logger.info("   ⚠️ No usable attributes — falling back to classifier/probe path")

    # ========================================
    # CLASSIFIER + DOM PROBE + PER-TYPE DISPATCHER
    # ========================================
    # Two-source-of-truth gate: a specialized handler only runs when BOTH
    # the classifier (DOM signals + vision hint) AND a live Playwright
    # DOM probe agree. Vision-only or DOM-only verdicts are insufficient;
    # the probe is the empirical second source.
    #
    # Modes:
    #   - confirmation: classifier verdict is a specialized type → probe
    #     must find structural signals before the handler runs
    #   - discovery: classifier verdict is "unknown" but the vision hint
    #     suggests a specialized type → probe runs anyway; if structure
    #     is found, we promote the verdict and route
    #
    # Probe rejection → fall through to the generic 21-strategy below.
    # See docs/ELEMENT_TYPE_CLASSIFIER_ARCHITECTURE.md §5 + the
    # two-source-of-truth design discussion.
    type_info = classify_element_type(
        element_data,
        element_description,
        vision_type_hint=vision_type_hint,
        vision_framework_hint=vision_framework_hint,
    )
    logger.info(
        f"   🏷️ Classified: {type_info.primary_type}/{type_info.framework} "
        f"(confidence={type_info.confidence}, signals={type_info.signals})"
    )

    # Trust order (2026-07-16, owner-approved — same contract as
    # _should_treat_as_collection at STEP 0.5): a named row anchor means ONE
    # row's control, never the whole collection. Description keywords like
    # "... in the customer data table" vote 'collection' here exactly the way
    # the STEP 0.5 keyword fallback does, and the DOM probe "confirms"
    # trivially (any per-row control has tr/tbody ancestors) — ASTPP gate
    # q02 r1 shipped a bare 'tbody > tr' claimed found:true off this route
    # while the agent's call carried row_anchor_text AND is_collection=False.
    # Demote to unknown so the generic candidate loop (which owns the
    # row-anchor rescue) handles the element.
    # bs #93: the agent's explicit is_collection=False says the same thing — ONE element (d16: "first team name
    # cell in the search results table" classified 'collection' off "table"/"results" and shipped `tbody > tr`).
    if type_info.primary_type == "collection" and (row_anchor_text or is_collection is False):
        if row_anchor_text:
            type_info.signals.append("row-anchor-suppresses-collection")
            logger.info(
                "   📌 Collection classification suppressed: row anchor "
                f"'{row_anchor_text}' names one row's control"
            )
        else:
            type_info.signals.append("flag-false-suppresses-collection")
            logger.info(
                "   📌 Collection classification suppressed: the agent flagged "
                "is_collection=False (one element)"
            )
        type_info.primary_type = "unknown"
        type_info.framework = ""
        type_info.confidence = "low"

    # bs #86: an explicit is_collection=True with no row anchor is the second source - the handler runs without the
    # DOM probe (its own count > 1 checks stand). A specialised verdict (dropdown, checkbox, ...) keeps today's route.
    flag_true_collection = (
        is_collection is True
        and not row_anchor_text
        and type_info.primary_type in ("unknown", "collection")
    )
    if flag_true_collection:
        if type_info.primary_type == "unknown":
            type_info.signals.append("flag-true-routes-collection")
            logger.info(
                "   📌 FLAG ROUTES COLLECTION: the agent flagged is_collection=True and the "
                "classifier found no type - routing to the collection handler "
                "(signal: flag-true-routes-collection)"
            )
        type_info.primary_type = "collection"

    # Determine which type to probe and whether we're in confirmation or
    # discovery mode. Discovery mode kicks in when the classifier said
    # "unknown" but the vision hint mapped to a specialized type.
    suspected_type = ""
    probe_mode = ""
    if type_info.primary_type in (
        "dropdown",
        "collection",
        "checkbox",
        "radio",
        "file-upload",
        "date-picker",
    ):
        suspected_type = type_info.primary_type
        probe_mode = "confirmation"
    elif type_info.primary_type == "unknown" and vision_type_hint:
        from .classifier import map_vision_hint

        mapped = map_vision_hint(vision_type_hint)
        if mapped == "collection" and (row_anchor_text or is_collection is False):
            # Same trust order for the discovery route: a vision hint of
            # 'collection' must not resurrect the suppressed verdict.
            type_info.signals.append(
                "row-anchor-suppresses-collection"
                if row_anchor_text
                else "flag-false-suppresses-collection"
            )
        elif mapped in (
            "dropdown",
            "collection",
            "checkbox",
            "radio",
            "file-upload",
            "date-picker",
        ):
            suspected_type = mapped
            probe_mode = "discovery"

    probe_result = None
    # A frame's date picker is classified from the element alone (bs #39 item 1): the probe runs on the TOP document,
    # where the coordinates land on the <iframe>, and its container scan can confirm on a main-page flatpickr.
    if (
        suspected_type
        and page is not None
        and not flag_true_collection
        and not (iframe_context and suspected_type == "date-picker")
    ):
        from .dom_probe import probe_specialized_type

        probe_result = await probe_specialized_type(
            page=page,
            suspected_type=suspected_type,
            coords=confirmed_coords,
            candidate_xpath=(None if iframe_context else element_data.get("xpath") or None),
        )
        logger.info(
            f"   🔍 DOM probe ({probe_mode}, {suspected_type}): "
            f"confirmed={probe_result['confirmed']}, "
            f"framework={probe_result['framework']!r}, "
            f"signals={probe_result['signals'][:5]}"
        )

        if probe_result["confirmed"]:
            # Probe agrees — commit. If probe detected a framework that the
            # classifier didn't (or contradicts the hinted one), prefer
            # the probe's verdict because it came from the live DOM.
            if probe_result["framework"]:
                if type_info.framework and type_info.framework != probe_result["framework"]:
                    type_info.signals.append(
                        f"probe-overrides-framework:"
                        f"hint={type_info.framework},"
                        f"probe={probe_result['framework']}"
                    )
                type_info.framework = probe_result["framework"]
            type_info.signals.append(f"probe:confirmed({probe_mode})")
            type_info.signals.extend(f"probe:{s}" for s in probe_result["signals"][:10])
            # Discovery mode promotion: probe found structure where the
            # classifier saw none. Adopt the suspected type.
            if probe_mode == "discovery":
                type_info.primary_type = suspected_type
                # Discovery is empirical evidence, but only one DOM source
                # confirmed — keep confidence at medium so downstream is
                # aware this isn't a multi-source agreement.
                type_info.confidence = "medium"
        else:
            # Probe rejects — never run the specialized handler. Fall
            # through to the generic 21-strategy. Telemetry: the conflict
            # signal makes silent classification mistakes audible.
            type_info.signals.append(f"probe:rejected({probe_mode})")
            if probe_mode == "confirmation":
                type_info.signals.append(
                    f"probe-conflict:classifier_said={type_info.primary_type},"
                    f"probe_found_no_structure"
                )
                # Demote to unknown so the generic path runs cleanly.
                type_info.primary_type = "unknown"
                type_info.framework = ""
                type_info.confidence = "low"

    # Now dispatch — only specialized types that survived probe corroboration
    # reach their handler.
    if type_info.primary_type == "dropdown":
        dropdown_result = await _dropdown_handler.find_locator(
            page=search_context,
            element_data=element_data,
            type_info=type_info,
            element_id=element_id,
            element_description=element_description,
            expected_text=expected_text,
            search_context=search_context,
            iframe_context=iframe_context,
            confirmed_coords=confirmed_coords,
            action=action,
        )
        if dropdown_result is not None:
            _attach_classifier_metadata(dropdown_result, type_info, probe_result, vision_type_hint)
            return dropdown_result
        # Else: fall through to the generic 21-strategy below.

    elif type_info.primary_type == "file-upload":
        # G5: the correct element to return is NOT the styled button
        # vision clicked — it is the file input the probe anchored.
        # The handler needs probe_result for that anchor.
        file_upload_result = await _file_upload_handler.find_locator(
            page=search_context,
            element_data=element_data,
            type_info=type_info,
            element_id=element_id,
            element_description=element_description,
            expected_text=expected_text,
            search_context=search_context,
            iframe_context=iframe_context,
            confirmed_coords=confirmed_coords,
            probe_result=probe_result,
        )
        if file_upload_result is not None:
            _attach_classifier_metadata(
                file_upload_result, type_info, probe_result, vision_type_hint
            )
            return file_upload_result
        # Else: fall through to the generic 21-strategy below.

    elif type_info.primary_type == "date-picker":
        # G4: commits only on flatpickr (readonly inputs where Fill Text
        # dies) — native input[type=date] falls through unchanged. The
        # handler needs probe_result for the wrap-mode button → sibling
        # input anchor.
        date_picker_result = await _date_picker_handler.find_locator(
            page=search_context,
            element_data=element_data,
            type_info=type_info,
            element_id=element_id,
            element_description=element_description,
            expected_text=expected_text,
            search_context=search_context,
            iframe_context=iframe_context,
            confirmed_coords=confirmed_coords,
            probe_result=probe_result,
        )
        if date_picker_result is not None:
            _attach_classifier_metadata(
                date_picker_result, type_info, probe_result, vision_type_hint
            )
            return date_picker_result
        # Else: fall through to the generic 21-strategy below.

    elif type_info.primary_type == "collection":
        collection_result = await _collection_handler.find_locator(
            page=search_context,
            element_data=element_data,
            type_info=type_info,
            element_id=element_id,
            element_description=element_description,
            expected_text=expected_text,
            search_context=search_context,
            iframe_context=iframe_context,
            confirmed_coords=confirmed_coords,
            is_collection=is_collection,
        )
        if collection_result is not None:
            _attach_classifier_metadata(
                collection_result, type_info, probe_result, vision_type_hint
            )
            return collection_result
        if flag_true_collection:
            # bs #86: the flag says a group; none found here, so no single element may stand in for it.
            # STEP 0.5's text walk and STEP 2.5's row answers still get their turn.
            logger.info(
                "   ⛔ NO GROUP FOUND: is_collection=True but the collection handler found no group "
                "- skipping the single-element candidates (signal: flag-true-no-group)"
            )
            return None
        # Else: fall through to the generic 21-strategy below.

    elif type_info.primary_type in ("checkbox", "radio"):
        # Phase 2.5 — native (<input type="checkbox|radio">),
        # custom (role="checkbox|radio"), and toggle (role="switch")
        # all route through handlers/checkbox.find_locator(). Returns
        # None on miss for the always-fallback contract.
        checkbox_result = await _checkbox_handler.find_locator(
            page=search_context,
            element_data=element_data,
            type_info=type_info,
            element_id=element_id,
            element_description=element_description,
            expected_text=expected_text,
            search_context=search_context,
            iframe_context=iframe_context,
            confirmed_coords=confirmed_coords,
        )
        if checkbox_result is not None:
            _attach_classifier_metadata(checkbox_result, type_info, probe_result, vision_type_hint)
            return checkbox_result
        # Else: fall through to the generic 21-strategy below.

    # ========================================
    # SINGLE ELEMENT LOCATOR GENERATION
    # ========================================
    # Generate candidate locators in priority order
    locator_candidates = _build_element_data_candidates(element_data)

    # ========================================
    # SMART LOCATOR FALLBACK (when no id/name/aria-label available)
    # ========================================
    # Priority order:
    # 1. Attribute-based CSS (role, type, semantic class) - stable
    # 2. Shortened xpath (unique suffix) - more stable than full xpath
    # 3. Full xpath - last resort, fragile

    # id, name, aria-label, etc. — NOT parent-context CSS (see the helper).
    has_semantic_locators = _has_semantic_locators(locator_candidates)

    # STEP A: Try attribute-based CSS from element data (role, type, class)
    # These are more stable than xpath and work even when element has no id
    attr_css_candidates = _generate_attribute_css(element_data)
    if attr_css_candidates:
        logger.info(f"   📋 Generated {len(attr_css_candidates)} attribute-based CSS candidates")
        locator_candidates.extend(attr_css_candidates)

    # STEP B: Handle xpath - shorten if possible, use full as last resort
    if element_data.get("xpath"):
        in_iframe = iframe_context is not None

        # Only use xpath if:
        # 1. No expected_text provided (can't use TEXT-FIRST), OR
        # 2. We have better locators to try first (id, name, etc.), OR
        # 3. We're inside an iframe
        should_use_xpath = not expected_text or has_semantic_locators or in_iframe

        # bs #93: a False flag is believed only when the pointed element's own text IS the expected text (exact,
        # whitespace-normalised). TEXT-FIRST is skipped for a keyword collection request, so without the xpath
        # d16 fell through to STEP 0.5 and shipped the rows. q06's wrong False points at a whole <tr> whose text
        # is "Cierra Vega 39 ..." for expected text "Cierra" - not equal, so its rescue is untouched.
        expected_norm = " ".join(str(expected_text or "").split())
        if (
            not should_use_xpath
            and is_collection is False
            # Only where TEXT-FIRST will not run: a keyword collection request (description words). The gate is
            # False on a named row anchor, so that row keeps owning the pick (its rescue skips xpath).
            and _should_treat_as_collection(
                is_collection, element_description, row_anchor_text, group_mark
            )
            and expected_norm
            and " ".join(str(element_data.get("textContent") or "").split()) == expected_norm
        ):
            should_use_xpath = True
            logger.info(
                "   📌 POINTED ELEMENT KEPT: is_collection=False, TEXT-FIRST will not run "
                "for this keyword-collection request, and the pointed element's own text equals the "
                "expected text - using its xpath (signal: flag-false-keeps-pointed-element)"
            )

        if should_use_xpath:
            full_xpath = element_data["xpath"]

            # Add shortened xpath with higher priority (more stable)
            shortened_xpath, was_shortened = await _shorten_xpath(search_context, full_xpath)
            if was_shortened:
                locator_candidates.append(
                    {
                        "locator": shortened_xpath,
                        "type": "shortened-xpath",
                        "priority": 15,  # Before full xpath
                        "strategy": "Shortened XPath (unique suffix)",
                        "stability": classify_locator(shortened_xpath),
                    }
                )

            # Add full xpath as last resort with lowest priority
            strategy_note = "Full XPath" + (" (iframe element)" if in_iframe else " (last resort)")
            full_xpath_locator = f"xpath={full_xpath}"
            locator_candidates.append(
                {
                    "locator": full_xpath_locator,
                    "type": "full-xpath",
                    "priority": 19,  # Demoted to last resort
                    "strategy": strategy_note,
                    "stability": classify_locator(full_xpath_locator),
                }
            )

            if in_iframe:
                logger.info(
                    "   📋 Using xpath for iframe element (attribute CSS or shortened preferred)"
                )
        else:
            # Skip xpath - let TEXT-FIRST (STEP 1) handle with disambiguation
            logger.info(
                "   ⏭️ Skipping xpath - expected_text available, will use TEXT-FIRST strategy"
            )

    # Sort candidates by stability tier first, then priority (E1): a
    # session-generated id (ext-gen1042) sinks below a stable name= but
    # stays in the list as a last resort — demoted, never deleted, so a
    # volatile-only element is still returned (marked) and found=false
    # cannot rise (locked decision #3).
    locator_candidates.sort(
        key=lambda c: (
            stability_rank(c.get("stability", STABLE)),
            c.get("priority", 100),
        )
    )

    # Try each candidate locator in priority order
    row_anchor_ambiguous_seen = False
    for candidate in locator_candidates:
        locator = candidate["locator"]
        try:
            count = await search_context.locator(locator).count()

            # G1: per-row action controls (Edit/Delete icons repeated on
            # every grid row) are only distinguishable by the row's data —
            # anchor to the QA-named row before any other rescue.
            row_anchored = False
            if count > 1 and row_anchor_text:
                _rc = confirmed_coords or (None, None)
                row = await _upgrade_to_row_anchor(
                    search_context,
                    locator,
                    row_anchor_text,
                    x=_rc[0],
                    y=_rc[1],
                )
                if row and row.get("locator"):
                    locator = row["locator"]
                    count = 1
                    row_anchored = True
                elif row and row.get("ambiguous"):
                    row_anchor_ambiguous_seen = True

            # G2: hidden duplicates (closed modals, dual navs) must not kill
            # the candidate when exactly one match is visible — upgrade to a
            # visible-only composite and validate that instead.
            visibility_filtered = False
            if count > 1:
                upgraded = await _upgrade_to_visible_only(search_context, locator)
                if upgraded:
                    locator = upgraded
                    count = 1
                    visibility_filtered = True

            if count == 1:
                # SEMANTIC VALIDATION: Verify we found the RIGHT element
                semantic_match = True
                actual_text = ""
                validation_method = "text"

                if expected_text:
                    semantic_match, actual_text = await validate_semantic_match(
                        None, expected_text, page=search_context, locator=locator
                    )

                    if not semantic_match:
                        # Form controls (<input>, <select>, <textarea>): the semantic
                        # check above already covers placeholder, aria-label, value,
                        # and associated label text, so a labeled or placeholder-bearing
                        # field passes on its own merits. When it still fails, a unique
                        # structural locator (id, name, data-testid) is accepted anyway —
                        # some fields are genuinely surface-less and structural uniqueness
                        # is the only identification available (A2). The acceptance is
                        # UNVERIFIED and reported as such: semantic_match stays False with
                        # validation_method="form_control_structural". Narrowing the
                        # acceptance to empty-surface fields only is deferred (owner,
                        # 2026-07-04) until these logs show a real wrong-field acceptance
                        # — watch for the warning below with a non-empty surface.
                        is_form_control = element_data.get("tagName", "").lower() in (
                            "input",
                            "select",
                            "textarea",
                        )

                        # For DROPDOWNS: Use coordinate-based validation instead of text
                        # Dropdowns often have placeholder text in sibling elements, not the input itself
                        is_dropdown = is_dropdown_element(element_data, element_description)

                        if is_form_control:
                            validation_method = "form_control_structural"
                            if actual_text:
                                logger.warning(
                                    f"   ⚠️ {candidate['type']}: form control surface ('{actual_text[:MAX_TEXT_CONTENT_LENGTH]}') "
                                    f"does not match expected '{expected_text}' — accepting unique structural locator UNVERIFIED (A2 carve-out)"
                                )
                            else:
                                logger.info(
                                    f"   ✅ {candidate['type']}: form control with empty semantic surface — accepting on structural uniqueness (unverified)"
                                )
                        elif is_dropdown and confirmed_coords:
                            logger.info(
                                "   🔽 Dropdown detected - trying coordinate validation instead of text"
                            )
                            coord_match, coord_reason = await _validate_by_coordinates(
                                search_context, locator, confirmed_coords
                            )
                            if coord_match:
                                # Accept locator based on coordinates - trust browser-use vision
                                semantic_match = True
                                validation_method = "coordinates"
                                logger.info(
                                    f"   ✅ Dropdown validated via coordinates at {confirmed_coords}"
                                )
                            else:
                                # Semantic text AND coordinates both flagged the wrong
                                # element — two independent signals are never overridden
                                # (A3). Reject and let later candidates / pipeline steps
                                # find it or fail loudly.
                                logger.info(
                                    f"   ⚠️ {candidate['type']}: coordinate validation also failed ({coord_reason}) "
                                    f"— rejecting despite uniqueness (trying next)"
                                )
                                continue
                        else:
                            # Not a form control or dropdown - standard text mismatch handling
                            logger.info(
                                f"   ⚠️ {candidate['type']}: unique but text mismatch (trying next)"
                            )
                            logger.info(
                                f"      Expected: '{expected_text}', Actual: '{actual_text}'"
                            )
                            continue  # Try next locator

                # E2a: unique and text-checked is not enough — the element must
                # be able to perform the step. todomvc u10: the A2 carve-out
                # above accepted an EMPTY input for a read of "buy milk".
                # action=None (flag off) reads nothing.
                _misfit = await check_action_fit(search_context, locator, action, expected_text)
                if _misfit:
                    logger.info(
                        f"   ⛔ {candidate['type']}: '{locator}' — {_misfit}; trying next "
                        f"(signal: action-misfit-rejected)"
                    )
                    continue

                logger.info(f"   ✅ ELEMENT-DATA locator found: {locator}")
                logger.info(f"      Strategy: {candidate['strategy']}")

                # Check if this is a table element
                tag_name = element_data.get("tagName", "").lower()
                element_type = None
                if tag_name in ["td", "th"]:
                    element_type = "table-cell"
                    logger.info(f"      Element type: table-cell (from <{tag_name}>)")
                elif tag_name == "tr":
                    element_type = "table-row"
                    logger.info("      Element type: table-row")

                candidate_stability = candidate.get("stability", STABLE)
                if candidate_stability == VOLATILE:
                    logger.warning(
                        f"   ⚠️ Emitting VOLATILE locator {locator} — no stable "
                        f"candidate validated; expect breakage in a fresh session"
                    )

                return {
                    "element_id": element_id,
                    "description": element_description,
                    "found": True,
                    "best_locator": locator,
                    "element_type": element_type,
                    "stability": candidate_stability,
                    # actions.py's one second pass (skip_element_data_step) looks for a stable address
                    **({"step0_volatile": True} if candidate_stability == VOLATILE else {}),
                    **({"step0_place": True} if candidate_stability == POSITIONAL else {}),
                    **({"visibility_filtered": True} if visibility_filtered else {}),
                    **({"row_anchored": True} if row_anchored else {}),
                    **({"row_anchor_ambiguous": True} if row_anchor_ambiguous_seen else {}),
                    "all_locators": [
                        {
                            "type": candidate["type"],
                            "locator": locator,
                            "priority": candidate["priority"],
                            "strategy": candidate["strategy"],
                            "count": count,
                            "unique": True,
                            "valid": True,
                            "validated": True,
                            "semantic_match": semantic_match,
                            "validation_method": validation_method,
                            "stability": candidate_stability,
                            **({"visibility_filtered": True} if visibility_filtered else {}),
                            **({"row_anchored": True} if row_anchored else {}),
                        }
                    ],
                    "element_info": {
                        "tagName": element_data.get("tagName", ""),
                        "id": element_data.get("id", ""),
                        "textContent": element_data.get("textContent", ""),
                        # Marker evidence for nlrf's Task G state scan — the
                        # candidate path carries these (d3f6859); the STEP-0
                        # accept must not starve the same consumer.
                        "className": element_data.get("className", ""),
                        "ariaInvalid": element_data.get("ariaInvalid", ""),
                        "parentClassName": element_data.get("parentClassName", ""),
                        "actual_text": actual_text,
                        "source": "element_data",
                    },
                    "coordinates": element_data.get("coordinates", {}),
                    "validation_summary": {
                        "total_generated": len(locator_candidates),
                        "valid": 1,
                        "unique": 1,
                        "validated": 1,
                        "best_type": candidate["type"],
                        "best_strategy": candidate["strategy"],
                        "validation_method": validation_method,
                    },
                    "validated": True,
                    "count": count,
                    "unique": True,
                    "valid": True,
                    "semantic_match": semantic_match,
                    "validation_method": "playwright",
                }

            elif count > 1:
                logger.info(f"   ⚠️ {candidate['type']}: not unique (count={count})")
            else:  # count == 0
                logger.info(f"   ⚠️ {candidate['type']}: not found (count=0)")

        except Exception as e:
            logger.info(f"   ⚠️ {candidate['type']}: validation failed - {e}")
            continue

    logger.info("   ⚠️ ELEMENT-DATA: No unique locator found, falling back to other strategies")
    return None


def _build_coordinate_strategies(element_data: dict) -> list[dict]:
    """
    Build the coordinate-fallback locator strategies from extracted element data.

    Pure candidate generation for the 21-strategy cascade (STEP 3): given the
    element attributes read from the DOM at the confirmed coordinates, emit
    every applicable strategy in priority order (lower = better). Uniqueness
    validation happens in _validate_strategy_candidates.
    """
    locator_strategies = []

    # Strategy 1: ID (Priority 1 - Best)
    if element_data["id"]:
        locator_strategies.append(
            {
                "type": "id",
                "locator": f"id={element_data['id']}",
                "priority": PRIORITY_ID,
                "strategy": "Native ID attribute",
            }
        )

    # Strategy 2: data-testid (Priority 2)
    if element_data["dataTestId"]:
        locator_strategies.append(
            {
                "type": "data-testid",
                "locator": f"data-testid={element_data['dataTestId']}",
                "priority": PRIORITY_TEST_ID,
                "strategy": "Test ID attribute",
            }
        )

    # Strategy 3: data-test (Priority 2)
    if element_data["dataTest"]:
        locator_strategies.append(
            {
                "type": "data-test",
                "locator": f"data-test={element_data['dataTest']}",
                "priority": PRIORITY_TEST_ID,
                "strategy": "Test attribute",
            }
        )

    # Strategy 4: data-qa (Priority 2)
    # Playwright has no data-qa selector engine (data-testid/data-test are
    # built-in, data-qa is not) — only the CSS attribute form resolves.
    # bs #60: css_attr / quote_value pick the quote kind and return "" when Robot would change the value.
    if element_data["dataQa"] and (data_qa_css := css_attr("data-qa", element_data["dataQa"])):
        locator_strategies.append(
            {
                "type": "data-qa",
                "locator": data_qa_css,
                "priority": PRIORITY_TEST_ID,
                "strategy": "QA attribute",
            }
        )

    # Strategy 5: name (Priority 3)
    # Browser Library (Playwright) has no name= engine — only the CSS
    # attribute form resolves.
    if element_data["name"] and (name_css := css_attr("name", element_data["name"])):
        locator_strategies.append(
            {
                "type": "name",
                "locator": name_css,
                "priority": PRIORITY_NAME,
                "strategy": "Name attribute",
            }
        )

    # Strategy 6: aria-label (Priority 4)
    if element_data["ariaLabel"] and (
        aria_css := css_attr("aria-label", element_data["ariaLabel"])
    ):
        locator_strategies.append(
            {
                "type": "aria-label",
                "locator": aria_css,
                "priority": PRIORITY_ARIA_LABEL,
                "strategy": "ARIA label",
            }
        )

    # Strategy 7: placeholder (Priority 5)
    if element_data["placeholder"] and (
        placeholder_css := css_attr("placeholder", element_data["placeholder"])
    ):
        locator_strategies.append(
            {
                "type": "placeholder",
                "locator": placeholder_css,
                "priority": PRIORITY_PLACEHOLDER,
                "strategy": "Placeholder attribute",
            }
        )

    # Strategy 8: title (Priority 5)
    if element_data["title"] and (title_css := css_attr("title", element_data["title"])):
        locator_strategies.append(
            {
                "type": "title",
                "locator": title_css,
                "priority": PRIORITY_PLACEHOLDER,
                "strategy": "Title attribute",
            }
        )

    # Strategy 9: Text content (Priority 6)
    text_q = quote_value(element_data["innerText"], collapse=True)
    if text_q and len(element_data["innerText"]) > MIN_TEXT_LENGTH:
        locator_strategies.append(
            {
                "type": "text",
                "locator": f"text={text_q}",
                "priority": PRIORITY_TEXT,
                "strategy": "Visible text content",
            }
        )

    # Strategy 10: Role + Name (Priority 7)
    if element_data["role"] and text_q:
        locator_strategies.append(
            {
                "type": "role",
                "locator": f"role={element_data['role']}[name={text_q}]",
                "priority": PRIORITY_ROLE,
                "strategy": "ARIA role with name",
            }
        )

    # Strategy 11: CSS with parent ID context (Priority 8)
    # Raw id/class values can carry CSS meta characters (Tailwind w-1/2,
    # md:flex) — quote both, skip when unquotable (same as STEP 0).
    if element_data["parentId"] and element_data["className"]:
        first_class = element_data["className"].split()[0] if element_data["className"] else ""
        parent_id_css = css_id(element_data["parentId"])
        class_css = css_class(first_class)
        if parent_id_css and class_css:
            locator_strategies.append(
                {
                    "type": "css-parent-id",
                    "locator": f"{parent_id_css} {element_data['tagName']}{class_css}",
                    "priority": PRIORITY_CSS_PARENT_ID,
                    "strategy": "CSS with parent ID context",
                }
            )

    # Strategy 12: CSS with nth-child (Priority 9)
    if element_data["siblingIndex"] and element_data["parentClass"]:
        first_parent_class = (
            element_data["parentClass"].split()[0] if element_data["parentClass"] else ""
        )
        parent_class_css = css_class(first_parent_class)
        if parent_class_css:
            locator_strategies.append(
                {
                    "type": "css-nth-child",
                    "locator": f"{parent_class_css} > {element_data['tagName']}:nth-child({element_data['siblingIndex']})",
                    "priority": PRIORITY_CSS_NTH_CHILD,
                    "strategy": "CSS with nth-child",
                }
            )

    # Strategy 13: Simple CSS class (Priority 10)
    if element_data["className"]:
        first_class = element_data["className"].split()[0] if element_data["className"] else ""
        class_css = css_class(first_class)
        if class_css:
            locator_strategies.append(
                {
                    "type": "css-class",
                    "locator": f"{element_data['tagName']}{class_css}",
                    "priority": PRIORITY_CSS_CLASS,
                    "strategy": "Simple CSS class",
                }
            )

    # Strategy 14: XPath with parent ID (Priority 11)
    if element_data["parentId"]:
        locator_strategies.append(
            {
                "type": "xpath-parent-id",
                "locator": f"xpath=//*[@id='{element_data['parentId']}']//{element_data['tagName']}",
                "priority": PRIORITY_XPATH_PARENT_ID,
                "strategy": "XPath with parent ID",
            }
        )

    # Strategy 15: XPath with parent class and position (Priority 12)
    if element_data["parentClass"] and element_data["siblingIndex"]:
        first_parent_class = (
            element_data["parentClass"].split()[0] if element_data["parentClass"] else ""
        )
        if first_parent_class:
            locator_strategies.append(
                {
                    "type": "xpath-parent-class-position",
                    "locator": f"xpath=//*[contains(@class, '{first_parent_class}')]//{element_data['tagName']}[{element_data['siblingIndex']}]",
                    "priority": PRIORITY_XPATH_PARENT_CLASS,
                    "strategy": "XPath with parent class and position",
                }
            )

    # Strategy 16: XPath with text (Priority 13)
    # XPath 1.0 has no backslash escaping — _xpath_string_literal builds a
    # valid literal (concat() when both quote types are present).
    if element_data["innerText"] and len(element_data["innerText"]) > MIN_TEXT_LENGTH:
        text_literal = _xpath_string_literal(element_data["innerText"][:MAX_TEXT_DISPLAY_LENGTH])
        locator_strategies.append(
            {
                "type": "xpath-text",
                "locator": f"xpath=//{element_data['tagName']}[contains(text(), {text_literal})]",
                "priority": PRIORITY_XPATH_TEXT,
                "strategy": "XPath with text content",
            }
        )

    # Strategy 17: XPath with title attribute (Priority 14)
    if element_data["title"]:
        title_literal = _xpath_string_literal(element_data["title"])
        locator_strategies.append(
            {
                "type": "xpath-title",
                "locator": f"xpath=//{element_data['tagName']}[@title={title_literal}]",
                "priority": PRIORITY_XPATH_TITLE,
                "strategy": "XPath with title attribute",
            }
        )

    # Strategy 18: XPath with href (for links) (Priority 15)
    if element_data["href"] and element_data["tagName"] == "a":
        # Use partial href match
        href_part = element_data["href"].split("?")[0].split("#")[0]
        # Safe slicing to prevent IndexError when href_part is empty or too short
        if href_part and len(href_part) > 0:
            href_slice = (
                href_part[-MAX_TEXT_DISPLAY_LENGTH:]
                if len(href_part) >= MAX_TEXT_DISPLAY_LENGTH
                else href_part
            )
            locator_strategies.append(
                {
                    "type": "xpath-href",
                    "locator": f"xpath=//a[contains(@href, '{href_slice}')]",
                    "priority": PRIORITY_XPATH_HREF,
                    "strategy": "XPath with href",
                }
            )

    # Strategy 19: XPath with class and position (Priority 16)
    if element_data["className"] and element_data["siblingIndex"]:
        first_class = element_data["className"].split()[0] if element_data["className"] else ""
        if first_class:
            locator_strategies.append(
                {
                    "type": "xpath-class-position",
                    "locator": f"xpath=(//{element_data['tagName']}[contains(@class, '{first_class}')])[{element_data['siblingIndex']}]",
                    "priority": PRIORITY_XPATH_CLASS_POSITION,
                    "strategy": "XPath with class and position",
                }
            )

    # Strategy 20: XPath with multiple attributes (Priority 17)
    if element_data["className"] and element_data["innerText"]:
        first_class = element_data["className"].split()[0] if element_data["className"] else ""
        text = element_data["innerText"][:30]
        if first_class and text:
            text_literal = _xpath_string_literal(text)
            locator_strategies.append(
                {
                    "type": "xpath-multi-attr",
                    "locator": f"xpath=//{element_data['tagName']}[contains(@class, '{first_class}') and contains(text(), {text_literal})]",
                    "priority": PRIORITY_XPATH_MULTI_ATTR,
                    "strategy": "XPath with class and text",
                }
            )

    # Strategy 21: XPath - first of type with class (Priority 18)
    if element_data["className"]:
        first_class = element_data["className"].split()[0] if element_data["className"] else ""
        if first_class:
            locator_strategies.append(
                {
                    "type": "xpath-first-of-class",
                    "locator": f"xpath=(//{element_data['tagName']}[contains(@class, '{first_class}')])[1]",
                    "priority": PRIORITY_XPATH_FIRST_OF_CLASS,
                    "strategy": "XPath - first element with class",
                }
            )

    # Stability annotation (E1): every strategy carries its tier so the
    # caller's ordering, the early-exit, and the PHASE-2 re-ranker all
    # read one verdict.
    for strategy in locator_strategies:
        strategy["stability"] = _score_strategy_stability(strategy, element_data)

    return [s for s in locator_strategies if robot_safe(str(s["locator"]))]  # bs #60


def _worst_stability(*tiers: str) -> str:
    """Return the most fragile of the given tiers (highest rank)."""
    return max(tiers, key=stability_rank)


def _score_strategy_stability(strategy: dict, element_data: dict) -> str:
    """
    Classify one STEP-3 strategy by the raw material it embeds.

    Position dominates (nth-child, numeric XPath predicates, ordinal group
    indexes encode today's DOM order — B2); attribute-backed strategies
    score their source VALUE (B1); content-backed strategies check for
    data-bound text like "Cart (3 items)" (B3).
    """
    if is_positional_locator(strategy["locator"]):
        return POSITIONAL

    stype = strategy["type"]
    inner_text = element_data.get("innerText", "") or ""
    first_class = (
        (element_data.get("className", "") or "").split()[0]
        if (element_data.get("className", "") or "").strip()
        else ""
    )

    if stype == "id":
        return score_stability("id", element_data.get("id", ""))
    if stype == "data-testid":
        return score_stability("data-testid", element_data.get("dataTestId", ""))
    if stype == "data-test":
        return score_stability("data-test", element_data.get("dataTest", ""))
    if stype == "data-qa":
        return score_stability("data-qa", element_data.get("dataQa", ""))
    if stype == "name":
        return score_stability("name", element_data.get("name", ""))
    if stype == "aria-label":
        return VOLATILE if is_dynamic_text(element_data.get("ariaLabel", "")) else STABLE
    if stype in ("title", "xpath-title"):
        return VOLATILE if is_dynamic_text(element_data.get("title", "")) else STABLE
    if stype in ("text", "xpath-text"):
        return VOLATILE if is_dynamic_text(inner_text) else STABLE
    if stype == "role":
        return VOLATILE if is_dynamic_text(inner_text) else STABLE
    if stype == "placeholder":
        return STABLE
    if stype == "css-parent-id":
        return _worst_stability(
            score_stability("id", element_data.get("parentId", "")),
            score_stability("class", first_class),
        )
    if stype == "xpath-parent-id":
        return score_stability("id", element_data.get("parentId", ""))
    if stype == "css-class":
        return score_stability("class", first_class)
    if stype == "xpath-multi-attr":
        return _worst_stability(
            score_stability("class", first_class),
            VOLATILE if is_dynamic_text(inner_text[:30]) else STABLE,
        )
    if stype == "xpath-href":
        return STABLE  # query/fragment already stripped by the builder

    return classify_locator(strategy["locator"])


async def _validate_strategy_candidates(
    search_context,
    sorted_strategies: list,
    expected_text: Optional[str] = None,
    row_anchor_text: Optional[str] = None,
    x: Optional[float] = None,
    y: Optional[float] = None,
) -> list[dict]:
    """
    Validate strategy candidates for uniqueness against the live DOM.

    Runs count() per candidate in priority order, recording the outcome on
    each. Early-exits once a high-priority candidate (priority <= PRIORITY_NAME:
    ID, test attribute, name) validates as unique - remaining candidates stay
    unvalidated. When expected_text is given, the early-exit additionally
    requires a semantic match: a unique-but-wrong-text id must not stop the
    loop, or Step 5 (authoritative selection) never sees the lower-priority
    strategies that point at the right element.
    """
    validated_locators = []

    for idx, strategy in enumerate(sorted_strategies, 1):
        try:
            # Log strategy attempt (DEBUG level - verbose details)
            logger.info(
                f"🔍 Strategy {idx}/{len(sorted_strategies)}: {strategy['type']} (priority={strategy['priority']})"
            )
            logger.info(f"   Locator: {strategy['locator']}")
            logger.info(f"   Strategy: {strategy['strategy']}")

            # Validate with Playwright
            # NOTE: Use search_context (either page or frame_locator) for validation
            # This ensures iframe locators are validated inside the iframe
            count = await search_context.locator(strategy["locator"]).count()

            # G1: row-anchored rescue for per-row action controls — the
            # QA-named row datum scopes the repeated candidate to its row;
            # stability stays that of the base (data-derived anchor).
            if count > 1 and row_anchor_text:
                row = await _upgrade_to_row_anchor(
                    search_context,
                    strategy["locator"],
                    row_anchor_text,
                    x=x,
                    y=y,
                )
                if row and row.get("locator"):
                    strategy = {
                        **strategy,
                        "locator": row["locator"],
                        "row_anchored": True,
                    }
                    count = 1
                elif row and row.get("ambiguous"):
                    # Option 1: fall through flagged — demote, never delete.
                    strategy = {**strategy, "row_anchor_ambiguous": True}

            # G2: rescue candidates whose only duplicates are hidden DOM
            # (closed modals, dual navs) — unique-among-visible upgrades to
            # a visible-only composite; stability stays that of the base.
            if count > 1:
                upgraded = await _upgrade_to_visible_only(search_context, strategy["locator"])
                if upgraded:
                    strategy = {
                        **strategy,
                        "locator": upgraded,
                        "visibility_filtered": True,
                    }
                    count = 1

            # Determine validation status
            is_unique = count == 1
            is_valid = count == 1  # Only unique locators are valid

            validated_locators.append(
                {
                    **strategy,
                    "count": count,
                    "unique": is_unique,
                    "valid": is_valid,
                    "validated": True,
                    "validation_method": "playwright",
                }
            )

            # Log validation result with detailed status
            if is_unique:
                logger.info(
                    f"   ✅ VALID & UNIQUE: count={count}, unique={is_unique}, valid={is_valid}"
                )

                # OPTIMIZATION: Early exit for high-priority unique locators
                # If we found a high-priority unique locator (ID, test-id, name), stop searching
                # Priority 1-3 are considered "high-priority" (ID, test attributes, name)
                # — but only when the VALUE is stable (E1): a volatile id
                # (ext-gen1042) must not stop the cascade before stable
                # lower-priority strategies get validated.
                if (
                    strategy["priority"] <= PRIORITY_NAME  # PRIORITY_NAME = 3
                    and strategy.get("stability", STABLE) == STABLE
                ):
                    semantic_ok = True
                    if expected_text:
                        is_match, observed_text = await validate_semantic_match(
                            None, expected_text, page=search_context, locator=strategy["locator"]
                        )
                        if not is_match:
                            semantic_ok = False
                            logger.info(
                                f"   🛑 SEMANTIC VETO on early exit: expected '{expected_text}', "
                                f"got '{observed_text[:MAX_TEXT_CONTENT_LENGTH]}' - continuing validation"
                            )
                    if semantic_ok:
                        logger.info(
                            f"   ⚡ EARLY EXIT: High-priority unique locator found (priority={strategy['priority']})"
                        )
                        logger.info(
                            f"   Skipping validation of {len(sorted_strategies) - idx} remaining strategies"
                        )
                        break  # Exit the loop early

            elif count > 1:
                logger.info(
                    f"   ❌ NOT UNIQUE: count={count}, unique={is_unique}, valid={is_valid}"
                )
            elif count == 0:
                logger.info(f"   ❌ NOT FOUND: count={count}, unique={is_unique}, valid={is_valid}")
            else:
                logger.info(f"   ⚠️ UNEXPECTED: count={count}, unique={is_unique}, valid={is_valid}")

        except Exception as e:
            logger.warning(f"   ❌ VALIDATION ERROR: {type(e).__name__}: {e}")
            logger.warning(f"   Locator: {strategy['locator']}")
            validated_locators.append(
                {
                    **strategy,
                    "count": 0,  # Set to 0 instead of None for consistency
                    "unique": False,
                    "valid": False,
                    "validated": False,
                    "validation_error": str(e),
                    "validation_method": "playwright",
                }
            )

    return validated_locators


async def _nameless_role_shows(search_context, locator: str, expected_text: str) -> bool:
    """A role locator without a name says nothing about the text (a unique ``main`` or ``list`` holds
    every text of the page), so one of the element's OWN texts must equal it. A form field that shows
    nothing cannot contradict a text (its label may not be tied to it): it stands as before."""
    try:
        own = await search_context.locator(locator).evaluate(
            f"el => [(el.localName || ''), ({OWN_TEXT_JS})(el)]", timeout=FIT_READ_TIMEOUT_MS
        )
        tag, texts = own
    except Exception:
        return False
    if tag in ("input", "textarea", "select") and not any(texts):
        return True
    return own_texts_match(texts, expected_text)


async def _returned_string_matches(
    search_context, result: dict, iframe_context: Optional[str]
) -> bool:
    """The returned-string check (bs #53): the string a STEP 2.5 result hands on
    must itself match exactly one element where the test applies it — or, for a
    collection (``unique`` False), at least one, as a live list may grow between
    the site's count and this one. An invalid selector matches nothing.
    """
    try:
        count = await search_context.locator(strip_frame(result["locator"], iframe_context)).count()
    except Exception:
        return False
    return count >= 1 if result.get("unique") is False else count == 1


async def find_unique_locator_at_coordinates(
    page,
    x: float,
    y: float,
    element_id: str,
    element_description: str,
    expected_text: Optional[str] = None,
    element_data: Optional[
        dict
    ] = None,  # Element attributes from browser-use DOM (id, class, text, etc.)
    search_context=None,  # Either page or frame_locator for iframe context
    iframe_context: Optional[
        str
    ] = None,  # Iframe locator (e.g., 'iframe[id="main"]') for composite locators
    is_collection: Optional[bool] = None,  # Collection flag for multi-element detection
    browser_session=None,  # BrowserSession for resolved_node lookup (DELTA 1)
    vision_type_hint: Optional[str] = None,  # LLM's visual classification (1 of 2 sources of truth)
    vision_framework_hint: Optional[str] = None,  # LLM's framework guess
    row_anchor_text: Optional[str] = None,  # Row-identifying datum from the QA step (G1/Task B)
    action: Optional[str] = None,  # Step action (E2a); None = no fitness rule
    skip_element_data_step: bool = False,  # actions.py's second pass after a step0_volatile answer
    group_mark: Optional[bool] = None,  # NLRF's ``group`` for the step; None = an older NLRF
    performed: bool = False,  # a click / typing / select step; ``action`` is None in the last search
) -> dict:
    """
    Find a unique locator for an element using a semantic-first approach.

    Strategy Priority (Semantic-First):
    0. ELEMENT DATA: If element_data is provided (from browser-use DOM), generate locators from those attributes
    1. TEXT-FIRST: Semantic locators from expected_text - Most reliable, uses actual visible text
    2. SEMANTIC: Locators from description - Fallback when expected_text not available
    3. COORDINATE: Coordinate-based extraction + 21 strategies - Last resort when semantic fails

    The semantic-first approach is more reliable because:
    - Doesn't depend on viewport size or layout (centered layouts won't break it)
    - Matches what the AI "sees" (text, role, label)
    - Produces more stable locators (text=, role=, aria-label)

    SEMANTIC VALIDATION:
    - If expected_text is provided, we validate that the found element's actual text
      matches the expected text (case-insensitive, substring match)
    - This prevents "unique but wrong element" bugs where coordinates land on wrong element

    IFRAME SUPPORT:
    - If iframe_context is provided (e.g., 'iframe[id="main"]'), the element is inside an iframe
    - search_context will be frame_locator instead of page for correct DOM searches
    - Returned locator will be composite format: "iframe_context >>> locator"

    Args:
        page: Playwright page object (for coordinate-based fallback JavaScript)
        x: X coordinate of element center (used as fallback)
        y: Y coordinate of element center (used as fallback)
        element_id: Element identifier (elem_1, elem_2, etc.)
        element_description: Human-readable description (primary source for semantic locators)
        expected_text: The actual visible text AI sees on the element (e.g., "Submit", "Nike Air Max 270").
                      Used for semantic validation AND for text-first locator search.
        element_data: Optional dict with element attributes from browser-use DOM:
                     {"tagName": "a", "id": "", "textContent": "Services", "href": "/services", ...}
        search_context: The context to use for locator searches (page or frame_locator).
                       If None, defaults to page. Use frame_locator for iframe elements.
        iframe_context: Optional iframe locator (e.g., 'iframe[id="main"]') for composite locator generation.
        skip_element_data_step: When True, STEP 0 does not run and the request is never treated as a
                       collection (STEP 0 already proved ONE unique element); the steps after it run as usual.
        group_mark: What NLRF's plan says of the step. False: the description's words and the table
                       detection never answer with many matches. True / None: they vote as before.
        performed: The step acts on one element: the many-matches reply offers no list.

    Returns:
        Dict with best_locator, all_locators, validation_summary, validation_method, semantic_match
    """

    logger.info(f"🎯 Finding unique locator for {element_id}")
    logger.info(f"   Description: '{element_description}'")
    if expected_text:
        logger.info(f"   Expected text: '{expected_text}'")
    if element_data:
        logger.info(
            f"   Element data from index: <{element_data.get('tagName', '?')}> id='{element_data.get('id', '')}' text='{element_data.get('textContent', '')[:30]}...'"
        )
    if iframe_context:
        logger.info(f"   🖼️ Iframe context: {iframe_context}")
    logger.info(f"   Coordinates: ({x}, {y}) [fallback]")

    if not row_anchor_text:
        row_anchor_text = _derive_row_anchor_text_from_description(element_description)
        if row_anchor_text:
            logger.info(f"   📌 Row anchor derived from description: '{row_anchor_text}'")

    # q02 guard: an expected_text that IS the anchor datum makes every
    # text-derived accept target the anchor CELL (unique, so the row
    # rescue never fires). Correct it from the DOM evidence — idempotent
    # when actions.py already corrected upstream.
    expected_text, _anchor_corrected = correct_expected_text_for_row_anchor(
        expected_text, row_anchor_text, element_data
    )
    if _anchor_corrected:
        logger.info(
            f"   📌 ROW-ANCHOR CORRECTION: expected_text was the anchor datum "
            f"'{row_anchor_text}'; using element's own text '{expected_text}' "
            f"(signal: row-anchor-corrects-expected-text)"
        )

    # DELTA 1: Resolve the DOM node at (x, y) once via get_dom_element_at_coordinates.
    # Cache-hit path returns a fully-populated selector_map node (children_nodes is a list).
    # CDP-fallback path (element not in cache) returns a minimal node with children_nodes=None
    # and ax_node=None — Step 5 routes such nodes to the slow per-locator evaluate() path.
    resolved_node = None
    if browser_session is not None and expected_text:
        try:
            resolved_node = await browser_session.get_dom_element_at_coordinates(int(x), int(y))
        except Exception as e:
            logger.warning(
                f"get_dom_element_at_coordinates failed at ({x}, {y}) "
                f"expected={expected_text!r}: {e}"
            )
            resolved_node = None

    # ========================================
    # SEARCH CONTEXT: Use iframe context if provided
    # ========================================
    # search_context is either page (for main page elements) or
    # frame_locator (for elements inside iframes)
    if search_context is None:
        search_context = page

    # ========================================
    # PRE-CHECK: Reset element_data if it's the iframe container
    # ========================================
    # When browser-use provides element_data for an iframe but the user wants
    # an element INSIDE the iframe, we must reset element_data so STEP 1/2/3
    # will search inside the iframe for the actual target element.
    _frame_container_dropped = False
    if element_data and iframe_context:
        element_tag = element_data.get("tagName", "").lower()
        if element_tag == "iframe":
            _frame_container_dropped = True
            logger.info(f"⚠️ element_data is the iframe container (tagName={element_tag})")
            logger.info(
                f"   Resetting element_data - will search inside {iframe_context} for actual element"
            )
            element_data = None  # Force STEP 1/2/3 to find element inside iframe

    # bs #72: the frame node was the only element data and the cascade just dropped it, so
    # without a text the call names nothing: refuse before any step ships what lies at the point.
    # (Only after a drop: actions.py refuses every other no-evidence call at its top.)
    if _frame_container_dropped and not (expected_text or "").strip():
        logger.info(
            f"   ⛔ NO EVIDENCE: {element_id} '{element_description}' at ({x}, {y}) — "
            f"no element data and no expected text after the iframe reset; "
            f"refused (signal: no-evidence-refused)"
        )
        return {
            "element_id": element_id,
            "description": element_description,
            "found": False,
            "error": NO_EVIDENCE_ERROR,
            "error_type": "NoElementEvidence",
            "evidence": "none",
            "coordinates": {"x": x, "y": y},
            "validated": False,
            "count": 0,
            "unique": False,
            "valid": False,
            "validation_method": "playwright",
        }

    # ========================================
    # APPROACH METRICS: Build base dict for pattern analysis
    # ========================================
    # Captures element characteristics to enable future pattern analysis
    # (e.g., "buttons work better with text_first approach")
    # NOTE: This must be AFTER the iframe reset above to capture the actual
    # target element's characteristics, not the iframe container's.
    # has_id HERE means "the indexed DOM element carries an id". The candidate
    # accepts in agent/actions.py write the SAME key from the LOCATOR string
    # (_locator_has_id), so the field is two-valued across captured metrics —
    # 2,355 of 3,580 rows in nlrf's bench corpus are the locator form. Split on
    # locator_approach (actions_candidate*) before aggregating it; reading the
    # two together silently answers a third question. NOTHING reads the field
    # today — the one reader, nlrf's tools/analyze_locator_patterns.py, was
    # deleted as unrunnable (retired JSONL input, and a depth→strategy map that
    # labelled the accessibility bucket "Coordinate Fallback"). It is kept
    # because 1,840 captured runs carry it. A future reader decides which
    # definition it wants — in the reader, not here.
    _approach_metrics_base = {
        "element_tag": element_data.get("tagName", "").lower() if element_data else "",
        "has_id": bool(element_data.get("id")) if element_data else False,
        "has_text_content": bool(element_data.get("textContent", "").strip())
        if element_data
        else False,
        "element_data_available": bool(element_data),
        "is_collection": is_collection is True,
        "is_in_iframe": bool(iframe_context),
    }

    # ========================================
    # STEP 0: ELEMENT-DATA approach (highest priority - FASTEST)
    # ========================================
    # When element_index is provided, we already have element attributes from browser-use DOM.
    # This is the FASTEST approach - no coordinate-based JavaScript needed.
    if element_data and not skip_element_data_step:
        result = await _generate_locators_from_element_data(
            search_context,
            element_data,
            element_id,
            element_description,
            expected_text,
            iframe_context=iframe_context,  # Pass iframe context for proper xpath/CSS handling
            confirmed_coords=(x, y)
            if x is not None and y is not None
            else None,  # Use explicit None checks (0 is valid coord)
            vision_type_hint=vision_type_hint,  # 1 of 2 sources of truth (probe is the other)
            vision_framework_hint=vision_framework_hint,
            page=page,  # Page-level for DOM probe (search_context may be frame_locator)
            row_anchor_text=row_anchor_text,  # Row-scoped rescue for per-row actions (G1)
            action=action,  # E2a fitness rule; None when the flag is off
            is_collection=is_collection,  # Gates the collection handler's no-text walk (bs #33)
            group_mark=group_mark,
        )
        if result:
            # Add approach metrics for pattern analysis
            result["approach_metrics"] = {
                **_approach_metrics_base,
                "locator_approach": "element_data",
                "fallback_depth": 1,
                "success": True,
            }
            # Add iframe prefix to best_locator AND all_locators
            return apply_frame_to_result(result, iframe_context)
    # ========================================
    # STEP 0.5: Collection detection (hybrid: is_collection flag + keyword fallback)
    # ========================================
    # Priority 1: Explicit is_collection=True from custom action (most reliable)
    # Priority 2: Fallback keyword detection in description (backup, suppressed
    # when a row_anchor_text names a specific row — see _should_treat_as_collection)
    #
    # DESIGN: If CrewAI determined this is a collection, trust that decision
    # and return a multi-element locator even if only 1 element is currently visible.

    explicit_collection = is_collection is True
    # Skip mode: STEP 0 already proved ONE unique element, so a collection word must not skip STEP 1.
    is_collection_request = not skip_element_data_step and _should_treat_as_collection(
        is_collection, element_description, row_anchor_text, group_mark
    )

    if is_collection_request and expected_text:
        logger.info("🔍 Step 0.5: Collection detected - trying multi-element approach")
        if explicit_collection:
            logger.info("   Detection method: is_collection=True (from custom action)")
        else:
            logger.info("   Detection method: collection keywords in description (fallback)")

        # Try text-traversal to find collection (works even without element_data)
        collection_result = await _find_collection_by_text_traversal(search_context, expected_text)

        if collection_result:
            locator = collection_result.get("locator")
            count = collection_result.get("count", 0)

            # DESIGN DECISION: If collection is explicit, return collection locator regardless of count
            # This handles filtered results (search returns 1 row) correctly
            should_return_collection = explicit_collection or count > 1

            if should_return_collection:
                logger.info(f"   ✅ COLLECTION locator found: {locator} (count={count})")

                # Apply iframe prefix if needed
                if iframe_context:
                    locator = add_frame(locator, iframe_context)

                collection_stability = classify_locator(locator)
                return {
                    "element_id": element_id,
                    "description": element_description,
                    "found": True,
                    "best_locator": locator,
                    "stability": collection_stability,
                    "is_collection": True,
                    "element_type": "collection",
                    "all_locators": [
                        {
                            "type": "collection",
                            "locator": locator,
                            "priority": 0,
                            "strategy": "Collection via text-traversal",
                            "count": count,
                            "unique": False,  # Collections are never unique (even if count==1)
                            "valid": True,
                            "validated": True,
                            "semantic_match": True,
                            "validation_method": "playwright",
                            "stability": collection_stability,
                        }
                    ],
                    "element_info": {
                        "expected_text": expected_text,
                        "row_class": collection_result.get("row_class", ""),
                        "explicit_collection": explicit_collection,
                    },
                    "coordinates": {
                        "x": x,
                        "y": y,
                        "note": "Collection found - coordinates used as hint only",
                    },
                    "validation_summary": {
                        "total_generated": 1,
                        "valid": 1,
                        "unique": 0,  # Collections are never unique
                        "validated": 1,
                        "best_type": "collection",
                        "best_strategy": "Text-traversal collection finder",
                        "validation_method": "playwright",
                    },
                    "validated": True,
                    "count": count,
                    "unique": False,  # Collections are never unique (even if count==1)
                    "valid": True,
                    "semantic_match": True,
                    "validation_method": "playwright",
                    # Approach metrics for pattern analysis
                    "approach_metrics": {
                        **_approach_metrics_base,
                        "locator_approach": "collection",
                        "fallback_depth": 3,
                        "success": True,
                    },
                }
            else:
                logger.info(
                    f"   ⚠️ Collection found but count={count}, no explicit flag, falling through to single-element"
                )
        else:
            logger.info(
                "   ⚠️ Collection text-traversal failed, falling through to single-element approaches"
            )

    # ========================================
    # STEP 1: Try TEXT-FIRST approach (using expected_text)
    # ========================================
    # This is the MOST RELIABLE approach - uses the actual text AI sees
    # (only runs if not a table-row scenario, or if table-row detection failed)
    #
    # NEVER on a collection request: a text-first locator matches ONE element
    # by its own text, so it cannot represent a collection — it pins a single
    # item. Bench q10 ("get the titles of all books ... verify there are 20")
    # came back as [title="A Light in the Attic"], 1 match, asserted against
    # 20. Across the captured corpus text_first answers a collection request
    # 10 times at a 40% pass rate, against 94% (element_data) and 93%
    # (accessibility). Skipping it strands nothing: semantic, the
    # accessibility API and the 21 coordinate strategies all still run below.
    if expected_text and expected_text.strip() and not is_collection_request:
        logger.info(f"🔍 Step 1: Trying TEXT-FIRST locators from expected_text: '{expected_text}'")

        text_result = await _find_element_by_expected_text(
            search_context,
            expected_text,
            element_description,
            x,
            y,
            vision_type_hint=vision_type_hint,
            probe_page=page,  # Page-level for the DOM probe (search_context may be a frame_locator)
            iframe_context=iframe_context,
            row_anchor_text=row_anchor_text,  # Row-scoped rescue for per-row actions (G1)
            action=action,  # E2a fitness rule; None when the flag is off
        )

        if text_result:
            # text_result is now a dict with 'locator' and optionally 'element_type'
            text_locator = text_result.get("locator")
            element_type = text_result.get("element_type")  # 'checkbox', 'radio', or None

            # Add iframe prefix if needed
            if iframe_context:
                text_locator = add_frame(text_locator, iframe_context)

            logger.info(
                f"✅ TEXT-FIRST locator found: {text_locator}"
                + (f" (element_type={element_type})" if element_type else "")
            )

            # Determine strategy name based on whether it's a checkbox/radio
            if element_type:
                strategy_name = f"Checkbox/Radio INPUT locator (type={element_type})"
                locator_type = f"{element_type}-input"
            else:
                strategy_name = "Text-first locator from expected_text"
                locator_type = "text-first"

            # Text-first locators can carry nth= disambiguation (positional)
            # or data-bound text like "Cart (3 items)" (volatile) — classify
            # the finished locator so the payload is honest about it.
            text_first_stability = _classify_result_stability(
                text_result, text_locator, iframe_context
            )

            # Carry the hidden-input redirect contract (G3) into element_info
            # so the Assembler can click the proxy but read state from the
            # real input.
            _text_element_info = {"expected_text": expected_text}
            if element_type:
                _text_element_info["element_type"] = element_type
            for _g3_key in ("hidden_input", "input_locator", "proxy_kind"):
                if _g3_key in text_result:
                    _text_element_info[_g3_key] = text_result[_g3_key]
            return {
                "element_id": element_id,
                "description": element_description,
                "found": True,
                "best_locator": text_locator,
                "stability": text_first_stability,
                # G1 row-anchor contract: anchored composite, or ambiguous
                # anchor that fell through to nth= (nlrf warns on the flag).
                **({"row_anchored": True} if text_result.get("row_anchored") else {}),
                **(
                    {"row_anchor_ambiguous": True}
                    if text_result.get("row_anchor_ambiguous")
                    else {}
                ),
                "element_type": element_type,  # NEW: Pass element_type to caller
                "all_locators": [
                    {
                        "type": locator_type,
                        "locator": text_locator,  # Already has iframe prefix from line 2400
                        "priority": 0,
                        "strategy": strategy_name,
                        "count": 1,
                        "unique": True,
                        "valid": True,
                        "validated": True,
                        "semantic_match": True,  # By definition, text-first is semantically correct
                        "validation_method": "playwright",
                        "stability": text_first_stability,
                    }
                ],
                "element_info": _text_element_info,
                "coordinates": {"x": x, "y": y, "note": "Not used - text-first approach succeeded"},
                "validation_summary": {
                    "total_generated": 1,
                    "valid": 1,
                    "unique": 1,
                    "validated": 1,
                    "best_type": locator_type,
                    "best_strategy": strategy_name,
                    "validation_method": "playwright",
                },
                # Top-level validation fields (required by workflow validation)
                "validated": True,
                "count": 1,
                "unique": True,
                "valid": True,
                "semantic_match": True,
                "validation_method": "playwright",
                # Approach metrics for pattern analysis
                "approach_metrics": {
                    **_approach_metrics_base,
                    "locator_approach": "text_first",
                    "fallback_depth": 4,
                    "success": True,
                },
            }
        else:
            logger.info("⚠️ TEXT-FIRST approach failed - trying table cell locators")
    elif is_collection_request:
        logger.info(
            "   ⏭️ Collection request - skipping TEXT-FIRST (a single-element "
            "locator cannot represent a collection)"
        )
    else:
        logger.info("⚠️ No expected_text provided - skipping TEXT-FIRST approach")

    # ========================================
    # STEP 2: Try SEMANTIC LOCATORS from description (fallback)
    # ========================================
    # This is a fallback when expected_text is not available or didn't work
    if element_description and element_description.strip():
        logger.info(
            f"🔍 Step 2: Trying SEMANTIC locators from description: '{element_description}'"
        )

        semantic_result = await _find_element_by_description(
            search_context, element_description, row_anchor_text=row_anchor_text
        )

        if semantic_result:
            semantic_locator = semantic_result["locator"]
            # Add iframe prefix if needed
            if iframe_context:
                semantic_locator = add_frame(semantic_locator, iframe_context)

            # If expected_text provided, validate that we found the right element
            semantic_match = True
            actual_text = ""
            validation_method = "playwright"
            accept = True
            if expected_text:
                # bs #77: search_context is already the frame, so the bare locator is checked
                semantic_match, actual_text = await validate_semantic_match(
                    None, expected_text, page=search_context, locator=semantic_result["locator"]
                )
                accept = semantic_match
                if not semantic_match:
                    logger.warning("⚠️ Description-based locator found BUT text doesn't match!")
                    logger.warning(f"   Expected: '{expected_text}'")
                    logger.warning(f"   Actual: '{actual_text}'")
                    logger.info("   Continuing to coordinate-based approach...")
                    # Don't return - continue to try coordinates
                else:
                    logger.info("✅ Semantic locator is correct (text matches)")
            else:
                # The locator was built from description keywords alone
                # (substring matchers) and there is no expected_text to check
                # it against. Acceptance unchanged, but reported UNVERIFIED
                # instead of validated (A6).
                semantic_match = False
                validation_method = "description_derived"
                logger.info(
                    "   ⚠️ No expected_text — accepting description-derived locator UNVERIFIED (A6)"
                )

            if accept and action:
                _misfit = await check_action_fit(
                    search_context, semantic_result["locator"], action, expected_text
                )
                if _misfit:
                    logger.info(
                        f"   ⛔ Semantic locator '{semantic_locator}' — {_misfit}; "
                        f"continuing (signal: action-misfit-rejected)"
                    )
                    accept = False

            if accept:
                logger.info(f"✅ Semantic locator found: {semantic_locator}")
                semantic_stability = _classify_result_stability(
                    semantic_result, semantic_locator, iframe_context
                )
                return {
                    "element_id": element_id,
                    "description": element_description,
                    "found": True,
                    "best_locator": semantic_locator,
                    "stability": semantic_stability,
                    **({"row_anchored": True} if semantic_result.get("row_anchored") else {}),
                    "all_locators": [
                        {
                            "type": "semantic",
                            "locator": semantic_locator,
                            "priority": 0,
                            "strategy": "Semantic locator from description",
                            "count": 1,
                            "unique": True,
                            "valid": True,
                            "validated": True,
                            "semantic_match": semantic_match,
                            "validation_method": validation_method,
                            "stability": semantic_stability,
                        }
                    ],
                    "element_info": {"description": element_description, "actual_text": actual_text}
                    if actual_text
                    else {"description": element_description},
                    "coordinates": {
                        "x": x,
                        "y": y,
                        "note": "Not used - semantic approach succeeded",
                    },
                    "validation_summary": {
                        "total_generated": 1,
                        "valid": 1,
                        "unique": 1,
                        "validated": 1,
                        "best_type": "semantic",
                        "best_strategy": "Semantic locator from description",
                        "validation_method": validation_method,
                    },
                    # Top-level validation fields (required by workflow validation)
                    "validated": True,
                    "count": 1,
                    "unique": True,
                    "valid": True,
                    "semantic_match": semantic_match,
                    "validation_method": "playwright",
                    # Approach metrics for pattern analysis
                    "approach_metrics": {
                        **_approach_metrics_base,
                        "locator_approach": "semantic",
                        "fallback_depth": 5,
                        "success": True,
                    },
                }
        else:
            logger.info("⚠️ Semantic approach failed - falling back to accessibility API")
    else:
        logger.info("⚠️ No description provided - skipping semantic approach")

    # ========================================
    # STEP 2.5: ACCESSIBILITY API FALLBACK
    # ========================================
    # Uses Playwright's live DOM query to generate robust role-based locators.
    # This is fundamentally different from cached element indices:
    # - Queries CURRENT page state (not stale indices)
    # - Works after search/filter/AJAX without refresh
    # - Handles tables, grids, dialogs, menus, etc.
    logger.info("🔍 Step 2.5: Trying ACCESSIBILITY API fallback")

    accessibility_result = await _find_element_via_accessibility(
        page=page,
        x=x,
        y=y,
        element_description=element_description,
        expected_text=expected_text,
        search_context=search_context,
        iframe_context=iframe_context,
        is_collection=is_collection,
        group_mark=group_mark,
    )

    # Validate against expected_text if provided. D1 (dialog-clobber): a
    # DETECTED mismatch rejects the fallback result instead of accepting it
    # — the clobber run accepted role=dialog[...] for 'Sign In' despite
    # logging the mismatch. Task 7 precedent: never return-something-over-
    # fail on a detected contradiction; the coordinate-based approach below
    # is the next honest step. No expected_text means nothing to contradict —
    # accept stands. A role without a name is compared by its own text.
    semantic_match = True
    if accessibility_result and accessibility_result.get("locator"):
        if expected_text and accessibility_result.get("accessible_name"):
            expected_lower = expected_text.lower()
            accessible_lower = accessibility_result["accessible_name"].lower()
            semantic_match = (
                expected_lower in accessible_lower or accessible_lower in expected_lower
            )
        if not semantic_match:
            logger.info(
                f"   ⛔ Accessibility fallback found "
                f"'{accessibility_result['accessible_name']}' but expected "
                f"'{expected_text}' — rejecting the mismatched result "
                f"(signal: accessibility-mismatch-rejected); falling back "
                f"to coordinate-based approach"
            )
            accessibility_result = None
        elif (
            expected_text
            and not accessibility_result.get("accessible_name")
            and accessibility_result.get("element_type") != "collection"
            and not await _nameless_role_shows(
                search_context,
                strip_frame(accessibility_result["locator"], iframe_context),
                expected_text,
            )
        ):
            logger.info(
                f"   ⛔ Accessibility fallback '{accessibility_result['locator']}' has no name and "
                f"its own text is not '{expected_text}' — falling back to coordinate-based "
                f"approach (signal: nameless-role-text-rejected)"
            )
            accessibility_result = None

    # bs #53: a 2.5 site can return a string other than the one it counted.
    if accessibility_result and accessibility_result.get("locator"):
        if not await _returned_string_matches(search_context, accessibility_result, iframe_context):
            logger.info(
                f"   ⛔ Accessibility fallback '{accessibility_result['locator']}' does not "
                f"match the element(s) it reported — falling back to coordinate-based "
                f"approach (signal: accessibility-string-unconfirmed)"
            )
            accessibility_result = None

    # E2a. Skipped for collections (a many-match evaluate is strict-mode) and
    # inside iframes (the locator is Browser-Library composite, `>>>`, which
    # Playwright cannot evaluate) — both fail open, i.e. today's behaviour.
    if (
        action
        and not iframe_context
        and accessibility_result
        and accessibility_result.get("locator")
        and accessibility_result.get("element_type") != "collection"
    ):
        _misfit = await check_action_fit(
            search_context, accessibility_result["locator"], action, expected_text
        )
        if _misfit:
            logger.info(
                f"   ⛔ Accessibility fallback '{accessibility_result['locator']}' — {_misfit}; "
                f"falling back to coordinate-based approach (signal: action-misfit-rejected)"
            )
            accessibility_result = None

    if accessibility_result and accessibility_result.get("locator"):
        locator = accessibility_result["locator"]
        logger.info(f"✅ ACCESSIBILITY FALLBACK SUCCESS: {locator}")

        accessibility_stability = classify_locator(locator)
        return apply_frame_to_result(
            {
                # CRITICAL: workflow.py extraction requires these fields
                "element_id": element_id,
                "description": element_description,
                "found": True,  # CRITICAL: Required by registration.py to recognize as success
                "best_locator": locator,
                "stability": accessibility_stability,
                "all_locators": [
                    {
                        "locator": locator,
                        "method": "accessibility_role",
                        "priority": 1,
                        "stability": accessibility_stability,
                    }
                ],
                "preferred_method": "accessibility_role",
                "validated": True,
                "count": accessibility_result.get("count", 1),
                "unique": accessibility_result.get("unique", True),
                "valid": True,
                "semantic_match": semantic_match,
                "validation_method": "playwright",
                # Pass through element_type for collection FOR loop handling
                "element_type": accessibility_result.get("element_type"),
                "row_texts": accessibility_result.get("row_texts"),
                "validation_text": accessibility_result.get("validation_text"),
                # Element info for debugging and metrics
                "element_info": {
                    "role": accessibility_result.get("role", "unknown"),
                    "aria_label": accessibility_result.get("table_label"),
                    "source": "accessibility_fallback",
                    "selector_type": accessibility_result.get("selector_type", "unknown"),
                },
                # Add validation_summary for actions.py logging
                "validation_summary": {
                    "total_generated": 1,
                    "valid": 1,
                    "unique": 1 if accessibility_result.get("unique", True) else 0,
                    "validated": 1,
                    "not_found": 0,
                    "not_unique": 0 if accessibility_result.get("unique", True) else 1,
                    "errors": 0,
                    "best_type": accessibility_result.get("role", "accessibility"),
                    "best_strategy": accessibility_result.get("strategy", "accessibility_role"),
                    "validation_method": "playwright",
                },
                "approach_metrics": {
                    **_approach_metrics_base,
                    "locator_approach": "accessibility",
                    "strategy_used": accessibility_result.get("strategy", "accessibility_role"),
                    "role": accessibility_result.get("role"),
                    "fallback_depth": 6,  # Accessibility fallback
                    "success": True,
                },
            },
            iframe_context,
        )

    else:
        logger.info("⚠️ Accessibility fallback failed - falling back to coordinate-based approach")

    # ========================================
    # STEP 3: FALLBACK - Coordinate-based approach (21 strategies)
    # ========================================
    logger.info(f"🔍 Step 3: Using COORDINATE-based approach at ({x}, {y})")

    # For iframe elements, we need to run JavaScript INSIDE the iframe
    # using relative coordinates (subtracting iframe position)
    eval_context = page  # Default: run JS on main page
    eval_x, eval_y = x, y  # Default: use original coordinates

    if iframe_context:
        logger.info(f"🖼️ Element is inside iframe {iframe_context} - switching to iframe context")
        try:
            # Get the iframe's Frame object for JavaScript execution
            iframe_locator = frame_element(page, iframe_context)
            iframe_box = await iframe_locator.bounding_box()

            if iframe_box:
                # Calculate relative coordinates inside iframe
                eval_x = x - iframe_box["x"]
                eval_y = y - iframe_box["y"]
                logger.info(f"   📐 Relative coordinates: ({eval_x:.1f}, {eval_y:.1f})")

                # Get the iframe's content frame for JS execution
                # NOTE: Must use element_handle() first, then content_frame()
                iframe_element = await iframe_locator.element_handle()
                if iframe_element:
                    eval_context = await iframe_element.content_frame()
                    if eval_context:
                        logger.info("   ✅ Got iframe content frame for JavaScript execution")
                    else:
                        logger.warning("   ⚠️ Could not get iframe content frame - using main page")
                        eval_context = page
                        eval_x, eval_y = x, y
                else:
                    logger.warning("   ⚠️ Could not get iframe element handle - using main page")
                    eval_context = page
                    eval_x, eval_y = x, y
            else:
                logger.warning("   ⚠️ Could not get iframe bounding box - using main page")
        except Exception as e:
            logger.warning(f"   ⚠️ Error getting iframe context: {e}")
            eval_context = page
            eval_x, eval_y = x, y

    # Get the element at coordinates
    try:
        # Use Playwright to get element at coordinates (Shadow DOM aware)
        # For iframe elements, this runs inside the iframe with relative coords
        element_exists = await eval_context.evaluate(
            SHADOW_DOM_ELEMENT_FROM_POINT_JS, {"x": eval_x, "y": eval_y}
        )

        if not element_exists:
            logger.error(f"❌ No element found at coordinates ({x}, {y})")
            return {
                "element_id": element_id,
                "description": element_description,
                "found": False,
                "error": f"No element at coordinates ({x}, {y}) and semantic approach also failed",
                # Track failure metrics for pattern analysis
                "approach_metrics": {
                    **_approach_metrics_base,
                    "locator_approach": "coordinate_fallback",
                    "fallback_depth": 7,
                    "success": False,
                },
            }

        # Check if we got BODY or HTML (coordinates landed in empty space) - Shadow DOM aware
        tag_check = await eval_context.evaluate(SHADOW_DOM_TAG_NAME_JS, {"x": eval_x, "y": eval_y})

        if tag_check in ["body", "html"]:
            # Both semantic AND coordinate approaches failed
            logger.error(f"❌ Coordinates ({x}, {y}) landed on {tag_check.upper()} (empty space)")
            logger.error(
                f"   Both semantic and coordinate approaches failed for: {element_description}"
            )
            return {
                "element_id": element_id,
                "description": element_description,
                "found": False,
                "error": f"Semantic approach failed and coordinates ({x}, {y}) landed on {tag_check.upper()} (empty space)",
                "coordinates": {"x": x, "y": y},
                "landed_on": tag_check,  # bs #91: registration names the point's unit on this failure
                "validation_summary": {
                    "total_generated": 0,
                    "valid": 0,
                    "unique": 0,
                    "validated": 0,
                    "best_type": None,
                    "best_strategy": None,
                    "validation_method": "playwright",
                },
                # Track failure metrics for pattern analysis
                "approach_metrics": {
                    **_approach_metrics_base,
                    "locator_approach": "coordinate_fallback",
                    "fallback_depth": 7,
                    "success": False,
                },
            }

        # bs #54 item 3: no locator string reaches into a frame inside the frame, so the
        # <iframe> element must not ship as found. No landed_on: that key means a unit error.
        if iframe_context and tag_check == "iframe":
            logger.error(f"❌ Point ({x}, {y}) is on a frame element, frame {iframe_context}")
            # eval_context is the page when the frame could not be entered: the point then
            # lands on the frame element itself, not on a frame inside it.
            if eval_context is page:
                why = (
                    "the frame could not be entered and the point lands on the frame element itself"
                )
            else:
                why = "a frame inside a frame is not supported"
            return {
                "element_id": element_id,
                "description": element_description,
                "found": False,
                "error": f"The point ({x}, {y}) is on a frame element: {why}",
                "approach_metrics": {
                    **_approach_metrics_base,
                    "locator_approach": "coordinate_fallback",
                    "fallback_depth": 7,
                    "success": False,
                },
            }

    except Exception as e:
        logger.error(f"❌ Error getting element at coordinates: {e}")
        return {
            "element_id": element_id,
            "found": False,
            "error": str(e),
            # Track failure metrics for pattern analysis
            "approach_metrics": {
                **_approach_metrics_base,
                "locator_approach": "coordinate_fallback",
                "fallback_depth": 7,
                "success": False,
            },
        }

    # Step 2: Extract all possible attributes from the element (Shadow DOM aware)
    # For iframe elements, this runs inside the iframe with relative coords
    try:
        element_data = await eval_context.evaluate(
            """(coords) => {
                // Shadow DOM aware element detection
                function getElementFromPointWithShadow(root, x, y) {
                    let element = root.elementFromPoint(x, y);
                    if (!element) return null;
                    while (element && element.shadowRoot) {
                        const shadowElement = element.shadowRoot.elementFromPoint(x, y);
                        if (shadowElement && shadowElement !== element) {
                            element = shadowElement;
                        } else {
                            break;
                        }
                    }
                    return element;
                }
                
                const element = getElementFromPointWithShadow(document, coords.x, coords.y);
                if (!element) return null;
                
                const rect = element.getBoundingClientRect();
                // D8 / D12: a hidden-value field (password / secret-marked) shows no typed text
                const hid = """
            + HIDES_VALUE_JS
            + """(element);
                const hidText = """
            + HIDES_TEXT_JS
            + """(element);

                // Get all attributes
                const attrs = {};
                for (let attr of element.attributes) {
                    attrs[attr.name] = attr.value;
                }
                
                // Get computed role
                let computedRole = element.getAttribute('role');
                if (!computedRole) {
                    // Try to infer role from tag
                    const tagRoleMap = {
                        'button': 'button',
                        'a': 'link',
                        'input': element.type || 'textbox',
                        'textarea': 'textbox',
                        'select': 'combobox',
                        'img': 'img',
                        'h1': 'heading', 'h2': 'heading', 'h3': 'heading',
                        'nav': 'navigation',
                        'main': 'main',
                        'header': 'banner',
                        'footer': 'contentinfo'
                    };
                    computedRole = tagRoleMap[element.tagName.toLowerCase()];
                }
                
                return {
                    tagName: element.tagName.toLowerCase(),
                    id: element.id || '',
                    name: element.name || '',
                    className: element.className || '',
                    textContent: hidText ? '' : element.textContent?.trim().substring(0, 100) || '',
                    innerText: hidText ? '' : element.innerText?.trim().substring(0, 100) || '',
                    value: hid ? '' : element.value || '',
                    placeholder: element.placeholder || '',
                    title: element.title || '',
                    alt: element.alt || '',
                    href: hid ? '' : (element.href || ''),
                    src: element.src || '',
                    type: element.type || '',
                    ariaLabel: element.getAttribute('aria-label') || '',
                    ariaDescribedby: element.getAttribute('aria-describedby') || '',
                    dataTestId: element.getAttribute('data-testid') || '',
                    dataTest: element.getAttribute('data-test') || '',
                    dataQa: element.getAttribute('data-qa') || '',
                    role: computedRole || '',
                    attributes: attrs,
                    coordinates: {
                        x: rect.left + rect.width / 2,
                        y: rect.top + rect.height / 2
                    },
                    // Get parent context
                    parentId: element.parentElement?.id || '',
                    parentClass: element.parentElement?.className || '',
                    // Get position among siblings
                    siblingIndex: Array.from(element.parentElement?.children || []).indexOf(element) + 1,
                    totalSiblings: element.parentElement?.children.length || 0
                };
            }""",
            {"x": eval_x, "y": eval_y},
        )

        if not element_data:
            logger.error("❌ Could not extract element data")
            return {
                "element_id": element_id,
                "description": element_description,
                "found": False,
                "error": "Could not extract element data",
            }

        logger.info(
            f'📋 Element data: tag={element_data["tagName"]}, id={element_data["id"]}, text="{element_data["textContent"][:30]}..."'
        )

    except Exception as e:
        logger.error(f"❌ Error extracting element data: {e}")
        return {
            "element_id": element_id,
            "description": element_description,
            "found": False,
            "error": str(e),
        }

    # Step 3: Try multiple locator strategies in priority order
    locator_strategies = _build_coordinate_strategies(element_data)

    logger.info(f"🔍 Generated {len(locator_strategies)} locator strategies to test")

    # Step 4: Validate each strategy
    # Sort strategies by priority for optimal early exit
    # Lower priority number = better locator (1=ID is best, 18=XPath-first-of-class is worst)
    # Stability tier first, then priority (E1): volatile ids and positional
    # strategies sink below stable candidates but stay in the cascade as
    # last resorts — demoted, never deleted.
    sorted_strategies = sorted(
        locator_strategies,
        key=lambda x: (stability_rank(x.get("stability", STABLE)), x["priority"]),
    )
    validated_locators = await _validate_strategy_candidates(
        search_context,
        sorted_strategies,
        expected_text=expected_text,
        row_anchor_text=row_anchor_text,
        x=x,
        y=y,
    )

    # Step 5: Select best locator (unique, lowest priority number)
    # WITH SEMANTIC VALIDATION if expected_text is provided
    unique_locators = [loc for loc in validated_locators if loc.get("valid") and loc.get("unique")]

    best_locator_obj = None  # Initialize to None
    semantic_match = True  # Assume match unless expected_text is provided
    actual_text = ""

    if unique_locators:
        # Sort by stability tier, then priority (E1): a volatile id only
        # wins when no stable candidate validated.
        sorted_locators = sorted(
            unique_locators,
            key=lambda x: (stability_rank(x.get("stability", STABLE)), x["priority"]),
        )

        # E2a. Rejected entries are marked valid=False: workflow.py's PHASE-2
        # re-ranker scores every unique+valid entry of all_locators and would
        # otherwise re-promote a locator this step cannot use.
        if action:
            _fitting = []
            for loc in sorted_locators:
                _misfit = await check_action_fit(
                    search_context, loc["locator"], action, expected_text
                )
                if _misfit:
                    loc["valid"] = False
                    loc["action_misfit"] = _misfit
                    logger.info(
                        f"   ⛔ {loc['type']}: '{loc['locator']}' — {_misfit} "
                        f"(signal: action-misfit-rejected)"
                    )
                else:
                    _fitting.append(loc)
            if not _fitting:
                logger.error(
                    f"   ❌ ACTION MISFIT: none of the {len(sorted_locators)} unique "
                    f"locators can perform '{action}'"
                )
                return {
                    "element_id": element_id,
                    "description": element_description,
                    "found": False,
                    "error": (
                        f"Action misfit: none of the {len(sorted_locators)} unique "
                        f"locators can perform '{action}'"
                    ),
                    "candidate_locators": [loc["locator"] for loc in sorted_locators[:3]],
                    "approach_metrics": {
                        **_approach_metrics_base,
                        "locator_approach": "coordinate_fallback",
                        "fallback_depth": 7,
                        "success": False,
                    },
                }
            sorted_locators = _fitting

        # If expected_text is provided, find a locator that ALSO matches semantically
        if expected_text:
            logger.info(f"🔍 Checking semantic match for {len(sorted_locators)} unique locators...")

            # _fast_path_resolved: True once a definitive decision is reached in the
            # fast path (either "matched + identity confirmed" or "semantic mismatch").
            # When it stays False, the slow per-locator path runs below.
            _fast_path_resolved = False

            if resolved_node is not None and resolved_node.children_nodes is not None:
                # Fast path: cache-hit node has full AX/text data — one semantic check
                # covers all candidates without CDP round-trips.
                # CDP fallback nodes (children_nodes=None) have incomplete text data
                # and are routed to the slow path instead.
                is_match, actual_text = await validate_semantic_match(resolved_node, expected_text)
                semantic_match = is_match
                if is_match:
                    # The element at (x, y) matches expected_text. Now verify that the
                    # top-priority locator resolves to that same element. A locator
                    # generated from text or attributes can uniquely match a *different*
                    # element on the page while the resolved_node proves only the element
                    # at (x, y) is correct.
                    _best = sorted_locators[0]
                    _identity_ok = False
                    try:
                        bbox = await search_context.locator(_best["locator"]).bounding_box()
                        if bbox is not None:
                            _TOL = 2.0  # pixels — accounts for subpixel coord rounding
                            _identity_ok = (
                                bbox["x"] - _TOL <= x <= bbox["x"] + bbox["width"] + _TOL
                                and bbox["y"] - _TOL <= y <= bbox["y"] + bbox["height"] + _TOL
                            )
                    except Exception:
                        pass  # bounding_box() failed; fall through to slow path

                    if _identity_ok:
                        _best["semantic_match"] = True
                        _best["actual_text"] = actual_text
                        best_locator_obj = _best
                        _fast_path_resolved = True
                        logger.info(
                            f"   ✅ Semantically matched and identity verified: {_best['locator']}"
                        )
                    else:
                        logger.warning(
                            f"   ⚠️ Fast path: {_best['locator']!r} doesn't contain "
                            f"({x}, {y}) — checking each locator individually"
                        )
                        # _fast_path_resolved stays False; slow path will run below
                else:
                    # Element at (x, y) doesn't match expected_text — no locator for a
                    # different element can fix this; mark all and skip the slow path.
                    for loc in sorted_locators:
                        loc["semantic_match"] = False
                        loc["actual_text"] = actual_text
                    _fast_path_resolved = True

            if not _fast_path_resolved:
                if resolved_node is not None and resolved_node.children_nodes is not None:
                    # Identity-fail slow path: resolved_node already confirmed the element
                    # at (x, y) has the expected text, so semantic match is proven.
                    # We only need to find which unique locator resolves to that same element.
                    # One bounding_box() call per locator — cheaper than evaluate() + bounding_box().
                    for loc in sorted_locators:
                        _slow_bbox_ok = False
                        try:
                            _bb = await search_context.locator(loc["locator"]).bounding_box()
                            if _bb is not None:
                                _TOL = 2.0
                                _slow_bbox_ok = (
                                    _bb["x"] - _TOL <= x <= _bb["x"] + _bb["width"] + _TOL
                                    and _bb["y"] - _TOL <= y <= _bb["y"] + _bb["height"] + _TOL
                                )
                        except Exception as _bbox_err:
                            logger.debug(
                                f"   bounding_box() error for {loc['locator']!r}: {_bbox_err}"
                            )
                        loc["semantic_match"] = _slow_bbox_ok
                        loc["actual_text"] = actual_text  # already set from node check
                        if _slow_bbox_ok and best_locator_obj is None:
                            best_locator_obj = loc
                            logger.info(
                                f"   ✅ Spatially verified locator "
                                f"(semantic confirmed by node): {loc['locator']}"
                            )
                            break
                else:
                    # Standard slow path: no resolved node or CDP fallback node —
                    # evaluate each candidate locator directly for text content.
                    for loc in sorted_locators:
                        is_match, text = await validate_semantic_match(
                            None, expected_text, page=search_context, locator=loc["locator"]
                        )
                        loc["semantic_match"] = is_match
                        loc["actual_text"] = text
                        if is_match and best_locator_obj is None:
                            best_locator_obj = loc
                            actual_text = text
                            logger.info(
                                f"   ✅ Found semantically matching locator: {loc['locator']}"
                            )
                            break

            # If no semantic match found, DO NOT return wrong locator - return failure instead
            if best_locator_obj is None:
                logger.error(
                    f"   ❌ SEMANTIC MISMATCH: No locator matched expected text '{expected_text}'"
                )
                logger.error(
                    f"   All {len(sorted_locators)} unique locators have wrong text content"
                )

                # Return failure - do not give back a wrong locator
                return {
                    "element_id": element_id,
                    "description": element_description,
                    "found": False,
                    "error": f"Semantic mismatch: Expected '{expected_text}' but none of the {len(sorted_locators)} unique locators matched",
                    "semantic_match": False,
                    "expected_text": expected_text,
                    "candidates_found": len(sorted_locators),
                    "candidate_locators": [
                        loc["locator"] for loc in sorted_locators[:3]
                    ],  # Top 3 for debugging
                }
        else:
            # No expected_text, just use first unique locator
            best_locator_obj = sorted_locators[0]

        if best_locator_obj:
            best_locator = best_locator_obj["locator"]

            # Log final selected locator with complete details
            logger.info("")
            logger.info(f"{'=' * 80}")
            logger.info(f"✅ FINAL SELECTED LOCATOR for {element_id}")
            logger.info(f"{'=' * 80}")
            logger.info(f"   Locator: {best_locator}")
            logger.info(f"   Type: {best_locator_obj['type']}")
            logger.info(f"   Priority: {best_locator_obj['priority']} (1=best, 18=worst)")
            logger.info(f"   Strategy: {best_locator_obj['strategy']}")
            logger.info("   Validation Results:")
            logger.info(f"      - count: {best_locator_obj['count']}")
            logger.info(f"      - unique: {best_locator_obj['unique']}")
            logger.info(f"      - valid: {best_locator_obj['valid']}")
            logger.info(f"      - validated: {best_locator_obj['validated']}")
            logger.info(f"      - semantic_match: {semantic_match}")
            if expected_text:
                logger.info(f"      - expected_text: '{expected_text}'")
                logger.info(
                    f"      - actual_text: '{actual_text[:50]}...' "
                    if len(actual_text) > 50
                    else f"      - actual_text: '{actual_text}'"
                )
            logger.info(f"      - validation_method: {best_locator_obj['validation_method']}")
            logger.info(f"   Total unique locators found: {len(unique_locators)}")
            logger.info(f"{'=' * 80}")
            logger.info("")
        else:
            best_locator = None
    else:
        best_locator = None
        many_error = ""

        # Log failure with detailed breakdown
        logger.error("")
        logger.error(f"{'=' * 80}")
        logger.error(f"❌ NO UNIQUE LOCATOR FOUND for {element_id}")
        logger.error(f"{'=' * 80}")

        # Log why - categorize failures
        non_unique = [
            loc for loc in validated_locators if loc.get("validated") and loc.get("count", 0) > 1
        ]
        not_found = [
            loc for loc in validated_locators if loc.get("validated") and loc.get("count", 0) == 0
        ]
        errors = [loc for loc in validated_locators if not loc.get("validated")]

        logger.error("   Failure Breakdown:")
        if non_unique:
            logger.error(
                f"      - {len(non_unique)} locators matched multiple elements (not unique)"
            )
            for loc in non_unique[:3]:  # Show first 3
                logger.error(f"         • {loc['type']}: count={loc['count']}")
            if is_collection is not True:
                many_error = many_matches_error(min(loc["count"] for loc in non_unique), performed)
        if not_found:
            logger.error(f"      - {len(not_found)} locators found no elements")
            for loc in not_found[:3]:  # Show first 3
                logger.error(f"         • {loc['type']}: {loc['locator']}")
        if errors:
            logger.error(f"      - {len(errors)} locators had validation errors")
            for loc in errors[:3]:  # Show first 3
                logger.error(
                    f"         • {loc['type']}: {loc.get('validation_error', 'Unknown error')}"
                )

        logger.error(f"   Total strategies attempted: {len(validated_locators)}")
        logger.error(f"{'=' * 80}")
        logger.error("")

    # Step 6: Build result with complete validation data
    validation_summary = {
        "total_generated": len(validated_locators),
        "valid": sum(1 for loc in validated_locators if loc.get("valid")),
        "unique": sum(1 for loc in validated_locators if loc.get("unique")),
        "validated": sum(1 for loc in validated_locators if loc.get("validated")),
        "not_found": sum(
            1 for loc in validated_locators if loc.get("validated") and loc.get("count", 0) == 0
        ),
        "not_unique": sum(
            1 for loc in validated_locators if loc.get("validated") and loc.get("count", 0) > 1
        ),
        "errors": sum(1 for loc in validated_locators if not loc.get("validated")),
        "best_type": best_locator_obj["type"] if best_locator_obj else None,
        "best_strategy": best_locator_obj["strategy"] if best_locator_obj else None,
        "semantic_match": semantic_match,
        "validation_method": "playwright",
    }

    result = {
        "element_id": element_id,
        "description": element_description,
        "found": best_locator is not None,
        "best_locator": best_locator,
        "stability": (best_locator_obj.get("stability", STABLE) if best_locator_obj else None),
        "all_locators": validated_locators,
        "element_info": {
            "id": element_data["id"],
            "tagName": element_data["tagName"],
            "text": element_data["textContent"],
            "className": element_data["className"],
            # .get: some element_data producers (JS extraction paths) predate
            # the Task G aria pipe and don't carry the key.
            "ariaInvalid": element_data.get("ariaInvalid", ""),
            "parentClassName": element_data.get("parentClassName", ""),
            "name": element_data["name"],
            "testId": element_data["dataTestId"],
            "actual_text": actual_text,  # Add actual text for debugging
        },
        "coordinates": element_data["coordinates"],
        "validation_summary": validation_summary,
        "semantic_match": semantic_match,  # NEW: Flag indicating if actual text matches expected
    }

    if best_locator is None and not unique_locators and many_error:
        result["error"] = many_error

    # If semantic mismatch, add warning
    if expected_text and not semantic_match:
        result["semantic_warning"] = (
            f"Expected '{expected_text}' but element contains '{actual_text}'"
        )

    # Add validation data to the result itself for easy access
    if best_locator_obj:
        result["validated"] = True
        result["count"] = best_locator_obj.get("count", 1)
        result["unique"] = True
        result["valid"] = True
        result["validation_method"] = "playwright"
        if best_locator_obj.get("stability", STABLE) != STABLE:
            logger.warning(
                f"   ⚠️ Emitting {best_locator_obj.get('stability')} locator "
                f"{best_locator} — no stable candidate validated"
            )
        # Approach metrics for pattern analysis (coordinate_fallback succeeded)
        result["approach_metrics"] = {
            **_approach_metrics_base,
            "locator_approach": "coordinate_fallback",
            "fallback_depth": 7,
            "success": True,
        }
    else:
        result["validated"] = True  # Validation was attempted
        result["count"] = 0  # No unique locator found
        result["unique"] = False
        result["valid"] = False
        result["validation_method"] = "playwright"
        # Approach metrics for pattern analysis (all approaches failed)
        result["approach_metrics"] = {
            **_approach_metrics_base,
            "locator_approach": "coordinate_fallback",
            "fallback_depth": 7,
            "success": False,
        }

    # Log validation summary
    logger.info("")
    logger.info(f"📊 VALIDATION SUMMARY for {element_id}")
    logger.info(f"   Total strategies attempted: {validation_summary['total_generated']}")
    logger.info(f"   Valid (count=1): {validation_summary['valid']}")
    logger.info(f"   Unique (count=1): {validation_summary['unique']}")
    logger.info(f"   Not found (count=0): {validation_summary['not_found']}")
    logger.info(f"   Not unique (count>1): {validation_summary['not_unique']}")
    logger.info(f"   Validation errors: {validation_summary['errors']}")
    logger.info(f"   Successfully validated: {validation_summary['validated']}")
    logger.info(f"   Semantic match: {semantic_match}")
    if expected_text and not semantic_match:
        logger.warning(
            f"   ⚠️ SEMANTIC MISMATCH: Expected '{expected_text}', got '{actual_text[:50]}...'"
        )
    if best_locator_obj:
        logger.info(f"   Best locator type: {validation_summary['best_type']}")
        logger.info(f"   Best strategy: {validation_summary['best_strategy']}")
    logger.info("")

    return result
