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

from browser_service.locators.action_fit import check_action_fit
from browser_service.locators.css_tokens import (
    css_attr,
    css_class,
    css_id,
    quote_value,
    robot_safe,
)
from browser_service.locators.frame_locator import add_frame, apply_frame_to_result
from browser_service.locators.hidden_value import HIDES_VALUE_JS
from browser_service.locators.read_target import _unique_same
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
MAX_TEXT_CONTENT_LENGTH = 100  # Maximum text content to extract from elements

# Locator priorities (lower = better)
PRIORITY_ID = 1  # Native ID attribute
PRIORITY_TEST_ID = 2  # data-testid, data-test, data-qa
PRIORITY_NAME = 3  # name attribute
PRIORITY_ARIA_LABEL = 4  # aria-label
PRIORITY_PLACEHOLDER = 5  # placeholder, title
PRIORITY_CSS_PARENT_ID = 8  # CSS with parent ID context
PRIORITY_CSS_CLASS = 10  # Simple CSS class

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


async def validate_semantic_match(
    expected_text: Optional[str],
    *,
    page,
    locator: str,
    accept_empty_interactive: bool = False,
) -> tuple[bool, str]:
    """
    Semantic validation that the matched element is the one the user meant.

    Count check then evaluate() on the located element. Returns (False, ...) immediately when
    count != 1; otherwise one evaluate() call (~2ms, probe 05 pattern). Works with both
    Playwright Page and FrameLocator callers. The haystack includes associated label text
    (``<label for=>``, wrapping ``<label>``, ``aria-labelledby``) so a correctly labeled form
    control passes without needing a placeholder (A2).

    Anonymous-element behaviour: when expected_text is absent, accept only if the
    haystack is also empty (truly anonymous element — nothing semantic to compare).
    When expected_text IS provided, a match is required regardless of element type;
    nameless icon buttons are accepted only when no expected_text is supplied by the
    caller, so the caller must omit expected_text for icon-only elements rather than
    relying on a blanket carve-out that would accept any interactive element for
    arbitrary text queries.

    ``accept_empty_interactive`` (opt-in, q05 guard i): when the located element's
    ENTIRE semantic surface is empty and its tag is interactive, accept on
    uniqueness. An element with no text surface cannot contradict any
    expected_text; the q05 veto (label-text expected_text vs an input whose
    label association is broken) killed a correct unique candidate. Only the
    agent-candidate check in actions.py passes True — the five other call
    sites keep the strict veto. Signal: empty-surface-interactive-accept.

    Returns (is_match, observed_text).
    """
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
                // a <select> shows the picked option and holds the others: each is a text of its own
                const options = el.localName === 'select' ? [...el.options].map(o => o.text) : null;
                return {
                    textContent: tc.slice(0, 500),
                    textContentLength: options ? 0 : tc.length,
                    options: options || [],
                    innerText: h || holds(el) ? '' : ((options ? options[el.selectedIndex] : el.innerText) || '').trim().slice(0, 500),
                    placeholder: el.getAttribute('placeholder') || '',
                    ariaLabel: el.getAttribute('aria-label') || '',
                    value: h ? '' : (el.value || ''),
                    isBox: ['checkbox', 'radio'].includes(el.type),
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
            *info.get("options", []),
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
            or ("" if info.get("isBox") else info.get("value"))  # a box shows no value ("on")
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

    # q05 guard (i), opt-in only (agent-candidate check). A unique element whose entire semantic
    # surface is empty cannot contradict expected_text — vetoing it killed
    # the correct input[name='email'] when the agent attached the LABEL's
    # text and the label association was broken (no placeholder/aria/value
    # either).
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

    # Container rejection: an element whose text surface far exceeds the search term
    # is almost certainly a layout container that incidentally contains the text.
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


from .classifier import classify_element_type
from .handlers import checkbox as _checkbox_handler
from .handlers import date_picker as _date_picker_handler
from .handlers import dropdown as _dropdown_handler
from .handlers import file_upload as _file_upload_handler
from .handlers.checkbox import (
    find_checkbox_or_radio_by_label as _find_checkbox_or_radio_by_label,
)
from .handlers.checkbox import (
    resolve_hidden_input_proxy as _resolve_hidden_input_proxy,
)
from .handlers.collection import _names_a_group, find_group, group_result, table_rows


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
    """The gate of the group search: does this request want the WHOLE collection, or one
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
    description fallback (_names_a_group — "data table", "table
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
    return bool(element_description) and _names_a_group(element_description)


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


async def _in_its_part(ctx, target, base: str, table: bool) -> Optional[str]:
    """``target``, one of several matches of ``base``, as the ONE match in the nearest part of the page that
    holds one: ``nav >> text="Solutions"``. None: only its position tells it apart. Never raises."""
    try:
        for by_id, name in await target.evaluate(_PARTS_AROUND_JS, table):
            stable = not by_id or score_stability("id", name) == STABLE
            part = (css_id(name) if by_id else name) if stable else ""
            for address in (f"{part} >> {base}", f"{part} >> {base} >> visible=true"):
                if part and robot_safe(address) and await _unique_same(ctx, address, target):
                    logger.info(f"   📌 IN ITS PART: '{address}' (signal: position-in-its-part)")
                    return address
    except Exception as e:
        logger.debug(f"   In-part address probe failed for {base!r}: {e}")
    return None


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


def _claims_a_box(element_description: Optional[str], vision_type_hint: Optional[str]) -> bool:
    """Does the step speak of a checkbox or a radio button? 'select the' is dropdown phrasing."""
    words = (element_description or "").lower()
    other = "button,link,heading,title,paragraph,span,div text,label text,banner,menu item"
    if any(word in words for word in other.split(",")):
        return False
    box = "checkbox,check box,radio,toggle,check the,tick,check mark,input element for"
    return any(word in words for word in box.split(",")) or (
        vision_type_hint or ""
    ).lower().strip() in ("checkbox", "radio")


async def _find_box_by_label(
    page,
    expected_text: str,
    element_description: str,
    x: float = None,
    y: float = None,
    vision_type_hint: Optional[str] = None,
    probe_page=None,
    iframe_context: Optional[str] = None,
) -> Optional[dict]:
    """
    The checkbox or radio button of a label. When the step gives real checkbox/radio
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
        Dict with 'locator' and 'element_type' if found, None otherwise.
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

    if _claims_a_box(element_description, vision_type_hint):
        hint_normalized = (vision_type_hint or "").lower().strip()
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
                logger.info(f"   ✅ Returning checkbox/radio locator: {checkbox_result['locator']}")
                return checkbox_result
            else:
                logger.info("   ⚠️ No checkbox/radio found by the label")
        else:
            logger.info(
                f"   ⏩ Checkbox/radio claimed but DOM probe found no "
                f"matching structure at ({x}, {y}) - skipping detour"
            )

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
    if placeholder := css_attr("placeholder", element_data.get("placeholder") or ""):
        locator_candidates.append(
            {
                "locator": placeholder,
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
    # Probe rejection → fall through to the generic path below.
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
    # _should_treat_as_collection): a named row anchor means ONE
    # row's control, never the whole collection. Description keywords like
    # "... in the customer data table" vote 'collection' here exactly the way
    # the keyword fallback there does, and the DOM probe "confirms"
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

    # bs #86: the agent flagged a group, so no single element may stand in for it. The caller looks for the group;
    # a specialised verdict (dropdown, checkbox, ...) keeps its route.
    if (
        is_collection is True
        and not row_anchor_text
        and type_info.primary_type in ("unknown", "collection")
    ):
        return None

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
            # through to the generic path. Telemetry: the conflict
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
        # Else: fall through to the generic path below.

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
        # Else: fall through to the generic path below.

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
        # Else: fall through to the generic path below.

    elif type_info.primary_type == "collection":
        group = await find_group(search_context, expected_text, element_data, element_description)
        if group:
            collection_result = group_result(group, element_id, element_description)
            _attach_classifier_metadata(
                collection_result, type_info, probe_result, vision_type_hint
            )
            return collection_result
        # Else: fall through to the generic path below.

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
        # Else: fall through to the generic path below.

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
        # d16 fell through to the group search and shipped the rows. q06's wrong False points at a whole <tr> whose text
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
            # Skip xpath - the pointed element's own address comes next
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
                        expected_text, page=search_context, locator=locator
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
                        # validation_method="form_control_structural". A field that shows
                        # OTHER words comes here on a typing or a select step only (the words
                        # may be the value) and when its xpath cannot be read (a shadow root):
                        # agent/actions.py `_other_words_shown` keeps every other step away.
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


def _address_result(
    address: dict, element_id: str, element_description: str, approach: str
) -> dict:
    """The result of an address from pointed_address.py: of the pointed element, or of the one that shows
    the words."""
    kind = {"pointed_element": "pointed-element", "text_first": "text-first"}[approach]
    data, locator, stability = address["data"], address["locator"], address["stability"]
    marks = {
        k: True
        for k in ("row_anchored", "row_anchor_ambiguous", "visibility_filtered")
        if address.get(k)
    }
    strategy = f"Address of the {'pointed element' if approach == 'pointed_element' else 'words'}"
    strategy += f" ({address['how']})"
    count = address.get("count", 1)
    one = count == 1 and not address.get("group")  # the only row of a table is a group too
    verified = address.get("verified", True)  # False: a bare point, neither words nor a number
    logger.info(f"   ✅ {kind.upper()}: {locator} — {strategy}, {stability}")
    return {
        "element_id": element_id,
        "description": element_description,
        "found": True,
        "best_locator": locator,
        "element_type": "collection"
        if not one
        else {"td": "table-cell", "th": "table-cell", "tr": "table-row"}.get(data["tagName"]),
        "stability": stability,
        **marks,
        "all_locators": [
            {
                "type": kind,
                "locator": locator,
                "priority": 1,
                "strategy": strategy,
                "count": count,
                "unique": one,
                "valid": True,
                "validated": True,
                "semantic_match": verified,
                "validation_method": "playwright",
                "stability": stability,
                **marks,
            },
            # a group that holds one element now: the addresses that name no item of it
            *(
                {
                    "type": "pointed-element",
                    "locator": other,
                    "priority": 2,
                    "strategy": "The kind of the pointed element",
                    "count": 1,
                    "unique": True,
                    "valid": True,
                    "validated": True,
                    "stability": tier,
                }
                for other, tier in address.get("kinds", ())
            ),
        ],
        "element_info": {
            "id": data["id"],
            "tagName": data["tagName"],
            "text": data["textContent"],
            "className": data["className"],
            "ariaInvalid": data["ariaInvalid"],
            "parentClassName": data["parentClassName"],
            "name": data["name"],
            "testId": data["dataTestId"],
            "source": approach,
        },
        "validation_summary": {
            "total_generated": 1,
            "valid": 1,
            "unique": 1,
            "validated": 1,
            "best_type": kind,
            "best_strategy": strategy,
            "validation_method": "playwright",
        },
        "validated": True,
        "count": count,
        "unique": one,
        "valid": True,
        "semantic_match": verified,
        "validation_method": "playwright",
    }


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
    vision_type_hint: Optional[str] = None,  # LLM's visual classification (1 of 2 sources of truth)
    vision_framework_hint: Optional[str] = None,  # LLM's framework guess
    row_anchor_text: Optional[str] = None,  # Row-identifying datum from the QA step (G1/Task B)
    action: Optional[str] = None,  # Step action (E2a); None = no fitness rule
    skip_element_data_step: bool = False,  # actions.py's second pass after a step0_volatile answer
    group_mark: Optional[bool] = None,  # NLRF's ``group`` for the step; None = an older NLRF
    performed: bool = False,  # a click / typing / select step; ``action`` is None in the last search
    step_action: Optional[str] = None,  # the step's action, also in the last search
    by_index: bool = False,  # element_data is the node the agent's number names
    locate_only: bool = False,  # a wait / hover / upload / count: it reads no value
    other_words: bool = False,  # the pointed field shows other words than the call's: it is not meant
    agent_point: Optional[tuple] = None,  # the agent's own point; (x, y) may be a box's centre
) -> dict:
    """
    Find a unique locator for an element using a semantic-first approach.

    0. ELEMENT DATA: the attributes and the path of the indexed element
    1. A GROUP: for a step that means several elements (handlers/collection.py)
    2. THE POINTED ELEMENT: an address made from the element itself (pointed_address.py)
    3. THE WORDS: a checkbox by its label, else the one visible element that shows expected_text

    SEMANTIC VALIDATION:
    - If expected_text is provided, we validate that the found element's actual text
      matches the expected text (case-insensitive, substring match)
    - This prevents "unique but wrong element" bugs where coordinates land on wrong element

    IFRAME SUPPORT:
    - If iframe_context is provided (e.g., 'iframe[id="main"]'), the element is inside an iframe
    - search_context will be frame_locator instead of page for correct DOM searches
    - Returned locator will be composite format: "iframe_context >>> locator"

    Args:
        page: Playwright page object
        x: X coordinate of element center (used as fallback)
        y: Y coordinate of element center (used as fallback)
        element_id: Element identifier (elem_1, elem_2, etc.)
        element_description: Human-readable description (primary source for semantic locators)
        expected_text: The actual visible text AI sees on the element (e.g., "Submit", "Nike Air Max 270").
                      Compared with the pointed element, and searched for.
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
    # an element INSIDE the iframe, we must reset element_data so the next steps
    # will search inside the iframe for the actual target element.
    _frame_container_dropped = False
    if element_data and iframe_context:
        element_tag = element_data.get("tagName", "").lower()
        if element_tag in ("iframe", "frame"):
            _frame_container_dropped = True
            logger.info(f"⚠️ element_data is the iframe container (tagName={element_tag})")
            logger.info(
                f"   Resetting element_data - will search inside {iframe_context} for actual element"
            )
            element_data = None  # the next steps find the element inside the iframe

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
            is_collection=is_collection,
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
    # A GROUP (handlers/collection.py): the one that shows the words, else the elements of the pointed one's kind
    # ========================================
    # a row text names ONE row and wins over the flag (_should_treat_as_collection)
    flagged = is_collection is True and not (row_anchor_text or "").strip()

    def _group(found: dict) -> dict:
        metrics = {"locator_approach": "collection", "fallback_depth": 3, "success": True}
        result = group_result(found, element_id, element_description)
        result["coordinates"] = {"x": x, "y": y}
        result["approach_metrics"] = {**_approach_metrics_base, **metrics}
        return apply_frame_to_result(result, iframe_context)

    # Skip mode: STEP 0 already proved ONE unique element, so a collection word must not skip the words.
    is_collection_request = not skip_element_data_step and _should_treat_as_collection(
        is_collection, element_description, row_anchor_text, group_mark
    )
    if is_collection_request:
        data = element_data if flagged else None  # without the flag STEP 0 has tried its class
        group = await find_group(search_context, expected_text, data, element_description, flagged)
        if group:
            return _group(group)

    # ========================================
    # THE POINTED ELEMENT: its own address, for a group its rows (locators/pointed_address.py)
    # ========================================
    from .pointed_address import pointed_address, worded_address
    from .pointed_identity import pointed_target

    why = "the element you pointed at does not show it"

    def _shipped(address: dict, approach: str, depth: int) -> dict:
        metrics = {**_approach_metrics_base, "locator_approach": approach, "fallback_depth": depth}
        found = _address_result(address, element_id, element_description, approach)
        found |= {"coordinates": {"x": x, "y": y}, "approach_metrics": {**metrics, "success": True}}
        return apply_frame_to_result(found, iframe_context)

    async def _pointed() -> Optional[dict]:
        nonlocal why
        if other_words:
            return None
        address, why = await pointed_address(
            page,
            search_context,
            iframe_context,
            step=step_action,
            fit_action=action,
            locate_only=locate_only,
            words=expected_text,
            element_data=element_data,
            by_index=by_index,
            point=(x, y),
            row=row_anchor_text,
            description=element_description,
            group=flagged,
            agent_point=agent_point,
        )
        if address is None:
            logger.info(f"   ⚠️ POINTED ELEMENT: {why}")
            return None
        return _shipped(address, "pointed_element", 7)

    # A select step has its own ways, a checkbox is looked for by its label first, and a group asks the rows
    # of its table before one element may answer.
    one_element = (
        not is_collection_request
        and group_mark is not True
        and step_action != "select"
        and not _claims_a_box(element_description, vision_type_hint)
    )
    early = one_element or (flagged and not (expected_text or "").strip())
    result = await _pointed() if early else None
    if result and (one_element or not result["unique"]):
        return result

    # ========================================
    # THE WORDS: a checkbox by its label, else the one visible element that shows them (worded_address)
    # ========================================
    # NEVER on a collection request: a text-first locator matches ONE element
    # by its own text, so it cannot represent a collection — it pins a single
    # item. Bench q10 ("get the titles of all books ... verify there are 20")
    # came back as [title="A Light in the Attic"], 1 match, asserted against
    # 20. Across the captured corpus text_first answers a collection request
    # 10 times at a 40% pass rate, against 94% (element_data) and 93%
    # (accessibility). The table rows and the pointed element still run below.
    if expected_text and expected_text.strip() and not is_collection_request:
        logger.info(f"🔍 THE WORDS: looking for the one element that shows: '{expected_text}'")

        text_result = await _find_box_by_label(
            search_context,
            expected_text,
            element_description,
            x,
            y,
            vision_type_hint=vision_type_hint,
            probe_page=page,  # Page-level for the DOM probe (search_context may be a frame_locator)
            iframe_context=iframe_context,
        )
        if text_result:
            text_locator = text_result.get("locator")
            element_type = text_result.get("element_type")  # 'checkbox', 'radio'

            # Add iframe prefix if needed
            if iframe_context:
                text_locator = add_frame(text_locator, iframe_context)

            logger.info(
                f"✅ TEXT-FIRST locator found: {text_locator} (element_type={element_type})"
            )
            strategy_name = f"Checkbox/Radio INPUT locator (type={element_type})"
            locator_type = f"{element_type}-input"
            text_first_stability = classify_locator(text_locator)

            # Carry the hidden-input redirect contract (G3) into element_info
            # so the Assembler can click the proxy but read state from the
            # real input.
            _text_element_info = {"expected_text": expected_text, "element_type": element_type}
            for _g3_key in ("hidden_input", "input_locator", "proxy_kind"):
                if _g3_key in text_result:
                    _text_element_info[_g3_key] = text_result[_g3_key]
            return {
                "element_id": element_id,
                "description": element_description,
                "found": True,
                "best_locator": text_locator,
                "stability": text_first_stability,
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
        address = None
        if (
            performed or locate_only or not other_words
        ):  # a read of a field that shows other words: ask
            address = await worded_address(
                page,
                search_context,
                iframe_context,
                step=step_action,
                fit_action=action,
                locate_only=locate_only,
                words=expected_text,
                row=row_anchor_text,
                description=element_description,
            )
        if address:
            return _shipped(address, "text_first", 4)
        logger.info("⚠️ THE WORDS: no single visible element shows them")
    elif is_collection_request:
        logger.info(
            "   ⏭️ Collection request - skipping TEXT-FIRST (a single-element "
            "locator cannot represent a collection)"
        )
    else:
        logger.info("⚠️ No expected_text provided - skipping TEXT-FIRST approach")

    # A click is a click on one element: all rows are no answer to it.
    if (
        (flagged or group_mark is not False)
        and not performed
        and not (row_anchor_text or "").strip()
    ):
        target = await pointed_target(page, iframe_context, element_data, by_index, (x, y))
        if target and (rows := await table_rows(search_context, target, element_description)):
            return _group(rows)

    if not early:
        result = await _pointed()
    if result:
        return result

    # ========================================
    # NOT FOUND: say why
    # ========================================
    error, extra = await _nothing_found(
        page, search_context, iframe_context, (x, y), expected_text, why, performed
    )
    logger.error(f"❌ NO LOCATOR for {element_id}: {error}")
    return {
        "element_id": element_id,
        "description": element_description,
        "found": False,
        "best_locator": None,
        "error": error,
        **extra,
        "coordinates": {"x": x, "y": y},
        "validated": True,  # it was tried
        "count": 0,
        "unique": False,
        "valid": False,
        "validation_method": "playwright",
        "approach_metrics": {
            **_approach_metrics_base,
            "locator_approach": "pointed_element",
            "fallback_depth": 7,
            "success": False,
        },
    }


async def _nothing_found(
    page, search_context, frame, point, expected_text, why: str, performed: bool
) -> tuple[str, dict]:
    """What the agent reads when no way found the element, and the fields that go with it."""
    from .pointed_identity import hit_at

    tag, entered = None, True
    try:
        hit = await hit_at(page, frame, point)
        tag = await hit.evaluate("el => el.localName") if hit else None
    except Exception:
        entered = False
    if frame and (not entered or tag in ("iframe", "frame")):
        # bs #54 item 3: no locator string reaches into a frame inside the frame. No landed_on: that
        # key means a unit error.
        what = (
            "a frame inside a frame is not supported"
            if entered
            else "the frame could not be entered"
        )
        return f"The point {point} is on a frame element: {what}", {}
    text = (expected_text or "").strip()
    if tag in ("body", "html"):
        if text and not performed:  # a blind wait: the words stand several times, and that helps
            shown = await search_context.get_by_text(text, exact=True).filter(visible=True).count()
            if shown > 1:
                return many_matches_error(shown, performed), {}
        # bs #91: registration names the point's unit on this failure
        return f"The coordinates {point} landed on {tag.upper()} (empty space)", {"landed_on": tag}
    if tag is None:
        return f"No element at coordinates {point}", {}
    if text and not why.startswith("Action misfit"):
        shown = await search_context.get_by_text(text, exact=True).filter(visible=True).count()
        if shown > 1:
            return many_matches_error(shown, performed), {}
        return f"Semantic mismatch: Expected '{text}', but {why}", {"semantic_match": False}
    return why, {}
