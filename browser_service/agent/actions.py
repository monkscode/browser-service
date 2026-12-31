"""
Custom action implementations for browser-use agent.

This module provides custom actions that the browser-use agent can call during workflow execution.
Custom actions allow the agent to invoke deterministic Python code for locator finding and validation,
bypassing the need for LLM calls for these operations.

Key Functions:
- find_unique_locator_action: Find and validate unique locator for element at coordinates

The custom action uses Playwright's built-in validation methods to ensure locators are unique
and valid before returning them to the agent.

Usage:
    from browser_service.agent.actions import find_unique_locator_action

    # Called by agent during workflow execution
    result = await find_unique_locator_action(
        x=450.5,
        y=320.8,
        element_id="elem_1",
        element_description="Search input box",
        expected_text="Search",
        candidate_locator="id=search-input",
        page=playwright_page
    )
"""

import asyncio
import functools
import inspect
import logging
import re
import time
from typing import Any, Dict, Optional, Tuple

from browser_service.agent.read_step_identity import read_identity_facts, read_step_verdict
from browser_service.locators.action_fit import (
    IDENTITY_ACTIONS,
    PERFORMED_ACTIONS,
    READ_ACTIONS,
    check_action_fit,
)
from browser_service.locators.classifier import ElementTypeInfo, classify_element_type
from browser_service.locators.click_target import ELEMENT_DATA_JS, find_inner_control
from browser_service.locators.css_tokens import quote_value, robot_safe
from browser_service.locators.frame_locator import (
    add_frame,
    ensure_frame_on_result,
    frame_root,
    strip_frame,
)
from browser_service.locators.group_scope import scoped_group, with_scope
from browser_service.locators.handlers import file_upload
from browser_service.locators.hidden_value import HIDES_TEXT_JS, HIDES_VALUE_JS
from browser_service.locators.list_read import whole_read
from browser_service.locators.pointed_identity import (
    empty_named_target,
    empty_point_address,
    point_only,
    pointed_target,
    pointed_target_or_raise,
    pointer_lands_on,
    proven,
    sole_content,
    text_belongs,
)
from browser_service.locators.read_target import (
    apply_read_target_policy,
    carries_value,
    displayed_literals,
    names_text,
    normalize_text,
)
from browser_service.locators.smart_locator import (
    NO_EVIDENCE_ERROR,
    _derive_row_anchor_text_from_description,
    carries_row_anchor,
    many_matches_error,
    unanchored_row_datum,
    validate_semantic_match,
)
from browser_service.locators.stability import (
    PLACE_WORDS,
    POSITIONAL,
    STABLE,
    VOLATILE,
    classify_locator,
    is_dynamic_text,
    is_positional_locator,
    stability_rank,
)
from browser_service.locators.step_target import (
    BOX_ACTIONS,
    box_state,
    file_input_of,
    hidden_input_of,
    names_a_box,
    row_holds_box,
)
from browser_service.locators.validation import convert_to_playwright_locator

# Get logger
logger = logging.getLogger(__name__)

# bs #60: the reason a found locator is withheld (a backslash, a split, a ${ … in it).
ROBOT_UNSAFE_ERROR = (
    "The only locator found holds characters the generated Robot Framework test would change "
    "(a backslash, a run of spaces, a line break or a ${...}); it was not used."
)

# bs #86: the reason a one-element locator is refused for an explicit is_collection=True call.
COLLECTION_NOT_FOUND_ERROR = (
    "is_collection was true but no locator matching the group was found; "
    "a one-element locator was refused"
)
# The same for an empty flag on a step NLRF marks as a group: the agent did not say true.
MARKED_GROUP_NOT_FOUND_ERROR = (
    "the step names a group but no locator matching the group was found; a one-element locator "
    "was refused. Send is_collection=false if the step means this one element"
)

# bs #64: the reason a found locator is withheld (it counts none where the test applies it; for
# several see many_matches_error).
RETURNED_COUNT_ERROR = (
    "The only locator found matches no element where the generated Robot Framework test would use "
    "it; it was not used."
)


# One evaluate() on the element the candidate ACTUALLY resolves to. Keys are
# named to match element_data so the same describe/classify helpers consume
# either shape unchanged.
#
# id/tagName/className are typeof-guarded, not read bare. HTMLFormElement has
# [OverrideBuiltins], so a named control shadows the same-named property:
# <form><input name="id"> makes el.id return the INPUT NODE, which serialises
# as the string 'ref: <Node>' and would read as a PROVABLE mismatch — a
# spurious reject on a shape (<input name="id">) that is ordinary in CRUD
# forms. Falling back to '' makes it UNKNOWN instead, which _identity_mismatch
# already treats as "no evidence". className carried this guard from the start
# (SVG className is an SVGAnimatedString); id and tagName need it too.
#
# tagName is lowercased to match every other element_info producer — the full
# path's extraction JS lowercases explicitly and browser-use's element_data is
# lowercase. nlrf falls back to element_info['tagName'] for element_type, so an
# UPPERCASE value here would change assembler prompt text on this path alone.
# textContent is '' for a hidden-value field (password / secret-marked): React leaves a textarea's
# typed text as its child text (D12). Also for a box around such a field.
_RESOLVED_ELEMENT_JS = (
    """el => ({
    id: typeof el.id === 'string' ? el.id : '',
    tagName: typeof el.tagName === 'string' ? el.tagName.toLowerCase() : '',
    textContent: """
    + HIDES_TEXT_JS
    + """(el) ? '' : (el.textContent || '').trim().slice(0, 500),
    className: typeof el.className === 'string' ? el.className : '',
    ariaInvalid: el.getAttribute('aria-invalid') || '',
    parentClassName: (el.parentElement && typeof el.parentElement.className === 'string')
        ? el.parentElement.className : '',
    name: el.getAttribute('name') || '',
    dataTestId: el.getAttribute('data-testid') || '',
    role: el.getAttribute('role') || '',
    type: el.getAttribute('type') || ''
})"""
)


# The read runs immediately after count()==1, so the element exists and the
# evaluate is ~2ms. This bound only engages when the node vanishes in between
# — a race in which Playwright's default would WAIT 30 seconds, six times the
# entire cascade budget (custom_action_timeout, 5s), on a code path that sits
# OUTSIDE the asyncio.wait_for guarding STEP 2 and is therefore unbounded
# otherwise. Timing out is safe by construction: it yields None, which is
# "unknown", which leaves the pre-existing accept untouched.
_RESOLVED_READ_TIMEOUT_MS = 2000


async def _read_resolved_element(
    search_root,
    locator: str,
    timeout_ms: int = _RESOLVED_READ_TIMEOUT_MS,
    first_only: bool = False,
) -> Optional[Dict[str, Any]]:
    """Read the element ``locator`` resolves to — what we are about to accept.

    Returns None when the element cannot be read (detached node, exotic
    selector engine, or the bounded wait expiring). Callers must treat None as
    "unknown", never as "mismatch": this read exists to make the accept honest,
    and must never turn a working accept into a found=false.

    ``first_only`` scopes the read to the first match. A many-match locator is
    a Playwright strict-mode violation for ``Locator.evaluate``, so the
    collection accept — which is asking about a locator that SHOULD match many
    — would otherwise get None back and read it as "unknown", i.e. accept
    unchecked. That would silently disarm the q08 identity guard.
    """
    try:
        target = search_root.locator(locator)
        if first_only:
            target = target.nth(0)
        resolved = await target.evaluate(_RESOLVED_ELEMENT_JS, timeout=timeout_ms)
    except Exception as e:
        logger.warning(f"   ⚠️ Could not read resolved element for '{locator}': {e}")
        return None
    # Anything but a dict is unusable evidence — treat it as unknown rather
    # than letting it reach the describe/classify helpers, where an unexpected
    # shape would raise inside the accept and drop a valid candidate.
    return resolved if isinstance(resolved, dict) else None


# Same bound, same reasoning as _RESOLVED_READ_TIMEOUT_MS: the read below runs
# right after count()==1, so it is ~2ms unless the node vanishes in between.
# Expiring is "unknown", which keeps today's reject.
_CARRIES_ANCHOR_JS = """(el, anchor) => {
    const norm = (s) => String(s).replace(/\\s+/g, ' ').trim().toLowerCase();
    const wanted = norm(anchor);
    if (!wanted) return null;
    const data = [el.textContent];
    for (const name of ['title', 'aria-label', 'placeholder', 'alt']) {
        data.push(el.getAttribute(name));
    }
    if (typeof el.value === 'string') data.push(el.value);
    return data.some((d) => d !== null && d !== undefined && norm(d).includes(wanted));
}"""


async def _resolved_element_carries_anchor(
    search_root,
    locator: str,
    row_anchor_text: Optional[str],
    timeout_ms: int = _RESOLVED_READ_TIMEOUT_MS,
) -> Optional[bool]:
    """Does the ONE element ``locator`` resolves to carry the row anchor itself?

    True: the anchor datum is in the element's whole ``textContent``, or its
    ``title`` / ``aria-label`` / ``placeholder`` / ``alt`` attribute, or its ``value``
    when that is a string. Compared as a whitespace-normalised, lower-cased
    substring, both sides normalised the same way inside the page. No text is
    cut, so a long row whose anchor lies far in still reads True.

    False: it provably does not. None: unknown — an empty anchor, an evaluate
    that raised (several matches, no match, timeout, detached node), or any
    answer that is not a real ``true`` / ``false``. Never raises; callers
    treat None as "keep today's behaviour".
    """
    if not str(row_anchor_text or "").strip():
        return None
    try:
        carries = await search_root.locator(locator).evaluate(
            _CARRIES_ANCHOR_JS, row_anchor_text, timeout=timeout_ms
        )
    except Exception as e:
        logger.debug(f"   Could not read whether '{locator}' carries the row anchor: {e}")
        return None
    return carries if isinstance(carries, bool) else None


async def _stamp_resolved_tag(
    result: Dict[str, Any],
    search_root,
    element_data: Optional[Dict[str, Any]],
    iframe_context: Optional[str],
) -> None:
    """D v1: report the tag of the node the RETURNED locator resolves to.

    element_tag used to mean the INDEXED node's tag on cascade results and the
    resolved node's tag on candidate accepts, so a pass on the wrong element
    (u07) looked like an honest one. On a found result it now carries the
    resolved tag — the first match for a many-match locator, "" when the node
    cannot be read — with element_tag_source saying which, and indexed_tag
    keeping the old value. Not-found results keep the indexed tag, labelled.

    approach_metrics only: best_locator, semantic_match (registration.py reads
    it) and element_info (nlrf reads its tagName) are never touched. Never
    raises — _read_resolved_element turns every failure into None.
    """
    metrics = result.get("approach_metrics")
    if not isinstance(metrics, dict):
        return
    metrics["indexed_tag"] = ((element_data or {}).get("tagName") or "").lower()
    if not result.get("found"):
        metrics["element_tag_source"] = "indexed"
        return
    locator = strip_frame(result.get("best_locator") or "", iframe_context)
    resolved = (
        await _read_resolved_element(search_root, locator, first_only=True) if locator else None
    )
    tag = ((resolved or {}).get("tagName") or "").lower()
    metrics["element_tag"] = tag
    metrics["element_tag_source"] = "resolved" if tag else "unknown"


def _identity_mismatch(
    element_data: Optional[Dict[str, Any]],
    resolved: Optional[Dict[str, Any]],
    *,
    compare_id: bool = True,
) -> str:
    """Reason string when ``resolved`` is PROVABLY not the indexed element.

    q08: element_data was <select id="dropdown"> while the agent's candidate
    `select#dropdown option[selected='selected']` resolved to an <option>.
    The semantic check could not catch it — Chromium moves the `selected`
    content attribute onto the chosen option, so the resolved element really
    did read "Option 2". Only identity separates the two.

    Deliberately conservative — two provable signals, nothing inferred. An
    absent element_data, an unreadable element, or an empty id on either side
    yields "" (accept unchanged); an empty id is not evidence of a different
    element, only of a missing attribute.

    ``compare_id=False`` for the COLLECTION accept, where the id signal is not
    merely weaker but unsound. That caller reads ``.nth(0)`` while the agent
    indexes whichever member it clicked, and the members of a keyed list carry
    distinct ids by construction — so a server-rendered table keyed by database
    id mismatches on every row but the first. The reject then falls through to
    the cascade, which returns the ANCESTOR and reinstates the unvalidated
    child selector that accept exists to eliminate. Tag stays compared on both
    paths: that is the half with evidence behind it (the bench rejected
    `article.product_pod` as "indexed <a> but resolves to <article>").
    """
    if not element_data or not resolved:
        return ""

    indexed_tag = (element_data.get("tagName") or "").lower()
    resolved_tag = (resolved.get("tagName") or "").lower()
    if indexed_tag and resolved_tag and indexed_tag != resolved_tag:
        return f"indexed <{indexed_tag}> but candidate resolves to <{resolved_tag}>"

    if compare_id:
        indexed_id = (element_data.get("id") or "").strip()
        resolved_id = (resolved.get("id") or "").strip()
        if indexed_id and resolved_id and indexed_id != resolved_id:
            return f"indexed id '{indexed_id}' but candidate resolves to id '{resolved_id}'"

    return ""


# The two places an id can appear in a locator other than the `#` shorthand.
# Kept as separate patterns rather than one alternation: the engine form is
# anchorable and the attribute form is not, and mixing the two under a single
# `|` makes the reach of `^` ambiguous to a reader (and trips Sonar S5850).
#
# Matched structurally rather than by substring because `id=` is a SUFFIX of
# other attribute names. `[aria-invalid="true"]` ends "...inval|id=|", and the
# substring form scored it as an id — on an attribute this service emits
# deliberately (_extract_dom_node_attributes carries ariaInvalid for nlrf's
# state-verification assembler). Structure also retires the old data-* exclusion
# list, two thirds of which was dead: `data-test=` and `data-qa=` do not contain
# "id=" at all and could never have fired. Only `data-testid=` ever did, and
# `\[@?id` cannot match it.

# An attribute selector whose attribute NAME is id: [id= [id^= and xpath's [@id=
_ID_ATTRIBUTE_RE = re.compile(r"\[@?id[\^$*~|]?=")

# Browser Library's `id=` selector engine, at the head of a chain segment.
_ID_ENGINE_RE = re.compile(r"(?:^|>>\s*|\s)id=")


def _locator_has_id(locator: str) -> bool:
    """The ``approach_metrics.has_id`` signal for a candidate-path accept.

    Both accept branches report the same locator shapes, so both must answer
    this the same way; two definitions inside one file make the field mean two
    things depending only on which branch accepted. TestHasIdIsOnePredicate
    pins that agreement.

    Reads the LOCATOR, not element_data: on this path the question is whether
    the address we are about to ship is id-anchored.

    NOTE — nothing reads this field. The reader this once cited, nlrf's
    tools/analyze_locator_patterns.py, was deleted: its input (a JSONL metrics
    file) had been retired by the Postgres migration years of runs ago, and its
    depth→strategy map had drifted far enough to invert a bucket. smart_locator
    writes the same KEY from the DOM element instead (see the note at
    _approach_metrics_base), so a future reader must split on locator_approach.
    The field is kept because 1,840 captured runs carry it.

    Checked against the 235 distinct locators in nlrf's captured bench corpus.
    One shape changes verdict versus the substring form: `css=id=searchBox`, the
    malformed double prefix fixed in nlrf 8f543d2, now scores False. It is not
    a locator the pipeline emits any more, so it is left unhandled rather than
    given a branch of its own.
    """
    low = (locator or "").lower().lstrip()
    return (
        low.startswith("#")
        or _ID_ATTRIBUTE_RE.search(low) is not None
        or _ID_ENGINE_RE.search(low) is not None
    )


def _candidate_element_info(
    element_data: Optional[Dict[str, Any]], source: str = "candidate_element_data"
) -> Dict[str, Any]:
    """element_info for a candidate-path accept (E1).

    The fast path used to return element_info={} — element_classes /
    aria_invalid / parent_classes and the tagName routing fallback all
    vanished downstream whenever the agent's proposed locator validated.
    Tolerant .get: element_data producers vary in which keys they carry.

    Fed the RESOLVED element where one could be read, so the payload
    describes the element actually being returned rather than the element
    the agent indexed (q08: those were a <select> and an <option>).
    """
    if not element_data:
        return {}
    return {
        "id": element_data.get("id", ""),
        "tagName": element_data.get("tagName", ""),
        "text": element_data.get("textContent", "") or element_data.get("text", ""),
        "className": element_data.get("className", ""),
        "ariaInvalid": element_data.get("ariaInvalid", ""),
        "parentClassName": element_data.get("parentClassName", ""),
        "name": element_data.get("name", ""),
        "testId": element_data.get("dataTestId", ""),
        "source": source,
    }


async def _refresh_read_address_info(result: Dict[str, Any], search_root) -> None:
    """#31: a read-address swap can return a different node than the locator it
    replaced (the text found one element, the agent pointed at another), so
    element_info must describe the node now returned. Unknown → keep the old."""
    if not result.get("read_address_source"):
        return
    resolved = await _read_resolved_element(
        search_root, strip_frame(result.get("best_locator") or "", result.get("iframe_context"))
    )
    if resolved:
        result["element_info"] = _candidate_element_info(resolved, "read_address_resolved_element")


def _candidate_tier0_stamp(
    element_data: Optional[Dict[str, Any]], element_description: str
) -> Dict[str, Any]:
    """Classifier stamp for a candidate-path accept — Tier-0 DOM evidence only.

    The full path corroborates classifier verdicts with a DOM probe before
    any handler commits; the candidate path has no such probe (it reads the
    resolved element once, but never probes), so the
    stamp is gated to Tier-0 verdicts carrying attribute evidence beyond the
    bare tag name (type= / className: / role= signals). Bare-tagName verdicts
    (select/tr/li) stay unstamped — nlrf's tagName fallback already routes
    those, and stamping tr/li would put 'table-row'/'list-item' into
    dropdown_framework and fire the DROPDOWN block on collection steps.
    Vision hints never feed this stamp (they are only corroborated on the
    probe path).

    select_id: only when the element is itself a <select> with an id — no
    derivation from input ids, no probe.
    """
    if not element_data:
        return {}

    stamp: Dict[str, Any] = {}
    if (element_data.get("tagName") or "").lower() == "select" and element_data.get("id"):
        stamp["select_id"] = element_data["id"]

    type_info = classify_element_type(element_data, element_description)
    if "tier:0" not in type_info.signals:
        return stamp
    if not any(s.startswith(("type=", "className:", "role=")) for s in type_info.signals):
        return stamp
    # role=combobox/listbox is on the approved skip list: a
    # dropdown/combobox-input stamp matches no composer TYPE rule, while
    # the tagName fallback (div/input/span/button) routes TYPE 2/3.
    if type_info.primary_type == "dropdown" and type_info.framework == "combobox-input":
        return stamp

    stamp["element_type"] = type_info.primary_type
    stamp["classifier_confidence"] = type_info.confidence
    stamp["classifier_signals"] = list(type_info.signals)
    if type_info.primary_type == "dropdown":
        stamp["dropdown_framework"] = type_info.framework or ""
    elif type_info.primary_type == "date-picker":
        stamp["datepicker_framework"] = type_info.framework or ""
        # Explicit empty: 'flatpickr' in dropdown_framework would misroute
        # the Assembler's dropdown table (Task D guard — mirrors the
        # date_picker handler).
        stamp["dropdown_framework"] = ""
    return stamp


async def _indexed_element_misfit(
    search_root,
    element_data: Optional[Dict[str, Any]],
    action: Optional[str],
    expected_text: Optional[str],
) -> str:
    """Live fitness of the element the agent INDEXED, read through its
    browser-use xpath (E2a, todomvc u10).

    "" when it fits, has no xpath or cannot be read — only a provable misfit
    may overrule the identity guard. Read live, not from element_data:
    element_data["value"] is the HTML attribute, which stays "" after
    typing, so a filled input would read as empty.
    """
    xpath = (element_data or {}).get("xpath") or ""
    if not xpath:
        return ""
    return await check_action_fit(search_root, f"xpath={xpath}", action, expected_text)


async def _same_element(
    search_root,
    result,
    candidate,
    action,
    iframe_context=None,
    kept_signal: Optional[str] = "demotion-kept-candidate",
) -> bool:
    """A stability demotion may change the locator, never the element: the replacement must resolve to the
    candidate's node (for a click, a node inside it). Unreadable = not the same (the candidate stands).
    Both locators are read through ``search_root``, so a frame hop is stripped first. A "no" is logged
    under ``kept_signal``; None = not logged (the caller names its own signal)."""
    if search_root is None:
        return True
    try:
        cand = await search_root.locator(
            strip_frame(candidate["best_locator"], iframe_context)
        ).element_handle(timeout=1000)
        same = bool(
            await search_root.locator(strip_frame(result["best_locator"], iframe_context)).evaluate(
                "(e, [c, inside]) => e === c || (inside && c.contains(e))",
                [cand, action == "click"],
                timeout=1000,
            )
        )
        why = "the replacement is a different element"
    except Exception as e:
        same, why = False, f"the candidate or replacement could not be read ({type(e).__name__})"
    if not same and kept_signal:
        logger.info(
            f"   ↪ DEMOTION KEPT CANDIDATE: '{candidate.get('best_locator')}' stays over "
            f"'{result.get('best_locator')}' — {why} (signal: {kept_signal})"
        )
    return same


def _named_by_label(words: Optional[str], text: Optional[str]) -> bool:
    """The step's own ``words`` name the element by ``text``, a plain label, and by no place: "Laptops link in the
    menu", not "the first article", "Edit in row 3" or a headline that only the page shows."""
    label = normalize_text(text)
    if not label or is_dynamic_text(text or "") or not names_text(words, text):
        return False
    rest = re.sub(rf"(?<!\w){re.escape(label)}(?!\w)", " ", normalize_text(words))
    return not re.search(PLACE_WORDS + r"\b|\d", rest)


def _named_by_number(words: Optional[str], text: Optional[str]) -> bool:
    """The step's own ``words`` name the element by the number it shows, a day or a page ("day 20", "the 20th of
    December 2026"), and by no other number than a year, and no place ("the first 20", "20 in row 4", "the 20th link")."""
    number = (text or "").strip()
    if not number.isdecimal():
        return False
    of_a_day = re.search(r"\b(?:day|date|calendar|month)|20\d\d", normalize_text(words))
    ordinal = "(?:st|nd|rd|th)?" if of_a_day else ""
    named = rf"(?<![\w.,:/-]){number}{ordinal}(?![\w:/-]|[.,]\d)"
    rest, count = re.subn(named, " ", normalize_text(words))
    return count > 0 and not re.search(PLACE_WORDS + r"\b|(?<!\d)\d{1,3}(?!\d)", rest)


async def _by_its_words(step0, text: str, search_root, iframe_context) -> Optional[Dict[str, Any]]:
    """The answer ``step0`` with its element addressed by the words the step names it by, alone or with its
    tag (``a:has-text("Blue Top")``: the text alone is only a part of the card), or None."""
    try:
        element = search_root.locator(strip_frame(step0["best_locator"], iframe_context))
        tag = await element.evaluate("e => e.localName", timeout=1000)
        quoted = quote_value(text, collapse=True)
        exact, words = f"text={quoted}", f"{tag}:has-text({quoted})"
        in_place = is_positional_locator(iframe_context or "")
        for address in (exact, f"{exact} >> visible=true", words, f"{words} >> visible=true"):
            named = {
                **step0,
                "best_locator": add_frame(address, iframe_context),
                "stability": POSITIONAL if in_place else STABLE,
            }
            # _same_element reads one match only: several raise, and are not the same
            if (
                quoted
                and robot_safe(address)
                and await search_root.locator(address).count() == 1  # none: no wait of a second
                and await _same_element(search_root, named, step0, "", iframe_context, None)
            ):
                entry = {**(step0.get("all_locators") or [{}])[0], "type": "text-first"}
                entry.update(locator=named["best_locator"], stability=named["stability"])
                # its own check, not the one of the entry it was copied from
                entry.update(count=1, unique=True, valid=True, validated=True)
                return {**named, "all_locators": [entry]}
    except Exception as e:
        logger.info(f"   The element could not be named by its words: {type(e).__name__}")
    return None


async def _named_not_placed(
    result, words, text, action, search_root, iframe_context, row_anchor_text
) -> Dict[str, Any]:
    """The answer of a performed step, not by a place (``//tr[4]/td[1]/a``: the 20th of this month, another day in the
    next) but by its text, when the step names the element by that text and the page shows it once, in that element.

    An id or a class before the place names the calendar, not the day: still a place. An address that shows a text, or
    holds one item's own id or link (``#order-72 td:nth-child(3) a``), names more than a place and stays.
    shortcut: any id with a digit counts as one item's (``#table1 tr:nth-child(4) a``), upgrade if a real page shows it."""
    address = strip_frame(result.get("best_locator") or "", iframe_context)
    if (
        not result.get("found")
        or action not in IDENTITY_ACTIONS
        or action in ("input", "type")  # typing changes the text that such a field shows
        or result.get("element_type") == "collection"
        or result.get("row_anchored")
        or row_anchor_text
        or not is_positional_locator(address)
        or displayed_literals(address)
        or _ONE_ITEM_RE.search(address)
        or not (_named_by_label(words, text) or _named_by_number(words, text))
    ):
        return result
    try:
        shown = f"text={quote_value(text, collapse=True)} >> visible=true"
        alone = await search_root.locator(shown).count() == 1
    except Exception:  # a text that cannot be quoted, or a page that is gone: the place stands
        alone = False
    named = await _by_its_words(result, text, search_root, iframe_context) if alone else None
    if not named:
        return result
    logger.info(
        f"   ↪ NAMED, NOT PLACED: '{named['best_locator']}' (same element) replaces the place "
        f"'{result['best_locator']}' (signal: place-named-by-text)"
    )
    # the place too: click_address needs it when the click shows the text a second time
    return {**named, "all_locators": [*named["all_locators"], *(result.get("all_locators") or [])]}


async def _second_pass_flaw(new, step0, action, search_root, iframe_context) -> str:
    """Why the second pass's answer cannot replace STEP 0's volatile one; "" = it can."""
    found = f"'{new.get('best_locator')}'"
    if new.get("evidence") == "none":
        return "was refused (no element evidence)"
    if not new.get("found"):
        return "found nothing"
    # STEP 0 proved ONE element; NLRF builds a loop for a collection.
    if new.get("element_type") == "collection":
        return f"found a collection {found}"
    if new.get("stability") != STABLE:
        return f"found only a {new.get('stability') or 'unlabelled'} locator {found}"
    if new.get("semantic_match") is False:
        return f"found a semantic mismatch {found}"
    if not await _same_element(search_root, new, step0, action, iframe_context, kept_signal=None):
        return f"found another element (or an unreadable one) {found}"
    return ""


async def _settle_volatile_step0(
    step0: Dict[str, Any],
    search_again,
    action: str,
    search_root,
    iframe_context: Optional[str],
    label: Optional[str] = None,
    acts_the_same=None,
) -> Dict[str, Any]:
    """d23: STEP 0 ships a volatile address (``#ui-id-6``) only when no stable element-data candidate
    validated. ``search_again`` runs the cascade once more without STEP 0 under its own timeout; its
    answer replaces STEP 0's only when found, not a collection, STABLE, not a semantic mismatch and the
    same element. Anything else — a timeout or an error included — keeps STEP 0's answer, so found
    cannot fall. A row-anchored answer is not searched again: its replacement may not name the row,
    and the row-datum rule would then prefer a row-skipping candidate (bs #61).
    ``label``: the words the step names the element by (``_named_by_label``). With them an address that is only a
    place (``//div/a[3]``) is searched again too. ``acts_the_same(new, step0)``: whether the identity gate will
    take an answer inside STEP 0's element; when not (the title in a card), the element with these words is tried."""
    kind = step0.get("stability")
    if (
        not step0.get("found")
        or step0.get("row_anchored")
        or not (
            (step0.get("step0_volatile") and kind == VOLATILE)
            or (label and step0.get("step0_place") and kind == POSITIONAL)
        )
    ):
        return step0
    name = "volatile" if kind == VOLATILE else "place"
    log, err = logger.info, None
    try:
        new = await search_again()
    except asyncio.TimeoutError:
        reason = "timed out"
    except Exception as e:  # a cancellation is not an Exception: it still reaches the caller
        err, log, reason = e, logger.warning, f"raised {type(e).__name__}: {e}"
    else:
        reason = await _second_pass_flaw(new, step0, action, search_root, iframe_context)
        if not reason and acts_the_same and not await acts_the_same(new, step0):
            reason = f"found only a part of the element '{new.get('best_locator')}'"
            if named := label and await _by_its_words(step0, label, search_root, iframe_context):
                new, reason = named, ""
    if reason:
        log(
            f"   ↪ {name.upper()} STEP 0 KEPT: '{step0.get('best_locator')}' — the second pass "
            f"{reason} (signal: {name}-step0-kept)",
            exc_info=err,  # the exception itself: sys.exc_info() is empty once the except ends
        )
        return step0
    # NLRF reads STEP 0's tagName / className (dropdown routing, class checks); a later step
    # carries only expected_text. An empty new value ("" / None, e.g. an address's ariaInvalid) never
    # erases STEP 0's value for the same element.
    old_info = step0.get("element_info") or {}
    info = {
        **old_info,
        **{
            k: v
            for k, v in (new.get("element_info") or {}).items()
            if v not in ("", None) or not old_info.get(k)
        },
    }
    info.pop("select_id", None)
    new["element_info"] = info
    if not new.get("element_type") and step0.get("element_type"):
        new["element_type"] = step0["element_type"]
    logger.info(
        f"   ↪ {name.upper()} STEP 0 REPLACED: '{new.get('best_locator')}' (stable, same element) "
        f"replaces '{step0.get('best_locator')}' (signal: {name}-step0-replaced)"
    )
    return new


async def _without_its_frame(page, candidate: str, iframe_context: str) -> str:
    """The agent's own address without the hop into the frame its element is in: it is counted inside that
    frame. A hop to another frame, or one that cannot be read, stays, and finds nothing there."""
    try:
        hop, _, inner = candidate.partition(">>>")
        named = page.locator(convert_to_playwright_locator(hop.strip())[0])
        if inner.strip() and await named.count() == 1:
            frame = await page.locator(iframe_context).element_handle(timeout=1000)
            if await named.evaluate("(a, b) => a === b", frame, timeout=1000) is True:
                return inner.strip()
    except Exception as e:
        logger.info(f"   The frame of '{candidate}' could not be read: {type(e).__name__}")
    return candidate


async def _candidate_proven(
    page, iframe_context, locator, action, element_data, by_index, point, row_named=False
) -> Tuple[bool, str]:
    """Point-then-prove D4 for the agent's unique candidate: ``(True, "")`` when it lands on the
    element the agent pointed at; ``(False, why)`` on a performed step when it does not, so the
    cascade runs from the call's evidence instead — or, when the step names a row
    (``row_named``), the caller refuses the call; ``(False, "")`` outside IDENTITY_ACTIONS."""
    if action not in IDENTITY_ACTIONS:
        return False, ""
    target = await pointed_target(page, iframe_context, element_data, by_index, point)
    ok, why = (
        await proven(page, iframe_context, locator, target, False)
        if target is not None
        else (False, _NO_TARGET)
    )
    if ok:
        logger.info(
            f"   ✅ CANDIDATE PROVEN: '{locator}' lands on the pointed element ({why}); "
            f"the row-anchor, identity and word checks are skipped (signal: candidate-proven)"
        )
        return True, ""
    then = "refused: the step names a row" if row_named else "continuing with smart locator finder"
    logger.info(
        f"   ⛔ CANDIDATE NOT PROVEN: '{locator}' — {why}; {then} (signal: candidate-unproven)"
    )
    return False, why


# The agent's own ``text=`` without quotes: "contains these words", in any letter case.
_LOOSE_TEXT_RE = re.compile(r"text=\s*(?![\"'/\s])((?:(?!>>).)+)")

# What a link or button, or a part of one, says; null for any other element.
_LINK_OR_BUTTON_SAYS_JS = """
(e) => !e.closest('a, button, input, [role=button], [role=link]') ? null
    : (e.localName === 'input' ? e.value : e.textContent) || ''
"""


async def _by_whole_name(search_root, locator: str) -> str:
    """``text=Reserve`` for a link or button as ``text="Reserve"``, when that leads to the very same element alone: another
    page of the same test may hold "Reserve room" too. Else ``locator``.

    Never by role and name: the name takes in what the next page adds, ``Cart <span>1</span>`` is "Cart 1" there, while its
    own text is still "Cart". "Cart (2)" in one text stays loose, that number changes."""
    loose = _LOOSE_TEXT_RE.fullmatch(locator)
    if not loose:
        return locator
    try:
        element = await search_root.locator(locator).element_handle(timeout=1000)
        own = await element.evaluate(_LINK_OR_BUTTON_SAYS_JS)
        if own is None:
            return locator
        # as the page writes it: an exact text counts the letter case
        said, own = " ".join(loose[1].split()), " ".join(own.split())
        name = quote_value(own if own.lower() == said.lower() else said)
        exact = f"text={name}"
        matches = search_root.locator(exact)
        if name and robot_safe(exact) and await matches.count() == 1:
            if await matches.evaluate("(a, b) => a === b", element, timeout=1000):
                logger.info(
                    f"   ↪ WHOLE NAME: '{exact}' (same element) replaces '{locator}', which other pages "
                    f"may show more than once (signal: loose-text-whole-name)"
                )
                return exact
    except Exception as e:
        logger.info(f"   The whole name of '{locator}' could not be read: {type(e).__name__}")
    return locator


async def _settle_row_datum(
    result, fallback_result, action, search_root, iframe_context, row_datum, expected_text
) -> Dict[str, Any]:
    """bs #61: the answer when it names the row, is not value-holding on a read step and is the same element, else the candidate."""
    if not (
        result.get("found")
        and carries_row_anchor(result.get("best_locator"), row_datum)
        and not (action in READ_ACTIONS and carries_value(result["best_locator"], expected_text))
        and await _same_element(search_root, result, fallback_result, action, iframe_context)
    ):
        return fallback_result
    logger.info(
        f"   ↪ ROW DATUM: '{result.get('best_locator')}' names the row '{row_datum}' — "
        f"replaces '{fallback_result.get('best_locator')}' (signal: row-datum-replaced)"
    )
    return result


async def _settle_action_fit(
    result: Dict[str, Any],
    fallback_result: Optional[Dict[str, Any]],
    run_cascade,
    action: str,
    search_root=None,
    iframe_context: Optional[str] = None,
    row_datum: Optional[str] = None,
    expected_text: Optional[str] = None,
) -> Dict[str, Any]:
    """Pick the answer once fit mode has run — never worse than today (E2).

    1. A demoted agent candidate stands unless fit mode found something
       better: any found result beats a misfit candidate; against a
       volatile candidate only a strictly more stable result that resolves
       to the same element (for a click, an element inside it) wins (a tie
       keeps the agent's). A candidate demoted for skipping the row the step
       names (``row_datum``, bs #61) yields only to a found answer that names
       that row, is the same element and, on a read step, does not hold the
       value read; stability rank does not apply.
    2. With no demoted candidate, a found fit-mode result stands.
    3. Fit mode found nothing: today's cascade (action=None) runs and its
       answer is returned flagged action_fit="misfit", so the found rate
       cannot fall below today's (the recorded "found=false must not rise"
       decision, smart_locator._generate_locators_from_element_data sort).
    """
    if fallback_result is not None and row_datum:
        return await _settle_row_datum(
            result, fallback_result, action, search_root, iframe_context, row_datum, expected_text
        )
    if fallback_result is not None:
        if result.get("found") and (
            fallback_result.get("action_fit") == "misfit"
            or (
                stability_rank(result.get("stability") or STABLE)
                < stability_rank(fallback_result.get("stability") or STABLE)
                and await _same_element(
                    search_root, result, fallback_result, action, iframe_context
                )
            )
        ):
            return result
        return fallback_result
    if result.get("found"):
        return result
    if result.get("evidence") == "none":
        return result  # bs #72: a refusal, not a miss — today's cascade would refuse it again
    legacy = await run_cascade(None)
    if legacy.get("found"):
        legacy["action_fit"] = "misfit"
        legacy["action_fit_reason"] = (
            result.get("error") or f"no locator that can perform '{action}' was found"
        )
        logger.info(
            f"   ↪ No fitting locator — returning today's answer "
            f"'{legacy.get('best_locator')}' flagged misfit "
            f"(signal: action-fit-legacy-fallback)"
        )
    return legacy


def _log_success_result(element_id: str, result: Dict[str, Any]) -> None:
    """Log successful locator finding result as ONE multi-line record.

    One call per line renders a nicer terminal banner and a far worse log
    store: every separator rule, blank line and indented field became its own
    record, so one result was ~22 entries in Loki that no filter could
    recombine. The rules and blank lines are gone with them — they delimited
    consecutive single-line records, which is not a job that exists once the
    whole result is one record.
    """
    best_locator = result.get("best_locator")
    validation_summary = result.get("validation_summary", {})

    lines = [
        f"✅ CUSTOM ACTION SUCCEEDED for {element_id}",
        f"   Best Locator: {best_locator}",
        f"   Locator Type: {validation_summary.get('best_type', 'unknown')}",
        f"   Strategy: {validation_summary.get('best_strategy', 'unknown')}",
        "   Validation Results:",
        f"      - validated: {result.get('validated', False)}",
        f"      - count: {result.get('count', 0)}",
        f"      - unique: {result.get('unique', False)}",
        f"      - valid: {result.get('valid', False)}",
        f"      - validation_method: {result.get('validation_method', 'unknown')}",
        "   Validation Summary:",
        f"      - total_strategies: {validation_summary.get('total_generated', 0)}",
        f"      - valid: {validation_summary.get('valid', 0)}",
        f"      - unique: {validation_summary.get('unique', 0)}",
        f"      - not_found: {validation_summary.get('not_found', 0)}",
        f"      - not_unique: {validation_summary.get('not_unique', 0)}",
        f"      - errors: {validation_summary.get('errors', 0)}",
    ]
    logger.info("\n".join(lines))


def _log_failure_result(
    element_id: str, element_description: str, x: float, y: float, result: Dict[str, Any]
) -> None:
    """Log failed locator finding result as ONE multi-line record.

    Measured 2026-08-14: one call per line made a single failure 11-16 error
    records. 24 real failures were 264 of the 445 lines the aggregate error
    panel showed over five days, and the per-run panel repeated the whole
    block for one run. See _log_success_result for why the rules and blank
    lines are not carried over.
    """
    error = result.get("error", "Unknown error")
    validation_summary = result.get("validation_summary", {})

    lines = [
        f"❌ CUSTOM ACTION FAILED for {element_id}",
        f"   Error: {error}",
        f"   Element ID: {element_id}",
        f"   Description: {element_description}",
        f"   Coordinates: ({x}, {y})",
    ]
    if validation_summary:
        lines += [
            "   Validation Summary:",
            f"      - total_strategies: {validation_summary.get('total_generated', 0)}",
            f"      - valid: {validation_summary.get('valid', 0)}",
            f"      - not_found: {validation_summary.get('not_found', 0)}",
            f"      - not_unique: {validation_summary.get('not_unique', 0)}",
            f"      - errors: {validation_summary.get('errors', 0)}",
        ]
    logger.error("\n".join(lines))


def _through_frame_gate(action):
    """Return every result of ``action`` through the frame gate (#35) and the bs #60 backstop.

    The agent's candidate, its collection candidate, a parked candidate and
    the coordinate fallback all returned a locator validated INSIDE the frame
    without the frame, because each exit decided for itself. Wrapping the
    function covers every return path — the ones that exist and the next one
    — and every direct caller. The gate only adds a missing frame: a result
    that already carries it, a not-found result and a call with no frame come
    back as the same, unchanged object.

    The wrapper also withholds a found locator the test's Robot cell would
    change (``robot_safe`` False): it comes back ``found`` False,
    ``best_locator`` None, ``error`` ``ROBOT_UNSAFE_ERROR``. A safe result
    still comes back as the same object. A third check (bs #64) counts the
    returned string where the test applies it — frame hop stripped, counted
    inside the frame — and withholds it unless it matches exactly one element
    (at least one for a group: ``_withhold_uncounted``). Before all three a group is
    kept inside the table or list the agent pointed at (``_within_pointed_box``).
    """
    signature = inspect.signature(action)

    @functools.wraps(action)
    async def gated(*args, **kwargs):
        result = await action(*args, **kwargs)
        bound = signature.bind(*args, **kwargs).arguments
        iframe_context = bound.get("iframe_context")
        result = await _within_pointed_box(result, bound)
        bare = result.get("best_locator") if isinstance(result, dict) else None
        result = ensure_frame_on_result(result, iframe_context)
        if isinstance(result, dict) and result.get("best_locator") != bare:
            logger.info(
                f"   🖼️ FRAME PREFIX ADDED: '{bare}' → '{result.get('best_locator')}' "
                f"(signal: frame-prefix-added)"
            )
        # bs #60 backstop: a locator the test's own Robot cell would change never ships.
        best = result.get("best_locator") if isinstance(result, dict) else None
        if best and result.get("found") and not robot_safe(best):
            logger.warning(
                f"   ⛔ LOCATOR WITHHELD: Robot Framework would change {best!r} "
                f"(signal: robot-unsafe-withheld)"
            )
            result = {**result, "found": False, "best_locator": None, "error": ROBOT_UNSAFE_ERROR}
            return result
        return await _withhold_uncounted(result, bound)

    return gated


def _through_whole_read(action):
    """A step that reads the text of ONE element may name a whole list: ``list_read.whole_read`` gets the
    finder's answer, found or not. Collections, group-marked steps and locate-only steps (a wait, a count)
    pass untouched, and so does everything when ENABLE_ACTION_FIT is off (no action). Stacked inside the
    frame gate, so what it ships is framed and counted like any other answer."""
    signature = inspect.signature(action)

    @functools.wraps(action)
    async def read(*args, **kwargs):
        result = await action(*args, **kwargs)
        bound = signature.bind(*args, **kwargs).arguments
        page, frame = bound.get("page"), bound.get("iframe_context")
        if (
            page is None
            or bound.get("action") != "get_text"
            or bound.get("locate_only")
            or bound.get("is_collection") is True  # NLRF's group mark on a read ends here too
            or bound.get("step_description") == ""
            or not isinstance(result, dict)
            or result.get("error_type") not in (None, "NoElementEvidence")
        ):
            return result
        from browser_service.config import config

        try:
            settled = await asyncio.wait_for(
                whole_read(
                    page,
                    frame,
                    result,
                    words=bound.get("step_description") or bound["element_description"],
                    text=(bound.get("expected_text") or "").strip(),
                    element_data=bound.get("element_data"),
                    by_index=bool(bound.get("pointed_by_index")),
                    point=bound.get("agent_point") or (bound["x"], bound["y"]),
                ),
                timeout=config.locator.custom_action_timeout,
            )
        except Exception as e:
            logger.info(
                f"   The list around the point could not be read: {type(e).__name__} "
                f"(signal: read-whole-list-unreadable)"
            )
            return result
        if settled.get("best_locator") != result.get("best_locator"):
            root = frame_root(page, frame)
            await _refresh_read_address_info(settled, root)
            await _stamp_resolved_tag(settled, root, bound.get("element_data"), frame)
        return settled

    return read


# The point is on nothing the gate can judge: the reason, and the sentence the agent reads.
_NO_TARGET = "no element at the point"
_UNREADABLE = "unreadable"
_NO_BOX = "it is no checkbox, radio button or switch, and no label of one"
_ROW_BOX = f"{_NO_BOX}, and its row holds a real one"
_NO_FILE_INPUT = "the element leads to no file field of the page, or to more than one"
_REFUSAL_ERRORS = {
    _ROW_BOX: f"This is not the box itself: {_NO_BOX}. But its row holds a real one: point at that "
    "box, not at the words beside it.",
    _NO_TARGET: "Your point is on no element.",
    _UNREADABLE: "The element you pointed at could not be read; the page may have changed.",
    _NO_BOX: f"This element cannot be ticked: {_NO_BOX}.",
    _NO_FILE_INPUT: f"No file can be given here: {_NO_FILE_INPUT}.",
}


# The steps whose words may be the value to type or the option to pick, not the field's own.
_WORDS_MAY_BE_THE_VALUE = frozenset({"input", "type", "select", "upload"})
_FIELD_TAGS = frozenset({"input", "select", "textarea"})
_FIELD_TYPES = frozenset({"dropdown", "checkbox", "radio", "date-picker"})
_TYPED_VALUE_JS = "e => e.matches('textarea, input:not([type=submit], [type=button], [type=reset])') ? e.value : ''"
_TS_WRAPPER = "ancestor::*[contains(concat(' ', @class, ' '), ' ts-wrapper ')][1]"
_CONTROL = "self::input or self::select or self::textarea or self::button or self::a"
# Where the words of a field may stand beside it: its row, the caption right before it (a <label> that
# belongs to nothing), the box that holds it and no other control (never the page or the form: their text
# is everything), and what holds its Tom Select widget and no other.
_AROUND_A_FIELD = (
    "/ancestor::*[self::tr or self::li or @role='row' or @role='listitem'][1]",
    f"/preceding-sibling::*[1][not({_CONTROL} or .//*[{_CONTROL}])]",
    "/parent::*[not(self::body or self::form)]"
    f"[count(.//*[{_CONTROL}][not(@type='hidden' or @aria-hidden='true')]) <= 1]",
    f"/{_TS_WRAPPER}",
    f"/{_TS_WRAPPER}/parent::*[not(self::body or self::form)]"
    "[count(.//*[contains(concat(' ', @class, ' '), ' ts-wrapper ')]) = 1]",
)


async def _other_words_shown(
    root, element_data: Optional[Dict[str, Any]], text: str, action: Optional[str], kind: str
) -> str:
    """What the pointed field shows, when that is not ``text``; else "" (it shows ``text``, also around it,
    or no words, or the words cannot be judged). ``kind``: its classified type. The comparison is the
    finder's (``validate_semantic_match``). Until 26 Dec 2026 such a field shipped unverified: in the
    stored runs 18 of 18 were another element than the step's.

    A file field is left out: the browser draws its words ("Choose File")."""
    data = element_data or {}
    xpath = (data.get("xpath") or "").strip()
    text = text.strip().rstrip(".…").rstrip()  # cut off where the agent stopped reading
    field = (data.get("tagName") or "").lower() in _FIELD_TAGS or kind in _FIELD_TYPES
    if not (action and text and xpath and field) or action in _WORDS_MAY_BE_THE_VALUE:
        return ""
    if (data.get("type") or "").lower() == "file":
        return ""
    here = "xpath=/" + xpath.lstrip("/")
    if await root.locator(here).count() != 1:
        return ""  # in a shadow root, or gone
    shows, shown = await validate_semantic_match(text, page=root, locator=here)
    if shows or not shown or shown.startswith("[Error"):
        return ""
    if shown == (await root.locator(here).evaluate(_TYPED_VALUE_JS)).strip():
        return ""  # only a typed value: that is no name, and the agent is not told it
    if action in READ_ACTIONS and await root.locator(here).evaluate(HIDES_VALUE_JS):
        return ""  # the words may be the value it hides
    for around in _AROUND_A_FIELD:
        if (await validate_semantic_match(text, page=root, locator=here + around))[0]:
            return ""
    return shown


def _refused_pick(result: Dict[str, Any], why: str) -> Dict[str, Any]:
    """``result`` not found, with what registration's one retry tells the agent."""
    return {
        **result,
        "found": False,
        "best_locator": None,
        "error": _REFUSAL_ERRORS.get(why, f"Your locator {why}."),
        "error_type": "NotPointedElement",
        "identity_unproven": why,
    }


async def _gate_target(page, frame: Optional[str], bound: Dict[str, Any]) -> Tuple[Any, str]:
    """The call's target and "", or None and why: no element at its point, or unreadable."""
    try:
        target = await pointed_target_or_raise(
            page,
            frame,
            bound.get("element_data"),
            bool(bound.get("pointed_by_index")),
            (bound["x"], bound["y"]),
        )
    except Exception:
        return None, _UNREADABLE
    return target, "" if target is not None else _NO_TARGET


async def _search_pointed_again(action, bound: Dict[str, Any], target) -> Optional[Dict[str, Any]]:
    """One more search, for the pointed control itself, after the gate refused a found locator (d24,
    d25): the text search does not know what the agent pointed at. It starts only when the agent's text
    belongs to that control (``text_belongs``). own-text: the control's role name, then its tag with the
    text, whichever lands on it, as the candidate. row-text: the text names the row of a checkbox /
    radio / switch step. The answer, only when it is the pointed element and STABLE; else None (the
    refusal stands), any error included."""
    text = bound.get("expected_text")
    if not (isinstance(text, str) and text.strip()):
        return None
    page, frame = bound["page"], bound.get("iframe_context")
    how, best = "not started", None
    try:
        box_step = bound.get("action") in ("check", "uncheck") or bound.get("vision_type_hint") in (
            "checkbox",
            "radio",
            "switch",
        )
        belongs = await text_belongs(target, text, bound.get("row_anchor_text"), box_step)
        if not belongs:
            return None
        how = belongs["how"]
        call = {**bound, "expected_text": None, "candidate_locator": None}
        if how == "own-text":
            name = quote_value(text, collapse=True)
            role_name = f"role={belongs['role']}[name={name}]"
            for candidate in (role_name, f"{belongs['tag']}:has-text({name})") if name else ():
                if await proven(page, frame, candidate, target, False) == (True, "same"):
                    call["candidate_locator"] = candidate
                    break
        else:
            call["row_anchor_text"] = text
        if how == "own-text" and not call["candidate_locator"]:
            flaw = "no locator by its text finds only it"
        else:
            result = await action(**call)
            best = result.get("best_locator") if result.get("found") else None
            if not best:
                flaw = "found nothing"
            elif await proven(page, frame, best, target, False) != (True, "same"):
                flaw = "not the pointed element"
            else:
                tier = classify_locator(strip_frame(best, frame))
                flaw = "" if tier == STABLE else f"a {tier} locator"
    except Exception as e:  # a cancellation is not an Exception: it still reaches the caller
        flaw = f"raised {type(e).__name__}"
    if flaw:
        logger.info(
            f"   ↪ POINTED SECOND SEARCH ({how}): refused {best!r} — {flaw} "
            f"(signal: pointed-second-search)"
        )
        return None
    if isinstance(result.get("approach_metrics"), dict):
        result["approach_metrics"]["locator_approach"] = "pointed_second_search"
    logger.info(
        f"   ↪ POINTED SECOND SEARCH ({how}): shipped '{best}' (signal: pointed-second-search)"
    )
    return result


def _through_identity_gate(action):
    """Ship a performed step's locator only when it lands on the pointed element (point-then-prove D3).

    For a found result of a step in IDENTITY_ACTIONS (flag on) with a page, the target is the
    indexed node or the element under the call's OWN (x, y) — never ``vision_point``, which a
    re-aimed call keeps on the dead container. The result stands only when ``proven``; else it
    comes back not found with ``identity_unproven`` (registration's one retry, then NOT FOUND),
    unless one second search finds the pointed control (``_search_pointed_again``), or, for a click,
    the pick and the pointed element are each other's sole content (``sole_content``), or, for a
    hover, the pointer over the pick is over the pointed element too (``pointer_lands_on``).
    Everything else passes as the same object. Stacked inside the inner-control re-aim and
    outside the frame gate, so it sees the framed string every exit ships.
    """
    signature = inspect.signature(action)

    @functools.wraps(action)
    async def identity_gated(*args, **kwargs):
        result = await action(*args, **kwargs)
        bound = signature.bind(*args, **kwargs).arguments
        page = bound.get("page")
        other_words = result.pop("other_words", "") if isinstance(result, dict) else ""
        best = result.get("best_locator") if isinstance(result, dict) else None
        if not (best and result.get("found") and page is not None):
            return result
        if bound.get("action") not in IDENTITY_ACTIONS:
            return result
        frame = bound.get("iframe_context")
        target, why = await _gate_target(page, frame, bound)
        if target is not None:
            collection = bound.get("is_collection") is True or result.get("unique") is False
            ok, why = await proven(page, frame, best, target, collection)
            if ok:
                logger.info(
                    f"   ✅ POINTED IDENTITY PROVEN: '{best}' lands on the pointed element ({why}) "
                    f"(signal: pointed-identity-proven)"
                )
                return result
        logger.warning(
            f"   ⛔ POINTED IDENTITY REFUSED: '{best}' — {why} (signal: pointed-identity-refused)"
        )
        if target is not None and not collection and why != _UNREADABLE:
            again = await _search_pointed_again(action, bound, target)
            if again is not None:
                return again
            if bound.get("action") in ("click", "submit") and await sole_content(
                page, frame, best, target, bound.get("agent_point"), bound.get("row_anchor_text")
            ):
                logger.info(
                    f"   ✅ SOLE CONTENT: a click on '{best}' acts on the pointed element: they show "
                    f"the same text and nothing else (signal: sole-content-proven)"
                )
                return result
            if bound.get("action") == "hover" and await pointer_lands_on(page, frame, best, target):
                logger.info(
                    f"   ✅ POINTER LANDS: a hover on '{best}' is a hover on the pointed element "
                    f"(signal: pointer-lands-proven)"
                )
                return result
        refused = _refused_pick(result, why)
        if other_words:
            refused["error"] += f" {other_words}."
        return refused

    return identity_gated


async def _is_box(result: Dict[str, Any], page, iframe_context: Optional[str]) -> str:
    """Why the shipped locator of a check / uncheck step leads to no box (``box_state``); "" when it does."""
    root = frame_root(page, iframe_context)

    def at(locator):
        selector = convert_to_playwright_locator(strip_frame(locator, iframe_context))[0]
        return root.locator(selector)

    drawn_for = hidden_input_of(result)
    try:
        state = await box_state(at(result["best_locator"]), at(drawn_for) if drawn_for else None)
    except Exception:
        return _UNREADABLE
    return "" if state else _NO_BOX


# ``b`` is the earlier pick ``a``, or inside or around it, and no other control: Delete in a row is not the row.
_SAME_PICK_JS = """
(a, b) => {
    const control = b.closest('button, a[href], [role=button], [role=link]');
    return (a.contains(b) || b.contains(a)) && (!control || control.contains(a));
}
"""


async def _beside_its_box(result: Dict[str, Any], bound: Dict[str, Any]) -> bool:
    """True when the row of the shipped element holds a real box (``row_holds_box``) and the agent was not
    told so before about this element or one inside or around it: a row that ticks on a click anywhere looks
    like a dead label from outside, so an agent that insists is believed. A page that cannot be read is False."""
    page, frame = bound["page"], bound.get("iframe_context")
    root = frame_root(page, frame)
    best = result["best_locator"]
    try:
        pick = root.locator(convert_to_playwright_locator(strip_frame(best, frame))[0])
        if not await row_holds_box(pick):
            return False
        target = await pick.element_handle(timeout=_RESOLVED_READ_TIMEOUT_MS)
        for earlier in bound.get("row_box_picks") or ():
            told = root.locator(convert_to_playwright_locator(strip_frame(earlier, frame))[0])
            if await told.count() == 1 and await told.evaluate(
                _SAME_PICK_JS,
                target,
                timeout=_RESOLVED_READ_TIMEOUT_MS,
            ):
                logger.info(
                    f"   ↪ PICKED AGAIN: '{best}' ships, the agent was told about the box of its row "
                    f"(signal: step-target-picked-again)"
                )
                return False
        return True
    except Exception as e:
        logger.info(f"   The row of '{best}' could not be read: {type(e).__name__}")
        return False


async def _find_file_input(bound: Dict[str, Any]) -> Dict[str, Any]:
    """The answer of an upload step: the address of the file input the pointed element leads to
    (``file_input_of``), else a refusal. The search by words is not run: it ends on the button in front
    of the input, which takes no file."""
    page, frame = bound["page"], bound.get("iframe_context")
    root = frame_root(page, frame)
    target, why = await _gate_target(page, frame, bound)
    result = None
    if target is not None:
        why = _NO_FILE_INPUT
        try:
            found = await file_input_of(target)
            if found is not None:
                data = await found.evaluate(ELEMENT_DATA_JS)
                result = await file_upload.find_locator(
                    page=page,
                    element_data=data,
                    type_info=ElementTypeInfo("file-upload", "native", "high", ["upload-step"]),
                    element_id=bound["element_id"],
                    element_description=bound["element_description"],
                    expected_text=None,
                    search_context=root,
                    iframe_context=frame,
                    confirmed_coords=None,
                    probe_result={"anchor_xpath": f"/{data['xpath']}"},
                )
                # the address may be a field beside this one: the page can change between the two reads
                if result is not None and await proven(
                    page, frame, result["best_locator"], found, False
                ) != (True, "same"):
                    result, why = None, _UNREADABLE
        except Exception as e:
            logger.warning(f"   ⚠️ The file input could not be read: {type(e).__name__}")
            why = _UNREADABLE
    if result is not None:
        return ensure_frame_on_result(result, frame)
    logger.warning(f"   ⛔ NO FILE INPUT: {why} (signal: step-target-no-file-input)")
    return _refused_pick(
        {"element_id": bound["element_id"], "description": bound["element_description"]}, why
    )


def _through_step_target(action):
    """A check / uncheck step ships only a locator that leads to a box, an upload step only the address
    of a file input (plan 2026-12-23, C2 and C3).

    The identity gate proves that the pick is the element the agent pointed at; the agent may point at a
    <label> that belongs to nothing (d19), and a click on it ticks nothing. Refused like a pick that
    missed the pointed element: one retry, then NOT FOUND. Stacked outside the identity gate, so its
    second search passes here too. A click step that names the box in its words is refused only when the
    pick's own row holds a real box (``_beside_its_box``). Every other step passes untouched."""
    signature = inspect.signature(action)

    @functools.wraps(action)
    async def targeted(*args, **kwargs):
        bound = signature.bind(*args, **kwargs).arguments
        page = bound.get("page")
        if bound.get("action") == "upload" and page is not None:
            return await _find_file_input(bound)
        result = await action(*args, **kwargs)
        click = bound.get("action") == "click" and names_a_box(
            bound.get("step_description") or bound["element_description"]
        )
        if not (click or bound.get("action") in BOX_ACTIONS) or page is None:
            return result
        if not (isinstance(result, dict) and result.get("found") and result.get("best_locator")):
            return result
        if bound.get("is_collection") is True or result.get("unique") is False:
            return result  # a group of boxes: nothing here to read one state from
        why = await _is_box(result, page, bound.get("iframe_context"))
        if not why:
            return result
        if click:
            if why != _NO_BOX or not await _beside_its_box(result, bound):
                return result
            logger.warning(
                f"   ⛔ BESIDE THE BOX: '{result['best_locator']}' — {_ROW_BOX} "
                f"(signal: step-target-beside-box)"
            )
            return {**_refused_pick(result, _ROW_BOX), "row_box_pick": result["best_locator"]}
        logger.warning(
            f"   ⛔ NO BOX: '{result['best_locator']}' — {why} (signal: step-target-no-box)"
        )
        return _refused_pick(result, why)

    return targeted


_SPECIALISED_TYPES = frozenset({"dropdown", "checkbox", "radio", "file-upload", "date-picker"})


# An address that names ONE item of a group: its link, or a number in its id / test id.
_ONE_ITEM_RE = re.compile(
    r"href|#[\w-]*\d|(?:^|[\[@\s])(?:id|data-(?:test\w*|qa|cy))\s*[~|^$*]?=\s*['\"]?[^'\"\]\s]*\d"
)


def _names_no_item(locator: str) -> bool:
    """True when ``locator`` could match a whole group: no text, no position, no item's own address."""
    return not (
        displayed_literals(locator)
        or is_positional_locator(locator)
        or _ONE_ITEM_RE.search(locator)
    )


def _group_of_one(result: Dict[str, Any], iframe_context: Optional[str]) -> Optional[str]:
    """The address a marked group ships by while it holds one item: the best locator, else the first
    other one that matches once, that names no item (``_names_no_item``). None when there is none."""
    listed = [
        entry.get("locator")
        for entry in result.get("all_locators") or []
        if entry.get("unique") and entry.get("valid")
    ]
    for locator in [result.get("best_locator"), *listed]:
        if locator and _names_no_item(strip_frame(locator, iframe_context)):
            return locator
    return None


def _refuse_one_element_for_group(
    result: Dict[str, Any],
    is_collection: Optional[bool],
    row_anchor_text: Optional[str],
    element_description: str,
    group_mark: Optional[bool] = None,
    iframe_context: Optional[str] = None,
    sent_flag: Optional[bool] = None,
) -> Dict[str, Any]:
    """bs #86: an explicit is_collection=True (no row anchor) that ended in one unique element is not found.

    With NLRF's ``group: true`` one element may ship by an address that names no item: the mark
    allows many, it does not demand many (a list may hold one item now). When the agent itself sent
    False (``sent_flag``) the one element ships by any address: NLRF marks by the words of the
    description ("order details"), the agent sees the page."""
    if (
        is_collection is not True
        or not isinstance(result, dict)
        or not (result.get("found") and result.get("unique"))
        or result.get("element_type") in _SPECIALISED_TYPES
        or row_anchor_text
        or _derive_row_anchor_text_from_description(element_description)
    ):
        return result
    element_id = result.get("element_id")
    refused = result.get("best_locator")
    one = _group_of_one(result, iframe_context) if group_mark is True else None
    if one:
        logger.info(
            f"   📌 GROUP OF ONE for {element_id}: the plan's group holds one element now, shipped "
            f"as {one!r} (signal: group-of-one-shipped)"
        )
        entries = [e for e in result.get("all_locators") or [] if e.get("locator") == one][:1]
        label = {"stability": e["stability"] for e in entries if "stability" in e}
        return {**result, "best_locator": one, **label, "all_locators": entries}
    if group_mark is True and sent_flag is False:
        logger.info(
            f"   📌 ONE ELEMENT for {element_id}: the plan's mark says group, the agent says one, "
            f"found as {refused!r} (signal: marked-group-shipped-as-one)"
        )
        # registration.py then searches once more, as for one element
        return {**result, "one_of_group": True}
    logger.warning(
        f"   ⛔ COLLECTION NOT FOUND for {element_id}: refused one-element {refused!r} "
        f"(signal: collection-not-found)"
    )
    return {
        "element_id": element_id,
        "description": result.get("description", element_description),
        "found": False,
        "error": MARKED_GROUP_NOT_FOUND_ERROR
        if group_mark is True and sent_flag is None
        else COLLECTION_NOT_FOUND_ERROR,
        "error_type": "CollectionNotFound",
        "coordinates": result.get("coordinates"),
        "validated": False,
        "count": 0,
        "unique": False,
        "valid": False,
        "validation_method": "playwright",
        "refused_locator": refused,
    }


def _ships_a_group(result: Dict[str, Any], bound: Dict[str, Any]) -> bool:
    """Several matches may ship: a collection call (the agent's flag or NLRF's mark), or a collection
    result when the plan does not say ``group: false``. A collection call keeps its string at count >= 1
    even when the candidate path said unique."""
    return bound.get("is_collection") is True or (
        result.get("unique") is False and bound.get("group_mark") is not False
    )


async def _within_pointed_box(result: Any, bound: Dict[str, Any]) -> Any:
    """A group that spans several tables or lists, kept inside the one the agent pointed at
    (``group_scope.scoped_group``). Every other result, a page that cannot be read included, comes back
    as the same object."""
    best = result.get("best_locator") if isinstance(result, dict) else None
    page = bound.get("page")
    if not (best and result.get("found") and page is not None and _ships_a_group(result, bound)):
        return result
    from browser_service.config import config

    frame = bound.get("iframe_context")
    root = frame_root(page, frame)
    best = strip_frame(best, frame)

    async def scope():
        if await root.locator(best).count() < 2:
            return None
        target, _ = await _gate_target(page, frame, bound)
        return target and await scoped_group(
            root,
            best,
            target,
            numbered=bool(bound.get("pointed_by_index")),
            text=(bound.get("expected_text") or "").strip(),
            words=bound.get("step_description") or bound["element_description"] or "",
            expects=bound.get("expects_count"),
        )

    try:
        scoped = await asyncio.wait_for(scope(), config.locator.custom_action_timeout)
    except Exception as e:
        logger.info(
            f"   The box around the group could not be read: {type(e).__name__} "
            f"(signal: group-scope-unreadable)"
        )
        return result
    if not scoped:
        return result
    result = with_scope(result, *scoped)
    info = result.get("element_info") or {}
    if info.get("source") == "candidate_resolved_element":  # it told of the page's first match
        first = await _read_resolved_element(root, scoped[0], first_only=True)
        result["element_info"] = _candidate_element_info(first, info["source"]) or info
    await _stamp_resolved_tag(result, root, bound.get("element_data"), frame)
    return result


async def _withhold_uncounted(result: Dict[str, Any], bound: Dict[str, Any]) -> Dict[str, Any]:
    """bs #64: the result withheld unless its string matches exactly 1 where the test applies it.

    Several matches ship only for a group (``_ships_a_group``)."""
    best = result.get("best_locator") if isinstance(result, dict) else None
    page = bound.get("page")
    if not (best and result.get("found") and page is not None):
        return result
    iframe_context = bound.get("iframe_context")
    root = frame_root(page, iframe_context)
    try:
        count = await root.locator(strip_frame(best, iframe_context)).count()
    except Exception:
        count = 0
    if count == 1 or (count > 1 and _ships_a_group(result, bound)):
        return result
    logger.warning(
        f"   ⛔ LOCATOR WITHHELD: {best!r} matches {count} elements where the test applies it, "
        f"not one (signal: returned-string-count-withheld)"
    )
    performed = bound.get("action") in PERFORMED_ACTIONS
    error = many_matches_error(count, performed) if count > 1 else RETURNED_COUNT_ERROR
    return {**result, "found": False, "best_locator": None, "error": error}


async def _reaimed(action, call, inner, search_root, frame) -> Optional[Dict[str, Any]]:
    """``action`` run as if the agent had indexed ``inner``: the accepted answer, or None.

    An answer is accepted only when it is found and its locator resolves to exactly the control.
    """
    # The control's own text replaces the agent's: with the whole row as expected text the
    # normal path fails its own text check on the link.
    result = await action(
        **{
            **call,
            "x": inner.x,
            "y": inner.y,
            "element_data": inner.element_data,
            "candidate_locator": None,
            "expected_text": inner.element_data["textContent"] or call.get("expected_text"),
        }
    )
    if not (isinstance(result, dict) and result.get("found")):
        return None
    best = result.get("best_locator")
    locator = convert_to_playwright_locator(strip_frame(best, frame))[0] if best else None
    if not (locator and await inner.is_answer(search_root, locator)):
        logger.info(
            "   🎯 inner control found a locator for another element, "
            "the click stays where it was (signal: inner-control-answer-elsewhere)"
        )
        return None
    result["inner_control"] = True
    metrics = result.get("approach_metrics")
    if isinstance(metrics, dict):  # what the agent really pointed at (#62)
        pointed = call.get("element_data") or {}
        metrics["indexed_tag"] = (pointed.get("tagName") or "").lower()
    logger.info(
        f"   🎯 CLICK AIMED AT THE INNER CONTROL: '{best}' (signal: click-aimed-at-inner-control)"
    )
    return result


# shortcut: a page script whose DOM property itself loops forever hangs any script that reads it, today's too; this limit frees the caller, not the tab; upgrade if a real page shows it.
INNER_CONTROL_TIMEOUT_S = (
    2.0  # the read takes about 0.02 s; FIT_READ_TIMEOUT_MS (1 s) bounds only finding the element
)


def _through_inner_control(action):
    """Aim a click at the one control inside a dead container (bs #63).

    When the agent pointed at a bare wrapper whose centre misses its one control,
    run ``action`` once as if it had indexed that control. The answer stands only when it is
    found and its locator resolves to exactly that control; otherwise the caller gets what
    today's call returns. Any failure here is the same: today's call.
    """
    signature = inspect.signature(action)

    @functools.wraps(action)
    async def aimed(*args, **kwargs):
        call = signature.bind(*args, **kwargs).arguments
        page = call.get("page")
        if page is None:
            return await action(*args, **kwargs)
        try:
            frame = call.get("iframe_context")
            search_root = frame_root(page, frame)
            inner = await asyncio.wait_for(
                find_inner_control(
                    search_root,
                    action=call.get("action"),
                    expected_text=call.get("expected_text"),
                    is_collection=call.get("is_collection"),
                    element_data=call.get("element_data"),
                    row_anchor_text=call.get("row_anchor_text"),
                ),
                timeout=INNER_CONTROL_TIMEOUT_S,
            )
            result = (
                await _reaimed(action, call, inner, search_root, frame)
                if inner is not None
                else None
            )
            if result is not None:
                return result
        except Exception as exc:  # found can never fall: today's call below
            logger.warning(f"   inner-control re-aim skipped ({type(exc).__name__}): {exc}")
        return await action(*args, **kwargs)

    return aimed


@_through_inner_control
@_through_step_target
@_through_identity_gate
@_through_frame_gate
@_through_whole_read
async def find_unique_locator_action(
    x: float,
    y: float,
    element_id: str,
    element_description: str,
    expected_text: Optional[str] = None,
    candidate_locator: Optional[str] = None,
    element_data: Optional[Dict[str, Any]] = None,  # Element attributes from browser-use DOM
    page=None,
    iframe_context: Optional[str] = None,  # Iframe locator if element is inside an iframe
    is_collection: Optional[bool] = None,  # Collection flag for multi-element detection
    browser_session=None,
    vision_type_hint: Optional[
        str
    ] = None,  # LLM's visual type classification (any specialized type)
    vision_framework_hint: Optional[str] = None,  # LLM's framework guess (any specialized type)
    row_anchor_text: Optional[str] = None,  # Row-identifying datum from the QA step (G1/Task B)
    action: Optional[str] = None,  # Step action (E2); None = today's behaviour (flag off)
    vision_point: Optional[
        Tuple[int, int]
    ] = None,  # Read gate screen point: indexed = its box centre, else the scaled point (K log)
    pixel_point: Optional[
        Tuple[int, int]
    ] = None,  # Index-less read: raw point read as pixels (#75)
    locate_only: bool = False,  # NLRF #162: a wait / hover / upload / count — reads no value
    pointed_by_index: bool = False,  # point-then-prove: element_data is the node an index found
    group_mark: Optional[bool] = None,  # NLRF's ``group`` for the step; None = an older NLRF
    sent_flag: Optional[bool] = None,  # is_collection as the agent sent it; None = empty
    agent_point: Optional[Tuple[float, float]] = None,  # the agent's own point; the identity gate's
    step_description: Optional[str] = None,  # the plan's own words; None = element_description,
    # "" = they name a group and this is the search for one of it
    row_box_picks: Tuple[str, ...] = (),  # refused before, see _beside_its_box
    expects_count: Optional[int] = None,  # how many elements the test counts; None = it counts none
) -> Dict[str, Any]:
    """
    Custom action that agent can call to find and validate unique locator.
    ALL validation done with Playwright - no JavaScript needed.
    Runs deterministically (no LLM calls).

    This function is registered with browser-use and callable by the agent.

    Comprehensive error handling includes:
    - Input validation (page object, coordinates, element_id)
    - Specific exception handling (TimeoutError, CancelledError, RuntimeError, ValueError)
    - Structured error results with error_type and full context
    - Detailed logging with element_id, coordinates, and error messages
    - SEMANTIC VALIDATION: Compares expected_text against actual element text

    Args:
        x: X coordinate of element center
        y: Y coordinate of element center
        element_id: Element identifier (elem_1, elem_2, etc.)
        element_description: Human-readable description
        expected_text: The actual visible text AI sees on the element (e.g., "Submit", "Nike Air Max 270").
                      Used for semantic validation to ensure we found the CORRECT element.
        candidate_locator: Optional locator suggested by agent (e.g., "id=search")
        page: Playwright page object
        iframe_context: Optional iframe locator (e.g., 'iframe[id=\"main\"]') if element is inside an iframe.
                       When provided, locator searches will be performed inside the iframe context.

    Returns:
        Dict with validated locator or error:
        {
            'element_id': str,
            'description': str,
            'found': bool,
            'best_locator': str | None,
            'all_locators': List[Dict],
            'element_info': Dict,
            'coordinates': Dict,
            'validation_summary': Dict,
            'error': str | None,  # Only present if error occurred
            'error_type': str | None,  # Type of error (e.g., 'TimeoutError', 'PageObjectError')
            'validated': bool,
            'count': int,
            'unique': bool,
            'valid': bool,
            'semantic_match': bool,  # NEW: True if actual text matches expected_text
            'validation_method': str
        }

    Phase: Error Handling and Logging
    Requirements: 8.2, 8.4, 9.1
    """
    # Import config here to avoid circular imports
    from browser_service.config import config

    # Budget for the strategy cascade — CUSTOM_ACTION_TIMEOUT env var, default 5
    custom_action_timeout = config.locator.custom_action_timeout

    logger.info(f"🎯 Custom Action: find_unique_locator called for {element_id}")
    logger.info(f"   Description: {element_description}")
    logger.info(f"   Coordinates: ({x}, {y})")
    if expected_text:
        logger.info(f'   Expected text: "{expected_text}"')
    if element_data:
        logger.info(
            f'   Element data from index: tag=<{element_data.get("tagName", "?")}>, text="{(element_data.get("textContent") or "")[:30]}..."'
        )
    if candidate_locator:
        logger.info(f"   Candidate locator: {candidate_locator}")
    if iframe_context:
        logger.info(f"   🖼️ Iframe context: {iframe_context}")
    if is_collection:
        logger.info(f"   📋 Collection mode: {is_collection}")

    # Helper function to create structured error result
    def create_error_result(
        error_type: str, error_message: str, additional_context: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """Create a structured error result with complete validation data."""
        result = {
            "element_id": element_id,
            "description": element_description,
            "found": False,
            "error": error_message,
            "error_type": error_type,
            "coordinates": {"x": x, "y": y},
            "validated": False,
            "count": 0,
            "unique": False,
            "valid": False,
            "validation_method": "playwright",
        }
        if additional_context:
            result.update(additional_context)
        return result

    try:
        # ========================================
        # VALIDATION: Input Parameters
        # ========================================

        # Validate page object
        if page is None:
            error_msg = "Page object is None - cannot validate locators"
            logger.error(f"❌ {error_msg}")
            logger.error(f"   Element ID: {element_id}")
            logger.error(f"   Description: {element_description}")
            logger.error(f"   Coordinates: ({x}, {y})")
            return create_error_result("PageObjectError", error_msg)

        # Validate coordinates
        if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            error_msg = f"Invalid coordinates: x={x} (type={type(x).__name__}), y={y} (type={type(y).__name__})"
            logger.error(f"❌ {error_msg}")
            logger.error(f"   Element ID: {element_id}")
            return create_error_result("InvalidCoordinatesError", error_msg)

        if x < 0 or y < 0:
            # A page scrolled past the element puts its centre above or left of the view.
            error_msg = "The element is outside the visible page: scroll to it, then call again"
            logger.error(f"❌ {error_msg}")
            logger.error(f"   Element ID: {element_id}")
            logger.error(f"   Coordinates: ({x}, {y})")
            return create_error_result("InvalidCoordinatesError", error_msg)

        # Validate element_id
        if not element_id or not isinstance(element_id, str):
            error_msg = f"Invalid element_id: {element_id} (type={type(element_id).__name__})"
            logger.error(f"❌ {error_msg}")
            return create_error_result("InvalidElementIdError", error_msg)

        if iframe_context and candidate_locator and ">>>" in candidate_locator:
            candidate_locator = await _without_its_frame(page, candidate_locator, iframe_context)

        # bs #72: a call that names no element ships nothing. Blank text counts as
        # none: a blank needle makes validate_semantic_match accept any empty element.
        # (The cascade refuses the one case left: a frame container it discards.)
        # Point-then-prove D4: a pointed target lets the call through only where a later check
        # proves the pick (the identity gate; the verifier for one located element), flag on.
        # The one exception (weekly d21): a value read whose candidate names ONE EMPTY display
        # element goes on, but may ship only from the candidate block (STEP 2 refuses it). When it
        # names nothing at all, the one EMPTY display under the point is the candidate.
        # shortcut: locate-only steps are left to point-then-prove D4, unchanged.
        _empty_named = False
        _candidate_matches = 0  # how many elements the agent's own locator names, when several
        _text_refused = False  # the agent's own locator passed every check but the one of its text
        if not element_data and not (expected_text or "").strip():
            provable = action in IDENTITY_ACTIONS or point_only(
                element_data, expected_text, locate_only, action, is_collection
            )
            if (
                not provable
                or await pointed_target(page, iframe_context, None, False, (x, y)) is None
            ):
                _reads_one = (
                    action in READ_ACTIONS and not locate_only and is_collection is not True
                )
                _empty_named = (
                    _reads_one
                    and bool(candidate_locator)
                    and await empty_named_target(
                        frame_root(page, iframe_context),
                        candidate_locator,
                    )
                )
                if _reads_one and not _empty_named:
                    _address = await empty_point_address(
                        page, iframe_context, candidate_locator, (x, y)
                    )
                    if _address:
                        logger.info(
                            f"   🎯 AN EMPTY DISPLAY UNDER THE POINT: {element_id} at ({x}, {y}) is "
                            f"{_address!r}; candidate {candidate_locator!r} names nothing "
                            f"(signal: no-evidence-empty-point)"
                        )
                        candidate_locator, _empty_named = _address, True
                if not _empty_named:
                    logger.info(
                        f"   ⛔ NO EVIDENCE: {element_id} '{element_description}' at ({x}, {y}), "
                        f"candidate={candidate_locator!r} — no element data and no expected "
                        f"text; refused (signal: no-evidence-refused)"
                    )
                    return create_error_result(
                        "NoElementEvidence",
                        NO_EVIDENCE_ERROR,
                        {"evidence": "none"},
                    )
                logger.info(
                    f"   🎯 NO EVIDENCE BUT AN EMPTY NAMED TARGET: {element_id} "
                    f"'{element_description}' — candidate {candidate_locator!r} names one empty "
                    f"element; only the candidate may ship and only on the verifier's match "
                    f"(signal: no-evidence-empty-named)"
                )
            else:
                logger.info(
                    f"   🎯 NO EVIDENCE BUT A TARGET: {element_id} '{element_description}' at "
                    f"({x}, {y}) — no element data and no expected text, but the point hits an "
                    f"element; continuing (signal: no-evidence-point-target)"
                )

        # ========================================
        # ROW-ANCHOR EXPECTED-TEXT CORRECTION (ASTPP gate q02)
        # ========================================
        # The agent sometimes passes the row anchor datum as expected_text
        # for a per-row control whose own DOM text disagrees — the candidate
        # semantic check and the cascade's text-first step would then both
        # target the anchor CELL. Correct before either runs.
        from browser_service.locators import correct_expected_text_for_row_anchor

        expected_text, _anchor_corrected = correct_expected_text_for_row_anchor(
            expected_text, row_anchor_text, element_data
        )
        if _anchor_corrected:
            logger.info(
                f"   📌 ROW-ANCHOR CORRECTION: expected_text was the anchor datum "
                f"'{row_anchor_text}'; using element's own text '{expected_text}' "
                f"(signal: row-anchor-corrects-expected-text)"
            )

        # E2: a candidate that cannot perform the step, or whose id is a
        # session counter, is parked here while the cascade runs first.
        _fallback_result: Optional[Dict[str, Any]] = None
        _fallback_row_datum: Optional[str] = None
        _step_words = element_description if step_description is None else step_description

        # ========================================
        # STEP 1: Validate Candidate Locator (if provided)
        # ========================================

        if candidate_locator:
            logger.info("")
            logger.info("🔍 VALIDATING CANDIDATE LOCATOR")
            logger.info(f"   Locator: {candidate_locator}")
            logger.info("   Method: Playwright page.locator().count()")
            # Scope candidate validation to the iframe when one is detected.
            # Mirrors the search_context pattern in Step 2 (smart locator path).
            # Without this, page.locator() would search the main frame only,
            # causing silent false-rejection (count==0) or false-acceptance
            # (count==1 matching an unrelated main-frame element with the same selector).
            search_root = frame_root(page, iframe_context)

            try:
                # Validate candidate locator syntax
                if not isinstance(candidate_locator, str) or not candidate_locator.strip():
                    logger.warning(f"⚠️ Invalid candidate locator format: {candidate_locator}")
                    logger.info("🔄 Continuing with smart locator finder...")
                elif not robot_safe(candidate_locator):
                    logger.info(  # bs #60: the agent's string is one Robot would change
                        "   ⚠️ Candidate locator would be changed by Robot Framework — continuing "
                        "with smart locator finder (signal: robot-unsafe-candidate-skipped)"
                    )
                else:
                    # Use shared conversion function from browser_service.locators
                    from browser_service.locators import convert_to_playwright_locator

                    playwright_locator, was_converted = convert_to_playwright_locator(
                        candidate_locator
                    )

                    if was_converted:
                        logger.info(f"   Converted to Playwright format: {playwright_locator}")

                    # DEBUG: Log page state before locator call
                    try:
                        page_url = page.url
                        logger.info(f"   DEBUG: Page URL before locator: {page_url}")
                        logger.info(f"   DEBUG: Locator being used: '{playwright_locator}'")
                    except Exception as debug_e:
                        logger.warning(f"   DEBUG: Could not get page URL: {debug_e}")

                    # Try to validate with Playwright
                    count = await search_root.locator(playwright_locator).count()
                    logger.info(
                        f"   DEBUG: page.locator('{playwright_locator}').count() returned: {count}"
                    )

                    # Log detailed validation results
                    is_unique = count == 1
                    is_valid = count == 1

                    logger.info("   Validation Results:")
                    logger.info(f"      - count: {count}")
                    logger.info(f"      - unique: {is_unique}")
                    logger.info(f"      - valid: {is_valid}")
                    logger.info("      - validated: True")
                    logger.info("      - validation_method: playwright")

                    if count == 1:
                        # Point-then-prove D4: a candidate proven on the pointed element skips
                        # the row-anchor, identity and word checks below; the action fit and
                        # the volatile / positional demotion still run. An unproven one on a
                        # performed step is set aside: the cascade runs, then the exit gate.
                        # §6: when the step names a row, the agent pointed at another row's
                        # control — refused at once, in the exit gate's shape (one retry).
                        _row_named = bool((row_anchor_text or "").strip())
                        _candidate_is_proven, _candidate_unproven = await _candidate_proven(
                            page,
                            iframe_context,
                            playwright_locator,
                            action,
                            element_data,
                            pointed_by_index,
                            (x, y),
                            _row_named,
                        )
                        if _candidate_unproven and _row_named:
                            return create_error_result(
                                "NotPointedElement",
                                _REFUSAL_ERRORS.get(
                                    _candidate_unproven, f"Your locator {_candidate_unproven}."
                                ),
                                {"best_locator": None, "identity_unproven": _candidate_unproven},
                            )
                        # q02 guard: a unique candidate that targets the row
                        # anchor datum itself while the indexed element's own
                        # text disagrees is the anchor CELL, not the row's
                        # control. Reject into the cascade (which row-scopes
                        # correctly) — the semantic check can't stand in when
                        # expected_text is absent.
                        # The string test below cannot tell the anchor cell from a
                        # control that merely sits in the anchor's row (bench q04,
                        # bs #45: `tr:has-text('Smith') a:has-text('edit')` was
                        # rejected and `text="edit" >> nth=0` shipped). So the reject
                        # stands only when the element the candidate lands on itself
                        # carries the anchor; a provable "no" withdraws it.
                        from browser_service.locators import candidate_targets_row_anchor

                        _anchor_norm = " ".join(str(row_anchor_text or "").split())
                        _elem_text_norm = " ".join(
                            str(
                                (element_data or {}).get("textContent")
                                or (element_data or {}).get("text")
                                or ""
                            ).split()
                        )
                        _anchor_reject = bool(
                            not _candidate_is_proven
                            and _anchor_norm
                            and _elem_text_norm
                            and _elem_text_norm != _anchor_norm
                            and candidate_targets_row_anchor(playwright_locator, row_anchor_text)
                        )
                        if _anchor_reject:
                            _carries = await _resolved_element_carries_anchor(
                                search_root, playwright_locator, row_anchor_text
                            )
                            if _carries is False:
                                logger.info(
                                    f"   ↪ ROW-ANCHOR REJECT WITHDRAWN: '{playwright_locator}' "
                                    f"names the anchor '{row_anchor_text}' only as its row "
                                    f"scope — the element it resolves to does not carry it "
                                    f"(signal: row-anchor-scope-not-target)"
                                )
                                _anchor_reject = False
                        if _anchor_reject:
                            logger.info(
                                f"   ⛔ ROW-ANCHOR CANDIDATE REJECT: '{playwright_locator}' "
                                f"targets the anchor datum '{row_anchor_text}' but the "
                                f"element's own text is '{_elem_text_norm}' — continuing "
                                f"with smart locator finder "
                                f"(signal: row-anchor-rejects-candidate)"
                            )

                        # q08 identity guard: read the element the candidate
                        # actually resolves to. Two jobs — reject it when it is
                        # provably not the element the agent indexed, and
                        # describe what we accept instead of what was indexed.
                        # The semantic check cannot stand in here: an <option>
                        # under a <select> can carry exactly the expected text.
                        _resolved_element = None
                        _identity_reason = ""
                        if not _anchor_reject:
                            _resolved_element = await _read_resolved_element(
                                search_root, playwright_locator
                            )
                            _identity_reason = (
                                ""
                                if _candidate_is_proven
                                else _identity_mismatch(element_data, _resolved_element)
                            )
                            # E2a (todomvc u10): the index is the guard's evidence. When the
                            # INDEXED element provably cannot perform the step and the
                            # candidate's element can, the index is the wrong evidence.
                            if _identity_reason and action and not iframe_context:
                                _indexed_misfit = await _indexed_element_misfit(
                                    search_root, element_data, action, expected_text
                                )
                                if _indexed_misfit and not await check_action_fit(
                                    search_root, playwright_locator, action, expected_text
                                ):
                                    logger.info(
                                        f"   ↪ IDENTITY GUARD YIELDS: {_identity_reason}, but the "
                                        f"indexed element {_indexed_misfit} and "
                                        f"'{playwright_locator}' can perform '{action}' "
                                        f"(signal: identity-guard-yields-to-fit)"
                                    )
                                    _identity_reason = ""
                            # K v1 (u07): on a READ step the index, not the
                            # candidate, can be the wrong evidence. Accept only
                            # when one live read proves the candidate is not an
                            # indexed node and is unrelated to the indexed one;
                            # anything uncertain keeps the reject.
                            if (
                                _identity_reason
                                and action in READ_ACTIONS
                                and not iframe_context
                                and browser_session is not None
                            ):
                                _k_start = time.monotonic()
                                _k_facts = await read_identity_facts(
                                    search_root, browser_session, element_data, playwright_locator
                                )
                                _k_ms = (time.monotonic() - _k_start) * 1000.0
                                _k_accept, _k_why = read_step_verdict(_k_facts)
                                if _k_accept:
                                    logger.info(
                                        f"   ↪ READ-STEP IDENTITY ACCEPT: element_id={element_id} "
                                        f"{_identity_reason}, but "
                                        f"'{playwright_locator}' is no indexed node and is unrelated "
                                        f"to the indexed one ({_k_why}); vision point "
                                        f"{vision_point}, used point ({x}, {y}), candidate centre "
                                        f"{_k_facts.candidate_centre if _k_facts else None}, "
                                        f"k_ms={_k_ms:.1f} "
                                        f"(signal: read-step-identity-accept)"
                                    )
                                    _identity_reason = ""
                                else:
                                    logger.info(
                                        f"   ⛔ READ-STEP IDENTITY KEEPS REJECT: element_id={element_id} "
                                        f"{_k_why}, k_ms={_k_ms:.1f} "
                                        f"(signal: read-step-identity-keeps-reject)"
                                    )
                            if _identity_reason:
                                logger.info(
                                    f"   ⛔ CANDIDATE IDENTITY REJECT: '{playwright_locator}' "
                                    f"— {_identity_reason}; continuing with smart locator "
                                    f"finder (signal: candidate-resolves-to-different-element)"
                                )

                        # A group step whose candidate names one item: the group is searched first.
                        _names_one_item = (
                            group_mark is True
                            and is_collection is True
                            and not _names_no_item(playwright_locator)
                        )
                        if _names_one_item:
                            logger.info(
                                f"   ⛔ CANDIDATE NAMES ONE ITEM: '{playwright_locator}' for a step "
                                f"the plan calls a group — continuing with smart locator finder "
                                f"(signal: group-candidate-one-item)"
                            )

                        # Close the "unique but semantically wrong" hole (probe 06).
                        # Validate the RESOLVED element — what playwright_locator actually
                        # resolves to on the page — not the intended element from element_data
                        # (audit Issue 2b). Guard with expected_text so we accept on uniqueness
                        # alone when no semantic hint is available (audit Issue 5).
                        _semantic_ok = (
                            not _anchor_reject
                            and not _identity_reason
                            and not _candidate_unproven
                            and not _names_one_item
                        )
                        if _semantic_ok and expected_text and not _candidate_is_proven:
                            from browser_service.locators import validate_semantic_match

                            # accept_empty_interactive (q05 guard i): a unique
                            # candidate with an EMPTY semantic surface cannot
                            # contradict expected_text — the agent sometimes
                            # attaches the label's text to a surface-less input
                            # (broken <label for=>), and the veto killed the
                            # correct locator. Opt-in here only.
                            _semantic_ok, _observed = await validate_semantic_match(
                                expected_text,
                                page=search_root,
                                locator=playwright_locator,
                                accept_empty_interactive=True,
                            )
                            if not _semantic_ok:
                                _text_refused = True
                                logger.info(
                                    f"⚠️ Candidate locator UNIQUE but semantically wrong "
                                    f"(expected={expected_text!r}, observed={_observed!r}); "
                                    f"falling through to smart locator finder."
                                )

                        _candidate_misfit = ""
                        if _semantic_ok and action:
                            _candidate_misfit = await check_action_fit(
                                search_root, playwright_locator, action, expected_text
                            )

                        if _semantic_ok:
                            # Candidate is valid, unique, and semantically correct.
                            # Use the converted locator for Browser Library compatibility.
                            final_locator = playwright_locator
                            if _candidate_is_proven and is_collection is not True:
                                final_locator = await _by_whole_name(search_root, final_locator)

                            logger.info("")
                            logger.info(f"{'=' * 80}")
                            logger.info(
                                "✅ CANDIDATE LOCATOR IS UNIQUE AND SEMANTIC MATCH - Using directly!"
                            )
                            logger.info(f"{'=' * 80}")
                            logger.info("   Skipping the cascade (not needed)")
                            logger.info(f"   Original: {candidate_locator}")
                            if was_converted:
                                logger.info(
                                    f"   Converted: {final_locator} (Browser Library compatible)"
                                )
                            logger.info("   Type: candidate")
                            logger.info("   Priority: 0 (agent-provided)")
                            logger.info(f"{'=' * 80}")
                            logger.info("")

                            # Describe the element being RETURNED. The identity
                            # gate above has already rejected anything provably
                            # different, so the resolved read is both safe and
                            # fresher than element_data (q08 / E1).
                            _describes = _resolved_element or element_data
                            _info_source = (
                                "candidate_resolved_element"
                                if _resolved_element
                                else "candidate_element_data"
                            )

                            # Extract element metadata from DOM data
                            elem_tag = ""
                            elem_has_text = False
                            elem_data_available = bool(element_data)
                            if _describes:
                                elem_tag = (_describes.get("tagName") or "").lower()
                                text_content = _describes.get("textContent", "") or _describes.get(
                                    "text", ""
                                )
                                elem_has_text = bool(text_content and text_content.strip())

                            # Acceptance unchanged (a volatile candidate that
                            # falls through could end in found=false, which
                            # must not rise) — but the payload reports the
                            # tier honestly so nlrf can warn or heal (E1).
                            candidate_stability = classify_locator(final_locator)
                            if candidate_stability != "stable":
                                logger.warning(
                                    f"   ⚠️ Agent-provided candidate is {candidate_stability}: "
                                    f"{final_locator} — accepted, reported for healing"
                                )

                            # E1 (Option B): the accept must not starve the
                            # composer/idiom routing downstream — copy the DOM
                            # evidence and stamp Tier-0 verdicts.
                            candidate_stamp = _candidate_tier0_stamp(
                                _describes, element_description
                            )
                            if candidate_stamp:
                                logger.info(f"   🏷️ Candidate Tier-0 stamp: {candidate_stamp}")

                            candidate_result = {
                                **candidate_stamp,
                                "element_id": element_id,
                                "description": element_description,
                                "found": True,
                                "best_locator": final_locator,  # Use converted locator
                                "stability": candidate_stability,
                                "all_locators": [
                                    {
                                        "type": "candidate",
                                        "locator": final_locator,  # Use converted locator
                                        "priority": 0,
                                        "strategy": "Agent-provided candidate (converted for Browser Library)"
                                        if was_converted
                                        else "Agent-provided candidate",
                                        "count": count,
                                        "unique": True,
                                        "valid": True,
                                        "validated": True,
                                        "validation_method": "playwright",
                                        "stability": candidate_stability,
                                    }
                                ],
                                "element_info": _candidate_element_info(_describes, _info_source),
                                "coordinates": {"x": x, "y": y},
                                "validation_summary": {
                                    "total_generated": 1,
                                    "valid": 1,
                                    "unique": 1,
                                    "validated": 1,
                                    "not_found": 0,
                                    "not_unique": 0,
                                    "errors": 0,
                                    "best_type": "candidate",
                                    "best_strategy": "Agent-provided candidate",
                                    "validation_method": "playwright",
                                },
                                # Add validation data at result level
                                "validated": True,
                                "count": count,
                                "unique": True,
                                "valid": True,
                                "validation_method": "playwright",
                                # Per-element approach metrics for pattern analysis
                                "approach_metrics": {
                                    "locator_approach": "actions_candidate",
                                    "fallback_depth": 0,  # Best case - candidate worked
                                    "success": True,
                                    "element_tag": elem_tag,
                                    "has_id": _locator_has_id(final_locator),
                                    "has_text_content": elem_has_text,
                                    "element_data_available": elem_data_available,
                                    "is_collection": is_collection is True,
                                    "is_in_iframe": bool(iframe_context),
                                },
                            }
                            if _empty_named:  # the element verifier must match it (bs #72)
                                candidate_result["empty_named_read"] = True
                            # E2a/E2c (flag on only): a candidate that cannot perform
                            # the step, or whose id is a session counter, is kept only
                            # as the last resort — the cascade runs first.
                            _demote_reason = _candidate_misfit or (
                                f"candidate is {candidate_stability}"
                                if action and candidate_stability == VOLATILE
                                else ""
                            )
                            _row_datum: Optional[str] = None
                            if not _demote_reason and action and is_collection is not True:
                                # bs #61: a positional candidate that skips the row the step names
                                _row_datum = unanchored_row_datum(
                                    final_locator, element_description
                                )
                                if _row_datum:
                                    _demote_reason = (
                                        f"positional candidate does not name the row '{_row_datum}' "
                                        f"the step names"
                                    )
                            if not _demote_reason:
                                candidate_result = await _named_not_placed(
                                    candidate_result,
                                    _step_words,
                                    expected_text,
                                    action,
                                    search_root,
                                    iframe_context,
                                    row_anchor_text,
                                )
                                _accepted = await apply_read_target_policy(
                                    search_root,
                                    candidate_result,
                                    action,
                                    expected_text,
                                    iframe_context,
                                    element_data=element_data,
                                    point=vision_point or (x, y),
                                    pixel_point=pixel_point,
                                    locate_only=locate_only,
                                    words=_step_words,
                                    row_anchor_text=row_anchor_text,
                                )
                                await _refresh_read_address_info(_accepted, search_root)
                                await _stamp_resolved_tag(
                                    _accepted, search_root, element_data, iframe_context
                                )
                                return _accepted
                            logger.info(
                                f"   ↪ CANDIDATE DEMOTED: '{final_locator}' — {_demote_reason}; "
                                f"running the cascade first, candidate kept as last resort "
                                f"(signal: candidate-demoted)"
                            )
                            if _candidate_misfit:
                                candidate_result["action_fit"] = "misfit"
                                candidate_result["action_fit_reason"] = _candidate_misfit
                            _fallback_result = candidate_result
                            _fallback_row_datum = _row_datum
                    elif count > 1 and is_collection:
                        # A COLLECTION request asked for many, so many matches
                        # is the answer — not a failure. Rejecting the agent's
                        # own address here is what forced the traversal to
                        # return an ANCESTOR of the indexed element (`ol > li`
                        # for an indexed <a>), leaving the assembler to invent
                        # an unvalidated child selector to get back down. Both
                        # captured collection failures start there:
                        #   31a66a98  Get Attribute <li> title -> AttributeError
                        #   q06 rep2  tbody tr -> div[role=gridcell] -> timeout
                        #
                        # The unique path's identity guard cannot stand in: its
                        # read raises strict mode on a many-match locator and
                        # returns None, which means "unknown -> accept". Read
                        # the FIRST match instead and apply the same provable
                        # tag/id comparison. First match only, matching that
                        # guard's strength — a collection may legitimately mix
                        # element kinds, and over-rejecting costs a good
                        # locator.
                        #
                        # TAG ONLY. The id half of the comparison is unsound
                        # here: the read is pinned to .nth(0) while the agent
                        # indexes whichever member it clicked, and a keyed
                        # list's members carry distinct ids by construction.
                        _first = await _read_resolved_element(
                            search_root, playwright_locator, first_only=True
                        )
                        _collection_reason = _identity_mismatch(
                            element_data, _first, compare_id=False
                        )
                        if _collection_reason:
                            logger.info(
                                f"   ⛔ COLLECTION CANDIDATE IDENTITY REJECT: "
                                f"'{playwright_locator}' — {_collection_reason}; continuing "
                                f"with smart locator finder (signal: "
                                f"collection-candidate-resolves-to-different-element)"
                            )
                        else:
                            final_locator = playwright_locator
                            logger.info(
                                f"   ✅ COLLECTION CANDIDATE ACCEPTED: '{final_locator}' "
                                f"matches {count} elements and resolves to the indexed "
                                f"element (signal: collection-candidate-accepted)"
                            )
                            _describes = _first or element_data
                            _info_source = (
                                "candidate_resolved_element" if _first else "candidate_element_data"
                            )
                            elem_tag = ""
                            elem_has_text = False
                            if _describes:
                                elem_tag = (_describes.get("tagName") or "").lower()
                                _text = _describes.get("textContent", "") or _describes.get(
                                    "text", ""
                                )
                                elem_has_text = bool(_text and _text.strip())
                            collection_stability = classify_locator(final_locator)
                            _collection_result = {
                                # element_type LAST-writes 'collection': nlrf
                                # routes the assembler's FOR-loop block on it
                                # (tasks._needs_loop). Without it a
                                # single-element keyword gets pointed at a
                                # many-match locator and Browser raises strict
                                # mode at run time, which --dryrun cannot see.
                                **_candidate_tier0_stamp(_describes, element_description),
                                "element_type": "collection",
                                "element_id": element_id,
                                "description": element_description,
                                "found": True,
                                "best_locator": final_locator,
                                "stability": collection_stability,
                                "all_locators": [
                                    {
                                        "type": "collection",
                                        "locator": final_locator,
                                        "priority": 0,
                                        "strategy": "Agent-provided collection candidate",
                                        "count": count,
                                        "unique": False,
                                        "valid": True,
                                        "validated": True,
                                        "validation_method": "playwright",
                                        "stability": collection_stability,
                                    }
                                ],
                                "element_info": _candidate_element_info(_describes, _info_source),
                                "coordinates": {"x": x, "y": y},
                                "validation_summary": {
                                    "total_generated": 1,
                                    "valid": 1,
                                    "unique": 0,
                                    "validated": 1,
                                    "not_found": 0,
                                    "not_unique": 1,
                                    "errors": 0,
                                    "best_type": "collection",
                                    "best_strategy": "Agent-provided collection candidate",
                                    "validation_method": "playwright",
                                },
                                "validated": True,
                                "count": count,
                                "unique": False,
                                "valid": True,
                                "validation_method": "playwright",
                                "approach_metrics": {
                                    "locator_approach": "actions_candidate_collection",
                                    "fallback_depth": 0,
                                    "success": True,
                                    "element_tag": elem_tag,
                                    "has_id": _locator_has_id(final_locator),
                                    "has_text_content": elem_has_text,
                                    "element_data_available": bool(element_data),
                                    "is_collection": True,
                                    "is_in_iframe": bool(iframe_context),
                                },
                            }
                            await _stamp_resolved_tag(
                                _collection_result, search_root, element_data, iframe_context
                            )
                            return _collection_result
                    elif count > 1:
                        _candidate_matches = count
                        logger.info(f"   ⚠️ Candidate locator NOT UNIQUE (matches {count} elements)")
                        logger.info(
                            "   🔄 Continuing with smart locator finder to find unique locator..."
                        )
                    else:  # count == 0
                        logger.info("   ⚠️ Candidate locator NOT FOUND (matches 0 elements)")
                        logger.info(
                            "   🔄 Continuing with smart locator finder to find valid locator..."
                        )

            except ValueError as e:
                # Invalid locator syntax
                logger.warning(f"⚠️ Candidate locator has invalid syntax: {e}")
                logger.warning(f"   Locator: {candidate_locator}")
                logger.info("🔄 Continuing with smart locator finder...")

            except asyncio.TimeoutError as e:
                # Playwright timeout during validation
                logger.warning(f"⚠️ Candidate locator validation timed out: {e}")
                logger.warning(f"   Locator: {candidate_locator}")
                logger.info("🔄 Continuing with smart locator finder...")

            except RuntimeError as e:
                # Playwright runtime errors (including invalid CSS selectors)
                error_str = str(e).lower()
                if "not a valid selector" in error_str or "invalid selector" in error_str:
                    logger.warning(f"⚠️ Candidate locator has invalid CSS syntax: {e}")
                    logger.warning(f"   Locator: {candidate_locator}")
                    logger.warning("   Note: This often happens with numeric IDs (e.g., #123)")
                    logger.info(
                        "🔄 Continuing with smart locator finder (will use [id='...'] syntax)..."
                    )
                else:
                    logger.warning(f"⚠️ Candidate locator validation failed with RuntimeError: {e}")
                    logger.warning(f"   Locator: {candidate_locator}")
                    logger.info("🔄 Continuing with smart locator finder...")

            except Exception as e:
                # Generic error during candidate validation
                logger.warning(f"⚠️ Candidate locator validation failed: {type(e).__name__}: {e}")
                logger.warning(f"   Locator: {candidate_locator}")
                logger.info("🔄 Continuing with smart locator finder...")

        if _empty_named:  # the cascade would ship whatever lies under the point
            logger.info(
                f"   ⛔ NO EVIDENCE: {element_id} — the empty named candidate did not ship; "
                f"the cascade is not run (signal: no-evidence-empty-named-not-shipped)"
            )
            return create_error_result("NoElementEvidence", NO_EVIDENCE_ERROR, {"evidence": "none"})

        # ========================================
        # STEP 2: Call Smart Locator Finder
        # ========================================

        logger.info("🔍 Calling smart_locator_finder...")

        # Import smart_locator_finder from browser_service.locators
        try:
            from browser_service.locators import find_unique_locator_at_coordinates
        except ImportError as e:
            error_msg = f"Failed to import smart_locator from browser_service.locators: {e}"
            logger.error(f"❌ {error_msg}")
            logger.error(f"   Element ID: {element_id}")
            logger.error("   This is a critical error - smart_locator module is required")
            return create_error_result("ImportError", error_msg)

        # Call smart locator finder with timeout protection
        try:
            # Create search context based on iframe detection
            # If element is inside an iframe, use frame_locator for all searches
            if iframe_context:
                logger.info(f"🖼️ Creating frame context: page.frame_locator('{iframe_context}')")
                search_context = frame_root(page, iframe_context)
            else:
                search_context = page

            # Per-element latency telemetry (bench harness). The timer line is
            # emitted on the timeout path too, so every element yields a sample.
            _locator_timer_start = time.monotonic()

            # The number and the words name two elements: the field is not searched by its own
            # attributes, so only what shows the words can be found.
            _shown = ""
            if is_collection is not True:
                try:
                    _kind = classify_element_type(
                        element_data or {},
                        element_description,
                        vision_type_hint=vision_type_hint,
                        vision_framework_hint=vision_framework_hint,
                    ).primary_type
                    _shown = await asyncio.wait_for(
                        _other_words_shown(
                            search_context, element_data, expected_text or "", action, _kind
                        ),
                        timeout=custom_action_timeout,
                    )
                except Exception as e:
                    logger.info(f"   The field's own words could not be read: {type(e).__name__}")
            _other_words = ""
            if _shown:
                _shown, _sent = (" ".join(t.split())[:40] for t in (_shown, expected_text or ""))
                _other_words = (
                    f"The field you pointed at shows {_shown!r}, not {_sent!r}. Point at the element "
                    f"that shows {_sent!r}, or send the field's own words if you mean the field"
                )
                logger.info(
                    f"   ⛔ OTHER WORDS: {element_id}: the pointed field shows {_shown!r}, the call says "
                    f"{_sent!r}; searching the words only (signal: field-shows-other-words)"
                )

            async def _search(cascade_action: Optional[str], skip_step0: bool) -> Dict[str, Any]:
                return await asyncio.wait_for(
                    find_unique_locator_at_coordinates(
                        page=page,
                        search_context=search_context,  # Either page or frame_locator
                        iframe_context=iframe_context,  # For composite locator generation
                        x=x,
                        y=y,
                        element_id=element_id,
                        element_description=element_description,
                        expected_text=expected_text,  # Pass expected_text for semantic validation
                        element_data=element_data,  # Pass element attributes from browser-use DOM
                        is_collection=is_collection,  # Collection flag for multi-element detection
                        vision_type_hint=vision_type_hint,  # LLM's visual classification (1 of 2)
                        vision_framework_hint=vision_framework_hint,  # LLM's framework guess
                        row_anchor_text=row_anchor_text,  # Row-scoped rescue (G1)
                        action=cascade_action,  # E2 fitness rule; None = today's cascade
                        # the second pass below, or a field that shows other words
                        skip_element_data_step=skip_step0 or bool(_other_words),
                        group_mark=group_mark,  # False: the description's words do not vote
                        performed=action in PERFORMED_ACTIONS,
                        step_action=action,
                        by_index=pointed_by_index,
                        locate_only=locate_only,
                        other_words=bool(_other_words),
                        agent_point=agent_point,
                    ),
                    timeout=custom_action_timeout,
                )

            async def _acts_the_same(new: Dict[str, Any], step0: Dict[str, Any]) -> bool:
                best, old = new["best_locator"], strip_frame(step0["best_locator"], iframe_context)
                try:
                    target = await search_context.locator(old).element_handle(timeout=1000)
                except Exception:
                    return False
                landed, _ = await proven(page, iframe_context, best, target, False)
                return landed or await sole_content(
                    page, iframe_context, best, target, agent_point, row_anchor_text
                )

            async def _run_cascade(cascade_action: Optional[str]) -> Dict[str, Any]:
                result = await _search(cascade_action, False)
                # d23: a volatile STEP 0 answer gets one more search without STEP 0, under its own
                # budget. A read's text search would return the value-holding locator (bs #31), and
                # with action None a read cannot be recognised, so both keep today's answer. A step that
                # only waits for a named element reads no value: what holds the words will do, as for a click.
                label = expected_text if _named_by_label(_step_words, expected_text) else None
                if (
                    action
                    and is_collection is not True
                    and (action not in READ_ACTIONS or (locate_only and label))
                ):
                    result = await _settle_volatile_step0(
                        result,
                        lambda: _search(cascade_action, True),
                        "click" if locate_only else action,
                        search_context,
                        iframe_context,
                        label,
                        _acts_the_same,
                    )
                result.pop("step0_volatile", None)
                result.pop("step0_place", None)
                return result

            try:
                result = await _run_cascade(action)
            except asyncio.TimeoutError:
                if not action:
                    raise
                logger.warning(
                    "   ⏱️ Fit-mode cascade timed out — trying today's cascade "
                    "(signal: action-fit-timeout)"
                )
                result = {"found": False, "error": "fit-mode cascade timed out"}
            except Exception as e:
                # E2: a parked candidate must survive a cascade that raises — today
                # it would have been returned before any cascade ran. Without one,
                # re-raise into today's handlers below.
                if _fallback_result is None:
                    raise
                logger.warning(
                    f"   ⚠️ Fit-mode cascade raised {type(e).__name__}: {e} — keeping the "
                    f"agent's candidate (signal: action-fit-error)",
                    exc_info=True,
                )
                result = {"found": False, "error": f"fit-mode cascade raised {type(e).__name__}"}
            if action:
                result = await _settle_action_fit(
                    result,
                    _fallback_result,
                    _run_cascade,
                    action,
                    search_context,
                    iframe_context,
                    row_datum=_fallback_row_datum,
                    expected_text=expected_text,
                )
                result = await _named_not_placed(
                    result,
                    _step_words,
                    expected_text,
                    action,
                    search_context,
                    iframe_context,
                    row_anchor_text,
                )
                result = await apply_read_target_policy(
                    search_context,
                    result,
                    action,
                    expected_text,
                    iframe_context,
                    element_data=element_data,
                    point=vision_point or (x, y),
                    pixel_point=pixel_point,
                    locate_only=locate_only,
                    words=_step_words,
                    row_anchor_text=row_anchor_text,
                )
                await _refresh_read_address_info(result, search_context)
            result = _refuse_one_element_for_group(
                result,
                is_collection,
                row_anchor_text,
                element_description,
                group_mark,
                iframe_context,
                sent_flag,
            )
            if _candidate_matches and not result.get("found"):
                many = many_matches_error(_candidate_matches, action in PERFORMED_ACTIONS)
                result["error"] = (
                    f"Your candidate_locator: {many}. {result.get('error') or ''}"
                ).strip()
            if _other_words and result.get("found"):
                result["other_words"] = _other_words  # for the identity gate's reply
            elif _other_words and not result.get("read_address_unconfirmed"):  # that says it too
                result["error"] = _other_words
                result["shows_other_words"] = (
                    True  # registration.py may look for the text the agent named
                )

            if _text_refused:  # registration: its verifier may still be asked about it
                result["candidate_text_refused"] = True

            duration_ms = (time.monotonic() - _locator_timer_start) * 1000.0
            logger.info(
                f"LOCATOR_TIMER element_id={element_id} "
                f"duration_ms={duration_ms:.1f} found={bool(result.get('found'))}"
            )
            # Only enrich an EXISTING approach_metrics dict — failure results may
            # not carry one, and inventing it here would corrupt pattern analysis.
            if isinstance(result.get("approach_metrics"), dict):
                result["approach_metrics"]["duration_ms"] = round(duration_ms, 1)
            # D v1: after LOCATOR_TIMER, so duration_ms stays comparable to baselines.
            await _stamp_resolved_tag(result, search_context, element_data, iframe_context)

            # Log the result with detailed information
            if result.get("found"):
                _log_success_result(element_id, result)
            else:
                _log_failure_result(element_id, element_description, x, y, result)

            return result

        except asyncio.TimeoutError:
            duration_ms = (time.monotonic() - _locator_timer_start) * 1000.0
            logger.info(
                f"LOCATOR_TIMER element_id={element_id} duration_ms={duration_ms:.1f} found=False"
            )
            # Handle timeout gracefully
            timeout_msg = f"Smart locator finder timed out after {custom_action_timeout} seconds"
            logger.error(f"⏱️ {timeout_msg}")
            logger.error(f"   Element ID: {element_id}")
            logger.error(f"   Description: {element_description}")
            logger.error(f"   Coordinates: ({x}, {y})")
            logger.error("   This may indicate a complex page or slow network")

            return create_error_result(
                "TimeoutError", timeout_msg, {"timeout_seconds": custom_action_timeout}
            )

        except asyncio.CancelledError:
            # Task was cancelled (e.g., browser closed)
            cancel_msg = "Smart locator finder was cancelled (browser may have closed)"
            logger.error(f"🚫 {cancel_msg}")
            logger.error(f"   Element ID: {element_id}")
            logger.error(f"   Coordinates: ({x}, {y})")

            return create_error_result("CancelledError", cancel_msg)

        except RuntimeError as e:
            # Runtime errors (e.g., event loop issues, browser closed)
            runtime_msg = f"Runtime error in smart locator finder: {str(e)}"
            logger.error(f"❌ {runtime_msg}")
            logger.error(f"   Element ID: {element_id}")
            logger.error(f"   Coordinates: ({x}, {y})")
            logger.error("   This may indicate the browser was closed or the page navigated away")
            logger.error("   Stack trace:", exc_info=True)

            return create_error_result("RuntimeError", runtime_msg)

        except Exception as e:
            # Catch any other errors from smart_locator_finder
            finder_error_msg = f"Smart locator finder raised {type(e).__name__}: {str(e)}"
            logger.error(f"❌ {finder_error_msg}")
            logger.error(f"   Element ID: {element_id}")
            logger.error(f"   Coordinates: ({x}, {y})")
            logger.error("   Stack trace:", exc_info=True)

            return create_error_result(type(e).__name__, finder_error_msg)

    except asyncio.TimeoutError:
        # Top-level timeout (shouldn't happen, but handle it)
        timeout_msg = "Custom action timed out at top level"
        logger.error(f"⏱️ {timeout_msg}")
        logger.error(f"   Element ID: {element_id}")
        logger.error(f"   Coordinates: ({x}, {y})")

        return create_error_result("TimeoutError", timeout_msg)

    except asyncio.CancelledError:
        # Top-level cancellation
        cancel_msg = "Custom action was cancelled"
        logger.error(f"🚫 {cancel_msg}")
        logger.error(f"   Element ID: {element_id}")
        logger.error(f"   Coordinates: ({x}, {y})")

        return create_error_result("CancelledError", cancel_msg)

    except KeyboardInterrupt:
        # User interrupted execution
        interrupt_msg = "Custom action interrupted by user"
        logger.error(f"⚠️ {interrupt_msg}")
        logger.error(f"   Element ID: {element_id}")

        return create_error_result("KeyboardInterrupt", interrupt_msg)

    except Exception as e:
        # Catch-all for any unexpected errors
        error_msg = f"Unexpected error in find_unique_locator_action: {type(e).__name__}: {str(e)}"
        logger.error(f"❌ {error_msg}")
        logger.error(f"   Element ID: {element_id}")
        logger.error(f"   Description: {element_description}")
        logger.error(f"   Coordinates: ({x}, {y})")
        if candidate_locator:
            logger.error(f"   Candidate locator: {candidate_locator}")
        logger.error("   Stack trace:", exc_info=True)

        return create_error_result(type(e).__name__, error_msg)
