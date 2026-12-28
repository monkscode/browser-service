"""
Locator stability scoring (Task 10, E1).

The pipeline validates candidates against the live page ("unique right
now"); the generated Robot test runs in a fresh browser session, minutes
to months later.  This module scores locator raw material for the gap
between those two moments:

- ``stable``     — hand-authored ids/names/classes and test attributes;
                   expected to survive a fresh session.
- ``volatile``   — session-generated values: framework id counters
                   (``ext-gen1042``, ``ember472``, ``tomselect-2``, ...),
                   UUID/hash shapes, timestamp/counter suffixes.  Valid at
                   discovery, dead on the next page load.
- ``positional`` — locators that encode today's DOM order (``>> nth=``,
                   ``:nth-child()``, numeric XPath predicates, ordinal
                   group indexes).  Worse than volatile: on reorder they
                   silently hit a *different* element instead of failing.

Scoring rules are deliberately conservative — evidence from the
2026-07-06 log/bench audit:

- Bare all-digit ids stay ``stable``: ``id=880667900`` is GitHub's repo
  database id and passed bench q01 3/3 in fresh RF sessions.  Digit-heavy
  does not mean session-volatile (narrowed from the analysis doc's
  >=40%-digit rule, which would have demoted the most-used id in our logs).
- Short ordinal suffixes stay ``stable``: ``dt-search-0`` (DataTables,
  24+ emissions, never failed) is deterministic per page.
- ``tomselect-N`` is ``volatile``: the original production incident
  (35 log hits); its hard-coded suppression in handlers/dropdown.py
  folds into this scorer.
- bs #58 (ENABLE_ACTION_FIT): framework counters are found in ANY segment
  of a value (``mainForm:j_idt45``, ``app---__component0---main--__button3``);
  each family's generator was read from its own source (2026-11-05
  evaluation).  ``segments=False`` keeps today's verdicts for the read gate
  (its tokens are unchanged).  Stated limits: the React colon form is
  start-only (hand-written ``a:b:c`` ids), ``__section2`` and ``user_pr_id_3``
  over-flag, Mojarra's negative-hash ``j_id-123`` and escaped ``#a\\:j_idt1``
  locators are not matched.
- Ids a machine makes anew (``has_machine_id``): a ULID anywhere in a value
  (one product was ``product-01MAWAJ82NQ056C5DDQMNRMWM8`` at 00:48 and
  ``product-01MAWE00ZZY35T0YANFFDH1RQ7`` at 01:22, 2026-12-28) and 8 or more
  random hex signs after a separator (``search-main-943697de``).

Consumers: STEP-0/STEP-3 candidate ordering in smart_locator.py, the
PHASE-2 re-ranker and priority forcer in tasks/workflow.py, handler
result assembly, and the ``stability`` result-payload field read by
nlrf (warnings, healing).

Depends on:
    - browser_service.config (read lazily, only for the ENABLE_ACTION_FIT gate)
"""

import re
from typing import Tuple

STABLE = "stable"
VOLATILE = "volatile"
POSITIONAL = "positional"

# Framework-generated id shapes.  Each pattern is anchored at the start of
# the value and requires the generated shape (prefix + counter), so
# hand-authored ids that merely share a prefix ("mat-icon-button",
# "embermail") are not flagged.  Two exceptions are prefix-only on
# purpose: select2- and radix- generated values embed random or
# per-instance segments with no counter to key on, so the whole prefix
# family is flagged.  That over-flags structural classes like
# "select2-selection" — acceptable, because volatile only demotes
# ordering, while under-flagging would emit a session-dead id as stable.
_FRAMEWORK_ID_PATTERNS = (
    re.compile(r"ext-gen\d+"),  # ExtJS generated element
    re.compile(r"ext-comp-\d+"),  # ExtJS component
    re.compile(r"ember\d+"),  # Ember view id
    re.compile(r"mat-[a-z][a-z-]*-\d+"),  # Angular Material (mat-input-5)
    re.compile(r"select2-"),  # Select2 (random middle segments)
    re.compile(r"gwt-uid-\d+"),  # GWT
    re.compile(r"tomselect-\d+"),  # Tom Select init-order counter
    re.compile(r"cke_\d+"),  # CKEditor 4 init-order counter (G6);
    # name-derived cke_editor1 /
    # cke_wysiwyg_frame stay stable
    re.compile(r"radix-"),  # Radix UI generated id
    re.compile(r":r[0-9a-z]+:"),  # React useId
)

# E2c (ENABLE_ACTION_FIT): instance counters the base list misses. Same
# anchoring rule as above; headlessui- is prefix-only for the radix reason.
# react-select-3-option-1 (unseen-site probe u11) was scored stable and at
# runtime resolved to a different, aria-disabled option.
_EXTENDED_FRAMEWORK_ID_PATTERNS = (
    re.compile(r"react-select-\d+"),  # react-select instance counter
    re.compile(r"mui-\d+"),  # MUI useId fallback
    re.compile(r"headlessui-"),  # Headless UI generated id
    re.compile(r"downshift-\d+"),  # Downshift instance counter
)

# bs #58: framework counters searched in every SEGMENT of a value, not only at its start. JSF nests them in
# naming containers (mainForm:j_idt45), UI5 in view / component prefixes (app---__component0---main--__button3).
# Each family's generator was read from its own source (2026-11-05 evaluation, bench/private/bs58/eval/t2/RESULT.md).
_SEG = r"(?<![A-Za-z0-9])"
_SEGMENT_ID_PATTERNS = tuple(
    re.compile(p)
    for p in (
        _SEG + r"j_id(?:t\d+|\d+)",  # JSF Mojarra
        _SEG + r"j_id(?:_[0-9a-z]+|__(?:v|rd)_\d+)",  # JSF MyFaces
        # SAP UI5 (__button0, -__clone3); bounded so it is linear — the unbounded *? took 3.0 s on a 30k-char value
        # (stress test F3); same verdicts on 2,990 values
        r"(?<![A-Za-z0-9_])__[a-z][a-z0-9_.:]{0,40}?\d(?![A-Za-z0-9])",
        _SEG + r"__BVID__\d+",  # Bootstrap-Vue
        _SEG + r"rc_select_\d+",  # Ant Design select (rc-select 14)
        _SEG + r"rc-tabs-\d+-",  # Ant Design tabs
        _SEG + r"pr_id_\d+",  # PrimeReact / PrimeNG < 16.9
        _SEG + r"pn_id_\d+",  # PrimeNG >= 16.9
        _SEG + r"pv_id_\d+",  # PrimeVue
        _SEG + r"el-id-\d+-\d+",  # Element Plus
        _SEG
        + r"cdk-(?:overlay|dialog|accordion-child|drop-list|option|listbox|menu|stepper|describedby-message)"
        r"-[a-z-]{0,40}\d+",  # Angular CDK; bounded so it is linear, like UI5
        _SEG + r"ui-id-\d+",  # jQuery UI
        r"^:[rR][0-9a-z]+:",  # React 18 / 19.0 useId, client (:r1:) and server (:R1:); start only — searched
        # anywhere it flags hand-written JSF segments (mainForm:results:save, form:row1:name), plan check 2026-11-05
        r"«[rR][0-9a-z]+»",  # React 19.1 useId
        _SEG + r"_[rR]_[0-9a-z]+_(?![A-Za-z0-9])",  # React 19.2 useId
        # a separator, then 12+ hex holding a digit (also flags a 12+-digit decimal run mid-value, as
        # _DIGIT_SUFFIX_RE does at the end)
        r"(?<=[-_:.])(?=[0-9a-fA-F]*\d)[0-9a-fA-F]{12,}(?![0-9A-Za-z])",
    )
)

# An id a machine makes anew, in one letter case: a ULID (26 signs, no I L O U; the first two are "01" until 2039), or
# after a separator 8+ hex signs that mix digits and letters. "item-12345678", "facade" and a word with a number behind
# it ("news-feed2020") are none.
_MACHINE_ID_RE = re.compile(
    r"(?<![0-9A-Z])01(?=[0-9]*[A-Z])[0-9A-HJKMNP-TV-Z]{24}(?![0-9A-Za-z])"
    r"|(?<![0-9a-z])01(?=[0-9]*[a-z])[0-9a-hjkmnp-tv-z]{24}(?![0-9A-Za-z])"
    r"|(?<=[-_:.])(?=[0-9]*[a-fA-F])(?=[a-fA-F]*[0-9])(?![a-fA-F]{4,}[0-9]+(?![0-9A-Za-z]))"
    r"(?:[0-9a-f]{8,}|[0-9A-F]{8,})(?![0-9A-Za-z])"
)


# A text a locator matches on: an order number that the page shows is a name, not an id made anew.
_TEXT_PART_RE = re.compile(
    r"(?:text|normalize-space|contains\(\.|role=\w+\[name)[^\"'\[\]>@]{0,12}(?:\"[^\"]*\"|'[^']*')"
    r"|(?:^|>>\s*)text=(?![\"'])[^>]*"
)


def has_machine_id(value: str) -> bool:
    """True when a value, or a whole locator outside the texts it matches on, holds an id a machine makes anew."""
    return _extended_rules() and bool(_MACHINE_ID_RE.search(_TEXT_PART_RE.sub("", value or "")))


# E2c: visible text longer than this is content, not a label (a product
# name, a headline). Corpus read locators embedding a >=40-char literal
# passed 0 of 4 (2026-09-15 evaluation).
LONG_TEXT_CHARS = 40

_UUID_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}"
    r"-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
# Long pure-hex value with at least one digit (md5/sha fragments, cache
# busters).  The digit requirement keeps ordinary long words out.
_HEX_HASH_RE = re.compile(r"(?=[0-9a-fA-F]*\d)[0-9a-fA-F]{16,}$")

# Word-like prefix glued to a >=4-digit tail: timestamps and counters
# ("field-1749283746", "session_1699999999").  A bare all-digit value has
# no \D and never matches — that is the narrowed digit rule.
_DIGIT_SUFFIX_RE = re.compile(r".*\D\d{4,}$")

# Attribute NAMES generated per build: Vue's scoped-style attribute
# data-v-<8 hex> is a hash of the component and changes when the component
# changes (vuejs.org 2026-10-04: a child component's root carries its
# parent's hash and its own).
_VOLATILE_ATTR_NAME_RE = re.compile(r"data-v-[0-9a-f]{8}")


def is_volatile_attr_name(name: str) -> bool:
    """True for an attribute NAME a build generates (Vue's scoped data-v-<8 hex>)."""
    return bool(_VOLATILE_ATTR_NAME_RE.fullmatch(name or ""))


# Words of a step that name a place: "the first shirt", "the 3rd card".
PLACE_WORDS = r"\b(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|last|\d+(?:st|nd|rd|th))"

# --- positional locator shapes -------------------------------------------
_NTH_ENGINE_RE = re.compile(r">>\s*nth=")  # Playwright nth engine
_NTH_CSS_RE = re.compile(r":nth-(?:child|of-type)\(")  # CSS structural
_XPATH_GROUP_INDEX_RE = re.compile(r"\)\[\d+\]")  # (//...)[N]
_XPATH_STEP_INDEX_RE = re.compile(r"\[\d+\]")  # //div[1]/...
_QUOTED_SPAN_RE = re.compile(
    r"\"[^\"]*\"|'[^']*'"
)  # a quoted value, removed before the checks above

# --- dynamic-text shapes ---------------------------------------------------
_TRAILING_COUNT_RE = re.compile(r"\(\s*\d+[^)]*\)\s*$")  # "Cart (3 items)"
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_SLASH_DATE_RE = re.compile(r"\d{1,2}/\d{1,2}/\d{2,4}")
_CLOCK_TIME_RE = re.compile(r"(?<!\d)\d{1,2}:\d{2}(?!\d)")
_BARE_NUMBER_RE = re.compile(r"[$€£]?\s?\d[\d,.]*(?:\+|\s?%)?$")

# --- embedded-value extraction for whole-locator classification -----------
_LOCATOR_ID_VALUE_RES = (
    re.compile(r"(?:^|\s|=)#([^\s>\[.:,\"']+)"),  # #value / css=#value
    re.compile(r"^id=(.+)$"),  # id=value
    re.compile(r"\[id=[\"']([^\"']+)[\"']\]"),  # [id="value"]
)
_LOCATOR_TEXT_VALUE_RES = (
    re.compile(r"text=[\"']([^\"']*)[\"']"),  # text="..."
    re.compile(r"text\(\)\s*=\s*'([^']*)'"),  # xpath text()='...'
    re.compile(r"contains\(text\(\),\s*'([^']*)'"),  # xpath contains(text(),..)
)

# E2c: aria-label / title values carry visible content too.
_EXTENDED_LOCATOR_TEXT_VALUE_RES = (
    re.compile(r"\[(?:aria-label|title)[*^$~|]?=\"([^\"]*)\"\]"),
    re.compile(r"\[(?:aria-label|title)[*^$~|]?='([^']*)'\]"),
    re.compile(r"@(?:aria-label|title)\s*=\s*'([^']*)'"),
)


def _extended_rules() -> bool:
    """E2c rides the ENABLE_ACTION_FIT flag. Imported lazily: config imports
    nothing from locators, so there is no cycle, and a module-level import
    would make this stdlib-only scorer load configuration at import time."""
    from browser_service.config import config

    return config.locator.enable_action_fit


_RANK = {STABLE: 0, VOLATILE: 1, POSITIONAL: 2}


def _segment_counter(value: str, segments: bool) -> bool:
    """True when ``segments`` is on and any segment pattern finds a framework counter in ``value``."""
    return segments and any(p.search(value) for p in _SEGMENT_ID_PATTERNS)


def score_stability(attr_name: str, value: str, segments: bool = True) -> str:
    """
    Classify an attribute VALUE as ``stable`` or ``volatile``.

    Applied uniformly to id, name, class and data-testid values —
    ``attr_name`` is part of the contract for future per-attribute rules
    but does not change the verdict today.  Position is a property of a
    locator, not of a value, so this never returns ``positional``.

    ``segments=False`` skips the any-segment framework counters (bs #58) and
    returns the verdict from before they existed; the read gate uses it.
    """
    if not value:
        return STABLE

    for pattern in _FRAMEWORK_ID_PATTERNS:
        if pattern.match(value):
            return VOLATILE

    if _extended_rules():
        for pattern in _EXTENDED_FRAMEWORK_ID_PATTERNS:
            if pattern.match(value):
                return VOLATILE
        if _segment_counter(value, segments):
            return VOLATILE
    if has_machine_id(value):
        return VOLATILE

    if _UUID_RE.fullmatch(value) or _HEX_HASH_RE.fullmatch(value):
        return VOLATILE

    if _DIGIT_SUFFIX_RE.fullmatch(value):
        return VOLATILE

    return STABLE


def is_positional_locator(locator: str) -> bool:
    """
    True when the locator encodes DOM order: ``>> nth=``, CSS
    ``:nth-child()``/``:nth-of-type()``, XPath group indexes ``(...)[N]``,
    or bare numeric XPath step predicates ``//div[1]``.

    Numeric step predicates are only checked on XPath-shaped locators;
    CSS/attribute predicates like ``[data-x="1"]`` carry quotes and never
    match the bare-number pattern.
    """
    if not locator:
        return False

    # bs #60: a quoted value is page text, not structure ('Item [3]', a class holding ':nth-child(').
    locator = _QUOTED_SPAN_RE.sub('""', locator)
    if _NTH_ENGINE_RE.search(locator) or _NTH_CSS_RE.search(locator):
        return True

    is_xpath = locator.startswith("xpath=") or locator.startswith("//") or locator.startswith("(//")
    if is_xpath and (_XPATH_GROUP_INDEX_RE.search(locator) or _XPATH_STEP_INDEX_RE.search(locator)):
        return True

    return False


def is_dynamic_text(text: str) -> bool:
    """
    True when visible text looks data-bound and likely to differ at RF
    runtime: trailing parenthesised counts ("Cart (3 items)"), dates,
    clock times, or bare numbers/prices/percentages.  Ordinary labels with embedded
    digits ("Q1 2025 report") stay static.
    """
    if not text:
        return False
    stripped = text.strip()
    if len(stripped) > LONG_TEXT_CHARS and _extended_rules():
        return True
    if _TRAILING_COUNT_RE.search(stripped):
        return True
    if _ISO_DATE_RE.search(stripped) or _SLASH_DATE_RE.search(stripped):
        return True
    if _CLOCK_TIME_RE.search(stripped):
        return True
    if _BARE_NUMBER_RE.fullmatch(stripped):
        return True
    return False


def classify_locator(locator: str) -> str:
    """
    Classify a finished locator string for payload assembly sites that
    did not build it from a known attribute (text-first, semantic,
    accessibility, handler results).

    Position dominates: a positional hop makes the whole locator
    positional even if every embedded value is stable.
    """
    if not locator:
        return STABLE

    if is_positional_locator(locator):
        return POSITIONAL

    if has_machine_id(locator):
        return VOLATILE

    for pattern in _LOCATOR_ID_VALUE_RES:
        match = pattern.search(locator)
        if match and score_stability("id", match.group(1)) == VOLATILE:
            return VOLATILE

    text_value_res: Tuple[re.Pattern[str], ...] = _LOCATOR_TEXT_VALUE_RES
    if _extended_rules():
        text_value_res = text_value_res + _EXTENDED_LOCATOR_TEXT_VALUE_RES
    for pattern in text_value_res:
        match = pattern.search(locator)
        if match and is_dynamic_text(match.group(1)):
            return VOLATILE

    return STABLE


def stability_rank(tier: str) -> int:
    """Sort key: stable(0) < volatile(1) < positional(2); unknown last."""
    return _RANK.get(tier, len(_RANK) + 1)
