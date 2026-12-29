"""
The dropdown RECORD tier: choose an option on a non-native element and prove a locator for it.

For a choose step whose element is not a ``<select>``, the tier takes a MARK of the options and
lists already visible, clicks the opener, then polls for a NEW visible option whose whole text is
the value (an exact match, else exactly one whole-word near match such as "Germany (DE)"). When
the opener is an editable input that declares a popup (role=combobox, aria-autocomplete, aria-haspopup,
aria-controls or aria-owns; never one with a ``list`` attribute) and nothing matched, it selects the box's text and replaces it with the value, then looks
again. A list that opened but shows no match keeps being polled for up to 5 s in all (slow lists).
A matched option that is disabled is refused, never clicked. Otherwise a locator for the option
is built from a fixed candidate order; the first that counts exactly 1 and resolves to the
option wins and is returned for the generated test to replay (opener click, then, when the tier
typed, select-all and insert the text, then the option click). The option itself is clicked through
the handle that was proved, not through that locator.

Outcomes (``RecordResult.outcome``): recorded, no_unique_locator (the option was clicked by
handle, no locator), option_missing (a list opened, nothing in it contains the value, and neither route the step keeps once the tier
steps aside finds it on the opener: browser-use's select match, Playwright's select_option),
option_disabled, nothing_opened (no list opened, or a text input opener that can be typed into, whose own
click-opened list is all there is to go on: only a value typed into a popup input proves an option missing
there; a read-only or disabled input is no such opener; the caller falls through), no_match (a list
opened, it holds the value only as a fragment, as a longer word or in several options, or one of today's two
routes finds it),
click_failed, frame_unreachable (the first evaluate raised, nothing was clicked).
Two or more new exact matches are ambiguous: no_match, nothing clicked. The option is clicked through the
handle that was proved.
option_missing and option_disabled press Escape before returning.

Locator text goes through bs #43 / #60's ``quote_value``: a value Robot would change (a
backslash, both quote kinds, two spaces) has no candidate and ends as no_unique_locator.

The value is never logged (it may be a password the caller already screens out), and neither is an
exception message (a Playwright call log names the candidate locator, which holds the value): the
debug lines carry the exception type only.

``apply_record_result`` puts what the tier recorded on the element's result: ``option_locator``, ``option_typed``
and ``read_locator`` (recorded; a locator for a LATER read of the field, proved on the page after the
pick, "" when none is, with its ``read_stability`` when one is), or a final NOT FOUND (``found`` False,
``record_tier``, ``error``) for ``option_missing`` / ``option_disabled``.

For the read proof of a recorded pick the tier also captures, without acting on it: before the opener
click, the read (``READ_JS``) of each ``read_listed`` / own candidate string (``before_listed``) and a
snapshot of the opener, its descendants and its parents with their reads (``window.__rrd``, read back
with ``SNAP_JS`` / ``SNAP_AFTER_JS``); with the hit, the scope's option texts (``option_texts``) and the
hit's text (``picked_text``). ``shows`` / ``shows_other`` are NLRF's whole-word check on such a read.
The proof is an allowlist: a read locator ships only when it shows the chosen value, did not show it
before the click (unless it already showed it alone and is not the picked option) and shows no other
option (``_prove_read_locator``).

A ``<select>`` hidden to Playwright is chosen through the widget a library shows for it:
``hidden_select_widget`` finds that widget and a locator proven on it, ``select_text`` reads the select's chosen
option, ``other_option`` names another option to pick first when the select already shows the value, and when
``record_out["widget"]`` is set on a recorded pick ``apply_record_result`` rewrites the element's result to describe
the widget (``best_locator``, ``stability``, ``all_locators``, ``element_info``; the select's ``element_type`` /
``dropdown_framework`` / ``select_id`` removed).

Referenced by: agent/registration.py (the select branch)
Depends on: locators/css_tokens.py, locators/frame_locator.py, locators/handlers/dropdown.py,
locators/hidden_value.py, locators/smart_locator.py, locators/stability.py
"""

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field

from browser_service.locators.css_tokens import css_attr, css_class, quote_value, robot_safe
from browser_service.locators.frame_locator import add_frame, strip_frame
from browser_service.locators.handlers.dropdown import _xpath_string_literal
from browser_service.locators.hidden_value import HIDES_TEXT_JS
from browser_service.locators.read_target import carries_value
from browser_service.locators.smart_locator import _shorten_xpath
from browser_service.locators.stability import (
    POSITIONAL,
    STABLE,
    classify_locator,
    is_positional_locator,
    score_stability,
)

logger = logging.getLogger(__name__)

WINDOW_S = 1.5  # first look, and the look after typing
TOTAL_S = 5.0  # once a list opened, how long in all to wait for the option
POLL_S = 0.1
# The containers the click-to-open tier (registration.py) also looks for an option in (bs #40).
OPTION_SELECTORS = [
    ".ts-dropdown-content",
    "[role='listbox']",
    ".select2-results__options",
    ".dropdown-menu",
]
STABLE_POLLS = 3  # an open list that held still this long with one near match is accepted early
CLICK_MS = 3000

_JS = r"""
const norm = s => (s || '').replace(/[\u200b\u00ad]/g, '').trim().replace(/\s+/g, ' ');  // Playwright's normalizeWhiteSpace
const shown = e => { const r = e.getBoundingClientRect(); if (r.width < 2 || r.height < 2) return false;
  return e.checkVisibility ? e.checkVisibility({checkOpacity: true, checkVisibilityCSS: true}) : true; };
const all = d => Array.from(d.querySelectorAll(d.nodeType === 9 ? 'body *' : '*')).filter(e => !['SCRIPT', 'STYLE', 'OPTION', 'SELECT'].includes(e.tagName));
const deep = (els, p) => els.filter(e => p(e) && !Array.from(e.children).some(c => p(c)));
const rx = v => new RegExp('(^|[^\\p{L}\\p{N}_])' + v.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '($|[^\\p{L}\\p{N}_])', 'iu');
const LISTSEL = "[role=option],[role=menuitem],[role=menuitemradio],[role=listbox],[role=menu],[aria-selected],.ts-dropdown-content *,.select2-results__options *,.dropdown-menu *";
// whole OPTIONS only, never a fragment inside one (Tom Select wraps the typed text in <span class=highlight>)
const OPTSEL = "[role=option],[role=menuitem],[role=menuitemradio],[aria-selected],li";
const opt = e => e.closest(OPTSEL) || e;
const uniq = a => Array.from(new Set(a));
// screen-reader regions are never options (react-select announces "search term X" in an aria-live span)
const LIVE = '[aria-live],[role=status],[role=alert],[role=log]';
const live = e => !!e.closest(LIVE);
const isOpt = e => e.matches(OPTSEL);
// exact: whole OPTIONS first; only when none exists, a deepest exact element inside no option (role-less div lists)
const exactOf = (d, v) => {
  const raw = deep(all(d), e => norm(e.textContent) === v && shown(e) && !live(e));
  const lvl = uniq(raw.map(opt)).filter(o => isOpt(o) && norm(o.textContent) === v);
  return lvl.length ? lvl : raw.filter(e => opt(e) === e && !isOpt(e)); };
const nearOf = (d, v) => { const r = rx(v);
  return uniq(deep(all(d), e => r.test(norm(e.textContent)) && shown(e) && !live(e)).map(opt)).filter(o => isOpt(o) && r.test(norm(o.textContent))); };
const listOf = d => Array.from(d.querySelectorAll(LISTSEL + ",li")).filter(e => shown(e) && !live(e));
// a disabled option: attribute on it, an ancestor or a descendant, or a class token holding "disabled"
const DIS = '[aria-disabled="true"],[disabled],[class*="disabled"]';
const isDisabled = o => !!o.closest('[aria-disabled="true"],[disabled]') || o.matches('[class*="disabled"]') || !!o.querySelector(DIS);
"""

# The opener's text, its field name (aria-label, the text of aria-labelledby, else label[for]) and
# the ids it points at with aria-controls / aria-owns.
OPENER_JS = """e => {
  const norm = s => (s || '').replace(/\\s+/g, ' ').trim();
  const root = e.getRootNode();
  let name = norm(e.getAttribute('aria-label'));
  if (!name) {
    const ids = (e.getAttribute('aria-labelledby') || '').split(/\\s+/).filter(i => i && i !== e.id);  // never the opener itself: its shown value is not its name
    name = norm(ids.map(i => { const n = root.getElementById ? root.getElementById(i) : null; return n && !HIDES_TEXT(n) ? n.textContent : ''; }).join(' '));
  }
  if (!name && e.id && root.querySelector) {
    const l = root.querySelector('label[for="' + CSS.escape(e.id) + '"]');
    if (l && !HIDES_TEXT(l)) name = norm(l.textContent);
  }
  const owned = [e.getAttribute('aria-controls'), e.getAttribute('aria-owns')];
  const inner = e.querySelector('[aria-controls],[aria-owns]');
  if (inner) owned.push(inner.getAttribute('aria-controls'), inner.getAttribute('aria-owns'));
  const textInput = e.tagName === 'INPUT' && !e.readOnly && !e.disabled && !['button', 'submit', 'reset', 'image', 'checkbox', 'radio', 'file', 'range', 'color'].includes(e.type);
  return {shown: norm(e.innerText || e.value), name, owned: owned.filter(Boolean), textInput, id: e.id || ''};
}""".replace("HIDES_TEXT(", HIDES_TEXT_JS + "(")

MARK = (
    "(r, v) => {"
    + _JS
    + """
  v = norm(v);  // Playwright's text matcher normalises the needle as well
  const d = r.ownerDocument, W = d.defaultView, sc = r === d.documentElement ? d : r;  // sc: the scope, the document or the opener's parent
  W.__rr = {ex: new Set(exactOf(sc, v)), near: new Set(nearOf(sc, v)), list: new Set(listOf(sc)),
            seen: new Set(all(sc).filter(shown)), scope: sc === d ? null : sc, hit: null, opened: false};
  W.__rrd = null;  // an earlier call's snapshot is never this one's
}"""
)

FIND = (
    "(r, v) => {"
    + _JS
    + """
  v = norm(v);  // Playwright's text matcher normalises the needle as well
  const d = r.ownerDocument, W = d.defaultView, B = W.__rr;
  // the opener's parent was replaced: nothing is known about the new one, never widen to the document
  if (B.scope && !B.scope.isConnected) { B.hit = null; return {exact: 0, near: 0, opened: false, contains: false, disabled: false, editable: false, text: null, lost: true}; }
  const sc = B.scope || d;
  // typed into only when the input declares a popup and has no native list: a plain field or a datalist input is left alone
  const popupInput = a => !a.hasAttribute('list') && (a.getAttribute('role') === 'combobox' || a.hasAttribute('aria-autocomplete')
    || (a.hasAttribute('aria-haspopup') && a.getAttribute('aria-haspopup') !== 'false')
    || a.hasAttribute('aria-controls') || a.hasAttribute('aria-owns'));
  const ex = exactOf(sc, v).filter(e => !B.ex.has(e));
  const near = nearOf(sc, v).filter(e => !B.near.has(e));
  B.opened = B.opened || listOf(sc).some(e => !B.list.has(e));  // sticky: seen once after the click counts
  const lv = v.toLowerCase();
  const contains = all(sc).some(e => !B.seen.has(e) && shown(e) && !live(e) && norm(e.textContent).toLowerCase().includes(lv));
  // two or more new exact options are ambiguous: no hit, never the first of them
  B.hit = ex.length === 1 ? ex[0] : (!ex.length && near.length === 1 ? near[0] : null);
  const h = B.hit, a = d.activeElement;
  // a role-less hit (exactOf's fallback) also takes its peers: its parent's same-tag children; when it has
  // none but itself, its parent's same-tag siblings (a <span> inside each item)
  const same = e => e && e.parentElement ? Array.from(e.parentElement.children).filter(c => c.tagName === e.tagName) : [];
  let peers = h && !isOpt(h) ? same(h) : [];
  if (peers.length === 1) peers = same(h.parentElement);
  // with the hit: the scope's whole options as shown now, then the peers (their own text, de-duplicated, the first 500)
  const options = h ? uniq(Array.from(sc.querySelectorAll(OPTSEL)).concat(peers).filter(e => shown(e) && !live(e))
    .map(e => norm(e.textContent)).filter(Boolean)).slice(0, 500) : [];
  return {exact: ex.length, near: near.length, opened: B.opened, contains,
          disabled: !!(h && isDisabled(h)),
          editable: !!a && a.tagName === 'INPUT' && !a.readOnly && !a.disabled && popupInput(a),
          text: h ? norm(h.textContent) : null, options}; }"""
)

HIT = "(r) => r.ownerDocument.defaultView.__rr.hit"

# Ancestor selectors of the option, nearest first: [role=…] and plain class tokens, never a css- hash class.
CHAIN = r"""e => { const out = []; let n = e.parentElement;
  for (let i = 0; n && n !== n.ownerDocument.body && i < 8; i++, n = n.parentElement) {
    const role = n.getAttribute('role'); if (role) out.push(['role', role]);
    for (const c of n.classList) if (/^[A-Za-z][\w-]*$/.test(c) && !/^css-/.test(c)) out.push(['class', c]);
  } return out; }"""

SAME_NODE = "(a, b) => a === b || a.contains(b) || b.contains(a)"

# What Browser's ``Get Text`` reads: an input's / textarea's value, else innerText.
READ_JS = "e => (e.tagName === 'INPUT' || e.tagName === 'TEXTAREA') ? e.value : e.innerText"
# Every text node under the element, hidden ones included, joined by spaces (textContent glues
# "India" and "Canada" into one word).
ALL_TEXT_JS = """e => { const w = e.ownerDocument.createTreeWalker(e, NodeFilter.SHOW_TEXT), out = [];
  while (w.nextNode()) out.push(w.currentNode.nodeValue); return out.join(' '); }"""

# Taken on the opener before its click, kept on its document as window.__rrd: the opener ("node"), its
# descendants to depth 3 in document order ("inner"; a select, option, [aria-live], script or style is
# skipped with all it holds) and its parents 1..3 ("parent", never body), each with its read.
_SNAP_TAKE_JS = (
    "e => { const rd = "
    + READ_JS
    + """;
  const d = e.ownerDocument, out = [{n: e, kind: 'node'}];
  const walk = (p, depth) => { for (const c of p.children) {
    if (c.matches('select,option,[aria-live],script,style')) continue;
    out.push({n: c, kind: 'inner'}); if (depth < 3) walk(c, depth + 1); } };
  walk(e, 1);
  for (let p = e.parentElement, i = 0; p && p !== d.body && p !== d.documentElement && i < 3; p = p.parentElement, i++)
    out.push({n: p, kind: 'parent'});
  out.forEach(x => { x.read = rd(x.n); });
  d.defaultView.__rrd = out; }"""
)
# Read back on any node of that document (``root.locator(":root")``), one entry per snapshot index:
# SNAP_JS the snapshot as taken, SNAP_AFTER_JS each node as it is now.
SNAP_JS = "r => (r.ownerDocument.defaultView.__rrd || []).map(x => ({kind: x.kind, tag: x.n.tagName, read: x.read}))"
SNAP_AFTER_JS = (
    "r => { const rd = "
    + READ_JS
    + ", all = "
    + ALL_TEXT_JS
    + """;
  return (r.ownerDocument.defaultView.__rrd || []).map(x => ({connected: x.n.isConnected,
    shadow: !!x.n.getRootNode().host, read: rd(x.n), all: all(x.n)})); }"""
)
# A candidate's read and all its text, now.
_READ_ALL_JS = f"e => [({READ_JS})(e), ({ALL_TEXT_JS})(e)]"
# A node's index path from its document (``/html[1]/body[1]/…``).
_PATH_JS = """e => { const parts = [];
  for (let n = e; n && n.nodeType === 1; n = n.parentElement) {
    let k = 1; for (let s = n.previousElementSibling; s; s = s.previousElementSibling) if (s.tagName === n.tagName) k++;
    parts.unshift(n.tagName.toLowerCase() + '[' + k + ']'); }
  return '/' + parts.join('/'); }"""
# Snapshot node i's index path.
_SNAP_XPATH_JS = f"(r, i) => ({_PATH_JS})(r.ownerDocument.defaultView.__rrd[i].n)"
# The candidate is snapshot node a.i, and the clicked node a.h is it, inside it or around it (SAME_NODE).
_LANDS_JS = """(e, a) => e === e.ownerDocument.defaultView.__rrd[a.i].n
  && (e === a.h || e.contains(a.h) || a.h.contains(e))"""
# The candidate is FIND's picked option (window.__rr.hit), inside it or around it; no hit is no relation.
_IN_HIT_JS = """e => { const r = e.ownerDocument.defaultView.__rr, h = r && r.hit;
  return !!h && (h === e || h.contains(e) || e.contains(h)); }"""

# NLRF's whole-word check on a read: a word character next to the value on an end where the value
# itself ends in one (`robot_code_normalizer._whole_word_pattern`).
_WORD = "[0-9a-z_]"


def _collapse(s: str) -> str:
    return " ".join(s.split())


def shows(text: str | None, value: str) -> bool:
    """True when ``text`` passes NLRF's check for ``value``: ``(?i)(?<![0-9a-z_])V(?![0-9a-z_])``, V the
    value with its spaces collapsed, each guard only on an end where V is a word character."""
    v = _collapse(value)
    if not text or not v:
        return False
    head = f"(?<!{_WORD})" if v[0].isalnum() or v[0] == "_" else ""
    tail = f"(?!{_WORD})" if v[-1].isalnum() or v[-1] == "_" else ""
    return re.search(f"(?i){head}{re.escape(v)}{tail}", text) is not None


def shows_other(text: str | None, picked: str, options: list[str]) -> bool:
    """True when ``text`` (its whitespace collapsed) shows an option text that is not contained in
    ``picked`` (case-insensitive, whitespace-collapsed): "Red" inside a picked "Dark Red" is no other option."""
    if not text:
        return False
    t, p = _collapse(text), _collapse(picked).lower()
    return any(shows(t, o) for o in options if _collapse(o).lower() not in p)


@dataclass
class RecordResult:
    outcome: str  # recorded | no_unique_locator | option_missing | option_disabled | nothing_opened | no_match | click_failed | frame_unreachable
    option_locator: str | None = (
        None  # frame-prefixed when iframe_context is set; only for "recorded"
    )
    option_typed: bool = False
    clicked: bool = False  # the opener was clicked
    shown_before: str = ""  # the opener's normalised text / value before the click
    field_name: str = ""  # the field's name read from the opener
    # how many nodes each own read-locator candidate matched BEFORE the opener click (candidate -> count);
    # one match counts 1 only when it resolved to the opener (SAME_NODE), else 0
    own_counts: dict[str, int] = field(default_factory=dict)
    # the scope's whole options as shown when the hit was taken (own text, collapsed, unique, first 500)
    option_texts: list[str] = field(default_factory=list)
    picked_text: str = ""  # the hit's own text, collapsed
    # READ_JS of each read_listed string, then each own candidate, before the opener click
    # (insertion order kept); None when it did not count exactly 1 or could not be read
    before_listed: dict[str, str | None] = field(default_factory=dict)


def _has_pick(st: dict, exact_only: bool = False) -> bool:
    """FIND named one option to pick: exactly one exact match, else (unless ``exact_only``) exactly one near
    match. Two or more exact matches are ambiguous, the same as two near ones."""
    return st["exact"] == 1 or (not exact_only and st["exact"] == 0 and st["near"] == 1)


async def _poll(root, value: str, secs: float, exact_only: bool = False) -> dict:
    """FIND every 100 ms until a match, an early accept, or ``secs`` have passed."""
    start = time.monotonic()
    last, stable = None, 0
    while True:
        st = await root.locator(":root").evaluate(FIND, value)
        sig = (st["exact"], st["near"], st["opened"], st["text"])
        stable = stable + 1 if sig == last else 0
        last = sig
        if st.get("lost"):
            return st
        if _has_pick(st, exact_only):
            return st
        if st["opened"] and st["near"] == 1 and stable >= STABLE_POLLS:
            return st
        if time.monotonic() - start >= secs:
            return st
        await asyncio.sleep(POLL_S)


# A READ-ONLY port of the two routes the step has left once the tier steps aside: browser-use 0.13.7's select match
# (``on_SelectDropdownOptionEvent``: a native select's option text / value, a menu / listbox / combobox's
# menuitem / option text or data-value, a ``dropdown`` / ``ui`` element's item / option / [data-value]; a dropdown
# opener answers for itself, else its children are searched 4 levels deep; visibility is ignored) and Playwright's
# ``select_option`` on the opener retargeted to its button / label control (a native select's option value, label or
# whitespace-normalised label). True when either holds the value.
TODAY_ROUTES = r"""(e, v) => {
  const t = v.toLowerCase();
  const norm = s => (s || '').replace(/[\u200b\u00ad]/g, '').trim().replace(/\s+/g, ' ');  // Playwright's normalizeWhiteSpace
  const hasItem = items => Array.from(items).some(i => i.textContent
    && (i.textContent.trim().toLowerCase() === t || (i.getAttribute('data-value') || '').toLowerCase() === t));
  const attempt = el => {  // null: not a dropdown
    if (el.tagName.toLowerCase() === 'select')
      return Array.from(el.options).some(o => o.text.trim().toLowerCase() === t || o.value.toLowerCase() === t);
    const role = el.getAttribute('role');
    if (role === 'menu' || role === 'listbox' || role === 'combobox')
      return hasItem(el.querySelectorAll('[role="menuitem"], [role="option"]'));
    if (el.classList.contains('dropdown') || el.classList.contains('ui'))
      return hasItem(el.querySelectorAll('.item, .option, [data-value]'));
    return null;
  };
  const inChildren = (el, depth) => depth < 4 && Array.from(el.children).some(c => attempt(c) === true || inChildren(c, depth + 1));
  const own = attempt(e);
  if (own !== null ? own : inChildren(e, 0)) return true;
  let el = e;
  if (!el.matches('input, textarea, select') && !el.isContentEditable)
    el = el.closest('button, [role=button], [role=checkbox], [role=radio]') || el;
  if (!el.matches('a, input, textarea, button, select, [role=link], [role=button], [role=checkbox], [role=radio]') && !el.isContentEditable) {
    const label = el.closest('label');
    if (label && label.control) el = label.control;
  }
  return el.nodeName.toLowerCase() === 'select' && Array.from(el.options).some(o => o.value === v || o.label === v || norm(o.label) === norm(v));  // nodeName: XHTML keeps the case of tagName
}"""


async def _today_finds(loc, value: str) -> bool:
    """True when today's code routes hold ``value`` on the opener; also when they cannot be read (no proof to refuse on)."""
    try:
        return bool(await loc.evaluate(TODAY_ROUTES, value, timeout=CLICK_MS))
    except Exception as e:
        logger.debug("record tier: today's routes (%s)", type(e).__name__)
        return True


def _own_candidates(field_name: str, opener_id: str | None) -> list[str]:
    """The field's own read-locator candidates: its combobox name and, when stable (#58), its id.

    One builder for the count taken before the click and the proof after the pick, so the strings match."""
    own: list[str] = []
    if name := quote_value(field_name, collapse=True):
        own.append(f"role=combobox[name={name}]")
    if opener_id and score_stability("id", opener_id) == STABLE:
        own.append(css_attr("id", opener_id))
    return own


async def _own_counts(root, loc, field_name: str, opener_id: str | None) -> dict[str, int]:
    """How many nodes each own candidate matches now, where one match counts as 1 only when it resolves
    to the opener ``loc`` (``SAME_NODE``: the node, or one around or inside it) and as 0 when it is
    another element. A candidate that cannot be counted has no entry, and so has every candidate when
    the opener's handle cannot be taken."""
    counts: dict[str, int] = {}
    try:
        handle = await loc.element_handle(timeout=CLICK_MS)
    except Exception as e:
        logger.debug("record tier: own count handle (%s)", type(e).__name__)
        return counts
    try:
        for cand in _own_candidates(field_name, opener_id):
            try:
                found = root.locator(cand)
                n = await found.count()
                if n == 1 and not await found.evaluate(SAME_NODE, handle, timeout=CLICK_MS):
                    n = 0  # one match, but another element: no proof of this field
                counts[cand] = n
            except Exception as e:
                logger.debug("record tier: own count (%s)", type(e).__name__)
    finally:
        try:
            await handle.dispose()
        except Exception as e:
            logger.debug("record tier: own count handle dispose (%s)", type(e).__name__)
    return counts


async def _reads_before(root, loc, cands: list[str]) -> dict[str, str | None]:
    """Before the opener click: each candidate string's read (READ_JS; None unless it counts exactly 1),
    first occurrence first, and the node snapshot on the opener's document (window.__rrd). A snapshot
    that cannot be taken leaves none (MARK cleared the last one)."""
    reads: dict[str, str | None] = {}
    for cand in dict.fromkeys(c for c in cands if c):
        reads[cand] = None
        try:
            found = root.locator(cand)
            if await found.count() == 1:
                reads[cand] = await found.evaluate(READ_JS, timeout=CLICK_MS)
        except Exception as e:
            logger.debug("record tier: read before (%s)", type(e).__name__)
    try:
        await loc.evaluate(_SNAP_TAKE_JS, timeout=CLICK_MS)
    except Exception as e:
        logger.debug("record tier: snapshot (%s)", type(e).__name__)
    return reads


# Playwright's call log, a part of its error text: the first line stands once a click was sent; the second
# follows when a cover took that click (Playwright holds it back from the page) and it tries again.
_CLICK_SENT = "performing click action"
_CLICK_AGAIN = "retrying click action"


async def _click_once(loc, **how) -> None:
    """One click; raises only when none was sent. Playwright also gives up on a click that landed: a script
    keeps the page busy, or what the click opens is slow."""
    try:
        await loc.click(**how)
    except Exception as e:
        if _CLICK_SENT not in str(e).rpartition(_CLICK_AGAIN)[2]:
            raise
        logger.info(f"   🖱️ the click was sent, then {type(e).__name__} (signal: click-sent-raised)")


async def _escape(page) -> None:
    try:
        await page.keyboard.press("Escape")
        await asyncio.sleep(0.1)
    except Exception as e:
        logger.debug("record tier: Escape failed (%s)", type(e).__name__)


async def _option_locator(
    root, handle, opener_selector: str | None, info: dict, text: str
) -> str | None:
    """The first candidate that counts exactly 1 and resolves to the option, else None."""
    t = quote_value(text, collapse=True)
    if not t:
        return None
    cands = [f"role=option[name={t}]", f"role=menuitem[name={t}]"]
    if opener_selector:
        cands.append(f"{opener_selector} >> text={t}")
    field = quote_value(info.get("name", ""), collapse=True)
    if field:
        cands.append(f"role=listbox[name={field}] >> role=option[name={t}]")
    for owned in info.get("owned", []):
        if sel := css_attr("id", owned):
            cands.append(f"{sel} >> text={t}")
    try:
        chain = await handle.evaluate(CHAIN)
    except Exception:
        chain = []
    for kind, token in chain:
        if sel := (css_attr("role", token) if kind == "role" else css_class(token)):
            cands.append(f"{sel}:visible >> text={t}")
    seen: set[str] = set()
    for cand in cands:
        if cand in seen or not robot_safe(cand):
            continue
        seen.add(cand)
        try:
            loc = root.locator(cand)
            if await loc.count() == 1 and await loc.evaluate(SAME_NODE, handle):
                return cand
        except Exception:
            continue
    return None


async def record_choice(
    active_page,
    root,
    loc,
    value: str,
    iframe_context: str | None,
    opener_selector: str | None = None,
    read_listed: list[str] | None = None,
) -> RecordResult:
    """Click the opener ``loc``, find the option for ``value`` that appeared, and click it.

    ``root`` is the page or ``page.frame_locator(iframe_context)``; ``opener_selector`` is the
    opener's in-frame selector string (its option-scoped candidate is skipped without it);
    ``read_listed`` are in-frame read-locator strings read before the click (``before_listed``).
    """
    try:
        info = await loc.evaluate(OPENER_JS, timeout=CLICK_MS)
        # bs #40's scope rule, shared with the click-to-open tier: when the opener's parent holds an
        # option container the option must come from inside that parent, else from anywhere (a portal).
        parent = loc.locator("..")
        scoped = await parent.locator(", ".join(OPTION_SELECTORS)).count() > 0
        await (parent if scoped else root.locator(":root")).evaluate(MARK, value, timeout=CLICK_MS)
    except Exception as e:
        logger.debug("record tier: frame_unreachable (%s)", type(e).__name__)
        return RecordResult("frame_unreachable")
    res = RecordResult(
        "click_failed", shown_before=info.get("shown", ""), field_name=info.get("name", "")
    )
    res.own_counts = await _own_counts(root, loc, res.field_name, info.get("id"))
    res.before_listed = await _reads_before(
        root, loc, [*(read_listed or []), *_own_candidates(res.field_name, info.get("id"))]
    )
    handle = None
    try:
        await _click_once(loc, timeout=CLICK_MS)
        res.clicked = True
        start = time.monotonic()
        st = await _poll(root, value, WINDOW_S, exact_only=True)
        if not st["exact"] and st["near"] != 1 and st["editable"]:
            # replace the box's text, as Fill does
            await active_page.keyboard.press("ControlOrMeta+A")
            await active_page.keyboard.insert_text(value)
            res.option_typed = True
            st = await _poll(root, value, WINDOW_S, exact_only=True)
        opened = (
            st["opened"] or res.option_typed
        )  # typing the value and finding nothing is evidence too
        if not _has_pick(st) and opened:
            st = await _poll(root, value, max(0.0, TOTAL_S - (time.monotonic() - start)))
        if not _has_pick(st):
            if not opened or st.get(
                "lost"
            ):  # a lost scope never refuses: the caller's own path decides
                res.outcome = "nothing_opened"
            elif st["contains"] or st["exact"] or st["near"]:
                # an option-level match exists (several of them are ambiguous, re-labelled rows included)
                res.outcome = "no_match"
            elif info.get("textInput") and not res.option_typed:
                # a text input's own list may show only some options: only a typed value is proof
                res.outcome = "nothing_opened"
            elif await _today_finds(loc, value):
                # a route the caller's own path still has finds it: no proof that path fails
                res.outcome = "no_match"
            else:
                res.outcome = "option_missing"
                await _escape(active_page)
            return res
        res.option_texts, res.picked_text = st["options"], st["text"]
        if st["disabled"]:
            res.outcome = "option_disabled"
            await _escape(active_page)
            return res
        hit = await root.locator(":root").evaluate_handle(HIT)
        handle = hit.as_element()
        if handle is None:
            res.outcome = "no_match"
            return res
        cand = await _option_locator(root, handle, opener_selector, info, st["text"])
        if cand is None:
            await _click_once(handle, timeout=CLICK_MS)
            res.outcome = "no_unique_locator"
            return res
        # the node that was proved: a re-render must not redirect the click
        await _click_once(handle, timeout=CLICK_MS)
        res.option_locator = add_frame(cand, iframe_context)
        res.outcome = "recorded"
        return res
    except Exception as e:
        # The opener click itself, or a click on the option, failed: no locator, the caller's own path.
        logger.debug("record tier: click_failed (%s)", type(e).__name__)
        res.outcome = "click_failed"
        res.option_locator = None
        return res
    finally:
        if handle is not None:
            await handle.dispose()


# The result's ``error`` for an option the list proves is not pickable (also true of a virtual list that
# renders only part of its options, design §4.1).
REFUSAL_ERRORS = {
    "option_missing": "option not shown in the list the click opened",
    "option_disabled": "option is disabled",
}


async def _read_locator(
    result: dict, record_out: dict, handle, root, opener_loc, iframe_context: str | None = None
) -> str:
    """A locator for a later read of the field, proved on the page as it is after the pick ('' if none is).

    A ``handle`` passed in stays the caller's; one fetched here from ``opener_loc`` is disposed here."""
    acquired = None
    try:
        if handle is None:
            handle = acquired = await opener_loc.element_handle(timeout=CLICK_MS)
        return await _prove_read_locator(result, record_out, handle, root, iframe_context)
    except Exception as e:
        logger.debug("record tier: read locator (%s)", type(e).__name__)
        return ""
    finally:
        await _dispose(acquired)


async def _dispose(handle) -> None:
    """Dispose ``handle`` (None: nothing to do); a failure is logged by type only."""
    if handle is not None:
        try:
            await handle.dispose()
        except Exception as e:
            logger.debug("record tier: dispose (%s)", type(e).__name__)


_CHANGED, _KEPT = "changed", "kept"  # test 3 verdicts (``_changed``)


async def _prove_read_locator(
    result: dict, record_out: dict, handle, root, iframe_context: str | None
) -> str:
    """``handle`` is the node the tier clicked. Refused by default: a candidate ships only when, after the
    pick, it (1) counts exactly 1 and resolves to the node (``SAME_NODE``); (2) its read (``READ_JS``,
    Browser's ``Get Text``) shows ``record_out["value"]``; (3) its own read from before the opener click
    did not (``_changed``), unless it showed the value and no other option, it is not the picked option,
    inside it or around it, and as a string it does not carry the value (``carries_value``, bs #31); a
    candidate with no read from before the click never ships; (4) neither its read
    nor all its text (``ALL_TEXT_JS``) shows another option of the list (``option_texts``, the picked
    one's own words excepted); (5) it is Robot-safe.

    While the node is connected the candidates are, first that passes wins: the strings read before the
    click (``before_listed``: the call site's, then the field's own), then by position the node, its
    descendants and its parents (``_position_read``). When the pick replaced the node, "counts exactly 1"
    is no proof it is this field (a sibling widget can still show the old text), so only the combobox name
    and the stable id are tried, each counting exactly 1 now AND, before the click, exactly 1 that resolved
    to the opener (``record_out["own_counts"]``, a missing count is no proof; a name two fields shared would
    otherwise be accepted the moment the other one goes, and another field's same name at once);
    ``record_out["read_refused"]`` is set when other candidates were dropped for that.
    ``record_out["read_source"]`` names where the shipped one came from: listed, own, node, inner, parent."""
    ctx = iframe_context or result.get("iframe_context")  # some exits never set the key
    try:
        own = _own_candidates(record_out.get("field_name", ""), await handle.get_attribute("id"))
        connected = await handle.evaluate("e => e.isConnected")
    except Exception as e:
        logger.debug("record tier: read locator (%s)", type(e).__name__)
        return ""
    before = record_out.get("before_listed") or {}
    if connected:
        cands = list(before)
    else:
        cands = own
        record_out["read_refused"] = any(c not in own for c in before)
    counts = record_out.get("own_counts") or {}
    for cand in cands:
        change = _changed(record_out, before.get(cand))
        if not robot_safe(cand) or not change:
            continue
        # bs #31: a locator holding the value it reads slides to a sibling that shows it on a wrong pick
        if change == _KEPT and carries_value(cand, record_out.get("value")):
            continue
        if not connected and counts.get(cand) != 1:
            continue
        if await _string_passes(
            root, cand, handle if connected else None, record_out, change == _KEPT
        ):
            record_out["read_source"] = "own" if cand in own else "listed"
            return add_frame(cand, ctx)
    return await _position_read(record_out, handle, root, ctx) if connected else ""


def _changed(record_out: dict, read_before: str | None) -> str:
    """Test 3, judged by the candidate's own read from before the opener click: _CHANGED when it did not show
    the value; _KEPT when it showed the value and no other option (choosing the value it already shows
    changes nothing), which passes only on a candidate that is not FIND's picked option, inside it or around
    it (``_IN_HIT_JS``, checked on the page); "" otherwise, also when there is no read (no proof)."""
    if read_before is None:
        return ""
    if not shows(read_before, record_out.get("value") or ""):
        return _CHANGED
    picked, options = record_out.get("picked_text") or "", record_out.get("option_texts") or []
    return "" if shows_other(read_before, picked, options) else _KEPT


def _shows_choice(record_out: dict, read: str | None, all_text: str | None) -> bool:
    """Tests 2 and 4: the read shows the value, and neither the read nor all the text shows another option."""
    picked, options = record_out.get("picked_text") or "", record_out.get("option_texts") or []
    return (
        shows(read, record_out.get("value") or "")
        and not shows_other(read, picked, options)
        and not shows_other(all_text, picked, options)
    )


async def _string_passes(root, cand: str, handle, record_out: dict, kept: bool) -> bool:
    """A string candidate counts exactly 1, resolves to ``handle`` (unless None), passes tests 2 and 4 and,
    when test 3 passed as _KEPT, is not the picked option, inside it or around it."""
    try:
        loc = root.locator(cand)
        if await loc.count() != 1 or (
            handle is not None and not await loc.evaluate(SAME_NODE, handle)
        ):
            return False
        read, all_text = await loc.evaluate(_READ_ALL_JS, timeout=CLICK_MS)
        if not _shows_choice(record_out, read, all_text):
            return False
        return not (kept and await loc.evaluate(_IN_HIT_JS, timeout=CLICK_MS))
    except Exception as e:
        logger.debug("record tier: read candidate (%s)", type(e).__name__)
        return False


async def _position_read(record_out: dict, handle, root, ctx: str | None) -> str:
    """The first snapshot node (the clicked node, its descendants, its parents: ``window.__rrd``) that is
    still connected, outside any shadow root and passes tests 2-4 on its reads, as its index path from the
    document shortened by ``_shorten_xpath``, Robot-safe and counting exactly 1 on that node, else ''.
    Under test 3's _KEPT the node must also not be the picked option, inside it or around it (``_IN_HIT_JS``)."""
    top = root.locator(":root")
    try:
        snap = await top.evaluate(SNAP_JS, timeout=CLICK_MS)
        now = await top.evaluate(SNAP_AFTER_JS, timeout=CLICK_MS)
    except Exception as e:
        logger.debug("record tier: snapshot read (%s)", type(e).__name__)
        return ""
    for i, (b, a) in enumerate(zip(snap, now)):
        change = _changed(record_out, b["read"])
        if (
            not a["connected"]
            or a["shadow"]
            or not change
            or not _shows_choice(record_out, a["read"], a["all"])
        ):
            continue
        try:
            cand, _ = await _shorten_xpath(root, await top.evaluate(_SNAP_XPATH_JS, i))
            loc = root.locator(cand)
            if (
                robot_safe(cand)
                and await loc.count() == 1
                and await loc.evaluate(_LANDS_JS, {"h": handle, "i": i}, timeout=CLICK_MS)
                and not (change == _KEPT and await loc.evaluate(_IN_HIT_JS, timeout=CLICK_MS))
            ):
                record_out["read_source"] = b["kind"]
                return add_frame(cand, ctx)
        except Exception as e:
            logger.debug("record tier: position read (%s)", type(e).__name__)
    return ""


# The widget a library shows for a hidden <select>: its parent, its grandparent, then its next element sibling
# (Choices.js and Fomantic CONTAIN their select; Chosen and jQuery UI sit beside it). The first that is visible
# (Playwright's rule: a non-empty box, visibility visible), not a label / select / body, holding no other <select>
# and showing a dropdown signal; i -1 for none, and for a select inside a shadow root.
_WIDGET_JS = r"""s => {
  const d = s.ownerDocument, id = s.id, name = s.getAttribute('name') || '';
  if (s.getRootNode() !== d) return {i: -1, id, name};
  const shown = e => { const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0 && getComputedStyle(e).visibility === 'visible'; };
  const signal = e => ['combobox', 'listbox', 'button'].includes(e.getAttribute('role'))
    || (e.hasAttribute('aria-haspopup') && e.getAttribute('aria-haspopup') !== 'false')
    || Array.from(e.classList).some(c => /select|dropdown/i.test(c))
    || (!!id && ['id', 'data-id', 'aria-controls', 'aria-owns', 'for'].some(a => (e.getAttribute(a) || '').includes(id)));
  const ok = e => !!e && e !== d.body && e !== d.documentElement && !e.matches('label, select')
    && !Array.from(e.querySelectorAll('select')).some(o => o !== s) && shown(e) && signal(e);
  const p = s.parentElement;
  return {i: [p, p && p.parentElement, s.nextElementSibling].findIndex(ok), id, name}; }"""
_NTH_WIDGET_JS = "(s, i) => { const p = s.parentElement; return [p, p && p.parentElement, s.nextElementSibling][i]; }"
# The widget's element_info, with the keys and value types of smart_locator's results (its text is left out:
# taken before the pick it is stale, and a widget that keeps its list holds every option).
_WIDGET_INFO_JS = r"""e => { const a = n => e.getAttribute(n) || '';
  return {tagName: e.tagName.toLowerCase(), id: e.id || '', className: a('class'), name: a('name'),
    testId: a('data-testid') || a('data-test') || a('data-qa'),
    parentClassName: e.parentElement ? (e.parentElement.getAttribute('class') || '') : '', ariaInvalid: a('aria-invalid')}; }"""
# The widget's place from the select, by kind (the order _WIDGET_JS tries them in).
_WIDGET_STEPS = {"parent": "/..", "grandparent": "/../..", "next": "/following-sibling::*[1]"}
# The chosen option's text; "" when its value is empty (a "Choose…" placeholder) or nothing is chosen.
SELECT_TEXT_JS = (
    "s => { const o = s.selectedOptions[0]; return o && o.value !== '' ? o.text : ''; }"
)
# The texts of the options a pick can move to: enabled (a disabled optgroup disables its options), non-empty value;
# none on a multi-select, where a pick ADDS to the selection.
OTHER_OPTIONS_JS = "s => s.multiple ? [] : Array.from(s.options).filter(o => !o.matches(':disabled') && o.value !== '').map(o => o.text)"


@dataclass
class WidgetPick:
    locator: str  # in the select's own document: no frame prefix
    kind: str  # parent | grandparent | next
    element_info: dict


async def _lands_on(root, cand: str, handle) -> bool:
    """``cand`` is Robot-safe, counts exactly 1 and resolves to the node ``handle`` itself."""
    if not robot_safe(cand):
        return False
    try:
        loc = root.locator(cand)
        return await loc.count() == 1 and await loc.evaluate("(e, w) => e === w", handle)
    except Exception as e:
        logger.debug("record tier: widget locator (%s)", type(e).__name__)
        return False


async def hidden_select_widget(root, select_loc) -> WidgetPick | None:
    """The visible widget of the hidden ``<select>`` ``select_loc`` (``_WIDGET_JS``) and a locator proven to count 1
    and land on it, first that holds: its own stable id (#58) as ``id=<id>``; anchored on the select's stable id,
    then on the select's name when that names one select (``//select[@id=…]/..`` | ``/../..`` |
    ``/following-sibling::*[1]``, quoted by the dropdown handler's xpath literal rule); its own index path shortened
    by ``_shorten_xpath``. None when there is no widget or no locator holds."""
    handle = None
    try:
        found = await select_loc.evaluate(_WIDGET_JS, timeout=CLICK_MS)
        if found["i"] < 0:
            return None
        kind = list(_WIDGET_STEPS)[found["i"]]
        handle = (await select_loc.evaluate_handle(_NTH_WIDGET_JS, found["i"])).as_element()
        info = await handle.evaluate(_WIDGET_INFO_JS)
        for cand in await _widget_candidates(root, found, info["id"], _WIDGET_STEPS[kind]):
            if await _lands_on(root, cand, handle):
                return WidgetPick(cand, kind, info)
        cand, _ = await _shorten_xpath(root, await handle.evaluate(_PATH_JS))
        return WidgetPick(cand, kind, info) if await _lands_on(root, cand, handle) else None
    except Exception as e:
        logger.debug("record tier: hidden select widget (%s)", type(e).__name__)
        return None
    finally:
        await _dispose(handle)


async def _widget_candidates(root, found: dict, widget_id: str, step: str) -> list[str]:
    """The widget's own stable id, then ``step`` from the select by its stable id, then by its name when that
    names one select."""
    cands: list[str] = []
    if widget_id and score_stability("id", widget_id) == STABLE:
        cands.append(f"id={widget_id}")
    if found["id"] and score_stability("id", found["id"]) == STABLE:
        cands.append(f"xpath=//select[@id={_xpath_string_literal(found['id'])}]{step}")
    if found["name"]:
        by_name = f"xpath=//select[@name={_xpath_string_literal(found['name'])}]"
        if await root.locator(by_name).count() == 1:
            cands.append(by_name + step)
    return cands


async def select_text(select_loc) -> str:
    """The ``<select>``'s chosen option text (``SELECT_TEXT_JS``); "" also when it cannot be read."""
    try:
        return await select_loc.evaluate(SELECT_TEXT_JS, timeout=CLICK_MS) or ""
    except Exception as e:
        logger.debug("record tier: select text (%s)", type(e).__name__)
        return ""


async def other_option(select_loc, value: str) -> str:
    """The text of the ``<select>``'s first option that is enabled, has a non-empty value and a text that does not
    ``shows`` ``value`` ("Dark Red" is no other option for "Red"; a blank text cannot be picked); "" when none is,
    on a multi-select, or when the select cannot be read."""
    try:
        texts = await select_loc.evaluate(OTHER_OPTIONS_JS, timeout=CLICK_MS)
    except Exception as e:
        logger.debug("record tier: other option (%s)", type(e).__name__)
        return ""
    return next((t for t in texts if t.strip() and not shows(t, value)), "")


def _widget_score(locator: str) -> int:
    """The re-rank's own score for the widget locator's shapes (tasks/workflow.py re-scores every entry itself)."""
    if locator.startswith("id="):
        return 100
    return 28 if "@id=" in locator else 18


def _describe_widget(result: dict, widget: dict, ctx: str | None) -> None:
    """Rewrite ``result`` to the hidden select's widget. After the agent loop bs re-ranks every result from its
    ``all_locators`` and forces an ``id=`` locator for a stable ``element_info.id`` (tasks/workflow.py): left on the
    select, both would put the select back."""
    loc = add_frame(widget["locator"], ctx)
    entry = {
        "type": "record-widget",
        "locator": loc,
        "priority": 0,
        "strategy": "hidden select widget (record tier)",
        "count": 1,
        "unique": True,
        "valid": True,
        "validated": True,
        "validation_method": "playwright",
        "stability": widget["stability"],
        "quality_score": _widget_score(widget["locator"]),
    }
    result.update(
        best_locator=loc,
        stability=widget["stability"],
        all_locators=[entry],
        element_info=dict(widget["element_info"]),
    )
    for key in ("element_type", "dropdown_framework", "select_id"):
        result.pop(key, None)


async def apply_record_result(
    result: dict, record_out: dict, root, opener_loc, iframe_context: str | None = None
) -> None:
    """Put the record tier's outcome (``record_out``, filled by the step) on the element ``result``."""
    handle = record_out.pop("opener_handle", None)
    try:
        outcome = record_out.get("outcome")
        if outcome in REFUSAL_ERRORS:
            result.update(
                found=False,
                best_locator=None,
                record_tier=outcome,
                error=REFUSAL_ERRORS[outcome],
            )
        elif outcome == "recorded":
            ctx = iframe_context or result.get("iframe_context")
            result["option_locator"] = record_out["option_locator"]
            result["option_typed"] = bool(record_out.get("option_typed"))
            read = await _read_locator(result, record_out, handle, root, opener_loc, iframe_context)
            result["read_locator"] = read
            if read:  # bs's framed-result rule: an ordinal frame hop is positional, else judged inside the frame
                result["read_stability"] = (
                    POSITIONAL
                    if is_positional_locator(read)
                    else classify_locator(strip_frame(read, ctx))
                )
            if record_out.get("widget"):  # a hidden select chosen through its widget
                _describe_widget(result, record_out["widget"], ctx)
    finally:
        await _dispose(handle)
