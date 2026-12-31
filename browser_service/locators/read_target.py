"""
Read-address rule (bs #31, owner-approved 2026-10-03/04).

On a READ step a locator must never carry the value it reads — a heading's
word, today's first product name. Such a locator proves only that the word is
somewhere on the page, and it breaks on the next run when the data changes
(flipkart 2026-10-02: two runs one minute apart, two different first products).

When the chosen read locator carries the observed text (any displayed-text
form, any length), the address is rebuilt from what the agent POINTED at —
the indexed element, then the element under its vision point — never from the
text. The element must show the observed text in one of its own texts, its
direct text included (a close link or a required-field star inside it does not
count); when the pointed node shows nothing or only part of that text, its
nearest three ancestors may confirm instead. Its address is the first
structural candidate (stable id, test id, repeated container + position +
shortest inner selector, class, anchored short path, then the xpath
fallbacks) that is stable, value-free, matches once and is the same node,
with Playwright's `>> visible=true` filter for a hidden twin. The last source
looks under a see-through cover at the agent's point (``_under_cover_source``). The candidate
script never builds on a token Python scores volatile, and writes a class or
id that would need a CSS backslash as a quoted attribute, because Robot
Framework strips backslashes.
Nothing confirmed → found=False with the reason; registration.py asks the
agent once more, then reports the element not found. A locate-only step (NLRF
#162: a wait / hover / upload / count, flagged ``locate_only`` by NLRF) reads no value:
its text locator stays when it lands on the pointed element, is re-aimed to
the pointed address otherwise, and is never refused. Inside an iframe (bs #73
b) the agent's point is page-level and unusable, so the locator, minus its
frame hop, must match once in the frame and show the observed text itself; its
address is built as above and the frame is put back (a locate-only step there
is untouched). Stated limit: a decoy that is the only match in the frame is
addressed, not refused. A row's own words in front ("li:has-text(...) >> ") stay, the value read behind them
does not: the element is named in that row by its structure. The words go too when they hold the whole value,
or when the step counts its rows and does not name this one. Untouched: non-read actions, collections,
shadow-root elements without another address, and everything when ENABLE_ACTION_FIT=false.

Referenced by: agent/actions.py, locators/smart_locator.py (the own-text rule),
locators/pointed_identity.py (what counts as drawn), locators/list_read.py (the walk by the whole text)
Depends on: locators/action_fit.py, locators/css_tokens.py, locators/frame_locator.py,
locators/hidden_value.py, locators/stability.py
"""

import asyncio
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from browser_service.locators.action_fit import FIT_READ_TIMEOUT_MS, READ_ACTIONS
from browser_service.locators.css_tokens import quote_value, robot_safe
from browser_service.locators.frame_locator import add_frame, apply_frame_to_result, strip_frame
from browser_service.locators.hidden_value import HIDES_TEXT_JS, HIDES_VALUE_JS
from browser_service.locators.stability import (
    PLACE_WORDS,
    STABLE,
    classify_locator,
    has_machine_id,
    is_positional_locator,
    is_volatile_attr_name,
    score_stability,
)

logger = logging.getLogger(__name__)

# How far up the ancestor chain the card / row search looks. Measured on
# live amazon.in (2026-09-16): the repeated s-search-result card sits 14
# ancestors above the product title, behind intra-card wrappers, so a
# shallower walk gives up inside one card and finds no card address.
CONTAINER_WALK_MAX_ANCESTORS = 16

# Same band as the nth-child strategy — structural and positional.
READ_TARGET_PRIORITY = 9

_Q = r"(?:\"([^\"]*)\"|'([^']*)')"
_VALUE_PARTS = (
    re.compile(r"(?:^|>>|\s)text\s*=\s*" + _Q),
    re.compile(r":(?:has-text|text|text-is)\(\s*" + _Q + r"\s*\)"),
    re.compile(r"\[\s*(?:title|aria-label|alt|placeholder)\s*[*^$~|]?=\s*" + _Q + r"\s*\]"),
    re.compile(r"role\s*=\s*[\w-]+\s*\[[^\]]*\bname\s*[*^$~|]?=\s*" + _Q),
    re.compile(r"text\(\)\s*=\s*" + _Q),
    re.compile(r"contains\(\s*(?:text\(\)|\.|normalize-space\([^)]*\))\s*,\s*" + _Q + r"\s*\)"),
    re.compile(r"normalize-space\([^)]*\)\s*=\s*" + _Q),
    re.compile(r"@(?:title|aria-label|alt|placeholder)\s*=\s*" + _Q),
)


def normalize_text(text: Any) -> str:
    """Casefold, collapse whitespace (NBSP included), drop a trailing ellipsis."""
    return " ".join(str(text or "").split()).casefold().rstrip(".…").rstrip()


def names_text(words: Optional[str], text: Optional[str]) -> bool:
    """True when ``words`` hold ``text`` as whole words; a text cut inside a word ("Smith...") names "Smithsonian"."""
    end = "" if re.search(r"\w(?:\.\.\.|…)$", str(text or "").rstrip()) else r"(?!\w)"
    return bool(re.search(rf"(?<!\w){re.escape(normalize_text(text))}{end}", normalize_text(words)))


_HAS_TEXT_ANY = re.compile(r":(?:has-text|text|text-is)\(([^)]*)\)")


def displayed_literals(locator: str) -> List[str]:
    """Every displayed-text literal the locator matches on (text=, :has-text, title / aria-label / alt / placeholder, role name, xpath text forms), quoted or unquoted."""
    out: List[str] = []
    for pattern in _VALUE_PARTS:
        for m in pattern.finditer(locator or ""):
            out.append(next((g for g in m.groups() if g is not None), ""))
    # Unquoted forms, parsed without a backtracking regex: `text=Foo bar` as a
    # whole `>>` hop (or `>>>` frame hop), and `:has-text(Foo)`.
    for part in re.split(r">>>?", locator or ""):
        hop = part.strip()
        if hop[:5].lower() == "text=" and hop[5:6] not in ("'", '"'):
            out.append(hop[5:].strip())
    for m in _HAS_TEXT_ANY.finditer(locator or ""):
        inner = m.group(1).strip()
        if inner[:1] not in ("'", '"'):
            out.append(inner)
    return out


def _holds(text: str, part: str) -> bool:
    """``part`` inside ``text``: a substring when both are >= 3 characters, else a whole word (a read of
    "12" is inside "12 new"; "No" is not inside "Notifications", "1" is not inside "Page 10")."""
    if len(part) >= 3 and len(text) >= 3:
        return part in text
    return re.search(r"(?<!\w)" + re.escape(part) + r"(?!\w)", text) is not None


def carries_value(locator: str, observed: Optional[str]) -> bool:
    """True when the locator matches on the observed text: equal, or one holds the other (_holds)."""
    value = normalize_text(observed)
    if not value:
        return False
    for literal in displayed_literals(locator):
        lit = normalize_text(literal)
        if lit and (lit == value or _holds(lit, value) or _holds(value, lit)):
            return True
    return False


def own_text_equals(own: Optional[str], observed: Optional[str]) -> bool:
    """True when an element's own text shows the observed text (normalised), a trailing ... allowed on either side."""
    o, v = normalize_text(own), normalize_text(observed)
    if not o or not v:
        return False
    if o == v:
        return True
    if str(observed).rstrip().endswith(("...", "…")) and o.startswith(v):
        return True
    return str(own).rstrip().endswith(("...", "…")) and v.startswith(o)


def own_texts_match(texts: List[Optional[str]], observed: Optional[str]) -> bool:
    """The element shows what the agent saw in ANY of its own texts."""
    return any(own_text_equals(t, observed) for t in texts or [])


# Every text the element itself shows or announces: rendered text, a control's
# value / placeholder, an image's alt, the title tooltip, the aria-label — and
# its DIRECT text: its own child text nodes only, whitespace-collapsed (a flash
# message with a close link, a label with a required star).
# A field that hides its value (password / secret-marked) shows NONE of its typed text: innerText,
# value and direct child text read '' there (a React textarea keeps the text as a child). So does the
# innerText of a box around a marked field.
OWN_TEXT_JS = (
    "el => { const h = "
    + HIDES_VALUE_JS
    + "(el); return ["
    + HIDES_TEXT_JS
    # the value of a <meter>, <progress> or <li> is a number that the element does not show
    + "(el) ? '' : (el.innerText || '').trim(), h || typeof el.value !== 'string' ? '' : el.value,"
    + """ el.getAttribute('placeholder') || '',
    el.getAttribute('alt') || '', el.getAttribute('title') || '', el.getAttribute('aria-label') || '',
    h ? '' : Array.from(el.childNodes).filter(n => n.nodeType === 3).map(n => n.nodeValue).join('')
      .replace(/\\s+/g, ' ').trim()]; }"""
)

PAINTED_JS = """
    // What a person sees of an element beside its text. ``s`` is a computed style.
    const PICTURES = 'img,svg,canvas,video,iframe,object,embed,progress,meter';
    const isSeen = (n) => n.checkVisibility({opacityProperty: true, visibilityProperty: true});
    const clearColour = (c) => c === 'transparent' || /^rgba\\(.*, 0\\)$|\\/ 0\\)$/.test(c);
    const fillDrawn = (s) => !clearColour(s.backgroundColor) || s.backgroundImage !== 'none'
        || (s.backdropFilter || 'none') !== 'none';
    const borderDrawn = (s) => ['Top', 'Right', 'Bottom', 'Left'].some(
        (side) => parseFloat(s[`border${side}Width`]) > 0 && !clearColour(s[`border${side}Color`]));
    const edgeDrawn = (s) => s.boxShadow !== 'none' || borderDrawn(s);
    // An icon font or a cross drawn by CSS; a clearfix (a blank text without a fill) is not drawn.
    const pseudoDrawn = (n, edge = edgeDrawn) => ['::before', '::after'].some((which) => {
        const s = getComputedStyle(n, which);
        if (['none', 'normal'].includes(s.content) || s.display === 'none'
            || s.visibility !== 'visible' || s.opacity === '0') return false;
        return !/^["']\\s*["']$/.test(s.content) || fillDrawn(s) || edge(s);
    });
"""

# Up to 3 ancestors of the source node (stopping before body): the own texts of
# each, in order. Read only when the node itself does not match and may walk up
# (_may_walk_up) — an ancestor's innerText can be a whole table. Text never FINDS
# a node — it only confirms one the agent pointed at, or one that contains the
# agent's point.
# With ``sent`` (the whole text of a box) the walk goes on until a text is longer than that.
ANCESTOR_CONFIRM_LIMIT = 3
ANCESTOR_TEXTS_JS = (
    "(el, sent) => { const own = "
    + OWN_TEXT_JS
    + "; const size = (t) => t.replace(/\\s+/g, '').length; const out = []; let n = el.parentElement;"
    + " for (let i = 0; (sent !== null || i < "
    + str(ANCESTOR_CONFIRM_LIMIT)
    + ") && n && n.tagName !== 'BODY' && n.tagName !== 'HTML'; i++, n = n.parentElement) {"
    + " const texts = own(n); if (sent !== null && size(texts[0]) > size(sent)) break;"
    + " out.push(texts); } return out; }"
)
ANCESTOR_AT_JS = (
    "(el, k) => { let n = el; for (let i = 0; i < k; i++) n = n.parentElement; return n; }"
)

# Every token the candidate script may build on, for the element and ALL its
# ancestors: [kind, value] with the same kinds the candidates' tokens use — ids,
# classes, data-* attribute NAMES and the VALUES of the attributes it builds on
# (its SHARED_ATTRS, the test ids among them). Python scores them and the
# volatile ones go back into STRUCTURAL_CANDIDATES_JS so it never builds on one.
TOKENS_JS = """el => { const out = [];
  const VALUE_ATTRS = ['data-component-type', 'data-testid', 'data-test', 'data-qa', 'data-cy', 'role'];
  for (let n = el; n && n.nodeType === 1; n = n.parentElement) {
    if (n.id) out.push(['id', n.id]);
    for (const c of Array.from(n.classList || [])) out.push(['class', c]);
    for (const at of Array.from(n.attributes)) {
      if (VALUE_ATTRS.includes(at.name) && at.value) out.push([at.name, at.value]);
      // a data-* NAME is a token too (containerBases builds tag[data-x])
      if (at.name.startsWith('data-')) out.push(['attr-name', at.name]);
    }
  }
  return out; }"""


def _is_volatile_token(kind: str, value: str) -> bool:
    """One verdict for a token: an attribute NAME by is_volatile_attr_name, a value by score_stability."""
    if kind == "attr-name":
        return is_volatile_attr_name(value)
    return score_stability(kind, value, segments=False) != STABLE


STRUCTURAL_CANDIDATES_JS = """(el, volatile) => {
  // Tokens Python scored volatile are never built on.
  const V = new Set((volatile || []).map(([k, v]) => k + '\\n' + v));
  const vol = (k, v) => V.has(k + '\\n' + v);
  const esc = s => CSS.escape(s);
  // A token goes into a selector as-is when CSS.escape leaves it unchanged; otherwise in
  // the quoted attribute form, which needs no backslash (Robot Framework strips
  // backslashes) — class → tag[class~="token"], id → [id="token"]. A token holding a
  // double quote or a backslash cannot be quoted safely: null, the token is skipped.
  const clsSel = c => esc(c) === c ? '.' + esc(c)
    : (c.includes('"') || c.includes('\\\\') ? null : `[class~="${c}"]`);
  // An id not starting with a letter or underscore is quoted too: NLRF adds css= only to a
  // cell matching ^[#.][A-Za-z_], so `#-side` would become a Robot comment.
  const idSel = v => (esc(v) === v && /^[A-Za-z_]/.test(v)) ? '#' + esc(v)
    : (v.includes('"') || v.includes('\\\\') ? null : `[id="${v}"]`);
  const okClass = c => !vol('class', c) && clsSel(c) !== null;
  const ROWS = ['TR', 'LI', 'ARTICLE'];
  const POS = ['TR', 'LI', 'ARTICLE', 'TD', 'TH'];
  const classesOf = n => Array.from(n.classList || []);
  const out = [];
  const add = (kind, locator, tokens) => out.push({kind, locator, tokens});
  const tag = el.tagName.toLowerCase();
  if (el.id && !vol('id', el.id))
    add('id', /^[A-Za-z][\\w-]*$/.test(el.id) ? `id=${el.id}` : `[id="${el.id}"]`, [['id', el.id]]);
  for (const a of ['data-testid', 'data-test', 'data-qa', 'data-cy']) {
    const v = el.getAttribute(a);
    if (v && !v.includes('"') && !vol(a, v)) add('test-id', `[${a}="${v}"]`, [[a, v]]);
  }
  // The root's own address is its tag: <html> / <body> is always unique and its class may exist only in discovery.
  if (['HTML', 'BODY'].includes(el.tagName)) { add('tag', tag, []); return out; }
  // The first class that is not volatile and can be written.
  const firstClass = n => classesOf(n).find(okClass);
  const step = n => { const c = firstClass(n); return n.tagName.toLowerCase() + (c ? clsSel(c) : ''); };
  const stepTokens = n => { const c = firstClass(n); return c ? [['class', c]] : []; };
  // The shortest selector that finds exactly el inside container a: tag.class, tag, then the
  // hop path with R2 pins.
  const innerSel = (a, fromTop) => {
    const tries = [];
    const c = firstClass(el);
    if (c) tries.push([`${tag}${clsSel(c)}`, [['class', c]]]);
    tries.push([tag, []]);
    const hops = [], hopTokens = [];
    for (let n = el; n !== a; n = n.parentElement) {
      let h = step(n);
      const same = Array.from(n.parentElement.children).filter(s => s.matches(h));
      if (same.length > 1 || POS.includes(n.tagName))
        h += `:nth-of-type(${Array.from(n.parentElement.children).filter(s => s.tagName === n.tagName).indexOf(n) + 1})`;
      hops.unshift(h);
      hopTokens.push(...stepTokens(n));
    }
    tries.push([hops.join(' > '), hopTokens]);
    if (fromTop) tries.push([':scope > ' + hops.join(' > '), hopTokens]);
    for (const [s, t] of tries) {
      const m = a.querySelectorAll(s);
      if (m.length === 1 && m[0] === el) return [s, t];
    }
    return null;
  };
  // R1 + same shape: a container is a shared data-* VALUE (data-component-type, …), a shared
  // data-* attribute NAME, a shared class, or a row/list tag; its peers must each hold exactly
  // one element the inner selector finds. Never a bare div.
  const SHARED_ATTRS = ['data-component-type', 'data-testid', 'data-test', 'data-qa', 'data-cy', 'role'];
  const containerBases = a => {
    const t = a.tagName.toLowerCase();
    const out = [];
    for (const at of SHARED_ATTRS) {
      const v = a.getAttribute(at);
      if (v && !v.includes('"') && !vol(at, v)) out.push([`[${at}="${v}"]`, [[at, v]]]);
    }
    for (const at of Array.from(a.attributes))
      if (at.name.startsWith('data-') && !SHARED_ATTRS.includes(at.name)
          // a data-* NAME the parent carries too (Vue's scoped data-v-<hash> is on every
          // element of a component) is not a container mark; nor is a build-generated name.
          && !(a.parentElement && a.parentElement.hasAttribute(at.name))
          && !vol('attr-name', at.name))
        out.push([`${t}[${at.name}]`, [['attr-name', at.name]]]);
    for (const c of classesOf(a).filter(okClass)) out.push([`${t}${clsSel(c)}`, [['class', c]]]);
    if (ROWS.includes(a.tagName)) out.push([t, []]);
    return out;
  };
  const anchorOf = n => {
    for (let a = n.parentElement; a; a = a.parentElement) {
      // A volatile id / test id / class is skipped and the walk goes on.
      if (a.id && !vol('id', a.id) && idSel(a.id) !== null) return [idSel(a.id), a, [['id', a.id]]];
      for (const t of ['data-testid', 'data-test']) {
        const v = a.getAttribute(t);
        if (v && !v.includes('"') && !vol(t, v)) return [`[${t}="${v}"]`, a, [[t, v]]];
      }
      const c = firstClass(a);
      if (c && document.querySelectorAll(`${a.tagName.toLowerCase()}${clsSel(c)}`).length === 1)
        return [`${a.tagName.toLowerCase()}${clsSel(c)}`, a, [['class', c]]];
    }
    return null;
  };
  // A class of <html> / <body> is always unique and may exist only in the discovery browser
  // (an extension's, a theme's): it scopes nothing, so it never prefixes an address.
  const scopes = anc => !(['HTML', 'BODY'].includes(anc[1].tagName) && anc[2][0][0] === 'class');
  let cardFound = false;
  for (let a = el.parentElement, depth = 0; a && a.parentElement && depth < __MAX_DEPTH__ && !cardFound;
       a = a.parentElement, depth++) {
    const inner = innerSel(a);
    if (!inner) continue;
    const [innerS, innerTokens] = inner;
    for (const [base, baseTokens] of containerBases(a)) {
      const peers = Array.from(a.parentElement.children).filter(p => p !== a && p.matches(base)
        && p.querySelectorAll(innerS).length === 1);
      if (!peers.length && !ROWS.includes(a.tagName)) continue;   // a lone row still means "row 1"
      const sel = (a.parentElement.tagName === 'TBODY' ? 'tbody > ' : '') + base;
      let scope = '', scopeTokens = [], root = document;
      const anc = anchorOf(a);
      if (anc && scopes(anc) && document.querySelectorAll(sel).length !== anc[1].querySelectorAll(sel).length)
        [scope, root, scopeTokens] = [anc[0] + ' >> ', anc[1], anc[2]];
      const index = Array.from(root.querySelectorAll(sel)).indexOf(a);
      if (index < 0) continue;
      add('card-path', `${scope}${sel} >> nth=${index} >> ${innerS}`, [...scopeTokens, ...baseTokens, ...innerTokens]);
      cardFound = true;
      break;
    }
  }
  // Its place inside each row around it, for a row that is found by its words (structural_address).
  for (let a = el.parentElement; a; a = a.parentElement) {
    const inside = ['TR', 'LI'].includes(a.tagName) && innerSel(a, true);
    if (inside) add('in-row', ...inside);
  }
  const cls = classesOf(el).filter(okClass);
  for (const c of cls) add('class', `${tag}${clsSel(c)}`, [['class', c]]);
  if (cls.length > 1) add('class', tag + cls.map(clsSel).join(''), cls.map(c => ['class', c]));
  // Anchored short path: the nearest uniquely identifiable ancestor (id, test id or a class
  // unique in the document) and the shortest selector inside it — generic, usually position-free.
  const near = anchorOf(el);
  if (near) {
    const inside = innerSel(near[1]);
    const scoped = scopes(near);
    if (inside) add('anchored-path', scoped ? `${near[0]} >> ${inside[0]}` : inside[0],
                    scoped ? [...near[2], ...inside[1]] : inside[1]);
  }
  const xpathOf = (node, stopAtId) => {
    const parts = [];
    for (let n = node; n && n.nodeType === 1; n = n.parentElement) {
      if (stopAtId && n !== node && n.id && !vol('id', n.id)) {
        parts.unshift(`//*[@id="${n.id}"]`); return [parts.join('/'), n.id];
      }
      let i = 1;
      for (let s = n.previousElementSibling; s; s = s.previousElementSibling) if (s.tagName === n.tagName) i++;
      parts.unshift(`${n.tagName.toLowerCase()}[${i}]`);
    }
    return ['/' + parts.join('/'), null];
  };
  const [anchored, anchorId] = xpathOf(el, true);
  if (anchorId) add('anchored-xpath', 'xpath=' + anchored, [['id', anchorId]]);
  add('absolute-xpath', 'xpath=' + xpathOf(el, false)[0], []);
  return out;
}""".replace("__MAX_DEPTH__", str(CONTAINER_WALK_MAX_ANCESTORS))

# The page itself is no element that was pointed at (empty space).
ELEMENT_FROM_POINT_JS = """([x, y]) => {
    const e = document.elementFromPoint(x, y);
    return e && !['body', 'html'].includes(e.localName) ? e : null; }"""


async def _unique_same(search_context, locator: str, handle) -> bool:
    try:
        loc = search_context.locator(locator)
        if await loc.count() != 1:
            return False
        same = await loc.evaluate("(el, t) => el === t", handle, timeout=FIT_READ_TIMEOUT_MS)
    except Exception:
        return False
    return same is True


_VISIBLE_RETRY_KINDS = frozenset({"id", "test-id", "class", "anchored-path"})


async def _volatile_tokens(handle) -> List[List[str]]:
    """The [kind, value] tokens of the element and all its ancestors that Python scores volatile; [] when they cannot be read."""
    try:
        tokens = await handle.evaluate(TOKENS_JS)
    except Exception as e:
        logger.info(f"   ⚠️ Read-address token read failed: {e}")
        return []
    seen = set()
    volatile: List[List[str]] = []
    for kind, value in tokens or []:
        if (kind, value) in seen:
            continue
        seen.add((kind, value))
        if _is_volatile_token(kind, value):
            volatile.append([kind, value])
    return volatile


def _may_ship(cand: Dict[str, Any], observed: str) -> bool:
    """A candidate without the value, without a volatile token (a backstop), and one Robot Framework can read (bs #60)."""
    if any(_is_volatile_token(kind, value) for kind, value in cand["tokens"]):
        return False
    return not carries_value(cand["locator"], observed) and robot_safe(cand["locator"])


async def structural_address(
    search_context, handle, observed: str, row: str = ""
) -> Optional[Dict[str, Any]]:
    """The first structural address of the element that is stable, value-free, unique and the same node — with Playwright's `>> visible=true` filter for a hidden twin — or None. ``row``: the address of its row by the row's words; it takes the place of a row number."""
    volatile = await _volatile_tokens(handle)
    try:
        candidates = await handle.evaluate(STRUCTURAL_CANDIDATES_JS, volatile)
    except Exception as e:
        logger.info(f"   ⚠️ Read-address candidate read failed: {e}")
        return None
    in_row_too = row and not carries_value(row, observed)
    candidates = [c for c in candidates or [] if _may_ship(c, observed)]
    places = [c["locator"] for c in candidates if c["kind"] == "in-row"]
    for cand in candidates:
        locator = cand["locator"]
        if cand["kind"] == "in-row":
            continue
        alone = await _unique_same(search_context, locator, handle)
        if in_row_too and not (alone and cand.get("kind") in ("id", "test-id")):
            # Its like may stand in the row twice: then its place there, before a place on the whole page.
            for inside in (locator.rpartition(" >> ")[2], *(places if alone else ())):
                in_row = f"{row} >> {inside}"
                if await _unique_same(search_context, in_row, handle):
                    return {"locator": in_row, "kind": "named-row"}
        if alone:
            return {"locator": locator, "kind": cand.get("kind", "")}
        # A hidden copy (display:none menu, responsive twin) makes an otherwise
        # good address match twice — Playwright's visibility filter keeps the real one.
        if cand.get("kind") in _VISIBLE_RETRY_KINDS and await _unique_same(
            search_context, locator + " >> visible=true", handle
        ):
            return {"locator": locator + " >> visible=true", "kind": cand.get("kind", "")}
    return None


# A card / row address: its rows, the number of the one meant, and the element inside it.
_CARD_PATH_RE = re.compile(r"(.+)( >> nth=\d+) >> (.+)")
# The step counts the rows itself: "the first product", "row 1", "the third card"; not "in the first table" or
# "the last name".
_ROW_PLACE_RE = re.compile(
    PLACE_WORDS + r"\b(?! name\b| (?:\w+ )?(?:table|list|column|section|page|tab)\b)"
    r"|\b(?:latest|newest|oldest|top|cheapest|highest|lowest|next)\b"
    r"|\b(?:row|item|card|product|result|entry|line|record) (?:number |no\.? )?#?\d{1,3}\b",
    re.IGNORECASE,
)
# The row a row-anchored address starts with (smart_locator.py ``_upgrade_to_row_anchor``).
_ROW_IN_FRONT_RE = re.compile(r"(?:tr|li):has-text\((?:\"[^\"]*\"|'[^']*')\)(?= >> )")
# The text of each element of the row beside ``el``.
_BESIDE_JS = """(row, el) => [...new Set([...row.querySelectorAll('*')]
  .filter(n => !n.contains(el) && !el.contains(n) && !n.matches('script, style, option'))
  .map(n => n.textContent.trim().replace(/\\s+/g, ' ')).filter(t => t.length > 1 && t.length <= 80))]"""


async def _named_row(
    search_context, address: str, words: Optional[str], anchor: Optional[str], observed: str
) -> Optional[str]:
    """A card / row ``address`` with the words the step names that row by in place of its number
    (``tr:has-text("Jason"):has-text("Doe") >> td:nth-of-type(4)``), or None: the step does not name it, counts
    the rows itself, the words are in more than one row, or they hold the value being read.

    A word is the whole text of an element beside the read one, written the same in the step, or the agent's row
    text when the step has it too."""
    parts = _CARD_PATH_RE.fullmatch(address)
    if not parts or not words:
        return None
    rows, place, inside = parts.groups()
    words, anchor = " ".join(words.split()), " ".join((anchor or "").split())
    handle = await search_context.locator(address).element_handle(timeout=FIT_READ_TIMEOUT_MS)
    beside = await search_context.locator(rows + place).evaluate(
        _BESIDE_JS, handle, timeout=FIT_READ_TIMEOUT_MS
    )
    said = [t for t in beside if re.search(rf"(?<!\w){re.escape(t)}(?!\w)", words)]
    if anchor and names_text(words, anchor) and any(names_text(t, anchor) for t in beside):
        said.append(anchor)
    named = {normalize_text(t): t for t in reversed(said)}
    named = {k: t for k, t in named.items() if not any(k != o and names_text(o, k) for o in named)}
    names = [quote_value(t) for t in reversed(named.values())]
    rest = words
    for t in named.values():
        if t.isdigit():  # "row 12" is a place, also when a cell of that row shows 12
            continue
        rest = re.sub(re.escape(t), " ", rest, flags=re.IGNORECASE)
    if not names or not all(names) or _ROW_PLACE_RE.search(rest):
        return None
    # A class of a table row is often its stripe or its state: the words say which row it is.
    rows = re.sub(r"(^|>> )(?:tbody > )?tr[^\s>]*$", r"\1tr", rows)
    rows += "".join(f":has-text({name})" for name in names)
    new = f"{rows} >> {inside}"
    if carries_value(new, observed) or not robot_safe(new):
        return None
    one_row = await search_context.locator(rows).count() == 1
    return new if one_row and await _unique_same(search_context, new, handle) else None


def _row_by_place(words: Optional[str], row: str) -> bool:
    """The step counts its rows ("the first row") and its own words do not name this ``row``; the 3 of "row 3" is no name."""
    name = displayed_literals(row)[0].strip()
    return bool(_ROW_PLACE_RE.search(words or "")) and (
        name.isdigit() or not names_text(words, name)
    )


async def _steadier_address(
    search_context,
    locator: str,
    words: Optional[str],
    anchor: Optional[str],
    observed: str,
    row: str = "",
) -> Optional[Dict[str, Any]]:
    """Another address of the element a read step found: its row by its name; for an id a machine makes anew also
    its own place (never the value read, bs #31). None: today's address stays. ``row``: the row in front of
    ``locator`` when that one may not ship: any address without the value will do then. A step that counts its
    rows keeps its place (``_row_by_place``)."""
    handle = await search_context.locator(locator).element_handle(timeout=FIT_READ_TIMEOUT_MS)
    observed = observed or await handle.evaluate("e => e.textContent")
    address = await structural_address(search_context, handle, observed)
    if not address:
        return None
    named = await _named_row(search_context, address["locator"], words, anchor, observed)
    if named:
        address = {"locator": named, "kind": "named-row"}
    elif row:
        if not _row_by_place(words, row):
            address = await structural_address(search_context, handle, observed, row) or address
    elif not has_machine_id(locator) or address["kind"].endswith("xpath"):
        return None
    return {**address, "source": "found element"}


POINTED_SOURCE = "pointed element"


async def _pointed_sources(search_context, element_data, point) -> List[Tuple[str, Any]]:
    sources: List[Tuple[str, Any]] = []
    xpath = ((element_data or {}).get("xpath") or "").strip()
    if xpath:
        try:
            handle = await search_context.locator("xpath=/" + xpath.lstrip("/")).element_handle(
                timeout=FIT_READ_TIMEOUT_MS
            )
            if handle:
                sources.append((POINTED_SOURCE, handle))
        except Exception as e:
            logger.info(f"   ⚠️ Read-address: indexed element not reachable: {e}")
    if point is not None:
        try:
            js_handle = await search_context.evaluate_handle(
                ELEMENT_FROM_POINT_JS, [point[0], point[1]]
            )
            handle = js_handle.as_element()
            if handle:
                sources.append(("screen point", handle))
        except Exception as e:
            logger.info(f"   ⚠️ Read-address: vision point lookup failed: {e}")
    return sources


def _short(text: Any) -> str:
    return normalize_text(text)[:40]


def without_gaps(text: Any) -> str:
    """``normalize_text`` without its spaces: an inline button reads "PortlandDelete" in the page and "Portland
    Delete" in what the agent sends. A gap between two digits stays: the cells 1 and 2 are not 12."""
    return re.sub(r"(?<!\d)\s|\s(?!\d)", "", normalize_text(text))


def _may_walk_up(own: List[Any], observed: str, form=normalize_text) -> bool:
    """Walk up only from a node whose own rendered text is empty or a FRAGMENT of what the agent saw ("John" in "Welcome John"); a node with its own other text ("edit", a select's options) is not a fragment of it."""
    src = form(own[0] if own else "")
    return not src or src in form(observed)


async def _confirmed_node(
    handle, observed: str, whole: bool = False
) -> Tuple[Any, Optional[List[Any]]]:
    """The pointed node, or the first of its nearest ancestors, whose own texts show the observed text, with the pointed node's own texts: (node, own); (None, own) when nothing confirms; (None, None) when the node cannot be read. ``whole``: only a node whose WHOLE rendered text is the observed one, spaces aside, and as far up as the text allows (locators/list_read.py)."""

    def shows(own):
        if whole:
            return without_gaps(own[0] if own else "") == without_gaps(observed)
        return own_texts_match(own, observed)

    form = without_gaps if whole else normalize_text
    try:
        chain = [list(await handle.evaluate(OWN_TEXT_JS) or [])]
    except Exception:
        return None, None
    # The ancestors are read only on a miss the guard allows — an ancestor's innerText can
    # be a whole table, and an ancestor match from a node the guard refuses is never used.
    if not shows(chain[0]) and _may_walk_up(chain[0], observed, form):
        try:
            above = await handle.evaluate(ANCESTOR_TEXTS_JS, observed if whole else None)
            chain += [list(own or []) for own in above or []]
        except Exception as e:
            logger.info(f"   ⚠️ Read-address: ancestor texts not readable: {e}")
    hit = next((k for k, own in enumerate(chain) if shows(own)), None)
    if hit is None:
        return None, chain[0]
    if hit == 0:
        return handle, chain[0]
    try:
        node = (await handle.evaluate_handle(ANCESTOR_AT_JS, hit)).as_element()
    except Exception:
        node = None
    # An ancestor that cannot be reached is skipped silently, like an unreadable node.
    return (node, chain[0]) if node is not None else (None, None)


PIXEL_SOURCE = "screen point read as pixels"


def _log_pixel_declined(pixel_point, reason: str, source: str = PIXEL_SOURCE) -> None:
    """One line when the pixel source was tried and declined, so a count of zero confirms can be read (bs #75). Other sources log nothing."""
    if source == PIXEL_SOURCE:
        logger.info(
            f"   📎 READ ADDRESS: the agent's point read as pixels {pixel_point} was declined: "
            f"{reason} (signal: read-address-pixel-declined)"
        )


async def _only_match_holds(search_context, observed: str, handle) -> Tuple[Optional[str], Any]:
    """G1: exactly one element shows the observed text AND the element under the pixel point lies inside it. Returns (None, the one match) when it holds, else (the reason, None). #31 confirms by a wider rule than get_by_text (case-folded, direct text, attributes), so a count alone would let a near-twin under the point be confirmed silently."""
    # exact=True: whole text, whitespace-normalised, case-sensitive; the smallest element holding it.
    only = search_context.get_by_text(observed, exact=True)
    shown = await only.count()
    if shown != 1:
        return f"the text is shown {shown} times, not once", None
    if not await only.evaluate("(m, h) => m.contains(h)", handle, timeout=FIT_READ_TIMEOUT_MS):
        return "the element under it is not inside the one element showing the text", None
    # Raises (caught as "the lookup failed") if the match vanished; never returns None.
    return None, await only.element_handle(timeout=FIT_READ_TIMEOUT_MS)


async def _pixel_source(
    search_context, observed: str, pixel_point: Tuple[float, float]
) -> Optional[Tuple[str, Any]]:
    """The one element showing the observed text, when the element under the agent's raw point (read as screen pixels) lies inside it, so another element with the same text can never be confirmed silently (bs #75 G1). Any failure is no source: today's refusal, logged with its reason."""
    try:
        if not observed.strip():
            _log_pixel_declined(pixel_point, "there is no observed text")
            return None
        js_handle = await search_context.evaluate_handle(
            ELEMENT_FROM_POINT_JS, [pixel_point[0], pixel_point[1]]
        )
        handle = js_handle.as_element()
        if handle is None:
            _log_pixel_declined(pixel_point, "no element is under it")
            return None
        reason, match = await _only_match_holds(search_context, observed, handle)
        if reason:
            _log_pixel_declined(pixel_point, reason)
            return None
        # The one match itself, never the descendant under the point: a labelled empty child would be confirmed and read ''.
        return PIXEL_SOURCE, match
    except Exception as e:
        _log_pixel_declined(pixel_point, f"the lookup failed: {e}")
        return None


COVER_SOURCE = "text under a see-through cover"

# elementFromPoint names the topmost element only; a stretched list, a card link's ::after or a click
# shield hides nothing and still is that element. What lies under the point, topmost first:
_STACK_JS = "([x, y]) => document.elementsFromPoint(x, y)"
# ... the text each shows (its whole text, its direct text) ...
_STACK_TEXTS_JS = f"""els => els.map((e) => {{
    const own = ({OWN_TEXT_JS})(e);
    return [own[0], own[6]].map((t) => t.slice(0, 2000));
}})"""
# ... and, of the elements ``hits`` that show the wanted text, the innermost: {index}, or {reason} when
# there is not exactly one, its text is not drawn at the point, or something drawn above may hide it.
# shortcut: a form field, a frame, a shadow host or an element the hit test skips (pointer-events: none)
# above the text counts as hiding it; upgrade when a real page shows one that does not.
_UNDER_COVER_JS = f"""
(els, {{x, y, hits, whole}}) => {{
    {PAINTED_JS}
    const inner = hits.filter((i) => !hits.some((k) => k !== i && els[i].contains(els[k])));
    if (inner.length !== 1) return {{reason: 'more than one element under the point shows the text'}};
    const it = els[inner[0]];
    const holds = (r, by) => x >= r.left - by && x <= r.right + by && y >= r.top - by && y <= r.bottom + by;
    // Is direct text of ``n`` drawn at the point (a few pixels beside it included)?
    const textAt = (n, by) => [...n.childNodes].some((c) => {{
        if (c.nodeType !== 3 || !c.nodeValue.trim()) return false;
        const range = document.createRange();
        range.selectNodeContents(c);
        return [...range.getClientRects()].some((r) => holds(r, by));
    }});
    // Only its direct text is the wanted one ("Orders" beside an Edit link)? Then only that counts.
    const bearer = els.find(
        (n) => (whole.includes(inner[0]) ? it.contains(n) : n === it) && textAt(n, 8));
    if (!bearer || !isSeen(bearer) || clearColour(getComputedStyle(bearer).color)) {{
        return {{reason: 'the text is not drawn at the point'}};
    }}
    const hidden = {{reason: 'something drawn above it may hide it'}};
    // An outer shadow is never painted inside its own box. An inset one, or one with a positive spread (it
    // dims a whole page), counts. The computed style names colour, x, y, blur, spread, then "inset".
    // shortcut: an outer shadow moved over the text from a box beside it is not seen; upgrade when a page has one.
    const shadowOver = (s) => s.boxShadow !== 'none' && !s.boxShadow.replace(/\\([^)]*\\)/g, '').split(',')
        .every((one) => parseFloat(one.split(' ').pop()) <= 0);
    const edgeOver = (s) => borderDrawn(s) || shadowOver(s);
    const pseudos = (n) => ['::before', '::after'].map((which) => getComputedStyle(n, which))
        .filter((s) => !['none', 'normal'].includes(s.content) && s.display !== 'none');
    for (const n of els.slice(0, els.indexOf(bearer))) {{
        if (n.shadowRoot || customElements.get(n.localName)) return hidden;
        if (!isSeen(n)) continue;
        if (n.matches(PICTURES + ',input,select,textarea') || n.ownerSVGElement) return hidden;
        if (pseudoDrawn(n, edgeOver) || textAt(n, 0)) return hidden;
        // Hit through its ::before / ::after only? Then its own colour lies elsewhere, or below.
        const itself = n.contains(bearer) ? !pseudos(n).length
            : [...n.getClientRects()].some((r) => holds(r, 0));
        if (itself && fillDrawn(getComputedStyle(n))) return hidden;
    }}
    // What the hit test does not name: a positioned ::before / ::after of the text's own element, or one
    // that takes no pointer, and any drawn element that takes no pointer.
    for (let n = bearer; n; n = n.parentElement) {{
        if (pseudos(n).some((s) => ['absolute', 'fixed'].includes(s.position) && fillDrawn(s)
            && (it.contains(n) || s.pointerEvents === 'none'))) return hidden;
    }}
    for (const n of document.querySelectorAll('*')) {{
        if (![...n.getClientRects()].some((r) => holds(r, 0)) || n.contains(bearer)) continue;
        const s = getComputedStyle(n);
        if (s.pointerEvents === 'none' && isSeen(n)
            && (n.matches(PICTURES) || fillDrawn(s) || pseudoDrawn(n, edgeOver))) return hidden;
    }}
    return {{index: inner[0]}};
}}
"""


async def _under_cover_source(
    search_context, observed: str, point: Tuple[float, float]
) -> Optional[Tuple[str, Any]]:
    """The one element under the agent's point whose own text is the observed text, when nothing drawn above it hides it. Any failure is no source: today's refusal, logged with its reason when such an element is there."""
    try:
        stack = await search_context.evaluate_handle(_STACK_JS, [point[0], point[1]])
        texts = await stack.evaluate(_STACK_TEXTS_JS)
        hits = [i for i, own in enumerate(texts) if own_texts_match(own, observed)]
        if not hits:
            return None
        whole = [i for i in hits if own_text_equals(texts[i][0], observed)]
        args = {"x": point[0], "y": point[1], "hits": hits, "whole": whole}
        verdict = await stack.evaluate(_UNDER_COVER_JS, args)
        if "index" in verdict:
            node = (
                await stack.evaluate_handle("(els, i) => els[i]", verdict["index"])
            ).as_element()
            logger.info(
                f"   📎 READ ADDRESS: under a see-through cover the point {point} shows "
                f"{_short(observed)!r} (signal: read-address-under-cover)"
            )
            return (COVER_SOURCE, node) if node else None
        reason = verdict["reason"]
    except Exception as e:
        reason = f"the lookup failed ({type(e).__name__})"
    logger.info(
        f"   📎 READ ADDRESS: the text under the cover at {point} was declined: {reason} "
        f"(signal: read-address-under-cover-declined)"
    )
    return None


INSIDE_SOURCE = "one element inside the pointed one"


async def _inside_source(search_context, observed: str, box) -> Optional[Tuple[str, Any]]:
    """The one visible element of the page that shows the observed text, when it lies inside ``box``, the pointed element: a cell of three lines has no number for its second line (run 71a546d9). A pointed list or table is read whole (locators/list_read.py). Any failure is no source: today's refusal."""
    try:
        # as in _only_match_holds: the smallest element with the whole text
        only = search_context.get_by_text(observed, exact=True)
        if not observed.strip() or await only.count() != 1:
            return None
        inside = await only.evaluate(
            "(m, box) => m !== box && box.contains(m) && !m.closest('select') && !box.matches("
            "'ul, ol, dl, table, tbody, [role=list], [role=table], [role=grid], [role=listbox]')"
            " && m.checkVisibility({opacityProperty: true, visibilityProperty: true})",
            box,
            timeout=FIT_READ_TIMEOUT_MS,
        )
        if inside:
            return INSIDE_SOURCE, await only.element_handle(timeout=FIT_READ_TIMEOUT_MS)
    except Exception as e:
        logger.info(f"   ⚠️ Read-address: the inside was not readable: {type(e).__name__}")
    return None


async def _all_sources(search_context, observed, element_data, point, pixel_point):
    pointed = await _pointed_sources(search_context, element_data, point)
    for pair in pointed:
        yield pair
    if pointed and pointed[0][0] == POINTED_SOURCE:
        inside = await _inside_source(search_context, observed, pointed[0][1])
        if inside is not None:
            yield inside
    # Lazy and last: a read confirmed by an earlier source never touches the pixel source.
    if pixel_point is not None:
        pixel = await _pixel_source(search_context, observed, pixel_point)
        if pixel is not None:
            yield pixel
    if point is not None:
        covered = await _under_cover_source(search_context, observed, point)
        if covered is not None:
            yield covered


async def resolve_read_address(
    search_context,
    observed: str,
    element_data: Optional[Dict[str, Any]],
    point: Optional[Tuple[float, float]],
    pixel_point: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    """Confirm what the agent pointed at — the indexed element, then the element under its vision point, then the one element inside the indexed one that shows the text, then (index-less, last, only when the text is shown once) the one element showing the text when the element under its raw point read as pixels lies inside it, and at the very last the text under a see-through cover at the vision point — by its own texts (or a near ancestor's), and return its structural address, or {'unconfirmed': reason}."""
    reasons: List[str] = []
    async for source, handle in _all_sources(
        search_context, observed, element_data, point, pixel_point
    ):
        node, own = await _confirmed_node(handle, observed)
        if node is None:
            if own is not None:
                shown = next((t for t in own if t), "")
                reasons.append(f"the {source} shows {_short(shown)!r}, not {_short(observed)!r}")
            _log_pixel_declined(pixel_point, "the element under it does not show the text", source)
            continue
        address = await structural_address(search_context, node, observed)
        if address:
            if source == PIXEL_SOURCE:
                logger.info(
                    f"   📎 READ ADDRESS: the agent's point read as pixels {pixel_point} "
                    f"shows {_short(observed)!r} (signal: read-address-pixel-point)"
                )
            return {**address, "source": source}
        reasons.append(
            f"the {source} shows {_short(observed)!r} but has no unique address without that text"
        )
        _log_pixel_declined(pixel_point, "it has no unique address without that text", source)
    return {"unconfirmed": "; ".join(reasons) or "the agent pointed at no element"}


_IN_SHADOW_JS = "el => el.getRootNode() instanceof ShadowRoot"


# The guard reads the locator's own single match, not the pointed element:
# document-level lookups never return a shadow-root node (an xpath does not
# pierce it, elementFromPoint retargets to the host).
async def _in_shadow_root(search_context, locator: str) -> bool:
    try:
        matches = search_context.locator(locator)
        if await matches.count() != 1:
            return False
        return bool(await matches.evaluate(_IN_SHADOW_JS, timeout=FIT_READ_TIMEOUT_MS))
    except Exception:
        return False


async def _check_read_address(
    search_context,
    locator: str,
    expected_text: Optional[str],
    element_data: Optional[Dict[str, Any]],
    point: Optional[Tuple[float, float]],
    pixel_point: Optional[Tuple[float, float]] = None,
) -> Optional[Dict[str, Any]]:
    """The page-touching half of the gate: None when the locator sits in a shadow root, else the resolver's verdict."""
    if await _in_shadow_root(search_context, locator):
        return None
    return await resolve_read_address(
        search_context, expected_text or "", element_data, point, pixel_point
    )


FRAME_SOURCE = "single match in the frame"


async def _check_framed_read(
    search_context, locator: str, expected_text: Optional[str], iframe_context: str
) -> Optional[Dict[str, Any]]:
    """bs #73 (b): the gate's verdict for a read inside an iframe, without the agent's point (its coordinates are page-level). The locator minus its frame hop must match exactly once in the frame, show the observed text by its own text, and have a structural address. None in a shadow root; any failure is unconfirmed."""
    # shortcut: a decoy that is the only match is addressed, not refused, and an inner locator ending in `>> nth=N` always counts 1, so a second element holding the value goes unseen (the same element the old code shipped); upgrade if a real framed page shows one.
    observed = expected_text or ""
    try:
        inner = strip_frame(locator, iframe_context)
        if await _in_shadow_root(search_context, inner):
            return None
        matches = search_context.locator(inner)
        count = await matches.count()
        if count != 1:
            return {"unconfirmed": f"the locator matches {count} elements in the frame, not one"}
        handle = await matches.element_handle(timeout=FIT_READ_TIMEOUT_MS)
        node, own = await _confirmed_node(handle, observed)
        if node is None:
            shown = next((t for t in own or [] if t), "")
            return {
                "unconfirmed": f"the match in the frame shows {_short(shown)!r}, not {_short(observed)!r}"
            }
        address = await structural_address(search_context, node, observed)
        if not address:
            return {
                "unconfirmed": f"the match in the frame shows {_short(observed)!r} but has no unique address without that text"
            }
        return {**address, "source": FRAME_SOURCE}
    except Exception as e:
        return {"unconfirmed": f"the checks inside the frame failed ({type(e).__name__})"}


_LANDS_ON_JS = "(e, o) => e === o || e.contains(o) || o.contains(e)"


async def _lands_on(search_context, locator: str, address: str) -> bool:
    """True when ``locator`` resolves to the element at ``address`` or to one nested with it. Unreadable → False (the pointed address is used)."""
    # shortcut: a wrapper holding the pointed element and its neighbour also counts as
    # nested; upgrade to "same or inside" if a real page keeps a wait on the wrong card.
    try:
        other = await search_context.locator(address).element_handle(timeout=FIT_READ_TIMEOUT_MS)
        return bool(
            await search_context.locator(locator).evaluate(
                _LANDS_ON_JS, other, timeout=FIT_READ_TIMEOUT_MS
            )
        )
    except Exception as e:
        logger.info(
            f"   📎 LOCATE ADDRESS: could not tell where '{locator}' lands ({type(e).__name__}) — "
            f"the pointed address is used (signal: locate-address-check-failed)"
        )
        return False


async def _locate_step_keeps(search_context, locator: str, verdict: Dict[str, Any]) -> bool:
    """A locate-only step keeps its text locator when the pointed element is unconfirmed (never refused) or the text lands on it."""
    if "unconfirmed" in verdict:
        logger.info(
            f"   📎 LOCATE ADDRESS: '{locator}' holds the step's text and {verdict['unconfirmed']} — "
            f"keeping it, the step reads no value (signal: locate-address-unconfirmed-kept)"
        )
        return True
    if await _lands_on(search_context, locator, verdict["locator"]):
        logger.info(
            f"   📎 LOCATE ADDRESS: '{locator}' holds the step's text and lands on the pointed "
            f"element — keeping it (signal: locate-address-kept)"
        )
        return True
    return False


async def _timed_verdict(
    search_context, locator, expected_text, iframe_context, element_data, point, pixel_point
) -> Optional[Dict[str, Any]]:
    """The page-touching verdict (framed or page-level) under the pass's own time budget."""
    from browser_service.config import config

    budget = config.locator.custom_action_timeout
    # The pass's OWN budget, not the cascade's remainder: the cascade budget is
    # per run (the misfit legacy fallback in _settle_action_fit can run a second
    # full cascade), so a remainder would turn a slow-but-successful cascade
    # into a spurious not-found.
    try:
        return await asyncio.wait_for(
            _check_framed_read(search_context, locator, expected_text, iframe_context)
            if iframe_context
            else _check_read_address(
                search_context, locator, expected_text, element_data, point, pixel_point
            ),
            timeout=budget,
        )
    except asyncio.TimeoutError:
        return {"unconfirmed": f"the page did not answer the address checks within {budget} s"}


async def _within_budget(search):
    """The answer of ``search``, or None when it fails or takes longer than one custom action may."""
    from browser_service.config import config

    try:
        return await asyncio.wait_for(search, timeout=config.locator.custom_action_timeout)
    except Exception as e:
        logger.info(f"   📎 READ ADDRESS: no steadier address ({type(e).__name__}), it stays")
        return None


def _rewritten_result(
    result: Dict[str, Any], verdict: Dict[str, Any], locator: str, iframe_context: Optional[str]
) -> Dict[str, Any]:
    """``result`` with the confirmed address as its only locator, the frame put back."""
    rewritten = verdict["locator"]
    # Owner (2026-10-04): a card / row address states its position on purpose
    # ("the first product", "row 1") and the rule validated it — stable, no
    # NLRF warning. The xpath fallbacks keep classify_locator's honest verdict.
    by_row = verdict["kind"] in ("card-path", "named-row")
    stability = STABLE if by_row else classify_locator(rewritten)
    out = {
        **result,
        "best_locator": rewritten,
        "stability": stability,
        "all_locators": [
            {
                "type": f"read-address-{verdict['kind']}",
                "locator": rewritten,
                "priority": READ_TARGET_PRIORITY,
                "strategy": f"Structural address of the {verdict['source']} (read address)",
                "count": 1,
                "unique": True,
                "valid": True,
                "validated": True,
                "validation_method": "playwright",
                "stability": stability,
            }
        ],
        "read_target_rewritten_from": locator,
        "read_address_source": verdict["source"],
    }
    out = apply_frame_to_result(out, iframe_context)
    # apply_frame_to_result scores the whole framed string, and a card-path always holds `>> nth=`;
    # only an ordinal frame hop keeps it positional (the row-anchored exemption, mirrored).
    if by_row and not is_positional_locator(iframe_context or ""):
        out["stability"] = out["all_locators"][0]["stability"] = STABLE
    return out


async def apply_read_target_policy(
    search_context,
    result: Dict[str, Any],
    action: Optional[str],
    expected_text: Optional[str],
    iframe_context: Optional[str] = None,
    element_data: Optional[Dict[str, Any]] = None,
    point: Optional[Tuple[float, float]] = None,
    pixel_point: Optional[Tuple[float, float]] = None,
    locate_only: bool = False,
    words: Optional[str] = None,
    row_anchor_text: Optional[str] = None,
) -> Dict[str, Any]:
    """On a READ step, replace a found locator that carries the value being read with the pointed element's structural address, or return found=False with the reason.

    When the step's own ``words`` name the row, the address names it too (``_named_row``). A found locator that
    carries no value is replaced only when it is a place in a named row, an id a machine makes anew, or a row we
    put in front for a step that counts its rows. A row-anchored one that carries the value gets another address
    of the element it found.

    ``locate_only`` (NLRF #162): the step is a wait / hover / upload / count — it reads no value,
    so the text locator stays when it lands on the pointed element, is re-aimed to the pointed address
    when it lands elsewhere, and is never refused.
    """
    if action not in READ_ACTIONS or not result.get("found"):
        return result
    # In a frame a locate-only step's single match IS the target, so it always lands.
    if result.get("element_type") == "collection" or (
        locate_only and (iframe_context or result.get("row_anchored"))
    ):
        return result
    locator = result.get("best_locator") or ""
    # The frame selector's own title / aria-label is not the value being read.
    bare = strip_frame(locator, iframe_context)
    carries = carries_value(bare, expected_text)
    if not carries or result.get("row_anchored"):
        by_place = is_positional_locator(bare) and not displayed_literals(bare)
        front = _ROW_IN_FRONT_RE.match(bare)
        row = front.group() if front else ""
        by_count = row and result.get("row_anchored") and _row_by_place(words, row)
        if locate_only or not (carries or by_place or has_machine_id(bare) or by_count):
            return result
        # The row's words leak only the whole value: "Bob £2.50", not the "Jason" of "jason@x.com".
        value = normalize_text(expected_text)
        leaks = row and (
            carries_value(bare[len(row) :], expected_text)
            or (value and _holds(normalize_text(displayed_literals(row)[0]), value))
        )
        better = await _within_budget(
            _steadier_address(
                search_context,
                bare,
                words,
                row_anchor_text,
                expected_text or "",
                row if leaks or by_count else "",
            )
        )
        if better:
            logger.info(
                f"   📎 READ ADDRESS: '{locator}' is right today only — using "
                f"'{add_frame(better['locator'], iframe_context)}' ({better['kind']}) "
                f"(signal: read-address-steadier)"
            )
            return _rewritten_result(result, better, locator, iframe_context)
        if not leaks:
            return result
    verdict = await _timed_verdict(
        search_context, locator, expected_text, iframe_context, element_data, point, pixel_point
    )
    if verdict is None:
        logger.info(
            f"   📎 READ ADDRESS: '{locator}' carries the value but sits in a shadow root — "
            f"keeping it (signal: read-address-shadow-kept)"
        )
        return result
    if locate_only and await _locate_step_keeps(search_context, locator, verdict):
        return result
    if "unconfirmed" in verdict:
        logger.info(
            f"   📎 READ ADDRESS: '{locator}' carries the value being read and "
            f"{verdict['unconfirmed']} — not handing it over (signal: read-address-unconfirmed)"
        )
        return {
            "found": False,
            "element_id": result.get("element_id"),
            "description": result.get("description"),
            "error": f"the read locator would carry the value being read; {verdict['unconfirmed']}",
            "read_address_unconfirmed": verdict["unconfirmed"],
            "read_address_rejected": locator,
        }
    named = await _within_budget(
        _named_row(search_context, verdict["locator"], words, row_anchor_text, expected_text or "")
    )
    if named:
        verdict = {**verdict, "locator": named, "kind": "named-row"}
    rewritten = verdict["locator"]
    said = (
        ("LOCATE", "lands on another element than the one pointed at", "locate-address-reaimed")
        if locate_only
        else ("READ", "carries the value being read", "read-address-rewritten")
    )
    logger.info(
        f"   📎 {said[0]} ADDRESS: '{locator}' {said[1]} — using '{add_frame(rewritten, iframe_context)}' "
        f"({verdict['source']}, {verdict['kind']}) (signal: {said[2]})"
    )
    return _rewritten_result(result, verdict, locator, iframe_context)
