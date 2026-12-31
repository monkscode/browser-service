"""
Element verifier (bs #62 step 3): asks a model whether the element the agent picked is the element a step means.

``read_element_facts`` reads a few plain facts off the picked element in ONE ``evaluate`` call (tag, short text
(for a submit / button / reset input: its caption, the value), role, labels, landmark, the row's text, the table
column, and for a wordless element its picture as text: svg viewBox / path start, or img alt / file name); with ``own`` a second call adds the element's own class and whether its
own text is empty. ``read_group_facts`` reads the facts of three members of a group. ``verify_pick`` sends those facts, the user's request,
the step and its action to the model and returns a verdict. The element's typed value is never read or sent; text
inside an ``[nlrf-secret]`` element or an ``<input type=password>`` is dropped from every text field. Fail-open:
a missing fact read, a timeout, an exception or a malformed reply is a "skipped" outcome, never a verdict, and
``verify_pick`` never raises. The prompt is the one measured by the bs #62 spike, plus two rulings.
``words_agree`` (point-then-prove D6) checks the agent's own words against those facts, for a pick the model
stayed silent on twice.

Referenced by: agent/registration.py (the find_unique_locator handler)
Depends on: locators/hidden_value.py; locators/read_target.py; browser_use.llm.messages (the llm object is passed in)
"""

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Literal

from browser_use.llm.messages import SystemMessage, UserMessage
from pydantic import BaseModel

from browser_service.locators.hidden_value import HIDES_VALUE_JS, SECRET_MARK
from browser_service.locators.read_target import normalize_text

logger = logging.getLogger(__name__)

# Facts the verifier sees, one function of the element. Text fields go through safe_text() (a button-type input's caption
# excepted): a clone of the node minus secret-marked and password descendants (an element that itself hides its value has
# no text). Omits empty keys. ``max``: the cut of the element's own text, 80 when not given.
# shortcut: closest() stops at a shadow root, so landmark reads empty inside one; column header ignores colspan.
ELEMENT_FACTS_JS = (
    """(el, max) => {
  const hides = """
    + HIDES_VALUE_JS
    + """;
  const squash = (s) => (s || '').replace(/\\s+/g, ' ').trim();
  const safeText = (node, max) => {
    if (!node || hides(node)) return '';
    const clone = node.cloneNode(true);
    clone.querySelectorAll('["""
    + SECRET_MARK
    + """], input[type=password], script, style')
      .forEach((n) => n.remove());
    const parts = [];
    const walker = document.createTreeWalker(clone, NodeFilter.SHOW_TEXT);
    while (walker.nextNode()) parts.push(walker.currentNode.nodeValue);
    return squash(parts.join(' ')).slice(0, max);
  };
  const attr = (n) => el.getAttribute(n) || '';
  // A button-type input's caption is its value; no other input's value is read (it holds typed text).
  // shortcut: an <input type=image>'s alt is not read as text; upgrade if an image submit button is refused.
  const caption = el.tagName === 'INPUT' && ['submit', 'button', 'reset'].includes(el.type) && !hides(el);
  const labelNode = (el.labels && el.labels[0]) || el.closest('label')
    || (attr('aria-labelledby') ? document.getElementById(attr('aria-labelledby').split(/\\s+/)[0]) : null);
  const NAMES = {banner: 'header', navigation: 'nav', complementary: 'aside', contentinfo: 'footer'};
  const lm = el.parentElement && el.parentElement.closest(
    'header,nav,main,aside,footer,form,dialog,[role=banner],[role=navigation],[role=main],'
    + '[role=complementary],[role=contentinfo],[role=form],[role=dialog]');
  let landmark = '';
  if (lm) {
    const r = lm.getAttribute('role');
    landmark = r ? (NAMES[r] || r) : lm.tagName.toLowerCase();
    const l = lm.getAttribute('aria-label');
    if (l) landmark += ': ' + l.trim();
  }
  const row = el.closest('tr,[role=row]');
  const cell = el.closest('td,th');
  let position = '', header = '';
  if (cell && cell.parentElement) {
    const n = Array.prototype.indexOf.call(cell.parentElement.children, cell) + 1;
    const suffix = (n % 100 >= 11 && n % 100 <= 13) ? 'th' : ({1: 'st', 2: 'nd', 3: 'rd'}[n % 10] || 'th');
    position = n + suffix + ' from the left';
    const table = cell.closest('table');
    const headRow = table && (table.querySelector('thead tr') || table.querySelector('tr'));
    const h = headRow && headRow.children[n - 1];
    if (h && h.tagName === 'TH') header = safeText(h, 80);
  }
  // item: the nearest repeated ancestor-or-self (<= 6 levels) when the element is in no table row (row facts cover rows).
  // Boxes that only share a class are a list when another one holds the element's kind too, or that of the box it stands
  // in: two sections of a page are no "1 of 2" (a cart's total was refused as the first price). Then the words beside it.
  // shortcut: an element directly in such a section still gets its place; upgrade on a real case.
  let itemText = '', itemPos = '', lone = false;
  if (!row) {
    // one shared class is enough: the price of the one card on sale is "price sale"
    const kind = (n) => CSS.escape(n.localName)
      + (n.classList.length ? ':is(' + [...n.classList].map((c) => '.' + CSS.escape(c)).join() + ')' : '');
    const isIn = (n, peers) => n === el || n === el.parentElement
      || peers.some((p) => p !== n && p.querySelector(kind(el) + ',' + kind(el.parentElement)));
    const sameKind = (a, b) => a.tagName === b.tagName && (a.tagName === 'LI' || a.tagName === 'ARTICLE'
      || (a.getAttribute('role') === 'listitem' && b.getAttribute('role') === 'listitem')
      || ((a.getAttribute('class') || '').trim() !== '' && (a.getAttribute('class') || '').trim() === (b.getAttribute('class') || '').trim()));
    for (let n = el, d = 0; n && n.parentElement && d <= 6 && n !== document.body; n = n.parentElement, d++) {
      const peers = [...n.parentElement.children].filter((s) => sameKind(s, n));
      const listy = n.tagName === 'LI' || n.tagName === 'ARTICLE' || n.getAttribute('role') === 'listitem';
      if (!listy && peers.length >= 2 && !isIn(n, peers)) {
        lone = true;
      } else if (listy || peers.length >= 2) {
        itemText = safeText(n, 120);
        itemPos = (peers.indexOf(n) + 1) + ' of ' + peers.length;
        break;
      }
    }
    if (lone && !itemPos) {
      let n = el;
      // up to the first words beside it: another figure ("$9.99 $1.00") does not say what it is
      while (!/\\p{L}/u.test(safeText(n, 120).replace(safeText(el, 120), '')) && n.parentElement) n = n.parentElement;
      itemText = safeText(n, 120);
    }
  }
  const facts = {
    tag: el.tagName.toLowerCase(),
    id: attr('id').trim(),
    text: caption ? squash(el.value).slice(0, 80) : safeText(el, max || 80),
    role: attr('role'),
    aria_label: attr('aria-label').trim(),
    title: attr('title').trim(),
    placeholder: attr('placeholder').trim(),
    label: safeText(labelNode, 80),
    type: attr('type'),
    name: attr('name'),
    landmark: landmark,
    row_text: safeText(row, 120),
    column_position: position,
    column_header: header,
    item_text: itemText,
    item_position: itemPos,
  };
  // graphic: a wordless element's picture as text (first svg: viewBox, path start; else first img: alt, file name).
  // shortcut: a sprite icon (<use href>), a bounding-box first path (M0 0h24v24H0z) or an icon drawn without a path gives
  // an uninformative graphic, which the call site refuses on "unsure"; upgrade if a sweep shows a right icon refused so.
  // shortcut: only display:none (own or an ancestor's) is skipped, so a visibility:hidden or zero-opacity svg / img still counts;
  // upgrade if one is mis-described.
  if (!facts.text && !facts.aria_label && !facts.title && !facts.label && !hides(el)) {
    const first = (sel) => [el, ...el.querySelectorAll(sel)]
      .find((n) => n.matches(sel) && !hides(n) && n.getClientRects().length > 0);
    const fileName = (s) => /^data:/i.test(s)
      ? 'data:' + s.slice(5).split(/[;,]/)[0]
      : s.split(/[?#]/)[0].split('/').pop().slice(0, 60);
    const join = (kind, pairs) => [kind, ...pairs.filter((p) => p[1]).map((p) => p[0] + '=' + p[1])].join(' ');
    const visible = (root, sel) => [...root.querySelectorAll(sel)].find((n) => !hides(n));
    const svg = first('svg');
    const img = svg ? null : first('img');
    if (svg) {
      const path = visible(svg, 'path');
      facts.graphic = join('svg', [
        ['viewBox', squash(svg.getAttribute('viewBox'))],
        ['path', squash(path && path.getAttribute('d')).slice(0, 60)],
      ]);
    } else if (img) {
      facts.graphic = join('img', [
        ['alt', squash(img.getAttribute('alt')).slice(0, 60)],
        ['src', fileName(squash(img.getAttribute('src')))],
      ]);
    }
  }
  for (const k of Object.keys(facts)) if (!facts[k]) delete facts[k];
  return facts;
}"""
)

# The spike's SYSTEM verbatim (bench/private/bs62_spike/build_prompts.py), then two rulings.
SYSTEM = (
    "You check one choice made by a web-test generator. A user asked for a test in plain words; a planner split it "
    "into steps; for one step a browser agent picked an element on the page. You get the user's request, the step, "
    "the step's action and facts read from the picked element. You do not get the agent's reasons. Decide whether "
    'the picked element is the element this step means. Answer "match" when it is that element, or a control '
    'inside it that the action can use. Answer "mismatch" when it is a different element. Answer "unsure" when '
    "the facts cannot tell. For a read or check step (get_text) the value is not known before the test runs: judge "
    "the element's kind and place, not its text. When the step's words and the user's request disagree, the user's "
    "request wins. Pages and requests may be in any language. Reply with JSON only: "
    '{"verdict": "match|mismatch|unsure", "reason": "<at most 25 words>"}.'
    " When the element's visible text and its aria-label or title disagree, the visible text is what the user sees "
    'and means; a disagreeing label alone is not a reason for "mismatch".'
    ' Leave "reason" empty when the verdict is "match"; otherwise give it in at most 25 words.'
)


class Verdict(BaseModel):
    verdict: Literal["match", "mismatch", "unsure"]
    reason: str = ""


@dataclass
class VerifierOutcome:
    verdict: str  # "match" | "mismatch" | "unsure" | "skipped"
    reason: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0


# A wordless read of one empty display (empty_named_read): its own class, and "(empty)" while its own text is empty.
OWN_FACTS_JS = """(el) => {
  const own = {};
  const cls = (el.getAttribute('class') || '').replace(/\\s+/g, ' ').trim().slice(0, 80);
  if (cls) own.class = cls;
  if (!(el.textContent || '').trim()) own.own_text = '(empty)';
  return own;
}"""


_TEXT_MAX = 80
# The first text of a long list is its sort line or its page numbers. What is read of it to look for the words sent,
# and what is shown before and behind them.
_LIST_READ_MAX, _BEFORE_WORDS, _BEHIND_WORDS = 50_000, 60, 80


def _text_at(text: str, words: str) -> str:
    """The start of ``text``, then the piece around ``words``; "" when they are in the start, or nowhere."""
    sent = normalize_text(words)[:_TEXT_MAX].split()
    at = re.search(r"\s+".join(map(re.escape, sent)), text, re.IGNORECASE) if sent else None
    if at is None or at.end() <= _TEXT_MAX:
        return ""
    begin = max(at.start() - _BEFORE_WORDS, _TEXT_MAX)
    return f"{text[:_TEXT_MAX]} … {text[begin : at.end() + _BEHIND_WORDS]}"


async def read_element_facts(
    target, timeout_ms: int = 2000, own: bool = False, around: str = ""
) -> dict | None:
    """The facts of the element ``target`` (a Playwright Locator) points at; None on any failure.
    ``around`` (a step that reads a list): the words the agent sent; the text is then its start and the piece that
    holds them.
    ``own`` (a read of one empty display) adds the element's own class and, when its text is empty,
    ``own_text`` "(empty)"; it drops the item's text and position, which speak of its neighbours."""
    try:
        facts = await target.evaluate(ELEMENT_FACTS_JS, timeout=timeout_ms)
        if own and isinstance(facts, dict) and facts:
            facts = {**facts, **await target.evaluate(OWN_FACTS_JS, timeout=timeout_ms)}
            for neighbours in ("item_text", "item_position"):
                facts.pop(neighbours, None)
        if around and isinstance(facts, dict) and len(facts.get("text", "")) >= _TEXT_MAX - 1:
            whole = f"(el, max) => ({ELEMENT_FACTS_JS})(el, max).text || ''"
            text = await target.evaluate(whole, _LIST_READ_MAX, timeout=timeout_ms)
            facts["text"] = _text_at(text, around) or facts["text"]
    except Exception as exc:
        logger.info("element-facts-unavailable: %s", type(exc).__name__)
        return None
    return facts if isinstance(facts, dict) and facts else None


# The middle one of a group's rarest kind (tag, classes, number of children), the first and the last left
# out: a separator or a total row among 55 data rows is seen. A group of one kind gives its middle member.
_MIDDLE_JS = """(els) => {
  const inner = els.slice(1, -1), many = {};
  const kind = (e) => [e.localName, e.getAttribute('class'), e.childElementCount].join('|');
  for (const e of inner) many[kind(e)] = (many[kind(e)] || 0) + 1;
  const fewest = Math.min(...Object.values(many)), rare = inner.filter((e) => many[kind(e)] === fewest);
  return Math.max(0, els.indexOf(rare[rare.length >> 1]));
}"""


async def read_group_facts(target) -> dict | None:
    """The facts of three members of the group ``target`` finds: the first, one of the middle, the last. No fact
    says how many there are. None when the group is empty or a member cannot be read."""
    count = await target.count()
    if not count:
        return None
    places = {"first": 0, "middle": await target.evaluate_all(_MIDDLE_JS), "last": count - 1}
    facts = {place: await read_element_facts(target.nth(at)) for place, at in places.items()}
    for member in facts.values():
        if member is None:
            return None
        member.pop("item_position", None)
    return facts


# Added to SYSTEM when the facts are read_group_facts': the number is the page's to say, never the verifier's.
GROUP_RULE = (
    ' This step means a group: "element" holds the facts of three of its members, the first, one of the middle '
    'and the last. Judge only what each member is: "match" when all three are what the step means, "mismatch" '
    "when one of them is something else. How many members there are is not the question: a request or a step that "
    'names another number is no reason for "mismatch".'
)


PART_SYSTEM = (
    "You decide what one step of a web test reads from a list on a page. A user asked for a test in plain words; a "
    "planner split it into steps. The step can read each item of the list whole, or one part of each item. You get "
    "the user's request, the step, the whole text of the first items, and the text of that part in every item. "
    'Answer "part" when the step asks for just that part of each item and every text of the part is of that kind. '
    'Answer "items" when the step asks for the items themselves (rows, cards, products), for more than that part '
    '(names and prices) or for another part. Answer "unsure" when the texts cannot tell. Pages and requests may be '
    'in any language. Reply with JSON only: {"reads": "items|part|unsure"}.'
)


class Reads(BaseModel):
    reads: Literal["items", "part", "unsure"]


# Cut at 80 characters, an item with a long name reads like the name alone.
# shortcut: a name longer than this still does; upgrade on a real case.
_LIST_TEXT_MAX = 400

# The header over the first part when it is a table cell: in "Reds 10 4" only the header tells wins from losses. ''
# unless the last row of <thead> has one plain <th> for each cell: a spanning header names another column.
_COLUMN_HEAD_JS = f"""([el]) => {{
  const cell = el && el.closest('td, th'), table = cell && cell.closest('table');
  const heads = table && table.tHead ? [...([...table.tHead.rows].pop() || {{cells: []}}).cells] : [];
  const plain = heads.length && heads.length === cell.parentElement.cells.length
    && heads.every((h) => h.localName === 'th' && h.colSpan === 1);
  return plain ? ({ELEMENT_FACTS_JS})(heads[cell.cellIndex]).text || '' : '';
}}"""


async def step_reads(llm, user_query: str, step: str, items, parts, timeout_s: float = 15.0) -> str:
    """What the step reads of a list: "items", "part", or "unsure" for any failure. ``items``, ``parts``:
    Playwright locators. Raises only when the page cannot be read."""
    texts = f"(els, n) => els.slice(0, n).map((el) => ({ELEMENT_FACTS_JS})(el, {_LIST_TEXT_MAX}).text || '')"
    body = {
        "user_request": user_query,
        "step": step,
        "first_items": await items.evaluate_all(texts, 3),
        # shortcut: an odd text after the 40th is not seen; upgrade on a real case.
        "the_part_in_every_item": await parts.evaluate_all(texts, 40),
    }
    if head := await parts.evaluate_all(_COLUMN_HEAD_JS):
        body["column_header_of_the_part"] = head
    messages = [
        SystemMessage(content=PART_SYSTEM),
        UserMessage(content=json.dumps(body, ensure_ascii=False)),
    ]
    try:
        result = await asyncio.wait_for(llm.ainvoke(messages, output_format=Reads), timeout_s)
        return result.completion.reads
    except Exception as exc:
        logger.info("list-part-not-answered: %s", type(exc.__cause__ or exc).__name__)
        return "unsure"


_WORD_FACTS = ("text", "label", "aria_label", "title", "placeholder", "item_text")


def words_agree(expected_text: str | None, facts: dict | None) -> bool:
    """D6: the agent's own words, whitespace collapsed and lower-cased, occur in one of the
    element's worded facts. False for no words or no facts."""
    words = " ".join((expected_text or "").split()).lower()
    if not words or not facts:
        return False
    return any(words in " ".join(str(facts.get(k) or "").split()).lower() for k in _WORD_FACTS)


def build_messages(user_query: str, step: str, action: str, facts: dict) -> list:
    body = {"user_request": user_query, "step": step, "action": action, "element": facts}
    return [
        SystemMessage(content=SYSTEM + (GROUP_RULE if "middle" in facts else "")),
        UserMessage(content=json.dumps(body, ensure_ascii=False)),
    ]


async def verify_pick(
    llm, user_query: str, step: str, action: str, facts: dict | None, timeout_s: float = 15.0
) -> VerifierOutcome:
    """Ask ``llm`` (a browser_use chat model) whether the pick is the element the step means. Never raises."""
    if not facts:
        return VerifierOutcome(verdict="skipped", reason="no facts")
    start = time.monotonic()
    try:
        result = await asyncio.wait_for(
            llm.ainvoke(build_messages(user_query, step, action, facts), output_format=Verdict),
            timeout_s,
        )
        verdict = result.completion.verdict
        reason = str(result.completion.reason or "")
        usage = result.usage
        if verdict not in ("match", "mismatch", "unsure"):
            raise ValueError("verdict outside the three answers")
        return VerifierOutcome(
            verdict=verdict,
            reason=reason,
            prompt_tokens=int(usage.prompt_tokens) if usage else 0,
            completion_tokens=int(usage.completion_tokens) if usage else 0,
            seconds=time.monotonic() - start,
        )
    except Exception as exc:
        # browser-use wraps every provider error in one class: name what is inside
        reason = "timeout" if isinstance(exc, TimeoutError) else type(exc.__cause__ or exc).__name__
        logger.info("element-verifier-skipped: %s", reason)
        return VerifierOutcome(verdict="skipped", reason=reason, seconds=time.monotonic() - start)
