"""
The element the model NAMED, when the finder is about to answer "not found".

The model has no picture on its first calls: its x, y is a guess. For a thing without a number of its own
(plain text, anything inside a frame) the finder's rules hold what the model named against that guess, and
refuse the right element. ``pick`` looks at what it named alone, in the page and in every frame of it, a
frame inside a frame too:

1. the elements its own ``candidate_locator`` finds that also show the text it sent,
2. else the innermost element whose whole text is the text it sent,
3. else the innermost element that holds it as whole words (words spread over the links of a paragraph too).

Exactly one VISIBLE element over all documents counts, else nothing; and nothing when its locator finds one
element and that shows another text. A locator that names a frame is about that frame and the frames in it, and so
is the text sent with it. The element ships only when the element verifier
answers "match": not on "unsure", not on silence. Everything else leaves the finder's "not found" as it was,
with a word on why nothing was taken. A read ships an address without the text read (``structural_address``); a
performed step goes through the finder once more, as if the model had sent the element's number, so every rule
of a number holds; a group ships the same part of every card around the one member that was named.

Referenced by: agent/registration.py
Depends on: agent/actions.py, agent/element_verifier.py, locators/frame_locator.py, locators/read_target.py,
    locators/list_read.py, locators/validation.py, locators/action_fit.py, locators/click_target.py,
    locators/handlers/base.py, locators/hidden_value.py, locators/step_target.py,
    locators/css_tokens.py
"""

import asyncio
import logging
import re

from browser_service.agent import element_verifier
from browser_service.agent.actions import (
    _candidate_tier0_stamp,
    _refresh_read_address_info,
    _stamp_resolved_tag,
)
from browser_service.locators.action_fit import READ_ACTIONS, check_action_fit
from browser_service.locators.click_target import ELEMENT_DATA_JS, ELEMENT_SAYS_JS
from browser_service.locators.css_tokens import robot_safe
from browser_service.locators.frame_locator import (
    FRAME_SEPARATOR,
    apply_frame_to_result,
    frame_root,
    frame_selector,
    strip_frame,
)
from browser_service.locators.handlers.base import build_locator_result
from browser_service.locators.hidden_value import HIDES_VALUE_JS
from browser_service.locators.list_read import _COLUMN_RE, _ONE_IN_EACH_JS, _moved
from browser_service.locators.pointed_identity import hit_at
from browser_service.locators.read_target import (
    STRUCTURAL_CANDIDATES_JS,
    _unique_same,
    _volatile_tokens,
    structural_address,
)
from browser_service.locators.step_target import hidden_input_of
from browser_service.locators.validation import convert_to_playwright_locator

logger = logging.getLogger(__name__)

# The misses that leave the question open. Every other one has a reason of its own (no evidence, an element
# outside the view, a broken page) that a second look does not answer.
_OPEN = frozenset({None, "NotPointedElement", "CollectionNotFound", "TimeoutError"})
# One frame that does not answer in this time (an advert, a dead server) is passed over: a test could not read
# it either.
_FRAME_TIMEOUT_S = 2.0
# A candidate that finds more than this names no one element.
_CANDIDATE_MAX = 200

# ``want``: the text sent, spaces, letter case and a trailing "..." aside. ``holds``: it stands in ``t`` as
# whole words; a text cut inside a word may go on there.
_WORDS_JS = """
    const flat = (s) => (s || '').replace(/\\s+/g, ' ').trim().toLowerCase().replace(/[.…]+$/, '').trim();
    const want = flat(sent);
    const inWords = new RegExp('(?<![\\\\p{L}\\\\p{N}_])' + want.replace(/[.*+?^${}()|[\\]\\\\/]/g, '\\\\$&')
        + (/[\\p{L}\\p{N}_](\\.\\.\\.|…)\\s*$/u.test(sent) ? '' : '(?![\\\\p{L}\\\\p{N}_])'), 'u');
    const holds = (t) => !!want && inWords.test(t);
    const text = (n) => flat(n.innerText !== undefined ? n.innerText : n.closest('text') ? n.textContent
        : [...n.querySelectorAll('text')].map((t) => t.textContent).join(' '));
    // ``n`` itself shows it. Its own words may run into those of an element in it: "Milk" and a button are "MilkDelete".
    const shows = (n) => holds(text(n)) || [...n.childNodes].some((c) => c.nodeType === 3 && holds(flat(c.data)));
"""

# A person can see ``n``: drawn, with a size, not off the page, not cut away by a box around it (a folded
# panel, a layer that a hover slides in), each axis by itself. What a scroll box hides can be scrolled to: it is
# seen where that box is.
_SEEN_JS = """
    const seen = (n) => {
        if (!n.checkVisibility({opacityProperty: true, visibilityProperty: true})) return false;
        const box = n.getBoundingClientRect().toJSON();
        if (box.width <= 1 || box.height <= 1 || box.right + scrollX <= 0 || box.bottom + scrollY <= 0) return false;
        let {position} = getComputedStyle(n);
        for (let p = n.parentElement; p && !['body', 'html'].includes(p.localName); p = p.parentElement) {
            const style = getComputedStyle(p), cut = p.getBoundingClientRect();
            if (position === 'fixed') break;
            if (position === 'absolute' && style.position === 'static') continue;  // no box of its own: cuts nothing
            position = style.position;
            for (const [axis, from, to] of [['overflowX', 'left', 'right'], ['overflowY', 'top', 'bottom']]) {
                if (/auto|scroll/.test(style[axis])) [box[from], box[to]] = [cut[from], cut[to]];
                else if (style[axis] !== 'visible'
                    && Math.min(box[to], cut[to]) - Math.max(box[from], cut[from]) <= 1) return false;
            }
        }
        return true;
    };
"""

# What each of ``els`` is: "candidate", it shows the text sent (none sent: all do); "around", only a part of it does:
# the text says which; "other", it shows something else; null, nobody sees it. A form field shows its label or
# nothing, never what the model calls it: the verifier judges it. <body> only when it shows nothing else.
_AGREE_JS = f"""
(els, sent) => {{
    {_WORDS_JS} {_SEEN_JS}
    const end = performance.now() + 700;
    return els.map((n) => {{
        if (['html', 'iframe', 'frame'].includes(n.localName) || !seen(n)) return null;
        if (n.matches('input, select, textarea') || n.isContentEditable) return 'candidate';
        const body = n.localName === 'body', all = text(n);
        if (!want) return body ? null : 'candidate';
        if (body ? all === want : [all, ...['alt', 'title', 'aria-label', 'placeholder']
            .map((k) => flat(n.getAttribute(k)))].some(holds)) return 'candidate';
        const parts = [n, ...n.querySelectorAll('*')], shown = (e) => {{
            if (performance.now() > end) throw new Error('too much to read');
            return shows(e) && seen(e);
        }};
        return parts.some((e) => e.shadowRoot) || (all.includes(want) && parts.some(shown)) ? 'around' : 'other';
    }});
}}
"""

# The visible innermost elements that show the text sent: those that show nothing else when there are any, else
# those that hold it. A text under three characters ("20", "OK") counts only as a whole text. Closed shadow
# roots are not entered.
_SHOWS_JS = f"""
(sent) => {{
    {_WORDS_JS} {_SEEN_JS}
    const hides = {HIDES_VALUE_JS};
    const end = performance.now() + 1500, found = [];
    // Looks below ``kids``; true when one of them holds the text, seen or not: then it is not their parent's own.
    const inside = (kids) => {{
        let below = false;
        for (const n of kids) {{
            if (performance.now() > end) throw new Error('the page is too long to read');
            const {{display}} = getComputedStyle(n);
            // not "holds": "$35" and a button read "$35Add" around them
            if (display === 'none' || !text(n).includes(want)) continue;
            const shut = ['select', 'textarea', 'option'].includes(n.localName) || hides(n);
            const deeper = !shut && inside(n.children);
            if (!deeper && !shows(n)) continue;
            below = true;
            if (!deeper && !shut && display !== 'contents' && seen(n)) found.push(n);
        }}
        return below;
    }};
    const shadows = (root) => {{
        for (const n of root.querySelectorAll('*')) {{
            if (n.shadowRoot) {{ inside(n.shadowRoot.children); shadows(n.shadowRoot); }}
        }}
    }};
    const body = document.body;
    if (!want || !body) return {{whole: false, els: []}};
    if (text(body).includes(want) && !inside(body.children) && text(body) === want && seen(body)) found.push(body);
    shadows(document);
    const whole = found.filter((n) => text(n) === want);
    return {{whole: whole.length > 0, els: whole.length || want.length < 3 ? whole : found}};
}}
"""


# The element right around ``n`` that shows the same text and nothing else: the same member of a group (an
# advert's script wraps the name of a card in elements of its own, in some cards only).
_AROUND_JS = """
(n) => {
    const flat = (e) => (e.innerText || '').replace(/\\s+/g, ' ').trim(), p = n.parentElement;
    return p && p.localName !== 'body' && flat(p) && flat(p) === flat(n) ? p : null;
}
"""

# ``item`` is, or lies in, an item of the list that ``box`` is: several elements alike stand right in it, or in its
# only child, each with a part at the place of ``item``, and they are most of what stands there. The head and foot of a
# table do not count. A form or fieldset is no list: what stands alike in it are its fields.
# shortcut: a list with one item, or with much beside its items, reads as no list; upgrade on a real case.
_LIST_OF_JS = """
(box, item) => {
    if (box.matches('html, body, main, [role=main], form, fieldset')) return false;
    const inside = (n) => [...n.children].filter((c) => c.checkVisibility() && !c.matches('caption, thead, tfoot'));
    let list = box, kids = inside(box);
    while (kids.length === 1 && kids[0] !== item) [list, kids] = [kids[0], inside(kids[0])];
    const own = kids.find((k) => k.contains(item));
    if (!own) return false;
    let place = '';
    for (let n = item; n !== own; n = n.parentElement) place = ' > ' + CSS.escape(n.localName) + place;
    const alike = kids.filter((k) => k.localName === own.localName
        && (place ? k.querySelector(':scope' + place) : k.className === own.className));
    return alike.length > 1 && alike.length * 2 > kids.length;
}
"""


# ``box`` is ``item`` or holds it, through shadow roots too.
_HOLDS_JS = """
(box, item) => {
    for (let n = item; n; n = n.parentNode || n.host) if (n === box) return true;
    return false;
}
"""


async def _named_in(frame, candidate: str, text: str) -> dict:
    """What ``frame``'s own document shows of what the model named: handles by what ``_AGREE_JS`` calls those of the
    candidate, and those that show the text, "whole" or as a "part" of theirs."""
    out: dict = {kind: [] for kind in ("candidate", "around", "other", "whole", "part")}
    if candidate:
        try:
            named = frame.locator(candidate)
            if 0 < await named.count() <= _CANDIDATE_MAX:
                agree = await named.evaluate_all(_AGREE_JS, text)
                handles = await named.element_handles()
                if len(agree) == len(handles):
                    for handle, kind in zip(handles, agree):
                        if kind:
                            out[kind].append(handle)
        except Exception as e:  # noqa: BLE001 — not parsed, or not read in time: it names nothing
            logger.debug(f"   the candidate could not be read ({type(e).__name__})")
    if text:
        shown = await frame.evaluate_handle(_SHOWS_JS, text)
        els = await (await shown.get_property("els")).get_properties()
        kind = "whole" if await shown.evaluate("r => r.whole") else "part"
        out[kind] = [h for h in (p.as_element() for p in els.values()) if h is not None]
    return out


async def _frame_seen(frame) -> bool:
    """Every frame element from the page down to ``frame`` can be seen."""
    while frame.parent_frame is not None:
        element = await frame.frame_element()
        if not await element.evaluate(f"(n) => {{ {_SEEN_JS} return seen(n); }}"):
            return False
        frame = frame.parent_frame
    return True


async def _in_named_frame(frame, hops: list[str]) -> bool:
    """``frame`` is the one that ``hops`` name, or lies in it. The model may leave out a frame around it."""
    hops = list(hops)
    while hops and frame.parent_frame is not None:
        element = await frame.frame_element()
        if await frame.parent_frame.locator(hops[-1]).evaluate_all(
            "(els, me) => els.includes(me)", element
        ):
            hops.pop()
        frame = frame.parent_frame
    return not hops


async def _find(page, candidate: str, text: str):
    """(frame, handle, how) of the one element the model named, or (None, None, why not)."""
    *hops, selector = (convert_to_playwright_locator(p.strip())[0] for p in candidate.split(">>>"))
    every = page.frames
    named_ones = await asyncio.gather(
        *(_in_named_frame(frame, hops) for frame in every), return_exceptions=True
    )
    frames = [frame for frame, yes in zip(every, named_ones) if yes is True]
    if not frames:
        # not looked for elsewhere: the verifier would not know that another frame was meant
        return None, None, "no frame of the page is the one your locator names"
    read = await asyncio.gather(
        *(asyncio.wait_for(_named_in(f, selector, text), _FRAME_TIMEOUT_S) for f in frames),
        return_exceptions=True,
    )
    answered = [(f, r) for f, r in zip(frames, read) if isinstance(r, dict)]
    if len(answered) < len(frames):
        logger.info(f"   {len(frames) - len(answered)} of {len(frames)} documents did not answer")
    if not any(frame is frames[0] for frame, _ in answered):
        return None, None, ""
    hits = {
        how: [
            (frame, handle)
            for frame, named in answered
            if named[how] and await _frame_seen(frame)
            for handle in named[how]
        ]
        for how in ("candidate", "around", "other", "whole", "part")
    }
    # shortcut: a locator that finds several names no one, so the text decides alone; upgrade when that ships a wrong one
    if len(hits["other"]) == 1 and not hits["candidate"] and not hits["around"]:
        return None, None, "your locator finds an element that does not show your text"
    for how in ("candidate", "whole", "part"):
        count = len(hits[how])
        if count == 1:
            return *hits[how][0], how
        if count and how != "candidate":
            return None, None, f"{count} visible elements show your text: name the one you mean"
    return None, None, ""


async def _frame_path(frame) -> str | None:
    """The hops from the page to ``frame``, "" for the page itself; None when one has no address."""
    hops: list[str] = []
    while frame.parent_frame is not None:
        element, outer = await frame.frame_element(), frame.parent_frame
        tag = await element.evaluate("e => e.localName")
        frames = await outer.locator(tag).evaluate_all(
            "(els, me) => ({at: els.indexOf(me), all: els.map((e) => Object.fromEntries("
            "['id', 'name', 'title', 'class'].map((k) => [k, e.getAttribute(k) || ''])))})",
            element,
        )
        at, attrs = frames["at"], frames["all"]
        if at < 0:  # in a closed shadow root
            return None
        hop = frame_selector(attrs[at], attrs[:at] + attrs[at + 1 :], at, tag)
        if not await _unique_same(outer, hop, element):  # two frames with one id
            hop = f"{tag} >> nth={at}"
        hops.insert(0, hop)
        frame = outer
    return FRAME_SEPARATOR.join(hops)


async def innermost_frame(page, path, point, xpath) -> str:
    """The hops to the frame that holds the element at ``point`` with that ``xpath``: ``path``, or a frame in it.
    An element of ``path`` itself that is around a frame there stays in ``path``. Only for a node whose parents do not
    say its frame (registration._home_of): a frame that lies over the element looks the same from here."""
    try:
        while (hit := await hit_at(page, path, point)) and (frame := await hit.content_frame()):
            own = frame_root(page, path).locator(f"xpath={xpath}")
            if await own.evaluate_all("(els, hit) => els.some((e) => e.contains(hit))", hit):
                break
            if not (inner := await _frame_path(frame)):
                break
            path = inner
    except Exception as e:  # noqa: BLE001 — a frame that cannot be read: the search says so
        logger.info(f"   The frames under {point} could not be read: {type(e).__name__}")
    return path


async def _read_result(root, frame, handle, path, text, result) -> dict | None:
    """The found result of a read: the element's own place, never the text it shows."""
    address = await structural_address(frame, handle, text)
    if address is None or not await _unique_same(root, address["locator"], handle):
        return None
    out = _moved({**result, "found": False}, address, "element the agent named", path or None)
    data = await handle.evaluate(ELEMENT_DATA_JS)
    return {**_candidate_tier0_stamp(data, result.get("description") or ""), **out}


async def _group_result(root, handle, path, result) -> dict | None:
    """The found result of a group: in the address "card >> nth=2 >> h3 > a" of the one member, every card
    in place of its own. Each card has to hold exactly one such part, at the same place, and all of them stand in
    one list: "Recommended" below the results can have the same cards."""
    cards = await handle.evaluate(STRUCTURAL_CANDIDATES_JS, await _volatile_tokens(handle))
    own = next((c["locator"] for c in cards if c["kind"] == "card-path"), "")
    card, _, inner = own.rpartition(" >> ")
    items = re.sub(r" >> nth=\d+$", "", card)
    column = ":nth-" in inner
    if not items or (column and not _COLUMN_RE.fullmatch(inner)):
        return None
    best = f"{items} >> {inner}"
    if not robot_safe(best):
        return None
    group = root.locator(best)
    one_list = "(cards) => cards.every((c) => c.parentElement === cards[0].parentElement)"
    args = {
        "part": handle,
        "parts": await group.element_handles(),
        "column": column,
        "said": None,
    }
    count = len(args["parts"])
    if (
        count < 2
        or not await root.locator(items).evaluate_all(one_list)
        or not await root.locator(items).evaluate_all(_ONE_IN_EACH_JS, args)
    ):
        return None
    data = await handle.evaluate(ELEMENT_DATA_JS)
    out = build_locator_result(
        element_id=result.get("element_id"),
        description=result.get("description"),
        best_locator=best,
        element_type="collection",
        strategy_name="The part of every card that the agent named in one",
        classifier_confidence="high",
        classifier_signals=["named-member"],
        unique=False,
        count=count,
        element_info={"tagName": data["tagName"], "className": data["className"]},
        coordinates=result.get("coordinates"),
        approach_metrics={"fallback_depth": 7, "success": True, "is_collection": True}
        | {"is_in_iframe": bool(path)},
    )
    return apply_frame_to_result(out, path or None)


async def _performed_call(handle, path, text) -> dict:
    """The finder's arguments for a performed step, as if the model had sent the element's own number."""
    await handle.scroll_into_view_if_needed(timeout=2000)
    data, box = await handle.evaluate(ELEMENT_DATA_JS), await handle.bounding_box()
    x, y = int(box["x"] + box["width"] / 2), int(box["y"] + box["height"] / 2)
    return {
        "x": x,
        "y": y,
        "expected_text": data["textContent"] or text or None,
        "candidate_locator": None,
        "element_data": data,
        "iframe_context": path or None,
        "vision_point": (x, y),
        "pixel_point": None,
        "pointed_by_index": True,
        "agent_point": None,
    }


async def _judged_before(page, target, judged) -> bool:
    """True when the verifier called this very element a different one before, under any address."""
    handle = await target.element_handle(timeout=2000)
    for locator in judged:
        path = locator.rpartition(FRAME_SEPARATOR)[0]
        if await _unique_same(frame_root(page, path), strip_frame(locator, path), handle):
            return True
    return False


async def _confirmed(page, out, path, ask, judged, clean, around) -> str | None:
    """None when the verifier calls the pick a match, else what the model is told ("" = nothing)."""
    best = hidden_input_of(out) or out["best_locator"]
    target = frame_root(page, path).locator(strip_frame(best, path))
    group = out.get("element_type") == "collection"
    if best in judged or (not group and await _judged_before(page, target, judged)):
        return "the only element that shows it was judged a different one before"
    judged_one = None if group else await target.element_handle(timeout=2000)
    if group:
        facts = await element_verifier.read_group_facts(target)
        members = list((facts or {}).values())
    else:
        facts = await element_verifier.read_element_facts(target, around=around)
        members = [facts or {}]
    if facts and path:  # a read is judged by its place: an advert's frame has a name
        for member in members:
            member["in_frame"] = path
    words = [str(value) for member in members for value in member.values()]
    if not facts or not all(clean(word) for word in [best, *filter(None, words)]):
        return ""  # an unread element, or one that shows an org secret: no question about it
    for _ in range(2):  # a silent verifier is asked once more
        verdict = await ask(facts)
        why = " ".join(verdict.reason.split()[:25])
        if group:  # the model must not look for a group of the right size
            why = re.sub(r"\d+", "#", why)
        logger.info(
            f"   🔎 Element verifier for the element the model named: {verdict.verdict} (prompt "
            f"{verdict.prompt_tokens} / completion {verdict.completion_tokens} tokens, "
            f"{verdict.seconds:.1f}s) on '{best}' (signal: named-pick-{verdict.verdict})"
        )
        if verdict.verdict != "skipped":
            break
    if verdict.verdict == "match":
        # the page may have moved while the verifier read the facts; a group has no one member to mix up
        if group or await _unique_same(frame_root(page, path), strip_frame(best, path), judged_one):
            return None
        again = await element_verifier.read_element_facts(
            target, around=around
        )  # written anew with the same words: the same one
        if again and {**again, **({"in_frame": path} if path else {})} == facts:
            return None
        return "the page changed while it was judged"
    if verdict.verdict != "mismatch":
        return ""
    judged.add(best)
    return f"the only element that shows it is not the one the step means ({why})"


def _with_word(result: dict, why: str) -> dict:
    """``result``, not found, with ``why`` nothing the model named was taken."""
    if not why:
        return result
    out = {**result, "error": f"{(result.get('error') or 'Not found').rstrip('.')}. {why}"}
    if result.get("read_address_unconfirmed"):
        out["read_address_unconfirmed"] = f"{result['read_address_unconfirmed']}. {why}"
    return out


async def pick(
    page,
    result: dict,
    *,
    candidate,
    text,
    action,
    group,
    search,
    ask,
    judged: set,
    clean,
    by_text=True,
    item=None,
    refused=None,
    box_ok=False,
    other_ok=False,
    around="",
) -> tuple[dict, str | None]:
    """(the found result of the one element the model named, its frame), else (``result``, None).

    ``result``: the finder's "not found". ``group``: the step means several elements. ``search``: the finder,
    bound to this call. ``ask``: facts → the verifier's outcome. ``judged``: the locators it called a different
    element; a new one is added. ``clean``: a text, or "" when it shows an org secret. ``by_text``: False = only
    the element of the locator itself, never one found by the text. ``item``: the locator of our own pick; then only a
    list that has it for an item. ``refused``: the handle of what was refused; then the element counts
    only when ``box_ok`` if it holds that one, else only when ``other_ok``. ``around``: the words the verifier is to
    see in a long list. Never raises."""
    from browser_service.config import config

    reads = action in READ_ACTIONS
    if result.get("error_type") not in _OPEN or not (candidate or text) or (group and not reads):
        return result, None

    async def look():
        frame, handle, how = await _find(page, candidate, text)
        if frame is None:
            return None, "", how
        if not by_text and how != "candidate":
            return None, "", ""
        if item is not None and not await handle.evaluate(
            _LIST_OF_JS, await item.element_handle(timeout=2000)
        ):
            return None, "", ""
        if refused is not None:
            # the browser compares no elements of two sites; one of another document is never held
            holds = await refused.owner_frame() == frame and await handle.evaluate(
                _HOLDS_JS, refused
            )
            if not (box_ok if holds else other_ok):
                return None, "", ""
        path = await _frame_path(frame)
        if path is None or (path and not clean(path)):
            return None, "", ""
        root = frame_root(page, path)
        if group:
            out = None
            while out is None and handle is not None:
                out = await _group_result(root, handle, path, result)
                handle = (await handle.evaluate_handle(_AROUND_JS)).as_element()
        elif reads:
            out = await _read_result(root, frame, handle, path, text, result)
        # the finder logs what the element is and shows: not one with an org secret
        elif all(map(clean, await handle.evaluate(ELEMENT_SAYS_JS))):
            out = await _performed_call(handle, path, text)
            if not all(clean(value) for value in out["element_data"].values() if value):
                return None, path, ""  # it holds the class of the element around it, too
        else:
            return None, path, ""
        logger.info(
            f"   📛 THE MODEL NAMED ONE ELEMENT ({how}) in {path or 'the page'}: "
            f"{'looked at again' if out else 'it has no address of its own'} (signal: named-pick)"
        )
        return out, path, ""

    try:
        out, path, why = await asyncio.wait_for(look(), config.locator.custom_action_timeout)
        if out is not None and not reads:
            out = await search(**out)
        if (
            out is None
            or not out.get("found")
            or out.get("one_of_group")
            or out.get("action_fit") == "misfit"
        ):
            return _with_word(result, why), None
        root = frame_root(page, path)
        bare = strip_frame(out["best_locator"], path)
        if reads and not group and await check_action_fit(root, bare, action, text):
            return result, None
        why = await _confirmed(page, out, path, ask, judged, clean, around)
        if why is not None:
            return _with_word(result, why), None
        if reads and not group:
            await _refresh_read_address_info(out, root)
        if isinstance(out.get("approach_metrics"), dict):
            out["approach_metrics"]["locator_approach"] = "named_element"
            await _stamp_resolved_tag(out, root, None, path)
    except Exception as e:  # noqa: BLE001 — the finder's own answer stands
        logger.info(f"   What the model named was not looked at: {type(e).__name__}")
        return result, None
    logger.info(f"   ✅ '{out['best_locator']}' ships by its name (signal: named-pick-shipped)")
    return {**out, "named_match": True}, path or None
