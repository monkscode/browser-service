"""
The one builder: the address of the element the agent pointed at, made from that element itself.

The target is the identity gate's own (``pointed_target``): the indexed node, or what lies under the
point; for a performed step the nearest control at or above it. The words of the call never search
here, they are compared with the target once (``_shows_words``): a target that does not show them gets
no address. Every address must land on the target before it ships.

Order: its attributes, its own words, its words in their part of the page (``nav >> ...``), its link target,
the row the step names, each also as "the visible one"; for words that stand several times their place
among those; then the structural address (``structural_address``, the read rule's builder); then what is
likely to change; the place among its siblings and the full path come last. In a shadow root, where no path
works, the place among the siblings is the last word. A wait keeps the words it waits for first; a read
gets an address that holds the value it reads only in a named row, and the read rule replaces it there.

It took the place of the 18 coordinate strategies and of "role and name at the point" (26 Dec 2026).

Referenced by: locators/smart_locator.py
Depends on: locators/action_fit.py, locators/click_target.py, locators/css_tokens.py,
    locators/hidden_value.py, locators/pointed_identity.py, locators/read_target.py,
    locators/smart_locator.py (the attribute candidates, the row and the visible-only rescue),
    locators/stability.py
"""

import logging
import re
from typing import Any

from browser_service.locators import smart_locator as sl
from browser_service.locators.action_fit import READ_ACTIONS, check_action_fit
from browser_service.locators.click_target import ELEMENT_DATA_JS
from browser_service.locators.css_tokens import css_attr, css_class, css_id, quote_value, robot_safe
from browser_service.locators.handlers.collection import rows_around
from browser_service.locators.hidden_value import HIDES_TEXT_JS, SECRET_MARK
from browser_service.locators.pointed_identity import (
    _NEAREST_CONTROL_JS,
    count_inner_controls,
    hit_at,
    pointed_target,
    proven,
)
from browser_service.locators.read_target import (
    OWN_TEXT_JS,
    PAINTED_JS,
    _confirmed_node,
    carries_value,
    normalize_text,
    own_texts_match,
    structural_address,
)
from browser_service.locators.stability import (
    POSITIONAL,
    STABLE,
    VOLATILE,
    classify_locator,
    is_dynamic_text,
    score_stability,
)

logger = logging.getLogger(__name__)

CUT_SHORT_MIN = 20  # so many characters name an element also when the agent stopped reading there
MAX_NAME_LENGTH = 100
HREF_PRIORITY = 15
IN_ITS_PART = "in its part of the page"

_CONTROL_AT_JS = f"el => {{ {_NEAREST_CONTROL_JS} return nearestControl(el) || el; }}"

# What the target ``t`` shows and is. Texts are read without the parts that hold a secret.
_FACTS_JS = f"""
t => {{
    {_NEAREST_CONTROL_JS}
    const marked = '[{SECRET_MARK}]';
    const textOf = (n) => {{
        const c = n.cloneNode(true);
        c.querySelectorAll(marked + ', select').forEach((m) => m.remove());  // a label names its list, not the choices
        return (c.textContent || '').replace(/\\s+/g, ' ').trim();
    }};
    const own = ({OWN_TEXT_JS})(t);
    // a marked one that holds another keeps none of its text: it was typed, too
    if (!t.closest(marked) && t.querySelector(marked)) [own[0], own[1], own[6]] = [textOf(t), '', ''];
    const byId = (t.getAttribute('aria-labelledby') || '').split(/\\s+/).filter(Boolean)
        .map((id) => t.ownerDocument.getElementById(id)).filter(Boolean);
    const captioned = t.localName === 'input' && ['button', 'submit', 'reset'].includes(t.type);
    const pictures = t.querySelectorAll('img[alt]');
    const parent = t.parentElement;
    return {{
        texts: own,
        labels: [...(t.labels || []), ...byId].filter((n) => !n.closest(marked)).map(textOf).filter(Boolean),
        name: captioned ? own[1] : t.matches('input, textarea, select') ? '' : own[0],
        picture: pictures.length === 1 ? pictures[0].getAttribute('alt') : '',
        type: typeof t.type === 'string' ? t.type : '',
        control: isControl(t),
        hides: {HIDES_TEXT_JS}(t),
        field: t.matches('input, textarea, select') && !captioned,
        attrs: ['data-qa', 'data-cy', 'title', 'alt'].map((a) => [a, t.getAttribute(a) || '']),
        parentId: parent ? parent.id : '',
        place: parent ? [...parent.children].indexOf(t) + 1 : 0,
    }};
}}
"""

# The one row of the page that holds the name is another row of the target's own list or table.
_OTHER_ROW_JS = """
(t, name) => {
    const plain = (s) => (s || '').replace(/\\s+/g, ' ').trim().toLowerCase();
    const own = t.closest('tr, li, [role=row]');
    if (!own || plain(own.textContent).includes(plain(name))) return false;
    const kind = own.matches('[role=row]') ? '[role=row]' : own.localName;
    const named = [...own.getRootNode().querySelectorAll(kind)]
        .filter((r) => plain(r.textContent).includes(plain(name)));
    const list = own.closest('table, ul, ol, [role=grid], [role=table]') || own.parentElement;
    return named.length === 1 && !named[0].contains(t) && list.contains(named[0]);
}
"""

# Of the elements that show exactly the words: is one in the target, is one somewhere else?
_EXACT_JS = "(all, t) => [all.some((e) => t.contains(e)), all.some((e) => !t.contains(e))]"

# The places of those that are seen at the point, in or around the element the page names there.
_HOLDS_POINT_JS = f"""
(all, {{hit, dx, dy}}) => {{
    {PAINTED_JS}
    const box = hit.getBoundingClientRect(), x = box.left + dx, y = box.top + dy;
    const holds = (r) => x >= r.left && x <= r.right && y >= r.top && y <= r.bottom;
    return all.flatMap((e, i) => (hit.contains(e) || e.contains(hit)) && isSeen(e)
        && [...e.getClientRects()].some(holds) ? [i] : []);
}}
"""

_TAG_ROLES = {"a": "link", "button": "button", "textarea": "textbox", "select": "combobox"}
_TYPE_ROLES = {
    **dict.fromkeys(("button", "submit", "reset"), "button"),
    **dict.fromkeys(("text", "email", "tel", "url"), "textbox"),
    **{"checkbox": "checkbox", "radio": "radio", "search": "searchbox", "number": "spinbutton"},
}


def _plain(text: str) -> str:
    """The text on one line, without the glyphs an icon font draws."""
    return " ".join(re.sub("[\ue000-\uf8ff]", " ", text).split())


def _cut_short(texts: list[str], sent: str) -> bool:
    """The agent stopped reading: a text begins with the many characters it sent."""
    return len(sent) >= CUT_SHORT_MIN and any(normalize_text(t).startswith(sent) for t in texts)


def _shows_words(facts: dict[str, Any], words: str) -> bool:
    """Does the target show the words? Yes when one of its texts is them, or a control holds an element that
    is them. When another element of the page is exactly them, no. Else letter case does not count, the
    agent may have stopped reading, and every word may be a whole word of one text of a control."""
    texts = [t for t in (*facts["texts"], *facts["labels"], facts["picture"]) if t]
    if _plain(words) in map(_plain, texts):
        return True
    if facts["inside"] or facts["elsewhere"]:
        return bool(facts["inside"] and facts["control"])
    sent = normalize_text(words)
    if own_texts_match(texts, words) or _cut_short(texts, sent):
        return True
    whole = set(re.findall(r"\w+", sent))
    return bool(
        facts["control"]
        and whole
        and any(whole <= set(re.findall(r"\w+", normalize_text(t))) for t in texts)
    )


def _bare_point_refused(facts: dict[str, Any]) -> str:
    """Why a point alone gave no address: what it hit, by the name that ships it when the agent sends it as
    words. Not named: a field that hides its value, a box around one, a box with a long text."""
    texts, tag = facts["texts"], facts["data"]["tagName"]
    # a logo does not name the long text beside it
    picture = "" if facts["name"] else facts["picture"]
    names = (facts["name"], texts[3], texts[5], texts[4], picture, *facts["labels"], texts[2])
    short = (n for n in map(_plain, names) if 0 < len(n) <= MAX_NAME_LENGTH)
    name = "" if facts["hides"] else next(short, "")[:40].strip()
    if not name:
        return (
            "a point alone does not name it. Send its element_index if it shows one, else its exact "
            "text or a candidate_locator"
        )
    return (
        f"the point hits {'a picture' if tag == 'img' else f'<{tag}>'} named {name!r}. If that is the "
        f"one, send expected_text={name!r}, or its element_index if it shows one"
    )


async def _facts_of(ctx, target, words: str) -> dict[str, Any]:
    """The target's facts, its element data included."""
    facts = await target.evaluate(_FACTS_JS)
    data = await target.evaluate(ELEMENT_DATA_JS)
    inside, elsewhere = False, False
    shown = ctx.get_by_text(words, exact=True).filter(visible=True)
    if words and await shown.count():
        inside, elsewhere = await shown.evaluate_all(_EXACT_JS, target)
    data["textContent"] = facts["texts"][0][:300]
    return {**facts, "inside": inside, "elsewhere": elsewhere, "data": data}


def _own_candidates(facts: dict[str, Any], words: str) -> list[tuple[int, str, str, bool]]:
    """(priority, locator, tier, holds the words sent) from the attributes, the words and the link target."""
    data = facts["data"]
    tag = data["tagName"]
    out = [
        (c["priority"], c["locator"], c["stability"], False)
        for c in sl._build_element_data_candidates(data)
    ]

    def add(priority: int, locator: str, text: str) -> None:
        tier = VOLATILE if is_dynamic_text(text) else classify_locator(locator)
        out.append((priority, locator, tier, bool(words) and text == words))

    for name, value in facts["attrs"]:
        if value and len(value) <= MAX_NAME_LENGTH and (css := css_attr(name, value)):
            add(2 if name.startswith("data-") else 9, css, value)
    own = _plain(facts["name"])
    shown = [words] if own_texts_match([own], words) else []
    if len(own) <= MAX_NAME_LENGTH:
        shown.append(own)
    role = data["role"] or (
        _TYPE_ROLES.get(facts["type"], "") if tag == "input" else _TAG_ROLES.get(tag, "")
    )
    label = [data["ariaLabel"]] if role and data["ariaLabel"] else []
    names = [*shown, *facts["labels"], facts["picture"]] if role and not label else []
    holds = [words, *shown] if own else []
    direct = _plain(facts["texts"][6])
    for priority, form, texts in (
        (5, f"role={role}[name={{}}]", label),
        # the words may stand elsewhere later (a toast): the role first
        (6, f"role={role}[name={{}}]", names),
        (7, "text={}", shown),
        (8, "text={}", [direct] if len(direct) >= sl.MIN_TEXT_LENGTH else []),
        (8, f"{tag}:has-text({{}})", holds),
    ):
        for text in dict.fromkeys(filter(None, texts)):
            if quoted := quote_value(text, collapse=True):
                add(priority, form.replace("{}", quoted), text)
    href = data["href"]
    target = href if href.startswith("#") else href.split("?")[0].split("#")[0]
    if tag == "a" and len(target) > 1 and not target.lower().startswith("javascript:"):
        if css := css_attr("href", target, "=" if target == href else "^="):
            add(HREF_PRIORITY, tag + css, "")
    if data["role"] and (css := css_attr("role", data["role"])):
        add(HREF_PRIORITY + 1, css, "")  # the only alert of the page, when it has nothing else
    return [c for c in out if robot_safe(c[1])]


def _row_candidates(data: dict[str, Any]) -> list[tuple[int, str, str, bool]]:
    """What names the element only inside its row: its role or type, its classes, its tag."""
    out = [(c["locator"], c["stability"]) for c in sl._generate_attribute_css(data)]
    for token in data["className"].split():
        if css_class(token):
            out.append((data["tagName"] + css_class(token), score_stability("class", token)))
    out.append((data["tagName"], STABLE))
    return [(20, locator, tier, False) for locator, tier in out if robot_safe(locator)]


class _Builder:
    """One target and how an address is proven to land on it."""

    def __init__(
        self,
        page,
        ctx,
        frame,
        target,
        *,
        acts: bool,
        waits: bool,
        row: str | None,
        description: str,
    ):
        self.page, self.ctx, self.frame, self.target = page, ctx, frame, target
        self.acts, self.waits, self.row = acts, waits, row
        self.description = " ".join((description or "").lower().split())
        self.ambiguous: dict[str, Any] | None = None
        self.beside: dict[str, Any] | None = None

    async def lands(self, locator: str) -> str:
        """ "same", or "related" (the gate would ship it: the label of a field, the one control of a box;
        for a wait the element inside that shows the words), or ""."""
        if self.acts:
            ok, how = await proven(self.page, self.frame, locator, self.target, False)
            return ("related" if how == "only-control" else "same") if ok else ""
        try:
            matches = self.ctx.locator(locator)
            if await matches.count() != 1:
                return ""
            how = await self.target.evaluate(
                "(t, e) => e === t ? 'same' : t.contains(e) ? 'inside' : ''",
                await matches.element_handle(timeout=1000),
            )
        except Exception:
            return ""
        return "same" if how == "same" or (how and self.waits) else ""

    async def first(self, candidates, tier: str, scoped: bool = False) -> dict[str, Any] | None:
        """The first candidate of this tier that lands: alone, in the named row, or as the visible one."""
        for _, locator, stability, _ in sorted(candidates, key=lambda c: c[0]):
            if stability != tier:
                continue
            try:
                count = await self.ctx.locator(locator).count()
            except Exception:
                continue
            forms: list[tuple[str, dict[str, Any]]] = [] if scoped else [(locator, {})]
            if (count > 1 or scoped and count) and self.row:
                named = await sl._upgrade_to_row_anchor(self.ctx, locator, self.row)
                if named and named.get("locator"):
                    forms = [(named["locator"], {"row_anchored": True})]
                elif named:
                    self.ambiguous = self.ambiguous or named
            if count > 1 and not scoped:
                forms.append((f"{locator} >> visible=true", {"visibility_filtered": True}))
            for form, marks in forms if count else ():
                how = await self.lands(form)
                found = {"locator": form, "stability": tier, "how": "own", **marks}
                if how == "same":
                    return found
                if how:
                    self.beside = self.beside or found
        return None

    def counts(self, words: str) -> bool:
        """The step means a place ("the first Add"); "Fifth Avenue", the element's own words, asks for none."""
        return bool(sl._PLACE_RE.search(self.description.replace(words.lower(), " ")))

    async def in_its_part(self, candidates, words: str) -> dict[str, Any] | None:
        """Its words stand several times, once in its part of the page. A step that counts means the place:
        then only the row's name in the table it speaks of is looked for."""
        if self.ambiguous:
            bases, table = (
                [self.ambiguous["composite"]],
                sl._TABLE_PLACE_RE.search(self.description),
            )
        elif self.counts(words):
            return None
        else:
            bases, table = [c[1] for c in candidates if c[3] and c[2] == STABLE], None
        for base in bases:
            if inside := await sl._in_its_part(self.ctx, self.target, base, bool(table)):
                return {
                    "locator": inside,
                    "stability": classify_locator(inside),
                    "how": IN_ITS_PART,
                }
        return None

    async def in_ambiguous_row(self, path: str) -> dict[str, Any] | None:
        """The row's name fits several rows: the element's place among the matches in those rows."""
        if not self.ambiguous:
            return None
        inside = await sl._address_pick_in_row_chain(
            self.ctx, self.ambiguous["rows"], self.ambiguous["composite"], path
        )
        if not inside:
            return None
        logger.info(
            f"   📍 IN THE NAMED ROWS: {self.ambiguous['rows']!r} fit the row's name — '{inside}' "
            f"(signal: row-anchor-indexed-in-rows)"
        )
        return {"locator": inside, "stability": POSITIONAL, "how": "in the named rows"}

    async def waited(self, words: str) -> dict[str, Any] | None:
        """The words a wait waits for, as they stand: the only ones, the visible ones, those in the named
        row, else the target's own among several. A click on words that stand in a part of the target goes to the
        target itself."""
        if not (quoted := quote_value(words, collapse=True)):
            return None
        text = f"text={quoted}"
        tier = VOLATILE if is_dynamic_text(words) else STABLE
        if found := await self.first([(0, text, tier, True)], tier):
            return found
        seen = f"{text} >> visible=true"
        try:
            every = await self.ctx.locator(text).count()
            base = seen if await self.ctx.locator(seen).count() < every else text
            index = await self.ctx.locator(base).evaluate_all(
                "(all, t) => all.findIndex((e) => t.contains(e))", self.target
            )
            place = f"{base} >> nth={index}"
            if index >= 0 and self.acts and not await self.lands(place):
                place = await self.own_place(quoted) or place
        except Exception:
            return None
        return (
            {"locator": place, "stability": POSITIONAL, "how": "its words"} if index >= 0 else None
        )

    async def own_place(self, quoted: str) -> str:
        """The place of the target itself among its like that hold the words, "Shopping cart" beside "(1)" in one
        link; "" when it holds another control, which may be the one that the words name."""
        if await count_inner_controls(self.target):
            return ""
        tag, role = await self.target.evaluate("t => [t.localName, t.getAttribute('role') || '']")
        like = f"{tag}{css_attr('role', role) if role else ''}:has-text({quoted})"
        index = await self.ctx.locator(like).evaluate_all("(all, t) => all.indexOf(t)", self.target)
        return f"{like} >> nth={index}" if index >= 0 else ""


async def _best(
    builder: _Builder, facts, words: str, read: bool, bare: bool = False
) -> dict | None:
    """The best address of the target; None when none lands."""
    value = (words or facts["texts"][0]) if read else ""
    candidates = [c for c in _own_candidates(facts, words) if not carries_value(c[1], value)]
    quoted = quote_value(words, collapse=True)
    by_words = (0, f"text={quoted}", STABLE, True) if quoted else None
    if builder.waits and words:
        direct = _plain(facts["texts"][6])  # "You logged in" of a message with a close button in it
        for text in (words, direct) if len(direct) >= sl.MIN_TEXT_LENGTH else (words,):
            if found := await builder.waited(text):
                return found
    # The step names the row: its cell may be told by its text. The read rule (apply_read_target_policy) then
    # keeps the row and takes the text out.
    if read and builder.row and by_words:
        if found := await builder.first([by_words], STABLE, True):
            return found
        if builder.ambiguous and (found := await builder.in_its_part(candidates, words)):
            return found
    if not read:
        for some, tier in (
            ([c for c in candidates if c[0] < HREF_PRIORITY], STABLE),
            ([c for c in candidates if c[3]], VOLATILE),
        ):
            if found := await builder.first(some, tier):
                return found
        if words and (found := await builder.in_its_part(candidates, words)):
            return found
        links = [c for c in candidates if c[0] == HREF_PRIORITY]
        if not (words and builder.counts(words)) and (found := await builder.first(links, STABLE)):
            return found
    if builder.row:
        if found := await builder.first(_row_candidates(facts["data"]), STABLE, True):
            return found
    if builder.beside:
        return builder.beside
    if bare:  # neither words nor a number: its place on the page is never guessed from a point
        return await builder.first(candidates, VOLATILE)
    path = await structural_address(builder.ctx, builder.target, value)
    own = path and path["kind"] in ("id", "test-id", "class") and not builder.counts(words)
    if words and not (own or read or builder.ambiguous or is_dynamic_text(words)):
        # The id of the box around it may be one item's ("the latest order"): its place among its like stays.
        if found := await builder.waited(words):
            return found
    if path:
        tier = STABLE if path["kind"] == "card-path" else classify_locator(path["locator"])
        path = {"locator": path["locator"], "stability": tier, "how": path["kind"]}
        if in_rows := await builder.in_ambiguous_row(path["locator"]):
            return in_rows
        if tier == STABLE:
            return path
        top = "/html[1]" in path["locator"] and _plain(facts["name"])
        if top and not read and not is_dynamic_text(top) and (found := await builder.waited(top)):
            return found
    if found := await builder.first(candidates, STABLE):
        return found
    if path and read:
        return path
    if found := await builder.first(candidates, VOLATILE):
        return found
    if path:
        return path
    places = [css_id(facts["parentId"]), *map(css_class, facts["data"]["parentClassName"].split())]
    child = f"{facts['data']['tagName']}:nth-child({facts['place']})"
    found = await builder.first(
        [(9, f"{p} > {child}", POSITIONAL, False) for p in places if p], POSITIONAL
    )
    if found or not read or not (quoted := quote_value(_plain(value), collapse=True)):
        return found
    # a shadow root without any of these: the read rule keeps the words there, and nowhere else
    return await builder.first([(0, f"text={quoted}", STABLE, True)], STABLE)


async def _text_at(page, ctx, frame: str | None, text: str, point: tuple[float, float]):
    """The one element that shows exactly the text where the agent pointed, when the page names an element
    around it there: a page may keep its texts from the pointer. None when none or several: a cover is not
    around the text. Never raises."""
    try:
        hit = await hit_at(page, frame, point)
        box = await hit.bounding_box()
        shown = ctx.get_by_text(text, exact=True).filter(visible=True)
        # from the corner of the hit: in a frame the point is not in its page's own pixels
        at = {"hit": hit, "dx": point[0] - box["x"], "dy": point[1] - box["y"]}
        held = await shown.evaluate_all(_HOLDS_POINT_JS, at)
        return await shown.nth(held[0]).element_handle(timeout=1000) if len(held) == 1 else None
    except Exception:
        return None


async def pointed_address(
    page,
    ctx,
    frame: str | None,
    *,
    step: str | None,
    fit_action: str | None,
    locate_only: bool,
    words: str | None,
    element_data: dict | None,
    by_index: bool,
    point: tuple[float, float],
    row: str | None,
    description: str,
    group: bool = False,
    agent_point: tuple[float, float] | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """The address of what the agent pointed at, and why there is none: ``(address, "")`` or ``(None, why)``.

    ``ctx``: the page or the frame locator. ``step``: the step's action; ``fit_action``: the same, or None
    when it is not asked whether the element can do it. The address holds ``locator``, ``stability``,
    ``how``, ``data`` (the element's facts) and the row marks. For a ``group`` it is the address of the
    rows the element is one of, and their ``count``; when it is the only one now, its own, and ``kinds``:
    the addresses by its kind alone. ``agent_point``: the agent's own, as ``point`` may be the centre of the
    box around it (``_text_at``)."""
    target = await pointed_target(page, frame, element_data, by_index, point)
    if target is None:
        return None, "no element at the point"
    acts, text, node = step not in READ_ACTIONS, (words or "").strip(), None
    if acts:
        target = (await target.evaluate_handle(_CONTROL_AT_JS)).as_element()
    elif text:
        node, own = await _confirmed_node(target, text)
        if node is None and agent_point and not (by_index or group):
            if at := await _text_at(page, ctx, frame, text, agent_point):
                node, own = await _confirmed_node(at, text)
        whole, target = own_texts_match(own or [], text), node or target
    facts = await _facts_of(ctx, target, text)
    other = facts["inside"] or facts["elsewhere"]  # an element of the page is exactly the words
    if acts:
        # A field the caller knows was compared before (agent/actions.py ``_other_words_shown``).
        tag = (element_data or {}).get("tagName", "").lower()
        known = facts["field"] and tag == facts["data"]["tagName"] and not other
        shows = known or _shows_words(facts, text)
    else:
        # A part of the words was pointed at: what holds it counts only when the page has the words as one
        # text (a box of several rows does not; locators/list_read.py decides on those).
        shows = not text or own_texts_match(facts["texts"], text) and (whole or facts["inside"])
        shows = shows or not (node or other) and _cut_short(facts["texts"], normalize_text(text))
    if text and not shows:
        seen = next((t for t in (*facts["texts"], *facts["labels"]) if t), "")
        return None, f"the element you pointed at shows {' '.join(seen.split())[:40]!r}"
    if row and await target.evaluate(_OTHER_ROW_JS, row):
        return None, f"the element you pointed at is not in the row {row[:40]!r}"
    if not acts and not locate_only and row and _plain(row).lower() == _plain(text).lower():
        row = None  # the row is named by the very value the step reads (bs #31)
    if group and (rows := await rows_around(ctx, target)):
        tier = classify_locator(rows["locator"])
        how = {"stability": tier, "how": "its list or table", "group": True}
        return {**rows, **how, "data": facts["data"]}, ""
    waits = locate_only and not acts
    builder = _Builder(
        page, ctx, frame, target, acts=acts, waits=waits, row=row, description=description
    )
    bare = not (text or row or element_data)
    best = await _best(builder, facts, _plain(text), not acts and not locate_only, bare)
    if best is None and bare:
        return None, _bare_point_refused(facts)
    if best is None or not robot_safe(best["locator"]):
        return None, "no address of the element you pointed at was found"
    if misfit := await check_action_fit(ctx, best["locator"], fit_action, words):
        logger.info(
            f"   ⛔ pointed element: '{best['locator']}' — {misfit} (signal: action-misfit-rejected)"
        )
        return None, f"Action misfit: the element cannot perform '{fit_action}': {misfit}"
    if builder.ambiguous and not best.get("row_anchored") and best["how"] != IN_ITS_PART:
        best["row_anchor_ambiguous"] = True
    if group:
        kinds = [(c[1], c[2]) for c in _row_candidates(facts["data"])[:-1]]  # not the bare tag
        best["kinds"] = [k for k in kinds if await builder.lands(k[0]) == "same"]
    return {**best, "data": facts["data"], "verified": not bare}, ""


_FIELD_STEPS = frozenset({"input", "type", "select", "check", "uncheck", "upload"})
_FIELD_ROLES = ("textbox", "combobox", "searchbox", "spinbutton", "checkbox", "radio", "listbox")


async def _shown_once(ctx, words: str, row: str | None, field: bool):
    """The one visible element that the words name: the field they label (for a step on a field), what shows
    exactly them (in the named row, when the page has several), what holds the many characters the agent
    sent, what carries them as its label, hint, title or picture text. None when none or several."""
    if field:
        fields = ctx.locator("input, textarea, select").and_(ctx.get_by_label(words, exact=True))
        # A label around a select holds its options too; the name of the select does not.
        for role in _FIELD_ROLES:
            fields = fields.or_(ctx.get_by_role(role, name=words, exact=True))
        fields = fields.filter(visible=True)
        if await fields.count() == 1:
            return await fields.element_handle(timeout=1000)
    shown = ctx.get_by_text(words, exact=True).filter(visible=True)
    count = await shown.count()
    if count > 1:
        quoted = quote_value(words, collapse=True)
        named = row and quoted and await sl._upgrade_to_row_anchor(ctx, f"text={quoted}", row)
        if not (named and named.get("locator")):
            return None
        return await ctx.locator(named["locator"]).element_handle(timeout=1000)
    names = (css_attr(a, words) for a in ("aria-label", "placeholder", "title", "alt"))
    ways = [shown, *(ctx.locator(name).filter(visible=True) for name in names if name)]
    if len(words) >= CUT_SHORT_MIN:
        ways.insert(1, ctx.get_by_text(words).filter(visible=True))
    for way in ways:
        if await way.count() == 1:
            return await way.element_handle(timeout=1000)
    return None


async def worded_address(
    page,
    ctx,
    frame: str | None,
    *,
    step: str | None,
    fit_action: str | None,
    locate_only: bool,
    words: str,
    row: str | None,
    description: str,
) -> dict[str, Any] | None:
    """The one search by words, for a call whose pointed element does not show them: the address of the one
    element that does. A performed step still passes the identity gate behind it, and a read gets the words
    themselves, which the read rule replaces or refuses."""
    words = _plain(words)
    node = await _shown_once(ctx, words, row, step in _FIELD_STEPS) if words else None
    if node is None:
        return None
    acts = step not in READ_ACTIONS
    if acts:
        node = (await node.evaluate_handle(_CONTROL_AT_JS)).as_element()
    facts = await _facts_of(ctx, node, words)
    if row and await node.evaluate(_OTHER_ROW_JS, row):
        return None
    # A heading or a caption with the words is no field. For a box step they may name its row: the gate asks.
    if step in _FIELD_STEPS - {"check", "uncheck"} and (
        not facts["control"] or await node.evaluate("e => e.localName === 'label' && !e.control")
    ):
        return None
    if not acts and not locate_only:
        quoted = quote_value(words, collapse=True)
        tier = VOLATILE if is_dynamic_text(words) else STABLE
        found = {"locator": f"text={quoted}", "stability": tier, "how": "its words"}
        if row and quoted and await ctx.locator(found["locator"]).count() > 1:
            named = await sl._upgrade_to_row_anchor(ctx, found["locator"], row)
            if named and named.get("locator"):
                found |= {"locator": named["locator"], "row_anchored": True}
        return {**found, "data": facts["data"]} if quoted else None
    builder = _Builder(
        page, ctx, frame, node, acts=acts, waits=not acts, row=row, description=description
    )
    best = await _best(builder, facts, words, False)
    if best is None or not robot_safe(best["locator"]):
        return None
    if misfit := await check_action_fit(ctx, best["locator"], fit_action, words):
        logger.info(f"   ⛔ words: '{best['locator']}' — {misfit} (signal: action-misfit-rejected)")
        return None
    if builder.ambiguous and not best.get("row_anchored") and best["how"] != IN_ITS_PART:
        best["row_anchor_ambiguous"] = True
    return {**best, "data": facts["data"]}
