"""
The pointed element (point-then-prove D1): what the agent pointed at, read from the live page.

The target is the indexed node (its browser-use xpath) or the element under the agent's point —
never "the smallest indexed box around the point", which on TodoMVC was the whole app root.
``box_is_hit`` tells such a box from the hit: the box must be the hit itself or the nearest
control at or above it.

``proven`` (D2) is the identity gate's test: a locator ships for a performed step only when it
lands on the target or on one allowlisted relation of it (``RELATION_JS``). For a control, "the one
control of its kind beside it" must itself be a form field: a click on the <label> of nothing, the
button or the link beside a checkbox ticks nothing (d19).

``sole_content`` is the gate's last word for a click: an entry and the one element that holds all its
text act as one (d23, d25). It answers after the second search, so a better locator wins.

``index_or_point`` (d02, d21, d05) says which element is meant when the agent's number names one and its
own point, with the exact text, lies on another.

``text_belongs`` tells the gate, after a refusal, whether the agent's text is the pointed control's own
text or the name of the row its checkbox stands in, so that one more search can aim at it (d24, d25).
``shows_row_text`` tells a group step whether the row text it was sent is the pointed item itself.

``point_only`` (D4) names a locate-only pick the point alone found; ``count_inner_controls`` (D6)
tells a single control from a container of controls for the element verifier's silence rule.

``empty_named_target`` (bs #72's one exception, weekly d21) lets a wordless read through when its
candidate names exactly one EMPTY display element that is visibly rendered; ``empty_point_address``
takes the empty display under the agent's point when it named nothing.

Referenced by: agent/registration.py, agent/actions.py, locators/list_read.py
Depends on: locators/smart_locator.py (the open-shadow-aware hit-test helper),
    locators/frame_locator.py, locators/validation.py, locators/action_fit.py,
    locators/css_tokens.py, locators/hidden_value.py, locators/read_target.py
    (PAINTED_JS, OWN_TEXT_JS, the text comparison, structural_address)
"""

import asyncio
import re

from browser_service.locators.action_fit import IDENTITY_ACTIONS
from browser_service.locators.css_tokens import robot_safe
from browser_service.locators.frame_locator import frame_element, frame_root, strip_frame
from browser_service.locators.hidden_value import HIDES_VALUE_JS
from browser_service.locators.read_target import (
    _BESIDE_JS,
    _ROW_PLACE_RE,
    OWN_TEXT_JS,
    PAINTED_JS,
    names_text,
    normalize_text,
    own_texts_match,
    structural_address,
)
from browser_service.locators.smart_locator import _SHADOW_DOM_HELPER_JS
from browser_service.locators.validation import convert_to_playwright_locator

XPATH_TIMEOUT_MS = 1000

_HIT_JS = f"""
(args) => {{
    {_SHADOW_DOM_HELPER_JS}
    return getElementFromPointWithShadow(document, args.x, args.y);
}}
"""

# The target ``el`` names, or null: a body, html or a frame names no element (empty page, or a
# frame bs did not enter) — except a contenteditable body, an editor and so a control (TinyMCE
# q09), which a point on its html below a short body names too.
_TARGET_JS = """
el => {
    const t = el.localName === 'html' ? el.ownerDocument.body || el : el;
    if (t.localName === 'body' && t.isContentEditable) return t;
    return ['body', 'html', 'iframe', 'frame', 'frameset'].includes(t.localName) ? null : t;
}
"""

# The ONE Control definition (isControl), and the nearest control at or above ``el``: the element
# itself, then up to 6 ancestors, crossing open shadow hosts. null when none.
_NEAREST_CONTROL_JS = """
    function isControl(el) {
        const TAGS = ['a', 'button', 'input', 'select', 'textarea', 'label', 'summary', 'option'];
        const ROLES = ['button', 'link', 'checkbox', 'radio', 'switch', 'tab', 'menuitem',
            'menuitemcheckbox', 'menuitemradio', 'option', 'combobox', 'textbox', 'searchbox',
            'slider', 'spinbutton', 'treeitem'];
        const role = (el.getAttribute('role') || '').trim().toLowerCase();
        const editable = el.getAttribute('contenteditable');
        return TAGS.includes(el.localName) || ROLES.includes(role)
            || (editable !== null && editable.toLowerCase() !== 'false');
    }
    function nearestControl(el) {
        for (let level = 0; el && level <= 6; level++) {
            if (isControl(el)) return el;
            el = el.parentElement || (el.parentNode instanceof ShadowRoot ? el.parentNode.host : null);
        }
        return null;
    }
"""

# D6: the controls strictly inside ``t``, open shadow roots included; a label's own control is
# not one (a label wrapping its checkbox is that checkbox's click target).
_INNER_CONTROLS_JS = f"""
(t) => {{
    {_NEAREST_CONTROL_JS}
    const own = t.localName === 'label' ? t.control : null;
    let count = 0;
    const walk = (root) => {{
        for (const n of root.querySelectorAll('*')) {{
            if (n !== own && isControl(n)) count++;
            if (n.shadowRoot) walk(n.shadowRoot);
        }}
    }};
    walk(t);
    if (t.shadowRoot) walk(t.shadowRoot);
    return count;
}}
"""

_BOX_IS_HIT_JS = f"""
(hit, box) => {{
    {_NEAREST_CONTROL_JS}
    return hit === box || nearestControl(hit) === box;
}}
"""

# D2: how the locator's one match ``el`` relates to the target ``t``; "" = no allowlisted
# relation. A detached node throws (a re-render between the hit-test and this read): unreadable.
RELATION_JS = f"""
(el, t) => {{
    {_NEAREST_CONTROL_JS}
    if (!el.isConnected || !t.isConnected) throw new Error('detached');
    if (el === t) return 'same';
    if (nearestControl(t) === el) return 'control-above';
    // Playwright fills and clicks a label's control, so a label and its control are one.
    if ((el.localName === 'label' && el.control === t)
        || (t.localName === 'label' && t.control === el)) return 'only-control';
    // The one control of its kind beside the target. A container is never proven, and neither
    // is the body: an overlay's common ancestor with any page control is the body.
    if (nearestControl(el) !== el) return '';
    // The button that sends a form never stands for its file field; a "Browse" outside a form does.
    const by = nearestControl(t);
    if (el.type === 'file' && by && by.form && ['submit', 'image'].includes(by.type)) return '';
    // Beside a control only a form field stands for it: a label of nothing, a button or a link does
    // not act on it. Kept: a drawn switch (a label with no text), a label around or inside the target
    // whose control, if any, is inside the target, and a combobox with its own text field, either way
    // round (Select2, vue-select): one widget.
    if (by && by.localName !== 'label'
        && !['input', 'select', 'textarea'].includes(el.localName)) {{
        const drawn = !el.textContent.trim();
        const nested = (el.contains(by) || by.contains(el)) && (!el.control || by.contains(el.control));
        const field = 'input:is(:not([type]), [type=text], [type=search]), textarea, '
            + '[role=textbox], [role=searchbox]';
        const combo = (o, i) => o.getAttribute('role') === 'combobox' && o.contains(i)
            && i.matches(field);
        if (!combo(el, by) && !combo(by, el)
            && (el.localName !== 'label' || !(drawn || nested))) return '';
    }}
    // The caption beside a drawn box: a label of nothing, a click on it does nothing.
    if (el.localName === 'label' && !el.control && el.textContent.trim()
        && !el.contains(t) && !t.contains(el)) return '';
    const above = [];
    for (let n = t, d = 0; n && d <= 3; n = n.parentElement, d++) above.push(n);
    let lca = null;
    for (let n = el, d = 0; n && d <= 3 && !lca; n = n.parentElement, d++) {{
        if (above.includes(n)) lca = n;
    }}
    if (!lca || ['body', 'html'].includes(lca.localName)) return '';
    const kind = (n) => [n.localName, typeof n.type === 'string' ? n.type : '',
        (n.getAttribute('role') || '').trim().toLowerCase()].join('|');
    const mine = kind(el);
    const same = [lca, ...lca.querySelectorAll(el.localName)].filter((n) => kind(n) === mine);
    return same.length === 1 ? 'only-control' : '';
}}
"""

# A click on ``el`` acts on ``t`` because one is the other's sole content: one holds the other, both
# show the same text, neither is a field, no other control is in the outer one, and the middle of
# ``el`` (where Playwright clicks) lands in ``t``. Nothing else is drawn in the outer one either: a
# close cross drawn by CSS is no control, and the agent that pointed at the entry may have meant it.
# ``hit``, the element under the agent's own point, settles that when it lies on ``el``. ``anchor``
# (the step's row) must be in the text of the row the pair stands in. A shadow root's content cannot
# be judged: refused.
_SOLE_CONTENT_JS = f"""
(el, {{t, hit, anchor}}) => {{
    {_SHADOW_DOM_HELPER_JS}
    {_NEAREST_CONTROL_JS}
    {PAINTED_JS}
    const [outer, inner] = el.contains(t) ? [el, t] : [t, el];
    if (!el.isConnected || outer === inner || !outer.contains(inner)) return false;
    if (['body', 'html'].includes(outer.localName)) return false;
    const inside = [...outer.querySelectorAll('*')];
    if (outer.getRootNode() instanceof ShadowRoot) return false;
    if ([outer, ...inside].some((n) => n.shadowRoot || customElements.get(n.localName))) return false;
    const FIELDS = ['textbox', 'searchbox', 'combobox', 'spinbutton', 'slider'];
    const field = (n) => n.matches('input, textarea, select') || n.isContentEditable
        || FIELDS.includes((n.getAttribute('role') || '').trim().toLowerCase());
    if (field(outer) || field(inner)) return false;
    if (inside.some((n) => n !== inner && isControl(n))) return false;
    const text = (n) => (n.innerText || '').replace(/\\s+/g, ' ').trim();
    if (!text(outer) || text(outer) !== text(inner)) return false;
    const row = text(outer.closest('tr, li, [role=row], [role=listitem]') || outer).toLowerCase();
    if (!row.includes((anchor || '').replace(/\\s+/g, ' ').trim().toLowerCase())) return false;
    const box = el.getClientRects()[0];
    if (!box) return false;
    const landed = getElementFromPointWithShadow(
        document, box.left + box.width / 2, box.top + box.height / 2);
    if (!landed || !t.contains(landed)) return false;
    if (hit && el.contains(hit)) return true;
    if (getComputedStyle(outer).backgroundImage !== 'none' || pseudoDrawn(outer)) return false;
    return !inside.some((n) => isSeen(n) && (n.matches(PICTURES) || pseudoDrawn(n)
        || (n !== inner && (fillDrawn(getComputedStyle(n)) || edgeDrawn(getComputedStyle(n))))));
}}
"""

# The page's own hit test in the middle of ``el``: ``t``, or an element inside it.
_POINTER_LANDS_ON_JS = f"""
(el, t) => {{
    {_SHADOW_DOM_HELPER_JS}
    const box = el.getBoundingClientRect();
    const hit = getElementFromPointWithShadow(
        document, box.left + box.width / 2, box.top + box.height / 2);
    return !!hit && t.contains(hit);
}}
"""

# The texts ``i``, the element the agent's number names, and ``hit``, the element under its point, show,
# each with its nearest control; null when the number stands whatever they say: one holds the other,
# ``i`` is a field or shows no text (an icon in the row the text names), the point is on plain text or on a
# <label> beside a control of another kind (a caption), or one of them is in a shadow root (the finder
# cannot address it).
_INDEX_OR_POINT_JS = f"""
(i, hit) => {{
    {_NEAREST_CONTROL_JS}
    const texts = {OWN_TEXT_JS};
    if (!i.isConnected || !hit.isConnected) throw new Error('detached');
    if ([i, hit].some((n) => n.getRootNode() instanceof ShadowRoot)) return null;
    const control = nearestControl(hit), mine = nearestControl(i);
    if ((control || hit).contains(i) || i.contains(hit)) return null;
    const captioned = i.matches('input') && ['button', 'submit', 'reset'].includes(i.type);
    const FIELDS = ['textbox', 'searchbox', 'combobox', 'spinbutton', 'slider'];
    const field = (n) => n.matches('input, textarea, select') || n.isContentEditable
        || FIELDS.includes((n.getAttribute('role') || '').trim().toLowerCase());
    if (!captioned && field(mine || i)) return null;
    if (!(captioned ? i.value : i.innerText || '').trim()) return null;
    if (mine && (!control || (control.localName === 'label' && mine.localName !== 'label'))) return null;
    return {{
        pointed: [...texts(hit), ...texts(control || hit)],
        indexed: [...texts(i), ...texts(mine || i)],
    }};
}}
"""

# Whose text is ``want`` (whitespace folded, any letter case)? {how: 'own-text', role, tag}: the
# target control's own; {how: 'row-text'}: ``boxStep`` and the target is a wordless checkbox / radio /
# switch, the only control of its kind in its row, and an element of that row has exactly that text;
# null: neither, or ``anchor`` (the step's row) is not in the text of the target's row, or of the target
# when it stands in no row: the agent pointed into another row. A value is read only from a button-type
# input, and a secret-marked field never.
_TEXT_BELONGS_JS = f"""
(t, {{want, anchor, boxStep}}) => {{
    {_NEAREST_CONTROL_JS}
    const hides = {HIDES_VALUE_JS};
    const norm = (s) => (s || '').replace(/\\s+/g, ' ').trim().toLowerCase();
    const role = (n) => (n.getAttribute('role') || '').trim().toLowerCase();
    const type = (n) => (typeof n.type === 'string' ? n.type : '');
    const text = norm(want);
    if (!text || !isControl(t) || hides(t)) return null;
    const captioned = t.localName === 'input' && ['button', 'submit', 'reset'].includes(type(t));
    const own = norm(captioned ? t.value : t.innerText);
    const row = t.closest('tr, li, [role=row], [role=listitem]');
    if (!(row ? norm(row.innerText) : own).includes(norm(anchor))) return null;
    if (own === text) {{
        const aria = role(t) || (t.localName === 'a' ? 'link' : 'button');
        return {{how: 'own-text', role: aria, tag: t.localName}};
    }}
    const box = (t.localName === 'input' && ['checkbox', 'radio'].includes(type(t)))
        || ['checkbox', 'radio', 'switch'].includes(role(t));
    if (!boxStep || !box || own || !row) return null;
    const kind = (n) => [n.localName, type(n), role(n)].join('|');
    if ([...row.querySelectorAll(t.localName)].filter((n) => kind(n) === kind(t)).length !== 1) {{
        return null;
    }}
    const named = [...row.querySelectorAll('*')].some((n) => norm(n.innerText) === text && !hides(n));
    return named ? {{how: 'row-text'}} : null;
}}
"""

# A collection: the target is one of the matches or holds one (crossing open shadow hosts).
_HOLDS_MATCH_JS = """
(t, matches) => {
    if (!t.isConnected) throw new Error('detached');
    return matches.some((m) => {
        for (let n = m; n; n = n.parentNode instanceof ShadowRoot ? n.parentNode.host : n.parentNode) {
            if (n === t) return true;
        }
        return false;
    });
}
"""

# How a refusal names an element: <tag id=… type=… role=… class=…>, attributes only.
_DESCRIBE_JS = """
el => {
    const bits = [el.localName];
    for (const name of ['id', 'type', 'role', 'class']) {
        const value = (el.getAttribute(name) || '').trim().replace(/\\s+/g, ' ');
        if (value) bits.push(name + '=' + value.slice(0, 40));
    }
    return '<' + bits.join(' ') + '>';
}
"""

# An empty display: no own text, no media and no control (the ONE Control definition, isControl:
# tags, ARIA roles, contenteditable) in or at it, big enough to show a line, and painted where it
# stands. bs #72's announcer (an empty role=alert div, 1x1, clip rect(0 0 0 0))
# must stay refused. A hand-written list of hiding styles let five hidden kinds through (a
# zero-area clip, clip-path, an ancestor's 0x0 overflow clip, an ancestor's opacity 0, an opaque
# cover), so the browser decides: checkVisibility (display, visibility, opacity, ancestors too),
# then its own hit test at the box centre must land on the element or inside it.
# shortcut: a visible empty box with pointer-events:none, under a transparent layer, or outside
# the viewport is refused (fail-safe: NOT FOUND, never a wrong ship); upgrade on a real case.
# shortcut: an <input> used as a display stays refused; upgrade on a real case.
# shortcut: a box hidden by a filter, by an opacity just above 0, or by how the parent page hides
# its iframe is not seen (the verifier's match is still required); upgrade on a real case.
# shortcut: the 8 px floor is a heuristic for "can show a line of text"; upgrade if a real display
# smaller than 8 px is refused. shortcut: text or a control only inside a shadow root (the
# element's own or a descendant's) is not seen, so such a display reads as empty (the verifier is
# told "(empty)" and its match is still required); upgrade if a real one ships wrong.
_EMPTY_DISPLAY_JS = f"""
el => {{
    {_SHADOW_DOM_HELPER_JS}
    {_NEAREST_CONTROL_JS}
    if (['html', 'body'].includes(el.localName)) return false;
    const MEDIA = 'img,svg,canvas,video,iframe';
    if (el.matches(MEDIA) || el.querySelector(MEDIA)) return false;
    if (isControl(el) || [...el.querySelectorAll('*')].some(isControl)) return false;
    if ((el.textContent || '').trim() !== '') return false;
    const box = el.getBoundingClientRect();
    if (box.width < 8 || box.height < 8) return false;
    if (!el.checkVisibility({{opacityProperty: true, visibilityProperty: true}})) return false;
    let n = getElementFromPointWithShadow(
        document, box.left + box.width / 2, box.top + box.height / 2);
    while (n && n !== el) {{
        const root = n.getRootNode();
        n = n.parentElement || (root instanceof ShadowRoot ? root.host : null);
    }}
    return n === el;
}}
"""


async def _kept(handle):
    """The element ``handle`` names (``_TARGET_JS``), or None for none, body, html, a frame."""
    if handle is None:
        return None
    return (await handle.evaluate_handle(_TARGET_JS)).as_element()


async def hit_at(page, iframe_context: str | None, point: tuple[float, float]):
    """The element under ``point`` (viewport pixels), inside the frame with frame-relative
    coordinates; None for nothing. Raises when the page cannot be read."""
    frame, (x, y) = page, point
    if iframe_context:
        iframe = frame_element(page, iframe_context)
        box = await iframe.bounding_box(timeout=XPATH_TIMEOUT_MS)
        frame = await (await iframe.element_handle(timeout=XPATH_TIMEOUT_MS)).content_frame()
        if box is None or frame is None:
            raise RuntimeError(f"cannot enter the frame {iframe_context}")
        x, y = x - box["x"], y - box["y"]
    return (await frame.evaluate_handle(_HIT_JS, {"x": x, "y": y})).as_element()


async def _hit_at(page, iframe_context: str | None, point: tuple[float, float]):
    """``hit_at``, and None for body, html or an iframe too."""
    return await _kept(await hit_at(page, iframe_context, point))


async def pointed_target(
    page,
    iframe_context: str | None,
    element_data: dict | None,
    by_index: bool,
    point: tuple[float, float] | None,
):
    """The element the agent pointed at, as an ElementHandle, or None. Never raises.

    With ``by_index`` and an xpath: the element at that xpath in the frame root. Otherwise, or
    when the xpath fails: the open-shadow-aware element under ``point`` (viewport pixels),
    hit-tested inside the frame with frame-relative coordinates. ``point`` None = no fallback.
    """
    try:
        return await pointed_target_or_raise(page, iframe_context, element_data, by_index, point)
    except Exception:
        return None


async def pointed_target_or_raise(
    page,
    iframe_context: str | None,
    element_data: dict | None,
    by_index: bool,
    point: tuple[float, float] | None,
):
    """``pointed_target``, except that a page the point cannot be read on raises: the identity
    gate tells "unreadable" from "no element"."""
    xpath = (element_data or {}).get("xpath")
    if by_index and xpath:
        root = frame_root(page, iframe_context)
        try:
            node = root.locator(f"xpath={xpath}")
            if await node.count():  # an svg or shadow path never resolves: do not wait for it
                target = await _kept(await node.element_handle(timeout=XPATH_TIMEOUT_MS))
                # The number may name an element of a frame inside this one: its path starts anew there and
                # finds another element here (bs #92).
                if target and iframe_context and point is not None:
                    hit = await hit_at(page, iframe_context, point)
                    if hit and await hit.evaluate(
                        "(h, t) => ['iframe', 'frame'].includes(h.localName) && !t.contains(h)",
                        target,
                    ):
                        return None
                return target
        except Exception:  # unresolvable xpath (svg, shadow, re-render): the point decides
            pass
    return None if point is None else await _hit_at(page, iframe_context, point)


async def proven(
    page, iframe_context: str | None, locator: str, target, is_collection: bool
) -> tuple[bool, str]:
    """Does ``locator`` land on ``target`` (D2)? ``(True, relation)`` or ``(False, reason)``.

    The frame hop is stripped and the locator counted in the frame. A collection is proven when
    the target is one of its matches or holds one; a single result when it matches exactly one
    element with a ``RELATION_JS`` relation. The reason names both elements by tag and box
    centre; any read error, a detached node included, is ``(False, "unreadable")``. Never raises.
    """
    try:
        root = frame_root(page, iframe_context)
        selector = convert_to_playwright_locator(strip_frame(locator, iframe_context))[0]
        matches = root.locator(selector)
        count = await matches.count()
        found = f"{count} elements"
        if is_collection:
            if count >= 1 and await target.evaluate(
                _HOLDS_MATCH_JS, await matches.element_handles()
            ):
                return True, "collection"
        elif count == 1:
            element = await matches.element_handle(timeout=XPATH_TIMEOUT_MS)
            relation = await element.evaluate(RELATION_JS, target)
            if relation:
                return True, relation
            found = await _named(element)
        return False, f"finds {found}; the element you pointed at is {await _named(target)}"
    except Exception:
        return False, "unreadable"


async def sole_content(
    page,
    iframe_context: str | None,
    locator: str,
    target,
    agent_point: tuple[float, float] | None,
    row_anchor: str | None = None,
) -> bool:
    """True when a click on ``locator``'s one match acts on ``target`` because one is the other's sole
    content (``_SOLE_CONTENT_JS``). ``agent_point``: the agent's own point in viewport pixels, None
    when it is not known. ``row_anchor``: the text that names the step's row. Any read error is False.
    Never raises."""
    try:
        root = frame_root(page, iframe_context)
        matches = root.locator(
            convert_to_playwright_locator(strip_frame(locator, iframe_context))[0]
        )
        if await matches.count() != 1:
            return False
        hit = await _hit_at(page, iframe_context, agent_point) if agent_point else None
        element = await matches.element_handle(timeout=XPATH_TIMEOUT_MS)
        args = {"t": target, "hit": hit, "anchor": row_anchor}
        return bool(await element.evaluate(_SOLE_CONTENT_JS, args))
    except Exception:
        return False


async def pointer_lands_on(page, iframe_context: str | None, locator: str, target) -> bool:
    """True when the pointer over the middle of ``locator``'s one match is over ``target`` too: a hover
    there is a hover on ``target``, whichever of the two holds the other. Any read error is False.
    Never raises."""
    try:
        root = frame_root(page, iframe_context)
        selector = convert_to_playwright_locator(strip_frame(locator, iframe_context))[0]
        element = await root.locator(selector).element_handle(timeout=XPATH_TIMEOUT_MS)
        return bool(await element.evaluate(_POINTER_LANDS_ON_JS, target))
    except Exception:
        return False


async def index_or_point(indexed, hit, text: str) -> str | None:
    """Which element a call means whose number and point are two elements. "point": ``hit`` shows exactly
    ``text`` (letter case and spaces aside) and ``indexed`` does not; "both": both show it, nobody can
    say; None: the number stands (``_INDEX_OR_POINT_JS``). Both handles must live in one document.
    Raises when they cannot be read."""
    texts = await indexed.evaluate(_INDEX_OR_POINT_JS, hit)
    wanted = normalize_text(text)
    if not texts or not wanted or wanted not in map(normalize_text, texts["pointed"]):
        return None
    return "both" if own_texts_match(texts["indexed"], text) else "point"


async def shown_target(
    page, iframe_context, element_data, by_index, point, pixel_point, text: str | None
):
    """``pointed_target``; of an index-less point (``pixel_point``) read as pixels the element there, when
    that one shows ``text`` and the one under the scaled point does not. Never raises."""
    target = await pointed_target(page, iframe_context, element_data, by_index, point)
    if pixel_point is None or not text or await shows_row_text(target, text):
        return target
    other = await pointed_target(page, iframe_context, None, False, pixel_point)
    return other if await shows_row_text(other, text) else target


async def shows_row_text(target, text: str | None) -> bool:
    """True when ``target`` itself shows ``text``: as its whole text, or as one line or table cell of it,
    letter case, spaces and a cut end ("...") aside. A part of a line does not count ("1" in "10").
    Such a text names no row around ``target``. No target or any read error is False. Never raises."""
    try:
        texts = await target.evaluate(OWN_TEXT_JS)
        return own_texts_match([*texts, *re.split(r"[\n\t]", texts[0])], text)
    except Exception:
        return False


async def is_sample_row(target, row_text: str | None, words: str) -> bool:
    """True when ``row_text`` stands beside ``target`` in its row, and ``words``, the plan's and the user's, name no row:
    they count none ("the first row") and hold no text that stands beside it and no word of ``row_text`` ("the row of
    Airi"). The agent then read the name of the row it happens to point at off the page. Never raises."""
    try:
        beside = await target.evaluate(
            f"el => {{ const row = el.closest('tr, li, [role=row], [role=listitem]'); "
            f"return row && row !== el ? ({_BESIDE_JS})(row, el) : []; }}"
        )
    except Exception:
        return False
    return (
        own_texts_match(beside, row_text)
        and not _ROW_PLACE_RE.search(words)
        and not any(names_text(words, t) for t in [*beside, *re.findall(r"\w+", row_text or "")])
    )


async def text_belongs(target, text: str, row_anchor: str | None, box_step: bool) -> dict | None:
    """How ``text`` belongs to the pointed control (``_TEXT_BELONGS_JS``), or None. ``row_anchor``: the
    text that names the step's row. ``box_step``: the step is a checkbox / radio / switch step. Raises
    when the element cannot be read."""
    args = {"want": text, "anchor": row_anchor, "boxStep": box_step}
    return await target.evaluate(_TEXT_BELONGS_JS, args)


async def _named(handle) -> str:
    """``<tag id=… type=… role=… class=…> at (x, y)``: the box centre in viewport pixels tells two
    alike elements apart (no text or value is read). No box (hidden): the tag alone."""
    name = await handle.evaluate(_DESCRIBE_JS)
    box = await handle.bounding_box()
    if box is None:
        return name
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    return f"{name} at ({round(x)}, {round(y)})"


async def box_is_hit(box, hit) -> bool:
    """True when ``box`` is ``hit`` or the nearest control at or above it.

    Both handles must live in one frame; an unreadable pair raises, and the caller decides.
    """
    return bool(await hit.evaluate(_BOX_IS_HIT_JS, box))


async def count_inner_controls(target, timeout_s: float = 2.0) -> int:
    """How many controls ``target`` (a Locator or an ElementHandle) holds, not counting a label's
    own control. Raises when the page cannot be read; the caller decides."""
    return await asyncio.wait_for(target.evaluate(_INNER_CONTROLS_JS), timeout_s)


async def empty_named_target(search_root, candidate_locator: str | None) -> bool:
    """True when ``candidate_locator`` names exactly one EMPTY display element in ``search_root``
    (the page, or the step's frame locator): a Robot-safe string, counted once, read once
    (``_EMPTY_DISPLAY_JS``). Any read error is False. Never raises."""
    try:
        if not isinstance(candidate_locator, str) or not candidate_locator.strip():
            return False
        if not robot_safe(candidate_locator):  # the candidate block would not ship it either
            return False
        matches = search_root.locator(convert_to_playwright_locator(candidate_locator)[0])
        if await matches.count() != 1:
            return False
        return bool(await matches.evaluate(_EMPTY_DISPLAY_JS, timeout=XPATH_TIMEOUT_MS))
    except Exception:
        return False


# Its own text cannot be read from outside: in an open shadow root, or a host of one.
_SHADOW_PART_JS = """el => el.getRootNode() instanceof ShadowRoot || !!el.shadowRoot
    || !!customElements.get(el.localName)"""


async def empty_point_address(
    page,
    iframe_context: str | None,
    candidate_locator: str | None,
    point: tuple[float, float],
) -> str | None:
    """The value-free address of the EMPTY display (``_EMPTY_DISPLAY_JS``) under the agent's ``point``,
    for a wordless read; None when there is none, it is in a shadow root, or ``candidate_locator``
    names something: a candidate that matches nothing counts as none, one that cannot be read does
    not. Never raises."""
    try:
        root = frame_root(page, iframe_context)
        candidate = (candidate_locator or "").strip()
        if candidate and await root.locator(convert_to_playwright_locator(candidate)[0]).count():
            return None
        hit = await _hit_at(page, iframe_context, point)
        if hit is None or await hit.evaluate(_SHADOW_PART_JS):
            return None
        if not await hit.evaluate(_EMPTY_DISPLAY_JS):
            return None
        address = await structural_address(root, hit, "")
        return address["locator"] if address else None
    except Exception:
        return None


def point_only(element_data, expected_text, locate_only, action, is_collection) -> bool:
    """A locate-only step's call that named no element (no element data, no words): only the
    point found it, so only the element verifier can prove it (D4). Flag off (``action`` None),
    a collection or a performed step (the identity gate proves those) is never point-only."""
    return (
        not element_data
        and not (expected_text or "").strip()
        and bool(locate_only)
        and action is not None
        and is_collection is not True
        and action not in IDENTITY_ACTIONS
    )
