"""
What a ``check`` / ``uncheck`` / ``upload`` step acts on (plan 2026-12-23, C2 and C3).

These steps act on one kind of element only, and a locator that is unique and holds the step's words is
often another one: the <label> beside a box that belongs to nothing (d19), the button in front of a hidden
file input. So a pick must lead to the thing the step acts on, by the page's own ties, and is refused
otherwise.

A box is an <input type=checkbox|radio>, an element whose role is one, or the <label> of either; an
element inside a box or its label counts as that box. A button with aria-pressed is a toggle: it takes a
plain click, as before. A click step whose words name the box ("the checkbox INPUT element for ...") gets
the same check, but its pick is refused only when its own row holds a real box (``row_holds_box``).

A file input is the pointed element, its label's control, or the only one in the nearest container around
it that holds any (3 levels, never the body). Failing that, the page's only file input when it is hidden
and has no label: a drop zone's script puts it at the end of the body, tied to nothing. Not when a frame of
the page holds a file input too: then the far one may be somebody else's (a chat widget's).

Referenced by: agent/actions.py (the gate), agent/registration.py (the action)
Depends on: locators/pointed_identity.py (the one Control definition)
"""

import asyncio
import logging
import re

from browser_service.locators.action_fit import FIT_READ_TIMEOUT_MS
from browser_service.locators.pointed_identity import _NEAREST_CONTROL_JS

logger = logging.getLogger(__name__)

BOX_ACTIONS = frozenset({"check", "uncheck"})

# The box ``el`` leads to and its state, null when it leads to none. ``press`` clicks the box itself, in
# the page: no point is hit, so nothing that covers it is. A missing aria-checked reads as not ticked,
# as Playwright reads it.
_BOX_JS = f"""
(el, press) => {{
    {_NEAREST_CONTROL_JS}
    const role = (n) => (n.getAttribute('role') || '').trim().toLowerCase();
    const ROLES = ['checkbox', 'radio', 'switch', 'menuitemcheckbox', 'menuitemradio'];
    let c = nearestControl(el);
    if (c && c.localName === 'label') c = c.control;
    if (!c) return null;
    const native = c.localName === 'input' && ['checkbox', 'radio'].includes(c.type);
    const box = native || ROLES.includes(role(c));
    if (!box && !c.hasAttribute('aria-pressed')) return null;
    if (press) c.click();
    return {{
        toggle: !box,
        ticked: native ? c.checked : c.getAttribute('aria-checked') === 'true',
        radio: native ? c.type === 'radio' : role(c).endsWith('radio'),
        disabled: c.matches(':disabled') || !!c.closest('[aria-disabled="true"]'),
    }};
}}
"""


# What lies over the middle of ``el``, where a click lands, is a part of the box's own widget: the element
# that holds both holds no other control (iCheck, Bootstrap Toggle). In a page with one root a cookie bar
# can pass that, so nothing between the cover and that element may be fixed to the window or far larger
# than the box. A box of no size takes no click.
# shortcut: a small cover of somebody else that is not fixed counts as own; upgrade on a real case.
_OWN_COVER_JS = """
(el) => {
    const b = el.getBoundingClientRect();
    if (!b.width || !b.height) return false;
    let n = el.ownerDocument.elementFromPoint(b.left + b.width / 2, b.top + b.height / 2);
    for (; n && !n.contains(el); n = n.parentElement) {
        const c = n.getBoundingClientRect();
        if (['fixed', 'sticky'].includes(getComputedStyle(n).position)) return false;
        if (c.width > 4 * b.width || c.height > 4 * b.height) return false;
    }
    return !!n && !['body', 'html'].includes(n.localName)
        && n.querySelectorAll('a, button, input, select, textarea').length === 1;
}
"""


# The one file input ``t`` leads to, or null. ``far``: also the page's only one, tied to nothing.
_FILE_INPUT_JS = """
(t, far) => {
    const isFile = (n) => !!n && n.localName === 'input' && n.type === 'file';
    const filesIn = (root) => {
        const out = [];
        const walk = (r) => {
            for (const n of r.querySelectorAll('*')) {
                if (isFile(n)) out.push(n);
                if (n.shadowRoot) walk(n.shadowRoot);
            }
        };
        walk(root);
        if (root.shadowRoot) walk(root.shadowRoot);
        return out;
    };
    if (isFile(t)) return t;
    const label = t.closest('label');
    if (label && label.control) return isFile(label.control) ? label.control : null;
    const above = (n) => n.parentElement || (n.parentNode instanceof ShadowRoot ? n.parentNode.host : null);
    for (let n = t, d = 0; n && d <= 3 && !['body', 'html'].includes(n.localName); n = above(n), d++) {
        const near = filesIn(n);
        if (near.length) return near.length === 1 ? near[0] : null;
    }
    if (!far) return null;
    const all = filesIn(t.ownerDocument);
    const shown = (n) => n.checkVisibility({opacityProperty: true, visibilityProperty: true});
    return all.length === 1 && !all[0].labels.length && !shown(all[0]) ? all[0] : null;
}
"""

# Why ``el`` cannot be given a file, "" when it can. A label stands for its control, as in Playwright.
_FILE_FLAW_JS = """
(el) => {
    const c = el.localName === 'label' ? el.control : el;
    if (!c || c.localName !== 'input' || c.type !== 'file') return 'it is no file field';
    return c.matches(':disabled') ? 'it is disabled' : '';
}
"""

# A click step that means the box itself: the words NLRF's planner is told to write for one.
_BOX_INPUT_RE = re.compile(r"\b(?:check[ -]?box|radio(?:[ -]button)?)\s+input\b", re.IGNORECASE)

# Does the nearest row of ``el`` hold boxes of its own, and does each take the click in its middle? Any box in
# the row is too much (a tree parent holds its children's); a visible one too little (the box of a todo row has
# opacity 0 and lies on top). A box that takes no click has a drawn part, which may be the pick: not judged.
# shortcut: a row made of plain divs is no row, a box under a bar takes no click, and a switch that is only a
# scripted div beside a real box is refused once; upgrade on a real case.
_ROW_BOX_JS = """
(el) => {
    const ROW = 'tr, li, [role=row], [role=listitem], [role=treeitem], [role=option]';
    const BOX = 'input[type=checkbox], input[type=radio], [role=checkbox], [role=radio], [role=switch], '
        + '[role=menuitemcheckbox], [role=menuitemradio]';
    // Nothing outside the window is hit: scroll to the element as the click would.
    const e = el.getBoundingClientRect(), x = e.left + e.width / 2, y = e.top + e.height / 2;
    if (x < 0 || y < 0 || x > innerWidth || y > innerHeight) {
        el.scrollIntoView({block: 'center', inline: 'nearest', behavior: 'instant'});
    }
    const row = el.closest(ROW);
    const own = row ? [...row.querySelectorAll(BOX)].filter((box) => box.closest(ROW) === row) : [];
    return !!own.length && own.every((box) => {
        const b = box.getBoundingClientRect();
        if (!b.width || !b.height) return false;
        // contains: the tick drawn inside a box made by its role is a part of it
        return box.contains(
            box.getRootNode().elementFromPoint(b.left + b.width / 2, b.top + b.height / 2));
    });
}
"""


def names_a_box(description: str | None) -> bool:
    """True when the step's words name a checkbox or radio INPUT, not its label or its row."""
    return bool(_BOX_INPUT_RE.search(description or ""))


async def row_holds_box(target) -> bool:
    """True when the row of the Locator ``target`` holds real boxes only (``_ROW_BOX_JS``). Raises when it
    cannot be read."""
    return await target.evaluate(_ROW_BOX_JS, timeout=FIT_READ_TIMEOUT_MS)


async def file_input_of(target):
    """The one file input the ElementHandle ``target`` leads to, as an ElementHandle, or None. Raises when
    the page cannot be read."""
    near = (await target.evaluate_handle(_FILE_INPUT_JS, False)).as_element()
    if near is not None:
        return near
    far = (await target.evaluate_handle(_FILE_INPUT_JS, True)).as_element()
    if far is None or not await _in_a_frame_below(target):
        return far
    logger.info(
        "   ⛔ The page's only file field is far from the element, and a frame of the page holds "
        "another one (signal: far-file-input-refused)"
    )
    return None


async def _in_a_frame_below(target) -> bool:
    """True when a frame inside the document of ``target`` holds a file input. Read through Playwright,
    which enters a frame of another site too. A frame that does not answer does not count."""
    own = await target.owner_frame()
    frames = list(own.child_frames) if own else []
    for frame in frames:
        frames.extend(frame.child_frames)
    return any(await asyncio.gather(*(_holds_file_input(frame) for frame in frames)))


async def _holds_file_input(frame) -> bool:
    try:
        count = frame.locator('input[type="file"]').count()
        return await asyncio.wait_for(count, FIT_READ_TIMEOUT_MS / 1000) > 0
    except Exception as e:
        logger.info(
            f"   A frame could not be searched for a file field ({type(e).__name__}) "
            f"(signal: far-file-input-frame-unreadable)"
        )
        return False


async def file_flaw(target) -> str:
    """Why the Locator ``target`` cannot be given a file, "" when it can. Raises when it is not there."""
    return await target.evaluate(_FILE_FLAW_JS, timeout=FIT_READ_TIMEOUT_MS)


def hidden_input_of(result: dict) -> str | None:
    """The locator of the hidden input whose drawn stand-in ``result`` ships (handlers/checkbox.py)."""
    info = result.get("element_info") or {}
    return info.get("input_locator") if info.get("hidden_input") else None


async def box_state(target, hidden_input=None, press: bool = False) -> dict | None:
    """The box the Locator ``target`` leads to: ``toggle``, ``ticked``, ``radio``, ``disabled``; None when
    it leads to none. ``hidden_input``: the Locator of the box the finder drew ``target`` for (a slider
    beside a hidden input, tied by nothing else). ``press`` clicks the box in the page first. Raises when
    the page cannot be read."""
    state = await target.evaluate(_BOX_JS, press, timeout=FIT_READ_TIMEOUT_MS)
    if state is None and hidden_input is not None:
        state = await hidden_input.evaluate(_BOX_JS, press, timeout=FIT_READ_TIMEOUT_MS)
    return state


async def under_own_part(target) -> bool:
    """True when what covers the Locator ``target`` is a part of the box's own widget. Raises when the
    page cannot be read."""
    return await target.evaluate(_OWN_COVER_JS, timeout=FIT_READ_TIMEOUT_MS)
