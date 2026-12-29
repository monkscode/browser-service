"""A step the agent did by itself after our typing, that the test needs too.

"Search for dress": the plan types and presses Enter. On a page where Enter does nothing the agent clicks the search
button, finds the results, and the test, which only presses Enter, reads the old list. Or the plan forgets to send a
login form, the agent sends it, and the test never does.

Only what follows a field WE typed into is looked at, up to the next element that is found. In the demo's 147 runs
every click of the agent's own after a CLICK step was a repeat of that same click (it saw nothing happen): in the test
it would act twice. Two cases, each with ONE act of the agent:

- The plan's Enter changed nothing on the page, then a click on the button beside the field did: ``own_step`` with
  ``instead_of``, the click takes the place of the Enter.
- The plan names nothing after the typing, and the agent pressed Enter in the field or clicked the button beside it,
  and the plan's next element was not there before: ``own_step`` with ``before``, the id of that element.

``idle_enter`` alone says: Enter changed nothing, in no frame of the page either, and nobody did anything about it.

What the page does decides, never the model's words: the address, the document, the tabs, the text that is shown, the
values and the pictures, read right before each act and again when the agent does the next thing. It thinks for seconds in between, so a late
answer of the page counts, and a page that moves by itself (a clock, a carousel) is never "unchanged": then nothing is
added. Anything unclear adds nothing: the test is as it was before.

``send`` comes before all that, when NLRF marks the plan's Enter as one the request never asked for (``enter_unasked``;
owner, 28 Dec 2026). Right after our typing WE do what the test will do, so that every later element is looked for on
the page the test will see: nothing when the plan clicks the button itself next, or when the rows on the page answered
the typing already (``action: none``); else a click on the field's own button (``action: click``), when the page then shows
that it worked, something was sent, the page cannot be read any more, or our time ends before we know. No such button,
or none of these: the agent is told to press Enter, and all of the above holds.

The button's address comes from our own finder before the click, and ships only when it lands on the clicked element.

Limits: when the typed element is the plan's last one the run ends there and Enter is never pressed; a button in
another frame than its field, a button that opens a tab or a dialog, and a link are not added.

Referenced by: agent/registration.py, tasks/workflow.py (``answers``)
Depends on: locators/pointed_identity.py, locators/frame_locator.py, agent/actions.py (the finder),
agent/record_tier.py (``_click_once``)
"""

import asyncio
import logging
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from browser_service.agent.record_tier import _click_once
from browser_service.locators.action_fit import READ_ACTIONS
from browser_service.locators.click_target import ELEMENT_DATA_JS, ELEMENT_SAYS_JS
from browser_service.locators.frame_locator import frame_element, frame_root, strip_frame
from browser_service.locators.pointed_identity import pointed_target, proven
from browser_service.locators.read_change import _ENGINE_JS
from browser_service.locators.validation import convert_to_playwright_locator

logger = logging.getLogger(__name__)

ENTER = "press Enter"
_NOTHING = "it changed nothing"

# The agent's actions that only look, or wait. Every one not named here may change the page.
_LOOKS = frozenset(
    {"wait", "scroll", "extract", "find_text", "dropdown_options", "screenshot", "done"}
    | {"read_file", "write_file", "replace_file"}
)

_READ_S = 1.5
_FRAME_S = 0.7
# The finder may take its 5 seconds.
_FIND_S = 8.0
# How long an Enter gets to change the page, before the agent's next act and before it is called idle.
_SETTLE_S = 2.0
# ``send``: how long rows get to answer the typing, our click to find its button free, and the page to answer the click.
_REACT_S = 1.5
_CLICK_MS = 3000
_SENT_S = 8.0
_SEND_S = 25.0

# What is shown, open shadow roots included; ``rest``: the values and the pictures.
_LOOK_JS = """
() => {
    const texts = [], rest = [];
    const walk = (root) => {
        for (const e of root.querySelectorAll('*')) {
            if (e.shadowRoot) {
                for (const child of e.shadowRoot.children) texts.push(child.innerText || '');
                walk(e.shadowRoot);
            }
            if (e.matches('input, textarea, select')) {
                rest.push(['checkbox', 'radio'].includes(e.type) ? e.checked : e.value);
            } else if (e.localName === 'img') rest.push(e.getAttribute('src'));
        }
    };
    if (document.body) texts.push(document.body.innerText || '');
    walk(document);
    return { doc: performance.timeOrigin, text: texts.join('\\n'), rest: JSON.stringify(rest) };
}
"""

_FOCUSED_JS = """
(field) => {
    let at = field.ownerDocument.activeElement;
    while (at && at.shadowRoot && at.shadowRoot.activeElement) at = at.shadowRoot.activeElement;
    return !!at && (at === field || field.contains(at));
}
"""

# Is ``el`` the button that belongs to ``field``? A button, no menu opener, no switch, no reset; and the smallest block
# that holds both is a part of the page, not the page: it holds no navigation, main part or footer, and the button
# stands in no dialog or other part that the field is not in (a cookie banner, an advert). Outside a shared form the
# block holds no section, list or table either: then it is more than the field and its button.
_BESIDE_JS = """
(field, el) => {
    const up = (n) => n.assignedSlot || n.parentElement
        || (n.parentNode instanceof ShadowRoot ? n.parentNode.host : null);
    const type = (el.getAttribute('type') || '').toLowerCase();
    const role = (el.getAttribute('role') || '').trim().toLowerCase();
    const button = el.localName === 'button' ? type !== 'reset'
        : el.localName === 'input' ? ['submit', 'button', 'image'].includes(type)
        : role === 'button';
    if (!button || el === field || !field.isConnected || !el.isConnected) return false;
    const opens = el.getAttribute('aria-haspopup');
    if ((opens && opens !== 'false') || el.hasAttribute('aria-expanded') || el.hasAttribute('aria-pressed')) return false;
    const around = [];
    for (let n = up(field); n; n = up(n)) around.push(n);
    const PARTS = 'dialog, aside, nav, footer, header, main, [aria-modal=true], ' + ['dialog', 'alertdialog',
        'complementary', 'navigation', 'contentinfo', 'banner', 'main', 'region'].map((r) => `[role=${r}]`).join(', ');
    let block = up(el);
    for (; block && !around.includes(block); block = up(block)) if (block.matches(PARTS)) return false;
    const form = field.form && field.form === el.form;
    if (!block || (block.matches('body, html, main, [role=main]') && !form)) return false;
    if (block.querySelector('nav, main, footer, [role=navigation], [role=main], [role=contentinfo]')) return false;
    return !!form || !block.querySelector('section, article, ul, ol, table');
}
"""

_SHOWN_JS = "(el) => el.isConnected && el.checkVisibility()"

_SEEN_JS = """
    const seen = (e) => e.isConnected && e.checkVisibility({ opacityProperty: true, visibilityProperty: true })
        && [...e.getClientRects()].some((r) => r.width > 4 && r.height > 4);
"""

# The page before our typing: every element it shows, and the groups of neighbours in which some (``others``) show a text
# without ``value``.
_MARK_JS = (
    "(value) => {"
    + _SEEN_JS
    + """
    const shown = new Set(), groups = [];
    const walk = (root) => {
        for (const e of root.querySelectorAll('*')) {
            if (seen(e)) shown.add(e);
            if (e.shadowRoot) walk(e.shadowRoot);
        }
    };
    walk(document);
    const holds = (e) => e.textContent.replace(/\\s+/g, ' ').toLowerCase().includes(value);
    for (const e of value ? shown : []) {
        const kids = [...e.children].filter((k) => shown.has(k));
        const others = kids.filter((k) => k.textContent.trim() && !holds(k));
        if (kids.length > 1 && others.length) groups.push([e, others]);
    }
    return { shown, groups, value, lists: new Set() };
}"""
)

# Is ``e`` a list of suggestions, or another thing that opened over the page with the typing?
_OPENED_JS = """
    const control = field.localName === 'label' ? field.control || field : field;
    const named = ['aria-controls', 'aria-owns'].flatMap((a) => (control.getAttribute(a) || '').split(/\\s+/));
    const opened = (e) => e.matches('[role=listbox], [role=menu], [role=option], [role=tooltip], [role=dialog]')
        || (e.id && named.includes(e.id))
        || (!mark.shown.has(e) && ['absolute', 'fixed'].includes(getComputedStyle(e).position));
"""

# Did the typing itself bring the answer: a group that showed others before now shows only what holds the typed text?
# Blank rows that fill a table up do not count.
_REACTS_JS = (
    "(mark, field) => {"
    + _SEEN_JS
    + _OPENED_JS
    + """
    // a box over the page that holds the field too: what changes in it are suggestions
    const over = (n) => ['absolute', 'fixed'].includes(getComputedStyle(n).position)
        && n.getBoundingClientRect().width < innerWidth && n.contains(field);
    const inList = (e) => { for (let n = e; n; n = n.parentElement) if (opened(n) || over(n)) return true; return false; };
    const says = (e) => (e.innerText || '').replace(/\\s+/g, ' ').toLowerCase().includes(mark.value);
    return mark.groups.some(([g, others]) => {
        const all = seen(g) ? [...g.children].filter((k) => seen(k) && !opened(k)) : [];
        const row = all.find(says)?.localName;
        const kids = all.filter((k) => k.localName !== row || k.innerText.trim()
            || k.querySelector('input, select, textarea, button'));
        return !g.contains(field) && kids.length > 0 && kids.every(says) && !others.every(opened)
            && (g.closest('table') || !inList(g));
    });
}"""
)

# The text the page shows without its suggestion lists. ``keep``: the lists open now are the ones to leave out from here on.
_CONTENT_JS = (
    "(mark, [field, keep]) => {"
    + _SEEN_JS
    + _OPENED_JS
    + """
    if (keep) mark.lists = new Set();
    const texts = [];
    const walk = (e) => {
        if (keep && opened(e)) mark.lists.add(e);
        if (mark.lists.has(e) || !e.checkVisibility()) return;
        for (const n of [...(e.shadowRoot ? e.shadowRoot.childNodes : []), ...e.childNodes]) {
            if (n.nodeType === 3 && n.data.trim()) texts.push(n.data.trim());
            else if (n.nodeType === 1) walk(n);
        }
    };
    if (document.body) walk(document.body);
    return texts.join('\\n');
}"""
)

# What a button says of itself, as words: "submit_search" and "fa-searchBtn" too.
_SAYS_JS = """
    const says = (b) => [b, ...b.querySelectorAll('*')].flatMap((e) => ['aria-label', 'title', 'alt', 'id', 'name',
        'class', 'data-testid', 'data-test', 'href', 'xlink:href'].map((a) => e.getAttribute(a) || ''))
        .concat(b.localName === 'input' ? b.value : b.textContent)
        .join(' ').replace(/([a-z])([A-Z])/g, '$1 $2').replace(/[_\\-./#:]+/g, ' ').toLowerCase();
    // What the user reads on it, or hears.
    const label = (b) => (b.getAttribute('aria-label') || (b.localName === 'input' ? b.value : b.innerText) || '')
        .replace(/\\s+/g, ' ').trim().toLowerCase();
"""

# The one button that sends what ``field`` holds, or null when that is not plain. In a form: its submit button that is
# seen; of several the one the browser itself presses on Enter, the first. Without a form: the one button beside the field.
# Which button WE press is a short list of whole labels: a search, "Send", "Submit", and "Log in" for a password. Never one
# that saves or publishes (owner, 28 Dec 2026). Its id and class count only when it shows no word: "Save" of class
# "btn-submit" saves. In a form with more fields Enter may mean the field alone (a tag): only a search or a login there, and
# the plan must type nothing more. A button that says it does something else to the field (empties it, listens, shows the
# password) is never it. In a field with a list to choose from Enter takes the choice, in a text box it is a new line: only
# a search has a button there.
# ``theirs``: which button the PLAN may mean by its next click. We press nothing then, so any that sends will do.
# shortcut: the labels are English; a page in another language that does not mark its search keeps the Enter, upgrade on a
# real case.
_ITS_BUTTON_JS = (
    "(given, [typesNext, theirs]) => {"
    + _SEEN_JS
    + _SAYS_JS
    + "const beside = "
    + _BESIDE_JS.strip()
    + """;
    const field = given.localName === 'label' ? given.control || given : given;
    const worded = (b) => /\\p{L}{2}/u.test(label(b));
    const saves = (b) => /\\b(save|publish|post)\\b/.test(worded(b) ? label(b) : says(b));
    const ICON = /(?<!re)search|\\bfind\\b|\\u{1F50D}|\\u{1F50E}/u;
    const finds = (b) => worded(b) ? /^(search\\b.*|find( \\S+)?|go)\\W*$/.test(label(b)) : ICON.test(says(b));
    const logsIn = (b) => field.type === 'password' && /^(log|sign) ?in\\W*$/.test(label(b));
    const sendsIt = (b) => !saves(b)
        && (worded(b) ? /^(submit|send)( message)?\\W*$/.test(label(b)) : /submit|send/.test(says(b)));
    const ours = (b) => !saves(b) && (finds(b) || logsIn(b));
    const maySend = (b) => /search|submit|find|send|\\blog ?in|\\bsign ?in|\\bgo\\b|\\u{1F50D}|\\u{1F50E}/u.test(says(b));
    const OTHER = /\\b(clear|reset|close|cancel|dismiss|remove|delete|voice|mic|speech|speak|camera|photo|image|lens|scan|qr|show|hide|eye|toggle|upload|attach)|[\\u00d7\\u2715\\u2716]/;
    const FILTER = /\\b(filter|advanced|setting|option|menu|history)/;
    const all = [...field.getRootNode().querySelectorAll('button, input, [role=button]')];
    const chooses = field.matches('[role=combobox], [aria-autocomplete=list], [aria-autocomplete=both], [aria-haspopup], textarea');
    const about = ['type', 'id', 'name', 'placeholder', 'aria-label'].map((a) => field.getAttribute(a)).join(' ');
    const free = all.filter((b) => seen(b) && !OTHER.test(says(b)) && (!chooses || ICON.test(about.toLowerCase()) || finds(b)));
    if (field.form) {
        const TEXT = 'textarea, select, input:not([type=hidden], [type=submit], [type=button], [type=image], [type=reset])';
        const more = [...field.form.elements].some((f) => f !== field && f.matches(TEXT) && seen(f));
        const sends = (b) => b.form === field.form && ['submit', 'image'].includes(b.type);
        // marked as a search: the button may be in any language
        const searches = field.type === 'search' || field.matches('[role=searchbox]') || !!field.closest('[role=search], search');
        const fit = free.filter((b) => sends(b) && (theirs ? !more || (!typesNext && maySend(b))
            : more ? !typesNext && ours(b) : ours(b) || sendsIt(b) || (searches && !saves(b))));
        const near = fit.length > 1 ? fit.filter((b) => beside(field, b)) : [];
        if (near.length === 1) return near[0];
        if (fit.length === 1) return fit[0];
        if (fit.length) return fit[0] === all.find(sends) ? fit[0] : null;
        if (more && (typesNext || !theirs)) return null;
    }
    const own = free.filter((b) => beside(field, b) && !FILTER.test(says(b)) && (theirs ? maySend(b) : ours(b) || sendsIt(b)));
    return own.length === 1 ? own[0] : null;
}"""
)
_WORDS_JS = "(b) => {" + _SAYS_JS + "return says(b); }"
# Does something lie over the button (a calendar that Enter closes)? One below the window's edge is free.
_COVERED_JS = """
(b) => {
    const r = b.getBoundingClientRect();
    const hit = b.getRootNode().elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
    return !!hit && !b.contains(hit) && !hit.contains(b);
}
"""
_HOLDS_JS = (
    "(e) => { const f = e.localName === 'label' ? e.control || e : e; return f.value ?? null; }"
)

# A step's words for a button, up to where they say its place: "login button in the header" is "login button".
_PLACE_RE = re.compile(
    r"\b(?:in|on|at|of|for|with|that|which|to|from|under|below|above|beside|next|near|inside|after)\b|[,(]"
)
_NO_NAME = {"the", "a", "an", "button", "submit", "icon", "main", "form"}


# What stands before a country's two letters when the name of the site comes before that: "example.co.uk".
# shortcut: a short list, not the public suffix list ("a.github.io" and "b.github.io" are one site), upgrade on a real case.
_BEFORE_COUNTRY = frozenset("ac co com edu gob gov go mil ne net or org".split())


def _site(url: str) -> str:
    """``shop.example.com`` and ``api.example.com`` are one site; an address in numbers is one by itself."""
    host = urlsplit(url).hostname or ""
    parts = host.split(".")
    if ":" in host or parts[-1].isdigit():
        return host
    country = len(parts[-1]) == 2 and not _BEFORE_COUNTRY.isdisjoint(parts[-2:-1])
    return ".".join(parts[-3 if country else -2 :])


def _names_the_button(description: str, says: str) -> bool:
    """Does the plan's next click mean the button that says ``says``? Only when its words name a button, and no other."""

    def words(text: str) -> set[str]:
        return set(re.findall(r"\w+", re.sub(r"\b(log|sign) (in|up)\b", r"\1\2", text.lower())))

    head = words(_PLACE_RE.split(re.sub(r"\b(log|sign) in\b", r"\1in", description.lower()))[0])
    return bool(head & {"button", "submit", "icon"}) and head - _NO_NAME <= words(says)


# Was the next element's address without a match on the page kept before the act, while it finds one now?
_ABSENT_JS = (
    "([html, addr]) => {"
    + _ENGINE_JS
    + """
  try {
    const run = makeRun(addr);
    return run(document).length > 0
        && run(new DOMParser().parseFromString(html, 'text/html')).length === 0;
  } catch (e) { return false; }
}"""
)

# Does the next element's address read the same now as on the page kept before the act? null: not an address for this.
_SAME_JS = (
    "([html, addr]) => {"
    + _ENGINE_JS
    + """
  try {
    const run = makeRun(addr);
    const says = (root) => run(root).map((e) => (e.textContent || '').trim()).join('\\n');
    const now = says(document);
    return !!now && now === says(new DOMParser().parseFromString(html, 'text/html'));
  } catch (e) { return null; }
}"""
)

# (what the finder needs of the element with this number: its data, its centre and its frame) or None
Control = Callable[[int], Awaitable[tuple[dict, tuple[int, int], str | None] | None]]


def _is_enter(name: str, params: dict) -> bool:
    return name == "send_keys" and str(params.get("keys") or "").strip().lower() in (
        "enter",
        "return",
    )


def _words(text: str) -> str:
    return " ".join(text.split())


def _moved(now: dict, then: dict) -> bool:
    """Is the page, with the field's frame, another one? The other frames aside."""
    return {**now, "elsewhere": None} != {**then, "elsewhere": None}


def _lines(text: str) -> set[str]:
    return {line for line in map(_words, text.split("\n")) if line}


@dataclass
class _Act:
    """Something the agent did by itself. ``step``: what the test needs for it; None: it is no step of a test."""

    name: str
    page: dict  # as ``_look`` saw it right before
    html: dict  # frame -> its document then: the page's own and that of the field's frame
    step: dict | None = None
    target: Any = None


@dataclass
class _Watch:
    """One typed field, from our typing to the next element that is found."""

    id: str
    page: Any
    iframe: str | None
    field: Any
    asked: bool  # the plan has an Enter here
    typing_showed: bool  # the typing itself changed what is shown
    locator: str = ""
    dropped: str = ""  # nobody presses the plan's Enter (``send``): "shown" the typing did it, "plan" the plan clicks next
    button: Any = None  # the one the plan clicks next, as ``send`` saw it
    # (step, page, its content) of our own click that showed nothing yet
    sent: tuple[dict, dict, str] | None = None
    ends: float = 0.0  # when the time of ``send`` is over
    # the step of our click from the moment it goes out until we know that it did nothing: an end in between lets it stand
    clicking: dict | None = None
    enter: dict | None = None  # the page before the plan's Enter
    enter_at: float = 0.0
    idle: bool | None = None  # did that Enter change nothing on the page? None: not known
    quiet: bool = True  # nor in any other frame, as far as they can be read
    left: dict | None = None  # the page right after the agent's latest own act
    act: _Act | None = None  # the agent's own, the last one
    unclear: str = ""  # why nothing is added
    now: dict | None = None  # the page when the next element was looked for


class OwnSteps:
    """``specs``: the elements of the plan in order. ``hide`` returns another text for one that shows a secret."""

    def __init__(self, specs: dict[str, dict], hide: Callable[[str], str]):
        self._specs, self._hide = specs, hide
        self._watch: _Watch | None = None
        self._before_typing: dict | None = None
        self._mark: Any = None  # the page before our typing, kept in the page itself (``_MARK_JS``)
        self._answers: dict[str, dict] = {}
        self._late = ""  # the typed element whose click showed its work late: no Enter until the next element

    # ---- what the page shows ----

    async def _look(self, page, iframe: str | None) -> dict | None:
        """The page and, for a field in a frame, that frame; ``elsewhere``: its other frames. None when it cannot be read."""

        async def read():
            frames = await self._frames(page, iframe)
            seen = [await frame.evaluate(_LOOK_JS) for frame in frames]
            return frames, {
                "url": page.url,
                "tabs": len(page.context.pages),
                "doc": [s["doc"] for s in seen],
                "text": "\n".join(s["text"] for s in seen),
                "rest": hash(tuple(s["rest"] for s in seen)),  # values: compared, never kept
            }

        try:
            frames, seen = await asyncio.wait_for(read(), _READ_S)
            others = [self._state(frame) for frame in page.frames if frame not in frames]
            return {**seen, "elsewhere": await asyncio.gather(*others)}
        except Exception as e:  # noqa: BLE001 — the page is moving, or closed
            logger.debug(f"   own step: the page could not be read ({type(e).__name__})")
            return None

    @staticmethod
    async def _frame(page, iframe: str | None):
        if not iframe:
            return page.main_frame
        handle = await frame_element(page, iframe).element_handle(timeout=1000)
        return await handle.content_frame()

    async def _frames(self, page, iframe: str | None) -> list:
        """The page's own document and the frame of the field."""
        return [page.main_frame] + ([await self._frame(page, iframe)] if iframe else [])

    @staticmethod
    async def _state(frame) -> tuple:
        """Any other frame: a form can answer there, and an advert moves there by itself."""
        try:
            seen = await asyncio.wait_for(frame.evaluate(_LOOK_JS), _FRAME_S)
            return frame.url, seen["doc"], hash((seen["text"], seen["rest"]))
        except Exception:  # noqa: BLE001 — not read: never the same as before
            return (object(),)

    # ---- our own typing ----

    def _enter_asked(self, element_id: str) -> bool | None:
        """True: the plan presses Enter after this element, and nothing else. False: it names nothing. None: other steps."""
        then = self._specs.get(element_id, {}).get("then") or []
        return True if then == [ENTER] else None if then else False

    async def about_to_type(self, element_id: str, page, iframe: str | None) -> None:
        self._before_typing = (
            await self._look(page, iframe) if self._enter_asked(element_id) else None
        )
        self._mark = None
        if self._before_typing and self._unasked(element_id):
            value = _words(str(self._specs[element_id].get("value") or "")).lower()
            try:  # a stored secret is never looked for in the page
                self._mark = await asyncio.wait_for(
                    self._marked(page, iframe, "" if "{{" in value else value), _READ_S
                )
            except Exception as e:  # noqa: BLE001 — as if the request had asked for the Enter
                logger.debug(f"   own step: the page could not be marked ({type(e).__name__})")

    def _unasked(self, element_id: str) -> bool:
        """The plan has one Enter here and the request never asked for it."""
        spec = self._specs.get(element_id, {})
        return spec.get("enter_unasked") is True and self._enter_asked(element_id) is True

    async def _marked(self, page, iframe: str | None, value: str):
        return await (await self._frame(page, iframe)).evaluate_handle(_MARK_JS, value)

    async def typed(self, element_id: str, page, locator: str, iframe: str | None) -> None:
        """We typed into ``element_id``: what the agent does from here to the next element is looked at."""
        self._watch, self._late = None, ""
        asked = self._enter_asked(element_id)
        if asked is None:
            return
        showed = False
        if asked:
            now, before = await self._look(page, iframe), self._before_typing
            showed = not now or not before or now["text"] != before["text"]
        try:
            field = await self._all_at(page, locator, iframe).element_handle(timeout=1000)
        except Exception:  # noqa: BLE001 — the field went away with its own typing or is one of several by now
            return
        self._watch = _Watch(element_id, page, iframe, field, asked, showed, locator)

    async def send(self, element_id: str) -> str:
        """Right after ``typed``: do what the test will do in place of an Enter nobody asked for. "clicked": the field's
        button; "shown": nothing, the page answered the typing; "plan": nothing, the plan clicks the button next;
        "": the agent has to press Enter. Never raises."""
        watch = self._watch
        if (
            watch is None
            or watch.id != element_id
            or self._mark is None
            or not self._unasked(element_id)
        ):
            return ""
        done, why = "", "there is no plain button for it"
        watch.ends = time.monotonic() + _SEND_S
        try:
            done, why = await asyncio.wait_for(self._send(watch), _SEND_S)
        except Exception as e:  # noqa: BLE001 — the page moved on, or closed
            why = f"the page could not be read ({type(e).__name__})"
            if watch.clicking:
                self._clicked(watch, watch.clicking)
                done = "clicked"
        if watch.unclear == "a dialog opened" and not done:
            watch.unclear = ""  # no act of the agent's opened it: the Enter is still to be tried
        logger.info(
            f"   ↵ {element_id}: the request asks for no Enter: {done or 'it stays'}{why and ', ' + why} "
            f"(signal: enter-{'dropped' if done else 'stays'})"
        )
        return done

    async def _send(self, watch: _Watch) -> tuple[str, str]:
        if await self._plan_clicks(watch, await self._its_button(watch, theirs=True)):
            return "plan", ""
        text = await self._content(watch)
        end = time.monotonic() + _REACT_S
        while time.monotonic() < end:
            await asyncio.sleep(0.15)
            if await self._mark.evaluate(_REACTS_JS, watch.field):
                await asyncio.sleep(0.3)
                if await self._mark.evaluate(_REACTS_JS, watch.field):
                    watch.asked, watch.dropped = False, "shown"
                    self._answers[watch.id] = {"own_step": {"action": "none", "instead_of": ENTER}}
                    return "shown", ""
        await self._field(watch)  # a page may draw it anew, or show the button only now
        if await self._plan_clicks(watch, await self._its_button(watch, theirs=True)):
            return "plan", ""
        button = await self._its_button(watch)
        if button is None:
            return "", "no plain button belongs to the field"
        return await self._click(watch, button, text)

    async def _field(self, watch: _Watch):
        """The field we typed into. Drawn anew it is the one at its address; raises when several are there by now."""
        if not await watch.field.evaluate("(e) => e.isConnected"):
            there = self._all_at(watch.page, watch.locator, watch.iframe)
            watch.field = await there.element_handle(timeout=1000)
        return watch.field

    async def _its_button(self, watch: _Watch, theirs: bool = False):
        after = self._specs.get(self._following(watch) or "", {}).get("action")
        types_next = after in ("input", "type", "select", "check", "uncheck", "upload")
        return (
            await watch.field.evaluate_handle(_ITS_BUTTON_JS, [types_next, theirs])
        ).as_element()

    async def _plan_clicks(self, watch: _Watch, button) -> bool:
        """Is the plan's next step the click on this very button, by its words? ``found`` proves it."""
        after = self._specs.get(self._following(watch) or "", {})
        if button is None or after.get("action") not in ("click", "submit"):
            return False
        if not _names_the_button(after.get("description") or "", await button.evaluate(_WORDS_JS)):
            return False
        if await button.evaluate(_COVERED_JS):
            return False
        watch.asked, watch.dropped, watch.button = False, "plan", button
        return True

    async def _content(self, watch: _Watch, keep: bool = True) -> str:
        return await self._mark.evaluate(_CONTENT_JS, [watch.field, keep])

    async def _click(self, watch: _Watch, button, first_text: str) -> tuple[str, str]:
        """Click the button as the test does. It is a step only when `_clicked_once` lets the click stand, or
        ``send`` when it is cut short."""
        page, iframe = watch.page, watch.iframe
        data, box = await button.evaluate(ELEMENT_DATA_JS), await button.bounding_box()
        centre = (int(box["x"] + box["width"] / 2), int(box["y"] + box["height"] / 2))
        _, step = await asyncio.wait_for(self._address(watch, button, data, centre), _FIND_S)
        if step is None:
            return "", "its button has no address of its own"
        text, held = await self._content(watch), await watch.field.evaluate(_HOLDS_JS)
        restless = text != first_text  # it changes by itself: only another page proves the click
        before = await self._look(page, iframe)
        if before is None:
            return "", "the page could not be read"
        posts: list[str] = []
        # the page's own site, or the frame's; a counter of somebody else's is no proof
        sites = {_site(page.url), _site((await self._frame(page, iframe)).url)}
        if watch.unclear == "a dialog opened":
            watch.unclear = ""  # it answered the typing, not the click

        def heard(request) -> None:
            if request.method not in ("GET", "HEAD", "OPTIONS") and request.resource_type != "ping":
                if _site(request.url) in sites:
                    posts.append(request.method)

        page.on("request", heard)
        try:
            return await self._clicked_once(
                watch, step, button, before, posts, text, held, restless
            )
        finally:
            page.remove_listener("request", heard)

    async def _clicked_once(
        self, watch: _Watch, step: dict, button, before, posts, text, held, restless
    ) -> tuple[str, str]:
        """The click and the wait for what it did. Something was sent, a dialog answered it or the page cannot be
        read at the end (frozen or gone): it stands without any other proof, as an Enter behind it would send the same
        thing twice."""
        page, iframe = watch.page, watch.iframe
        # Playwright gives up before our own time ends, as only its error tells whether the click went out
        left = (watch.ends - time.monotonic()) * 1000 - 500
        if left < 1:
            return "", "our time ended before the click"
        watch.clicking = step
        try:
            # the very button that was looked at, never another one its address leads to by now
            # no_wait_after: a slow server must not make a click that landed look like one that did not
            await _click_once(button, timeout=min(_CLICK_MS, left), no_wait_after=True)
        except Exception as e:  # noqa: BLE001 — nothing was clicked as it is covered or disabled or gone
            watch.clicking = None
            await (await self._field(watch)).focus()  # it may be drawn anew
            return "", f"its button could not be clicked ({type(e).__name__})"
        end = time.monotonic() + _SENT_S
        while True:
            now = await self._look(page, iframe)
            if now and self._went(now, before):
                break
            try:
                if now and not restless:
                    shown = await asyncio.wait_for(self._content(watch, keep=False), _READ_S)
                    if shown != text:
                        break
            except Exception:  # noqa: BLE001 — the document is going away: the next look tells
                pass
            if watch.unclear == "a dialog opened" or (
                (posts or now is None) and time.monotonic() > end
            ):
                break
            if time.monotonic() > end:
                watch.clicking = None
                if now and not restless:
                    watch.sent = (step, now, text)
                field = await self._field(watch)
                if held and not await field.evaluate(_HOLDS_JS):  # it only emptied the field
                    await field.fill(held, timeout=1000)
                    watch.sent = None
                await (
                    await self._field(watch)
                ).focus()  # the click took it, and the Enter goes where it is
                return "", "a click on its button changed nothing on the page"
            await asyncio.sleep(0.1)
        self._clicked(watch, step)
        return "clicked", ""

    @staticmethod
    def _went(now: dict, then: dict) -> bool:
        """Another address, document or number of tabs."""
        return any(now[key] != then[key] for key in ("url", "doc", "tabs"))

    def _clicked(self, watch: _Watch, step: dict) -> None:
        self._answers[watch.id] = {"own_step": {**step, "instead_of": ENTER}}
        self._watch = None
        logger.info(
            f"   ➕ After {watch.id} the button beside it was clicked, no Enter: {step['best_locator']} "
            f"(signal: own-step-added)"
        )

    async def _came_late(self, watch: _Watch, now: dict | None) -> bool:
        """Our own click on the button showed its work only now, before anybody pressed Enter: the plan's goes."""
        if not (watch.sent and now) or watch.enter or watch.act:
            return False
        step, then, text = watch.sent
        try:  # suggestions that open again with the focus are no answer, as right after the click
            if not self._went(now, then) and text == await asyncio.wait_for(
                self._content(watch, keep=False), _READ_S
            ):
                return False
        except Exception:  # noqa: BLE001 — the document is going away and the next look tells
            return False
        self._confirm_late(watch, step)
        return True

    def _confirm_late(self, watch: _Watch, step: dict) -> None:
        self._specs[watch.id]["then"] = []
        self._clicked(watch, step)
        self._late = watch.id

    def dialog(self) -> None:
        """A page opened a dialog of the browser: the test would need its answer too."""
        watch = self._watch
        if watch and watch.sent and not (watch.enter or watch.act):
            self._confirm_late(watch, watch.sent[0])  # our own click's, as in time
        elif watch:
            self._unclear("a dialog opened")
            watch.idle = False

    # ---- the agent's own actions ----

    def _unclear(self, why: str) -> None:
        watch = self._watch
        if watch and not watch.unclear:
            watch.unclear, watch.act, watch.sent = why, None, None
            logger.info(
                f"   own step after {watch.id}: {why}, nothing is added (signal: own-step-unclear)"
            )

    @staticmethod
    def _judge_enter(watch: _Watch, now: dict | None) -> None:
        """Each time the page is read, as a late answer counts. After an act of the agent's own a page that is neither
        as that act left it nor as it was says nothing about the Enter any more."""
        if not watch.enter:
            return
        if not now:
            watch.idle = None
            return
        watch.quiet &= now["elsewhere"] == (watch.left or watch.enter)["elsewhere"]
        if watch.act or watch.unclear:
            if watch.idle and all(_moved(now, p) for p in (watch.enter, watch.left) if p):
                watch.idle = None
        else:
            early = time.monotonic() - watch.enter_at < _SETTLE_S
            watch.idle = False if _moved(now, watch.enter) else None if early else True

    async def before(self, name: str, params: dict, control: Control) -> str:
        """The agent is about to do ``name`` by itself. The id of the typed element when that is an Enter which our own
        click has done already, as the page showed only later: it must not be pressed. Else "". Never raises."""
        watch = self._watch
        if watch is None or name in _LOOKS:
            return self._late if _is_enter(name, params) else ""
        if watch.unclear:
            if watch.idle:
                self._judge_enter(watch, await self._look(watch.page, watch.iframe))
            return ""
        try:
            await self._before(watch, name, params, control)
        except Exception as e:  # noqa: BLE001 — what cannot be read is not added
            self._unclear(f"its action could not be read ({type(e).__name__})")
            return ""
        return self._late if _is_enter(name, params) else ""

    async def after(self, name: str) -> None:
        """The agent's action is done: what changes from here on is not its doing. Never raises."""
        watch = self._watch
        if watch and watch.idle and (watch.act or watch.unclear) and name not in _LOOKS:
            watch.left = await self._look(watch.page, watch.iframe)

    async def _before(self, watch: _Watch, name: str, params: dict, control: Control) -> None:
        if watch.enter and (rest := watch.enter_at + _SETTLE_S - time.monotonic()) > 0:
            await asyncio.sleep(rest + 0.05)  # a timer may wake a little early
        now = await self._look(watch.page, watch.iframe)
        if await self._came_late(watch, now):
            return None
        self._judge_enter(watch, now)
        if now is None:
            return self._unclear("the page could not be read")
        if watch.enter and not watch.idle:
            return self._unclear("Enter changed the page, or may have")
        if watch.act:
            if _moved(now, watch.act.page):
                return self._unclear("the agent did more than one thing")
            watch.act = None  # that one did nothing

        if _is_enter(name, params):
            if not await watch.field.evaluate(_FOCUSED_JS):
                return self._unclear("Enter went to another element")
            if watch.asked:
                if watch.enter is None:
                    watch.enter, watch.enter_at = now, time.monotonic()
                    old = self._before_typing
                    watch.typing_showed |= not old or now["text"] != old["text"]
                return None
            watch.act = _Act(ENTER, now, await self._html(watch), {"action": ENTER})
            return None
        watch.act = act = _Act(name, now, await self._html(watch))
        if name == "click" and type(params.get("index")) is int:
            act.target, act.step = await asyncio.wait_for(
                self._button(watch, await control(params["index"])), _FIND_S
            )

    async def _html(self, watch: _Watch) -> dict:
        return {f: await f.content() for f in await self._frames(watch.page, watch.iframe)}

    async def _button(self, watch: _Watch, given) -> tuple[Any, dict | None]:
        """The clicked element and its address; (None, None) when it is not the field's button."""
        if given is None or given[2] != watch.iframe:
            return None, None
        data, centre, iframe = given
        target = await pointed_target(watch.page, iframe, data, True, None)
        if target is None or not await watch.field.evaluate(_BESIDE_JS, target):
            return None, None
        return await self._address(watch, target, data, centre)

    async def _address(self, watch: _Watch, target, data: dict, centre) -> tuple[Any, dict | None]:
        """``target`` and the step that clicks it, its address by our own finder; (None, None) when the address does not
        lead to it, or shows a secret."""
        from browser_service.agent.actions import find_unique_locator_action

        (x, y), iframe = centre, watch.iframe
        # The finder logs what the button is and shows. The number's own data too: the page may have moved since.
        said = [*await target.evaluate(ELEMENT_SAYS_JS), *map(str, filter(None, data.values()))]
        if any(self._hide(text) != text for text in said):
            return None, None
        words = "the button beside the typed field"
        result = await find_unique_locator_action(
            x=x,
            y=y,
            element_id=f"{watch.id}_own_step",
            element_description=words,
            expected_text=_words(data.get("textContent") or "") or None,
            element_data=data,
            page=watch.page,
            iframe_context=iframe,
            action="click",
            pointed_by_index=True,
            step_description=words,
        )
        locator = result.get("best_locator") if result.get("found") else None
        if not locator or self._hide(locator) != locator:
            return None, None
        if await proven(watch.page, iframe, locator, target, False) != (True, "same"):
            return None, None
        return target, {
            "action": "click",
            "best_locator": locator,
            "element_type": result.get("element_type"),
            "stability": result.get("stability") or "stable",
            "element_info": {"tagName": data.get("tagName") or ""},
        }

    # ---- the next element ----

    async def looked_for(self, element_id: str) -> None:
        """The agent looks for ``element_id``: what came before it has had its time."""
        watch = self._watch
        if watch is None or element_id == watch.id:
            return
        watch.now = await self._look(watch.page, watch.iframe)
        if not await self._came_late(watch, watch.now):
            self._judge_enter(watch, watch.now)

    async def found(self, element_id: str, page, locator: str, iframe: str | None) -> None:
        """``element_id`` is found for the first time, its own action is not done yet. Never raises."""
        watch, self._late = self._watch, ""
        if watch is None or element_id == watch.id:
            return
        self._watch = None
        try:
            await self._settle(watch, element_id, page, locator, iframe)
        except Exception as e:  # noqa: BLE001
            logger.info(f"   own step after {watch.id} not judged ({type(e).__name__})")

    async def _settle(self, watch, element_id, page, locator, iframe) -> None:
        why = ""
        if watch.enter and watch.idle is not False:
            self._judge_enter(watch, await self._look(watch.page, watch.iframe))
        if watch.dropped == "plan" and element_id == self._following(watch):
            theirs = await self._at(page, locator, iframe).element_handle(timeout=500)
            if await watch.button.evaluate("(a, b) => a === b", theirs):
                self._answers[watch.id] = {"own_step": {"action": "none", "instead_of": ENTER}}
        if act := watch.act:
            why = await self._no_step(watch, act)
            reads = self._specs.get(element_id, {}).get("action") in READ_ACTIONS
            if not why and element_id != self._following(watch):
                # the plan's own step for this act may be the one that was not found
                why = "" if watch.asked and self._then_reads(watch) else "a step between was missed"
            elif not why and not reads and await self._same(watch, act, page, locator, iframe):
                why = "the plan has this click itself"
            why = why or await self._nothing_new(watch, act, page, locator, iframe, reads)
        self._answer(watch, why, element_id)

    def _following(self, watch: _Watch) -> str | None:
        """The plan's element right after the typed one."""
        order = list(self._specs)
        return next(iter(order[order.index(watch.id) + 1 :]), None)

    def _then_reads(self, watch: _Watch) -> bool:
        return self._specs.get(self._following(watch) or "", {}).get("action") in READ_ACTIONS

    async def _no_step(self, watch: _Watch, act: _Act) -> str:
        """Why the act is no step of the test: it is none by its kind, the page did not change by it, or it only
        closed something. "" when it did its work."""
        if act.step is None:
            return "it is not Enter in the field, nor the button beside it"
        if watch.asked and watch.enter is None:
            return "the plan's Enter was never tried"
        before, now = act.page, watch.now
        if now is None:
            return "the page could not be read"
        if now["tabs"] != before["tabs"]:
            return "a tab opened or closed"
        if (now["url"], now["doc"]) != (before["url"], before["doc"]):
            return ""
        if now["text"] == before["text"]:
            return _NOTHING
        if _lines(now["text"]) - _lines(before["text"]):
            return ""
        # Only less is shown: a search that hides rows keeps its button, a notice that closes takes it away.
        stays = act.target is None or await act.target.evaluate(_SHOWN_JS)
        return "" if stays else "it only closed something"

    @staticmethod
    def _all_at(page, locator: str, iframe: str | None):
        plain = convert_to_playwright_locator(strip_frame(locator, iframe))[0]
        return frame_root(page, iframe).locator(plain)

    def _at(self, page, locator: str, iframe: str | None):
        return self._all_at(page, locator, iframe).first

    async def _same(self, watch: _Watch, act: _Act, page, locator, iframe) -> bool:
        own = (act.step or {}).get("best_locator")
        if not own or own == locator:
            return own == locator
        try:
            mine = await self._at(page, own, watch.iframe).element_handle(timeout=500)
            theirs = await self._at(page, locator, iframe).element_handle(timeout=500)
            return await mine.evaluate("(a, b) => a === b", theirs)
        except Exception:  # noqa: BLE001 — the button is gone, or in another frame: another element
            return False

    async def _nothing_new(self, watch, act, page, locator, iframe, reads: bool) -> str:
        """Why the act did nothing for the next element, seen in the element's own frame; "" when it did."""
        frame = await self._frame(page, iframe)
        if frame not in act.html:
            return "the frame of the next element was not read before it"
        kept = [act.html[frame], strip_frame(locator, iframe)]

        async def shows_new():
            shown = _words(await self._at(page, locator, iframe).inner_text(timeout=1000))
            return bool(shown) and shown not in _words(act.page["text"])

        if not watch.asked or watch.typing_showed:
            came = await frame.evaluate(_ABSENT_JS, kept) or (reads and await shows_new())
            return "" if came else "the next element was there before it"
        same = await frame.evaluate(_SAME_JS, kept)
        if same is None and reads:
            same = not await shows_new()
        return "what the next step reads is as it was" if same else ""

    def _answer(self, watch: _Watch, why: str, next_id: str | None) -> None:
        answer: dict[str, Any] = {}
        act = watch.act
        if watch.dropped and act and act.step and act.step["action"] == ENTER:
            # the agent pressed it all the same: the plan's Enter stays when the page went on by it
            if why != _NOTHING:
                self._answers.pop(watch.id, None)
            return
        if act and act.step and not why:
            place = {"instead_of": ENTER} if watch.asked or watch.dropped else {"before": next_id}
            answer["own_step"] = {**act.step, **place}
            logger.info(
                f"   ➕ After {watch.id} the agent's own {act.name} did what the test needs: "
                f"{answer['own_step']} (signal: own-step-added)"
            )
        elif act:
            logger.info(
                f"   own step after {watch.id}, {act.name}: {why}, nothing is added "
                f"(signal: own-step-refused)"
            )
        if watch.asked and watch.idle and watch.quiet and not answer and not watch.typing_showed:
            answer["idle_enter"] = True
            logger.info(
                f"   Enter after {watch.id} changed nothing on the page (signal: enter-idle)"
            )
        if answer:
            self._answers[watch.id] = answer

    async def answers(self) -> dict[str, dict]:
        """{element id: ``own_step`` and / or ``idle_enter``}. At the end of the run: a next element that was looked for
        and never found leaves its judgement to here."""
        watch, self._watch = self._watch, None
        if watch and watch.now:
            why = ""
            try:
                if watch.act:
                    proven_alone = watch.asked and not watch.typing_showed
                    if proven_alone and self._then_reads(watch):
                        why = await self._no_step(watch, watch.act)
                    else:
                        why = "no next element proves it"
            except Exception as e:  # noqa: BLE001 — the browser may be gone
                why = f"not judged ({type(e).__name__})"
            self._answer(watch, why, None)
        return self._answers
