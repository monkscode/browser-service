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

The button's address comes from our own finder before the click, and ships only when it lands on the clicked element.

Limits: when the typed element is the plan's last one the run ends there and Enter is never pressed; a button in
another frame than its field, a button that opens a tab or a dialog, and a link are not added.

Referenced by: agent/registration.py, tasks/workflow.py (``answers``)
Depends on: locators/pointed_identity.py, locators/frame_locator.py, agent/actions.py (the finder)
"""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from browser_service.locators.action_fit import READ_ACTIONS
from browser_service.locators.click_target import ELEMENT_SAYS_JS
from browser_service.locators.frame_locator import frame_element, frame_root, strip_frame
from browser_service.locators.pointed_identity import pointed_target, proven
from browser_service.locators.read_change import _ENGINE_JS
from browser_service.locators.validation import convert_to_playwright_locator

logger = logging.getLogger(__name__)

ENTER = "press Enter"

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
        self._answers: dict[str, dict] = {}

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

    async def typed(self, element_id: str, page, locator: str, iframe: str | None) -> None:
        """We typed into ``element_id``: what the agent does from here to the next element is looked at."""
        self._watch = None
        asked = self._enter_asked(element_id)
        if asked is None:
            return
        showed = False
        if asked:
            now, before = await self._look(page, iframe), self._before_typing
            showed = not now or not before or now["text"] != before["text"]
        try:
            field = await self._at(page, locator, iframe).element_handle(timeout=1000)
        except Exception:  # noqa: BLE001 — the field went away with its own typing
            return
        self._watch = _Watch(element_id, page, iframe, field, asked, showed)

    def dialog(self) -> None:
        """A page opened a dialog of the browser: the test would need its answer too."""
        if self._watch:
            self._unclear("a dialog opened")
            self._watch.idle = False

    # ---- the agent's own actions ----

    def _unclear(self, why: str) -> None:
        watch = self._watch
        if watch and not watch.unclear:
            watch.unclear, watch.act = why, None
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

    async def before(self, name: str, params: dict, control: Control) -> None:
        """The agent is about to do ``name`` by itself. Never raises, never stops the action."""
        watch = self._watch
        if watch is None or name in _LOOKS:
            return
        if watch.unclear:
            if watch.idle:
                self._judge_enter(watch, await self._look(watch.page, watch.iframe))
            return
        try:
            await self._before(watch, name, params, control)
        except Exception as e:  # noqa: BLE001 — what cannot be read is not added
            self._unclear(f"its action could not be read ({type(e).__name__})")

    async def after(self, name: str) -> None:
        """The agent's action is done: what changes from here on is not its doing. Never raises."""
        watch = self._watch
        if watch and watch.idle and (watch.act or watch.unclear) and name not in _LOOKS:
            watch.left = await self._look(watch.page, watch.iframe)

    async def _before(self, watch: _Watch, name: str, params: dict, control: Control) -> None:
        if watch.enter and (rest := watch.enter_at + _SETTLE_S - time.monotonic()) > 0:
            await asyncio.sleep(rest + 0.05)  # a timer may wake a little early
        now = await self._look(watch.page, watch.iframe)
        self._judge_enter(watch, now)
        if now is None:
            return self._unclear("the page could not be read")
        if watch.enter and not watch.idle:
            return self._unclear("Enter changed the page, or may have")
        if watch.act:
            if _moved(now, watch.act.page):
                return self._unclear("the agent did more than one thing")
            watch.act = None  # that one did nothing

        keys = str(params.get("keys") or "").strip().lower()
        if name == "send_keys" and keys in ("enter", "return"):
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
        """The clicked element and its address by our own finder; (None, None) when it is not the field's button,
        when its address does not lead to it, or shows a secret."""
        from browser_service.agent.actions import find_unique_locator_action

        if given is None or given[2] != watch.iframe:
            return None, None
        data, (x, y), iframe = given
        target = await pointed_target(watch.page, iframe, data, True, None)
        if target is None or not await watch.field.evaluate(_BESIDE_JS, target):
            return None, None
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
        self._judge_enter(watch, watch.now)

    async def found(self, element_id: str, page, locator: str, iframe: str | None) -> None:
        """``element_id`` is found for the first time, its own action is not done yet. Never raises."""
        watch = self._watch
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
            return "it changed nothing"
        if _lines(now["text"]) - _lines(before["text"]):
            return ""
        # Only less is shown: a search that hides rows keeps its button, a notice that closes takes it away.
        stays = act.target is None or await act.target.evaluate(_SHOWN_JS)
        return "" if stays else "it only closed something"

    @staticmethod
    def _at(page, locator: str, iframe: str | None):
        plain = convert_to_playwright_locator(strip_frame(locator, iframe))[0]
        return frame_root(page, iframe).locator(plain).first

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
        if watch.act and watch.act.step and not why:
            place = {"instead_of": ENTER} if watch.asked else {"before": next_id}
            answer["own_step"] = {**watch.act.step, **place}
            logger.info(
                f"   ➕ After {watch.id} the agent's own {watch.act.name} did what the test needs: "
                f"{answer['own_step']} (signal: own-step-added)"
            )
        elif watch.act:
            logger.info(
                f"   own step after {watch.id}, {watch.act.name}: {why}, nothing is added "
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
