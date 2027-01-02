"""After a step that did not take, nothing later is pressed or typed until it is repaired.

"Date of birth 18 mars 2027", then Save: the field refused the text, Save went out with an empty date, and every later
step worked on a wrong record (1 Jan 2027, 8 runs). The owner's answer: repair the step and go on; stop only when that
fails. A later acting step is then found and HELD BACK, and the agent is sent back to the open one, up to three times,
with what helps: why it failed, what the field shows, what the page says about it. Done after all, everything goes on as
if nothing had failed. Else the other elements are only looked for, and the result names the step (``held_steps``).

The plan's order decides, no list of reasons: a step not found, refused or never called holds what follows. A step that
means to type nothing ("leave the e-mail empty") is no open step, and a message of the page opens none: what an app says
to a wrong value is often what the test is about.

The agent's own acts go the same way (``refuses``), by a list of what may happen, all else is refused: while a step is
open it may work on that step only: on its element, on what opened since our try (the options of a list, a calendar) and
on the icon beside a text field that opens one; never by a link, Enter or a form's submit button. Behind the stop it may
only look and open addresses.

Limits: an address that itself changes something; a button that came up by itself after our try, or in a panel the step
opened, or that is a bare icon in the text field's own block; before the second failed call for an element that is not
found the agent is free; two records in one request are held together; "accept the cookies if they show" holds what
follows when none show; an option of a self-made list that shares no word with the request's value, or as many as another
option, is no repair.

Referenced by: agent/registration.py, tasks/workflow.py (``answers``)
Depends on: agent/step_truth.py, agent/own_step.py, locators/step_target.py
"""

import contextlib
import logging
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from browser_service.agent.own_step import _FOCUSED_JS, _LOOKS
from browser_service.agent.step_truth import (
    FIELD_JS,
    TAKES,
    best_option,
    holds,
    named_option,
    offers,
    same_value,
    swapped,
    untold,
)
from browser_service.locators.action_fit import PERFORMED_ACTIONS
from browser_service.locators.step_target import BOX_ACTIONS, box_state
from browser_service.prompts.workflow import _strip_rf_select_prefix, file_name

logger = logging.getLogger(__name__)

TRIES = 3
_TYPES = ("input", "type")
_CLICKS = ("click", "submit")
_CHOOSES = ("input", "select_dropdown")
# The agent's actions that show another page and press nothing on this one.
_GOES = frozenset({"find_unique_locator", "navigate", "go_back", "switch", "close"})

# Every element the page shows before our try, open shadow roots included: what is not in it opened since. The try
# before (``last``) was on the same element: what that one opened counts as well (our second try, "click the list").
_SHOWN_JS = """(el, last) => {
    if (last?.step === el) return last;
    const shown = new Set(), walk = (root) => {
        for (const e of root.querySelectorAll('*')) {
            if (e.checkVisibility()) shown.add(e);
            if (e.shadowRoot) walk(e.shadowRoot);
        }
    };
    walk(el.ownerDocument);
    shown.step = el;
    return shown;
}"""

# What the agent's element is to the failed step: "own" (itself, its label, a part of it), "sends" (a form's submit
# button), "link" (to an address), "opened" (not shown before our try), "beside" (the calendar or arrow icon of a text
# field: no words of its own or says it opens something, and no other field, row or form in their block), else "other".
_KIND_JS = """(c, [step, box, shown]) => {
    const own = (f) => f && (c === f || f.contains(c) || c.control === f || f.control === c || c.closest('label')?.contains(f)
        || c.contains(f) && c.querySelectorAll('a, button, input, select, textarea').length === 1);
    if (own(step) || own(box)) return 'own';
    const button = c.closest('button, input'), href = c.closest('a[href]')?.getAttribute('href');
    if (button?.form && ['submit', 'image'].includes(button.type)) return 'sends';
    if (href && !/^(#|javascript:)/.test(href)) return 'link';
    // one that looks like an element the page took away is that element, drawn anew
    const looks = (e) => [e.localName, e.id, e.getAttribute('aria-label'), e.textContent.replace(/\\s+/g, ' ').trim()].join('|');
    const drawnAnew = () => [...shown].some((e) => !e.isConnected && looks(e) === looks(c));
    if (shown && !shown.has(c) && !drawnAnew()) return 'opened';
    const icon = c.closest('button, [role=button]') || c, field = [step, box].find((f) => f?.matches('input'));
    let block = ['text', 'search'].includes(field?.type) ? field.parentElement : null;
    for (let up = 0; block && up < 2 && !block.contains(icon); up++) block = block.parentElement;
    return block?.contains(icon) && !block.matches('form, tr, li, body, [role=row], [role=listitem]')
        && block.querySelectorAll('input:not([type=hidden]), select, textarea').length === 1
        && (icon.matches('[aria-haspopup], [aria-expanded]') || !/[\\p{L}\\p{N}]/u.test(icon.textContent)) ? 'beside' : 'other';
}"""

# The option of a self-made list that the agent is about to click, and the others beside it.
_OPTION_JS = """(c) => {
    const o = c.closest('[role=option], [role=menuitem], li, td') || c;
    const text = (e) => (e.innerText || e.value || e.getAttribute('aria-label') || '').replace(/\\s+/g, ' ').trim();
    return { text: text(o), listed: o.matches('[role=option], [role=menuitem], li'), others: [...(o.parentElement?.children || [])]
        .filter((e) => e !== o && e.localName === o.localName).slice(0, 300).map(text).filter(Boolean) };
}"""
# Does the block around the control show this text, the list the option stood in left out?
_BESIDE_JS = """(el, [option, said]) => {
    const around = option.parentElement, list = around?.contains(el) ? null : around;
    let block = el;
    const text = (n) => n.nodeType === 3 ? n.data : n.nodeType !== 1 || n === list || n === option || !n.checkVisibility()
        ? '' : [...n.childNodes].map(text).join(' ');
    for (let up = 0; up < 3 && block.parentElement && !block.parentElement.matches('form, body, tr'); up++) block = block.parentElement;
    return text(block).replace(/\\s+/g, ' ').includes(said);
}"""

# What the page itself says about a field: the browser's own message, and the text an invalid field points to.
_SAID_JS = """(el) => {
    const f = (el.localName === 'label' && el.control) || el, by = (a) => (f.getAttribute(a) || '').split(/\\s+/);
    const ids = f.getAttribute('aria-invalid') === 'true' ? [...by('aria-errormessage'), ...by('aria-describedby')] : [];
    const texts = ids.map((id) => id && f.getRootNode().getElementById(id)).filter((e) => e && e.checkVisibility());
    return [f.validationMessage || '', ...texts.map((e) => e.innerText)].join(' ').replace(/\\s+/g, ' ').trim().slice(0, 200);
}"""


@dataclass
class _Failed:
    """A located step that did not take. ``after``: its field right after our try. ``done``: the agent did it on the element
    itself, ``picked``: on what it opened, and the page shows it (``acted``)."""

    page: Any
    loc: Any
    box: Any
    why: str
    after: dict | None
    shown: Any
    url: str
    done: bool = False
    picked: bool = False
    # the right option it clicked last: a list may show it only after its own "Apply"
    chose: tuple[str, Any] | None = None
    listed: bool = False  # it stood in a list: a day of a calendar is no option


class HeldSteps:
    """``closed``: is the element given up or told NOT FOUND; ``failed_calls``: how many calls found nothing for it;
    ``hide`` gives "" for a text that shows an org secret; ``secret``: is the value one."""

    def __init__(
        self,
        specs: dict[str, dict],
        performed: set,
        closed: Callable[[str], bool],
        failed_calls: Callable[[str], int],
        hide: Callable[[str], str],
        secret: Callable[[str], Any],
    ):
        self._specs, self._performed = specs, performed
        self._closed, self._failed_calls = closed, failed_calls
        self._hide, self._secret = hide, secret
        self._failed: dict[str, _Failed] = {}
        self._sent_back: Counter = Counter()
        self._option: dict | None = None  # the option the agent clicks now
        self._held: dict[str, str] = {}  # held step -> the open step that held it last
        self._pending: tuple[_Failed, str, str, str, Any] | None = None
        self._moves = False  # the agent's own act may open another page
        self._shown: Any = None  # the page before our last try
        self.answers: dict[str, dict] = {}
        self._last = next(
            reversed(specs), ""
        )  # nothing behind it can hold, so ``tried`` counts its repairs

    # ---- which step is open ----

    def acts(self, element_id: str) -> bool:
        """A hover opens no record, and a step without a value types nothing: neither is ever open."""
        spec = self._specs[element_id]
        action = spec["action"]
        return action in PERFORMED_ACTIONS - {"hover"} and (
            action not in (*_TYPES, "select") or bool(spec["value"])
        )

    def _over(self, element_id: str) -> bool:
        return self._closed(element_id) or self._sent_back[element_id] > TRIES

    async def is_open(self, element_id: str) -> bool:
        """Is this step still to do? One the agent repaired counts as performed from here on."""
        if not self.acts(element_id) or element_id in self._performed:
            return False
        if element_id not in self._failed or not await self._cured(element_id):
            return True
        logger.info(f"   🩹 {element_id}: done after all (signal: step-repaired)")
        self._performed.add(element_id)
        self._held.pop(element_id, None)
        return False

    async def holder(self, element_id: str, target=None) -> str:
        """The first open step of the plan before this one, "". Not a click on a list that this step now chooses from
        (``target``: its element)."""
        for earlier in self._specs:
            if earlier == element_id:
                break
            if not await self.is_open(earlier):
                continue
            click = self._failed.get(earlier)
            if click and target is not None and self._specs[earlier]["action"] in _CLICKS:
                if self._specs[element_id]["action"] in (*_TYPES, "select"):
                    if await self._kind(click, target) == "own":
                        click.done = True  # the choice does what the click was for
                        continue
            return earlier
        return ""

    async def _cured(self, element_id: str) -> bool:
        """Did the step happen after all? What the element shows decides: a form of the request's value, or what the agent
        did and the page took (``acted``). That something changed is no proof. Only a native list whose options say it in
        other words than the request is believed on a change, against what it showed right AFTER our try."""
        failed, spec = self._failed[element_id], self._specs[element_id]
        action = spec["action"]
        if action in BOX_ACTIONS:
            try:
                state = await box_state(failed.loc, failed.box)
            except Exception:  # noqa: BLE001 — not read, not proven
                return False
            return state is not None and state["ticked"] is (action == "check")
        now = await self._read(failed.loc)
        if action in _CLICKS and not (failed.after and failed.after["list"]):
            return failed.done or now is None and failed.page.url != failed.url
        if now is None:
            return failed.done
        if action == "select" and not now["list"] and failed.picked:
            self._note_the_form(element_id, now, self._wanted(element_id, now))
            return True  # a search field in a dropdown stays empty, the choice shows beside it
        if not now["shown"]:  # a code editor empties its field after every key
            return failed.done
        wanted = self._wanted(element_id, now)
        if swapped(now, wanted):
            return False
        cured = failed.done or failed.picked
        if now["list"]:
            cured |= failed.after is not None and now["shown"] != failed.after["shown"]
        elif action in _TYPES:
            # "two", and the quantity goes back to its 1: only what the agent typed says more (``acted``)
            told = not untold(wanted, now["type"])
            cured |= told and same_value(now["shown"], wanted, now["type"])
        if not cured and not holds(now, wanted):
            return False
        self._note_the_form(element_id, now, wanted)
        return True

    def _wanted(self, element_id: str, state: dict) -> str:
        """The step's value as its element shows it; for a click on a list the option its words name."""
        spec = self._specs[element_id]
        if spec["action"] in _CLICKS:
            return named_option(state, spec.get("description", ""))
        if spec["action"] == "select":
            return _strip_rf_select_prefix(spec["value"])
        return file_name(spec["value"]) or "" if spec["action"] == "upload" else spec["value"]

    def _note_the_form(self, element_id: str, now: dict, wanted: str) -> None:
        """What cured it, for the finished test: the value as the field took it, or the option chosen."""
        failed, selects = self._failed[element_id], self._specs[element_id]["action"] == "select"
        # a list of the page's own beside such a field: the test can type there
        typed = not selects and now["type"] in TAKES
        if failed.picked and failed.listed and failed.chose and not (now["list"] or typed):
            label = failed.chose[0]
            if self._hide(label) and (label != wanted or not selects):
                key = "option_label" if selects else "chosen"
                self.answers.setdefault(element_id, {})[key] = label
            return
        if now["hides"] or not self._hide(now["shown"]):
            return
        if now["list"]:
            key = "option_label" if selects else "chosen"
            # a list that a click only opened chose nothing
            was = failed.after or {}
            if self._specs[element_id]["action"] in _CLICKS and now["shown"] == was.get("shown"):
                return
        elif now["type"] in TAKES:
            key = "typed_value"
        else:
            return
        form = now["label" if now["list"] else "shown"]
        if form != wanted or key == "chosen":
            self.answers.setdefault(element_id, {})[key] = form

    # ---- what our tool tells us ----

    async def before_try(self, element_id: str, loc) -> Any:
        """Kept for ``failed``: the elements shown before our action. None for a step that never holds."""
        if not self.acts(element_id):
            return None
        last, self._shown = self._shown, None
        for known in (last, None) if last else (None,):  # the last one is dead on a new page
            try:
                self._shown = await loc.evaluate_handle(_SHOWN_JS, known, timeout=1000)
                break
            except Exception as e:  # noqa: BLE001 — then nothing counts as opened
                logger.debug(f"   the page before the step was not read ({type(e).__name__})")
        if last and not any(f.shown is last for f in self._failed.values()):
            with contextlib.suppress(Exception):
                await last.dispose()
        return self._shown

    async def tried(
        self, element_id: str, status: str, page, loc, box, why: str, shown, url: str
    ) -> None:
        """Our action on the element ended with ``status``."""
        self._held.pop(element_id, None)
        if element_id in self._performed:
            self._failed.pop(element_id, None)
        elif self.acts(element_id):
            if status == "auto_failed":
                after = await self._read(loc)
                self._failed[element_id] = _Failed(page, loc, box, why, after, shown, url)
            self._sent_back[element_id] += element_id == self._last

    async def hold(self, element_id: str, by: str) -> str:
        """The agent's line for a step that is not pressed or typed now, because ``by`` is open."""
        self._sent_back[by] += 1
        over = self._over(by)
        self._held[element_id] = by
        logger.info(
            f"   ✋ {element_id}: {self._specs[element_id]['action']} held back, {by} was not done, "
            f"{'not repaired' if over else f'sent back {self._sent_back[by]} of {TRIES}'} (signal: step-held-back)"
        )
        line = (
            f"{element_id} found, {self._specs[element_id]['action']} HELD BACK: {by} was not done"
        )
        if over:
            return f"{line}. Do not press or type anything yourself. Only look for the others on the page as it is."
        return f"{line}{await self._why(by)}. {self._how(by)}, then call find_unique_locator for {element_id} again."

    @property
    def holding(self) -> bool:
        return bool(self._held)

    def rest(self) -> str:
        """What the agent still has to do before the run may end: an open step that can be repaired, and the held one; or
        the plan's last step, when it did not take."""
        last = self._last
        if last in self._failed and last not in self._performed and not self._over(last):
            how = self._how(last)
            again = (
                ""
                if how.startswith("Call")
                else f", then call find_unique_locator for {last} again"
            )
            return f"still to do: {how}{again}"
        held = next(
            (e for e, by in self._held.items() if not (self._over(by) or self._closed(e))), ""
        )
        return (
            f"still to do: {self._held[held]}, then find_unique_locator for {held}" if held else ""
        )

    async def _why(self, by: str) -> str:
        """Why the step failed, what its field shows now, what the page says about it."""
        failed = self._failed.get(by)
        if failed is None:
            return ""
        parts, now = [failed.why] if failed.why else [], await self._read(failed.loc)
        if now and not now["hides"] and not self._secret(self._specs[by]["value"]):
            if self._specs[by]["action"] not in BOX_ACTIONS:
                parts.append(f"it shows '{now['shown'][:60]}' now")
                if now["list"] and "offers:" not in failed.why:
                    parts.append(f"it offers: {offers(now)}")
            try:
                if said := await failed.loc.evaluate(_SAID_JS, timeout=1000):
                    parts.append(f"the page says: {said}")
            except Exception as e:  # noqa: BLE001 — the reason stands without it
                logger.debug(f"   the page's message was not read ({type(e).__name__})")
        text = "; ".join(parts)
        return f" ({text})" if text and self._hide(text) else ""

    def _how(self, by: str) -> str:
        """What the agent does to repair it. The request's value stays: only its form may change, and a step found
        again is tried again by us."""
        failed, spec = self._failed.get(by), self._specs[by]
        value, action = spec["value"], spec["action"]
        if failed is None or self._secret(value) or action == "upload":
            return f"Call find_unique_locator for {by} now"
        if action in _TYPES and failed.after and failed.after["presses"]:
            return f"Call find_unique_locator for {by} now, with the field itself"
        do = f"Do {by} now yourself, with the [number] it shows: "
        if action in BOX_ACTIONS:
            return f"{do}click it once"
        if action in _CLICKS:
            return do + (
                "choose the option the step means; click it if the step only opens the list"
                if failed.after and failed.after["list"]
                else "click it"
            )
        if action in _TYPES and (failed.after is None or failed.after["typable"]):
            return f"{do}type '{value}' in the form it takes (only the form may change, never the value)"
        return f"{do}choose '{value}' there, no other option"

    # ---- the agent's own acts ----

    async def refuses(self, name: str, params: dict, target: Callable[[int], Awaitable]) -> str:
        """Why the agent's act must not happen now, "" when it may. ``target``: the element behind a number."""
        self._pending, by, self._moves = None, "", name not in _LOOKS
        if name in _GOES:
            # what our try did late counts, what the agent opens now does not
            for element_id in list(self._failed):
                await self.is_open(element_id)
        if name in _LOOKS | _GOES:
            return ""
        for element_id in self._specs:
            trouble = (
                element_id in self._failed
                or self._sent_back[element_id]
                or self._closed(element_id)
            )
            if trouble or self._failed_calls(element_id) >= 2:
                if await self.is_open(element_id):
                    by = element_id
                    break
        if not by:
            return ""
        failed = self._failed.get(by)
        if failed and not self._over(by):
            enter = name == "send_keys" and any(
                k in str(params.get("keys")).lower() for k in ("enter", "return")
            )
            if name == "send_keys" and not enter:
                if await self._focused(failed):
                    return ""
            elif not enter:
                index = params.get("index")
                kind, element = "other", None
                with contextlib.suppress(Exception):  # the number is gone: not the step's own
                    element = await target(index) if type(index) is int else None
                    kind = await self._kind(failed, element) if element is not None else "other"
                if kind in ("own", "opened", "beside"):
                    if self._may_cure(by, failed, name, kind):
                        self._pending = failed, kind, by, str(params.get("text", "")), element
                        self._option = await self._option_of(element) if kind == "opened" else None
                    return ""
        logger.info(
            f"   ✋ the agent's own {name} is held back, {by} was not done (signal: act-held-back)"
        )
        return f"{name} was NOT done: {by} was not done before it. " + (
            "Do not press or type anything yourself. Only look for the others on the page as it is."
            if self._over(by)
            else f"{self._how(by)}."
        )

    def _may_cure(self, by: str, failed: _Failed, name: str, kind: str) -> bool:
        """Can this act do the step, when it ends without an error (``acted``)?"""
        if kind == "opened":
            return name == "click"
        list_named = failed.after and failed.after["list"] and self._wanted(by, failed.after)
        if self._specs[by]["action"] in _CLICKS and not list_named:
            return kind == "own"
        if name == "input" and self._specs[by]["action"] == "select":
            return False  # words in the search field of a list choose nothing
        return kind == "own" and name in _CHOOSES

    async def acted(self, error: Any) -> None:
        """The agent's own act is over. browser-use calls a text typed that left the field empty: a date in words, a
        locked field. Only a code editor empties its field, and shows the text around it. It calls an option chosen that
        the list does not offer: the list then shows what it showed, and not that option. And what it typed or picked must
        be the request's value, in whatever form."""
        if self._pending is not None and not error:
            failed, kind, by, said, element = self._pending
            now = await self._read(failed.loc)
            if kind == "opened":
                failed.picked = await self._option_took(failed, by, now, element)
            else:
                failed.done = kind == "own" and not (now and self._in_vain(failed, by, now, said))
        if self._moves and not (self._pending and self._pending[1] == "own"):
            # a page the agent opened is no answer to our click
            for failed in self._failed.values():
                failed.url = failed.page.url
        self._pending = None
        if self._last in self._failed:  # no step behind it asks whether it is done by now
            await self.is_open(self._last)

    def _in_vain(self, failed: _Failed, by: str, now: dict, said: str) -> bool:
        """Did the agent's typing or choosing on the element itself leave another value than the request's?"""
        wanted, action = self._wanted(by, now), self._specs[by]["action"]
        empty = not now["shown"] and action not in _CLICKS
        if empty and "".join(wanted.split()) not in "".join(now["around"].split()):
            return True
        same = failed.after is not None and now["shown"] == failed.after["shown"]
        if now["list"]:
            same = same and " ".join(said.split()).lower() != now["shown"].lower()
        elif action in _TYPES and untold(wanted, now["type"]):
            return said.strip().lower() != now["shown"].lower()
        elif action in _TYPES and not same_value(now["shown"], wanted, now["type"]):
            if now["shown"] and same or not same_value(said, wanted, now["type"]):
                return True
        return swapped(now, wanted) or bool(wanted and same and now["list"])

    async def _option_of(self, element) -> dict | None:
        try:
            return await element.evaluate(_OPTION_JS)
        except Exception:  # noqa: BLE001 — not read: nobody can tell which option it is
            return None

    async def _option_took(self, failed: _Failed, by: str, now: dict | None, element) -> bool:
        """The agent clicked on what the step opened: is it the option the request means, and does the page show it?"""
        option = self._option
        if not option or now is None or not option["text"]:
            return False
        wanted = self._wanted(by, now)
        if itself := best_option(option["text"], option["others"], wanted):
            failed.chose, failed.listed = (option["text"], element), option["listed"]
        elif any(best_option(o, [], wanted) for o in option["others"]):
            failed.chose = None  # another one of the same list
        if not failed.chose:
            return False
        (said, chosen), shown = failed.chose, now["shown"]
        if not failed.after or shown != failed.after["shown"]:
            # another button of the list: "Apply" shows the choice, "Clear" does not
            pairs = (shown, said), (said, shown), (shown, wanted)
            return itself or any(same_value(*pair) for pair in pairs)
        try:
            return await failed.loc.evaluate(_BESIDE_JS, [chosen, said], timeout=1000)
        except Exception:  # noqa: BLE001 — not read, not proven
            return False

    async def _kind(self, failed: _Failed, element) -> str:
        try:
            step = await failed.loc.element_handle(timeout=1000)
            box = await failed.box.element_handle(timeout=1000) if failed.box is not None else None
            return await element.evaluate(_KIND_JS, [step, box, failed.shown])
        except Exception as e:  # noqa: BLE001 — not read: not the step's own
            logger.debug(f"   the agent's element was not compared ({type(e).__name__})")
            return "other"

    async def _focused(self, failed: _Failed) -> bool:
        try:
            return await failed.loc.evaluate(_FOCUSED_JS, timeout=1000)
        except Exception:  # noqa: BLE001
            return False

    @staticmethod
    async def _read(loc) -> dict | None:
        try:
            state = await loc.evaluate(FIELD_JS, timeout=1000)
            return state if isinstance(state, dict) else None
        except Exception:  # noqa: BLE001 — gone, or the page moved on
            return None

    # ---- the end of the run ----

    async def finish(self) -> dict[str, dict]:
        """What the results need: how the page took a repaired value, and ``held_steps`` of the step that stopped the
        run: how many steps after it were neither pressed nor typed."""
        for element_id in list(self._failed):
            await self.is_open(element_id)
        if self._held:
            order = [e for e in self._specs if self.acts(e) and e not in self._performed]
            if len(order) > 1:
                self.answers.setdefault(order[0], {})["held_steps"] = len(order) - 1
        return self.answers
