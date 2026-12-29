"""alert, confirm, prompt and beforeunload: answered at once, with the answer the test will give.

Two programs hold the same browser: browser-use, and our Playwright. Each answered every dialog by itself.
browser-use accepted a confirm. Playwright, when nobody listens, dismisses it, and when browser-use was first the
browser refused that ("No dialog is showing"), nobody caught the error and Playwright's process ended: every later
element was lost. When Playwright was first, the page got the wrong answer.

Now both give the answer of ``dialog_rule``, so it does not matter who is first, and the later one's error is caught.
browser-use's own handler is replaced: it also waited for the browser's reply inside the loop that reads the replies,
half a second for each try, for each of its sessions.

Referenced by: browser_service/agent/registration.py.
Depends on: browser/browser_use_link.py and cdp-use's event registry (tests/test_agent/test_live_dialogs.py goes red
on a bump that changes them).
"""

import asyncio
import logging
from collections.abc import Callable
from typing import Any

from browser_service.browser import browser_use_link

logger = logging.getLogger(__name__)

_OPENING = "Page.javascriptDialogOpening"

# (accept it?, the text for a prompt)
Answer = tuple[bool, str]


def dialog_rule(elem: dict[str, Any]) -> Answer | None:
    """The answer the plan gives to dialogs at this element's turn (``dialog``: its ``action``, accept or dismiss, and
    for a prompt its ``text``). None: the plan says nothing, or the caller is an older NLRF."""
    given = elem.get("dialog")
    if not isinstance(given, dict) or given.get("action") not in ("accept", "dismiss"):
        return None
    text = given.get("text")
    return given["action"] == "accept", text if isinstance(text, str) else ""


def answer_to(kind: str, rule: Answer | None) -> Answer:
    """The rule's answer, for every kind of dialog, as the test's handler does. Without a rule OK, and Cancel for a
    prompt, whose text nobody named (browser-use's own choice)."""
    return rule or (kind != "prompt", "")


def _log(kind: str, message: str, accept: bool) -> None:
    logger.info(
        f"🔔 A page's {kind} dialog {message[:100]!r} was {'accepted' if accept else 'dismissed'} "
        f"(signal: dialog-answered)"
    )


def answer_playwright(page, answer: Callable[[str], Answer], shown: Callable[[str], str]) -> None:
    """Answer the dialogs of every tab over Playwright's connection. ``shown`` gives a dialog's message as a log may
    show it."""

    async def opened(dialog):
        accept, text = answer(dialog.type)
        try:
            await (dialog.accept(text or None) if accept else dialog.dismiss())
        except Exception as e:
            logger.debug(f"the dialog was answered already ({type(e).__name__})")
        else:
            _log(dialog.type, shown(dialog.message), accept)

    page.context.on("dialog", opened)


def answer_browser_use(
    session, answer: Callable[[str], Answer], shown: Callable[[str], str]
) -> None:
    """The same over browser-use's connection, in place of its own handler. It is there before Playwright connects,
    and keeps the messages the model is shown."""
    client = browser_use_link.root_client(session)
    registry = client._event_registry
    register, tasks = registry.register, set()

    async def send(kind, message, session_id):
        accept, text = answer(kind)
        params = {"accept": accept, "promptText": text} if text else {"accept": accept}
        try:
            await client.send.Page.handleJavaScriptDialog(params=params, session_id=session_id)
        except Exception as e:
            logger.debug(f"the dialog was answered already ({type(e).__name__})")
        else:
            _log(kind, message, accept)

    def opened(event, session_id=None):
        # Not awaited here: the reply is read by the loop that called this.
        kind, message = event.get("type", "alert"), shown(event.get("message", ""))
        if message:
            browser_use_link.keep_dialog_message(session, f"[{kind}] {message}")
        task = asyncio.ensure_future(send(kind, message, session_id))
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    def keep_ours(method, callback):
        if method != _OPENING:  # browser-use registers its own handler again for every new tab
            register(method, callback)

    register(_OPENING, opened)
    registry.register = keep_ours
