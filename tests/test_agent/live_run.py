"""One whole run of the service on local pages: the browser, browser-use's Agent and our tool are real, only the
model's answers are scripted. For the test_live_* files (page_service.py has no browser-use session)."""

import functools
import http.server
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from urllib.parse import unquote

from browser_use.browser.watchdogs.local_browser_watchdog import LocalBrowserWatchdog
from playwright.sync_api import sync_playwright

from browser_service.tasks import workflow as wf

# A page tells the test what happened in it: note('text') lands in the site's ``notes``.
NOTE = (
    "<script>const note = (t) => { new Image().src = '/note?' + encodeURIComponent(t); };</script>"
)


@contextmanager
def local_site(pages):
    """``pages``: path -> html ({port} is filled in). Also answers as ``localhost``, another site for the browser."""
    state = SimpleNamespace(notes=[])

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):  # noqa: N802
            path, _, query = self.path.partition("?")
            if path == "/note":
                state.notes.append(unquote(query))
            port = str(self.server.server_address[1])
            body = (NOTE + pages.get(path, "")).replace("{port}", port).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()


def number(pattern):
    """The [number] of the first element in the model's page list whose line matches ``<pattern``."""
    return lambda text: next(iter(re.findall(rf"\[(\d+)\]<{pattern}", text)), None)


def find(element_id, pattern=None, **params):
    """The model's call for an element; its number is read from the page list when ``pattern`` is given."""

    def turn(text):
        index = number(pattern)(text) if pattern else None
        call = {"x": 0, "y": 0, "element_id": element_id, "element_description": element_id}
        given = {"element_index": int(index)} if index else {}
        return {"find_unique_locator": {**call, **given, **params}}

    return turn


def click(pattern):
    """browser-use's own click, as the model calls it."""
    return lambda text: {"click": {"index": int(number(pattern)(text))}}


def switch(at):
    """browser-use's own switch, to the tab that the model's list of tabs shows at this place."""
    return lambda text: {"switch": {"tab_id": re.findall(r"^Tab (\w{4}): ", text, re.M)[at]}}


class Model:
    model = model_name = name = "scripted"
    provider = "google"
    _verified_api_keys = True

    def __init__(self, turns):
        self.turns, self.seen = list(turns), []

    async def ainvoke(self, messages, output_format=None, **kwargs):
        from browser_use.llm.views import ChatInvokeCompletion

        self.seen.append("\n".join(m.text for m in messages if m.role == "user"))
        turn = self.turns.pop(0) if self.turns else {"done": {"text": "end", "success": False}}
        # the page list, also when browser-use puts a hint ("you repeat yourself") behind it
        page = next((m.text for m in reversed(messages) if "]<" in m.text), messages[-1].text)
        call = turn(page) if callable(turn) else turn
        calls = call if isinstance(call, list) else [call]  # several: queued in one answer
        answer = {"evaluation_previous_goal": "", "memory": "", "next_goal": "", "action": calls}
        return ChatInvokeCompletion(
            completion=output_format.model_validate_json(json.dumps(answer)), usage=None
        )


@functools.cache
def _browser():
    """Playwright's own Chromium. browser-use looks for ``chrome-win``, newer ones lie in ``chrome-win64``: on Windows it took
    a Chromium 140 left from another day, which crashes now and then."""
    with sync_playwright() as p:
        return p.chromium.executable_path


def run(url, elements, turns, secrets=None):
    """(element id -> its result, what the model was shown)."""
    model, processor = Model(turns), MagicMock()
    path = ThreadPoolExecutor(1).submit(_browser).result()  # a test may have a loop running
    with (
        patch.object(LocalBrowserWatchdog, "_find_installed_browser_path", return_value=path),
        patch("browser_use.llm.google.ChatGoogle", return_value=model),
        patch.object(wf.config.llm, "model_provider", "gemini"),
        patch.object(wf.config.locator, "enable_element_verifier", False),
        patch.object(wf, "_nl_settings", None),
    ):
        wf.process_workflow_task(
            task_id="t",
            elements=[{"description": e["id"], **e} for e in elements],
            url=url,
            user_query="a request",
            session_config={"headless": True},
            task_processor=processor,
            secrets=secrets,
        )
    results = processor.update_task.call_args.args[1]["results"]["results"]
    return {r["element_id"]: r for r in results}, model.seen
