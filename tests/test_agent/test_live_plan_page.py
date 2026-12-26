"""The plan's page is opened by our code (s1226-7): ``process_workflow_task`` on local pages.

Real: the browser, browser-use's Agent, our tool, the prompt. Scripted: the model's answers. It opens
a page itself only where a test tells it to.

pytest tests/test_agent/test_live_plan_page.py -m live
"""

import http.server
import json
import logging
import re
import socket
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from browser_service.tasks import workflow as wf

pytestmark = [pytest.mark.integration, pytest.mark.live]

SIGNAL = "(signal: plan-page-"
BOX = "<title>T</title><h1>The {name} page</h1><input id=box placeholder='Search here'>"


@pytest.fixture
def site():
    """A local site. ``asked``: every address the browser asked for; ``down``: /flaky gives no answer."""
    state = SimpleNamespace(asked=[], down=True, stop=threading.Event())

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):  # noqa: N802
            path = self.path.split("?")[0]
            if path != "/favicon.ico":
                state.asked.append(self.path)
            if path == "/hang" or (path == "/flaky" and state.down):
                if path == "/hang":
                    state.stop.wait(40)
                self.close_connection = True
                return
            extra = {
                "/never": "<img src=/hang>",
                "/dialog": "<script>alert('hello')</script>",
                "/tab": "<script>window.open('/second')</script>",
            }.get(path, "")
            status = {"/old": 302, "/404": 404, "/500": 500}.get(path, 200)
            body = (BOX.format(name=path[1:]) + extra).encode()
            self.send_response(status)
            if path == "/old":
                self.send_header("Location", "/login?token=made-up-token")
            if path == "/file":
                self.send_header("Content-Disposition", "attachment; filename=a.bin")
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state.host = f"127.0.0.1:{server.server_address[1]}"
    state.url = f"http://{state.host}"
    yield state
    state.stop.set()
    server.shutdown()
    server.server_close()


class ScriptedModel:
    """Points at the search box once the page list shows it; else plays ``otherwise`` in turn, then gives up."""

    model = model_name = name = "scripted"
    provider = "google"
    _verified_api_keys = True

    def __init__(self, otherwise=(), before=None):
        self.otherwise, self.before = list(otherwise), before
        self.seen: list[str] = []

    async def ainvoke(self, messages, output_format=None, **kwargs):
        from browser_use.llm.views import ChatInvokeCompletion

        self.seen.append("\n".join(m.text for m in messages if m.role == "user"))
        if self.before:
            self.before()
        box = re.search(r"\[(\d+)\]<input[^>]*Search here", messages[-1].text)
        if box:
            call = {
                "find_unique_locator": {
                    "x": 0,
                    "y": 0,
                    "element_id": "elem_1",
                    "element_description": "search box",
                    "element_index": int(box[1]),
                    "expected_text": "Search here",
                }
            }
        elif self.otherwise:
            call = self.otherwise.pop(0)
        else:
            call = {"done": {"text": "gave up", "success": False}}
        answer = {"evaluation_previous_goal": "", "memory": "", "next_goal": "", "action": [call]}
        return ChatInvokeCompletion(
            completion=output_format.model_validate_json(json.dumps(answer)), usage=None
        )


def run(url, model=None, **kwargs):
    """The service's answer for a plan of one read on ``url``, and the model that ran it."""
    model = model or ScriptedModel()
    processor = MagicMock()
    with (
        patch("browser_use.llm.google.ChatGoogle", return_value=model),
        patch.object(wf.config.llm, "model_provider", "gemini"),
        patch.object(wf.config.locator, "enable_element_verifier", False),
        patch.object(wf, "_nl_settings", None),
    ):
        wf.process_workflow_task(
            task_id="t",
            elements=[{"id": "elem_1", "description": "search box", "action": "get_text"}],
            url=url,
            user_query="Read the search box",
            session_config={"headless": True},
            task_processor=processor,
            **kwargs,
        )
    return processor.update_task.call_args.args[1]["results"], model


def opened_line(caplog):
    (line,) = [r.getMessage() for r in caplog.records if SIGNAL in r.getMessage()]
    return line


@pytest.fixture(autouse=True)
def info_log(caplog, monkeypatch):
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "false")
    caplog.set_level(logging.INFO, logger=wf.__name__)


def test_a_model_that_never_navigates_finds_the_element(site, caplog):
    """Red on the old code: the model saw an empty browser, whatever address it would have typed."""
    query = "/shop?filename=a%26b&x=1%25&q=%C3%BC#part"
    results, model = run(site.url + query)

    assert results["success"] is True
    assert results["results"][0]["best_locator"] == "#box"
    assert site.asked == ["/shop?filename=a%26b&x=1%25&q=%C3%BC"]  # once, byte for byte
    # its first look already shows the page, and that it was opened, where, and how it went
    assert "The shop page" in model.seen[0] and f"Navigated to {site.url}{query}" in model.seen[0]
    assert f"{site.url}{query}\n" in model.seen[0].split("ELEMENTS TO FIND")[0]
    assert f"{site.url}/shop: loaded " in opened_line(caplog)
    assert results["summary"]["total_llm_calls"] == len(model.seen)  # our step is no model call


def test_the_first_load_fails_and_the_model_opens_the_page(site, caplog):
    url = f"{site.url}/flaky"

    def back_up():
        site.down = False

    model = ScriptedModel([{"navigate": {"url": url, "new_tab": False}}], before=back_up)
    results, _ = run(url, model)

    assert results["success"] is True
    assert f"Navigation failed - site unavailable: {url}" in model.seen[0]
    assert "did not load" in opened_line(caplog)
    assert len(model.seen) == 2 == results["summary"]["total_llm_calls"]


@pytest.mark.parametrize(
    "path, landed",
    [
        ("/old", "/login"),  # a redirect to a login page: read there
        ("/never", None),  # an image that never comes, so no load event
        ("/404", None),
        ("/500", None),
        ("/dialog", None),
        ("/tab?a=ü", None),  # a second tab on load; an address with a letter outside ASCII
    ],
)
def test_pages_that_open(site, caplog, path, landed):
    results, model = run(site.url + path)
    line = opened_line(caplog)

    assert results["success"] is True, line
    assert ": loaded " in line and ("now at" in line) == bool(landed)
    assert "made-up-token" not in line
    assert len(model.seen) == 1  # on its first look
    assert [a for a in site.asked if a.startswith(path.split("?")[0])] == [
        path.replace("ü", "%C3%BC")
    ]
    assert f"The {(landed or path)[1:].split('?')[0]} page" in model.seen[0], model.seen[0][-900:]
    if landed:
        assert f"now at {site.url}{landed})" in line


def _closed_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.mark.parametrize("kind", ["dns", "refused", "download"])
def test_pages_that_do_not_open(site, caplog, kind):
    """The run goes on: the model is told, and may open another page itself."""
    url = {
        "dns": "http://nowhere.invalid/a",
        "refused": f"http://127.0.0.1:{_closed_port()}/a",
        "download": f"{site.url}/file",
    }[kind]
    good = {"navigate": {"url": f"{site.url}/shop", "new_tab": False}}
    results, model = run(url, ScriptedModel([good]))

    assert f"{url}: did not load" in opened_line(caplog)
    assert f"Navigation failed - site unavailable: {url}" in model.seen[0]
    assert results["success"] is True


def test_no_secret_in_the_line(site, caplog):
    results, _ = run(
        f"http://ann:made-up-pw@{site.host}/shop?key=made-up-key", secrets={"PW": "made-up-pw"}
    )
    assert results["success"] is True
    line = opened_line(caplog)
    assert f"{site.url}/shop: loaded " in line and "made-up" not in line and "ann" not in line


def test_two_plans_at_once_each_open_their_own_page(site):
    """The second runs whole while the first waits for its model: an order no luck can change."""
    second = []

    def run_the_second():
        if not second:
            with ThreadPoolExecutor(1) as pool:
                second.append(pool.submit(run, f"{site.url}/right").result())

    first = run(f"{site.url}/left", ScriptedModel(before=run_the_second))

    assert site.asked == ["/left", "/right"]
    for (results, model), own, other in ((first, "left", "right"), (second[0], "right", "left")):
        assert results["success"] is True
        assert f"The {own} page" in model.seen[0] and f"/{other}" not in model.seen[0]
