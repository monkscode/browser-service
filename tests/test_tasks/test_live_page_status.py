"""The status real Chrome gives for the page browser-use opened, on a local server.

pytest tests/test_tasks/test_live_page_status.py -m live
"""

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from browser_service.tasks import workflow as wf

pytestmark = [pytest.mark.integration, pytest.mark.live]


class _Site(BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.strip("/")
        moved = {"moved-to-404": "/404", "moved-to-200": "/200"}.get(path)
        body = b"" if path.startswith("empty") else b"<h1>A page</h1>"
        if path == "404-script-to-200":
            body = b"<script>location.replace('/200')</script>"
        if path == "404-own-route":
            body = b"<script>history.replaceState(null, '', '/200')</script><h1>App</h1>"
        code = 302 if moved else next((int(p) for p in path.split("-") if p.isdigit()), 200)
        self.send_response(code)
        if moved:
            self.send_header("Location", moved)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        """No request lines in the test's output."""


@pytest.fixture
def site():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Site)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


async def test_the_status_of_the_page_that_stays_open(site):
    from browser_use.browser.session import BrowserSession

    session = BrowserSession(headless=True, viewport={"width": 1920, "height": 1080})
    await session.start()
    read = {}
    try:
        for path in (
            "200",
            "404",
            "503",
            "403",
            "empty-404",
            "moved-to-404",
            "moved-to-200",
            "404-script-to-200",
            "404-own-route",
        ):
            error = None
            try:
                await session.navigate_to(f"{site}/{path}")
            except Exception as e:
                error = str(e)
            agent = SimpleNamespace(
                state=SimpleNamespace(n_steps=1, last_result=[SimpleNamespace(error=error)]),
                browser_session=session,
            )
            read[path] = await wf._log_opened_page(agent, f"{site}/{path}")
        closed = f"{site.rpartition(':')[0]}:1/"
        try:
            await session.navigate_to(closed)
        except Exception:
            pass
        read["no server"] = await wf._opened_page_status(agent)
    finally:
        await session.kill()
    assert read == {
        "200": 200,
        "404": 404,
        "503": 503,
        "403": 403,
        "empty-404": 404,
        "moved-to-404": 404,
        "moved-to-200": 200,
        "404-script-to-200": 200,
        "404-own-route": 404,
        "no server": None,
    }
