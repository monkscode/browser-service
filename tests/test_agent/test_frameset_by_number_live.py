"""bs #92: a click or a typing by the element's own number inside a <frame> of a plain frameset. Reads and addresses the model
wrote itself worked before; the number was looked for in the page around the frame and not found.

    pytest tests/test_agent/test_frameset_by_number_live.py -m integration
"""

from contextlib import asynccontextmanager

import pytest

from tests.test_agent.page_service import Service, found, open_page, shipped

pytestmark = pytest.mark.integration

PANE = (
    "<body><h1>{0}</h1><button id=ping onclick=\"this.textContent='{0} done'\">Ping</button>"
    "<input name=who placeholder='Your name'></body>"
)
PAGES = {
    "/": "<frameset cols='50%,50%'><frame name=left src=/left><frame name=right src=/right></frameset>",
    "/bare": "<frameset cols='50%,50%'><frame src=/left><frame src=/right></frameset>",
    "/outer": "<frameset rows='50%,50%'><frame name=top src=/><frame name=low src=/left></frameset>",
    "/left": PANE.format("Left"),
    "/right": PANE.format("Right"),
    # a frame, and an iframe, whose page holds an iframe: each page has a button at the same path
    "/deep": "<frameset cols='50%,50%'><frame name=main src=/host><frame name=side src=/left></frameset>",
    "/deep-iframe": "<iframe name=main width=900 height=900 src=/host></iframe>",
    "/host": "<body><button id=other>Other</button><br><iframe width=400 height=200 src=/in></iframe></body>",
    "/in": "<body><button id=ping>Ping</button></body>",
}


@asynccontextmanager
async def _pages(path):
    async def serve(route):
        body = PAGES["/" + route.request.url.split("/", 3)[3]]
        await route.fulfill(body=f"<html>{body}</html>", content_type="text/html")

    async with open_page() as page:
        await page.route("http://frames.test/**", serve)
        await page.goto(f"http://frames.test{path}", wait_until="load")
        yield page


def _service(page, target, action, frames, **step):
    index = {7: target, **{20 + i: f for i, f in enumerate(frames)}}
    return Service(
        page, [{"id": "elem_1", "description": "the one", "action": action, **step}], index=index
    )


@pytest.mark.parametrize("by_number", [True, False], ids=["number", "point"])
@pytest.mark.parametrize(
    "path, frame",
    [("/", 'frame[name="right"]'), ("/bare", "frame >> nth=1")],
    ids=["named", "by-place"],
)
async def test_a_click_in_the_frame_it_points_at(path, frame, by_number):
    async with _pages(path) as page:
        target = f"{frame} >>> #ping"
        service = _service(page, target, "click", ["frame >> nth=0", "frame >> nth=1"])
        more = {"element_index": 7} if by_number else {}
        result = await service.call(target, expected_text="Ping", **more)
        assert shipped(result) == f"{frame} >>> #ping"
        assert (
            await page.frame_locator("frame >> nth=1").locator("#ping").inner_text() == "Right done"
        )
        assert await page.frame_locator("frame >> nth=0").locator("#ping").inner_text() == "Ping"


async def test_a_typing_in_the_frame_it_points_at():
    async with _pages("/") as page:
        target = "frame[name='right'] >>> input"
        service = _service(page, target, "input", ["frame >> nth=0", "frame >> nth=1"], value="Ann")
        result = await service.call(target, element_index=7, expected_text="Your name")
        assert found(result) and shipped(result).startswith('frame[name="right"] >>> ')
        fields = [page.frame_locator(f"frame >> nth={i}").locator("input") for i in (0, 1)]
        assert [await field.input_value() for field in fields] == ["", "Ann"]


class _Deep(Service):
    def find(self, selector):
        *frames, inner = selector.split(" >>> ")
        root = self.page
        for frame in frames:
            root = root.frame_locator(frame)
        return root.locator(inner).first


@pytest.mark.parametrize("path, tag", [("/deep", "frame"), ("/deep-iframe", "iframe")])
async def test_a_number_in_a_frame_of_a_frame_is_no_element_of_the_outer_one(path, tag):
    main = f"{tag}[name='main']"
    async with _pages(path) as page:
        index = {7: f"{main} >>> iframe >>> #ping", 8: f"{main} >>> #other"}
        index |= {20: main, 21: f"{main} >>> iframe"}
        for number, want in ((7, None), (8, f'{tag}[name="main"] >>> #other')):
            step = {"id": "elem_1", "description": "the one", "action": "click"}
            result = await _Deep(page, [step], index=index).call(
                index[number], element_index=number
            )
            assert shipped(result) == want


async def test_the_frame_itself_is_never_the_answer():
    """A frame in a frame is a stated limit: not found, neither the inner <frame> nor a button elsewhere."""
    async with _pages("/outer") as page:
        frames = ["frame[name='top']", "frame[name='low']"]
        for text in ("Ping", None):
            service = Service(
                page,
                [{"id": "elem_1", "description": "the one", "action": "click"}],
                index={20 + i: f for i, f in enumerate(frames)},
            )
            result = await service.call((300, 60), **({"expected_text": text} if text else {}))
            assert not found(result), shipped(result)
        assert await page.frame_locator(frames[1]).locator("#ping").inner_text() == "Ping"
