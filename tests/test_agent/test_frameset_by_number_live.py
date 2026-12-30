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
    "/deep": "<frameset cols='50%,50%'><frame name=main src=/host><frame name=side src=/side></frameset>",
    "/deep-iframe": "<iframe name=main width=900 height=900 src=/host></iframe>",
    "/host": "<body><button id=other>Other</button><br><iframe width=400 height=200 src=/in></iframe></body>",
    "/side": "<body>Side</body>",
    "/deep-twin": "<iframe name=main width=900 height=900 src=/host-twin></iframe>",
    "/host-twin": "<body><button id=other>Ping</button><br><iframe width=400 height=200 src=/in></iframe></body>",
    "/deep-icon": "<iframe name=main width=900 height=900 src=/host-icon></iframe>",
    "/host-icon": "<body><button id=other>Close</button><br><iframe width=400 height=200 src=/icon></iframe></body>",
    "/icon": "<body><button id=ping aria-label=Close onclick=\"this.textContent='In done'\">x</button></body>",
    "/deep-box": "<iframe name=main width=900 height=900 src=/box></iframe>",
    "/box": "<body><div id=box style='width:440px;padding:9px'>Card<iframe width=400 height=200 src=/in></iframe></div></body>",
    "/in": "<body><button id=ping onclick=\"this.textContent='In done'\">Ping</button></body>",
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


async def _two_frames_down(page, tag, inner="#ping", verdict="match", **more):
    """The service, its answer, and what the two buttons say after a click by the number of ``inner``."""
    main = f"{tag}[name='main']"
    index = {7: f"{main} >>> iframe >>> {inner}", 20: main, 21: f"{main} >>> iframe"}
    step = {"id": "elem_1", "description": "the one", "action": "click"}
    service = _Deep(page, [step], index=index, verdicts=[verdict])
    result = await service.call(index[7], element_index=7, **more)
    says = [
        await service.find(at).inner_text()
        for at in (f"{main} >>> iframe >>> #ping", f"{main} >>> #other")
    ]
    return service, result, says


@pytest.mark.parametrize(
    "path, tag, text",
    [
        ("/deep", "frame", "Ping"),
        ("/deep-iframe", "iframe", "Ping"),
        ("/deep-iframe", "iframe", None),
        ("/deep-twin", "iframe", "Ping"),  # the words stand on the button around its frame too
    ],
)
async def test_a_number_in_a_frame_of_a_frame_is_the_element_there(path, tag, text):
    """j02, 30 Dec 2026: refused, "a frame inside a frame is not supported"; the model gave up."""
    async with _pages(path) as page:
        other = await page.frame_locator(f"{tag}[name='main']").locator("#other").inner_text()
        more = {"expected_text": text} if text else {}
        _, result, says = await _two_frames_down(page, tag, **more)
        assert shipped(result) == f'{tag}[name="main"] >>> iframe >> nth=0 >>> #ping', result.error
        assert says == ["In done", other]


async def test_the_words_of_another_button_do_not_move_it():
    """An icon two frames down is numbered; its label is the text of a button around its frame."""
    async with _pages("/deep-icon") as page:
        service, result, says = await _two_frames_down(page, "iframe", expected_text="Close")
        assert shipped(result) == 'iframe[name="main"] >>> iframe >> nth=0 >>> #ping'
        assert says == ["In done", "Close"] and service.asked[0]["id"] == "ping"


@pytest.mark.parametrize("text, verdict, asked", [("Ping", "mismatch", 1), ("Pong", "match", 0)])
async def test_other_words_or_the_checker_still_refuse_it(text, verdict, asked):
    async with _pages("/deep-iframe") as page:
        service, result, says = await _two_frames_down(
            page, "iframe", verdict=verdict, expected_text=text
        )
        assert not found(result) and len(service.asked) == asked
        assert says == ["Ping", "Other"]


async def test_a_box_around_a_frame_stays_in_its_own_frame():
    async with _pages("/deep-box") as page:
        index = {7: "iframe[name='main'] >>> #box", 20: "iframe[name='main']"}
        step = {"id": "elem_1", "description": "the one", "action": "click"}
        result = await _Deep(page, [step], index=index).call(index[7], element_index=7)
        assert shipped(result) == 'iframe[name="main"] >>> #box'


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
