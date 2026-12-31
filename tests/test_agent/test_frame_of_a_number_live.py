"""The frame of a numbered element is the one browser-use's own tree has it in, whatever lies over its middle, and a frame
without a name goes by its place in its own document (the review of pull request 123, points 1 and 2).

``_Tree`` gives the nodes the parents browser-use gives them; test_live_frames.py proves that shape with the real one.
test_frameset_by_number_live.py holds the same questions for nodes whose parents say nothing.

    pytest tests/test_agent/test_frame_of_a_number_live.py -m integration
"""

from types import SimpleNamespace

import pytest

from tests.test_agent.page_service import _NODE_JS, Node, Service, found, open_page, shipped

pytestmark = pytest.mark.integration

OVER = "position:absolute;left:0;top:0;width:500px;height:200px"
FIELD = "<input id=who placeholder='{}' style='position:absolute;left:40px;top:40px;width:300px;height:40px'>"
PING = "<button id=ping onclick=\"this.textContent='{0} done'\">Ping</button>"
WIDE = "<iframe {} width=700 height=500 src={}></iframe>"
PAGES = {
    # a frame with a field at the same path lies over the field
    "/cover": f"{FIELD.format('Your name')}<iframe style='{OVER}' src=/advert></iframe>",
    "/advert": FIELD.format("Advert"),
    "/cover-in": WIDE.format("name=main", "/cover"),
    # an unnamed frame behind one that holds a frame, with and without a frame nobody sees before them
    "/places": WIDE.format("name=one", "/host") + WIDE.format("", "/right"),
    "/places-three": WIDE.format("", "/host") * 2 + WIDE.format("", "/right"),
    "/places-hidden": f"<iframe style=display:none src=/left></iframe>{WIDE.format('', '/host')}{WIDE.format('', '/right')}",
    "/twins": WIDE.format("id=app", "/left") + WIDE.format("id=app", "/right"),
    "/host": f"<button id=other>Other</button><br>{WIDE.format('', '/in')}",
    "/left": PING.format("Left"),
    "/right": PING.format("Right"),
    "/in": PING.format("In"),
    "/full": WIDE.format("", "/all"),
    "/full-in": WIDE.format("", "/full"),
    "/all": PING.format("Full").replace("id=ping", "id=ping style=position:absolute;inset:0"),
}


class _Tree(Service):
    """A service whose nodes stand in a tree like browser-use's: a document's parent is the frame it is shown in."""

    turned = False  # the map lists the frames last to first

    def find(self, selector):
        *frames, inner = selector.split(" >>> ")
        root = self.page
        for frame in frames:
            root = root.frame_locator(frame)
        return root.locator(inner).first

    async def _node(self, handle, document):
        box = await handle.bounding_box() or dict.fromkeys(("x", "y", "width", "height"), 0)
        node = Node(handle, await handle.evaluate(_NODE_JS), box)
        node.parent_node, node.shadow_roots = document, None
        document.children_nodes.append(node)
        return node

    async def _document(self, frame, around, frames, documents):
        document = SimpleNamespace(
            node_name="#document", parent_node=around, children_nodes=[], shadow_roots=None
        )
        documents.append((frame, document))
        for handle in await frame.query_selector_all("iframe, frame"):
            node = await self._node(handle, document)
            frames.append(node)
            inner = await handle.content_frame()
            node.content_document = await self._document(inner, node, frames, documents)
        return document

    async def _selector_map(self):
        frames, documents = [], []
        await self._document(self.page.main_frame, None, frames, documents)
        seen = [frame for frame in frames if frame.absolute_position.width]
        out = {100 + i: f for i, f in enumerate(reversed(seen) if self.turned else seen)}
        for number, selector in self.index.items():
            handle = await self.find(selector).element_handle()
            home = await handle.owner_frame()
            document = next(d for frame, d in documents if frame == home)
            same = [f for f in document.children_nodes if f in frames]
            same = [f for f in same if await handle.evaluate("(a, b) => a === b", f.handle)]
            out[number] = same[0] if same else await self._node(handle, document)
        return out


async def _on(page, path):
    async def serve(route):
        body = PAGES["/" + route.request.url.split("/", 3)[3]]
        await route.fulfill(body=f"<html><body>{body}</body></html>", content_type="text/html")

    await page.route("http://frames.test/**", serve)
    await page.goto(f"http://frames.test{path}", wait_until="load")


def _step(page, turned, at=None, action="click", **more):
    step = {"id": "elem_1", "description": "the one", "action": action, **more}
    service = _Tree(page, [step], index={7: at} if at else {})
    service.turned = turned
    return service


both_ways = pytest.mark.parametrize("turned", [False, True], ids=["in-order", "turned"])


@both_ways
@pytest.mark.parametrize("path, frame", [("/cover", ""), ("/cover-in", "iframe[name='main'] >>> ")])
async def test_a_frame_over_a_numbered_field_does_not_take_it(path, frame, turned):
    async with open_page() as page:
        await _on(page, path)
        at = f"{frame}#who"
        service = _step(page, turned, at, "input", value="Ann")
        result = await service.call(at, element_index=7, expected_text="Your name")
        assert found(result), result.error
        assert shipped(result).startswith('iframe[name="main"] >>> ' if frame else "")
        assert shipped(result).count(">>>") == frame.count(">>>")
        fields = [service.find(at), service.find(f"{frame}iframe >>> #who")]
        assert [await field.input_value() for field in fields] == ["Ann", ""]


@both_ways
@pytest.mark.parametrize("path", ["/cover", "/cover-in"])
async def test_the_field_in_the_frame_on_top_is_still_found_by_its_number(path, turned):
    async with open_page() as page:
        await _on(page, path)
        frame = "iframe[name='main'] >>> " if path == "/cover-in" else ""
        at = f"{frame}iframe >>> #who"
        service = _step(page, turned, at, "input", value="Ann")
        result = await service.call(at, element_index=7, expected_text="Advert")
        assert found(result), result.error
        fields = [service.find(f"{frame}#who"), service.find(at)]
        assert [await field.input_value() for field in fields] == ["", "Ann"]


@both_ways
@pytest.mark.parametrize("by_number", [True, False], ids=["number", "point"])
@pytest.mark.parametrize(
    "path, frame",
    [
        ("/places", "iframe >> nth=1"),
        ("/places-three", "iframe >> nth=2"),
        ("/places-hidden", "iframe >> nth=2"),
        ("/twins", "iframe >> nth=1"),
    ],
)
async def test_a_frame_goes_by_its_place_in_its_own_document(path, frame, by_number, turned):
    async with open_page() as page:
        await _on(page, path)
        at = f"{frame} >>> #ping"
        service = _step(page, turned, at)
        more = {"element_index": 7} if by_number else {}
        result = await service.call(at, expected_text="Ping", **more)
        assert shipped(result) == at, result.error
        assert await service.find(at).inner_text() == "Right done"


@both_ways
async def test_a_number_in_a_frame_of_a_frame(turned):
    async with open_page() as page:
        await _on(page, "/places-hidden")
        at = "iframe >> nth=1 >>> iframe >>> #ping"
        result = await _step(page, turned, at).call(at, element_index=7, expected_text="Ping")
        assert shipped(result) == "iframe >> nth=1 >>> iframe >> nth=0 >>> #ping", result.error


@both_ways
@pytest.mark.parametrize("path, frame", [("/full", "iframe"), ("/full-in", "iframe >>> iframe")])
async def test_the_number_of_a_frame_means_what_is_in_it(path, frame, turned):
    """The model has no number for the button itself: it sends that of the frame around it."""
    async with open_page() as page:
        await _on(page, path)
        service = _step(page, turned, frame)
        result = await service.call(frame, element_index=7, expected_text="Ping")
        assert found(result), result.error
        assert await service.find(f"{frame} >>> #ping").inner_text() == "Full done"
