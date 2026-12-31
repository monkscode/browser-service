"""A group leaves out what a filter hid (runs c2e34c23: 9 rows counted where the page showed 2, and 82564e59: 1261 names
read where it showed 4). A filter that hides rows by a class or a style leaves them in the page, and the address
matched them. What nobody proved to be filtered stays in the group: a closed menu, a tab that is not open, a list
folded on purpose.

Everything runs through the registered action on real pages.

    pytest tests/test_agent/test_shown_group_live.py -m integration
"""

import pytest

from browser_service.locators import group_scope
from tests.test_agent.page_service import Service, found, open_page, shipped

pytestmark = pytest.mark.integration

NAMES = ("Bulbasaur", "Mew", "Mewtwo", "Pikachu", "Ditto")
HIDE = {
    "style": "row.style.display = off ? 'none' : ''",
    "class": "row.classList.toggle('gone', off)",
    "attribute": "row.hidden = off",
    "visibility": "row.style.visibility = off ? 'collapse' : ''",
}
VISIBLE = " >> visible=true"


def _table(hide="style", names=NAMES, more="", rows=None):
    rows = rows or "".join(
        f"<tr><td class=name><a href=#>{n}</a></td><td>5</td></tr>" for n in names
    )
    return (
        "<style>.gone{display:none} td{padding:6px}</style><input id=q placeholder=Filter>"
        f"<table class=dex><thead><tr><th>Name</th><th>HP</th></tr></thead><tbody>{rows}</tbody></table>{more}"
        "<script>q.addEventListener('input', () => { for (const row of document.querySelectorAll('.dex tbody tr'))"
        f" {{ const off = !row.textContent.toLowerCase().includes(q.value.toLowerCase()); {HIDE[hide]}; }} }})</script>"
    )


async def _filtered(page, address, at, words="names in the table", typed="Mew", **step):
    """Type into the filter, then ask for the group: the call's result."""
    steps = [
        {"id": "elem_1", "action": "input", "description": "filter box", "value": typed},
        {"id": "elem_2", "action": "get_text", "description": words, "group": True, **step},
    ]
    service = Service(page, steps, index={3: "#q", 5: at})
    assert found(await service.call("#q", element_index=3))
    return await service.call(
        at, "elem_2", element_index=5, candidate_locator=address, is_collection=True
    )


async def _ask(page, address, at, words="items of the list", **step):
    """The group, with nothing done before."""
    element = {"id": "elem_1", "action": "get_text", "description": words, "group": True, **step}
    service = Service(page, [element], index={5: at})
    return await service.call(at, element_index=5, candidate_locator=address, is_collection=True)


# --- what a filter hid is left out ---


@pytest.mark.parametrize("hide", HIDE)
@pytest.mark.parametrize("expects", [None, 2, 3], ids=["no-number", "its-number", "another"])
async def test_the_rows_our_filter_hid_are_left_out(hide, expects):
    async with open_page(_table(hide)) as page:
        step = {"expects_count": expects} if expects else {}
        shown = ".name a >> visible=true"
        result = await _filtered(page, ".name a", f"{shown} >> nth=0", **step)
        assert shipped(result) == f".name a{VISIBLE}"
        assert await page.locator(shipped(result)).all_inner_texts() == ["Mew", "Mewtwo"]
        assert result.metadata["count"] == 2 and result.metadata["visibility_filtered"] is True
        assert result.metadata.get("page_count") == (2 if expects == 3 else None)


async def test_the_number_the_test_counts_needs_no_action_before():
    """A page that opens filtered: 2 of 5 shown, and the test counts 2."""
    rows = "".join(f"<li class=row{' hidden' * (i > 1)}>{n}</li>" for i, n in enumerate(NAMES))
    async with open_page(f"<ul class=dex>{rows}</ul>") as page:
        result = await _ask(page, "ul.dex > li", "li", expects_count=2, locate_only=True)
        assert shipped(result) == f"ul.dex > li{VISIBLE}"
        assert "page_count" not in result.metadata


async def test_two_filters_one_after_the_other():
    async with open_page(_table()) as page:
        steps = [
            {"id": "elem_1", "action": "input", "description": "filter box", "value": "Mew"},
            {
                "id": "elem_2",
                "action": "input",
                "description": "filter box again",
                "value": "Ditto",
            },
            {"id": "elem_3", "action": "get_text", "description": "names", "group": True},
        ]
        service = Service(page, steps, index={3: "#q", 5: ".name a >> visible=true >> nth=0"})
        for element in ("elem_1", "elem_2"):
            await service.call("#q", element, element_index=3)
        at = ".name a >> visible=true >> nth=0"
        call = {"element_index": 5, "candidate_locator": ".name a", "is_collection": True}
        result = await service.call(at, "elem_3", **call)
        assert await page.locator(shipped(result)).all_inner_texts() == ["Ditto"]


async def test_in_a_frame_the_number_tells():
    rows = "".join(f"<li{' hidden' * (i > 1)}>{n}</li>" for i, n in enumerate(NAMES))
    html = f"<iframe id=app width=800 height=400 srcdoc='<ul class=dex>{rows}</ul>'></iframe>"
    async with open_page(html) as page:
        element = {"id": "elem_1", "action": "get_text", "description": "items", "group": True}
        at = "iframe#app >>> li"
        service = Service(page, [{**element, "expects_count": 2}], index={1: "iframe", 5: at})
        result = await service.call(at, element_index=5, is_collection=True)
        frame, _, inner = shipped(result).rpartition(" >>> ")
        assert inner.endswith(VISIBLE)
        assert await page.frame_locator(frame).locator(inner).count() == 2


# --- everything else stays in the group ---


async def test_nothing_hidden_nothing_changes():
    async with open_page(_table(names=("Bulbasaur", "Pikachu"))) as page:
        result = await _filtered(page, ".name a", ".name a", typed="u", expects_count=5)
        assert shipped(result) == ".name a"
        assert shipped(await _ask(page, ".name a", ".name a")) == ".name a"


FOLDED = "<ul class=spec>{}</ul><button>Show more</button>".format(
    "".join(f"<li{' style=display:none' * (i > 1)}>{n}</li>" for i, n in enumerate(NAMES))
)
TABS = (
    "<div class=panel><p class=line>Red</p><p class=line>Blue</p></div>"
    "<div class=panel style=display:none><p class=line>Tan</p></div>"
)
MENU = "<ul class=menu><li class=entry>Shoes<ul style=display:none><li class=entry>Red</li></ul></li><li class=entry>Bags</li></ul>"


@pytest.mark.parametrize(
    "html, address, at",
    [
        (FOLDED, ".spec > li", ".spec li"),
        (TABS, "p.line", "p.line"),
        (MENU, "li.entry", ".menu > li"),
    ],
    ids=["folded-list", "closed-tab", "closed-menu"],
)
@pytest.mark.parametrize("typed", [False, True], ids=["nothing-done", "after-a-filter"])
@pytest.mark.parametrize("all_of_them", [False, True], ids=["no-number", "counts-all"])
async def test_what_was_hidden_before_stays_in_the_group(html, address, at, typed, all_of_them):
    async with open_page(_table(more=html)) as page:
        step = {"expects_count": await page.locator(address).count()} if all_of_them else {}
        ask = _filtered if typed else _ask
        assert shipped(await ask(page, address, at, words="all items", **step)) == address


async def test_a_group_that_is_hidden_as_a_whole_stays():
    async with open_page(_table(more=f"<div hidden>{TABS}</div>")) as page:
        element = {"id": "elem_1", "action": "get_text", "description": "lines", "group": True}
        service = Service(page, [{**element, "locate_only": True}])
        result = await service.call((600, 500), candidate_locator="p.line", is_collection=True)
        assert shipped(result) in (None, "p.line")


DRAFTS = "<ul class=mail>{}</ul>".format(
    "".join(
        f"<li class='{'off' if i > 1 else 'on'}' style='{'visibility:hidden;' * (i == 2)}color:red'>{n}</li>"
        for i, n in enumerate(NAMES)
    )
)


@pytest.mark.parametrize(
    "change",
    ["row.style.color = 'blue'", "row.classList.toggle('new')"],
    ids=["another-colour", "another-class"],
)
async def test_what_was_hidden_all_along_stays_whatever_else_changes(change):
    """The page's own styles hide three rows, one by its style and all three by a class. Our typing changes only their
    colour or gives them one more class: that is no proof that it hid them."""
    more = (
        f"<style>.off{{visibility:hidden}}</style>{DRAFTS}<script>q.addEventListener('input', () => {{"
        f" for (const row of document.querySelectorAll('.mail li')) {change}; }})</script>"
    )
    async with open_page(_table(more=more)) as page:
        assert shipped(await _filtered(page, ".mail > li", ".mail li", words="all mails")) == (
            ".mail > li"
        )


async def test_a_class_of_the_table_that_hides_its_rows_is_a_filter_too():
    """The hidden rows keep their own class and style, but they were seen before our typing."""
    rows = "".join(f"<li class={'mew' if 'Mew' in n else 'rest'}>{n}</li>" for n in NAMES)
    html = (
        f"<style>.few .rest{{display:none}}</style><input id=q><ul class=dex>{rows}</ul>"
        "<script>q.addEventListener('input', () => document.querySelector('.dex').classList.add('few'))</script>"
    )
    async with open_page(html) as page:
        result = await _filtered(page, ".dex > li", ".dex .mew", words="names in the list")
        assert await page.locator(shipped(result)).all_inner_texts() == ["Mew", "Mewtwo"]


async def test_a_look_that_fails_keeps_what_was_seen_before(monkeypatch):
    async with open_page(_table()) as page:

        async def move():
            monkeypatch.setattr(group_scope, "_KEEP_SHOWN_JS", "() => { throw Error('busy') }")

        result = await _then(page, move, back=True)
        assert shipped(result) == f".name a{VISIBLE}" and result.metadata["count"] == 2


async def _then(page, move, back=None):
    """Type into the filter, let ``move`` happen, type again when ``back``: the answer for the names."""
    name = ".name a >> visible=true >> nth=0"
    steps = [
        {"id": f"elem_{i}", "action": "input", "description": "filter box", "value": "Mew"}
        for i in (1, 2)
    ]
    steps.append({"id": "elem_3", "action": "get_text", "description": "names", "group": True})
    service = Service(page, steps, index={3: "#q", 5: name})
    await service.call("#q", "elem_1", element_index=3)
    await move()
    if back:
        await service.call("#q", "elem_2", element_index=3)
    call = {"element_index": 5, "candidate_locator": ".name a", "is_collection": True}
    return await service.call(name, "elem_3", **call)


CLOSED = "".join(
    f"<tr{' style=display:none' * (i > 1)}><td class=name><a href=#>{n}</a></td><td>5</td></tr>"
    for i, n in enumerate(NAMES)
)


@pytest.mark.parametrize("back", [False, True], ids=["one-action", "an-action-in-the-new-page"])
@pytest.mark.parametrize("way", ["same-address", "another-address"])
async def test_a_page_before_this_one_proves_nothing(way, back):
    """The first page shows all five names. The next one, on the same address or not, opens with three of them folded:
    nobody filtered them there."""
    pages = [_table(), _table("class", rows=CLOSED)]
    async with open_page() as page:

        async def serve(route):
            await route.fulfill(body=pages.pop(0), content_type="text/html")

        await page.route("http://shop.test/**", serve)
        await page.goto("http://shop.test/list")

        async def move():
            if way == "same-address":
                await page.reload()
            else:
                await page.goto("http://shop.test/archive")

        assert shipped(await _then(page, move, back)) == ".name a"


async def test_a_new_address_without_a_new_page_keeps_the_proof():
    async with open_page(url="about:blank") as page:
        await page.route(
            "http://shop.test/**", lambda r: r.fulfill(body=_table(), content_type="text/html")
        )
        await page.goto("http://shop.test/list")
        result = await _then(page, lambda: page.evaluate("history.pushState(0, '', '/mew')"))
        assert await page.locator(shipped(result)).all_inner_texts() == ["Mew", "Mewtwo"]


async def test_an_item_without_a_height_is_seen_by_the_user():
    """What floats in it is shown, though Playwright calls it hidden: `visible=true` would lose it."""
    rows = "".join(
        f"<p class=line{' hidden' * (i > 1)}><b style=float:left>{n}</b></p>"
        for i, n in enumerate(NAMES)
    )
    async with open_page(f"<p class=line>Ann</p>{rows}") as page:
        result = await _ask(page, "p.line", "p.line", expects_count=3)
        assert shipped(result) == "p.line"


async def test_one_element_is_never_filtered():
    async with open_page(_table()) as page:
        element = {
            "id": "elem_1",
            "action": "get_text",
            "description": "first name",
            "group": False,
        }
        service = Service(page, [element], index={5: ".name a"})
        result = await service.call(".name a", element_index=5, expected_text="Bulbasaur")
        assert not shipped(result).endswith(VISIBLE)
