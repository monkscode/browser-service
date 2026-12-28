"""An address that is one element until our own click on it (click_address.py), on local pages."""

import html as markup
from unittest.mock import AsyncMock, MagicMock

import pytest

from browser_service.agent import actions
from browser_service.agent.click_address import ClickAddresses
from tests.test_agent.page_service import Service, found, open_page

pytestmark = [pytest.mark.integration, pytest.mark.fixture]

ADD = "const b = document.createElement('button'); b.textContent = WORD; document.querySelector('.example').append(b)"
DELETE, SAME = ADD.replace("WORD", "'Delete'"), ADD.replace("WORD", "'Add Element'")
PAGE = '<div class=example><button onclick="JS">Add Element</button></div>'
BY_ROLE, BY_TEXT = 'role=button[name="Add Element"]', 'button:has-text("Add Element")'


def page_with(js):
    return PAGE.replace("JS", js)


def shipped(locator=".example button", *others, **more):
    entries = [{"locator": o, "unique": True, "valid": True, "stability": "stable"} for o in others]
    return {"best_locator": locator, "all_locators": entries, **more}


async def after_click(html, result, js=None, hide=lambda text: text, frame=None):
    """What replaces the address of the first button once we clicked it."""
    async with open_page(html) as page:
        addresses = ClickAddresses(hide)
        await addresses.before_click("elem_1", page, frame, result)
        await (page.frame_locator(frame) if frame else page).locator("button").first.click()
        if js:
            await page.evaluate(js)
        await addresses.count_again()
        await addresses.count_again()
        return addresses.answers.get("elem_1")


async def test_the_second_button_comes_with_the_click():
    answer = await after_click(page_with(DELETE), shipped())
    assert answer["best_locator"] == BY_ROLE and answer["stability"] == "stable"
    assert [e["locator"] for e in answer["all_locators"]] == [BY_ROLE]


async def test_what_the_finder_listed_comes_first_but_never_a_place():
    html = page_with(DELETE).replace("<button", "<button name=add")
    assert (await after_click(html, shipped(".example button", "[name=add]")))["best_locator"] == (
        "[name=add]"
    )
    place = "//button[1]"
    assert (await after_click(html, shipped(".example button", place)))["best_locator"] == BY_ROLE


@pytest.mark.parametrize(
    "js, more",
    [
        ("", {}),  # the page stays as it was
        ("this.remove()", {}),
        (f"{DELETE}; this.remove(); {DELETE}", {}),  # two, and the clicked one is gone
        (SAME, {}),  # nothing tells the two apart
        (DELETE, {"element_type": "collection"}),
        (f"this.textContent = 'More'; {DELETE}", {}),  # its name went with the click
    ],
    ids=["one", "gone", "replaced", "equal", "group", "renamed"],
)
async def test_the_address_stays(js, more):
    assert await after_click(page_with(js), {**shipped(), **more}) is None


async def test_another_address_that_was_two_before_the_click():
    """The test clicks for the first time on the page before it."""
    html = (
        page_with(f"{DELETE}; document.getElementById('x').remove()")
        + "<button id=x>Add Element</button>"
    )
    assert await after_click(html, shipped()) is None


async def test_another_document():
    async with open_page(page_with("")) as page:
        addresses = ClickAddresses(lambda text: text)
        await addresses.before_click("elem_1", page, None, shipped())
        await page.set_content(page_with("") * 2)
        await page.goto("about:blank")
        await addresses.count_again()
        assert addresses.answers == {}


async def test_a_change_that_comes_later_and_one_that_is_not_the_clicks():
    for close, changed in ((False, True), (True, False)):
        async with open_page(page_with("")) as page:
            addresses = ClickAddresses(lambda text: text)
            await addresses.before_click("elem_1", page, None, shipped())
            await page.click("button")
            await addresses.count_again()
            if close:
                addresses.close()  # our next element was found
            await page.evaluate(DELETE)
            await addresses.count_again()
            assert ("elem_1" in addresses.answers) is changed


async def test_only_a_click_on_the_element_counts():
    """Ours may have failed, and the page changed by itself."""
    async with open_page(page_with("")) as page:
        addresses = ClickAddresses(lambda text: text)
        await addresses.before_click("elem_1", page, None, shipped())
        await page.evaluate(DELETE)
        await addresses.count_again()
        assert addresses.answers == {}
        await page.get_by_text("Add Element").click()  # the agent does it
        await addresses.count_again()
        assert addresses.answers["elem_1"]["best_locator"] == BY_ROLE


async def test_a_click_on_what_took_its_place():
    moved = """() => { const box = document.querySelector('.example'); document.body.append(box.firstChild);
        box.innerHTML = '<button id=b>Remove</button>';
        b.onclick = () => box.insertAdjacentHTML('beforeend', '<button>Delete</button>'); }"""
    async with open_page(page_with("")) as page:
        addresses = ClickAddresses(lambda text: text)
        await addresses.before_click("elem_1", page, None, shipped())
        await page.evaluate(moved)
        await page.click(".example button")
        await addresses.count_again()
        assert addresses.answers == {}


async def test_a_pick_that_is_replaced():
    """What was laid over the old one's address goes with it, another element's stays."""
    async with open_page(page_with(DELETE)) as page:
        addresses = ClickAddresses(lambda text: text)
        addresses.answers["elem_0"] = {"best_locator": "#other"}
        await addresses.before_click("elem_1", page, None, shipped())
        await page.click("button")
        addresses.replaced("elem_0")
        await addresses.count_again()
        assert list(addresses.answers) == ["elem_1"]  # still looked at
        addresses.replaced("elem_1")
        assert addresses.answers == {}

        await page.set_content(page_with(DELETE))
        await addresses.before_click("elem_1", page, None, shipped())
        await page.click("button")
        addresses.replaced("elem_1")
        await addresses.count_again()
        assert addresses.answers == {}


async def test_a_weak_pick_that_is_replaced_in_a_run(monkeypatch):
    """The second answer for the element ships as it is, without the other address of the first one."""
    real, weak = actions.find_unique_locator_action, [True]

    async def finder(*args, **more):
        result = await real(*args, **more)
        if weak:
            result |= {"best_locator": ".example button", "semantic_match": False}
        return result

    monkeypatch.setattr(actions, "find_unique_locator_action", finder)
    elements = [
        {"id": "elem_1", "action": "click", "description": "target button"},
        {"id": "elem_2", "action": "get_text", "description": "names"},
    ]
    html = page_with(DELETE).replace("<button", "<button id=a") + "<button id=real>Target</button>"
    async with open_page(html) as page:
        service = Service(page, elements, {5: "#a", 6: "#real"})
        assert found(await service.call("#a", element_index=5))
        weak.clear()
        assert found(await service.call("#real", element_index=6))
        await service.agent._pw_teardown()
        assert "elem_1" not in service.agent._own_steps


async def test_the_same_weak_pick_again_keeps_its_better_address(monkeypatch):
    """Our click opened a menu, that is closed again when the agent asks once more."""
    real = actions.find_unique_locator_action

    async def weak(*args, **more):
        return await real(*args, **more) | {
            "best_locator": ".example button",
            "semantic_match": False,
        }

    monkeypatch.setattr(actions, "find_unique_locator_action", weak)
    elements = [
        {"id": "elem_1", "action": "click", "description": "add button"},
        {"id": "elem_2", "action": "get_text", "description": "names"},
    ]
    async with open_page(page_with(DELETE)) as page:
        service = Service(page, elements, {5: "button"})
        assert found(await service.call("button", element_index=5))
        registry = service.agent.tools.registry
        registry.registry.actions["wait"].function = AsyncMock()
        await registry.execute_action("wait", {"seconds": 1}, browser_session=MagicMock())
        await page.get_by_text("Delete").evaluate("(e) => e.remove()")
        assert found(await service.call("button", element_index=5))
        await service.agent._pw_teardown()
        assert service.agent._own_steps["elem_1"]["best_locator"] == BY_ROLE


async def test_in_a_frame():
    html = (
        f'<button>Outer</button><iframe id=in srcdoc="{markup.escape(page_with(DELETE))}"></iframe>'
    )
    answer = await after_click(html, shipped("#in >>> .example button"), frame="#in")
    assert answer["best_locator"] == f"#in >>> {BY_ROLE}"


async def test_a_secret_in_its_name():
    hide = lambda text: text.replace("Element", "*")  # noqa: E731
    assert await after_click(page_with(DELETE), shipped(), hide=hide) is None


async def test_a_link_and_an_input():
    link = page_with("").replace("<button onclick", "<a href='#x' onclick").replace("/button", "/a")
    for html, name in (
        (link, 'role=link[name="Add Element"]'),
        ("<p class=example><input type=button value='Add Element'></p>", BY_ROLE),
    ):
        async with open_page(html) as page:
            addresses = ClickAddresses(lambda text: text)
            await addresses.before_click("elem_1", page, None, shipped(".example > *"))
            await page.click(".example > *")
            await page.evaluate(DELETE)
            await addresses.count_again()
            assert addresses.answers["elem_1"]["best_locator"] == name
