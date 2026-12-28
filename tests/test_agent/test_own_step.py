"""What of the agent's own doing after our typing is a step of the test (own_step.py), on local pages.

Real: the page, the finder, the proof. The agent's actions are Playwright's. Whole runs: test_live_own_step.py.
"""

import html as markup
import logging

import pytest

from browser_service.agent import own_step
from browser_service.agent.own_step import OwnSteps
from browser_service.locators.click_target import ELEMENT_DATA_JS
from tests.test_agent.page_service import open_page

pytestmark = [pytest.mark.integration, pytest.mark.fixture]

LIST = "<ul id=list><li>Blue shirt</li><li>Red cap</li></ul>"
SHOW = "document.getElementById('list').innerHTML = '<li>Green dress</li>'"
GO = f'<button id=go onclick="{SHOW}">Search</button>'
# In a form of its own Enter would press a submit button by itself: this one is none, and the form sends nothing.
FORM = f"<form onsubmit='return false'><p><input id=q></p><p>{GO.replace('<button', '<button type=button')}</p></form>"
PLAIN = f"<main><div><input id=q>{GO}</div>{LIST}</main>"
SPECS = {
    "elem_1": {"action": "input", "then": ["press Enter"]},
    "elem_2": {"action": "get_text", "then": []},
}
NO_ENTER = {**SPECS, "elem_1": {"action": "input", "then": []}}


@pytest.fixture(autouse=True)
def no_settling(monkeypatch):
    monkeypatch.setattr(own_step, "_SETTLE_S", 0)


class Agent:
    """One run: our typing into #q, the agent's own acts, the next element. ``frame``: the one #q is in."""

    def __init__(self, page, specs=None, hide=lambda text: text, frame=None):
        self.page, self.frame, self.own = page, frame, OwnSteps(specs or SPECS, hide)
        self.root = page.frame_locator(frame) if frame else page

    async def type(self, field="#q"):
        await self.own.about_to_type("elem_1", self.page, self.frame)
        await self.root.locator(field).fill("dress")
        await self.own.typed("elem_1", self.page, field, self.frame)

    async def enter(self):
        await self.own.before("send_keys", {"keys": "Enter"}, None)
        await self.page.keyboard.press("Enter")
        await self.own.after("send_keys")

    async def click(self, selector="#go", frame=None):
        async def control(_):
            element = await self.root.locator(selector).element_handle()
            box = await element.bounding_box()
            centre = (int(box["x"] + box["width"] / 2), int(box["y"] + box["height"] / 2))
            return await element.evaluate(ELEMENT_DATA_JS), centre, frame or self.frame

        await self.own.before("click", {"index": 5}, control)
        await self.root.locator(selector).click()
        await self.page.wait_for_timeout(100)
        await self.own.after("click")

    async def next(self, locator="#list li >> nth=0", element_id="elem_2", frame=None):
        await self.own.looked_for(element_id)
        await self.own.found(element_id, self.page, locator, frame or self.frame)
        return (await self.own.answers()).get("elem_1", {})


async def searched(html, specs=None, selector="#go", enter=True, **more):
    async with open_page(html) as page:
        agent = Agent(page, specs, **more)
        await agent.type()
        if enter:
            await agent.enter()
        await agent.click(selector)
        return await agent.next()


def around(field_and_button):
    return f"<main>{field_and_button}{LIST}</main>"


@pytest.mark.parametrize(
    "html",
    [
        PLAIN,
        around(f"<h2>Search</h2>{FORM}"),
        around(
            f'<div><input id=q><span><input type=button id=go value=Go onclick="{SHOW}"></span></div>'
        ),
        around(
            f'<div><input id=q><span id=go role=button tabindex=0 onclick="{SHOW}">Go</span></div>'
        ),
        f"<nav><button>Menu</button></nav>{around(f'<div><input id=q>{GO}</div>')}",
        # fewer rows, nothing new, the button stays: a search all the same
        around(
            "<div><input id=q><button id=go onclick=\"document.querySelector('li').remove()\">Go</button></div>"
        ),
        FORM + LIST,
    ],
    ids=["plain", "form", "input", "role", "menu-elsewhere", "fewer", "form-in-body"],
)
async def test_the_fields_own_button(html):
    step = (await searched(html))["own_step"]
    assert (step["action"], step["instead_of"]) == ("click", "press Enter")
    assert step["best_locator"] in ("#go", "id=go", "css=#go")


@pytest.mark.parametrize(
    "html",
    [
        around(f"<div><input id=q><div role=dialog>{GO}</div></div>"),
        around(f"<div><input id=q><aside>{GO}</aside></div>"),
        f"<div><input id=q></div><nav><a href=#>Home</a></nav>{GO}{LIST}",
        f"<input id=q>{GO}{LIST}",  # nothing holds the two but the page
        around(f"<div><input id=q><nav><a href=#>Home</a></nav>{GO}</div>"),
        around(FORM.replace("type=button", "type=reset")),
        PLAIN.replace("<button", "<button aria-haspopup=menu"),
        PLAIN.replace("<button", "<button aria-expanded=false"),
        PLAIN.replace("<button", "<button aria-pressed=false"),
        PLAIN.replace("<button", "<a href=#x").replace("</button>", "</a>"),
        # it only closes something: a notice goes, and its button with it
        around(
            "<div><input id=q><p>Notice <button id=go onclick='this.parentNode.remove()'>Fine</button></p></div>"
        ),
    ],
    ids=[
        "dialog",
        "aside",
        "elsewhere",
        "body",
        "whole-page",
        "reset",
        "menu",
        "opener",
        "switch",
        "link",
        "closes",
    ],
)
async def test_what_is_not_the_fields_button(html):
    answer = await searched(html)
    assert "own_step" not in answer and answer["idle_enter"] is True


OTHER = "<h2>Offers</h2><p id=c>Cart 0</p><button id=go onclick=\"c.textContent = 'Cart 1'\">Add</button>"
ROOT = f"<div id=app><p><input id=q></p><p>We use cookies {GO.replace('Search', 'Accept')}</p>{LIST}</div>"


@pytest.mark.parametrize(
    "html",
    [
        f"<main><section><input id=q></section><section>{OTHER}</section>{LIST}</main>",
        ROOT,
        ROOT.replace("<div id=app>", "<main>").replace("</div>", "</main>"),
        # beside the field, but the list the test reads stays as it was
        around(
            "<div><input id=q><button id=go onclick=\"this.after('Listening')\">Mic</button></div>"
        ),
    ],
    ids=["another-section", "one-div-page", "main-only", "list-stays"],
)
async def test_a_click_that_did_something_else(html):
    assert await searched(html) == {"idle_enter": True}


async def test_results_that_come_after_the_typing():
    late = f'<input id=q oninput="setTimeout(() => {{ {SHOW} }}, 200)">'
    async with open_page(PLAIN.replace("<input id=q>", late)) as page:
        agent = Agent(page)
        await agent.type()
        await page.wait_for_timeout(400)
        await agent.enter()
        assert await agent.next() == {}


async def test_enter_is_not_called_idle_too_early(monkeypatch):
    monkeypatch.setattr(own_step, "_SETTLE_S", 1)
    for wait, answer in ((0, {}), (1100, {"idle_enter": True})):
        async with open_page(PLAIN) as page:
            agent = Agent(page)
            await agent.type()
            await agent.enter()
            await page.wait_for_timeout(wait)
            assert await agent.next() == answer


async def test_a_page_that_answers_while_the_next_element_is_searched():
    async with open_page(PLAIN) as page:
        agent = Agent(page)
        await agent.type()
        await agent.enter()
        await agent.own.looked_for("elem_2")
        await page.evaluate(SHOW)
        assert await agent.next() == {}


async def test_a_page_that_moves_by_itself():
    clock = "<p id=t></p><script>setInterval(() => t.textContent = performance.now(), 5)</script>"
    assert await searched(PLAIN + clock) == {}


async def test_a_button_in_a_frame_the_field_is_not_in():
    async with open_page(PLAIN) as page:
        agent = Agent(page)
        await agent.type()
        await agent.enter()
        await agent.click(frame="#other")
        assert await agent.next() == {"idle_enter": True}


async def test_a_secret_in_the_address():
    assert "own_step" not in await searched(PLAIN, hide=lambda text: text.replace("go", "*"))


@pytest.mark.parametrize(
    "button",
    [
        GO.replace("Search", "Search as hunter2-x"),
        GO.replace("<button", "<button title='Go on as hunter2-x'"),
        GO.replace("Search", "<i aria-label='hunter2-x'>Go</i>"),
    ],
    ids=["text", "title", "inside"],
)
async def test_a_button_that_shows_a_secret_is_not_looked_for(button, caplog):
    """The finder logs the texts it is given."""
    caplog.set_level(logging.DEBUG)
    page_html = PLAIN.replace(GO, button)
    answer = await searched(page_html, hide=lambda text: "" if "hunter2" in text else text)
    assert answer == {"idle_enter": True}
    assert "hunter2" not in caplog.text


STILL = "<iframe name=box srcdoc='<p>Nothing yet</p>'></iframe>"


async def test_a_form_that_answers_in_another_frame():
    """Its Enter works, and the page around the frame is as it was."""
    send = "<form action='http://shop.test/answer' target=box><input id=q name=q></form>"
    async with open_page(around(send) + STILL) as page:
        await page.route("**/answer*", lambda route: route.fulfill(body="2 dresses"))
        agent = Agent(page)
        await agent.type()
        await agent.enter()
        await page.frame_locator("iframe").get_by_text("2 dresses").wait_for()
        assert await agent.next() == {}


async def test_a_frame_that_is_still_and_one_that_cannot_be_read(monkeypatch):
    for seconds, answer in ((0.7, {"idle_enter": True}), (0, {})):
        monkeypatch.setattr(own_step, "_FRAME_S", seconds)
        async with open_page(PLAIN + STILL) as page:
            agent = Agent(page)
            await agent.type()
            await agent.enter()
            assert await agent.next() == answer


async def test_an_advert_that_moves_takes_no_step_away():
    ad = "<iframe srcdoc='<p id=t></p><script>setInterval(() => t.textContent = performance.now(), 5)</script>'></iframe>"
    assert "own_step" in await searched(PLAIN + ad)


@pytest.mark.parametrize("clicks", [1, 2])
async def test_a_late_answer_after_a_click_elsewhere(clicks):
    """Nobody knows any more that Enter did nothing."""
    noise = "<h1 onclick=\"this.textContent += '!'\">Shop</h1>"
    for late, answer in ((False, {"idle_enter": True}), (True, {})):
        async with open_page(PLAIN.replace("<div>", f"{noise}<div>")) as page:
            agent = Agent(page)
            await agent.type()
            await agent.enter()
            for _ in range(clicks):
                await agent.click("h1")
            if late:
                await agent.own.before("wait", {"seconds": 3}, None)
                await page.evaluate(SHOW)
                await agent.own.after("wait")
            assert await agent.next() == answer


MIC = "<button id=mic onclick=\"this.after('Listening')\">Mic</button>"


@pytest.mark.parametrize(
    "button, read, added",
    [
        ("#go", "#list li >> nth=0", True),
        ("#mic", "#list li >> nth=0", False),
        ("#mic", "#list li:visible >> nth=0", False),  # not an address the browser itself knows
        ("#go", "#list li:visible >> nth=0", True),
    ],
)
async def test_a_read_in_the_frame_of_the_field(button, read, added):
    inner = around(f"<div><input id=q>{MIC}{GO}</div>")
    async with open_page(f'<iframe id=inner srcdoc="{markup.escape(inner)}"></iframe>') as page:
        agent = Agent(page, frame="#inner")
        await agent.type()
        await agent.enter()
        await agent.click(button)
        assert ("own_step" in await agent.next(f"#inner >>> {read}")) is added


@pytest.mark.parametrize("specs, enter", [(SPECS, True), (NO_ENTER, False)])
async def test_a_read_in_a_frame_nobody_looked_at_before(specs, enter):
    async with open_page(PLAIN + STILL) as page:
        agent = Agent(page, specs)
        await agent.type()
        if enter:
            await agent.enter()
        await agent.click()
        assert "own_step" not in await agent.next("iframe >>> p", frame="iframe")


async def test_enter_that_presses_the_button_itself():
    assert await searched(around(FORM.replace(" type=button", ""))) == {}


async def test_enter_in_another_element():
    async with open_page(PLAIN + "<input id=other>") as page:
        agent = Agent(page)
        await agent.type()
        await page.focus("#other")
        await agent.enter()
        await agent.click()
        assert await agent.next() == {}


async def test_a_click_elsewhere_that_does_nothing_comes_first():
    """Forgotten when the page is as it was; else nobody knows which of the two the test needs."""
    for noise, added in (("", True), (" onclick=\"this.textContent = 'Shop 2'\"", False)):
        async with open_page(PLAIN.replace("<div>", f"<h1{noise}>Shop</h1><div>")) as page:
            agent = Agent(page)
            await agent.type()
            await agent.enter()
            await agent.click("h1")
            await agent.click()
            assert ("own_step" in await agent.next()) is added


async def test_a_click_and_never_the_plans_enter():
    assert await searched(PLAIN, enter=False) == {}


async def test_a_second_enter_that_does_nothing_either():
    async with open_page(PLAIN) as page:
        agent = Agent(page)
        await agent.type()
        await agent.enter()
        await agent.enter()
        await agent.click()
        assert "own_step" in await agent.next()


async def test_the_page_goes_away():
    async with open_page(PLAIN) as page:
        agent = Agent(page)
        await agent.type()
        await agent.enter()
        await page.close()
        await agent.own.before("click", {"index": 5}, None)
        assert await agent.next() == {}


@pytest.mark.parametrize(
    "then", [["press Tab"], ["press Enter", "go back"], ["click it again"]], ids=str
)
async def test_other_steps_after_the_typing(then):
    specs = {**SPECS, "elem_1": {"action": "input", "then": then}}
    assert await searched(PLAIN, specs) == {}


async def test_a_plan_without_the_sending():
    """The next element was not there, or showed another text."""
    step = (await searched(PLAIN, NO_ENTER, enter=False))["own_step"]
    assert step["before"] == "elem_2" and "instead_of" not in step


async def test_a_plan_without_the_sending_and_nothing_new_to_read():
    async with open_page(PLAIN + "<h1>Shop</h1>") as page:
        agent = Agent(page, NO_ENTER)
        await agent.type()
        await agent.click()
        assert await agent.next("h1") == {}


async def test_a_two_page_login():
    """The next step types: its field was not there before the button."""
    more = "document.querySelector('main').innerHTML = '<input id=pass>'"
    html = f'<main><div><input id=q><button id=go onclick="{more}">Next</button></div></main>'
    specs = {**NO_ENTER, "elem_2": {"action": "input", "then": []}}
    async with open_page(html) as page:
        agent = Agent(page, specs)
        await agent.type()
        await agent.click()
        assert "own_step" not in await agent.next("id=q >> nth=0")
    async with open_page(html.replace("<input id=pass>", "Hello <input id=pass>")) as page:
        agent = Agent(page, specs)
        await agent.type()
        await agent.click()
        assert (await agent.next("id=pass"))["own_step"]["before"] == "elem_2"
