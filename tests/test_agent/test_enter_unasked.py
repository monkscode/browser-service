"""The plan's Enter that the request never asked for (own_step.OwnSteps.send), on local pages.

Real: the page, the finder, the click. Whole runs: test_live_enter_unasked.py.
"""

import asyncio
import copy
import html as markup
import logging
from unittest.mock import MagicMock

import pytest

from browser_service.agent import own_step
from browser_service.agent.own_step import OwnSteps, _names_the_button, _site
from browser_service.prompts.workflow import build_workflow_prompt
from tests.test_agent.page_service import Service, found, open_page

pytestmark = [pytest.mark.integration, pytest.mark.fixture]

LIST = "<ul id=list><li>Blue shirt</li><li>Red cap</li><li>Red dress</li></ul>"
SHOW = "document.getElementById('list').innerHTML = '<li>Green dress</li>'"
GO = f'<button id=go type=button onclick="{SHOW}">Search</button>'
PLAIN = f"<main><div><input id=q>{GO}</div>{LIST}</main>"
FILTER = """<script>q.oninput = () => setTimeout(() => {
    for (const e of document.querySelectorAll('#list > *')) e.hidden = !e.textContent.includes(q.value);
}, WAIT)</script>"""
# A list of suggestions right below the field, as an autocomplete draws it.
SUGGEST = """<ul id=sug STYLE></ul><script>q.addEventListener('input', () => {
    sug.innerHTML = '<li>dress red</li><li>dress blue</li>'; sug.hidden = false; });
    q.onblur = () => setTimeout(() => sug.innerHTML = '', 50);</script>"""
BELOW = "style='position:absolute;top:30px;left:0;margin:0;background:white;width:300px'"
ENTER = {"action": "input", "value": "dress", "then": ["press Enter"], "enter_unasked": True}
READ = {"action": "get_text", "description": "product names", "then": []}
SPECS = {"elem_1": ENTER, "elem_2": READ}
NOTHING = {"own_step": {"action": "none", "instead_of": "press Enter"}}


def around(field_and_button):
    return f"<main>{field_and_button}{LIST}</main>"


@pytest.fixture(autouse=True)
def short(monkeypatch):
    monkeypatch.setattr(own_step, "_REACT_S", 0.5)
    monkeypatch.setattr(own_step, "_SENT_S", 0.8)
    monkeypatch.setattr(own_step, "_SETTLE_S", 0)


class Run:
    def __init__(self, page, specs=None, hide=lambda text: text, frame=None):
        self.page, self.frame = page, frame
        self.own = OwnSteps(copy.deepcopy(specs or SPECS), hide)
        self.root = page.frame_locator(frame) if frame else page

    async def type(self, text="dress", field="#q"):
        """Our typing and what we do right behind it."""
        await self.own.about_to_type("elem_1", self.page, self.frame)
        await self.root.locator(field).fill(text)
        await self.own.typed("elem_1", self.page, field, self.frame)
        return await self.own.send("elem_1")

    async def enter(self):
        """The agent's Enter, and whether it was pressed: not when our click turns out to have done it."""
        if await self.own.before("send_keys", {"keys": "Enter"}, None):
            return False
        await self.page.keyboard.press("Enter")
        await self.own.after("send_keys")
        return True

    async def next(self, locator="#list li >> nth=0", element_id="elem_2"):
        await self.own.looked_for(element_id)
        await self.own.found(element_id, self.page, locator, self.frame)
        return (await self.own.answers()).get("elem_1", {})


async def sent(html, specs=None, **more):
    """(what we did, the answer) for a page with the field #q."""
    async with open_page(html) as page:
        run = Run(page, specs, **more)
        return await run.type(), await run.next()


async def clicked(html, address="#go", **more):
    done, answer = await sent(html, **more)
    assert done == "clicked", answer
    step = answer["own_step"]
    assert (step["action"], step["instead_of"]) == ("click", "press Enter")
    # the finder names a button that is still disabled by its role
    known = (
        address,
        address.replace("#", "id="),
        'role=button[name="Search"]',
        'button:has-text("Search")',
    )
    assert step["best_locator"].removeprefix("css=") in known


# ---- the button ----


@pytest.mark.parametrize(
    "html",
    [
        PLAIN,
        around(
            f'<div><input id=q><button id=go type=button onclick="{SHOW}"><i class="fa fa-search"></i></button></div>'
        ),
        around(f'<div><input id=q><input type=button id=go value="Search" onclick="{SHOW}"></div>'),
        around(
            f'<div><input id=q><span id=go role=button tabindex=0 onclick="{SHOW}">Go</span></div>'
        ),
        # a form that says it searches needs no English word on its button
        around(
            f'<form role=search onsubmit="{SHOW}; return false"><input id=q><input type=submit id=go value=Suchen></form>'
        ),
        around(
            f'<form role=search onsubmit="{SHOW}; return false"><label>Find <input id=q><button id=go>OK</button></label></form>'
        ),
        # hidden until something is typed; disabled for a moment
        PLAIN.replace("<button", "<button hidden").replace(
            "<input id=q>", '<input id=q oninput="go.hidden = false">'
        ),
        PLAIN.replace("<button", "<button disabled").replace(
            "<input id=q>", '<input id=q oninput="setTimeout(() => go.disabled = false, 900)">'
        ),
        # an open list of suggestions beside the button, not over it
        f"{PLAIN}{SUGGEST.replace('STYLE', BELOW)}",
        # it answers slowly, or on another page
        PLAIN.replace(SHOW, f"setTimeout(() => {{ {SHOW} }}, 500)"),
        PLAIN.replace(SHOW, "location.hash = 'q=dress'"),
    ],
    ids=[
        "word",
        "icon",
        "input-button",
        "role",
        "submit-of-a-form",
        "in-a-label",
        "hidden-first",
        "disabled-first",
        "suggestions",
        "slow",
        "address",
    ],
)
async def test_the_fields_button_is_clicked(html):
    await clicked(html)


NOISE = "this.after('Listening')"


@pytest.mark.parametrize(
    "other",
    [
        "<button id=x type=button onclick=\"q.value = ''\">&times;</button>",
        "<button id=x type=button class=search-clear onclick=\"q.value = ''\"></button>",
        f'<button id=x type=button aria-label="Search by voice" onclick="{NOISE}"></button>',
        f'<button id=x type=button title="Search by image" onclick="{NOISE}"><i class=camera></i></button>',
        f'<button id=x type=button class="search-filter" onclick="{NOISE}">Filters</button>',
    ],
    ids=["x", "clear", "voice", "camera", "filter"],
)
async def test_two_buttons(other):
    for html in (
        PLAIN.replace("<button id=go", f"{other}<button id=go"),
        around(
            f'<form role=search onsubmit="{SHOW}; return false"><input id=q>{other}<button id=go>OK</button></form>'
        ),
    ):
        await clicked(html)
    # alone it is never the button
    done, answer = await sent(around(f"<div><input id=q>{other}</div>"))
    assert done == "" and answer == {}


async def test_the_eye_of_a_password_field():
    eye = "<button id=eye aria-label='Show password' onclick=\"q.type = 'text'\"></button>"
    login = f'<form onsubmit="{SHOW}; return false"><input id=u><input id=q type=password>{eye}<button id=go>Log in</button></form>'
    await clicked(around(login))
    # the eye would be the form's first submit button, and the only one
    done, _ = await sent(around(login.replace("<button id=go>Log in</button>", "")))
    assert done == ""


async def test_several_buttons_that_send():
    """The first one is what the browser itself presses on Enter; two equal ones without a form are a riddle."""
    form = f'<form onsubmit="{SHOW}; return false"><input id=q><button id=go>Search</button><button id=b>Search images</button></form>'
    await clicked(around(form.replace("Search images", "Feeling lucky")))
    two = f"<div><input id=q>{GO}{GO.replace('id=go', 'id=b')}</div>"
    assert (await sent(around(two)))[0] == ""


async def test_the_field_twice():
    """The header for the desktop and the one for the phone, which is not shown."""
    phone = f"<div style='display:none'><input id=q2>{GO.replace('id=go', 'id=go2')}</div>"
    await clicked(phone + PLAIN)
    await clicked(PLAIN + phone)


async def test_a_form_with_more_fields():
    """Enter may mean the field alone there (a tag): only a button that says it sends, and nothing typed after it."""
    form = f'<form onsubmit="{SHOW}; return false"><input id=u><input id=q type=password><button id=b>WORD</button></form>'
    await clicked(around(form.replace("WORD", "Sign in")), "#b")
    for word in ("Save", "Send", "Submit"):
        assert (await sent(around(form.replace("WORD", word))))[0] == ""
    then_types = {**SPECS, "elem_2": {"action": "input", "description": "x", "then": []}}
    assert (await sent(around(form.replace("WORD", "Sign in")), then_types))[0] == ""


SEND = "document.body.dataset.sent = 1"
FORM = f'<form onsubmit="{SEND}; return false">'


@pytest.mark.parametrize(
    "form",
    [
        f"{FORM}<input id=u><input id=q><button class=btn-submit>Save</button></form>",
        f"{FORM}<input id=u><input id=q><input type=submit name=submit value=Publish></form>",
        f"{FORM}<input id=q><button>Save</button><button type=button>Cancel</button></form>",
        # the word "search" is about something else
        f"{FORM}<input id=u><input id=q><button>Save search</button></form>",
        f"{FORM}<input id=q name=search_name><button>Save</button></form>",
        f"{FORM}<input id=q placeholder='Research topic'><button>Publish</button></form>",
        f"{FORM}<input id=u><input id=q><button>Publish research</button></form>",
        f"<form role=search onsubmit='{SEND}; return false'><input id=q><button>Save alert</button></form>",
        f'<div><input id=q><button onclick="{SEND}">Save search</button></div>',
        f"{FORM}<input id=q><button>Submit order</button></form>",
        # the field takes the Enter for itself: a tag
        f"{FORM}<input id=q onkeydown=\"if (event.key === 'Enter') event.preventDefault()\"><button>Publish</button></form>",
        f'<div><input id=q><button class=submit onclick="{SEND}">Save</button></div>',
        # Enter is a new line there
        f"{FORM}<textarea id=q></textarea><button>Post comment</button></form>",
        f"{FORM}<input id=u><textarea id=q></textarea><button>Send message</button></form>",
    ],
    ids=[
        "class",
        "name",
        "one-field",
        "save-search",
        "search-name",
        "research",
        "publish-research",
        "alert",
        "save-search-no-form",
        "order",
        "tag",
        "no-form",
        "comment",
        "message",
    ],
)
async def test_nothing_is_saved_or_posted(form):
    """Owner, 28 Dec 2026: only a search, send or login button takes the place of an Enter, never Save or Publish."""
    async with open_page(around(form)) as page:
        assert await Run(page).type() == ""
        assert await page.evaluate("document.body.dataset.sent") is None


@pytest.mark.parametrize("name", ["save submit", "publish submit", "post send"])
async def test_an_icon_that_saves_is_not_pressed(name):
    """It shows no word: its class tells."""
    button = f'<button class="{name}" onclick="{SEND}"><i></i>+</button>'
    for html in (f"{FORM}<input id=q>{button}</form>", f"<div><input id=q>{button}</div>"):
        async with open_page(around(html)) as page:
            assert await Run(page).type() == ""
            assert await page.evaluate("document.body.dataset.sent") is None


@pytest.mark.parametrize(
    "word", ["Sign in", "Log in", "Go to cart", "Send feedback", "Submit a ticket", "Find a store"]
)
async def test_another_button_beside_a_search_field(word):
    """It opens a box, so the page changes: that would be taken for the answer."""
    assert (await sent(PLAIN.replace("Search", word)))[0] == ""


@pytest.mark.parametrize(
    "button",
    [
        "<button id=go type=button aria-label=Search JS><i>arrow_forward</i></button>",
        "<button id=go type=button aria-label=Search JS><svg width=20 height=20><style>.a{fill:red}</style></svg></button>",
        "<button id=go type=button JS><svg width=20 height=20><title>Search</title></svg></button>",
        "<button id=go type=button JS>Search all products</button>",
    ],
    ids=["icon-font", "svg-style", "svg-title", "phrase"],
)
async def test_a_search_button_by_its_label(button):
    async with open_page(PLAIN.replace(GO, button.replace("JS", f'onclick="{SHOW}"'))) as page:
        assert await Run(page).type() == "clicked"


@pytest.mark.parametrize(
    "form, says",
    [
        ("<input id=u><input id=q type=password><button>Submit</button>", "submit button"),
        ("<input id=u><input id=q><button>Send message</button>", "send message button"),
        ("<input id=q><button>Subscribe</button>", "subscribe button"),
    ],
    ids=["login", "contact", "newsletter"],
)
async def test_the_plans_own_button_is_known_though_we_would_not_press_it(form, says):
    """Else the Enter and the plan's click both send the form."""
    specs = {"elem_1": ENTER, "elem_2": {**CLICK, "description": says}, "elem_3": READ}
    async with open_page(around(f"{FORM}{form}</form>")) as page:
        assert await Run(page, specs).type() == "plan"
        assert await page.evaluate("document.body.dataset.sent") is None


async def test_a_dialog_of_the_typing_is_no_proof_of_the_click():
    dead = around(
        "<div><input id=q oninput=\"alert('Tip')\"><button id=go type=button>Search</button></div>"
    )
    async with open_page(dead) as page:
        run = Run(page)

        async def answered(dialog):
            run.own.dialog()
            await dialog.accept()

        page.on("dialog", answered)
        assert await run.type() == ""


async def test_a_filtered_table_in_a_box_over_the_page():
    table = (
        "<table><tbody id=list><tr><td>Red cap</td></tr><tr><td>Red dress</td></tr></tbody></table>"
    )
    box = f"<div style='position:fixed;top:0;left:0;width:500px;background:white'><input id=q>{table}</div>"
    filters = FILTER.replace("#list > *", "#list > tr").replace("WAIT", "0")
    async with open_page(box + filters) as page:
        assert await Run(page).type() == "shown"


COUNT = "window.n = (window.n || 0) + 1;"
THANKS = "list.insertAdjacentHTML('beforebegin', '<p>Thanks</p>')"
POST = "fetch('/order', { method: 'POST' });"
CLOCK = "<p id=t></p><script>setInterval(() => t.textContent = performance.now(), 5)</script>"


@pytest.mark.parametrize(
    "does, more",
    [
        (f"{POST} setTimeout(() => {THANKS}, 3000)", ""),
        (f"{POST} ok.style.opacity = 1", "<div id=ok style='opacity:0'>Thanks</div>"),
        (f"{POST} q.value = ''", ""),
        ("alert('Thank you')", ""),
        (f"{POST} {THANKS}", CLOCK),
    ],
    ids=["late", "faded-in", "emptied", "dialog", "clock"],
)
async def test_nothing_is_sent_twice(does, more):
    """Our click sent it and the page hardly shows it: the agent is not told to press Enter as well."""
    form = f'<form onsubmit="{COUNT} {does}; return false"><input id=q><button id=go>Send</button></form>{more}'
    async with open_page() as page:

        async def serve(route):
            await route.fulfill(body=around(form), content_type="text/html")

        await page.route("http://shop.test/**", serve)
        await page.goto("http://shop.test/")
        run = Run(page)

        async def answered(dialog):
            run.own.dialog()
            await dialog.accept()

        page.on("dialog", answered)
        assert await run.type() == "clicked"
        assert await page.evaluate("window.n") == 1


async def test_a_click_that_landed_and_then_raised(monkeypatch):
    """The page is busy with it for longer than the click may take."""
    monkeypatch.setattr(own_step, "_SENT_S", 6)
    busy = f"{COUNT} const t = Date.now(); while (Date.now() - t < 4500); {POST}"
    form = f'<form onsubmit="{busy} return false"><input id=q><button id=go>Send</button></form>'
    async with open_page() as page:

        async def serve(route):
            await route.fulfill(body=around(form), content_type="text/html")

        await page.route("**/*", serve)
        await page.goto("http://shop.test/")
        assert await Run(page).type() == "clicked"
        assert await page.evaluate("window.n") == 1


@pytest.mark.parametrize("method", ["POST", "GET"])
async def test_a_page_that_freezes_after_our_click(monkeypatch, method):
    """No read comes back while we wait, and the page's own request is not heard of either: nothing is sent again."""
    monkeypatch.setattr(own_step, "_SENT_S", 2)
    monkeypatch.setattr(own_step, "_SEND_S", 15)
    busy = f"fetch('/order', {{method: '{method}'}}); const t = Date.now(); while (Date.now() - t < 20000);"
    form = f'<form onsubmit="{busy} return false"><input id=q><button id=go>Send</button></form>'
    async with open_page() as page:

        async def serve(route):
            await route.fulfill(body=around(form), content_type="text/html")

        await page.route("**/*", serve)
        await page.goto("http://shop.test/")
        assert await Run(page).type() == "clicked"


async def test_a_button_that_turns_into_another_one_is_not_clicked():
    """Drawn anew between the proof of its address and the click."""
    other = f'<button id=go type=button onclick="{SEND}">Delete all</button>'
    async with open_page(PLAIN) as page:
        run = Run(page)
        address = run.own._address

        async def then_drawn_anew(*args):
            step = await address(*args)
            await page.evaluate("(html) => { go.outerHTML = html; }", other)
            return step

        run.own._address = then_drawn_anew
        assert await run.type() == ""
        assert await page.evaluate("document.body.dataset.sent") is None


@pytest.mark.parametrize(
    "a, b, one",
    [
        ("shop.example.com", "api.example.com", True),
        ("shop.abc.de", "api.abc.de", True),
        ("shop.example.co.uk", "api.example.co.uk", True),
        ("localhost:3000", "localhost:5000", True),
        ("shop.example.co.uk", "counter.unrelated.co.uk", False),
        ("192.168.1.5", "10.0.1.5", False),
        ("[2001:db8::1]", "[2001:db8::2]", False),
    ],
)
def test_one_site(a, b, one):
    assert (_site(f"http://{a}/") == _site(f"https://{b}/hit?x=1")) is one


@pytest.mark.parametrize(
    "site, counter",
    [("shop.test", "stats.example"), ("shop.example.co.uk", "counter.unrelated.co.uk")],
)
async def test_a_counter_of_somebody_else_is_no_proof(site, counter):
    """A dead button whose click only a statistics service hears: the Enter is still the agent's."""
    dead = f"<div><input id=q><button id=go type=button onclick=\"fetch('http://{counter}/hit', {{method: 'POST', mode: 'no-cors'}})\">Search</button></div>"
    async with open_page() as page:

        async def serve(route):
            await route.fulfill(body=around(dead), content_type="text/html")

        await page.route("**/*", serve)
        await page.goto(f"http://{site}/")
        assert await Run(page).type() == ""


@pytest.mark.parametrize(
    "box",
    [
        "<ul role=listbox id=sug></ul>",
        "<div id=sug style='position:absolute;background:white'></div>",
        "<footer>All about dress</footer><div id=sug style='position:absolute;background:white'></div>",
    ],
    ids=["listbox", "over-the-page", "footer"],
)
async def test_suggestions_in_the_header_of_a_shop(box):
    """Every part of the page holds the typed word then; that is no filtered table."""
    page = f"<header><div><input id=q>{GO}</div>{box}</header><main>{LIST}</main>"
    await clicked(
        f"{page}<script>q.oninput = () => sug.innerHTML = '<p>dress red</p><p>dress blue</p>'</script>"
    )


async def test_an_open_search_box_over_the_page():
    """Its recent searches give way to suggestions."""
    await clicked(
        f"<main>{LIST}</main><div style='position:fixed;top:0;left:0;width:400px;background:white'><div><input id=q>{GO}</div>"
        "<div id=box><p>shoes</p><p>bags</p></div></div>"
        "<script>q.oninput = () => box.innerHTML = '<p>dress</p><p>dress red</p>'</script>"
    )


async def test_a_search_in_a_text_box():
    """Google's search field is a textarea."""
    await clicked(PLAIN.replace("<input id=q>", "<textarea id=q aria-label=Search></textarea>"))


# ---- no button, or not proven: Enter is the agent's ----


@pytest.mark.parametrize(
    "html",
    [
        around("<div><input id=q></div>"),
        around("<div><input id=q><button id=go type=button>Search</button></div>"),  # does nothing
        PLAIN.replace("<button", "<button disabled"),
        # the open suggestions lie over the button
        f"{PLAIN}{SUGGEST.replace('STYLE', BELOW.replace('300px', '900px;height:300px').replace('top:30px', 'top:0'))}".replace(
            "<input id=q>", "<br><input id=q>"
        ),
        # the suggestions close with the click, and that is all it does
        f"{around('<div><input id=q><button id=go type=button>Search</button></div>')}{SUGGEST.replace('STYLE', BELOW)}",
        # a calendar with buttons of its own opens below a date field
        around(
            "<div><input id=q onfocus='c.hidden = false'><div id=c hidden style='position:absolute'>"
            "<button type=button>Previous month</button><button type=button>Next month</button>dress</div></div>"
        ),
        f"<div><input id=q></div><nav><a href=#>Home</a></nav>{GO}{LIST}",
        around(
            f"<div><input id=q>{GO.replace('Search', 'Buy now').replace('id=go', 'id=b')}</div>"
        ),  # says nothing of sending
    ],
    ids=[
        "none",
        "dead",
        "disabled",
        "covered",
        "only-closes",
        "calendar",
        "elsewhere",
        "other-word",
    ],
)
async def test_enter_stays(html):
    done, answer = await sent(html)
    assert done == "" and "own_step" not in answer


async def test_a_page_that_moves_by_itself():
    clock = "<p id=t></p><script>setInterval(() => t.textContent = performance.now(), 5)</script>"
    assert (await sent(PLAIN + clock))[0] == ""
    await clicked(PLAIN.replace(SHOW, "location.hash = 'q=dress'") + clock)


async def test_a_click_that_only_empties_the_field():
    """Typed again, for the Enter that comes now."""
    html = around(
        "<div><input id=q><button type=button onclick=\"q.value = ''\">Search</button></div>"
    )
    async with open_page(html) as page:
        assert await Run(page).type() == ""
        assert await page.locator("#q").input_value() == "dress"


async def test_an_answer_that_comes_later_still():
    """Before the agent pressed Enter, or went on to the next element."""
    for enter in (True, False):
        async with open_page(PLAIN.replace(SHOW, f"setTimeout(() => {{ {SHOW} }}, 2000)")) as page:
            run = Run(page)
            assert await run.type() == ""
            await page.get_by_text("Green dress").wait_for()
            if enter:
                assert await run.enter() is False  # it would send the same thing twice
            assert (await run.next())["own_step"]["action"] == "click"


async def test_no_enter_after_a_late_answer_that_another_act_showed():
    """The agent does something else first, or looks for the next element: the Enter behind it is still our click again."""
    for look in (False, True):
        async with open_page(PLAIN.replace(SHOW, f"setTimeout(() => {{ {SHOW} }}, 2000)")) as page:
            run = Run(page)
            assert await run.type() == ""
            await page.get_by_text("Green dress").wait_for()
            if look:
                await run.own.looked_for("elem_2")
            else:
                assert await run.own.before("click", {"index": 3}, None) == ""
            assert await run.enter() is False
            assert (await run.next())["own_step"]["action"] == "click"
            assert await run.enter() is True  # the next element is found: it is another Enter


@pytest.mark.parametrize("wait", [0, 200])
async def test_suggestions_that_open_again_are_no_late_answer(wait):
    """The button is dead. The field gets the focus back for the Enter, and with it its list."""
    dead = "<div><input id=q><button id=go type=button>Search</button></div>"
    opens = f"""<ul id=sug hidden {BELOW}><li>recent: shoes</li></ul><script>let t;
        q.onfocus = () => {{ t = setTimeout(() => sug.hidden = false, {wait}) }};
        q.onblur = () => {{ clearTimeout(t); sug.hidden = true }};
        q.onkeydown = (e) => {{ if (e.key === 'Enter') {SHOW} }}</script>"""
    async with open_page(around(dead) + opens) as page:
        run = Run(page)
        assert await run.type() == ""
        await page.locator("#sug").wait_for()
        assert await run.enter() is True
        assert "own_step" not in await run.next()
        assert await page.get_by_text("Green dress").count() == 1


async def test_a_form_drawn_anew_before_our_click_keeps_the_focus():
    """The agent's Enter goes to the field, not to the page."""
    form = (
        f'<form id=f onsubmit="{COUNT} return false"><input id=q><button id=go>Send</button></form>'
    )
    async with open_page(around(form)) as page:
        run = Run(page)
        address = run.own._address

        async def then_drawn_anew(*args):
            step = await address(*args)
            await page.evaluate("(html) => { f.outerHTML = html; }", form)
            return step

        run.own._address = then_drawn_anew
        assert await run.type() == ""
        assert await run.enter() is True
        assert await page.evaluate("window.n") == 1


async def test_a_dialog_that_comes_later_still():
    """Before the agent pressed Enter: it says that our click sent the form, as it does in time."""
    form = f"<form onsubmit=\"{COUNT} setTimeout(() => alert('Thank you'), 1800); return false\"><input id=q><button id=go>Send</button></form>"
    async with open_page(around(form)) as page:
        run = Run(page)
        opened = asyncio.Event()

        async def answered(dialog):
            run.own.dialog()
            await dialog.accept()
            opened.set()

        page.on("dialog", answered)
        assert await run.type() == ""
        await asyncio.wait_for(opened.wait(), 5)
        assert await run.enter() is False
        assert (await run.next())["own_step"]["action"] == "click"
        assert await page.evaluate("window.n") == 1


@pytest.mark.parametrize("drawn_anew", [False, True])
async def test_another_field_at_the_same_address(drawn_anew):
    """It came with the typing, before ours: its form is not the one to send."""
    form = "<form onsubmit=\"document.body.dataset.sent = '{}'; return false\"><input class=q><button>Send</button></form>"
    html = f"""<div id=box>{form.format("ours")}</div><script>const field = document.querySelector('.q');
        field.oninput = () => setTimeout(() => {{ {"field.outerHTML = field.outerHTML;" if drawn_anew else ""}
            box.insertAdjacentHTML('afterbegin', `{form.format("other")}`); }}, 250)</script>"""
    async with open_page(around(html)) as page:
        await Run(page).type(field=".q")
        assert await page.evaluate("document.body.dataset.sent") == (None if drawn_anew else "ours")


async def test_another_field_that_comes_at_once():
    """Which of the two we typed into is not known any more: nothing is pressed."""
    form = "<form onsubmit=\"document.body.dataset.sent = '{}'; return false\"><input class=q><button>Send</button></form>"
    html = f"""<div id=box>{form.format("ours")}</div><script>document.querySelector('.q').oninput = () =>
        box.insertAdjacentHTML('afterbegin', `{form.format("other")}`)</script>"""
    async with open_page(around(html)) as page:
        assert await Run(page).type(field=".q") == ""
        assert await page.evaluate("document.body.dataset.sent") is None


async def test_a_field_drawn_anew_by_our_typing_it_again():
    """The button only empties the field. The Enter that comes now still goes to it."""
    html = around(
        "<div><span id=s><input id=q></span><button type=button onclick=\"document.getElementById('q').value = ''\">Search</button></div>"
        "<script>s.oninput = (e) => { const v = e.target.value; s.innerHTML = '<input id=q>'; s.firstChild.value = v; };"
        "onkeydown = (e) => { if (e.key === 'Enter' && e.target.id === 'q') window.n = 1; }</script>"
    )
    async with open_page(html) as page:
        run = Run(page)
        assert await run.type() == ""
        await run.enter()
        assert await page.evaluate("window.n") == 1


@pytest.mark.parametrize("dialog", [False, True])
async def test_what_the_agent_did_is_no_late_answer(dialog):
    """Our button is dead. The agent clicked two others, and the second one changed the page or opened a dialog."""
    does = "alert('Hi')" if dialog else "this.after('Hi')"
    html = around(f"""<div><input id=q><button type=button>Search</button></div>
        <button id=a type=button onclick="this.after('Menu')">A</button><button id=b type=button onclick="{does}">B</button>""")

    async def unknown(_index):
        return None

    async with open_page(html) as page:
        run = Run(page)

        async def answered(opened):
            run.own.dialog()
            await opened.accept()

        page.on("dialog", answered)
        assert await run.type() == ""
        for button in ("#a", "#b"):
            await run.own.before("click", {"index": 1}, unknown)
            await page.click(button)
            await run.own.after("click")
        assert "own_step" not in await run.next()


async def test_the_same_words_again():
    """Nothing changes to be seen: the Enter stays, and what it does is judged as ever."""
    html = PLAIN.replace(LIST, "<ul id=list><li>Green dress</li></ul>")
    async with open_page(html) as page:
        run = Run(page)
        assert await run.type() == ""
        await run.enter()
        assert await run.next() == {"idle_enter": True}


# ---- our time ends, or an error comes, around the click ----


async def held(*_args, **_more):
    await asyncio.sleep(60)


async def broken(*_args, **_more):
    raise RuntimeError("the page went away")


def counts(does="", more=""):
    """A form that counts how often it is sent."""
    form = f'<form onsubmit="{COUNT} {does}; return false"><input id=q><button id=go>Send</button></form>'
    return around(form) + more


async def our_click_stands(run):
    assert await run.type() == "clicked"
    assert await run.page.evaluate("window.n") == 1
    answer = (await run.own.answers())["elem_1"]
    assert answer["own_step"]["action"] == "click" and "idle_enter" not in answer


@pytest.mark.parametrize(
    "does, read_s",
    [
        ("", 1.5),
        # no answer to the click itself nor to any read, up to our limit
        ("const t = Date.now(); while (Date.now() - t < 5000)", 30),
        ("setTimeout(() => { const t = Date.now(); while (Date.now() - t < 5000); }, 200)", 30),
    ],
    ids=["watching", "clicking", "reading"],
)
async def test_a_click_stands_when_our_time_ends_after_it(monkeypatch, does, read_s):
    """It was sent and the page shows nothing yet: an Enter would send the form again."""
    monkeypatch.setattr(own_step, "_SEND_S", 4)
    monkeypatch.setattr(own_step, "_SENT_S", 30)
    monkeypatch.setattr(own_step, "_READ_S", read_s)
    async with open_page(counts(does)) as page:
        await our_click_stands(Run(page))


@pytest.mark.parametrize("then", [held, broken], ids=["limit", "error"])
async def test_a_click_stands_when_nothing_works_right_after_it(monkeypatch, then):
    """Between the click and the first read of the page."""
    monkeypatch.setattr(own_step, "_SEND_S", 4)
    async with open_page(counts()) as page:
        run = Run(page)
        click = own_step._click_once

        async def and_then(*args, **how):
            await click(*args, **how)
            run.own._look = then

        monkeypatch.setattr(own_step, "_click_once", and_then)
        await our_click_stands(run)


async def test_a_click_stands_when_our_time_ends_in_its_dialog(monkeypatch):
    monkeypatch.setattr(own_step, "_SEND_S", 4)
    monkeypatch.setattr(own_step, "_READ_S", 30)
    async with open_page(counts("alert('Thank you')")) as page:
        run, opened = Run(page), []

        def answered_late(dialog):
            run.own.dialog()
            opened.append(dialog)

        page.on("dialog", answered_late)
        assert await run.type() == "clicked"
        await opened[0].accept()
        assert await page.evaluate("window.n") == 1


@pytest.mark.parametrize(
    "html",
    [
        counts().replace("<button", "<button disabled"),
        counts(more="<div id=lid style='position:fixed;inset:0'></div>"),
    ],
    ids=["disabled", "covered"],
)
async def test_the_enter_stays_when_our_time_ends_before_the_button_is_free(monkeypatch, html):
    """The click waits for it and was never sent. It is not sent later either, behind the Enter."""
    monkeypatch.setattr(own_step, "_SEND_S", 3.5)
    async with open_page(html) as page:
        run = Run(page)
        assert await run.type() == ""
        await page.evaluate("() => { go.disabled = false; window.lid?.remove(); }")
        await asyncio.sleep(1)
        assert await page.evaluate("window.n") is None
        assert await run.enter() is True
        assert await page.evaluate("window.n") == 1


@pytest.mark.parametrize("dialog", [False, True])
async def test_the_enter_stays_when_our_time_ends_before_the_click(monkeypatch, dialog):
    """The search for the button's address takes all of it, or a dialog of the typing stands open."""
    monkeypatch.setattr(own_step, "_SEND_S", 3)
    opens = "<script>q.oninput = () => setTimeout(() => alert('Tip'), 300)</script>"
    async with open_page(counts(more=opens if dialog else "")) as page:
        run, opened = Run(page), []

        def answered_late(box):
            run.own.dialog()
            opened.append(box)

        page.on("dialog", answered_late)
        if not dialog:
            run.own._address = held
        assert await run.type() == ""
        for box in opened:
            await box.accept()
        assert len(opened) == dialog and await page.evaluate("window.n") is None
        assert await run.enter() is True
        assert await page.evaluate("window.n") == 1
        assert "own_step" not in await run.next()


async def test_no_click_when_only_the_last_half_second_is_left(monkeypatch):
    """Our own limit would cut it short, and a click that never went out would count as one."""
    monkeypatch.setattr(own_step, "_SEND_S", 3)
    async with open_page(counts()) as page:
        run = Run(page)
        look, click = run.own._look, own_step._click_once

        async def slow(*args):
            if run.own._watch and run.own._watch.ends:
                await asyncio.sleep(run.own._watch.ends - own_step.time.monotonic() - 0.3)
            return await look(*args)

        run.own._look = slow
        monkeypatch.setattr(own_step, "_click_once", held)
        assert await run.type() == ""
        run.own._look = look
        monkeypatch.setattr(own_step, "_click_once", click)
        assert await run.enter() is True
        assert await page.evaluate("window.n") == 1


@pytest.mark.parametrize("then", [None, held, broken], ids=["gone", "limit", "error"])
async def test_the_enter_stays_when_the_field_is_lost_after_a_click_that_did_nothing(
    monkeypatch, then
):
    """The page was read and shows nothing new: that the field cannot take the focus back does not make it a click.
    What the page shows later still does."""
    monkeypatch.setattr(own_step, "_SEND_S", 6)
    late = f"setTimeout(() => {{ {THANKS} }}, 7000)"
    async with open_page(counts(f"{'' if then else 'q.remove();'} {late}")) as page:
        run = Run(page)
        field = run.own._field

        async def lost(watch):
            return await (then if then and watch.sent else field)(watch)

        run.own._field = lost
        assert await run.type() == ""
        assert await run.own.before("wait", {}, None) == ""
        await page.get_by_text("Thanks").wait_for()
        assert await run.enter() is False
        assert (await run.next())["own_step"]["action"] == "click"
        assert await page.evaluate("window.n") == 1


@pytest.mark.parametrize("late", [False, True], ids=["typing", "clicking"])
async def test_a_field_drawn_anew_at_another_address(late):
    """Its button is not clicked and the Enter stays (5 of 68 recorded searches), also when that comes right before
    the click."""
    draw = "f.outerHTML = f.outerHTML.replace('id=\"q\"', 'id=q2')"
    html = counts(more=f"<script>q.oninput = () => setTimeout(() => {{ {draw} }}, 200)</script>")
    if late:
        html = counts()
    async with open_page(html.replace("<form", "<form id=f")) as page:
        run = Run(page)
        address = run.own._address

        async def then_drawn_anew(*args):
            step = await address(*args)
            await page.evaluate(f"() => {{ {draw} }}")
            return step

        run.own._address = then_drawn_anew
        assert await run.type() == ""
        assert await page.locator("#q2").count() == 1
        assert await page.evaluate("window.n") is None


# ---- the page answers the typing ----

ROWS = "<table><thead><tr><th>Name</th></tr></thead><tbody id=list><tr><td>Red cap</td></tr><tr><td>Red dress</td></tr></tbody></table>"


@pytest.mark.parametrize(
    "html",
    [
        PLAIN + FILTER.replace("WAIT", "0"),
        around("<div><input id=q></div>") + FILTER.replace("WAIT", "300"),
        f"<main><div><input id=q></div>{ROWS}</main>" + FILTER.replace("WAIT", "0"),
        # as many rows as before, the rest of them blank
        around("<div><input id=q></div>").replace(
            "<main>",
            "<script>addEventListener('input', () => setTimeout(() => { for (const e of document.querySelectorAll"
            "('#list > *')) if (!e.textContent.includes('dress')) e.innerHTML = '&nbsp;'; }))</script><main>",
        ),
        # drawn anew from the server, by the typing
        PLAIN.replace("<input id=q>", f'<input id=q oninput="{SHOW}">'),
        # with a list of suggestions as well
        PLAIN + FILTER.replace("WAIT", "0") + SUGGEST.replace("STYLE", BELOW),
    ],
    ids=["list", "late-no-button", "table", "blank-rows", "new-rows", "and-suggestions"],
)
async def test_rows_that_answer_the_typing(html):
    async with open_page(html) as page:
        await page.evaluate("() => { window.clicks = 0; onclick = () => { clicks++; }; }")
        run = Run(page)
        assert await run.type() == "shown"
        assert await page.evaluate("clicks") == 0
        assert await run.next() == NOTHING


@pytest.mark.parametrize(
    "list_html",
    [
        SUGGEST.replace("STYLE", BELOW),
        SUGGEST.replace("STYLE", "role=listbox"),
        SUGGEST.replace("STYLE", ""),  # in the flow of the page, and nothing says what it is
        # shown before the typing with other words in it
        SUGGEST.replace("STYLE></ul>", "role=listbox><li>cap</li><li>shirt</li></ul>"),
        SUGGEST.replace("STYLE></ul>", "><li>cap</li><li>shirt</li></ul>"),
    ],
    ids=["over", "listbox", "in-flow", "open-before", "named-by-the-field"],
)
async def test_suggestions_are_no_answer(list_html):
    page_html = PLAIN.replace("<input id=q>", "<input id=q aria-controls=sug>")
    await clicked(page_html + list_html)


async def test_a_hint_that_goes_with_the_typing_is_no_answer():
    hint = "<p id=h><span>Type three letters</span></p><p id=c><b>0</b><i>/ 100</i></p><p>Popular: dress</p>"
    typed = (
        "<input id=q oninput=\"h.textContent = 'Search for dress'; c.firstChild.textContent = 5\">"
    )
    await clicked(PLAIN.replace("<input id=q>", typed).replace("</div>", f"</div>{hint}"))


async def test_the_agent_presses_enter_all_the_same():
    """The page is another one by it: the test keeps the plan's Enter. When it changes nothing, nothing is needed."""
    for js, answer in (("", NOTHING), ("document.body.append('Sent')", {})):
        html = around(
            f"<div><input id=q onkeydown=\"if (event.key === 'Enter') {{ {js} }}\"></div>"
        )
        async with open_page(html + FILTER.replace("WAIT", "0")) as page:
            run = Run(page)
            assert await run.type() == "shown"
            await run.enter()
            assert await run.next() == answer


# ---- the plan has the click itself ----

LOGIN = f'<form onsubmit="{SHOW}; return false"><input id=u><input id=q type=password><button id=go>Login</button></form>'
CLICK = {"action": "click", "description": "login submit button in the login form", "then": []}


async def test_the_plan_clicks_the_button_next():
    specs = {"elem_1": ENTER, "elem_2": CLICK, "elem_3": READ}
    async with open_page(around(LOGIN)) as page:
        run = Run(page, specs)
        assert await run.type() == "plan"
        assert await page.get_by_text("Blue shirt").count() == 1  # nothing was sent
        assert await run.next("#go") == NOTHING
    async with open_page(around(LOGIN) + "<a id=other>Login help</a>") as page:
        run = Run(page, specs)
        assert await run.type() == "plan"
        assert await run.next("#other") == {}  # another element: the plan's Enter stays
    async with open_page(around(LOGIN)) as page:
        run = Run(page, specs)
        assert await run.type() == "plan"
        assert await run.own.answers() == {}  # never found


COUNTRY = f"""<form onsubmit="{SHOW}; return false"><input id=u><input id=q role=combobox aria-autocomplete=list>
<button id=b>Submit</button></form>"""


@pytest.mark.parametrize("next_click", [CLICK | {"description": "submit button"}, READ])
async def test_a_field_with_a_list_to_choose_from(next_click):
    """Enter takes the choice there; a search box with suggestions sends the words."""
    specs = {"elem_1": ENTER, "elem_2": next_click, "elem_3": READ}
    assert (await sent(around(COUNTRY), specs))[0] == ""
    search = COUNTRY.replace("Submit", "Search").replace("<input id=u>", "")
    assert (await sent(around(search), {"elem_1": ENTER, "elem_2": READ}))[0] == "clicked"


async def test_a_calendar_over_the_button_the_plan_clicks_next():
    """Enter closes it."""
    calendar = "<div id=c hidden style='position:fixed;inset:0;background:white'>March 2027</div>"
    html = around(LOGIN.replace("<input id=q", '<input onfocus="c.hidden = false" id=q')) + calendar
    assert (await sent(html, {"elem_1": ENTER, "elem_2": CLICK, "elem_3": READ}))[0] == ""


async def test_the_plan_clicks_something_else_next():
    first = {**CLICK, "description": "first search result link"}
    await clicked(around(LOGIN), specs={"elem_1": ENTER, "elem_2": first})


@pytest.mark.parametrize(
    "description, says, named",
    [
        ("login submit button in the login form", "login", True),
        ("Log in button", "btn log in", True),
        ("Search button (magnifier icon)", "submit search", True),
        ("submit button", "senden", True),
        ("search result", "search", False),
        ("first search result button", "search", False),
        ("add to cart button of the first search result", "search", False),
        ("", "search", False),
    ],
)
def test_the_words_of_the_next_click(description, says, named):
    assert _names_the_button(description, says) is named


# ---- everything else is as before ----


@pytest.mark.parametrize(
    "spec",
    [
        {**ENTER, "enter_unasked": False},  # the request asks for Enter, or an older NLRF
        {**ENTER, "then": ["press Tab"]},
        {**ENTER, "then": ["press Escape"]},
        {**ENTER, "then": ["press ArrowDown", "press Enter"]},
        {**ENTER, "then": []},
    ],
    ids=["asked", "tab", "escape", "arrow", "none"],
)
async def test_no_other_step_is_touched(spec):
    done, answer = await sent(PLAIN, {**SPECS, "elem_1": spec})
    assert done == "" and answer == {}


async def test_in_a_frame():
    html = f'<h1>Shop</h1><iframe id=inner srcdoc="{markup.escape(PLAIN)}"></iframe>'
    async with open_page(html) as page:
        run = Run(page, frame="#inner")
        assert await run.type() == "clicked"
        answer = await run.next("#inner >>> #list li >> nth=0")
        assert answer["own_step"]["best_locator"] == "#inner >>> #go"


async def test_a_field_drawn_anew_while_typing():
    html = PLAIN.replace(
        "<input id=q>",
        "<span id=s><input id=q oninput=\"setTimeout(() => s.innerHTML = '<input id=q value=dress>', 100)\"></span>",
    )
    await clicked(html)


async def test_a_secret_is_nowhere(caplog):
    caplog.set_level(logging.DEBUG)
    hide = lambda text: text.replace("hunter2", "***")  # noqa: E731
    specs = {**SPECS, "elem_1": {**ENTER, "value": "{{PASSWORD}}"}}
    async with open_page(around(LOGIN)) as page:
        run = Run(page, specs, hide)
        assert await run.type("hunter2") == "clicked"
        answer = await run.next()
    assert "hunter2" not in str(answer) and "hunter2" not in caplog.text
    # a button that shows it has no address we may use
    shows = GO.replace("Search</", "Search hunter2</").replace("id=go", "class=b")
    done, answer = await sent(PLAIN.replace(GO, shows), specs, hide=hide)
    assert done == "" and "own_step" not in answer


async def test_a_page_that_goes_away():
    async with open_page(PLAIN) as page:
        run = Run(page)
        await run.own.about_to_type("elem_1", page, None)
        await page.fill("#q", "dress")
        await run.own.typed("elem_1", page, "#q", None)
        await page.close()
        assert await run.own.send("elem_1") == ""


# ---- what the agent is told ----

PLAN = [{"id": "elem_1", "description": "search field", **ENTER}, {"id": "elem_2", **READ}]


def test_the_list_of_elements_names_no_enter():
    for plan, named in ((PLAN, False), ([{**PLAN[0], "enter_unasked": False}, PLAN[1]], True)):
        prompt = build_workflow_prompt("search for dress", "https://example.com", plan)
        assert ("then YOU: press Enter" in prompt) is named


async def test_the_reply_to_the_typing():
    dead = around("<div><input id=q></div>")
    for html, told, items in ((PLAIN, False, "Green dress"), (dead, True, "Blue shirt")):
        async with open_page(html) as page:
            service = Service(page, PLAN, index={1: "#q"})
            reply = (await service.call("#q", element_index=1)).long_term_memory
            assert ("still to do, by you" in reply and "press Enter" in reply) is told, reply
            assert (
                "then the button beside it was clicked · DONE · next: elem_2" in reply
            ) is not told
            assert await page.locator("#list li").first.inner_text() == items
            action = service.agent.tools.registry.registry.actions["find_unique_locator"]
            assert action.terminates_sequence is True  # what the model queued behind it waits


async def test_the_enter_is_not_asked_for_again_after_a_late_answer():
    """The next element is found, then the agent asks for the typed one once more."""
    form = f'<form onsubmit="{COUNT} setTimeout(() => {{ {THANKS} }}, 1800); return false"><input id=q><button id=go>Send</button></form>'
    plan = [*PLAN, {"id": "elem_3", **READ}]
    async with open_page(around(form)) as page:
        service = Service(page, plan, index={1: "#q", 2: "#list li"})
        assert "press Enter" in (await service.call("#q", element_index=1)).long_term_memory
        await page.get_by_text("Thanks").wait_for()
        assert found(await service.call("#list li", "elem_2", element_index=2))
        again = await service.call("#q", element_index=1)
        assert "press Enter" not in again.long_term_memory


@pytest.mark.parametrize("key, pressed", [("Enter", False), ("Tab", True)])
async def test_the_agents_key_after_a_late_answer(key, pressed):
    """Told to press Enter, it presses when our click has shown its work after all: the form is sent once."""
    form = f'<form onsubmit="{COUNT} setTimeout(() => {{ {THANKS} }}, 1800); return false"><input id=q><button id=go>Send</button></form>'
    async with open_page(around(form)) as page:
        service = Service(page, PLAN, index={1: "#q"})
        assert "press Enter" in (await service.call("#q", element_index=1)).long_term_memory
        await page.get_by_text("Thanks").wait_for()
        keys = []

        async def press(*_args, **_more):
            keys.append(key)
            await page.keyboard.press(key)

        registry = service.agent.tools.registry
        registry.registry.actions["send_keys"].function = press
        reply = await registry.execute_action(
            "send_keys", {"keys": key}, browser_session=MagicMock()
        )
        assert bool(keys) is pressed and await page.evaluate("window.n") == 1
        if not pressed:
            assert "no Enter is needed" in reply.extracted_content
            again = (await service.call("#q", element_index=1)).long_term_memory
            assert "press Enter" not in again and "next: elem_2" in again
