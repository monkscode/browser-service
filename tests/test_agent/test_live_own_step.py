"""What the agent does by itself after our typing reaches the answer when the test needs it (own_step.py), with the real Agent.

Not in CI (the file's name): whole browser-use sessions. test_own_step.py holds what runs everywhere.
"""

import logging

import pytest

from tests.test_agent.live_run import click, find, local_site, run

pytestmark = [pytest.mark.integration, pytest.mark.live]

OLD = "<ul id=list><li class=item>Blue shirt</li><li class=item>Red cap</li></ul>"
# A field and a button with nothing round them that sends them; Enter does nothing.
SEARCH = "<main><section><div><input id=q placeholder='Search'><button id=go {js}><i>&#128269;</i></button></div></section>"
SHOW = "document.getElementById('list').innerHTML = '<li class=item>Green dress</li><li class=item>Long dress</li>'"
LOGIN = """<div><form action=/checked{attr}><input id=user placeholder=User><input id=pass type=password placeholder=Pass>
<button>Login</button></form></div>"""
COOKIES = '<div id=c role=dialog>We use cookies <button onclick="this.parentNode.remove()">Fine</button></div>'
FRAME = "<h1>Outer</h1><button>Outer button</button><iframe id=inner src=/click style='margin-left:300px;width:700px;height:400px'></iframe>"


def search(js, rest=OLD):
    return SEARCH.format(js=f'onclick="{js}"') + rest + "</main>"


PAGES = {
    "/address": search("location = '/results'"),
    "/click": search(SHOW),
    "/slow": search(f"setTimeout(() => {{ {SHOW} }}, 1500)"),
    "/dead": search(""),
    "/form": f"<main><form action=/results2><input id=q><button id=go>Search</button></form>{OLD}</main>",
    "/results2": "<ul id=list><li class=item>Green dress</li></ul>",
    "/live-search": search("location = '/results2'").replace(
        "<input id=q", f'<input id=q oninput="{SHOW}"'
    ),
    "/cookies": search(SHOW) + COOKIES,
    "/alert": search(f"alert('Searching'); {SHOW}"),
    "/tab": search("open('/results2')"),
    "/clock": search(SHOW)
    + "<p id=t></p><script>setInterval(() => t.textContent = Date.now(), 100)</script>",
    "/frame": FRAME,
    "/login": LOGIN.format(attr=""),
    "/checked": "<p id=flash>Your username is invalid!</p>" + LOGIN.format(attr=""),
    "/shown-before": "<p id=flash>Fill in the form</p>"
    + LOGIN.format(attr=" onsubmit=\"event.preventDefault(); document.body.append('Sent')\""),
}
for name, js in {"two-buttons": "", "both-act": "this.after(1234)"}.items():
    PAGES[f"/{name}"] = PAGES["/click"].replace(
        "<button id=go", f'<button id=no onclick="{js}">Info</button><button id=go'
    )
# The field alone in one part of the page, a button in another; what Enter does comes late.
PARTS = (
    "<main><section><input id=q onkeydown=\"if (event.key === 'Enter') setTimeout(() => {{ {js} }}, {ms})\">"
    "</section><section><p id=c>Cart 0</p><button id=add onclick=\"c.textContent = 'Cart 1'\">Add</button></section>"
    f"{OLD}</main>"
)
PAGES |= {
    "/enter-4500": PARTS.format(js=SHOW, ms=4500),
    "/enter-1200": PARTS.format(js="location = '/results2'", ms=1200),
    "/live-late": search("").replace(
        "<input id=q", f'<input id=q oninput="setTimeout(() => {{ {SHOW} }}, 300)"'
    ),
}
PAGES["/results"] = search("").replace(
    OLD, "<ul id=list><li class=item>Green dress</li><li class=item>Long dress</li></ul>"
)

TYPED = {"id": "elem_1", "action": "input", "value": "dress", "then": ["press Enter"]}
READ = {"id": "elem_2", "action": "get_text", "group": True}
PLAN = [TYPED, READ]
FIELD = find("elem_1", "input", candidate_locator="id=q")
ENTER = {"send_keys": {"keys": "Enter"}}
GO = click("button id=go")
WAIT = {"wait": {"seconds": 3}}
RESULTS = find("elem_2", candidate_locator=".item", expected_text="Green dress", is_collection=True)
OLD_LIST = find("elem_2", candidate_locator=".item", expected_text="Blue shirt", is_collection=True)
USER = {"id": "elem_1", "action": "input", "value": "wrong"}
PASS = {"id": "elem_2", "action": "input", "value": "wrong"}
FLASH = {"id": "elem_3", "action": "get_text"}
FILLED = [
    find("elem_1", "input id=user", candidate_locator="id=user"),
    find("elem_2", "input id=pass", candidate_locator="id=pass"),
]
MESSAGE = find("elem_3", candidate_locator="id=flash", expected_text="Your username is invalid!")


@pytest.fixture(autouse=True)
def quiet(monkeypatch, caplog):
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "false")
    caplog.set_level(logging.INFO)


@pytest.fixture
def site():
    with local_site(PAGES) as state:
        yield state


def went(site, page, turns, plan=PLAN):
    return run(f"{site.url}/{page}", plan, turns)[0]


def nothing(result):
    return "own_step" not in result and "idle_enter" not in result


@pytest.mark.parametrize("page", ["address", "click", "slow", "cookies"])
def test_the_click_that_worked_takes_the_place_of_the_enter(site, page):
    turns = [FIELD, ENTER, GO] + [{"wait": {"seconds": 2}}] * (page == "slow") + [RESULTS]
    found = went(site, page, turns)
    assert found["elem_2"]["found"], found["elem_2"].get("error")
    step = found["elem_1"]["own_step"]
    assert (step["action"], step["instead_of"], step["best_locator"]) == (
        "click",
        "press Enter",
        "#go",
    )
    assert "idle_enter" not in found["elem_1"] and "own_step" not in found["elem_2"]


def test_the_next_element_is_never_found(site):
    """Pass 1 of the demo: the click is known to have worked all the same."""
    lost = find("elem_2", candidate_locator=".nothing", expected_text="Nothing at all")
    found = went(site, "address", [FIELD, ENTER, GO, lost, lost, lost, lost])
    assert not found["elem_2"]["found"]
    assert found["elem_1"]["own_step"]["best_locator"] == "#go"


def test_in_a_frame(site):
    turns = [
        FIELD,
        ENTER,
        GO,
        find("elem_2", candidate_locator="#inner >>> .item", expected_text="Green dress"),
    ]
    step = went(site, "frame", turns, [TYPED, {**READ, "group": False}])["elem_1"]["own_step"]
    assert step["best_locator"].endswith(" >>> #go")


def test_enter_that_works_stays(site):
    found = went(site, "form", [FIELD, ENTER, RESULTS])
    assert found["elem_2"]["found"] and nothing(found["elem_1"])


def test_nobody_did_anything_about_it(site):
    found = went(site, "click", [FIELD, ENTER, WAIT, OLD_LIST])
    assert found["elem_1"]["idle_enter"] is True and "own_step" not in found["elem_1"]


def test_a_click_that_does_nothing_either(site):
    found = went(site, "dead", [FIELD, ENTER, GO, OLD_LIST])
    assert found["elem_1"]["idle_enter"] is True and "own_step" not in found["elem_1"]


def test_results_that_came_with_the_typing(site):
    """Enter does nothing there and nothing is missing, so no step and no note."""
    assert nothing(went(site, "live-search", [FIELD, ENTER, RESULTS])["elem_1"])
    assert nothing(went(site, "live-search", [FIELD, ENTER, GO, RESULTS])["elem_1"])


def test_results_that_come_a_moment_after_the_typing(site):
    assert nothing(went(site, "live-late", [FIELD, WAIT, ENTER, WAIT, RESULTS])["elem_1"])


def test_an_enter_that_is_only_slow(site):
    """The agent clicks a button of another part while it waits; or it goes on at once."""
    found = went(site, "enter-4500", [FIELD, ENTER, click("button id=add"), WAIT, WAIT, RESULTS])
    assert found["elem_2"]["found"] and "own_step" not in found["elem_1"]
    assert nothing(went(site, "enter-1200", [FIELD, ENTER, RESULTS])["elem_1"])


def test_a_wrong_click_first(site):
    """The button beside the field that did nothing is no step. After any other click nobody knows what the test needs."""
    found = went(site, "two-buttons", [FIELD, ENTER, click("button id=no"), GO, RESULTS])
    assert found["elem_1"]["own_step"]["best_locator"] == "#go"
    found = went(site, "both-act", [FIELD, ENTER, click("button id=no"), GO, RESULTS])
    assert "own_step" not in found["elem_1"] and found["elem_1"]["idle_enter"] is True


@pytest.mark.parametrize("turn", [click("button>Fine"), {"navigate": {"url": "about:blank"}}])
def test_an_act_that_is_no_step(site, turn):
    found = went(site, "cookies", [FIELD, ENTER, turn, OLD_LIST])
    assert "own_step" not in found["elem_1"]


@pytest.mark.parametrize("page", ["alert", "tab", "clock"])
def test_a_page_that_cannot_be_judged_adds_nothing(site, page):
    assert "own_step" not in went(site, page, [FIELD, ENTER, GO, RESULTS])["elem_1"]


def test_a_click_without_the_plans_enter(site):
    assert nothing(went(site, "click", [FIELD, GO, RESULTS])["elem_1"])


def test_the_plan_has_the_click_itself(site):
    plan = [TYPED, {"id": "elem_2", "action": "click"}, {**READ, "id": "elem_3"}]
    turns = [
        FIELD,
        ENTER,
        GO,
        find("elem_2", "button id=go", candidate_locator="id=go"),
        find("elem_3", candidate_locator=".item", expected_text="Green dress", is_collection=True),
    ]
    assert "own_step" not in went(site, "click", turns, plan)["elem_1"]


@pytest.mark.parametrize(
    "act, action", [(click("button"), "click"), (ENTER, "press Enter")], ids=["click", "enter"]
)
def test_a_form_the_plan_never_sends(site, act, action):
    found = went(site, "login", [*FILLED, act, MESSAGE], [USER, PASS, FLASH])
    assert found["elem_3"]["found"] and nothing(found["elem_1"])
    step = found["elem_2"]["own_step"]
    assert (step["action"], step["before"]) == (action, "elem_3") and "instead_of" not in step
    assert ("best_locator" in step) is (action == "click")


def test_a_next_element_that_was_there_before(site):
    """The plan may mean the page before it is sent."""
    seen = find("elem_3", candidate_locator="id=flash", expected_text="Fill in the form")
    found = went(site, "shown-before", [*FILLED, click("button"), seen], [USER, PASS, FLASH])
    assert found["elem_3"]["found"] and nothing(found["elem_2"])


def test_a_step_between_that_was_not_found(site):
    plan = [USER, PASS, {"id": "elem_x", "action": "click"}, FLASH]
    lost = find("elem_x", candidate_locator="id=none", expected_text="Send it now")
    found = went(site, "login", [*FILLED, lost, click("button"), MESSAGE], plan)
    assert found["elem_3"]["found"] and nothing(found["elem_2"])


def test_a_secret_is_nowhere(site, caplog):
    plan = [USER, {**PASS, "value": "{{PASSWORD}}"}, FLASH]
    found, _ = run(
        f"{site.url}/login",
        plan,
        [*FILLED, click("button"), MESSAGE],
        secrets={"PASSWORD": "hunter2-secret"},
    )
    assert found["elem_2"]["own_step"]["action"] == "click"
    assert "hunter2-secret" not in caplog.text and "hunter2-secret" not in str(found)


def test_the_plan_ends_with_the_typing(site):
    assert nothing(went(site, "click", [FIELD], [TYPED])["elem_1"])


def test_the_words_of_a_message_reach_the_answer():
    """``wants_text`` through the whole service (test_message_text_live.py holds the rule)."""
    pages = {"/": LOGIN.format(attr=""), "/checked": "<p id=flash>You are logged in</p>"}
    elements = [
        {"id": "elem_1", "action": "input", "value": "ann", "description": "user name field"},
        {"id": "elem_2", "action": "click", "description": "login button"},
        {
            "id": "elem_3",
            "action": "get_text",
            "description": "success message",
            "wants_text": True,
        },
    ]
    turns = [
        find("elem_1", "input"),
        find("elem_2", "button"),
        find("elem_3", expected_text="You are logged in", candidate_locator="css=#flash"),
    ]
    with local_site(pages) as site:
        results, _ = run(site.url + "/", elements, turns)
    assert results["elem_3"]["page_text"] == "You are logged in"
    assert "page_text" not in results["elem_2"]
